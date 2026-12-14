"""Behavioral tests for structured harmonization, global decoding, and timebase handling."""

from __future__ import annotations

from copy import deepcopy
import gzip
import itertools
import json

import mido
import numpy as np
import pytest
import torch

from experiments.study.data import rebar_compound_notation, transfer_compound_meter
from experiments.study.metrics import aggregate, counts
from experiments.study.quarter import (
    QuarterPulseDataset,
    compound_payload,
    encode_quarter_song,
    project_predictions,
)
from harmonizer.data import (
    _build_metric_features,
    collate_harmonization_batch,
    encode_hooktheory_song,
    encode_melody_to_grid,
    transpose_batch_item,
)
from harmonizer.metrics import evaluate_predictions
from harmonizer.models.equiharm_ensemble import EquiHarmStructuredEnsemble
from harmonizer.models.equiharm_masked import EquiHarmMasked, EquiHarmMaskedConfig
from harmonizer.models.equiharm_packed import EquiHarmPacked, EquiHarmQuarter
from harmonizer.models.equiharm_structured import EquiHarmStructured
from harmonizer.structured_decode import (
    StructuredDecodeConfig,
    decode_structured_batch,
    fit_key_prior,
    key_chord_evidence,
    pooled_key_chord_evidence,
    transition_matrix,
    viterbi_path,
)
from harmonizer.test_equivariance import _make_dummy_item
from harmonizer.timebase import MeterClock, midi_grid_to_notated
from scripts.harmonize_structured import harmonize


def test_seed_ensemble_preserves_identical_members_and_transposition():
    torch.set_num_threads(2)
    torch.manual_seed(48)
    cfg = EquiHarmMaskedConfig(d_fiber=24, n_enc_layers=1, n_dec_layers=1, dropout=0)
    base = EquiHarmStructured(cfg).eval()
    item = _make_dummy_item(24)
    batch = collate_harmonization_batch([item])
    ensemble = EquiHarmStructuredEnsemble([base, deepcopy(base)], [0.2, 0.8]).eval()

    with torch.no_grad():
        expected = decode_structured_batch(base, batch)
        actual = decode_structured_batch(ensemble, batch)
        for exp_tensor, act_tensor in zip(expected, actual):
            assert torch.equal(exp_tensor, act_tensor)

        out = ensemble.melody_outputs(batch)
        shifted = collate_harmonization_batch([transpose_batch_item(item, 5)])
        shifted_out = ensemble.melody_outputs(shifted)

        torch.testing.assert_close(
            shifted_out["chord_313_logits"][..., :312].reshape(1, 12, 12, 26),
            out["chord_313_logits"][..., :312].reshape(1, 12, 12, 26).roll(5, 2),
            rtol=1e-5,
            atol=1e-5,
        )
        torch.testing.assert_close(
            shifted_out["change_logits"],
            out["change_logits"],
            rtol=1e-5,
            atol=1e-5,
        )
        with pytest.raises(ValueError):
            EquiHarmStructuredEnsemble([base, deepcopy(base)], [1, -1])


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_activation_checkpointing_preserves_loss_gradients_and_rng(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")

    torch.set_num_threads(2)
    torch.manual_seed(19)
    cfg = EquiHarmMaskedConfig(d_fiber=24, n_enc_layers=1, n_dec_layers=1, dropout=0.15)
    plain = EquiHarmMasked(cfg).to(device).train()
    recompute = deepcopy(plain)
    recompute.gradient_checkpointing = True

    batch = {
        k: v.to(device)
        for k, v in collate_harmonization_batch(
            [_make_dummy_item(24), _make_dummy_item(32)]
        ).items()
    }

    losses = []
    rng_states = []
    for model in (plain, recompute):
        torch.manual_seed(71)
        with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            loss, _ = model.compute_loss(batch, model(batch))
        loss.backward()
        losses.append(loss.detach())
        rng_states.append(
            torch.cuda.get_rng_state() if device == "cuda" else torch.get_rng_state()
        )

    torch.testing.assert_close(losses[0], losses[1], rtol=1e-6, atol=1e-6)
    assert torch.equal(rng_states[0], rng_states[1])
    for (name, param_a), (_, param_b) in zip(
        plain.named_parameters(), recompute.named_parameters()
    ):
        if param_a.grad is None:
            assert param_b.grad is None, name
        else:
            torch.testing.assert_close(
                param_a.grad, param_b.grad, rtol=1e-5, atol=1e-6, msg=name
            )


def test_global_path_matches_exhaustive_search():
    rng = np.random.default_rng(32)
    cfg = StructuredDecodeConfig(top_k=0, change_weight=1.7, change_bias=-0.3)

    for _ in range(12):
        emissions = rng.normal(size=(5, 3)).astype(np.float32)
        change_logits = rng.normal(size=5)
        path = viterbi_path(emissions, change_logits, cfg)

        def score(seq):
            total = sum(emissions[t, c] for t, c in enumerate(seq))
            for t in range(1, len(seq)):
                logit = change_logits[t] + cfg.change_bias
                total -= cfg.change_weight * np.logaddexp(
                    0.0, -logit if seq[t] != seq[t - 1] else logit
                )
            return total

        exhaustive = max(itertools.product(range(3), repeat=5), key=score)
        assert abs(score(path) - score(exhaustive)) < 1e-5


def test_decoder_rejects_spurious_single_frame_change():
    emissions = np.array([[2.0, 0.0], [0.0, 0.5], [2.0, 0.0]], dtype=np.float32)
    change_logits = np.full(3, -5.0)
    assert viterbi_path(emissions, change_logits, StructuredDecodeConfig(top_k=0)).tolist() == [0, 0, 0]
    assert viterbi_path(np.empty((0, 3)), []).size == 0
    assert viterbi_path(np.ones((3, 1)), change_logits).tolist() == [0, 0, 0]


def test_pitch_equivariance_and_no_reference_leakage():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    cfg = EquiHarmMaskedConfig(d_fiber=24, n_enc_layers=1, n_dec_layers=1, dropout=0)
    model = EquiHarmStructured(cfg).eval()
    item = _make_dummy_item(24)
    batch = collate_harmonization_batch([item])

    with torch.no_grad():
        out = model.melody_outputs(batch)
        for shift in (1, 5, 11):
            shifted = collate_harmonization_batch([transpose_batch_item(item, shift)])
            shifted_out = model.melody_outputs(shifted)
            torch.testing.assert_close(
                shifted_out["chord_312_logits"].reshape(1, -1, 12, 26),
                out["chord_312_logits"].reshape(1, -1, 12, 26).roll(shift, 2),
                rtol=1e-4,
                atol=1e-5,
            )
            torch.testing.assert_close(
                shifted_out["change_logits"],
                out["change_logits"],
                rtol=1e-4,
                atol=1e-5,
            )

        melody_only_keys = {
            "mel_pc",
            "mel_prev_iv",
            "mel_next_iv",
            "scalar_feats",
            "meter_ids",
            "mel_pad_mask",
            "chord_pad_mask",
        }
        safe_batch = {k: v for k, v in batch.items() if k in melody_only_keys}
        pred_safe = decode_structured_batch(model, safe_batch)

        corrupt_batch = {k: v.clone() for k, v in batch.items()}
        for key in set(corrupt_batch) - melody_only_keys:
            corrupt_batch[key].zero_()
        pred_corrupt = decode_structured_batch(model, corrupt_batch)

        for tensor_a, tensor_b in zip(pred_safe, pred_corrupt):
            assert torch.equal(tensor_a, tensor_b)

    model.train()
    train_out = model(batch)
    loss, _ = model.compute_loss(batch, train_out)
    loss.backward()
    assert torch.isfinite(loss)
    assert model.change_head[-1].weight.grad.abs().sum() > 0


def test_compound_meter_native_time_and_transition_equivariance():
    meters = [{"beat": 0, "beats_per_bar": 6, "beat_unit": 8}]
    quarter_feats, quarter_ids = _build_metric_features(36, meters)
    assert np.flatnonzero(quarter_feats[:, 0]).tolist() == [0, 12, 24]
    assert np.flatnonzero(quarter_feats[:, 2]).tolist() == [0, 6, 12, 18, 24, 30]
    assert np.all(quarter_ids == 3)

    notated_feats, notated_ids = _build_metric_features(48, meters, notated_beats=True)
    assert np.flatnonzero(notated_feats[:, 0]).tolist() == [0, 24]
    assert np.flatnonzero(notated_feats[:, 2]).tolist() == [0, 12, 24, 36]
    assert np.all(notated_ids == 3)

    prior = np.random.default_rng(3).normal(size=(26, 12, 26))
    chord_ids = np.array([0, 26 * 7 + 1, 26 * 5 + 4, 312])
    transposed = np.where(chord_ids < 312, ((chord_ids // 26 + 5) % 12) * 26 + chord_ids % 26, 312)
    np.testing.assert_array_equal(
        transition_matrix(prior, chord_ids),
        transition_matrix(prior, transposed),
    )


def test_meter_density_and_actual_changes_do_not_count_reattacks():
    n_frames = 24
    song = {
        "T": n_frames,
        "mel_pc": np.zeros(n_frames, np.int16),
        "chord_id": np.zeros(n_frames, np.int16),
        "chord_root": np.zeros(n_frames, np.int16),
        "chord_qual": np.zeros(n_frames, np.int16),
        "chord_bass": np.zeros(n_frames, np.int16),
        "chord_chroma": np.tile([1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0], (n_frames, 1)),
        "chord_onset": np.tile([1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0], 2).astype(np.int8),
        "meters": [{"beat": 0, "beats_per_bar": 6, "beat_unit": 8}],
    }
    pred = {
        "chord_id": song["chord_id"],
        "chord_bass": song["chord_bass"],
        "chord_onset": song["chord_onset"],
    }

    quarter_metrics = evaluate_predictions([song], [pred], stride=1)
    assert quarter_metrics["gt_chords_per_bar"] == 1.0

    song["time_unit"] = "notated_beat"
    native_metrics = evaluate_predictions([song], [pred], stride=1)
    assert native_metrics["gt_chords_per_bar"] == 2.0

    song_counts = counts(song, pred, 1)
    assert song_counts["change_gt"] == 0
    assert song_counts["change_pred"] == 0
    assert aggregate([song_counts])["exact_acc"] == 1.0


def test_timebase_roundtrip_and_midi_dataset_feature_agreement():
    meters = [
        {"beat": 0, "beats_per_bar": 6, "beat_unit": 8},
        {"beat": 6, "beats_per_bar": 3, "beat_unit": 4},
    ]
    clock = MeterClock(meters)
    assert clock.quarter_to_notated(3) == 6
    assert clock.quarter_to_notated(6) == 12
    assert clock.quarter_to_notated(9) == 15
    for quarter_pos in np.arange(0, 12, 0.125):
        assert abs(clock.notated_to_quarter(clock.quarter_to_notated(quarter_pos)) - quarter_pos) < 1e-9

    reverse = MeterClock(clock.notated_meters(), source="notated")
    assert reverse.quarters == clock.quarters

    notes = [
        {"onset": 0, "offset": 1.5, "pitch_class": 0, "octave": 0},
        {"onset": 1.5, "offset": 3.0, "pitch_class": 7, "octave": 0},
    ]
    grid, _ = midi_grid_to_notated(notes, 3, meters[:1])
    native_notes = [{**n, "onset": n["onset"] * 2, "offset": n["offset"] * 2} for n in notes]
    expected = encode_melody_to_grid(native_notes, 6, meters[:1])
    metric_feats, meter_ids = _build_metric_features(24, meters[:1], notated_beats=True)
    expected["scalar_feats"][:, 6:26] = metric_feats

    np.testing.assert_array_equal(grid["mel_pc"], expected["mel_pc"])
    np.testing.assert_allclose(grid["scalar_feats"], expected["scalar_feats"])
    np.testing.assert_array_equal(grid["meter_ids"], meter_ids)


@pytest.mark.parametrize(
    ("kind", "last_note_ticks", "meter"),
    [
        ("structured", 240, (6, 8)),
        ("structured", 288, (3, 4)),
        ("packed", 240, (6, 8)),
        ("quarter", 288, (3, 4)),
        ("ensemble", 240, (6, 8)),
    ],
)
def test_structured_midi_preserves_source_ticks_and_uses_free_channel(
    tmp_path, kind, last_note_ticks, meter
):
    source = tmp_path / "melody.mid"
    output = tmp_path / "arranged.mid"
    bundle = tmp_path / "bundle"
    bundle.mkdir()

    midi = mido.MidiFile(ticks_per_beat=96)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.extend(
        [
            mido.MetaMessage("time_signature", numerator=meter[0], denominator=meter[1], time=0),
            mido.MetaMessage("set_tempo", tempo=420000, time=0),
            mido.Message("program_change", channel=1, program=73, time=0),
            mido.Message("note_on", channel=1, note=64, velocity=91, time=0),
            mido.Message("note_off", channel=1, note=64, time=288),
            mido.Message("note_on", channel=1, note=69, velocity=81, time=0),
            mido.Message("note_off", channel=1, note=69, time=last_note_ticks),
        ]
    )
    midi.save(source)

    is_packed = kind in ("packed", "quarter")
    cfg = EquiHarmMaskedConfig(
        d_fiber=24, n_enc_layers=1, n_dec_layers=0 if is_packed else 1, dropout=0
    )
    model_cls = {
        "structured": EquiHarmStructured,
        "packed": EquiHarmPacked,
        "quarter": EquiHarmQuarter,
        "ensemble": EquiHarmStructured,
    }[kind]
    model = model_cls(cfg)
    with torch.no_grad():
        model.chord_head.weight.zero_()
        model.chord_head.bias.fill_(-20)
        model.chord_head.bias[0] = 5
        model.nc_logit_head.weight.zero_()
        model.nc_logit_head.bias.fill_(-30)
        model.change_head[-1].weight.zero_()
        model.change_head[-1].bias.fill_(-20)
        model.action_head[-1].weight.zero_()
        model.action_head[-1].bias.fill_(-20)
        model.action_head[-1].bias[0] = 20
        model.bass_head.mlp[-1].weight.zero_()
        model.bass_head.mlp[-1].bias.zero_()

    if kind == "ensemble":
        model = EquiHarmStructuredEnsemble([model, deepcopy(model)])

    torch.save(
        {
            "arch": "equiharm_" + ("structured" if kind == "ensemble" else kind),
            "ensemble_members": 2 if kind == "ensemble" else 1,
            "config": cfg.to_dict(),
            "model_state_dict": model.state_dict(),
            "data_time_unit": "quarter_beat_8" if kind == "quarter" else "notated_beat",
        },
        bundle / "model.pt",
    )
    (bundle / "decoder.json").write_text(json.dumps(StructuredDecodeConfig().to_dict()))
    np.save(bundle / "transition_prior.npy", np.zeros((26, 12, 26), np.float32))

    result = harmonize(source, bundle, output)
    rendered = mido.MidiFile(output)
    original = mido.MidiFile(source)

    assert rendered.ticks_per_beat == 96
    assert rendered.tracks[0] == original.tracks[0]
    channels = {msg.channel for msg in rendered.tracks[-1] if hasattr(msg, "channel")}
    assert channels == {0}
    assert result["events"][0]["onset_quarter"] == 0
    assert result["events"][-1]["offset_quarter"] == (288 + last_note_ticks) / 96
    assert max(sum(msg.time for msg in tr) for tr in rendered.tracks) == 288 + last_note_ticks
    assert len(result["events"]) == 1


def test_meter_transfer_preserves_all_labels_and_note_bar_positions():
    item = _make_dummy_item(48)
    item.update(
        T=48,
        meters=[{"beat": 0, "beats_per_bar": 6, "beat_unit": 4}],
        time_unit="notated_beat",
    )
    source_features = item["scalar_feats"].copy()
    transferred = transfer_compound_meter(item)

    assert transferred["meters"][0]["beat_unit"] == 8
    for key in ("mel_pc", "mel_prev_iv", "mel_next_iv", "chord_id", "chord_bass", "chord_onset"):
        np.testing.assert_array_equal(transferred[key], item[key])
    np.testing.assert_array_equal(item["scalar_feats"], source_features)
    assert np.all(transferred["meter_ids"] == 3)
    assert np.flatnonzero(transferred["scalar_feats"][:, 6]).tolist() == [0, 24]
    assert np.flatnonzero(transferred["scalar_feats"][:, 8]).tolist() == [0, 12, 24, 36]


def test_soft_key_evidence_is_equivariant_and_normalized():
    rng = np.random.default_rng(7)
    songs = [
        {
            "chord_id": rng.integers(0, 313, 300),
            "key_tonic": rng.integers(0, 12, 300),
            "key_mode": rng.integers(0, 7, 300),
        }
        for _ in range(3)
    ]
    prior = fit_key_prior(songs)
    np.testing.assert_allclose(prior.sum(-1), 1.0, atol=1e-6)

    logits = torch.randn(2, 9, 84)
    evidence = key_chord_evidence(logits, prior)

    pad = torch.zeros((2, 9), dtype=torch.bool)
    pad[0, 5:] = True
    pooled = pooled_key_chord_evidence(logits, pad, prior)

    perturbed = logits.clone()
    perturbed[0, 5:] *= 100
    torch.testing.assert_close(pooled, pooled_key_chord_evidence(perturbed, pad, prior))
    torch.testing.assert_close(pooled.exp().sum(-1), torch.ones((2, 1)))

    for shift in (1, 5, 11):
        shifted = logits.reshape(2, 9, 12, 7).roll(shift, 2).flatten(-2)
        actual = key_chord_evidence(shifted, prior)
        expected = evidence[..., :312].reshape(2, 9, 12, 26).roll(shift, 2).flatten(-2)
        torch.testing.assert_close(actual[..., :312], expected, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(actual[..., 312], evidence[..., 312], rtol=1e-5, atol=1e-6)

        actual_pooled = pooled_key_chord_evidence(shifted, pad, prior)
        expected_pooled = pooled[..., :312].reshape(2, 1, 12, 26).roll(shift, 2).flatten(-2)
        torch.testing.assert_close(actual_pooled[..., :312], expected_pooled, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(actual_pooled[..., 312], pooled[..., 312], rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("quarter", [False, True])
def test_packed_preserves_subbeat_decisions_equivariance_and_padding(quarter):
    torch.manual_seed(17)
    model_cls = EquiHarmQuarter if quarter else EquiHarmPacked
    cfg = EquiHarmMaskedConfig(d_fiber=24, n_enc_layers=1, n_dec_layers=0, dropout=0)
    model = model_cls(cfg).eval()

    # 22 frames exercises a partial final beat alongside a longer neighbour.
    item = _make_dummy_item(22)
    longer = _make_dummy_item(32)
    batch = collate_harmonization_batch([item])

    with torch.no_grad():
        out = model.melody_outputs(batch)
        assert out["chord_313_logits"].shape == (1, 11, 313)

        mixed = model.melody_outputs(collate_harmonization_batch([item, longer]))
        torch.testing.assert_close(
            mixed["chord_313_logits"][0, :11], out["chord_313_logits"][0], rtol=1e-4, atol=1e-5
        )

        shifted = model.melody_outputs(collate_harmonization_batch([transpose_batch_item(item, 5)]))
        torch.testing.assert_close(
            shifted["chord_312_logits"].reshape(1, 11, 12, 26),
            out["chord_312_logits"].reshape(1, 11, 12, 26).roll(5, 2),
            rtol=1e-4,
            atol=1e-5,
        )
        torch.testing.assert_close(
            shifted["change_logits"], out["change_logits"], rtol=1e-4, atol=1e-5
        )
        # Two ordered slots remain independently representable within one beat.
        assert not torch.equal(out["chord_313_logits"][:, 0], out["chord_313_logits"][:, 1])

    model.train()
    train_out = model(batch)
    loss, _ = model.compute_loss(batch, train_out)
    loss.backward()
    assert torch.isfinite(loss)
    assert model.pack[0].weight.grad.abs().sum() > 0


def test_two_bar_notation_transfer_preserves_physical_note_and_harmony_times():
    payload = {
        "annotations": {
            "num_beats": 6,
            "meters": [{"beat": 0, "beats_per_bar": 6, "beat_unit": 4}],
            "melody": [
                {"onset": 0.5, "offset": 1.5, "pitch_class": 0, "octave": 0},
                {"onset": 3, "offset": 3.75, "pitch_class": 7, "octave": 0},
            ],
            "harmony": [
                {
                    "onset": 0,
                    "offset": 3,
                    "root_pitch_class": 0,
                    "root_position_intervals": [4, 3],
                    "bass_pitch_class": 0,
                },
                {
                    "onset": 3,
                    "offset": 6,
                    "root_pitch_class": 2,
                    "root_position_intervals": [3, 4],
                    "bass_pitch_class": 2,
                },
            ],
            "keys": [
                {"beat": 0, "tonic_pitch_class": 0, "scale_degree_intervals": [2, 2, 1, 2, 2, 2]},
                {"beat": 3, "tonic_pitch_class": 2, "scale_degree_intervals": [2, 1, 2, 2, 1, 2]},
            ],
        }
    }
    pristine = deepcopy(payload)
    source = encode_hooktheory_song("example", payload)
    variant = rebar_compound_notation("example", payload)

    assert payload == pristine
    assert variant["T"] == 2 * source["T"]
    for key in ("mel_pc", "chord_id", "chord_bass", "key_tonic", "key_mode"):
        np.testing.assert_array_equal(variant[key], np.repeat(source[key], 2, axis=0))
    np.testing.assert_array_equal(
        np.flatnonzero(variant["scalar_feats"][:, 0]),
        2 * np.flatnonzero(source["scalar_feats"][:, 0]),
    )
    assert np.flatnonzero(variant["scalar_feats"][:, 6]).tolist() == [0, 24]

    old_clock = MeterClock(source["meters"], source="notated")
    new_clock = MeterClock(variant["meters"], source="notated")
    for note in pristine["annotations"]["melody"]:
        for key in ("onset", "offset"):
            assert old_clock.notated_to_quarter(note[key]) == new_clock.notated_to_quarter(
                2 * note[key]
            )
    for onset in (0, 3, 6):
        assert old_clock.notated_to_quarter(onset) == new_clock.notated_to_quarter(2 * onset)


def test_uniform_quarter_clock_preserves_rebarred_notes_labels_and_precision(tmp_path):
    payload = {
        "annotations": {
            "num_beats": 6,
            "meters": [{"beat": 0, "beats_per_bar": 6, "beat_unit": 4}],
            "melody": [{"onset": 0.125, "offset": 1.875, "pitch_class": 0, "octave": 0}],
            "harmony": [
                {
                    "onset": 0,
                    "offset": 3,
                    "root_pitch_class": 0,
                    "root_position_intervals": [4, 3],
                    "bass_pitch_class": 0,
                },
                {
                    "onset": 3,
                    "offset": 6,
                    "root_pitch_class": 2,
                    "root_position_intervals": [3, 4],
                    "bass_pitch_class": 2,
                },
            ],
            "keys": [
                {"beat": 0, "tonic_pitch_class": 0, "scale_degree_intervals": [2, 2, 1, 2, 2, 2]}
            ],
        }
    }
    converted = compound_payload(payload, rebar=True)
    enc_orig = encode_quarter_song("example", payload)
    enc_rebar = encode_quarter_song("example", converted)

    assert enc_orig["T"] == enc_rebar["T"] == 48
    for key in ("mel_pc", "mel_prev_iv", "mel_next_iv", "chord_id", "chord_onset", "key_tonic"):
        np.testing.assert_array_equal(enc_orig[key], enc_rebar[key])
    np.testing.assert_array_equal(enc_orig["scalar_feats"][:, :6], enc_rebar["scalar_feats"][:, :6])
    assert np.flatnonzero(enc_orig["scalar_feats"][:, 0]).tolist() == [1]

    pred = {
        "chord_id": enc_orig["chord_id"][::2],
        "chord_bass": enc_orig["chord_bass"][::2],
        "chord_onset": enc_orig["chord_onset"][::2],
    }
    native = [encode_hooktheory_song("example", payload), encode_hooktheory_song("example", converted)]
    for song, projected in zip(native, project_predictions(native, [pred, pred])):
        np.testing.assert_array_equal(song["chord_id"], projected["chord_id"])
        np.testing.assert_array_equal(song["chord_onset"], projected["chord_onset"])

    data_path = tmp_path / "source.json.gz"
    with gzip.open(data_path, "wt") as fh:
        json.dump({"example": payload}, fh)

    dataset = QuarterPulseDataset(
        [enc_orig],
        data_path=data_path,
        max_mel_len=1024,
        chord_stride=2,
        random_crop=False,
        augment_transpose=False,
        crop_alignment=8,
    )
    assert dataset.eligible == [True]
    np.testing.assert_array_equal(dataset.rebarred[0]["chord_id"], dataset.songs[0]["chord_id"][::2])
    assert len(dataset.same_bar[0]["mel_pc"]) == len(dataset.rebarred[0]["mel_pc"]) // 2
