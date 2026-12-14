"""Production CLI to harmonize any MIDI melody with EquiHarm (single model or Hybrid Masked+AR ensemble).

Features:
  - Exact C12 transposition equivariance: zero external key-detector failures,
    guaranteed identical relative harmonizations in all 12 keys!
  - Full 16th-note melody precision, register, contour, and arbitrary time
    signatures (4/4, 3/4, 6/8, 6/4, 5/4, 12/8, etc.)
  - Supports:
      * Hybrid Masked + AR Ensemble (best overall accuracy & musicality!)
      * Standalone Masked iterative unmasking (with Root-Margin confidence +
        Confidence-Guided Re-Masking + optional user-locked chords!)
      * Standalone AR greedy / Beam Search / creative temperature sampling
  - Optimal DP Minimum-Voice-Leading MIDI rendering with predicted inversions / bass lines
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .advanced_decode import (
    decode_masked_ensemble_batch,
    get_ar_marginal_logprobs_batch,
)
from .data import (
    FRAMES_PER_BEAT,
    collate_harmonization_batch,
    frames_per_bar_from_meter,
    midi_to_melody_grid,
)
from .decoding import (
    decode_ar_batch,
    decode_ar_beam_single,
    decode_ar_ensemble_batch,
)
from .models.bienc_ar import BiEncAR, BiEncARConfig
from .models.equiharm_ar import EquiHarmAR, EquiHarmARConfig
from .models.equiharm_masked import EquiHarmMasked, EquiHarmMaskedConfig
from .models.equiharm_v2 import EquiHarmARV2, EquiHarmMaskedV2, EquiHarmV2Config
from .vocab import (
    MODE_NAMES,
    NO_BASS_ID,
    NO_CHORD_ID,
    NUM_MODES,
    PC_NAMES_FLAT,
    PC_NAMES_SHARP,
    chord_to_symbol,
)
from .voicing import grid_to_chord_events, write_harmonized_midi


def load_checkpoint_model(ckpt_path: str | Path, device: torch.device) -> tuple[torch.nn.Module, str, dict[str, Any]]:
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    arch = ckpt["arch"]
    cfg_d = ckpt["config"]
    if arch == "equiharm_ar":
        model = EquiHarmAR(EquiHarmARConfig(**cfg_d))
    elif arch == "bienc_ar":
        model = BiEncAR(BiEncARConfig(**cfg_d))
    elif arch == "equiharm_masked":
        model = EquiHarmMasked(EquiHarmMaskedConfig(**cfg_d))
    elif arch == "equiharm_structured":
        from .models.equiharm_structured import EquiHarmStructured
        count=ckpt.get('ensemble_members',1)
        if count>1:
            from .models.equiharm_ensemble import EquiHarmStructuredEnsemble
            model=EquiHarmStructuredEnsemble([EquiHarmStructured(EquiHarmMaskedConfig(**cfg_d)) for _ in range(count)],
                                            ckpt.get('ensemble_weights'))
        else:
            model = EquiHarmStructured(EquiHarmMaskedConfig(**cfg_d))
    elif arch == "equiharm_packed":
        from .models.equiharm_packed import EquiHarmPacked
        model = EquiHarmPacked(EquiHarmMaskedConfig(**cfg_d))
    elif arch == "equiharm_quarter":
        from .models.equiharm_packed import EquiHarmQuarter
        model = EquiHarmQuarter(EquiHarmMaskedConfig(**cfg_d))
    elif arch == "equiharm_masked_v2":
        model = EquiHarmMaskedV2(EquiHarmV2Config(**cfg_d))
    elif arch == "equiharm_ar_v2":
        model = EquiHarmARV2(EquiHarmV2Config(**cfg_d))
    else:
        raise ValueError(f"Unknown arch in checkpoint: {arch}")
    model.load_state_dict(ckpt["model_state_dict"])
    model.data_time_unit = ckpt.get("data_time_unit", "legacy_quarter")
    model.to(device).eval()
    return model, arch, cfg_d


def build_inference_batch(
    grid: dict[str, np.ndarray],
    chord_stride: int,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    Tm = grid["T"]
    Tm_aligned = max(chord_stride, (Tm // chord_stride) * chord_stride)
    Lc = Tm_aligned // chord_stride
    item = {
        "mel_pc": grid["mel_pc"][:Tm_aligned],
        "mel_prev_iv": grid["mel_prev_iv"][:Tm_aligned],
        "mel_next_iv": grid["mel_next_iv"][:Tm_aligned],
        "scalar_feats": grid["scalar_feats"][:Tm_aligned].astype(np.float32),
        "meter_ids": grid["meter_ids"][:Tm_aligned],
        "chord_id": np.full((Lc,), NO_CHORD_ID, dtype=np.int16),
        "chord_root": np.full((Lc,), 12, dtype=np.int16),
        "chord_qual": np.full((Lc,), 26, dtype=np.int16),
        "chord_bass": np.full((Lc,), NO_BASS_ID, dtype=np.int16),
        "chord_chroma": np.zeros((Lc, 12), dtype=np.float32),
        "chord_onset": np.zeros((Lc,), dtype=np.int8),
        "chord_action": np.zeros((Lc,), dtype=np.int8),
        "key_tonic": np.zeros((Lc,), dtype=np.int16),
        "key_mode": np.zeros((Lc,), dtype=np.int16),
        "prev_hold_len": np.zeros((Lc,), dtype=np.int16),
    }
    batch = collate_harmonization_batch([item])
    return {k: v.to(device) for k, v in batch.items()}


def harmonize_midi_file(
    midi_path: str | Path,
    *,
    masked_checkpoints: list[str | Path] | None = None,
    ar_checkpoints: list[str | Path] | None = None,
    masked_weights: list[float] | None = None,
    ar_weights: list[float] | None = None,
    ar_prior_weight: float = 0.25,
    conf_mode: str = "root_prob",
    num_steps: int = 16,
    refine_rounds: int = 2,
    output_path: str | Path | None = None,
    track_index: int | None = None,
    time_signature: tuple[int, int] | None = None,
    beam_size: int = 1,
    temperature: float = 0.0,
    top_p: float = 0.9,
    chords_per_bar: int = 0,
    onset_bias: float = 0.0,
    seed: int = 42,
    device_str: str = "auto",
    clip_to_source_end: bool = False,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if device_str == "auto":
        if torch.cuda.is_available():
            device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(device_str)

    masked_checkpoints = masked_checkpoints or []
    ar_checkpoints = ar_checkpoints or []
    if not masked_checkpoints and not ar_checkpoints:
        raise ValueError("Provide at least one checkpoint via masked_checkpoints or ar_checkpoints")

    grid, melody_notes, num_beats, meters = midi_to_melody_grid(
        midi_path, track_index=track_index, time_signature=time_signature
    )

    m_loaded = [load_checkpoint_model(p, device) for p in masked_checkpoints]
    a_loaded = [load_checkpoint_model(p, device) for p in ar_checkpoints]
    m_models = [x[0] for x in m_loaded]
    a_models = [x[0] for x in a_loaded]
    if any(arch in ("equiharm_structured", "equiharm_packed", "equiharm_quarter") for _, arch, _ in m_loaded + a_loaded):
        raise ValueError("Use scripts/harmonize_structured.py for structured checkpoints")
    units = {m.data_time_unit for m in m_models + a_models}
    if len(units) > 1:
        raise ValueError("Cannot ensemble checkpoints with different training time units")
    clock = None
    if units == {"notated_beat"}:
        from .timebase import midi_grid_to_notated
        grid, clock = midi_grid_to_notated(melody_notes, num_beats, meters)
    m_weights = masked_weights or [1.0] * len(m_models)
    a_weights = ar_weights or [1.0] * len(a_models)

    first_loaded = m_loaded[0] if m_loaded else a_loaded[0]
    stride = int(first_loaded[2]["chord_stride"])
    batch = build_inference_batch(grid, stride, device)
    Lc = batch["chord_id"].size(1)

    # Infer musical key via ensemble encoder average
    with torch.no_grad():
        key_sum = None
        for m in (m_models + a_models):
            _, kl = m.encode_melody(
                batch["mel_pc"], batch["mel_prev_iv"], batch["mel_next_iv"],
                batch["scalar_feats"], batch["meter_ids"], mel_pad_mask=None,
            )
            p_k = torch.softmax(kl.float(), dim=-1).mean(dim=1)[0]
            key_sum = p_k if key_sum is None else (key_sum + p_k)
        best_k = int(key_sum.argmax().item())
        det_tonic, det_mode = best_k // NUM_MODES, best_k % NUM_MODES

    forced_onset = None
    if chords_per_bar > 0:
        fpb = meters[0]["beats_per_bar"] * 4 if clock is not None else frames_per_bar_from_meter(meters[0]["beats_per_bar"], meters[0]["beat_unit"])
        steps_per_bar = max(1, fpb // stride)
        step_gap = max(1, steps_per_bar // chords_per_bar)
        forced_onset = torch.zeros((1, Lc), dtype=torch.bool, device=device)
        forced_onset[0, 0::step_gap] = True

    if m_models and temperature <= 1e-5 and forced_onset is None:
        prior_lp = None
        if a_models and ar_prior_weight > 0.0:
            prior_lp, _ = get_ar_marginal_logprobs_batch(a_models, a_weights, batch)
        preds, _ = decode_masked_ensemble_batch(
            m_models,
            m_weights,
            batch,
            num_steps=num_steps,
            conf_mode=conf_mode,
            refine_rounds=refine_rounds,
            use_viterbi=False,
            deglitch=True,
            prior_chord_logp=prior_lp,
            prior_weight=ar_prior_weight,
        )
        cid, bass, onset = preds[0]["chord_id"], preds[0]["chord_bass"], preds[0]["chord_onset"]
    else:
        ar_use = a_models if a_models else m_models
        ar_w = a_weights if a_models else m_weights
        if temperature <= 1e-5 and beam_size > 1 and forced_onset is None:
            chosen = decode_ar_beam_single(ar_use, ar_w, batch, beam_size=beam_size, onset_bias=onset_bias)
            cid, bass, onset = chosen["chord_id"], chosen["chord_bass"], chosen["chord_onset"]
        elif len(ar_use) > 1:
            pc, pb, pon = decode_ar_ensemble_batch(
                ar_use, ar_w, batch, temperature=temperature, top_p=top_p,
                onset_bias=onset_bias, forced_onset_mask=forced_onset,
            )
            cid, bass, onset = pc[0].cpu().numpy(), pb[0].cpu().numpy(), pon[0].cpu().numpy().astype(np.int8)
        else:
            pc, pb, pon, _ = decode_ar_batch(
                ar_use[0], batch, temperature=temperature, top_p=top_p,
                onset_bias=onset_bias, forced_onset_mask=forced_onset,
            )
            cid, bass, onset = pc[0].cpu().numpy(), pb[0].cpu().numpy(), pon[0].cpu().numpy().astype(np.int8)

    events = grid_to_chord_events(cid, bass, onset, stride=stride, frames_per_beat=FRAMES_PER_BEAT)
    if clock is not None:
        for event in events:
            event.onset_beat = clock.notated_to_quarter(event.onset_beat)
            event.offset_beat = clock.notated_to_quarter(event.offset_beat)
    if clip_to_source_end:
        from .timebase import clip_events_to_source
        events,num_beats=clip_events_to_source(events,midi_path)
    use_flats = det_tonic in (1, 3, 5, 8, 10)
    names = PC_NAMES_FLAT if use_flats else PC_NAMES_SHARP
    key_str = f"{names[det_tonic]} {MODE_NAMES[det_mode]}"

    midi_path = Path(midi_path)
    if output_path is None:
        output_path = midi_path.with_name(f"{midi_path.stem}_equiharm.mid")
    written = write_harmonized_midi(
        output_path, events, source_midi_path=midi_path,
        melody_notes=melody_notes, use_flats=use_flats,
    )

    symbols = [
        (round(ev.onset_beat, 2), round(ev.offset_beat, 2), chord_to_symbol(ev.chord_id, ev.bass_pc, use_flats=use_flats))
        for ev in events
    ]
    return {
        "midi_in": str(midi_path),
        "midi_out": str(written),
        "inferred_key": key_str,
        "meter": f"{meters[0]['beats_per_bar']}/{meters[0]['beat_unit']}",
        "num_beats": num_beats,
        "events": symbols,
        "raw_chord_id": cid.tolist(),
        "raw_bass_pc": bass.tolist(),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Harmonize any MIDI melody with EquiHarm.")
    p.add_argument("--midi", required=True)
    p.add_argument("--masked-ckpts", nargs="*", default=[])
    p.add_argument("--ar-ckpts", nargs="*", default=[])
    p.add_argument("--masked-weights", nargs="*", type=float, default=None)
    p.add_argument("--ar-weights", nargs="*", type=float, default=None)
    p.add_argument("--ar-prior-weight", type=float, default=0.25)
    p.add_argument("--conf-mode", default="root_prob")
    p.add_argument("--num-steps", type=int, default=16)
    p.add_argument("--refine-rounds", type=int, default=2)
    p.add_argument("--output", default=None)
    p.add_argument("--track-index", type=int, default=None)
    p.add_argument("--time-signature", default=None, help="e.g. 4/4 or 6/8 (auto if omitted)")
    p.add_argument("--beam-size", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--chords-per-bar", type=int, default=0)
    p.add_argument("--onset-bias", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    ts = None
    if args.time_signature:
        a, b = args.time_signature.split("/")
        ts = (int(a), int(b))

    res = harmonize_midi_file(
        args.midi,
        masked_checkpoints=args.masked_ckpts,
        ar_checkpoints=args.ar_ckpts,
        masked_weights=args.masked_weights,
        ar_weights=args.ar_weights,
        ar_prior_weight=args.ar_prior_weight,
        conf_mode=args.conf_mode,
        num_steps=args.num_steps,
        refine_rounds=args.refine_rounds,
        output_path=args.output,
        track_index=args.track_index,
        time_signature=ts,
        beam_size=args.beam_size,
        temperature=args.temperature,
        top_p=args.top_p,
        chords_per_bar=args.chords_per_bar,
        onset_bias=args.onset_bias,
        seed=args.seed,
        device_str=args.device,
    )
    print(f"[EquiHarm] {res['midi_in']} -> {res['midi_out']}")
    print(f"[EquiHarm] Meter: {res['meter']} | Beats: {res['num_beats']:.1f} | Inferred Key: {res['inferred_key']}")
    print("[EquiHarm] Chord progression:")
    for st, en, sym in res["events"]:
        print(f"  beat {st:5.2f} - {en:5.2f}: {sym}")


if __name__ == "__main__":
    main()
