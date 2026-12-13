"""Automated verification tests for the next-generation EquiHarm harmonization package."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from harmonizer.data import collate_harmonization_batch, midi_to_melody_grid, transpose_batch_item
from harmonizer.models.equiharm_ar import EquiHarmAR, EquiHarmARConfig
from harmonizer.models.equiharm_masked import EquiHarmMasked, EquiHarmMaskedConfig
from harmonizer.models.equiharm_v2 import EquiHarmARV2, EquiHarmMaskedV2, EquiHarmV2Config
from harmonizer.test_equivariance import _make_dummy_item, verify_model
from harmonizer.vocab import (
    CANONICAL_QUALITIES,
    NO_CHORD_ID,
    NUM_QUALITIES,
    chord_to_symbol,
    encode_hooktheory_chord,
    transpose_chord_id,
)
from harmonizer.voicing import ChordEvent, voice_chord_progression


def test_vocab_roundtrip_and_inversions():
    # G7/B (1st inversion of G7)
    r, q, cid, bass, chroma = encode_hooktheory_chord({
        "root_pitch_class": 7,
        "root_position_intervals": [4, 3, 3],
        "inversion": 1,
    })
    assert r == 7
    assert CANONICAL_QUALITIES[q].name == "dom7"
    assert bass == 11  # B
    assert chord_to_symbol(cid, bass) == "G7/B"
    assert sum(chroma) == 4.0

    # Transposition by +2 semitones: G7 -> A7
    cid_up = transpose_chord_id(cid, 2)
    assert chord_to_symbol(cid_up, (bass + 2) % 12) == "A7/C#"
    assert transpose_chord_id(NO_CHORD_ID, 5) == NO_CHORD_ID


def test_exact_c12_equivariance_all_architectures():
    verify_model("EquiHarm-AR", EquiHarmAR(EquiHarmARConfig(d_fiber=32, n_enc_layers=2, n_dec_layers=2)), is_masked=False)
    verify_model("EquiHarm-Masked", EquiHarmMasked(EquiHarmMaskedConfig(d_fiber=32, n_enc_layers=2, n_dec_layers=2)), is_masked=True)
    v2_cfg = EquiHarmV2Config(d_fiber=32, n_enc_layers=2, n_dec_layers=2, n_local_heads=2, n_global_heads=2, n_pitch_heads=4, drop_path=0.0)
    verify_model("EquiHarm-Masked-V2", EquiHarmMaskedV2(v2_cfg), is_masked=True)
    verify_model("EquiHarm-AR-V2", EquiHarmARV2(v2_cfg), is_masked=False)


def test_dp_voicing_smoothness_and_inversion_fidelity():
    # Classic pop descending bass: C -> G/B -> Am -> Am/G -> F -> G -> C
    events = [
        ChordEvent(0.0, 2.0, 0 * NUM_QUALITIES + 0, 0),    # C
        ChordEvent(2.0, 4.0, 7 * NUM_QUALITIES + 0, 11),   # G/B
        ChordEvent(4.0, 6.0, 9 * NUM_QUALITIES + 1, 9),    # Am
        ChordEvent(6.0, 8.0, 9 * NUM_QUALITIES + 1, 7),    # Am/G
        ChordEvent(8.0, 10.0, 5 * NUM_QUALITIES + 0, 5),   # F
        ChordEvent(10.0, 12.0, 7 * NUM_QUALITIES + 0, 7),  # G
        ChordEvent(12.0, 16.0, 0 * NUM_QUALITIES + 0, 0),  # C
    ]
    voiced = voice_chord_progression(events)
    assert len(voiced) == len(events)
    # Check bass notes match exact predicted pitch classes and descend smoothly C->B->A->G->F
    basses = [b for _, b, _ in voiced]
    for (ev, b, up) in voiced:
        assert b % 12 == ev.bass_pc
        assert min(up) > b
    # Check smooth bass step C -> B is -1 semitone, B -> A is -2, A -> G is -2, G -> F is -2
    assert abs(basses[1] - basses[0]) == 1
    assert abs(basses[2] - basses[1]) == 2
    assert abs(basses[3] - basses[2]) == 2
    assert abs(basses[4] - basses[3]) == 2


def test_real_midi_files_including_6_8_and_transposition():
    data_dir = Path("data")
    if not (data_dir / "F.mid").exists():
        return
    # Verify 6/8 meter MIDI (previously crashed Chord-GPT v1!)
    if (data_dir / "靛色.mid").exists():
        grid, notes, num_beats, meters = midi_to_melody_grid(data_dir / "靛色.mid")
        assert grid["T"] >= 16
        assert meters[0]["beats_per_bar"] == 6 and meters[0]["beat_unit"] == 8

    # Verify F.mid (D major) vs F_C.mid (C major) differ cleanly by +2 semitones
    if (data_dir / "F_C.mid").exists():
        g_d, _, _, _ = midi_to_melody_grid(data_dir / "F.mid")
        g_c, _, _, _ = midi_to_melody_grid(data_dir / "F_C.mid")
        assert g_d["T"] == g_c["T"]
        active = (g_d["mel_pc"] < 12) & (g_c["mel_pc"] < 12)
        diffs = (g_d["mel_pc"][active] - g_c["mel_pc"][active]) % 12
        assert np.all(diffs == 2), f"Expected exact +2 semitone shift, got {set(diffs.tolist())}"
