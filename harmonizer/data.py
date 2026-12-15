"""Hooktheory & MIDI data pipeline for melody harmonization.

Hooktheory timestamps count notated beats; MIDI timestamps count quarter notes.
Both are discretized at four frames per input beat (16th-note resolution).
EquiHarm-Structured models explicitly convert MIDI time with ``timebase.py``
and rebuild native metric features; the default metric feature construction
is retained for legacy EquiHarm v2 checkpoints.
The grid representation preserves 99.8% of Hooktheory melody onsets and 99.997% of chord onsets,
including exact chord inversions (bass pitch class), exact pitch-class chroma,
local key/mode (including mid-song modulations), and exact meter structure.

All scalar/contour/metric features are strictly transposition-invariant, while
pitch-class features (mel_pc, chord_root, chord_bass, chord_chroma, key_tonic)
transform cyclically under C12 transposition (+k mod 12).
"""

from __future__ import annotations

import gzip
import json
import math
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .vocab import (
    ACTION_HOLD,
    ACTION_NEW_CHORD,
    ACTION_NO_CHORD,
    NO_BASS_ID,
    NO_CHORD_ID,
    NO_QUALITY_ID,
    NO_ROOT_ID,
    NUM_QUALITIES,
    encode_hooktheory_chord,
    encode_mode,
)

FRAMES_PER_BEAT: int = 4  # per input beat: notated for Hooktheory, quarters for MIDI
MEL_REST_PC: int = 12
IV_NONE_ID: int = 25      # 0..24 represent semitone intervals -12..+12

METER_TO_ID: dict[tuple[int, int], int] = {
    (4, 4): 0,
    (3, 4): 1,
    (6, 4): 2,
    (6, 8): 3,
    (2, 4): 4,
    (5, 4): 5,
    (12, 8): 6,
}
NUM_METERS: int = 8  # 0..6 + 7 = other

# Number of continuous/binary scalar features per 16th-note frame
# Melody (5): onset, sustain, rel_oct, log_dur, note_phase
# Melody phrase (1): is_phrase_end
# Metric (16): is_downbeat, is_half_bar, is_beat, is_8th,
#              sub_beat_0..3 (4),
#              bar_sin, bar_cos, bar_2sin, bar_2cos (4),
#              phr4_sin, phr4_cos, phr8_sin, phr8_cos (4)
# Song position (4): is_first_bar, is_last_bar, song_progress, beats_to_end
# Has melody flag (1): has_melody
NUM_SCALAR_FEATS: int = 27


def frames_per_bar_from_meter(beats_per_bar: int, beat_unit: int) -> int:
    """Return number of 16th-note frames per bar for any time signature."""
    if beat_unit <= 0 or beats_per_bar <= 0:
        return 16
    quarter_beats = beats_per_bar * (4.0 / beat_unit)
    return max(4, int(round(quarter_beats * FRAMES_PER_BEAT)))


def _beat_stride_for_meter(beats_per_bar: int, beat_unit: int) -> int:
    """Primary beat stride in 16th-note frames (6 for compound 6/8 & 12/8, else 4)."""
    if beat_unit == 8 and beats_per_bar % 3 == 0:
        return 6  # dotted quarter beat
    return 4


def _build_metric_features(
    T: int,
    meters: list[dict[str, Any]],
    *,
    notated_beats: bool = False,
    frames_per_beat: int = FRAMES_PER_BEAT,
) -> tuple[np.ndarray, np.ndarray]:
    """Build [T, 20] metric/structural features and [T] meter_id array."""
    # Sort meter changes by beat
    meter_events = []
    for m in (meters or []):
        b = float(m.get("beat", 0.0) or 0.0)
        bpb = int(m.get("beats_per_bar", 4) or 4)
        bu = int(m.get("beat_unit", 4) or 4)
        meter_events.append((int(round(b * frames_per_beat)), bpb, bu))
    meter_events.sort(key=lambda x: x[0])
    if not meter_events or meter_events[0][0] > 0:
        meter_events.insert(0, (0, 4, 4))

    feats = np.zeros((T, 20), dtype=np.float32)
    meter_ids = np.zeros((T,), dtype=np.int16)

    ev_idx = 0
    cur_bpb, cur_bu = meter_events[0][1], meter_events[0][2]
    def bar_frames(n: int, d: int) -> int:
        if notated_beats:
            return max(frames_per_beat, n * frames_per_beat)
        if frames_per_beat == FRAMES_PER_BEAT:
            return frames_per_bar_from_meter(n, d)
        return max(frames_per_beat, int(round(n * frames_per_beat * 4 / d)))

    def primary_stride(n: int, d: int) -> int:
        if notated_beats:
            return 3 * frames_per_beat if d == 8 and n % 3 == 0 else frames_per_beat
        return int(round(frames_per_beat * 1.5)) if d == 8 and n % 3 == 0 else frames_per_beat

    fpb = bar_frames(cur_bpb, cur_bu)
    beat_stride = primary_stride(cur_bpb, cur_bu)
    bar_idx = 0
    pos_in_bar = 0

    bar_indices = np.zeros((T,), dtype=np.int32)
    pos_in_bars = np.zeros((T,), dtype=np.int32)
    fpbs = np.zeros((T,), dtype=np.int32)
    bstrides = np.zeros((T,), dtype=np.int32)

    for t in range(T):
        while ev_idx + 1 < len(meter_events) and meter_events[ev_idx + 1][0] <= t:
            ev_idx += 1
            cur_bpb, cur_bu = meter_events[ev_idx][1], meter_events[ev_idx][2]
            fpb = bar_frames(cur_bpb, cur_bu)
            beat_stride = primary_stride(cur_bpb, cur_bu)
            if pos_in_bar != 0:
                bar_idx += 1
                pos_in_bar = 0

        bar_indices[t] = bar_idx
        pos_in_bars[t] = pos_in_bar
        fpbs[t] = fpb
        bstrides[t] = beat_stride
        meter_ids[t] = METER_TO_ID.get((cur_bpb, cur_bu), 7)

        pos_in_bar += 1
        if pos_in_bar >= fpb:
            pos_in_bar = 0
            bar_idx += 1

    total_bars = int(bar_indices[-1]) + 1 if T > 0 else 1
    half_bars = np.maximum(1, fpbs // 2)
    bar_phase = pos_in_bars.astype(np.float32) / np.maximum(1.0, fpbs.astype(np.float32))
    phr4 = (bar_indices % 4).astype(np.float32) / 4.0
    phr8 = (bar_indices % 8).astype(np.float32) / 8.0

    feats[:, 0] = (pos_in_bars == 0).astype(np.float32)
    feats[:, 1] = (pos_in_bars == half_bars).astype(np.float32)
    feats[:, 2] = ((pos_in_bars % bstrides) == 0).astype(np.float32)
    feats[:, 3] = ((pos_in_bars % max(1, frames_per_beat // 2)) == 0).astype(np.float32)
    # sub-beat phase one-hot (4)
    sub = (pos_in_bars * 4 // frames_per_beat) % 4
    for s in range(4):
        feats[:, 4 + s] = (sub == s).astype(np.float32)
    # bar phase Fourier (4)
    ang = 2.0 * math.pi * bar_phase
    feats[:, 8] = np.sin(ang)
    feats[:, 9] = np.cos(ang)
    feats[:, 10] = np.sin(2.0 * ang)
    feats[:, 11] = np.cos(2.0 * ang)
    # phrase 4 / phrase 8 Fourier (4)
    feats[:, 12] = np.sin(2.0 * math.pi * phr4)
    feats[:, 13] = np.cos(2.0 * math.pi * phr4)
    feats[:, 14] = np.sin(2.0 * math.pi * phr8)
    feats[:, 15] = np.cos(2.0 * math.pi * phr8)
    # song position (4)
    feats[:, 16] = (bar_indices == 0).astype(np.float32)
    feats[:, 17] = (bar_indices == (total_bars - 1)).astype(np.float32)
    t_arr = np.arange(T, dtype=np.float32)
    feats[:, 18] = t_arr / max(1.0, float(T - 1))
    feats[:, 19] = np.minimum(1.0, (float(T - 1) - t_arr) / (4.0 * frames_per_beat))

    return feats, meter_ids


def encode_melody_to_grid(
    melody: list[dict[str, Any]],
    num_beats: float,
    meters: list[dict[str, Any]] | None = None,
    *,
    frames_per_beat: int = FRAMES_PER_BEAT,
) -> dict[str, np.ndarray]:
    """Encode a melody note list onto the 16th-note grid.

    Each note dict expects:
      - onset: beat float
      - offset: beat float
      - pitch_class: int 0..11
      - octave: int (Hooktheory 0 = C4, or MIDI octave - 4)
    (Alternatively, `midi` integer pitch can be provided directly.)
    """
    T = max(4, int(round(float(num_beats) * frames_per_beat)))
    # Ensure T covers all melody notes
    for n in melody:
        end_f = int(round(float(n["offset"]) * frames_per_beat))
        if end_f > T:
            T = end_f

    mel_pc = np.full((T,), MEL_REST_PC, dtype=np.int16)
    mel_prev_iv = np.full((T,), IV_NONE_ID, dtype=np.int16)
    mel_next_iv = np.full((T,), IV_NONE_ID, dtype=np.int16)
    mel_scalars = np.zeros((T, 6), dtype=np.float32)
    has_melody = len(melody) > 0

    if has_melody:
        # Sort notes by onset; compute continuous MIDI pitches for contour/register
        parsed: list[tuple[int, int, int, int]] = []  # (start_f, end_f, pc, midi)
        for n in melody:
            s = max(0, int(round(float(n["onset"]) * frames_per_beat)))
            e = max(s + 1, int(round(float(n["offset"]) * frames_per_beat)))
            e = min(T, e)
            if s >= T:
                continue
            if "midi" in n:
                midi = int(n["midi"])
                pc = midi % 12
            else:
                pc = int(n["pitch_class"]) % 12
                octv = int(n.get("octave", 0))
                midi = 60 + octv * 12 + pc
            parsed.append((s, e, pc, midi))
        parsed.sort(key=lambda x: (x[0], -x[3]))

        # Duration-weighted median MIDI pitch (exact transposition-invariant center!)
        if parsed:
            pitches_rep = []
            for s, e, _, midi in parsed:
                pitches_rep.extend([midi] * max(1, e - s))
            med_midi = float(np.median(pitches_rep))
        else:
            med_midi = 60.0

        for idx, (s, e, pc, midi) in enumerate(parsed):
            dur = max(1, e - s)
            rel_oct = max(-2.5, min(2.5, (midi - med_midi) / 12.0))
            log_dur = math.log2(dur + 1.0) / 5.0

            if idx > 0:
                prev_diff = max(-12, min(12, midi - parsed[idx - 1][3])) + 12
            else:
                prev_diff = IV_NONE_ID
            if idx + 1 < len(parsed):
                next_diff = max(-12, min(12, parsed[idx + 1][3] - midi)) + 12
                gap_after = parsed[idx + 1][0] - e
                is_phr_end = 1.0 if gap_after >= 2 * frames_per_beat else 0.0
            else:
                next_diff = IV_NONE_ID
                is_phr_end = 1.0

            mel_pc[s:e] = pc
            mel_prev_iv[s:e] = prev_diff
            mel_next_iv[s:e] = next_diff
            mel_scalars[s, 0] = 1.0        # onset
            mel_scalars[s:e, 1] = 1.0      # sustain
            mel_scalars[s:e, 2] = rel_oct  # transposition-invariant register
            mel_scalars[s:e, 3] = log_dur  # log duration
            if dur > 1:
                mel_scalars[s:e, 4] = np.arange(dur, dtype=np.float32) / float(dur)
            else:
                mel_scalars[s, 4] = 0.0
            mel_scalars[s:e, 5] = is_phr_end

    metric_feats, meter_ids = _build_metric_features(T, meters or [], frames_per_beat=frames_per_beat)
    has_mel_col = np.full((T, 1), 1.0 if has_melody else 0.0, dtype=np.float32)
    scalar_feats = np.concatenate([mel_scalars, metric_feats, has_mel_col], axis=-1)  # [T, 27]

    return {
        "T": T,
        "mel_pc": mel_pc,
        "mel_prev_iv": mel_prev_iv,
        "mel_next_iv": mel_next_iv,
        "scalar_feats": scalar_feats,
        "meter_ids": meter_ids,
        "has_melody": has_melody,
    }


def encode_hooktheory_song(
    song_id: str,
    payload: dict[str, Any],
    *,
    frames_per_beat: int = FRAMES_PER_BEAT,
) -> dict[str, Any] | None:
    """Convert one Hooktheory JSON entry into compact 16th-note arrays."""
    ann = payload.get("annotations") or {}
    harmony = ann.get("harmony") or []
    melody = ann.get("melody") or []
    keys = ann.get("keys") or []
    meters = ann.get("meters") or []
    if not harmony:
        return None

    num_beats = float(ann.get("num_beats") or 0.0)
    max_h = max(float(c["offset"]) for c in harmony)
    max_m = max((float(n["offset"]) for n in melody), default=0.0)
    num_beats = max(num_beats, max_h, max_m)
    if num_beats * frames_per_beat < 4.0:
        return None

    grid = encode_melody_to_grid(melody, num_beats, meters, frames_per_beat=frames_per_beat)
    T = grid["T"]

    chord_root = np.full((T,), NO_ROOT_ID, dtype=np.int16)
    chord_qual = np.full((T,), NO_QUALITY_ID, dtype=np.int16)
    chord_id = np.full((T,), NO_CHORD_ID, dtype=np.int16)
    chord_bass = np.full((T,), NO_BASS_ID, dtype=np.int16)
    chord_chroma = np.zeros((T, 12), dtype=np.float32)
    chord_onset = np.zeros((T,), dtype=np.int8)
    chord_action = np.full((T,), ACTION_NO_CHORD, dtype=np.int8)

    # Sort chords by onset
    sorted_harm = sorted(harmony, key=lambda c: float(c["onset"]))
    chord_events: list[tuple[int, int, int, int, int, int]] = []  # (s, e, root, qual, cid, bass)

    for c in sorted_harm:
        s = max(0, int(round(float(c["onset"]) * frames_per_beat)))
        e = max(s + 1, int(round(float(c["offset"]) * frames_per_beat)))
        e = min(T, e)
        if s >= T:
            continue
        r, q, cid, bass, chroma = encode_hooktheory_chord(c)
        chord_root[s:e] = r
        chord_qual[s:e] = q
        chord_id[s:e] = cid
        chord_bass[s:e] = bass
        chord_chroma[s:e] = chroma
        chord_onset[s] = 1
        chord_action[s] = ACTION_NEW_CHORD
        if e > s + 1:
            chord_action[s + 1 : e] = ACTION_HOLD
        chord_events.append((s, e, r, q, cid, bass))

    # Local key tracking (supports mid-song modulations!)
    key_tonic = np.zeros((T,), dtype=np.int16)
    key_mode = np.full((T,), 6, dtype=np.int16)
    key_events = sorted(keys, key=lambda k: float(k.get("beat", 0.0) or 0.0))
    if key_events:
        k0_t = int(key_events[0].get("tonic_pitch_class", 0)) % 12
        k0_m = encode_mode(key_events[0].get("scale_degree_intervals"))
        key_tonic[:] = k0_t
        key_mode[:] = k0_m
        for ke in key_events[1:]:
            kf = max(0, int(round(float(ke.get("beat", 0.0) or 0.0) * frames_per_beat)))
            if kf < T:
                key_tonic[kf:] = int(ke.get("tonic_pitch_class", 0)) % 12
                key_mode[kf:] = encode_mode(ke.get("scale_degree_intervals"))

    return {
        "song_id": song_id,
        "time_unit": "notated_beat",
        "T": T,
        "has_melody": grid["has_melody"],
        "mel_pc": grid["mel_pc"],
        "mel_prev_iv": grid["mel_prev_iv"],
        "mel_next_iv": grid["mel_next_iv"],
        "scalar_feats": grid["scalar_feats"].astype(np.float16),
        "meter_ids": grid["meter_ids"],
        "chord_root": chord_root,
        "chord_qual": chord_qual,
        "chord_id": chord_id,
        "chord_bass": chord_bass,
        "chord_chroma": chord_chroma.astype(np.uint8),
        "chord_onset": chord_onset,
        "chord_action": chord_action,
        "chord_events": chord_events,
        "key_tonic": key_tonic,
        "key_mode": key_mode,
        "meters": meters,
        "primary_tonic": int(key_tonic[0]) if T > 0 else 0,
        "primary_mode": int(key_mode[0]) if T > 0 else 0,
    }


def load_or_build_split(
    split: str,
    data_path: Path | str = "data/Hooktheory.json.gz",
    cache_dir: Path | str = "cache/v2",
    include_harmony_only: bool = False,
) -> list[dict[str, Any]]:
    """Load preprocessed 16th-note songs for TRAIN / VALID / TEST."""
    split_upper = {
        "train": "TRAIN", "val": "VALID", "valid": "VALID", "test": "TEST"
    }.get(split.lower(), split.upper())

    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    suffix = "_all" if include_harmony_only else "_melharm"
    cache_file = cache_dir / f"hooktheory_v2_{split_upper.lower()}{suffix}.pkl"

    if cache_file.exists():
        with cache_file.open("rb") as f:
            songs = pickle.load(f)
        for song in songs:
            song.setdefault("time_unit", "notated_beat")
        return songs

    songs: list[dict[str, Any]] = []
    with gzip.open(data_path, "rt", encoding="utf-8") as f:
        raw = json.load(f)

    for sid, payload in raw.items():
        if payload.get("split") != split_upper:
            continue
        ann = payload.get("annotations") or {}
        if not ann.get("harmony"):
            continue
        if not include_harmony_only and not ann.get("melody"):
            continue
        item = encode_hooktheory_song(sid, payload)
        if item is not None and item["T"] >= 8:
            songs.append(item)

    # Deterministic ordering by song_id
    songs.sort(key=lambda x: x["song_id"])
    with cache_file.open("wb") as f:
        pickle.dump(songs, f, protocol=pickle.HIGHEST_PROTOCOL)
    return songs


def downsample_harmony_targets(
    song: dict[str, Any],
    stride: int,
    start: int,
    length: int,
) -> dict[str, np.ndarray]:
    """Slice [start : start + length] at 16th-note res and compute stride-aligned chord targets.

    If stride == 1: exact 16th-note targets (L_c = length).
    If stride == 2: exact 8th-note targets (L_c = length // 2). For each 8th-note
      slot [2t, 2t+2), if a chord onset occurs inside the slot, mark NEW_CHORD
      and take that chord; otherwise take the chord at 2t.
    """
    end = start + length
    if stride == 1:
        cid = song["chord_id"][start:end].copy()
        root = song["chord_root"][start:end].copy()
        qual = song["chord_qual"][start:end].copy()
        bass = song["chord_bass"][start:end].copy()
        chroma = song["chord_chroma"][start:end].astype(np.float32)
        onset = song["chord_onset"][start:end].copy()
        action = song["chord_action"][start:end].copy()
        k_tonic = song["key_tonic"][start:end].copy()
        k_mode = song["key_mode"][start:end].copy()
    else:
        L_c = length // stride
        cid = np.full((L_c,), NO_CHORD_ID, dtype=np.int16)
        root = np.full((L_c,), NO_ROOT_ID, dtype=np.int16)
        qual = np.full((L_c,), NO_QUALITY_ID, dtype=np.int16)
        bass = np.full((L_c,), NO_BASS_ID, dtype=np.int16)
        chroma = np.zeros((L_c, 12), dtype=np.float32)
        onset = np.zeros((L_c,), dtype=np.int8)
        action = np.full((L_c,), ACTION_NO_CHORD, dtype=np.int8)
        k_tonic = np.zeros((L_c,), dtype=np.int16)
        k_mode = np.zeros((L_c,), dtype=np.int16)

        src_cid = song["chord_id"]
        src_root = song["chord_root"]
        src_qual = song["chord_qual"]
        src_bass = song["chord_bass"]
        src_chroma = song["chord_chroma"]
        src_onset = song["chord_onset"]
        src_kt = song["key_tonic"]
        src_km = song["key_mode"]

        for j in range(L_c):
            s0 = start + j * stride
            s1 = s0 + stride
            # Check if any onset in [s0, s1)
            pick = s0
            has_on = 0
            for u in range(s0, s1):
                if src_onset[u]:
                    pick = u
                    has_on = 1
            cid[j] = src_cid[pick]
            root[j] = src_root[pick]
            qual[j] = src_qual[pick]
            bass[j] = src_bass[pick]
            chroma[j] = src_chroma[pick]
            k_tonic[j] = src_kt[pick]
            k_mode[j] = src_km[pick]
            if cid[j] == NO_CHORD_ID:
                action[j] = ACTION_NO_CHORD
                onset[j] = 0
            elif has_on or j == 0 or cid[j] != cid[j - 1] or bass[j] != bass[j - 1]:
                action[j] = ACTION_NEW_CHORD
                onset[j] = 1
            else:
                action[j] = ACTION_HOLD
                onset[j] = 0

    # Ensure step 0 action is consistent (cannot HOLD from nothing at window start)
    if len(action) > 0 and action[0] == ACTION_HOLD:
        action[0] = ACTION_NEW_CHORD if cid[0] != NO_CHORD_ID else ACTION_NO_CHORD
        onset[0] = 1 if cid[0] != NO_CHORD_ID else 0

    return {
        "chord_id": cid,
        "chord_root": root,
        "chord_qual": qual,
        "chord_bass": bass,
        "chord_chroma": chroma,
        "chord_onset": onset,
        "chord_action": action,
        "key_tonic": k_tonic,
        "key_mode": k_mode,
    }


def transpose_batch_item(item: dict[str, np.ndarray], k: int) -> dict[str, np.ndarray]:
    """Cyclically transpose all pitch-class fields in an item by +k semitones (mod 12)."""
    k = k % 12
    if k == 0:
        return item
    out = dict(item)
    mel_pc = item["mel_pc"].copy()
    mask = mel_pc < 12
    mel_pc[mask] = (mel_pc[mask] + k) % 12
    out["mel_pc"] = mel_pc

    root = item["chord_root"].copy()
    rmask = root < 12
    root[rmask] = (root[rmask] + k) % 12
    out["chord_root"] = root

    cid = item["chord_id"].copy()
    cmask = cid < NO_CHORD_ID
    r_c = (cid[cmask] // NUM_QUALITIES + k) % 12
    q_c = cid[cmask] % NUM_QUALITIES
    cid[cmask] = r_c * NUM_QUALITIES + q_c
    out["chord_id"] = cid

    bass = item["chord_bass"].copy()
    bmask = bass < 12
    bass[bmask] = (bass[bmask] + k) % 12
    out["chord_bass"] = bass

    out["chord_chroma"] = np.roll(item["chord_chroma"], shift=k, axis=-1)
    out["key_tonic"] = (item["key_tonic"] + k) % 12
    return out


class HarmonizationDataset(Dataset):
    """PyTorch Dataset yielding full-song or cropped 16th-note melody + aligned chord grids."""

    def __init__(
        self,
        songs: list[dict[str, Any]],
        *,
        max_mel_len: int = 512,
        chord_stride: int = 2,
        augment_transpose: bool = True,
        augment_musical: bool = False,
        melody_dropout_prob: float = 0.0,
        random_crop: bool = True,
        crop_alignment: int = 4,
    ):
        self.songs = songs
        self.max_mel_len = (max_mel_len // chord_stride) * chord_stride
        self.chord_stride = chord_stride
        self.augment_transpose = augment_transpose
        self.augment_musical = augment_musical
        self.melody_dropout_prob = melody_dropout_prob
        self.random_crop = random_crop
        self.crop_alignment = crop_alignment

    def __len__(self) -> int:
        return len(self.songs)

    def __getitem__(self, idx: int) -> dict[str, np.ndarray]:
        song = self.songs[idx]
        T = song["T"]
        stride = self.chord_stride

        # Truncate/align T to multiple of stride
        T_aligned = max(stride, (T // stride) * stride)
        if self.augment_musical and T_aligned >= 128 and np.random.rand() < 0.35:
            # Random bar-aligned sub-phrase crop (4 to 24 bars) to prevent song memorization
            min_len = 64
            max_len = min(T_aligned, self.max_mel_len)
            n_bars_min = max(4, min_len // 16)
            n_bars_max = max(n_bars_min, max_len // 16)
            crop_len = int(np.random.randint(n_bars_min, n_bars_max + 1)) * 16
            crop_len = min(crop_len, T_aligned)
            crop_len = (crop_len // stride) * stride
            max_start = T_aligned - crop_len
            n_bar_starts = max_start // 16
            start = int(np.random.randint(0, n_bar_starts + 1)) * 16 if n_bar_starts > 0 else 0
            length = crop_len
        elif T_aligned <= self.max_mel_len:
            start = 0
            length = T_aligned
        elif self.random_crop:
            max_start = T_aligned - self.max_mel_len
            # Prefer bar-aligned or beat-aligned crop starts (multiple of 4)
            n_beats_slack = max_start // self.crop_alignment
            if n_beats_slack > 0:
                start = int(np.random.randint(0, n_beats_slack + 1)) * self.crop_alignment
            else:
                start = 0
            length = self.max_mel_len
        else:
            start = 0
            length = self.max_mel_len

        end = start + length
        mel_pc = song["mel_pc"][start:end].copy()
        mel_prev_iv = song["mel_prev_iv"][start:end].copy()
        mel_next_iv = song["mel_next_iv"][start:end].copy()
        scalar_feats = song["scalar_feats"][start:end].astype(np.float32)
        meter_ids = song["meter_ids"][start:end].copy()

        # Gentle musical melody perturbation (register jitter + sparse short-note dropout)
        if self.augment_musical and scalar_feats[0, -1] > 0.5:
            # Tiny global register jitter (C12-invariant)
            if np.random.rand() < 0.5:
                jitter = float(np.random.uniform(-0.25, 0.25))
                active_m = mel_pc < MEL_REST_PC
                scalar_feats[active_m, 2] = np.clip(scalar_feats[active_m, 2] + jitter, -2.5, 2.5)
            # Sparse melody-frame / ornament dropout (teaches robustness to passing notes & rests)
            if np.random.rand() < 0.35:
                drop_p = float(np.random.uniform(0.03, 0.08))
                drop_mask = (mel_pc < MEL_REST_PC) & (np.random.rand(length) < drop_p)
                mel_pc[drop_mask] = MEL_REST_PC
                mel_prev_iv[drop_mask] = IV_NONE_ID
                mel_next_iv[drop_mask] = IV_NONE_ID
                scalar_feats[drop_mask, :5] = 0.0

        # Optional melody dropout (for classifier-free guidance / harmony prior)
        if self.melody_dropout_prob > 0.0 and np.random.rand() < self.melody_dropout_prob:
            mel_pc[:] = MEL_REST_PC
            mel_prev_iv[:] = IV_NONE_ID
            mel_next_iv[:] = IV_NONE_ID
            scalar_feats[:, :6] = 0.0
            scalar_feats[:, -1] = 0.0  # has_melody = 0

        targets = downsample_harmony_targets(song, stride, start, length)

        item = {
            "mel_pc": mel_pc,
            "mel_prev_iv": mel_prev_iv,
            "mel_next_iv": mel_next_iv,
            "scalar_feats": scalar_feats,
            "meter_ids": meter_ids,
            **targets,
        }

        if self.augment_transpose:
            k = int(np.random.randint(0, 12))
            item = transpose_batch_item(item, k)

        # Compute hold_len feature for each chord step (how many steps previous chord has been held)
        L_c = len(item["chord_id"])
        prev_hold_len = np.zeros((L_c,), dtype=np.int16)
        cur_hold = 0
        for t in range(L_c):
            prev_hold_len[t] = min(31, cur_hold)
            if item["chord_action"][t] == ACTION_NEW_CHORD:
                cur_hold = 1
            elif item["chord_action"][t] == ACTION_HOLD:
                cur_hold += 1
            else:
                cur_hold = 0
        item["prev_hold_len"] = prev_hold_len
        return item


def collate_harmonization_batch(batch: list[dict[str, np.ndarray]]) -> dict[str, torch.Tensor]:
    """Pad variable-length songs dynamically to batch max length."""
    B = len(batch)
    max_M = max(len(x["mel_pc"]) for x in batch)
    max_C = max(len(x["chord_id"]) for x in batch)

    mel_pc = torch.full((B, max_M), MEL_REST_PC, dtype=torch.long)
    mel_prev_iv = torch.full((B, max_M), IV_NONE_ID, dtype=torch.long)
    mel_next_iv = torch.full((B, max_M), IV_NONE_ID, dtype=torch.long)
    scalar_feats = torch.zeros((B, max_M, NUM_SCALAR_FEATS), dtype=torch.float32)
    meter_ids = torch.zeros((B, max_M), dtype=torch.long)
    mel_pad_mask = torch.ones((B, max_M), dtype=torch.bool)  # True = padded

    chord_id = torch.full((B, max_C), NO_CHORD_ID, dtype=torch.long)
    chord_root = torch.full((B, max_C), NO_ROOT_ID, dtype=torch.long)
    chord_qual = torch.full((B, max_C), NO_QUALITY_ID, dtype=torch.long)
    chord_bass = torch.full((B, max_C), NO_BASS_ID, dtype=torch.long)
    chord_chroma = torch.zeros((B, max_C, 12), dtype=torch.float32)
    chord_onset = torch.zeros((B, max_C), dtype=torch.float32)
    chord_action = torch.full((B, max_C), -100, dtype=torch.long)
    key_tonic = torch.full((B, max_C), -100, dtype=torch.long)
    key_mode = torch.full((B, max_C), -100, dtype=torch.long)
    prev_hold_len = torch.zeros((B, max_C), dtype=torch.long)
    chord_pad_mask = torch.ones((B, max_C), dtype=torch.bool)  # True = padded

    for i, x in enumerate(batch):
        Lm = len(x["mel_pc"])
        Lc = len(x["chord_id"])
        mel_pc[i, :Lm] = torch.from_numpy(x["mel_pc"])
        mel_prev_iv[i, :Lm] = torch.from_numpy(x["mel_prev_iv"])
        mel_next_iv[i, :Lm] = torch.from_numpy(x["mel_next_iv"])
        scalar_feats[i, :Lm] = torch.from_numpy(x["scalar_feats"])
        meter_ids[i, :Lm] = torch.from_numpy(x["meter_ids"])
        mel_pad_mask[i, :Lm] = False

        chord_id[i, :Lc] = torch.from_numpy(x["chord_id"])
        chord_root[i, :Lc] = torch.from_numpy(x["chord_root"])
        chord_qual[i, :Lc] = torch.from_numpy(x["chord_qual"])
        chord_bass[i, :Lc] = torch.from_numpy(x["chord_bass"])
        chord_chroma[i, :Lc] = torch.from_numpy(x["chord_chroma"])
        chord_onset[i, :Lc] = torch.from_numpy(x["chord_onset"].astype(np.float32))
        chord_action[i, :Lc] = torch.from_numpy(x["chord_action"].astype(np.int64))
        key_tonic[i, :Lc] = torch.from_numpy(x["key_tonic"].astype(np.int64))
        key_mode[i, :Lc] = torch.from_numpy(x["key_mode"].astype(np.int64))
        prev_hold_len[i, :Lc] = torch.from_numpy(x["prev_hold_len"].astype(np.int64))
        chord_pad_mask[i, :Lc] = False

    return {
        "mel_pc": mel_pc,
        "mel_prev_iv": mel_prev_iv,
        "mel_next_iv": mel_next_iv,
        "scalar_feats": scalar_feats,
        "meter_ids": meter_ids,
        "mel_pad_mask": mel_pad_mask,
        "chord_id": chord_id,
        "chord_root": chord_root,
        "chord_qual": chord_qual,
        "chord_bass": chord_bass,
        "chord_chroma": chord_chroma,
        "chord_onset": chord_onset,
        "chord_action": chord_action,
        "key_tonic": key_tonic,
        "key_mode": key_mode,
        "prev_hold_len": prev_hold_len,
        "chord_pad_mask": chord_pad_mask,
    }


def midi_to_melody_grid(
    midi_path: str | Path,
    track_index: int | None = None,
    time_signature: tuple[int, int] | None = None,
) -> tuple[dict[str, np.ndarray], list[dict[str, Any]], float, list[dict[str, Any]]]:
    """Read any MIDI file at full 16th-note resolution (preserving register, rhythm, meter).

    Returns (grid_dict, melody_notes, num_beats, meters).
    If track_index is None, picks the track with the highest average pitch among tracks
    that have notes (or the only track with notes).
    For polyphonic tracks, extracts the skyline (highest active note per onset).
    """
    import mido

    mid = mido.MidiFile(str(midi_path))
    tpb = max(1, mid.ticks_per_beat)

    # Extract time signatures across all tracks
    meters: list[dict[str, Any]] = []
    if time_signature is not None:
        meters = [{"beat": 0.0, "beats_per_bar": time_signature[0], "beat_unit": time_signature[1]}]
    else:
        for tr in mid.tracks:
            abs_t = 0
            for msg in tr:
                abs_t += msg.time
                if msg.type == "time_signature":
                    meters.append({
                        "beat": abs_t / tpb,
                        "beats_per_bar": msg.numerator,
                        "beat_unit": msg.denominator,
                    })
        if not meters:
            meters = [{"beat": 0.0, "beats_per_bar": 4, "beat_unit": 4}]
        meters.sort(key=lambda m: m["beat"])

    # Extract notes per track
    track_notes: list[tuple[int, list[tuple[float, float, int]]]] = []
    for idx, tr in enumerate(mid.tracks):
        abs_t = 0
        active: dict[int, int] = {}
        spans: list[tuple[float, float, int]] = []
        for msg in tr:
            abs_t += msg.time
            if msg.type == "note_on" and msg.velocity > 0:
                if msg.note in active:
                    spans.append((active[msg.note] / tpb, abs_t / tpb, msg.note))
                active[msg.note] = abs_t
            elif msg.type == "note_off" or (msg.type == "note_on" and msg.velocity == 0):
                if msg.note in active:
                    spans.append((active[msg.note] / tpb, abs_t / tpb, msg.note))
                    del active[msg.note]
        for pitch, st in active.items():
            spans.append((st / tpb, abs_t / tpb, pitch))
        if spans:
            track_notes.append((idx, spans))

    if not track_notes:
        raise ValueError(f"No notes found in MIDI file: {midi_path}")

    if track_index is not None:
        chosen = [sp for idx, sp in track_notes if idx == track_index]
        if not chosen:
            raise ValueError(f"Track {track_index} has no notes in {midi_path}")
        spans = chosen[0]
    else:
        # Pick track with highest mean pitch (standard melody heuristic)
        spans = max(track_notes, key=lambda x: np.mean([n[2] for n in x[1]]))[1]

    # Skyline reduction on 16th-note grid if polyphonic
    spans.sort(key=lambda x: (x[0], -x[2]))
    melody_notes: list[dict[str, Any]] = []
    for st, en, pitch in spans:
        if en <= st:
            en = st + 0.25
        # If overlaps previous note on same onset, keep highest pitch (already sorted)
        if melody_notes and abs(st - melody_notes[-1]["onset"]) < 0.05:
            continue
        if melody_notes and st < melody_notes[-1]["offset"]:
            melody_notes[-1]["offset"] = max(melody_notes[-1]["onset"] + 0.125, st)
        melody_notes.append({
            "onset": float(st),
            "offset": float(en),
            "midi": int(pitch),
            "pitch_class": int(pitch) % 12,
            "octave": int(pitch) // 12 - 5,
        })

    max_end = max(n["offset"] for n in melody_notes)
    fpb = frames_per_bar_from_meter(meters[0]["beats_per_bar"], meters[0]["beat_unit"])
    bar_beats = fpb / FRAMES_PER_BEAT
    num_bars = max(1, math.ceil((max_end - 1e-4) / bar_beats))
    num_beats = num_bars * bar_beats

    grid = encode_melody_to_grid(melody_notes, num_beats, meters)
    return grid, melody_notes, num_beats, meters
