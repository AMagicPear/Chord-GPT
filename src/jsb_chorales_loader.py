"""JSB Chorales dataset loader (Bach 4-voice, 16th-note resolution).

Source: czhuang/JSB-Chorales-dataset (Boulanger-Lewandowski split).
File: data/jsb_chorales/Jsb16thSeparated.json

Each chorale is a list of 4-tuples [S, A, T, B] of MIDI pitches (one per
16th-note frame). -1 marks a silence for that voice at that frame.

Outputs a dict in the SAME format as `load_full_annotations()` from
`src.dataset`, so the existing `build_melody_dataset()` pipeline works
on JSB with no further changes:

    {
        song_id: {
            "melody": [{"onset": ..., "offset": ..., "octave": ...,
                        "pitch_class": ...}, ...],
            "harmony": [{"onset": ..., "offset": ...,
                         "root_pitch_class": ..., "root_position_intervals": [...],
                         "inversion": ...}, ...],
            "num_beats": int,
            "tonic_pitch_class": int,
            "scale_degree_intervals": [...],
            "beats_per_bar": 4,
            "beat_unit": 4,
        }
    }

This means:
- melody notes are extracted from the soprano voice
- chords are extracted per BEAT (every 4 16th-note frames) by template
  matching against the 4-voice pitch-class set
- tonic is detected from the full SATB pitch distribution using the
  Krumhansl-Schmuckler algorithm in `src.key_detector`

The 16th-note resolution of the JSB file matches our Hooktheory grid
(FRAMES_PER_BEAT = 4), so a "beat" is exactly 4 JSB timesteps.
"""

from __future__ import annotations

import gzip
import json
import pickle
from collections import Counter
from pathlib import Path
from typing import Iterable

from .key_detector import detect_key


# ---------------------------------------------------------------------------
# Constants matching the rest of the codebase
# ---------------------------------------------------------------------------
JSB_DEFAULT_PATH = Path("data/jsb_chorales/Jsb16thSeparated.json")
JSB_OUTPUT_DIR = Path("data/jsb_chorales")

FRAMES_PER_BEAT = 4  # 16th-note grid (JSB resolution == Hooktheory resolution)
BEATS_PER_BAR = 4    # JSB chorales are all 4/4 in the BL split
BEAT_UNIT = 4


# ---------------------------------------------------------------------------
# Chord template matching
# ---------------------------------------------------------------------------
# 10 chord quality templates stored as CUMULATIVE semitone offsets from
# the root (e.g. major triad → (4, 7)). We use the cumulative form for
# template matching against pitch-class sets, then convert to gaps
# (Hooktheory's `root_position_intervals` format) before emitting the
# chord dict.
_CHORD_TEMPLATES_CUMULATIVE: list[tuple[tuple[int, ...], str]] = [
    ((4, 7), "major"),
    ((3, 7), "minor"),
    ((4, 7, 10), "dom7"),
    ((4, 7, 11), "maj7"),
    ((3, 7, 10), "min7"),
    ((3, 6), "dim"),
    ((3, 6, 9), "dim7"),
    ((4, 8), "aug"),
    ((2, 7), "sus2"),
    ((5, 7), "sus4"),
]


def _cumulative_to_gaps(cumulative: tuple[int, ...]) -> list[int]:
    """Convert cumulative semitone offsets to gaps between consecutive notes.

    Example: (4, 7, 10) → [4, 3, 3]
    """
    if not cumulative:
        return []
    gaps = [cumulative[0]]
    for i in range(1, len(cumulative)):
        gaps.append(cumulative[i] - cumulative[i - 1])
    return gaps


def _score_chord(pcs: frozenset[int], root: int,
                 intervals: tuple[int, ...]) -> tuple[int, int, int]:
    """Score a chord hypothesis against the active pitch-class set.

    Returns (matched, missing, bass_bonus):
        matched: how many of pcs are in the chord template
        missing: how many template notes are NOT in pcs (penalty)
        bass_bonus: 1 if bass note == root, else 0
    """
    template = frozenset((root + iv) % 12 for iv in (0,) + intervals)
    matched = len(pcs & template)
    missing = len(template - pcs)
    return matched, missing, 0  # bass bonus is added separately by caller


def extract_chord_at_frame(voices: tuple[int, int, int, int]) -> dict | None:
    """Extract a chord dict from one 16th-note frame's SATB pitches.

    voices: (S, A, T, B) MIDI pitches. -1 means silence for that voice.

    Returns a Hooktheory-style chord dict:
        {"root_pitch_class", "root_position_intervals", "inversion"}

    Returns None if fewer than 2 voices are active (can't form a chord).
    """
    s, a, t, b = voices
    active = [v for v in (s, a, t, b) if v >= 0]
    if len(active) < 2:
        return None
    pcs = frozenset(v % 12 for v in active)
    # Bass is the lowest sounding voice (treat missing voices as still
    # leaving the remaining lowest as bass).
    bass = min(active) % 12

    best_score = (-100, -100)   # (matched, -missing) lexicographic
    best: dict | None = None

    # Try each candidate root from the active pitch classes.
    # Order: bass first (most likely root), then other pcs.
    candidates = [bass] + [pc for pc in pcs if pc != bass]

    for root in candidates:
        for cumulative_intervals, _qname in _CHORD_TEMPLATES_CUMULATIVE:
            matched, missing, _ = _score_chord(pcs, root, cumulative_intervals)
            # Primary: number of voices matched (more is better)
            # Secondary: how complete the template is (fewer missing is better)
            score = (matched, -missing)
            # Bass bonus: prefer root position (bass = root)
            if root == bass:
                score = (score[0] + 0.5, score[1])
            if score > best_score:
                best_score = score
                best = {
                    "root_pitch_class": root,
                    # Hooktheory format: GAPS between consecutive chord notes
                    "root_position_intervals": _cumulative_to_gaps(cumulative_intervals),
                    "inversion": 0,
                }

    # Fallback: if no template matched at all (degenerate input),
    # treat bass as a single-note "other" chord. This shouldn't happen
    # for real Bach chorales.
    if best is None:
        best = {
            "root_pitch_class": bass,
            "root_position_intervals": [],
            "inversion": 0,
        }
    return best


# ---------------------------------------------------------------------------
# Melody extraction
# ---------------------------------------------------------------------------
def extract_melody_from_soprano(
    frames: list[tuple[int, int, int, int]],
) -> list[dict]:
    """Extract (onset, offset, octave, pitch_class) melody notes from S voice.

    A note is "held" across consecutive frames with the same S pitch;
    we collapse runs into one (onset, offset) entry.
    """
    notes: list[dict] = []
    cur_pitch: int | None = None
    cur_start: int | None = None
    for frame_idx, (s, _a, _t, _b) in enumerate(frames):
        if s < 0:
            # End any held note
            if cur_pitch is not None:
                notes.append({
                    "onset": cur_start,
                    "offset": frame_idx / FRAMES_PER_BEAT,
                    "octave": (cur_pitch // 12) - 5,    # octave offset from C5 (=60)
                    "pitch_class": cur_pitch % 12,
                })
                cur_pitch = None
                cur_start = None
            continue
        if cur_pitch is None:
            cur_pitch = s
            cur_start = frame_idx / FRAMES_PER_BEAT
        elif s != cur_pitch:
            # Close the previous note
            notes.append({
                "onset": cur_start,
                "offset": frame_idx / FRAMES_PER_BEAT,
                "octave": (cur_pitch // 12) - 5,
                "pitch_class": cur_pitch % 12,
            })
            cur_pitch = s
            cur_start = frame_idx / FRAMES_PER_BEAT
    # Close trailing note
    if cur_pitch is not None:
        notes.append({
            "onset": cur_start,
            "offset": len(frames) / FRAMES_PER_BEAT,
            "octave": (cur_pitch // 12) - 5,
            "pitch_class": cur_pitch % 12,
        })
    return notes


# ---------------------------------------------------------------------------
# Per-beat chord extraction (collapse identical adjacent chords)
# ---------------------------------------------------------------------------
def extract_chords_per_beat(
    frames: list[tuple[int, int, int, int]],
    num_beats: int,
) -> list[dict]:
    """Extract one chord per beat by sampling frame 0 of each beat.

    Adjacent identical chords are merged into a single (onset, offset)
    span to mirror Hooktheory's annotation style (which keeps one entry
    per chord change, not per beat).
    """
    raw_per_beat: list[dict | None] = []
    for beat_idx in range(num_beats):
        frame_idx = beat_idx * FRAMES_PER_BEAT
        if frame_idx >= len(frames):
            break
        raw_per_beat.append(extract_chord_at_frame(frames[frame_idx]))

    # Group consecutive identical chords
    chords: list[dict] = []
    cur: dict | None = None
    cur_start = 0
    for beat_idx, ch in enumerate(raw_per_beat):
        if ch is None:
            # No chord this beat — close current
            if cur is not None:
                cur["offset"] = beat_idx
                chords.append(cur)
                cur = None
            continue
        if cur is None:
            cur = dict(ch)
            cur["onset"] = beat_idx
            cur_start = beat_idx
        else:
            # Same chord? Continue the span.
            same = (
                cur["root_pitch_class"] == ch["root_pitch_class"]
                and cur["root_position_intervals"] == ch["root_position_intervals"]
            )
            if same:
                continue
            # Different chord — close current, start new
            cur["offset"] = beat_idx
            chords.append(cur)
            cur = dict(ch)
            cur["onset"] = beat_idx
    if cur is not None:
        cur["offset"] = len(raw_per_beat)
        chords.append(cur)
    return chords


# ---------------------------------------------------------------------------
# Tonic detection
# ---------------------------------------------------------------------------
def detect_tonic_for_chorale(
    frames: list[tuple[int, int, int, int]],
) -> int:
    """Detect the tonic pitch class for a JSB chorale.

    Uses `src.key_detector.detect_key()` on the FLATTENED SATB pitch
    distribution (each voice weighted equally). Most JSB chorales are
    major; minor chorales are correctly classified by the major/minor
    template correlation in `detect_key`.
    """
    pitches: list[int] = []
    for s, a, t, b in frames:
        for v in (s, a, t, b):
            if v >= 0:
                pitches.append(v)
    if not pitches:
        return 0
    tonic, mode, _corr = detect_key(pitches, prefer="any")
    return int(tonic)


# ---------------------------------------------------------------------------
# Top-level converter
# ---------------------------------------------------------------------------
def convert_jsb_chorale(
    frames: list[tuple[int, int, int, int]],
    chorale_id: str,
) -> dict:
    """Convert one JSB chorale to Hooktheory-format annotation dict."""
    num_beats = len(frames) // FRAMES_PER_BEAT
    if num_beats <= 0:
        raise ValueError(f"chorale {chorale_id} has {len(frames)} frames "
                         f"(< {FRAMES_PER_BEAT} = one beat)")
    melody = extract_melody_from_soprano(frames)
    harmony = extract_chords_per_beat(frames, num_beats)
    tonic = detect_tonic_for_chorale(frames)
    # scale_degree_intervals: major by default; minor if detect_key said so.
    # We re-detect with the full pitches to get the mode.
    pitches = [v for f in frames for v in f if v >= 0]
    _tonic, mode, _ = detect_key(pitches, prefer="any")
    scale = [2, 2, 1, 2, 2, 2] if mode == "major" else [2, 1, 2, 2, 1, 2]
    return {
        "melody": melody,
        "harmony": harmony,
        "num_beats": num_beats,
        "tonic_pitch_class": tonic,
        "scale_degree_intervals": scale,
        "beats_per_bar": BEATS_PER_BAR,
        "beat_unit": BEAT_UNIT,
    }


def load_jsb_chorales(
    path: Path | str = JSB_DEFAULT_PATH,
) -> dict[str, dict[str, dict]]:
    """Load all three splits of JSB Chorales as Hooktheory-format dicts.

    Returns:
        {
            "train": {song_id: annotation_dict, ...},
            "valid": {song_id: annotation_dict, ...},
            "test":  {song_id: annotation_dict, ...},
        }

    Each annotation_dict matches the schema of `load_full_annotations()`
    in src.dataset, so the existing training/eval pipeline works as-is.
    """
    with open(path) as fh:
        raw = json.load(fh)

    out: dict[str, dict[str, dict]] = {"train": {}, "valid": {}, "test": {}}
    # JSB uses "valid" rather than "val" — keep the source name to avoid
    # surprising downstream code that might check it. The training scripts
    # accept "val" via SPLIT_ALIASES; here we keep "valid" since the
    # dataset file uses it.
    for split, chorales in raw.items():
        for idx, frames in enumerate(chorales):
            song_id = f"jsb_{split}_{idx:03d}"
            try:
                out[split][song_id] = convert_jsb_chorale(frames, song_id)
            except Exception as e:
                print(f"[jsb] WARN: failed to convert {song_id}: {e}")
    return out


# ---------------------------------------------------------------------------
# Cached loader (Hooktheory-style pickle cache)
# ---------------------------------------------------------------------------
def load_full_annotations_jsb(
    split: str,
    path: Path | str = JSB_DEFAULT_PATH,
    cache_dir: Path | str = Path("cache"),
) -> dict[str, dict]:
    """Load + cache JSB annotations for one split.

    `split` may be "train", "valid", "val", or "test". Returns the
    per-song Hooktheory-format dict.
    """
    split_norm = "valid" if split in ("val", "valid") else split
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"annotations_jsb_{split_norm}.pkl"
    if cache_path.exists():
        with cache_path.open("rb") as fh:
            return pickle.load(fh)

    all_splits = load_jsb_chorales(path=path)
    out = all_splits[split_norm]
    with cache_path.open("wb") as fh:
        pickle.dump(out, fh)
    return out


__all__ = [
    "JSB_DEFAULT_PATH",
    "JSB_OUTPUT_DIR",
    "BEATS_PER_BAR",
    "BEAT_UNIT",
    "FRAMES_PER_BEAT",
    "convert_jsb_chorale",
    "detect_tonic_for_chorale",
    "extract_chord_at_frame",
    "extract_chords_per_beat",
    "extract_melody_from_soprano",
    "load_full_annotations_jsb",
    "load_jsb_chorales",
]