"""Hooktheory chord-progression dataset loader (Tonnetz version).

Reads Hooktheory JSON, extracts each song's tonic from `keys[0]`, and
builds per-song unrolled interleaved (melody, chord) token sequences
relative to the tonic.

Two dataset flavours:
  * `ChordDataset` — chord-progression completion only (Phase 0 baseline).
  * `MelodyChordDataset` — interleaved (melody, chord) sequences for
    melody-conditioned generation (Phase 1+).
"""

from __future__ import annotations

import gzip
import json
import os
import pickle
import random
from pathlib import Path

import torch

from .melody_parser import (
    PAD_TOKEN,
    frames_per_bar_for_meter,
    is_melody_token,
    song_has_required_annotations,
    song_to_unrolled_sequence,
)


CACHE_DIR = Path("cache")
DEFAULT_DATA_PATH = Path("data/Hooktheory.json.gz")
DEFAULT_CACHE_DIR = CACHE_DIR


_SPLIT_ALIASES = {
    "train": "TRAIN",
    "val": "VALID",
    "valid": "VALID",
    "validation": "VALID",
    "test": "TEST",
}


def _split_key(split: str) -> str:
    """Map our user-facing split names to Hooktheory's tags."""
    return _SPLIT_ALIASES.get(split.lower(), split.upper())


# ---------------------------------------------------------------------------
# Raw data loading
# ---------------------------------------------------------------------------
def load_full_annotations(
    split: str,
    data_path: Path | str = DEFAULT_DATA_PATH,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    include_chord_only: bool = False,
    cache_name_suffix: str = "",
) -> dict[str, dict]:
    """Load melody + harmony + num_beats + tonic per song.

    Returns song_id -> {'melody': [...], 'harmony': [...], 'num_beats': int,
    'tonic_pitch_class': int, 'scale_degree_intervals': list}.

    With ``include_chord_only=False`` (default) songs missing melody or
    harmony are dropped. With ``include_chord_only=True``, songs with harmony
    but no melody are kept (melody becomes []).

    Cached on disk separately per ``cache_name_suffix`` to avoid clobbering
    the melody+chord-only cache.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"annotations_{split}{cache_name_suffix}.pkl"

    if cache_path.exists():
        with cache_path.open("rb") as fh:
            return pickle.load(fh)

    out: dict[str, dict] = {}
    with gzip.open(data_path, "rt") as fh:
        data = json.load(fh)

    wanted = _split_key(split)
    for song_id, payload in data.items():
        if payload.get("split") != wanted:
            continue
        annot = payload.get("annotations", {})
        melody = annot.get("melody") or []
        harmony = annot.get("harmony") or []
        keys = annot.get("keys") or []
        if not harmony:
            continue
        if not (melody or include_chord_only):
            continue
        if not keys:
            continue                          # tonic info required for Tonnetz
        num_beats = int(annot.get("num_beats") or 0)
        if num_beats <= 0 and harmony:
            num_beats = max(int(c["offset"]) for c in harmony)
        if num_beats <= 0:
            continue
        tonic = int(keys[0].get("tonic_pitch_class", 0)) % 12
        scale = keys[0].get("scale_degree_intervals") or []
        # Time signature per song. Hooktheory stores `annotations.meters`
        # as a list of {beat, beats_per_bar, beat_unit} dicts. We only
        # keep the first entry (the primary meter); multi-meter songs
        # are processed using their opening meter. Songs with no meter
        # annotation fall back to 4/4.
        meters = annot.get("meters") or []
        if meters:
            m0 = meters[0]
            beats_per_bar = int(m0.get("beats_per_bar", 4))
            beat_unit = int(m0.get("beat_unit", 4))
        else:
            beats_per_bar, beat_unit = 4, 4
        out[song_id] = {
            "melody": melody,
            "harmony": harmony,
            "num_beats": num_beats,
            "tonic_pitch_class": tonic,
            "scale_degree_intervals": list(scale),
            "beats_per_bar": beats_per_bar,
            "beat_unit": beat_unit,
        }

    with cache_path.open("wb") as fh:
        pickle.dump(out, fh)
    return out


# ---------------------------------------------------------------------------
# Chord-only dataset (Phase 0 baseline)
# ---------------------------------------------------------------------------
def load_harmonies(
    split: str,
    data_path: Path | str = DEFAULT_DATA_PATH,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
) -> dict[str, list[dict]]:
    """Load and cache the chord annotations for one Hooktheory split.

    Returns song_id -> list[chord_dict].
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"harmony_{split}.pkl"

    if cache_path.exists():
        with cache_path.open("rb") as fh:
            return pickle.load(fh)

    harmonies: dict[str, list[dict]] = {}
    with gzip.open(data_path, "rt") as fh:
        data = json.load(fh)

    wanted_split = _split_key(split)
    for song_id, payload in data.items():
        if payload.get("split") != wanted_split:
            continue
        harmony = payload.get("annotations", {}).get("harmony")
        if not harmony:
            continue
        harmonies[song_id] = harmony

    with cache_path.open("wb") as fh:
        pickle.dump(harmonies, fh)
    return harmonies


def tokenise_harmonies(
    harmonies: dict[str, list[dict]],
    skip_unrecognised: bool = True,
) -> dict[str, list[int]]:
    """Encode every chord in every song to a token id (uses tonic=0 default).

    NOTE: This is the Phase 0 baseline path. Tonnetz needs the song's
    tonic, so the melody dataset below is the path that matters now.
    """
    from .chord_vocab import encode_chord
    out: dict[str, list[int]] = {}
    for song_id, chords in harmonies.items():
        tokens: list[int] = []
        for chord in chords:
            token = encode_chord(chord, tonic_pitch_class=0)
            if token is None:
                if not skip_unrecognised:
                    out[song_id] = chords
                    break
                continue
            tokens.append(token)
        if tokens:
            out[song_id] = tokens
    return out


class ChordDataset:
    """In-memory tensor of tokenised chord progressions (Tonnetz version)."""

    def __init__(self, tokens_by_song: dict[str, list[int]]):
        self._songs: list[list[int]] = [
            t for t in tokens_by_song.values() if len(t) >= 2
        ]
        if not self._songs:
            raise ValueError("no tokenised songs to train on")

    def __len__(self) -> int:
        return len(self._songs)

    @staticmethod
    def _sample_window(
        songs: list[list[int]], block_size: int
    ) -> tuple[list[int], list[int]]:
        while True:
            song = random.choice(songs)
            if len(song) > block_size + 1:
                start = random.randint(0, len(song) - block_size - 1)
                return song[start : start + block_size], song[start + 1 : start + block_size + 1]
            elif len(song) >= 2:
                return song[:-1], song[1:]

    def get_batch(
        self,
        batch_size: int,
        block_size: int,
        device: str | torch.device = "cpu",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.zeros((batch_size, block_size), dtype=torch.long)
        y = torch.full((batch_size, block_size), PAD_TOKEN, dtype=torch.long)
        for i in range(batch_size):
            xi, yi = self._sample_window(self._songs, block_size)
            x[i, : len(xi)] = torch.tensor(xi, dtype=torch.long)
            y[i, : len(yi)] = torch.tensor(yi, dtype=torch.long)
        return x.to(device), y.to(device)


def build_dataset(
    split: str,
    data_path: Path | str = DEFAULT_DATA_PATH,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
) -> ChordDataset:
    """Convenience: load + tokenise a chord-only dataset."""
    harmonies = load_harmonies(split, data_path=data_path, cache_dir=cache_dir)
    tokens = tokenise_harmonies(harmonies)
    return ChordDataset(tokens)


# ---------------------------------------------------------------------------
# Melody-conditioned sequences (Phase 1+ — Tonnetz version)
# ---------------------------------------------------------------------------
def build_melody_sequences(
    split: str,
    data_path: Path | str = DEFAULT_DATA_PATH,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    include_chord_only: bool = True,
    cache_name_suffix: str | None = None,
) -> dict[str, list[int]]:
    """Build per-song unrolled interleaved (melody, chord) token sequences.

    Reads each song's tonic from `keys[0]` and uses it to compute
    relative pitch for both melody and chord. The resulting token
    sequence is therefore TONNETZ-RELATIVE — the same chord progression
    in different keys produces the same tokens.

    `cache_name_suffix`: defaults to "_unified" when include_chord_only
    is True and "" otherwise. Pass an explicit value (e.g. "_jsb") to
    namespace the cache when working with a non-default dataset.
    """
    if cache_name_suffix is None:
        cache_name_suffix = "_unified" if include_chord_only else ""
    annots = load_full_annotations(
        split, data_path=data_path, cache_dir=cache_dir,
        include_chord_only=include_chord_only,
        cache_name_suffix=cache_name_suffix,
    )
    out: dict[str, list[int]] = {}
    n_meter_dist: dict[tuple[int, int], int] = {}
    for song_id, annot in annots.items():
        melody = annot["melody"]
        harmony = annot["harmony"]
        if not harmony:
            continue
        if not melody and not include_chord_only:
            continue
        beats_per_bar = annot.get("beats_per_bar", 4)
        beat_unit = annot.get("beat_unit", 4)
        n_meter_dist[(beats_per_bar, beat_unit)] = (
            n_meter_dist.get((beats_per_bar, beat_unit), 0) + 1
        )
        # Pass dynamic frames_per_bar so non-4/4 songs (6/8, 3/4, etc.)
        # get the right number of frames per bar. Default 4/4 keeps
        # frames_per_bar=16 to match historical behaviour for ~90% of
        # Hooktheory songs.
        if (beats_per_bar, beat_unit) == (4, 4):
            seq = song_to_unrolled_sequence(
                melody, harmony, annot["num_beats"],
                tonic_pitch_class=annot["tonic_pitch_class"],
            )
        else:
            frames_per_bar = frames_per_bar_for_meter(beats_per_bar, beat_unit)
            seq = song_to_unrolled_sequence(
                melody, harmony, annot["num_beats"],
                tonic_pitch_class=annot["tonic_pitch_class"],
                frames_per_bar=frames_per_bar,
            )
        if len(seq) > 16:
            out[song_id] = seq
    # Surface the per-meter split via a module-level cache so callers
    # can inspect it without changing the public return type.
    build_melody_sequences._last_meter_dist = dict(n_meter_dist)
    return out


class MelodyChordDataset:
    """Dataset of unrolled (melody + chord) token sequences (Tonnetz)."""

    def __init__(self, sequences: dict[str, list[int]]):
        self._sequences = [s for s in sequences.values() if len(s) > 16]
        if not self._sequences:
            raise ValueError("no usable melody sequences in dataset")

    def __len__(self) -> int:
        return len(self._sequences)

    def get_batch(
        self,
        batch_size: int,
        block_size: int,
        device: str | torch.device = "cpu",
        mask_melody: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw (inputs, targets) for next-token prediction.

        If mask_melody is True, target positions whose next token is a
        melody token are set to -1 so cross-entropy ignores them.
        """
        x = torch.zeros((batch_size, block_size), dtype=torch.long)
        y = torch.full((batch_size, block_size), -1, dtype=torch.long)
        for i in range(batch_size):
            seq = random.choice(self._sequences)
            if len(seq) <= block_size + 1:
                xi = seq[:block_size]
                yi_raw = (
                    seq[1 : block_size + 1] if len(seq) > 1 else [PAD_TOKEN]
                )
            else:
                start = random.randint(0, len(seq) - block_size - 1)
                xi = seq[start : start + block_size]
                yi_raw = seq[start + 1 : start + block_size + 1]
            xi = xi + [PAD_TOKEN] * (block_size - len(xi))
            yi_raw = yi_raw + [PAD_TOKEN] * (block_size - len(yi_raw))
            if mask_melody:
                yi = [
                    t if not is_melody_token(t) else -1
                    for t in yi_raw
                ]
            else:
                yi = yi_raw
            x[i] = torch.tensor(xi, dtype=torch.long)
            y[i] = torch.tensor(yi, dtype=torch.long)
        return x.to(device), y.to(device)


def build_melody_dataset(
    split: str,
    data_path: Path | str = DEFAULT_DATA_PATH,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    include_chord_only: bool = True,
    cache_name_suffix: str = "",
) -> MelodyChordDataset:
    """Convenience: build melody-conditioned sequences (Tonnetz)."""
    cache_dir = Path(cache_dir)
    cache_path = cache_dir / f"melody_sequences{split}{cache_name_suffix}.pkl"
    if cache_path.exists():
        with cache_path.open("rb") as fh:
            sequences = pickle.load(fh)
    else:
        sequences = build_melody_sequences(
            split,
            data_path=data_path,
            cache_dir=cache_dir,
            include_chord_only=include_chord_only,
            cache_name_suffix=cache_name_suffix,
        )
        cache_dir.mkdir(parents=True, exist_ok=True)
        with cache_path.open("wb") as fh:
            pickle.dump(sequences, fh)
    return MelodyChordDataset(sequences)


__all__ = [
    "CACHE_DIR",
    "DEFAULT_CACHE_DIR",
    "DEFAULT_DATA_PATH",
    "ChordDataset",
    "MelodyChordDataset",
    "build_dataset",
    "build_melody_dataset",
    "load_full_annotations",
    "load_harmonies",
    "tokenise_harmonies",
    "build_melody_sequences",
]
