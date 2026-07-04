"""Hooktheory chord-progression dataset loader with tokenisation + batching.

Two dataset flavours:
  * `ChordDataset` — chord-progression completion only (the Phase 0 baseline).
  * `MelodyChordDataset` — interleaved (melody, chord) sequences for the
    Phase 1 melody-conditioned generation model.
"""

from __future__ import annotations

import gzip
import json
import os
import pickle
import random
from pathlib import Path

import torch

from .chord_vocab import encode_chord, PAD_TOKEN
from .melody_parser import (
    PAD_TOKEN as PAD_TOKEN_MEL,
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
# Chord-only datasets (Phase 0 baseline — unchanged behaviour)
# ---------------------------------------------------------------------------
def load_harmonies(
    split: str,
    data_path: Path | str = DEFAULT_DATA_PATH,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
) -> dict[str, list[dict]]:
    """Load and cache the chord annotations for one Hooktheory split.

    Returns a dict song_id -> list[chord_dict]. Chords whose interval shape
    is unrecognised are kept in the dict but will fail to tokenise; see
    tokenise_harmonies().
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
    """Encode every chord in every song to a token id.

    Songs that contain any unrecognised chord are dropped (or returned as a
    raw dict — see skip_unrecognised). Unknown chords in the middle of a
    progression are simply skipped; the surrounding chords stay adjacent.
    """
    out: dict[str, list[int]] = {}
    for song_id, chords in harmonies.items():
        tokens: list[int] = []
        for chord in chords:
            token = encode_chord(chord)
            if token is None:
                if not skip_unrecognised:
                    out[song_id] = chords  # raw
                    break
                continue
            tokens.append(token)
        if tokens:
            out[song_id] = tokens
    return out


class ChordDataset:
    """In-memory tensor of tokenised chord progressions.

    Each row is one song. Sampling draws a random length-block_size window
    from a random song — same regime as minGPT's batch sampler.
    """

    def __init__(self, tokens_by_song: dict[str, list[int]]):
        # Concatenate into one long stream for fast sampling, but remember
        # song boundaries so we don't straddle two songs within a window.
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
                break
        start = random.randint(0, len(song) - block_size - 1)
        window = song[start : start + block_size + 1]
        return window[:-1], window[1:]

    def get_batch(
        self, batch_size: int, block_size: int, device: str | torch.device = "cpu"
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw (inputs, targets) for next-token prediction.

        targets[i] = the chord that follows inputs[i] within the same window.
        """
        x = torch.full((batch_size, block_size), PAD_TOKEN, dtype=torch.long)
        y = torch.full((batch_size, block_size), PAD_TOKEN, dtype=torch.long)
        for i in range(batch_size):
            xi, yi = self._sample_window(self._songs, block_size)
            x[i] = torch.tensor(xi, dtype=torch.long)
            y[i] = torch.tensor(yi, dtype=torch.long)
        return x.to(device), y.to(device)


def build_dataset(
    split: str,
    data_path: Path | str = DEFAULT_DATA_PATH,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
) -> ChordDataset:
    """Convenience: load + tokenise + wrap in ChordDataset.

    Caches the tokenised result so repeat runs are instant.
    """
    cache_dir = Path(cache_dir)
    tokens_path = cache_dir / f"tokens_{split}.pkl"

    if tokens_path.exists():
        with tokens_path.open("rb") as fh:
            tokens = pickle.load(fh)
    else:
        harmonies = load_harmonies(split, data_path=data_path, cache_dir=cache_dir)
        tokens = tokenise_harmonies(harmonies)
        cache_dir.mkdir(parents=True, exist_ok=True)
        with tokens_path.open("wb") as fh:
            pickle.dump(tokens, fh)
    return ChordDataset(tokens)


# ---------------------------------------------------------------------------
# Melody-conditioned sequences (Phase 1)
# ---------------------------------------------------------------------------
def load_full_annotations(
    split: str,
    data_path: Path | str = DEFAULT_DATA_PATH,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    include_chord_only: bool = False,
    cache_name_suffix: str = "",
) -> dict[str, dict]:
    """Load melody + harmony + num_beats per song.

    Returns song_id -> {'melody': [...], 'harmony': [...], 'num_beats': int}.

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
        if not harmony:
            continue
        if not (melody or include_chord_only):
            continue
        num_beats = int(annot.get("num_beats") or 0)
        if num_beats <= 0 and harmony:
            num_beats = max(int(c["offset"]) for c in harmony)
        if num_beats <= 0:
            continue
        out[song_id] = {
            "melody": melody,
            "harmony": harmony,
            "num_beats": num_beats,
        }

    with cache_path.open("wb") as fh:
        pickle.dump(out, fh)
    return out


def build_melody_sequences(
    split: str,
    data_path: Path | str = DEFAULT_DATA_PATH,
    cache_dir: Path | str = DEFAULT_CACHE_DIR,
    include_chord_only: bool = True,
) -> dict[str, list[int]]:
    """Build per-song unrolled interleaved (melody, chord) token sequences.

    With ``include_chord_only=True`` (default), songs that have harmony but
    no melody are still included, with every melody position set to
    MEL_REST. This lets a single unified model learn both:
      (a) conditioned chord prediction given a real melody
      (b) chord-only prediction when no melody is supplied
    """
    annots = load_full_annotations(
        split, data_path=data_path, cache_dir=cache_dir,
        include_chord_only=include_chord_only,
        cache_name_suffix=("_unified" if include_chord_only else ""),
    )
    out: dict[str, list[int]] = {}
    for song_id, annot in annots.items():
        melody = annot["melody"]
        harmony = annot["harmony"]
        if not harmony:
            continue
        if not melody and not include_chord_only:
            continue
        seq = song_to_unrolled_sequence(melody, harmony, annot["num_beats"])
        if len(seq) > 16:
            out[song_id] = seq
    return out


class MelodyChordDataset:
    """Dataset of unrolled (melody + chord) token sequences.

    Each row is one song. Sampling draws a random (block_size,)-length
    window from a random song. Targets are pre-masked at melody positions
    so the training loss only grades chord/special predictions.
    """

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
        melody token are set to -1 so cross-entropy ignores them
        (predicting the user's melody notes is uninformative and noise).
        """
        x = torch.zeros((batch_size, block_size), dtype=torch.long)
        y = torch.full((batch_size, block_size), -1, dtype=torch.long)
        for i in range(batch_size):
            seq = random.choice(self._sequences)
            if len(seq) <= block_size + 1:
                xi = seq[:block_size]
                yi_raw = (
                    seq[1 : block_size + 1] if len(seq) > 1 else [PAD_TOKEN_MEL]
                )
            else:
                start = random.randint(0, len(seq) - block_size - 1)
                xi = seq[start : start + block_size]
                yi_raw = seq[start + 1 : start + block_size + 1]
            xi = xi + [PAD_TOKEN_MEL] * (block_size - len(xi))
            yi_raw = yi_raw + [PAD_TOKEN_MEL] * (block_size - len(yi_raw))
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
    """Convenience: build melody-conditioned sequences and wrap in MelodyChordDataset.

    ``cache_name_suffix`` lets the unified dataset (which embeds chord-only
    sequences) live in a separate cache file from the melody-only dataset.
    """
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
    "load_harmonies",
    "load_full_annotations",
    "tokenise_harmonies",
    "build_melody_sequences",
]  # noqa: E501