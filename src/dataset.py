"""Hooktheory chord-progression dataset loader with tokenisation + batching."""

from __future__ import annotations

import gzip
import json
import os
import pickle
import random
from pathlib import Path

import torch

from .chord_vocab import encode_chord, PAD_TOKEN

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


__all__ = [
    "CACHE_DIR",
    "DEFAULT_CACHE_DIR",
    "DEFAULT_DATA_PATH",
    "ChordDataset",
    "build_dataset",
    "load_harmonies",
    "tokenise_harmonies",
]