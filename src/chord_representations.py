"""Versioned chord representations used by Chord-GPT experiments.

The original Tonnetz vocabulary remains available for released checkpoints.
New experiments should select a representation explicitly instead of assuming
that a chord token is also a particular melody reference frame.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from .chord_vocab import chord_to_quality, decode_chord, encode_chord
from .tonnetz import CHORD_VOCAB_SIZE as LEGACY_TONNETZ_VOCAB_SIZE
from .tonnetz import ID_TO_QUALITY_NAME, NUM_QUALITIES


def _normalise_pitch_class(pitch_class: int) -> int:
    if not isinstance(pitch_class, int):
        raise TypeError("pitch class must be an integer")
    return pitch_class % 12


def _intervals_to_cumulative(intervals: list[int]) -> tuple[int, ...]:
    """Convert Hooktheory's successive gaps to root-relative offsets."""
    offsets: list[int] = []
    running = 0
    for gap in intervals:
        running += gap
        offsets.append(running)
    return tuple(offsets)


@dataclass(frozen=True)
class ChordFeatures:
    """Root and 16-bucket quality extracted from a raw Hooktheory chord."""

    relative_root: int
    absolute_root: int
    quality_id: int
    quality_name: str


@dataclass(frozen=True)
class DecodedChord:
    """Structured result of decoding a representation-local chord id.

    ``interval_code`` is populated only by ``AbsolutePitchRepresentation``.
    That historic hash representation cannot recover a quality after decode;
    its metadata advertises this explicitly rather than inventing one.
    """

    relative_root: int
    absolute_root: int
    quality_id: int | None
    quality_name: str | None
    interval_code: int | None = None
    chord_object: Any | None = None


class ChordRepresentation(ABC):
    """A versioned mapping between raw Hooktheory chords and local ids."""

    name: str
    version: str
    chord_vocab_size: int

    @property
    def identifier(self) -> str:
        return f"{self.name}:{self.version}"

    def extract_features(
        self, raw_chord: dict[str, Any], tonic_pitch_class: int
    ) -> ChordFeatures:
        tonic = _normalise_pitch_class(tonic_pitch_class)
        relative_root, _signature, quality_id = chord_to_quality(raw_chord, tonic)
        absolute_root = int(raw_chord["root_pitch_class"]) % 12
        return ChordFeatures(
            relative_root=relative_root,
            absolute_root=absolute_root,
            quality_id=quality_id,
            quality_name=ID_TO_QUALITY_NAME[quality_id],
        )

    def extract_root_quality(
        self, raw_chord: dict[str, Any], tonic_pitch_class: int
    ) -> ChordFeatures:
        """Return structured absolute/relative root and quality information."""
        return self.extract_features(raw_chord, tonic_pitch_class)

    @abstractmethod
    def encode(self, raw_chord: dict[str, Any], tonic_pitch_class: int) -> int:
        """Encode a raw Hooktheory chord to a representation-local id."""

    @abstractmethod
    def decode(self, token_id: int, tonic_pitch_class: int) -> DecodedChord:
        """Decode a representation-local id using the song tonic."""

    def metadata(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "identifier": self.identifier,
            "chord_vocab_size": self.chord_vocab_size,
        }


class LegacyTonnetzRepresentation(ChordRepresentation):
    """Exact wrapper around the released 1040-way Tonnetz token mapping."""

    name = "legacy_tonnetz"
    version = "v1"
    chord_vocab_size = LEGACY_TONNETZ_VOCAB_SIZE

    def encode(self, raw_chord: dict[str, Any], tonic_pitch_class: int) -> int:
        # Keep this call path exact so released checkpoint token ids remain
        # unchanged, including the legacy treatment of out-of-range tonics.
        token = encode_chord(raw_chord, tonic_pitch_class)
        if token is None:
            raise ValueError("legacy Tonnetz could not encode chord")
        return token

    def decode(self, token_id: int, tonic_pitch_class: int) -> DecodedChord:
        tonic = _normalise_pitch_class(tonic_pitch_class)
        relative_root, quality_id, chord_object = decode_chord(
            token_id, scale_pitch=tonic
        )
        return DecodedChord(
            relative_root=relative_root,
            absolute_root=(relative_root + tonic) % 12,
            quality_id=quality_id,
            quality_name=ID_TO_QUALITY_NAME[quality_id],
            chord_object=chord_object,
        )

    def metadata(self) -> dict[str, Any]:
        data = super().metadata()
        data["compatibility"] = "released-checkpoints"
        data["dense"] = False
        return data


class CompactRelativeRepresentation(ChordRepresentation):
    """Dense, reversible relative-root x quality chord representation.

    ``token_id = relative_root * 16 + quality_id``. Every one of the 192
    ids represents exactly one functional root/quality pair, unlike the
    historical Tonnetz lattice whose C coordinates leave many unused slots.
    """

    name = "compact_relative"
    version = "v1"
    chord_vocab_size = 12 * NUM_QUALITIES

    def encode_components(self, relative_root: int, quality_id: int) -> int:
        if not isinstance(relative_root, int) or not 0 <= relative_root < 12:
            raise ValueError("relative_root must be in [0, 12)")
        if not isinstance(quality_id, int) or not 0 <= quality_id < NUM_QUALITIES:
            raise ValueError(f"quality_id must be in [0, {NUM_QUALITIES})")
        return relative_root * NUM_QUALITIES + quality_id

    def encode(self, raw_chord: dict[str, Any], tonic_pitch_class: int) -> int:
        features = self.extract_features(raw_chord, tonic_pitch_class)
        return self.encode_components(features.relative_root, features.quality_id)

    def decode(self, token_id: int, tonic_pitch_class: int) -> DecodedChord:
        if not isinstance(token_id, int) or not 0 <= token_id < self.chord_vocab_size:
            raise ValueError(
                f"compact chord id {token_id} out of range [0, {self.chord_vocab_size})"
            )
        tonic = _normalise_pitch_class(tonic_pitch_class)
        relative_root, quality_id = divmod(token_id, NUM_QUALITIES)
        return DecodedChord(
            relative_root=relative_root,
            absolute_root=(relative_root + tonic) % 12,
            quality_id=quality_id,
            quality_name=ID_TO_QUALITY_NAME[quality_id],
        )

    def metadata(self) -> dict[str, Any]:
        data = super().metadata()
        data.update(
            {
                "dense": True,
                "decode_quality_lossless": True,
                "quality_vocab_size": NUM_QUALITIES,
                "root_reference_frame": "relative",
            }
        )
        return data


class CompactAbsoluteRepresentation(ChordRepresentation):
    """Dense, reversible absolute-root x quality chord representation.

    ``token_id = absolute_root * 16 + quality_id``. This mirrors
    ``CompactRelativeRepresentation`` exactly, differing only in whether
    root is measured chromatically or relative to the song tonic.
    """

    name = "compact_absolute"
    version = "v1"
    chord_vocab_size = 12 * NUM_QUALITIES

    def encode_components(self, absolute_root: int, quality_id: int) -> int:
        if not isinstance(absolute_root, int) or not 0 <= absolute_root < 12:
            raise ValueError("absolute_root must be in [0, 12)")
        if not isinstance(quality_id, int) or not 0 <= quality_id < NUM_QUALITIES:
            raise ValueError(f"quality_id must be in [0, {NUM_QUALITIES})")
        return absolute_root * NUM_QUALITIES + quality_id

    def encode(self, raw_chord: dict[str, Any], tonic_pitch_class: int) -> int:
        features = self.extract_features(raw_chord, tonic_pitch_class)
        return self.encode_components(features.absolute_root, features.quality_id)

    def decode(self, token_id: int, tonic_pitch_class: int) -> DecodedChord:
        if not isinstance(token_id, int) or not 0 <= token_id < self.chord_vocab_size:
            raise ValueError(
                f"compact chord id {token_id} out of range [0, {self.chord_vocab_size})"
            )
        tonic = _normalise_pitch_class(tonic_pitch_class)
        absolute_root, quality_id = divmod(token_id, NUM_QUALITIES)
        return DecodedChord(
            relative_root=(absolute_root - tonic) % 12,
            absolute_root=absolute_root,
            quality_id=quality_id,
            quality_name=ID_TO_QUALITY_NAME[quality_id],
        )

    def metadata(self) -> dict[str, Any]:
        data = super().metadata()
        data.update(
            {
                "dense": True,
                "decode_quality_lossless": True,
                "quality_vocab_size": NUM_QUALITIES,
                "root_reference_frame": "absolute",
            }
        )
        return data


class AbsolutePitchRepresentation(ChordRepresentation):
    """Historical 1140-way absolute-root hash codec for legacy checkpoints.

    The interval component is the historical 95-way hash. Retain this wrapper
    for compatibility with historical absolute-baseline tokens; controlled
    Stage 1 cells use the symmetric compact representations instead.
    """

    name = "absolute_pitch_hash"
    version = "v1"
    interval_vocab_size = 95
    chord_vocab_size = 12 * interval_vocab_size

    def encode(self, raw_chord: dict[str, Any], tonic_pitch_class: int) -> int:
        del tonic_pitch_class  # This representation intentionally uses absolute roots.
        signature = _intervals_to_cumulative(
            list(raw_chord.get("root_position_intervals", []))
        )
        if not signature:
            interval_code = 0
        else:
            hashed = 0
            for index, offset in enumerate(signature):
                hashed = (hashed * 31 + offset * (index + 1)) % self.interval_vocab_size
            interval_code = (hashed % (self.interval_vocab_size - 1)) + 1
        absolute_root = int(raw_chord["root_pitch_class"]) % 12
        return absolute_root * self.interval_vocab_size + interval_code

    def decode(self, token_id: int, tonic_pitch_class: int) -> DecodedChord:
        if not isinstance(token_id, int) or not 0 <= token_id < self.chord_vocab_size:
            raise ValueError(
                f"absolute chord id {token_id} out of range [0, {self.chord_vocab_size})"
            )
        tonic = _normalise_pitch_class(tonic_pitch_class)
        absolute_root, interval_code = divmod(token_id, self.interval_vocab_size)
        return DecodedChord(
            relative_root=(absolute_root - tonic) % 12,
            absolute_root=absolute_root,
            quality_id=None,
            quality_name=None,
            interval_code=interval_code,
        )

    def metadata(self) -> dict[str, Any]:
        data = super().metadata()
        data.update(
            {
                "dense": False,
                "decode_quality_lossless": False,
                "interval_vocab_size": self.interval_vocab_size,
            }
        )
        return data


def representation_metadata(representation: ChordRepresentation) -> dict[str, Any]:
    """Return JSON-ready representation metadata without serialising objects."""
    return dict(representation.metadata())


__all__ = [
    "AbsolutePitchRepresentation",
    "ChordFeatures",
    "ChordRepresentation",
    "CompactAbsoluteRepresentation",
    "CompactRelativeRepresentation",
    "DecodedChord",
    "LegacyTonnetzRepresentation",
    "representation_metadata",
]
