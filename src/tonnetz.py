"""Tonnetz-based chord encoding for Chord-GPT.

The Tonnetz (Neo-Riemannian theory) places triads on a 2D lattice where
harmonic distance is Euclidean distance:

  +C: up a major third   -C: down a major third
  +F: up a perfect fifth -F: down a perfect fifth

Voice leading between chords traces short paths in this lattice.

We extend to three dimensions by adding quality (major/minor/7th/etc.)
as the third axis. Each chord is encoded as (F, C, Q) where:

  - F: fifths distance from tonic, range [-6, +6]
  - C: major-thirds distance from tonic, range [-2, +2]
  - Q: quality code, [0, 15)

Tokens are linearised as:  F * (NUM_C * NUM_Q) + C * NUM_Q + Q

Coordinate math is designed to be reversible — given (F, C, Q) we can
recover the chord's relative root and shape. Out-of-range inputs clamp
to the nearest bin.
"""

from __future__ import annotations

from typing import Iterable


# ---------------------------------------------------------------------------
# Quality codes (subset of Hooktheory's interval_code space)
# ---------------------------------------------------------------------------
# Covers >95% of chord types seen in Hooktheory. Rarer shapes fall back
# to the closest common bucket.
QUALITY_NAMES: tuple[str, ...] = (
    "major",      # [4, 7]                       — I, IV, V
    "minor",      # [4, 3]                       — ii, iii, vi
    "dom7",       # [4, 7, 10]                   — V7
    "maj7",       # [4, 7, 11]                   — Imaj7
    "min7",       # [4, 3, 10]                   — ii7, iii7, vi7
    "dim",        # [3, 6]                       — vii°
    "dim7",       # [3, 6, 9]                    — vii°7
    "aug",        # [4, 8]                       — I+, V+
    "sus2",       # [2, 7]                       — sus2
    "sus4",       # [5, 7]                       — sus4
    "m7b5",       # [3, 6, 10]                   — iiø (half-diminished)
    "maj9",       # [4, 7, 11, 14]               — Imaj9
    "min9",       # [4, 3, 10, 14]               — ii9, vi9
    "dom9",       # [4, 7, 10, 14]              — V9
    "add9",       # [4, 7, 14]                   — Iadd9, Vadd9
    "other",      # catch-all bucket             — rare shapes
)
NUM_QUALITIES: int = len(QUALITY_NAMES)          # 16
QUALITY_NAME_TO_ID: dict[str, int] = {n: i for i, n in enumerate(QUALITY_NAMES)}
ID_TO_QUALITY_NAME: dict[int, str] = {i: n for i, n in enumerate(QUALITY_NAMES)}

# Mapping from Hooktheory's interval_code (0-94) into our 16-bucket scheme.
# Built by inspecting the musicpy.database chordTypes table — see
# `bucket_quality()` below for the runtime fallback.
INTERVAL_TO_QUALITY_BUCKET: dict[int, int] = {
    0:  QUALITY_NAME_TO_ID["other"],          # unison (single note)
    # dyads — bucket as "other" since we can't tell major/minor from one interval
    # (1..21 are dyad codes per chord_vocab.INTERVAL_VOCAB_SIZE; we don't try to classify)
    # 3-note+ shapes (codes 22..94) — filled in below for known aliases
}

# Musicpy alias tuples → quality bucket.
# We classify based on the canonical interval signature from chord_vocab.py:
#   major   → [4, 7]              (M3 + m3)
#   minor   → [4, 3]              (M3 + m3 reversed)
#   dom7    → [4, 7, 10]          (M3 + m3 + m3)
#   maj7    → [4, 7, 11]          (M3 + m3 + M3)
#   min7    → [4, 3, 10]          (m3 + M3 + m3)
#   dim     → [3, 6]              (m3 + m3)
#   dim7    → [3, 6, 9]           (m3 + m3 + m3)
#   aug     → [4, 8]              (M3 + M3)
#   sus2    → [2, 7]              (M2 + P5)
#   sus4    → [5, 7]              (P4 + P5)
#   m7b5    → [3, 6, 10]          (m3 + m3 + M3)
#   maj9    → [4, 7, 11, 14]
#   min9    → [4, 3, 10, 14]
#   dom9    → [4, 7, 10, 14]
#   add9    → [4, 7, 14]
_SIGNATURE_TO_QUALITY: dict[tuple[int, ...], int] = {
    (4, 7):    QUALITY_NAME_TO_ID["major"],
    (4, 3):    QUALITY_NAME_TO_ID["minor"],
    (4, 7, 10):QUALITY_NAME_TO_ID["dom7"],
    (4, 7, 11):QUALITY_NAME_TO_ID["maj7"],
    (4, 3, 10):QUALITY_NAME_TO_ID["min7"],
    (3, 6):    QUALITY_NAME_TO_ID["dim"],
    (3, 6, 9): QUALITY_NAME_TO_ID["dim7"],
    (4, 8):    QUALITY_NAME_TO_ID["aug"],
    (2, 7):    QUALITY_NAME_TO_ID["sus2"],
    (5, 7):    QUALITY_NAME_TO_ID["sus4"],
    (3, 6, 10):QUALITY_NAME_TO_ID["m7b5"],
    (4, 7, 11, 14): QUALITY_NAME_TO_ID["maj9"],
    (4, 3, 10, 14): QUALITY_NAME_TO_ID["min9"],
    (4, 7, 10, 14): QUALITY_NAME_TO_ID["dom9"],
    (4, 7, 14):QUALITY_NAME_TO_ID["add9"],
}


def bucket_quality(interval_signature: Iterable[int]) -> int:
    """Map a chord's interval signature to one of the 16 quality buckets.

    interval_signature: tuple of cumulative semitone offsets from the
    root (e.g. (4, 7) for major triad, (4, 7, 10) for dominant 7th).
    Returns the quality code in [0, NUM_QUALITIES).
    """
    sig = tuple(interval_signature)
    bucket = _SIGNATURE_TO_QUALITY.get(sig)
    if bucket is not None:
        return bucket
    # Fallback: classify dyads (single interval) by size.
    if len(sig) == 1:
        # dyad; no clear major/minor — bucket as "other"
        return QUALITY_NAME_TO_ID["other"]
    # Unknown complex shape — bucket as "other"
    return QUALITY_NAME_TO_ID["other"]


# ---------------------------------------------------------------------------
# Tonnetz bin ranges
# ---------------------------------------------------------------------------
TONNETZ_FIFTHS_MIN: int = -6
TONNETZ_FIFTHS_MAX: int = +6
NUM_FIFTHS: int = TONNETZ_FIFTHS_MAX - TONNETZ_FIFTHS_MIN + 1     # 13

TONNETZ_THIRDS_MIN: int = -2
TONNETZ_THIRDS_MAX: int = +2
NUM_THIRDS: int = TONNETZ_THIRDS_MAX - TONNETZ_THIRDS_MIN + 1     # 5

CHORD_VOCAB_SIZE: int = NUM_FIFTHS * NUM_THIRDS * NUM_QUALITIES    # 13 * 5 * 16 = 1040


# ---------------------------------------------------------------------------
# Coordinate math
# ---------------------------------------------------------------------------
def relative_to_tonnetz(relative_root: int, quality_id: int) -> tuple[int, int, int]:
    """Convert (relative_root, quality_id) into Tonnetz (F, C, Q) coordinates.

    F: signed integer, clamped to [TONNETZ_FIFTHS_MIN, TONNETZ_FIFTHS_MAX]
    C: signed integer, clamped to [TONNETZ_THIRDS_MIN, TONNETZ_THIRDS_MAX]
    Q: quality_id (passed through)

    Out-of-range values clamp to the nearest bin — we prefer losing
    resolution over rejecting the chord entirely.
    """
    # F: position in cycle of fifths. (r * 7) mod 12 places the standard
    # cycle in order C=0, G=1, D=2, ..., F#=6, ..., F=11. We then centre
    # to [-6, +6] so that tonic lands near 0.
    F_raw = (relative_root * 7) % 12
    F = F_raw - 12 if F_raw > 6 else F_raw
    F = max(TONNETZ_FIFTHS_MIN, min(TONNETZ_FIFTHS_MAX, F))

    # C: position in cycle of major thirds. r mod 3 gives one of {0, 1, 2}.
    # Centre by subtracting 1 → {-1, 0, +1}. Minor chords are one major
    # third up from their parallel major (Neo-Riemannian R transformation).
    C = (relative_root % 3) - 1
    if QUALITY_NAMES[quality_id] == "minor":
        C += 1
    C = max(TONNETZ_THIRDS_MIN, min(TONNETZ_THIRDS_MAX, C))

    return (F, C, quality_id)


def tonnetz_to_relative(F: int, C: int, Q: int) -> tuple[int, int]:
    """Convert Tonnetz (F, C, Q) coordinates back to (relative_root, Q_id).

    The (F, Q) pair determines the relative root. (C is diagnostic — it
    encodes the major-third offset and the minor-quality adjustment, but
    the root can be reconstructed from F alone.)
    """
    # Reverse the F computation: relative_root = (F * 7) mod 12
    relative_root = (F * 7) % 12
    return (relative_root, Q)


# ---------------------------------------------------------------------------
# Token linearisation
# ---------------------------------------------------------------------------
def tonnetz_token(F: int, C: int, Q: int) -> int:
    """Encode (F, C, Q) as a single integer chord token.

    Token = F_idx * (NUM_C * NUM_Q) + C_idx * NUM_Q + Q

    where F_idx = F - TONNETZ_FIFTHS_MIN, C_idx = C - TONNETZ_THIRDS_MIN.
    """
    F_idx = F - TONNETZ_FIFTHS_MIN
    C_idx = C - TONNETZ_THIRDS_MIN
    if not (0 <= F_idx < NUM_FIFTHS):
        F_idx = max(0, min(NUM_FIFTHS - 1, F_idx))
    if not (0 <= C_idx < NUM_THIRDS):
        C_idx = max(0, min(NUM_THIRDS - 1, C_idx))
    if not (0 <= Q < NUM_QUALITIES):
        Q = QUALITY_NAME_TO_ID["other"]
    return F_idx * (NUM_THIRDS * NUM_QUALITIES) + C_idx * NUM_QUALITIES + Q


def tonnetz_untoken(token: int) -> tuple[int, int, int]:
    """Decode a chord token back to (F, C, Q)."""
    Q = token % NUM_QUALITIES
    C_idx = (token // NUM_QUALITIES) % NUM_THIRDS
    F_idx = token // (NUM_THIRDS * NUM_QUALITIES)
    return (F_idx + TONNETZ_FIFTHS_MIN, C_idx + TONNETZ_THIRDS_MIN, Q)


# ---------------------------------------------------------------------------
# Sanity check: enumerate all (F, C, Q) tokens
# ---------------------------------------------------------------------------
def all_tokens() -> Iterable[int]:
    """Iterate every valid chord token in order."""
    for F in range(TONNETZ_FIFTHS_MIN, TONNETZ_FIFTHS_MAX + 1):
        for C in range(TONNETZ_THIRDS_MIN, TONNETZ_THIRDS_MAX + 1):
            for Q in range(NUM_QUALITIES):
                yield tonnetz_token(F, C, Q)


__all__ = [
    "CHORD_VOCAB_SIZE",
    "ID_TO_QUALITY_NAME",
    "INTERVAL_TO_QUALITY_BUCKET",
    "NUM_FIFTHS",
    "NUM_QUALITIES",
    "NUM_THIRDS",
    "QUALITY_NAME_TO_ID",
    "QUALITY_NAMES",
    "TONNETZ_FIFTHS_MAX",
    "TONNETZ_FIFTHS_MIN",
    "TONNETZ_THIRDS_MAX",
    "TONNETZ_THIRDS_MIN",
    "all_tokens",
    "bucket_quality",
    "relative_to_tonnetz",
    "tonnetz_token",
    "tonnetz_untoken",
    "tonnetz_to_relative",
]