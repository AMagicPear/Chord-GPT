"""Beat-level anchor-relative encoding for the lightweight CPU Adaptive arranger.

Unlike ``harmonizer/`` (which uses exact C12-equivariant 12-fiber tensors at
16th-note resolution with 26 canonical chord qualities and conditional bass),
``arranger`` trades exact equivariance for ~10-20 ms CPU latency:
  - Picks a melody-only major-profile ``base`` anchor pitch class and shifts
    melody and chord roots to ``(pc - base) % 12``.
  - Packs one notated beat (4 sixteenth-note frames) per network step into
    multi-scale chroma blocks + beat/bar/contour features.
  - Predicts four 16th-note chord decisions per beat over 12 x 20 = 240 chord
    classes (plus N.C. = 240) without separate bass/inversion modeling.
"""

import gzip
import json
from pathlib import Path
from .contour import contour

import numpy as np

CACHE = Path("cache/arranger")
WEIGHTS = Path(__file__).resolve().parents[1] / "checkpoints/arranger"
# Hooktheory stores successive gaps, not intervals from the root.
SHAPES = {
    "": (4, 3),
    "m": (3, 4),
    "m7": (3, 4, 3),
    "7": (4, 3, 3),
    "maj7": (4, 3, 4),
    "sus4": (5, 2),
    "add9": (4, 3, 7),
    "dim": (3, 3),
    "sus2": (2, 5),
    "m7b5": (3, 3, 4),
    "7sus4": (5, 2, 3),
    "m9": (3, 4, 3, 4),
    "madd9": (3, 4, 7),
    "maj9": (4, 3, 4, 3),
    "dim7": (3, 3, 3),
    "9": (4, 3, 3, 4),
    "aug": (4, 4),
    "5": (7,),
    "7sus2": (2, 5, 3),
    "other": (),
}
QUALITY = {g: i for i, g in enumerate(SHAPES.values())}
Q = len(SHAPES)
NC = 12 * Q
STEPS = 4
PITCH_BLOCKS = 10
DIM = PITCH_BLOCKS * 12 + 24


def anchor(pc):
    """Choose a major-scale coordinate frame from melody only, breaking ties by onset order."""
    notes = pc[pc >= 0]
    if not len(notes):
        raise ValueError("Empty melody")
    histogram = np.bincount((notes - notes[0]) % 12, minlength=12)
    profile = [12, -9, 8, -8, 10, 7, -8, 11, -8, 9, -6, 5]
    return int((notes[0] + np.argmax([histogram @ np.roll(profile, k) for k in range(12)])) % 12)


def features(notes, meters, frames):
    """Input times in notated beats. Do not consult tonic, chord boundaries or bass."""
    n = (frames + 3) // 4
    pc = np.full(n * 4, -1, dtype=int)
    attack = np.zeros(n * 4, np.float32)
    for note in notes:
        start = min(frames - 1, max(0, round(note["onset"] * 4)))
        end = min(frames, max(start + 1, round(note["offset"] * 4)))
        pc[start:end] = note["pitch_class"]
        attack[start] = 1
    base = anchor(pc)
    chroma = np.eye(13, dtype=np.float32)[np.where(pc < 0, 12, (pc - base) % 12), :12]
    x = np.zeros((n, DIM), np.float32)
    pitch = x[:, :120].reshape(n, PITCH_BLOCKS, 12)
    pitch[:, :4] = chroma.reshape(n, 4, 12)
    beat = chroma.reshape(n, 4, 12).mean(1)
    pitch[:, 4] = beat
    pitch[:, 5] = np.sqrt(beat.mean(0))
    sums = np.vstack((np.zeros((1, 12)), beat.cumsum(0)))
    t = np.arange(n)
    pos = np.zeros(n, int)
    size = np.ones(n, int)
    bar = np.zeros(n, int)
    for meter in meters:
        i, m = round(meter["beat"]), int(meter["beats_per_bar"])
        pos[i:] = (t[i:] - i) % m
        size[i:] = m
        bar[i:] = (t[i:] - i) // m
    half = np.where(size % 2 == 0, size // 2, size)
    for j, (lo, hi) in enumerate(
        (
            (t - pos, t - pos + size),
            (t - pos % half, t - pos % half + half),
            (t - 2, t + 3),
            (t - 8, t + 9),
        ),
        6,
    ):
        lo, hi = lo.clip(0, n), hi.clip(0, n)
        pitch[:, j] = np.sqrt((sums[hi] - sums[lo]) / (hi - lo)[:, None])
    x[:, 120:124] = attack.reshape(n, 4)
    x[t, 124 + pos.clip(0, 7)] = 1
    x[t, 132 + bar % 4] = 1
    x[:, 136:] = np.stack(
        [
            pos == 0,
            pos == half,
            pos == size - 1,
            size == 4,
            size == 3,
            t < size,
            t >= n - size,
            np.ones(n),
        ],
        1,
    )
    return np.column_stack((x[:, :-1], contour(notes, frames), x[:, -1])), base


def encode(a):
    frames = max(1, round(a["num_beats"] * 4))
    x, base = features(a["melody"], a["meters"], frames)
    y = np.full(len(x) * 4, NC, np.int16)
    y[frames:] = -1
    for h in a["harmony"]:
        root = (h["root_pitch_class"] - base) % 12
        q = QUALITY.get(tuple(h["root_position_intervals"]), Q - 1)
        i = max(0, round(h["onset"] * 4))
        j = min(frames, max(i + 1, round(h["offset"] * 4)))
        y[i:j] = root * Q + q
    return x, y.reshape(-1, 4), base


def prepare(path="data/Hooktheory.json.gz"):
    CACHE.mkdir(exist_ok=True, parents=True)
    with gzip.open(path, "rt") as f:
        data = json.load(f)
    artists = {}
    for split in ["TRAIN", "VALID", "TEST"]:
        xs, ys, ids, bases = [], [], [], []
        for uid, row in data.items():
            a = row["annotations"]
            if row["split"] != split or not a.get("melody") or not a.get("harmony"):
                continue
            assert artists.setdefault(row["hooktheory"]["artist"], split) == split
            x, y, base = encode(a)
            xs.append(x.astype("f2"))
            ys.append(y)
            ids.append(uid)
            bases.append(base)
        offsets = np.cumsum([0] + list(map(len, xs)))
        print(split, len(ids), offsets[-1], flush=True)
        np.savez_compressed(
            CACHE / split,
            x=np.concatenate(xs),
            y=np.concatenate(ys),
            offsets=offsets,
            ids=ids,
            bases=bases,
        )


if __name__ == "__main__":
    prepare()
