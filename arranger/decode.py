"""Deterministic whole-phrase inference. No annotated key, chord or change times needed."""

from functools import lru_cache

import numpy as np
import torch

from .data import NC, Q, WEIGHTS, SHAPES, features
from .model import Arranger
from .pulse import paired, scale_notes

MODELS = ("temporal", "melody", "cycle", "phrase", "hybrid", "contour")
RHYTHMS = ("free", "compound", "bar", "adaptive")
NAMES = "C C# D Eb E F F# G Ab A Bb B".split()


@lru_cache(maxsize=8)
def load(name):
    state = torch.load(WEIGHTS / f"{name}.pt", map_location="cpu", weights_only=True)
    net = Arranger(**state["config"])
    net.load_state_dict(state["model"])
    return net.eval()


@torch.inference_mode()
def predict(net, x):
    # Bound memory for long files. Overlap keeps context on both sides of a seam.
    if x.size(1) > 192:
        chunks = []
        for start in range(0, x.size(1), 96):
            a = max(0, start - 48)
            chunks.append(
                tuple(y[:, start - a : start - a + 96] for y in predict(net, x[:, a : start + 144]))
            )
        return tuple(torch.cat(parts, 1) for parts in zip(*chunks))
    root, quality, change = net(x)
    return root.log_softmax(-1), quality.log_softmax(-1), change


def ensemble(outputs, weights):
    if len(outputs) == 1:
        return outputs[0]
    return tuple(
        sum(w * t for w, t in zip(mix, group, strict=True)) / sum(mix)
        for mix, group in zip(weights, zip(*outputs), strict=True)
    )


def segments(values):
    cuts = np.r_[0, np.flatnonzero(np.diff(values)) + 1, len(values)]
    for a, b in zip(cuts, cuts[1:]):
        yield int(a), int(b), int(values[a])


def path(scores, change, transition):
    """Viterbi. A change earns the predicted boundary log-odds plus a transition prior."""
    prev = scores[0]
    trace = np.empty_like(scores, dtype=np.int16)
    diag = np.arange(scores.shape[1])
    for i in range(1, len(scores)):
        candidate = prev[:, None] + transition + change[i]
        candidate[diag, diag] = prev
        trace[i] = candidate.argmax(0)
        prev = candidate[trace[i], diag] + scores[i]
    out = np.empty(len(scores), dtype=int)
    out[-1] = prev.argmax()
    for i in range(len(scores) - 1, 0, -1):
        out[i - 1] = trace[i, out[i]]
    return out


@lru_cache(maxsize=1)
def transitions():
    with np.load(WEIGHTS / "transitions.npz") as f:
        return f["motion"], f["assoc"]


@lru_cache(maxsize=1)
def chord_tones():
    tones = np.zeros((NC + 1, 12), dtype=np.float32)
    for c in range(NC):
        notes = np.cumsum((0,) + list(SHAPES.values())[c % Q])
        tones[c, (notes + c // Q) % 12] = 1
    return tones


def change_grid(meters, frames, rhythm):
    """Allowed label boundaries, with phase reset at each MIDI meter event."""
    if rhythm not in RHYTHMS:
        raise ValueError(f"Unknown harmonic rhythm: {rhythm}")
    allowed = np.ones(frames, dtype=bool)
    if rhythm in ("free", "adaptive"):
        return allowed
    for k, meter in enumerate(meters):
        start = round(meter["beat"] * 4)
        stop = round(meters[k + 1]["beat"] * 4) if k + 1 < len(meters) else frames
        group = int(meter["beats_per_bar"])
        if rhythm == "compound":
            if meter["beat_unit"] != 8 or group not in (6, 9, 12):
                continue
            group = 3
        allowed[start:stop] = False
        allowed[start : stop : 4 * group] = True
    return allowed


def decode(
    outputs,
    frames,
    chroma,
    quality_weight=0.65,
    boundary=2.5,
    bonus=2.0,
    prior=0.6,
    pair=0.6,
    fit=0.5,
    *,
    allowed=None,
    closure=0.0,
):
    root, quality, changes = outputs
    root = root.reshape(-1, 13)[:frames]
    quality = np.repeat(quality, 4, axis=0)[:frames]
    # 'other' has no unique playable voicing. Keep N.C. as its own state.
    quality[..., -1] = -1e6
    joint = (root[:, :12, None] + quality_weight * quality).reshape(frames, NC)
    scores = np.column_stack((joint, root[:, 12]))
    scores += fit * (chroma @ chord_tones().T)
    # Reuse the union of local candidates so sustained chords can span a passing note.
    ids = np.unique(np.argpartition(-scores, 4, axis=1)[:, :4])
    motion, assoc = transitions()
    ix = np.ix_(ids, ids)
    transition = prior * motion[ix] + pair * assoc[ix]
    steps = changes.ravel()[:frames] * boundary + bonus
    if allowed is not None:
        # Only off-diagonal transitions are masked. Holding a chord is always legal.
        steps[~allowed] = -np.inf
    labels = ids[path(scores[:, ids], steps, transition)]
    if closure and labels[0] < NC and labels[0] // Q == labels[-1] // Q:
        # Favor a return to the opening triad only for ambiguous major/minor endings.
        if {labels[0] % Q, labels[-1] % Q} == {0, 1}:
            start = np.flatnonzero(labels != labels[-1])[-1] + 1
            scores[start:, labels[0]] += closure
            labels = ids[path(scores[:, ids], steps, transition)]
    return labels


def harmonize(notes, meters, frames, *, rhythm="free"):
    # A pair of short 6/8 bars can represent one six-step phrase. Rescale the
    # analysis clock only, preserving original MIDI ticks and all source tracks.
    original_frames = frames
    scale = 2 if rhythm == "adaptive" and paired(notes, meters, frames) else 1
    if scale == 2:
        notes = scale_notes(notes, 0.5)
        frames = (frames + 1) // 2
    allowed = change_grid(meters, frames, rhythm)
    x, base = features(notes, meters, frames)
    tensor = torch.from_numpy(x.astype(np.float16).astype(np.float32)).unsqueeze(0)
    outputs = ensemble([predict(load(name), tensor) for name in MODELS], WEIGHTS_MIX)
    labels = decode(
        [t[0].numpy() for t in outputs],
        frames,
        x[:, :48].reshape(-1, 12)[:frames],
        allowed=allowed,
        closure=0.35 if scale == 2 else 0.0,
    )
    return [
        (a * scale, min(original_frames, b * scale), (c // Q + base) % 12, c % Q)
        for a, b, c in segments(labels)
        if c != NC
    ]


def symbol(root, q):
    return NAMES[root] + list(SHAPES)[q]


# Per-head weights, fitted on VALID by arranger.calibrate in MODELS order.
WEIGHTS_MIX = (
    (0.2010, 0.2323, 0.2785, 0.0435, 0.0129, 0.2319),
    (0.0001, 0.2327, 0.3960, 0.1297, 0.0979, 0.1437),
    (0.2326, 0.3162, 0.1840, 0.1410, 0.1263, 0.0000),
)
