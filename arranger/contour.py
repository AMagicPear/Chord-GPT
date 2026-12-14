"""Transpose-invariant register, motion and articulation cues for each sixteenth."""

import numpy as np


def contour(notes, frames):
    out = np.zeros(((frames + 3) // 4 * 4, 4), np.float32)
    pitches = np.array([n.get("octave", 0) * 12 + n["pitch_class"] for n in notes])
    median = np.median(pitches)
    for i, note in enumerate(notes):
        a = min(frames - 1, max(0, round(note["onset"] * 4)))
        b = min(frames, max(a + 1, round(note["offset"] * 4)))
        out[a:b, 0] = (pitches[i] - median) / 7
        out[a:b, 1] = (pitches[i] - pitches[max(0, i - 1)]) / 5
        out[a:b, 2] = np.log2(b - a) / 3
        out[b - 1, 3] = 1
    return out.clip(-2, 2).reshape(-1, 16)
