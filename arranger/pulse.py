"""Identify stretched notation from attack and duration statistics alone."""

from functools import lru_cache

import numpy as np

from .data import WEIGHTS


def pulse_features(notes, frames):
    onset = np.array([v["onset"] for v in notes])
    end = np.array([v["offset"] for v in notes])
    x = np.rint(onset * 4)
    d = np.rint((end - onset) * 4)
    return np.array(
        [
            np.log(24 * len(notes) / frames),
            np.log((np.mean(d) + 1) / 4),
            (x % 4 == 0).mean(),
            (x % 8 == 0).mean(),
            (x % 12 == 0).mean(),
            (d % 8 == 0).mean(),
            (d == 8).mean(),
            (x % 24 == 0).mean(),
            (d < 4).mean(),
            (x % 2 == 0).mean(),
            (d % 4 == 0).mean(),
            (x % 6 == 0).mean(),
            1.0,
        ]
    )


def scale_notes(notes, factor):
    return [dict(v, onset=v["onset"] * factor, offset=v["offset"] * factor) for v in notes]


@lru_cache(maxsize=1)
def weights():
    return np.load(WEIGHTS / "pulse.npy")


def paired(notes, meters, frames):
    if len(meters) != 1 or frames < 96 or len(notes) < 8:
        return False
    m = meters[0]
    if (m["beat"], m["beats_per_bar"], m.get("beat_unit")) != (0, 6, 8):
        return False
    # 4:1 odds under balanced training. Leave ambiguous and mixed meters alone.
    return bool(pulse_features(notes, frames) @ weights() > np.log(4))
