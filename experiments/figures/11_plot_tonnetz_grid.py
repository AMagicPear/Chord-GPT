"""Static Tonnetz lattice figure for the Chord-GPT explainer video.

Plots a 13×5 grid where each cell is one (F, C) coordinate. Major-quality
chords are drawn as filled circles at the cell centres with their
relative-root label; the 12 dominant "I" positions form the outer
ring and the I-IV-V-I triangle is overlaid as an animated path
(saved as a separate frame file for use in the slide deck).

Output:
    experiments/results/tonnetz_grid.png       (full lattice with annotations)
    experiments/results/tonnetz_grid_ivvi.png  (just the lattice + triangle path)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches

# ---- Coordinate math (mirrors src/tonnetz.py) --------------------------
NUM_FIFTHS = 13
NUM_THIRDS = 5
TONNETZ_FIFTHS_MIN = -6
TONNETZ_THIRDS_MIN = -2
QUALITY_NAMES = (
    "major", "minor", "dom7", "maj7", "min7", "dim", "dim7", "aug",
    "sus2", "sus4", "m7b5", "maj9", "min9", "dom9", "add9", "other",
)


def relative_to_fifths(r: int) -> int:
    return ((r * 7) % 12) - (12 if ((r * 7) % 12) > 6 else 0)


def relative_to_thirds(r: int, quality_id: int) -> int:
    """Major-third position. Minor qualities shift up by one (Neo-Riemannian R)."""
    base = (r % 3) - 1
    return base + (1 if QUALITY_NAMES[quality_id] == "minor" else 0)


def chord_label(r: int, quality_id: int) -> str:
    pc_names = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"]
    quality = QUALITY_NAMES[quality_id]
    if quality == "major":
        suffix = ""
    elif quality == "minor":
        suffix = "m"
    elif quality == "dom7":
        suffix = "7"
    elif quality == "maj7":
        suffix = "maj7"
    elif quality == "min7":
        suffix = "m7"
    elif quality == "dim":
        suffix = "°"
    elif quality == "dim7":
        suffix = "°7"
    elif quality == "aug":
        suffix = "+"
    else:
        suffix = f"({quality})"
    return pc_names[r] + suffix


# ---- Style --------------------------------------------------------------
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.spines.bottom": False,
})
BG = "#fafafa"
GRID = "#cccccc"
MAJOR = "#1f77b4"
MINOR = "#d6604d"
TEXT = "#222222"
HILITE = "#ff7f0e"


def draw_lattice(ax, *, show_labels: bool = True, highlight_ivvi: bool = True) -> None:
    ax.set_facecolor(BG)

    # Grid lines
    for f in range(NUM_FIFTHS):
        ax.axvline(f - 0.5, color=GRID, lw=0.6, zorder=0)
    for c in range(NUM_THIRDS):
        ax.axhline(c - 0.5, color=GRID, lw=0.6, zorder=0)

    # Major-quality chords (Q = 0): plot all 12 keys at their (F, C) position
    for r in range(12):
        f = relative_to_fifths(r)
        c = relative_to_thirds(r, 0) - TONNETZ_THIRDS_MIN
        f_idx = f - TONNETZ_FIFTHS_MIN
        circle = patches.Circle(
            (f_idx, c), 0.32, facecolor=MAJOR, edgecolor="white",
            linewidth=1.4, zorder=2,
        )
        ax.add_patch(circle)
        if show_labels:
            ax.text(f_idx, c, chord_label(r, 0),
                    ha="center", va="center", color="white",
                    fontsize=8.5, fontweight="bold", zorder=3)

    # Minor-quality chords (Q = 1) — relative minor of each major
    minor_positions = []
    for r in range(12):
        f = relative_to_fifths(r)
        c = relative_to_thirds(r, 1) - TONNETZ_THIRDS_MIN
        f_idx = f - TONNETZ_FIFTHS_MIN
        circle = patches.Circle(
            (f_idx, c), 0.22, facecolor=MINOR, edgecolor="white",
            linewidth=1.0, zorder=2, alpha=0.85,
        )
        ax.add_patch(circle)
        if show_labels:
            ax.text(f_idx, c, chord_label(r, 1),
                    ha="center", va="center", color="white",
                    fontsize=7, zorder=3)
        minor_positions.append((f_idx, c))

    # Axis ticks: F (fifths) and C (thirds)
    f_ticks = list(range(NUM_FIFTHS))
    c_ticks = list(range(NUM_THIRDS))
    f_labels = [str(TONNETZ_FIFTHS_MIN + i) for i in f_ticks]
    c_labels = [str(TONNETZ_THIRDS_MIN + i) for i in c_ticks]
    ax.set_xticks(f_ticks)
    ax.set_xticklabels(f_labels, fontsize=9)
    ax.set_yticks(c_ticks)
    ax.set_yticklabels(c_labels, fontsize=9)
    ax.set_xlim(-0.7, NUM_FIFTHS - 0.3)
    ax.set_ylim(-0.7, NUM_THIRDS - 0.3)
    ax.set_aspect("equal")
    ax.tick_params(length=0)
    ax.set_xlabel("F (fifths distance from tonic)", fontsize=10, labelpad=8)
    ax.set_ylabel("C (major-thirds distance from tonic)", fontsize=10, labelpad=8)

    # Legend
    ax.scatter([], [], s=180, c=MAJOR, edgecolor="white", label="Major chord")
    ax.scatter([], [], s=110, c=MINOR, edgecolor="white", label="Minor chord (relative)")
    leg = ax.legend(loc="upper left", framealpha=0.92, fontsize=9, handletextpad=0.4)

    # I-IV-V-I triangle overlay for C major (the canonical demo)
    if highlight_ivvi:
        c_pos = (relative_to_fifths(0) - TONNETZ_FIFTHS_MIN,
                 relative_to_thirds(0, 0) - TONNETZ_THIRDS_MIN)
        f_pos = (relative_to_fifths(5) - TONNETZ_FIFTHS_MIN,
                 relative_to_thirds(5, 0) - TONNETZ_THIRDS_MIN)
        g_pos = (relative_to_fifths(7) - TONNETZ_FIFTHS_MIN,
                 relative_to_thirds(7, 0) - TONNETZ_THIRDS_MIN)

        tri = patches.Polygon(
            [c_pos, f_pos, g_pos], closed=True,
            fill=False, edgecolor=HILITE, linewidth=2.5, linestyle="-",
            zorder=4,
        )
        ax.add_patch(tri)

        # Annotate corners with function labels
        for (x, y), label in zip([c_pos, f_pos, g_pos], ["I", "IV", "V"]):
            ax.annotate(
                label, (x, y), xytext=(x, y + 0.55),
                ha="center", fontsize=11, fontweight="bold", color=HILITE,
                arrowprops=dict(arrowstyle="-", color=HILITE, lw=1.2),
            )


# ---- Figure 1: full annotated lattice -----------------------------------
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "experiments" / "results"
OUT.mkdir(parents=True, exist_ok=True)

fig, ax = plt.subplots(figsize=(11, 5.5))
draw_lattice(ax)
ax.set_title(
    "Tonnetz lattice for Chord-GPT\n"
    "13 (fifths) × 5 (major-thirds) × 16 (qualities) = 1 040 chord tokens",
    fontsize=12, fontweight="bold", pad=10,
)
fig.tight_layout()
fig.savefig(OUT / "tonnetz_grid.png", dpi=300, bbox_inches="tight",
            facecolor="white")
print(f"✓ Wrote: {OUT / 'tonnetz_grid.png'}")

# ---- Figure 2: cleaner lattice without minor chords (better for the
#      triangle-overlay slide) --------------------------------------------
fig2, ax2 = plt.subplots(figsize=(10, 5))
# Only majors, with bigger markers
for r in range(12):
    f = relative_to_fifths(r)
    c = relative_to_thirds(r, 0) - TONNETZ_THIRDS_MIN
    f_idx = f - TONNETZ_FIFTHS_MIN
    circle = patches.Circle(
        (f_idx, c), 0.40, facecolor=MAJOR, edgecolor="white",
        linewidth=2, zorder=2,
    )
    ax2.add_patch(circle)
    ax2.text(f_idx, c, chord_label(r, 0),
             ha="center", va="center", color="white",
             fontsize=10, fontweight="bold", zorder=3)

# Triangle
c_pos = (relative_to_fifths(0) - TONNETZ_FIFTHS_MIN,
         relative_to_thirds(0, 0) - TONNETZ_THIRDS_MIN)
f_pos = (relative_to_fifths(5) - TONNETZ_FIFTHS_MIN,
         relative_to_thirds(5, 0) - TONNETZ_THIRDS_MIN)
g_pos = (relative_to_fifths(7) - TONNETZ_FIFTHS_MIN,
         relative_to_thirds(7, 0) - TONNETZ_THIRDS_MIN)

tri = patches.Polygon(
    [c_pos, f_pos, g_pos], closed=True,
    fill=False, edgecolor=HILITE, linewidth=3, linestyle="-", zorder=4,
)
ax2.add_patch(tri)

for (x, y), label in zip([c_pos, f_pos, g_pos], ["I  (C)", "IV (F)", "V  (G)"]):
    ax2.annotate(
        label, (x, y), xytext=(x, y + 0.65),
        ha="center", fontsize=12, fontweight="bold", color=HILITE,
        arrowprops=dict(arrowstyle="-", color=HILITE, lw=1.5),
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white",
                  edgecolor=HILITE, lw=1.2),
    )

# Axis ticks
f_ticks = list(range(NUM_FIFTHS))
c_ticks = list(range(NUM_THIRDS))
f_labels = [str(TONNETZ_FIFTHS_MIN + i) for i in f_ticks]
c_labels = [str(TONNETZ_THIRDS_MIN + i) for i in c_ticks]
ax2.set_xticks(f_ticks)
ax2.set_xticklabels(f_labels, fontsize=10)
ax2.set_yticks(c_ticks)
ax2.set_yticklabels(c_labels, fontsize=10)
ax2.set_xlim(-0.7, NUM_FIFTHS - 0.3)
ax2.set_ylim(-0.7, NUM_THIRDS - 0.3)
ax2.set_aspect("equal")
ax2.tick_params(length=0)
ax2.set_xlabel("F-axis:  +1 = up a perfect fifth", fontsize=11, labelpad=8)
ax2.set_ylabel("C-axis:  +1 = up a major third", fontsize=11, labelpad=8)

# Grid lines
for f in range(NUM_FIFTHS):
    ax2.axvline(f - 0.5, color=GRID, lw=0.6, zorder=0)
for c in range(NUM_THIRDS):
    ax2.axhline(c - 0.5, color=GRID, lw=0.6, zorder=0)

ax2.set_facecolor(BG)
ax2.set_title(
    "Voice leading = short paths in the lattice\n"
    "C major's I → IV → V traces a triangle",
    fontsize=13, fontweight="bold", pad=12,
)
ax2.text(
    6, -0.95, "Triangle edges = 1 chord-change in C major's I-IV-V-I",
    ha="center", fontsize=10, style="italic", color=HILITE,
)
fig2.tight_layout()
fig2.savefig(OUT / "tonnetz_grid_ivvi.png", dpi=300, bbox_inches="tight",
             facecolor="white")
print(f"✓ Wrote: {OUT / 'tonnetz_grid_ivvi.png'}")