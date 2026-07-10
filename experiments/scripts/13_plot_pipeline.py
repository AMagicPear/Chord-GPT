"""Inference-pipeline diagram for the Chord-GPT video.

Renders the full melody→chord pipeline as labelled boxes connected by
arrows, with the data shape (and approximate size) annotated under each
box. Designed to look like a textbook figure but be readable in a
B-station explainer segment.

Output:
    experiments/results/inference_pipeline.png
    experiments/results/inference_pipeline.svg
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "experiments" / "results"

# Stage definitions: (label, sub_label, fill_color, text_color)
STAGES = [
    ("User MIDI\nmelody",         "input.mid\n~30 s",         "#cfe2f3", "#0b3d91"),
    ("Key detector\n(K-S alg.)",  "12 major /\n12 minor",     "#fff2cc", "#7f6000"),
    ("Subtract tonic\n→ relative", "note − tonic\nmod 12",     "#fff2cc", "#7f6000"),
    ("Frame-aligned\nsequence",   "BOS mel·chord\n··· BAR EOS", "#d9ead3", "#274e13"),
    ("ChordGPT\n4L · 4H · 128d",   "100 M param\nautoregressive", "#c8dafa", "#073642"),
    ("Decode →\nrelative root",   "1040 chord\nvocab",         "#fce5cd", "#783f04"),
    ("Add tonic\n→ absolute",      "musicpy\nchord objects",   "#fce5cd", "#783f04"),
    ("2-track MIDI\n(melody + chords)", "output.mid\nLogic / Cubase ready", "#d8f5c8", "#274e13"),
]


def draw_box(ax, x, y, w, h, *, label, sub, fill, edge) -> patches.FancyBboxPatch:
    """Draw a rounded rectangle and return the patch."""
    box = patches.FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.15",
        linewidth=1.5, edgecolor=edge, facecolor=fill,
    )
    ax.add_patch(box)
    ax.text(x, y + 0.18, label, ha="center", va="center",
            fontsize=10, fontweight="bold", color=edge)
    ax.text(x, y - 0.30, sub, ha="center", va="center",
            fontsize=8, color="#444", style="italic")
    return box


def main() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans"})

    fig, ax = plt.subplots(figsize=(16, 4.5))

    n = len(STAGES)
    box_w, box_h = 1.65, 1.4
    gap = 0.35
    total_w = n * box_w + (n - 1) * gap
    x0 = -total_w / 2 + box_w / 2

    # Boxes
    positions = []
    for i, (label, sub, fill, edge) in enumerate(STAGES):
        cx = x0 + i * (box_w + gap)
        positions.append(cx)
        draw_box(ax, cx, 0, box_w, box_h, label=label, sub=sub,
                 fill=fill, edge=edge)

    # Arrows between boxes
    arrow_kw = dict(arrowstyle="-|>", color="#333", lw=1.6,
                    mutation_scale=18)
    for i in range(n - 1):
        ax.annotate(
            "", xy=(positions[i + 1] - box_w / 2 - 0.02, 0),
            xytext=(positions[i] + box_w / 2 + 0.02, 0),
            arrowprops=arrow_kw,
        )

    # Group brackets: "preprocessing" / "model" / "postprocessing"
    bracket_y = -box_h / 2 - 0.55
    bracket_kw = dict(color="#666", lw=1.2)

    def bracket(x_start, x_end, label):
        ax.plot([x_start, x_start, x_end, x_end],
                [bracket_y - 0.15, bracket_y - 0.05,
                 bracket_y - 0.05, bracket_y - 0.15],
                **bracket_kw)
        ax.text((x_start + x_end) / 2, bracket_y - 0.30, label,
                ha="center", va="top", fontsize=9, color="#444",
                fontweight="bold")

    bracket(positions[0] - box_w / 2, positions[2] + box_w / 2, "preprocessing")
    bracket(positions[3] - box_w / 2, positions[4] + box_w / 2, "model")
    bracket(positions[5] - box_w / 2, positions[7] + box_w / 2, "postprocessing")

    # Title + annotation
    ax.set_title(
        "Chord-GPT inference pipeline:  MIDI melody  →  chord progression in the user's key",
        fontsize=13, fontweight="bold", pad=10,
    )
    ax.text(0, 1.6,
            "End-to-end ≈ 3 s on a single CPU core; ~0.5 s on Apple Silicon",
            ha="center", fontsize=10, style="italic", color="#555")

    ax.set_xlim(-total_w / 2 - 0.3, total_w / 2 + 0.3)
    ax.set_ylim(-1.7, 1.8)
    ax.set_aspect("equal")
    ax.axis("off")

    fig.tight_layout()
    png = OUT_DIR / "inference_pipeline.png"
    svg = OUT_DIR / "inference_pipeline.svg"
    fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(svg, bbox_inches="tight", facecolor="white")
    print(f"✓ Wrote: {png}")
    print(f"✓ Wrote: {svg}")


if __name__ == "__main__":
    main()