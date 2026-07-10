"""Model architecture diagram for the Chord-GPT video.

Clean top-down flow chart of the ChordGPT forward pass:

    Input tokens
        ↓
    Token + positional embedding      (vocab=1040, n_embd=128)
        ↓
    ┌──── N × Transformer Block ────┐
    │  LayerNorm                      │
    │  Causal multi-head self-attn    │  (N=4, 4 heads, 128 dim)
    │  + residual                     │
    │  LayerNorm                      │
    │  MLP  (128 → 512 → 128)         │
    │  + residual                     │
    └─────────────────────────────────┘
        ↓
    Final LayerNorm
        ↓
    LM head  (128 → 1040 logits)
        ↓
    Sample (top-k = 40, T = 1.0)  →  chord token

Output:
    experiments/results/model_architecture.png
    experiments/results/model_architecture.svg
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patches as patches

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "experiments" / "results"

N_LAYER = 4
N_HEAD = 4
N_EMBD = 128
VOCAB = 1040
PARAMS = 967_552


def add_box(ax, x, y, w, h, *, label, sub="", fill="#c8dafa",
            edge="#073642", text_color="#073642", text_fs=10, sub_fs=8):
    box = patches.FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.04,rounding_size=0.10",
        linewidth=1.6, edgecolor=edge, facecolor=fill,
    )
    ax.add_patch(box)
    label_y = y + (h * 0.18 if sub else 0)
    ax.text(x, label_y, label, ha="center", va="center",
            fontsize=text_fs, fontweight="bold", color=text_color)
    if sub:
        ax.text(x, y - h * 0.22, sub, ha="center", va="center",
                fontsize=sub_fs, color="#444", style="italic")


def down_arrow(ax, x, y_top, y_bottom, color="#444", lw=1.6):
    ax.annotate(
        "", xy=(x, y_bottom), xytext=(x, y_top),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=lw,
                        mutation_scale=18),
    )


def main() -> None:
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(10, 14))
    ax.set_xlim(0, 10)
    ax.set_ylim(-1.5, 19.5)
    ax.axis("off")
    ax.set_facecolor("#fafafa")

    # ---- Input tokens at the bottom -------------------------------------
    seq_y = 0.0
    tokens = ["BOS", "t₁", "t₂", "t₃", "t₄", "t₅", "t₆", "t₇", "t₈", "t₉"]
    tok_w, tok_h = 0.7, 0.55
    spacing = 0.08
    total_w = len(tokens) * tok_w + (len(tokens) - 1) * spacing
    x_start = 5 - total_w / 2 + tok_w / 2

    for i, tok in enumerate(tokens):
        cx = x_start + i * (tok_w + spacing)
        if i == 0:
            color, ec = "#fff2cc", "#7f6000"
        elif i % 2 == 1:
            color, ec = "#d9ead3", "#274e13"   # melody
        else:
            color, ec = "#fce5cd", "#783f04"   # chord
        rect = patches.FancyBboxPatch(
            (cx - tok_w / 2, seq_y - tok_h / 2), tok_w, tok_h,
            boxstyle="round,pad=0.02,rounding_size=0.08",
            linewidth=1.0, edgecolor=ec, facecolor=color,
        )
        ax.add_patch(rect)
        ax.text(cx, seq_y, tok, ha="center", va="center",
                fontsize=8.5, fontweight="bold", color=ec)
    ax.text(0.6, seq_y, "Input\ntokens",
            ha="right", va="center", fontsize=10, fontweight="bold")

    # ---- Token + positional embedding -----------------------------------
    emb_y = 1.6
    add_box(ax, 5, emb_y, 5.5, 0.95,
            label="Token + positional embedding",
            sub=f"vocab = {VOCAB} · n_embd = {N_EMBD}",
            fill="#cfe2f3", edge="#0b3d91", text_color="#0b3d91")
    down_arrow(ax, 5, seq_y + tok_h / 2 + 0.05, emb_y - 0.55)

    # ---- 4 × Transformer block (drawn top-down, k=0 is bottom-most) ----
    block_w, block_h = 7.0, 1.95
    block_x_left = 5 - block_w / 2
    block_bottom_y = 3.4
    block_gap_y = 0.35

    # Draw top-down so Layer 1 ends up at the top
    for k in range(N_LAYER):
        # k=0 -> bottom layer, k=N-1 -> top layer
        y_bot = block_bottom_y + k * (block_h + block_gap_y)
        y_top = y_bot + block_h

        outer = patches.FancyBboxPatch(
            (block_x_left, y_bot), block_w, block_h,
            boxstyle="round,pad=0.04,rounding_size=0.18",
            linewidth=1.8, edgecolor="#073642", facecolor="#eef3fb",
        )
        ax.add_patch(outer)
        ax.text(block_x_left + 0.25, y_top - 0.20,
                f"Layer {N_LAYER - k}",   # visually top-to-bottom = Layer 4..1
                ha="left", va="top", fontsize=11, fontweight="bold",
                color="#073642")

        # Two sub-blocks side by side
        sub_y = y_bot + 0.45
        sub_h = 0.85
        attn_w = 3.0
        mlp_w = 3.0
        attn_x = 5 - 1.6
        mlp_x = 5 + 1.6

        add_box(ax, attn_x, sub_y, attn_w, sub_h,
                label="Causal self-attention",
                sub=f"{N_HEAD} heads · {N_EMBD // N_HEAD} dim/head",
                fill="#c8dafa", text_fs=9.5, sub_fs=8)
        add_box(ax, mlp_x, sub_y, mlp_w, sub_h,
                label="MLP",
                sub=f"{N_EMBD} → 4×{N_EMBD} → {N_EMBD}  (GELU)",
                fill="#c8dafa", text_fs=9.5, sub_fs=8)

        # Residual arrows (curving up over the top of the block)
        for sub_x in (attn_x, mlp_x):
            ax.annotate(
                "", xy=(sub_x, y_top - 0.20),
                xytext=(sub_x, sub_y + sub_h / 2),
                arrowprops=dict(arrowstyle="->", color="#999",
                                lw=0.9, linestyle="--",
                                shrinkA=2, shrinkB=4),
            )

    # Arrow from embedding into bottom-most block (Layer 4)
    last_block_bot = block_bottom_y + (N_LAYER - 1) * (block_h + block_gap_y)
    down_arrow(ax, 5, emb_y + 0.55, last_block_bot + 0.05, lw=1.8)

    # ---- Final LayerNorm -------------------------------------------------
    final_ln_y = last_block_bot + block_h + 0.85
    add_box(ax, 5, final_ln_y, 5.5, 0.7,
            label="Final LayerNorm",
            sub="", fill="#fff2cc", edge="#7f6000",
            text_color="#7f6000", text_fs=10)

    # ---- LM head ---------------------------------------------------------
    lm_y = final_ln_y + 1.4
    add_box(ax, 5, lm_y, 5.5, 0.7,
            label="LM head  (Linear)",
            sub=f"{N_EMBD}  →  {VOCAB} chord logits",
            fill="#fce5cd", edge="#783f04",
            text_color="#783f04", text_fs=10)

    # ---- Sampling --------------------------------------------------------
    samp_y = lm_y + 1.4
    add_box(ax, 5, samp_y, 5.5, 0.7,
            label="Sample",
            sub="top-k = 40 · temperature = 1.0",
            fill="#d8f5c8", edge="#274e13",
            text_color="#274e13", text_fs=10)

    # ---- Chord token output ---------------------------------------------
    chord_y = samp_y + 1.2
    ax.annotate(
        "", xy=(5, chord_y + 0.3), xytext=(5, samp_y + 0.45),
        arrowprops=dict(arrowstyle="-|>", color="#444", lw=1.6,
                        mutation_scale=18),
    )
    ax.text(5, chord_y + 0.05,
            "Chord token  →  Tonnetz (F, C, Q) decode  →  relative root + quality",
            ha="center", va="center", fontsize=10, fontweight="bold",
            color="#274e13",
            bbox=dict(boxstyle="round,pad=0.5", facecolor="#d8f5c8",
                      edgecolor="#274e13", lw=1.4))

    # ---- Connecting arrows between post-stack boxes ---------------------
    down_arrow(ax, 5, last_block_bot + block_h + 0.05, final_ln_y - 0.35,
               lw=1.8)
    down_arrow(ax, 5, final_ln_y + 0.35, lm_y - 0.35, lw=1.8)
    down_arrow(ax, 5, lm_y + 0.35, samp_y - 0.35, lw=1.8)

    # ---- Title and total params -----------------------------------------
    ax.text(5, 18.9, "ChordGPT — minGPT-style Transformer",
            ha="center", fontsize=15, fontweight="bold")
    ax.text(5, 18.4,
            f"{N_LAYER} layers · {N_HEAD} heads · {N_EMBD} dim · "
            f"{PARAMS:,} parameters",
            ha="center", fontsize=11, style="italic", color="#444")

    # Save
    png = OUT_DIR / "model_architecture.png"
    svg = OUT_DIR / "model_architecture.svg"
    fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(svg, bbox_inches="tight", facecolor="white")
    print(f"✓ Wrote: {png}")
    print(f"✓ Wrote: {svg}")


if __name__ == "__main__":
    main()