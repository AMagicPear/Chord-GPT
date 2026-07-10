"""Chord-prediction quality vs sampling temperature.

Computes, at each temperature T, two quantities:

  1. JSD vs GT transition distribution (already measured in script 18)
  2. Mean negative-log-likelihood of GT chords under the temperature-
     scaled model distribution.  This is the "music quality" proxy: if
     the model assigns high probability to the GT chord for a given
     melody, the model 'understands' what chord the melody wants.

Together they answer "why does low T sound better even though high T
matches GT transitions better?":

  - JSD asks "does the model sample chord A then chord B with the same
    frequency as pop music?"  High T helps because higher T → flatter
    sampling → higher entropy → more diverse samples → matches GT's
    spread better.

  - NLL asks "for the GT chord at this position, how probable is it under
    the model?"  Low T helps because the model was trained at T=1.0
    and the melody conditioning is best exploited by picking the model's
    most-likely chord.

Output:
    experiments/results/chord_quality_vs_temperature.png
    experiments/results/chord_quality_vs_temperature.json
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "cache"
CKPT = ROOT / "checkpoints" / "best_unified.pt"
OUT_DIR = ROOT / "experiments" / "results"

PC_NAMES = ["C", "C♯", "D", "E♭", "E", "F", "F♯", "G", "A♭", "A", "B♭", "B"]

TEMPERATURES = [0.3, 0.5, 0.7, 1.0, 1.3, 1.5, 1.7, 2.0]
N_SONGS = 130
BLOCK_SIZE = 256


def row_normalise(counts: np.ndarray) -> np.ndarray:
    out = np.zeros_like(counts, dtype=np.float64)
    rs = counts.sum(axis=1, keepdims=True)
    mask = rs[:, 0] > 0
    out[mask] = counts[mask] / rs[mask]
    return out


def jsd(p: np.ndarray, q: np.ndarray, eps: float = 1e-12) -> float:
    def _kl(a, b):
        out = 0.0
        for i in range(a.shape[0]):
            ai = a[i]
            if ai.sum() == 0:
                continue
            for j in range(a.shape[1]):
                if ai[j] <= 0:
                    continue
                out += ai[j] * np.log((ai[j] + eps) / (b[i, j] + eps))
        return out
    m = 0.5 * (p + q)
    return 0.5 * (_kl(p, m) + _kl(q, m))


def load_test_songs(n_songs: int) -> list[dict]:
    p = CACHE / "raw_hooktheory_test.pkl"
    with p.open("rb") as f:
        data = pickle.load(f)
    if isinstance(data, dict):
        songs = list(data.values())
    else:
        songs = list(data)
    return [s for s in songs if isinstance(s, dict)][:n_songs]


def evaluate_quality(model, device, songs: list[dict]) -> dict[float, dict]:
    """For each temperature, compute:
        - mean NLL of GT chord tokens (only chord positions)
        - top-1 / top-5 / top-40 accuracy (does GT fall in top-k of model?)
    """
    import torch
    import torch.nn.functional as F
    from src.melody_parser import (song_to_unrolled_sequence,
                                   MELODY_TOKEN_OFFSET)

    results = {}
    for T in TEMPERATURES:
        nlls: list[float] = []
        top1_correct = 0
        top5_correct = 0
        top40_correct = 0
        n_positions = 0

        model.eval()
        with torch.no_grad():
            for song in songs:
                melody = song.get("melody", [])
                harmony = song.get("harmony", [])
                tonic = song.get("tonic", 0)
                if len(melody) < 4 or not harmony:
                    continue
                try:
                    seq = song_to_unrolled_sequence(
                        melody, harmony, song.get("num_beats", 16),
                        tonic_pitch_class=tonic,
                    )
                except Exception:
                    continue
                seq = seq[:BLOCK_SIZE]
                x = torch.tensor([seq], dtype=torch.long, device=device)
                try:
                    logits, _ = model(x)
                except Exception:
                    continue
                # logits: (1, T, vocab) — temperature-scaled
                scaled = logits[0] / max(T, 1e-5)
                log_probs = F.log_softmax(scaled, dim=-1)  # (T, vocab)
                probs = log_probs.exp()

                # Evaluate at every chord position
                # log_probs[t] is the model's distribution over the NEXT
                # token (i.e. position t+1), given the prefix seq[:t+1].
                # To evaluate P(seq[t] | seq[:t]) we want log_probs[t-1].
                for t in range(1, len(seq)):  # start at 1: there's no t-1=0 prediction? actually log_probs[0] exists — but BOS context
                    gt_tok = seq[t]
                    if gt_tok < MELODY_TOKEN_OFFSET:
                        continue
                    n_positions += 1
                    # The model output at position t-1 predicts seq[t]
                    lp = log_probs[t - 1, gt_tok].item()
                    nlls.append(-lp)
                    # top-k: does GT fall in the top-k of the model's
                    # prediction at position t-1?
                    topk = torch.topk(probs[t - 1], 40).indices.cpu().tolist()
                    if gt_tok == topk[0]:
                        top1_correct += 1
                    if gt_tok in topk[:5]:
                        top5_correct += 1
                    if gt_tok in topk:
                        top40_correct += 1

        n = max(n_positions, 1)
        mean_nll = float(np.mean(nlls)) if nlls else float("nan")
        perplexity = float(np.exp(mean_nll)) if nlls else float("nan")
        results[T] = {
            "mean_nll": mean_nll,
            "perplexity": perplexity,
            "top1_acc": top1_correct / n,
            "top5_acc": top5_correct / n,
            "top40_acc": top40_correct / n,
            "n_positions": n_positions,
        }
        print(f"  T={T}:  NLL={mean_nll:.4f}  perplexity={perplexity:.2f}  "
              f"top-1={results[T]['top1_acc']*100:.1f}%  "
              f"top-5={results[T]['top5_acc']*100:.1f}%  "
              f"top-40={results[T]['top40_acc']*100:.1f}%  "
              f"({n_positions:,} chord positions)")
    return results


def plot_quality_vs_jsd(quality: dict[float, dict],
                        jsd_data: dict[float, float],
                        out_png: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))

    Ts = sorted(quality.keys())
    nll = [quality[T]["mean_nll"] for T in Ts]
    perp = [quality[T]["perplexity"] for T in Ts]
    t1 = [quality[T]["top1_acc"] * 100 for T in Ts]
    t5 = [quality[T]["top5_acc"] * 100 for T in Ts]
    jsds = [jsd_data.get(T, None) for T in Ts]

    # Panel 1: NLL vs T
    ax = axes[0]
    ax.plot(Ts, nll, "-o", color="#d6604d", lw=2, ms=8)
    k = int(np.argmin(nll))
    ax.scatter([Ts[k]], [nll[k]], s=200, color="#d6604d",
               marker="*", zorder=5, edgecolor="black", lw=1)
    ax.annotate(f"min NLL at T = {Ts[k]}",
                xy=(Ts[k], nll[k]),
                xytext=(Ts[k] + 0.15, nll[k] + 0.15),
                fontsize=10, fontweight="bold", color="#a00",
                arrowprops=dict(arrowstyle="->", color="#a00"))
    ax.set_xlabel("Temperature", fontsize=11)
    ax.set_ylabel("Mean negative log-likelihood of GT chords", fontsize=10)
    ax.set_title("Music-quality proxy: lower NLL = better\n"
                 "(model assigns higher prob to the GT chord)",
                 fontsize=10, pad=8)
    ax.grid(alpha=0.3, linestyle="--")
    ax.axvline(1.0, color="#999999", linestyle=":", lw=1,
               label="training temperature = 1.0")
    ax.legend(loc="upper left", fontsize=9)

    # Panel 2: top-k accuracy vs T
    ax = axes[1]
    ax.plot(Ts, t1, "-o", color="#1f77b4", lw=2, ms=8, label="top-1")
    ax.plot(Ts, t5, "-s", color="#2ca02c", lw=2, ms=8, label="top-5")
    ax.axvline(1.0, color="#999999", linestyle=":", lw=1,
               label="training T = 1.0")
    ax.set_xlabel("Temperature", fontsize=11)
    ax.set_ylabel("Accuracy (%)", fontsize=10)
    ax.set_title("Is the GT chord in the model's top-k predictions?",
                 fontsize=10, pad=8)
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(alpha=0.3, linestyle="--")

    # Panel 3: dual axis - JSD vs NLL
    ax = axes[2]
    ax.plot(Ts, nll, "-o", color="#d6604d", lw=2, ms=8,
            label="NLL (quality ↑ when ↓)")
    ax.set_xlabel("Temperature", fontsize=11)
    ax.set_ylabel("Mean NLL of GT chords", color="#d6604d", fontsize=10)
    ax.tick_params(axis="y", colors="#d6604d")
    k = int(np.argmin(nll))
    ax.scatter([Ts[k]], [nll[k]], s=180, color="#d6604d",
               marker="*", zorder=5, edgecolor="black")

    ax2 = ax.twinx()
    valid_jsd = [(T, j) for T, j in zip(Ts, jsds) if j is not None]
    if valid_jsd:
        Ts2, jsds2 = zip(*valid_jsd)
        ax2.plot(Ts2, jsds2, "-s", color="#1f77b4", lw=2, ms=8,
                 label="JSD vs GT (distribution match ↑ when ↓)")
        ax2.set_ylabel("JSD vs GT transition distribution", color="#1f77b4",
                       fontsize=10)
        ax2.tick_params(axis="y", colors="#1f77b4")
        k2 = int(np.argmin(jsds2))
        ax2.scatter([Ts2[k2]], [jsds2[k2]], s=180, color="#1f77b4",
                    marker="*", zorder=5, edgecolor="black")

    ax.set_title("Two metrics move in OPPOSITE directions\n"
                 "→ 'best T' depends on what you optimise for",
                 fontsize=10, pad=8)
    ax.grid(alpha=0.3, linestyle="--")

    # Combined legend
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper center",
              fontsize=9, framealpha=0.92)

    fig.suptitle(
        "Why low T sounds better than what JSD predicts",
        fontsize=13, fontweight="bold", y=1.02,
    )
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight", facecolor="white")
    print(f"\n✓ Wrote: {out_png}")


def main() -> int:
    import torch
    sys.path.insert(0, str(ROOT))
    from src.model import GPTConfig, ChordGPT

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"device: {device}")

    ckpt = torch.load(CKPT, map_location=device, weights_only=False)
    cfg_dict = ckpt["config"] if isinstance(ckpt, dict) and "config" in ckpt else ckpt
    cfg = GPTConfig(**cfg_dict) if isinstance(cfg_dict, dict) else cfg_dict
    model = ChordGPT(cfg).to(device)
    if isinstance(ckpt, dict) and "model" in ckpt:
        model.load_state_dict(ckpt["model"])
    else:
        model.load_state_dict(ckpt)
    model.eval()

    print(f"loading {N_SONGS} test songs…")
    songs = load_test_songs(N_SONGS)

    print(f"evaluating chord-quality at T ∈ {TEMPERATURES}…")
    quality = evaluate_quality(model, device, songs)

    # Load existing JSD results from script 18
    jsd_path = OUT_DIR / "chord_transition_temperature.json"
    jsd_data = {}
    if jsd_path.exists():
        j = json.loads(jsd_path.read_text())
        for T, jv in zip(j["temperatures"], j["jsd_vs_gt"]):
            jsd_data[T] = jv
        print(f"loaded JSD data from {jsd_path}")
    else:
        print(f"⚠ no JSD data at {jsd_path}, run script 18 first")

    # Save
    out_json = OUT_DIR / "chord_quality_vs_temperature.json"
    out_json.write_text(json.dumps({
        "temperatures": TEMPERATURES,
        "quality": {str(T): quality[T] for T in TEMPERATURES},
        "jsd_data": {str(T): jsd_data[T] for T in TEMPERATURES
                     if T in jsd_data},
    }, indent=2))
    print(f"\n✓ Wrote: {out_json}")

    plot_quality_vs_jsd(quality, jsd_data,
                        OUT_DIR / "chord_quality_vs_temperature.png")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())