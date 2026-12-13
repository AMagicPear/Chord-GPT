#!/usr/bin/env python3
"""One-command melody harmonization using the trained EquiHarm Hybrid C12-Equivariant Ensemble.

Usage:
    # Default: full 5-model Hybrid C12-Equivariant Ensemble (highest quality)
    python scripts/harmonize_equiharm.py --midi data/F.mid

    # Fast single-model mode (13 MB checkpoint, exact C12-equivariant, <0.5s on CPU/MPS)
    python scripts/harmonize_equiharm.py --midi data/F.mid --fast

    # Creative variation sampling (use AR-V2 with temperature & seed)
    python scripts/harmonize_equiharm.py --midi data/seeyou.mid --temperature 0.85 --seed 7

    # Fixed harmonic rhythm (e.g. 2 chords per bar)
    python scripts/harmonize_equiharm.py --midi data/green.mid --chords-per-bar 2
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from harmonizer.harmonize_cli import harmonize_midi_file

CKPT_DIR = ROOT / "checkpoints" / "equiharm"

DEFAULT_MASKED_CKPTS = [
    CKPT_DIR / "equiharm_masked_v1_d96.pt",
    CKPT_DIR / "equiharm_masked_v2_d128.pt",
    CKPT_DIR / "equiharm_masked_v2_aug_d128.pt",
    CKPT_DIR / "equiharm_masked_v2_wide_d160.pt",
]
DEFAULT_MASKED_WEIGHTS = [1.3, 1.3, 1.3, 1.1]
DEFAULT_AR_CKPTS = [CKPT_DIR / "equiharm_ar_v2_d128.pt"]
DEFAULT_AR_WEIGHTS = [1.0]


def main() -> None:
    p = argparse.ArgumentParser(
        description="Harmonize any MIDI melody with EquiHarm (exact C12-equivariant Hybrid Ensemble)."
    )
    p.add_argument("--midi", required=True, help="Input melody MIDI file")
    p.add_argument("--output", default=None, help="Output 2-track MIDI path (default: <stem>_equiharm.mid)")
    p.add_argument("--fast", action="store_true", help="Use single 3.22M Masked model for ultra-fast CPU inference")
    p.add_argument("--temperature", type=float, default=0.0, help="0.0 = deterministic optimal; >0 (e.g. 0.8) = creative sampling")
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--chords-per-bar", type=int, default=0, help="0 = auto learned harmonic rhythm; 1/2/3/4 = fixed grid")
    p.add_argument("--time-signature", default=None, help="Override MIDI time signature, e.g. 4/4 or 6/8")
    p.add_argument("--track-index", type=int, default=None, help="Specific MIDI track index (auto-detects melody if omitted)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    ts = None
    if args.time_signature:
        a, b = args.time_signature.split("/")
        ts = (int(a), int(b))

    if args.fast:
        m_ckpts = [CKPT_DIR / "equiharm_masked_v1_d96.pt"]
        m_w = [1.0]
        a_ckpts = []
        a_w = []
        prior_w = 0.0
        conf_mode = "root_margin"
    else:
        m_ckpts = DEFAULT_MASKED_CKPTS
        m_w = DEFAULT_MASKED_WEIGHTS
        a_ckpts = DEFAULT_AR_CKPTS
        a_w = DEFAULT_AR_WEIGHTS
        prior_w = 0.15
        conf_mode = "root_prob"

    res = harmonize_midi_file(
        args.midi,
        masked_checkpoints=m_ckpts,
        ar_checkpoints=a_ckpts,
        masked_weights=m_w,
        ar_weights=a_w,
        ar_prior_weight=prior_w,
        conf_mode=conf_mode,
        num_steps=16,
        refine_rounds=2,
        output_path=args.output,
        track_index=args.track_index,
        time_signature=ts,
        temperature=args.temperature,
        top_p=args.top_p,
        chords_per_bar=args.chords_per_bar,
        onset_bias=0.35,
        seed=args.seed,
        device_str=args.device,
    )
    print(f"[EquiHarm] {res['midi_in']} -> {res['midi_out']}")
    print(f"[EquiHarm] Meter: {res['meter']} | Beats: {res['num_beats']:.1f} | Inferred Key: {res['inferred_key']}")
    print("[EquiHarm] Chord progression:")
    for st, en, sym in res["events"]:
        print(f"  beat {st:5.2f} - {en:5.2f}: {sym}")


if __name__ == "__main__":
    main()
