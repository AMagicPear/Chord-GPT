"""Systematic evaluation of single models, Viterbi/Gibbs/Beam decoding, and Ensembles.

Evaluates strictly on VALID during model selection & decoding tuning, and runs
final frozen evaluation on the full 2,493-song Hooktheory TEST split.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .advanced_decode import decode_masked_ensemble_batch, get_ar_marginal_logprobs_batch
from .data import HarmonizationDataset, collate_harmonization_batch, load_or_build_split
from .decoding import decode_ar_batch, decode_ar_ensemble_batch
from .harmonize_cli import load_checkpoint_model
from .metrics import evaluate_predictions, format_metrics_summary


@torch.no_grad()
def run_eval(
    split: str,
    masked_ckpts: list[str],
    ar_ckpts: list[str],
    *,
    masked_weights: list[float] | None = None,
    ar_weights: list[float] | None = None,
    ar_prior_weight: float = 0.0,
    ar_action_weight: float = 0.0,
    ar_rescore_weight: float = 0.0,
    ar_onset_bias: float = 0.35,
    num_steps: int = 16,
    conf_mode: str = "root_prob",
    refine_rounds: int = 2,
    refine_remask_frac: float = 0.25,
    use_viterbi: bool = False,
    deglitch: bool = True,
    chord_scale: float = 1.0,
    onset_bias: float = -1.0,
    no_chord_bias: float = 0.0,
    enc_onset_weight: float = 0.35,
    batch_size: int = 32,
    max_songs: int = 0,
    data_path: str = "data_sync/Hooktheory.json.gz",
    cache_dir: str = "cache/v2",
    label: str = "eval",
    out_json: str = "",
) -> dict[str, float]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    songs = load_or_build_split(split, data_path=data_path, cache_dir=cache_dir)
    if max_songs > 0:
        songs = songs[:max_songs]

    m_loaded = [load_checkpoint_model(p, device) for p in masked_ckpts]
    a_loaded = [load_checkpoint_model(p, device) for p in ar_ckpts]
    m_models = [x[0] for x in m_loaded]
    a_models = [x[0] for x in a_loaded]

    stride = int((m_loaded[0] if m_loaded else a_loaded[0])[2]["chord_stride"])
    if masked_weights is None:
        masked_weights = [1.0] * len(m_models)
    if ar_weights is None:
        ar_weights = [1.0] * len(a_models)

    # Sort by length for minimal padding
    order = sorted(range(len(songs)), key=lambda i: songs[i]["T"])
    ds = HarmonizationDataset(
        [songs[i] for i in order],
        max_mel_len=768,
        chord_stride=stride,
        augment_transpose=False,
        melody_dropout_prob=0.0,
        random_crop=False,
    )

    preds_ordered: list[dict[str, np.ndarray]] = []
    key_tonic_ok = 0
    key_full_ok = 0
    key_tot = 0
    t0 = time.time()

    for start in range(0, len(ds), batch_size):
        items = [ds[i] for i in range(start, min(len(ds), start + batch_size))]
        batch = collate_harmonization_batch(items)
        batch = {k: v.to(device) for k, v in batch.items()}

        if m_models:
            prior_lp = None
            prior_act_lp = None
            if a_models and (ar_prior_weight > 0.0 or ar_action_weight > 0.0):
                prior_lp, prior_act_lp = get_ar_marginal_logprobs_batch(
                    a_models, ar_weights, batch, onset_bias=ar_onset_bias
                )
            batch_preds, kpred = decode_masked_ensemble_batch(
                m_models,
                masked_weights,
                batch,
                num_steps=num_steps,
                conf_mode=conf_mode,
                refine_rounds=refine_rounds,
                refine_remask_frac=refine_remask_frac,
                use_viterbi=use_viterbi,
                deglitch=deglitch,
                chord_scale=chord_scale,
                onset_bias=onset_bias,
                no_chord_bias=no_chord_bias,
                enc_onset_weight=enc_onset_weight,
                prior_chord_logp=prior_lp,
                prior_action_logp=prior_act_lp,
                prior_weight=ar_prior_weight,
                prior_action_weight=ar_action_weight,
                ar_rescore_models=a_models if (a_models and ar_rescore_weight > 0.0) else None,
                ar_rescore_weights=ar_weights if (a_models and ar_rescore_weight > 0.0) else None,
                ar_rescore_weight=ar_rescore_weight,
            )
            preds_ordered.extend(batch_preds)
            for bi, item in enumerate(items):
                Lc = len(item["chord_id"])
                kp = kpred[bi, :Lc].cpu().numpy()
                key_tonic_ok += int(((kp // 7) == item["key_tonic"]).sum())
                key_full_ok += int((((kp // 7) == item["key_tonic"]) & ((kp % 7) == item["key_mode"])).sum())
                key_tot += Lc
        else:
            if len(a_models) == 1:
                pc, pb, pon, kpred = decode_ar_batch(a_models[0], batch, onset_bias=onset_bias, no_chord_bias=no_chord_bias)
                for bi, item in enumerate(items):
                    Lc = len(item["chord_id"])
                    kp = kpred[bi, :Lc].cpu().numpy()
                    key_tonic_ok += int(((kp // 7) == item["key_tonic"]).sum())
                    key_full_ok += int((((kp // 7) == item["key_tonic"]) & ((kp % 7) == item["key_mode"])).sum())
                    key_tot += Lc
            else:
                pc, pb, pon = decode_ar_ensemble_batch(a_models, ar_weights, batch, onset_bias=onset_bias, no_chord_bias=no_chord_bias)
            for bi, item in enumerate(items):
                Lc = len(item["chord_id"])
                preds_ordered.append({
                    "chord_id": pc[bi, :Lc].cpu().numpy(),
                    "chord_bass": pb[bi, :Lc].cpu().numpy(),
                    "chord_onset": pon[bi, :Lc].cpu().numpy().astype(np.int8),
                })

    preds = [None] * len(songs)
    for orig_i, pr in zip(order, preds_ordered):
        preds[orig_i] = pr

    m = evaluate_predictions(songs, preds, stride=stride)
    if key_tot > 0:
        m["key_tonic_acc"] = key_tonic_ok / key_tot
        m["key_full_acc"] = key_full_ok / key_tot
    m["elapsed_sec"] = round(time.time() - t0, 1)

    print(format_metrics_summary(m, f"{label} [{split.upper()}, {m['elapsed_sec']}s]"))
    if key_tot > 0:
        print(f"  KeyDetect : Tonic={m['key_tonic_acc']:.4f} | Tonic+Mode={m['key_full_acc']:.4f}")

    if out_json:
        Path(out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(out_json).write_text(json.dumps(m, indent=2))
    return m


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="valid", choices=["valid", "test"])
    p.add_argument("--masked-ckpts", nargs="*", default=[])
    p.add_argument("--ar-ckpts", nargs="*", default=[])
    p.add_argument("--masked-weights", nargs="*", type=float, default=None)
    p.add_argument("--ar-weights", nargs="*", type=float, default=None)
    p.add_argument("--ar-prior-weight", type=float, default=0.0)
    p.add_argument("--ar-action-weight", type=float, default=0.0)
    p.add_argument("--ar-rescore-weight", type=float, default=0.0)
    p.add_argument("--num-steps", type=int, default=16)
    p.add_argument("--conf-mode", default="root_prob", choices=["max_prob", "root_prob", "root_margin", "hybrid", "neg_entropy"])
    p.add_argument("--refine-rounds", type=int, default=2)
    p.add_argument("--refine-remask-frac", type=float, default=0.25)
    p.add_argument("--use-viterbi", action="store_true")
    p.add_argument("--no-deglitch", action="store_true")
    p.add_argument("--chord-scale", type=float, default=1.0)
    p.add_argument("--onset-bias", type=float, default=-1.0)
    p.add_argument("--no-chord-bias", type=float, default=0.0)
    p.add_argument("--enc-onset-weight", type=float, default=0.35)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-songs", type=int, default=0)
    p.add_argument("--label", default="eval")
    p.add_argument("--out-json", default="")
    args = p.parse_args()
    run_eval(
        args.split,
        args.masked_ckpts,
        args.ar_ckpts,
        masked_weights=args.masked_weights,
        ar_weights=args.ar_weights,
        ar_prior_weight=args.ar_prior_weight,
        ar_action_weight=args.ar_action_weight,
        ar_rescore_weight=args.ar_rescore_weight,
        num_steps=args.num_steps,
        conf_mode=args.conf_mode,
        refine_rounds=args.refine_rounds,
        refine_remask_frac=args.refine_remask_frac,
        use_viterbi=args.use_viterbi,
        deglitch=not args.no_deglitch,
        chord_scale=args.chord_scale,
        onset_bias=args.onset_bias,
        no_chord_bias=args.no_chord_bias,
        enc_onset_weight=args.enc_onset_weight,
        batch_size=args.batch_size,
        max_songs=args.max_songs,
        label=args.label,
        out_json=args.out_json,
    )
