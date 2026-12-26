"""Global Viterbi decoding for EquiHarm-Structured models.

Role: Production sequence decoder for ``EquiHarmStructured`` and
``EquiHarmStructuredEnsemble`` (highest aggregate objective metrics; called by
``scripts/harmonize_structured.py`` and ``experiments/study/``).

How the three decoding modules in ``harmonizer/`` relate:
  - ``structured_decode.py`` (this file): single-pass emissions + explicit
    Bernoulli change-head Viterbi DP + optional TRAIN-fitted transition/key priors.
  - ``advanced_decode.py``: ``EquiHarm Hybrid v2`` multi-step root-marginal
    unmasking, confidence-guided re-masking, and Masked+AR fusion (best listening).
  - ``decoding.py``: core AR greedy/sampling, AR beam search, basic masked
    unmasking, and shared bass-prediction helpers (``_predict_bass_from_model``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from .data import HarmonizationDataset, collate_harmonization_batch
from .decoding import _predict_bass_from_model
from .vocab import CHORD_CHROMA_MATRIX, NO_CHORD_ID, NUM_QUALITIES


@dataclass
class StructuredDecodeConfig:
    change_weight: float = 1.0
    change_bias: float = 0.0
    transition_weight: float = 0.0
    melody_weight: float = 0.0
    key_weight: float = 0.0
    pooled_key_weight: float = 0.0
    top_k: int = 6
    reattack_threshold: float = 0.7

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def fit_transition_prior(songs: list[dict[str, Any]]) -> np.ndarray:
    """Fit transposition-invariant log P(next_qual, root_delta | prev_qual) on TRAIN.

    Counts actual chord-label changes (not every held frame) with a half-count
    Dirichlet prior so unseen transitions remain finite. Never fit on VALID/TEST.
    Returns an array of shape ``[26, 12, 26]`` relative to a uniform baseline.
    """
    counts = np.full((NUM_QUALITIES, 12, NUM_QUALITIES), 0.5, dtype=np.float64)
    for song in songs:
        c = np.asarray(song["chord_id"])
        idx = np.flatnonzero(c[1:] != c[:-1]) + 1
        for t in idx:
            a, b = int(c[t - 1]), int(c[t])
            if a < 312 and b < 312:
                counts[a % 26, (b // 26 - a // 26) % 12, b % 26] += 1.0
    lp = np.log(counts / counts.sum(axis=(1, 2), keepdims=True))
    # Express relative to a uniform alternative; change_bias controls global rate.
    return (lp + np.log(312.0)).astype(np.float32)


def fit_key_prior(songs: list[dict[str, Any]]) -> np.ndarray:
    """Fit TRAIN-only P(chord | tonic, mode) table of shape ``[84, 313]``."""
    counts = np.full((7, 313), 0.5, dtype=np.float64)
    for song in songs:
        cid = np.asarray(song["chord_id"])
        tonic = np.asarray(song["key_tonic"])
        mode = np.asarray(song["key_mode"])
        valid = (tonic >= 0) & (tonic < 12) & (mode >= 0) & (mode < 7)
        rel = np.where(cid < 312, ((cid // 26 - tonic) % 12) * 26 + cid % 26, 312)
        np.add.at(counts, (mode[valid], rel[valid]), 1.0)
    probs = counts / counts.sum(axis=-1, keepdims=True)
    table = np.empty((84, 313), dtype=np.float32)
    ids = np.arange(312)
    for tonic in range(12):
        relative = ((ids // 26 - tonic) % 12) * 26 + ids % 26
        for mode in range(7):
            table[tonic * 7 + mode, :312] = probs[mode, relative]
            table[tonic * 7 + mode, 312] = probs[mode, 312]
    return table


def key_chord_evidence(key_logits: torch.Tensor, prior: np.ndarray) -> torch.Tensor:
    """Marginalize over all 84 (tonic, mode) states softly without hard key locking."""
    table = torch.as_tensor(prior, device=key_logits.device, dtype=torch.float32)
    return (key_logits.float().softmax(dim=-1) @ table).clamp_min(1e-9).log()


def pooled_key_chord_evidence(
    key_logits: torch.Tensor,
    pad_mask: torch.Tensor,
    prior: np.ndarray,
) -> torch.Tensor:
    """Compute whole-melody soft key mixture (excluding padding) without forced tonic."""
    table = torch.as_tensor(prior, device=key_logits.device, dtype=torch.float32)
    valid = (~pad_mask).float()[..., None]
    probabilities = (key_logits.float().softmax(dim=-1) * valid).sum(dim=1, keepdim=True) / valid.sum(
        dim=1, keepdim=True
    ).clamp_min(1.0)
    return (probabilities @ table).clamp_min(1e-9).log()


def transition_matrix(prior: np.ndarray | None, candidates: np.ndarray) -> np.ndarray:
    """Materialize the ``[K, K]`` transition log-prior matrix for candidate chord IDs."""
    n = len(candidates)
    mat = np.zeros((n, n), dtype=np.float32)
    if prior is not None:
        a = np.asarray(candidates)[:, None]
        b = np.asarray(candidates)[None, :]
        active = (a < 312) & (b < 312)
        vals = prior[np.minimum(a, 311) % 26, (b // 26 - a // 26) % 12, np.minimum(b, 311) % 26]
        mat = np.where(active, vals, 0.0).astype(np.float32)
    return mat


def viterbi_path(
    emissions: np.ndarray,
    change_logits: np.ndarray,
    cfg: StructuredDecodeConfig | None = None,
    prior: np.ndarray | None = None,
    locked_mask: np.ndarray | None = None,
    locked_chord_ids: np.ndarray | None = None,
) -> np.ndarray:
    """Maximize frame evidence + Bernoulli change evidence + transition prior.

    Candidate pruning takes the union of per-frame top-k labels (``top_k=0`` is
    exhaustive). Complexity is O(T * K^2) and exact within the candidate set.
    """
    cfg = cfg or StructuredDecodeConfig()
    emissions = np.asarray(emissions, dtype=np.float32)
    T, C = emissions.shape
    if T == 0:
        return np.zeros(0, dtype=np.int64)

    if (locked_mask is None) != (locked_chord_ids is None):
        raise ValueError("locked_mask and locked_chord_ids must be provided together")
    if locked_mask is not None:
        locked_mask = np.asarray(locked_mask, dtype=bool)
        locked_chord_ids = np.asarray(locked_chord_ids, dtype=np.int64)
        if locked_mask.shape != (T,) or locked_chord_ids.shape != (T,):
            raise ValueError("locked arrays must have shape [T]")
        if np.any(locked_mask & ((locked_chord_ids < 0) | (locked_chord_ids >= C))):
            raise ValueError("locked chord id is outside the emission vocabulary")

    if cfg.top_k and cfg.top_k < C:
        cand = np.unique(np.argpartition(emissions, -cfg.top_k, axis=1)[:, -cfg.top_k :])
    else:
        cand = np.arange(C)
    if locked_mask is not None and np.any(locked_mask):
        cand = np.unique(np.concatenate([cand, locked_chord_ids[locked_mask]]))

    n = len(cand)
    e = emissions[:, cand]  # [T, n]
    if locked_mask is not None:
        for t in np.flatnonzero(locked_mask):
            target = int(locked_chord_ids[t])
            e[t, cand != target] = -np.inf
    trans = cfg.transition_weight * transition_matrix(prior, cand)
    np.fill_diagonal(trans, -np.inf)

    z = np.asarray(change_logits, dtype=np.float32) + cfg.change_bias
    hold = -np.logaddexp(0.0, z) * cfg.change_weight
    new = -np.logaddexp(0.0, -z) * cfg.change_weight

    score = e[0].copy()
    back = np.zeros((T, n), dtype=np.int32)
    ids = np.arange(n)
    for i in range(1, T):
        costs = score[:, None] + trans + new[i]
        costs[ids, ids] = score + hold[i]
        prev = costs.argmax(axis=0)
        back[i] = prev
        score = e[i] + costs[prev, ids]

    result = np.zeros(T, dtype=np.int64)
    j = int(score.argmax())
    result[-1] = cand[j]
    for i in range(T - 1, 0, -1):
        j = int(back[i, j])
        result[i - 1] = cand[j]
    return result


@torch.no_grad()
def decode_structured_batch(
    model: torch.nn.Module,
    batch: dict[str, torch.Tensor],
    cfg: StructuredDecodeConfig | None = None,
    prior: np.ndarray | None = None,
    local: bool = False,
    key_prior: np.ndarray | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode a batch via single-pass emissions + global Viterbi path optimization.

    Returns ``(chord_id [B, Tc], bass_pc [B, Tc], chord_onset [B, Tc], key_pred [B, Tc])``.
    """
    cfg = cfg or StructuredDecodeConfig()
    model.eval()
    dev = batch["mel_pc"].device

    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        out = model.melody_outputs(batch)

    lp = out["chord_313_logits"].float().log_softmax(dim=-1).cpu().numpy()
    if (cfg.key_weight or cfg.pooled_key_weight) and key_prior is None:
        raise ValueError("Nonzero key weight requires a TRAIN-fitted key prior")
    if cfg.key_weight:
        lp += cfg.key_weight * key_chord_evidence(out["key_logits"], key_prior).cpu().numpy()
    if cfg.pooled_key_weight:
        lp += (
            cfg.pooled_key_weight
            * pooled_key_chord_evidence(out["key_logits"], batch["chord_pad_mask"], key_prior).cpu().numpy()
        )

    change = out["change_logits"].float().cpu().numpy()
    # Undo the pos_weight=3.0 BCE training prior shift to recover calibrated odds.
    change -= np.log(3.0)

    if cfg.melody_weight:
        chroma = np.asarray(CHORD_CHROMA_MATRIX, dtype=np.float32)
        mel = batch["mel_pc"].cpu().numpy()
        stride = model.cfg.chord_stride
        for b in range(len(lp)):
            for i in range(lp.shape[1]):
                notes = mel[b, i * stride : (i + 1) * stride]
                notes = notes[notes < 12]
                if len(notes):
                    lp[b, i] += cfg.melody_weight * chroma[:, notes].mean(axis=-1)

    pred = torch.full(batch["chord_pad_mask"].shape, NO_CHORD_ID, dtype=torch.long, device=dev)
    for b in range(len(lp)):
        length = int((~batch["chord_pad_mask"][b]).sum())
        path = lp[b, :length].argmax(axis=-1) if local else viterbi_path(lp[b, :length], change[b, :length], cfg, prior)
        pred[b, :length] = torch.as_tensor(path, device=dev)

    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
        bass = _predict_bass_from_model(model, out["dec_h"], pred)

    onset = torch.zeros_like(pred)
    onset[:, 0] = (pred[:, 0] < 312).long()
    onset[:, 1:] = ((pred[:, 1:] != pred[:, :-1]) & (pred[:, 1:] < 312)).long()
    # Re-attacks are separate from actual label changes; do not inflate the
    # change head's supervision with same-label annotation events.
    reattack = out["action_logits"].float().softmax(dim=-1)[..., 1] > cfg.reattack_threshold
    onset = torch.maximum(onset, (reattack & (pred < 312)).long())
    return pred, bass, onset, out["key_logits"].argmax(dim=-1)


@torch.no_grad()
def evaluate_structured(
    model: torch.nn.Module,
    songs: list[dict[str, Any]],
    device: torch.device | None = None,
    batch_size: int = 32,
    cfg: StructuredDecodeConfig | None = None,
    prior: np.ndarray | None = None,
    local: bool = False,
    key_prior: np.ndarray | None = None,
) -> list[dict[str, np.ndarray]]:
    """Run zero-teacher-forcing structured decoding over a full list of songs."""
    device = device or next(model.parameters()).device
    order = sorted(range(len(songs)), key=lambda i: songs[i]["T"])
    ds = HarmonizationDataset(
        [songs[i] for i in order],
        max_mel_len=max(s["T"] for s in songs) + 2,
        chord_stride=model.cfg.chord_stride,
        augment_transpose=False,
        random_crop=False,
    )
    result: list[dict[str, np.ndarray] | None] = [None] * len(songs)
    for start in range(0, len(ds), batch_size):
        items = [ds[i] for i in range(start, min(start + batch_size, len(ds)))]
        batch = {k: v.to(device) for k, v in collate_harmonization_batch(items).items()}
        # Strip reference chord labels before generation; only melody inputs and
        # target-length padding mask are passed to the model.
        safe = {
            k: v
            for k, v in batch.items()
            if k in ("mel_pc", "mel_prev_iv", "mel_next_iv", "scalar_feats", "meter_ids", "mel_pad_mask", "chord_pad_mask")
        }
        pc, pb, po, _ = decode_structured_batch(model, safe, cfg, prior, local, key_prior)
        for b, item in enumerate(items):
            n = len(item["chord_id"])
            result[order[start + b]] = {
                "chord_id": pc[b, :n].cpu().numpy(),
                "chord_bass": pb[b, :n].cpu().numpy(),
                "chord_onset": po[b, :n].cpu().numpy().astype(np.int8),
            }
    return result
