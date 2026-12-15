"""Core AR / Masked decoding, Beam Search, and shared bass-prediction helpers.

Role: Shared decoding primitives and base AR / MaskGIT decoders.

How the three decoding modules in ``harmonizer/`` relate:
  - ``advanced_decode.py``: ``EquiHarm Hybrid v2`` multi-step root-marginal
    unmasking, confidence-guided re-masking, and Masked+AR fusion (best listening).
  - ``structured_decode.py``: ``EquiHarm-Structured`` single-pass global Viterbi
    decoder with explicit change probabilities (highest objective metrics).
  - ``decoding.py`` (this file): batched AR greedy/sampling, AR beam search,
    basic MaskGIT unmasking, leave-one-event-out masked scoring, and shared
    conditional bass helper (``_predict_bass_from_model``).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import (
    HarmonizationDataset,
    collate_harmonization_batch,
    transpose_batch_item,
)
from .vocab import (
    ACTION_HOLD,
    ACTION_NEW_CHORD,
    ACTION_NO_CHORD,
    CHORD_CHROMA_MATRIX,
    NO_BASS_ID,
    NO_CHORD_ID,
    NUM_CHORD_CLASSES,
    NUM_QUALITIES,
)

_CHROMA_BOOL_TBL: torch.Tensor | None = None


def _get_valid_bass_mask(device: torch.device) -> torch.Tensor:
    """Return [313, 12] bool tensor: valid pitch classes for each chord's bass."""
    global _CHROMA_BOOL_TBL
    if _CHROMA_BOOL_TBL is None or _CHROMA_BOOL_TBL.device != device:
        _CHROMA_BOOL_TBL = torch.tensor(CHORD_CHROMA_MATRIX, dtype=torch.bool, device=device)
    return _CHROMA_BOOL_TBL


def _predict_bass_from_model(
    model: nn.Module,
    dec_h: torch.Tensor,
    chosen_cid: torch.Tensor,
    restrict_to_chord_tones: bool = True,
) -> torch.Tensor:
    """Predict argmax bass pitch class [B, T] conditioned on chosen chord_id [B, T]."""
    if hasattr(model, "bass_head") and hasattr(model, "predict_bass"):
        bass_logits = model.predict_bass(dec_h, chosen_cid)
    else:
        bass_logits = model.bass_head(dec_h, chosen_cid)

    if restrict_to_chord_tones:
        valid_mask = _get_valid_bass_mask(chosen_cid.device)[chosen_cid.clamp(0, NO_CHORD_ID)]
        # Ensure at least one tone is valid (root fallback for N.C.)
        has_any = valid_mask.any(dim=-1, keepdim=True)
        bass_logits = torch.where(valid_mask | (~has_any), bass_logits, torch.full_like(bass_logits, -1e9))

    bass_pc = bass_logits.argmax(dim=-1)
    bass_pc = torch.where(chosen_cid < NUM_CHORD_CLASSES, bass_pc, torch.full_like(bass_pc, NO_BASS_ID))
    return bass_pc


def _sample_from_logits(
    logits: torch.Tensor,
    temperature: float = 0.0,
    top_p: float = 0.9,
    top_k: int = 0,
) -> torch.Tensor:
    if temperature <= 1e-5:
        return logits.argmax(dim=-1)
    scaled = logits / temperature
    if top_k > 0 and top_k < scaled.size(-1):
        v, _ = torch.topk(scaled, top_k, dim=-1)
        scaled = torch.where(scaled < v[..., -1:], torch.full_like(scaled, -1e9), scaled)
    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(probs, dim=-1)
        remove = cum_probs > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, -1e9)
        scaled = torch.empty_like(scaled).scatter_(-1, sorted_idx, sorted_logits)
    probs = F.softmax(scaled, dim=-1)
    return torch.multinomial(probs.reshape(-1, probs.size(-1)), 1).view(logits.shape[:-1])


@torch.no_grad()
def decode_ar_batch(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
    *,
    temperature: float = 0.0,
    top_p: float = 0.9,
    onset_bias: float = 0.0,
    no_chord_bias: float = 0.0,
    forced_onset_mask: torch.Tensor | None = None,
    use_amp: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Autoregressively decode a batch of songs on GPU.

    Returns (chord_id [B, Tc], chord_bass [B, Tc], chord_onset [B, Tc], key_preds [B, Tc]).
    """
    model.eval()
    device = batch["mel_pc"].device
    B = batch["mel_pc"].size(0)
    Tc = batch["chord_id"].size(1)
    bos_id = getattr(model, "BOS_CHORD_ID", None)
    if bos_id is None:
        from .models.equiharm_ar import EquivariantChordStateEmbedding
        bos_id = EquivariantChordStateEmbedding.BOS_CHORD_ID

    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if (use_amp and device.type == "cuda") else torch.amp.autocast("cpu", enabled=False)

    with amp_ctx:
        enc_c, key_logits = model.encode_melody(
            batch["mel_pc"],
            batch["mel_prev_iv"],
            batch["mel_next_iv"],
            batch["scalar_feats"],
            batch["meter_ids"],
            mel_pad_mask=batch["mel_pad_mask"],
        )

    pred_c = torch.full((B, Tc), NO_CHORD_ID, dtype=torch.long, device=device)
    pred_b = torch.full((B, Tc), NO_BASS_ID, dtype=torch.long, device=device)
    pred_on = torch.zeros((B, Tc), dtype=torch.long, device=device)

    prev_c = torch.full((B, Tc), bos_id, dtype=torch.long, device=device)
    prev_b = torch.full((B, Tc), NO_BASS_ID, dtype=torch.long, device=device)
    prev_hold = torch.zeros((B, Tc), dtype=torch.long, device=device)

    cur_c = torch.full((B,), NO_CHORD_ID, dtype=torch.long, device=device)
    cur_b = torch.full((B,), NO_BASS_ID, dtype=torch.long, device=device)
    cur_hold = torch.zeros((B,), dtype=torch.long, device=device)

    act_bias = torch.tensor([0.0, onset_bias, no_chord_bias], device=device, dtype=torch.float32)

    for t in range(Tc):
        prev_hold[:, t] = cur_hold.clamp(0, 31)
        with amp_ctx:
            dec_kwargs = dict(chord_pad_mask=None)
            if hasattr(model, "dec_blocks") and len(model.dec_blocks) > 0 and getattr(model.dec_blocks[0], "use_cross_attn", False):
                dec_kwargs["full_enc_mem"] = enc_c
                dec_kwargs["full_mem_pad_mask"] = batch.get("chord_pad_mask")
            dec_out = model.decode_step_features(
                enc_c[:, : t + 1],
                prev_c[:, : t + 1],
                prev_b[:, : t + 1],
                prev_hold[:, : t + 1],
                **dec_kwargs,
            )
            act_log = dec_out["action_logits"][:, -1].float() + act_bias
            ch_log = dec_out["chord_312_logits"][:, -1].float()
            h_t = dec_out["dec_h"][:, -1:]  # [B, 1, ...]

        if forced_onset_mask is not None:
            is_new = forced_onset_mask[:, t]
            is_nc = torch.zeros_like(is_new)
        else:
            if t == 0:
                act_log[:, ACTION_HOLD] = -1e9
            else:
                # Cannot HOLD if currently NO_CHORD
                cant_hold = cur_c == NO_CHORD_ID
                act_log[cant_hold, ACTION_HOLD] = -1e9
            action = _sample_from_logits(act_log, temperature=temperature * 0.5, top_p=0.95)
            is_new = action == ACTION_NEW_CHORD
            is_nc = action == ACTION_NO_CHORD

        sampled_c = _sample_from_logits(ch_log, temperature=temperature, top_p=top_p)

        # Conditional bass prediction for newly selected chords
        with amp_ctx:
            sampled_b = _predict_bass_from_model(model, h_t, sampled_c.unsqueeze(1)).squeeze(1)

        next_c = torch.where(is_new, sampled_c, torch.where(is_nc, torch.full_like(cur_c, NO_CHORD_ID), cur_c))
        next_b = torch.where(is_new, sampled_b, torch.where(is_nc, torch.full_like(cur_b, NO_BASS_ID), cur_b))
        next_hold = torch.where(is_new, torch.ones_like(cur_hold), torch.where(is_nc, torch.zeros_like(cur_hold), cur_hold + 1))

        pred_c[:, t] = next_c
        pred_b[:, t] = next_b
        pred_on[:, t] = is_new.long()

        cur_c, cur_b, cur_hold = next_c, next_b, next_hold
        if t + 1 < Tc:
            prev_c[:, t + 1] = cur_c
            prev_b[:, t + 1] = cur_b

    key_preds = key_logits.argmax(dim=-1)
    return pred_c, pred_b, pred_on, key_preds


@torch.no_grad()
def decode_ar_ensemble_batch(
    models: list[nn.Module],
    weights: list[float],
    batch: dict[str, torch.Tensor],
    *,
    temperature: float = 0.0,
    top_p: float = 0.9,
    onset_bias: float = 0.0,
    no_chord_bias: float = 0.0,
    forced_onset_mask: torch.Tensor | None = None,
    use_amp: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Decode a batch by averaging log-probabilities across multiple AR models at each step!"""
    for m in models:
        m.eval()
    device = batch["mel_pc"].device
    B = batch["mel_pc"].size(0)
    Tc = batch["chord_id"].size(1)
    from .models.equiharm_ar import EquivariantChordStateEmbedding
    bos_id = EquivariantChordStateEmbedding.BOS_CHORD_ID

    w_sum = sum(weights)
    w_norm = [w / w_sum for w in weights]
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if (use_amp and device.type == "cuda") else torch.amp.autocast("cpu", enabled=False)

    enc_list = []
    with amp_ctx:
        for m in models:
            enc_c, _ = m.encode_melody(
                batch["mel_pc"],
                batch["mel_prev_iv"],
                batch["mel_next_iv"],
                batch["scalar_feats"],
                batch["meter_ids"],
                mel_pad_mask=batch["mel_pad_mask"],
            )
            enc_list.append(enc_c)

    pred_c = torch.full((B, Tc), NO_CHORD_ID, dtype=torch.long, device=device)
    pred_b = torch.full((B, Tc), NO_BASS_ID, dtype=torch.long, device=device)
    pred_on = torch.zeros((B, Tc), dtype=torch.long, device=device)

    prev_c = torch.full((B, Tc), bos_id, dtype=torch.long, device=device)
    prev_b = torch.full((B, Tc), NO_BASS_ID, dtype=torch.long, device=device)
    prev_hold = torch.zeros((B, Tc), dtype=torch.long, device=device)

    cur_c = torch.full((B,), NO_CHORD_ID, dtype=torch.long, device=device)
    cur_b = torch.full((B,), NO_BASS_ID, dtype=torch.long, device=device)
    cur_hold = torch.zeros((B,), dtype=torch.long, device=device)
    act_bias = torch.tensor([0.0, onset_bias, no_chord_bias], device=device, dtype=torch.float32)

    for t in range(Tc):
        prev_hold[:, t] = cur_hold.clamp(0, 31)
        act_p_sum = None
        ch_lp = None
        dec_hs = []
        with amp_ctx:
            for m, enc_c, w in zip(models, enc_list, w_norm):
                dec_kwargs = dict(chord_pad_mask=None)
                if hasattr(m, "dec_blocks") and len(m.dec_blocks) > 0 and getattr(m.dec_blocks[0], "use_cross_attn", False):
                    dec_kwargs["full_enc_mem"] = enc_c
                    dec_kwargs["full_mem_pad_mask"] = batch.get("chord_pad_mask")
                out = m.decode_step_features(
                    enc_c[:, : t + 1],
                    prev_c[:, : t + 1],
                    prev_b[:, : t + 1],
                    prev_hold[:, : t + 1],
                    **dec_kwargs,
                )
                ap = F.softmax(out["action_logits"][:, -1].float(), dim=-1) * w
                cl = F.log_softmax(out["chord_312_logits"][:, -1].float(), dim=-1) * w
                act_p_sum = ap if act_p_sum is None else (act_p_sum + ap)
                ch_lp = cl if ch_lp is None else (ch_lp + cl)
                dec_hs.append(out["dec_h"][:, -1:])

        act_lp = torch.log(act_p_sum.clamp(min=1e-7)) + act_bias
        if forced_onset_mask is not None:
            is_new = forced_onset_mask[:, t]
            is_nc = torch.zeros_like(is_new)
        else:
            if t == 0:
                act_lp[:, ACTION_HOLD] = -1e9
            else:
                act_lp[cur_c == NO_CHORD_ID, ACTION_HOLD] = -1e9
            action = _sample_from_logits(act_lp, temperature=temperature * 0.5, top_p=0.95)
            is_new = action == ACTION_NEW_CHORD
            is_nc = action == ACTION_NO_CHORD

        sampled_c = _sample_from_logits(ch_lp, temperature=temperature, top_p=top_p)

        # Average bass log-probs across ensemble
        bass_lp = None
        with amp_ctx:
            for m, h_t, w in zip(models, dec_hs, w_norm):
                if hasattr(m, "predict_bass"):
                    bl = m.predict_bass(h_t, sampled_c.unsqueeze(1)).squeeze(1).float()
                else:
                    bl = m.bass_head(h_t, sampled_c.unsqueeze(1)).squeeze(1).float()
                bl = F.log_softmax(bl, dim=-1) * w
                bass_lp = bl if bass_lp is None else (bass_lp + bl)

        valid_mask = _get_valid_bass_mask(device)[sampled_c.clamp(0, NO_CHORD_ID)]
        has_any = valid_mask.any(dim=-1, keepdim=True)
        bass_lp = torch.where(valid_mask | (~has_any), bass_lp, torch.full_like(bass_lp, -1e9))
        sampled_b = bass_lp.argmax(dim=-1)

        next_c = torch.where(is_new, sampled_c, torch.where(is_nc, torch.full_like(cur_c, NO_CHORD_ID), cur_c))
        next_b = torch.where(is_new, sampled_b, torch.where(is_nc, torch.full_like(cur_b, NO_BASS_ID), cur_b))
        next_hold = torch.where(is_new, torch.ones_like(cur_hold), torch.where(is_nc, torch.zeros_like(cur_hold), cur_hold + 1))

        pred_c[:, t] = next_c
        pred_b[:, t] = next_b
        pred_on[:, t] = is_new.long()
        cur_c, cur_b, cur_hold = next_c, next_b, next_hold
        if t + 1 < Tc:
            prev_c[:, t + 1] = cur_c
            prev_b[:, t + 1] = cur_b

    return pred_c, pred_b, pred_on


@torch.no_grad()
def decode_ar_beam_single(
    models: list[nn.Module],
    weights: list[float],
    single_batch: dict[str, torch.Tensor],
    *,
    beam_size: int = 6,
    top_k_chords: int = 6,
    chord_weight: float = 0.6,
    onset_bias: float = 0.4,
    no_chord_bias: float = 0.0,
    return_all_beams: bool = False,
    use_amp: bool = True,
) -> dict[str, Any] | list[dict[str, Any]]:
    """Exact Beam Search for a single song (supports single model or AR ensemble).

    Uses calibrated scoring:
      - HOLD:      log P(HOLD)
      - NO_CHORD:  log P(NO_CHORD) + no_chord_bias
      - NEW_CHORD: log P(NEW_CHORD) + onset_bias + chord_weight * log P(c | NEW_CHORD)
    """
    for m in models:
        m.eval()
    device = single_batch["mel_pc"].device
    Tc = single_batch["chord_id"].size(1)
    from .models.equiharm_ar import EquivariantChordStateEmbedding
    bos_id = EquivariantChordStateEmbedding.BOS_CHORD_ID

    w_sum = sum(weights)
    w_norm = [w / w_sum for w in weights]
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if (use_amp and device.type == "cuda") else torch.amp.autocast("cpu", enabled=False)

    enc_base = []
    with amp_ctx:
        for m in models:
            enc_c, _ = m.encode_melody(
                single_batch["mel_pc"],
                single_batch["mel_prev_iv"],
                single_batch["mel_next_iv"],
                single_batch["scalar_feats"],
                single_batch["meter_ids"],
                mel_pad_mask=None,
            )
            enc_base.append(enc_c)

    # Beam state tensors: start with 1 beam
    scores = torch.zeros((1,), dtype=torch.float32, device=device)
    pred_c = torch.full((1, Tc), NO_CHORD_ID, dtype=torch.long, device=device)
    pred_b = torch.full((1, Tc), NO_BASS_ID, dtype=torch.long, device=device)
    pred_on = torch.zeros((1, Tc), dtype=torch.long, device=device)
    prev_c = torch.full((1, Tc), bos_id, dtype=torch.long, device=device)
    prev_b = torch.full((1, Tc), NO_BASS_ID, dtype=torch.long, device=device)
    prev_hold = torch.zeros((1, Tc), dtype=torch.long, device=device)
    cur_c = torch.full((1,), NO_CHORD_ID, dtype=torch.long, device=device)
    cur_b = torch.full((1,), NO_BASS_ID, dtype=torch.long, device=device)
    cur_hold = torch.zeros((1,), dtype=torch.long, device=device)

    for t in range(Tc):
        K = scores.size(0)
        prev_hold[:, t] = cur_hold.clamp(0, 31)

        act_lp = None
        ch_lp = None
        dec_hs = []
        with amp_ctx:
            for m, enc1, w in zip(models, enc_base, w_norm):
                enc_k = enc1[:, : t + 1].expand(K, *enc1.shape[1:])
                dec_kwargs = dict(chord_pad_mask=None)
                if hasattr(m, "dec_blocks") and len(m.dec_blocks) > 0 and getattr(m.dec_blocks[0], "use_cross_attn", False):
                    dec_kwargs["full_enc_mem"] = enc1.expand(K, *enc1.shape[1:])
                    dec_kwargs["full_mem_pad_mask"] = None
                out = m.decode_step_features(
                    enc_k,
                    prev_c[:, : t + 1],
                    prev_b[:, : t + 1],
                    prev_hold[:, : t + 1],
                    **dec_kwargs,
                )
                al = F.log_softmax(out["action_logits"][:, -1].float(), dim=-1) * w
                cl = F.log_softmax(out["chord_312_logits"][:, -1].float(), dim=-1) * w
                act_lp = al if act_lp is None else (act_lp + al)
                ch_lp = cl if ch_lp is None else (ch_lp + cl)
                dec_hs.append(out["dec_h"][:, -1:])

        # Candidate expansions across all K beams
        cand_scores: list[torch.Tensor] = []
        cand_parent: list[torch.Tensor] = []
        cand_cid: list[torch.Tensor] = []
        cand_is_new: list[torch.Tensor] = []
        cand_is_nc: list[torch.Tensor] = []

        # 1. HOLD branch (valid if t > 0 and cur_c != NO_CHORD)
        if t > 0:
            hold_valid = cur_c != NO_CHORD_ID
            hold_sc = torch.where(hold_valid, scores + act_lp[:, ACTION_HOLD], torch.full_like(scores, -1e9))
            cand_scores.append(hold_sc)
            cand_parent.append(torch.arange(K, device=device))
            cand_cid.append(cur_c)
            cand_is_new.append(torch.zeros((K,), dtype=torch.bool, device=device))
            cand_is_nc.append(torch.zeros((K,), dtype=torch.bool, device=device))

        # 2. NO_CHORD branch
        nc_sc = scores + act_lp[:, ACTION_NO_CHORD] + no_chord_bias
        cand_scores.append(nc_sc)
        cand_parent.append(torch.arange(K, device=device))
        cand_cid.append(torch.full((K,), NO_CHORD_ID, dtype=torch.long, device=device))
        cand_is_new.append(torch.zeros((K,), dtype=torch.bool, device=device))
        cand_is_nc.append(torch.ones((K,), dtype=torch.bool, device=device))

        # 3. NEW_CHORD branches (top_k_chords per beam)
        top_vals, top_ids = torch.topk(ch_lp, k=min(top_k_chords, NUM_CHORD_CLASSES), dim=-1)  # [K, M]
        M = top_ids.size(1)
        new_sc = scores[:, None] + act_lp[:, ACTION_NEW_CHORD : ACTION_NEW_CHORD + 1] + onset_bias + chord_weight * top_vals
        cand_scores.append(new_sc.reshape(-1))
        cand_parent.append(torch.arange(K, device=device).repeat_interleave(M))
        cand_cid.append(top_ids.reshape(-1))
        cand_is_new.append(torch.ones((K * M,), dtype=torch.bool, device=device))
        cand_is_nc.append(torch.zeros((K * M,), dtype=torch.bool, device=device))

        all_sc = torch.cat(cand_scores, dim=0)
        all_par = torch.cat(cand_parent, dim=0)
        all_cid = torch.cat(cand_cid, dim=0)
        all_new = torch.cat(cand_is_new, dim=0)
        all_nc = torch.cat(cand_is_nc, dim=0)

        keep = min(beam_size, all_sc.size(0))
        best_sc, best_idx = torch.topk(all_sc, k=keep)

        par = all_par[best_idx]
        sel_cid = all_cid[best_idx]
        sel_new = all_new[best_idx]
        sel_nc = all_nc[best_idx]

        # Predict bass for surviving NEW_CHORD beams
        bass_lp = None
        with amp_ctx:
            for m, h_t, w in zip(models, dec_hs, w_norm):
                h_sel = h_t[par]  # [keep, 1, ...]
                if hasattr(m, "predict_bass"):
                    bl = m.predict_bass(h_sel, sel_cid.unsqueeze(1)).squeeze(1).float()
                else:
                    bl = m.bass_head(h_sel, sel_cid.unsqueeze(1)).squeeze(1).float()
                bl = F.log_softmax(bl, dim=-1) * w
                bass_lp = bl if bass_lp is None else (bass_lp + bl)
        valid_mask = _get_valid_bass_mask(device)[sel_cid.clamp(0, NO_CHORD_ID)]
        has_any = valid_mask.any(dim=-1, keepdim=True)
        bass_lp = torch.where(valid_mask | (~has_any), bass_lp, torch.full_like(bass_lp, -1e9))
        sel_new_bass = bass_lp.argmax(dim=-1)

        # Gather surviving beam histories
        pred_c = pred_c[par]
        pred_b = pred_b[par]
        pred_on = pred_on[par]
        prev_c = prev_c[par]
        prev_b = prev_b[par]
        prev_hold = prev_hold[par]
        par_b = cur_b[par]
        par_hold = cur_hold[par]

        next_b = torch.where(sel_new, sel_new_bass, torch.where(sel_nc, torch.full_like(par_b, NO_BASS_ID), par_b))
        next_hold = torch.where(sel_new, torch.ones_like(par_hold), torch.where(sel_nc, torch.zeros_like(par_hold), par_hold + 1))

        pred_c[:, t] = sel_cid
        pred_b[:, t] = next_b
        pred_on[:, t] = sel_new.long()
        cur_c, cur_b, cur_hold = sel_cid, next_b, next_hold
        scores = best_sc
        if t + 1 < Tc:
            prev_c[:, t + 1] = cur_c
            prev_b[:, t + 1] = cur_b

    beams = []
    for k in range(scores.size(0)):
        beams.append({
            "score": float(scores[k].item()),
            "chord_id": pred_c[k].cpu().numpy(),
            "chord_bass": pred_b[k].cpu().numpy(),
            "chord_onset": pred_on[k].cpu().numpy().astype(np.int8),
        })
    return beams if return_all_beams else beams[0]


@torch.no_grad()
def decode_masked_iterative_batch(
    model: nn.Module,
    batch: dict[str, torch.Tensor],
    *,
    num_steps: int = 12,
    temperature: float = 0.0,
    locked_chord_id: torch.Tensor | None = None,
    locked_bass_pc: torch.Tensor | None = None,
    locked_mask: torch.Tensor | None = None,
    use_amp: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """MaskGIT-style iterative confidence unmasking for EquiHarm-Masked.

    Unmasks highest-confidence frames across `num_steps` cosine-scheduled passes
    (supporting optional user-locked chord constraints!).
    """
    model.eval()
    device = batch["mel_pc"].device
    B = batch["mel_pc"].size(0)
    Tc = batch["chord_id"].size(1)
    pad_mask = batch["chord_pad_mask"]
    mask_id = model.MASK_CHORD_ID

    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if (use_amp and device.type == "cuda") else torch.amp.autocast("cpu", enabled=False)
    with amp_ctx:
        enc_c, key_logits = model.encode_melody(
            batch["mel_pc"],
            batch["mel_prev_iv"],
            batch["mel_next_iv"],
            batch["scalar_feats"],
            batch["meter_ids"],
            mel_pad_mask=batch["mel_pad_mask"],
        )

    cur_c = torch.full((B, Tc), mask_id, dtype=torch.long, device=device)
    cur_b = torch.full((B, Tc), NO_BASS_ID, dtype=torch.long, device=device)
    is_masked = ~pad_mask  # True = still needs unmasking

    if locked_mask is not None and locked_chord_id is not None:
        cur_c = torch.where(locked_mask, locked_chord_id, cur_c)
        if locked_bass_pc is not None:
            cur_b = torch.where(locked_mask, locked_bass_pc, cur_b)
        is_masked = is_masked & (~locked_mask)

    init_masked_counts = is_masked.sum(dim=1).float()  # [B]
    final_action_logits = None

    for step in range(num_steps):
        if not is_masked.any():
            break
        with amp_ctx:
            out = model.decode_masked(enc_c, cur_c, cur_b, chord_pad_mask=pad_mask)
            c_logits = out["chord_313_logits"].float()
            h_dec = out["dec_h"]
            final_action_logits = out["action_logits"].float()

        probs = F.softmax(c_logits, dim=-1)
        if temperature > 1e-5:
            cand_c = _sample_from_logits(c_logits, temperature=temperature, top_p=0.9)
            conf = probs.gather(-1, cand_c.unsqueeze(-1)).squeeze(-1)
        else:
            conf, cand_c = probs.max(dim=-1)

        with amp_ctx:
            cand_b = _predict_bass_from_model(model, h_dec, cand_c)

        # Cosine schedule: fraction remaining masked after this step
        frac_remain = math.cos(0.5 * math.pi * (step + 1) / num_steps)
        conf_masked = torch.where(is_masked, conf, torch.full_like(conf, -1.0))

        for b in range(B):
            n_rem_cur = int(is_masked[b].sum().item())
            if n_rem_cur == 0:
                continue
            target_rem = 0 if step == num_steps - 1 else int(round(init_masked_counts[b].item() * frac_remain))
            n_unmask = max(1, n_rem_cur - target_rem)
            n_unmask = min(n_unmask, n_rem_cur)
            top_pos = torch.topk(conf_masked[b], k=n_unmask).indices
            cur_c[b, top_pos] = cand_c[b, top_pos]
            cur_b[b, top_pos] = cand_b[b, top_pos]
            is_masked[b, top_pos] = False

    # Final bass + action pass with all chords unmasked
    with amp_ctx:
        out = model.decode_masked(enc_c, cur_c, cur_b, chord_pad_mask=pad_mask)
        cur_b = _predict_bass_from_model(model, out["dec_h"], cur_c)
        act_pred = out["action_logits"].argmax(dim=-1)

    # Derive consistent onset mask (chord changes or predicted NEW_CHORD)
    pred_on = torch.zeros((B, Tc), dtype=torch.long, device=device)
    pred_on[:, 0] = (cur_c[:, 0] < NUM_CHORD_CLASSES).long()
    if Tc > 1:
        changed = (cur_c[:, 1:] != cur_c[:, :-1]) & (cur_c[:, 1:] < NUM_CHORD_CLASSES)
        pred_on[:, 1:] = (changed | ((act_pred[:, 1:] == ACTION_NEW_CHORD) & (cur_c[:, 1:] < NUM_CHORD_CLASSES))).long()

    return cur_c, cur_b, pred_on, key_logits.argmax(dim=-1)


@torch.no_grad()
def score_candidate_with_masked(
    masked_model: nn.Module,
    single_batch: dict[str, torch.Tensor],
    cand_chord_id: np.ndarray,
    cand_bass_pc: np.ndarray,
    cand_onset: np.ndarray,
    use_amp: bool = True,
) -> float:
    """Compute bidirectional leave-one-chord-event-out pseudo-log-likelihood using EquiHarm-Masked!

    Masks each contiguous chord event one at a time (in a single batched GPU pass!)
    so every chord is scored conditioned on the FULL melody AND BOTH past & future chords!
    """
    masked_model.eval()
    device = single_batch["mel_pc"].device
    Tc = len(cand_chord_id)
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if (use_amp and device.type == "cuda") else torch.amp.autocast("cpu", enabled=False)

    # Identify chord event spans
    spans: list[tuple[int, int]] = []
    s = 0
    for t in range(1, Tc):
        if cand_onset[t] > 0 or cand_chord_id[t] != cand_chord_id[t - 1]:
            spans.append((s, t))
            s = t
    spans.append((s, Tc))
    if not spans:
        return 0.0

    with amp_ctx:
        enc_c, _ = masked_model.encode_melody(
            single_batch["mel_pc"],
            single_batch["mel_prev_iv"],
            single_batch["mel_next_iv"],
            single_batch["scalar_feats"],
            single_batch["meter_ids"],
            mel_pad_mask=None,
        )

    c_t = torch.tensor(cand_chord_id, dtype=torch.long, device=device)
    b_t = torch.tensor(cand_bass_pc, dtype=torch.long, device=device)

    N = len(spans)
    enc_rep = enc_c.expand(N, *enc_c.shape[1:])
    mc = c_t.unsqueeze(0).repeat(N, 1)
    mb = b_t.unsqueeze(0).repeat(N, 1)
    for i, (st, en) in enumerate(spans):
        mc[i, st:en] = masked_model.MASK_CHORD_ID
        mb[i, st:en] = NO_BASS_ID

    # Process in chunks of 32 if song has many events
    total_lp = 0.0
    total_frames = 0
    for off in range(0, N, 32):
        end_off = min(N, off + 32)
        with amp_ctx:
            out = masked_model.decode_masked(
                enc_rep[off:end_off], mc[off:end_off], mb[off:end_off], chord_pad_mask=None
            )
            lp = F.log_softmax(out["chord_313_logits"].float(), dim=-1)  # [chunk, Tc, 313]
        for j, idx in enumerate(range(off, end_off)):
            st, en = spans[idx]
            tgt = c_t[st:en]
            total_lp += float(lp[j, st:en].gather(-1, tgt.unsqueeze(-1)).sum().item())
            total_frames += (en - st)

    return total_lp / max(1, total_frames)


@torch.no_grad()
def evaluate_model_on_songs(
    model: nn.Module,
    songs: list[dict[str, Any]],
    *,
    model_type: str = "ar",  # "ar" or "masked"
    chord_stride: int = 2,
    max_mel_len: int = 768,
    batch_size: int = 32,
    device: torch.device = torch.device("cuda"),
    onset_bias: float = 0.0,
    temperature: float = 0.0,
    num_masked_steps: int = 12,
    evaluate_key_acc: bool = True,
) -> tuple[list[dict[str, np.ndarray]], dict[str, float]]:
    """Run true free-generation on a full list of songs (sorted by length for max GPU speed)."""
    # Sort indices by length so dynamic padding is minimal
    order = sorted(range(len(songs)), key=lambda i: songs[i]["T"])
    ds = HarmonizationDataset(
        [songs[i] for i in order],
        max_mel_len=max_mel_len,
        chord_stride=chord_stride,
        augment_transpose=False,
        melody_dropout_prob=0.0,
        random_crop=False,
    )

    preds_ordered: list[dict[str, np.ndarray]] = []
    key_correct = 0
    key_tonic_correct = 0
    key_total = 0

    for start in range(0, len(ds), batch_size):
        items = [ds[i] for i in range(start, min(len(ds), start + batch_size))]
        batch = collate_harmonization_batch(items)
        batch = {k: v.to(device) for k, v in batch.items()}

        if model_type == "masked":
            pc, pb, pon, kpred = decode_masked_iterative_batch(
                model, batch, num_steps=num_masked_steps, temperature=temperature
            )
        else:
            pc, pb, pon, kpred = decode_ar_batch(
                model, batch, temperature=temperature, onset_bias=onset_bias
            )

        for b_idx, item in enumerate(items):
            Lc = len(item["chord_id"])
            preds_ordered.append({
                "chord_id": pc[b_idx, :Lc].cpu().numpy(),
                "chord_bass": pb[b_idx, :Lc].cpu().numpy(),
                "chord_onset": pon[b_idx, :Lc].cpu().numpy().astype(np.int8),
            })
            if evaluate_key_acc:
                kt = item["key_tonic"]
                km = item["key_mode"]
                kp = kpred[b_idx, :Lc].cpu().numpy()
                kp_tonic = kp // 7
                kp_mode = kp % 7
                key_tonic_correct += int((kp_tonic == kt).sum())
                key_correct += int(((kp_tonic == kt) & (kp_mode == km)).sum())
                key_total += Lc

    # Restore original song order
    preds = [None] * len(songs)
    for orig_idx, pr in zip(order, preds_ordered):
        preds[orig_idx] = pr

    extra = {}
    if evaluate_key_acc and key_total > 0:
        extra["key_tonic_acc"] = key_tonic_correct / key_total
        extra["key_full_acc"] = key_correct / key_total
    return preds, extra
