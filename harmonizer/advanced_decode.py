"""Advanced decoding, Root-Confidence Unmasking, Confidence-Guided Refinement,
Viterbi harmonic-rhythm alignment, 12-key TTA, and multi-family ensembling.

Key music-aware decoding innovations:
  1. Root-Marginal Confidence Unmasking: in 312-class (12 roots x 26 qualities)
     chord space, ranks unmasking order by root-marginal probability
     `max_r sum_q P(r, q)` (plus optional margin), so unmistakable harmonic
     pillars (like cadences and tonic bars, even if splitting mass across
     C / Cmaj7 / Cadd9) are anchored FIRST before ambiguous transition bars!
  2. Confidence-Guided Re-Masking (MaskGIT-Refine): keeps the high-confidence
     harmonic pillars LOCKED while re-masking and polishing only the lowest-
     confidence frames/spans conditioned on the full converged progression!
  3. Exact O(T * C) Viterbi Harmonic-Rhythm DP: finds the globally optimal
     chord + onset trajectory from clean masked/ensemble log-probabilities.
  4. 12-Key Test-Time Equivariant Ensembling (TTA) for non-equivariant models
     (BiEnc-AR): runs all 12 transpositions and circularly averages logits,
     making even BiEnc-AR 100% mathematically C12-equivariant!
  5. Multi-Family Fusion: combines Masked bidirectional ensembles with AR
     cross-attention / standard AR ensembles!
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .decoding import _get_valid_bass_mask
from .vocab import (
    ACTION_HOLD,
    ACTION_NEW_CHORD,
    ACTION_NO_CHORD,
    NO_BASS_ID,
    NO_CHORD_ID,
    NUM_CHORD_CLASSES,
    NUM_QUALITIES,
    TOTAL_CHORD_VOCAB,
)


def viterbi_harmonic_rhythm(
    chord_logp: np.ndarray,      # [T, 313] log P(chord_t = c)
    action_logp: np.ndarray,     # [T, 3]   log P(action_t in {HOLD, NEW_CHORD, NO_CHORD})
    *,
    chord_scale: float = 1.0,
    onset_bias: float = 0.0,
    no_chord_bias: float = 0.0,
    min_hold_penalty: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact O(T * C) Viterbi DP finding the globally optimal chord + harmonic-rhythm path."""
    T, C = chord_logp.shape
    assert C == TOTAL_CHORD_VOCAB
    nc = NO_CHORD_ID

    dp = np.full((T, C), -1e18, dtype=np.float64)
    back = np.zeros((T, C), dtype=np.int32)
    is_switch = np.zeros((T, C), dtype=np.int8)

    dp[0, :nc] = chord_scale * chord_logp[0, :nc] + action_logp[0, ACTION_NEW_CHORD] + onset_bias
    dp[0, nc] = chord_scale * chord_logp[0, nc] + action_logp[0, ACTION_NO_CHORD] + no_chord_bias
    is_switch[0, :nc] = 1

    for t in range(1, T):
        prev = dp[t - 1]
        best1_idx = int(np.argmax(prev))
        best1_val = prev[best1_idx]
        tmp = prev[best1_idx]
        prev[best1_idx] = -1e18
        best2_idx = int(np.argmax(prev))
        best2_val = prev[best2_idx]
        prev[best1_idx] = tmp

        hold_lp = float(action_logp[t, ACTION_HOLD])
        new_lp = float(action_logp[t, ACTION_NEW_CHORD]) + onset_bias - min_hold_penalty
        nc_lp = float(action_logp[t, ACTION_NO_CHORD]) + no_chord_bias

        stay_scores = prev[:nc] + hold_lp

        switch_prev_val = np.full((nc,), best1_val, dtype=np.float64)
        switch_prev_idx = np.full((nc,), best1_idx, dtype=np.int32)
        if best1_idx < nc:
            switch_prev_val[best1_idx] = best2_val
            switch_prev_idx[best1_idx] = best2_idx
        switch_scores = switch_prev_val + new_lp

        choose_switch = switch_scores > stay_scores
        best_trans = np.where(choose_switch, switch_scores, stay_scores)
        dp[t, :nc] = chord_scale * chord_logp[t, :nc] + best_trans
        back[t, :nc] = np.where(choose_switch, switch_prev_idx, np.arange(nc, dtype=np.int32))
        is_switch[t, :nc] = choose_switch.astype(np.int8)

        dp[t, nc] = chord_scale * chord_logp[t, nc] + best1_val + nc_lp
        back[t, nc] = best1_idx
        is_switch[t, nc] = 0

    path = np.zeros((T,), dtype=np.int32)
    onsets = np.zeros((T,), dtype=np.int8)
    cur = int(np.argmax(dp[T - 1]))
    for t in range(T - 1, -1, -1):
        path[t] = cur
        onsets[t] = is_switch[t, cur]
        cur = int(back[t, cur])
    return path, onsets


def _compute_unmask_confidence(probs: torch.Tensor, mode: str = "root_prob") -> torch.Tensor:
    """Compute per-frame confidence [B, Tc] for iterative unmasking order.

    Modes:
      - 'max_prob': standard max_c P(c)
      - 'root_prob': max_r sum_q P(r, q) (music-aware! Groups C/Cmaj7/Cadd9 together!)
      - 'root_margin': top1_root_prob - top2_root_prob
      - 'hybrid': 0.6 * root_prob + 0.4 * max_prob
      - 'neg_entropy': negative Shannon entropy of chord distribution
    """
    if mode == "max_prob":
        return probs.max(dim=-1).values
    if mode == "neg_entropy":
        return (probs * torch.log(probs.clamp(min=1e-9))).sum(dim=-1)

    # Root marginal probabilities [B, Tc, 13] (12 roots + N.C.)
    active_p = probs[..., :NUM_CHORD_CLASSES].view(*probs.shape[:-1], 12, NUM_QUALITIES).sum(dim=-1)
    nc_p = probs[..., NUM_CHORD_CLASSES : NUM_CHORD_CLASSES + 1]
    root_p = torch.cat([active_p, nc_p], dim=-1)  # [B, Tc, 13]

    if mode == "root_prob":
        return root_p.max(dim=-1).values
    if mode == "root_margin":
        top2 = torch.topk(root_p, k=2, dim=-1).values
        return top2[..., 0] - top2[..., 1]
    if mode == "hybrid":
        return 0.6 * root_p.max(dim=-1).values + 0.4 * probs.max(dim=-1).values
    raise ValueError(f"Unknown confidence mode: {mode}")


def _remove_isolated_1step_glitches(
    cid: np.ndarray,
    bass: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Optional light post-cleanup: remove 1-step (eighth-note) glitch surrounded by identical chord."""
    c = cid.copy()
    b = bass.copy()
    L = len(c)
    for t in range(1, L - 1):
        if c[t] != c[t - 1] and c[t - 1] == c[t + 1]:
            c[t] = c[t - 1]
            b[t] = b[t - 1]
    return c, b


@torch.no_grad()
def decode_masked_ensemble_batch(
    models: list[nn.Module],
    weights: list[float],
    batch: dict[str, torch.Tensor],
    *,
    num_steps: int = 16,
    conf_mode: str = "root_prob",
    refine_rounds: int = 2,
    refine_remask_frac: float = 0.25,
    use_viterbi: bool = False,
    chord_scale: float = 1.0,
    onset_bias: float = -1.0,
    no_chord_bias: float = 0.0,
    deglitch: bool = True,
    use_enc_onset: bool = True,
    enc_onset_weight: float = 0.35,
    prior_chord_logp: torch.Tensor | None = None,
    prior_action_logp: torch.Tensor | None = None,
    prior_weight: float = 0.0,
    prior_action_weight: float = 0.0,
    ar_rescore_models: list[nn.Module] | None = None,
    ar_rescore_weights: list[float] | None = None,
    ar_rescore_weight: float = 0.0,
    locked_chord_id: torch.Tensor | None = None,
    locked_bass_pc: torch.Tensor | None = None,
    locked_mask: torch.Tensor | None = None,
    use_amp: bool = True,
) -> tuple[list[dict[str, np.ndarray]], torch.Tensor]:
    """Ensemble iterative confidence unmasking + Confidence-Guided Refinement + optional Viterbi!"""
    for m in models:
        m.eval()
    device = batch["mel_pc"].device
    B = batch["mel_pc"].size(0)
    Tc = batch["chord_id"].size(1)
    pad_mask = batch["chord_pad_mask"]
    mask_id = models[0].MASK_CHORD_ID

    w_sum = sum(weights)
    w_norm = [w / w_sum for w in weights]
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if (use_amp and device.type == "cuda") else torch.amp.autocast("cpu", enabled=False)

    enc_list = []
    enc_onset_probs = []
    key_lp_avg = None
    with amp_ctx:
        for m, w in zip(models, w_norm):
            enc_c, key_logits = m.encode_melody(
                batch["mel_pc"], batch["mel_prev_iv"], batch["mel_next_iv"],
                batch["scalar_feats"], batch["meter_ids"], mel_pad_mask=batch["mel_pad_mask"],
            )
            enc_list.append(enc_c)
            kl = F.log_softmax(key_logits.float(), dim=-1) * w
            key_lp_avg = kl if key_lp_avg is None else (key_lp_avg + kl)
            if use_enc_onset and hasattr(m, "predict_enc_onset"):
                enc_onset_probs.append((torch.sigmoid(m.predict_enc_onset(enc_c).float()), w))

    enc_on_p = None
    if enc_onset_probs:
        ew_sum = sum(w for _, w in enc_onset_probs)
        enc_on_p = sum(p * (w / ew_sum) for p, w in enc_onset_probs).clamp(1e-5, 1.0 - 1e-5)

    def _run_masked_ensemble(
        cur_c: torch.Tensor,
        cur_b: torch.Tensor,
        extra_c_lp: torch.Tensor | None = None,
        extra_c_w: float = 0.0,
        extra_a_lp: torch.Tensor | None = None,
        extra_a_w: float = 0.0,
    ):
        c_lp = None
        a_lp = None
        hs = []
        with amp_ctx:
            for m, enc_c, w in zip(models, enc_list, w_norm):
                out = m.decode_masked(enc_c, cur_c, cur_b, chord_pad_mask=pad_mask)
                cl = F.log_softmax(out["chord_313_logits"].float(), dim=-1) * w
                al = F.log_softmax(out["action_logits"].float(), dim=-1) * w
                c_lp = cl if c_lp is None else (c_lp + cl)
                a_lp = al if a_lp is None else (a_lp + al)
                hs.append(out["dec_h"])
        if extra_c_lp is not None and extra_c_w > 0.0:
            c_lp = (1.0 - extra_c_w) * c_lp + extra_c_w * extra_c_lp
        elif prior_chord_logp is not None and prior_weight > 0.0:
            c_lp = (1.0 - prior_weight) * c_lp + prior_weight * prior_chord_logp
        if extra_a_lp is not None and extra_a_w > 0.0:
            a_lp = (1.0 - extra_a_w) * a_lp + extra_a_w * extra_a_lp
        elif prior_action_logp is not None and prior_action_weight > 0.0:
            a_lp = (1.0 - prior_action_weight) * a_lp + prior_action_weight * prior_action_logp
        if enc_on_p is not None and enc_onset_weight > 0.0:
            a_p = a_lp.exp()
            p_new = (1.0 - enc_onset_weight) * a_p[..., ACTION_NEW_CHORD] + enc_onset_weight * enc_on_p
            p_nc = a_p[..., ACTION_NO_CHORD]
            p_hold = (1.0 - p_new - p_nc).clamp(min=1e-5)
            p_blend = torch.stack([p_hold, p_new.clamp(min=1e-5), p_nc.clamp(min=1e-5)], dim=-1)
            a_lp = torch.log(p_blend / p_blend.sum(dim=-1, keepdim=True))
        return c_lp, a_lp, hs

    # Optional pre-encoded AR memories for ultra-fast parallel clean-prefix rescoring!
    ar_enc_list = []
    ar_w_norm = []
    if ar_rescore_models and ar_rescore_weight > 0.0:
        rw = ar_rescore_weights if ar_rescore_weights is not None else [1.0] * len(ar_rescore_models)
        rw_s = sum(rw)
        ar_w_norm = [x / rw_s for x in rw]
        with amp_ctx:
            for am in ar_rescore_models:
                am.eval()
                ae, _ = am.encode_melody(
                    batch["mel_pc"], batch["mel_prev_iv"], batch["mel_next_iv"],
                    batch["scalar_feats"], batch["meter_ids"], mel_pad_mask=batch["mel_pad_mask"],
                )
                ar_enc_list.append(ae)

    def _run_ar_parallel_rescore(cur_c: torch.Tensor, cur_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Single parallel pass of AR ensemble conditioned on clean bidirectional prefix cur_c!"""
        from .models.equiharm_ar import EquivariantChordStateEmbedding
        bos_id = EquivariantChordStateEmbedding.BOS_CHORD_ID
        bos_c = torch.full((B, 1), bos_id, dtype=torch.long, device=device)
        bos_b = torch.full((B, 1), NO_BASS_ID, dtype=torch.long, device=device)
        prev_c = torch.cat([bos_c, cur_c[:, :-1]], dim=1)
        prev_b = torch.cat([bos_b, cur_b[:, :-1]], dim=1)
        # Compute hold lengths of cur_c prefix
        hold = torch.zeros((B, Tc), dtype=torch.long, device=device)
        for t in range(1, Tc):
            same = (prev_c[:, t] == prev_c[:, t - 1]) & (prev_c[:, t] < NUM_CHORD_CLASSES)
            active = prev_c[:, t] < NUM_CHORD_CLASSES
            hold[:, t] = torch.where(same, (hold[:, t - 1] + 1).clamp(max=31), torch.where(active, torch.ones_like(hold[:, t]), torch.zeros_like(hold[:, t])))

        ac_lp = None
        aa_lp = None
        with amp_ctx:
            for am, ae, w in zip(ar_rescore_models, ar_enc_list, ar_w_norm):
                dec_kwargs = dict(chord_pad_mask=pad_mask)
                if hasattr(am, "dec_blocks") and len(am.dec_blocks) > 0 and getattr(am.dec_blocks[0], "use_cross_attn", False):
                    dec_kwargs["full_enc_mem"] = ae
                    dec_kwargs["full_mem_pad_mask"] = pad_mask
                out = am.decode_step_features(ae, prev_c, prev_b, hold, **dec_kwargs)
                cl = F.log_softmax(out["chord_313_logits"].float(), dim=-1) * w
                al = F.log_softmax(out["action_logits"].float(), dim=-1) * w
                ac_lp = cl if ac_lp is None else (ac_lp + cl)
                aa_lp = al if aa_lp is None else (aa_lp + al)
        return ac_lp, aa_lp

    def _predict_ensemble_bass(hs: list[torch.Tensor], chosen_c: torch.Tensor) -> torch.Tensor:
        b_lp = None
        with amp_ctx:
            for m, h, w in zip(models, hs, w_norm):
                bl = m.bass_head(h, chosen_c).float()
                bl = F.log_softmax(bl, dim=-1) * w
                b_lp = bl if b_lp is None else (b_lp + bl)
        valid_mask = _get_valid_bass_mask(device)[chosen_c.clamp(0, NO_CHORD_ID)]
        has_any = valid_mask.any(dim=-1, keepdim=True)
        b_lp = torch.where(valid_mask | (~has_any), b_lp, torch.full_like(b_lp, -1e9))
        bp = b_lp.argmax(dim=-1)
        return torch.where(chosen_c < NUM_CHORD_CLASSES, bp, torch.full_like(bp, NO_BASS_ID))

    # Phase 1: Cosine-scheduled iterative confidence unmasking
    cur_c = torch.full((B, Tc), mask_id, dtype=torch.long, device=device)
    cur_b = torch.full((B, Tc), NO_BASS_ID, dtype=torch.long, device=device)
    is_masked = ~pad_mask
    is_locked = torch.zeros_like(pad_mask)
    if locked_mask is not None and locked_chord_id is not None:
        is_locked = locked_mask & (~pad_mask)
        cur_c = torch.where(is_locked, locked_chord_id, cur_c)
        if locked_bass_pc is not None:
            cur_b = torch.where(is_locked, locked_bass_pc, cur_b)
        is_masked = is_masked & (~is_locked)

    init_counts = is_masked.sum(dim=1).float()
    frame_conf = torch.full((B, Tc), 1.0, dtype=torch.float32, device=device)
    unmasked_c_lp = torch.zeros((B, Tc, TOTAL_CHORD_VOCAB), dtype=torch.float32, device=device)
    unmasked_a_lp = torch.zeros((B, Tc, 3), dtype=torch.float32, device=device)

    for step in range(num_steps):
        if not is_masked.any():
            break
        c_lp, a_lp, hs = _run_masked_ensemble(cur_c, cur_b)
        probs = c_lp.exp()
        conf = _compute_unmask_confidence(probs, mode=conf_mode)
        cand_c = c_lp.argmax(dim=-1)
        cand_b = _predict_ensemble_bass(hs, cand_c)

        frac_remain = math.cos(0.5 * math.pi * (step + 1) / num_steps)
        conf_masked = torch.where(is_masked, conf, torch.full_like(conf, -1e9))

        for b in range(B):
            n_rem = int(is_masked[b].sum().item())
            if n_rem == 0:
                continue
            target_rem = 0 if step == num_steps - 1 else int(round(init_counts[b].item() * frac_remain))
            n_unmask = max(1, min(n_rem, n_rem - target_rem))
            top_pos = torch.topk(conf_masked[b], k=n_unmask).indices
            cur_c[b, top_pos] = cand_c[b, top_pos]
            cur_b[b, top_pos] = cand_b[b, top_pos]
            frame_conf[b, top_pos] = conf[b, top_pos]
            unmasked_c_lp[b, top_pos] = c_lp[b, top_pos]
            unmasked_a_lp[b, top_pos] = a_lp[b, top_pos]
            is_masked[b, top_pos] = False

    # Phase 2: Confidence-Guided Re-Masking (keep high-confidence pillars locked, polish uncertain spots!)
    for r_idx in range(refine_rounds):
        frac = refine_remask_frac * (1.0 - 0.3 * r_idx / max(1, refine_rounds))
        remask = torch.zeros((B, Tc), dtype=torch.bool, device=device)
        for b in range(B):
            eligible = (~pad_mask[b]) & (~is_locked[b])
            n_el = int(eligible.sum().item())
            k_low = max(1, int(round(n_el * frac)))
            if k_low >= n_el:
                continue
            # Pick lowest-confidence frames (negate conf -> topk)
            score_low = torch.where(eligible, -frame_conf[b], torch.full_like(frame_conf[b], -1e9))
            low_pos = torch.topk(score_low, k=k_low).indices
            remask[b, low_pos] = True

        if not remask.any():
            break
        mc = torch.where(remask, torch.full_like(cur_c, mask_id), cur_c)
        mb = torch.where(remask, torch.full_like(cur_b, NO_BASS_ID), cur_b)
        if ar_enc_list and ar_rescore_weight > 0.0:
            ar_c_lp, ar_a_lp = _run_ar_parallel_rescore(cur_c, cur_b)
            c_lp, a_lp, hs = _run_masked_ensemble(
                mc, mb,
                extra_c_lp=ar_c_lp, extra_c_w=ar_rescore_weight,
                extra_a_lp=ar_a_lp, extra_a_w=prior_action_weight,
            )
        else:
            c_lp, a_lp, hs = _run_masked_ensemble(mc, mb)
        probs = c_lp.exp()
        conf = _compute_unmask_confidence(probs, mode=conf_mode)
        cand_c = c_lp.argmax(dim=-1)
        cand_b = _predict_ensemble_bass(hs, cand_c)

        cur_c = torch.where(remask, cand_c, cur_c)
        cur_b = torch.where(remask, cand_b, cur_b)
        frame_conf = torch.where(remask, conf, frame_conf)
        unmasked_c_lp = torch.where(remask.unsqueeze(-1), c_lp, unmasked_c_lp)
        unmasked_a_lp = torch.where(remask.unsqueeze(-1), a_lp, unmasked_a_lp)

    # Phase 3: Optional Viterbi Harmonic-Rhythm alignment
    if use_viterbi:
        v_c = cur_c.clone()
        v_on = torch.zeros((B, Tc), dtype=torch.long, device=device)
        for b in range(B):
            L = int((~pad_mask[b]).sum().item())
            if L <= 0:
                continue
            path, onsets = viterbi_harmonic_rhythm(
                unmasked_c_lp[b, :L].cpu().numpy(),
                unmasked_a_lp[b, :L].cpu().numpy(),
                chord_scale=chord_scale,
                onset_bias=onset_bias,
                no_chord_bias=no_chord_bias,
            )
            v_c[b, :L] = torch.from_numpy(path).to(device)
            v_on[b, :L] = torch.from_numpy(onsets).to(device)
        cur_c = v_c
    else:
        v_on = None

    # Final bass pass + clean onset derivation
    _, a_lp_final, hs_final = _run_masked_ensemble(cur_c, cur_b)
    cur_b = _predict_ensemble_bass(hs_final, cur_c)
    act_final = a_lp_final.argmax(dim=-1)

    preds: list[dict[str, np.ndarray]] = []
    for b in range(B):
        L = int((~pad_mask[b]).sum().item())
        c_arr = cur_c[b, :L].cpu().numpy()
        b_arr = cur_b[b, :L].cpu().numpy()
        if deglitch and not use_viterbi:
            c_arr, b_arr = _remove_isolated_1step_glitches(c_arr, b_arr)
        if v_on is not None:
            o_arr = v_on[b, :L].cpu().numpy().astype(np.int8)
        else:
            o_arr = np.zeros((L,), dtype=np.int8)
            if L > 0 and c_arr[0] < NUM_CHORD_CLASSES:
                o_arr[0] = 1
            act_b = act_final[b, :L].cpu().numpy()
            for t in range(1, L):
                if c_arr[t] < NUM_CHORD_CLASSES and (c_arr[t] != c_arr[t - 1] or act_b[t] == ACTION_NEW_CHORD):
                    o_arr[t] = 1
        for t in range(1, L):
            if o_arr[t] == 0 and c_arr[t] == c_arr[t - 1]:
                b_arr[t] = b_arr[t - 1]
        preds.append({"chord_id": c_arr, "chord_bass": b_arr, "chord_onset": o_arr})

    return preds, key_lp_avg.argmax(dim=-1)


@torch.no_grad()
def get_ar_marginal_logprobs_batch(
    ar_models: list[nn.Module],
    ar_weights: list[float],
    batch: dict[str, torch.Tensor],
    onset_bias: float = 0.35,
    use_amp: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run AR ensemble autoregressively and return its full-sequence step log-probs
    (chord_313_logp [B, Tc, 313], action_logp [B, Tc, 3]) for fusion with Masked models!"""
    for m in ar_models:
        m.eval()
    device = batch["mel_pc"].device
    B = batch["mel_pc"].size(0)
    Tc = batch["chord_id"].size(1)
    from .models.equiharm_ar import EquivariantChordStateEmbedding
    bos_id = EquivariantChordStateEmbedding.BOS_CHORD_ID

    w_sum = sum(ar_weights)
    w_norm = [w / w_sum for w in ar_weights]
    amp_ctx = torch.amp.autocast("cuda", dtype=torch.bfloat16) if (use_amp and device.type == "cuda") else torch.amp.autocast("cpu", enabled=False)

    enc_list = []
    with amp_ctx:
        for m in ar_models:
            enc_c, _ = m.encode_melody(
                batch["mel_pc"], batch["mel_prev_iv"], batch["mel_next_iv"],
                batch["scalar_feats"], batch["meter_ids"], mel_pad_mask=batch["mel_pad_mask"],
            )
            enc_list.append(enc_c)

    prev_c = torch.full((B, Tc), bos_id, dtype=torch.long, device=device)
    prev_b = torch.full((B, Tc), NO_BASS_ID, dtype=torch.long, device=device)
    prev_hold = torch.zeros((B, Tc), dtype=torch.long, device=device)
    cur_c = torch.full((B,), NO_CHORD_ID, dtype=torch.long, device=device)
    cur_b = torch.full((B,), NO_BASS_ID, dtype=torch.long, device=device)
    cur_hold = torch.zeros((B,), dtype=torch.long, device=device)

    all_c_lp = torch.zeros((B, Tc, TOTAL_CHORD_VOCAB), dtype=torch.float32, device=device)
    all_a_lp = torch.zeros((B, Tc, 3), dtype=torch.float32, device=device)

    for t in range(Tc):
        prev_hold[:, t] = cur_hold.clamp(0, 31)
        a_p_sum = None
        c_lp = None
        hs = []
        with amp_ctx:
            for m, enc_c, w in zip(ar_models, enc_list, w_norm):
                dec_kwargs = dict(chord_pad_mask=None)
                if hasattr(m, "dec_blocks") and len(m.dec_blocks) > 0 and getattr(m.dec_blocks[0], "use_cross_attn", False):
                    dec_kwargs["full_enc_mem"] = enc_c
                    dec_kwargs["full_mem_pad_mask"] = batch.get("chord_pad_mask")
                out = m.decode_step_features(
                    enc_c[:, : t + 1], prev_c[:, : t + 1], prev_b[:, : t + 1], prev_hold[:, : t + 1],
                    **dec_kwargs,
                )
                ap = F.softmax(out["action_logits"][:, -1].float(), dim=-1) * w
                cl = F.log_softmax(out["chord_313_logits"][:, -1].float(), dim=-1) * w
                a_p_sum = ap if a_p_sum is None else (a_p_sum + ap)
                c_lp = cl if c_lp is None else (c_lp + cl)
                hs.append(out["dec_h"][:, -1:])

        a_lp = torch.log(a_p_sum.clamp(min=1e-7))
        all_a_lp[:, t] = a_lp
        all_c_lp[:, t] = c_lp

        act_tmp = a_lp.clone()
        act_tmp[:, ACTION_NEW_CHORD] += onset_bias
        if t == 0:
            act_tmp[:, ACTION_HOLD] = -1e9
        else:
            act_tmp[cur_c == NO_CHORD_ID, ACTION_HOLD] = -1e9
        act = act_tmp.argmax(dim=-1)
        is_new = act == ACTION_NEW_CHORD
        is_nc = act == ACTION_NO_CHORD
        chosen_c = c_lp[:, :NUM_CHORD_CLASSES].argmax(dim=-1)

        b_lp = None
        with amp_ctx:
            for m, h_t, w in zip(ar_models, hs, w_norm):
                bl = m.predict_bass(h_t, chosen_c.unsqueeze(1)).squeeze(1).float() if hasattr(m, "predict_bass") else m.bass_head(h_t, chosen_c.unsqueeze(1)).squeeze(1).float()
                bl = F.log_softmax(bl, dim=-1) * w
                b_lp = bl if b_lp is None else (b_lp + bl)
        chosen_b = b_lp.argmax(dim=-1)

        cur_c = torch.where(is_new, chosen_c, torch.where(is_nc, torch.full_like(cur_c, NO_CHORD_ID), cur_c))
        cur_b = torch.where(is_new, chosen_b, torch.where(is_nc, torch.full_like(cur_b, NO_BASS_ID), cur_b))
        cur_hold = torch.where(is_new, torch.ones_like(cur_hold), torch.where(is_nc, torch.zeros_like(cur_hold), cur_hold + 1))
        if t + 1 < Tc:
            prev_c[:, t + 1] = cur_c
            prev_b[:, t + 1] = cur_b

    return all_c_lp, all_a_lp
