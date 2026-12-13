"""EquiHarm-v2: Next-Generation Exact C12-Equivariant Conformer-Axial Harmonizers.

Upgrades over Wave 1 EquiHarm:
  1. Multi-Scale Temporal Conformer Conv (parallel depthwise temporal kernels 3 & 9,
     gated SiLU, applied identically per pitch-class fiber) -> instant beat & bar
     melody/chord aggregation while remaining 100% exact C12-equivariant!
  2. Exact C12-Equivariant Cross-Attention in EquiHarmARV2: every decoder layer
     dynamically re-queries the ENTIRE bidirectional melody memory conditioned on
     the chord progression generated so far!
  3. Music-Theory Chroma-Similarity Soft Target Loss: replaces uniform label
     smoothing with chroma-F1-weighted harmonic neighborhood targets (100% C12-
     equivariant, rewarding harmonically close substitutions over dissonant ones).
  4. Dedicated Encoder Harmonic-Rhythm Head (predicts chord onset boundaries
     directly from full-song melody) + DropPath regularization for deep 16-layer scaling.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..vocab import (
    ACTION_NEW_CHORD,
    CHORD_CHROMA_MATRIX,
    NO_BASS_ID,
    NUM_ACTIONS,
    NUM_CHORD_CLASSES,
    NUM_MODES,
    NUM_QUALITIES,
    TOTAL_CHORD_VOCAB,
)
from .equiharm_ar import (
    ConditionalBassHead,
    EquivariantChordStateEmbedding,
    EquivariantMelodyInput,
)
from .equiharm_masked import sample_chord_span_mask
from .layers import (
    EquivariantPitchAttention,
    EquivariantTemporalAttention,
    RMSNorm,
    SwiGLU,
    apply_rope,
    build_rope_cache,
)


def _drop_path(x: torch.Tensor, drop_prob: float, training: bool) -> torch.Tensor:
    if drop_prob <= 0.0 or not training:
        return x
    keep = 1.0 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)
    rnd = torch.empty(shape, dtype=x.dtype, device=x.device).bernoulli_(keep)
    return x * rnd / keep


def build_chroma_soft_targets(
    eps: float = 0.08,
    tau: float = 0.14,
    include_nc: bool = False,
) -> torch.Tensor:
    """Build exact C12-equivariant music-theory soft target matrix [C, C].

    For each ground-truth chord c*, puts (1 - eps) mass on exact c*, and
    distributes eps mass proportional to exp(ChromaF1(c, c*) / tau) over all
    other chords c != c*.
    """
    chroma = torch.tensor(CHORD_CHROMA_MATRIX[:NUM_CHORD_CLASSES], dtype=torch.float32)  # [312, 12]
    inter = chroma @ chroma.T  # [312, 312]
    sums = chroma.sum(dim=-1)
    f1 = 2.0 * inter / (sums[:, None] + sums[None, :]).clamp(min=1e-6)  # [312, 312]

    # Mask self from soft neighborhood distribution
    logits = f1 / tau
    eye = torch.eye(NUM_CHORD_CLASSES, dtype=torch.bool)
    logits = logits.masked_fill(eye, -1e9)
    soft_nb = F.softmax(logits, dim=-1)
    mat = (1.0 - eps) * eye.float() + eps * soft_nb  # [312, 312]

    if not include_nc:
        return mat

    # Extend to 313 x 313 with NO_CHORD_ID as clean one-hot (tiny uniform smoothing)
    full = torch.zeros((TOTAL_CHORD_VOCAB, TOTAL_CHORD_VOCAB), dtype=torch.float32)
    full[:NUM_CHORD_CLASSES, :NUM_CHORD_CLASSES] = mat
    full[NUM_CHORD_CLASSES, NUM_CHORD_CLASSES] = 1.0 - 0.02
    full[NUM_CHORD_CLASSES, :NUM_CHORD_CLASSES] = 0.02 / NUM_CHORD_CLASSES
    return full


def soft_target_ce(logits: torch.Tensor, targets: torch.Tensor, soft_matrix: torch.Tensor) -> torch.Tensor:
    """Compute cross-entropy against precomputed soft target rows soft_matrix[targets]."""
    log_p = F.log_softmax(logits, dim=-1)
    q = soft_matrix[targets].to(log_p.dtype)
    return -(q * log_p).sum(dim=-1).mean()


class EquivariantTemporalConv(nn.Module):
    """Multi-scale Conformer-style depthwise temporal conv applied identically to each fiber p.

    Supports both bidirectional (symmetric padding) and causal (left padding) modes.
    100% exact C12-equivariant!
    """

    def __init__(self, dim: int, dropout: float = 0.1, is_causal: bool = False):
        super().__init__()
        self.is_causal = is_causal
        self.pw_in = nn.Linear(dim, 2 * dim, bias=False)
        # Parallel multi-scale depthwise convs: k=3 (local) and k=9 (beat/half-bar)
        self.dw3 = nn.Conv1d(dim, dim, kernel_size=3, groups=dim, bias=True)
        self.dw9 = nn.Conv1d(dim, dim, kernel_size=9, groups=dim, bias=True)
        self.norm = RMSNorm(dim)
        self.pw_out = nn.Linear(dim, dim, bias=False)
        self.drop = nn.Dropout(dropout)

    def _conv1d(self, conv: nn.Conv1d, x: torch.Tensor, k: int) -> torch.Tensor:
        if self.is_causal:
            x_pad = F.pad(x, (k - 1, 0))
        else:
            pad = k // 2
            x_pad = F.pad(x, (pad, pad))
        return conv(x_pad)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        # x: [B, T, 12, D]
        B, T, P, D = x.shape
        if pad_mask is not None and pad_mask.any():
            x = x.masked_fill(pad_mask[:, :, None, None], 0.0)

        a, gate = self.pw_in(x).chunk(2, dim=-1)
        h = a * torch.sigmoid(gate)  # GLU
        # [B, T, 12, D] -> [B*12, D, T]
        ht = h.permute(0, 2, 3, 1).reshape(B * 12, D, T)
        y = 0.5 * (self._conv1d(self.dw3, ht, 3) + self._conv1d(self.dw9, ht, 9))
        y = y.view(B, 12, D, T).permute(0, 3, 1, 2)
        y = F.silu(self.norm(y))
        return self.drop(self.pw_out(y))


class EquivariantCrossAttention(nn.Module):
    """Exact C12-equivariant cross-attention from decoder [B, Tq, 12, D] to melody [B, Tk, 12, D]."""

    def __init__(
        self,
        dim: int,
        n_local_heads: int = 4,
        n_global_heads: int = 4,
        dropout: float = 0.1,
    ):
        super().__init__()
        total_heads = n_local_heads + n_global_heads
        assert dim % total_heads == 0
        self.dim = dim
        self.n_local = n_local_heads
        self.n_global = n_global_heads
        self.head_dim = dim // total_heads
        self.local_dim = n_local_heads * self.head_dim
        self.global_dim = n_global_heads * self.head_dim
        self.dropout = dropout

        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.kv_proj = nn.Linear(dim, 2 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        q_in: torch.Tensor,        # [B, Tq, 12, D]
        kv_in: torch.Tensor,       # [B, Tk, 12, D]
        cos_q: torch.Tensor,
        sin_q: torch.Tensor,
        cos_k: torch.Tensor,
        sin_k: torch.Tensor,
        kv_pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, Tq, P, D = q_in.shape
        Tk = kv_in.size(1)

        q = self.q_proj(q_in)
        k, v = self.kv_proj(kv_in).chunk(2, dim=-1)

        q_loc, q_glob = q.split([self.local_dim, self.global_dim], dim=-1)
        k_loc, k_glob = k.split([self.local_dim, self.global_dim], dim=-1)
        v_loc, v_glob = v.split([self.local_dim, self.global_dim], dim=-1)

        has_pad = kv_pad_mask is not None and kv_pad_mask.any()
        glob_mask = (~kv_pad_mask)[:, None, None, :] if has_pad else None
        loc_mask = glob_mask.repeat_interleave(12, dim=0) if has_pad else None

        outs = []
        if self.n_local > 0:
            ql = q_loc.view(B, Tq, 12, self.n_local, self.head_dim).permute(0, 2, 3, 1, 4).reshape(B * 12, self.n_local, Tq, self.head_dim)
            kl = k_loc.view(B, Tk, 12, self.n_local, self.head_dim).permute(0, 2, 3, 1, 4).reshape(B * 12, self.n_local, Tk, self.head_dim)
            vl = v_loc.view(B, Tk, 12, self.n_local, self.head_dim).permute(0, 2, 3, 1, 4).reshape(B * 12, self.n_local, Tk, self.head_dim)
            ql = apply_rope(ql, cos_q, sin_q)
            kl = apply_rope(kl, cos_k, sin_k)
            yl = F.scaled_dot_product_attention(
                ql, kl, vl, attn_mask=loc_mask,
                dropout_p=self.dropout if self.training else 0.0,
            )
            yl = yl.view(B, 12, self.n_local, Tq, self.head_dim).permute(0, 3, 1, 2, 4).reshape(B, Tq, 12, self.local_dim)
            outs.append(yl)

        if self.n_global > 0:
            qg = q_glob.view(B, Tq, 12, self.n_global, self.head_dim).permute(0, 3, 2, 1, 4)
            kg = k_glob.view(B, Tk, 12, self.n_global, self.head_dim).permute(0, 3, 2, 1, 4)
            vg = v_glob.view(B, Tk, 12, self.n_global, self.head_dim).permute(0, 3, 2, 1, 4)
            qg = apply_rope(qg, cos_q, sin_q).permute(0, 1, 3, 2, 4).reshape(B, self.n_global, Tq, 12 * self.head_dim)
            kg = apply_rope(kg, cos_k, sin_k).permute(0, 1, 3, 2, 4).reshape(B, self.n_global, Tk, 12 * self.head_dim)
            vg = vg.permute(0, 1, 3, 2, 4).reshape(B, self.n_global, Tk, 12 * self.head_dim)
            yg = F.scaled_dot_product_attention(
                qg, kg, vg, attn_mask=glob_mask,
                dropout_p=self.dropout if self.training else 0.0,
            )
            yg = yg.view(B, self.n_global, Tq, 12, self.head_dim).permute(0, 2, 3, 1, 4).reshape(B, Tq, 12, self.global_dim)
            outs.append(yg)

        y = torch.cat(outs, dim=-1) if len(outs) > 1 else outs[0]
        return self.drop(self.out_proj(y))


class EquiConformerBlock(nn.Module):
    """Exact C12-equivariant Conformer-Axial Block:
    Temporal Attention -> Multi-Scale Temporal Conv -> Pitch Mixing -> Optional Cross-Attn -> SwiGLU.
    """

    def __init__(
        self,
        dim: int,
        n_local_heads: int = 4,
        n_global_heads: int = 4,
        n_pitch_heads: int = 8,
        dropout: float = 0.12,
        drop_path: float = 0.0,
        is_causal: bool = False,
        use_cross_attn: bool = False,
    ):
        super().__init__()
        self.drop_path = drop_path
        self.use_cross_attn = use_cross_attn

        self.norm_t = RMSNorm(dim)
        self.attn_t = EquivariantTemporalAttention(
            dim, n_local_heads=n_local_heads, n_global_heads=n_global_heads,
            dropout=dropout, is_causal=is_causal,
        )
        self.norm_c = RMSNorm(dim)
        self.tconv = EquivariantTemporalConv(dim, dropout=dropout, is_causal=is_causal)

        self.norm_p = RMSNorm(dim)
        self.attn_p = EquivariantPitchAttention(dim, n_heads=n_pitch_heads, dropout=dropout)

        if use_cross_attn:
            self.norm_x = RMSNorm(dim)
            self.norm_mem = RMSNorm(dim)
            self.cross_attn = EquivariantCrossAttention(
                dim, n_local_heads=n_local_heads, n_global_heads=n_global_heads, dropout=dropout,
            )

        self.norm_f = RMSNorm(dim)
        self.ffn = SwiGLU(dim, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
        mem: torch.Tensor | None = None,
        mem_pad_mask: torch.Tensor | None = None,
        cos_mem: torch.Tensor | None = None,
        sin_mem: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + _drop_path(self.attn_t(self.norm_t(x), cos, sin, pad_mask=pad_mask), self.drop_path, self.training)
        x = x + _drop_path(self.tconv(self.norm_c(x), pad_mask=pad_mask), self.drop_path, self.training)
        x = x + _drop_path(self.attn_p(self.norm_p(x)), self.drop_path, self.training)
        if self.use_cross_attn and mem is not None:
            cm = cos_mem if cos_mem is not None else cos
            sm = sin_mem if sin_mem is not None else sin
            x = x + _drop_path(
                self.cross_attn(self.norm_x(x), self.norm_mem(mem), cos, sin, cm, sm, kv_pad_mask=mem_pad_mask),
                self.drop_path, self.training,
            )
        x = x + _drop_path(self.ffn(self.norm_f(x)), self.drop_path, self.training)
        return x


@dataclass
class EquiHarmV2Config:
    d_fiber: int = 128
    n_enc_layers: int = 8
    n_dec_layers: int = 8
    n_local_heads: int = 4
    n_global_heads: int = 4
    n_pitch_heads: int = 8
    dropout: float = 0.15
    drop_path: float = 0.08
    chord_stride: int = 2
    max_seq_len: int = 1024
    full_mask_prob: float = 0.25
    chroma_soft_eps: float = 0.08
    chroma_soft_tau: float = 0.14

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EquiHarmMaskedV2(nn.Module):
    """Exact C12-Equivariant Conformer-Axial Bidirectional Masked Harmonizer v2."""

    MASK_CHORD_ID = EquivariantChordStateEmbedding.MASK_CHORD_ID

    def __init__(self, cfg: EquiHarmV2Config):
        super().__init__()
        self.cfg = cfg
        D = cfg.d_fiber
        self.head_dim = D // (cfg.n_local_heads + cfg.n_global_heads)

        self.mel_input = EquivariantMelodyInput(D)
        enc_dp = [cfg.drop_path * i / max(1, cfg.n_enc_layers - 1) for i in range(cfg.n_enc_layers)]
        self.enc_blocks = nn.ModuleList([
            EquiConformerBlock(
                D, n_local_heads=cfg.n_local_heads, n_global_heads=cfg.n_global_heads,
                n_pitch_heads=cfg.n_pitch_heads, dropout=cfg.dropout, drop_path=enc_dp[i],
                is_causal=False, use_cross_attn=False,
            )
            for i in range(cfg.n_enc_layers)
        ])
        self.enc_norm = RMSNorm(D)

        if cfg.chord_stride > 1:
            self.downsample = nn.Sequential(
                nn.Linear(D * cfg.chord_stride, D),
                nn.SiLU(),
                RMSNorm(D),
            )
        else:
            self.downsample = None

        self.key_head = nn.Linear(D, NUM_MODES)
        # Dedicated encoder harmonic-rhythm onset head (C12-invariant)
        self.enc_onset_head = nn.Sequential(
            nn.Linear(2 * D, D),
            nn.SiLU(),
            nn.Linear(D, 1),
        )

        self.chord_state_emb = EquivariantChordStateEmbedding(D)
        self.dec_fuse = nn.Sequential(
            nn.Linear(2 * D, D),
            nn.SiLU(),
            RMSNorm(D),
        )
        dec_dp = [cfg.drop_path * i / max(1, cfg.n_dec_layers - 1) for i in range(cfg.n_dec_layers)]
        self.dec_blocks = nn.ModuleList([
            EquiConformerBlock(
                D, n_local_heads=cfg.n_local_heads, n_global_heads=cfg.n_global_heads,
                n_pitch_heads=cfg.n_pitch_heads, dropout=cfg.dropout, drop_path=dec_dp[i],
                is_causal=False, use_cross_attn=False,
            )
            for i in range(cfg.n_dec_layers)
        ])
        self.dec_norm = RMSNorm(D)

        self.action_head = nn.Sequential(nn.Linear(2 * D, D), nn.SiLU(), nn.Linear(D, NUM_ACTIONS))
        self.chord_head = nn.Linear(D, NUM_QUALITIES)
        self.nc_logit_head = nn.Linear(2 * D, 1)
        self.bass_head = ConditionalBassHead(D)
        self.chroma_head = nn.Linear(D, 1)

        self.register_buffer("soft_312", build_chroma_soft_targets(cfg.chroma_soft_eps, cfg.chroma_soft_tau, False), persistent=False)
        self.register_buffer("soft_313", build_chroma_soft_targets(cfg.chroma_soft_eps, cfg.chroma_soft_tau, True), persistent=False)
        self._rope_cos: torch.Tensor | None = None
        self._rope_sin: torch.Tensor | None = None

    def _get_rope(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if self._rope_cos is None or self._rope_cos.size(0) < seq_len or self._rope_cos.device != device:
            L = max(seq_len, self.cfg.max_seq_len)
            self._rope_cos, self._rope_sin = build_rope_cache(L, self.head_dim, device)
        return self._rope_cos, self._rope_sin

    def encode_melody(
        self,
        mel_pc: torch.Tensor,
        mel_prev_iv: torch.Tensor,
        mel_next_iv: torch.Tensor,
        scalar_feats: torch.Tensor,
        meter_ids: torch.Tensor,
        mel_pad_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.mel_input(mel_pc, mel_prev_iv, mel_next_iv, scalar_feats, meter_ids)
        cos, sin = self._get_rope(x.size(1), x.device)
        for blk in self.enc_blocks:
            x = blk(x, cos, sin, pad_mask=mel_pad_mask)
        x = self.enc_norm(x)

        s = self.cfg.chord_stride
        if s > 1:
            B, Tm, P, D = x.shape
            Tc = Tm // s
            x = x[:, : Tc * s].view(B, Tc, s, P, D).permute(0, 1, 3, 2, 4).reshape(B, Tc, P, s * D)
            enc_c = self.downsample(x)
        else:
            enc_c = x

        key_logits = self.key_head(enc_c).flatten(-2)
        return enc_c, key_logits

    def predict_enc_onset(self, enc_c: torch.Tensor) -> torch.Tensor:
        pool = torch.cat([enc_c.mean(dim=2), enc_c.max(dim=2).values], dim=-1)
        return self.enc_onset_head(pool).squeeze(-1)  # [B, Tc]

    def decode_masked(
        self,
        enc_c: torch.Tensor,
        masked_chord_id: torch.Tensor,
        masked_bass_pc: torch.Tensor,
        chord_pad_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        c_emb = self.chord_state_emb(masked_chord_id, masked_bass_pc, hold_len=None)
        h = self.dec_fuse(torch.cat([enc_c, c_emb], dim=-1))
        cos, sin = self._get_rope(h.size(1), h.device)
        for blk in self.dec_blocks:
            h = blk(h, cos, sin, pad_mask=chord_pad_mask)
        h = self.dec_norm(h)

        h_pool = torch.cat([h.mean(dim=2), h.max(dim=2).values], dim=-1)
        action_logits = self.action_head(h_pool)
        chord_312 = self.chord_head(h).flatten(-2)
        nc_logit = self.nc_logit_head(h_pool)
        chord_313 = torch.cat([chord_312, nc_logit], dim=-1)
        chroma_logits = self.chroma_head(h).squeeze(-1)

        return {
            "dec_h": h,
            "action_logits": action_logits,
            "chord_312_logits": chord_312,
            "chord_313_logits": chord_313,
            "chroma_logits": chroma_logits,
        }

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        span_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        enc_c, key_logits = self.encode_melody(
            batch["mel_pc"], batch["mel_prev_iv"], batch["mel_next_iv"],
            batch["scalar_feats"], batch["meter_ids"], mel_pad_mask=batch["mel_pad_mask"],
        )
        enc_onset_logits = self.predict_enc_onset(enc_c)

        chord_id = batch["chord_id"]
        chord_bass = batch["chord_bass"]
        if span_mask is None:
            span_mask = sample_chord_span_mask(
                batch["chord_onset"], batch["chord_pad_mask"],
                full_mask_prob=self.cfg.full_mask_prob if self.training else 1.0,
            )

        masked_c = torch.where(span_mask, torch.full_like(chord_id, self.MASK_CHORD_ID), chord_id)
        masked_b = torch.where(span_mask, torch.full_like(chord_bass, NO_BASS_ID), chord_bass)
        dec_out = self.decode_masked(enc_c, masked_c, masked_b, chord_pad_mask=batch["chord_pad_mask"])
        dec_out["key_logits"] = key_logits
        dec_out["enc_onset_logits"] = enc_onset_logits
        dec_out["bass_logits"] = self.bass_head(dec_out["dec_h"], chord_id)
        dec_out["span_mask"] = span_mask
        return dec_out

    def compute_loss(
        self,
        batch: dict[str, torch.Tensor],
        out: dict[str, torch.Tensor],
        *,
        label_smoothing: float = 0.05,
        w_action: float = 1.0,
        w_enc_onset: float = 0.5,
        w_new_chord: float = 1.5,
        w_frame_chord: float = 1.0,
        w_bass: float = 0.5,
        w_chroma: float = 0.6,
        w_key: float = 0.3,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        valid = (~batch["chord_pad_mask"]) & out["span_mask"]
        all_valid = ~batch["chord_pad_mask"]
        action_tgt = batch["chord_action"]
        chord_id = batch["chord_id"]
        bass_tgt = batch["chord_bass"]

        act_m = torch.where(valid, action_tgt, torch.full_like(action_tgt, -100))
        loss_action = F.cross_entropy(out["action_logits"].reshape(-1, NUM_ACTIONS), act_m.reshape(-1), ignore_index=-100)

        loss_enc_onset = F.binary_cross_entropy_with_logits(
            out["enc_onset_logits"][all_valid], batch["chord_onset"][all_valid]
        ) if all_valid.any() else out["enc_onset_logits"].sum() * 0.0

        is_new = valid & (action_tgt == ACTION_NEW_CHORD) & (chord_id < NUM_CHORD_CLASSES)
        loss_new_chord = (
            soft_target_ce(out["chord_312_logits"][is_new], chord_id[is_new], self.soft_312)
            if is_new.any() else out["chord_312_logits"].sum() * 0.0
        )

        loss_frame_chord = (
            soft_target_ce(out["chord_313_logits"][valid], chord_id[valid], self.soft_313)
            if valid.any() else out["chord_313_logits"].sum() * 0.0
        )

        active_bass = valid & (chord_id < NUM_CHORD_CLASSES) & (bass_tgt < 12)
        if active_bass.any():
            bass_ce = F.cross_entropy(out["bass_logits"][active_bass], bass_tgt[active_bass], reduction="none")
            onset_w = torch.where(action_tgt[active_bass] == ACTION_NEW_CHORD, 3.0, 1.0)
            loss_bass = (bass_ce * onset_w).sum() / onset_w.sum()
        else:
            loss_bass = out["bass_logits"].sum() * 0.0

        loss_chroma = (
            F.binary_cross_entropy_with_logits(out["chroma_logits"][valid], batch["chord_chroma"][valid])
            if valid.any() else out["chroma_logits"].sum() * 0.0
        )

        has_mel = batch["scalar_feats"][:, 0, -1] > 0.5
        key_valid = all_valid & has_mel.unsqueeze(1) & (batch["key_tonic"] >= 0) & (batch["key_mode"] >= 0)
        if key_valid.any():
            key_tgt = batch["key_tonic"][key_valid] * NUM_MODES + batch["key_mode"][key_valid]
            loss_key = F.cross_entropy(out["key_logits"][key_valid], key_tgt)
        else:
            loss_key = out["key_logits"].sum() * 0.0

        total = (
            w_action * loss_action
            + w_enc_onset * loss_enc_onset
            + w_new_chord * loss_new_chord
            + w_frame_chord * loss_frame_chord
            + w_bass * loss_bass
            + w_chroma * loss_chroma
            + w_key * loss_key
        )
        return total, {
            "total": float(total.item()),
            "action": float(loss_action.item()),
            "enc_onset": float(loss_enc_onset.item()),
            "new_chord": float(loss_new_chord.item()),
            "frame_chord": float(loss_frame_chord.item()),
            "bass": float(loss_bass.item()),
            "chroma": float(loss_chroma.item()),
            "key": float(loss_key.item()),
        }


class EquiHarmARV2(nn.Module):
    """Exact C12-Equivariant Conformer Encoder + Cross-Attention Autoregressive Chord Decoder v2."""

    BOS_CHORD_ID = EquivariantChordStateEmbedding.BOS_CHORD_ID
    MASK_CHORD_ID = EquivariantChordStateEmbedding.MASK_CHORD_ID

    def __init__(self, cfg: EquiHarmV2Config):
        super().__init__()
        self.cfg = cfg
        D = cfg.d_fiber
        self.head_dim = D // (cfg.n_local_heads + cfg.n_global_heads)

        self.mel_input = EquivariantMelodyInput(D)
        enc_dp = [cfg.drop_path * i / max(1, cfg.n_enc_layers - 1) for i in range(cfg.n_enc_layers)]
        self.enc_blocks = nn.ModuleList([
            EquiConformerBlock(
                D, n_local_heads=cfg.n_local_heads, n_global_heads=cfg.n_global_heads,
                n_pitch_heads=cfg.n_pitch_heads, dropout=cfg.dropout, drop_path=enc_dp[i],
                is_causal=False, use_cross_attn=False,
            )
            for i in range(cfg.n_enc_layers)
        ])
        self.enc_norm = RMSNorm(D)

        if cfg.chord_stride > 1:
            self.downsample = nn.Sequential(
                nn.Linear(D * cfg.chord_stride, D),
                nn.SiLU(),
                RMSNorm(D),
            )
        else:
            self.downsample = None

        self.key_head = nn.Linear(D, NUM_MODES)
        self.enc_onset_head = nn.Sequential(nn.Linear(2 * D, D), nn.SiLU(), nn.Linear(D, 1))

        self.prev_chord_emb = EquivariantChordStateEmbedding(D)
        self.dec_fuse = nn.Sequential(nn.Linear(2 * D, D), nn.SiLU(), RMSNorm(D))

        dec_dp = [cfg.drop_path * i / max(1, cfg.n_dec_layers - 1) for i in range(cfg.n_dec_layers)]
        self.dec_blocks = nn.ModuleList([
            EquiConformerBlock(
                D, n_local_heads=cfg.n_local_heads, n_global_heads=cfg.n_global_heads,
                n_pitch_heads=cfg.n_pitch_heads, dropout=cfg.dropout, drop_path=dec_dp[i],
                is_causal=True, use_cross_attn=True,  # Re-queries full bidirectional melody!
            )
            for i in range(cfg.n_dec_layers)
        ])
        self.dec_norm = RMSNorm(D)

        self.action_head = nn.Sequential(nn.Linear(2 * D, D), nn.SiLU(), nn.Linear(D, NUM_ACTIONS))
        self.chord_head = nn.Linear(D, NUM_QUALITIES)
        self.nc_logit_head = nn.Linear(2 * D, 1)
        self.bass_head = ConditionalBassHead(D)
        self.chroma_head = nn.Linear(D, 1)

        self.register_buffer("soft_312", build_chroma_soft_targets(cfg.chroma_soft_eps, cfg.chroma_soft_tau, False), persistent=False)
        self.register_buffer("soft_313", build_chroma_soft_targets(cfg.chroma_soft_eps, cfg.chroma_soft_tau, True), persistent=False)
        self._rope_cos: torch.Tensor | None = None
        self._rope_sin: torch.Tensor | None = None

    def _get_rope(self, seq_len: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        if self._rope_cos is None or self._rope_cos.size(0) < seq_len or self._rope_cos.device != device:
            L = max(seq_len, self.cfg.max_seq_len)
            self._rope_cos, self._rope_sin = build_rope_cache(L, self.head_dim, device)
        return self._rope_cos, self._rope_sin

    def encode_melody(
        self,
        mel_pc: torch.Tensor,
        mel_prev_iv: torch.Tensor,
        mel_next_iv: torch.Tensor,
        scalar_feats: torch.Tensor,
        meter_ids: torch.Tensor,
        mel_pad_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.mel_input(mel_pc, mel_prev_iv, mel_next_iv, scalar_feats, meter_ids)
        cos, sin = self._get_rope(x.size(1), x.device)
        for blk in self.enc_blocks:
            x = blk(x, cos, sin, pad_mask=mel_pad_mask)
        x = self.enc_norm(x)

        s = self.cfg.chord_stride
        if s > 1:
            B, Tm, P, D = x.shape
            Tc = Tm // s
            x = x[:, : Tc * s].view(B, Tc, s, P, D).permute(0, 1, 3, 2, 4).reshape(B, Tc, P, s * D)
            enc_c = self.downsample(x)
        else:
            enc_c = x

        key_logits = self.key_head(enc_c).flatten(-2)
        return enc_c, key_logits

    def decode_step_features(
        self,
        enc_c: torch.Tensor,
        prev_chord_id: torch.Tensor,
        prev_bass_pc: torch.Tensor,
        prev_hold_len: torch.Tensor,
        chord_pad_mask: torch.Tensor | None = None,
        full_enc_mem: torch.Tensor | None = None,
        full_mem_pad_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run causal + cross-attention decoder.

        If `full_enc_mem` is passed (during incremental decoding), decoder attends
        cross-attention over the ENTIRE song's melody memory [B, Tc_full, 12, D],
        while aligned fusion uses enc_c[:, :t+1]!
        """
        mem = full_enc_mem if full_enc_mem is not None else enc_c
        mem_mask = full_mem_pad_mask if full_enc_mem is not None else chord_pad_mask

        prev_emb = self.prev_chord_emb(prev_chord_id, prev_bass_pc, prev_hold_len)
        h = self.dec_fuse(torch.cat([enc_c, prev_emb], dim=-1))
        max_L = max(h.size(1), mem.size(1))
        cos, sin = self._get_rope(max_L, h.device)
        for blk in self.dec_blocks:
            h = blk(h, cos, sin, pad_mask=chord_pad_mask, mem=mem, mem_pad_mask=mem_mask, cos_mem=cos, sin_mem=sin)
        h = self.dec_norm(h)

        h_pool = torch.cat([h.mean(dim=2), h.max(dim=2).values], dim=-1)
        action_logits = self.action_head(h_pool)
        chord_312 = self.chord_head(h).flatten(-2)
        nc_logit = self.nc_logit_head(h_pool)
        chord_313 = torch.cat([chord_312, nc_logit], dim=-1)
        chroma_logits = self.chroma_head(h).squeeze(-1)

        return {
            "dec_h": h,
            "action_logits": action_logits,
            "chord_312_logits": chord_312,
            "chord_313_logits": chord_313,
            "chroma_logits": chroma_logits,
        }

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        prev_chord_corrupt_prob: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        enc_c, key_logits = self.encode_melody(
            batch["mel_pc"], batch["mel_prev_iv"], batch["mel_next_iv"],
            batch["scalar_feats"], batch["meter_ids"], mel_pad_mask=batch["mel_pad_mask"],
        )
        enc_pool = torch.cat([enc_c.mean(dim=2), enc_c.max(dim=2).values], dim=-1)
        enc_onset_logits = self.enc_onset_head(enc_pool).squeeze(-1)

        chord_id = batch["chord_id"]
        chord_bass = batch["chord_bass"]
        B, Tc = chord_id.shape
        device = chord_id.device

        bos_c = torch.full((B, 1), self.BOS_CHORD_ID, dtype=torch.long, device=device)
        bos_b = torch.full((B, 1), NO_BASS_ID, dtype=torch.long, device=device)
        prev_c = torch.cat([bos_c, chord_id[:, :-1]], dim=1)
        prev_b = torch.cat([bos_b, chord_bass[:, :-1]], dim=1)

        if self.training and prev_chord_corrupt_prob > 0.0:
            corrupt = torch.rand((B, Tc), device=device) < prev_chord_corrupt_prob
            corrupt[:, 0] = False
            prev_c = torch.where(corrupt, torch.full_like(prev_c, self.MASK_CHORD_ID), prev_c)
            prev_b = torch.where(corrupt, torch.full_like(prev_b, NO_BASS_ID), prev_b)

        dec_out = self.decode_step_features(
            enc_c, prev_c, prev_b, batch["prev_hold_len"],
            chord_pad_mask=batch["chord_pad_mask"],
            full_enc_mem=enc_c, full_mem_pad_mask=batch["chord_pad_mask"],
        )
        dec_out["key_logits"] = key_logits
        dec_out["enc_onset_logits"] = enc_onset_logits
        dec_out["bass_logits"] = self.bass_head(dec_out["dec_h"], chord_id)
        return dec_out

    def compute_loss(
        self,
        batch: dict[str, torch.Tensor],
        out: dict[str, torch.Tensor],
        *,
        label_smoothing: float = 0.05,
        w_action: float = 1.0,
        w_enc_onset: float = 0.4,
        w_new_chord: float = 1.5,
        w_frame_chord: float = 0.5,
        w_bass: float = 0.4,
        w_chroma: float = 0.6,
        w_key: float = 0.3,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        valid = ~batch["chord_pad_mask"]
        action_tgt = batch["chord_action"]
        chord_id = batch["chord_id"]
        bass_tgt = batch["chord_bass"]

        loss_action = F.cross_entropy(out["action_logits"].reshape(-1, NUM_ACTIONS), action_tgt.reshape(-1), ignore_index=-100)
        loss_enc_onset = F.binary_cross_entropy_with_logits(
            out["enc_onset_logits"][valid], batch["chord_onset"][valid]
        ) if valid.any() else out["enc_onset_logits"].sum() * 0.0

        is_new = valid & (action_tgt == ACTION_NEW_CHORD) & (chord_id < NUM_CHORD_CLASSES)
        loss_new_chord = (
            soft_target_ce(out["chord_312_logits"][is_new], chord_id[is_new], self.soft_312)
            if is_new.any() else out["chord_312_logits"].sum() * 0.0
        )

        loss_frame_chord = (
            soft_target_ce(out["chord_313_logits"][valid], chord_id[valid], self.soft_313)
            if valid.any() else out["chord_313_logits"].sum() * 0.0
        )

        active_bass = valid & (chord_id < NUM_CHORD_CLASSES) & (bass_tgt < 12)
        if active_bass.any():
            bass_ce = F.cross_entropy(out["bass_logits"][active_bass], bass_tgt[active_bass], reduction="none")
            onset_w = torch.where(action_tgt[active_bass] == ACTION_NEW_CHORD, 3.0, 1.0)
            loss_bass = (bass_ce * onset_w).sum() / onset_w.sum()
        else:
            loss_bass = out["bass_logits"].sum() * 0.0

        loss_chroma = (
            F.binary_cross_entropy_with_logits(out["chroma_logits"][valid], batch["chord_chroma"][valid])
            if valid.any() else out["chroma_logits"].sum() * 0.0
        )

        has_mel = batch["scalar_feats"][:, 0, -1] > 0.5
        key_valid = valid & has_mel.unsqueeze(1) & (batch["key_tonic"] >= 0) & (batch["key_mode"] >= 0)
        if key_valid.any():
            key_tgt = batch["key_tonic"][key_valid] * NUM_MODES + batch["key_mode"][key_valid]
            loss_key = F.cross_entropy(out["key_logits"][key_valid], key_tgt)
        else:
            loss_key = out["key_logits"].sum() * 0.0

        total = (
            w_action * loss_action
            + w_enc_onset * loss_enc_onset
            + w_new_chord * loss_new_chord
            + w_frame_chord * loss_frame_chord
            + w_bass * loss_bass
            + w_chroma * loss_chroma
            + w_key * loss_key
        )
        return total, {
            "total": float(total.item()),
            "action": float(loss_action.item()),
            "enc_onset": float(loss_enc_onset.item()),
            "new_chord": float(loss_new_chord.item()),
            "frame_chord": float(loss_frame_chord.item()),
            "bass": float(loss_bass.item()),
            "chroma": float(loss_chroma.item()),
            "key": float(loss_key.item()),
        }
