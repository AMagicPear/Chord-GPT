"""EquiHarm-Masked: Exact C12-Equivariant Full-Context Bidirectional Masked Harmonizer.

Unlike left-to-right AR models, EquiHarm-Masked sees BOTH past AND future
unmasked chords alongside the full 16th-note melody.

Key design innovation — Chord-Event Span Masking:
  During training, ground-truth chords are grouped into contiguous chord-event
  spans. Random subsets of entire spans (including 100% masked with prob 0.25)
  are replaced by [MASK], preventing trivial frame-copying leakage from
  adjacent frames of the same held chord.

Capabilities:
  1. Standalone iterative confidence-based unmasking (MaskGIT style) —
     anchors cadences and clearest melody bars first, then fills transitions!
  2. Native support for user-locked chords & partial reharmonization!
  3. Bidirectional pseudo-log-likelihood reranking & Gibbs polishing of
     AR-generated beam candidates!
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from ..vocab import (
    ACTION_NEW_CHORD,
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
from .layers import EquiAxialBlock, RMSNorm, build_rope_cache


@dataclass
class EquiHarmMaskedConfig:
    d_fiber: int = 48
    n_enc_layers: int = 6
    n_dec_layers: int = 6
    n_local_heads: int = 2
    n_global_heads: int = 2
    n_pitch_heads: int = 4
    dropout: float = 0.1
    chord_stride: int = 2
    max_seq_len: int = 1024
    full_mask_prob: float = 0.25  # prob of masking 100% of chord spans

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def sample_chord_span_mask(
    chord_onset: torch.Tensor,     # [B, Tc] float/int (1 at chord event start)
    chord_pad_mask: torch.Tensor,  # [B, Tc] bool (True = padded)
    full_mask_prob: float = 0.25,
) -> torch.Tensor:
    """Return boolean mask [B, Tc] where True = masked chord position.

    Masks entire contiguous chord-event spans so held-frame leakage cannot occur.
    """
    B, Tc = chord_onset.shape
    device = chord_onset.device
    mask = torch.zeros((B, Tc), dtype=torch.bool, device=device)

    for b in range(B):
        valid_len = int((~chord_pad_mask[b]).sum().item())
        if valid_len <= 0:
            continue

        # 25% of the time, mask 100% of the song (pure melody -> harmony)
        if torch.rand(1).item() < full_mask_prob:
            mask[b, :valid_len] = True
            continue

        # Identify contiguous chord-event spans using onset markers
        onsets = (chord_onset[b, :valid_len] > 0.5).nonzero(as_tuple=False).squeeze(-1).tolist()
        if not onsets or onsets[0] != 0:
            onsets = [0] + onsets
        spans: list[tuple[int, int]] = []
        for idx, s in enumerate(onsets):
            e = onsets[idx + 1] if idx + 1 < len(onsets) else valid_len
            if e > s:
                spans.append((s, e))

        n_spans = len(spans)
        if n_spans <= 1:
            mask[b, :valid_len] = True
            continue

        # MaskGIT cosine schedule: biased toward higher mask ratios for strong generation
        u = torch.rand(1).item()
        ratio = math.sin(0.5 * math.pi * u)  # in (0, 1], denser near 1
        n_mask = max(1, min(n_spans, int(math.ceil(ratio * n_spans))))
        perm = torch.randperm(n_spans)[:n_mask].tolist()
        for sp_idx in perm:
            s, e = spans[sp_idx]
            mask[b, s:e] = True

    return mask


class EquiHarmMasked(nn.Module):
    """Exact C12-Equivariant Full-Context Bidirectional Masked Harmonizer."""

    MASK_CHORD_ID = EquivariantChordStateEmbedding.MASK_CHORD_ID

    def __init__(self, cfg: EquiHarmMaskedConfig):
        super().__init__()
        self.cfg = cfg
        D = cfg.d_fiber
        self.head_dim = D // (cfg.n_local_heads + cfg.n_global_heads)

        self.mel_input = EquivariantMelodyInput(D)
        self.enc_blocks = nn.ModuleList([
            EquiAxialBlock(
                D,
                n_local_heads=cfg.n_local_heads,
                n_global_heads=cfg.n_global_heads,
                n_pitch_heads=cfg.n_pitch_heads,
                dropout=cfg.dropout,
                is_causal=False,
            )
            for _ in range(cfg.n_enc_layers)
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

        # Bidirectional chord decoder conditioned on melody + partially unmasked chords
        self.chord_state_emb = EquivariantChordStateEmbedding(D)
        self.dec_fuse = nn.Sequential(
            nn.Linear(2 * D, D),
            nn.SiLU(),
            RMSNorm(D),
        )
        self.dec_blocks = nn.ModuleList([
            EquiAxialBlock(
                D,
                n_local_heads=cfg.n_local_heads,
                n_global_heads=cfg.n_global_heads,
                n_pitch_heads=cfg.n_pitch_heads,
                dropout=cfg.dropout,
                is_causal=False,  # FULL BIDIRECTIONAL!
            )
            for _ in range(cfg.n_dec_layers)
        ])
        self.dec_norm = RMSNorm(D)

        self.action_head = nn.Sequential(
            nn.Linear(2 * D, D),
            nn.SiLU(),
            nn.Linear(D, NUM_ACTIONS),
        )
        self.chord_head = nn.Linear(D, NUM_QUALITIES)
        self.nc_logit_head = nn.Linear(2 * D, 1)
        self.bass_head = ConditionalBassHead(D)
        self.chroma_head = nn.Linear(D, 1)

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
            if self.training and getattr(self, 'gradient_checkpointing', False):
                x = checkpoint(blk, x, cos, sin, pad_mask=mel_pad_mask, use_reentrant=False)
            else:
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
            if self.training and getattr(self, 'gradient_checkpointing', False):
                h = checkpoint(blk, h, cos, sin, pad_mask=chord_pad_mask, use_reentrant=False)
            else:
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
            batch["mel_pc"],
            batch["mel_prev_iv"],
            batch["mel_next_iv"],
            batch["scalar_feats"],
            batch["meter_ids"],
            mel_pad_mask=batch["mel_pad_mask"],
        )

        chord_id = batch["chord_id"]
        chord_bass = batch["chord_bass"]
        if span_mask is None:
            span_mask = sample_chord_span_mask(
                batch["chord_onset"],
                batch["chord_pad_mask"],
                full_mask_prob=self.cfg.full_mask_prob if self.training else 1.0,
            )

        masked_c = torch.where(span_mask, torch.full_like(chord_id, self.MASK_CHORD_ID), chord_id)
        masked_b = torch.where(span_mask, torch.full_like(chord_bass, NO_BASS_ID), chord_bass)

        dec_out = self.decode_masked(
            enc_c, masked_c, masked_b, chord_pad_mask=batch["chord_pad_mask"]
        )
        dec_out["key_logits"] = key_logits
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
        w_new_chord: float = 1.5,
        w_frame_chord: float = 1.0,
        w_bass: float = 0.5,
        w_chroma: float = 0.6,
        w_key: float = 0.3,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        valid = (~batch["chord_pad_mask"]) & out["span_mask"]
        action_tgt = batch["chord_action"]
        chord_id = batch["chord_id"]
        bass_tgt = batch["chord_bass"]

        act_m = torch.where(valid, action_tgt, torch.full_like(action_tgt, -100))
        loss_action = F.cross_entropy(
            out["action_logits"].reshape(-1, NUM_ACTIONS),
            act_m.reshape(-1),
            ignore_index=-100,
        )

        is_new = valid & (action_tgt == ACTION_NEW_CHORD) & (chord_id < NUM_CHORD_CLASSES)
        if is_new.any():
            loss_new_chord = F.cross_entropy(
                out["chord_312_logits"][is_new],
                chord_id[is_new],
                label_smoothing=label_smoothing,
            )
        else:
            loss_new_chord = out["chord_312_logits"].sum() * 0.0

        frame_tgt = torch.where(valid, chord_id, torch.full_like(chord_id, -100))
        loss_frame_chord = F.cross_entropy(
            out["chord_313_logits"].reshape(-1, TOTAL_CHORD_VOCAB),
            frame_tgt.reshape(-1),
            ignore_index=-100,
            label_smoothing=label_smoothing,
        )

        active_bass = valid & (chord_id < NUM_CHORD_CLASSES) & (bass_tgt < 12)
        if active_bass.any():
            bass_ce = F.cross_entropy(
                out["bass_logits"][active_bass],
                bass_tgt[active_bass],
                reduction="none",
            )
            onset_w = torch.where(action_tgt[active_bass] == ACTION_NEW_CHORD, 3.0, 1.0)
            loss_bass = (bass_ce * onset_w).sum() / onset_w.sum()
        else:
            loss_bass = out["bass_logits"].sum() * 0.0

        loss_chroma = F.binary_cross_entropy_with_logits(
            out["chroma_logits"][valid], batch["chord_chroma"][valid]
        ) if valid.any() else out["chroma_logits"].sum() * 0.0

        all_valid = ~batch["chord_pad_mask"]
        has_mel = batch["scalar_feats"][:, 0, -1] > 0.5
        key_valid = all_valid & has_mel.unsqueeze(1) & (batch["key_tonic"] >= 0) & (batch["key_mode"] >= 0)
        if key_valid.any():
            key_tgt = batch["key_tonic"][key_valid] * NUM_MODES + batch["key_mode"][key_valid]
            loss_key = F.cross_entropy(out["key_logits"][key_valid], key_tgt)
        else:
            loss_key = out["key_logits"].sum() * 0.0

        total = (
            w_action * loss_action
            + w_new_chord * loss_new_chord
            + w_frame_chord * loss_frame_chord
            + w_bass * loss_bass
            + w_chroma * loss_chroma
            + w_key * loss_key
        )
        return total, {
            "total": float(total.item()),
            "action": float(loss_action.item()),
            "new_chord": float(loss_new_chord.item()),
            "frame_chord": float(loss_frame_chord.item()),
            "bass": float(loss_bass.item()),
            "chroma": float(loss_chroma.item()),
            "key": float(loss_key.item()),
        }
