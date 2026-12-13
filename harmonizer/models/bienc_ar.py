"""BiEnc-AR: Standard (non-equivariant) modern Bidirectional Melody Encoder + AR Chord Decoder.

Uses identical 16th-note melody features, RoPE, SwiGLU, RMSNorm, explicit harmonic
rhythm, joint 312+NC chord head, conditional bass head, and auxiliary chroma/key
supervision, trained with 12-key random transposition augmentation.

Serves both as a strong modern Transformer baseline for controlled scientific
comparison against exact C12 equivariance (EquiHarm-AR) AND as a diverse model
family for ensembling.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data import IV_NONE_ID, NUM_METERS, NUM_SCALAR_FEATS
from ..vocab import (
    ACTION_NEW_CHORD,
    NO_BASS_ID,
    NUM_ACTIONS,
    NUM_CHORD_CLASSES,
    NUM_MODES,
    TOTAL_CHORD_VOCAB,
)
from .layers import RMSNorm, StandardTransformerBlock, build_rope_cache


@dataclass
class BiEncARConfig:
    d_model: int = 384
    n_heads: int = 6
    n_enc_layers: int = 6
    n_dec_layers: int = 6
    dropout: float = 0.1
    chord_stride: int = 2
    max_seq_len: int = 1024

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class BiEncAR(nn.Module):
    BOS_CHORD_ID = TOTAL_CHORD_VOCAB      # 313
    MASK_CHORD_ID = TOTAL_CHORD_VOCAB + 1  # 314

    def __init__(self, cfg: BiEncARConfig):
        super().__init__()
        self.cfg = cfg
        D = cfg.d_model
        self.head_dim = D // cfg.n_heads

        # Melody input embeddings
        self.mel_pc_emb = nn.Embedding(13, D // 4)
        self.prev_iv_emb = nn.Embedding(IV_NONE_ID + 1, D // 8)
        self.next_iv_emb = nn.Embedding(IV_NONE_ID + 1, D // 8)
        self.meter_emb = nn.Embedding(NUM_METERS, D // 8)
        in_dim = (D // 4) + 3 * (D // 8) + NUM_SCALAR_FEATS
        self.mel_proj = nn.Sequential(
            nn.Linear(in_dim, D),
            nn.SiLU(),
            nn.Linear(D, D),
            RMSNorm(D),
        )

        self.enc_blocks = nn.ModuleList([
            StandardTransformerBlock(D, cfg.n_heads, dropout=cfg.dropout, is_causal=False)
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

        self.key_head = nn.Linear(D, 12 * NUM_MODES)

        # Previous chord embeddings
        self.prev_chord_emb = nn.Embedding(TOTAL_CHORD_VOCAB + 2, D)
        self.prev_bass_emb = nn.Embedding(13, D)
        self.prev_hold_emb = nn.Embedding(32, D)
        self.dec_fuse = nn.Sequential(
            nn.Linear(2 * D, D),
            nn.SiLU(),
            RMSNorm(D),
        )

        self.dec_blocks = nn.ModuleList([
            StandardTransformerBlock(D, cfg.n_heads, dropout=cfg.dropout, is_causal=True)
            for _ in range(cfg.n_dec_layers)
        ])
        self.dec_norm = RMSNorm(D)

        # Output heads
        self.action_head = nn.Sequential(nn.Linear(D, D // 2), nn.SiLU(), nn.Linear(D // 2, NUM_ACTIONS))
        self.chord_head = nn.Linear(D, TOTAL_CHORD_VOCAB)
        self.chroma_head = nn.Linear(D, 12)
        self.bass_cond_emb = nn.Embedding(TOTAL_CHORD_VOCAB + 2, D)
        self.bass_head = nn.Sequential(
            RMSNorm(D),
            nn.Linear(D, D // 2),
            nn.SiLU(),
            nn.Linear(D // 2, 12),
        )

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
        x = torch.cat([
            self.mel_pc_emb(mel_pc),
            self.prev_iv_emb(mel_prev_iv),
            self.next_iv_emb(mel_next_iv),
            self.meter_emb(meter_ids),
            scalar_feats,
        ], dim=-1)
        x = self.mel_proj(x)
        cos, sin = self._get_rope(x.size(1), x.device)
        for blk in self.enc_blocks:
            x = blk(x, cos, sin, pad_mask=mel_pad_mask)
        x = self.enc_norm(x)

        s = self.cfg.chord_stride
        if s > 1:
            B, Tm, D = x.shape
            Tc = Tm // s
            x = x[:, : Tc * s].reshape(B, Tc, s * D)
            enc_c = self.downsample(x)
        else:
            enc_c = x

        key_logits = self.key_head(enc_c)
        return enc_c, key_logits

    def decode_step_features(
        self,
        enc_c: torch.Tensor,
        prev_chord_id: torch.Tensor,
        prev_bass_pc: torch.Tensor,
        prev_hold_len: torch.Tensor,
        chord_pad_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        prev_e = (
            self.prev_chord_emb(prev_chord_id)
            + self.prev_bass_emb(prev_bass_pc.clamp(0, 12))
            + self.prev_hold_emb(prev_hold_len.clamp(0, 31))
        )
        h = self.dec_fuse(torch.cat([enc_c, prev_e], dim=-1))
        cos, sin = self._get_rope(h.size(1), h.device)
        for blk in self.dec_blocks:
            h = blk(h, cos, sin, pad_mask=chord_pad_mask)
        h = self.dec_norm(h)

        action_logits = self.action_head(h)
        chord_313 = self.chord_head(h)
        chord_312 = chord_313[..., :NUM_CHORD_CLASSES]
        chroma_logits = self.chroma_head(h)
        return {
            "dec_h": h,
            "action_logits": action_logits,
            "chord_312_logits": chord_312,
            "chord_313_logits": chord_313,
            "chroma_logits": chroma_logits,
        }

    def predict_bass(self, dec_h: torch.Tensor, target_chord_id: torch.Tensor) -> torch.Tensor:
        return self.bass_head(dec_h + self.bass_cond_emb(target_chord_id.clamp(0, TOTAL_CHORD_VOCAB + 1)))

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        prev_chord_corrupt_prob: float = 0.0,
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
        )
        dec_out["key_logits"] = key_logits
        dec_out["bass_logits"] = self.predict_bass(dec_out["dec_h"], chord_id)
        return dec_out

    def compute_loss(
        self,
        batch: dict[str, torch.Tensor],
        out: dict[str, torch.Tensor],
        *,
        label_smoothing: float = 0.05,
        w_action: float = 1.0,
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

        loss_action = F.cross_entropy(
            out["action_logits"].reshape(-1, NUM_ACTIONS),
            action_tgt.reshape(-1),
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

        has_mel = batch["scalar_feats"][:, 0, -1] > 0.5
        key_valid = valid & has_mel.unsqueeze(1) & (batch["key_tonic"] >= 0) & (batch["key_mode"] >= 0)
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
