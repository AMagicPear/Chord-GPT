"""EquiHarm-AR: Exact C12-Equivariant Bidirectional Melody Encoder + Autoregressive Chord Decoder.

Key innovations:
1. Full 16th-note bidirectional melody encoder with exact C12 equivariance:
   every candidate pitch-class fiber p in {0..11} receives relative-interval
   melody features (mel_pc - p) mod 12 + transposition-invariant rhythm,
   contour, register, phrase, and meter features.
2. Multi-task local-key & mode auxiliary supervision on the encoder forces
   neural key/modulation tracking directly from the melody without any
   error-prone external key detector.
3. Aligned autoregressive chord decoder (at 8th-note or 16th-note grid)
   conditions on full bidirectional melody + previous chord (root fiber,
   quality, bass fiber, chroma, hold duration) with causal EquiAxialBlocks.
4. Structured C12-equivariant output heads:
   - Harmonic rhythm action: HOLD / NEW_CHORD / NO_CHORD (C12-invariant)
   - Joint Root x Quality: 12 x 26 = 312 + NO_CHORD (exact C12-equivariant)
   - Conditional Bass / Inversion: 12 bass pitch classes conditioned on the
     chosen chord (exact C12-equivariant)
   - Auxiliary 12-dim Chord Chroma (exact C12-equivariant)
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data import IV_NONE_ID, MEL_REST_PC, NUM_METERS, NUM_SCALAR_FEATS
from ..vocab import (
    ACTION_HOLD,
    ACTION_NEW_CHORD,
    ACTION_NO_CHORD,
    CHORD_CHROMA_MATRIX,
    NO_BASS_ID,
    NO_CHORD_ID,
    NO_QUALITY_ID,
    NO_ROOT_ID,
    NUM_ACTIONS,
    NUM_CHORD_CLASSES,
    NUM_MODES,
    NUM_QUALITIES,
    TOTAL_CHORD_VOCAB,
)
from .layers import EquiAxialBlock, RMSNorm, build_rope_cache


@dataclass
class EquiHarmARConfig:
    d_fiber: int = 48            # per pitch-class fiber dim (12 * 48 = 576 total width!)
    n_enc_layers: int = 6
    n_dec_layers: int = 6
    n_local_heads: int = 2
    n_global_heads: int = 2
    n_pitch_heads: int = 4
    dropout: float = 0.1
    chord_stride: int = 2        # 2 = 8th-note chord grid (16th-note melody), 1 = 16th-note both
    max_seq_len: int = 1024

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EquivariantMelodyInput(nn.Module):
    """Maps 16th-note melody + metric features to [B, T, 12, D] with exact C12 equivariance."""

    def __init__(self, d_fiber: int):
        super().__init__()
        self.d_fiber = d_fiber
        # Relative interval (mel_pc - p) % 12 in 0..11, plus 12 = REST
        self.rel_mel_emb = nn.Embedding(13, d_fiber)
        # Active-fiber melody scalar projection (applied ONLY at fiber p == mel_pc)
        self.active_mel_proj = nn.Linear(6, d_fiber)
        # Global C12-invariant scalar + contour + meter projection (broadcast to all 12 fibers)
        self.prev_iv_emb = nn.Embedding(IV_NONE_ID + 1, d_fiber // 2)
        self.next_iv_emb = nn.Embedding(IV_NONE_ID + 1, d_fiber // 2)
        self.meter_emb = nn.Embedding(NUM_METERS, d_fiber // 2)
        self.global_proj = nn.Sequential(
            nn.Linear(NUM_SCALAR_FEATS + d_fiber + d_fiber // 2, d_fiber),
            nn.SiLU(),
            nn.Linear(d_fiber, d_fiber),
        )
        self.norm = RMSNorm(d_fiber)

        self.register_buffer("pcs", torch.arange(12, dtype=torch.long), persistent=False)

    def forward(
        self,
        mel_pc: torch.Tensor,         # [B, T]
        mel_prev_iv: torch.Tensor,    # [B, T]
        mel_next_iv: torch.Tensor,    # [B, T]
        scalar_feats: torch.Tensor,   # [B, T, 27]
        meter_ids: torch.Tensor,      # [B, T]
    ) -> torch.Tensor:
        B, T = mel_pc.shape
        is_note = mel_pc < 12  # [B, T]

        # Relative interval delta[b, t, p] = (mel_pc[b, t] - p) % 12 if note else 12
        rel = (mel_pc.unsqueeze(-1) - self.pcs.view(1, 1, 12)) % 12  # [B, T, 12]
        rel = torch.where(is_note.unsqueeze(-1), rel, torch.full_like(rel, 12))
        x = self.rel_mel_emb(rel)  # [B, T, 12, D]

        # Active pitch-class fiber gets exact onset/sustain/octave/duration features
        is_exact_pc = is_note.unsqueeze(-1) & (mel_pc.unsqueeze(-1) == self.pcs.view(1, 1, 12))
        act_emb = self.active_mel_proj(scalar_feats[..., :6]).unsqueeze(2)  # [B, T, 1, D]
        x = x + act_emb * is_exact_pc.unsqueeze(-1).to(x.dtype)

        # Global C12-invariant context (contour, rhythm, bar/phrase phase, meter)
        g_in = torch.cat([
            scalar_feats,
            self.prev_iv_emb(mel_prev_iv),
            self.next_iv_emb(mel_next_iv),
            self.meter_emb(meter_ids),
        ], dim=-1)
        g_emb = self.global_proj(g_in).unsqueeze(2)  # [B, T, 1, D]
        return self.norm(x + g_emb)


class EquivariantChordStateEmbedding(nn.Module):
    """Embeds a chord (root, quality, bass, chroma, hold_len) into [B, T, 12, D] equivariantly.

    Special state tokens:
      - chord_id == NO_CHORD_ID (312): N.C.
      - chord_id == BOS_ID (313): start-of-sequence
      - chord_id == MASK_ID (314): masked chord (used by EquiHarm-Masked)
    """

    BOS_CHORD_ID = TOTAL_CHORD_VOCAB      # 313
    MASK_CHORD_ID = TOTAL_CHORD_VOCAB + 1  # 314

    def __init__(self, d_fiber: int):
        super().__init__()
        self.d_fiber = d_fiber
        # Relative root interval (root - p) % 12 in 0..11
        self.rel_root_emb = nn.Embedding(12, d_fiber)
        # Quality embedding (added at root fiber p == root AND broadcast via gated global)
        self.qual_root_emb = nn.Embedding(NUM_QUALITIES, d_fiber)
        self.qual_global_emb = nn.Embedding(NUM_QUALITIES, d_fiber)
        # Relative bass interval (bass - p) % 12 in 0..11
        self.rel_bass_emb = nn.Embedding(12, d_fiber)
        # Binary chord-tone membership at fiber p (0 or 1)
        self.in_chroma_emb = nn.Embedding(2, d_fiber)
        # Special invariant states: 0=NC, 1=BOS, 2=MASK
        self.special_emb = nn.Embedding(3, d_fiber)
        # Hold duration embedding (0..31)
        self.hold_emb = nn.Embedding(32, d_fiber)

        self.register_buffer("pcs", torch.arange(12, dtype=torch.long), persistent=False)
        chroma_tbl = torch.tensor(CHORD_CHROMA_MATRIX, dtype=torch.long)  # [313, 12]
        self.register_buffer("chroma_tbl", chroma_tbl, persistent=False)

    def forward(
        self,
        chord_id: torch.Tensor,          # [B, T]
        bass_pc: torch.Tensor,           # [B, T]
        hold_len: torch.Tensor | None = None,  # [B, T]
    ) -> torch.Tensor:
        B, T = chord_id.shape
        device = chord_id.device
        pcs = self.pcs.view(1, 1, 12)

        is_chord = (chord_id >= 0) & (chord_id < NUM_CHORD_CLASSES)
        safe_cid = torch.where(is_chord, chord_id, torch.zeros_like(chord_id))
        root = safe_cid // NUM_QUALITIES  # [B, T]
        qual = safe_cid % NUM_QUALITIES   # [B, T]

        rel_r = (root.unsqueeze(-1) - pcs) % 12  # [B, T, 12]
        is_root_fiber = (root.unsqueeze(-1) == pcs).unsqueeze(-1)  # [B, T, 12, 1]

        chroma_bits = self.chroma_tbl[safe_cid]  # [B, T, 12] in {0, 1}

        h_chord = (
            self.rel_root_emb(rel_r)
            + self.qual_root_emb(qual).unsqueeze(2) * is_root_fiber.to(self.rel_root_emb.weight.dtype)
            + self.qual_global_emb(qual).unsqueeze(2)
            + self.in_chroma_emb(chroma_bits)
        )

        # Bass embedding (when bass_pc in 0..11)
        has_bass = is_chord & (bass_pc >= 0) & (bass_pc < 12)
        safe_bass = torch.where(has_bass, bass_pc, torch.zeros_like(bass_pc))
        rel_b = (safe_bass.unsqueeze(-1) - pcs) % 12
        h_chord = h_chord + self.rel_bass_emb(rel_b) * has_bass.unsqueeze(-1).unsqueeze(-1).to(h_chord.dtype)

        # Special states: NC=0, BOS=1, MASK=2
        spec_idx = torch.zeros_like(chord_id)
        spec_idx = torch.where(chord_id == self.BOS_CHORD_ID, torch.ones_like(spec_idx), spec_idx)
        spec_idx = torch.where(chord_id == self.MASK_CHORD_ID, torch.full_like(spec_idx, 2), spec_idx)
        h_spec = self.special_emb(spec_idx).unsqueeze(2).expand(B, T, 12, self.d_fiber)

        out = torch.where(is_chord.unsqueeze(-1).unsqueeze(-1), h_chord, h_spec)

        if hold_len is not None:
            out = out + self.hold_emb(hold_len.clamp(0, 31)).unsqueeze(2)
        return out


class ConditionalBassHead(nn.Module):
    """Predicts 12 bass pitch-class logits conditioned on the chosen chord (r, q),
    strictly C12-equivariant!"""

    def __init__(self, d_fiber: int):
        super().__init__()
        self.chord_cond = EquivariantChordStateEmbedding(d_fiber)
        self.mlp = nn.Sequential(
            RMSNorm(d_fiber),
            nn.Linear(d_fiber, d_fiber),
            nn.SiLU(),
            nn.Linear(d_fiber, 1),
        )

    def forward(self, dec_h: torch.Tensor, target_chord_id: torch.Tensor) -> torch.Tensor:
        # dec_h: [B, T, 12, D], target_chord_id: [B, T]
        no_bass = torch.full_like(target_chord_id, NO_BASS_ID)
        cond = self.chord_cond(target_chord_id, no_bass, hold_len=None)
        logits = self.mlp(dec_h + cond).squeeze(-1)  # [B, T, 12]
        return logits


class EquiHarmAR(nn.Module):
    """Exact C12-Equivariant Bidirectional Melody Encoder + Autoregressive Chord Decoder."""

    def __init__(self, cfg: EquiHarmARConfig):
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

        # Optional 16th -> 8th-note equivariant downsampling (shared across all 12 fibers)
        if cfg.chord_stride > 1:
            self.downsample = nn.Sequential(
                nn.Linear(D * cfg.chord_stride, D),
                nn.SiLU(),
                RMSNorm(D),
            )
        else:
            self.downsample = None

        # Auxiliary local key & mode head from encoder: [B, T_c, 12, D] -> [B, T_c, 12*7]
        self.key_head = nn.Linear(D, NUM_MODES)

        # Autoregressive chord decoder
        self.prev_chord_emb = EquivariantChordStateEmbedding(D)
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
                is_causal=True,
            )
            for _ in range(cfg.n_dec_layers)
        ])
        self.dec_norm = RMSNorm(D)

        # Structured C12-equivariant output heads
        # 1. Action head (C12-invariant via mean+max pool over 12 fibers)
        self.action_head = nn.Sequential(
            nn.Linear(2 * D, D),
            nn.SiLU(),
            nn.Linear(D, NUM_ACTIONS),
        )
        # 2. Root x Quality chord head: [B, T_c, 12, D] -> [B, T_c, 12, 26] -> [B, T_c, 312]
        self.chord_head = nn.Linear(D, NUM_QUALITIES)
        self.nc_logit_head = nn.Linear(2 * D, 1)  # invariant N.C. logit
        # 3. Conditional bass head (conditioned on chosen chord)
        self.bass_head = ConditionalBassHead(D)
        # 4. Auxiliary 12-dim chord chroma head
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
        """Encode full 16th-note melody -> (enc_c [B, T_c, 12, D], key_logits [B, T_c, 84])."""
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

        key_logits = self.key_head(enc_c).flatten(-2)  # [B, T_c, 12 * 7 = 84]
        return enc_c, key_logits

    def decode_step_features(
        self,
        enc_c: torch.Tensor,
        prev_chord_id: torch.Tensor,
        prev_bass_pc: torch.Tensor,
        prev_hold_len: torch.Tensor,
        chord_pad_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Run causal decoder over aligned sequence and return all head logits."""
        prev_emb = self.prev_chord_emb(prev_chord_id, prev_bass_pc, prev_hold_len)
        h = self.dec_fuse(torch.cat([enc_c, prev_emb], dim=-1))
        cos, sin = self._get_rope(h.size(1), h.device)
        for blk in self.dec_blocks:
            h = blk(h, cos, sin, pad_mask=chord_pad_mask)
        h = self.dec_norm(h)

        # C12-invariant pooled summary for action & N.C.
        h_mean = h.mean(dim=2)
        h_max = h.max(dim=2).values
        h_pool = torch.cat([h_mean, h_max], dim=-1)  # [B, T_c, 2*D]

        action_logits = self.action_head(h_pool)                # [B, T_c, 3]
        chord_312 = self.chord_head(h).flatten(-2)              # [B, T_c, 312]
        nc_logit = self.nc_logit_head(h_pool)                   # [B, T_c, 1]
        chord_313 = torch.cat([chord_312, nc_logit], dim=-1)    # [B, T_c, 313]
        chroma_logits = self.chroma_head(h).squeeze(-1)         # [B, T_c, 12]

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

        # Teacher-forced right-shifted previous chord inputs
        bos_c = torch.full((B, 1), EquivariantChordStateEmbedding.BOS_CHORD_ID, dtype=torch.long, device=device)
        bos_b = torch.full((B, 1), NO_BASS_ID, dtype=torch.long, device=device)
        prev_c = torch.cat([bos_c, chord_id[:, :-1]], dim=1)
        prev_b = torch.cat([bos_b, chord_bass[:, :-1]], dim=1)

        # Optional scheduled exposure noise: randomly mask some previous chords to reduce exposure bias
        if self.training and prev_chord_corrupt_prob > 0.0:
            corrupt = (torch.rand((B, Tc), device=device) < prev_chord_corrupt_prob)
            corrupt[:, 0] = False
            prev_c = torch.where(corrupt, torch.full_like(prev_c, EquivariantChordStateEmbedding.MASK_CHORD_ID), prev_c)
            prev_b = torch.where(corrupt, torch.full_like(prev_b, NO_BASS_ID), prev_b)

        dec_out = self.decode_step_features(
            enc_c, prev_c, prev_b, batch["prev_hold_len"],
            chord_pad_mask=batch["chord_pad_mask"],
        )
        bass_logits = self.bass_head(dec_out["dec_h"], chord_id)

        dec_out["key_logits"] = key_logits
        dec_out["bass_logits"] = bass_logits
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
        valid = ~batch["chord_pad_mask"]  # [B, Tc]
        action_tgt = batch["chord_action"]
        chord_id = batch["chord_id"]
        bass_tgt = batch["chord_bass"]

        # 1. Harmonic rhythm action loss
        loss_action = F.cross_entropy(
            out["action_logits"].reshape(-1, NUM_ACTIONS),
            action_tgt.reshape(-1),
            ignore_index=-100,
        )

        # 2. Chord loss specifically on NEW_CHORD onset frames (312 active chord classes)
        is_new = valid & (action_tgt == ACTION_NEW_CHORD) & (chord_id < NUM_CHORD_CLASSES)
        if is_new.any():
            loss_new_chord = F.cross_entropy(
                out["chord_312_logits"][is_new],
                chord_id[is_new],
                label_smoothing=label_smoothing,
            )
        else:
            loss_new_chord = out["chord_312_logits"].sum() * 0.0

        # 3. Frame-level 313-way chord loss (all valid frames)
        frame_tgt = torch.where(valid, chord_id, torch.full_like(chord_id, -100))
        loss_frame_chord = F.cross_entropy(
            out["chord_313_logits"].reshape(-1, TOTAL_CHORD_VOCAB),
            frame_tgt.reshape(-1),
            ignore_index=-100,
            label_smoothing=label_smoothing,
        )

        # 4. Conditional bass loss on active chord onset frames (weighted 3x on onset, 1x all active)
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

        # 5. Auxiliary 12-dim chord chroma BCE
        if valid.any():
            loss_chroma = F.binary_cross_entropy_with_logits(
                out["chroma_logits"][valid],
                batch["chord_chroma"][valid],
            )
        else:
            loss_chroma = out["chroma_logits"].sum() * 0.0

        # 6. Auxiliary local key & mode loss (only when melody is present!)
        # Check whether each sequence has melody via scalar_feats[..., -1]
        has_mel = batch["scalar_feats"][:, 0, -1] > 0.5  # [B]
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
        stats = {
            "total": float(total.item()),
            "action": float(loss_action.item()),
            "new_chord": float(loss_new_chord.item()),
            "frame_chord": float(loss_frame_chord.item()),
            "bass": float(loss_bass.item()),
            "chroma": float(loss_chroma.item()),
            "key": float(loss_key.item()),
        }
        return total, stats
