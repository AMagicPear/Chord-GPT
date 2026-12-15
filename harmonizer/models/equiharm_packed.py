"""Beat-packed and quarter-clock C12-equivariant study variants.

Role: Research / capacity-study ablation variants (see ``experiments/study/``).

Packs ``PACK_FRAMES`` consecutive melody frames per beat into a single encoder
step while preserving exact C12 equivariance across all 12 pitch-class fibers,
then unpacks into distinct within-beat chord slots without a separate decoder
stack (``n_dec_layers=0``).
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .equiharm_structured import EquiHarmStructured
from .layers import RMSNorm


class EquiHarmPacked(EquiHarmStructured):
    """Beat-packed equivariant encoder with distinct within-beat chord decisions."""

    PACK_FRAMES: int = 4

    def __init__(self, cfg) -> None:
        if cfg.chord_stride != 2 or cfg.n_dec_layers != 0:
            raise ValueError("Packed model uses chord_stride=2 and n_dec_layers=0")
        super().__init__(cfg)
        d = cfg.d_fiber
        f = self.PACK_FRAMES
        self.slots = f // cfg.chord_stride
        # Remove unused masked-decoder parameters from the model entirely.
        del self.chord_state_emb, self.dec_fuse, self.dec_blocks, self.dec_norm, self.downsample
        self.pack = nn.Sequential(nn.Linear(f * d, d), nn.SiLU(), RMSNorm(d))
        self.unpack = nn.Sequential(nn.Linear(d, self.slots * d), nn.SiLU())
        self.output_norm = RMSNorm(d)

    def melody_outputs(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        x = self.mel_input(
            batch["mel_pc"],
            batch["mel_prev_iv"],
            batch["mel_next_iv"],
            batch["scalar_feats"],
            batch["meter_ids"],
        )  # [B, T_m, 12, D]
        f = self.PACK_FRAMES
        B, T_m, P, D = x.shape
        extra = (-T_m) % f
        beats = (T_m + extra) // f

        x = x.masked_fill(batch["mel_pad_mask"][..., None, None], 0)
        x = F.pad(x, (0, 0, 0, 0, 0, extra))
        mask = F.pad(batch["mel_pad_mask"], (0, extra), value=True).reshape(B, beats, f).all(dim=-1)

        # Concatenation preserves the order and detail of all native frames in each beat.
        x = x.reshape(B, beats, f, P, D).permute(0, 1, 3, 2, 4).reshape(B, beats, P, f * D)
        x = self.pack(x)  # [B, beats, 12, D]

        cos, sin = self._get_rope(beats, x.device)
        for block in self.enc_blocks:
            x = block(x, cos, sin, pad_mask=mask)
        x = self.enc_norm(x)

        Tc = batch["chord_pad_mask"].shape[1]
        h = (
            self.unpack(x)
            .reshape(B, beats, P, self.slots, D)
            .permute(0, 1, 3, 2, 4)
            .reshape(B, self.slots * beats, P, D)[:, :Tc]
        )  # [B, Tc, 12, D]
        h = self.output_norm(h)

        pool = torch.cat([h.mean(dim=2), h.max(dim=2).values], dim=-1)  # [B, Tc, 2*D]
        logits = torch.cat([self.chord_head(h).flatten(-2), self.nc_logit_head(pool)], dim=-1)  # [B, Tc, 313]
        timing = batch["scalar_feats"][:, : Tc * 2].reshape(B, Tc, -1)

        return {
            "dec_h": h,
            "chord_313_logits": logits,
            "chord_312_logits": logits[..., :312],
            "action_logits": self.action_head(pool),
            "chroma_logits": self.chroma_head(h).squeeze(-1),
            "key_logits": self.key_head(h).flatten(-2),
            "change_logits": self.change_head(torch.cat([pool, timing], dim=-1)).squeeze(-1),
        }


class EquiHarmQuarter(EquiHarmPacked):
    """Eight melody frames and four chord slots per physical quarter note."""

    PACK_FRAMES: int = 8
