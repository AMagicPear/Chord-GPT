"""EquiHarm-Structured: single-pass C12-equivariant harmonizer with explicit change modeling.

Role: Production model achieving the highest aggregate objective metrics
(see ``scripts/harmonize_structured.py``; for best blind-listening quality and
chord-locking reharmonization, see ``EquiHarm Hybrid v2`` in ``equiharm_v2.py``).

At inference time, the neural network sees only the melody: a single fully-masked
decoder pass produces frame-level chord emissions (313 classes = 12 roots x 26
qualities + N.C.) and explicit chord-change logits on 12 pitch-class fibers
``[B, T_c, 12, D]``. A separate global Viterbi decoder (``harmonizer/structured_decode.py``)
then optimizes the full sequence using these emissions plus learned change
probabilities and optional TRAIN-fitted priors.

Unlike annotated chord onsets (which include same-chord re-attacks), the
``change_head`` target supervises only actual chord label transitions
(``chord_id[t] != chord_id[t - 1]``).
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from ..vocab import NO_BASS_ID, NUM_QUALITIES
from .equiharm_masked import EquiHarmMasked


class EquiHarmStructured(EquiHarmMasked):
    """Single-pass C12-equivariant harmonizer with auxiliary root and change heads."""

    def __init__(self, cfg) -> None:
        super().__init__(cfg)
        d = cfg.d_fiber
        # Mean and max pooling over the 12 pitch-class fibers are C12-invariant.
        # Concatenating the raw stride window of 27-dim scalar timing features
        # preserves within-stride rhythmic detail rather than averaging it away.
        self.change_head = nn.Sequential(
            nn.Linear(2 * d + 27 * cfg.chord_stride, d),
            nn.SiLU(),
            nn.Linear(d, 1),
        )

    def melody_outputs(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Run a single fully-masked forward pass conditioned strictly on melody."""
        enc, key_logits = self.encode_melody(
            batch["mel_pc"],
            batch["mel_prev_iv"],
            batch["mel_next_iv"],
            batch["scalar_feats"],
            batch["meter_ids"],
            mel_pad_mask=batch["mel_pad_mask"],
        )
        B, Tc = enc.shape[:2]
        masked_chord = torch.full((B, Tc), self.MASK_CHORD_ID, device=enc.device, dtype=torch.long)
        masked_bass = torch.full_like(masked_chord, NO_BASS_ID)

        out = self.decode_masked(enc, masked_chord, masked_bass, batch["chord_pad_mask"])
        dec_h = out["dec_h"]  # [B, Tc, 12, D]

        timing = batch["scalar_feats"][:, : Tc * self.cfg.chord_stride].reshape(B, Tc, -1)
        pool = torch.cat([dec_h.mean(dim=2), dec_h.max(dim=2).values, timing], dim=-1)
        out["change_logits"] = self.change_head(pool).squeeze(-1)  # [B, Tc]
        out["key_logits"] = key_logits  # [B, Tc, 84]
        return out

    def forward(
        self,
        batch: dict[str, torch.Tensor],
        span_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        out = self.melody_outputs(batch)
        out["span_mask"] = ~batch["chord_pad_mask"]
        out["bass_logits"] = self.bass_head(out["dec_h"], batch["chord_id"])
        return out

    def compute_loss(
        self,
        batch: dict[str, torch.Tensor],
        out: dict[str, torch.Tensor],
        **kwargs,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        base, stats = super().compute_loss(batch, out, **kwargs)

        # Actual chord-change supervision (excludes same-chord re-attacks).
        target = (batch["chord_id"][:, 1:] != batch["chord_id"][:, :-1]).float()
        valid = ~(batch["chord_pad_mask"][:, 1:] | batch["chord_pad_mask"][:, :-1])
        if valid.any():
            change_loss = F.binary_cross_entropy_with_logits(
                out["change_logits"][:, 1:][valid],
                target[valid],
                pos_weight=out["change_logits"].new_tensor(3.0),
            )
        else:
            change_loss = base * 0.0

        # Auxiliary root-marginal loss pools probability mass across qualities for
        # each root pitch class while retaining the full 313-way joint frame head.
        logits = out["chord_313_logits"].float()  # [B, Tc, 313]
        root_logits = torch.cat(
            [
                torch.logsumexp(logits[..., :312].reshape(*logits.shape[:2], 12, NUM_QUALITIES), dim=-1),
                logits[..., 312:],
            ],
            dim=-1,
        )  # [B, Tc, 13]
        root_target = torch.where(batch["chord_id"] < 312, batch["chord_id"] // NUM_QUALITIES, 12)
        root_loss = F.cross_entropy(root_logits[~batch["chord_pad_mask"]], root_target[~batch["chord_pad_mask"]])

        total = base + 1.5 * change_loss + 0.5 * root_loss
        stats.update(
            total=float(total.item()),
            change=float(change_loss.item()),
            root=float(root_loss.item()),
        )
        return total, stats
