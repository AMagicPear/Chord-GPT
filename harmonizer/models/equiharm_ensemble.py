"""Probability-averaging ensemble wrapper for EquiHarm-Structured models.

Role: Production ensemble wrapper (used by ``checkpoints/equiharm-structured``).

Combines independently trained ``EquiHarmStructured`` seeds via weighted
log-probability mixtures across all heads while preserving exact C12
equivariance and calibrated chord-change odds.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class EquiHarmStructuredEnsemble(nn.Module):
    """Weighted probability mixture of independently trained structured harmonizers."""

    def __init__(self, members: list[nn.Module], weights: list[float] | None = None) -> None:
        super().__init__()
        if not members:
            raise ValueError("An ensemble needs at least one member")

        self.models = nn.ModuleList(members)
        self.cfg = members[0].cfg
        if any(m.cfg.to_dict() != self.cfg.to_dict() for m in members):
            raise ValueError("Ensemble members must share architecture and output clock")

        units = {getattr(m, "data_time_unit", "notated_beat") for m in members}
        if len(units) != 1:
            raise ValueError("Ensemble members have different time units")

        self.data_time_unit = units.pop()
        self.ensemble_members = len(members)

        w = torch.as_tensor(weights if weights is not None else [1.0] * len(members), dtype=torch.float32)
        if w.shape != (len(members),) or not torch.isfinite(w).all() or (w <= 0).any():
            raise ValueError("Ensemble weights must be finite and positive for every member")
        w = w / w.sum()
        self.ensemble_weights = w.tolist()
        self.register_buffer("log_weights", w.log(), persistent=False)

    @property
    def bass_head(self):
        # Shared decoding helpers dispatch to ``predict_bass`` below.
        return self.models[0].bass_head

    def mixture(self, logits: list[torch.Tensor]) -> torch.Tensor:
        """Compute weighted log-probability mixture across ensemble members."""
        stacked = torch.stack([x.float().log_softmax(dim=-1) for x in logits])
        weights = self.log_weights.reshape(-1, *([1] * (stacked.ndim - 1)))
        return torch.logsumexp(stacked + weights, dim=0)

    def melody_outputs(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        outputs = [model.melody_outputs(batch) for model in self.models]
        out: dict[str, object] = {
            key: self.mixture([row[key] for row in outputs])
            for key in ("chord_313_logits", "key_logits", "action_logits")
        }

        # Mix calibrated Bernoulli change probabilities stably, then restore the
        # +log(3) training pos_weight offset expected by ``decode_structured_batch``.
        z = torch.stack([row["change_logits"].float() - math.log(3.0) for row in outputs])
        weights = self.log_weights.reshape(-1, *([1] * (z.ndim - 1)))
        out["change_logits"] = (
            torch.logsumexp(F.logsigmoid(z) + weights, dim=0)
            - torch.logsumexp(F.logsigmoid(-z) + weights, dim=0)
            + math.log(3.0)
        )
        out["dec_h"] = tuple(row["dec_h"] for row in outputs)
        return out

    def predict_bass(
        self,
        states: tuple[torch.Tensor, ...],
        chord_id: torch.Tensor,
    ) -> torch.Tensor:
        return self.mixture([model.bass_head(h, chord_id) for model, h in zip(self.models, states)])

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        return self.melody_outputs(batch)
