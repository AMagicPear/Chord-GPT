"""Melody encoders. The three heads estimate roots, qualities given roots, and changes."""

import torch
from torch import nn
from .data import DIM, Q


class Arranger(nn.Module):
    def __init__(self, kind="lstm", width=192, layers=3, dropout=0.25):
        super().__init__()
        self.kind = kind
        self.project = nn.Sequential(
            nn.Linear(DIM + (16 if kind == "contour" else 0), width), nn.LayerNorm(width), nn.GELU()
        )
        if kind == "cyclic":
            from .cyclic import Cyclic

            del self.project
            self.net = Cyclic(width, layers, dropout)
            return
        if kind == "hybrid":
            from .hybrid import Hybrid

            self.net = Hybrid(width, layers, dropout)
            return
        if kind in ("lstm", "contour"):
            self.net = nn.LSTM(
                width, width // 2, layers, bidirectional=True, dropout=dropout, batch_first=True
            )
        elif kind == "phrase":
            from .attention import PhraseLayer

            self.net = nn.ModuleList(PhraseLayer(width, dropout) for _ in range(layers))
        elif kind == "conv":
            self.net = nn.ModuleList(
                nn.Sequential(
                    nn.GroupNorm(1, width),
                    nn.Conv1d(width, width, 5, padding=2 * d, dilation=d),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Conv1d(width, width, 1),
                )
                for d in [1, 2, 4, 1, 4, 8, 2, 1][:layers]
            )
        else:
            raise ValueError(kind)
        self.head = nn.Sequential(
            nn.LayerNorm(width), nn.Dropout(dropout), nn.Linear(width, 4 * 14 + 12 * Q)
        )

    def forward(self, x):
        if self.kind != "contour" and x.size(-1) != DIM:
            x = torch.cat((x[..., : DIM - 1], x[..., -1:]), -1)
        if self.kind == "cyclic":
            return self.net(x)
        h = self.project(x)
        if self.kind == "hybrid":
            return self.net(h, x)
        if self.kind in ("lstm", "contour"):
            h = self.net(h)[0]
        elif self.kind == "phrase":
            for layer in self.net:
                h = layer(h, x[..., -1:])
        else:
            mask = x[..., -1:]
            h = h.transpose(1, 2)
            for layer in self.net:
                h = (h + layer(h)) * mask.transpose(1, 2)
            h = h.transpose(1, 2)
        z = self.head(h)
        return z[..., :52].unflatten(-1, (4, 13)), z[..., 56:].unflatten(-1, (12, Q)), z[..., 52:56]
