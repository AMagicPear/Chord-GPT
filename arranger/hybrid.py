"""Local interval evidence + residual recurrent phrase representation."""

import torch
from torch import nn
from .cyclic import Circular
from .data import PITCH_BLOCKS, Q


class Hybrid(nn.Module):
    def __init__(self, width, layers, dropout):
        super().__init__()
        self.local = nn.Conv1d(width, width, 5, padding=2)
        self.rnns = nn.ModuleList(
            nn.LSTM(width, width // 2, batch_first=True, bidirectional=True) for _ in range(layers)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in range(layers))
        self.drop = nn.Dropout(dropout)
        self.pitch = Circular(PITCH_BLOCKS, 32)
        self.context = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 12 * 32))
        self.joint = nn.Sequential(nn.GELU(), nn.Dropout(dropout / 2), nn.Linear(32, 4 + Q))
        self.changes = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 8))

    def forward(self, h, x):
        mask = x[..., -1:]
        h = h + self.drop(self.local((h * mask).transpose(1, 2)).transpose(1, 2))
        for norm, rnn in zip(self.norms, self.rnns):
            h = (h + self.drop(rnn(norm(h))[0])) * mask
        chroma = x[..., :120].unflatten(-1, (PITCH_BLOCKS, 12)).transpose(2, 3)
        z = self.joint(self.pitch(chroma) + self.context(h).unflatten(-1, (12, 32)))
        nc, changes = self.changes(h).chunk(2, -1)
        root = torch.cat((z[..., :4].transpose(2, 3), nc[..., None]), -1)
        return root, z[..., 4:], changes
