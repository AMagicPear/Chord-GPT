"""Share interval detectors and temporal filters across all candidate roots."""

import torch
from torch import nn
from torch.nn import functional as F
from .data import Q, DIM, PITCH_BLOCKS


class Circular(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(outputs, 12, inputs))
        nn.init.xavier_uniform_(self.weight.flatten(1))
        self.register_buffer("index", (torch.arange(12) - torch.arange(12)[:, None]) % 12)

    def forward(self, x):
        # W[out_root, out_channel, in_root, in_channel] depends only on root interval.
        w = self.weight[:, self.index].transpose(0, 1).reshape(12 * self.weight.size(0), -1)
        return F.linear(x.flatten(-2), w).unflatten(-1, (12, -1))


class CycleLayer(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.pre = nn.LayerNorm(width)
        self.rnn = nn.LSTM(width, width // 2, batch_first=True, bidirectional=True)
        self.mix = nn.Sequential(nn.LayerNorm(width), Circular(width, width), nn.GELU())
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        b, t, r, w = x.shape
        h = self.pre(x).transpose(1, 2).reshape(b * r, t, w)
        h = self.rnn(h)[0].view(b, r, t, w).transpose(1, 2)
        x = (x + self.drop(h)) * mask
        return (x + self.drop(self.mix(x))) * mask


class Cyclic(nn.Module):
    def __init__(self, width, layers, dropout):
        super().__init__()
        self.pitch = Circular(PITCH_BLOCKS, width)
        self.meter = nn.Linear(DIM - 12 * PITCH_BLOCKS, width)
        self.layers = nn.ModuleList(CycleLayer(width, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, Q + 4)
        self.beat = nn.Linear(width, 8)

    def forward(self, x):
        p = x[..., :120].unflatten(-1, (PITCH_BLOCKS, 12)).transpose(2, 3)
        h = self.pitch(p) + self.meter(x[..., 120:]).unsqueeze(2)
        mask = x[..., -1:, None]
        for layer in self.layers:
            h = layer(h, mask)
        h = self.norm(h)
        z = self.head(h)
        nc, boundary = self.beat(h.mean(2)).chunk(2, dim=-1)
        root = torch.cat((z[..., :4].transpose(2, 3), nc.unsqueeze(-1)), -1)
        return root, z[..., 4:], boundary
