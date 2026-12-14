"""Local melodic patterns and nonlocal phrase repeats in a shared sequence encoder."""

from torch import nn


class PhraseLayer(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.local = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width * 2), nn.GLU())
        self.conv = nn.Conv1d(width, width, 5, padding=2)
        self.norm = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, 4, batch_first=True)
        self.ff = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(width * 2, width),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):
        h = self.local(x) * mask
        x = x + self.drop(self.conv(h.transpose(1, 2)).transpose(1, 2))
        q = self.norm(x)
        x = x + self.drop(self.attn(q, q, q, key_padding_mask=mask[..., 0] == 0, need_weights=False)[0])
        return (x + self.drop(self.ff(x))) * mask
