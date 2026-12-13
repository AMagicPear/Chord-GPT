"""Shared modern Transformer & exact C12-equivariant building blocks.

Every C12-equivariant layer acts on tensors of shape [B, T, 12, D] and commutes
strictly with cyclic shift along the pitch-class dimension (dim=2):
    layer(roll(x, k, dim=2)) == roll(layer(x), k, dim=2)
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return (x.float() * norm).to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int | None = None, dropout: float = 0.1):
        super().__init__()
        if hidden_dim is None:
            hidden_dim = int(dim * 8 / 3)
            hidden_dim = ((hidden_dim + 7) // 8) * 8
        self.w12 = nn.Linear(dim, 2 * hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.drop(self.w3(F.silu(a) * b))


def build_rope_cache(
    seq_len: int,
    head_dim: int,
    device: torch.device,
    base: float = 10000.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (cos, sin) tensors of shape [seq_len, head_dim // 2]."""
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary position embedding to x of shape [..., T, head_dim]."""
    T = x.size(-2)
    c = cos[:T].to(x.dtype)
    s = sin[:T].to(x.dtype)
    # Broadcast leading dims
    while c.ndim < x.ndim:
        c = c.unsqueeze(0)
        s = s.unsqueeze(0)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    y1 = x1 * c - x2 * s
    y2 = x1 * s + x2 * c
    return torch.stack((y1, y2), dim=-1).flatten(-2)


# ---------------------------------------------------------------------------
# Standard (non-equivariant) Transformer Block (for BiEnc-AR baseline)
# ---------------------------------------------------------------------------
class StandardTransformerBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, dropout: float = 0.1, is_causal: bool = False):
        super().__init__()
        assert dim % n_heads == 0
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.is_causal = is_causal
        self.dropout = dropout

        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.resid_drop = nn.Dropout(dropout)

        self.norm2 = RMSNorm(dim)
        self.ffn = SwiGLU(dim, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # x: [B, T, D], pad_mask: [B, T] (True = padded)
        B, T, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = apply_rope(q.transpose(1, 2), cos, sin)  # [B, H, T, dh]
        k = apply_rope(k.transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)

        attn_mask = None
        use_causal = self.is_causal
        if pad_mask is not None and pad_mask.any():
            # Build float/bool mask: True = allowed to attend
            valid_k = (~pad_mask)[:, None, None, :]  # [B, 1, 1, T]
            if self.is_causal:
                tril = torch.tril(torch.ones((T, T), dtype=torch.bool, device=x.device))
                attn_mask = tril[None, None, :, :] & valid_k
                use_causal = False
            else:
                attn_mask = valid_k

        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=use_causal,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.resid_drop(self.proj(y))
        x = x + self.ffn(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# Exact C12-Equivariant Layers operating on [B, T, 12, D]
# ---------------------------------------------------------------------------
class CircularPitchConv(nn.Module):
    """Exact C12-equivariant full-circle 1D convolution over the 12 pitch classes.

    Computes y[p] = sum_{delta=0}^{11} W[delta] @ x[(p - delta) % 12] + b,
    which is the most general C12-equivariant linear map on R^{12 x D}.
    """

    def __init__(self, dim: int, dropout: float = 0.1):
        super().__init__()
        self.dim = dim
        # [12, D, D] stored as Conv1d weight [D, D, 12]
        self.conv = nn.Conv1d(dim, dim, kernel_size=12, bias=True)
        # Initialize near-identity with small off-diagonal weights for stability
        nn.init.normal_(self.conv.weight, std=0.02 / math.sqrt(12))
        nn.init.zeros_(self.conv.bias)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, 12, D]
        B, T, P, D = x.shape
        assert P == 12
        # Reshape to [B*T, D, 12]
        h = x.reshape(B * T, 12, D).transpose(1, 2)
        # Circularly pad on the left by 11 so kernel of size 12 covers all 12 circular shifts
        h_pad = torch.cat([h[..., -11:], h], dim=-1)  # [B*T, D, 23]
        y = self.conv(h_pad)                          # [B*T, D, 12]
        y = y.transpose(1, 2).reshape(B, T, 12, D)
        return self.drop(y)


class EquivariantPitchAttention(nn.Module):
    """Exact C12-equivariant self-attention across the 12 pitch classes at each step t.

    Uses shared Q/K/V projections across all 12 fibers + learned relative-interval
    attention bias B[h, (p_i - p_j) % 12], plus a parallel circular-conv skip.
    """

    def __init__(self, dim: int, n_heads: int = 4, dropout: float = 0.1):
        super().__init__()
        assert dim % n_heads == 0
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.dropout = dropout

        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.rel_bias = nn.Parameter(torch.zeros(n_heads, 12))
        self.circ_conv = CircularPitchConv(dim, dropout=dropout)
        self.drop = nn.Dropout(dropout)

        # Precompute [12, 12] relative interval index matrix: rel_idx[i, j] = (i - j) % 12
        idx = torch.arange(12)
        rel_idx = (idx[:, None] - idx[None, :]) % 12
        self.register_buffer("rel_idx", rel_idx, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, T, 12, D]
        B, T, P, D = x.shape
        h = x.reshape(B * T, 12, D)
        qkv = self.qkv(h).view(B * T, 12, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)  # [B*T, H, 12, dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # Relative pitch-class bias: [1, H, 12, 12]
        bias = self.rel_bias[:, self.rel_idx].unsqueeze(0).to(q.dtype)
        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=bias,
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, 12, D)
        return self.drop(self.proj(y)) + self.circ_conv(x)


class EquivariantTemporalAttention(nn.Module):
    """Exact C12-equivariant temporal self-attention with RoPE.

    Splits capacity equally between:
      1. Per-pitch-class temporal heads (each fiber p attends across time t with shared weights)
      2. Global C12-invariant temporal heads (attention scores summed over all 12 fibers,
         strictly invariant under cyclic pitch shift, routing values equivariantly)
    """

    def __init__(
        self,
        dim: int,
        n_local_heads: int = 2,
        n_global_heads: int = 2,
        dropout: float = 0.1,
        is_causal: bool = False,
    ):
        super().__init__()
        total_heads = n_local_heads + n_global_heads
        assert dim % total_heads == 0, f"dim={dim} must be divisible by {total_heads}"
        self.dim = dim
        self.n_local = n_local_heads
        self.n_global = n_global_heads
        self.head_dim = dim // total_heads
        self.local_dim = n_local_heads * self.head_dim
        self.global_dim = n_global_heads * self.head_dim
        self.is_causal = is_causal
        self.dropout = dropout

        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # x: [B, T, 12, D], pad_mask: [B, T] (True = padded)
        B, T, P, D = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)  # each [B, T, 12, D]

        q_loc, q_glob = q.split([self.local_dim, self.global_dim], dim=-1)
        k_loc, k_glob = k.split([self.local_dim, self.global_dim], dim=-1)
        v_loc, v_glob = v.split([self.local_dim, self.global_dim], dim=-1)

        has_pad = pad_mask is not None and pad_mask.any()
        if has_pad:
            valid_k = (~pad_mask)[:, None, None, :]  # [B, 1, 1, T]
            if self.is_causal:
                tril = torch.tril(torch.ones((T, T), dtype=torch.bool, device=x.device))
                glob_mask = tril[None, None, :, :] & valid_k
                use_causal = False
            else:
                glob_mask = valid_k
                use_causal = False
            # Repeat mask 12x for per-pitch-class batch dim [B*12, 1, *, T]
            loc_mask = glob_mask.repeat_interleave(12, dim=0)
        else:
            glob_mask = None
            loc_mask = None
            use_causal = self.is_causal

        outs = []

        # 1. Per-pitch-class temporal attention
        if self.n_local > 0:
            # [B, T, 12, n_loc, dh] -> [B*12, n_loc, T, dh]
            ql = q_loc.view(B, T, 12, self.n_local, self.head_dim).permute(0, 2, 3, 1, 4).reshape(B * 12, self.n_local, T, self.head_dim)
            kl = k_loc.view(B, T, 12, self.n_local, self.head_dim).permute(0, 2, 3, 1, 4).reshape(B * 12, self.n_local, T, self.head_dim)
            vl = v_loc.view(B, T, 12, self.n_local, self.head_dim).permute(0, 2, 3, 1, 4).reshape(B * 12, self.n_local, T, self.head_dim)

            ql = apply_rope(ql, cos, sin)
            kl = apply_rope(kl, cos, sin)
            yl = F.scaled_dot_product_attention(
                ql, kl, vl,
                attn_mask=loc_mask,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=use_causal,
            )
            yl = yl.view(B, 12, self.n_local, T, self.head_dim).permute(0, 3, 1, 2, 4).reshape(B, T, 12, self.local_dim)
            outs.append(yl)

        # 2. Global C12-invariant temporal attention
        if self.n_global > 0:
            # Apply RoPE identically on each fiber's head_dim, then flatten (12, head_dim) -> 12*head_dim!
            # Dot product across 12*head_dim equals sum_{p=0}^{11} <RoPE(q_p), RoPE(k_p)> -> strictly C12-invariant!
            qg = q_glob.view(B, T, 12, self.n_global, self.head_dim).permute(0, 3, 2, 1, 4)  # [B, ng, 12, T, dh]
            kg = k_glob.view(B, T, 12, self.n_global, self.head_dim).permute(0, 3, 2, 1, 4)
            vg = v_glob.view(B, T, 12, self.n_global, self.head_dim).permute(0, 3, 2, 1, 4)

            qg = apply_rope(qg, cos, sin).permute(0, 1, 3, 2, 4).reshape(B, self.n_global, T, 12 * self.head_dim)
            kg = apply_rope(kg, cos, sin).permute(0, 1, 3, 2, 4).reshape(B, self.n_global, T, 12 * self.head_dim)
            vg = vg.permute(0, 1, 3, 2, 4).reshape(B, self.n_global, T, 12 * self.head_dim)

            yg = F.scaled_dot_product_attention(
                qg, kg, vg,
                attn_mask=glob_mask,
                dropout_p=self.dropout if self.training else 0.0,
                is_causal=use_causal,
            )
            yg = yg.view(B, self.n_global, T, 12, self.head_dim).permute(0, 2, 3, 1, 4).reshape(B, T, 12, self.global_dim)
            outs.append(yg)

        y = torch.cat(outs, dim=-1) if len(outs) > 1 else outs[0]
        return self.drop(self.proj(y))


class EquiAxialBlock(nn.Module):
    """Exact C12-equivariant Axial Transformer Block:
    Temporal Attention (local + global invariant, RoPE) -> Pitch Mixing (attention + circular conv) -> SwiGLU.
    """

    def __init__(
        self,
        dim: int,
        n_local_heads: int = 2,
        n_global_heads: int = 2,
        n_pitch_heads: int = 4,
        dropout: float = 0.1,
        is_causal: bool = False,
    ):
        super().__init__()
        self.norm_t = RMSNorm(dim)
        self.attn_t = EquivariantTemporalAttention(
            dim, n_local_heads=n_local_heads, n_global_heads=n_global_heads,
            dropout=dropout, is_causal=is_causal,
        )
        self.norm_p = RMSNorm(dim)
        self.attn_p = EquivariantPitchAttention(dim, n_heads=n_pitch_heads, dropout=dropout)
        self.norm_f = RMSNorm(dim)
        self.ffn = SwiGLU(dim, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = x + self.attn_t(self.norm_t(x), cos, sin, pad_mask=pad_mask)
        x = x + self.attn_p(self.norm_p(x))
        x = x + self.ffn(self.norm_f(x))
        return x
