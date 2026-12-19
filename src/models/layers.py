"""Transformer building blocks written by hand from primitive ops (nn.Linear, nn.Conv2d,
nn.LayerNorm, matmul, softmax). No nn.MultiheadAttention / scaled_dot_product_attention.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class DropPath(nn.Module):
    """Stochastic depth: randomly drops the whole residual branch per sample."""

    def __init__(self, p: float = 0.0):
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.p == 0.0 or not self.training:
            return x
        keep = 1.0 - self.p
        mask = x.new_empty((x.shape[0],) + (1,) * (x.dim() - 1)).bernoulli_(keep)
        return x * mask / keep


class MultiHeadSelfAttention(nn.Module):
    """softmax(Q K^T / sqrt(d)) V over `num_heads` heads.

    With `sr_ratio > 1` the keys/values come from a spatially reduced copy of the token
    map (strided conv + LayerNorm), the "efficient self-attention" of SegFormer:
    cost O(N * N / sr^2) instead of O(N^2).
    """

    def __init__(self, dim: int, num_heads: int, qkv_bias: bool = True, attn_drop: float = 0.0,
                 proj_drop: float = 0.0, sr_ratio: int = 1):
        super().__init__()
        if dim % num_heads:
            raise ValueError(f"dim {dim} not divisible by num_heads {num_heads}")
        self.num_heads, self.head_dim = num_heads, dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, 2 * dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop, self.proj_drop = nn.Dropout(attn_drop), nn.Dropout(proj_drop)
        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, kernel_size=sr_ratio, stride=sr_ratio)
            self.sr_norm = nn.LayerNorm(dim)
        self.keep_attn = False      # set True to store attention maps for visualisation
        self.attn_map = None

    def forward(self, x: torch.Tensor, hw: tuple[int, int] | None = None) -> torch.Tensor:
        B, N, C = x.shape
        h, d = self.num_heads, self.head_dim
        # scale q BEFORE the matmul: the raw q.k products could overflow fp16 under autocast
        q = self.q(x).reshape(B, N, h, d).transpose(1, 2) * self.scale         # [B,h,N,d]

        kv_src = x
        if self.sr_ratio > 1:
            H, W = hw
            fmap = x.transpose(1, 2).reshape(B, C, H, W)
            kv_src = self.sr_norm(self.sr(fmap).flatten(2).transpose(1, 2))     # [B,M,C]
        M = kv_src.shape[1]
        kv = self.kv(kv_src).reshape(B, M, 2, h, d).permute(2, 0, 3, 1, 4)
        k, v = kv[0], kv[1]                                                     # [B,h,M,d]

        scores = q @ k.transpose(-2, -1)                                        # [B,h,N,M] = QK^T/sqrt(d)
        attn = scores.float().softmax(dim=-1).to(q.dtype)                       # softmax in fp32 under AMP
        if self.keep_attn:
            self.attn_map = attn.detach()
        attn = self.attn_drop(attn)
        out = (attn @ v).transpose(1, 2).reshape(B, N, C)                      # concat heads
        return self.proj_drop(self.proj(out))


class MLP(nn.Module):
    """Standard transformer feed-forward block: Linear -> GELU -> Linear."""

    def __init__(self, dim: int, hidden: int, drop: float = 0.0):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(dim, hidden), nn.Linear(hidden, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x, hw=None):
        return self.drop(self.fc2(self.drop(F.gelu(self.fc1(x)))))


class MixFFN(nn.Module):
    """SegFormer Mix-FFN: Linear -> 3x3 depth-wise conv -> GELU -> Linear.

    The depth-wise conv leaks positional information, so no positional embedding is needed.
    """

    def __init__(self, dim: int, hidden: int, drop: float = 0.0):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(dim, hidden), nn.Linear(hidden, dim)
        self.dwconv = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.drop = nn.Dropout(drop)

    def forward(self, x, hw):
        B, N, _ = x.shape
        H, W = hw
        x = self.fc1(x)
        x = self.dwconv(x.transpose(1, 2).reshape(B, -1, H, W)).flatten(2).transpose(1, 2)
        return self.drop(self.fc2(self.drop(F.gelu(x))))


class TransformerBlock(nn.Module):
    """Pre-norm block: x + Attn(LN(x)); x + FFN(LN(x))."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, drop_path: float = 0.0,
                 sr_ratio: int = 1, ffn: str = "mlp", drop: float = 0.0, attn_drop: float = 0.0):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = MultiHeadSelfAttention(dim, num_heads, attn_drop=attn_drop, proj_drop=drop,
                                           sr_ratio=sr_ratio)
        hidden = int(dim * mlp_ratio)
        self.ffn = MixFFN(dim, hidden, drop) if ffn == "mix" else MLP(dim, hidden, drop)
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor, hw: tuple[int, int]) -> torch.Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x), hw))
        x = x + self.drop_path(self.ffn(self.norm2(x), hw))
        return x


def init_transformer_weights(m: nn.Module) -> None:
    """ViT/SegFormer initialisation: trunc-normal linears, unit LayerNorm, He-init convs."""
    if isinstance(m, nn.Linear):
        nn.init.trunc_normal_(m.weight, std=0.02)
        if m.bias is not None:
            nn.init.zeros_(m.bias)
    elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d)):
        nn.init.ones_(m.weight)
        nn.init.zeros_(m.bias)
    elif isinstance(m, nn.Conv2d):
        fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels // m.groups
        nn.init.normal_(m.weight, 0.0, math.sqrt(2.0 / fan_out))
        if m.bias is not None:
            nn.init.zeros_(m.bias)
