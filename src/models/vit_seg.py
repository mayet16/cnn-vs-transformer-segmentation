"""Ablation B' — plain ViT encoder (Dosovitskiy et al., 2021) + light decode head.

Non-overlapping p x p patches -> linear embedding (a stride-p conv) + learned positional
embeddings -> `depth` identical transformer blocks at ONE resolution (H/p x W/p) ->
tokens reshaped to [B,D,H/p,W/p] -> 3x3 conv + 1x1 classifier -> bilinear upsampling x p.
No convolutional inductive bias inside the encoder: this is the "pure transformer" point.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.layers import TransformerBlock, init_transformer_weights


class ViTSeg(nn.Module):
    def __init__(self, in_ch: int = 3, num_classes: int = 19, img_size=(96, 256), patch_size: int = 8,
                 embed_dim: int = 256, depth: int = 8, num_heads: int = 8, mlp_ratio: float = 4.0,
                 drop_path: float = 0.1, head_dim: int = 256, dropout: float = 0.1):
        super().__init__()
        self.p = patch_size
        self.grid = (img_size[0] // patch_size, img_size[1] // patch_size)
        self.patch_embed = nn.Conv2d(in_ch, embed_dim, patch_size, stride=patch_size)
        self.pos_embed = nn.Parameter(torch.zeros(1, embed_dim, *self.grid))
        dpr = torch.linspace(0, drop_path, depth).tolist()
        self.blocks = nn.ModuleList(
            TransformerBlock(embed_dim, num_heads, mlp_ratio, dpr[i], sr_ratio=1, ffn="mlp")
            for i in range(depth))
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Sequential(
            nn.Conv2d(embed_dim, head_dim, 3, padding=1, bias=False), nn.BatchNorm2d(head_dim),
            nn.ReLU(inplace=True), nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            nn.Conv2d(head_dim, num_classes, 1))
        self.apply(init_transformer_weights)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        H, W = x.shape[-2:]
        ph, pw = (-H) % self.p, (-W) % self.p
        if ph or pw:
            x = F.pad(x, (0, pw, 0, ph), mode="reflect")
        x = self.patch_embed(x)                                       # [B,D,h,w]
        B, D, h, w = x.shape
        pos = self.pos_embed if (h, w) == self.grid else F.interpolate(
            self.pos_embed, size=(h, w), mode="bicubic", align_corners=False)
        tokens = (x + pos).flatten(2).transpose(1, 2)                 # [B,N,D]
        for blk in self.blocks:
            tokens = blk(tokens, (h, w))
        fmap = self.norm(tokens).transpose(1, 2).reshape(B, D, h, w)
        y = F.interpolate(self.head(fmap), scale_factor=self.p, mode="bilinear", align_corners=False)
        return y[..., :H, :W]
