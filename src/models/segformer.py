"""Model B — hierarchical SegFormer-style transformer (Xie et al., 2021), written from scratch.

Encoder ("Mix Transformer"): 4 stages, each = overlapping conv patch embedding (stride 4,
then 2, 2, 2) + N transformer blocks (efficient self-attention + Mix-FFN) + LayerNorm.
On a 96x256 input the stage outputs are 24x64, 12x32, 6x16 and 3x8 token maps.

Decoder ("all-MLP"): project every stage to `decoder_dim` with a linear layer, upsample all
to 1/4 resolution, concatenate, fuse with a linear layer, classify, then bilinear x4.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.layers import TransformerBlock, init_transformer_weights


class OverlapPatchEmbed(nn.Module):
    """Conv with kernel > stride, so neighbouring patches overlap (keeps local continuity)."""

    def __init__(self, in_ch: int, dim: int, kernel: int, stride: int):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, dim, kernel, stride=stride, padding=kernel // 2)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        x = self.proj(x)
        H, W = x.shape[-2:]
        return self.norm(x.flatten(2).transpose(1, 2)), (H, W)       # tokens [B,N,C]


class SegFormer(nn.Module):
    def __init__(self, in_ch: int = 3, num_classes: int = 19, embed_dims=(64, 128, 256, 384),
                 num_heads=(1, 2, 4, 6), depths=(2, 2, 2, 2), sr_ratios=(4, 2, 1, 1),
                 mlp_ratio: float = 4.0, decoder_dim: int = 256, drop_path: float = 0.1,
                 dropout: float = 0.1):
        super().__init__()
        dpr = torch.linspace(0, drop_path, sum(depths)).tolist()     # stochastic depth ramps up
        self.embeds, self.stages, self.norms = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        prev, k = in_ch, 0
        for i, dim in enumerate(embed_dims):
            kernel, stride = (7, 4) if i == 0 else (3, 2)
            self.embeds.append(OverlapPatchEmbed(prev, dim, kernel, stride))
            self.stages.append(nn.ModuleList(
                TransformerBlock(dim, num_heads[i], mlp_ratio, dpr[k + j], sr_ratios[i], ffn="mix")
                for j in range(depths[i])))
            self.norms.append(nn.LayerNorm(dim))
            prev, k = dim, k + depths[i]

        # all-MLP decoder (1x1 convs == per-pixel linear layers)
        self.proj = nn.ModuleList(nn.Conv2d(d, decoder_dim, 1) for d in embed_dims)
        self.fuse = nn.Sequential(
            nn.Conv2d(len(embed_dims) * decoder_dim, decoder_dim, 1, bias=False),
            nn.BatchNorm2d(decoder_dim), nn.ReLU(inplace=True))
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.classifier = nn.Conv2d(decoder_dim, num_classes, 1)
        self.apply(init_transformer_weights)

    def encode(self, x: torch.Tensor) -> list[torch.Tensor]:
        feats = []
        B = x.shape[0]
        for embed, blocks, norm in zip(self.embeds, self.stages, self.norms):
            tokens, (H, W) = embed(x)
            for blk in blocks:
                tokens = blk(tokens, (H, W))
            x = norm(tokens).transpose(1, 2).reshape(B, -1, H, W)
            feats.append(x)
        return feats

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        size = x.shape[-2:]
        feats = self.encode(x)
        target = feats[0].shape[-2:]
        ups = [F.interpolate(p(f), size=target, mode="bilinear", align_corners=False) if i else p(f)
               for i, (p, f) in enumerate(zip(self.proj, feats))]
        y = self.classifier(self.dropout(self.fuse(torch.cat(ups[::-1], dim=1))))
        return F.interpolate(y, size=size, mode="bilinear", align_corners=False)
