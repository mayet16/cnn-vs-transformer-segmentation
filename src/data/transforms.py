"""Batched augmentation and normalisation on the GPU.

Geometric transforms (flip, zoom, translation) are one affine warp per sample, applied
with the SAME sampling grid to image (bilinear) and label (nearest), so they always stay
aligned. Pixels that come from outside the original image (zoom-out) get label 255.
Photometric transforms (brightness, contrast, saturation) touch the image only.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class GpuAugment(nn.Module):
    def __init__(self, hflip: float = 0.5, scale=(0.75, 1.5), brightness: float = 0.3,
                 contrast: float = 0.3, saturation: float = 0.3, ignore_index: int = 255):
        super().__init__()
        self.hflip, self.scale = hflip, tuple(scale)
        self.brightness, self.contrast, self.saturation = brightness, contrast, saturation
        self.ignore_index = ignore_index

    @classmethod
    def from_config(cls, aug: dict, ignore_index: int = 255) -> "GpuAugment":
        return cls(hflip=aug.get("hflip", 0.0), scale=aug.get("scale", (1.0, 1.0)),
                   brightness=aug.get("brightness", 0.0), contrast=aug.get("contrast", 0.0),
                   saturation=aug.get("saturation", 0.0), ignore_index=ignore_index)

    @torch.no_grad()
    def forward(self, img: torch.Tensor, label: torch.Tensor):
        """img: float [B,3,H,W] in [0,1]; label: long [B,H,W]."""
        img, label = self._geometric(img, label)
        return self._photometric(img), label

    def _geometric(self, img, label):
        B, dev = img.shape[0], img.device
        lo, hi = self.scale
        if self.hflip <= 0 and lo == hi == 1.0:
            return img, label
        s = torch.empty(B, device=dev).uniform_(lo, hi)          # zoom factor (>1 = zoom in)
        flip = torch.where(torch.rand(B, device=dev) < self.hflip, -1.0, 1.0)
        span = (1.0 - 1.0 / s).abs()                             # keep the crop inside / image inside
        tx = (torch.rand(B, device=dev) * 2 - 1) * span
        ty = (torch.rand(B, device=dev) * 2 - 1) * span
        theta = torch.zeros(B, 2, 3, device=dev)
        theta[:, 0, 0] = flip / s
        theta[:, 1, 1] = 1.0 / s
        theta[:, 0, 2] = tx
        theta[:, 1, 2] = ty
        grid = F.affine_grid(theta, list(img.shape), align_corners=False)
        img = F.grid_sample(img, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        # shift labels by +1 so that zero padding (= outside the image) becomes -1 -> ignore
        lab = F.grid_sample((label.float() + 1).unsqueeze(1), grid, mode="nearest",
                            padding_mode="zeros", align_corners=False).squeeze(1).long() - 1
        lab[lab < 0] = self.ignore_index
        return img, lab

    def _photometric(self, img):
        B, dev = img.shape[0], img.device

        def factor(strength):
            return torch.empty(B, 1, 1, 1, device=dev).uniform_(1 - strength, 1 + strength)

        if self.brightness > 0:
            img = img * factor(self.brightness)
        if self.contrast > 0:
            mean = _gray(img).mean(dim=(1, 2, 3), keepdim=True)
            img = (img - mean) * factor(self.contrast) + mean
        if self.saturation > 0:
            gray = _gray(img)
            img = (img - gray) * factor(self.saturation) + gray
        return img.clamp_(0.0, 1.0)


def _gray(img: torch.Tensor) -> torch.Tensor:
    w = img.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
    return (img * w).sum(1, keepdim=True)


class Normalize(nn.Module):
    """(x - mean) / std with the training-set statistics from cache/stats.json."""

    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        return (img - self.mean) / self.std
