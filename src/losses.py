"""Weighted cross-entropy + soft Dice, both ignoring label 255 (DECISIONS.md, point 6)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def class_weights_from_counts(counts, method: str = "sqrt_median_freq",
                              max_weight: float = 10.0) -> torch.Tensor:
    """Per-class CE weights from training-set pixel counts.

    median_freq       w_c = median(f) / f_c             (SegNet; spans >500x on this data)
    sqrt_median_freq  w_c = sqrt(median(f) / f_c)       (default: same ordering, ~25x span)
    enet              w_c = 1 / ln(1.02 + f_c)
    none              w_c = 1
    Weights are rescaled so the average weight over training pixels is 1 (keeps the loss
    scale comparable across methods), then clipped at `max_weight`.
    """
    counts = np.asarray(counts, dtype=np.float64)
    freq = counts / counts.sum()
    if method == "none":
        w = np.ones_like(freq)
    elif method in ("median_freq", "sqrt_median_freq"):
        safe = np.where(freq > 0, freq, np.nan)
        w = np.nanmedian(safe) / safe
        if method == "sqrt_median_freq":
            w = np.sqrt(w)
        w = np.nan_to_num(w, nan=0.0)
    elif method == "enet":
        w = 1.0 / np.log(1.02 + freq)
    else:
        raise ValueError(f"unknown class weighting {method!r}")
    w = w / (freq * w).sum()
    return torch.tensor(np.minimum(w, max_weight), dtype=torch.float32)


class SegLoss(nn.Module):
    def __init__(self, num_classes: int = 19, class_weights: torch.Tensor | None = None,
                 ignore_index: int = 255, ce_weight: float = 1.0, dice_weight: float = 0.5,
                 dice_smooth: float = 1.0):
        super().__init__()
        self.num_classes, self.ignore_index = num_classes, ignore_index
        self.ce_weight, self.dice_weight, self.dice_smooth = ce_weight, dice_weight, dice_smooth
        self.register_buffer("class_weights", class_weights)  # None = unweighted CE

    def forward(self, logits: torch.Tensor, target: torch.Tensor):
        """logits [B,C,H,W] (any dtype, computed in fp32); target long [B,H,W]. Returns (loss, parts)."""
        logits = logits.float()
        parts = {}
        loss = logits.new_zeros(())
        if self.ce_weight > 0:
            ce = F.cross_entropy(logits, target, weight=self.class_weights, ignore_index=self.ignore_index)
            parts["ce"] = ce.detach()
            loss = loss + self.ce_weight * ce
        if self.dice_weight > 0:
            dice = self.soft_dice_loss(logits, target)
            parts["dice"] = dice.detach()
            loss = loss + self.dice_weight * dice
        return loss, parts

    def soft_dice_loss(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """1 - mean Dice over the classes present in the batch (ignored pixels excluded)."""
        valid = (target != self.ignore_index)
        probs = logits.softmax(1) * valid.unsqueeze(1)
        onehot = F.one_hot(target.masked_fill(~valid, 0), self.num_classes).permute(0, 3, 1, 2)
        onehot = onehot.float() * valid.unsqueeze(1)
        dims = (0, 2, 3)
        inter = (probs * onehot).sum(dims)
        card = probs.sum(dims) + onehot.sum(dims)
        dice = (2 * inter + self.dice_smooth) / (card + self.dice_smooth)
        present = onehot.sum(dims) > 0
        if not present.any():
            return logits.sum() * 0.0
        return 1.0 - dice[present].mean()
