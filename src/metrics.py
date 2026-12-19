"""Confusion-matrix metrics: mIoU, pixel accuracy, per-class IoU and the grouped views used in the report."""
from __future__ import annotations

import numpy as np
import torch

from src.data.labels import CATEGORIES, CLASS_NAMES, SMALL_CLASSES


class SegMetrics:
    """Accumulates a [C,C] confusion matrix (rows = ground truth, cols = prediction)."""

    def __init__(self, num_classes: int = 19, ignore_index: int = 255, device="cpu"):
        self.num_classes, self.ignore_index = num_classes, ignore_index
        self.cm = torch.zeros(num_classes, num_classes, dtype=torch.int64, device=device)

    def reset(self) -> None:
        self.cm.zero_()

    @torch.no_grad()
    def update(self, logits_or_pred: torch.Tensor, target: torch.Tensor) -> None:
        pred = logits_or_pred.argmax(1) if logits_or_pred.dim() == 4 else logits_or_pred
        valid = target != self.ignore_index
        idx = target[valid].to(self.cm.device) * self.num_classes + pred[valid].to(self.cm.device)
        self.cm += torch.bincount(idx, minlength=self.num_classes ** 2).view(self.num_classes, -1)

    def compute(self) -> dict:
        return metrics_from_confusion(self.cm.cpu().numpy())


def _iou(cm: np.ndarray) -> np.ndarray:
    tp = np.diag(cm).astype(np.float64)
    denom = cm.sum(0) + cm.sum(1) - tp
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denom > 0, tp / denom, np.nan)


def _nanmean(x) -> float | None:
    x = np.asarray(x, dtype=np.float64)
    return None if np.all(np.isnan(x)) else float(np.nanmean(x))


def metrics_from_confusion(cm: np.ndarray) -> dict:
    """Classes absent from both ground truth and prediction get IoU = NaN and are skipped in the means."""
    cm = np.asarray(cm, dtype=np.int64)
    tp = np.diag(cm).astype(np.float64)
    gt = cm.sum(1).astype(np.float64)
    iou = _iou(cm)
    with np.errstate(invalid="ignore", divide="ignore"):
        acc = np.where(gt > 0, tp / gt, np.nan)

    # category-level confusion (7 official Cityscapes categories)
    member = np.zeros((cm.shape[0], len(CATEGORIES)), dtype=np.int64)  # class -> category one-hot
    for k, ids in enumerate(CATEGORIES.values()):
        member[list(ids), k] = 1
    cat_iou = _iou(member.T @ cm @ member)

    def clean(v):
        return None if np.isnan(v) else float(v)

    return {
        "mIoU": _nanmean(iou),
        "pixel_acc": float(tp.sum() / max(cm.sum(), 1)),
        "mean_acc": _nanmean(acc),
        "fw_IoU": float(np.nansum(gt / max(gt.sum(), 1) * np.nan_to_num(iou))),
        "small_mIoU": _nanmean(iou[list(SMALL_CLASSES)]),
        "category_mIoU": _nanmean(cat_iou),
        "per_class_iou": {n: clean(v) for n, v in zip(CLASS_NAMES, iou)},
        "per_class_acc": {n: clean(v) for n, v in zip(CLASS_NAMES, acc)},
        "per_category_iou": {n: clean(v) for n, v in zip(CATEGORIES, cat_iou)},
    }
