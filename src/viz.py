"""Shared plotting helpers for the report figures (matplotlib, static PNG).

Colour follows the entity: each model always gets the same colour, in every figure.
Masks use the official Cityscapes class colours.
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from src.data.labels import CLASS_NAMES, IGNORE_INDEX, PALETTE, colorize  # noqa: E402

# fixed categorical slots 1-3 (validated all-pairs for colour-vision deficiencies)
MODEL_COLORS = {"unet": "#257de0", "segformer": "#f47230", "vit": "#00b894"}
MODEL_LABELS = {"unet": "U-Net (CNN)", "segformer": "SegFormer-style (Transformer)", "vit": "Plain ViT (ablation)"}
MODEL_ORDER = ["unet", "segformer", "vit"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"


def setup_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 9,
        "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT, "axes.titlesize": 10,
        "axes.titleweight": "bold", "axes.titlecolor": TEXT, "axes.spines.top": False,
        "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "xtick.color": TEXT_2, "ytick.color": TEXT_2, "legend.frameon": False,
        "lines.linewidth": 2.0, "lines.markersize": 6,
    })


def model_color(name: str) -> str:
    return MODEL_COLORS.get(name, "#6a4ce2")


def model_label(name: str) -> str:
    return MODEL_LABELS.get(name, name)


def overlay(img: np.ndarray, label: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    """Blend the colourised label over the photo; ignored pixels show the photo only."""
    col = colorize(label).astype(np.float32)
    out = img.astype(np.float32)
    m = (label != IGNORE_INDEX)[..., None]
    return np.where(m, (1 - alpha) * out + alpha * col, out).astype(np.uint8)


def class_legend_handles(ids=None) -> list[Patch]:
    ids = range(len(CLASS_NAMES)) if ids is None else ids
    return [Patch(facecolor=PALETTE[i] / 255.0, edgecolor="none", label=CLASS_NAMES[i]) for i in ids]


def add_class_legend(fig, ids=None, ncol: int = 10, y: float = 0.0) -> None:
    fig.legend(handles=class_legend_handles(ids), loc="upper center", ncol=ncol, fontsize=7,
               bbox_to_anchor=(0.5, y), handlelength=1.2, columnspacing=1.0)
