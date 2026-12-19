"""Cityscapes 19-class palette and robust colour-mask -> class-id decoding.

The label files in this dataset are *colour* images (stored in BGR channel order) that
were resized and lossy-compressed. Colours are therefore noisy (+-1..5 per channel) and
every object boundary contains blended colours. Exact colour lookup mislabels a large
share of pixels, and plain nearest-colour lookup invents classes along boundaries: e.g.
a car/black edge blends to (0,0,70), which is exactly the *truck* colour.

`MaskDecoder` implements the decoding agreed in docs/DECISIONS.md (point 1):

1. Distance from every pixel to 19 class colours + Cityscapes void colours.
2. "Confident" pixels: nearest anchor within `conf_thresh`. Classes whose colour can be
   produced by mixing two other anchors ("blend-prone": truck, car, bus, bicycle, ...)
   are only trusted where they form a solid region (>= `min_interior` same-class
   neighbours out of 8).
3. Every other pixel is assigned the nearest anchor among those *confidently present*
   in its (2*window+1)^2 neighbourhood; if none is present it becomes IGNORE.
4. Void anchors map to IGNORE (255).

Only numpy is required, so the offline preprocessing runs without torch.
"""
from __future__ import annotations

import numpy as np

IGNORE_INDEX = 255
NUM_CLASSES = 19

CLASS_NAMES = (
    "road", "sidewalk", "building", "wall", "fence", "pole", "traffic light",
    "traffic sign", "vegetation", "terrain", "sky", "person", "rider", "car",
    "truck", "bus", "train", "motorcycle", "bicycle",
)

# RGB, index == train id (official Cityscapes colours)
PALETTE = np.array([
    (128, 64, 128), (244, 35, 232), (70, 70, 70), (102, 102, 156), (190, 153, 153),
    (153, 153, 153), (250, 170, 30), (220, 220, 0), (107, 142, 35), (152, 251, 152),
    (70, 130, 180), (220, 20, 60), (255, 0, 0), (0, 0, 142), (0, 0, 70),
    (0, 60, 100), (0, 80, 100), (0, 0, 230), (119, 11, 32),
], dtype=np.uint8)

# Cityscapes "void" colours (ignored in training and evaluation). (27,27,27) is not an
# official colour: it is a 1-pixel frame around every image in this particular release.
VOID_COLORS = {
    "unlabeled": (0, 0, 0), "dynamic": (111, 74, 0), "ground": (81, 0, 81),
    "parking": (250, 170, 160), "rail track": (230, 150, 140), "guard rail": (180, 165, 180),
    "bridge": (150, 100, 100), "tunnel": (150, 120, 90), "caravan": (0, 0, 90),
    "trailer": (0, 0, 110), "border artifact": (27, 27, 27),
}

# Official Cityscapes categories -> train ids (for category-level mIoU)
CATEGORIES = {
    "flat": (0, 1), "construction": (2, 3, 4), "object": (5, 6, 7), "nature": (8, 9),
    "sky": (10,), "human": (11, 12), "vehicle": (13, 14, 15, 16, 17, 18),
}

# Small / thin classes the study focuses on (proposal section 2)
SMALL_CLASSES = (5, 6, 7, 11, 12, 17, 18)  # pole, light, sign, person, rider, motorcycle, bicycle


def colorize(label: np.ndarray, ignore_color=(0, 0, 0)) -> np.ndarray:
    """[H,W] class ids -> [H,W,3] uint8 RGB using the Cityscapes palette."""
    lut = np.zeros((256, 3), np.uint8)
    lut[:NUM_CLASSES] = PALETTE
    lut[IGNORE_INDEX] = ignore_color
    return lut[np.asarray(label, dtype=np.uint8)]


def _shift_or(x: np.ndarray, r: int) -> np.ndarray:
    """Binary dilation of a [K,H,W] bool stack with a (2r+1)x(2r+1) square."""
    if r == 0:
        return x.copy()
    _, H, W = x.shape
    p = np.pad(x, ((0, 0), (r, r), (r, r)))
    out = np.zeros_like(x)
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            out |= p[:, dy:dy + H, dx:dx + W]
    return out


def _neighbour_count(mask: np.ndarray) -> np.ndarray:
    """Number of True pixels among the 8 neighbours of every pixel."""
    H, W = mask.shape
    p = np.pad(mask, 1)
    c = np.zeros((H, W), np.int32)
    for dy in range(3):
        for dx in range(3):
            if dy != 1 or dx != 1:
                c += p[dy:dy + H, dx:dx + W]
    return c


class MaskDecoder:
    """Colour mask (RGB, HxWx3 uint8) -> class ids (HxW uint8, 255 = ignore)."""

    def __init__(self, conf_thresh: float = 15.0, window: int = 2, blend_tol: float = 3.0,
                 blend_range=(0.2, 0.8), min_interior: int = 4):
        self.conf_thresh = conf_thresh
        self.window = window
        self.min_interior = min_interior
        self.anchors = np.concatenate(
            [PALETTE.astype(np.float32), np.array(list(VOID_COLORS.values()), np.float32)])
        self.anchor_ids = np.array(
            list(range(NUM_CLASSES)) + [IGNORE_INDEX] * len(VOID_COLORS), np.uint8)
        self.blend_prone = self._find_blend_prone(blend_tol, *blend_range)

    def _find_blend_prone(self, tol: float, lo: float, hi: float) -> np.ndarray:
        """Anchors whose colour lies within `tol` of a mix a*c1 + (1-a)*c2 of two others."""
        A = len(self.anchors)
        alphas = np.linspace(lo, hi, 61, dtype=np.float32)[:, None, None]
        prone = np.zeros(A, bool)
        for c in range(A):
            others = np.delete(self.anchors, c, axis=0)
            i, j = np.triu_indices(len(others), k=1)
            mix = alphas * others[i][None] + (1 - alphas) * others[j][None]  # [n_alpha, pairs, 3]
            prone[c] = np.sqrt(((mix - self.anchors[c]) ** 2).sum(-1)).min() <= tol
        return prone

    def blend_prone_names(self) -> list[str]:
        names = list(CLASS_NAMES) + list(VOID_COLORS)
        return [names[k] for k in np.nonzero(self.blend_prone)[0]]

    def __call__(self, mask_rgb: np.ndarray) -> np.ndarray:
        rgb = np.asarray(mask_rgb, np.float32)
        d = np.sqrt(((rgb[..., None, :] - self.anchors) ** 2).sum(-1))  # [H,W,A]
        nearest = d.argmin(-1)
        conf = d.min(-1) <= self.conf_thresh

        # blend-prone colours only count where they form a solid region
        for k in np.nonzero(self.blend_prone)[0]:
            m = conf & (nearest == k)
            if m.any():
                conf &= ~(m & (_neighbour_count(m) < self.min_interior))

        A = len(self.anchors)
        present = np.stack([conf & (nearest == k) for k in range(A)])
        candidates = _shift_or(present, self.window)                    # [A,H,W]
        d_cand = np.where(np.moveaxis(candidates, 0, -1), d, np.inf)
        fallback = d_cand.argmin(-1)
        has_candidate = np.isfinite(d_cand.min(-1))

        out = self.anchor_ids[np.where(conf, nearest, fallback)]
        out[~conf & ~has_candidate] = IGNORE_INDEX
        return out.astype(np.uint8)
