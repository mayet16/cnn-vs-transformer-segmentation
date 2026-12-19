"""Model registry. Every model obeys the same contract:

    model = build_model(cfg)            # cfg = full config dict (uses cfg["model"], cfg["data"])
    logits = model(x)                   # [B,3,H,W] -> [B,19,H,W], same H,W as the input
"""
from __future__ import annotations

import torch.nn as nn

from src.data.labels import NUM_CLASSES
from src.models.segformer import SegFormer
from src.models.unet import UNet
from src.models.vit_seg import ViTSeg

MODELS = {"unet": UNet, "segformer": SegFormer, "vit": ViTSeg}


def build_model(cfg: dict) -> nn.Module:
    m = dict(cfg["model"])
    name = m.pop("name")
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(MODELS)}")
    if name == "vit":
        m.setdefault("img_size", (cfg["data"]["height"], cfg["data"]["width"]))
    return MODELS[name](num_classes=NUM_CLASSES, **m)
