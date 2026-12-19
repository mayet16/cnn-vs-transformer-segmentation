"""CityscapesPairs: (image, label) pairs served from the arrays built by scripts/prepare_data.py.

    ds = CityscapesPairs("cache", split="train")
    img, label = ds[i]   # img: float32 [3,96,256] in [0,1] (RGB); label: int64 [96,256], 0..18 or 255

Splits
    train  2675 images of the official train folder (splits/train.txt)  -> fit the weights
    tune   300  images of the official train folder (splits/tune.txt)   -> LR / epoch selection
    val    500  official val images                                     -> FINAL numbers only, once

Normalisation and augmentation run on the GPU per batch (src/data/transforms.py), which is
why the dataset returns un-normalised [0,1] images.
"""
from __future__ import annotations

import functools
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

SPLITS = ("train", "tune", "val", "trainval")


def _load_array(path: Path) -> np.ndarray:
    return _load_array_cached(str(path), path.stat().st_mtime_ns)


@functools.lru_cache(maxsize=4)
def _load_array_cached(path: str, mtime_ns: int) -> np.ndarray:
    arr = np.load(path)
    arr.flags.writeable = False          # shared between dataset objects: nobody may modify it
    return arr


class CityscapesPairs(Dataset):
    def __init__(self, cache_dir: str | Path, split: str = "train",
                 splits_dir: str | Path = "splits", limit: int | None = None):
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        self.cache_dir, self.split = Path(cache_dir), split
        source = "val" if split == "val" else "train"
        img_f = self.cache_dir / f"{source}_images.npy"
        if not img_f.exists():
            raise FileNotFoundError(f"{img_f} not found - run `python scripts/prepare_data.py` first")

        names = json.loads((self.cache_dir / f"{source}_names.json").read_text())
        if split in ("train", "tune"):
            keep = set((Path(splits_dir) / f"{split}.txt").read_text().split())
            index = [i for i, n in enumerate(names) if n in keep]
            if len(index) != len(keep):
                raise RuntimeError(f"splits/{split}.txt does not match the cache ({len(index)} vs {len(keep)})")
        else:  # val, or trainval (= train + tune, only for an optional final refit)
            index = list(range(len(names)))
        if limit is not None:
            index = index[:limit]

        # ~250 MB in total: loaded into RAM once and SHARED by the train and tune datasets
        self.images = _load_array(img_f)
        self.labels = _load_array(self.cache_dir / f"{source}_labels.npy")
        self.index = np.asarray(index)
        self.names = [names[i] for i in index]

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int):
        j = self.index[i]
        img = torch.from_numpy(self.images[j].copy()).permute(2, 0, 1).float().div_(255.0)
        label = torch.from_numpy(self.labels[j].astype(np.int64))
        return img, label

    def raw_image(self, i: int) -> np.ndarray:
        """HxWx3 uint8 RGB, for visualisation."""
        return self.images[self.index[i]]
