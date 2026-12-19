"""Data sanity figures (the "00_data_check" step). Needs the cache from prepare_data.py.

    python scripts/data_check.py            # -> docs/figures/data_*.png

1. data_decoding.png      photo | raw colour mask | decoded label (black = ignore)
2. data_class_freq.png    pixel share of every class in the training split (log scale)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import load_config, resolve_path  # noqa: E402
from src.data.labels import CLASS_NAMES, IGNORE_INDEX, colorize  # noqa: E402
from src.viz import plt, setup_style  # noqa: E402

BLUE = "#257de0"


def decoding_figure(raw_root: Path, cache: Path, out: Path, names: list[str]) -> None:
    all_names = json.loads((cache / "train_names.json").read_text())
    labels = np.load(cache / "train_labels.npy", mmap_mode="r")
    fig, axes = plt.subplots(len(names), 3, figsize=(10.5, 1.45 * len(names)))
    for r, n in enumerate(names):
        i = all_names.index(n)
        photo = np.asarray(Image.open(raw_root / "train" / "img" / n).convert("RGB"))[..., ::-1]
        mask = np.asarray(Image.open(raw_root / "train" / "label" / n).convert("RGB"))[..., ::-1]
        for c, (im, title) in enumerate([(photo, "photo (BGR->RGB)"), (mask, "raw colour mask"),
                                         (colorize(labels[i]), "decoded label (black = ignore)")]):
            ax = axes[r, c]
            ax.imshow(im, interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
            if r == 0:
                ax.set_title(title, fontsize=9)
        axes[r, 0].set_ylabel(n.replace(".png", ""), fontsize=7)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def class_freq_figure(cache: Path, out: Path) -> None:
    stats = json.loads((cache / "stats.json").read_text())
    counts = np.array(stats["class_pixels"], dtype=np.float64)
    share = counts / stats["total_pixels"] * 100
    order = np.argsort(share)
    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    ax.barh([CLASS_NAMES[i] for i in order], share[order], color=BLUE, height=0.7)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel("share of training pixels (%, log scale)")
    ign = stats["ignore_pixels"] / stats["total_pixels"] * 100
    ax.set_title(f"Class imbalance — train split ({stats['num_images']} images, {ign:.1f}% ignored)", loc="left")
    ax.grid(axis="y", visible=False)
    for y, i in enumerate(order):
        ax.text(share[i] * 1.08, y, f"{share[i]:.2f}%", va="center", fontsize=7, color="#191919")
    ax.set_xlim(right=share.max() * 3)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--out", default="docs/figures")
    ap.add_argument("--names", nargs="*", default=["train1.png", "train100.png", "train383.png",
                                                    "train470.png", "train1500.png", "train2900.png"])
    args = ap.parse_args()
    d = load_config(args.config)["data"]
    raw, cache, out = resolve_path(d["raw_root"]), resolve_path(d["cache_dir"]), resolve_path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    setup_style()
    decoding_figure(raw, cache, out / "data_decoding.png", args.names)
    class_freq_figure(cache, out / "data_class_freq.png")
    lab = np.load(cache / "val_labels.npy", mmap_mode="r")
    print(f"val ignore share: {(np.asarray(lab) == IGNORE_INDEX).mean() * 100:.2f}%")
    print(f"figures written to {out}")


if __name__ == "__main__":
    main()
