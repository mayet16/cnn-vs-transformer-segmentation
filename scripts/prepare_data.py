"""One-off preprocessing: raw PNGs -> decoded uint8 arrays + train/tune split + statistics.

    python scripts/prepare_data.py                # uses data paths from configs/base.yaml
    python scripts/prepare_data.py --raw-root /data/cityscapes --workers 8

Outputs (all deterministic, ~250 MB):
    cache/{train,val}_images.npy   [N,96,256,3] uint8 RGB
    cache/{train,val}_labels.npy   [N,96,256]   uint8 train ids, 255 = ignore
    cache/{train,val}_names.json   file names, same order as the arrays
    cache/stats.json               class pixel counts + mean/std, from the *train* split only
    splits/{train,tune}.txt        held-out tuning split (created once, then committed)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.labels import CLASS_NAMES, IGNORE_INDEX, NUM_CLASSES, MaskDecoder  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
_DECODER: MaskDecoder | None = None


def _num(name: str) -> int:
    m = re.search(r"(\d+)", name)
    return int(m.group(1)) if m else -1


def _load_pair(args):
    img_path, lbl_path = args
    global _DECODER
    if _DECODER is None:
        _DECODER = MaskDecoder()
    # Both files are stored in BGR channel order -> flip to RGB (see DECISIONS.md, point 1)
    img = np.asarray(Image.open(img_path).convert("RGB"))[..., ::-1]
    lbl_rgb = np.asarray(Image.open(lbl_path).convert("RGB"))[..., ::-1]
    return np.ascontiguousarray(img), _DECODER(lbl_rgb)


def process_split(raw_root: Path, split: str, cache: Path, workers: int) -> list[str]:
    img_dir, lbl_dir = raw_root / split / "img", raw_root / split / "label"
    names = sorted((p.name for p in img_dir.glob("*.png")), key=_num)
    missing = [n for n in names if not (lbl_dir / n).exists()]
    if not names or missing:
        raise SystemExit(f"{split}: {len(names)} images, {len(missing)} without a label in {lbl_dir}")

    t0 = time.time()
    jobs = [(img_dir / n, lbl_dir / n) for n in names]
    if workers > 1:
        with Pool(workers) as pool:
            pairs = pool.map(_load_pair, jobs, chunksize=32)
    else:
        pairs = [_load_pair(j) for j in jobs]
    images = np.stack([p[0] for p in pairs])
    labels = np.stack([p[1] for p in pairs])

    np.save(cache / f"{split}_images.npy", images)
    np.save(cache / f"{split}_labels.npy", labels)
    (cache / f"{split}_names.json").write_text(json.dumps(names))
    ign = (labels == IGNORE_INDEX).mean() * 100
    print(f"[{split}] {len(names)} pairs, image {images.shape[1:]}, ignore {ign:.2f}% "
          f"({time.time() - t0:.0f}s)")
    return names


def make_splits(train_names: list[str], splits_dir: Path, tune_size: int, seed: int) -> None:
    tune_f, train_f = splits_dir / "tune.txt", splits_dir / "train.txt"
    if tune_f.exists() and train_f.exists():
        print(f"[splits] keeping existing {tune_f.relative_to(REPO)} / {train_f.relative_to(REPO)}")
        return
    splits_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(train_names))
    tune = sorted((train_names[i] for i in perm[:tune_size]), key=_num)
    train = sorted((train_names[i] for i in perm[tune_size:]), key=_num)
    tune_f.write_text("\n".join(tune) + "\n")
    train_f.write_text("\n".join(train) + "\n")
    print(f"[splits] created train={len(train)} tune={len(tune)} (seed {seed})")


def compute_stats(cache: Path, splits_dir: Path) -> None:
    names = json.loads((cache / "train_names.json").read_text())
    keep = set((splits_dir / "train.txt").read_text().split())
    idx = np.array([i for i, n in enumerate(names) if n in keep])
    images = np.load(cache / "train_images.npy", mmap_mode="r")
    labels = np.load(cache / "train_labels.npy", mmap_mode="r")

    # accumulate in chunks: a single float64 copy of all images would need ~1.6 GB (+ temporaries)
    counts = np.zeros(256, np.int64)
    s, ss, n = np.zeros(3), np.zeros(3), 0
    for start in range(0, len(idx), 256):
        chunk = idx[start:start + 256]
        counts += np.bincount(np.asarray(labels[chunk]).ravel(), minlength=256)
        px = np.asarray(images[chunk], dtype=np.float64).reshape(-1, 3) / 255.0
        s += px.sum(0)
        ss += (px ** 2).sum(0)
        n += len(px)
    mean = s / n
    std = np.sqrt(np.maximum(ss / n - mean ** 2, 0.0))
    stats = {
        "computed_on": "splits/train.txt",
        "num_images": int(len(idx)),
        "mean": mean.round(4).tolist(),
        "std": std.round(4).tolist(),
        "class_names": list(CLASS_NAMES),
        "class_pixels": counts[:NUM_CLASSES].tolist(),
        "ignore_pixels": int(counts[IGNORE_INDEX]),
        "total_pixels": int(counts.sum()),
    }
    (cache / "stats.json").write_text(json.dumps(stats, indent=2))
    freq = counts[:NUM_CLASSES] / max(counts[:NUM_CLASSES].sum(), 1)
    print(f"[stats] mean={stats['mean']} std={stats['std']}")
    for name, f in sorted(zip(CLASS_NAMES, freq), key=lambda t: -t[1]):
        print(f"        {name:14s} {f * 100:6.2f}%")


def main() -> None:
    from src.config import load_config, resolve_path  # torch-free

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--raw-root", default=None)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--tune-size", type=int, default=300)
    ap.add_argument("--split-seed", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    cfg = load_config(resolve_path(args.config))["data"]
    raw_root = Path(args.raw_root).resolve() if args.raw_root else resolve_path(cfg["raw_root"])
    cache = Path(args.cache_dir).resolve() if args.cache_dir else resolve_path(cfg["cache_dir"])
    splits_dir = resolve_path(cfg["splits_dir"])
    cache.mkdir(parents=True, exist_ok=True)

    dec = MaskDecoder()
    print(f"raw data : {raw_root}\ncache    : {cache}")
    print(f"decoder  : blend-prone anchors = {dec.blend_prone_names()}")
    train_names = process_split(raw_root, "train", cache, args.workers)
    process_split(raw_root, "val", cache, args.workers)
    make_splits(train_names, splits_dir, args.tune_size, args.split_seed)
    compute_stats(cache, splits_dir)


if __name__ == "__main__":
    main()
