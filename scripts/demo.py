"""Live demo: one image -> prediction of every trained model, side by side (the "04_demo" step).

    python scripts/demo.py --runs runs/unet_s42 runs/segformer_s42 --val val42.png
    python scripts/demo.py --runs runs/unet_s42 runs/segformer_s42 --image street.jpg --show
    python scripts/demo.py --runs runs/unet_s42 runs/segformer_s42 --random 3

External photos are centre-cropped to the dataset aspect ratio (96:256 = 3:8) and resized
to 96x256. Expect lower quality on them: the models only ever saw Cityscapes cameras.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import resolve_path  # noqa: E402
from src.data.dataset import CityscapesPairs  # noqa: E402
from src.data.labels import IGNORE_INDEX, colorize  # noqa: E402
from src.evaluate import load_run, predict  # noqa: E402
from src.metrics import SegMetrics  # noqa: E402
from src.utils import fmt  # noqa: E402
from src.viz import add_class_legend, model_label, overlay, plt, setup_style  # noqa: E402


def load_external(path: Path, hw=(96, 256)) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    W, H = im.size
    target = hw[1] / hw[0]
    if W / H > target:                                   # too wide -> crop width
        nw = int(H * target)
        im = im.crop(((W - nw) // 2, 0, (W - nw) // 2 + nw, H))
    else:                                                # too tall -> crop height
        nh = int(W / target)
        im = im.crop((0, (H - nh) // 2, W, (H - nh) // 2 + nh))
    return np.asarray(im.resize((hw[1], hw[0]), Image.BICUBIC))


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--val", nargs="*", default=None, help="val file names, e.g. val42.png")
    src.add_argument("--image", nargs="*", default=None, help="any photo(s)")
    src.add_argument("--random", type=int, default=0, help="N random val images")
    ap.add_argument("--out", default="results/demo.png")
    ap.add_argument("--overlay", action="store_true", help="draw predictions over the photo")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    models = [load_run(r, "best", args.device) for r in args.runs]
    cfg, device = models[0][1], models[0][3]
    hw = (cfg["data"]["height"], cfg["data"]["width"])

    photos, gts, titles = [], [], []
    if args.image:
        for p in args.image:
            photos.append(load_external(Path(p), hw)); gts.append(None); titles.append(Path(p).name)
    else:
        ds = CityscapesPairs(resolve_path(cfg["data"]["cache_dir"]), "val", resolve_path(cfg["data"]["splits_dir"]))
        if args.val:
            idx = [ds.names.index(n) for n in args.val]
        else:
            idx = np.random.default_rng().choice(len(ds), size=max(args.random, 1), replace=False).tolist()
        for i in idx:
            photos.append(ds.raw_image(i)); gts.append(ds[i][1].numpy()); titles.append(ds.names[i])

    x = torch.from_numpy(np.stack(photos)).permute(0, 3, 1, 2).float() / 255.0
    cols = [("photo", photos)]
    if any(g is not None for g in gts):
        cols.append(("ground truth", [colorize(g) if g is not None else np.zeros_like(photos[0]) for g in gts]))
    for net, mcfg, norm, dev in models:
        predict(net, x[:1], norm, dev)                                   # warm-up
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        pred = predict(net, x, norm, dev)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000 / len(photos)
        pred = pred.cpu().numpy()
        title = f"{model_label(mcfg['model']['name'])}\n{ms:.1f} ms/img"
        if gts[0] is not None:
            m = SegMetrics()
            m.update(torch.from_numpy(pred), torch.from_numpy(np.stack(gts)).long())
            miou = m.compute()["mIoU"]
            title += f", mIoU {fmt(None if miou is None else miou * 100, '.1f')} on these images"
        cols.append((title, [overlay(p, q) if args.overlay else colorize(q) for p, q in zip(photos, pred)]))
        print(title.replace("\n", " | "))

    setup_style()
    fig, axes = plt.subplots(len(photos), len(cols), figsize=(3.1 * len(cols), 1.3 * len(photos) + 1.0), squeeze=False)
    for c, (t, ims) in enumerate(cols):
        for r, im in enumerate(ims):
            ax = axes[r, c]
            ax.imshow(im, interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
            if r == 0:
                ax.set_title(t, fontsize=8)
            if c == 0:
                ax.set_ylabel(titles[r].rsplit(".", 1)[0], fontsize=7)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    add_class_legend(fig, y=0.075)
    out = resolve_path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print(f"saved {out}  (ignore label {IGNORE_INDEX} shown black)")
    if args.show:
        Image.open(out).show()                                           # opens the OS image viewer


if __name__ == "__main__":
    main()
