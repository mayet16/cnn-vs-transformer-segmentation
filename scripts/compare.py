"""Collect finished runs into the comparison tables and report figures (the "03_compare" step).

    python scripts/compare.py                         # every runs/* with eval_val.json (overfit runs skipped)
    python scripts/compare.py --runs runs/unet_s42 runs/segformer_s42 --qual-images val1.png val42.png

Runs of the same model with different seeds are aggregated (mean ± std).
Outputs (results/):
    summary.md / summary.csv     accuracy, size, compute and speed per model
    per_class_iou.csv            per-class val IoU per model (seed mean)
    fig_per_class_iou.png        dot plot, classes ordered by training-pixel frequency
    fig_training_curves.png      tune mIoU vs epoch | tune mIoU vs training time | train loss
    fig_speed_accuracy.png       val mIoU vs latency (batch 1)
    fig_qualitative.png          photo | ground truth | one column per model
    fig_confusion_<model>.png    row-normalised confusion matrix
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import is_final_run, load_config, resolve_path  # noqa: E402
from src.data.dataset import CityscapesPairs  # noqa: E402
from src.data.labels import CLASS_NAMES, colorize  # noqa: E402
from src.evaluate import load_run, predict  # noqa: E402
from src.utils import read_csv, read_json  # noqa: E402
from src.viz import (MODEL_ORDER, add_class_legend, model_color, model_label, plt,  # noqa: E402
                     setup_style)


def find_runs(patterns: list[str] | None) -> dict[str, list[Path]]:
    """Explicit --runs are used as given; otherwise only final runs (runs/<model>_s<seed>)."""
    if patterns:
        dirs = [resolve_path(p) for p in patterns]
    else:
        dirs = sorted(p for p in resolve_path("runs").glob("*") if p.is_dir() and is_final_run(p.name))
    groups = defaultdict(list)
    for d in dirs:
        if not (d / "eval_val.json").exists():
            print(f"skip {d.name}: no eval_val.json (run `python -m src.evaluate --run {d.as_posix()} --benchmark`)")
            continue
        groups[read_json(d / "eval_val.json")["model"]].append(d)
    return dict(sorted(groups.items(), key=lambda kv: MODEL_ORDER.index(kv[0]) if kv[0] in MODEL_ORDER else 99))


def _ms(values) -> tuple[float, float]:
    v = np.array([x for x in values if x is not None], dtype=np.float64)
    return (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0) if len(v) else (np.nan, 0.0)


def _fmt(mean, std, pct=False, digits=1):
    if np.isnan(mean):
        return "—"
    k = 100 if pct else 1
    return f"{mean * k:.{digits}f} ± {std * k:.{digits}f}" if std else f"{mean * k:.{digits}f}"


def summary_tables(groups, out: Path) -> dict:
    rows, agg = [], {}
    for model, dirs in groups.items():
        ev = [read_json(d / "eval_val.json") for d in dirs]
        sm = [read_json(d / "summary.json") for d in dirs if (d / "summary.json").exists()]
        sp = [read_json(d / "speed.json") for d in dirs if (d / "speed.json").exists()]
        a = {k: _ms([e[k] for e in ev]) for k in ("mIoU", "pixel_acc", "mean_acc", "small_mIoU", "category_mIoU")}
        a["epoch_s"] = _ms([s["mean_epoch_time_s"] for s in sm])
        a["train_min"] = _ms([s["total_train_time_s"] / 60 for s in sm])
        a["lat1"] = _ms([s["bs1"]["latency_ms_mean"] for s in sp])
        a["thr8"] = _ms([s["bs8"]["images_per_s"] for s in sp])
        a["gmacs"] = sp[0].get("gmacs") if sp else None
        a["params"] = ev[0]["params"]
        a["per_class"] = {c: _ms([e["per_class_iou"][c] for e in ev]) for c in CLASS_NAMES}
        a["seeds"] = [e["seed"] for e in ev]
        agg[model] = a
        rows.append({
            "model": model_label(model), "seeds": len(dirs), "params_M": f"{a['params'] / 1e6:.2f}",
            "GMACs": f"{a['gmacs']:.2f}" if a["gmacs"] else "—",
            "val_mIoU_%": _fmt(*a["mIoU"], pct=True), "pixel_acc_%": _fmt(*a["pixel_acc"], pct=True),
            "mean_acc_%": _fmt(*a["mean_acc"], pct=True), "small_obj_mIoU_%": _fmt(*a["small_mIoU"], pct=True),
            "category_mIoU_%": _fmt(*a["category_mIoU"], pct=True), "s_per_epoch": _fmt(*a["epoch_s"]),
            "train_min": _fmt(*a["train_min"]), "latency_bs1_ms": _fmt(*a["lat1"], digits=2),
            "img_per_s_bs8": _fmt(*a["thr8"], digits=0),
        })
    if not rows:
        return agg
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    head = list(rows[0])
    md = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    md += ["| " + " | ".join(str(r[h]) for h in head) + " |" for r in rows]
    (out / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    with open(out / "per_class_iou.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class"] + [f"{m}_mean" for m in agg] + [f"{m}_std" for m in agg])
        for c in CLASS_NAMES:
            w.writerow([c] + [f"{agg[m]['per_class'][c][0]:.4f}" for m in agg] + [f"{agg[m]['per_class'][c][1]:.4f}" for m in agg])
    print("\n".join(md))
    return agg


def fig_per_class(agg, stats, out: Path) -> None:
    order = np.argsort(stats["class_pixels"])[::-1]                    # most frequent class on top
    names = [CLASS_NAMES[i] for i in order]
    fig, ax = plt.subplots(figsize=(6.8, 6.2))
    y = np.arange(len(names))
    offsets = np.linspace(-0.22, 0.22, len(agg)) if len(agg) > 1 else [0.0]
    for off, (model, a) in zip(offsets, agg.items()):
        means = np.array([a["per_class"][n][0] for n in names]) * 100
        stds = np.array([a["per_class"][n][1] for n in names]) * 100
        ax.errorbar(means, y + off, xerr=stds, fmt="o", ms=6, color=model_color(model), ecolor=model_color(model),
                    elinewidth=1, capsize=0, label=f"{model_label(model)} — mIoU {a['mIoU'][0] * 100:.1f}")
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("val IoU (%)")
    ax.set_title("Per-class IoU (classes ordered by training-pixel frequency)", loc="left")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.03), ncol=1, fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_per_class_iou.png")
    plt.close(fig)


def fig_curves(groups, out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for model, dirs in groups.items():
        c = model_color(model)
        for k, d in enumerate(dirs):
            rows = [r for r in read_csv(d / "log.csv") if r.get("tune_mIoU")]
            if not rows:
                continue
            ep = np.array([int(r["epoch"]) for r in rows])
            miou = np.array([float(r["tune_mIoU"]) for r in rows]) * 100
            all_rows = read_csv(d / "log.csv")
            cum = np.cumsum([float(r["epoch_time_s"]) for r in all_rows]) / 60
            cum_at = cum[ep - 1]
            loss = [float(r["train_loss"]) for r in all_rows]
            lab = model_label(model) if k == 0 else None
            axes[0].plot(ep, miou, color=c, lw=1.5, alpha=0.9, label=lab)
            axes[1].plot(cum_at, miou, color=c, lw=1.5, alpha=0.9, label=lab)
            axes[2].plot(range(1, len(loss) + 1), loss, color=c, lw=1.5, alpha=0.9, label=lab)
    for ax, (xl, yl, t) in zip(axes, [("epoch", "tune mIoU (%)", "Tune mIoU vs epoch"),
                                      ("training time (min, GPU wall-clock)", "tune mIoU (%)", "Tune mIoU vs time"),
                                      ("epoch", "train loss (CE + 0.5·Dice)", "Training loss")]):
        ax.set_xlabel(xl), ax.set_ylabel(yl), ax.set_title(t, loc="left")
    axes[0].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "fig_training_curves.png")
    plt.close(fig)


def fig_speed(agg, out: Path) -> None:
    pts = [(m, a) for m, a in agg.items() if not np.isnan(a["lat1"][0])]
    if not pts:
        return
    fig, ax = plt.subplots(figsize=(5.2, 3.8))
    for m, a in pts:
        ax.errorbar(a["lat1"][0], a["mIoU"][0] * 100, yerr=a["mIoU"][1] * 100, fmt="o", ms=9,
                    color=model_color(m), label=model_label(m))
        ax.annotate(f"{model_label(m).split(' (')[0]}\n{a['params'] / 1e6:.1f}M params, {a['gmacs'] or 0:.1f} GMACs",
                    (a["lat1"][0], a["mIoU"][0] * 100), textcoords="offset points", xytext=(10, -4), fontsize=7.5)
    ax.set_xlabel("latency, batch 1 (ms) — lower is better")
    ax.set_ylabel("val mIoU (%)")
    ax.set_title("Accuracy vs inference speed", loc="left")
    ax.set_xlim(left=0)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "fig_speed_accuracy.png")
    plt.close(fig)


def fig_confusion(groups, out: Path) -> None:
    for model, dirs in groups.items():
        cms = [np.load(d / "confusion_val.npy") for d in dirs if (d / "confusion_val.npy").exists()]
        if not cms:
            continue
        cm = np.sum(cms, axis=0).astype(np.float64)
        cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(cm * 100, cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks(range(19), CLASS_NAMES, rotation=90, fontsize=7)
        ax.set_yticks(range(19), CLASS_NAMES, fontsize=7)
        ax.set_xlabel("predicted"), ax.set_ylabel("ground truth"), ax.grid(False)
        ax.set_title(f"{model_label(model)} — confusion (% of ground-truth pixels)", loc="left")
        fig.colorbar(im, ax=ax, fraction=0.04)
        fig.tight_layout()
        fig.savefig(out / f"fig_confusion_{model}.png")
        plt.close(fig)


def fig_qualitative(groups, names: list[str], out: Path, device) -> None:
    cfg = load_config(next(iter(groups.values()))[0] / "config.yaml")
    ds = CityscapesPairs(resolve_path(cfg["data"]["cache_dir"]), "val", resolve_path(cfg["data"]["splits_dir"]))
    idx = [ds.names.index(n) for n in names] if names else list(np.linspace(0, len(ds) - 1, 6).astype(int))
    imgs = torch.stack([ds[i][0] for i in idx])
    cols = [("photo", [ds.raw_image(i) for i in idx]), ("ground truth", [colorize(ds[i][1].numpy()) for i in idx])]
    for model, dirs in groups.items():
        net, _, norm, dev = load_run(dirs[0], "best", device)        # first seed of each model
        pred = predict(net, imgs, norm, dev).cpu().numpy()
        cols.append((model_label(model), [colorize(p) for p in pred]))
        del net
    fig, axes = plt.subplots(len(idx), len(cols), figsize=(3.0 * len(cols), 1.25 * len(idx) + 0.9), squeeze=False)
    for c, (title, ims) in enumerate(cols):
        for r, im in enumerate(ims):
            ax = axes[r, c]
            ax.imshow(im, interpolation="nearest")
            ax.set_xticks([]), ax.set_yticks([]), ax.grid(False)
            if r == 0:
                ax.set_title(title, fontsize=8.5)
            if c == 0:
                ax.set_ylabel(ds.names[idx[r]].replace(".png", ""), fontsize=7)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    add_class_legend(fig, y=0.065)
    fig.savefig(out / "fig_qualitative.png")
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="*", default=None)
    ap.add_argument("--out", default="results")
    ap.add_argument("--qual-images", nargs="*", default=None, help="val file names, e.g. val1.png val42.png")
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    groups = find_runs(args.runs)
    if not groups:
        sys.exit("no evaluated runs found")
    out = resolve_path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    setup_style()
    first_run = next(iter(groups.values()))[0]
    meta = read_json(first_run / "meta.json")
    stats = read_json(resolve_path(load_config(first_run / "config.yaml")["data"]["cache_dir"]) / "stats.json")
    agg = summary_tables(groups, out)
    fig_per_class(agg, stats, out)
    fig_curves(groups, out)
    fig_speed(agg, out)
    fig_confusion(groups, out)
    fig_qualitative(groups, args.qual_images, out, args.device)
    print(f"\nwrote tables and figures to {out} (git commit of first run: {meta.get('git_commit')})")


if __name__ == "__main__":
    main()
