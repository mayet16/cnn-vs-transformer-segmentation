"""Evaluation + speed benchmark (DECISIONS.md, points 5 and 8).

    python -m src.evaluate --run runs/unet_s42 --split val --benchmark
    python -m src.evaluate --run runs/segformer_s42 --split tune

Writes into the run directory:
    eval_<split>.json        mIoU, pixel acc, per-class IoU, category / small-object mIoU
    confusion_<split>.npy    19x19 confusion matrix (rows = ground truth)
    speed.json               params, GFLOPs, latency (bs 1) and throughput (bs 8)

The official val split is the TEST set: evaluate it once per final model, never to choose
hyper-parameters or checkpoints (use --split tune for that).
"""
from __future__ import annotations

import argparse
import contextlib
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import CityscapesPairs
from src.data.labels import IGNORE_INDEX, NUM_CLASSES
from src.data.transforms import Normalize
from src.metrics import SegMetrics
from src.models import build_model
from src.utils import (amp_dtype, count_params, fmt, load_checkpoint, load_config, pick_device,
                       read_json, resolve_path, write_json)


def autocast(device: torch.device, dtype: torch.dtype | None):
    if dtype is None:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


@torch.no_grad()
def run_eval(model, loader, normalize, device, dtype=None, return_cm=False):
    model.eval()
    meter = SegMetrics(NUM_CLASSES, IGNORE_INDEX, device=device)
    for img, label in loader:
        img = normalize(img.to(device, non_blocking=True))
        with autocast(device, dtype):
            logits = model(img)
        meter.update(logits.float(), label.to(device, non_blocking=True))
    out = meter.compute()
    return (out, meter.cm.cpu().numpy()) if return_cm else out


def load_run(run_dir: str | Path, ckpt: str = "best", device=None):
    """Rebuild a trained model from its run directory. Returns (model, cfg, normalize, device)."""
    run_dir = resolve_path(run_dir)
    device = pick_device(device)
    cfg = load_config(run_dir / "config.yaml")
    model = build_model(cfg).to(device)
    path = Path(ckpt) if ckpt not in ("best", "last") else run_dir / f"{ckpt}.pt"
    state = load_checkpoint(path, map_location=device)
    model.load_state_dict(state["model"])
    model.eval()
    stats = read_json(resolve_path(cfg["data"]["cache_dir"]) / "stats.json")
    normalize = Normalize(stats["mean"], stats["std"]).to(device)
    return model, cfg, normalize, device


@torch.no_grad()
def predict(model, img01: torch.Tensor, normalize, device, dtype=None) -> torch.Tensor:
    """img01: float [B,3,H,W] in [0,1] -> long [B,H,W] class ids."""
    with autocast(device, dtype):
        logits = model(normalize(img01.to(device)))
    return logits.float().argmax(1)


def count_gflops(model, shape) -> float | None:
    """GMACs of one forward pass (the usual "FLOPs" of papers); None if PyTorch cannot count them."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
        x = torch.zeros(shape, device=next(model.parameters()).device)
        counter = FlopCounterMode(display=False)
        with counter, torch.no_grad():
            model(x)
        return counter.get_total_flops() / 1e9 / 2
    except Exception as e:  # noqa: BLE001 - a missing FLOP count must never abort an evaluation
        print(f"warning: FLOP counting failed ({type(e).__name__}: {e})")
        return None


@torch.no_grad()
def benchmark(model, input_hw=(96, 256), batch_sizes=(1, 8), warmup: int = 10, iters: int = 100,
              device=None, dtype=None) -> dict:
    """Shared protocol: same GPU, eval mode, 10 warm-up passes, CUDA-synchronised mean of 100 runs."""
    device = device or next(model.parameters()).device
    model.eval()
    res = {"device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
           "dtype": str(dtype).replace("torch.", "") if dtype else "float32",
           "input": list(input_hw), "warmup": warmup, "iters": iters}
    for bs in batch_sizes:
        x = torch.randn(bs, 3, *input_hw, device=device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        times = []
        for i in range(warmup + iters):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            with autocast(device, dtype):
                model(x)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            if i >= warmup:
                times.append(time.perf_counter() - t0)
        t = np.array(times) * 1000
        res[f"bs{bs}"] = {
            "latency_ms_mean": float(t.mean()), "latency_ms_std": float(t.std()),
            "latency_ms_p50": float(np.median(t)), "images_per_s": float(bs * 1000 / t.mean()),
            "peak_mem_mb": (torch.cuda.max_memory_allocated(device) / 2**20) if device.type == "cuda" else None,
        }
    return res


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="run directory, e.g. runs/unet_s42")
    ap.add_argument("--ckpt", default="best", help="best | last | path to a .pt file")
    ap.add_argument("--split", default="val", choices=["val", "tune"])
    ap.add_argument("--benchmark", action="store_true", help="also measure speed (GPU recommended)")
    ap.add_argument("--bench-amp", default="off", help="dtype for the speed test: off | fp16 | bf16")
    ap.add_argument("--bench-warmup", type=int, default=10)
    ap.add_argument("--bench-iters", type=int, default=100)
    ap.add_argument("--device", default=None)
    args = ap.parse_args(argv)

    model, cfg, normalize, device = load_run(args.run, args.ckpt, args.device)
    run_dir = resolve_path(args.run)
    dtype = amp_dtype(cfg["train"].get("amp", "off"), device)

    ds = CityscapesPairs(resolve_path(cfg["data"]["cache_dir"]), args.split, resolve_path(cfg["data"]["splits_dir"]))
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0, pin_memory=device.type == "cuda")
    t0 = time.perf_counter()
    metrics, cm = run_eval(model, loader, normalize, device, dtype, return_cm=True)
    metrics.update({"split": args.split, "num_images": len(ds), "checkpoint": args.ckpt,
                    "model": cfg["model"]["name"], "seed": cfg["seed"], "params": count_params(model),
                    "eval_seconds": time.perf_counter() - t0})
    write_json(run_dir / f"eval_{args.split}.json", metrics)
    np.save(run_dir / f"confusion_{args.split}.npy", cm)
    print(f"[{args.split}] mIoU {fmt(metrics['mIoU'])} | pixel acc {fmt(metrics['pixel_acc'])} | "
          f"small-object mIoU {fmt(metrics['small_mIoU'])} | category mIoU {fmt(metrics['category_mIoU'])}")
    for name, v in metrics["per_class_iou"].items():
        print(f"    {name:14s} {fmt(v, '.3f')}")

    if args.benchmark:
        hw = (cfg["data"]["height"], cfg["data"]["width"])
        speed = benchmark(model, hw, warmup=args.bench_warmup, iters=args.bench_iters, device=device,
                          dtype=amp_dtype(args.bench_amp, device))
        speed["params"] = count_params(model)
        speed["gmacs"] = count_gflops(model, (1, 3, *hw))
        write_json(run_dir / "speed.json", speed)
        print(f"[speed] {speed['device']} {speed['dtype']}: bs1 {speed['bs1']['latency_ms_mean']:.2f} ms, "
              f"bs8 {speed['bs8']['images_per_s']:.0f} img/s, {fmt(speed['gmacs'], '.2f')} GMACs")
    return metrics


if __name__ == "__main__":
    main()
