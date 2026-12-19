"""ONE training loop for every model (DECISIONS.md, point 4).

    python -m src.train --config configs/unet.yaml
    python -m src.train --config configs/segformer.yaml --set seed=1 optim.lr=1e-3 --name segformer_lr1e-3
    python -m src.train --config configs/unet.yaml --resume            # continue runs/<name>/last.pt
    python -m src.train --config configs/vit.yaml --overfit 10         # sanity check: should reach ~100% pixel acc

Per run directory (runs/<name>/):
    config.yaml   fully resolved config        meta.json   git commit, env, params, command
    log.csv       one row per epoch            last.pt     full state (resume)
    best.pt       best tune-split mIoU         summary.json
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader, Subset

from src.data.dataset import CityscapesPairs
from src.data.labels import IGNORE_INDEX, NUM_CLASSES
from src.data.transforms import GpuAugment, Normalize
from src.evaluate import autocast, run_eval
from src.losses import SegLoss, class_weights_from_counts
from src.models import build_model
from src.utils import (CSVLogger, amp_dtype, count_params, env_info, fmt, git_commit, load_checkpoint,
                       load_config, pick_device, read_csv, read_json, resolve_path, rng_state,
                       save_checkpoint, seed_everything, set_rng_state, write_json)

LOG_FIELDS = ["epoch", "lr", "train_loss", "train_ce", "train_dice", "tune_mIoU", "tune_pixel_acc",
              "tune_small_mIoU", "epoch_time_s", "eval_time_s", "train_img_per_s", "max_mem_mb", "skipped_steps"]
MAX_SKIPPED_STEPS = 10


def _check_skipped(skipped: int) -> None:
    if skipped > MAX_SKIPPED_STEPS:
        sys.exit(f"more than {MAX_SKIPPED_STEPS} non-finite losses/gradients in one epoch: "
                 "lower the LR, or set train.amp=bf16/off")


def build_optimizer(model: torch.nn.Module, o: dict) -> torch.optim.Optimizer:
    """AdamW; no weight decay on norms, biases and positional embeddings."""
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim <= 1 or "pos_embed" in n else decay).append(p)
    groups = [{"params": decay, "weight_decay": float(o["weight_decay"])},
              {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=float(o["lr"]), betas=tuple(float(b) for b in o["betas"]))


def warmup_cosine(total_iters: int, warmup_iters: int, min_ratio: float):
    def fn(it: int) -> float:
        if it < warmup_iters:
            return (it + 1) / warmup_iters
        progress = min(1.0, (it - warmup_iters) / max(1, total_iters - warmup_iters))
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
    return fn


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    ap.add_argument("--name", default=None, help="run name (default: <model>_s<seed>)")
    ap.add_argument("--resume", action="store_true", help="continue from runs/<name>/last.pt")
    ap.add_argument("--overfit", type=int, default=0, metavar="N",
                    help="sanity check: train and evaluate on the same N images, no augmentation")
    ap.add_argument("--max-iters", type=int, default=0, help="cap iterations per epoch (smoke tests)")
    ap.add_argument("--device", default=None)
    return ap.parse_args(argv)


def main(argv=None) -> dict:
    args = parse_args(argv)
    cfg = load_config(args.config, args.set)
    if args.overfit:
        cfg["augment"] = {}
        cfg["train"].update(epochs=cfg["train"].get("overfit_epochs", 500), eval_every=25,
                            batch_size=min(cfg["train"]["batch_size"], args.overfit))
        cfg["sched"]["warmup_epochs"] = 5
    name = args.name or (f"overfit{args.overfit}_" if args.overfit else "") + f"{cfg['model']['name']}_s{cfg['seed']}"
    run_dir = resolve_path(cfg["train"]["out_dir"]) / name
    if args.resume:
        if not (run_dir / "last.pt").exists():
            sys.exit(f"nothing to resume: {run_dir / 'last.pt'} does not exist")
        # The run's own record wins over the (possibly edited) YAML file; --set still applies on top
        # (e.g. train.epochs=400 to extend a run). config.yaml is rewritten below.
        cfg = load_config(run_dir / "config.yaml", args.set)
        print(f"resuming with {run_dir / 'config.yaml'} (+ --set overrides); {args.config} is ignored")
    elif (run_dir / "last.pt").exists() or (run_dir / "summary.json").exists():
        sys.exit(f"{run_dir} already holds a run: pass --resume to continue it or --name for a new run")
    else:  # at most leftovers of a run that died before its first checkpoint: start clean
        for stale in ("log.csv", "best.pt"):
            (run_dir / stale).unlink(missing_ok=True)
    run_dir.mkdir(parents=True, exist_ok=True)

    seed_everything(cfg["seed"])
    device = pick_device(args.device)
    torch.backends.cudnn.benchmark = True
    dtype = amp_dtype(cfg["train"]["amp"], device)

    # ---------------------------------------------------------------- data
    d = cfg["data"]
    cache, splits = resolve_path(d["cache_dir"]), resolve_path(d["splits_dir"])
    stats = read_json(cache / "stats.json")
    train_ds = CityscapesPairs(cache, "train", splits)
    tune_ds = CityscapesPairs(cache, "tune", splits)
    if args.overfit:
        train_ds = tune_ds = Subset(train_ds, range(args.overfit))
    g = torch.Generator().manual_seed(cfg["seed"])
    bs = cfg["train"]["batch_size"]
    loader_kw = dict(num_workers=d.get("num_workers", 0), pin_memory=device.type == "cuda",
                     persistent_workers=d.get("num_workers", 0) > 0)
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, drop_last=True, generator=g, **loader_kw)
    tune_loader = DataLoader(tune_ds, batch_size=32, shuffle=False, **loader_kw)
    augment = GpuAugment.from_config(cfg.get("augment") or {}, IGNORE_INDEX).to(device)
    normalize = Normalize(stats["mean"], stats["std"]).to(device)

    # ---------------------------------------------------------------- model / loss / optim
    model = build_model(cfg).to(device)
    if cfg["train"].get("channels_last"):
        model = model.to(memory_format=torch.channels_last)
    n_params = count_params(model)
    fwd = torch.compile(model) if cfg["train"].get("compile") else model

    L = cfg["loss"]
    weights = class_weights_from_counts(stats["class_pixels"], L["class_weighting"], L.get("max_class_weight", 10.0))
    criterion = SegLoss(NUM_CLASSES, weights, L["ignore_index"], L["ce_weight"], L["dice_weight"]).to(device)

    optimizer = build_optimizer(model, cfg["optim"])
    epochs = cfg["train"]["epochs"]
    iters_per_epoch = min(len(train_loader), args.max_iters) if args.max_iters else len(train_loader)
    total_iters = epochs * iters_per_epoch
    warmup_iters = min(total_iters, max(1, int(cfg["sched"]["warmup_epochs"] * iters_per_epoch)))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, warmup_cosine(total_iters, warmup_iters, float(cfg["sched"]["min_lr"]) / float(cfg["optim"]["lr"])))
    scaler = torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)

    # ---------------------------------------------------------------- bookkeeping / resume
    start_epoch, best = 1, {"tune_mIoU": -1.0, "epoch": 0}
    if args.resume:
        ck = load_checkpoint(run_dir / "last.pt", map_location=device)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        set_rng_state(ck["rng"])
        g.set_state(ck["loader_rng"])
        start_epoch, best = ck["epoch"] + 1, ck["best"]
        rows = [r for r in read_csv(run_dir / "log.csv") if int(r["epoch"]) <= ck["epoch"]]
        (run_dir / "log.csv").unlink()
        logger = CSVLogger(run_dir / "log.csv", LOG_FIELDS)
        for r in rows:
            logger.log(r)
        print(f"resumed {run_dir.name} at epoch {start_epoch} (best tune mIoU {best['tune_mIoU']:.4f})")
    else:
        logger = CSVLogger(run_dir / "log.csv", LOG_FIELDS)
        write_json(run_dir / "meta.json", {
            "name": name, "command": " ".join(sys.argv), "git_commit": git_commit(), "env": env_info(),
            "params": n_params, "class_weights": weights.tolist(), "train_images": len(train_ds),
            "tune_images": len(tune_ds), "iters_per_epoch": iters_per_epoch, "amp": str(dtype)})
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))   # always the config in force

    print(f"{name}: {cfg['model']['name']} {n_params / 1e6:.2f}M params | {len(train_ds)} train / "
          f"{len(tune_ds)} tune | {epochs} epochs x {iters_per_epoch} it | device {device} amp {dtype}")

    # ---------------------------------------------------------------- loop
    grad_clip = cfg["optim"].get("grad_clip") or 0.0
    log_every = cfg["train"].get("log_every", 50)
    train_t0 = time.perf_counter()
    for epoch in range(start_epoch, epochs + 1):
        model.train()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        sums = {"loss": 0.0, "ce": 0.0, "dice": 0.0}
        n, skipped = 0, 0
        for it, (img, label) in enumerate(train_loader):
            if it >= iters_per_epoch:
                break
            img = img.to(device, non_blocking=True)
            label = label.to(device, non_blocking=True)
            img, label = augment(img, label)
            img = normalize(img)
            if cfg["train"].get("channels_last"):
                img = img.contiguous(memory_format=torch.channels_last)
            with autocast(device, dtype):
                logits = fwd(img)
            loss, parts = criterion(logits, label)
            optimizer.zero_grad(set_to_none=True)
            if not torch.isfinite(loss):
                skipped += 1
                _check_skipped(skipped)
                scheduler.step()
                continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)                       # no-op when the scaler is disabled
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip if grad_clip > 0 else float("inf"))
            if scaler.is_enabled() or torch.isfinite(gnorm):
                scaler.step(optimizer)                       # fp16: the scaler itself skips inf/NaN steps
            else:                                            # bf16/fp32: never apply a non-finite update
                skipped += 1
                _check_skipped(skipped)
            scaler.update()
            scheduler.step()
            n += 1
            sums["loss"] += loss.item()
            for k in ("ce", "dice"):
                sums[k] += float(parts.get(k, 0.0))
            if log_every and (it + 1) % log_every == 0:
                print(f"  ep {epoch} it {it + 1}/{iters_per_epoch} loss {loss.item():.4f} "
                      f"lr {scheduler.get_last_lr()[0]:.2e}", flush=True)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        epoch_time = time.perf_counter() - t0

        row = {"epoch": epoch, "lr": scheduler.get_last_lr()[0], "epoch_time_s": round(epoch_time, 3),
               "skipped_steps": skipped,
               "train_img_per_s": round(n * bs / max(epoch_time, 1e-9), 1),
               "max_mem_mb": round(torch.cuda.max_memory_allocated(device) / 2**20, 1) if device.type == "cuda" else "",
               **{f"train_{k}": v / max(n, 1) for k, v in sums.items()}}
        if epoch % cfg["train"]["eval_every"] == 0 or epoch == epochs:
            t1 = time.perf_counter()
            m = run_eval(model, tune_loader, normalize, device, dtype)
            row.update(tune_mIoU=m["mIoU"], tune_pixel_acc=m["pixel_acc"], tune_small_mIoU=m["small_mIoU"],
                       eval_time_s=round(time.perf_counter() - t1, 3))
            if m["mIoU"] is not None and m["mIoU"] > best["tune_mIoU"]:
                best = {"tune_mIoU": m["mIoU"], "epoch": epoch, "tune_pixel_acc": m["pixel_acc"]}
                save_checkpoint(run_dir / "best.pt", model=model.state_dict(), epoch=epoch, metrics=m)
        logger.log(row)
        save_checkpoint(run_dir / "last.pt", model=model.state_dict(), optimizer=optimizer.state_dict(),
                        scheduler=scheduler.state_dict(), scaler=scaler.state_dict(), epoch=epoch,
                        best=best, rng=rng_state(), loader_rng=g.get_state())
        tune_txt = f" | tune mIoU {fmt(row['tune_mIoU'])} acc {fmt(row['tune_pixel_acc'])}" if "tune_mIoU" in row else ""
        print(f"[{name}] epoch {epoch}/{epochs} loss {row['train_loss']:.4f} | {epoch_time:.1f}s{tune_txt}", flush=True)

    rows = read_csv(run_dir / "log.csv")
    times = [float(r["epoch_time_s"]) for r in rows[1:]] or [float(r["epoch_time_s"]) for r in rows]
    summary = {"name": name, "model": cfg["model"]["name"], "seed": cfg["seed"], "params": n_params,
               "best_epoch": best["epoch"], "best_tune_mIoU": best["tune_mIoU"],
               "best_tune_pixel_acc": best.get("tune_pixel_acc"), "epochs": epochs,
               "mean_epoch_time_s": sum(times) / len(times),
               "total_train_time_s": sum(float(r["epoch_time_s"]) for r in rows),
               "wall_time_this_session_s": time.perf_counter() - train_t0}
    write_json(run_dir / "summary.json", summary)
    print(f"done: best tune mIoU {best['tune_mIoU']:.4f} at epoch {best['epoch']} -> {run_dir}")
    return summary


if __name__ == "__main__":
    main()
