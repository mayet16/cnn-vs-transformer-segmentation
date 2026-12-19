"""Experiment runbook for the GPU machine (cross-platform). Run from the repository root.

    python scripts/run_experiments.py sanity        # data cache, unit tests, overfit-10 check per model
    python scripts/run_experiments.py sweep         # LR sweep on the tune split (100-epoch runs)
    python scripts/run_experiments.py sweep-report  # best LR per model -> copy into configs/<model>.yaml
    python scripts/run_experiments.py final         # 300-epoch runs: U-Net & SegFormer x 3 seeds, ViT x 1 seed
    python scripts/run_experiments.py eval          # val metrics + speed benchmark, then tables & figures

Every stage is idempotent: finished runs (summary.json present) are skipped and interrupted
runs (last.pt present) are resumed, so after a crash just re-run the same command.
Add --dry-run to print the commands without running them.
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PY = sys.executable
sys.path.insert(0, str(REPO))
from src.config import is_final_run  # noqa: E402  (torch-free)

SWEEP_LRS = {"unet": ["3e-4", "1e-3", "2e-3"], "segformer": ["3e-4", "6e-4", "1e-3"], "vit": ["2e-4", "5e-4", "1e-3"]}
SWEEP_EPOCHS = 100
MAIN_MODELS = ["unet", "segformer"]           # 3 seeds each
ABLATION_MODELS = ["vit"]                     # 1 seed (add more if time allows)


def sh(cmd: list[str], dry: bool) -> None:
    print(">>", " ".join(cmd), flush=True)
    if not dry:
        subprocess.run(cmd, cwd=REPO, check=True)


def train(config: str, name: str, overrides: list[str], dry: bool, extra: list[str] | None = None) -> None:
    run = REPO / "runs" / name
    if (run / "summary.json").exists():
        print(f"-- {name}: finished, skipping")
        return
    cmd = [PY, "-m", "src.train", "--config", config, "--name", name] + (extra or [])
    if (run / "last.pt").exists():
        cmd.append("--resume")
    if overrides:
        cmd += ["--set", *overrides]
    sh(cmd, dry)


def stage_sanity(a) -> None:
    if not (REPO / "cache" / "stats.json").exists():
        sh([PY, "scripts/prepare_data.py"], a.dry_run)
    sh([PY, "-m", "pytest", "-q", "tests"], a.dry_run)
    for m in MAIN_MODELS + ABLATION_MODELS:
        train(f"configs/{m}.yaml", f"overfit10_{m}", [], a.dry_run, extra=["--overfit", "10"])
    if not a.dry_run:
        print("\noverfit-10 check (pass = best pixel accuracy >= 0.95 on the 10 training images):")
        for m in MAIN_MODELS + ABLATION_MODELS:
            with open(REPO / "runs" / f"overfit10_{m}" / "log.csv", newline="", encoding="utf-8") as f:
                acc = max((float(r["tune_pixel_acc"]) for r in csv.DictReader(f) if r["tune_pixel_acc"]), default=0.0)
            print(f"  {m:10s} pixel acc {acc:.3f}  {'PASS' if acc >= 0.95 else 'FAIL - debug before long runs'}")


def stage_sweep(a) -> None:
    for m, lrs in SWEEP_LRS.items():
        for lr in lrs:
            train(f"configs/{m}.yaml", f"sweep_{m}_lr{lr}", [f"optim.lr={lr}", f"train.epochs={SWEEP_EPOCHS}"], a.dry_run)
    stage_sweep_report(a)


def stage_sweep_report(a) -> None:
    print(f"\nLR sweep ({SWEEP_EPOCHS} epochs, best tune mIoU):")
    for m, lrs in SWEEP_LRS.items():
        res = []
        for lr in lrs:
            f = REPO / "runs" / f"sweep_{m}_lr{lr}" / "summary.json"
            if f.exists():
                res.append((json.loads(f.read_text())["best_tune_mIoU"], lr))
                print(f"  {m:10s} lr {lr:>6s}: {res[-1][0]:.4f}")
        if res:
            best = max(res)
            edge = " (best LR is at the edge of the grid: extend the sweep)" if best[1] in (lrs[0], lrs[-1]) else ""
            print(f"  -> set `optim.lr: {float(best[1]):.1e}` in configs/{m}.yaml and commit{edge}")


def stage_final(a) -> None:
    for seed in a.seeds:
        for m in MAIN_MODELS:
            train(f"configs/{m}.yaml", f"{m}_s{seed}", [f"seed={seed}"], a.dry_run)
    for m in ABLATION_MODELS:
        train(f"configs/{m}.yaml", f"{m}_s{a.seeds[0]}", [f"seed={a.seeds[0]}"], a.dry_run)


def stage_eval(a) -> None:
    runs = sorted(p for p in (REPO / "runs").glob("*")
                  if p.is_dir() and is_final_run(p.name) and (p / "summary.json").exists())
    for r in runs:
        if (r / "eval_val.json").exists() and (r / "speed.json").exists():
            print(f"-- {r.name}: already evaluated")
            continue
        sh([PY, "-m", "src.evaluate", "--run", f"runs/{r.name}", "--split", "val", "--benchmark"], a.dry_run)
    sh([PY, "scripts/compare.py"], a.dry_run)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["sanity", "sweep", "sweep-report", "final", "eval"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 1, 2])
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    {"sanity": stage_sanity, "sweep": stage_sweep, "sweep-report": stage_sweep_report,
     "final": stage_final, "eval": stage_eval}[a.stage](a)


if __name__ == "__main__":
    main()
