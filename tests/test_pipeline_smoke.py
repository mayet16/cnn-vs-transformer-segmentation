"""End-to-end smoke test of train -> resume -> evaluate on a tiny SYNTHETIC cache (random arrays).

It checks that the code paths run and that checkpoints/logs are written; it does not train
anything meaningful and never touches the real dataset.
"""
import json

import numpy as np
import pytest
import torch

from src import train
from src.evaluate import benchmark, load_run, run_eval
from src.utils import read_csv


@pytest.fixture()
def fake_cache(tmp_path):
    rng = np.random.default_rng(0)
    n = 12
    names = [f"train{i}.png" for i in range(1, n + 1)]
    for split, k in (("train", n), ("val", 4)):
        np.save(tmp_path / f"{split}_images.npy", rng.integers(0, 256, (k, 96, 256, 3), dtype=np.uint8))
        lab = rng.integers(0, 19, (k, 96, 256)).astype(np.uint8)
        lab[:, :2] = 255
        np.save(tmp_path / f"{split}_labels.npy", lab)
        (tmp_path / f"{split}_names.json").write_text(json.dumps(names[:k] if split == "train" else
                                                                 [f"val{i}.png" for i in range(1, k + 1)]))
    splits = tmp_path / "splits"
    splits.mkdir()
    (splits / "train.txt").write_text("\n".join(names[:8]))
    (splits / "tune.txt").write_text("\n".join(names[8:]))
    (tmp_path / "stats.json").write_text(json.dumps({
        "mean": [0.3, 0.33, 0.29], "std": [0.2, 0.2, 0.2], "class_pixels": [1000 + 50 * i for i in range(19)]}))
    return tmp_path


@pytest.mark.parametrize("model", ["unet", "segformer", "vit"])
def test_train_resume_evaluate(fake_cache, model):
    common = ["--config", f"configs/{model}.yaml", "--device", "cpu", "--max-iters", "2", "--set",
              f"data.cache_dir={fake_cache.as_posix()}", f"data.splits_dir={(fake_cache / 'splits').as_posix()}",
              f"train.out_dir={(fake_cache / 'runs').as_posix()}", "train.batch_size=2", "train.log_every=0"]
    summary = train.main(common + ["train.epochs=2"])
    run = fake_cache / "runs" / f"{model}_s42"
    assert (run / "last.pt").exists() and (run / "best.pt").exists() and summary["epochs"] == 2

    with pytest.raises(SystemExit):                      # refuses to overwrite an existing run
        train.main(common + ["train.epochs=2"])

    train.main(common + ["train.epochs=3", "--resume"])
    rows = read_csv(run / "log.csv")
    assert [int(r["epoch"]) for r in rows] == [1, 2, 3]

    net, cfg, normalize, device = load_run(run, "best", "cpu")
    from src.data.dataset import CityscapesPairs
    ds = CityscapesPairs(fake_cache, "val", fake_cache / "splits")
    out = run_eval(net, torch.utils.data.DataLoader(ds, batch_size=2), normalize, device)
    assert 0.0 <= out["pixel_acc"] <= 1.0

    speed = benchmark(net, batch_sizes=(1,), warmup=1, iters=2, device=torch.device("cpu"))
    assert speed["bs1"]["latency_ms_mean"] > 0


def test_evaluate_compare_demo(fake_cache, tmp_path):
    import importlib.util
    from src import evaluate

    def load_script(name):
        spec = importlib.util.spec_from_file_location(name, f"scripts/{name}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    runs = []
    for model in ("unet", "segformer"):
        train.main(["--config", f"configs/{model}.yaml", "--device", "cpu", "--max-iters", "1", "--set",
                    f"data.cache_dir={fake_cache.as_posix()}", f"data.splits_dir={(fake_cache / 'splits').as_posix()}",
                    f"train.out_dir={(fake_cache / 'runs').as_posix()}", "train.batch_size=2", "train.epochs=1",
                    "train.log_every=0"])
        run = fake_cache / "runs" / f"{model}_s42"
        m = evaluate.main(["--run", str(run), "--split", "val", "--benchmark", "--device", "cpu",
                           "--bench-warmup", "1", "--bench-iters", "2"])
        assert (run / "eval_val.json").exists() and (run / "speed.json").exists() and m["split"] == "val"
        runs.append(str(run))

    out = tmp_path / "results"
    load_script("compare").main(["--runs", *runs, "--out", str(out), "--device", "cpu",
                                 "--qual-images", "val1.png", "val2.png"])
    for f in ("summary.md", "summary.csv", "per_class_iou.csv", "fig_per_class_iou.png", "fig_training_curves.png",
              "fig_speed_accuracy.png", "fig_qualitative.png", "fig_confusion_unet.png"):
        assert (out / f).exists(), f
    load_script("demo").main(["--runs", *runs, "--val", "val1.png", "--out", str(out / "demo.png"), "--device", "cpu"])
    assert (out / "demo.png").exists()


def _common(cache, config="configs/unet.yaml"):
    return ["--config", config, "--device", "cpu", "--max-iters", "1", "--set",
            f"data.cache_dir={cache.as_posix()}", f"data.splits_dir={(cache / 'splits').as_posix()}",
            f"train.out_dir={(cache / 'runs').as_posix()}", "train.batch_size=2", "train.log_every=0"]


def test_restart_after_crash_before_first_checkpoint_starts_clean(fake_cache):
    run = fake_cache / "runs" / "unet_s42"
    train.main(_common(fake_cache) + ["train.epochs=2"])
    (run / "last.pt").unlink()                     # simulate: died before any checkpoint was written
    (run / "summary.json").unlink()
    train.main(_common(fake_cache) + ["train.epochs=2"])
    assert [int(r["epoch"]) for r in read_csv(run / "log.csv")] == [1, 2]   # no duplicated epochs


def test_finished_run_is_never_overwritten(fake_cache):
    run = fake_cache / "runs" / "unet_s42"
    train.main(_common(fake_cache) + ["train.epochs=1"])
    (run / "last.pt").unlink()                     # e.g. deleted to save disk space
    with pytest.raises(SystemExit):
        train.main(_common(fake_cache) + ["train.epochs=1"])
    assert (run / "best.pt").exists() and (run / "summary.json").exists()


def test_resume_uses_the_runs_own_config(fake_cache, tmp_path):
    import yaml
    from src.config import load_config
    run = fake_cache / "runs" / "unet_s42"
    train.main(_common(fake_cache) + ["train.epochs=1"])
    edited = load_config("configs/unet.yaml")
    edited["optim"]["lr"] = 0.5                    # someone edits the YAML while the run is interrupted
    (tmp_path / "edited.yaml").write_text(yaml.safe_dump(edited))
    train.main(_common(fake_cache, str(tmp_path / "edited.yaml")) + ["train.epochs=2", "--resume"])
    saved = load_config(run / "config.yaml")
    assert saved["optim"]["lr"] == 1e-3            # the run kept its own LR ...
    assert saved["train"]["epochs"] == 2           # ... and records the --set override it now runs with
    assert [int(r["epoch"]) for r in read_csv(run / "log.csv")] == [1, 2]
