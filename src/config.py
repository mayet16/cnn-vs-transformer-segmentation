"""YAML config loading with `_base_` inheritance and `key.sub=value` CLI overrides (torch-free)."""
from __future__ import annotations

import copy
import os
import re
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

# Final runs are named runs/<model>_s<seed> (e.g. unet_s42). Sweeps (sweep_*), overfit checks
# (overfit10_*) and ad-hoc runs (--name anything_else) never match, so they never enter the report.
_FINAL_RUN = re.compile(r"[a-z]+_s\d+")


def is_final_run(name: str) -> bool:
    return _FINAL_RUN.fullmatch(name) is not None


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _load_yaml_with_base(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    base = cfg.pop("_base_", None)
    if base:
        cfg = _deep_merge(_load_yaml_with_base((path.parent / base).resolve()), cfg)
    return cfg


def _set_dotted(cfg: dict, key: str, value) -> None:
    node = cfg
    parts = key.split(".")
    for p in parts[:-1]:
        node = node.setdefault(p, {})
    node[parts[-1]] = value


def parse_value(text: str):
    """YAML-parse a CLI value. PyYAML reads '6e-4' (no dot) as a string, so retry as a number."""
    v = yaml.safe_load(text)
    if isinstance(v, str):
        for cast in (int, float):
            try:
                return cast(v)
            except ValueError:
                pass
    return v


def load_config(path: str | os.PathLike, overrides: list[str] | None = None) -> dict:
    """Load a YAML config (following `_base_`) and apply `key.sub=value` overrides."""
    cfg = _load_yaml_with_base(resolve_path(path))
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must look like key=value, got {item!r}")
        k, v = item.split("=", 1)
        _set_dotted(cfg, k.strip(), parse_value(v))
    return cfg


def resolve_path(p: str | os.PathLike) -> Path:
    """Relative paths (in configs and CLI args) are relative to the repository root."""
    p = Path(p)
    return p if p.is_absolute() else (REPO_ROOT / p).resolve()
