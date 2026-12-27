"""Configuration loading and lightweight helpers."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]


def resolve_config_path(path: str | Path) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    candidate = REPO_ROOT / p
    if candidate.exists():
        return candidate
    return Path.cwd() / p


def load_config(path: str | Path) -> dict[str, Any]:
    cfg_path = resolve_config_path(path)
    with cfg_path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["_config_path"] = str(cfg_path.resolve())
    return cfg


def resolve_output_dir(cfg: dict[str, Any], override: str | Path | None = None) -> Path:
    raw = override if override is not None else cfg.get("output_dir", "results/default")
    p = Path(raw)
    if not p.is_absolute():
        p = REPO_ROOT / p
    return p


def clone_config(cfg: dict[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(cfg)


def public_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Copy suitable for JSON serialization (drops private keys)."""
    return {k: v for k, v in clone_config(cfg).items() if not k.startswith("_")}
