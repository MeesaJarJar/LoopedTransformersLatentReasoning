"""Scaling-suite config builder and CLI runner for Phase 2 (feasible, not run in pilot).

Reuses the data/training/evaluation sections of a base config (e.g. pilot.json
or full.json) and swaps in a scaling condition grid.

Examples:
    D:\\python312\\python.exe -m phase2.experiments.scaling --config phase2/configs/pilot.json --suite loops --output-dir results/phase2/scaling/loops
    D:\\python312\\python.exe -m phase2.experiments.scaling --config phase2/configs/full.json --suite combined --seeds 0
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any

from ..core.config import load_config, public_config, resolve_output_dir
from ..core.utils import REPO_ROOT, ensure_dir, fmt_seconds, save_json, load_json

SCALING_SUITES: dict[str, list[dict[str, Any]]] = {
    "loops": [
        {"id": "looped_r1", "arch": "looped", "n_layers": 1, "target": "direct", "seed_offset": 1},
        {"id": "looped_r2", "arch": "looped", "n_layers": 2, "target": "direct", "seed_offset": 2},
        {"id": "looped_r4", "arch": "looped", "n_layers": 4, "target": "direct", "seed_offset": 4},
        {"id": "looped_r8", "arch": "looped", "n_layers": 8, "target": "direct", "seed_offset": 8},
        {"id": "looped_r12", "arch": "looped", "n_layers": 12, "target": "direct", "seed_offset": 12},
        {"id": "std_c_r8", "arch": "standard", "n_layers": 8, "target": "direct", "seed_offset": 18},
    ],
    "width": [
        {"id": "looped_r8_d48", "arch": "looped", "n_layers": 8, "d_model": 48, "d_ff": 96, "target": "direct", "seed_offset": 21},
        {"id": "looped_r8_d64", "arch": "looped", "n_layers": 8, "d_model": 64, "d_ff": 128, "target": "direct", "seed_offset": 22},
        {"id": "looped_r8_d96", "arch": "looped", "n_layers": 8, "d_model": 96, "d_ff": 192, "target": "direct", "seed_offset": 23},
        {"id": "looped_r8_d128", "arch": "looped", "n_layers": 8, "d_model": 128, "d_ff": 256, "target": "direct", "seed_offset": 24},
        {"id": "std_c_r8_d64", "arch": "standard", "n_layers": 8, "d_model": 64, "d_ff": 128, "target": "direct", "seed_offset": 25},
    ],
    "combined": [
        {"id": "looped_r1", "arch": "looped", "n_layers": 1, "target": "direct", "seed_offset": 1},
        {"id": "looped_r2", "arch": "looped", "n_layers": 2, "target": "direct", "seed_offset": 2},
        {"id": "looped_r4", "arch": "looped", "n_layers": 4, "target": "direct", "seed_offset": 4},
        {"id": "looped_r8", "arch": "looped", "n_layers": 8, "target": "direct", "seed_offset": 8},
        {"id": "looped_r12", "arch": "looped", "n_layers": 12, "target": "direct", "seed_offset": 12},
        {"id": "std_c_r8", "arch": "standard", "n_layers": 8, "target": "direct", "seed_offset": 18},
        {"id": "looped_r8_d48", "arch": "looped", "n_layers": 8, "d_model": 48, "d_ff": 96, "target": "direct", "seed_offset": 21},
        {"id": "looped_r8_d96", "arch": "looped", "n_layers": 8, "d_model": 96, "d_ff": 192, "target": "direct", "seed_offset": 23},
        {"id": "looped_r8_d128", "arch": "looped", "n_layers": 8, "d_model": 128, "d_ff": 256, "target": "direct", "seed_offset": 24},
    ],
}


def build_scaling_config(base_cfg: dict[str, Any], suite: str = "combined", seeds: list[int] | None = None) -> dict[str, Any]:
    if suite not in SCALING_SUITES:
        raise ValueError(f"unknown scaling suite {suite!r}; choose from {sorted(SCALING_SUITES)}")
    cfg = copy.deepcopy({k: v for k, v in base_cfg.items() if not str(k).startswith("_")})
    cfg["name"] = f"scaling_{suite}"
    cfg["conditions"] = copy.deepcopy(SCALING_SUITES[suite])
    cfg["seeds"] = [int(s) for s in (seeds if seeds is not None else [int(cfg.get("seeds", [0])[0])])]
    cfg["output_dir"] = f"results/phase2/scaling/{suite}"
    diag = dict(cfg.get("diagnostics", {}))
    diag["enabled"] = False
    cfg["diagnostics"] = diag
    return cfg


def main(argv: list[str] | None = None) -> int:
    from .run_experiment import main as run_main

    p = argparse.ArgumentParser(description="Run a Phase 2 scaling suite derived from a base config.")
    p.add_argument("--config", required=True, help="Base config (data/training/evaluation sections are reused)")
    p.add_argument("--suite", default="combined", choices=sorted(SCALING_SUITES))
    p.add_argument("--output-dir", default=None)
    p.add_argument("--device", default=None, choices=["auto", "cpu", "cuda"])
    p.add_argument("--seeds", default=None, help="Comma-separated seed indices (default: first seed of base config)")
    p.add_argument("--force", action="store_true")
    p.add_argument("--only", default=None)
    args = p.parse_args(argv)
    base = load_config(args.config)
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()] if args.seeds else None
    cfg = build_scaling_config(base, suite=args.suite, seeds=seeds)
    out_dir = resolve_output_dir(cfg, args.output_dir)
    ensure_dir(out_dir)
    cfg_path = out_dir / "scaling_config.json"
    save_json(cfg_path, public_config(cfg))
    run_argv = ["--config", str(cfg_path), "--output-dir", str(out_dir), "--skip-diagnostics"]
    if args.device:
        run_argv += ["--device", args.device]
    if args.force:
        run_argv.append("--force")
    if args.only:
        run_argv += ["--only", args.only]
    return run_main(run_argv)


if __name__ == "__main__":
    raise SystemExit(main())
