"""Run one experiment from a config and refresh summary files.

Examples:
  python -m src.run_experiment --config configs/default.json --experiment geometry
  python -m src.run_experiment --config configs/smoke.json --experiment diversity --output-dir results/smoke
"""

from __future__ import annotations

import argparse
import time

from .config import clone_config, load_config, resolve_output_dir
from .exp_coloring import run_coloring_experiment
from .exp_diversity import run_diversity_experiment
from .exp_geometry import run_geometry_experiment
from .summarize import summarize_output_dir
from .utils import fmt_seconds, resolve_device, set_seed


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run one looped-latent POC experiment.")
    p.add_argument("--config", required=True, help="Path to config JSON")
    p.add_argument("--experiment", required=True, choices=["geometry", "coloring", "diversity"])
    p.add_argument("--output-dir", default=None, help="Override config output_dir")
    p.add_argument("--device", default=None, choices=["auto", "cpu", "cuda"], help="Override config device")
    p.add_argument("--force", action="store_true", help="Recompute and overwrite existing condition artifacts")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    out_dir = resolve_output_dir(cfg, args.output_dir)
    eff = clone_config(cfg)
    eff["output_dir"] = str(out_dir)
    requested_device = args.device if args.device is not None else cfg.get("device", "auto")
    device, dev_info = resolve_device(requested_device, float(cfg.get("cuda_min_free_gb", 2.0)))
    set_seed(int(cfg["seed"]))
    print(f"[run] config={args.config} experiment={args.experiment} output={out_dir}", flush=True)
    print(f"[run] device={device} ({dev_info.get('reason')})", flush=True)
    t0 = time.perf_counter()
    if args.experiment == "geometry":
        run_geometry_experiment(cfg, out_dir=out_dir, device=device, force=args.force)
    elif args.experiment == "coloring":
        run_coloring_experiment(cfg, out_dir=out_dir, device=device, force=args.force)
    else:
        run_coloring_experiment(cfg, out_dir=out_dir, device=device, force=False)
        run_diversity_experiment(cfg, out_dir=out_dir, device=device, force=args.force)
    summarize_output_dir(eff, out_dir=out_dir)
    print(f"[run] finished in {fmt_seconds(time.perf_counter() - t0)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
