"""Run the full POC (or selected experiments) and write summaries.

Examples:
  python -m src.run_all --config configs/default.json
  python -m src.run_all --config configs/smoke.json --output-dir results/smoke --force
  python -m src.run_all --config configs/default.json --only geometry,coloring
"""

from __future__ import annotations

import argparse
import time

from .config import clone_config, load_config, resolve_output_dir
from .exp_coloring import run_coloring_experiment
from .exp_diversity import run_diversity_experiment
from .exp_geometry import run_geometry_experiment
from .summarize import summarize_output_dir
from .utils import fmt_seconds, resolve_device, save_json, set_seed

ALL_EXPERIMENTS = ("geometry", "coloring", "diversity")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Run the looped-latent reasoning POC.")
    p.add_argument("--config", default="configs/default.json", help="Path to config JSON")
    p.add_argument(
        "--only",
        default=None,
        help="Comma-separated subset of experiments: geometry,coloring,diversity. "
        "Diversity requires coloring checkpoints, so coloring is run first if needed.",
    )
    p.add_argument("--output-dir", default=None, help="Override config output_dir (e.g. results/smoke)")
    p.add_argument("--device", default=None, choices=["auto", "cpu", "cuda"], help="Override config device")
    p.add_argument("--force", action="store_true", help="Recompute and overwrite existing condition artifacts")
    return p


def _parse_only(only: str | None) -> list[str]:
    if not only:
        return list(ALL_EXPERIMENTS)
    items = [x.strip().lower() for x in only.split(",") if x.strip()]
    bad = [x for x in items if x not in ALL_EXPERIMENTS]
    if bad:
        raise SystemExit(f"Unknown experiments in --only: {bad}; choose from {ALL_EXPERIMENTS}")
    # preserve canonical order and deduplicate
    selected = [x for x in ALL_EXPERIMENTS if x in set(items)]
    if "diversity" in selected and "coloring" not in selected:
        selected.insert(selected.index("diversity"), "coloring")
    return selected


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config)
    out_dir = resolve_output_dir(cfg, args.output_dir)
    eff = clone_config(cfg)
    eff["output_dir"] = str(out_dir)
    requested_device = args.device if args.device is not None else cfg.get("device", "auto")
    device, dev_info = resolve_device(requested_device, float(cfg.get("cuda_min_free_gb", 2.0)))
    set_seed(int(cfg["seed"]))
    selected = _parse_only(args.only)

    print(f"[run_all] config={args.config} name={cfg.get('name')} seed={cfg.get('seed')}", flush=True)
    print(f"[run_all] output={out_dir}", flush=True)
    print(
        f"[run_all] device={device} requested={dev_info['requested']} reason={dev_info['reason']} "
        f"cuda_free_gb={dev_info.get('cuda_free_gb')}",
        flush=True,
    )
    print(f"[run_all] experiments={selected} force={args.force}", flush=True)
    save_json(
        out_dir / "run_meta.json",
        {
            "config_path": cfg.get("_config_path"),
            "experiments": selected,
            "force": bool(args.force),
            "device_info": dev_info,
            "resolved_device": str(device),
        },
    )

    t_all = time.perf_counter()
    timings: dict[str, float] = {}
    try:
        if "geometry" in selected:
            t0 = time.perf_counter()
            run_geometry_experiment(cfg, out_dir=out_dir, device=device, force=args.force)
            timings["geometry"] = time.perf_counter() - t0
            print(f"[run_all] geometry finished in {fmt_seconds(timings['geometry'])}", flush=True)
        if "coloring" in selected:
            t0 = time.perf_counter()
            run_coloring_experiment(cfg, out_dir=out_dir, device=device, force=args.force)
            timings["coloring"] = time.perf_counter() - t0
            print(f"[run_all] coloring finished in {fmt_seconds(timings['coloring'])}", flush=True)
        if "diversity" in selected:
            t0 = time.perf_counter()
            run_diversity_experiment(cfg, out_dir=out_dir, device=device, force=args.force)
            timings["diversity"] = time.perf_counter() - t0
            print(f"[run_all] diversity finished in {fmt_seconds(timings['diversity'])}", flush=True)
    except KeyboardInterrupt:
        print("[run_all] interrupted; completed per-condition artifacts are saved and can be resumed by rerunning.", flush=True)
        summarize_output_dir(eff, out_dir=out_dir)
        return 130

    total = time.perf_counter() - t_all
    save_json(out_dir / "run_timings.json", {"timings_seconds": timings, "total_seconds": total})
    summarize_output_dir(eff, out_dir=out_dir)
    print(f"[run_all] ALL DONE in {fmt_seconds(total)}; see {out_dir / 'summary.md'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
