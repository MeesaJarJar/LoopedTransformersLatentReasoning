"""Configuration loading, condition expansion and run selection for Phase 2."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from .models import ModelSpec, build_model, count_parameters, find_param_matched_standard, spec_from_dict
from .utils import REPO_ROOT

DEFAULT_MODEL_CFG = {
    "d_model": 64,
    "n_heads": 4,
    "d_ff": 128,
    "dropout": 0.0,
    "max_seq_len": 48,
    "loop_enc_scale": 1.0,
}
DEFAULT_VOCAB_SIZE = 50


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
    raw = override if override is not None else cfg.get("output_dir", "results/phase2/iteration/pilot")
    p = Path(raw)
    if not p.is_absolute():
        p = REPO_ROOT / p
    return p


def clone_config(cfg: dict[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(cfg)


def public_config(cfg: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in clone_config(cfg).items() if not str(k).startswith("_")}


def _model_base(cfg: dict[str, Any]) -> dict[str, Any]:
    base = dict(DEFAULT_MODEL_CFG)
    base.update({k: v for k, v in cfg.get("model", {}).items()})
    return base


def _make_spec_dict(base: dict[str, Any], variant: str, n_layers: int) -> dict[str, Any]:
    spec = ModelSpec(
        task="pointer_chasing",
        variant=variant,
        vocab_size=DEFAULT_VOCAB_SIZE,
        max_seq_len=int(base["max_seq_len"]),
        d_model=int(base["d_model"]),
        n_heads=int(base["n_heads"]),
        d_ff=int(base["d_ff"]),
        n_layers=int(n_layers),
        dropout=float(base.get("dropout", 0.0)),
        loop_enc_scale=float(base.get("loop_enc_scale", 1.0)),
    )
    return spec.to_dict()


def expand_conditions(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Turn raw condition entries into full architecture specs and metadata."""
    base = _model_base(cfg)
    expanded: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, raw in enumerate(cfg.get("conditions", [])):
        cid = str(raw["id"])
        if cid in seen_ids:
            raise ValueError(f"duplicate condition id: {cid}")
        seen_ids.add(cid)
        arch = str(raw.get("arch", raw.get("variant", "looped"))).lower()
        target = str(raw.get("target", "direct")).lower()
        if target not in {"direct", "cot"}:
            raise ValueError(f"unknown training target {target!r} for condition {cid}")
        seed_offset = int(raw.get("seed_offset", idx + 1))
        cond_base = dict(base)
        for key in ("d_model", "d_ff", "n_heads", "dropout", "loop_enc_scale", "max_seq_len"):
            if key in raw and raw[key] is not None:
                cond_base[key] = raw[key]
        rec: dict[str, Any] = {
            "id": cid,
            "arch": arch,
            "target": target,
            "seed_offset": seed_offset,
            "n_layers": int(raw.get("n_layers", 8)),
            "hrt": None,
            "param_match": None,
            "aux": None,
            "training_mode": "default",
            "eval_mode": "fixed_t",
            "loop_sweep": None,
            "raw": copy.deepcopy(raw),
        }
        if arch == "looped":
            rec["variant"] = "looped"
            rec["spec_dict"] = _make_spec_dict(cond_base, "looped", int(rec["n_layers"]))
        elif arch == "standard":
            rec["variant"] = "standard"
            rec["spec_dict"] = _make_spec_dict(cond_base, "standard", int(rec["n_layers"]))
        elif arch == "hrt":
            if target != "direct":
                raise ValueError("hrt condition must use target='direct'")
            r_max = int(raw.get("r_train_max", raw.get("n_layers", 12)))
            if r_max < max(int(k) for k in cfg.get("data", {}).get("train_k", [1])):
                raise ValueError("hrt r_train_max must be >= max training k")
            rec["variant"] = "looped"
            rec["n_layers"] = r_max
            rec["hrt"] = {"r_train_max": r_max, "r_min": "k"}
            rec["training_mode"] = "hrt"
            rec["spec_dict"] = _make_spec_dict(cond_base, "looped", r_max)
        elif arch in {"looped_adaptive", "adaptive"}:
            if target != "direct":
                raise ValueError("looped_adaptive condition must use target='direct'")
            rec["arch"] = "looped_adaptive"
            rec["variant"] = "looped"
            rec["training_mode"] = "adaptive_k"
            rec["eval_mode"] = "adaptive_k"
            rec["spec_dict"] = _make_spec_dict(cond_base, "looped", int(rec["n_layers"]))
        elif arch in {"looped_aux", "looped_r8_aux"}:
            if target != "direct":
                raise ValueError("looped_aux condition must use target='direct'")
            aux_lambda = float(raw.get("aux_lambda", 1.0))
            if aux_lambda < 0:
                raise ValueError("aux_lambda must be >= 0")
            rec["arch"] = "looped_aux"
            rec["variant"] = "looped"
            rec["training_mode"] = "aux_fixed"
            rec["aux"] = {"mode": "fixed_R", "lambda": aux_lambda}
            rec["spec_dict"] = _make_spec_dict(cond_base, "looped", int(rec["n_layers"]))
        elif arch in {"looped_adaptive_aux", "adaptive_aux"}:
            if target != "direct":
                raise ValueError("looped_adaptive_aux condition must use target='direct'")
            aux_lambda = float(raw.get("aux_lambda", 1.0))
            if aux_lambda < 0:
                raise ValueError("aux_lambda must be >= 0")
            rec["arch"] = "looped_adaptive_aux"
            rec["variant"] = "looped"
            rec["training_mode"] = "aux_adaptive"
            rec["eval_mode"] = "adaptive_k"
            rec["aux"] = {"mode": "adaptive_k", "lambda": aux_lambda}
            rec["spec_dict"] = _make_spec_dict(cond_base, "looped", int(rec["n_layers"]))
        elif arch in {"standard_param_matched", "param_matched", "std_p"}:
            if target != "direct":
                raise ValueError("standard_param_matched must use target='direct'")
            match_loops = int(raw.get("match_loops", 8))
            target_spec_dict = _make_spec_dict(cond_base, "looped", match_loops)
            target_params = count_parameters(build_model(spec_from_dict(target_spec_dict)))
            best = find_param_matched_standard(
                target_params=target_params,
                model_cfg=cond_base,
                vocab_size=DEFAULT_VOCAB_SIZE,
                max_seq_len=int(cond_base["max_seq_len"]),
                n_heads=int(cond_base["n_heads"]),
                dropout=float(cond_base.get("dropout", 0.0)),
            )
            rec["arch"] = "standard_param_matched"
            rec["variant"] = "standard"
            rec["n_layers"] = 1
            rec["spec_dict"] = best["spec"]
            rec["param_match"] = {
                "target": f"looped_r{match_loops}",
                "match_loops": match_loops,
                "target_params": int(target_params),
                "params": int(best["params"]),
                "absolute_diff": int(best["absolute_diff"]),
                "relative_diff_percent": float(best["relative_diff_percent"]),
                "d_model": int(best["spec"]["d_model"]),
                "d_ff": int(best["spec"]["d_ff"]),
                "n_candidates_checked": int(best["n_candidates_checked"]),
            }
        else:
            raise ValueError(f"unknown condition arch: {arch!r} (condition {cid})")
        rec["spec"] = rec["spec_dict"]
        rec["params"] = count_parameters(build_model(spec_from_dict(rec["spec_dict"])))
        rec["d_model"] = int(rec["spec_dict"]["d_model"])
        rec["d_ff"] = int(rec["spec_dict"]["d_ff"])
        if raw.get("loop_sweep") is not None:
            rec["loop_sweep"] = sorted({int(t) for t in raw["loop_sweep"]})
            if not rec["loop_sweep"] or rec["loop_sweep"][0] < 1:
                raise ValueError(f"invalid loop_sweep for condition {cid}")
        if rec["eval_mode"] == "adaptive_k":
            rec["headline_t"] = None  # headline runs t = k per example
            rec["headline_mode"] = "k"
        else:
            rec["headline_t"] = int(rec["spec_dict"]["n_layers"])  # R_train / standard depth / hrt R_train_max
            rec["headline_mode"] = "fixed_t"
        expanded.append(rec)
    return expanded


def condition_seed(cfg: dict[str, Any], cond: dict[str, Any], seed_index: int) -> int:
    base_seed = int(cfg["seed"])
    stride = int(cfg.get("seed_stride", 10007))
    return int(base_seed) + int(cond.get("seed_offset", 0)) + int(seed_index) * stride


def expand_runs(cfg: dict[str, Any], only: list[str] | str | None = None) -> list[dict[str, Any]]:
    """Expand conditions x seed indices into concrete runs, applying ``--only``."""
    conds = expand_conditions(cfg)
    seeds = [int(s) for s in cfg.get("seeds", [0])]
    tokens: list[str] = []
    if only is not None:
        if isinstance(only, str):
            tokens = [t.strip() for t in only.split(",") if t.strip()]
        else:
            tokens = [str(t).strip() for t in only if str(t).strip()]
    runs: list[dict[str, Any]] = []
    available: list[str] = []
    for cond in conds:
        for si in seeds:
            run_id = f"{cond['id']}__s{si}"
            available.append(run_id)
            selected = True
            if tokens:
                selected = False
                for tok in tokens:
                    if tok in {run_id, cond["id"]}:
                        selected = True
                        break
                    if ":" in tok:
                        c_part, s_part = tok.split(":", 1)
                        s_norm = s_part[1:] if s_part.startswith("s") else s_part
                        if c_part == cond["id"] and s_norm.isdigit() and int(s_norm) == si:
                            selected = True
                            break
            if not selected:
                continue
            runs.append(
                {
                    "run_id": run_id,
                    "condition_id": cond["id"],
                    "seed_index": int(si),
                    "seed": condition_seed(cfg, cond, si),
                    "cond": cond,
                }
            )
    if tokens and not runs:
        raise ValueError(f"--only={tokens} matched no runs; available: {available}")
    return runs


def validation_errors(cfg: dict[str, Any]) -> list[str]:
    """Lightweight structural checks used by tests and the CLI."""
    errs: list[str] = []
    if "seed" not in cfg:
        errs.append("missing top-level 'seed'")
    data = cfg.get("data", {})
    if "train_size" not in data:
        errs.append("missing data.train_size")
    if "eval_sizes" not in data:
        errs.append("missing data.eval_sizes")
    if not cfg.get("conditions"):
        errs.append("no conditions")
    if not cfg.get("seeds"):
        errs.append("no seeds")
    try:
        conds = expand_conditions(cfg)
        ids = [c["id"] for c in conds]
        if len(ids) != len(set(ids)):
            errs.append("duplicate condition ids")
    except Exception as exc:  # noqa: BLE001
        errs.append(f"condition expansion failed: {exc}")
    cot_budgets = cfg.get("evaluation", {}).get("cot_budgets", [])
    if any(int(b) < 0 for b in cot_budgets):
        errs.append("cot_budgets must be >= 0")
    max_seq_len = int(cfg.get("model", {}).get("max_seq_len", 48))
    max_k = max(
        [int(k) for k in data.get("train_k", [1])]
        + [int(r[1]) for r in data.get("eval_k_ranges", {"iid": [1, 8], "ood_mid": [9, 12], "ood_long": [13, 16]}).values()]
    )
    max_budget = max(cot_budgets) if cot_budgets else 0
    if 12 + max_k + max_budget + 1 > max_seq_len:
        errs.append(
            f"max_seq_len={max_seq_len} too small for k={max_k} CoT inference budget {max_budget} "
            f"(needs >= {12 + max_k + max_budget + 1})"
        )
    return errs
