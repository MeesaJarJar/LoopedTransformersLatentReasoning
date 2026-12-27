"""Phase 3 configuration loading, condition expansion (baselines + halting) and run selection."""

from __future__ import annotations

import copy
from typing import Any

from phase2.core.config import (
    clone_config,
    condition_seed,
    expand_conditions as p2_expand_conditions,
    load_config,
    public_config,
    resolve_config_path,
    resolve_output_dir,
)
from phase2.core.models import ModelSpec, build_model, count_parameters, spec_from_dict
from phase3.core.halting import HALTING_SCHEMES, build_halting_model, count_halting_parameters

DEFAULT_MODEL_CFG = {
    "d_model": 64,
    "n_heads": 4,
    "d_ff": 128,
    "dropout": 0.0,
    "max_seq_len": 48,
    "loop_enc_scale": 0.1,
    "halt_hidden": 32,
}
DEFAULT_HALT_CFG = {"t_max": 16, "threshold": 0.5, "halt_hidden": 32}
DEFAULT_VOCAB_SIZE = 50


def _model_base(cfg: dict[str, Any], raw: dict[str, Any]) -> dict[str, Any]:
    base = dict(DEFAULT_MODEL_CFG)
    base.update(cfg.get("model", {}))
    for key in ("d_model", "n_heads", "d_ff", "dropout", "max_seq_len", "loop_enc_scale", "halt_hidden"):
        if raw.get(key) is not None:
            base[key] = raw[key]
    return base


def _model_spec_dict(base: dict[str, Any], variant: str, n_layers: int) -> dict[str, Any]:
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
        loop_enc_scale=float(base.get("loop_enc_scale", 0.1)),
    )
    return spec.to_dict()


def _expand_halting_condition(cfg: dict[str, Any], raw: dict[str, Any], idx: int) -> dict[str, Any]:
    cid = str(raw["id"])
    target = str(raw.get("target", "direct")).lower()
    if target != "direct":
        raise ValueError(f"halting condition {cid} must use target='direct'")
    scheme = str(raw.get("scheme", "")).lower()
    if scheme not in HALTING_SCHEMES:
        raise ValueError(f"halting condition {cid}: scheme must be one of {HALTING_SCHEMES}, got {scheme!r}")
    halt_cfg = dict(DEFAULT_HALT_CFG)
    halt_cfg.update(cfg.get("halting", {}))
    base = _model_base(cfg, raw)
    t_max = int(raw.get("t_max", halt_cfg["t_max"]))
    if t_max < 1:
        raise ValueError(f"halting condition {cid}: t_max must be >= 1")
    train_k = [int(k) for k in cfg.get("data", {}).get("train_k", list(range(1, 9)))]
    if max(train_k) > t_max:
        raise ValueError(f"halting condition {cid}: max training k {max(train_k)} exceeds t_max {t_max}")
    halt_hidden = int(raw.get("halt_hidden", base.get("halt_hidden", halt_cfg.get("halt_hidden", 32))))
    beta = float(raw.get("beta", 0.0))
    aux_lambda = float(raw.get("aux_lambda", 0.0))
    lambda_h = float(raw.get("lambda_h", 1.0))
    final_ce_weight = float(raw.get("final_ce_weight", 0.0))
    threshold = float(raw.get("threshold", halt_cfg.get("threshold", 0.5)))
    for name, val in (("beta", beta), ("aux_lambda", aux_lambda), ("lambda_h", lambda_h), ("final_ce_weight", final_ce_weight)):
        if val < 0:
            raise ValueError(f"halting condition {cid}: {name} must be >= 0")
    if not 0.0 < threshold <= 1.0:
        raise ValueError(f"halting condition {cid}: threshold must be in (0, 1]")
    spec_dict = _model_spec_dict(base, "looped", t_max)
    spec = spec_from_dict(spec_dict)
    hm = build_halting_model(spec, halt_hidden=halt_hidden)
    pcounts = count_halting_parameters(hm)
    seed_offset = int(raw.get("seed_offset", idx + 1))
    return {
        "id": cid,
        "arch": "halting",
        "model_kind": "halting",
        "variant": "looped",
        "target": "direct",
        "seed_offset": seed_offset,
        "n_layers": t_max,
        "t_max": t_max,
        "halt_hidden": halt_hidden,
        "scheme": scheme,
        "beta": beta,
        "aux_lambda": aux_lambda,
        "lambda_h": lambda_h,
        "final_ce_weight": final_ce_weight,
        "threshold": threshold,
        "hrt": None,
        "param_match": None,
        "aux": None,
        "training_mode": "halting",
        "eval_mode": "halting",
        "headline_t": t_max,
        "headline_mode": "halting",
        "loop_sweep": None,
        "spec_dict": spec_dict,
        "spec": spec_dict,
        "params_base": int(pcounts["params_base"]),
        "params_halt_head": int(pcounts["params_halt_head"]),
        "params_total": int(pcounts["params_total"]),
        "params": int(pcounts["params_total"]),
        "d_model": int(base["d_model"]),
        "d_ff": int(base["d_ff"]),
        "raw": copy.deepcopy(raw),
    }


def expand_conditions(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Expand baseline (Phase 2 archs) and Phase 3 halting conditions in config order."""
    raw_conds = list(cfg.get("conditions", []))
    base_raw = [r for r in raw_conds if str(r.get("arch", "")).lower() != "halting"]
    # expand baseline entries via Phase 2 machinery (preserves exact baseline semantics)
    p2_records: dict[str, dict[str, Any]] = {}
    if base_raw:
        p2_cfg = copy.deepcopy(cfg)
        p2_cfg["conditions"] = base_raw
        for rec in p2_expand_conditions(p2_cfg):
            rec = dict(rec)
            rec.setdefault("model_kind", "base")
            p2_records[str(rec["id"])] = rec
    expanded: list[dict[str, Any]] = []
    seen: set[str] = set()
    for idx, raw in enumerate(raw_conds):
        cid = str(raw["id"])
        if cid in seen:
            raise ValueError(f"duplicate condition id: {cid}")
        seen.add(cid)
        arch = str(raw.get("arch", "")).lower()
        if arch == "halting":
            expanded.append(_expand_halting_condition(cfg, raw, idx))
        else:
            if cid not in p2_records:
                raise ValueError(f"condition {cid} was not expanded")
            expanded.append(p2_records[cid])
    return expanded


def expand_runs(cfg: dict[str, Any], only: list[str] | str | None = None) -> list[dict[str, Any]]:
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
            selected = not tokens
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
    errs: list[str] = []
    if "seed" not in cfg:
        errs.append("missing top-level 'seed'")
    if not cfg.get("seeds"):
        errs.append("no seeds")
    data = cfg.get("data", {})
    for key in ("train_size", "eval_sizes", "train_k"):
        if key not in data:
            errs.append(f"missing data.{key}")
    if "train_k" in data and max(int(k) for k in data["train_k"]) > 16:
        errs.append("train_k > 16 not supported by max_seq_len/t_max")
    if not cfg.get("conditions"):
        errs.append("no conditions")
    try:
        conds = expand_conditions(cfg)
        ids = [c["id"] for c in conds]
        if len(ids) != len(set(ids)):
            errs.append("duplicate condition ids")
    except Exception as exc:  # noqa: BLE001
        errs.append(f"condition expansion failed: {exc}")
    model = cfg.get("model", {})
    max_seq_len = int(model.get("max_seq_len", 48))
    max_k = 16
    try:
        max_k = max(
            [int(k) for k in data.get("train_k", [1])]
            + [int(r[1]) for r in data.get(
                "eval_k_ranges", {"iid": [1, 8], "ood_mid": [9, 12], "ood_long": [13, 16]}
            ).values()]
        )
    except Exception:
        pass
    max_budget = max(cfg.get("evaluation", {}).get("cot_budgets", [0]))
    if 12 + max_k + max_budget + 1 > max_seq_len:
        errs.append(f"max_seq_len={max_seq_len} too small for k={max_k} CoT budget {max_budget}")
    return errs
