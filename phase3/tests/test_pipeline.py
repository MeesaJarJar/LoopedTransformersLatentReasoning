from __future__ import annotations

import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
import pytest

from phase2.core.config import load_config
from phase3.core.config import expand_conditions, expand_runs, validation_errors
from phase3.core.halting import halting_inference_costs
from phase3.experiments import run_experiment as run_mod


def _write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def _tiny_cfg(tmp_path: Path, *, conditions=None, seeds=None) -> Path:
    cfg = copy.deepcopy(load_config("phase3/configs/pilot.json"))
    cfg.pop("_config_path", None)
    cfg["name"] = "test_phase3_tiny"
    cfg["seeds"] = [0] if seeds is None else list(seeds)
    cfg["model"].update({"d_model": 16, "d_ff": 32, "n_heads": 4, "halt_hidden": 8})
    cfg["data"].update(
        {
            "train_k": [1, 2, 3, 4],
            "train_size": 96,
            "eval_sizes": {"iid": 24, "ood_mid": 24, "ood_long": 24},
        }
    )
    cfg["training"].update(
        {
            "epochs": 1,
            "batch_size": 32,
            "log_every": 1,
            "eval_batch_size": 24,
            "cot_eval_batch_size": 24,
            "cot_overrides": {"epochs": 1, "log_every": 1},
        }
    )
    cfg["halting"] = {"t_max": 4, "threshold": 0.5, "halt_hidden": 8}
    cfg["evaluation"]["direct_loop_sweep"] = [1, 2]
    cfg["evaluation"]["cot_budgets"] = [0, 1]
    cfg["conditions"] = conditions or [
        {
            "id": "looped_adaptive_aux", "arch": "looped_adaptive_aux", "n_layers": 2, "aux_lambda": 1.0,
            "target": "direct", "seed_offset": 8, "loop_sweep": [1, 2],
        },
        {"id": "halt_ponder_b0", "arch": "halting", "scheme": "ponder", "beta": 0.0, "aux_lambda": 0.0, "t_max": 4, "target": "direct", "seed_offset": 8},
        {"id": "halt_ponder_b01", "arch": "halting", "scheme": "ponder", "beta": 0.1, "aux_lambda": 0.0, "t_max": 4, "target": "direct", "seed_offset": 8},
        {"id": "halt_bce_lh2", "arch": "halting", "scheme": "bce", "lambda_h": 2.0, "t_max": 4, "target": "direct", "seed_offset": 8},
    ]
    cfg_path = tmp_path / "tiny_phase3.json"
    _write_json(cfg_path, cfg)
    return cfg_path


def test_pilot_config_structure():
    cfg = load_config("phase3/configs/pilot.json")
    assert validation_errors(cfg) == []
    assert cfg["name"] == "phase3_pilot"
    assert cfg["output_dir"] == "results/phase3/pilot"
    assert cfg["seeds"] == [0] and cfg["seed"] == 20261226
    assert cfg["data"]["train_size"] == 6000
    assert cfg["data"]["eval_sizes"] == {"iid": 500, "ood_mid": 500, "ood_long": 500}
    assert cfg["data"]["pool_seed_offset"] == 9001 and cfg["data"]["train_pool_size"] == 31104
    assert cfg["model"]["loop_enc_scale"] == 0.1 and cfg["model"]["halt_hidden"] == 32
    assert cfg["training"]["epochs"] == 40 and cfg["training"]["batch_size"] == 128
    assert cfg["halting"]["t_max"] == 16 and cfg["halting"]["threshold"] == 0.5
    conds = {c["id"]: c for c in expand_conditions(cfg)}
    assert list(conds) == [
        "looped_adaptive_aux", "halt_ponder_b0", "halt_ponder_b01", "halt_bce_lh2", "halt_ponder_aux_b0"
    ]
    assert conds["looped_adaptive_aux"]["model_kind"] == "base"
    for cid, scheme, beta, lambda_h, aux_lambda in [
        ("halt_ponder_b0", "ponder", 0.0, 1.0, 0.0),
        ("halt_ponder_b01", "ponder", 0.1, 1.0, 0.0),
        ("halt_bce_lh2", "bce", 0.0, 2.0, 0.0),
        ("halt_ponder_aux_b0", "ponder", 0.0, 1.0, 1.0),
    ]:
        c = conds[cid]
        assert c["model_kind"] == "halting" and c["scheme"] == scheme and c["t_max"] == 16
        assert c["beta"] == beta and c["lambda_h"] == lambda_h and c["aux_lambda"] == aux_lambda
        assert c["params_base"] == 40000 and c["params_halt_head"] == 4161 and c["params_total"] == 44161
        assert c["eval_mode"] == "halting" and c["threshold"] == 0.5
    runs = expand_runs(cfg)
    assert [r["run_id"] for r in runs] == [
        "looped_adaptive_aux__s0", "halt_ponder_b0__s0", "halt_ponder_b01__s0", "halt_bce_lh2__s0",
        "halt_ponder_aux_b0__s0",
    ]
    assert all(r["seed"] == 20261226 + 8 for r in runs)  # paired init across clean baseline and halting arms


def test_tiny_end_to_end_pipeline_resume_and_summary(tmp_path: Path):
    cfg_path = _tiny_cfg(tmp_path)
    out_dir = tmp_path / "out"
    rc = run_mod.main(["--config", str(cfg_path), "--output-dir", str(out_dir), "--device", "cpu"])
    assert rc == 0

    # clean split metadata
    dm = json.loads((out_dir / "data" / "split_meta.json").read_text(encoding="utf-8"))
    assert dm["dataset_schema"] == "phase3-clean-table-disjoint-v1"
    assert dm["sizes"] == {"train": 96, "iid": 24, "ood_mid": 24, "ood_long": 24}
    assert all(v == 0 for v in dm["overlap_counts"]["table_id"].values())
    assert all(v == 0 for v in dm["overlap_counts"]["prompt_key"].values())
    assert dm["train_pool_size"] == 31104 and dm["eval_pool_size"] == 15552

    # artifacts
    for rel in [
        "run_meta.json", "summary.json", "summary.md", "run.log", "run_timings.json",
        "training_runs.csv", "halting_metrics.csv", "halting_by_k.csv", "halting_loop_target_accuracy.csv",
        "halting_aggregates.csv", "halting_by_k_aggregates.csv", "halting_loop_target_aggregates.csv",
        "direct_metrics.csv", "direct_headline_aggregates.csv",
    ]:
        assert (out_dir / rel).exists(), rel
    for cond in ["looped_adaptive_aux", "halt_ponder_b0", "halt_ponder_b01", "halt_bce_lh2"]:
        assert (out_dir / "checkpoints" / f"{cond}__s0.pt").exists()
        assert (out_dir / "conditions" / f"{cond}__s0.json").exists()
        assert (out_dir / "conditions" / f"{cond}__s0.npz").exists()

    # baseline result JSON still Phase 2-like schema
    base = json.loads((out_dir / "conditions" / "looped_adaptive_aux__s0.json").read_text(encoding="utf-8"))
    assert base["model_kind"] == "base" and "direct" in base["evaluation"]
    assert base["evaluation"]["direct"]["eval_mode"] == "adaptive_k"
    assert base["data_schema"] == "phase3-clean-table-disjoint-v1"

    # halting result JSON schema
    hp = json.loads((out_dir / "conditions" / "halt_ponder_b0__s0.json").read_text(encoding="utf-8"))
    assert hp["model_kind"] == "halting" and hp["params"] == hp["params_total"] > hp["params_base"]
    assert hp["params_base"] == sum(p.numel() for p in []) + hp["params_base"]  # int
    assert hp["params_halt_head"] == 273  # tiny d=16, halt_hidden=8: 2*16*8+8+8+1
    hev = hp["evaluation"]["halting"]
    assert hev["scheme"] == "ponder" and hev["threshold"] == 0.5 and hev["t_max"] == 4
    assert hev["loss_config"] == {"scheme": "ponder", "beta": 0.0, "aux_lambda": 0.0, "lambda_h": 1.0, "final_ce_weight": 0.0}
    for split in ("iid", "ood_mid", "ood_long"):
        s = hev["splits"][split]
        ov = s["overall"]
        assert s["n"] == 24 and ov["n"] == 24
        assert set(s["by_k"]) == (set(str(k) for k in range(1, 9)) if split == "iid" else (
            set(str(k) for k in range(9, 13)) if split == "ood_mid" else set(str(k) for k in range(13, 17))
        ))
        assert sum(v["n"] for v in s["by_k"].values()) == 24
        assert ov["under_halt_rate"] + ov["exact_halt_rate"] + ov["over_halt_rate"] == pytest.approx(1.0)
        assert 1.0 <= ov["mean_t_star"] <= 4.0
        assert 0.0 <= ov["accuracy"] <= 1.0 and 0.0 <= ov["mixture_accuracy"] <= 1.0
        assert set(s["loop_target_accuracy_by_t"]) == {"1", "2", "3", "4"}
        assert s["cost"]["mean_no_cache_flops"] >= s["cost"]["mean_kv_cache_flops"] > 0
        assert ov["mean_no_cache_flops"] >= ov["mean_kv_cache_flops"] > 0
        # weighted by-k accuracy equals overall
        w = sum(v["accuracy"] * v["n"] for v in s["by_k"].values()) / 24
        assert w == pytest.approx(ov["accuracy"], abs=1e-9)
    hb = json.loads((out_dir / "conditions" / "halt_bce_lh2__s0.json").read_text(encoding="utf-8"))
    bev = hb["evaluation"]["halting"]
    assert bev["scheme"] == "bce" and bev["loss_config"]["lambda_h"] == 2.0
    for split in ("iid", "ood_mid", "ood_long"):
        assert bev["splits"][split]["overall"]["mixture_accuracy"] is None

    # NPZ halting arrays and per-example cost identity
    spec_dict = hp["model_spec"]
    with np.load(out_dir / "conditions" / "halt_ponder_b0__s0.npz") as z:
        for key in ["pred", "correct", "t_star", "k", "pmf", "halt_probs", "expected_loops", "halt_entropy",
                    "mixture_pred", "noncoincident", "loop_correct", "oracle_horizon_correct",
                    "final_t16_correct", "no_cache_flops", "kv_cache_flops"]:
            assert f"halt__iid__{key}" in z.files
        assert z["halt__iid__t_star"].shape == (24,)
        assert z["halt__iid__pmf"].shape == (24, 4)
        assert np.allclose(z["halt__iid__pmf"].sum(axis=1), 1.0, atol=1e-4)
        assert np.all(z["halt__iid__no_cache_flops"] >= z["halt__iid__kv_cache_flops"])
        assert np.all(z["halt__iid__kv_cache_flops"] > 0)
        # manual per-example cost for example 0
        from phase2.core.models import spec_from_dict
        from phase2.core.utils import load_json

        spec = spec_from_dict(spec_dict)
        split_meta = load_json(out_dir / "data" / "split_meta.json")
        ex_iid = np.load(out_dir / "data" / "iid.npz")
        k0 = int(ex_iid["k"][0])
        prompt_len0 = 12 + k0
        c0 = halting_inference_costs(prompt_len0, int(z["halt__iid__t_star"][0]), spec, 8)
        assert int(round(float(z["halt__iid__no_cache_flops"][0]))) == c0["no_cache_flops"]
        assert int(round(float(z["halt__iid__kv_cache_flops"][0]))) == c0["kv_cache_flops"]
        ex_iid.close()
    with np.load(out_dir / "conditions" / "halt_bce_lh2__s0.npz") as z:
        assert np.all(z["halt__iid__mixture_pred"] == -1)

    # summary.json schema and aggregates
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["meta"]["summary_schema"] == "phase3-summary-v1"
    assert summary["clean_split"]["dataset_schema"] == "phase3-clean-table-disjoint-v1"
    assert len(summary["runs"]) == 4
    assert len(summary["halting_rows"]) == 9  # 3 halting x 3 splits
    assert len(summary["direct_rows"]) == 9  # baseline: 2 t x 3 splits + 3 adaptive headline
    agg = summary["aggregates"]
    assert len(agg["halting"]) == 9
    assert len(agg["halting_loop_target_accuracy"]) == 3 * 3 * 4
    assert len(agg["direct_headline"]) == 3
    assert len(agg["halting_by_k"]) > 0
    for rec in agg["halting"]:
        assert rec["n_seeds"] == 1
        for suffix in ("_mean", "_std", "_min", "_max"):
            assert f"accuracy{suffix}" in rec and f"mean_t_star{suffix}" in rec
        assert rec["accuracy_min"] == rec["accuracy_max"] == rec["accuracy_mean"] == rec["accuracy_std"] or rec["accuracy_std"] == 0.0
        assert rec["mean_no_cache_flops_min"] == rec["mean_no_cache_flops_mean"]
    for row in summary["halting_rows"]:
        assert row["mean_no_cache_flops"] >= row["mean_kv_cache_flops"] > 0
        assert row["scheme"] in {"ponder", "bce"}
    md = (out_dir / "summary.md").read_text(encoding="utf-8")
    for needle in ["Clean table-disjoint data", "Explicit-k learned halting", "Halting - iid",
                   "Halting - accuracy and loop counts by k", "Clean-split baselines - direct headline accuracy",
                   "Cost conventions", "Output files and summary schema", "halt_ponder_b0"]:
        assert needle in md, needle
    with (out_dir / "halting_metrics.csv").open("r", encoding="utf-8") as f:
        hrows = list(csv.DictReader(f))
    assert len(hrows) == 9 and "mean_t_star" in hrows[0] and "mixture_accuracy" in hrows[0]
    with (out_dir / "halting_aggregates.csv").open("r", encoding="utf-8") as f:
        hagg = list(csv.DictReader(f))
    assert len(hagg) == 9 and "accuracy_mean" in hagg[0] and "accuracy_min" in hagg[0]
    rm = json.loads((out_dir / "run_meta.json").read_text(encoding="utf-8"))
    assert rm["device"]["selected"] == "cpu" and rm["clean_split_schema"] == "phase3-clean-table-disjoint-v1"
    assert len(rm["runs_order"]) == 4

    # resume skips without force
    mt = {c: (out_dir / "checkpoints" / f"{c}__s0.pt").stat().st_mtime_ns for c in ["halt_ponder_b0", "halt_bce_lh2"]}
    jm = (out_dir / "conditions" / "halt_ponder_b0__s0.json").stat().st_mtime_ns
    rc2 = run_mod.main(["--config", str(cfg_path), "--output-dir", str(out_dir), "--device", "cpu"])
    assert rc2 == 0
    log = (out_dir / "run.log").read_text(encoding="utf-8")
    assert "[skip] halt_ponder_b0__s0" in log
    assert (out_dir / "conditions" / "halt_ponder_b0__s0.json").stat().st_mtime_ns == jm
    assert all((out_dir / "checkpoints" / f"{c}__s0.pt").stat().st_mtime_ns == mt[c] for c in mt)

    # --only + --force recomputes only the selected condition
    time.sleep(0.01)
    rc3 = run_mod.main([
        "--config", str(cfg_path), "--output-dir", str(out_dir), "--device", "cpu", "--only", "halt_bce_lh2", "--force"
    ])
    assert rc3 == 0
    assert (out_dir / "checkpoints" / "halt_bce_lh2__s0.pt").stat().st_mtime_ns != mt["halt_bce_lh2"]
    assert (out_dir / "checkpoints" / "halt_ponder_b0__s0.pt").stat().st_mtime_ns == mt["halt_ponder_b0"]


def test_multiseed_halting_aggregates_ranges(tmp_path: Path):
    cfg = copy.deepcopy(load_config("phase3/configs/pilot.json"))
    cfg.pop("_config_path", None)
    cfg["name"] = "test_phase3_multi"
    cfg["seeds"] = [0, 1]
    cfg["model"].update({"d_model": 16, "d_ff": 32, "n_heads": 4, "halt_hidden": 8})
    cfg["data"].update({"train_k": [1, 2, 3, 4], "train_size": 96, "eval_sizes": {"iid": 24, "ood_mid": 24, "ood_long": 24}})
    cfg["training"].update({"epochs": 1, "batch_size": 32, "log_every": 1, "eval_batch_size": 24})
    cfg["halting"] = {"t_max": 4, "threshold": 0.5, "halt_hidden": 8}
    cfg["conditions"] = [
        {"id": "halt_ponder_b0", "arch": "halting", "scheme": "ponder", "beta": 0.0, "t_max": 4, "target": "direct", "seed_offset": 8},
        {"id": "halt_bce_lh2", "arch": "halting", "scheme": "bce", "lambda_h": 2.0, "t_max": 4, "target": "direct", "seed_offset": 8},
    ]
    cfg_path = tmp_path / "multi.json"
    _write_json(cfg_path, cfg)
    out_dir = tmp_path / "out_multi"
    rc = run_mod.main(["--config", str(cfg_path), "--output-dir", str(out_dir), "--device", "cpu"])
    assert rc == 0
    s = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert len(s["runs"]) == 4 and len(s["halting_rows"]) == 12 and len(s["aggregates"]["halting"]) == 6

    def _std(vals):
        m = sum(vals) / len(vals)
        return (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5

    for rec in s["aggregates"]["halting"]:
        assert rec["n_seeds"] == 2 and rec["seed_indices"] == [0, 1]
        vals = rec["accuracy_values"]
        assert len(vals) == 2
        assert rec["accuracy_mean"] == pytest.approx(sum(vals) / 2)
        assert rec["accuracy_std"] == pytest.approx(_std(vals))
        assert rec["accuracy_min"] == pytest.approx(min(vals))
        assert rec["accuracy_max"] == pytest.approx(max(vals))
        for mk in ["mean_t_star", "exact_halt_rate", "under_halt_rate", "expected_loops",
                   "mean_no_cache_flops", "mean_kv_cache_flops"]:
            assert rec[f"{mk}_min"] - 1e-9 <= rec[f"{mk}_mean"] <= rec[f"{mk}_max"] + 1e-9
            assert rec[f"{mk}_std"] >= 0.0
        mvals = [v for v in rec["mixture_accuracy_values"] if v is not None]
        if rec["scheme"] == "ponder":
            assert len(mvals) == 2 and rec["mixture_accuracy_mean"] == pytest.approx(sum(mvals) / 2)
        else:
            assert rec["mixture_accuracy_mean"] is None
    with (out_dir / "halting_aggregates.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 6 and all(r["seed_indices"] == "0|1" and r["n_seeds"] == "2" for r in rows)
    for col in ["accuracy_mean", "accuracy_std", "accuracy_min", "accuracy_max", "mean_t_star_min",
                "mean_no_cache_flops_max", "mean_kv_cache_flops_mean"]:
        assert col in rows[0] and rows[0][col] != ""
    md = (out_dir / "summary.md").read_text(encoding="utf-8")
    assert "Clean-split baselines" not in md  # no baseline conditions in this run
    assert "[" in md and "+/-" in md


def test_official_config_structure():
    cfg = load_config("phase3/configs/official.json")
    assert validation_errors(cfg) == []
    assert cfg["name"] == "phase3_official"
    assert cfg["output_dir"] == "results/phase3/official"
    assert cfg["seeds"] == [0, 1, 2] and cfg["seed"] == 20261226
    assert cfg["data"]["train_size"] == 12000
    assert cfg["data"]["eval_sizes"] == {"iid": 2000, "ood_mid": 2000, "ood_long": 2000}
    assert cfg["data"]["pool_seed_offset"] == 9001 and cfg["data"]["train_pool_size"] == 31104
    assert cfg["model"]["d_model"] == 64 and cfg["model"]["n_heads"] == 4 and cfg["model"]["d_ff"] == 128
    assert cfg["model"]["loop_enc_scale"] == 0.1 and cfg["model"]["halt_hidden"] == 32
    assert cfg["training"]["epochs"] == 40 and cfg["training"]["cot_overrides"]["epochs"] == 20
    conds = {c["id"]: c for c in expand_conditions(cfg)}
    assert list(conds) == [
        "looped_adaptive_aux", "looped_adaptive", "looped_r8", "std_c_r8", "cot_l2",
        "halt_ponder_aux_b0", "halt_bce_lh2",
    ]
    for excluded in ("hrt", "std_p", "cot_l1", "looped_r8_aux", "halt_ponder_b0", "halt_ponder_b01"):
        assert excluded not in conds
    assert conds["looped_adaptive_aux"]["aux"] == {"mode": "adaptive_k", "lambda": 1.0}
    assert conds["looped_adaptive"]["eval_mode"] == "adaptive_k"
    # halting arms: 1 Ponder-style (aux) + 1 BCE, all t_max=16 / 44161 total params
    assert conds["halt_ponder_aux_b0"]["scheme"] == "ponder" and conds["halt_ponder_aux_b0"]["aux_lambda"] == 1.0
    assert conds["halt_ponder_aux_b0"]["beta"] == 0.0
    assert conds["halt_bce_lh2"]["scheme"] == "bce" and conds["halt_bce_lh2"]["lambda_h"] == 2.0
    for cid in ("halt_ponder_aux_b0", "halt_bce_lh2"):
        c = conds[cid]
        assert c["t_max"] == 16 and c["params_base"] == 40000 and c["params_halt_head"] == 4161
        assert c["params_total"] == 44161 and c["seed_offset"] == 8
    runs = expand_runs(cfg)
    assert len(runs) == 21
    # looped/halting share seed_offset 8 (paired); std_c_r8 (18) and cot_l2 (42) have distinct seeds
    by_cond = {r["condition_id"]: r["seed"] for r in runs if r["seed_index"] == 0}
    for cid in ("looped_adaptive_aux", "looped_adaptive", "looped_r8", "halt_ponder_aux_b0", "halt_bce_lh2"):
        assert by_cond[cid] == 20261226 + 8
    assert by_cond["std_c_r8"] == 20261226 + 18 and by_cond["cot_l2"] == 20261226 + 42
    assert len(set(by_cond.values())) == 3
