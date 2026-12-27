from __future__ import annotations

import copy
import csv
import json
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from phase2.core import tasks as T
from phase2.core.config import expand_conditions, expand_runs, load_config, validation_errors
from phase2.core.generate import _pad_batch
from phase2.experiments import diagnostics as diag_mod
from phase2.experiments import run_experiment as run_mod
from phase2.experiments import scaling as scaling_mod
from phase2.experiments.diagnostics import resolve_diag_targets, select_diagnostic_examples


def _write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")


def _tiny_cfg(tmp_path: Path) -> Path:
    cfg = copy.deepcopy(load_config("phase2/configs/pilot.json"))
    cfg.pop("_config_path", None)
    cfg["name"] = "test_tiny"
    cfg["model"].update({"d_model": 16, "d_ff": 32, "n_heads": 4})
    cfg["data"].update({"train_size": 96, "eval_sizes": {"iid": 24, "ood_mid": 24, "ood_long": 24}})
    cfg["training"].update(
        {
            "epochs": 1,
            "batch_size": 32,
            "log_every": 1,
            "cot_overrides": {"epochs": 1, "log_every": 1},
            "eval_batch_size": 24,
            "cot_eval_batch_size": 24,
        }
    )
    cfg["evaluation"]["direct_loop_sweep"] = [1, 2, 3, 4]
    cfg["evaluation"]["hrt_loop_sweep"] = [1, 2, 3, 4]
    cfg["evaluation"]["cot_budgets"] = [0, 1, 2]
    cfg["conditions"] = [
        {"id": "looped_r2", "arch": "looped", "n_layers": 2, "target": "direct", "seed_offset": 2},
        {"id": "std_c_r2", "arch": "standard", "n_layers": 2, "target": "direct", "seed_offset": 12},
        {"id": "std_p", "arch": "standard_param_matched", "n_layers": 1, "match_loops": 8, "target": "direct", "seed_offset": 31},
        {"id": "cot_l1", "arch": "standard", "n_layers": 1, "target": "cot", "seed_offset": 41},
    ]
    cfg["diagnostics"] = {
        "enabled": True,
        "condition": "looped_r2",
        "seed_index": 0,
        "n_examples": 8,
        "include_ood_examples": True,
        "probe_train_fraction": 0.7,
    }
    cfg["seeds"] = [0]
    cfg_path = tmp_path / "tiny_cfg.json"
    _write_json(cfg_path, cfg)
    return cfg_path


# ---------------------------------------------------------------------------
# Configs and run selection
# ---------------------------------------------------------------------------
def test_pilot_and_full_configs():
    from phase2.core.config import public_config

    pilot = load_config("phase2/configs/pilot.json")
    official = load_config("phase2/configs/official.json")
    full = load_config("phase2/configs/full.json")
    assert validation_errors(pilot) == []
    assert validation_errors(official) == []
    assert validation_errors(full) == []
    # full.json is an exact alias of official.json (single source of truth)
    assert public_config(full) == public_config(official)
    assert pilot["output_dir"] == "results/phase2/iteration/pilot"
    assert official["output_dir"] == "results/phase2/official"
    assert pilot["seeds"] == [0]
    assert official["seeds"] == [0, 1, 2]
    assert official["data"]["train_size"] == 12000
    assert 4000 <= pilot["data"]["train_size"] <= 8000
    for cfg in (pilot, official, full):
        assert cfg["data"]["eval_sizes"] == {"iid": 2000, "ood_mid": 2000, "ood_long": 2000}
        assert cfg["evaluation"]["cot_budgets"] == [0, 1, 2, 4, 8, 12, 16]
        assert cfg["model"]["d_model"] == 64 and cfg["model"]["n_heads"] == 4 and cfg["model"]["d_ff"] == 128
        assert cfg["model"]["dropout"] == 0.0 and cfg["model"]["loop_enc_scale"] == 0.1
        assert cfg["model"]["max_seq_len"] >= 45
    assert pilot["diagnostics"]["condition"] == "looped_r8" and pilot["diagnostics"]["seed_index"] == 0
    pilot_ids = {c["id"] for c in expand_conditions(pilot)}
    assert {"looped_r2", "looped_r8", "std_c_r2", "std_c_r8", "std_p", "cot_l1", "cot_l2"} <= pilot_ids
    full_conds = {c["id"]: c for c in expand_conditions(official)}
    assert list(full_conds) == [
        "looped_r8", "looped_adaptive", "looped_r8_aux", "looped_adaptive_aux", "hrt",
        "std_c_r8", "std_p", "cot_l1", "cot_l2",
    ]
    assert "looped_r2" not in full_conds and "std_c_r2" not in full_conds  # low-horizon controls pilot-only
    assert full_conds["hrt"]["arch"] == "hrt" and full_conds["hrt"]["hrt"] == {"r_train_max": 12, "r_min": "k"}
    assert full_conds["hrt"]["spec"]["n_layers"] == 12 and full_conds["hrt"]["headline_t"] == 12
    pilot_conds = {c["id"]: c for c in expand_conditions(pilot)}
    for cid in ("looped_r8", "std_c_r8", "std_p", "cot_l1", "cot_l2"):
        assert full_conds[cid]["params"] == pilot_conds[cid]["params"]
    # architecture facts
    assert full_conds["looped_r8"]["params"] == 40000 == full_conds["looped_adaptive"]["params"]
    assert full_conds["looped_adaptive"]["params"] == 40000 == full_conds["looped_r8_aux"]["params"]
    assert full_conds["looped_adaptive_aux"]["params"] == 40000 == full_conds["hrt"]["params"]
    assert full_conds["std_p"]["params"] == 40000 == full_conds["cot_l1"]["params"]
    assert full_conds["cot_l2"]["params"] == 73472
    assert full_conds["std_c_r8"]["params"] == 274304
    pm = full_conds["std_p"]["param_match"]
    assert pm["absolute_diff"] == 0 and pm["target_params"] == 40000
    assert pm["d_model"] == 64 and pm["d_ff"] == 128
    assert full_conds["std_p"]["spec"]["variant"] == "standard" and full_conds["std_p"]["n_layers"] == 1
    assert full_conds["looped_r8"]["headline_t"] == 8
    assert full_conds["looped_adaptive"]["eval_mode"] == "adaptive_k" and full_conds["looped_adaptive"]["aux"] is None
    assert full_conds["looped_r8_aux"]["aux"] == {"mode": "fixed_R", "lambda": 1.0}
    assert full_conds["looped_r8_aux"]["loop_sweep"] == list(range(1, 9))
    assert full_conds["looped_adaptive_aux"]["aux"] == {"mode": "adaptive_k", "lambda": 1.0}
    for cid in ("looped_r8", "looped_adaptive", "looped_r8_aux", "looped_adaptive_aux"):
        assert full_conds[cid]["seed_offset"] == 8
    assert [t["condition"] for t in resolve_diag_targets(official["diagnostics"])] == [
        "looped_r8", "looped_adaptive", "looped_r8_aux", "looped_adaptive_aux", "hrt"
    ]
    assert official["diagnostics"]["n_examples"] == 40


def test_expand_runs_seed_offsets_and_only_filter():
    pilot = load_config("phase2/configs/pilot.json")
    full = load_config("phase2/configs/full.json")
    p_runs = expand_runs(pilot)
    f_runs = expand_runs(full)
    assert len(p_runs) == 7
    assert len(f_runs) == 27
    assert len({r["run_id"] for r in f_runs}) == 27
    # same condition across seed indices uses different training seeds
    s0 = [r for r in f_runs if r["condition_id"] == "looped_r8" and r["seed_index"] == 0][0]
    s1 = [r for r in f_runs if r["condition_id"] == "looped_r8" and r["seed_index"] == 1][0]
    assert s1["seed"] - s0["seed"] == full["seed_stride"]
    # the four latent-loop variants deliberately share seed_offset 8 (seed 20261234) for comparability;
    # the remaining conditions each have distinct seeds
    seed_by_cond = {r["condition_id"]: r["seed"] for r in f_runs if r["seed_index"] == 0}
    shared = ("looped_r8", "looped_adaptive", "looped_r8_aux", "looped_adaptive_aux")
    assert all(seed_by_cond[c] == 20261226 + 8 for c in shared)
    others = ("hrt", "std_c_r8", "std_p", "cot_l1", "cot_l2")
    assert len({seed_by_cond[c] for c in others}) == len(others)
    assert not (set(seed_by_cond[c] for c in others) & {20261226 + 8})
    assert len(set(seed_by_cond.values())) == 6
    # only filters
    only = expand_runs(full, "looped_r8")
    assert [r["run_id"] for r in only] == ["looped_r8__s0", "looped_r8__s1", "looped_r8__s2"]
    only2 = expand_runs(full, "looped_r8:s1,cot_l2")
    assert {r["run_id"] for r in only2} == {"looped_r8__s1", "cot_l2__s0", "cot_l2__s1", "cot_l2__s2"}
    only3 = expand_runs(pilot, "std_p,loop")
    assert [r["run_id"] for r in only3] == ["std_p__s0"]
    only4 = expand_runs(full, "looped_r8:s2")
    assert len(only4) == 1 and only4[0]["seed_index"] == 2
    with pytest.raises(ValueError):
        expand_runs(full, "does_not_exist")


def test_scaling_config_builder():
    base = load_config("phase2/configs/pilot.json")
    cfg = scaling_mod.build_scaling_config(base, suite="loops")
    assert cfg["name"] == "scaling_loops" and cfg["diagnostics"]["enabled"] is False
    assert cfg["seeds"] == [0]
    conds = {c["id"]: c for c in expand_conditions(cfg)}
    assert {"looped_r1", "looped_r2", "looped_r4", "looped_r8", "looped_r12", "std_c_r8"} <= set(conds)
    assert conds["looped_r12"]["spec"]["n_layers"] == 12 and conds["looped_r12"]["params"] == 40000
    assert validation_errors(cfg) == []
    cfg2 = scaling_mod.build_scaling_config(base, suite="combined", seeds=[0, 1])
    assert cfg2["seeds"] == [0, 1]
    conds2 = {c["id"]: c for c in expand_conditions(cfg2)}
    assert conds2["looped_r8_d48"]["d_model"] == 48 and conds2["looped_r8_d48"]["d_ff"] == 96
    assert conds2["looped_r8_d96"]["d_model"] == 96 and conds2["looped_r8_d96"]["d_ff"] == 192
    assert conds2["looped_r8_d96"]["params"] > conds2["looped_r8"]["params"]
    assert validation_errors(cfg2) == []
    with pytest.raises(ValueError):
        scaling_mod.build_scaling_config(base, suite="nope")


# ---------------------------------------------------------------------------
# Diagnostics selection unit test
# ---------------------------------------------------------------------------
def test_select_diagnostic_examples_stratification():
    data = T.build_datasets(
        {
            "train_k": list(range(1, 9)),
            "train_size": 60,
            "eval_sizes": {"iid": 80, "ood_mid": 40, "ood_long": 40},
            "eval_k_ranges": {"iid": [1, 8], "ood_mid": [9, 12], "ood_long": [13, 16]},
        },
        321,
    )
    sel = select_diagnostic_examples(data["splits"], 10, seed=77, include_ood=True)
    assert len(sel) == 10
    assert len({s["uid"] for s in sel}) == 10
    iid_sel = [s for s in sel if s["split"] == "iid"]
    ood_sel = [s for s in sel if s["split"] != "iid"]
    assert len(iid_sel) == 8 and len(ood_sel) == 2
    assert {int(s["example"]["k"]) for s in iid_sel} == set(range(1, 9))
    assert {int(s["example"]["k"]) for s in ood_sel} == {12, 16}
    assert {s["split"] for s in ood_sel} == {"ood_mid", "ood_long"}
    # deterministic
    sel2 = select_diagnostic_examples(data["splits"], 10, seed=77, include_ood=True)
    assert [s["uid"] for s in sel] == [s["uid"] for s in sel2]
    # without room for OOD examples (<10 total), all go to IID
    sel_small = select_diagnostic_examples(data["splits"], 8, seed=77, include_ood=True)
    assert len(sel_small) == 8 and all(s["split"] == "iid" for s in sel_small)
    assert {int(s["example"]["k"]) for s in sel_small} == set(range(1, 9))


# ---------------------------------------------------------------------------
# End-to-end tiny pipeline + resume + diagnostics
# ---------------------------------------------------------------------------
def test_end_to_end_tiny_pipeline_resume_and_diagnostics(tmp_path: Path):
    cfg_path = _tiny_cfg(tmp_path)
    out_dir = tmp_path / "out"
    rc = run_mod.main(["--config", str(cfg_path), "--output-dir", str(out_dir), "--device", "cpu"])
    assert rc == 0

    # ----- artifact presence -----
    for rel in [
        "run_meta.json", "summary.json", "summary.md", "run.log", "run_timings.json",
        "training_runs.csv", "direct_metrics.csv", "direct_by_k.csv", "cot_metrics.csv", "cot_by_k.csv",
        "data/split_meta.json", "diagnostics/aggregate.json", "diagnostics/examples.json",
    ]:
        assert (out_dir / rel).exists(), rel
    for cond in ["looped_r2", "std_c_r2", "std_p", "cot_l1"]:
        assert (out_dir / "checkpoints" / f"{cond}__s0.pt").exists()
        assert (out_dir / "conditions" / f"{cond}__s0.json").exists()
        assert (out_dir / "conditions" / f"{cond}__s0.npz").exists()

    # ----- data meta -----
    dm = json.loads((out_dir / "data" / "split_meta.json").read_text(encoding="utf-8"))
    assert dm["sizes"] == {"train": 96, "iid": 24, "ood_mid": 24, "ood_long": 24}
    assert all(v == 0 for v in dm["overlap_counts"].values())
    assert dm["k_histograms"]["iid"] == {str(k): 3 for k in range(1, 9)}
    assert dm["k_histograms"]["ood_mid"] == {str(k): 6 for k in range(9, 13)}
    assert dm["k_histograms"]["ood_long"] == {str(k): 6 for k in range(13, 17)}

    # ----- run meta -----
    rm = json.loads((out_dir / "run_meta.json").read_text(encoding="utf-8"))
    assert rm["device"]["selected"] == "cpu"
    assert len(rm["runs_order"]) == 4 and sorted(rm["runs_completed"]) == sorted(rm["runs_order"])
    assert rm["timings"]["total_seconds"] > 0
    assert rm["diagnostics"]["ran"] is True
    assert len(rm["conditions"]) == 4
    assert "cost_conventions" in rm and "no_cache" in rm["cost_conventions"]

    # ----- per-condition results -----
    lr2 = json.loads((out_dir / "conditions" / "looped_r2__s0.json").read_text(encoding="utf-8"))
    assert lr2["model_spec"]["variant"] == "looped" and lr2["model_spec"]["n_layers"] == 2
    # tiny test model (d_model=16, d_ff=32, vocab=50): 3856 parameters
    assert lr2["params"] == 3856
    dev = lr2["evaluation"]["direct"]
    assert dev["headline_t"] == 2 and dev["loop_sweep"] == [1, 2, 3, 4]
    for split in ("iid", "ood_mid", "ood_long"):
        sd = dev["splits"][split]
        assert sd["n"] == 24
        assert set(sd["by_t"]) == {"1", "2", "3", "4"}
        for t, row in sd["by_t"].items():
            assert row["is_headline"] == (int(t) == 2)
            assert 0.0 <= row["overall"] <= 1.0
            assert set(row["by_k"]) == {str(k) for k in range(1, 9)} if split == "iid" else True
            assert row["cost"]["mean_no_cache_flops"] >= row["cost"]["mean_kv_cache_flops"] > 0
            assert row["cost"]["cost_kind_no_cache"] == "no_kv_cache_actual"
            assert row["cost"]["cost_kind_kv_cache"] == "kv_cache_optimistic_hypothetical"
            cs = row["cycle_shortcut"]
            assert cs["t"] == int(t)
            assert 0 <= cs["n_noncoincident"] <= 24
            if cs["n_noncoincident"] > 0:
                assert 0.0 <= cs["noncoincident_accuracy"] <= 1.0
            if split == "ood_long" and int(t) == 1:
                # all k=13..16 > 1, and t=1 < k so cycle coincidence is evaluated
                assert cs["n_examples_t_lt_k"] == 24
                assert cs["coincidence_rate_among_t_lt_k"] >= 0.0
        assert sd["headline"] == sd["by_t"]["2"]
    # looped sweep at t > R_train works (t=4 > 2)
    assert "4" in dev["splits"]["iid"]["by_t"]

    std2 = json.loads((out_dir / "conditions" / "std_c_r2__s0.json").read_text(encoding="utf-8"))
    assert std2["evaluation"]["direct"]["loop_sweep"] == [1, 2]
    stdp = json.loads((out_dir / "conditions" / "std_p__s0.json").read_text(encoding="utf-8"))
    assert stdp["evaluation"]["direct"]["loop_sweep"] == [1]
    # std_p matches the parameter count of the tiny looped_r8 target (same as tiny looped_r2: 3856)
    assert stdp["cond"]["param_match"]["target_params"] == lr2["params"]
    assert stdp["cond"]["param_match"]["params"] == stdp["params"]

    cot1 = json.loads((out_dir / "conditions" / "cot_l1__s0.json").read_text(encoding="utf-8"))
    cev = cot1["evaluation"]["cot"]
    assert cev["budgets"] == [0, 1, 2]
    for split in ("iid", "ood_mid", "ood_long"):
        sd = cev["splits"][split]
        assert sd["n"] == 24 and set(sd["by_budget"]) == {"0", "1", "2"}
        for b, brow in sd["by_budget"].items():
            ov = brow["overall"]
            assert 0.0 <= ov["final_accuracy"] <= 1.0
            assert ov["forced_marker_rate"] == 1.0 if b == "0" else 0.0 <= ov["forced_marker_rate"] <= 1.0
            assert abs(ov["forced_marker_rate"] + ov["marker_emitted_rate"] - 1.0) < 1e-9
            assert brow["cost"]["mean_no_cache_flops"] >= brow["cost"]["mean_kv_cache_flops"] > 0
    assert cot1["train"]["epochs"] == 1 and cot1["sample_stats"]["n_truncated"] >= 0

    # npz arrays
    with np.load(out_dir / "conditions" / "looped_r2__s0.npz") as z:
        assert z["direct__iid__t2__pred"].shape == (24,)
        assert z["direct__iid__t2__correct"].shape == (24,)
        assert z["direct__ood_long__t4__no_cache_flops"].shape == (24,)
        assert z["direct__iid__t2__pred"].dtype == np.int8
        assert z["direct__ood_long__t1__noncoincident"].shape == (24,)
    with np.load(out_dir / "conditions" / "cot_l1__s0.npz") as zc:
        assert zc["cot__iid__T1__final_correct"].shape == (24,)
        assert zc["cot__iid__T0__trace_len"].shape == (24,) and np.all(zc["cot__iid__T0__trace_len"] == 0)
        assert np.all(zc["cot__iid__T0__forced_marker"])

    # ----- summary.json / md / csv -----
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert len(summary["runs"]) == 4
    # direct rows: looped_r2 4t, std_c_r2 2t, std_p 1t -> 7 t-values x 3 splits = 21
    assert len(summary["direct_rows"]) == 21
    assert len(summary["cot_rows"]) == 9
    assert len(summary["aggregates"]["direct_headline"]) == 9
    assert len(summary["aggregates"]["cot"]) == 9
    for row in summary["direct_rows"] + summary["cot_rows"]:
        assert row["mean_no_cache_flops"] >= row["mean_kv_cache_flops"] > 0
    for row in summary["direct_rows"]:
        assert 0.0 <= row["accuracy"] <= 1.0
        assert "noncoincident_accuracy" in row and "coincidence_rate_overall" in row and "n_noncoincident" in row
        if row["noncoincident_accuracy"] is not None:
            assert 0.0 <= row["noncoincident_accuracy"] <= 1.0
        assert 0.0 <= row["coincidence_rate_overall"] <= 1.0
    for rec in summary["aggregates"]["direct_loop_sweep"]:
        assert "noncoincident_accuracy_mean" in rec and "coincidence_rate_overall_mean" in rec
    for row in summary["cot_rows"]:
        assert 0.0 <= row["final_accuracy"] <= 1.0
    # by-k sums equal n
    for split in ("iid", "ood_mid", "ood_long"):
        rows = [r for r in summary["direct_by_k_rows"] if r["run_id"] == "looped_r2__s0" and r["split"] == split and r["t"] == 2]
        assert sum(r["n"] for r in rows) == 24
        assert abs(sum(r["accuracy"] * r["n"] for r in rows) / 24 - next(
            r["accuracy"] for r in summary["direct_rows"] if r["run_id"] == "looped_r2__s0" and r["split"] == split and r["t"] == 2
        )) < 1e-9
    md = (out_dir / "summary.md").read_text(encoding="utf-8")
    for needle in ["## Conditions", "## Direct models", "## CoT baselines", "## Cost conventions", "## Diagnostics", "looped_r2", "cot_l1"]:
        assert needle in md, needle
    with (out_dir / "direct_metrics.csv").open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 21 and "mean_no_cache_flops" in rows[0] and "mean_kv_cache_flops" in rows[0]
    with (out_dir / "cot_metrics.csv").open("r", encoding="utf-8") as f:
        crows = list(csv.DictReader(f))
    assert len(crows) == 9 and "final_accuracy" in crows[0]
    with (out_dir / "training_runs.csv").open("r", encoding="utf-8") as f:
        train_rows = list(csv.DictReader(f))
    assert len(train_rows) == 4

    # ----- diagnostics aggregate -----
    agg = json.loads((out_dir / "diagnostics" / "aggregate.json").read_text(encoding="utf-8"))
    assert agg["condition"] == "looped_r2" and agg["seed_index"] == 0 and agg["t_max"] == 2
    assert agg["model_spec"]["variant"] == "looped"
    assert agg["selection"]["n_selected"] == 8
    assert sorted(int(k) for k in agg["selection"]["by_k"]) == list(range(1, 9))
    assert agg["pca"]["n_components"] == 2 and agg["pca"]["n_samples"] == 8 * 2
    evr = agg["pca"]["explained_variance_ratio"]
    assert len(evr) == 2 and all(0.0 <= v <= 1.0 for v in evr) and sum(evr) <= 1.0 + 1e-9
    assert len(agg["pca"]["coords"]) == 8
    for uid, coords in agg["pca"]["coords"].items():
        assert len(coords) == 2 and all(len(pt) == 2 for pt in coords)
    ll = agg["loopwise_logit_lens_iid"]
    assert len(ll) == 2 and [r["t"] for r in ll] == [1, 2]
    assert ll[0]["n"] == 24 and ll[0]["accuracy_t_le_k"] is not None and 0.0 <= ll[0]["accuracy_t_le_k"] <= 1.0
    assert ll[1]["n"] == 21 and 0.0 <= ll[1]["accuracy_t_le_k"] <= 1.0
    probes = agg["linear_probes"]
    assert len(probes) == 2 and [p["t"] for p in probes] == [1, 2]
    for p in probes:
        assert p["status"] in {"ok"} or "skipped" in p["status"]
        if p["status"] == "ok":
            assert 0.0 <= p["test_accuracy"] <= 1.0 and 0.0 <= p["train_accuracy"] <= 1.0
            assert p["n_train"] + p["n_test"] == p["n"]
    assert isinstance(agg["probe_split"]["n_unique_tables"], int)
    att = agg["attention_lookup"]["by_loop"]
    assert len(att) == 2 and [r["t"] for r in att] == [1, 2]
    for rec in att:
        assert rec["n_examples"] == 8 and rec["n_heads"] == 4
        assert len(rec["per_head"]) == 4
        for h in rec["per_head"]:
            assert len(h["table_mass_mean"]) == 6
            assert 0.0 <= h["alignment_rate"] <= 1.0
            assert abs(sum(h["table_mass_mean"]) + h["other_mass_mean"] - 1.0) < 1e-3
        mh = rec["mean_head"]
        assert len(mh["table_mass_mean"]) == 6
        assert 0.0 <= mh["alignment_rate"] <= 1.0
        assert abs(sum(mh["table_mass_mean"]) + mh["other_mass_mean"] - 1.0) < 1e-3
        assert 0.0 <= mh["target_table_mass_mean"] <= 1.0
    assert agg["saved_evaluation_reference"]["headline_t"] == 2
    assert agg["saved_evaluation_reference"]["splits"]["iid"]["headline_accuracy"] == pytest.approx(
        dev["splits"]["iid"]["headline"]["overall"]
    )
    assert len(agg["selected_logit_lens"]) == 2

    # ----- diagnostics examples -----
    ex_payload = json.loads((out_dir / "diagnostics" / "examples.json").read_text(encoding="utf-8"))
    assert len(ex_payload["vocab"]) == 50
    assert ex_payload["prompt_layout"]["table_positions_absolute"] == [2, 3, 4, 5, 6, 7]
    exs_out = ex_payload["examples"]
    assert len(exs_out) == 8 and {e["k"] for e in exs_out} == set(range(1, 9))
    for e in exs_out:
        assert len(e["prompt_tokens"]) == 12 + e["k"]
        assert e["prompt_tokens"][-1] == T.QUERY
        assert len(e["trajectory"]) == 3 and e["trajectory"][0] == e["start"]
        assert len(e["loops"]) == 2
        P = len(e["prompt_tokens"])
        for ti, lp in enumerate(e["loops"]):
            assert lp["t"] == ti + 1
            assert len(lp["hidden"]) == 16 and all(np.isfinite(v) for v in lp["hidden"])
            assert lp["hidden_norm"] > 0 and lp["delta_norm"] > 0
            llp = lp["logit_lens"]
            assert 0 <= llp["top_value"] <= 5 and llp["top_value_token"] == T.VALUE_BASE + llp["top_value"]
            assert 0.0 <= llp["full_prob"] <= 1.0 + 1e-6 and 0.0 <= llp["value_prob"] <= 1.0 + 1e-6
            assert llp["true_x_t"] == e["trajectory"][ti + 1]
            assert llp["within_k"] == (ti + 1 <= e["k"])
            assert lp["pointer_for_lookup"] == e["trajectory"][ti]
            aq = np.asarray(lp["attention_query"], dtype=np.float64)
            assert aq.shape == (4, P)
            assert np.allclose(aq.sum(axis=1), 1.0, atol=1e-4)
            tm = np.asarray(lp["attention_table_mass"], dtype=np.float64)
            assert tm.shape == (4, 6)
            assert np.allclose(tm.sum(axis=1) + np.asarray(lp["attention_other_mass"]), 1.0, atol=1e-3)
            aligned = np.asarray(lp["aligned_by_head"], dtype=bool)
            assert aligned.tolist() == (tm.argmax(axis=1) == lp["pointer_for_lookup"]).tolist()

    # ----- resume without force skips runs -----
    mt_loop = (out_dir / "conditions" / "looped_r2__s0.json").stat().st_mtime_ns
    mt_std = (out_dir / "conditions" / "std_c_r2__s0.json").stat().st_mtime_ns
    mt_ckpt = (out_dir / "checkpoints" / "looped_r2__s0.pt").stat().st_mtime_ns
    rc2 = run_mod.main(["--config", str(cfg_path), "--output-dir", str(out_dir), "--device", "cpu"])
    assert rc2 == 0
    log_text = (out_dir / "run.log").read_text(encoding="utf-8")
    assert "[skip] looped_r2__s0" in log_text
    assert (out_dir / "conditions" / "looped_r2__s0.json").stat().st_mtime_ns == mt_loop
    assert (out_dir / "conditions" / "std_c_r2__s0.json").stat().st_mtime_ns == mt_std
    assert (out_dir / "checkpoints" / "looped_r2__s0.pt").stat().st_mtime_ns == mt_ckpt

    # ----- --only + --force recomputes only the selected condition -----
    time.sleep(0.01)
    rc3 = run_mod.main(["--config", str(cfg_path), "--output-dir", str(out_dir), "--device", "cpu", "--only", "looped_r2", "--force"])
    assert rc3 == 0
    assert (out_dir / "checkpoints" / "looped_r2__s0.pt").stat().st_mtime_ns != mt_ckpt
    assert (out_dir / "conditions" / "looped_r2__s0.json").stat().st_mtime_ns != mt_loop
    assert (out_dir / "conditions" / "std_c_r2__s0.json").stat().st_mtime_ns == mt_std
    rm3 = json.loads((out_dir / "run_meta.json").read_text(encoding="utf-8"))
    assert rm3["runs_selected"] == ["looped_r2__s0"]

    # ----- --skip-diagnostics works and standalone diagnostics CLI works -----
    rc4 = run_mod.main(["--config", str(cfg_path), "--output-dir", str(out_dir), "--device", "cpu", "--only", "std_c_r2", "--skip-diagnostics"])
    assert rc4 == 0
    rc5 = diag_mod.main(["--config", str(cfg_path), "--output-dir", str(out_dir), "--device", "cpu", "--seed-index", "0", "--n-examples", "8"])
    assert rc5 == 0
    agg2 = json.loads((out_dir / "diagnostics" / "aggregate.json").read_text(encoding="utf-8"))
    assert agg2["runtime_seconds"] > 0 and agg2["selection"]["n_selected"] == 8


def test_scaling_cli_runs_single_condition(tmp_path: Path):
    cfg_path = _tiny_cfg(tmp_path)
    base = load_config(cfg_path)
    # write base config without private keys so scaling save works cleanly
    base_path = tmp_path / "base_clean.json"
    _write_json(base_path, {k: v for k, v in base.items() if not k.startswith("_")})
    out_dir = tmp_path / "scaling_loops"
    rc = scaling_mod.main(
        [
            "--config", str(base_path), "--suite", "loops", "--output-dir", str(out_dir),
            "--device", "cpu", "--seeds", "0", "--only", "looped_r1",
        ]
    )
    assert rc == 0
    assert (out_dir / "scaling_config.json").exists()
    assert (out_dir / "conditions" / "looped_r1__s0.json").exists()
    assert (out_dir / "summary.json").exists()
    scfg = json.loads((out_dir / "scaling_config.json").read_text(encoding="utf-8"))
    assert scfg["name"] == "scaling_loops" and len(scfg["conditions"]) == 6


# ---------------------------------------------------------------------------
# Pilot-retry variants: adaptive-k loops + latent auxiliary supervision
# ---------------------------------------------------------------------------
def test_pilot_retry_config_and_new_variant_expansion():
    cfg = load_config("phase2/configs/pilot_retry.json")
    pilot = load_config("phase2/configs/pilot.json")
    assert validation_errors(cfg) == []
    assert cfg["name"] == "pilot_retry"
    assert cfg["output_dir"] == "results/phase2/iteration/pilot_retry"
    assert cfg["seeds"] == [0] and cfg["seed"] == pilot["seed"]
    assert cfg["data"]["train_size"] == 6000
    assert cfg["data"]["eval_sizes"] == {"iid": 2000, "ood_mid": 2000, "ood_long": 2000}
    assert cfg["model"]["d_model"] == 64 and cfg["model"]["n_heads"] == 4 and cfg["model"]["d_ff"] == 128
    assert cfg["model"]["loop_enc_scale"] == 0.1
    assert cfg["training"]["epochs"] == 40 and cfg["training"]["batch_size"] == 128 and cfg["training"]["lr"] == 0.002
    conds = {c["id"]: c for c in expand_conditions(cfg)}
    assert list(conds) == ["looped_adaptive", "looped_r8_aux", "looped_adaptive_aux"]
    pilot_r8 = {c["id"]: c for c in expand_conditions(pilot)}["looped_r8"]
    for cid, arch, tmode, emode, aux_mode, sweep in [
        ("looped_adaptive", "looped_adaptive", "adaptive_k", "adaptive_k", None, list(range(1, 17))),
        ("looped_r8_aux", "looped_aux", "aux_fixed", "fixed_t", "fixed_R", list(range(1, 9))),
        ("looped_adaptive_aux", "looped_adaptive_aux", "aux_adaptive", "adaptive_k", "adaptive_k", list(range(1, 17))),
    ]:
        c = conds[cid]
        assert c["arch"] == arch and c["variant"] == "looped" and c["target"] == "direct"
        assert c["params"] == 40000 and c["spec"]["n_layers"] == 8
        assert c["training_mode"] == tmode and c["eval_mode"] == emode
        assert c["loop_sweep"] == sweep
        assert c["seed_offset"] == pilot_r8["seed_offset"] == 8
        if aux_mode is None:
            assert c["aux"] is None
        else:
            assert c["aux"] == {"mode": aux_mode, "lambda": 1.0}
        if emode == "adaptive_k":
            assert c["headline_t"] is None and c["headline_mode"] == "k"
        else:
            assert c["headline_t"] == 8 and c["headline_mode"] == "fixed_t"
    # runs share the same run seed as pilot looped_r8 seed 0 for comparability
    runs = expand_runs(cfg)
    pilot_runs = {r["run_id"]: r for r in expand_runs(pilot)}
    assert len(runs) == 3
    assert all(r["seed"] == pilot_runs["looped_r8__s0"]["seed"] for r in runs)
    assert runs[0]["seed"] == 20261226 + 8
    # diagnostics hook lists all three targets
    assert [t["condition"] for t in resolve_diag_targets(cfg["diagnostics"])] == [
        "looped_adaptive", "looped_r8_aux", "looped_adaptive_aux"
    ]
    assert all(t["seed_index"] == 0 for t in resolve_diag_targets(cfg["diagnostics"]))
    # invalid aux configs rejected at expansion
    bad = copy.deepcopy(cfg)
    bad["conditions"] = [{"id": "bad_aux_cot", "arch": "looped_aux", "n_layers": 8, "target": "cot", "seed_offset": 1}]
    with pytest.raises(ValueError):
        expand_conditions(bad)
    bad2 = copy.deepcopy(cfg)
    bad2["conditions"] = [{"id": "bad_aux_neg", "arch": "looped_aux", "n_layers": 8, "target": "direct", "aux_lambda": -1.0, "seed_offset": 1}]
    with pytest.raises(ValueError):
        expand_conditions(bad2)


def test_resolve_diag_targets_forms():
    assert resolve_diag_targets({"condition": "looped_r8", "seed_index": 0}) == [{"condition": "looped_r8", "seed_index": 0}]
    assert resolve_diag_targets({}) == [{"condition": "looped_r8", "seed_index": 0}]
    t1 = resolve_diag_targets({"targets": [{"condition": "looped_r8", "seed_index": 0}, {"condition": "looped_adaptive_aux", "seed_index": 1}]})
    assert t1 == [{"condition": "looped_r8", "seed_index": 0}, {"condition": "looped_adaptive_aux", "seed_index": 1}]
    t2 = resolve_diag_targets({"conditions": ["looped_r8", "looped_adaptive_aux"], "seed_index": 2})
    assert t2 == [{"condition": "looped_r8", "seed_index": 2}, {"condition": "looped_adaptive_aux", "seed_index": 2}]
    # dedupes while preserving order
    t3 = resolve_diag_targets({"targets": [{"condition": "a"}, {"condition": "a", "seed_index": 0}, {"condition": "b"}]})
    assert t3 == [{"condition": "a", "seed_index": 0}, {"condition": "b", "seed_index": 0}]


def _tiny_retry_cfg(tmp_path: Path) -> Path:
    cfg = copy.deepcopy(load_config("phase2/configs/pilot_retry.json"))
    cfg.pop("_config_path", None)
    cfg["name"] = "test_tiny_retry"
    cfg["model"].update({"d_model": 16, "d_ff": 32, "n_heads": 4})
    cfg["data"].update({"train_size": 96, "eval_sizes": {"iid": 24, "ood_mid": 24, "ood_long": 24}})
    cfg["training"].update({"epochs": 1, "batch_size": 32, "log_every": 1, "eval_batch_size": 24})
    cfg["evaluation"]["direct_loop_sweep"] = [1, 2, 3, 4]
    cfg["conditions"] = [
        {"id": "looped_adaptive", "arch": "looped_adaptive", "n_layers": 2, "target": "direct", "seed_offset": 8,
         "loop_sweep": [1, 2, 3, 4]},
        {"id": "looped_r8_aux", "arch": "looped_aux", "n_layers": 2, "aux_lambda": 1.0, "target": "direct", "seed_offset": 8,
         "loop_sweep": [1, 2]},
        {"id": "looped_adaptive_aux", "arch": "looped_adaptive_aux", "n_layers": 2, "aux_lambda": 1.0, "target": "direct",
         "seed_offset": 8, "loop_sweep": [1, 2, 3, 4]},
    ]
    cfg["diagnostics"] = {
        "enabled": True,
        "targets": [
            {"condition": "looped_adaptive", "seed_index": 0},
            {"condition": "looped_r8_aux", "seed_index": 0},
            {"condition": "looped_adaptive_aux", "seed_index": 0},
        ],
        "n_examples": 8,
        "include_ood_examples": True,
        "probe_train_fraction": 0.7,
    }
    cfg["seeds"] = [0]
    cfg_path = tmp_path / "tiny_retry_cfg.json"
    _write_json(cfg_path, cfg)
    return cfg_path


def test_end_to_end_adaptive_aux_pipeline_and_diagnostics_targets(tmp_path: Path):
    cfg_path = _tiny_retry_cfg(tmp_path)
    out_dir = tmp_path / "out_retry"
    rc = run_mod.main(["--config", str(cfg_path), "--output-dir", str(out_dir), "--device", "cpu"])
    assert rc == 0

    # ----- per-condition artifacts & schemas -----
    ad = json.loads((out_dir / "conditions" / "looped_adaptive__s0.json").read_text(encoding="utf-8"))
    assert ad["cond"]["eval_mode"] == "adaptive_k" and ad["cond"]["training_mode"] == "adaptive_k"
    assert ad["train"]["adaptive"] is True and ad["train"]["aux"] is None
    dev = ad["evaluation"]["direct"]
    assert dev["eval_mode"] == "adaptive_k" and dev["headline_mode"] == "k" and dev["headline_t"] is None
    assert dev["loop_sweep"] == [1, 2, 3, 4]
    for split in ("iid", "ood_mid", "ood_long"):
        sd = dev["splits"][split]
        assert sd["n"] == 24 and set(sd["by_t"]) == {"1", "2", "3", "4"}
        assert all(row["is_headline"] is False for row in sd["by_t"].values())
        hl = sd["headline"]
        assert hl["t"] == "k" and hl["is_headline"] is True
        assert hl["cycle_shortcut"]["t"] == "k" and hl["cycle_shortcut"]["n_examples_t_lt_k"] == 0
        assert hl["cycle_shortcut"]["n_noncoincident"] == 24
        assert hl["cost"]["mean_no_cache_flops"] >= hl["cost"]["mean_kv_cache_flops"] > 0
        assert sum(v["n"] for v in hl["by_k"].values()) == 24
    with np.load(out_dir / "conditions" / "looped_adaptive__s0.npz") as z:
        assert z["direct__iid__k__pred"].shape == (24,)
        assert z["direct__iid__k__noncoincident"].all()
        assert z["direct__ood_long__k__no_cache_flops"].shape == (24,)
        assert z["direct__iid__t4__correct"].shape == (24,)

    ax = json.loads((out_dir / "conditions" / "looped_r8_aux__s0.json").read_text(encoding="utf-8"))
    assert ax["cond"]["training_mode"] == "aux_fixed" and ax["cond"]["aux"] == {"mode": "fixed_R", "lambda": 1.0}
    assert ax["train"]["aux"] == {"mode": "fixed_R", "lambda": 1.0}
    for rec in ax["train"]["loss_history"]:
        assert np.isfinite(rec["mean_final_loss"]) and np.isfinite(rec["mean_aux_loss"])
    dev_ax = ax["evaluation"]["direct"]
    assert dev_ax["eval_mode"] == "fixed_t" and dev_ax["headline_t"] == 2
    assert dev_ax["loop_sweep"] == [1, 2]
    assert dev_ax["splits"]["iid"]["headline"] == dev_ax["splits"]["iid"]["by_t"]["2"]
    assert dev_ax["splits"]["iid"]["headline"]["is_headline"] is True

    aa = json.loads((out_dir / "conditions" / "looped_adaptive_aux__s0.json").read_text(encoding="utf-8"))
    assert aa["cond"]["training_mode"] == "aux_adaptive" and aa["cond"]["eval_mode"] == "adaptive_k"
    assert aa["cond"]["aux"] == {"mode": "adaptive_k", "lambda": 1.0}
    assert aa["train"]["adaptive"] is True and aa["train"]["aux"]["mode"] == "adaptive_k"
    for rec in aa["train"]["loss_history"]:
        assert np.isfinite(rec["mean_final_loss"]) and np.isfinite(rec["mean_aux_loss"])
    dev_aa = aa["evaluation"]["direct"]
    assert dev_aa["eval_mode"] == "adaptive_k" and dev_aa["headline_t"] is None
    assert dev_aa["splits"]["iid"]["headline"]["t"] == "k"

    # ----- summary.json / csv / md -----
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    drow = summary["direct_rows"]
    # sweep rows: adaptive 4t x 3 = 12 + 3 adaptive headlines = 15; aux 2t x 3 = 6; adaptive_aux 15 -> 36
    assert len(drow) == 36, len(drow)
    adapt_rows = [r for r in drow if r["eval_mode"] == "adaptive_k"]
    assert len(adapt_rows) == 30  # 2 adaptive conditions x (12 sweep + 3 headline)
    hl_rows = [r for r in drow if r["is_headline"]]
    assert len(hl_rows) == 9  # 3 conditions x 3 splits
    assert len([r for r in hl_rows if r["t"] == "k"]) == 6
    assert len({(r["condition_id"], r["split"]) for r in hl_rows if r["t"] == "k"}) == 6
    assert all(r["t"] == 2 for r in hl_rows if r["condition_id"] == "looped_r8_aux")
    for r in drow:
        assert r["mean_no_cache_flops"] >= r["mean_kv_cache_flops"] > 0
        assert 0.0 <= r["accuracy"] <= 1.0
    # adaptive headline never has cycle-coincident examples
    for r in hl_rows:
        if r["t"] == "k":
            assert r["coincidence_rate_overall"] == 0.0 and r["n_noncoincident"] == 24
            assert r["noncoincident_accuracy"] == pytest.approx(r["accuracy"])
    assert len(summary["aggregates"]["direct_headline"]) == 9
    sweep_agg = summary["aggregates"]["direct_loop_sweep"]
    assert all(isinstance(r["t"], int) for r in sweep_agg)
    assert len(sweep_agg) == (4 * 3) + (2 * 3) + (4 * 3)  # 30
    # by-k rows for adaptive headline sum to n per split
    for split in ("iid", "ood_mid", "ood_long"):
        rows = [r for r in summary["direct_by_k_rows"]
                if r["run_id"] == "looped_adaptive_aux__s0" and r["split"] == split and r["t"] == "k"]
        assert sum(r["n"] for r in rows) == 24
        hl = next(r for r in hl_rows if r["condition_id"] == "looped_adaptive_aux" and r["split"] == split)
        assert abs(sum(r["accuracy"] * r["n"] for r in rows) / 24 - hl["accuracy"]) < 1e-9
    md = (out_dir / "summary.md").read_text(encoding="utf-8")
    assert "looped_adaptive_aux" in md and "k (adaptive)" in md
    assert md.count("### Diagnostics target") == 3
    assert "`looped_adaptive_aux`" in md
    with (out_dir / "direct_metrics.csv").open("r", encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))
    assert len(csv_rows) == 36
    assert any(r["t"] == "k" for r in csv_rows)
    with (out_dir / "direct_by_k.csv").open("r", encoding="utf-8") as f:
        bk_rows = list(csv.DictReader(f))
    assert len(bk_rows) == 192
    assert any(r["t"] == "k" for r in bk_rows)

    # ----- multi-target diagnostics -----
    assert not (out_dir / "diagnostics" / "aggregate.json").exists()
    for cid, arch in [("looped_adaptive", "looped_adaptive"), ("looped_r8_aux", "looped_aux"), ("looped_adaptive_aux", "looped_adaptive_aux")]:
        dd = out_dir / "diagnostics" / cid
        assert (dd / "aggregate.json").exists() and (dd / "examples.json").exists()
        agg = json.loads((dd / "aggregate.json").read_text(encoding="utf-8"))
        assert agg["condition"] == cid and agg["variant_info"]["arch"] == arch
        assert len(agg["loopwise_logit_lens_iid"]) == 2
        assert len(agg["linear_probes"]) == 2
        assert agg["attention_lookup"]["by_loop"][0]["n_heads"] == 4
        assert agg["selection"]["n_selected"] == 8
        assert agg["saved_evaluation_reference"]["eval_mode"] == (
            "adaptive_k" if cid != "looped_r8_aux" else "fixed_t"
        )
        ex_payload = json.loads((dd / "examples.json").read_text(encoding="utf-8"))
        assert len(ex_payload["examples"]) == 8
        for e in ex_payload["examples"]:
            assert len(e["loops"]) == 2 and all(torch.isfinite(torch.tensor(lp["hidden"])).all() for lp in e["loops"])
    rm = json.loads((out_dir / "run_meta.json").read_text(encoding="utf-8"))
    assert rm["diagnostics"]["ran"] is True and len(rm["diagnostics"]["targets"]) == 3
    assert all(t["ran"] for t in rm["diagnostics"]["targets"])
    assert rm["diagnostics"]["targets"][0]["files"][0] == "diagnostics/looped_adaptive/aggregate.json"
    sd = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))["diagnostics"]
    assert len(sd["targets"]) == 3 and {t["condition"] for t in sd["targets"]} == {"looped_adaptive", "looped_r8_aux", "looped_adaptive_aux"}

    # resume skips; diagnostics still rerun for all configured targets
    rc2 = run_mod.main(["--config", str(cfg_path), "--output-dir", str(out_dir), "--device", "cpu"])
    assert rc2 == 0
    log = (out_dir / "run.log").read_text(encoding="utf-8")
    assert "[skip] looped_adaptive_aux__s0" in log

    # explicit standalone diagnostics hook for a chosen condition + subdir
    rc3 = diag_mod.main([
        "--config", str(cfg_path), "--output-dir", str(out_dir), "--device", "cpu",
        "--condition", "looped_adaptive_aux", "--output-subdir", "extra_target",
    ])
    assert rc3 == 0
    agg_extra = json.loads((out_dir / "diagnostics" / "extra_target" / "aggregate.json").read_text(encoding="utf-8"))
    assert agg_extra["condition"] == "looped_adaptive_aux" and agg_extra["variant_info"]["adaptive"] is True


def test_full_proposed_config():
    cfg = load_config("phase2/configs/full_proposed.json")
    assert validation_errors(cfg) == []
    assert cfg["seeds"] == [0, 1, 2]
    assert cfg["data"]["train_size"] == 12000
    assert cfg["training"]["epochs"] == 40 and cfg["training"]["cot_overrides"]["epochs"] == 20
    assert cfg["model"]["loop_enc_scale"] == 0.1
    conds = {c["id"]: c for c in expand_conditions(cfg)}
    assert list(conds) == [
        "looped_r8", "looped_adaptive", "looped_r8_aux", "looped_adaptive_aux",
        "std_c_r8", "std_p", "cot_l1", "cot_l2",
    ]
    assert len(expand_runs(cfg)) == 24
    assert conds["looped_adaptive"]["eval_mode"] == "adaptive_k" and conds["looped_adaptive"]["aux"] is None
    assert conds["looped_r8_aux"]["aux"] == {"mode": "fixed_R", "lambda": 1.0}
    assert conds["looped_r8_aux"]["loop_sweep"] == list(range(1, 9))
    assert conds["looped_adaptive_aux"]["aux"] == {"mode": "adaptive_k", "lambda": 1.0}
    assert conds["looped_adaptive_aux"]["headline_t"] is None
    for cid in ("looped_r8", "looped_adaptive", "looped_r8_aux", "looped_adaptive_aux"):
        assert conds[cid]["seed_offset"] == 8
        assert conds[cid]["params"] == 40000
    targets = resolve_diag_targets(cfg["diagnostics"])
    assert [t["condition"] for t in targets] == [
        "looped_r8", "looped_adaptive", "looped_r8_aux", "looped_adaptive_aux"
    ]
    # full.json is now an exact alias of official.json (which adds hrt to full_proposed)
    from phase2.core.config import public_config

    official = load_config("phase2/configs/official.json")
    alias = load_config("phase2/configs/full.json")
    assert validation_errors(official) == [] and validation_errors(alias) == []
    assert public_config(official) == public_config(alias)
    assert {c["id"] for c in expand_conditions(official)} == {
        "looped_r8", "looped_adaptive", "looped_r8_aux", "looped_adaptive_aux", "hrt",
        "std_c_r8", "std_p", "cot_l1", "cot_l2",
    }
    assert len(expand_runs(official)) == 27


def test_summary_aggregates_multiseed_ranges_and_schema(tmp_path: Path):
    cfg = copy.deepcopy(load_config("phase2/configs/pilot_retry.json"))
    cfg.pop("_config_path", None)
    cfg["name"] = "test_multi"
    cfg["seeds"] = [0, 1]
    cfg["model"].update({"d_model": 16, "d_ff": 32, "n_heads": 4})
    cfg["data"].update({"train_size": 96, "eval_sizes": {"iid": 24, "ood_mid": 24, "ood_long": 24}})
    cfg["training"].update({"epochs": 1, "batch_size": 32, "log_every": 1, "eval_batch_size": 24, "cot_eval_batch_size": 24})
    cfg["training"]["cot_overrides"] = {"epochs": 1, "log_every": 1}
    cfg["evaluation"]["direct_loop_sweep"] = [1, 2]
    cfg["evaluation"]["cot_budgets"] = [0, 1, 2]
    cfg["conditions"] = [
        {"id": "looped_r8", "arch": "looped", "n_layers": 2, "target": "direct", "seed_offset": 8, "loop_sweep": [1, 2]},
        {"id": "looped_adaptive_aux", "arch": "looped_adaptive_aux", "n_layers": 2, "aux_lambda": 1.0,
         "target": "direct", "seed_offset": 8, "loop_sweep": [1, 2]},
        {"id": "cot_l1", "arch": "standard", "n_layers": 1, "target": "cot", "seed_offset": 41},
    ]
    cfg["diagnostics"] = {"enabled": False}
    cfg_path = tmp_path / "multi_cfg.json"
    _write_json(cfg_path, cfg)
    out_dir = tmp_path / "out_multi"
    rc = run_mod.main(["--config", str(cfg_path), "--output-dir", str(out_dir), "--device", "cpu", "--skip-diagnostics"])
    assert rc == 0
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["meta"]["summary_schema"] == "phase2-summary-v2"
    assert "aggregates_schema" in summary
    assert summary["diagnostics"] is None  # diagnostics skipped
    agg = summary["aggregates"]
    assert {"direct_headline", "direct_loop_sweep", "direct_by_k", "cot", "cot_by_k"} <= set(agg)

    def _sample_std(vals):
        m = sum(vals) / len(vals)
        return (sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) ** 0.5

    # direct headline: 2 direct conditions x 3 splits, 2 seeds, mean/SD/min/max present and consistent
    dhl = agg["direct_headline"]
    assert len(dhl) == 6
    for rec in dhl:
        assert rec["n_seeds"] == 2 and rec["seed_indices"] == [0, 1]
        vals = rec["accuracy_values"]
        assert len(vals) == 2
        assert rec["accuracy_mean"] == pytest.approx(sum(vals) / 2)
        assert rec["accuracy_std"] == pytest.approx(_sample_std(vals))
        assert rec["accuracy_min"] == pytest.approx(min(vals))
        assert rec["accuracy_max"] == pytest.approx(max(vals))
        nvals = [v for v in rec["noncoincident_accuracy_values"] if v is not None]
        assert rec["noncoincident_accuracy_mean"] == pytest.approx(sum(nvals) / len(nvals))
        assert rec["noncoincident_accuracy_min"] == pytest.approx(min(nvals))
        assert rec["noncoincident_accuracy_max"] == pytest.approx(max(nvals))
        for pref in ("no_cache_flops", "kv_cache_flops"):
            vv = rec[f"{pref}_values"]
            assert len(vv) == 2
            assert rec[f"{pref}_mean"] == pytest.approx(sum(vv) / 2)
            assert rec[f"{pref}_min"] == pytest.approx(min(vv))
            assert rec[f"{pref}_max"] == pytest.approx(max(vv))
            assert rec[f"{pref}_std"] == pytest.approx(_sample_std(vv))
    hl_adapt = [r for r in dhl if r["condition_id"] == "looped_adaptive_aux" and r["split"] == "ood_long"][0]
    assert hl_adapt["t"] == "k" and hl_adapt["eval_mode"] == "adaptive_k"
    assert hl_adapt["noncoincident_accuracy_mean"] == pytest.approx(hl_adapt["accuracy_mean"])
    # direct loop sweep: 2 conditions x 3 splits x 2 t = 12 rows, no adaptive headline rows
    sweep = agg["direct_loop_sweep"]
    assert len(sweep) == 12 and all(isinstance(r["t"], int) for r in sweep)
    for rec in sweep:
        assert rec["n_seeds"] == 2
        for key in ("accuracy", "noncoincident_accuracy", "coincidence_rate_overall"):
            assert rec[f"{key}_mean"] is not None
            assert rec[f"{key}_min"] <= rec[f"{key}_mean"] <= rec[f"{key}_max"]
        assert rec["no_cache_flops_mean"] >= rec["kv_cache_flops_mean"] > 0
    # direct by k: adaptive headline rows have t == "k"
    byk = agg["direct_by_k"]
    assert byk and all({"accuracy_mean", "accuracy_std", "accuracy_min", "accuracy_max"} <= set(r) for r in byk)
    adapt_k_hl = [r for r in byk if r["condition_id"] == "looped_adaptive_aux" and r["t"] == "k" and r["split"] == "iid"]
    assert len(adapt_k_hl) == 8 and all(r["is_headline"] for r in adapt_k_hl)
    assert all(r["n_seeds"] == 2 and r["accuracy_min"] <= r["accuracy_max"] for r in byk)
    # CoT aggregates
    cot = agg["cot"]
    assert len(cot) == 3 * 3  # 1 condition x 3 splits x 3 budgets
    for rec in cot:
        assert rec["n_seeds"] == 2
        for mk in ("final_accuracy", "mean_trace_len", "trace_prefix_exact_rate", "mean_no_cache_flops", "mean_kv_cache_flops"):
            assert rec[f"{mk}_mean"] is not None and rec[f"{mk}_min"] is not None and rec[f"{mk}_max"] is not None
            assert rec[f"{mk}_min"] - 1e-12 <= rec[f"{mk}_mean"] <= rec[f"{mk}_max"] + 1e-12
            assert rec[f"{mk}_std"] >= 0.0
        assert len(rec["final_accuracy_values"]) == 2
    cot_byk = agg["cot_by_k"]
    assert cot_byk and all({"final_accuracy_mean", "final_accuracy_min", "final_accuracy_max"} <= set(r) for r in cot_byk)

    # new aggregate CSVs exist and are consistent
    expected_csvs = [
        "direct_headline_aggregates.csv", "direct_loop_sweep_aggregates.csv", "direct_by_k_aggregates.csv",
        "cot_aggregates.csv", "cot_by_k_aggregates.csv",
    ]
    for name in expected_csvs:
        p = out_dir / name
        assert p.exists(), name
        with p.open("r", encoding="utf-8") as f:
            header = next(csv.reader(f))
        assert "n_seeds" in header and "seed_indices" in header
    with (out_dir / "direct_headline_aggregates.csv").open("r", encoding="utf-8") as f:
        hrows = list(csv.DictReader(f))
    assert len(hrows) == 6
    assert all(r["seed_indices"] == "0|1" and r["n_seeds"] == "2" for r in hrows)
    for col in ("accuracy_mean", "accuracy_std", "accuracy_min", "accuracy_max",
                "noncoincident_accuracy_mean", "no_cache_flops_min", "kv_cache_flops_max"):
        assert col in hrows[0] and hrows[0][col] != ""
    with (out_dir / "cot_aggregates.csv").open("r", encoding="utf-8") as f:
        crows = list(csv.DictReader(f))
    assert len(crows) == 9
    assert "final_accuracy_min" in crows[0] and "final_accuracy_max" in crows[0] and "mean_kv_cache_flops_std" in crows[0]
    md = (out_dir / "summary.md").read_text(encoding="utf-8")
    assert "Direct models - accuracy by k at headline t (mean over seeds)" in md
    assert "### OOD_LONG by k (headline)" in md
    assert "## Output files and summary schema" in md
    assert "[" in md and "]" in md  # min/max ranges shown for multi-seed headline cells
