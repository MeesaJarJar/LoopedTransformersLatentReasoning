"""Sanity tests for Phase 2 replication aggregation and KV-cache cost sensitivity.

Run from the project root:
  D:\\python312\\python.exe -m pytest phase2/replication/test_replication.py -q
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from phase2.replication.kv_cost_sensitivity import (  # noqa: E402
    ROW_ORDER,
    SEED_SPECS,
    cached_cot_flops,
    cached_decode_step_flops,
    cached_direct_flops,
    kv_closed_form_consecutive,
    no_cache_cot_path_flops,
    prefill_flops,
)
from src.flops import forward_flops  # noqa: E402
from src.models import ModelSpec, build_model  # noqa: E402
from src.tasks_coloring import N_NODES, PROMPT_LEN  # noqa: E402

OUT_DIR = REPO_ROOT / "results" / "phase2" / "replication"
REP_JSON = OUT_DIR / "replication_summary.json"
KV_JSON = OUT_DIR / "kv_sensitivity.json"

RATIO_KEY_MAP = {
    "cot_over_looped_flops_ratio": "cot_over_looped",
    "cot_over_std_c_flops_ratio": "cot_over_std_c",
    "std_c_over_looped_flops_ratio": "std_c_over_looped",
}


def _spec(variant: str = "standard", n_layers: int = 1, d_model: int = 64, d_ff: int = 128, vocab: int = 29) -> ModelSpec:
    return ModelSpec(
        task="coloring",
        variant=variant,
        vocab_size=vocab,
        max_seq_len=96,
        d_model=d_model,
        n_heads=4,
        d_ff=d_ff,
        n_layers=n_layers,
        dropout=0.0,
    )


# ---------------------------------------------------------------------------
# Analytic cost formula tests
# ---------------------------------------------------------------------------
def test_direct_cached_matches_theory_worked_example():
    spec = _spec("looped", n_layers=2)
    # THEORY.md worked check: colouring direct Looped-R2, P=17, G=6, L=2, d=64, h=128, V=29.
    assert cached_direct_flops(PROMPT_LEN, N_NODES, 2, spec) == 3164416
    assert sum(forward_flops(PROMPT_LEN + j, 2, spec) for j in range(N_NODES)) == 16946816
    assert cached_direct_flops(PROMPT_LEN, N_NODES, 2, spec) == kv_closed_form_consecutive(PROMPT_LEN, N_NODES, 2, spec)


def test_cot_worked_example_and_bounds():
    spec = _spec("standard", n_layers=8)
    nc = sum(forward_flops(s, 8, spec) for s in range(18, 24))
    assert nc == 70143872
    kv = cached_cot_flops(PROMPT_LEN, 8, spec, budget=0, trace_len=0, marker_emitted=False, forced_marker=True)
    assert kv == 13022592
    assert kv <= nc


@pytest.mark.parametrize("num_blocks", [1, 2, 4, 8])
def test_cached_never_exceeds_no_cache_for_direct_and_cot_paths(num_blocks: int):
    spec = _spec("standard", n_layers=num_blocks)
    nc_direct = sum(forward_flops(PROMPT_LEN + j, num_blocks, spec) for j in range(N_NODES))
    kv_direct = cached_direct_flops(PROMPT_LEN, N_NODES, num_blocks, spec)
    assert 0 < kv_direct <= nc_direct
    # Direct closed form matches the prefill + decode-step sum definition.
    manual = prefill_flops(PROMPT_LEN, num_blocks, spec) + sum(
        cached_decode_step_flops(PROMPT_LEN + i, num_blocks, spec, with_head=True) for i in range(1, N_NODES)
    )
    assert kv_direct == manual
    # CoT forced T=0, forced T>0 and voluntary markers across budgets.
    for T in (0, 8, 16, 32, 64):
        cases = []
        if T == 0:
            cases.append((0, False, True))
        else:
            cases.append((T, False, True))  # forced cutoff
            for m in (0, 2, min(6, T - 1), T - 1):  # voluntary markers (even steps; path formula is generic)
                if 0 <= m < T:
                    cases.append((m, True, False))
        for t, me, fm in cases:
            nc = no_cache_cot_path_flops(PROMPT_LEN, num_blocks, spec, trace_len=t, marker_emitted=me, forced_marker=fm)
            kv = cached_cot_flops(
                PROMPT_LEN, num_blocks, spec, budget=T, trace_len=t, marker_emitted=me, forced_marker=fm
            )
            assert 0 < kv <= nc, (num_blocks, T, t, me, fm, kv, nc)


def test_forced_budget_cost_monotone_per_path():
    spec = _spec("standard", n_layers=8)
    kvs = [
        cached_cot_flops(PROMPT_LEN, 8, spec, budget=T, trace_len=T, marker_emitted=False, forced_marker=True)
        for T in (0, 8, 16, 32, 64)
    ]
    assert all(kvs[i] <= kvs[i + 1] for i in range(len(kvs) - 1))
    assert kvs[0] < kvs[1] < kvs[2] < kvs[3]
    ncs = [
        no_cache_cot_path_flops(PROMPT_LEN, 8, spec, trace_len=T, marker_emitted=False, forced_marker=True)
        for T in (0, 8, 16, 32, 64)
    ]
    assert all(ncs[i] <= ncs[i + 1] for i in range(len(ncs) - 1))


def test_cached_cost_independent_of_weights_only_spec():
    # Cost helper takes spec fields; sanity check d_model/n_heads consistency with ModelSpec / build_model.
    spec = _spec("looped", n_layers=4)
    model = build_model(spec)
    assert model.num_blocks == 4
    assert cached_direct_flops(PROMPT_LEN, N_NODES, model.num_blocks, spec) == cached_direct_flops(PROMPT_LEN, N_NODES, 4, spec)


# ---------------------------------------------------------------------------
# Output artifact invariant tests
# ---------------------------------------------------------------------------
def _load(path: Path):
    if not path.exists():
        pytest.fail(f"Missing artifact {path}; run phase2.replication.aggregate_replication and kv_cost_sensitivity first")
    return json.loads(path.read_text(encoding="utf-8"))


def test_replication_configs_only_change_name_seed_output_dir():
    default = json.loads((REPO_ROOT / "configs" / "default.json").read_text(encoding="utf-8"))
    for name in ("replication_seed_20261227.json", "replication_seed_20261228.json"):
        cfg = json.loads((REPO_ROOT / "phase2" / "replication" / "configs" / name).read_text(encoding="utf-8"))
        diff = [k for k in default if default[k] != cfg[k]]
        assert diff == ["name", "seed", "output_dir"]
        assert set(default) == set(cfg)
        assert cfg["output_dir"] == f"results/phase2/replication/seed_{cfg['seed']}"


def test_replication_summary_structure_and_official_verification():
    s = _load(REP_JSON)
    assert s["meta"]["seeds"] == [20261226, 20261227, 20261228]
    assert len(s["seeds"]) == 3
    for seed_meta in s["seeds"]:
        assert seed_meta["coloring_conditions_all_cuda"] is True
        assert seed_meta["n_coloring_conditions"] == 10
        assert seed_meta["n_coloring_checkpoints"] == 10
        assert seed_meta["oom_event_count"] == 0
        assert seed_meta["has_summary_json"] is True
        assert seed_meta["has_summary_md"] is True
    # No geometry in replication seeds; coloring was prepended for --only diversity.
    for seed in (20261227, 20261228):
        assert s["seeds"][[m["seed"] for m in s["seeds"]].index(seed)]["run_meta"]["experiments"] == ["coloring", "diversity"]
        assert not (REPO_ROOT / "results" / "phase2" / "replication" / f"seed_{seed}" / "exp1_geometry").exists()

    ov = s["cost_interpolation_no_cache"]["official_verification"]
    assert ov["passed"] is True
    assert ov["max_abs_diff"] <= 1e-9
    assert all(c["ok"] for c in ov["checks"])

    # Official summary direct match.
    official = json.loads((REPO_ROOT / "results" / "default" / "summary.json").read_text(encoding="utf-8"))
    for tkey in ("50pct", "80pct"):
        ref = official["coloring"]["cost_interpolation"]["targets"][tkey]
        got = s["cost_interpolation_no_cache"]["targets"][tkey]["per_seed"]["20261226"]
        for curve in ("looped", "std_c", "cot"):
            assert math.isclose(float(ref[curve]["flops"]), float(got[f"{curve}_flops"]), rel_tol=1e-12, abs_tol=1e-9)
        for rk, rv in ref["ratios"].items():
            assert math.isclose(float(rv), float(got["ratios"][RATIO_KEY_MAP[rk]]), rel_tol=1e-12, abs_tol=1e-9)

    # Coloring rows: 14 rows, 3 seeds each, stats coherent.
    rows = s["coloring"]["rows"]
    assert [r["row_id"] for r in rows] == [
        "looped_r1", "looped_r2", "looped_r4", "looped_r8",
        "std_c_r1", "std_c_r2", "std_c_r4", "std_c_r8",
        "std_p",
        "cot_std_c_r8__T0", "cot_std_c_r8__T8", "cot_std_c_r8__T16",
        "cot_std_c_r8__T32", "cot_std_c_r8__T64",
    ]
    for r in rows:
        v = r["metrics"]["valid_rate"]
        assert set(v["per_seed"]) == {"20261226", "20261227", "20261228"}
        vals = [v["per_seed"][k] for k in ("20261226", "20261227", "20261228")]
        assert math.isclose(v["mean"], sum(vals) / 3, rel_tol=1e-12)
        assert math.isclose(v["min"], min(vals), rel_tol=0, abs_tol=1e-15)
        assert math.isclose(v["max"], max(vals), rel_tol=0, abs_tol=1e-15)
        assert math.isclose(v["range"], v["max"] - v["min"], rel_tol=0, abs_tol=1e-15)
        assert v["sd"] >= 0
        fl = r["metrics"]["mean_inference_flops"]
        if r["mode"] == "direct":
            assert fl["identical_across_seeds"] is True
            assert all(math.isclose(fl["per_seed"][k], fl["per_seed"]["20261226"], rel_tol=1e-12) for k in fl["per_seed"])
    # Two extra seeds should vary for at least most conditions (they have different splits/init).
    varying_direct = sum(1 for r in rows if r["mode"] == "direct" and r["metrics"]["valid_rate"]["range"] > 0)
    assert varying_direct >= 1, "expected at least one direct condition to differ across seeds with different splits"
    # Official exact values.
    by_id = {r["row_id"]: r for r in rows}
    assert any(abs(by_id["looped_r1"]["metrics"]["valid_rate"]["per_seed"]["20261226"] - 0.583) < 1e-12 for _ in [0])

    # Cost ratios per seed + aggregate.
    for tkey in ("50pct", "80pct"):
        entry = s["cost_interpolation_no_cache"]["targets"][tkey]
        assert set(entry["per_seed"]) == {"20261226", "20261227", "20261228"}
        for rname in ("cot_over_looped", "cot_over_std_c", "std_c_over_looped"):
            st = entry["ratios_summary"][rname]
            assert st["n"] == 3
            assert st["min"] <= st["mean"] <= st["max"]
            assert st["range"] >= 0 and st["sd"] >= 0
        ag = entry["aggregate_curve"]
        assert ag["ratios"]["cot_over_looped"] > 1


def test_diversity_and_probe_rows():
    s = _load(REP_JSON)
    expected_rows = [
        "looped_r1", "looped_r2", "looped_r4", "looped_r8", "std_p", "std_c_r8",
        "cot_std_c_r8__T0", "cot_std_c_r8__T8", "cot_std_c_r8__T16", "cot_std_c_r8__T32", "cot_std_c_r8__T64",
    ]
    div = s["diversity"]["rows"]
    assert [r["row_id"] for r in div] == expected_rows
    for r in div:
        for m in (
            "raw_valid_rate", "frac_graphs_reached_target", "unique_valid_mean_given_valid",
            "coverage_mean_given_valid", "entropy_norm_mean_given_valid", "mean_flops_per_valid_answer",
        ):
            st = r["metrics"][m]
            assert st["n"] == 3
            vals = list(st["per_seed"].values())
            assert len(vals) == 3
            assert math.isclose(st["mean"], sum(vals) / 3, rel_tol=1e-12)
            assert st["min"] <= st["mean"] <= st["max"]
            assert st["sd"] >= 0
    probes = s["probes"]["rows"]
    assert [r["row_id"] for r in probes] == expected_rows
    # Probe counts must be per-seed and match the raw probe JSONs for every row/seed.
    seed_dirs = {
        "20261226": REPO_ROOT / "results" / "default",
        "20261227": REPO_ROOT / "results" / "phase2" / "replication" / "seed_20261227",
        "20261228": REPO_ROOT / "results" / "phase2" / "replication" / "seed_20261228",
    }
    raw_counts: dict[str, dict[str, tuple[int, int, int]]] = {}
    for seed, d in seed_dirs.items():
        raw_counts[seed] = {}
        for p in sorted((d / "exp3_side_tests" / "probes").glob("*.json")):
            pr = json.loads(p.read_text(encoding="utf-8"))
            raw_counts[seed][str(pr.get("row_id", p.stem))] = (
                int(pr["n_candidates"]), int(pr["n_train"]), int(pr["n_test"]),
            )
    for r in probes:
        assert r["violated_edges_n"] == 15
        assert "n_candidates" not in r, "counts must not be stored as a single constant"
        counts = r["counts"]
        for cname, idx in (("n_candidates", 0), ("n_train", 1), ("n_test", 2)):
            st = counts[cname]
            assert set(st["per_seed"]) == {"20261226", "20261227", "20261228"}
            vals = []
            for seed in ("20261226", "20261227", "20261228"):
                raw = raw_counts[seed][r["row_id"]][idx]
                assert st["per_seed"][seed] == raw, (r["row_id"], cname, seed, st["per_seed"][seed], raw)
                vals.append(raw)
            assert math.isclose(st["mean"], sum(vals) / 3, rel_tol=1e-12)
            assert st["min"] == min(vals) and st["max"] == max(vals)
            assert st["range"] == max(vals) - min(vals)
            assert st["sd"] is not None and st["sd"] >= 0
            assert st["identical_across_seeds"] is False
            assert len(set(vals)) == 3, f"expected probe counts to differ across seeds for {cname}"
        for seed in ("20261226", "20261227", "20261228"):
            assert counts["n_train"]["per_seed"][seed] + counts["n_test"]["per_seed"][seed] == counts["n_candidates"]["per_seed"][seed]
        for m in ("validity_auroc", "validity_accuracy", "violated_edge_macro_ap"):
            st = r["metrics"][m]
            assert st["n"] == 3
            assert 0.0 <= st["min"] <= st["mean"] <= st["max"] <= 1.0
            assert st["sd"] >= 0
    # Aggregate counts_by_seed and note.
    assert "counts_note" in s["probes"] and s["probes"]["counts_note"]
    for seed in ("20261226", "20261227", "20261228"):
        cbs = s["probes"]["counts_by_seed"][seed]
        ref = raw_counts[seed][expected_rows[0]]
        assert (cbs["n_candidates"], cbs["n_train"], cbs["n_test"]) == ref
    # probes_replication.csv must carry per-seed counts, not a single constant.
    import csv
    with (OUT_DIR / "probes_replication.csv").open("r", encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 11
    for seed in ("20261226", "20261227", "20261228"):
        assert f"n_candidates_seed_{seed}" in csv_rows[0]
        assert csv_rows[0][f"n_candidates_seed_{seed}"] == str(raw_counts[seed][expected_rows[0]][0])
    assert "n_candidates" not in csv_rows[0]
    # Caveats must be explicit, including regenerated per-seed datasets / data-sampling variance.
    text = " ".join(s["caveats"])
    for needle in (
        "n=3", "not high-powered confidence intervals", "conditional", "fixed-valid-sample",
        "regenerated with that seed", "data-sampling variance",
    ):
        assert needle.lower() in text.lower(), needle


def test_kv_sensitivity_verification_and_rows():
    kv = _load(KV_JSON)
    assert kv["meta"]["seeds"] == [20261226, 20261227, 20261228]
    v = kv["verification"]
    for key in (
        "json_match_passed", "path_no_cache_passed", "cached_le_no_cache_passed",
        "budget_monotonicity_passed", "direct_monotonicity_passed",
        "theory_worked_checks_passed", "official_summary_match_passed",
    ):
        assert v[key] is True, key
    assert v["max_validity_abs_diff"] <= 1e-12
    assert v["max_no_cache_rel_diff"] <= 1e-9
    assert v["max_path_no_cache_abs_diff"] <= 1e-6
    assert v["n_checkpoints"] == 30
    assert v["n_example_paths_checked"] == 3 * 14 * 1000
    assert v["min_cached_saving_flops"] >= 0

    rows = kv["rows"]
    assert [r["row_id"] for r in rows] == ROW_ORDER
    for r in rows:
        m = r["metrics"]
        for seed in ("20261226", "20261227", "20261228"):
            ps = r["per_seed"][seed]
            assert 0 < ps["mean_cached_flops"] <= ps["mean_no_cache_flops"]
            assert 0 < ps["cached_over_no_cache"] < 1
            assert 0.0 <= ps["valid_rate"] <= 1.0
        nc = m["mean_no_cache_flops"]
        cc = m["mean_cached_flops"]
        assert cc["max"] <= nc["min"] + 1e-6
        # Direct FLOPs identical across seeds (consecutive 6-token path, fixed spec).
        if r["mode"] == "direct":
            assert math.isclose(nc["range"], 0.0, abs_tol=1e-6)
            assert math.isclose(cc["range"], 0.0, abs_tol=1e-6)
    by_id = {r["row_id"]: r for r in rows}
    for seed in ("20261226", "20261227", "20261228"):
        assert by_id["looped_r2"]["per_seed"][seed]["mean_no_cache_flops"] == 16946816
        assert by_id["looped_r2"]["per_seed"][seed]["mean_cached_flops"] == 3164416
        assert by_id["cot_std_c_r8__T0"]["per_seed"][seed]["mean_no_cache_flops"] == 70143872
        assert by_id["cot_std_c_r8__T0"]["per_seed"][seed]["mean_cached_flops"] == 13022592
        # Budget monotonicity of mean costs (T=64 may differ slightly from T=32 when a
        # trace reaches the T=32 cutoff under one budget but emits the marker under T=64).
        cot_rows = [r for r in rows if r["kind"] == "cot"]
        assert [r["budget"] for r in cot_rows] == [0, 8, 16, 32, 64]
        ncs = [r["per_seed"][seed]["mean_no_cache_flops"] for r in cot_rows]
        ccs = [r["per_seed"][seed]["mean_cached_flops"] for r in cot_rows]
        assert all(ncs[i] <= ncs[i + 1] + 1e-6 for i in range(len(ncs) - 1))
        assert all(ccs[i] <= ccs[i + 1] + 1e-6 for i in range(len(ccs) - 1))
        assert ncs[-2] <= ncs[-1] + 1e-6 and ccs[-2] <= ccs[-1] + 1e-6


def test_kv_sensitivity_cost_interpolation_and_official_match():
    kv = _load(KV_JSON)
    official = json.loads((REPO_ROOT / "results" / "default" / "summary.json").read_text(encoding="utf-8"))
    cost = kv["cost_interpolation"]
    for tkey in ("50pct", "80pct"):
        ref = official["coloring"]["cost_interpolation"]["targets"][tkey]
        off = cost["no_cache"]["targets"][tkey]["per_seed"]["20261226"]
        for curve in ("looped", "std_c", "cot"):
            assert math.isclose(float(ref[curve]["flops"]), float(off[f"{curve}_flops"]), rel_tol=1e-12, abs_tol=1e-9)
        for rk, rv in ref["ratios"].items():
            assert math.isclose(float(rv), float(off["ratios"][RATIO_KEY_MAP[rk]]), rel_tol=1e-12, abs_tol=1e-9)
        for regime in ("no_cache", "cached"):
            entry = cost[regime]["targets"][tkey]
            for rname in ("cot_over_looped", "cot_over_std_c"):
                st = entry["ratios_summary"][rname]
                assert st["n"] == 3
                assert st["min"] <= st["mean"] <= st["max"]
                assert st["range"] >= 0 and st["sd"] >= 0
                vals = [entry["per_seed"][s]["ratios"][rname] for s in ("20261226", "20261227", "20261228")]
                assert math.isclose(st["mean"], sum(vals) / 3, rel_tol=1e-12)
            assert entry["aggregate_curve"]["ratios"]["cot_over_looped"] > 1
    # KV caching reduces the matched-validity CoT/direct ratios at both targets on every seed.
    for tkey in ("50pct", "80pct"):
        for rname in ("cot_over_looped", "cot_over_std_c"):
            for seed in ("20261226", "20261227", "20261228"):
                nc = cost["no_cache"]["targets"][tkey]["per_seed"][seed]["ratios"][rname]
                cc = cost["cached"]["targets"][tkey]["per_seed"][seed]["ratios"][rname]
                assert 1 < cc < nc, (tkey, rname, seed, nc, cc)
    # Cross-check against replication_summary no-cache interpolation.
    rep = _load(REP_JSON)
    for tkey in ("50pct", "80pct"):
        for seed in ("20261226", "20261227", "20261228"):
            for curve in ("looped", "std_c", "cot"):
                a = rep["cost_interpolation_no_cache"]["targets"][tkey]["per_seed"][seed][f"{curve}_flops"]
                b = cost["no_cache"]["targets"][tkey]["per_seed"][seed][f"{curve}_flops"]
                assert math.isclose(float(a), float(b), rel_tol=1e-12, abs_tol=1e-9)
    # Caveats explicit.
    text = " ".join(kv["caveats"]).lower()
    for needle in ("analytic", "not an implemented", "no-kv-cache ratios are inflated", "8-layer", "oracle"):
        assert needle in text, needle
