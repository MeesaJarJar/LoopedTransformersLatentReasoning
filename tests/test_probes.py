from __future__ import annotations

import random

import numpy as np
import torch

from src import tasks_coloring as C
from src.models import ModelSpec, build_model
from src.probes import build_probe_candidates, probe_input_tokens, run_probe_analysis


def _small_examples(n=24):
    pool = C.build_coloring_pool(2, 12, 40)
    data = C.split_coloring_dataset(pool, 0, 0, n, seed=12)
    return data["test"]


def test_probe_candidates_have_valid_labels_and_controlled_classes():
    examples = _small_examples(12)
    rows = build_probe_candidates(examples, seed=5)
    edges = np.asarray([C.mask_to_edge_bits(r["mask"]) for r in rows], dtype=np.bool_)
    colors = np.asarray([r["candidate"] for r in rows], dtype=np.int64)
    valid, _ = C.validity_and_violations(edges, colors)
    assert bool(valid.any()) and bool((~valid).any())
    by_graph: dict[int, list[bool]] = {}
    for row, v in zip(rows, valid.tolist()):
        by_graph.setdefault(row["graph_idx"], []).append(bool(v))
        assert C.is_valid_coloring(row["mask"], row["candidate"]) == bool(v)
    for graph_idx, vals in by_graph.items():
        # Every graph has the 6 valid color permutations of its oracle coloring.
        assert sum(vals) == 6
        assert (len(vals) - sum(vals)) >= 1
    # No duplicate candidates per graph.
    for graph_idx in by_graph:
        cands = [r["candidate"] for r in rows if r["graph_idx"] == graph_idx]
        assert len(cands) == len(set(cands))


def test_probe_native_format_sequences_obey_budget_prefix():
    rows = build_probe_candidates(_small_examples(6), seed=7)
    row = rows[0]
    L = len(row["trace_tokens"])
    colors = [C.COLOR_BASE + c for c in row["candidate"]]
    direct = probe_input_tokens(row, "direct")
    assert direct == row["prompt"] + colors
    for T in (0, 8, 16, 32, 64):
        seq = probe_input_tokens(row, "cot", T)
        expected_prefix = row["prompt"] + (row["trace_tokens"][:T] if T > 0 else [])
        assert seq == expected_prefix + [C.ANSWER_MARK] + colors
        assert len(seq) <= C.PROMPT_LEN + 40 + 1 + 6 <= C.MAX_SEQ_LEN
    # For T >= L the whole oracle trace is used; for T < L it is truncated at T.
    assert probe_input_tokens(row, "cot", 64)[len(row["prompt"]) : len(row["prompt"]) + L] == row["trace_tokens"]
    if L > 8:
        assert probe_input_tokens(row, "cot", 8)[len(row["prompt"]) + 8] == C.ANSWER_MARK


def test_probe_analysis_runs_on_tiny_model_and_reports_metrics():
    torch.manual_seed(0)
    examples = _small_examples(24)
    rows = build_probe_candidates(examples, seed=11)
    rng = random.Random(3)
    perm = list(range(len(examples)))
    rng.shuffle(perm)
    train_g = set(perm[:17])
    test_g = set(perm[17:])
    spec = ModelSpec("coloring", "looped", C.VOCAB_SIZE, C.MAX_SEQ_LEN, 32, 4, 64, 2, 0.0)
    model = build_model(spec).eval()
    for mode, budget in (("direct", None), ("cot", 0), ("cot", 8), ("cot", 32)):
        res = run_probe_analysis(model, rows, train_g, test_g, mode=mode, budget=budget, batch_size=128, device="cpu")
        assert res["n_candidates"] == len(rows)
        assert res["n_train"] + res["n_test"] == len(rows)
        assert res["validity"] is not None
        assert 0.0 <= res["validity"]["auroc"] <= 1.0
        assert 0.0 <= res["validity"]["accuracy"] <= 1.0
        ve = res["violated_edges"]
        assert ve["n_edges_evaluated"] >= 1
        assert 0.0 <= ve["macro_average_precision"] <= 1.0
        assert 0.0 <= ve["macro_auroc"] <= 1.0
        assert len(ve["per_edge"]) == ve["n_edges_evaluated"]
