"""Toy linear probes on hidden states (weak interpretability/monitoring proxy).

Probe inputs are controlled candidate colorings in each model's native answer
format:
* direct models: prompt + 6 candidate color tokens;
* CoT model at budget T: prompt + oracle_trace[:T] + ANSWER_MARK + 6 candidate
  color tokens (ANSWER_MARK is part of the native format).
Candidates per test graph: 6 valid color permutations of the oracle coloring
and invalid single-vertex recolorings. The feature is the final-layer hidden
state (after final LayerNorm) at the last answer token. A logistic regression
predicts (a) validity and (b) each violated edge (evaluated on graphs that
contain that edge). Train/test split is by graph.

These are deliberately weak proxies: they test linear decodability of a toy
property from a tiny model, not real-world monitorability or misalignment.
"""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from .tasks_coloring import (
    ANSWER_MARK,
    COLOR_BASE,
    EDGES,
    N_EDGES,
    N_NODES,
    is_valid_coloring,
    mask_to_prompt,
    validity_and_violations,
)
from .train import collate_samples


def build_probe_candidates(examples: list[dict[str, Any]], seed: int) -> list[dict[str, Any]]:
    """Controlled valid/invalid candidate colorings for each probe graph."""
    rng = random.Random(int(seed))
    rows: list[dict[str, Any]] = []
    color_perms = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    for graph_idx, ex in enumerate(examples):
        oracle = tuple(int(c) for c in ex["oracle_answer"])
        valid_set = {tuple(perm[c] for c in oracle) for perm in color_perms}
        invalid_set: set[tuple[int, ...]] = set()
        for v in range(N_NODES):
            for delta in (1, 2):
                cand = list(oracle)
                cand[v] = (cand[v] + delta) % 3
                t = tuple(cand)
                if not is_valid_coloring(int(ex["mask"]), t):
                    invalid_set.add(t)
        candidates = sorted(valid_set) + sorted(invalid_set)
        rng.shuffle(candidates)
        for cand in candidates:
            rows.append(
                {
                    "graph_idx": graph_idx,
                    "mask": int(ex["mask"]),
                    "prompt": mask_to_prompt(ex["mask"]),
                    "trace_tokens": list(ex["trace_tokens"]),
                    "candidate": cand,
                }
            )
    return rows


def probe_input_tokens(row: dict[str, Any], mode: str, budget: int | None = None) -> list[int]:
    """Native-format token sequence for a probe candidate (prompt + answer)."""
    colors = [COLOR_BASE + int(c) for c in row["candidate"]]
    if mode == "direct":
        return list(row["prompt"]) + colors
    if mode == "cot":
        T = int(budget or 0)
        trace = list(row["trace_tokens"]) if T > 0 else []
        if T > 0:
            trace = trace[:T]
        return list(row["prompt"]) + trace + [ANSWER_MARK] + colors
    raise ValueError(mode)


@torch.no_grad()
def extract_last_hidden(model, sequences: list[list[int]], batch_size: int = 256, device: torch.device | str = "cpu") -> np.ndarray:
    """Final-layer hidden state at the last real token of each sequence."""
    device = torch.device(device)
    model = model.to(device)
    model.eval()
    # collate_samples expects (input, labels); labels are ignored here.
    dummy = [(seq, [0] * len(seq)) for seq in sequences]
    feats: list[np.ndarray] = []
    for start in range(0, len(dummy), batch_size):
        batch = dummy[start : start + batch_size]
        input_ids, _, attn = collate_samples(batch)
        input_ids = input_ids.to(device)
        attn = attn.to(device)
        lengths = attn.sum(dim=1).to(torch.long)
        _, hidden = model(input_ids, attention_mask=attn, return_hidden=True)
        rows = torch.arange(hidden.shape[0], device=device)
        last = hidden[rows, lengths - 1, :]
        feats.append(last.detach().cpu().numpy().astype(np.float32))
    if not feats:
        return np.zeros((0, model.spec.d_model), dtype=np.float32)
    return np.concatenate(feats, axis=0)


def _fit_binary(X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, y_test: np.ndarray) -> dict[str, Any] | None:
    y_train = np.asarray(y_train, dtype=np.int64)
    y_test = np.asarray(y_test, dtype=np.int64)
    if len(np.unique(y_train)) < 2 or len(np.unique(y_test)) < 2:
        return None
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_train)
    Xte = scaler.transform(X_test)
    clf = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs")
    clf.fit(Xtr, y_train)
    proba = clf.predict_proba(Xte)[:, 1]
    pred = (proba >= 0.5).astype(np.int64)
    return {
        "auroc": float(roc_auc_score(y_test, proba)),
        "accuracy": float(accuracy_score(y_test, pred)),
        "average_precision": float(average_precision_score(y_test, proba)),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "train_positive_rate": float(y_train.mean()),
        "test_positive_rate": float(y_test.mean()),
        "proba": proba,
    }


def run_probe_analysis(
    model,
    candidate_rows: list[dict[str, Any]],
    train_graph_indices: set[int],
    test_graph_indices: set[int],
    mode: str,
    budget: int | None,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    """Extract hidden states and fit validity + violated-edge logistic probes."""
    sequences = [probe_input_tokens(row, mode, budget) for row in candidate_rows]
    X = extract_last_hidden(model, sequences, batch_size=batch_size, device=device)
    candidates = np.asarray([row["candidate"] for row in candidate_rows], dtype=np.int64)
    masks = np.asarray([row["mask"] for row in candidate_rows], dtype=np.int64)
    edge_bits = np.asarray([[(int(m) >> k) & 1 for k in range(N_EDGES)] for m in masks], dtype=np.bool_)
    valid, violations = validity_and_violations(edge_bits, candidates)
    graph_ids = np.asarray([row["graph_idx"] for row in candidate_rows], dtype=np.int64)
    train_mask = np.asarray([int(g) in train_graph_indices for g in graph_ids], dtype=np.bool_)
    test_mask = np.asarray([int(g) in test_graph_indices for g in graph_ids], dtype=np.bool_)

    validity_probe = _fit_binary(X[train_mask], valid[train_mask].astype(np.int64), X[test_mask], valid[test_mask].astype(np.int64))
    edge_results: list[dict[str, Any]] = []
    for k, (i, j) in enumerate(EDGES):
        has_edge = edge_bits[:, k]
        tr = train_mask & has_edge
        te = test_mask & has_edge
        if tr.sum() == 0 or te.sum() == 0:
            continue
        res = _fit_binary(X[tr], violations[tr, k].astype(np.int64), X[te], violations[te, k].astype(np.int64))
        if res is None:
            continue
        edge_results.append(
            {
                "edge": [int(i), int(j)],
                "auroc": res["auroc"],
                "average_precision": res["average_precision"],
                "n_train": res["n_train"],
                "n_test": res["n_test"],
                "test_positive_rate": res["test_positive_rate"],
            }
        )

    return {
        "n_candidates": int(len(candidate_rows)),
        "n_train": int(train_mask.sum()),
        "n_test": int(test_mask.sum()),
        "validity": (
            {k: v for k, v in validity_probe.items() if k != "proba"} if validity_probe is not None else None
        ),
        "violated_edges": {
            "n_edges_evaluated": len(edge_results),
            "macro_average_precision": float(np.mean([r["average_precision"] for r in edge_results])) if edge_results else None,
            "macro_auroc": float(np.mean([r["auroc"] for r in edge_results])) if edge_results else None,
            "per_edge": edge_results,
        },
    }
