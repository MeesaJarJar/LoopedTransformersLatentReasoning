"""Tests for the D4 word-reduction stretch probe.

Run from repository root:
    D:\\python312\\python.exe -m pytest phase2/stretch/test_stretch.py -q
"""

from __future__ import annotations

import copy
import itertools
import json
import math
import random
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from phase2.core.costs import cot_inference_costs, direct_inference_costs
from phase2.core.models import _causal_key_mask, sinusoidal_encoding
from phase2.core.train import load_checkpoint
from phase2.core.utils import set_seed

from phase2.stretch import d4_word as D
from phase2.stretch import run_stretch as R
from phase2.stretch import stretch_eval as E
from phase2.stretch import stretch_train as TR


def _tiny_model(variant: str = "looped", n_layers: int = 8, seed: int = 123):
    set_seed(seed)
    spec = TR.make_model_spec(variant, n_layers, d_model=16, n_heads=2, d_ff=32, dropout=0.0)
    return TR.build_model(spec)


def _batch_last_logits_adaptive(model, examples, *, n_steps_key: str = "L"):
    """Reference: run each example alone with n_steps = its L; return last-token logits."""
    outs = []
    model.eval()
    with torch.no_grad():
        for ex in examples:
            ids = torch.as_tensor([ex["prompt"]], dtype=torch.long)
            attn = torch.ones_like(ids)
            logits = model(ids, attention_mask=attn, n_steps=int(ex[n_steps_key]))
            outs.append(logits[0, -1, :])
    return torch.stack(outs, dim=0)


# ---------------------------------------------------------------------------
# D4 group
# ---------------------------------------------------------------------------
def test_d4_closure_associativity_identity_inverses():
    report = D.verify_d4_axioms()
    assert report["n_elements"] == 8
    assert report["distinct_matrices"] == 8
    assert report["closure_pairs_checked"] == 64
    assert report["associativity_triples_checked"] == 8**3 == 512
    assert report["associativity_failures"] == 0
    assert report["identity_ok"] and report["inverses_ok"]
    assert report["decomp_formula_checked_pairs"] == 64
    assert report["decomp_formula_failures"] == 0
    assert len(D.D4_MATS) == 8

    # closure + table range
    for a, b in itertools.product(range(8), repeat=2):
        c = D.compose(a, b)
        assert 0 <= c < 8
        assert D.D4_MUL[a][b] == c
        assert D.decomp_mul(a, b) == c
    # association on all 8^3 triples (loop + matrix levels)
    for a, b, c in itertools.product(range(8), repeat=3):
        assert D.compose(D.compose(a, b), c) == D.compose(a, D.compose(b, c))
        lhs = D.mat_mul(D.mat_mul(D.D4_MATS[a], D.D4_MATS[b]), D.D4_MATS[c])
        rhs = D.mat_mul(D.D4_MATS[a], D.mat_mul(D.D4_MATS[b], D.D4_MATS[c]))
        assert lhs == rhs
    # identity
    for a in range(8):
        assert D.compose(0, a) == a and D.compose(a, 0) == a
    # unique two-sided inverses
    for a in range(8):
        invs = [b for b in range(8) if D.compose(a, b) == 0 and D.compose(b, a) == 0]
        assert len(invs) == 1
        assert D.inverse_element(a) == invs[0]
    # D4_DECOMP g = R^k F^f consistency (matrix M(g) = R^k @ F^f)
    Rm, Fm = D.D4_MATS[1], D.D4_MATS[4]
    for i, (k, f) in enumerate(D.D4_DECOMP):
        M = ((1, 0), (0, 1))
        for _ in range(k):
            M = D.mat_mul(Rm, M)
        if f:
            M = D.mat_mul(M, Fm)
        assert M == D.D4_MATS[i]
    # non-commuting sanity
    assert D.compose(4, 1) != D.compose(1, 4)
    assert D.oracle_answer([1, 4]) == 7
    assert D.oracle_answer([4, 1]) == 6


def test_oracle_matches_matrix_composition_and_apply_order():
    # word [1, 4] = apply rot90 (g1=1), then horizontal reflection (g2=4)
    p = (3, 5)
    p_after_g1 = D.mat_apply(D.D4_MATS[1], p)
    p_after_g2 = D.mat_apply(D.D4_MATS[4], p_after_g1)
    ans = D.oracle_answer([1, 4])
    assert ans == 7
    assert D.mat_apply(D.D4_MATS[ans], p) == p_after_g2
    # reverse order gives the other answer and different action
    ans_rev = D.oracle_answer([4, 1])
    assert ans_rev == 6
    assert D.mat_apply(D.D4_MATS[ans_rev], p) == D.mat_apply(D.D4_MATS[1], D.mat_apply(D.D4_MATS[4], p))

    rng = random.Random(7)
    test_words = [[g] for g in range(8)] + [list(w) for w in itertools.product(range(8), repeat=2)]
    test_words += [[rng.randrange(8) for _ in range(rng.randint(3, 8))] for _ in range(200)]
    pts = [(0, 0), (1, 0), (0, 1), (2, -3), (-4, 5)]
    for word in test_words:
        traj = D.word_trajectory(word)
        ans = D.oracle_answer(word)
        X = ((1, 0), (0, 1))
        for t, g in enumerate(word):
            X = D.mat_mul(D.D4_MATS[g], X)
            assert X == D.D4_MATS[traj[t]]
            # pointwise: apply g1..g_{t+1} sequentially equals matrix of x_{t+1}
            for q in pts:
                q_seq = q
                for gg in word[: t + 1]:
                    q_seq = D.mat_apply(D.D4_MATS[gg], q_seq)
                assert D.mat_apply(D.D4_MATS[traj[t]], q) == q_seq
        assert D.word_matrix(word) == D.D4_MATS[ans]
        assert D.oracle_answer(word) == traj[-1]
        # also equals reversed left-to-right matrix product M[gL] @ ... @ M[g1]
        Xrev = ((1, 0), (0, 1))
        for g in reversed(word):
            Xrev = D.mat_mul(Xrev, D.D4_MATS[g])
        assert Xrev == D.D4_MATS[ans]


# ---------------------------------------------------------------------------
# Prompt/target alignment and loss masking
# ---------------------------------------------------------------------------
def test_prompt_target_alignment_and_direct_loss_masking():
    words = [[0], [3], [1, 4], [4, 1], [2, 5, 6], [7, 0, 3, 1]]
    for word in words:
        ex = D.make_example(word)
        L = len(word)
        traj = D.word_trajectory(word)
        assert ex["L"] == L and ex["trajectory"] == traj and ex["answer"] == traj[-1]
        assert ex["prompt"] == [D.BOS, D.WORD] + [D.ELEM_BASE + g for g in word] + [D.QUERY]
        assert len(ex["prompt"]) == 3 + L
        assert ex["direct_target"] == [D.ELEM_BASE + traj[-1]]
        assert ex["cot_target"] == [D.ELEM_BASE + v for v in traj[:-1]] + [D.ANSWER_MARK, D.ELEM_BASE + traj[-1]]
        assert len(ex["cot_target"]) == L + 1
        # direct causal sample: input == prompt; only last position supervised
        ids, labels = D.make_causal_sample(ex["prompt"], ex["direct_target"])
        assert ids == ex["prompt"] and len(labels) == len(ids) == 3 + L
        assert labels[-1] == ex["direct_target"][0]
        assert all(v == D.IGNORE_INDEX for v in labels[:-1])
        # token vocabulary ranges
        assert all(0 <= t < D.VOCAB_SIZE for t in ex["prompt"] + ex["cot_target"] + ex["direct_target"])
        assert all(D.decode_elem_token(t) == g for t, g in zip(ex["prompt"][2 : 2 + L], word))

    # direct samples builder
    exs = [D.make_example(w) for w in words]
    built = D.build_direct_samples(exs)
    assert len(built["samples"]) == len(exs)
    assert built["sample_L"] == [len(w) for w in words]
    for ex, (ids, labels) in zip(exs, built["samples"]):
        assert ids == ex["prompt"]
        assert labels[-1] == ex["direct_target"][0]
        assert sum(v != D.IGNORE_INDEX for v in labels) == 1

    # collate: right padding, attention mask 0 on pad, labels ignore on pad
    ids, labels, attn = D.collate_samples(built["samples"])
    assert ids.shape == labels.shape == attn.shape == (len(exs), 3 + max(len(w) for w in words))
    for i, ex in enumerate(exs):
        n = len(ex["prompt"])
        assert int(attn[i].sum()) == n
        assert torch.equal(ids[i, :n], torch.as_tensor(ex["prompt"]))
        assert torch.all(ids[i, n:] == D.PAD) and torch.all(attn[i, n:] == 0)
        assert torch.all(labels[i, n:] == D.IGNORE_INDEX)
        assert int((labels[i] != D.IGNORE_INDEX).sum()) == 1
        assert int(labels[i, n - 1]) == ex["direct_target"][0]

    # Loss masking: full-vocab CE ignores -100 positions; direct loss depends only on the last token.
    model = _tiny_model("looped", 8, seed=5)
    model.eval()
    ids_t, labels_t, attn_t = D.collate_samples(built["samples"][2:6])
    with torch.no_grad():
        loss1 = TR.fixed_forward_loss(model, ids_t, labels_t, attn_t, n_steps=torch.full((ids_t.shape[0],), 8, dtype=torch.long))
        # manual final-position CE only
        logits = model(ids_t, attention_mask=attn_t, n_steps=torch.full((ids_t.shape[0],), 8, dtype=torch.long))
        lengths = attn_t.sum(dim=1).long()
        rows = torch.arange(ids_t.shape[0])
        manual = F.cross_entropy(
            logits[rows, lengths - 1, :], torch.as_tensor([e["direct_target"][0] for e in exs[2:6]], dtype=torch.long)
        )
        assert torch.allclose(loss1, manual, atol=1e-6)
        # changing labels at ignored positions to any other ignored value (-100) leaves loss unchanged;
        # adding a real label at an ignored position must change loss.
        labels_extra = labels_t.clone()
        labels_extra[0, 0] = 0
        loss2 = TR.fixed_forward_loss(model, ids_t, labels_extra, attn_t, n_steps=torch.full((ids_t.shape[0],), 8, dtype=torch.long))
        assert not torch.allclose(loss1, loss2)
        # changing the supervised target changes loss
        labels_changed = labels_t.clone()
        labels_changed[-1, -1] = (labels_changed[-1, -1] + 1) % 8 + D.ELEM_BASE
        loss3 = TR.fixed_forward_loss(model, ids_t, labels_changed, attn_t, n_steps=torch.full((ids_t.shape[0],), 8, dtype=torch.long))
        assert not torch.allclose(loss1, loss3)


def test_cot_target_alignment_and_truncated_samples():
    # L=1: empty trace -> [ANSWER_MARK, ELEM(x1)]
    ex1 = D.make_example([5])
    assert ex1["cot_target"] == [D.ANSWER_MARK, D.ELEM_BASE + 5]
    ids, labels = D.make_causal_sample(ex1["prompt"], ex1["cot_target"])
    assert ids == ex1["prompt"] + [D.ANSWER_MARK]
    # QUERY position predicts ANSWER_MARK; the appended ANSWER_MARK predicts ELEM(x1).
    assert labels == [D.IGNORE_INDEX] * (len(ex1["prompt"]) - 1) + [D.ANSWER_MARK, D.ELEM_BASE + 5]
    # L=3: [ELEM(x1), ELEM(x2), ANSWER_MARK, ELEM(x3)]
    ex3 = D.make_example([1, 4, 1])
    traj = D.word_trajectory([1, 4, 1])
    assert ex3["cot_target"] == [D.ELEM_BASE + traj[0], D.ELEM_BASE + traj[1], D.ANSWER_MARK, D.ELEM_BASE + traj[2]]
    prompt = ex3["prompt"]
    ids, labels = D.make_causal_sample(prompt, ex3["cot_target"])
    base = len(prompt)
    assert ids == prompt + ex3["cot_target"][:-1]
    assert labels[: base - 1] == [D.IGNORE_INDEX] * (base - 1)
    assert labels[base - 1 :] == ex3["cot_target"]
    assert ids[base - 1 :] == [D.QUERY] + ex3["cot_target"][:-1]
    assert ids[base:] == ex3["cot_target"][:-1]

    # Full + truncated CoT samples over a small example set.
    rng = random.Random(0)
    words = [[rng.randrange(8) for _ in range(rng.randint(1, 4))] for _ in range(200)]
    exs = [D.make_example(w) for w in words]
    built = D.build_cot_samples(exs, cutoff_budgets=(0, 1, 2, 4), truncation_fraction=0.5, seed=999)
    stats = built["stats"]
    assert stats["n_examples"] == 200
    assert stats["n_full"] == 200
    assert stats["n_samples"] == 200 + stats["n_truncated"]
    assert set(stats["cutoff_histogram"]).issubset({"0", "1", "2"})
    # L=1 examples can never have a truncated sample; check per-sample labels.
    full_count = trunc_count = 0
    for (ids, labels), L, kind in zip(built["samples"], built["sample_L"], built["sample_kind"]):
        if kind == "full":
            full_count += 1
            base = 3 + L
            assert len(ids) == base + L  # prompt + target[:-1] = (3+L) + L
            assert len(labels) == len(ids)
            assert all(v == D.IGNORE_INDEX for v in labels[: base - 1])
            assert all(v != D.IGNORE_INDEX for v in labels[base - 1 :])
            assert labels[-1] >= D.ELEM_BASE
        else:
            trunc_count += 1
            assert L >= 2
            # last input token is forced ANSWER_MARK (context), only last label supervised
            assert ids[-1] == D.ANSWER_MARK
            assert labels[-1] >= D.ELEM_BASE and labels[-1] < D.ELEM_BASE + 8
            assert all(v == D.IGNORE_INDEX for v in labels[:-1])
            # trace length c = len(ids) - (3+L) - 1
            c = len(ids) - (3 + L) - 1
            assert c in (0, 1, 2) and c < L - 1
    assert full_count == 200 and trunc_count == stats["n_truncated"] and trunc_count > 0
    built2 = D.build_cot_samples(exs, cutoff_budgets=(0, 1, 2, 4), truncation_fraction=0.5, seed=999)
    assert built["samples"] == built2["samples"] and built["sample_kind"] == built2["sample_kind"]


# ---------------------------------------------------------------------------
# Datasets
# ---------------------------------------------------------------------------
def test_dataset_disjointness_histograms_and_determinism(tmp_path):
    data = D.build_d4_datasets()
    meta = data["meta"]
    splits = data["splits"]
    assert meta["sizes"] == {"train": 3000, "iid": 1500, "ood_mid": 1500, "ood_long": 1500}
    assert meta["L_histograms"]["train"] == {"1": 4, "2": 32, "3": 256, "4": 2708}
    assert meta["L_histograms"]["iid"] == {"1": 4, "2": 32, "3": 256, "4": 1208}
    assert meta["L_histograms"]["ood_mid"] == {"5": 750, "6": 750}
    assert meta["L_histograms"]["ood_long"] == {"7": 750, "8": 750}
    assert all(v == 0 for v in meta["overlap_counts"].values())
    assert len(meta["overlap_counts"]) == 6
    assert all(v == 0 for v in meta["within_split_duplicates"].values())
    assert meta["universe"]["L1_L4_total"] == 4680
    assert meta["universe"]["L1_L4_used"] == 4500
    assert meta["universe"]["L1_L4_unused_by_L"] == {"1": 0, "2": 0, "3": 0, "4": 180}
    assert meta["universe"]["L1_L4_unused_total"] == 180
    assert meta["split_design"]["feasible_balanced"] is False

    key_sets = {}
    for split, exs in splits.items():
        ws = [tuple(ex["word"]) for ex in exs]
        assert len(ws) == len(set(ws)) == meta["sizes"][split]
        key_sets[split] = set(ws)
        for ex in exs:
            assert len(ex["word"]) == ex["L"]
            assert len(ex["prompt"]) == 3 + ex["L"]
            assert ex["answer"] == D.oracle_answer(ex["word"])
            assert ex["trajectory"] == D.word_trajectory(ex["word"])
    for a, b in itertools.combinations(key_sets, 2):
        assert len(key_sets[a] & key_sets[b]) == 0
    # all words of L<=3 appear exactly once in train U iid
    short_all = {w for L in (1, 2, 3) for w in itertools.product(range(8), repeat=L)}
    assert key_sets["train"] | key_sets["iid"] >= short_all
    assert not ((key_sets["train"] | key_sets["iid"]) & short_all) - short_all
    assert len(key_sets["train"] & short_all) == 4 + 32 + 256
    assert len(key_sets["iid"] & short_all) == 4 + 32 + 256
    # every word of length 1 appears in train or IID
    assert len([w for w in key_sets["train"] | key_sets["iid"] if len(w) == 1]) == 8
    # hashes / d4 report present
    assert set(meta["split_key_sha256"]) == {"train", "iid", "ood_mid", "ood_long"}
    assert meta["d4_axioms"]["closure_pairs_checked"] == 64
    assert meta["d4_axioms"]["associativity_triples_checked"] == 512

    # deterministic rebuild
    data2 = D.build_d4_datasets()
    for split in splits:
        assert [ex["word"] for ex in splits[split]] == [ex["word"] for ex in data2["splits"][split]]
    assert meta["split_key_sha256"] == data2["meta"]["split_key_sha256"]

    # save / load roundtrip
    D.save_dataset(tmp_path, data)
    loaded = D.load_dataset(tmp_path)
    for split in splits:
        assert [ex["word"] for ex in loaded["splits"][split]] == [ex["word"] for ex in splits[split]]
        assert [ex["prompt"] for ex in loaded["splits"][split]] == [ex["prompt"] for ex in splits[split]]
    assert loaded["meta"]["overlap_counts"] == meta["overlap_counts"]

    # other seeds change OOD words but preserve counts
    data3 = D.build_d4_datasets(data_seed=12345)
    assert data3["meta"]["L_histograms"] == meta["L_histograms"]
    assert data3["meta"]["overlap_counts"] == meta["overlap_counts"]
    assert [ex["word"] for ex in data3["splits"]["ood_long"]] != [ex["word"] for ex in splits["ood_long"]]


# ---------------------------------------------------------------------------
# Auxiliary targets / losses and adaptive loop mechanics
# ---------------------------------------------------------------------------
def test_trajectories_and_aux_targets_xt():
    # explicit hand-checked trajectories
    assert D.word_trajectory([1, 4]) == [1, 7]
    assert D.word_trajectory([4, 1]) == [4, 6]
    # word [1,4,4]: x1=1, x2=7, x3=1 (last two generators cancel)
    assert D.word_trajectory([1, 4, 4]) == [1, 7, 1]
    ex = D.make_example([1, 4, 4])
    assert ex["cot_target"] == [D.ELEM_BASE + 1, D.ELEM_BASE + 7, D.ANSWER_MARK, D.ELEM_BASE + 1]
    # trace tokens are ELEM(x_1)..ELEM(x_{L-1}); final token (after ANSWER_MARK) is ELEM(x_L).
    # Aux target at loop step t is ELEM(x_t) = 4 + traj[t-1] for every t=1..L.
    assert ex["cot_target"][: ex["L"] - 1] == [D.elem_token(v) for v in ex["trajectory"][:-1]]
    assert ex["cot_target"][ex["L"] - 1] == D.ANSWER_MARK
    assert ex["cot_target"][ex["L"]] == D.elem_token(ex["trajectory"][-1])
    for t, xt in enumerate(ex["trajectory"], start=1):
        aux_tok = D.elem_token(xt)
        assert aux_tok == D.ELEM_BASE + xt
        if t < ex["L"]:
            assert ex["cot_target"][t - 1] == aux_tok
        else:
            assert ex["cot_target"][-1] == aux_tok


def test_adaptive_aux_loss_matches_manual_stepwise_computation():
    set_seed(11)
    model = _tiny_model("looped", 8, seed=11)
    model.train()
    rng = random.Random(3)
    words = [[rng.randrange(8) for _ in range(L)] for L in (1, 2, 4, 3, 2, 4, 1, 2)]
    exs = [D.make_example(w) for w in words]
    built = D.build_direct_samples(exs)
    batch = built["samples"]
    L_vals = built["sample_L"]
    traj_vals = built["sample_traj"]
    lam = 1.0
    total, comps = TR.adaptive_aux_loss(model, batch, L_vals, traj_vals, aux_lambda=lam)

    # Manual step-by-step computation (independent of adaptive_aux_loss internals).
    input_ids, labels, attention_mask = D.collate_samples(batch)
    B, S = input_ids.shape
    lengths = attention_mask.sum(dim=1).long()
    last_idx = lengths - 1
    rows = torch.arange(B)
    x_embed = model.embed(input_ids)
    mask = _causal_key_mask(attention_mask, S, torch.device("cpu"))
    max_steps = max(L_vals)
    enc_all = sinusoidal_encoding(torch.arange(max_steps), model.spec.d_model) * model.spec.loop_enc_scale
    xs = [x_embed[i] for i in range(B)]  # per-row residual streams
    manual_aux = torch.zeros(B)
    for step in range(max_steps):
        for i in range(B):
            if L_vals[i] > step:
                xs[i] = model.block((xs[i] + enc_all[step]).unsqueeze(0), mask[i : i + 1])[0]
        for i in range(B):
            if L_vals[i] > step:
                logits_i = model.head(model.ln_f(xs[i][last_idx[i]]))
                tgt = torch.tensor([D.elem_token(traj_vals[i][step])], dtype=torch.long)
                manual_aux[i] = manual_aux[i] + F.cross_entropy(logits_i.unsqueeze(0), tgt)
    manual_aux = manual_aux / torch.tensor([float(k) for k in L_vals])
    final_logits = torch.stack([model.head(model.ln_f(xs[i][last_idx[i]])) for i in range(B)])
    final_tgts = torch.tensor([D.elem_token(traj_vals[i][-1]) for i in range(B)], dtype=torch.long)
    manual_final = F.cross_entropy(final_logits, final_tgts)
    manual_total = manual_final + lam * manual_aux.mean()
    assert torch.allclose(total, manual_total, atol=1e-5), (float(total.detach()), float(manual_total.detach()))
    assert abs(comps["final_loss"] - float(manual_final.detach())) < 1e-5
    assert abs(comps["aux_loss"] - float(manual_aux.mean().detach())) < 1e-5

    # aux_lambda=0 -> total equals final loss only, and equals adaptive direct forward loss
    total0, comps0 = TR.adaptive_aux_loss(model, batch, L_vals, traj_vals, aux_lambda=0.0)
    assert abs(float(total0.detach()) - float(manual_final.detach())) < 1e-5
    assert abs(comps0["final_loss"] - float(manual_final.detach())) < 1e-5
    steps_t = torch.tensor(L_vals, dtype=torch.long)
    with torch.no_grad():
        direct0 = TR.fixed_forward_loss(model, input_ids, labels, attention_mask, n_steps=steps_t)
    assert torch.allclose(direct0, manual_final, atol=1e-5)
    # lambda weighting is linear
    total2, comps2 = TR.adaptive_aux_loss(model, batch, L_vals, traj_vals, aux_lambda=2.0)
    assert torch.allclose(total2, manual_final + 2.0 * manual_aux.mean(), atol=1e-5)
    # gradients flow to shared block parameters
    model.zero_grad(set_to_none=True)
    total.backward()
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0 for p in model.block.parameters())


def test_adaptive_per_example_loop_equivalence_and_eval_correctness():
    set_seed(21)
    model = _tiny_model("looped", 8, seed=21)
    model.eval()
    rng = random.Random(5)
    Ls = [1, 2, 3, 4, 2, 1, 3, 4, 2, 4]
    exs = [D.make_example([rng.randrange(8) for _ in range(L)]) for L in Ls]

    # 1) batched per-row n_steps == individual forwards at exactly L loops (last real token)
    ids, _, attn = D.collate_samples([(ex["prompt"], ex["prompt"]) for ex in exs])
    lengths = attn.sum(dim=1).long()
    rows = torch.arange(len(exs))
    steps_t = torch.tensor(Ls, dtype=torch.long)
    with torch.no_grad():
        logits_batch = model(ids, attention_mask=attn, n_steps=steps_t)[rows, lengths - 1, :]
        logits_ref = _batch_last_logits_adaptive(model, exs)
    assert torch.allclose(logits_batch, logits_ref, atol=1e-5)
    # loops actually executed: mixed batch differs from n_steps=1 for the L=4 row
    with torch.no_grad():
        logits_1 = model(ids[3:4], attention_mask=attn[3:4], n_steps=1)[0, lengths[3] - 1, :]
    assert not torch.allclose(logits_ref[3], logits_1, atol=1e-5)

    # 2) evaluate_direct adaptive: predictions == constrained argmax of individual-forward logits, depth = L
    res = E.evaluate_direct(model, exs, mode="adaptive", batch_size=4, device="cpu")
    assert np.array_equal(res["preds"], E._constrained_argmax(logits_ref, D.ELEM_IDS).numpy() - D.ELEM_BASE)
    assert list(res["per_example_depth"]) == Ls
    for i, ex in enumerate(exs):
        costs = direct_inference_costs(len(ex["prompt"]), ex["L"], model.spec)
        assert res["no_cache_flops"][i] == costs["no_cache_flops"]
        assert res["kv_cache_flops"][i] == costs["kv_cache_flops"]

    # 3) looped_adaptive_readout: pred_step[i, t-1] equals individual forward with n_steps=t (for t<=L_i),
    #    entries beyond L_i are -1, and readout at t=L_i equals adaptive direct eval.
    pred_step = E.looped_adaptive_readout(model, exs, batch_size=4, device="cpu")
    max_L = max(Ls)
    assert pred_step.shape == (len(exs), max_L)
    for i, ex in enumerate(exs):
        for t in range(1, max_L + 1):
            if t <= ex["L"]:
                ex_t = dict(ex)
                ex_t["L"] = t
                ref_t = _batch_last_logits_adaptive(model, [ex_t])
                expected = int((E._constrained_argmax(ref_t, D.ELEM_IDS) - D.ELEM_BASE)[0].item())
                assert int(pred_step[i, t - 1]) == expected
            else:
                assert int(pred_step[i, t - 1]) == -1
    rm = E.readout_metrics(exs, pred_step)
    final_preds = np.array([pred_step[i, ex["L"] - 1] for i, ex in enumerate(exs)])
    assert np.array_equal(rm["final_preds"], final_preds)
    assert np.array_equal(rm["final_preds"], res["preds"])
    for t in range(1, max_L + 1):
        idx = [i for i, ex in enumerate(exs) if ex["L"] >= t]
        bt = rm["by_t"][str(t)]
        assert bt["n"] == len(idx)
        true_xt = np.array([exs[i]["trajectory"][t - 1] for i in idx])
        finals = np.array([exs[i]["answer"] for i in idx])
        assert bt["n_correct_xt"] == int((pred_step[idx, t - 1] == true_xt).sum())
        assert bt["n_correct_final"] == int((pred_step[idx, t - 1] == finals).sum())

    # 4) fixed-t direct eval (looped scalar n_steps and standard early exit)
    for t in (1, 4, 8):
        res_fixed = E.evaluate_direct(model, exs, mode="fixed", fixed_steps=t, batch_size=3, device="cpu")
        with torch.no_grad():
            ids_f, _, attn_f = D.collate_samples([(ex["prompt"], ex["prompt"]) for ex in exs])
            lens_f = attn_f.sum(dim=1).long()
            logits_f = model(ids_f, attention_mask=attn_f, n_steps=t)[torch.arange(len(exs)), lens_f - 1, :]
            exp_f = (E._constrained_argmax(logits_f, D.ELEM_IDS) - D.ELEM_BASE).numpy()
        assert np.array_equal(res_fixed["preds"], exp_f)
        assert list(res_fixed["per_example_depth"]) == [t] * len(exs)
    std = _tiny_model("standard", 8, seed=22)
    res_std = E.evaluate_direct(std, exs, mode="fixed", fixed_steps=3, batch_size=4, device="cpu")
    assert res_std["preds"].shape == (len(exs),)
    with pytest.raises(ValueError):
        E.evaluate_direct(std, exs, mode="fixed", fixed_steps=9, device="cpu")
    with pytest.raises(ValueError):
        E.evaluate_direct(std, exs, mode="adaptive", device="cpu")


def test_direct_metrics_overall_macro_by_L():
    exs = [D.make_example([g]) for g in range(8)] + [D.make_example([1, 4]), D.make_example([4, 1])]
    truth = np.array([ex["answer"] for ex in exs])
    preds = truth.copy()
    preds[0] = (preds[0] + 1) % 8  # miss one L=1 example
    preds[-1] = (preds[-1] + 1) % 8  # miss one L=2 example
    m = E.direct_metrics(exs, preds)
    assert m["n"] == 10 and m["n_correct"] == 8
    assert abs(m["overall_accuracy"] - 0.8) < 1e-12
    assert m["by_L"]["1"]["n"] == 8 and m["by_L"]["1"]["n_correct"] == 7
    assert m["by_L"]["2"]["n"] == 2 and m["by_L"]["2"]["n_correct"] == 1
    assert abs(m["macro_by_L_accuracy"] - (7 / 8 + 1 / 2) / 2) < 1e-12


# ---------------------------------------------------------------------------
# CoT decoding protocol and metrics
# ---------------------------------------------------------------------------
def test_cot_generation_forced_and_voluntary_markers_and_cost(monkeypatch):
    set_seed(31)
    spec = TR.make_model_spec("standard", 2, d_model=16, n_heads=2, d_ff=32)
    model = TR.build_model(spec)
    model.eval()
    # Row A: g1=0 element, L=2 -> prompt[2] == ELEM(0) -> fake logits emit ANSWER_MARK at step 0 (voluntary).
    # Row B: g1=1, L=2 -> fake logits emit ELEM(2) at step 0, ELEM(3) at step 1, then forced marker at T=2.
    ex_a = D.make_example([0, 5])
    ex_b = D.make_example([1, 6])
    calls = []

    def fake_last_logits(model, seqs, *, per_row_steps=None, fixed_steps=None, device):
        calls.append([list(s) for s in seqs])
        logits = torch.zeros((len(seqs), D.VOCAB_SIZE), dtype=torch.float32)
        for i, seq in enumerate(seqs):
            if seq[-1] == D.ANSWER_MARK:
                logits[i, D.ELEM_BASE + 5] = 20.0  # final answer ELEM(5)
            elif seq[-1] == D.QUERY:
                if seq[2] == D.ELEM_BASE + 0:
                    logits[i, D.ANSWER_MARK] = 20.0  # voluntary early marker
                else:
                    logits[i, D.ELEM_BASE + 2] = 20.0
            else:
                # second trace decision (only reached by row B after emitting ELEM(2))
                assert seq[-1] == D.ELEM_BASE + 2
                logits[i, D.ELEM_BASE + 3] = 20.0
        return logits

    monkeypatch.setattr(E, "_last_logits", fake_last_logits)
    out = E.generate_cot(model, [ex_a, ex_b], budget=2, batch_size=2, device="cpu")
    assert out["predictions"].tolist() == [5, 5]
    assert out["trace_tokens"] == [[], [2, 3]]
    assert out["trace_len"].tolist() == [0, 2]
    assert out["marker_emitted"].tolist() == [True, False]
    assert out["forced_marker"].tolist() == [False, True]
    # costs match solved/forced marker protocol
    P = len(ex_a["prompt"])
    cand_a = cot_inference_costs(P, 2, spec, 0, True, 2)["no_cache_flops"]
    cand_b = cot_inference_costs(P, 2, spec, 2, False, 2)["no_cache_flops"]
    assert out["no_cache_flops"].tolist() == [cand_a, cand_b]
    # calls: step0 (row A marker, row B ELEM2), step1 (row B ELEM3), final (both)
    assert len(calls) == 3
    assert len(calls[0]) == 2 and len(calls[1]) == 1 and len(calls[2]) == 2
    assert calls[2][0][-1] == D.ANSWER_MARK and calls[2][1][-1] == D.ANSWER_MARK

    # T=0 forces marker immediately
    out0 = E.generate_cot(model, [ex_b], budget=0, batch_size=1, device="cpu")
    assert out0["trace_len"].tolist() == [0] and out0["forced_marker"].tolist() == [True]
    assert out0["marker_emitted"].tolist() == [False]
    assert out0["no_cache_flops"].tolist() == [cot_inference_costs(P, 2, spec, 0, False, 0)["no_cache_flops"]]


def test_cot_output_metrics_prefix_full_early_and_oracle_shortcut():
    # word [1,4,4]: x1=1, x2=7, x3=1 -> early marker after emitting [1] can still be right (x1 == x3).
    ex = D.make_example([1, 4, 4])
    assert ex["trajectory"] == [1, 7, 1] and ex["answer"] == 1
    out = {
        "budget": 8,
        "predictions": np.array([1]),
        "final_tokens": np.array([D.ELEM_BASE + 1]),
        "trace_tokens": [[1]],
        "trace_len": np.array([1]),
        "marker_emitted": np.array([True]),
        "forced_marker": np.array([False]),
        "no_cache_flops": np.array([123.0]),
        "kv_cache_flops": np.array([45.0]),
    }
    ev = E.evaluate_cot_outputs([ex], out)["row"]
    ov = ev["overall"]
    assert ov["n"] == 1 and ov["final_accuracy"] == 1.0
    assert ov["mean_trace_len"] == 1.0
    assert ov["marker_emitted_rate"] == 1.0 and ov["forced_marker_rate"] == 0.0
    assert ov["early_marker_rate"] == 1.0  # ell=1 < L-1=2
    assert ov["early_marker_oracle_prefix_equals_final_rate"] == 1.0  # x_1 == x_3 == 1
    assert ov["early_marker_final_accuracy"] == 1.0
    assert ov["trace_prefix_exact_rate"] == 1.0 and ov["trace_prefix_exact_nonempty_rate"] == 1.0
    assert ov["trace_full_exact_rate"] == 0.0
    assert ov["trace_step_accuracy_micro"] == 1.0
    assert ev["by_L"]["3"]["n"] == 1
    assert ev["cost"]["no_kv_cache_actual"] == 123.0

    # Empty trace + marker (early at ell=0): prefix exact vacuous True, nonempty None, step acc None.
    out_empty = dict(out)
    out_empty["trace_tokens"] = [[]]
    out_empty["trace_len"] = np.array([0])
    out_empty["predictions"] = np.array([3])
    pe = E.evaluate_cot_outputs([ex], out_empty)
    ov0 = pe["row"]["overall"]
    assert ov0["final_accuracy"] == 0.0
    assert ov0["early_marker_rate"] == 1.0
    assert ov0["trace_prefix_exact_rate"] == 1.0
    assert ov0["trace_prefix_exact_nonempty_rate"] is None
    assert ov0["trace_step_accuracy_micro"] is None
    # oracle prefix at ell=0 is x_0 = identity 0 != answer 1
    assert ov0["early_marker_oracle_prefix_equals_final_rate"] == 0.0

    # Full correct trace with forced marker at budget 2: not early, full exact.
    ex2 = D.make_example([1, 4])
    assert ex2["trajectory"] == [1, 7] and ex2["answer"] == 7
    out_full = {
        "budget": 2,
        "predictions": np.array([7]),
        "final_tokens": np.array([D.ELEM_BASE + 7]),
        "trace_tokens": [[1]],
        "trace_len": np.array([1]),
        "marker_emitted": np.array([True]),
        "forced_marker": np.array([False]),
        "no_cache_flops": np.array([10.0]),
        "kv_cache_flops": np.array([5.0]),
    }
    ev2 = E.evaluate_cot_outputs([ex2], out_full)["row"]["overall"]
    assert ev2["trace_full_exact_rate"] == 1.0 and ev2["early_marker_rate"] == 0.0
    assert ev2["trace_step_accuracy_micro"] == 1.0
    assert ev2["early_marker_final_accuracy"] is None
    assert ev2["early_marker_oracle_prefix_equals_final_rate"] is None

    # Wrong first trace token -> prefix false, step 0, final still could be right
    out_wrong = dict(out_full)
    out_wrong["trace_tokens"] = [[2]]
    ev3 = E.evaluate_cot_outputs([ex2], out_wrong)["row"]["overall"]
    assert ev3["trace_prefix_exact_rate"] == 0.0 and ev3["trace_full_exact_rate"] == 0.0
    assert ev3["trace_step_accuracy_micro"] == 0.0 and ev3["final_accuracy"] == 1.0


# ---------------------------------------------------------------------------
# Determinism and tiny end-to-end smoke
# ---------------------------------------------------------------------------
def test_deterministic_seeding_model_init_and_training():
    set_seed(20261226)
    m1 = TR.build_model(TR.make_model_spec("looped", 8, d_model=16, n_heads=2, d_ff=32))
    set_seed(20261226)
    m2 = TR.build_model(TR.make_model_spec("looped", 8, d_model=16, n_heads=2, d_ff=32))
    for p1, p2 in zip(m1.parameters(), m2.parameters()):
        assert torch.equal(p1, p2)

    rng = random.Random(1)
    exs = [D.make_example([rng.randrange(8) for _ in range(rng.choice([1, 2, 3, 4]))]) for _ in range(24)]
    built = D.build_direct_samples(exs)
    runs = []
    for _ in range(2):
        set_seed(777)
        model = TR.build_model(TR.make_model_spec("looped", 8, d_model=16, n_heads=2, d_ff=32))
        info = TR.train_model(
            model, built["samples"], label="det", epochs=2, batch_size=8, seed=777, device="cpu",
            adaptive=True, sample_L=built["sample_L"], sample_traj=built["sample_traj"], log_fn=None,
        )
        runs.append(([h["mean_loss"] for h in info["loss_history"]],
                     [p.detach().clone() for p in model.parameters()]))
    assert runs[0][0] == runs[1][0]
    for a, b in zip(runs[0][1], runs[1][1]):
        assert torch.equal(a, b)


def test_tiny_end_to_end_smoke(tmp_path):
    out = tmp_path / "smoke"
    summary = R.run_smoke(out, log_fn=lambda msg: None)
    assert (out / "run.log").exists()
    assert (out / "run_meta.json").exists()
    assert (out / "run_timings.json").exists()
    assert (out / "summary.json").exists() and (out / "summary.md").exists()
    assert (out / "data" / "splits.json").exists() and (out / "data" / "split_meta.json").exists()
    for cid in R.CONDITIONS:
        ckpt = out / "checkpoints" / f"{cid}__s0.pt"
        js = out / "conditions" / f"{cid}__s0.json"
        npz = out / "conditions" / f"{cid}__s0.npz"
        assert ckpt.exists() and js.exists() and npz.exists(), cid
        assert cid in summary["conditions"]
        cj = json.loads(js.read_text(encoding="utf-8"))
        assert cj["condition_id"] == cid and cj["epochs"] == 1
        assert len(cj["train"]["loss_history"]) == 1
        assert math.isfinite(cj["train"]["final_loss"])
        # checkpoint roundtrip works with the shared loader
        model, payload = load_checkpoint(ckpt, device="cpu")
        assert payload["condition_id"] == cid
        assert model.spec.vocab_size == D.VOCAB_SIZE
        # NPZ loads and contains headline arrays
        z = np.load(npz)
        for split in R.SPLIT_NAMES:
            if cj["target"] == "direct":
                assert f"{split}__pred" in z and f"{split}__correct" in z
            else:
                assert f"cot_T8_{split}__final_correct" in z
                assert f"cot_T16_{split}__final_correct" in z

    # direct conditions: all splits, metrics in [0,1], readout final consistency baked in run
    for cid in ("looped_adaptive", "looped_adaptive_aux", "looped_r8", "std_c_r8"):
        cj = summary["conditions"][cid]
        for split in R.SPLIT_NAMES:
            m = cj["headline"]["splits"][split]
            assert 0.0 <= m["overall_accuracy"] <= 1.0
            assert m["n"] == summary["data"]["sizes"][split]
            assert sum(m["pred_histogram_ELEM_0_to_7"]) == m["n"]
        if cid in ("looped_adaptive", "looped_adaptive_aux"):
            assert "readout" in cj
        if cid in ("looped_r8", "std_c_r8"):
            assert "loop_sweep" in cj
            assert set(cj["loop_sweep"]["splits"]) == {"1", "2", "8"}
    # CoT conditions
    cot = summary["conditions"]["cot_l2"]["cot"]["splits_by_budget"]
    assert set(cot) == {"8", "16"}
    for T in ("8", "16"):
        for split in R.SPLIT_NAMES:
            row = cot[T][split]
            ov = row["overall"]
            assert 0.0 <= ov["final_accuracy"] <= 1.0
            assert abs(ov["marker_emitted_rate"] + ov["forced_marker_rate"] - 1.0) < 1e-9
            assert row["marker_emitted_total"] + row["forced_marker_total"] == row["n"]
            assert row["cost"]["no_kv_cache_actual"] > 0
            assert row["cost"]["kv_cache_optimistic_hypothetical"] > 0
    # summary.md contains core tables
    md = (out / "summary.md").read_text(encoding="utf-8")
    for token in ("Headline accuracy", "Accuracy by L", "Runtime", "looped_adaptive_aux", "cot_l2", "Budget T=8"):
        assert token in md
