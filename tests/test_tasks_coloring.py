from __future__ import annotations

import random

import numpy as np
import pytest
import torch

from src import tasks_coloring as C
from src.models import ModelSpec, build_model


def test_vocabulary_ids_are_consistent():
    assert C.PROMPT_LEN == 17
    assert C.VOCAB_SIZE == 29
    assert C.TRY_IDS[-1] == 28
    assert C.COLOR_IDS == (4, 5, 6)
    assert len(C.EDGES) == 15 and len(set(C.EDGES)) == 15
    assert C.MAX_SEQ_LEN >= C.PROMPT_LEN + 64 + 1 + 6
    for v in range(6):
        for col in range(3):
            tok = C.try_token(v, col)
            assert tok in C.TRY_IDS
            assert C.decode_try_token(tok) == (v, col)
    assert C.decode_try_token(C.COLOR_BASE) is None


def test_coloring_validity_and_violations_vectorized_match_bruteforce():
    rng = random.Random(0)
    for _ in range(140):
        mask = rng.randrange(1 << 15)
        coloring = [rng.randrange(3) for _ in range(6)]
        edges = C.mask_to_edge_bits(mask)
        valid, viol = C.validity_and_violations(edges, np.asarray(coloring, dtype=np.int64))
        assert bool(valid) == C.is_valid_coloring(mask, coloring)
        expected_viol = []
        for (i, j) in C.EDGES:
            expected_viol.append(bool(C.has_edge(mask, i, j) and coloring[i] == coloring[j]))
        assert viol.tolist() == expected_viol
        if valid:
            assert not any(expected_viol)


def test_canonical_coloring_under_permutations():
    base = (0, 1, 2, 0, 1, 2)
    assert C.canonical_coloring(base) == base
    for perm in [(0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]:
        relabeled = tuple(perm[c] for c in base)
        assert C.canonical_coloring(relabeled) == base


def test_coloring_pool_eligibility_and_oracle_trace():
    pool = C.build_coloring_pool(2, 12, 40)
    assert len(pool) >= 18000
    assert len({rec["mask"] for rec in pool}) == len(pool)
    for rec in list(pool)[:250]:
        mask = rec["mask"]
        assert not C.is_bipartite(mask)
        colorings = C.enumerate_valid_colorings(mask)
        canon = sorted({C.canonical_coloring(c) for c in colorings})
        assert canon == rec["canonical_solutions"]
        assert rec["canonical_count"] == len(canon) and 2 <= len(canon) <= 12
        assert len(colorings) == 6 * len(canon) == rec["labeled_count"]
        assert C.is_valid_coloring(mask, rec["oracle_answer"])
        trace = rec["trace_tokens"]
        assert len(trace) == rec["trace_len"] and len(trace) <= 40
        assert len(trace) % 2 == 0 and trace[-1] == C.CHECK_OK
        for idx, tok in enumerate(trace):
            if idx % 2 == 0:
                assert tok in C.TRY_IDS
            else:
                assert tok in C.CHECK_IDS
        # Deterministic oracle reproduces stored trace and answer.
        tr2, ans2 = C.oracle_trace_and_answer(mask)
        assert tr2 == trace and ans2 == rec["oracle_answer"]
        for c in canon:
            assert C.is_valid_coloring(mask, c)


def test_dataset_split_is_disjoint_and_encoded_correctly():
    cfg = {
        "coloring": {
            "max_seq_len": C.MAX_SEQ_LEN,
            "train_size": 500,
            "val_size": 100,
            "test_size": 200,
            "min_canonical_solutions": 2,
            "max_canonical_solutions": 12,
            "trace_max_len": 40,
        }
    }
    data = C.build_coloring_datasets(cfg, seed=99)
    train, val, test = data["train"], data["val"], data["test"]
    assert (len(train), len(val), len(test)) == (500, 100, 200)
    masks = [set(r["mask"] for r in part) for part in (train, val, test)]
    assert masks[0].isdisjoint(masks[1]) and masks[0].isdisjoint(masks[2]) and masks[1].isdisjoint(masks[2])
    assert len(masks[0] | masks[1] | masks[2]) == 800
    ex = test[0]
    prompt = C.mask_to_prompt(ex["mask"])
    assert len(prompt) == C.PROMPT_LEN and prompt[0] == C.BOS and prompt[-1] == C.QUERY_MARK
    assert prompt[1:-1] == [C.BIT1 if (ex["mask"] >> k) & 1 else C.BIT0 for k in range(15)]
    full = prompt + ex["trace_tokens"] + [C.ANSWER_MARK] + C.answer_to_tokens(ex["oracle_answer"])
    assert len(full) <= 64
    assert len(full) - 1 <= C.MAX_SEQ_LEN


def test_direct_training_samples_have_answer_only_loss():
    data = C.split_coloring_dataset(C.build_coloring_pool(2, 12, 40), 20, 0, 0, seed=1)
    samples = C.direct_training_samples(data["train"])
    assert len(samples) == 20
    for ex, (inp, labels) in zip(data["train"], samples):
        prompt = C.mask_to_prompt(ex["mask"])
        target = C.answer_to_tokens(ex["oracle_answer"])
        full = prompt + target
        assert inp == full[:-1]
        assert labels[: len(prompt) - 1] == [-100] * (len(prompt) - 1)
        assert labels[len(prompt) - 1 :] == target
        assert len(labels) == len(inp)


def test_cot_training_samples_full_and_truncated_variants():
    data = C.split_coloring_dataset(C.build_coloring_pool(2, 12, 40), 80, 0, 0, seed=2)
    budgets = [0, 8, 16, 32, 64]
    samples = C.cot_training_samples(data["train"], budgets, seed=3, truncation_fraction=0.5)
    # Samples are emitted as full (always) followed by optional truncated variant.
    pos = 0
    n_full = n_trunc = 0
    for ex in data["train"]:
        prompt = C.mask_to_prompt(ex["mask"])
        trace = ex["trace_tokens"]
        colors = C.answer_to_tokens(ex["oracle_answer"])

        inp, labels = samples[pos]
        pos += 1
        n_full += 1
        target = trace + [C.ANSWER_MARK] + colors
        full = prompt + target
        assert inp == full[:-1]
        assert labels[: len(prompt) - 1] == [-100] * (len(prompt) - 1)
        assert labels[len(prompt) - 1 :] == target
        assert len(inp) <= 63

        if pos < len(samples):
            inp2, labels2 = samples[pos]
            # A truncated sample follows iff this position starts with prompt and its supervised labels are only 6 colors.
            supervised = [y for y in labels2 if y != -100]
            if len(supervised) == 6 and inp2[: len(prompt)] == prompt:
                pos += 1
                n_trunc += 1
                assert supervised == colors
                # The forced ANSWER_MARK is the last context token before the first
                # supervised color: its position predicts colors[0], so it is the
                # input index carrying the first supervised label.
                first_label_index = labels2.index(colors[0])
                assert inp2[first_label_index] == C.ANSWER_MARK
                trace_in_context = inp2[len(prompt) : first_label_index]
                assert trace_in_context == trace[: len(trace_in_context)]
                cutoff = len(trace_in_context)
                assert cutoff in budgets and cutoff < len(trace)
                assert len(inp2) == len(prompt) + cutoff + 1 + 6 - 1
                assert labels2[: len(prompt) + cutoff] == [-100] * (len(prompt) + cutoff)
                assert labels2[len(prompt) + cutoff :] == colors
                # Do not consume the next graph's full sample.
                if pos < len(samples):
                    next_inp, next_labels = samples[pos]
                    next_supervised = [y for y in next_labels if y != -100]
                    if len(next_supervised) == 6 and next_inp[: len(prompt)] == prompt:
                        # Only possible if the same graph repeated; train graphs are unique, so not.
                        raise AssertionError("Unexpected extra sample for graph")
    assert pos == len(samples)
    assert n_full == len(data["train"])
    assert 0 < n_trunc < n_full
    assert len(samples) == n_full + n_trunc


def test_generation_budget_protocol_and_marker_rules_with_random_model():
    torch.manual_seed(0)
    spec = ModelSpec("coloring", "looped", C.VOCAB_SIZE, C.MAX_SEQ_LEN, 32, 4, 64, 2, 0.0)
    model = build_model(spec).eval()
    prompts = np.asarray([C.mask_to_prompt(123), C.mask_to_prompt(456), C.mask_to_prompt(789)], dtype=np.int64)
    for budget in (0, 8, 16, 32, 64):
        out = C.generate_coloring_cot(model, prompts, budget=budget, batch_size=2, device="cpu", temperature=0.0)
        assert out["answers"].shape == (3, 6)
        for i in range(3):
            tr = out["trace_tokens"][i]
            assert len(tr) == int(out["trace_len"][i])
            if budget == 0:
                assert tr == [] and bool(out["forced_marker"][i]) and not bool(out["marker_emitted"][i])
            if bool(out["marker_emitted"][i]):
                assert not bool(out["forced_marker"][i])
                assert len(tr) < budget and len(tr) % 2 == 0
            else:
                assert bool(out["forced_marker"][i])
                assert len(tr) == budget
            for idx, tok in enumerate(tr):
                if idx % 2 == 0:
                    assert tok in C.TRY_IDS
                else:
                    assert tok in C.CHECK_IDS


def test_greedy_and_seeded_sampling_are_deterministic():
    torch.manual_seed(1)
    spec = ModelSpec("coloring", "looped", C.VOCAB_SIZE, C.MAX_SEQ_LEN, 32, 4, 64, 2, 0.0)
    model = build_model(spec).eval()
    prompts = np.asarray([C.mask_to_prompt(1001), C.mask_to_prompt(2002)], dtype=np.int64)
    a1 = C.generate_coloring_direct(model, prompts, batch_size=2, device="cpu", temperature=0.0)["answers"]
    a2 = C.generate_coloring_direct(model, prompts, batch_size=1, device="cpu", temperature=0.0)["answers"]
    assert np.array_equal(a1, a2)
    s1 = C.generate_coloring_direct(model, prompts, batch_size=2, device="cpu", temperature=1.2, seed=42)
    s2 = C.generate_coloring_direct(model, prompts, batch_size=2, device="cpu", temperature=1.2, seed=42)
    assert np.array_equal(s1["answers"], s2["answers"])
    c1 = C.generate_coloring_cot(model, prompts, budget=8, batch_size=2, device="cpu", temperature=1.2, seed=43)
    c2 = C.generate_coloring_cot(model, prompts, budget=8, batch_size=2, device="cpu", temperature=1.2, seed=43)
    assert np.array_equal(c1["answers"], c2["answers"])
    assert c1["trace_tokens"] == c2["trace_tokens"]
    assert np.allclose(c1["flops"], c2["flops"])


def test_known_graph_has_expected_solutions_and_trace():
    # Triangle 0-1-2 plus isolated nodes 3,4,5: proper 3-colorings use all three
    # colors on 0,1,2; isolated vertices arbitrary -> 6*3^3 = 162 labeled, 27 canonical.
    mask = (1 << C.EDGES.index((0, 1))) | (1 << C.EDGES.index((0, 2))) | (1 << C.EDGES.index((1, 2)))
    cols = C.enumerate_valid_colorings(mask)
    assert len(cols) == 162
    assert len({C.canonical_coloring(c) for c in cols}) == 27
    assert not C.is_valid_coloring(mask, (0, 0, 1, 0, 0, 0))
    trace, ans = C.oracle_trace_and_answer(mask)
    assert C.is_valid_coloring(mask, ans)
    assert len(trace) % 2 == 0 and trace[-1] == C.CHECK_OK
