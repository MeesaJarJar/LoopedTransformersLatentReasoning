from __future__ import annotations

import numpy as np
import pytest
import torch

from src.flops import block_forward_flops, direct_generation_flops, forward_flops, generation_flops
from src.models import ModelSpec, build_model
from src import tasks_coloring as C
from src import tasks_geometry as G


def _geom_model(variant="looped", n_layers=3):
    spec = ModelSpec("geometry", variant, G.VOCAB_SIZE, G.MAX_SEQ_LEN, 32, 4, 64, n_layers, 0.0)
    return build_model(spec).eval()


def test_forward_flops_manual_formula_and_positivity():
    d, ff, vocab, S, L = 64, 128, 29, 17, 8
    spec = ModelSpec("coloring", "standard", vocab, 96, d, 4, ff, L, 0.0)
    expected_per_block = 8 * S * d * d + 4 * S * S * d + 4 * S * d * ff
    assert block_forward_flops(S, d, ff) == expected_per_block
    assert forward_flops(S, L, spec) == L * expected_per_block + 2 * S * d * vocab
    for s in (1, 5, 17, 64, 128):
        assert forward_flops(s, L, spec) > 0


def test_forward_flops_monotonic_in_seq_len_and_blocks_with_quadratic_attention():
    spec = ModelSpec("coloring", "standard", C.VOCAB_SIZE, C.MAX_SEQ_LEN, 64, 4, 128, 8, 0.0)
    vals = [forward_flops(s, 8, spec) for s in range(1, 40)]
    assert all(b > a for a, b in zip(vals, vals[1:]))
    diffs = [b - a for a, b in zip(vals, vals[1:])]
    # Attention quadratic term makes increments strictly increase with S.
    assert all(b > a for a, b in zip(diffs, diffs[1:]))
    for s in (7, 23, 60):
        by_blocks = [forward_flops(s, L, spec) for L in (1, 2, 4, 8)]
        assert all(b > a for a, b in zip(by_blocks, by_blocks[1:]))


def test_forward_flops_matches_param_count_sanity():
    d, ff, vocab, S, L = 64, 128, 29, 24, 4
    spec = ModelSpec("coloring", "standard", vocab, 96, d, 4, ff, L, 0.0)
    model = build_model(spec)
    flops = forward_flops(S, L, spec)
    # Matmul parameters per block: qkv(3d^2) + proj(d^2) + ffn(2*d*ff); head: d*vocab.
    matmul_block_params = 4 * d * d + 2 * d * ff
    head_params = d * vocab
    linear_flops = 2 * S * (L * matmul_block_params + head_params)
    attention_quadratic = 4 * L * S * S * d
    assert flops == linear_flops + attention_quadratic
    # Biases/LayerNorm/embeddings are excluded, so this is close to 2*S*n_params at small S.
    n_params = sum(p.numel() for p in model.parameters())
    assert 0.7 * 2 * S * n_params < flops < 1.5 * 2 * S * n_params


def test_generation_flops_helpers_positive_and_monotonic():
    model = _geom_model()
    direct = direct_generation_flops(G.PROMPT_LEN, 3, model)
    assert len(direct) == 3 and all(x > 0 for x in direct)
    assert direct[0] < direct[1] < direct[2]
    calls = generation_flops(range(G.PROMPT_LEN, G.PROMPT_LEN + 3), model)
    assert calls == direct
    assert generation_flops([], model) == []


def test_geometry_generation_flops_match_actual_forward_call_path():
    torch.manual_seed(0)
    model = _geom_model("looped", 4)
    prompts = torch.randint(0, G.POINT_BASE, (3, G.PROMPT_LEN))
    # Need valid prompt token range only in shape; generation masks answers by allowed vocab.
    prompts[:, 0] = G.BOS
    for mode, call_lengths in (
        ("direct", [G.PROMPT_LEN, G.PROMPT_LEN + 1, G.PROMPT_LEN + 2]),
        ("cot", [G.PROMPT_LEN, G.PROMPT_LEN + 1, G.PROMPT_LEN + 2, G.PROMPT_LEN + 3, G.PROMPT_LEN + 5, G.PROMPT_LEN + 6, G.PROMPT_LEN + 7]),
    ):
        out = G.generate_geometry_answers(model, prompts, mode=mode, batch_size=2, device="cpu")
        expected = sum(forward_flops(s, model.num_blocks, model.spec) for s in call_lengths)
        assert np.allclose(out["flops"], expected)
        assert out["answers"].shape == (3, 3)
        if mode == "direct":
            assert out["trace_tokens"] is None
        else:
            assert out["trace_tokens"].shape == (3, 4)


def _expected_cot_flops(out, idx: int, budget: int, P: int, blocks: int, spec: ModelSpec) -> int:
    trace_len = int(out["trace_len"][idx])
    prefix_len = P + trace_len + 1
    if bool(out["marker_emitted"][idx]):
        # Calls at P, P+1, ..., P+trace_len (the last one predicted ANSWER_MARK).
        trace_calls = [P + k for k in range(trace_len + 1)]
    else:
        # Forced marker at the budget: no forward call predicts the forced token.
        trace_calls = [P + k for k in range(trace_len)]
    return int(sum(forward_flops(s, blocks, spec) for s in trace_calls) + sum(forward_flops(prefix_len + j, blocks, spec) for j in range(6)))


def test_coloring_cot_flops_match_actual_path_for_all_budgets():
    torch.manual_seed(1)
    spec = ModelSpec("coloring", "looped", C.VOCAB_SIZE, C.MAX_SEQ_LEN, 32, 4, 64, 2, 0.0)
    model = build_model(spec).eval()
    prompts = np.asarray([C.mask_to_prompt(0b101010101010101), C.mask_to_prompt(0b111100001111000), C.mask_to_prompt(1)], dtype=np.int64)
    for budget in (0, 1, 4, 8, 16, 32, 64):
        out = C.generate_coloring_cot(model, prompts, budget=budget, batch_size=2, device="cpu", temperature=0.0)
        assert out["answers"].shape == (3, 6)
        assert np.all((out["answers"] >= 0) & (out["answers"] <= 2))
        for i in range(3):
            exp = _expected_cot_flops(out, i, budget, C.PROMPT_LEN, model.num_blocks, spec)
            assert int(round(out["flops"][i])) == exp
            assert out["flops"][i] > 0
            if budget == 0:
                assert out["trace_len"][i] == 0 and bool(out["forced_marker"][i]) and not bool(out["marker_emitted"][i])
            if bool(out["marker_emitted"][i]):
                assert not bool(out["forced_marker"][i])
                assert len(out["trace_tokens"][i]) == int(out["trace_len"][i])
            else:
                assert bool(out["forced_marker"][i])
                assert len(out["trace_tokens"][i]) == int(out["trace_len"][i]) == budget


def test_direct_coloring_flops_match_expected_and_are_budget_independent():
    torch.manual_seed(2)
    spec = ModelSpec("coloring", "standard", C.VOCAB_SIZE, C.MAX_SEQ_LEN, 32, 4, 64, 3, 0.0)
    model = build_model(spec).eval()
    prompts = np.asarray([C.mask_to_prompt(12345), C.mask_to_prompt(54321)], dtype=np.int64)
    out = C.generate_coloring_direct(model, prompts, batch_size=2, device="cpu", temperature=0.0)
    expected = sum(forward_flops(C.PROMPT_LEN + j, 3, spec) for j in range(6))
    assert np.allclose(out["flops"], expected)
    assert out["trace_tokens"] is None
    assert np.all(out["trace_len"] == 0)
