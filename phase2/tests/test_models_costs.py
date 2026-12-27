from __future__ import annotations

import itertools

import pytest
import torch

from phase2.core.costs import (
    block_forward_flops,
    cot_inference_costs,
    direct_inference_costs,
    forward_flops,
    head_flops_one_position,
    incremental_block_flops,
)
from phase2.core.models import (
    ModelSpec,
    build_model,
    count_parameters,
    find_param_matched_standard,
    sinusoidal_encoding,
)


def _spec(variant="looped", n_layers=2, d_model=16, n_heads=4, d_ff=32, **kw):
    return ModelSpec(
        task="pointer_chasing",
        variant=variant,
        vocab_size=50,
        max_seq_len=kw.pop("max_seq_len", 48),
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        n_layers=n_layers,
        dropout=0.0,
        **kw,
    )


def test_sinusoidal_encoding_determinism_and_extrapolation():
    short = sinusoidal_encoding(torch.arange(10), 64)
    long = sinusoidal_encoding(torch.arange(40), 64)
    assert short.shape == (10, 64) and long.shape == (40, 64)
    assert torch.equal(short, sinusoidal_encoding(torch.arange(10), 64))
    assert torch.allclose(long[:10], short, atol=0, rtol=0)
    assert torch.isfinite(long).all()
    assert float(long.abs().max()) <= 1.0 + 1e-6
    # every position has a distinct code
    assert not torch.allclose(long[0], long[1])
    assert not torch.allclose(long[1], long[4])
    # loop-step encodings t=0..15 are deterministic and prefix-consistent
    loop_a = sinusoidal_encoding(torch.arange(16), 64)
    loop_b = sinusoidal_encoding(torch.arange(8), 64)
    assert torch.equal(loop_a[:8], loop_b)
    # scalar input returns a single vector
    v3 = sinusoidal_encoding(3, 64)
    assert v3.shape == (64,)
    assert torch.equal(v3, loop_a[3])
    # int input too
    assert torch.equal(sinusoidal_encoding(3, 64), loop_a[3])
    # odd d_model works and is deterministic
    odd = sinusoidal_encoding(torch.arange(5), 7)
    assert odd.shape == (5, 7) and torch.isfinite(odd).all()
    assert torch.equal(odd[:3], sinusoidal_encoding(torch.arange(3), 7))
    # base frequencies: position 0 is [0,1,0,1,...]
    p0 = sinusoidal_encoding(0, 8)
    assert torch.allclose(p0[0::2], torch.zeros(4)) and torch.allclose(p0[1::2], torch.ones(4))


def test_models_use_fixed_encodings_and_untied_head():
    looped = build_model(_spec("looped", n_layers=4))
    std = build_model(_spec("standard", n_layers=4))
    for model in (looped, std):
        keys = set(model.state_dict().keys())
        assert not any("pos_emb" in k or "loop_emb" in k for k in keys)
        if model is looped:
            assert not any(k.startswith("blocks.") for k in keys)
            assert any(k.startswith("block.") for k in keys)
        else:
            assert any(k.startswith("blocks.0.") for k in keys)
        assert model.head.weight.data_ptr() != model.token_emb.weight.data_ptr()
        assert all(p.dtype == torch.float32 for p in model.parameters())
    # changing token_emb does not change head.weight
    before = looped.head.weight.detach().clone()
    with torch.no_grad():
        looped.token_emb.weight.add_(1.0)
    assert torch.equal(looped.head.weight, before)


def test_parameter_counts_and_param_matching():
    kw = {"d_model": 64, "n_heads": 4, "d_ff": 128}
    looped1 = build_model(_spec("looped", n_layers=1, **kw))
    looped2 = build_model(_spec("looped", n_layers=2, **kw))
    looped8 = build_model(_spec("looped", n_layers=8, **kw))
    std1 = build_model(_spec("standard", n_layers=1, **kw))
    std2 = build_model(_spec("standard", n_layers=2, **kw))
    std8 = build_model(_spec("standard", n_layers=8, **kw))
    assert count_parameters(looped1) == count_parameters(looped2) == count_parameters(looped8) == count_parameters(std1) == 40000
    assert count_parameters(std2) == 73472
    assert count_parameters(std8) == 274304
    assert count_parameters(std8) == count_parameters(std1) + 7 * (count_parameters(std2) - count_parameters(std1))

    best = find_param_matched_standard(40000, {"max_seq_len": 48, "dropout": 0.0})
    assert best["params"] == 40000 and best["absolute_diff"] == 0
    assert best["spec"]["d_model"] == 64 and best["spec"]["d_ff"] == 128 and best["spec"]["n_layers"] == 1
    assert best["relative_diff_percent"] == 0.0
    # larger targets select wider blocks
    best2 = find_param_matched_standard(100000, {"max_seq_len": 48, "dropout": 0.0})
    assert best2["params"] > 40000 and best2["rel_diff"] < 0.03
    assert best2["spec"]["n_layers"] == 1


def test_forward_shapes_early_exit_and_arbitrary_loop_counts():
    torch.manual_seed(0)
    looped = build_model(_spec("looped", n_layers=2)).eval()
    ids = torch.randint(0, 50, (3, 12))
    for t in (1, 2, 3, 4, 8, 12, 16):
        logits = looped(ids, n_steps=t)
        assert logits.shape == (3, 12, 50) and torch.isfinite(logits).all()
    with pytest.raises(ValueError):
        looped(ids, n_steps=0)
    std = build_model(_spec("standard", n_layers=3)).eval()
    for t in (1, 2, 3):
        assert std(ids, n_steps=t).shape == (3, 12, 50)
    with pytest.raises(ValueError):
        std(ids, n_steps=4)
    with pytest.raises(ValueError):
        std(ids, n_steps=0)
    # max_seq_len is enforced by both
    with pytest.raises(ValueError):
        looped(torch.randint(0, 50, (1, 49)))
    with pytest.raises(ValueError):
        std(torch.randint(0, 50, (1, 49)))


@pytest.mark.parametrize("variant", ["looped", "standard"])
def test_causal_no_leakage_and_padding_mask(variant):
    torch.manual_seed(1)
    model = build_model(_spec(variant, n_layers=2)).eval()
    ids = torch.randint(1, 50, (2, 8))
    logits = model(ids)
    ids2 = ids.clone()
    ids2[:, 4:] = (ids2[:, 4:] + 7) % 50
    logits2 = model(ids2)
    assert torch.allclose(logits[:, :4], logits2[:, :4], atol=1e-6)
    assert not torch.allclose(logits[:, 4:], logits2[:, 4:])

    # right padding must not affect logits at real positions
    attn = torch.zeros((2, 8), dtype=torch.long)
    attn[0, :5] = 1
    attn[1, :7] = 1
    logits_p = model(ids, attention_mask=attn)
    ids3 = ids.clone()
    ids3[0, 5:] = 49
    ids3[1, 7:] = 48
    logits_p2 = model(ids3, attention_mask=attn)
    assert torch.allclose(logits_p[0, :5], logits_p2[0, :5], atol=1e-6)
    assert torch.allclose(logits_p[0, :5], logits[0, :5], atol=1e-6)
    assert torch.allclose(logits_p[1, :7], logits[1, :7], atol=1e-6)


def test_looped_equals_standard_with_shared_weights_and_zero_loop_enc():
    torch.manual_seed(2)
    looped = build_model(_spec("looped", n_layers=3, loop_enc_scale=0.0)).eval()
    std = build_model(_spec("standard", n_layers=3)).eval()
    with torch.no_grad():
        std.token_emb.weight.copy_(looped.token_emb.weight)
        std.ln_f.weight.copy_(looped.ln_f.weight)
        std.ln_f.bias.copy_(looped.ln_f.bias)
        std.head.weight.copy_(looped.head.weight)
        for blk in std.blocks:
            blk.load_state_dict(looped.block.state_dict())
    ids = torch.randint(0, 50, (4, 11))
    attn = torch.ones((4, 11), dtype=torch.long)
    attn[1, 7:] = 0
    attn[3, 4:] = 0
    out_l = looped(ids, attention_mask=attn)
    out_s = std(ids, attention_mask=attn)
    assert torch.allclose(out_l, out_s, atol=1e-6)
    # standard early exit after 2 blocks equals manual looped run with 2 steps
    out_s2 = std(ids, attention_mask=attn, n_steps=2)
    out_l2 = looped(ids, attention_mask=attn, n_steps=2)
    assert torch.allclose(out_s2, out_l2, atol=1e-6)
    # std blocks 0 and 1 are tied to looped.block via the copy, so 2-step outputs match


def test_looped_loop_encoding_and_spec_depth_equivalence():
    torch.manual_seed(3)
    looped3 = build_model(_spec("looped", n_layers=3, loop_enc_scale=1.0)).eval()
    ids = torch.randint(0, 50, (2, 9))
    # manual two-loop computation
    x = looped3.embed(ids)
    mask = torch.ones((9, 9), dtype=torch.bool).tril().view(1, 1, 9, 9)
    with torch.no_grad():
        for t in range(2):
            enc = sinusoidal_encoding(t, looped3.spec.d_model)
            x = looped3.block(x + enc, mask)
        manual = looped3.head(looped3.ln_f(x))
    assert torch.allclose(looped3(ids, n_steps=2), manual, atol=1e-6)
    # a model with spec.n_layers=2 and the same weights gives the same 2-step output
    looped2 = build_model(_spec("looped", n_layers=2, loop_enc_scale=1.0)).eval()
    looped2.load_state_dict(looped3.state_dict())
    assert torch.allclose(looped2(ids), looped3(ids, n_steps=2), atol=1e-6)
    # adding loop encoding actually changes the result vs zero loop encodings
    looped0 = build_model(_spec("looped", n_layers=2, loop_enc_scale=0.0)).eval()
    looped0.load_state_dict(looped3.state_dict())
    assert not torch.allclose(looped0(ids), looped3(ids, n_steps=2), atol=1e-4)


def test_per_row_n_steps_matches_individual_forwards():
    torch.manual_seed(4)
    model = build_model(_spec("looped", n_layers=2, loop_enc_scale=1.0, max_seq_len=32)).eval()
    lengths = [7, 12, 9, 15]
    seqs = [torch.randint(0, 50, (L,)) for L in lengths]
    S = max(lengths)
    ids = torch.zeros((len(seqs), S), dtype=torch.long)
    attn = torch.zeros((len(seqs), S), dtype=torch.long)
    for i, (seq, L) in enumerate(zip(seqs, lengths)):
        ids[i, :L] = seq
        attn[i, :L] = 1
    steps = torch.tensor([2, 5, 3, 8], dtype=torch.long)
    out = model(ids, attention_mask=attn, n_steps=steps)
    assert torch.isfinite(out).all()
    for i, (seq, L, r) in enumerate(zip(seqs, lengths, steps.tolist())):
        single = model(seq.unsqueeze(0), n_steps=int(r))
        assert torch.allclose(out[i, :L], single[0], atol=1e-5), f"row {i} r={r}"
    # changing padded tokens of each row must not affect that row's real logits
    ids2 = ids.clone()
    for i, L in enumerate(lengths):
        if L < S:
            ids2[i, L:] = 37
    out2 = model(ids2, attention_mask=attn, n_steps=steps)
    for i, L in enumerate(lengths):
        assert torch.allclose(out[i, :L], out2[i, :L], atol=1e-6)
    with pytest.raises(ValueError):
        model(ids, attention_mask=attn, n_steps=torch.tensor([2, 0, 3, 4]))
    with pytest.raises(NotImplementedError):
        model.forward_trace(ids, attention_mask=attn, n_steps=steps)
    # forward_trace scalar path: attention weights present per loop
    trace = model.forward_trace(ids, attention_mask=attn, n_steps=3)
    assert len(trace["attn"]) == 3 and len(trace["loop_residual"]) == 3
    assert trace["attn"][0].shape == (len(seqs), 4, S, S)
    assert torch.allclose(trace["logits"], model(ids, attention_mask=attn, n_steps=3), atol=1e-6)


def test_analytic_cost_formulas_and_conventions():
    d, ff, vocab, S, L = 64, 128, 50, 20, 8
    spec = _spec("looped", n_layers=L, d_model=d, n_heads=4, d_ff=ff)
    expected_block = 8 * S * d * d + 4 * S * S * d + 4 * S * d * ff
    assert block_forward_flops(S, d, ff) == expected_block
    assert forward_flops(S, L, spec) == L * expected_block + 2 * S * d * vocab
    assert head_flops_one_position(d, vocab) == 2 * d * vocab
    assert incremental_block_flops(S, d, ff) == 8 * d * d + 4 * S * d + 4 * d * ff
    for s in (1, 5, 17, 28, 45):
        assert forward_flops(s, L, spec) > 0
    vals = [forward_flops(s, L, spec) for s in range(1, 30)]
    assert all(b > a for a, b in zip(vals, vals[1:]))

    # direct costs
    c = direct_inference_costs(20, 8, spec)
    assert c["no_cache_flops"] == forward_flops(20, 8, spec)
    d_, ff_, vocab_ = 64, 128, 50
    assert c["kv_cache_flops"] == 8 * block_forward_flops(20, d_, ff_) + 2 * d_ * vocab_
    assert c["no_cache_flops"] >= c["kv_cache_flops"] > 0


def test_cot_costs_exact_cases_and_no_cache_ge_cached():
    d, ff, vocab = 64, 128, 50
    spec = _spec("standard", n_layers=2, d_model=d, n_heads=4, d_ff=ff)
    depth = 2
    head1 = 2 * d * vocab

    # T=0 forced marker only: no-cache = forward(P+1); cached = blocks(P) + inc(P+1) + 1 head
    P = 20
    c = cot_inference_costs(P, depth, spec, trace_len=0, marker_emitted=False, budget=0)
    assert c["no_cache_flops"] == forward_flops(P + 1, depth, spec)
    assert c["kv_cache_flops"] == depth * block_forward_flops(P, d, ff) + depth * incremental_block_flops(P + 1, d, ff) + head1
    assert c["no_cache_forward_calls"] == 1

    # voluntary marker at step 0 with budget > 0:
    c = cot_inference_costs(P, depth, spec, trace_len=0, marker_emitted=True, budget=4)
    assert c["no_cache_flops"] == forward_flops(P, depth, spec) + forward_flops(P + 1, depth, spec)
    assert c["kv_cache_flops"] == depth * block_forward_flops(P, d, ff) + 2 * head1 + depth * incremental_block_flops(P + 1, d, ff)
    assert c["no_cache_forward_calls"] == 2

    # forced marker at budget T=2: prefill head; trace token 0 processed with head (needed
    # to choose trace token 1); trace token 1 processed WITHOUT head (budget reached);
    # forced marker processed as context WITH head to sample final VALUE.
    c = cot_inference_costs(P, depth, spec, trace_len=2, marker_emitted=False, budget=2)
    assert c["no_cache_flops"] == sum(forward_flops(s, depth, spec) for s in (P, P + 1, P + 3))
    expected_kv = (
        depth * block_forward_flops(P, d, ff)
        + head1
        + depth * incremental_block_flops(P + 1, d, ff) + head1
        + depth * incremental_block_flops(P + 2, d, ff)
        + depth * incremental_block_flops(P + 3, d, ff) + head1
    )
    assert c["kv_cache_flops"] == expected_kv
    assert c["no_cache_forward_calls"] == 3

    # voluntary marker after 2 trace tokens with budget 4
    c = cot_inference_costs(P, depth, spec, trace_len=2, marker_emitted=True, budget=4)
    assert c["no_cache_flops"] == sum(forward_flops(s, depth, spec) for s in (P, P + 1, P + 2, P + 3))
    expected_kv = (
        depth * block_forward_flops(P, d, ff)
        + head1
        + depth * incremental_block_flops(P + 1, d, ff) + head1
        + depth * incremental_block_flops(P + 2, d, ff) + head1
        + depth * incremental_block_flops(P + 3, d, ff) + head1
    )
    assert c["kv_cache_flops"] == expected_kv

    # exhaustive properties including no-cache >= cached and positivity
    for P, depth_, budget in itertools.product((13, 20, 28), (1, 2, 8), (0, 1, 2, 4, 8, 12, 16)):
        spec_d = _spec("standard", n_layers=depth_, d_model=d, n_heads=4, d_ff=ff)
        paths = [(0, False)] if budget == 0 else [(t, True) for t in range(budget)] + [(budget, False)]
        prev_forced = None
        for t, emitted in paths:
            c = cot_inference_costs(P, depth_, spec_d, trace_len=t, marker_emitted=emitted, budget=budget)
            assert c["kv_cache_flops"] > 0
            assert c["no_cache_flops"] > c["kv_cache_flops"], (P, depth_, budget, t, emitted)
            if not emitted:
                prev_forced = c
        assert prev_forced is not None

    # forced token extends context: forced T=2 cached > hypothetical without marker processing
    c2 = cot_inference_costs(P, depth, spec, trace_len=2, marker_emitted=False, budget=2)
    assert c2["kv_cache_flops"] > depth * incremental_block_flops(P + 2, d, ff)

    # invalid combinations
    with pytest.raises(ValueError):
        cot_inference_costs(P, depth, spec, trace_len=4, marker_emitted=True, budget=4)
    with pytest.raises(ValueError):
        cot_inference_costs(P, depth, spec, trace_len=1, marker_emitted=False, budget=2)
    with pytest.raises(ValueError):
        cot_inference_costs(P, depth, spec, trace_len=0, marker_emitted=True, budget=0)
    with pytest.raises(ValueError):
        cot_inference_costs(P, depth, spec, trace_len=0, marker_emitted=False, budget=-1)
