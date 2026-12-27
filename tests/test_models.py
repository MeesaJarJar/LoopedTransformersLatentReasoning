from __future__ import annotations

import pytest
import torch

from src.flops import forward_flops
from src.models import (
    ModelSpec,
    build_model,
    count_parameters,
    find_param_matched_standard,
)
from src import tasks_coloring as C
from src import tasks_geometry as G


def _spec(variant: str, n_layers: int, vocab: int = 41, max_seq: int = 24, d: int = 32, h: int = 4, ff: int = 64) -> ModelSpec:
    return ModelSpec(
        task="test",
        variant=variant,
        vocab_size=vocab,
        max_seq_len=max_seq,
        d_model=d,
        n_heads=h,
        d_ff=ff,
        n_layers=n_layers,
        dropout=0.0,
    )


def _copy_standard_to_looped(std, loop) -> None:
    loop.token_emb.load_state_dict(std.token_emb.state_dict())
    loop.pos_emb.load_state_dict(std.pos_emb.state_dict())
    loop.block.load_state_dict(std.blocks[0].state_dict())
    loop.ln_f.load_state_dict(std.ln_f.state_dict())
    loop.head.load_state_dict(std.head.state_dict())
    assert torch.all(loop.loop_emb.weight == 0)


def test_looped_r1_equals_standard_one_block_with_zero_loop_embeddings():
    torch.manual_seed(0)
    s_spec = _spec("standard", 1)
    l_spec = _spec("looped", 1)
    std = build_model(s_spec).eval()
    loop = build_model(l_spec).eval()
    _copy_standard_to_looped(std, loop)

    ids = torch.randint(1, 40, (3, 11))
    ids[1, 8:] = 0
    attn = torch.ones_like(ids)
    attn[1, 8:] = 0
    with torch.no_grad():
        out_std = std(ids, attention_mask=attn)
        out_loop = loop(ids, attention_mask=attn)
    torch.testing.assert_close(out_std, out_loop, atol=1e-6, rtol=1e-6)


def test_loop_step_embeddings_are_used_and_change_r2_behaviour():
    torch.manual_seed(1)
    loop = build_model(_spec("looped", 2)).eval()
    ids = torch.randint(1, 40, (2, 9))
    gen = torch.Generator(device="cpu").manual_seed(123)
    # A non-constant random vector survives the block's LayerNorm; a constant
    # 0.05 vector would be almost entirely cancelled by LayerNorm.
    noise = torch.randn(loop.loop_emb.weight.shape[1], generator=gen)
    noise = noise - noise.mean()
    assert noise.std() > 0.5
    with torch.no_grad():
        base = loop(ids)
        loop.loop_emb.weight[1].copy_(noise)
        changed = loop(ids)
    assert not torch.allclose(base, changed)
    assert (changed - base).abs().max() > 1e-4


def test_causal_mask_prevents_future_token_leakage():
    torch.manual_seed(2)
    loop = build_model(_spec("looped", 2)).eval()
    ids1 = torch.randint(1, 40, (2, 10))
    ids2 = ids1.clone()
    ids2[:, 6:] = torch.randint(1, 40, (2, 4))
    with torch.no_grad():
        out1 = loop(ids1)
        out2 = loop(ids2)
    torch.testing.assert_close(out1[:, :6], out2[:, :6], atol=1e-6, rtol=1e-5)


def test_padding_keys_do_not_affect_real_token_logits():
    torch.manual_seed(3)
    loop = build_model(_spec("looped", 3)).eval()
    ids = torch.randint(1, 40, (2, 7))
    ids_padded = torch.cat([ids, torch.zeros((2, 4), dtype=torch.long)], dim=1)
    attn = torch.ones((2, 11), dtype=torch.long)
    attn[:, 7:] = 0
    ids_padded[0, 7:] = torch.randint(1, 40, (4,))  # arbitrary values under pad mask
    with torch.no_grad():
        out_unpadded = loop(ids)
        out_padded = loop(ids_padded, attention_mask=attn)
    torch.testing.assert_close(out_unpadded, out_padded[:, :7], atol=1e-6, rtol=1e-5)


@pytest.mark.parametrize(
    "task_name,vocab,max_seq",
    [("geometry", G.VOCAB_SIZE, G.MAX_SEQ_LEN), ("coloring", C.VOCAB_SIZE, C.MAX_SEQ_LEN)],
)
def test_headline_parameter_budgets_and_param_matching(task_name, vocab, max_seq):
    d, h, ff, max_loops = 64, 4, 128, 8
    loop_spec = ModelSpec(task_name, "looped", vocab, max_seq, d, h, ff, max_loops, 0.0)
    std_c_spec = ModelSpec(task_name, "standard", vocab, max_seq, d, h, ff, max_loops, 0.0)
    loop_params = count_parameters(build_model(loop_spec))
    std_c_params = count_parameters(build_model(std_c_spec))
    assert loop_params <= 300_000
    assert std_c_params <= 300_000
    # Compute-matched baseline has strictly more parameters (untied blocks).
    assert std_c_params > 4 * loop_params

    match = find_param_matched_standard(loop_params, task_name, vocab, max_seq, n_heads=h)
    assert match["spec"]["variant"] == "standard"
    assert match["spec"]["n_layers"] == 1
    assert match["params"] <= 300_000
    assert match["relative_diff_percent"] < 5.0
    assert match["params"] == count_parameters(build_model(_spec_from_match(match)))


def _spec_from_match(match) -> ModelSpec:
    from src.models import spec_from_dict

    return spec_from_dict(match["spec"])


def test_r8_looped_params_and_std_c_differ_by_tied_weights_only():
    vocab, max_seq = 29, 96
    loop = build_model(_spec("looped", 8, vocab=vocab, max_seq=max_seq, d=64, h=4, ff=128))
    std = build_model(_spec("standard", 8, vocab=vocab, max_seq=max_seq, d=64, h=4, ff=128))
    n_loop = count_parameters(loop)
    n_std = count_parameters(std)
    # One shared block + loop embeddings vs eight untied blocks.
    block_params = count_parameters(loop.block)
    assert n_std - n_loop == 7 * block_params - 8 * 64


def test_forward_flops_scales_with_params_and_model():
    spec = _spec("standard", 1, vocab=29, max_seq=96, d=64, h=4, ff=128)
    model = build_model(spec)
    from src.flops import block_forward_flops

    S = 31
    expected = forward_flops(S, 1, spec)
    assert expected == 1 * block_forward_flops(S, 64, 128) + 2 * S * 64 * 29
    # Matmul-parameter part of the model: block projections + FFN + head.
    matmul_params = 4 * 64 * 64 + 2 * 64 * 128 + 64 * 29
    assert expected > 2 * S * matmul_params  # attention quadratic term adds more
    assert count_parameters(model) > matmul_params  # embeddings/LN/biases also count as params
