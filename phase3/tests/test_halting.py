from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from phase2.core import tasks as T
from phase2.core.costs import direct_inference_costs
from phase2.core.models import ModelSpec, LoopedTransformer, build_model
from phase2.core.train import build_direct_samples
from phase2.core.utils import set_seed
from phase3.core import halting as H


def _spec(n_layers=16, d_model=16, n_heads=4, d_ff=32, max_seq_len=48, loop_enc_scale=0.1):
    return ModelSpec(
        task="pointer_chasing",
        variant="looped",
        vocab_size=50,
        max_seq_len=max_seq_len,
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        n_layers=n_layers,
        dropout=0.0,
        loop_enc_scale=loop_enc_scale,
    )


def _ex(ks=(1, 2, 3, 4), seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for i, k in enumerate(ks):
        tid = int(rng.integers(0, T.N_TABLES))
        out.append(T.build_example(tid, (i + seed) % 6, int(k)))
    return out


def _inv_sigmoid(p: torch.Tensor) -> torch.Tensor:
    return torch.logit(p.clamp(1e-6, 1 - 1e-6))


# ---------------------------------------------------------------------------
# Model shape / params / padding consistency
# ---------------------------------------------------------------------------
def test_halting_model_param_counts_and_shapes():
    spec = _spec(n_layers=16, d_model=16)
    model = H.build_halting_model(spec, halt_hidden=8)
    pc = H.count_halting_parameters(model)
    expected_halt = 2 * 16 * 8 + 8 + 8 * 1 + 1
    assert pc["params_halt_head"] == expected_halt
    assert pc["params_base"] == sum(p.numel() for p in LoopedTransformer(spec).parameters())
    assert pc["params_total"] == pc["params_base"] + pc["params_halt_head"]
    # full-size default parameter facts: 40,000 base + 4,161 halt head = 44,161
    full = H.build_halting_model(_spec(n_layers=16, d_model=64, n_heads=4, d_ff=128), halt_hidden=32)
    pcf = H.count_halting_parameters(full)
    assert pcf == {"params_base": 40000, "params_halt_head": 4161, "params_total": 44161}
    assert full.t_max == 16

    ids = torch.randint(0, 50, (3, 10))
    out = model.forward_loops(ids, return_last_hiddens=True)
    assert out["answer_logits"].shape == (3, 16, 6)
    assert out["hazard_logits"].shape == (3, 16)
    assert out["last_hiddens"].shape == (3, 16, 16)
    assert torch.isfinite(out["answer_logits"]).all() and torch.isfinite(out["hazard_logits"]).all()
    # vectorized loop readouts equal per-loop ln_f+head and halt_head applied to stored residuals
    with torch.no_grad():
        from phase2.core.models import sinusoidal_encoding

        hvar = out["last_hiddens"]  # (B, T, D)
        z_all = model.base.head(model.base.ln_f(hvar))[:, :, list(T.VALUE_IDS)]
        assert torch.allclose(out["answer_logits"], z_all, atol=1e-6)
        feat = sinusoidal_encoding(torch.arange(16), 16).unsqueeze(0).expand_as(hvar)
        a_all = model.halt_head(torch.cat([hvar, feat], dim=-1)).squeeze(-1)
        assert torch.allclose(out["hazard_logits"], a_all, atol=1e-6)
    # logits are exactly the VALUE_ID token logits of the shared final LN + head at QUERY
    with torch.no_grad():
        td = model.forward_loops(ids, t_max=4)
        x = model.base.embed(ids)
        from phase2.core.models import _causal_key_mask, sinusoidal_encoding

        mask = _causal_key_mask(None, 10, ids.device)
        enc = sinusoidal_encoding(torch.arange(4), 16) * spec.loop_enc_scale
        for step in range(4):
            x = model.base.block(x + enc[step], mask)
        h_last = x[:, -1, :]
        z_manual = model.base.head(model.base.ln_f(h_last))[:, list(T.VALUE_IDS)]
        assert torch.allclose(td["answer_logits"][:, -1, :], z_manual, atol=1e-5)
    with pytest.raises(ValueError):
        model.forward_loops(ids, t_max=0)
    with pytest.raises(ValueError):
        model.forward_loops(ids, t_max=17)


def test_halting_batch_padding_consistency():
    torch.manual_seed(1)
    model = H.build_halting_model(_spec(n_layers=5, d_model=16), halt_hidden=8).eval()
    exs = _ex(ks=(1, 2, 4), seed=3)
    prompts = [ex["prompt"] for ex in exs]
    ids, attn = H._pad_prompts(prompts, torch.device("cpu"))
    with torch.no_grad():
        batch = model.forward_loops(ids, attention_mask=attn)
        for i, p in enumerate(prompts):
            single = model.forward_loops(torch.as_tensor([p], dtype=torch.long))
            assert torch.allclose(batch["answer_logits"][i], single["answer_logits"][0], atol=1e-5)
            assert torch.allclose(batch["hazard_logits"][i], single["hazard_logits"][0], atol=1e-5)
        # changing padded positions must not affect any real-row readout
        ids2 = ids.clone()
        for i, p in enumerate(prompts):
            if len(p) < ids.shape[1]:
                ids2[i, len(p) :] = 41
        batch2 = model.forward_loops(ids2, attention_mask=attn)
        assert torch.allclose(batch["answer_logits"], batch2["answer_logits"], atol=1e-6)
        assert torch.allclose(batch["hazard_logits"], batch2["hazard_logits"], atol=1e-6)


# ---------------------------------------------------------------------------
# Halting distributions and decisions
# ---------------------------------------------------------------------------
def test_ponder_and_bce_pmf_properties():
    torch.manual_seed(2)
    a = torch.randn(5, 16)
    pp = H.ponder_pmf(a)
    pmf = pp["pmf"]
    assert pmf.shape == (5, 16)
    assert torch.allclose(pmf.sum(dim=1), torch.ones(5), atol=1e-5)
    assert (pmf >= 0).all()
    assert torch.allclose(pp["halt_probs"][:, -1], torch.ones(5))
    # lambda_T is forced to 1: the last hazard logit has no effect on the Ponder pmf
    a2 = a.clone()
    a2[:, -1] += 100.0
    assert torch.allclose(H.ponder_pmf(a2)["pmf"], pmf, atol=0.0)
    assert ((pp["expected_loops"] >= 1) & (pp["expected_loops"] <= 16)).all()
    assert (pp["halt_entropy"] >= 0).all()
    assert (pp["halt_entropy"] <= math.log(16) + 1e-4).all()

    bp = H.bce_implied_pmf(a)
    assert torch.allclose(bp["pmf"].sum(dim=1), torch.ones(5), atol=1e-5)
    assert (bp["pmf"] >= 0).all()
    assert ((bp["expected_loops"] >= 1) & (bp["expected_loops"] <= 16)).all()
    assert (bp["halt_entropy"] >= 0).all()

    # extreme hazards: strongly positive -> halt immediately; strongly negative -> halt at T
    hi = torch.full((2, 16), 30.0)
    lo = torch.full((2, 16), -30.0)
    assert torch.allclose(H.ponder_pmf(hi)["pmf"][:, 0], torch.ones(2), atol=1e-5)
    assert torch.allclose(H.ponder_pmf(lo)["pmf"][:, -1], torch.ones(2), atol=1e-5)
    assert torch.allclose(H.bce_implied_pmf(hi)["pmf"][:, 0], torch.ones(2), atol=1e-5)
    assert torch.allclose(H.bce_implied_pmf(lo)["pmf"][:, -1], torch.ones(2), atol=1e-5)
    # T=1 edge case
    one = torch.zeros(3, 1)
    assert torch.allclose(H.ponder_pmf(one)["pmf"], torch.ones(3, 1))
    assert torch.allclose(H.bce_implied_pmf(one)["pmf"], torch.ones(3, 1))


def _z_with_winner_by_step(T_: int, B: int):
    # at loop t (1-based), class (t-1)%6 has the largest logit
    z = torch.zeros(B, T_, 6)
    for t in range(1, T_ + 1):
        z[:, t - 1, (t - 1) % 6] = 5.0
    return z


def test_halt_decisions_ponder_threshold_and_mixture():
    T_ = 4
    B = 3
    z = _z_with_winner_by_step(T_, B)
    probs = [
        torch.tensor([0.2, 0.6, 0.9]),  # cum: .2, .68, .968 -> t*=2
        torch.tensor([0.1, 0.1, 0.1]),  # cum before T: .1,.19,.271 -> t*=4
        torch.tensor([0.6, 0.1, 0.1]),  # cum: .6 -> t*=1
    ]
    haz = torch.stack([_inv_sigmoid(p) for p in probs], dim=0)
    haz_full = torch.cat([haz, torch.zeros(B, 1)], dim=1)
    dec = H.halt_decisions(z, haz_full, "ponder", threshold=0.5)
    assert dec["t_star"].tolist() == [2, 4, 1]
    assert dec["hard_pred"].tolist() == [1, 3, 0]
    # manual pmf + mixture
    lam = torch.cat([probs[0], torch.ones(1)])
    pmf0 = torch.stack([lam[t] * torch.prod(1 - lam[:t]) for t in range(T_)])
    assert torch.allclose(dec["pmf"][0], pmf0, atol=1e-6)
    mix0 = (pmf0.unsqueeze(-1) * torch.softmax(z[0], dim=-1)).sum(dim=0)
    assert int(dec["mixture_pred"][0]) == int(mix0.argmax()) == 1  # winner at t=2 (class 1) dominates
    exp0 = float((pmf0 * torch.arange(1, 5)).sum())
    assert dec["expected_loops"][0].item() == pytest.approx(exp0, abs=1e-5)
    # higher threshold delays halt (ex0 cum .68 < .75 so t*=3)
    dec2 = H.halt_decisions(z, haz_full, "ponder", threshold=0.75)
    assert dec2["t_star"].tolist() == [3, 4, 4]
    assert dec2["hard_pred"].tolist() == [2, 3, 3]
    # invalid inputs
    with pytest.raises(ValueError):
        H.halt_decisions(z, haz_full, "unknown")
    with pytest.raises(ValueError):
        H.halt_decisions(z[:, :, :5], haz_full, "ponder")


def test_halt_decisions_bce_threshold_and_fallback():
    T_ = 4
    B = 3
    z = _z_with_winner_by_step(T_, B)
    q = torch.tensor(
        [
            [0.2, 0.55, 0.1, 0.05],  # first >= .5 at t=2
            [0.1, 0.2, 0.3, 0.4],  # none >= .5 -> fallback t=T=4
            [0.1, 0.2, 0.3, 0.6],  # first >= .5 at t=4 (also fallback)
        ]
    )
    haz = _inv_sigmoid(q)
    dec = H.halt_decisions(z, haz, "bce", threshold=0.5)
    assert dec["t_star"].tolist() == [2, 4, 4]
    assert dec["hard_pred"].tolist() == [1, 3, 3]
    assert dec["mixture_pred"] is None and dec["mixture_probs"] is None
    assert torch.allclose(dec["pmf"].sum(dim=1), torch.ones(B), atol=1e-5)
    # implied pmf for row 0: p1=.2, p2=.8*.55=.44, p3=.8*.45*.1=.036, p4=residual=.324
    assert torch.allclose(dec["pmf"][0], torch.tensor([0.2, 0.44, 0.036, 0.324]), atol=1e-5)
    # lower threshold halts row 1 at its first q >= 0.2 (t=2)
    dec2 = H.halt_decisions(z, haz, "bce", threshold=0.2)
    assert dec2["t_star"].tolist() == [1, 2, 2]
    # explicit fallback when threshold > 1 is not allowed, but q_T can be the first crossing
    dec3 = H.halt_decisions(z[:2], _inv_sigmoid(torch.full((2, T_), 0.2)), "bce", threshold=0.5)
    assert dec3["t_star"].tolist() == [T_, T_]


# ---------------------------------------------------------------------------
# Targets and losses
# ---------------------------------------------------------------------------
def test_halting_targets_alignment():
    T_ = 4
    k_vals = [2, 3]
    traj = [[1, 4], [2, 0, 5]]
    vt, ht = H.halting_targets(k_vals, traj, T_)
    assert vt.tolist() == [[1, 4, 4, 4], [2, 0, 5, 5]]
    assert ht.tolist() == [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]]
    with pytest.raises(ValueError):
        H.halting_targets([5], [[0, 0, 0, 0, 0]], 4)
    with pytest.raises(ValueError):
        H.halting_targets([2], [[0]], 4)


def test_ponder_loss_manual_and_gradients():
    torch.manual_seed(5)
    B, T_ = 2, 4
    z = torch.randn(B, T_, 6, requires_grad=True)
    haz = torch.randn(B, T_, requires_grad=True)
    k_vals = [2, 3]
    traj = [[1, 4], [2, 0, 5]]
    value_targets, _ = H.halting_targets(k_vals, traj, T_)

    lam = torch.cat([torch.sigmoid(haz[:, : T_ - 1]), torch.ones(B, 1)], dim=1)
    pmf = lam * torch.cat([torch.ones(B, 1), torch.cumprod(1 - lam, dim=1)[:, :-1]], dim=1)
    mix = (pmf.unsqueeze(-1) * torch.softmax(z, dim=-1)).sum(dim=1).clamp_min(1e-12)
    y = value_targets[:, -1]
    mix_ce = -torch.log(mix[torch.arange(B), y]).mean()
    exp_loops = (pmf * torch.arange(1, T_ + 1).float()).sum(dim=1).mean()
    aux_ce = F.cross_entropy(z.reshape(-1, 6), value_targets.reshape(-1))

    for beta, aux_lambda in [(0.0, 0.0), (0.05, 0.0), (0.1, 1.0)]:
        total, comps = H.halting_loss(z, haz, k_vals, traj, "ponder", beta=beta, aux_lambda=aux_lambda)
        expected = mix_ce + beta * exp_loops + aux_lambda * aux_ce
        assert total.item() == pytest.approx(expected.item(), abs=1e-5)
        assert comps["mixture_ce"] == pytest.approx(mix_ce.item(), abs=1e-5)
        assert comps["expected_loops"] == pytest.approx(exp_loops.item(), abs=1e-5)
        assert comps["loop_ce"] == pytest.approx(aux_ce.item(), abs=1e-5)
        assert comps["halt_bce"] is None
    total, _ = H.halting_loss(z, haz, k_vals, traj, "ponder", beta=0.1, aux_lambda=0.0)
    total.backward()
    assert torch.isfinite(z.grad).all() and torch.isfinite(haz.grad).all()
    assert z.grad.abs().sum() > 0 and haz.grad.abs().sum() > 0


def test_bce_loss_manual_and_gradients():
    torch.manual_seed(6)
    B, T_ = 2, 4
    z = torch.randn(B, T_, 6, requires_grad=True)
    haz = torch.randn(B, T_, requires_grad=True)
    k_vals = [2, 3]
    traj = [[1, 4], [2, 0, 5]]
    vt, ht = H.halting_targets(k_vals, traj, T_)
    loop_ce = F.cross_entropy(z.reshape(-1, 6), vt.reshape(-1))
    halt_bce = F.binary_cross_entropy_with_logits(haz, ht)
    final_ce = F.cross_entropy(z[:, -1, :], vt[:, -1])
    for lam_h, fcw in [(1.0, 0.0), (2.0, 0.0), (1.0, 1.0)]:
        total, comps = H.halting_loss(z, haz, k_vals, traj, "bce", lambda_h=lam_h, final_ce_weight=fcw)
        expected = loop_ce + lam_h * halt_bce + fcw * final_ce
        assert total.item() == pytest.approx(expected.item(), abs=1e-5)
        assert comps["loop_ce"] == pytest.approx(loop_ce.item(), abs=1e-5)
        assert comps["halt_bce"] == pytest.approx(halt_bce.item(), abs=1e-5)
        assert comps["final_ce"] == pytest.approx(final_ce.item(), abs=1e-5)
        assert comps["mixture_ce"] is None
        assert 1.0 <= comps["expected_loops"] <= T_
    total, _ = H.halting_loss(z, haz, k_vals, traj, "bce", lambda_h=2.0)
    total.backward()
    assert torch.isfinite(z.grad).all() and torch.isfinite(haz.grad).all()
    assert z.grad.abs().sum() > 0 and haz.grad.abs().sum() > 0
    # exact halt target alignment: BCE with logits equals manual only when target is 1[t=k]
    with pytest.raises(ValueError):
        H.halting_loss(z, haz, k_vals, traj, "unknown")


def test_halting_training_smoke_and_checkpoint_roundtrip(tmp_path: Path):
    exs = _ex(ks=(1, 2, 3, 4), seed=7) * 3
    sdata = build_direct_samples(exs)
    spec = _spec(n_layers=4, d_model=16)
    # deterministic init
    set_seed(42)
    m1 = H.build_halting_model(spec, halt_hidden=8)
    set_seed(42)
    m2 = H.build_halting_model(spec, halt_hidden=8)
    for k in m1.state_dict():
        assert torch.equal(m1.state_dict()[k], m2.state_dict()[k])

    for scheme, kwargs, expected_key in [
        ("ponder", {"beta": 0.05, "aux_lambda": 1.0}, "mean_mixture_ce"),
        ("bce", {"lambda_h": 2.0, "final_ce_weight": 1.0}, "mean_halt_bce"),
    ]:
        set_seed(43)
        model = H.build_halting_model(spec, halt_hidden=8)
        before = {k: v.detach().clone() for k, v in model.state_dict().items()}
        hist = H.train_halting_model(
            model, sdata["samples"], sdata["sample_k"], sdata["sample_traj"], scheme=scheme,
            epochs=2, batch_size=8, lr=0.002, device="cpu", seed=5, log_fn=None, **kwargs,
        )
        assert hist["scheme"] == scheme and hist["epochs"] == 2 and hist["n_samples"] == len(sdata["samples"])
        assert len(hist["loss_history"]) == 2
        for rec in hist["loss_history"]:
            assert np.isfinite(rec["mean_loss"]) and expected_key in rec
            assert np.isfinite(rec[expected_key])
        assert any(not torch.equal(before[k], v) for k, v in model.state_dict().items())
        assert all(torch.isfinite(p).all() for p in model.parameters())
        ckpt = tmp_path / f"halt_{scheme}.pt"
        extra = {"cond": {"id": f"halt_{scheme}", "scheme": scheme, "model_kind": "halting"}, "seed": 123}
        H.save_halting_checkpoint(ckpt, model, f"halt_{scheme}", extra=extra)
        loaded, payload = H.load_halting_checkpoint(ckpt, device="cpu")
        assert payload["model_kind"] == "halting" and payload["condition_id"] == f"halt_{scheme}"
        assert payload["extra"]["cond"]["scheme"] == scheme
        assert loaded.halt_hidden == 8 and loaded.spec == model.spec
        for k in model.state_dict():
            assert torch.equal(loaded.state_dict()[k], model.state_dict()[k])
        ids = torch.tensor([exs[0]["prompt"]], dtype=torch.long)
        model.eval()
        with torch.no_grad():
            o1 = model.forward_loops(ids)
            o2 = loaded.forward_loops(ids)
        assert torch.allclose(o1["answer_logits"], o2["answer_logits"], atol=1e-6)
        assert torch.allclose(o1["hazard_logits"], o2["hazard_logits"], atol=1e-6)


# ---------------------------------------------------------------------------
# Costs, generation and evaluation schema
# ---------------------------------------------------------------------------
def test_halting_costs_and_generation_metrics():
    assert H.halt_head_flops_per_loop(64, 32) == 4 * 64 * 32 + 2 * 32 == 8256
    spec = _spec(n_layers=6, d_model=16)
    c = H.halting_inference_costs(20, 3, spec, 8)
    base = direct_inference_costs(20, 3, spec)
    assert c["base_no_cache_flops"] == base["no_cache_flops"]
    assert c["base_kv_cache_flops"] == base["kv_cache_flops"]
    assert c["halt_head_flops"] == 3 * H.halt_head_flops_per_loop(16, 8)
    assert c["no_cache_flops"] == base["no_cache_flops"] + 3 * H.halt_head_flops_per_loop(16, 8)
    assert c["kv_cache_flops"] == base["kv_cache_flops"] + 3 * H.halt_head_flops_per_loop(16, 8)
    assert c["no_cache_flops"] >= c["kv_cache_flops"] > 0
    c16 = H.halting_inference_costs(20, 16, spec, 8)
    assert c16["no_cache_flops"] > c["no_cache_flops"]

    torch.manual_seed(11)
    model = H.build_halting_model(spec, halt_hidden=8).eval()
    exs = _ex(ks=(1, 2, 3, 4, 5, 6), seed=9)
    for scheme in ("ponder", "bce"):
        out = H.generate_halting(model, exs, scheme, threshold=0.5, batch_size=3, device="cpu")
        N = len(exs)
        T_ = 6
        assert out["t_max"] == T_ and out["scheme"] == scheme
        assert out["t_star"].shape == (N,) and ((out["t_star"] >= 1) & (out["t_star"] <= T_)).all()
        assert out["hard_pred"].shape == (N,) and ((out["hard_pred"] >= 0) & (out["hard_pred"] <= 5)).all()
        assert out["pmf"].shape == (N, T_)
        assert np.allclose(out["pmf"].sum(axis=1), 1.0, atol=1e-4)
        assert ((out["expected_loops"] >= 1.0) & (out["expected_loops"] <= T_)).all()
        assert (out["halt_entropy"] >= 0.0).all()
        assert out["loop_correct"].shape == (N, T_)
        if scheme == "ponder":
            assert (out["mixture_pred"] >= 0).all() and out["mixture_correct"] is not None
        else:
            assert (out["mixture_pred"] == -1).all() and out["mixture_correct"] is None
        for i, ex in enumerate(exs):
            ts = int(out["t_star"][i])
            exp = H.halting_inference_costs(len(ex["prompt"]), ts, spec, 8)
            assert out["no_cache_flops"][i] == exp["no_cache_flops"]
            assert out["kv_cache_flops"][i] == exp["kv_cache_flops"]
            assert out["no_cache_flops"][i] >= out["kv_cache_flops"][i] > 0
        res = H.evaluate_halting_outputs(exs, out)
        row = res["row"]
        ov = row["overall"]
        assert row["scheme"] == scheme and row["t_max"] == T_ and row["n"] == N
        for key in (
            "accuracy", "noncoincident_accuracy", "mixture_accuracy", "mean_t_star", "mean_k",
            "mean_abs_t_star_minus_k", "under_halt_rate", "exact_halt_rate", "over_halt_rate",
            "expected_loops", "halt_entropy_nats", "loops_saved_vs_tmax",
            "oracle_horizon_accuracy_tk", "final_answer_accuracy_t16", "mean_no_cache_flops", "mean_kv_cache_flops",
        ):
            assert key in ov
        assert 0.0 <= ov["accuracy"] <= 1.0
        assert ov["under_halt_rate"] + ov["exact_halt_rate"] + ov["over_halt_rate"] == pytest.approx(1.0)
        assert 1.0 <= ov["mean_t_star"] <= T_
        assert 0.0 <= ov["loops_saved_vs_tmax"] <= 1.0 - 1.0 / T_ + 1e-9
        assert 1.0 <= ov["expected_loops"] <= T_
        assert ov["halt_entropy_nats"] >= 0.0
        if scheme == "ponder":
            assert ov["mixture_accuracy"] is not None and 0.0 <= ov["mixture_accuracy"] <= 1.0
        else:
            assert ov["mixture_accuracy"] is None
        assert sum(v["n"] for v in row["by_k"].values()) == N
        assert set(int(k) for k in row["by_k"]) == {1, 2, 3, 4, 5, 6}
        assert len(row["loop_target_accuracy_by_t"]) == T_
        assert row["cost"]["mean_no_cache_flops"] == pytest.approx(float(out["no_cache_flops"].mean()))
        assert row["cost"]["mean_kv_cache_flops"] == pytest.approx(float(out["kv_cache_flops"].mean()))
        assert res["per_example"]["t_star"].shape == (N,)
        assert res["per_example"]["pmf"].shape == (N, T_)
        # weighted by-k accuracy equals overall
        w = sum(v["accuracy"] * v["n"] for v in row["by_k"].values()) / N
        assert w == pytest.approx(ov["accuracy"], abs=1e-9)
