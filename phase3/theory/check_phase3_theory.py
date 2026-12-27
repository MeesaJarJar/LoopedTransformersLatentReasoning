#!/usr/bin/env python3
"""Standalone finite verifier for phase3/theory (THEORY_PHASE3.md + proofs_phase3.json).

Run from any directory:
    python check_phase3_theory.py

Uses the Python standard library and, when available, numpy for the tiny cached-vs-full
Transformer check. It never writes repository files and exits nonzero on failure.
"""

from __future__ import annotations

import itertools
import json
import math
import re
import sys
import traceback
from fractions import Fraction
from pathlib import Path

sys.dont_write_bytecode = True  # read-only verifier: do not create __pycache__ in the repository

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for _p in (str(HERE), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import numpy as np
except Exception:  # pragma: no cover
    np = None


class Skip(Exception):
    pass


CHECKS = []


def check(cid, title):
    def deco(fn):
        CHECKS.append((cid, title, fn))
        return fn
    return deco


def orbit_seq(f, x):
    seen = {}
    seq = []
    cur = x
    while cur not in seen:
        seen[cur] = len(seq)
        seq.append(cur)
        cur = f[cur]
    mu = seen[cur]
    lam = len(seq) - mu
    return seq, mu, lam


def iter_power(f, x, k):
    for _ in range(k):
        x = f[x]
    return x


# ---------------------------------------------------------------------------
# D01: structural consistency
# ---------------------------------------------------------------------------
@check("D01", "proofs_phase3.json / THEORY_PHASE3.md consistency")
def d01():
    json_path = HERE / "proofs_phase3.json"
    md_path = HERE / "THEORY_PHASE3.md"
    assert json_path.exists(), "proofs_phase3.json missing"
    assert md_path.exists(), "THEORY_PHASE3.md missing"
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert isinstance(data, list) and len(data) == 7, len(data)
    required = [
        "id", "kind", "title", "statement_latex", "plain_summary",
        "assumptions", "proof_markdown", "verification", "widget_hint",
    ]
    allowed = {"theorem", "lemma", "proposition", "corollary"}
    ids = []
    for it in data:
        assert isinstance(it, dict)
        assert set(it.keys()) == set(required), (it.get("id"), sorted(it.keys()))
        assert it["kind"] in allowed, it["id"]
        ids.append(it["id"])
        for k in ("title", "statement_latex", "plain_summary", "proof_markdown", "verification", "widget_hint"):
            assert isinstance(it[k], str) and it[k].strip(), (it["id"], k)
        assert "$" in it["statement_latex"], it["id"]
        assert isinstance(it["assumptions"], list) and len(it["assumptions"]) >= 1, it["id"]
        assert all(isinstance(a, str) and a.strip() for a in it["assumptions"]), it["id"]
    assert len(set(ids)) == len(ids) == 7
    expected_ids = [
        "P3-HALT-DIST", "P3-HALT-THRESHOLD", "P3-HAZARD-THRESHOLD", "P3-TARGET-STOP",
        "P3-KV-EQUIV", "P3-PATCH", "P3-CLEAN-SPLIT",
    ]
    assert ids == expected_ids, ids

    theory = md_path.read_text(encoding="utf-8")

    def norm(s):
        return re.sub(r"\s+", " ", s).strip()

    hre = re.compile(r"^### ((?:THM|COR|PROP|LEM|P3)-[A-Z0-9-]+) · (Theorem|Lemma|Proposition|Corollary) — (.+)$", flags=re.M)
    matches = list(hre.finditer(theory))
    assert len(matches) == 7, len(matches)
    kmap = {"theorem": "Theorem", "lemma": "Lemma", "proposition": "Proposition", "corollary": "Corollary"}
    by_id = {it["id"]: it for it in data}
    assert [m.group(1) for m in matches] == ids, "heading order differs from JSON"
    fields = 0
    for idx, m in enumerate(matches):
        hid, hkind, htitle = m.group(1), m.group(2), m.group(3)
        it = by_id[hid]
        assert kmap[it["kind"]] == hkind, hid
        assert it["title"] == htitle, hid
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(theory)
        block = theory[start:end]
        cut = re.search(r"^#{2,3} ", block, flags=re.M)
        if cut:
            block = block[: cut.start()]
        nb = norm(block)
        for key in ("statement_latex", "plain_summary", "proof_markdown", "verification"):
            assert norm(it[key]) in nb, f"{key} full-text mismatch for {hid}"
            fields += 1
        for a in it["assumptions"]:
            assert norm(a) in nb, f"assumption mismatch for {hid}"
            fields += 1
        assert f"`{it['widget_hint']}`" in block, f"widget_hint mismatch for {hid}"
        fields += 1
    for sec in (
        "## 1. Halting and stopping", "## 2. KV caching", "## 3. Latent patching",
        "## 4. Clean table-disjoint evaluation", "## 5. Proved, checked and empirical",
    ):
        assert sec in theory, sec
    # basic delimiter check: count $$ outside inline code spans (not a LaTeX parser)
    theory_no_code = re.sub(r"`[^`]*`", "", theory)
    n_delim = theory_no_code.count("$$")
    assert n_delim % 2 == 0 and n_delim >= 6, n_delim
    wc = len(theory.split())
    # 4500 whitespace tokens (including LaTeX) accommodates the audit-required seventh item and scope fixes.
    assert 2000 <= wc <= 4500, f"whitespace word count {wc} outside 2000..4500"
    return (
        f"7 items; ids/kinds/titles/order match; all {fields} full normalized field texts match THEORY_PHASE3.md; "
        f"whitespace tokens={wc} (<=4500 incl. math; audit-expanded); {n_delim} '$$' markers (even count; basic delimiter check only)"
    )


# ---------------------------------------------------------------------------
# D02: halting identities and hazard parametrization
# ---------------------------------------------------------------------------
@check("D02", "rational halting identities and hazard<->pmf bijection")
def d02():
    grid = [Fraction(1, 4), Fraction(1, 2), Fraction(3, 4)]
    n_seq = 0
    n_mix = 0
    differ = 0
    for T in range(1, 5):
        for pre in itertools.product(grid, repeat=T - 1):
            lam = [None] + list(pre) + [Fraction(1)]  # 1-indexed, length T+1
            assert len(lam) == T + 1
            S = [Fraction(0)] * (T + 2)
            S[1] = Fraction(1)
            p = [Fraction(0)] * (T + 1)
            for t in range(1, T + 1):
                p[t] = lam[t] * S[t]
                S[t + 1] = S[t] * (1 - lam[t])
                assert p[t] == S[t] - S[t + 1]
                assert p[t] > 0
            assert S[T + 1] == 0
            assert sum(p[1:], Fraction(0)) == 1
            for t in range(1, T + 1):
                assert sum(p[t:], Fraction(0)) == S[t]
            E = sum((t * p[t] for t in range(1, T + 1)), Fraction(0))
            assert E == sum(S[1:T + 1], Fraction(0))
            assert 1 <= E <= T
            # general nonnegative loop costs c_t = (t^2+1)/3
            c = [None] + [Fraction(t * t + 1, 3) for t in range(1, T + 1)]
            lhs = sum((p[t] * sum(c[1:t + 1], Fraction(0)) for t in range(1, T + 1)), Fraction(0))
            rhs = sum((S[t] * c[t] for t in range(1, T + 1)), Fraction(0))
            assert lhs == rhs
            # inverse from p
            S_inv = [Fraction(0)] * (T + 2)
            for t in range(1, T + 1):
                S_inv[t] = sum(p[t:], Fraction(0))
            lam_inv = [None] + [p[t] / S_inv[t] for t in range(1, T)] + [Fraction(1)]
            assert S_inv[1:T + 1] == S[1:T + 1]
            assert lam_inv[1:] == lam[1:]
            for t in range(1, T):
                assert 0 < lam_inv[t] < 1
            # mixture likelihood with rational binary laws q_t
            if T <= 3:
                qs = []
                for t in range(1, T + 1):
                    q0 = Fraction(t, T + 1)
                    qs.append((q0, 1 - q0))
                # single-observation marginal (law of total probability)
                mix0 = sum((p[t] * qs[t - 1][0] for t in range(1, T + 1)), Fraction(0))
                mix1 = sum((p[t] * qs[t - 1][1] for t in range(1, T + 1)), Fraction(0))
                assert mix0 + mix1 == 1 and mix0 > 0 and mix1 > 0
                # two observations: shared tau (mixture of products) vs independent tau_i (product of marginals)
                mix = (mix0, mix1)
                for a in (0, 1):
                    for b in (0, 1):
                        shared = sum((p[t] * qs[t - 1][a] * qs[t - 1][b] for t in range(1, T + 1)), Fraction(0))
                        indep = mix[a] * mix[b]
                        assert 0 <= shared <= 1
                        if shared != indep:
                            differ += 1
                n_mix += 1
            n_seq += 1
    assert n_seq == 1 + 3 + 9 + 27 == 40
    assert differ > 0
    return (
        f"{n_seq} rational hazard sequences (T=1..4): pmf=1, p>0, survival/tail-sum, 1<=E[tau]<=T, cost identity, "
        f"inverse bijection, {n_mix} sequences x 4 joint coordinates (single marginal; shared-tau joint vs independent "
        f"product; shared != product in {differ} of {n_mix * 4} coordinates)"
    )


# ---------------------------------------------------------------------------
# D03: thresholded halting, examples, linear-penalty monotonicity
# ---------------------------------------------------------------------------
@check("D03", "threshold identities, examples, linear-penalty monotonicity/concavity")
def d03():
    # threshold identities on positive rational pmfs with denominator 8
    pmfs = 0
    for T in range(2, 6):
        # positive integer compositions of 8 into T parts
        def comps(total, parts):
            if parts == 1:
                yield (total,)
                return
            for first in range(1, total - parts + 2):
                for rest in comps(total - first, parts - 1):
                    yield (first,) + rest
        for ks in comps(8, T):
            p = [None] + [Fraction(k, 8) for k in ks]
            F = [Fraction(0)] * (T + 1)
            for t in range(1, T + 1):
                F[t] = F[t - 1] + p[t]
            assert F[T] == 1
            thetas = sorted(set([Fraction(1, 8), Fraction(1, 4), Fraction(1, 3), Fraction(1, 2), Fraction(2, 3), Fraction(3, 4), Fraction(7, 8), Fraction(1)]))
            prev_tau = 0
            for th in thetas:
                tau = next(t for t in range(1, T + 1) if F[t] >= th)
                for t in range(1, T + 1):
                    assert (tau >= t) == (F[t - 1] < th)
                assert tau == sum(1 for t in range(1, T + 1) if F[t - 1] < th)
                assert 1 <= tau <= T and 0 <= T - tau < T
                assert tau >= prev_tau
                prev_tau = tau
            pmfs += 1

    # exact examples
    pA = (Fraction(49, 100), Fraction(51, 100))
    tA = 2 if Fraction(49, 100) < Fraction(1, 2) else 1
    assert tA == 2 and Fraction(49, 100) + 2 * Fraction(51, 100) == Fraction(151, 100) and 2 > Fraction(151, 100)
    pB = (Fraction(51, 100), Fraction(49, 100))
    tB = 2 if Fraction(51, 100) < Fraction(1, 2) else 1
    assert tB == 1 and Fraction(51, 100) + 2 * Fraction(49, 100) == Fraction(149, 100) and 1 < Fraction(149, 100)

    # binary example (a): mixture correct, thresholded step 1 wrong
    p = (Fraction(3, 5), Fraction(2, 5))
    q1 = (Fraction(9, 20), Fraction(11, 20))
    q2 = (Fraction(7, 10), Fraction(3, 10))
    tau = 1 if p[0] >= Fraction(1, 2) else 2
    assert tau == 1 and q1[1] > q1[0]
    mix = tuple(p[0] * q1[i] + p[1] * q2[i] for i in range(2))
    assert mix == (Fraction(11, 20), Fraction(9, 20)) and mix[0] > mix[1]
    # binary example (b): thresholded step 1 correct, mixture wrong
    p = (Fraction(7, 20), Fraction(13, 20))
    q1 = (Fraction(9, 10), Fraction(1, 10))
    q2 = (Fraction(0), Fraction(1))
    tau = 1 if p[0] >= Fraction(3, 10) else 2
    assert tau == 1 and q1[0] > q1[1]
    mix = tuple(p[0] * q1[i] + p[1] * q2[i] for i in range(2))
    assert mix == (Fraction(63, 200), Fraction(137, 200)) and mix[1] > mix[0]

    # linear-penalty monotonicity and concavity: exact LP over vertices of the simplex
    betas = [Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(1), Fraction(2), Fraction(4)]
    lp_checks = 0
    concavity_checks = 0
    for T in (2, 3, 4, 5):
        for losses in itertools.product((-1, 0, 1, 2), repeat=T):
            values = []
            opt_loops = []
            for beta in betas:
                costs = [losses[t - 1] + beta * t for t in range(1, T + 1)]
                best = min(costs)
                # choose smallest-index minimizer (any selection must satisfy the theorem)
                tstar = next(t for t in range(1, T + 1) if costs[t - 1] == best)
                values.append(best)
                opt_loops.append(tstar)
            for i in range(len(betas)):
                for j in range(i + 1, len(betas)):
                    assert opt_loops[j] <= opt_loops[i], (T, losses, betas[i], betas[j], opt_loops)
                    # midpoint concavity (exact rational)
                    mid = (betas[i] + betas[j]) / 2
                    costs_mid = [losses[t - 1] + mid * t for t in range(1, T + 1)]
                    vmid = min(costs_mid)
                    assert vmid >= (values[i] + values[j]) / 2, (T, losses, betas[i], betas[j])
                    concavity_checks += 1
            lp_checks += 1
    return (
        f"{pmfs} rational pmfs x 8 thresholds (cumulative-pmf rule): threshold identities/monotonicity/saved loops; "
        f"2 threshold-vs-mean + 2 binary hard-vs-mixture exact examples (mixture marginals in those 2 only; broad mixture checks in D02); "
        f"{lp_checks} loss vectors x 6 betas: expected loops nonincreasing, {concavity_checks} midpoint concavity checks"
    )


# ---------------------------------------------------------------------------
# D04: tiny generic cached vs full causal Transformer
# ---------------------------------------------------------------------------
def _ln(x, g, b):
    mu = x.mean(axis=-1, keepdims=True)
    var = ((x - mu) ** 2).mean(axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + 1e-5) * g + b


def _gelu(x):
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


def _softmax(a):
    a = a - np.max(a, axis=-1, keepdims=True)
    e = np.exp(a)
    return e / e.sum(axis=-1, keepdims=True)


def _make_tiny_transformer(rng, L=3, d=8, heads=2, ff=12, vocab=11, maxlen=24):
    hd = d // heads
    pe = np.zeros((maxlen, d), dtype=np.float64)
    for pos in range(maxlen):
        for k in range(d // 2):
            ang = pos / (10000.0 ** (2.0 * k / d))
            pe[pos, 2 * k] = math.sin(ang)
            pe[pos, 2 * k + 1] = math.cos(ang)

    def w(shape, scale=0.25):
        return rng.normal(0.0, scale, size=shape).astype(np.float64)

    layers = []
    for _ in range(L):
        layer = {
            "Wq": w((d, d)), "Wk": w((d, d)), "Wv": w((d, d)), "Wo": w((d, d)),
            "g1": np.ones(d), "b1": np.zeros(d), "g2": np.ones(d), "b2": np.zeros(d),
            "W1": w((d, ff)), "b1f": np.zeros(ff), "W2": w((ff, d)), "b2f": np.zeros(d),
        }
        layers.append(layer)
    return {
        "L": L, "d": d, "heads": heads, "hd": hd, "ff": ff, "vocab": vocab, "maxlen": maxlen,
        "emb": w((vocab, d), 0.3), "pe": pe, "Whead": w((d, vocab), 0.3), "layers": layers,
    }


def _attn_full(xn, layer, heads, hd, S):
    q = (xn @ layer["Wq"]).reshape(S, heads, hd).transpose(1, 0, 2)
    k = (xn @ layer["Wk"]).reshape(S, heads, hd).transpose(1, 0, 2)
    v = (xn @ layer["Wv"]).reshape(S, heads, hd).transpose(1, 0, 2)
    scores = np.einsum("hid,hjd->hij", q, k) / math.sqrt(hd)
    i_idx = np.arange(S)[:, None]
    j_idx = np.arange(S)[None, :]
    scores = np.where(j_idx <= i_idx, scores, -1e30)
    probs = _softmax(scores)
    ctx = np.einsum("hij,hjd->hid", probs, v).transpose(1, 0, 2).reshape(S, heads * hd)
    return ctx @ layer["Wo"]


def _full_forward(model, tokens):
    tokens = list(tokens)
    S = len(tokens)
    assert S <= model["maxlen"]
    x = model["emb"][tokens] + model["pe"][:S]
    caches = []
    for layer in model["layers"]:
        xn = _ln(x, layer["g1"], layer["b1"])
        k_raw = xn @ layer["Wk"]
        v_raw = xn @ layer["Wv"]
        ctx = _attn_full(xn, layer, model["heads"], model["hd"], S)
        x = x + ctx
        xn2 = _ln(x, layer["g2"], layer["b2"])
        x = x + _gelu(xn2 @ layer["W1"] + layer["b1f"]) @ layer["W2"] + layer["b2f"]
        caches.append((k_raw, v_raw))
    return x @ model["Whead"], caches


def _cached_forward(model, tokens, P):
    tokens = list(tokens)
    N = len(tokens)
    heads, hd = model["heads"], model["hd"]
    prefill_logits, caches = _full_forward(model, tokens[:P])
    kcache = [k.copy() for k, _ in caches]
    vcache = [v.copy() for _, v in caches]
    out = np.zeros((N, model["vocab"]), dtype=np.float64)
    out[:P] = prefill_logits
    for idx in range(P, N):
        pos = idx  # absolute position, 0-based
        x = model["emb"][tokens[idx]] + model["pe"][pos]  # (d,)
        for ell, layer in enumerate(model["layers"]):
            xn = _ln(x, layer["g1"], layer["b1"])
            q = xn @ layer["Wq"]
            k_new = xn @ layer["Wk"]
            v_new = xn @ layer["Wv"]
            kcache[ell] = np.vstack([kcache[ell], k_new[None, :]])
            vcache[ell] = np.vstack([vcache[ell], v_new[None, :]])
            qh = q.reshape(heads, hd)
            kh = kcache[ell].reshape(-1, heads, hd).transpose(1, 0, 2)  # (H, n, hd)
            vh = vcache[ell].reshape(-1, heads, hd).transpose(1, 0, 2)
            scores = np.einsum("hd,hnd->hn", qh, kh) / math.sqrt(hd)
            probs = _softmax(scores)
            ctx = np.einsum("hn,hnd->hd", probs, vh).reshape(heads * hd)
            x = x + ctx @ layer["Wo"]
            xn2 = _ln(x, layer["g2"], layer["b2"])
            x = x + _gelu(xn2 @ layer["W1"] + layer["b1f"]) @ layer["W2"] + layer["b2f"]
        out[idx] = x @ model["Whead"]
    return out


@check("D04", "cached vs full logits in a tiny generic causal Transformer")
def d04():
    if np is None:
        raise Skip("numpy unavailable")
    rng = np.random.default_rng(20261226)
    cases = 0
    max_diff = 0.0
    for seed in range(5):
        model = _make_tiny_transformer(rng)
        for N in (5, 8, 12):
            tokens = rng.integers(0, model["vocab"], size=N)
            full_logits, _ = _full_forward(model, tokens)
            for P in (1, N // 2, N - 1):
                cached_logits = _cached_forward(model, tokens, P)
                assert cached_logits.shape == full_logits.shape
                diff = float(np.max(np.abs(cached_logits - full_logits)))
                assert diff < 1e-10, (seed, N, P, diff)
                max_diff = max(max_diff, diff)
                cases += 1
    return (
        f"{cases} (seed,N,P) cases, custom tiny untied NumPy Transformer (float64, L=3,d=8,2 heads,d_ff=12, "
        f"sinusoidal absolute positions, no biases/dropout, logits only, unbatched; not repo PyTorch): "
        f"prefill+cached logits match full forward (max|diff|={max_diff:.2e}, tolerance 1e-10)"
    )


# ---------------------------------------------------------------------------
# D05: idealised latent patch induction + extra-memory counterexample
# ---------------------------------------------------------------------------
@check("D05", "idealised latent-patch induction on finite maps")
def d05():
    checks = 0
    for f in itertools.product(range(3), repeat=3):
        for T in range(1, 6):
            for t in range(0, T + 1):
                for xD in range(3):
                    # patched run starts at donor carry xD at loop t and applies f for T-t loops
                    state = xD
                    for r in range(0, T - t + 1):
                        assert state == iter_power(f, xD, r)
                        if r < T - t:
                            state = f[state]
                    checks += 1
    # extra hidden memory outside the patched carry: state (x, h), x' = x XOR h, h' = h
    # donor full state (x=1, h=1) -> x=1 XOR 1=0 after one loop.
    # patched recipient keeps h=0 and receives carry x=1 -> x stays 1 after one loop.
    donor_full_next = 1 ^ 1
    patched_next = 1 ^ 0
    assert donor_full_next == 0 and patched_next == 1 and donor_full_next != patched_next
    return (
        f"{checks} abstract iteration checks (all f_B on m=3, all donor states, 0<=t<=T<=5): f^r(x_D) = f_B^r(x_t^D); "
        f"not hidden-state patch induction; XOR extra-memory counterexample: donor next=0 vs patched next=1"
    )


# ---------------------------------------------------------------------------
# D06: clean table-disjoint counting and marginals
# ---------------------------------------------------------------------------
@check("D06", "clean table-disjoint counts and k=1,2 marginals")
def d06():
    m = 6
    N = m ** m
    assert N == 46656 and m ** 7 == 279936
    for K in range(1, 11):
        assert N * m * K == 279936 * K
    pool_checks = 0
    for n_tr, n_ev, K in ((1000, 500, 1), (1000, 500, 6), (2000, 200, 3), (5000, 1000, 4), (0, 100, 2), (N - 10, 10, 1)):
        assert 0 <= n_tr and 0 <= n_ev and n_tr + n_ev <= N
        n_rest = N - n_tr - n_ev
        pairs = math.comb(N, n_tr) * math.comb(N - n_tr, n_ev)
        tri = math.factorial(N) // (math.factorial(n_tr) * math.factorial(n_ev) * math.factorial(n_rest))
        assert pairs == tri
        train_prompts = m * K * n_tr
        eval_prompts = m * K * n_ev
        assert train_prompts + eval_prompts == m * K * (n_tr + n_ev) <= m * K * N
        pool_checks += 1

    # k=1 marginal: |{f : f(s)=y}| = 6^5 for each pair (s,y)
    assert m * (m ** (m - 1)) == N
    assert Fraction(m ** (m - 1), N) == Fraction(1, m)
    # k=2 counts for m=6
    n_self = (2 * m - 1) * (m ** (m - 2))
    n_other = (m - 1) * (m ** (m - 2))
    assert (n_self, n_other) == (11 * 6 ** 4, 5 * 6 ** 4) == (14256, 6480)
    assert n_self + (m - 1) * n_other == N
    assert Fraction(n_self, N) == Fraction(11, 36) and Fraction(n_other, N) == Fraction(5, 36)
    # brute force general-m k=2 formula for m=2,3 over ALL (s,y) (not m=6)
    brute_pairs = 0
    for mm in (2, 3):
        NN = mm ** mm
        for s in range(mm):
            for y in range(mm):
                cnt = 0
                for f in itertools.product(range(mm), repeat=mm):
                    if f[f[s]] == y:
                        cnt += 1
                expected = ((2 * mm - 1) if y == s else (mm - 1)) * (mm ** (mm - 2))
                assert cnt == expected, (mm, s, y, cnt, expected)
                brute_pairs += 1
    return (
        f"N=6^6=46,656; 6K query types; 6^7K=279,936K pairs; {pool_checks} toy splits: binomial==trinomial formula identities only (not subset enumeration); "
        f"k=1 marginal 6^5/6^6=1/6; k=2 counts 14,256 (11/36), 6,480 (5/36), sum 46,656; brute-force k=2 for m=2,3 over all {brute_pairs} (s,y) pairs (not m=6)"
    )


# ---------------------------------------------------------------------------
# D07: first hitting time / target-stop
# ---------------------------------------------------------------------------
@check("D07", "first hitting time, target-stop properties and K=0/K=1 boundaries")
def d07():
    visits = 0
    orbits = 0
    k0 = k1 = kgt1 = 0
    for m in (3, 4):
        for f in itertools.product(range(m), repeat=m):
            for s in range(m):
                seq, mu, lam = orbit_seq(f, s)
                orbits += 1
                assert mu + lam <= m and len(set(seq)) == mu + lam
                for y in range(m):
                    if y in seq:
                        K = seq.index(y)
                        assert K <= mu + lam - 1 <= m - 1
                        assert iter_power(f, s, K) == y
                        assert all(iter_power(f, s, t) != y for t in range(K))
                        for t in range(0, K + 2 * m + 2):
                            if iter_power(f, s, t) == y:
                                assert t >= K
                        firsts = [t for t in range(m) if iter_power(f, s, t) == y]
                        assert firsts and firsts[0] == K
                        # boundary convention checks
                        if K == 0:
                            assert s == y
                            # zero-loop termination: outside any positive-horizon law on {1,...,T}, T>=1
                            assert K == 0 and min(range(1, 2)) >= 1
                            k0 += 1
                        elif K == 1:
                            # T=1, lambda_1=1 is allowed by P3-HALT-DIST and gives p_1=1, E[tau]=1
                            lam1 = [None, Fraction(1)]
                            S1 = Fraction(1)
                            p1 = lam1[1] * S1
                            assert p1 == 1 and p1 == S1 and sum([S1]) == 1
                            k1 += 1
                        else:
                            # K>1: boundary hazards 0 before K, 1 at K include zero hazard entries outside strict positivity
                            hz = [Fraction(0)] * (K - 1) + [Fraction(1)]
                            assert any(h == 0 for h in hz[:K - 1])
                            kgt1 += 1
                        visits += 1
                    else:
                        for t in range(0, 2 * m + 2):
                            assert iter_power(f, s, t) != y
    assert k0 == 27 * 3 + 256 * 4 == 1105 and k1 > 0 and kgt1 > 0
    return (
        f"{orbits} orbits (all 27 functions m=3, 256 m=4), {visits} visited (s,y) pairs: K<=mu+lambda-1<=m-1, x_K=y, "
        f"no earlier hit, later hits>=K, unique first visit; K=0 zero-loop convention x{k0}; K=1 allowed (T=1,lambda_1=1) x{k1}; "
        f"K>1 zero-hazard boundary x{kgt1} outside strict positivity"
    )


# ---------------------------------------------------------------------------
# D08: per-step hazard threshold rule (BCE-style)
# ---------------------------------------------------------------------------
@check("D08", "per-step hazard threshold rule: identity, monotonicity, non-equivalence")
def d08():
    vals = [Fraction(1, 10), Fraction(3, 10), Fraction(1, 2), Fraction(7, 10), Fraction(9, 10)]
    thresholds = [Fraction(1, 10), Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(9, 10), Fraction(1)]
    vecs = 0
    for T in range(1, 5):
        for q in itertools.product(vals, repeat=T):
            assert all(0 <= x <= 1 for x in q)
            prev = 0
            for th in thresholds:
                # first exceedance, else fallback T
                hit = next((t for t in range(1, T + 1) if q[t - 1] >= th), T)
                assert hit == T if all(x < th for x in q) else hit == next(t for t in range(1, T + 1) if q[t - 1] >= th)
                identity = 1 + sum(1 for t in range(1, T) if all(q[s] < th for s in range(t)))
                assert hit == identity
                assert hit >= prev  # nondecreasing in theta
                assert 0 <= T - hit < T
                prev = hit
            vecs += 1
    assert vecs == 5 + 25 + 125 + 625 == 780
    # non-equivalence example from the audit
    q = (Fraction(3, 10), Fraction(3, 10), Fraction(3, 10))
    th = Fraction(1, 2)
    tau_haz = next((t for t in range(1, 4) if q[t - 1] >= th), 3)
    assert tau_haz == 3
    # implied P3-HALT-DIST pmf with forced final halt lambda_3=1
    p = [q[0], (1 - q[0]) * q[1], (1 - q[0]) * (1 - q[1])]
    assert p == [Fraction(3, 10), Fraction(21, 100), Fraction(49, 100)] and sum(p) == 1
    F = [sum(p[:t]) for t in range(1, 4)]
    tau_cum = next(t for t in range(1, 4) if F[t - 1] >= th)
    assert tau_cum == 2 and tau_haz != tau_cum
    return (
        f"{vecs} raw-hazard vectors (T=1..4, entries in {{1/10,3/10,1/2,7/10,9/10}}) x 6 thresholds: "
        f"loop identity with fallback T, theta-monotonicity, saved loops; non-equivalence: q=(0.3,0.3,0.3), theta=0.5 -> "
        f"hazard fallback 3 vs implied-pmf cumulative 2"
    )


def main():
    print(f"Phase 3 theory checker | {len(CHECKS)} checks | root={REPO_ROOT}")
    passed = failed = skipped = 0
    for cid, title, fn in CHECKS:
        try:
            detail = fn()
            passed += 1
            print(f"[PASS] {cid} | {title} | {detail}", flush=True)
        except Skip as e:
            skipped += 1
            print(f"[SKIP] {cid} | {title} | {e}", flush=True)
        except Exception as e:
            failed += 1
            print(f"[FAIL] {cid} | {title} | {type(e).__name__}: {e}", flush=True)
            tb = traceback.format_exc().strip().splitlines()
            for line in tb[-4:]:
                print("       " + line, flush=True)
    print(f"\nSummary: {passed} passed, {failed} failed, {skipped} skipped (of {len(CHECKS)} checks)")
    return 1 if failed or passed == 0 else 0


if __name__ == "__main__":
    sys.exit(main())
