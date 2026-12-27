#!/usr/bin/env python3
"""Standalone finite verifier for phase2/theory (THEORY.md + proofs.json).

Run from any directory:
    python check_theory.py

The script uses the Python standard library and, when available, numpy, torch
and the repository's read-only src modules (src.models, src.flops,
src.tasks_geometry). It never writes repository files and never installs
packages. It prints a concise pass/fail report and exits nonzero on failure.
"""

from __future__ import annotations

import copy
import itertools
import json
import math
import random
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

try:
    import torch
except Exception:  # pragma: no cover
    torch = None


class Skip(Exception):
    pass


CHECKS = []


def check(cid, title):
    def deco(fn):
        CHECKS.append((cid, title, fn))
        return fn
    return deco


# ---------------------------------------------------------------------------
# Small pure-Python helpers
# ---------------------------------------------------------------------------
def lcm(a, b):
    return a * b // math.gcd(a, b)


def lcm_list(xs):
    out = 1
    for x in xs:
        out = lcm(out, x)
    return out


def orbit_seq(f, x):
    """Return (seq, mu, lambda) for the orbit of x under f."""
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


def in_grid(cell):
    return 0 <= cell[0] < 5 and 0 <= cell[1] < 5


# 2x2 integer matrices
I2 = ((1, 0), (0, 1))
R2 = ((0, -1), (1, 0))
F2 = ((1, 0), (0, -1))


def mm(A, B):
    return (
        (A[0][0] * B[0][0] + A[0][1] * B[1][0], A[0][0] * B[0][1] + A[0][1] * B[1][1]),
        (A[1][0] * B[0][0] + A[1][1] * B[1][0], A[1][0] * B[0][1] + A[1][1] * B[1][1]),
    )


def mpow(A, k):
    out = I2
    for _ in range(k):
        out = mm(out, A)
    return out


def RkFf(k, f):
    return mm(mpow(R2, k % 4), F2 if f else I2)


def apply_centered(M, dr, dc, cell):
    r, c = cell
    x, y = r - 2, c - 2
    x2 = M[0][0] * x + M[0][1] * y
    y2 = M[1][0] * x + M[1][1] * y
    return (x2 + 2 + dr, y2 + 2 + dc)


def noncollinear(p, q, r):
    return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]) != 0


# ---------------------------------------------------------------------------
# C01: structural consistency
# ---------------------------------------------------------------------------
@check("C01", "proofs.json / THEORY.md structural consistency")
def c01():
    proofs_path = HERE / "proofs.json"
    theory_path = HERE / "THEORY.md"
    assert proofs_path.exists(), "proofs.json missing"
    assert theory_path.exists(), "THEORY.md missing"
    data = json.loads(proofs_path.read_text(encoding="utf-8"))
    assert isinstance(data, list) and len(data) == 19, len(data)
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
        assert isinstance(it["id"], str) and it["id"].strip()
        ids.append(it["id"])
        for k in ("title", "statement_latex", "plain_summary", "proof_markdown", "verification", "widget_hint"):
            assert isinstance(it[k], str) and it[k].strip(), (it["id"], k)
        assert "$" in it["statement_latex"], it["id"]
        assert isinstance(it["assumptions"], list) and len(it["assumptions"]) >= 1, it["id"]
        assert all(isinstance(a, str) and a.strip() for a in it["assumptions"]), it["id"]
    assert len(set(ids)) == len(ids) == 19

    theory = theory_path.read_text(encoding="utf-8")

    def norm_ws(s):
        return re.sub(r"\s+", " ", s).strip()

    heading_re = re.compile(
        r"^### ((?:THM|COR|PROP|LEM)-[A-Z0-9-]+) · (Theorem|Lemma|Proposition|Corollary) — (.+)$",
        flags=re.M,
    )
    head_matches = list(heading_re.finditer(theory))
    assert len(head_matches) == 19, len(head_matches)
    kmap = {"theorem": "Theorem", "lemma": "Lemma", "proposition": "Proposition", "corollary": "Corollary"}
    by_id = {it["id"]: it for it in data}
    found_ids = [m.group(1) for m in head_matches]
    assert found_ids == ids, "heading order differs from proofs.json"
    fields_checked = 0
    for idx, m in enumerate(head_matches):
        hid, hkind, htitle = m.group(1), m.group(2), m.group(3)
        it = by_id[hid]
        assert kmap[it["kind"]] == hkind, hid
        assert it["title"] == htitle, hid
        start = m.end()
        end = head_matches[idx + 1].start() if idx + 1 < len(head_matches) else len(theory)
        block = theory[start:end]
        # stop at the next section heading or section-level outro heading if it comes before another item
        cut = re.search(r"^#{2,3} ", block, flags=re.M)
        if cut:
            block = block[: cut.start()]
        nb = norm_ws(block)
        # full normalized text of every JSON field must occur in this item's THEORY.md block
        for key in ("statement_latex", "plain_summary", "proof_markdown", "verification"):
            assert norm_ws(it[key]) in nb, f"{key} full-text mismatch for {hid}"
            fields_checked += 1
        for a in it["assumptions"]:
            assert norm_ws(a) in nb, f"assumption mismatch for {hid}"
            fields_checked += 1
        assert f"`{it['widget_hint']}`" in block, f"widget_hint mismatch for {hid}"
        fields_checked += 1
    for sec in (
        "## 1. Exact unrolling equivalence",
        "## 2. Finite dynamical systems",
        "## 3. Pointer chasing and lookup simulation",
        "## 4. Contraction and fixed points",
        "## 5. Cost accounting",
        "## 6. Diversity and entropy",
        "## 7. Geometry and the D4 group",
        "## 8. Proved, checked, assumed and empirical",
    ):
        assert sec in theory, sec
    n_delim = theory.count("$$")
    assert n_delim % 2 == 0 and n_delim >= 60, n_delim
    return (
        f"19 items; ids/kinds/titles/order match; all {fields_checked} full normalized field texts "
        f"(statement, plain_summary, assumptions, proof, verification, widget_hint) match THEORY.md; "
        f"{n_delim} '$$' markers (even count; basic delimiter check only, not a LaTeX parser)"
    )


# ---------------------------------------------------------------------------
# C02: exact unrolling equivalence with repository model (torch)
# ---------------------------------------------------------------------------
@check("C02", "exact unrolling equivalence (torch, bitwise)")
def c02():
    if torch is None:
        raise Skip("torch unavailable")
    from src.models import LoopedTransformer, ModelSpec, _causal_mask

    torch.manual_seed(7)
    configs = 0
    max_diff = 0.0
    for R in (1, 2, 3, 5):
        for randomize_loop in (False, True):
            spec = ModelSpec(
                task="unroll", variant="looped", vocab_size=23, max_seq_len=12,
                d_model=16, n_heads=4, d_ff=32, n_layers=R, dropout=0.0,
            )
            model = LoopedTransformer(spec).eval()
            if randomize_loop:
                with torch.no_grad():
                    model.loop_emb.weight.normal_()
            X = torch.randint(0, 23, (2, 7), generator=torch.Generator().manual_seed(100 + R))
            mask = _causal_mask(None, 7, X.device)
            with torch.no_grad():
                loop_logits = model(X)
                # Manually tied loop
                x = model._embed(X)
                for t in range(R):
                    x = model.block(x + model.loop_emb.weight[t], mask)
                tied_logits = model._head(x, False)
                # Truly untied copies of the block, sharing the same weights and shifts
                blocks = [copy.deepcopy(model.block) for _ in range(R)]
                loop_w = model.loop_emb.weight.detach().clone()
                y = model._embed(X)
                for t in range(R):
                    y = blocks[t](y + loop_w[t], mask)
                untied_logits = model._head(y, False)
            assert torch.equal(loop_logits, tied_logits), (R, randomize_loop, "tied")
            assert torch.equal(loop_logits, untied_logits), (R, randomize_loop, "untied")
            d = float((loop_logits - untied_logits).abs().max().item())
            max_diff = max(max_diff, d)
            assert d == 0.0
            configs += 1
    return f"{configs} configs (R=1,2,3,5 x zero/random loop emb), 2 sequences each; torch.equal bitwise, max|diff|={max_diff}"


# ---------------------------------------------------------------------------
# C03: parameter counts and finite-precision counting
# ---------------------------------------------------------------------------
def p_blk(d, h):
    return 4 * d * d + 2 * d * h + 9 * d + h


def p_base(V, Smax, d):
    return 2 * V * d + Smax * d + 2 * d


@check("C03", "parameter counts and finite-precision counting")
def c03():
    geom, col = (131, 24), (29, 96)
    expected_std = {
        ("geometry", 1): 51904, ("geometry", 2): 85376, ("geometry", 4): 152320, ("geometry", 8): 286208,
        ("coloring", 1): 43456, ("coloring", 2): 76928, ("coloring", 4): 143872, ("coloring", 8): 277760,
    }
    expected_loop = {
        ("geometry", 1): 51968, ("geometry", 2): 52032, ("geometry", 4): 52160, ("geometry", 8): 52416,
        ("coloring", 1): 43520, ("coloring", 2): 43584, ("coloring", 4): 43712, ("coloring", 8): 43968,
    }
    n_formula = 0
    for name, (V, Smax) in (("geometry", geom), ("coloring", col)):
        d, h = 64, 128
        for R in (1, 2, 4, 8):
            pl = p_base(V, Smax, d) + p_blk(d, h) + R * d
            ps = p_base(V, Smax, d) + R * p_blk(d, h)
            pu = p_base(V, Smax, d) + R * p_blk(d, h) + R * d
            assert pl == expected_loop[(name, R)], (name, R, pl)
            assert ps == expected_std[(name, R)], (name, R, ps)
            assert pu - pl == (R - 1) * p_blk(d, h)
            assert ps - pl == (R - 1) * p_blk(d, h) - R * d
            assert pl == ps + R * d - (R - 1) * p_blk(d, h)  # identity rearrangement
            n_formula += 3
        # std_p width from README (geometry: d=56,h=208; colouring: d=72,h=80)
        d_sp, h_sp, exp = {"geometry": (56, 208, 52680), "coloring": (72, 80, 44216)}[name]
        assert p_base(V, Smax, d_sp) + p_blk(d_sp, h_sp) == exp, (name, d_sp, h_sp)
        n_formula += 1

    torch_checked = 0
    if torch is not None:
        from src.models import ModelSpec, build_model, count_parameters
        for name, (V, Smax) in (("geometry", geom), ("coloring", col)):
            for R in (1, 2, 4, 8):
                for variant, exp_map in (("looped", expected_loop), ("standard", expected_std)):
                    spec = ModelSpec(name, variant, V, Smax, 64, 4, 128, R)
                    actual = count_parameters(build_model(spec))
                    assert actual == exp_map[(name, R)], (name, variant, R, actual)
                    expect_formula = (
                        p_base(V, Smax, 64)
                        + (p_blk(64, 128) + R * 64 if variant == "looped" else R * p_blk(64, 128))
                    )
                    assert actual == expect_formula, (name, variant, R, actual, expect_formula)
                    torch_checked += 1
            d_sp, h_sp, exp = {"geometry": (56, 208, 52680), "coloring": (72, 80, 44216)}[name]
            spec = ModelSpec(name, "standard", V, Smax, d_sp, 4, h_sp, 1)
            assert count_parameters(build_model(spec)) == exp
            torch_checked += 1

    toy = 0
    for b in (1, 8, 16, 32):
        for R in (2, 3, 4, 8):
            for d, h, V, Smax in ((8, 16, 29, 32), (16, 32, 131, 24), (64, 128, 131, 24)):
                loop_exp = b * (p_base(V, Smax, d) + p_blk(d, h) + R * d)
                unt_exp = b * (p_base(V, Smax, d) + R * p_blk(d, h) + R * d)
                assert unt_exp > loop_exp
                assert unt_exp - loop_exp == b * (R - 1) * p_blk(d, h)
                toy += 1
    return f"{n_formula} formula cases + {torch_checked} torch count_parameters checks + {toy} finite-precision exponent checks"


# ---------------------------------------------------------------------------
# C04: block-pass FLOP identity
# ---------------------------------------------------------------------------
def b_flops(S, d, h):
    return 8 * S * d * d + 4 * S * S * d + 4 * S * d * h


def f_flops(S, L, d, h, V):
    return L * b_flops(S, d, h) + 2 * S * d * V


@check("C04", "block-pass FLOP identities vs src.flops")
def c04():
    try:
        from src.flops import block_forward_flops, forward_flops
        from src.models import ModelSpec
    except Exception as e:
        raise Skip(f"src.flops/src.models unavailable: {e}")
    n = 0
    for S in (1, 2, 7, 14, 23, 64):
        for d in (8, 64):
            for h in (16, 128):
                assert block_forward_flops(S, d, h) == b_flops(S, d, h)
                n += 1
                for L in (1, 2, 8):
                    for V in (29, 131):
                        spec = {"d_model": d, "d_ff": h, "vocab_size": V}
                        assert forward_flops(S, L, spec) == f_flops(S, L, d, h, V)
                        n += 1
    for name, V, Smax in (("geometry", 131, 24), ("coloring", 29, 96)):
        for R in (1, 2, 4, 8):
            spec_l = ModelSpec(name, "looped", V, Smax, 64, 4, 128, R)
            spec_s = ModelSpec(name, "standard", V, Smax, 64, 4, 128, R)
            for S in (14, 17, 23):
                assert forward_flops(S, R, spec_l) == forward_flops(S, R, spec_s) == f_flops(S, R, 64, 128, V)
                n += 1
    return f"{n} comparisons against src.flops (incl. looped == standard at R=1,2,4,8)"


# ---------------------------------------------------------------------------
# C05: finite-orbit theorem
# ---------------------------------------------------------------------------
@check("C05", "tail-and-cycle decomposition and power formula")
def c05():
    rng = random.Random(20261226)
    funcs = []
    for m in (3, 4):
        funcs.extend(itertools.product(range(m), repeat=m))
    for m in (5, 6, 7):
        for _ in range(200):
            funcs.append(tuple(rng.randrange(m) for _ in range(m)))
    orbit_count = 0
    power_checks = 0
    for f in funcs:
        m = len(f)
        orbits = {}
        mus, lams = [], []
        for x in range(m):
            seq, mu, lam = orbit_seq(f, x)
            orbits[x] = (seq, mu, lam)
            mus.append(mu)
            lams.append(lam)
            assert len(seq) == mu + lam <= m
            assert len(set(seq)) == len(seq)
            assert 0 <= mu <= m - 1
            assert 1 <= lam <= m
            assert f[seq[-1]] == seq[mu]
            # closed form vs direct iteration
            for k in range(0, 3 * m + 6):
                expected = seq[k] if k < mu else seq[mu + (k - mu) % lam]
                got = iter_power(f, x, k)
                assert got == expected, (f, x, k)
                power_checks += 1
            # periodicity
            for k in range(mu, mu + 2 * m + 1):
                assert iter_power(f, x, k + lam) == iter_power(f, x, k)
            # periodic iff mu == 0
            periodic = any(iter_power(f, x, k) == x for k in range(1, m + 1))
            assert periodic == (mu == 0)
            orbit_count += 1
        # global lcm period
        mu_star = max(mus)
        Lambda = lcm_list(lams)
        for k in range(mu_star, mu_star + 2 * m + 1):
            for x in range(m):
                assert iter_power(f, x, k + Lambda) == iter_power(f, x, k)
        # distinct cycles partition periodic points; total cycle length <= m
        cycles = {}
        for x in range(m):
            seq, mu, lam = orbits[x]
            if mu == 0:
                cyc = frozenset(seq)
                cycles[cyc] = lam
                assert all(f[v] in cyc for v in cyc)
        assert sum(cycles.values()) == sum(1 for x in range(m) if orbits[x][1] == 0) <= m
    return f"{len(funcs)} functions (all 27 m=3 + all 256 m=4 + 600 random m=5,6,7), {orbit_count} orbits, {power_checks} power-formula checks"


# ---------------------------------------------------------------------------
# C06: permutation corollary
# ---------------------------------------------------------------------------
def partitions(n, max_part=None):
    if n == 0:
        yield []
        return
    if max_part is None or max_part > n:
        max_part = n
    for first in range(max_part, 0, -1):
        for rest in partitions(n - first, first):
            yield [first] + rest


@check("C06", "permutations are pure cycles; order and Landau g(m)")
def c06():
    known_landau = {1: 1, 2: 2, 3: 3, 4: 4, 5: 6, 6: 6, 7: 12, 8: 15, 9: 20, 10: 30}
    for m in range(1, 11):
        g = max(math.lcm(*p) for p in partitions(m))
        assert g == known_landau[m], (m, g)
    total = 0
    for m in (3, 4, 5, 6, 7):
        count = 0
        max_order = 0
        for perm in itertools.permutations(range(m)):
            f = list(perm)
            lens = []
            seen_cycles = set()
            for x in range(m):
                seq, mu, lam = orbit_seq(f, x)
                assert mu == 0, (perm, x, mu)
                if x not in seen_cycles:
                    cyc = frozenset(seq)
                    seen_cycles.update(cyc)
                    lens.append(lam)
                    assert all(f[v] in cyc for v in cyc)
            assert sum(lens) == m
            order = math.lcm(*lens)
            # order is the least k with f^k = id
            first_identity = None
            for k in range(1, order + 1):
                if all(iter_power(f, x, k) == x for x in range(m)):
                    first_identity = k
                    break
            assert first_identity == order, (perm, lens, order, first_identity)
            count += 1
            max_order = max(max_order, order)
        assert count == math.factorial(m)
        assert max_order == known_landau[m]
        total += count
    return f"{total} permutations for m=3..7: mu=0, order=lcm(cycle lengths) minimal, counts=m!; Landau g(1..10)={list(known_landau.values())}"


# ---------------------------------------------------------------------------
# C07: lookup-register simulation
# ---------------------------------------------------------------------------
@check("C07", "idealised lookup-register simulation (abstract)")
def c07():
    n = 0
    for m in (3, 4):
        for f in itertools.product(range(m), repeat=m):
            for s in range(m):
                seq, mu, lam = orbit_seq(f, s)
                for t in range(0, 9):
                    q = s
                    for _ in range(t):
                        q = f[q]
                    closed = seq[t] if t < mu else seq[mu + (t - mu) % lam]
                    assert q == iter_power(f, s, t) == closed
                    n += 1
    return f"{n} (function, start, t) cases on m=3,4; lookup iteration == power == closed form"


# ---------------------------------------------------------------------------
# C08: softmax lookup margin bound
# ---------------------------------------------------------------------------
def eta_bound(delta, S):
    if S <= 1:
        return 0.0
    x = (S - 1) * math.exp(-delta)
    return x / (1.0 + x)


@check("C08", "softmax lookup margin bound (numerical)")
def c08():
    if np is None:
        raise Skip("numpy unavailable")
    rng = np.random.default_rng(20261226)

    def softmax(a):
        z = a - np.max(a)
        e = np.exp(z)
        return e / e.sum()

    trials = 0
    max_excess = -1e9
    for S in (2, 3, 5, 8, 16, 32):
        for _ in range(40):
            a = rng.normal(size=S)
            j = int(np.argmax(a))
            others = np.delete(a, j)
            delta = float(a[j] - np.max(others))
            assert delta >= 0.0
            p = softmax(a)
            lower = 1.0 / (1.0 + (S - 1) * math.exp(-delta))
            e = eta_bound(delta, S)
            assert p[j] + 1e-12 >= lower
            off = float(p.sum() - p[j])
            assert off <= e + 1e-12
            dh = int(rng.integers(2, 6))
            V = rng.normal(size=(S, dh))
            y = p @ V
            for norm in (2, 1, np.inf):
                err = float(np.linalg.norm(y - V[j], ord=norm))
                s1 = float(sum(p[k] * np.linalg.norm(V[k] - V[j], ord=norm) for k in range(S) if k != j))
                s2 = e * float(max(np.linalg.norm(V[k] - V[j], ord=norm) for k in range(S) if k != j))
                scale = 1e-10 * (1.0 + float(np.linalg.norm(V[j])))
                assert err <= s1 + scale, (S, norm, err, s1)
                assert err <= s2 + scale, (S, norm, err, s2)
                max_excess = max(max_excess, err - s1, err - s2)
            trials += 1

    # sharp-gap equality: all non-target logits equal a_j* - delta; all non-target values at distance 1
    sharp = 0
    for S in (2, 5, 10):
        for delta in (0.0, 0.5, 2.0, 10.0):
            a = np.zeros(S)
            a[0] = delta
            p = softmax(a)
            e = eta_bound(delta, S)
            assert abs((p.sum() - p[0]) - e) <= 1e-12
            V = np.zeros((S, 3))
            V[1:] = 0.0
            # direction e1 for all non-target values, v_0 = 0 -> each at distance 1
            V[1:, 0] = 1.0
            y = p @ V
            assert abs(float(np.linalg.norm(y - V[0], ord=2)) - e) <= 1e-12
            sharp += 1

    # orthonormal beta=20 construction
    e20_32 = eta_bound(20.0, 32)
    assert e20_32 < 6.4e-8, e20_32
    beta = 20.0
    ortho = 0
    for S in range(2, 33):
        a = np.zeros(S)
        a[0] = beta
        p = softmax(a)
        e = eta_bound(beta, S)
        assert abs((1.0 - p[0]) - e) <= 1e-12
        V = np.eye(S)
        y = p @ V
        maxdiff = max(float(np.linalg.norm(V[k] - V[0])) for k in range(1, S))
        assert float(np.linalg.norm(y - V[0])) <= e * maxdiff + 1e-12
        ortho += 1
    # S=1 trivial case
    assert eta_bound(0.0, 1) == 0.0 and softmax(np.array([3.0])).tolist() == [1.0]

    # repository attention scale: synthetic logits include this scaling; C08 does not test full attention blocks
    scale_checked = False
    if torch is not None:
        try:
            from src.models import CausalSelfAttention
            attn = CausalSelfAttention(d_model=16, n_heads=4, dropout=0.0)
            assert abs(attn.scale - 1.0 / math.sqrt(attn.head_dim)) < 1e-15
            assert abs(attn.head_dim - 4) < 1e-12
            scale_checked = True
        except Exception:
            scale_checked = False

    s_rand = "{2,3,5,8,16,32}"
    return (
        f"{trials} random trials (S in {s_rand}, 40 each; L1/L2/Linf) + {sharp} sharp-gap checks + "
        f"{ortho} orthonormal beta=20 checks (S=2..32); eta(20,32)={e20_32:.3e}; "
        f"repo scale=1/sqrt(d_h) checked={scale_checked}; max(err-bound)={max_excess:.2e} (synthetic logits only)"
    )


# ---------------------------------------------------------------------------
# C09: contraction lemma and perturbation bounds
# ---------------------------------------------------------------------------
@check("C09", "contraction convergence, residual, tolerance and perturbation bounds")
def c09():
    if np is None:
        raise Skip("numpy unavailable")
    rng = np.random.default_rng(20261226)
    nlin = npert = ntol = 0
    max_excess = -1e9
    for case in range(200):
        n = int(rng.integers(1, 7))
        A = rng.normal(size=(n, n))
        normA = float(np.linalg.norm(A, 2))
        if normA < 1e-12:
            A = np.eye(n)
            normA = 1.0
        L = float(rng.uniform(0.0, 0.99))
        A = A * (L / normA)
        assert float(np.linalg.norm(A, 2)) <= L + 1e-10
        b = rng.normal(size=n)
        zstar = np.linalg.solve(np.eye(n) - A, b)
        z0 = rng.normal(size=n)
        zs = [z0]
        for _ in range(60):
            zs.append(A @ zs[-1] + b)
        D = float(np.linalg.norm(z0 - zstar))
        scale = 1e-9 * (1.0 + D + float(np.linalg.norm(b)))
        d1 = float(np.linalg.norm(zs[1] - z0))
        for t in range(61):
            err = float(np.linalg.norm(zs[t] - zstar))
            b1 = (L ** t) * D
            assert err <= b1 + scale, (t, err, b1)
            max_excess = max(max_excess, err - b1)
            if t >= 1:
                b2 = (L ** t) / (1.0 - L) * d1
                b3 = L / (1.0 - L) * float(np.linalg.norm(zs[t] - zs[t - 1]))
                assert err <= b2 + scale, (t, err, b2)
                assert err <= b3 + scale, (t, err, b3)
                max_excess = max(max_excess, err - b2, err - b3)
        # tolerance iteration count with eps_tol = D * L^20 (so t_req ~ 20)
        if D > 0 and L > 0:
            eps_tol = D * (L ** 20)
            if eps_tol < D:
                t_req = max(0, math.ceil(math.log(eps_tol / D) / math.log(L)))
                assert t_req <= 60
                assert float(np.linalg.norm(zs[t_req] - zstar)) <= eps_tol + scale
                ntol += 1
        nlin += 1

        if case % 2 == 0:
            e = rng.normal(size=n)
            e = e / max(float(np.linalg.norm(e)), 1e-12)
            eps = float(10 ** rng.uniform(-4, -1))
            e = e * eps
            zt = [z0]
            for _ in range(30):
                zt.append(A @ zt[-1] + b + e)
            for t in range(31):
                if L == 0:
                    geom = 0.0 if t == 0 else 1.0
                    geom_fp = 1.0 if t >= 1 else 0.0
                else:
                    geom = (1.0 - L ** t) / (1.0 - L)
                    geom_fp = (1.0 - L ** t) / (1.0 - L)
                bdiff = geom * eps
                bfp = (L ** t) * D + geom_fp * eps
                ddiff = float(np.linalg.norm(zt[t] - zs[t]))
                dfp = float(np.linalg.norm(zt[t] - zstar))
                assert ddiff <= bdiff + scale, (t, ddiff, bdiff)
                assert dfp <= bfp + scale, (t, dfp, bfp)
                max_excess = max(max_excess, ddiff - bdiff, dfp - bfp)
            npert += 1

    # L=0 constant map edge case
    A0 = np.zeros((2, 2))
    z0 = np.array([3.0, -4.0])
    z1 = A0 @ z0 + np.array([1.0, 2.0])
    z2 = A0 @ z1 + np.array([1.0, 2.0])
    assert np.allclose(z1, z2)
    return f"{nlin} random affine contractions (dim 1..6, L<0.99) + {npert} perturbed maps + {ntol} tolerance-count checks; max(err-bound)={max_excess:.2e}"


# ---------------------------------------------------------------------------
# C10: finite-space strict contraction
# ---------------------------------------------------------------------------
@check("C10", "strict contraction on a finite metric space is constant")
def c10():
    n_discrete = 0
    for m in (3, 4):
        for f in itertools.product(range(m), repeat=m):
            const = len(set(f)) == 1
            L = 0 if const else 1  # discrete metric: ratio is 1 iff images differ
            assert (L < 1) == const
            n_discrete += 1
    # non-uniform finite metric on 3 points: d01=1, d12=1, d02=2
    pts = (0, 1, 2)
    dist = {(i, j): (0 if i == j else (2 if {i, j} == {0, 2} else 1)) for i in pts for j in pts}
    n_nonuniform = 0
    for f in itertools.product(range(3), repeat=3):
        Lmax = 0.0
        for x in pts:
            for y in pts:
                if x != y:
                    Lmax = max(Lmax, dist[(f[x], f[y])] / dist[(x, y)])
        assert (Lmax < 1) == (len(set(f)) == 1), (f, Lmax)
        n_nonuniform += 1
    # explicit 2-cycle on two points with the discrete metric preserves distance 1, so L=1
    f2 = (1, 0)
    ratios = []
    for x in (0, 1):
        for y in (0, 1):
            if x != y:
                ratios.append(1 if f2[x] != f2[y] else 0)
    assert max(ratios) == 1
    return f"all {n_discrete} functions on m=3,4 (discrete metric) and {n_nonuniform} functions on a non-uniform 3-point metric: L<1 iff constant; 2-cycle L=1"


# ---------------------------------------------------------------------------
# C11: no-cache cost formulas
# ---------------------------------------------------------------------------
def Qsum(n):
    return n * (n + 1) * (2 * n + 1) // 6


def nc_closed(P, G, L, d, h, V):
    S1 = G * P + G * (G - 1) // 2
    S2 = Qsum(P + G - 1) - Qsum(P - 1)
    return L * (8 * d * d + 4 * d * h) * S1 + 4 * L * d * S2 + 2 * d * V * S1


def nc_sum(lengths, L, d, h, V):
    return sum(f_flops(s, L, d, h, V) for s in lengths)


@check("C11", "no-KV-cache closed form and repository worked examples")
def c11():
    rng = random.Random(20261226)
    toy = 0
    for _ in range(200):
        P = rng.randint(1, 120)
        G = rng.randint(1, 80)
        L = rng.choice((1, 2, 3, 4, 8))
        d = rng.choice((8, 16, 32, 64))
        h = rng.choice((16, 32, 64, 128))
        V = rng.choice((29, 131, 257, 1000))
        val = nc_closed(P, G, L, d, h, V)
        assert val == nc_sum(range(P, P + G), L, d, h, V)
        toy += 1
    src_checked = 0
    try:
        from src.flops import forward_flops
    except Exception:
        forward_flops = None
    if forward_flops is not None:
        for _ in range(200):
            P = rng.randint(1, 100)
            G = rng.randint(1, 60)
            L = rng.choice((1, 2, 4, 8))
            d = rng.choice((8, 32, 64))
            h = rng.choice((16, 64, 128))
            V = rng.choice((29, 131, 1000))
            spec = {"d_model": d, "d_ff": h, "vocab_size": V}
            src_val = sum(forward_flops(s, L, spec) for s in range(P, P + G))
            assert src_val == nc_closed(P, G, L, d, h, V)
            src_checked += 1
    geom = (64, 128, 131)
    col = (64, 128, 29)
    assert nc_sum([14, 15, 16], 2, *geom) == 6_999_424
    assert nc_closed(14, 3, 2, *geom) == 6_999_424
    assert nc_sum([14, 15, 16, 17, 19, 20, 21], 8, *geom) == 70_448_896
    assert nc_sum(range(17, 23), 1, *col) == 8_690_560
    assert nc_sum(range(17, 23), 2, *col) == 16_946_816
    assert nc_closed(17, 6, 2, *col) == 16_946_816
    assert nc_sum(range(18, 24), 8, *col) == 70_143_872
    return f"{toy} random closed-form vs call-sum + {src_checked} vs src.flops + 7 exact repository assertions (5 distinct values: geometry 6,999,424 / 70,448,896; colouring 8,690,560 / 16,946,816 / 70,143,872)"


# ---------------------------------------------------------------------------
# C12: optimistic KV cache
# ---------------------------------------------------------------------------
def b_dec(S, d, h):
    return 8 * d * d + 4 * S * d + 4 * d * h


def f_dec(S, L, d, h, V):
    return L * b_dec(S, d, h) + 2 * d * V


def kv_sum(P, G, L, d, h, V):
    return f_flops(P, L, d, h, V) + sum(f_dec(P + i, L, d, h, V) for i in range(1, G))


def kv_closed(P, G, L, d, h, V):
    return (
        L * (
            b_flops(P, d, h)
            + (G - 1) * (8 * d * d + 4 * d * h)
            + 4 * d * ((G - 1) * P + G * (G - 1) // 2)
        )
        + 2 * d * V * (P + G - 1)
    )


@check("C12", "KV-cache formulas, dominance over no-cache, saving identity")
def c12():
    rng = random.Random(20261226)
    cases = 0
    equal_g1 = 0
    strict = 0
    for _ in range(200):
        P = rng.randint(1, 120)
        G = rng.randint(1, 80)
        L = rng.choice((1, 2, 3, 4, 8))
        d = rng.choice((8, 16, 32, 64))
        h = rng.choice((16, 32, 64, 128))
        V = rng.choice((29, 131, 257, 1000))
        kv1 = kv_closed(P, G, L, d, h, V)
        kv2 = kv_sum(P, G, L, d, h, V)
        nc = nc_closed(P, G, L, d, h, V)
        assert kv1 == kv2
        assert kv1 <= nc
        if G == 1:
            assert kv1 == nc
            equal_g1 += 1
        else:
            assert kv1 < nc
            strict += 1
        saving = sum(
            (P + i - 1) * (L * (8 * d * d + 4 * (P + i) * d + 4 * d * h) + 2 * d * V)
            for i in range(1, G)
        )
        assert nc - kv1 == saving
        # token-visit decomposition: projections/FFN tokens are P+G-1 cached vs sum_{s=P}^{P+G-1} s no-cache
        proj_nc = L * (8 * d * d + 4 * d * h) * (G * P + G * (G - 1) // 2)
        proj_kv = L * (8 * d * d + 4 * d * h) * (P + G - 1)
        assert proj_nc == nc - (4 * L * d * (Qsum(P + G - 1) - Qsum(P - 1)) + 2 * d * V * (G * P + G * (G - 1) // 2))
        assert proj_kv == kv1 - (
            4 * L * d * (P * P + (G - 1) * P + G * (G - 1) // 2) + 2 * d * V * (P + G - 1)
        )
        cases += 1

    src_checked = 0
    try:
        from src.flops import forward_flops
    except Exception:
        forward_flops = None
    if forward_flops is not None:
        for _ in range(100):
            P = rng.randint(1, 100)
            G = rng.randint(1, 60)
            L = rng.choice((1, 2, 4, 8))
            d = rng.choice((8, 32, 64))
            h = rng.choice((16, 64, 128))
            V = rng.choice((29, 131, 1000))
            spec = {"d_model": d, "d_ff": h, "vocab_size": V}
            assert forward_flops(P, L, spec) == f_flops(P, L, d, h, V)
            assert sum(forward_flops(s, L, spec) for s in range(P, P + G)) == nc_closed(P, G, L, d, h, V)
            src_checked += 1

    geom = (64, 128, 131)
    col = (64, 128, 29)
    assert kv_closed(14, 3, 2, *geom) == 2_481_664
    assert nc_closed(14, 3, 2, *geom) == 6_999_424
    assert kv_closed(17, 6, 2, *col) == 3_164_416
    assert nc_closed(17, 6, 2, *col) == 16_946_816
    kv_geom_cot7 = kv_closed(14, 7, 8, *geom)
    assert kv_geom_cot7 == 11_437_568
    nc_geom_cot7 = nc_closed(14, 7, 8, *geom)
    assert nc_geom_cot7 == 68_586_112
    ratio_geom = kv_geom_cot7 / kv_closed(14, 3, 2, *geom)
    ratio_nc_geom = nc_geom_cot7 / nc_closed(14, 3, 2, *geom)
    assert 4.5 < ratio_geom < 4.7, ratio_geom
    assert 9.7 < ratio_nc_geom < 9.9, ratio_nc_geom

    # asymptotic scaling spot checks: G=P, P -> 2P
    def att_nc(P, G, L, d):
        return 4 * L * d * (Qsum(P + G - 1) - Qsum(P - 1))

    def att_kv(P, G, L, d):
        return 4 * L * d * (P * P + (G - 1) * P + G * (G - 1) // 2)

    P0, L0, d0 = 128, 8, 64
    ratio_nc = att_nc(2 * P0, 2 * P0, L0, d0) / att_nc(P0, P0, L0, d0)
    ratio_kv = att_kv(2 * P0, 2 * P0, L0, d0) / att_kv(P0, P0, L0, d0)
    assert 7.0 < ratio_nc < 9.0, ratio_nc
    assert 3.5 < ratio_kv < 4.2, ratio_kv
    return (
        f"{cases} toy grids (G=1 equality x{equal_g1}, G>=2 strict x{strict}); saving identity exact; "
        f"src.flops prefill/no-cache checks={src_checked}; "
        f"repo cached geometry R2=2,481,664 vs no-cache 6,999,424; colouring R2=3,164,416 vs 16,946,816; "
        f"illustrative consecutive 7-token geometry path (P=14,L=8): no-cache={nc_geom_cot7} (ratio {ratio_nc_geom:.3f}), "
        f"cached={kv_geom_cot7} (ratio {ratio_geom:.3f}); "
        f"attention scaling P->2P,G=P: no-cache x{ratio_nc:.2f}, cached x{ratio_kv:.2f}"
    )


# ---------------------------------------------------------------------------
# C13: block-pass counts
# ---------------------------------------------------------------------------
@check("C13", "block-pass counts: latent loops vs CoT tokens")
def c13():
    G_d = 3
    direct_g = 2 * 3
    cot_g = 8 * (4 + 3)  # forced marker after T=4 trace tokens
    assert len([14, 15, 16]) == G_d
    assert len([14, 15, 16, 17, 19, 20, 21]) == 4 + G_d
    assert (direct_g, cot_g) == (6, 56)
    assert Fraction(cot_g, direct_g) == Fraction(28, 3)
    assert Fraction(cot_g, G_d) == Fraction(56, 3)
    assert math.ceil(Fraction(cot_g, G_d)) == 19

    G_c = 6
    direct_c = 2 * G_c
    cot_t0 = 8 * G_c
    cot_vol_m23 = 8 * (23 + 1 + G_c)
    cot_forced_32 = 8 * (32 + G_c)
    assert (direct_c, cot_t0, cot_vol_m23, cot_forced_32) == (12, 48, 240, 304)
    # call-length lists
    lengths_vol = list(range(17, 17 + 30))
    lengths_forced = list(range(17, 17 + 32)) + list(range(17 + 33, 17 + 39))
    assert len(lengths_vol) == 30 and len(lengths_forced) == 38
    assert (lengths_vol[0], lengths_vol[-1]) == (17, 46)
    assert (lengths_forced[31], lengths_forced[32], lengths_forced[-1]) == (48, 50, 55)

    geom_direct = nc_sum([14, 15, 16], 2, 64, 128, 131)
    geom_cot = nc_sum([14, 15, 16, 17, 19, 20, 21], 8, 64, 128, 131)
    ratio_flops_g = Fraction(geom_cot, geom_direct)
    assert ratio_flops_g > Fraction(28, 3), float(ratio_flops_g)
    col_direct = nc_sum(range(17, 23), 2, 64, 128, 29)
    col_cot0 = nc_sum(range(18, 24), 8, 64, 128, 29)
    ratio_flops_c = Fraction(col_cot0, col_direct)
    assert ratio_flops_c > Fraction(48, 12), float(ratio_flops_c)
    return (
        f"geometry passes direct=6, CoT(forced T=4)=56, ratio=28/3={28/3:.3f}, real loop-equivalent=56/3={56/3:.3f}, ceil=19, "
        f"FLOP ratio={float(ratio_flops_g):.3f}; colouring passes direct=12, CoT T=0=48, voluntary m=23=240, forced T=32=304; "
        f"colouring T=0 FLOP ratio={float(ratio_flops_c):.3f}"
    )


# ---------------------------------------------------------------------------
# C14: occupancy and fixed-valid collection protocol
# ---------------------------------------------------------------------------
def U_occ(m, ps):
    return sum((1 - (1 - p) ** m for p in ps), Fraction(0))


def binom_pmf(N, v):
    return [Fraction(math.comb(N, j)) * (v ** j) * ((1 - v) ** (N - j)) for j in range(N + 1)]


@check("C14", "occupancy and fixed-valid collection protocol (brute force + exact)")
def c14():
    configs = [
        (2, 5, 2, Fraction(1, 3), [Fraction(3, 4), Fraction(1, 4)]),
        (2, 6, 3, Fraction(1, 2), [Fraction(1, 2), Fraction(1, 2)]),
        (3, 4, 2, Fraction(1, 2), [Fraction(1, 2), Fraction(1, 3), Fraction(1, 6)]),
        (2, 3, 1, Fraction(1, 4), [Fraction(2, 3), Fraction(1, 3)]),
    ]
    total_seqs = 0
    for C, N, K, v, ps in configs:
        assert sum(ps) == 1
        out_probs = [1 - v] + [v * p for p in ps]
        assert sum(out_probs) == 1
        E_valid = Fraction(0)
        P_any = Fraction(0)
        E_Dall = Fraction(0)
        E_M = Fraction(0)
        EU_num = Fraction(0)  # E[U(M) * 1_{V>=1}] (U=0 when V=0)
        P_geK = Fraction(0)
        for seq in itertools.product(range(-1, C), repeat=N):
            pr = Fraction(1)
            for o in seq:
                pr *= out_probs[o + 1]
            if pr == 0:
                continue
            valid_vals = [o for o in seq if o >= 0]
            V = len(valid_vals)
            M = min(V, K)
            collected = valid_vals[:K]
            u = len(set(collected))
            E_valid += pr * V
            E_M += pr * M
            E_Dall += pr * len(set(valid_vals))
            if V >= 1:
                P_any += pr
                EU_num += pr * u
            if V >= K:
                P_geK += pr
            total_seqs += 1
        pmf = binom_pmf(N, v)
        assert E_valid == N * v
        assert P_any == 1 - (1 - v) ** N
        assert E_Dall == sum((1 - (1 - v * p) ** N for p in ps), Fraction(0))
        assert P_geK == sum(pmf[K:], Fraction(0))
        assert E_M == sum((j * pmf[j] for j in range(1, K)), Fraction(0)) + K * P_geK
        EU_formula = (
            sum((pmf[j] * U_occ(j, ps) for j in range(1, K)), Fraction(0)) + P_geK * U_occ(K, ps)
        ) / P_any
        assert EU_num / P_any == EU_formula
        if K == 1:
            assert EU_formula == U_occ(1, ps)
    # occupancy brute force
    occ_seqs = 0
    for ps, m in (([Fraction(1, 2), Fraction(1, 3), Fraction(1, 6)], 4), ([Fraction(1, 2), Fraction(1, 2)], 5), ([Fraction(1, 3)] * 3, 4)):
        C = len(ps)
        brute = Fraction(0)
        for seq in itertools.product(range(C), repeat=m):
            pr = Fraction(1)
            for o in seq:
                pr *= ps[o]
            brute += pr * len(set(seq))
            occ_seqs += 1
        formula = C - sum(((1 - p) ** m for p in ps), Fraction(0))
        assert brute == formula
        if all(p == Fraction(1, C) for p in ps):
            assert formula == C * (1 - Fraction(C - 1, C) ** m)
    return f"{total_seqs} raw outcome sequences across 4 exact protocol configurations + {occ_seqs} occupancy sequences: all expectations match exact Fraction formulas"


# ---------------------------------------------------------------------------
# C15: entropy bounds and normalisation
# ---------------------------------------------------------------------------
def compositions(total, parts):
    if parts == 1:
        yield (total,)
        return
    for first in range(total + 1):
        for rest in compositions(total - first, parts - 1):
            yield (first,) + rest


def entropy_from_counts(counts):
    m = sum(counts)
    U = sum(1 for c in counts if c > 0)
    H = 0.0
    for c in counts:
        if c > 0:
            p = c / m
            H -= p * math.log(p)
    return H, U, m


def norm_entropy_counts(counts, K, C):
    H, _, _ = entropy_from_counts(counts)
    denom = math.log(min(K, C)) if min(K, C) > 1 else 0.0
    return H / denom if denom > 0 else 0.0


@check("C15", "entropy bounds and normalisation formula")
def c15():
    count_vectors = 0
    for C, m in ((2, 1), (2, 2), (2, 5), (2, 8), (3, 3), (3, 5), (4, 4), (4, 6)):
        for counts in compositions(m, C):
            H, U, _ = entropy_from_counts(counts)
            assert -1e-12 <= H <= math.log(U) + 1e-12 <= math.log(min(m, C)) + 1e-12
            pos = [c for c in counts if c > 0]
            equal_pos = len(set(pos)) == 1
            assert (abs(H - math.log(U)) < 1e-12) == equal_pos
            count_vectors += 1
    # normalisation over all small count vectors, including C=1 and K=1 edge cases
    norm_checked = 0
    for C in (1, 2, 3, 4):
        for K in (1, 2, 4, 8):
            for m in range(1, K + 1):
                for counts in compositions(m, C):
                    norm = norm_entropy_counts(counts, K, C)
                    assert -1e-12 <= norm <= 1.0 + 1e-12
                    if min(K, C) > 1:
                        ub = math.log(min(m, C)) / math.log(min(K, C))
                        assert norm <= ub + 1e-12, (C, K, m, norm, ub)
                    else:
                        assert norm == 0.0
                    norm_checked += 1
    # specific edge cases
    assert abs(norm_entropy_counts([1, 1], 8, 2) - 1.0) < 1e-12  # C=2,K=8,m=2 reaches normalised 1
    # C=1 edge: raw entropy and normalised entropy are both 0
    assert entropy_from_counts([3])[0] == 0.0
    assert norm_entropy_counts([3], 8, 1) == 0.0
    assert norm_entropy_counts([3], 1, 1) == 0.0
    # K=1 edge (m=1): normalised entropy convention 0
    assert norm_entropy_counts([1], 1, 1) == 0.0
    assert norm_entropy_counts([1], 1, 2) == 0.0
    # m < min(K,C) ceiling strictly below 1: C=4,K=8,m=3 with three distinct categories
    h3 = norm_entropy_counts([1, 1, 1, 0], 8, 4)
    assert abs(h3 - math.log(3) / math.log(4)) < 1e-12 and h3 < 1.0
    # C=8,K=8,m=3 all distinct: ln3/ln8
    h8 = norm_entropy_counts([1, 1, 1, 0, 0, 0, 0, 0], 8, 8)
    assert abs(h8 - math.log(3) / math.log(8)) < 1e-12 and h8 < 1.0
    # random distributions
    if np is None:
        raise Skip("numpy unavailable for random distribution entropy check")
    rng = np.random.default_rng(20261226)
    rand_dists = 0
    for C in (1, 2, 3, 5, 10, 50):
        for _ in range(40):
            x = rng.exponential(size=C)
            p = x / x.sum()
            H = float(-np.sum(p * np.log(p)))
            assert -1e-12 <= H <= math.log(C) + 1e-12
            if C == 1:
                assert abs(H) < 1e-12
            rand_dists += 1
        p = np.full(C, 1.0 / C)
        assert abs(float(-np.sum(p * np.log(p))) - math.log(C)) < 1e-10
    return f"{count_vectors} exhaustive count vectors (bounds + equality), {norm_checked} normalisation cases (incl. C=1,K=1; Hnorm=0 checked), {rand_dists} random distributions + uniform/edge cases"


# ---------------------------------------------------------------------------
# C16: diversity ranking counterexample (exact)
# ---------------------------------------------------------------------------
def E_hatH_binary(m, q):
    """Exact-probability-weight expected plug-in entropy for m draws from Bernoulli(q)."""
    tot = 0.0
    for k in range(m + 1):
        pr = Fraction(math.comb(m, k)) * (q ** k) * ((1 - q) ** (m - k))
        h = 0.0
        for c in (k, m - k):
            if c > 0:
                x = c / m
                h -= x * math.log(x)
        tot += float(pr) * h
    return tot


def stats_pair(v, ps, N=64, K=8):
    pmf = binom_pmf(N, v)
    p_any = 1 - pmf[0]
    p_geK = sum(pmf[K:], Fraction(0))
    E_valid = N * v
    Dall = sum((1 - (1 - v * p) ** N for p in ps), Fraction(0))
    Econd = (
        sum((pmf[j] * U_occ(j, ps) for j in range(1, K)), Fraction(0)) + p_geK * U_occ(K, ps)
    ) / p_any
    # All pairs in the counterexample are binary laws: q = ps[0].
    q = ps[0] if len(ps) == 2 else None
    if q is None:
        raise ValueError("stats_pair expects a binary law")
    EH = (
        sum((float(pmf[j]) * E_hatH_binary(j, q) for j in range(1, K)), 0.0)
        + float(p_geK) * E_hatH_binary(K, q)
    ) / float(p_any)
    C = len(ps)
    Htrue = -sum(float(p) * math.log(float(p)) for p in ps if p > 0)
    den = math.log(min(K, C)) if min(K, C) > 1 else 0.0
    Hnorm = Htrue / den if den > 0 else 0.0
    EHnorm = EH / den if den > 0 else 0.0
    return {
        "v": v, "ps": ps, "p_any": p_any, "p_geK": p_geK, "E_valid": E_valid, "Dall": Dall,
        "Econd": Econd, "coverage": Econd / C, "Htrue": Htrue, "Hnorm": Hnorm,
        "EH": EH, "EHnorm": EHnorm,
    }


@check("C16", "conditional-diversity vs production counterexample (exact)")
def c16():
    A = stats_pair(Fraction(1, 2), [Fraction(1, 2), Fraction(1, 2)])
    Ap = stats_pair(Fraction(1, 100), [Fraction(1, 2), Fraction(1, 2)])
    B = stats_pair(Fraction(19, 20), [Fraction(1, 1), Fraction(0, 1)])

    # exact rational checks for A and B
    assert A["Econd"] == Fraction(940783947759005038717, 472236648286964521344)
    assert abs(float(A["Econd"]) - 1.9921874999996144) < 1e-12
    assert B["Econd"] == 1
    assert B["Dall"] == 1 - Fraction(1, 20) ** 64
    assert A["Dall"] == 2 * (1 - Fraction(3, 4) ** 64)
    assert B["E_valid"] == Fraction(304, 5) and A["E_valid"] == 32 and Ap["E_valid"] == Fraction(16, 25)
    assert A["p_any"] == 1 - Fraction(1, 2) ** 64
    assert B["p_any"] == 1 - Fraction(1, 20) ** 64
    assert B["p_any"] > A["p_any"] > Ap["p_any"]
    assert abs(Ap["p_any"] - 0.4744035124744377) < 1e-12
    assert abs(float(Ap["p_geK"]) - 2.688865100810684e-7) < 1e-12
    assert float(A["p_geK"]) >= 1 - 4e-11 and float(B["p_geK"]) >= 1 - 4e-11
    assert A["p_geK"] < B["p_geK"]
    assert abs(float(Ap["Dall"]) - 0.5488671839627813) < 1e-12
    assert abs(float(Ap["Econd"]) - 1.1569627320687001) < 1e-12
    assert abs(float(A["coverage"]) - 0.99609) < 1e-4
    assert abs(float(Ap["coverage"]) - 0.57848) < 1e-4
    assert abs(A["Htrue"] - math.log(2)) < 1e-12 and abs(A["Hnorm"] - 1.0) < 1e-12
    assert abs(Ap["Htrue"] - math.log(2)) < 1e-12 and abs(Ap["Hnorm"] - 1.0) < 1e-12
    assert B["Htrue"] == 0.0 and B["Hnorm"] == 0.0 and B["EH"] == 0.0
    assert abs(A["EH"] - 0.62553) < 1e-5 and abs(Ap["EH"] - 0.10623) < 1e-5
    assert abs(A["EHnorm"] - 0.90244) < 1e-4 and abs(Ap["EHnorm"] - 0.15325) < 1e-4

    # (a) A vs B: A wins conditional diversity, B wins production
    assert A["Econd"] > B["Econd"] == 1
    assert A["coverage"] > B["coverage"]
    assert A["Hnorm"] > B["Hnorm"]
    assert A["EH"] > B["EH"] == 0.0
    assert B["E_valid"] > A["E_valid"]
    assert B["p_any"] > A["p_any"]
    # (b) A' vs B: A' wins conditional diversity, B wins all production measures incl. D_all
    assert Ap["Econd"] > B["Econd"] == 1
    assert Ap["coverage"] > B["coverage"]
    assert Ap["EH"] > B["EH"] == 0.0
    assert B["E_valid"] > Ap["E_valid"]
    assert B["p_any"] > Ap["p_any"]
    assert B["Dall"] > Ap["Dall"]
    return (
        f"A: Econd={float(A['Econd']):.6f}, EH={A['EH']:.5f}, Evalid={float(A['E_valid'])}, reachK={float(A['p_geK']):.12f}; "
        f"A': Econd={float(Ap['Econd']):.6f}, EH={Ap['EH']:.5f}, Evalid={float(Ap['E_valid'])}, reachK={float(Ap['p_geK']):.3e}, Dall={float(Ap['Dall']):.5f}; "
        f"B: Econd=1, EH=0, Evalid=60.8, reachK=1-{float(1 - B['p_geK']):.2e}, Dall=1-{float(1 - B['Dall']):.2e}"
    )


# ---------------------------------------------------------------------------
# C17: D4 group
# ---------------------------------------------------------------------------
@check("C17", "D4 group axioms, normal forms and source table match")
def c17():
    mats = {}
    for k in range(4):
        for f in range(2):
            mats[(k, f)] = RkFf(k, f)
    assert len(set(mats.values())) == 8
    inv_map = {M: key for key, M in mats.items()}
    assert len(inv_map) == 8
    assert mats[(0, 0)] == I2
    assert mpow(R2, 4) == I2 and mm(F2, F2) == I2
    assert mm(mm(F2, R2), F2) == mpow(R2, 3)
    for k in range(4):
        assert mm(F2, mpow(R2, k)) == mm(mpow(R2, (-k) % 4), F2)
    # closure, multiplication rule, inverse formula
    for (k1, f1), A in mats.items():
        for (k2, f2), B in mats.items():
            prod = mm(A, B)
            assert prod in inv_map
            key = ((k1 + (-1) ** f1 * k2) % 4, (f1 + f2) % 2)
            assert prod == mats[key]
        inv = mm(mpow(R2, (-((-1) ** f1) * k1) % 4), F2 if f1 else I2)
        assert mm(A, inv) == I2 and mm(inv, A) == I2
    # associativity all 512 triples
    for A in mats.values():
        for B in mats.values():
            for C in mats.values():
                assert mm(mm(A, B), C) == mm(A, mm(B, C))
    # orders and non-abelian witness
    orders = {}
    for key, A in mats.items():
        k, f = key
        exp_order = 1 if key == (0, 0) else (2 if (k == 2 and f == 0) or f == 1 else 4)
        p = A
        o = 1
        while p != I2:
            p = mm(p, A)
            o += 1
        assert o == exp_order, (key, o, exp_order)
        orders[key] = o
    assert mm(R2, F2) != mm(F2, R2)

    src_ok = False
    src_count = 0
    try:
        from src.tasks_geometry import D4_MATS, D4_DECOMP
        for i in range(8):
            k, f = D4_DECOMP[i]
            src_M = tuple(tuple(int(x) for x in row) for row in D4_MATS[i])
            assert src_M == RkFf(k, f), (i, D4_DECOMP[i], src_M)
            src_count += 1
        src_ok = True
    except Exception:
        src_ok = False

    # affine semidirect-product law on a grid of pairs and points
    ts = [(-1, 0), (0, 1), (2, -2), (3, 1)]

    def build_g(M, t):
        return M, t

    def apply_g(g, p):
        M, t = g
        return apply_centered(M, t[0], t[1], p)

    points = [(r, c) for r in range(5) for c in range(5)]
    aff_pairs = 0
    for M1 in mats.values():
        for M2 in mats.values():
            for t1 in ts:
                for t2 in ts:
                    g1, g2 = build_g(M1, t1), build_g(M2, t2)
                    M12 = mm(M1, M2)
                    mt2 = (M1[0][0] * t2[0] + M1[0][1] * t2[1], M1[1][0] * t2[0] + M1[1][1] * t2[1])
                    t12 = (t1[0] + mt2[0], t1[1] + mt2[1])
                    g12 = build_g(M12, t12)
                    for p in points:
                        assert apply_g(g1, apply_g(g2, p)) == apply_g(g12, p)
                    aff_pairs += 1
    inv_checks = 0
    for M in mats.values():
        Minv = mpow(M, 3) if M != I2 else I2  # all D4 elements have order dividing 4 except reflections order 2
        # safer: invert via transposed rotation/reflection: find in mats
        for key, cand in mats.items():
            if mm(M, cand) == I2:
                Minv = cand
                break
        for t in ts:
            g = build_g(M, t)
            mt = (Minv[0][0] * t[0] + Minv[0][1] * t[1], Minv[1][0] * t[0] + Minv[1][1] * t[1])
            ginv = build_g(Minv, (-mt[0], -mt[1]))
            for p in points:
                assert apply_g(g, apply_g(ginv, p)) == p
                assert apply_g(ginv, apply_g(g, p)) == p
            inv_checks += 1
    return (
        f"8 matrices: closure (64 pairs), inverses, associativity (512 triples), normal forms, orders={sorted(orders.values())}, non-abelian; "
        f"source D4_MATS/D4_DECOMP match={src_ok} ({src_count}/8); affine law {aff_pairs} pairs x 25 points, {inv_checks} inverses"
    )


# ---------------------------------------------------------------------------
# C18: three non-collinear points determine the isometry
# ---------------------------------------------------------------------------
@check("C18", "three non-collinear points determine the transform (exhaustive grid)")
def c18():
    mats8 = [RkFf(k, f) for k in range(4) for f in range(2)]
    cells = [(r, c) for r in range(5) for c in range(5)]
    nonid_with_fixed = 0
    max_fixed = 0
    checked_nonid = 0
    for M in mats8:
        for dr in range(-8, 9):
            for dc in range(-8, 9):
                is_id = (M == I2 and dr == 0 and dc == 0)
                if is_id:
                    continue
                checked_nonid += 1
                fixed = [p for p in cells if apply_centered(M, dr, dc, p) == p]
                if fixed:
                    nonid_with_fixed += 1
                    max_fixed = max(max_fixed, len(fixed))
                for a, b, c in itertools.combinations(fixed, 3):
                    assert not noncollinear(a, b, c), (M, dr, dc, fixed)
    assert checked_nonid == 8 * 17 * 17 - 1 == 2311
    assert nonid_with_fixed == 103, nonid_with_fixed
    assert max_fixed == 5, max_fixed

    # exactly 648 admissible transforms on the 5x5 grid (t in [-4,4]^2)
    transforms = [(M, (dr, dc)) for M in mats8 for dr in range(-4, 5) for dc in range(-4, 5)]
    assert len(transforms) == 648
    rng = random.Random(20261226)
    triples = 0
    while triples < 100:
        pts = rng.sample(cells, 3)
        if not noncollinear(*pts):
            continue
        images = set()
        for M, (dr, dc) in transforms:
            images.add(tuple(apply_centered(M, dr, dc, p) for p in pts))
        assert len(images) == 648, (pts, len(images))
        triples += 1

    # collinear witness on column c=2: identity and reflection F=diag(1,-1), t=(0,0)
    witness = [(0, 2), (1, 2), (2, 2)]
    assert all(apply_centered(I2, 0, 0, p) == p for p in witness)
    assert all(apply_centered(F2, 0, 0, p) == p for p in witness)
    assert all(apply_centered(F2, 0, 0, (r, c)) == (r, 4 - c) for r in range(5) for c in range(5))
    assert F2 != I2
    return (
        f"all {checked_nonid} non-identity relative transforms (t in [-8,8]^2): fixed sets contain no non-collinear triple "
        f"({nonid_with_fixed} nonempty, max {max_fixed} fixed cells); {triples} random non-collinear triples x 648 transforms injective; collinear witness column c=2 fixed by identity and F(r,c)=(r,4-c)"
    )


# ---------------------------------------------------------------------------
# C19: geometry class counts and OOD compositions
# ---------------------------------------------------------------------------
@check("C19", "geometry class counts 7/28/196 and OOD composition closure")
def c19():
    mats8 = [RkFf(k, f) for k in range(4) for f in range(2)]
    cells = [(r, c) for r in range(5) for c in range(5)]
    feasible_cache = {}

    def feas(M, t):
        key = (M, t)
        if key not in feasible_cache:
            feasible_cache[key] = tuple(
                p for p in cells if in_grid(apply_centered(M, t[0], t[1], p))
            )
        return feasible_cache[key]

    def has_noncollinear(pts):
        return any(noncollinear(a, b, c) for a, b, c in itertools.combinations(pts, 3))

    # all 648 in-box maps, formula check
    all_maps = 0
    for M in mats8:
        for dr in range(-4, 5):
            for dc in range(-4, 5):
                fcells = feas(M, (dr, dc))
                assert len(fcells) == (5 - abs(dr)) * (5 - abs(dc)), (M, dr, dc, len(fcells))
                all_maps += 1
    assert all_maps == 648

    # extended translation universe t in Z^2: max(5-|dr|,0) max(5-|dc|,0) holds on [-8,8]^2
    # (allows closure under composition of any two in-box translations); never negative, 0 outside box.
    ext_checked = 0
    for M in mats8:
        for dr in range(-8, 9):
            for dc in range(-8, 9):
                expected = max(5 - abs(dr), 0) * max(5 - abs(dc), 0)
                assert len(feas(M, (dr, dc))) == expected, (M, dr, dc, len(feas(M, (dr, dc))), expected)
                ext_checked += 1
    assert ext_checked == 8 * 17 * 17 == 2312
    assert len(feas(I2, (5, 0))) == 0 and len(feas(I2, (0, -5))) == 0
    assert len(feas(I2, (4, 4))) == 1 and len(feas(I2, (-7, 2))) == 0
    assert max(5 - 9, 0) * max(5 - 0, 0) == 0  # formula never negative

    iid_d4 = set()
    iid_trans = set()
    ood = set()
    for M in mats8:
        for t in ((dr, dc) for dr in range(-4, 5) for dc in range(-4, 5)):
            Fcells = feas(M, t)
            if M != I2 and t == (0, 0):
                iid_d4.add((M, t))
            if M == I2 and t != (0, 0) and len(Fcells) >= 9:
                iid_trans.add((M, t))
            if M != I2 and t != (0, 0) and len(Fcells) >= 9:
                ood.add((M, t))
    assert len(iid_d4) == 7
    assert len(iid_trans) == 28
    assert len(ood) == 196 == 7 * 28
    assert all(len(feas(M, t)) == 25 for M, t in iid_d4)
    # explicit translation description
    explicit = set()
    for dr in range(-2, 3):
        for dc in range(-2, 3):
            if (dr, dc) != (0, 0):
                explicit.add((dr, dc))
    explicit |= {(3, 0), (-3, 0), (0, 3), (0, -3)}
    assert explicit == {t for _, t in iid_trans} and len(explicit) == 28
    nonzero_total = 9 * 9 - 1
    assert nonzero_total == 80 and nonzero_total - 28 == 52
    assert len(feas(I2, (3, 1))) == 8
    # every counted class has a non-collinear feasible triple
    for M, t in iid_d4 | iid_trans | ood:
        assert has_noncollinear(feas(M, t)), (M, t, len(feas(M, t)))

    ids = list(iid_d4 | iid_trans)
    seen_set = set(ids)

    def compose(g1, g2):
        (M1, t1), (M2, t2) = g1, g2
        M = mm(M1, M2)
        t = (t1[0] + M1[0][0] * t2[0] + M1[0][1] * t2[1], t1[1] + M1[1][0] * t2[0] + M1[1][1] * t2[1])
        return (M, t)

    # closure of 35 seen classes under composition in D4 x Z^2
    seen_comp = 0
    left_box = 0
    for g1 in ids:
        for g2 in ids:
            h = compose(g1, g2)
            M, t = h
            seen_comp += 1
            if M == I2 and t == (0, 0):
                continue  # identity discarded
            if abs(t[0]) > 4 or abs(t[1]) > 4:
                left_box += 1
                assert len(feas(M, t)) == 0, (g1, g2, h)
            if len(feas(M, t)) < 9:
                continue  # infeasible classes discarded (<9, including zero feasible outside box)
            assert -4 <= t[0] <= 4 and -4 <= t[1] <= 4
            assert h in seen_set or h in ood, (g1, g2, h)
    assert left_box > 0
    # every OOD class has two decompositions into seen classes, and all are covered
    d4_only = sorted(iid_d4)
    trans_only = sorted(iid_trans)
    order1 = set()
    order2 = set()
    decomp = 0
    for M, t in ood:
        Minv = next(cand for cand in mats8 if mm(M, cand) == I2)
        tprime = (Minv[0][0] * t[0] + Minv[0][1] * t[1], Minv[1][0] * t[0] + Minv[1][1] * t[1])
        assert (I2, t) in iid_trans and (I2, tprime) in iid_trans, (M, t, tprime)
        assert compose((I2, t), (M, (0, 0))) == (M, t)
        assert compose((M, (0, 0)), (I2, tprime)) == (M, t)
        decomp += 1
    for gd in d4_only:
        for gt in trans_only:
            order1.add(compose(gt, gd))  # T_t after M
            order2.add(compose(gd, gt))  # M after T_t
    assert order1 == ood and order2 == ood

    # independent vs repository task module
    src_ok = False
    try:
        from src.tasks_geometry import D4_MATS, get_transform_classes, feasible_cells
        src_mats = [tuple(tuple(int(x) for x in row) for row in D4_MATS[i]) for i in range(8)]
        cls = get_transform_classes()
        src_d4 = {(src_mats[c.d4], (c.dr, c.dc)) for c in cls["iid_d4_only"]}
        src_trans = {(src_mats[c.d4], (c.dr, c.dc)) for c in cls["iid_translation"]}
        src_ood = {(src_mats[c.d4], (c.dr, c.dc)) for c in cls["ood"]}
        assert src_d4 == iid_d4 and src_trans == iid_trans and src_ood == ood
        assert len(cls["iid"]) == 35
        src_ok = True
    except Exception:
        src_ok = False

    return (
        f"648 in-box transforms + {ext_checked} extended t in [-8,8]^2 formula checks (nonnegative, zero outside box); "
        f"classes d4={len(iid_d4)}, trans={len(iid_trans)}, mixed={len(ood)}; "
        f"all 231 classes have a non-collinear feasible triple; {seen_comp} seen-class compositions closed (discard id/<9; {left_box} left box -> 0 feasible); "
        f"{decomp} OOD classes have both decompositions (order sets=196); explicit 80/28/52 translation split; source match={src_ok}"
    )


def main():
    print(f"Theory checker | {len(CHECKS)} checks | root={REPO_ROOT}")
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
