"""D4 word-reduction task: group, vocabulary, deterministic data, causal samples.

Conventions
-----------
* D4 is the dihedral group of order 8 from root ``src/tasks_geometry.py``
  (``D4_MATS`` / ``D4_DECOMP``), acting on 2-D column vectors by matrix
  multiplication: element ``i`` has matrix ``D4_MATS[i]``.
* Element index 0 is the identity.  ``compose(a, b)`` means "apply b, then a",
  i.e. matrix product ``M[a] @ M[b]`` (table ``D4_MUL[a][b]``).
* A word ``[g_1, ..., g_L]`` means: apply ``g_1``, then ``g_2``, ..., then
  ``g_L``.  With ``x_0 = identity`` and ``x_t = compose(g_t, x_{t-1})``, the
  matrix path is ``X_0 = I``, ``X_t = D4_MATS[g_t] @ X_{t-1}`` and the answer
  is ``x_L`` (matrix ``D4_MATS[g_L] @ ... @ D4_MATS[g_1]``).  The group is
  non-abelian, so order matters: word ``[1, 4]`` -> 7, word ``[4, 1]`` -> 6.
* Vocabulary (size 13):
    PAD=0, BOS=1, WORD=2, QUERY=3, ELEM_BASE=4 (tokens 4..11 = ELEM 0..7),
    ANSWER_MARK=12.
  Group element ``v`` (0..7) is token ``4 + v``; the same 8 ELEM tokens are
  used as generator symbols in the prompt and as output group elements.
* Prompt (length 3 + L): ``BOS WORD ELEM(g_1) ... ELEM(g_L) QUERY``.
* Direct target: ``[ELEM(x_L)]``.
* CoT target: ``[ELEM(x_1), ..., ELEM(x_{L-1}), ANSWER_MARK, ELEM(x_L)]``.

Data split design (documented feasibility deviation)
----------------------------------------------------
The requested "train L uniform in {1,2,3,4}, 3000 unique words" together with
"IID test 1500 unique words from L1..4 disjoint from train" is infeasible for
L=1 and L=2: the L<=4 universe has only 8 words of length 1 and 64 of length 2
(8 + 64 + 512 + 4096 = 4680 total).  Chosen feasible deterministic partition:
  * all words of length 1..3 are split 50/50 between train and IID test
    (train 4/32/256, IID test 4/32/256),
  * train is filled to 3000 with 2708 length-4 words; IID test is filled to
    1500 with 1208 length-4 words; 180 length-4 words are unused.
Length counts are therefore skewed toward L=4; per-L and macro-by-L accuracies
are reported alongside overall (micro) accuracy.  OOD_MID (L=5: 750, L=6: 750)
and OOD_LONG (L=7: 750, L=8: 750) are exactly balanced and disjoint by
construction (different word lengths).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import random
import sys
from pathlib import Path
from typing import Any, Iterable

# Make root ``src.tasks_geometry`` importable regardless of cwd.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.tasks_geometry import D4_DECOMP as _SRC_D4_DECOMP  # noqa: E402
from src.tasks_geometry import D4_MATS as _SRC_D4_MATS  # noqa: E402

from phase2.core.utils import ensure_dir, load_json, save_json  # noqa: E402

# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------
PAD = 0
BOS = 1
WORD = 2
QUERY = 3
ELEM_BASE = 4
ANSWER_MARK = 12
N_ELEMS = 8
ELEM_IDS: tuple[int, ...] = tuple(ELEM_BASE + v for v in range(N_ELEMS))
TRACE_ALLOWED: tuple[int, ...] = ELEM_IDS + (ANSWER_MARK,)
VOCAB_SIZE = 13
PROMPT_BASE_LEN = 3  # BOS WORD ... QUERY: prompt length is 3 + L
MAX_SEQ_LEN = 48
IGNORE_INDEX = -100

TOKEN_NAMES: dict[int, str] = {
    PAD: "PAD",
    BOS: "BOS",
    WORD: "WORD",
    QUERY: "QUERY",
    ANSWER_MARK: "ANSWER_MARK",
    **{ELEM_BASE + v: f"ELEM({v})" for v in range(N_ELEMS)},
}

DATA_SEED = 20261226
DEFAULT_TRAIN_SIZE = 3000
DEFAULT_IID_SIZE = 1500
DEFAULT_OOD_MID_SIZE = 1500
DEFAULT_OOD_LONG_SIZE = 1500
COT_CUTOFF_BUDGETS: tuple[int, ...] = (0, 1, 2, 4)

N_LE4_TOTAL = sum(8**L for L in (1, 2, 3, 4))  # 4680

SPLIT_DESIGN_NOTE = (
    "Infeasible literal request: unique words of length 1 and 2 in the L<=4 universe number only "
    "8 and 64 (8+64+512+4096=4680), so train with L uniform over {1,2,3,4} and 3000 unique words, "
    "plus disjoint IID test 1500 from L1..4, cannot both have many L=1/L=2 words. Feasible split used: "
    "all L=1..3 words partitioned 50/50 train/IID (train 4/32/256; IID 4/32/256); train filled to 3000 "
    "with 2708 L=4 words; IID test filled to 1500 with 1208 L=4 words; 180 L=4 words unused. "
    "OOD_MID (750 L=5 + 750 L=6) and OOD_LONG (750 L=7 + 750 L=8) are exactly balanced and disjoint."
)


# ---------------------------------------------------------------------------
# D4 group from matrices (consistent with src/tasks_geometry.py)
# ---------------------------------------------------------------------------
Matrix = tuple[tuple[int, int], tuple[int, int]]

D4_MATS: tuple[Matrix, ...] = tuple(
    tuple(tuple(int(x) for x in row) for row in M) for M in _SRC_D4_MATS
)
D4_DECOMP: tuple[tuple[int, int], ...] = tuple((int(k), int(f)) for k, f in _SRC_D4_DECOMP)
DECOMP_TO_D4: dict[tuple[int, int], int] = {v: i for i, v in enumerate(D4_DECOMP)}


def mat_key(M: Iterable[Iterable[int]]) -> Matrix:
    rows = [tuple(int(x) for x in row) for row in M]
    if len(rows) != 2 or any(len(r) != 2 for r in rows):
        raise ValueError("D4 matrices must be 2x2")
    return (rows[0], rows[1])  # type: ignore[return-value]


def mat_mul(A: Matrix, B: Matrix) -> Matrix:
    return (
        (A[0][0] * B[0][0] + A[0][1] * B[1][0], A[0][0] * B[0][1] + A[0][1] * B[1][1]),
        (A[1][0] * B[0][0] + A[1][1] * B[1][0], A[1][0] * B[0][1] + A[1][1] * B[1][1]),
    )


def mat_apply(M: Matrix, p: tuple[int, int]) -> tuple[int, int]:
    x, y = p
    return (M[0][0] * x + M[0][1] * y, M[1][0] * x + M[1][1] * y)


IDENTITY = 0
IDENTITY_MAT: Matrix = ((1, 0), (0, 1))
if D4_MATS[IDENTITY] != IDENTITY_MAT:
    raise AssertionError("D4 element 0 is expected to be the identity matrix")

D4_INDEX_BY_MAT: dict[Matrix, int] = {mat_key(M): i for i, M in enumerate(D4_MATS)}
if len(D4_INDEX_BY_MAT) != 8:
    raise AssertionError("D4_MATS must contain 8 distinct matrices")

# D4_MUL[a][b] = index of M[a] @ M[b] = "apply b, then a".
D4_MUL: tuple[tuple[int, ...], ...] = tuple(
    tuple(D4_INDEX_BY_MAT[mat_key(mat_mul(D4_MATS[a], D4_MATS[b]))] for b in range(8)) for a in range(8)
)


def compose(g_after: int, x_before: int) -> int:
    """Group product ``g_after o x_before``: apply ``x_before`` first, then ``g_after``."""
    g_after, x_before = int(g_after), int(x_before)
    if not (0 <= g_after < 8 and 0 <= x_before < 8):
        raise ValueError(f"D4 element out of range: {g_after}, {x_before}")
    return D4_MUL[g_after][x_before]


mul = compose  # explicit alias: mul(a, b) = M[a] @ M[b]


def decomp_mul(a: int, b: int) -> int:
    """Product via D4_DECOMP g = R^k F^f: (ka,fa)*(kb,fb) = (ka + (-1)^fa kb, fa xor fb)."""
    ka, fa = D4_DECOMP[int(a)]
    kb, fb = D4_DECOMP[int(b)]
    k = (ka + (kb if fa == 0 else -kb)) % 4
    f = fa ^ fb
    return DECOMP_TO_D4[(k, f)]


def inverse_element(a: int) -> int:
    a = int(a)
    for b in range(8):
        if compose(a, b) == IDENTITY and compose(b, a) == IDENTITY:
            return b
    raise AssertionError(f"no inverse found for D4 element {a}")


def word_trajectory(word: Iterable[int]) -> list[int]:
    """Return ``[x_1, ..., x_L]`` with ``x_0 = identity`` and ``x_t = g_t o x_{t-1}``."""
    x = IDENTITY
    traj: list[int] = []
    for g in word:
        g = int(g)
        if not 0 <= g < 8:
            raise ValueError(f"D4 generator out of range: {g}")
        x = compose(g, x)
        traj.append(x)
    return traj


def word_matrix(word: Iterable[int]) -> Matrix:
    """Matrix path ``X_0 = I``, ``X_t = M[g_t] @ X_{t-1}``; returns ``X_L``."""
    X = IDENTITY_MAT
    for g in word:
        g = int(g)
        if not 0 <= g < 8:
            raise ValueError(f"D4 generator out of range: {g}")
        X = mat_mul(D4_MATS[g], X)
    return X


def oracle_answer(word: Iterable[int]) -> int:
    traj = word_trajectory(word)
    if not traj:
        raise ValueError("word must be non-empty")
    return traj[-1]


def verify_d4_axioms() -> dict[str, Any]:
    """Exhaustive checks: closure, associativity (8^3), identity, inverses, matrix/decomp consistency.

    Raises AssertionError on any failure; returns a summary report for metadata.
    """
    # Matrix closure / distinctness.
    mats_in_table = {mat_key(M): i for i, M in enumerate(D4_MATS)}
    if len(mats_in_table) != 8:
        raise AssertionError("D4_MATS are not 8 distinct matrices")

    # D4_DECOMP consistency: M(R^k F^f) == D4_MATS[i] (note M(g) = R^k @ F^f).
    R = D4_MATS[1]
    F = D4_MATS[4]
    for i in range(8):
        k, f = D4_DECOMP[i]
        M = IDENTITY_MAT
        for _ in range(k % 4):
            M = mat_mul(R, M)
        if f:
            M = mat_mul(M, F)
        if mat_key(M) != mat_key(D4_MATS[i]):
            raise AssertionError(f"D4_DECOMP[{i}]={(k, f)} does not match R^k F^f matrix")

    closure_ok = 0
    for a in range(8):
        for b in range(8):
            prod = mat_mul(D4_MATS[a], D4_MATS[b])
            if mat_key(prod) not in D4_INDEX_BY_MAT:
                raise AssertionError(f"D4 not closed: M[{a}] @ M[{b}] = {prod}")
            if D4_MUL[a][b] != D4_INDEX_BY_MAT[mat_key(prod)]:
                raise AssertionError("D4_MUL disagrees with matrix product")
            if decomp_mul(a, b) != D4_MUL[a][b]:
                raise AssertionError(f"D4_DECOMP product formula disagrees at ({a},{b})")
            closure_ok += 1

    assoc_checked = 0
    for a in range(8):
        for b in range(8):
            for c in range(8):
                lhs = compose(compose(a, b), c)
                rhs = compose(a, compose(b, c))
                if lhs != rhs:
                    raise AssertionError(f"associativity failed at ({a},{b},{c})")
                lhs_m = mat_mul(mat_mul(D4_MATS[a], D4_MATS[b]), D4_MATS[c])
                rhs_m = mat_mul(D4_MATS[a], mat_mul(D4_MATS[b], D4_MATS[c]))
                if mat_key(lhs_m) != mat_key(rhs_m):
                    raise AssertionError("matrix associativity failed")
                assoc_checked += 1

    for a in range(8):
        if compose(IDENTITY, a) != a or compose(a, IDENTITY) != a:
            raise AssertionError(f"identity failed for element {a}")
        inv = inverse_element(a)
        # unique inverse
        all_inv = [b for b in range(8) if compose(a, b) == IDENTITY and compose(b, a) == IDENTITY]
        if all_inv != [inv]:
            raise AssertionError(f"inverse not unique for element {a}: {all_inv}")

    # Matrix-path word check: every 2-letter word [b, a] gives M[a] @ M[b].
    for b in range(8):
        for a in range(8):
            w = (b, a)
            if word_trajectory(w)[-1] != compose(a, b):
                raise AssertionError("word trajectory mismatch")
            if mat_key(word_matrix(w)) != mat_key(mat_mul(D4_MATS[a], D4_MATS[b])):
                raise AssertionError("word matrix mismatch")

    return {
        "n_elements": 8,
        "distinct_matrices": 8,
        "closure_pairs_checked": closure_ok,
        "associativity_triples_checked": assoc_checked,
        "associativity_failures": 0,
        "identity_ok": True,
        "inverses_ok": True,
        "decomp_formula_checked_pairs": 64,
        "decomp_formula_failures": 0,
        "noncommuting_example": {"word_[1,4]": oracle_answer([1, 4]), "word_[4,1]": oracle_answer([4, 1])},
        "multiplication_table": [[int(x) for x in row] for row in D4_MUL],
        "inverse_table": [inverse_element(a) for a in range(8)],
    }


# ---------------------------------------------------------------------------
# Tokens, examples, causal samples
# ---------------------------------------------------------------------------
def elem_token(v: int) -> int:
    v = int(v)
    if not 0 <= v < N_ELEMS:
        raise ValueError(f"element out of range: {v}")
    return ELEM_BASE + v


def decode_elem_token(token: int) -> int | None:
    token = int(token)
    if ELEM_BASE <= token < ELEM_BASE + N_ELEMS:
        return token - ELEM_BASE
    return None


def token_label(token: int) -> str:
    token = int(token)
    return TOKEN_NAMES.get(token, f"TOKEN({token})")


def encode_prompt(word: Iterable[int]) -> list[int]:
    word = [int(g) for g in word]
    if len(word) < 1:
        raise ValueError("word must have length >= 1")
    if any(not 0 <= g < N_ELEMS for g in word):
        raise ValueError(f"generator out of range in word {word}")
    return [BOS, WORD] + [elem_token(g) for g in word] + [QUERY]


def direct_target_tokens(word: Iterable[int]) -> list[int]:
    traj = word_trajectory(word)
    return [elem_token(traj[-1])]


def cot_target_tokens(word: Iterable[int]) -> list[int]:
    traj = word_trajectory(word)
    return [elem_token(v) for v in traj[:-1]] + [ANSWER_MARK, elem_token(traj[-1])]


def make_example(word: Iterable[int], *, split: str | None = None, index: int | None = None) -> dict[str, Any]:
    word = tuple(int(g) for g in word)
    if len(word) < 1:
        raise ValueError("word must have length >= 1")
    L = len(word)
    if L + PROMPT_BASE_LEN > MAX_SEQ_LEN:
        raise ValueError(f"word length {L} exceeds max_seq_len support")
    traj = word_trajectory(word)
    return {
        "word": list(word),
        "L": int(L),
        "k": int(L),  # alias for code/tests that use k for steps
        "split": split,
        "index": index,
        "prompt": encode_prompt(word),
        "trajectory": traj,  # [x_1, ..., x_L]
        "answer": int(traj[-1]),
        "answer_token": elem_token(traj[-1]),
        "direct_target": [elem_token(traj[-1])],
        "cot_target": [elem_token(v) for v in traj[:-1]] + [ANSWER_MARK, elem_token(traj[-1])],
    }


def make_causal_sample(
    prompt: list[int], target: list[int], loss_start: int = 0
) -> tuple[list[int], list[int]]:
    """Build ``(input_ids, labels)`` for next-token prediction.

    Loss is applied to target positions ``j >= loss_start``: the label at input
    position ``len(prompt) + j - 1`` is ``target[j]``.  Earlier target tokens
    (e.g. a truncated CoT prefix and forced ANSWER_MARK) are context-only and
    carry ``IGNORE_INDEX``.  ``loss_start=0`` -> full-target loss.
    """
    loss_start = int(loss_start)
    full = list(prompt) + list(target)
    input_ids = full[:-1]
    labels = [IGNORE_INDEX] * len(input_ids)
    base = len(prompt)
    for j in range(loss_start, len(target)):
        labels[base + j - 1] = int(target[j])
    if len(input_ids) != len(labels):
        raise AssertionError("input/label length mismatch")
    return input_ids, labels


def collate_samples(
    samples: list[tuple[list[int], list[int]]], pad_id: int = PAD
) -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:  # noqa: F821
    """Right-pad ``(input_ids, labels)`` pairs; padding is ignored in loss/attention."""
    import torch

    max_len = max(len(x) for x, _ in samples)
    B = len(samples)
    input_ids = torch.full((B, max_len), int(pad_id), dtype=torch.long)
    labels = torch.full((B, max_len), IGNORE_INDEX, dtype=torch.long)
    attention_mask = torch.zeros((B, max_len), dtype=torch.long)
    for i, (x, y) in enumerate(samples):
        if len(x) != len(y):
            raise ValueError("input/label length mismatch in sample")
        n = len(x)
        input_ids[i, :n] = torch.as_tensor(x, dtype=torch.long)
        labels[i, :n] = torch.as_tensor(y, dtype=torch.long)
        attention_mask[i, :n] = 1
    return input_ids, labels, attention_mask


def build_direct_samples(examples: list[dict[str, Any]]) -> dict[str, Any]:
    """One causal sample per example; loss on the single final ELEM target token."""
    samples: list[tuple[list[int], list[int]]] = []
    for ex in examples:
        prompt = list(ex["prompt"])
        target = list(ex["direct_target"])
        assert len(target) == 1
        input_ids, labels = make_causal_sample(prompt, target)
        # Final-token-only loss: exactly one supervised position, the last prompt token (QUERY).
        assert len(input_ids) == len(prompt) == PROMPT_BASE_LEN + int(ex["L"])
        assert labels[-1] == target[0] and all(v == IGNORE_INDEX for v in labels[:-1])
        samples.append((input_ids, labels))
    return {
        "samples": samples,
        "sample_L": [int(ex["L"]) for ex in examples],
        "sample_traj": [[int(v) for v in ex["trajectory"]] for ex in examples],
        "stats": {"n_examples": len(examples), "n_samples": len(samples)},
    }


def build_cot_samples(
    examples: list[dict[str, Any]],
    cutoff_budgets: Iterable[int] = COT_CUTOFF_BUDGETS,
    truncation_fraction: float = 0.5,
    seed: int = DATA_SEED + 409,
) -> dict[str, Any]:
    """Full-trace CoT samples plus truncated-prefix samples with forced ANSWER_MARK.

    Mirrors the Phase 2 pointer-chasing CoT protocol: for every example one full
    sample ``prompt + [ELEM(x_1)..ELEM(x_{L-1}), ANSWER_MARK, ELEM(x_L)]`` with
    loss on all target tokens.  With probability ``truncation_fraction`` one
    extra truncated sample ``prompt + trace[:c] + ANSWER_MARK -> ELEM(x_L)`` is
    added, where ``c`` is drawn uniformly from ``cutoff_budgets`` restricted to
    budgets strictly below ``L - 1`` (including 0).  Truncated prefix and forced
    marker are context-only; loss applies only to the final ELEM token.
    For L=1 (empty trace) there is no cutoff strictly below 0.
    """
    budgets = sorted({int(b) for b in cutoff_budgets if int(b) >= 0})
    rng = random.Random(int(seed))
    samples: list[tuple[list[int], list[int]]] = []
    sample_L: list[int] = []
    sample_kind: list[str] = []
    cutoff_hist: dict[str, int] = {}
    n_full = 0
    n_trunc = 0
    for ex in examples:
        prompt = list(ex["prompt"])
        L = int(ex["L"])
        traj = [int(v) for v in ex["trajectory"]]
        trace = [elem_token(v) for v in traj[:-1]]
        final_tok = elem_token(traj[-1])
        full_target = trace + [ANSWER_MARK, final_tok]
        assert full_target == list(ex["cot_target"])
        samples.append(make_causal_sample(prompt, full_target))
        sample_L.append(L)
        sample_kind.append("full")
        n_full += 1
        cutoffs = [b for b in budgets if b < L - 1]
        if cutoffs and rng.random() < float(truncation_fraction):
            c = int(rng.choice(cutoffs))
            prefix_ctx = trace[:c] + [ANSWER_MARK]
            samples.append(make_causal_sample(prompt, prefix_ctx + [final_tok], loss_start=len(prefix_ctx)))
            sample_L.append(L)
            sample_kind.append("truncated")
            n_trunc += 1
            cutoff_hist[str(c)] = cutoff_hist.get(str(c), 0) + 1
    return {
        "samples": samples,
        "sample_L": sample_L,
        "sample_traj": [[int(v) for v in ex["trajectory"]] for ex in examples],
        "sample_kind": sample_kind,
        "stats": {
            "n_examples": len(examples),
            "n_samples": len(samples),
            "n_full": n_full,
            "n_truncated": n_trunc,
            "truncation_fraction": float(truncation_fraction),
            "cutoff_budgets": budgets,
            "cutoff_histogram": dict(sorted(cutoff_hist.items(), key=lambda kv: int(kv[0]))),
        },
    }


# ---------------------------------------------------------------------------
# Deterministic datasets
# ---------------------------------------------------------------------------
def _int_to_word(n: int, L: int) -> tuple[int, ...]:
    n = int(n)
    L = int(L)
    if not 0 <= n < 8**L:
        raise ValueError(f"word index {n} out of range for L={L}")
    digits = [0] * L
    for i in range(L - 1, -1, -1):
        digits[i] = n % 8
        n //= 8
    return tuple(digits)


def _word_to_int(word: Iterable[int]) -> int:
    n = 0
    for g in word:
        n = n * 8 + int(g)
    return n


def _sample_words_of_length(L: int, n: int, rng: random.Random) -> list[tuple[int, ...]]:
    total = 8 ** int(L)
    if n > total:
        raise ValueError(f"requested {n} words of length {L}, only {total} exist")
    seen: set[int] = set()
    out: list[tuple[int, ...]] = []
    while len(out) < n:
        k = rng.randrange(total)
        if k in seen:
            continue
        seen.add(k)
        out.append(_int_to_word(k, L))
    return out


def _hist_L(examples: list[dict[str, Any]]) -> dict[str, int]:
    hist: dict[str, int] = {}
    for ex in examples:
        key = str(int(ex["L"]))
        hist[key] = hist.get(key, 0) + 1
    return dict(sorted(hist.items(), key=lambda kv: int(kv[0])))


def _words_hash(words: Iterable[Iterable[int]]) -> str:
    payload = json.dumps(sorted([list(map(int, w)) for w in words]), separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def build_d4_datasets(
    data_seed: int = DATA_SEED,
    train_size: int = DEFAULT_TRAIN_SIZE,
    iid_size: int = DEFAULT_IID_SIZE,
    ood_mid_size: int = DEFAULT_OOD_MID_SIZE,
    ood_long_size: int = DEFAULT_OOD_LONG_SIZE,
) -> dict[str, Any]:
    """Deterministically build train / IID / OOD_MID / OOD_LONG word splits."""
    data_seed = int(data_seed)
    train_size, iid_size = int(train_size), int(iid_size)
    ood_mid_size, ood_long_size = int(ood_mid_size), int(ood_long_size)
    if ood_mid_size % 2 != 0 or ood_long_size % 2 != 0:
        raise ValueError("OOD sizes must be even for 50/50 length balance")
    d4_report = verify_d4_axioms()

    # --- L=1..4 universe: 50/50 split of L<=3; fill train/IID with L=4 words. ---
    rng_part = random.Random(data_seed + 101)
    train_words: list[tuple[int, ...]] = []
    iid_words: list[tuple[int, ...]] = []
    for L in (1, 2, 3):
        words = list(itertools.product(range(8), repeat=L))
        rng_part.shuffle(words)
        half = len(words) // 2
        train_words.extend(words[:half])
        iid_words.extend(words[half:])
    short_train, short_iid = len(train_words), len(iid_words)
    n_train_4 = train_size - short_train
    n_iid_4 = iid_size - short_iid
    total_l4 = 8**4
    if n_train_4 < 0 or n_iid_4 < 0 or n_train_4 + n_iid_4 > total_l4:
        raise ValueError(
            f"infeasible split sizes for unique L<=4 words: train={train_size}, iid={iid_size}; "
            f"L<=3 already use {short_train} train / {short_iid} iid, need {n_train_4} + {n_iid_4} L=4 words "
            f"but only {total_l4} exist"
        )
    l4_words = list(itertools.product(range(8), repeat=4))
    rng_part.shuffle(l4_words)
    train_words.extend(l4_words[:n_train_4])
    iid_words.extend(l4_words[n_train_4 : n_train_4 + n_iid_4])
    unused_l4 = l4_words[n_train_4 + n_iid_4 :]
    random.Random(data_seed + 201).shuffle(train_words)
    random.Random(data_seed + 202).shuffle(iid_words)

    # --- OOD splits: balanced lengths, disjoint by construction (L=5..8). ---
    rng_mid = random.Random(data_seed + 203)
    ood_mid_words = _sample_words_of_length(5, ood_mid_size // 2, rng_mid) + _sample_words_of_length(
        6, ood_mid_size // 2, rng_mid
    )
    rng_mid.shuffle(ood_mid_words)
    rng_long = random.Random(data_seed + 204)
    ood_long_words = _sample_words_of_length(7, ood_long_size // 2, rng_long) + _sample_words_of_length(
        8, ood_long_size // 2, rng_long
    )
    rng_long.shuffle(ood_long_words)

    word_sets: dict[str, list[tuple[int, ...]]] = {
        "train": train_words,
        "iid": iid_words,
        "ood_mid": ood_mid_words,
        "ood_long": ood_long_words,
    }
    splits = {
        split: [make_example(w, split=split, index=i) for i, w in enumerate(words)]
        for split, words in word_sets.items()
    }

    # --- Uniqueness / overlap checks ---
    key_sets = {s: set(ws) for s, ws in word_sets.items()}
    within_duplicates = {s: len(ws) - len(key_sets[s]) for s, ws in word_sets.items()}
    if any(within_duplicates.values()):
        raise RuntimeError(f"duplicate words within a split: {within_duplicates}")
    order = ["train", "iid", "ood_mid", "ood_long"]
    overlap_counts = {
        f"{a}__{b}": len(key_sets[a] & key_sets[b]) for i, a in enumerate(order) for b in order[i + 1 :]
    }
    if any(overlap_counts.values()):
        raise RuntimeError(f"dataset overlap detected: {overlap_counts}")

    l_histograms = {s: _hist_L(exs) for s, exs in splits.items()}
    for s, hist in l_histograms.items():
        if sum(hist.values()) != len(splits[s]):
            raise AssertionError("L histogram mismatch")
    if l_histograms["ood_mid"].get("5") != ood_mid_size // 2 or l_histograms["ood_mid"].get("6") != ood_mid_size // 2:
        raise AssertionError("OOD_MID is not balanced across L=5,6")
    if l_histograms["ood_long"].get("7") != ood_long_size // 2 or l_histograms["ood_long"].get("8") != ood_long_size // 2:
        raise AssertionError("OOD_LONG is not balanced across L=7,8")

    unused_l1_l4: dict[str, int] = {}
    for L in (1, 2, 3, 4):
        unused_L = 8**L - sum(1 for w in train_words + iid_words if len(w) == L)
        unused_l1_l4[str(L)] = int(unused_L)
    if any(v < 0 for v in unused_l1_l4.values()):
        raise AssertionError("negative unused count")

    meta: dict[str, Any] = {
        "task": "d4_word_reduction",
        "group": "D4 (dihedral, order 8, from src/tasks_geometry.py D4_MATS/D4_DECOMP)",
        "convention": (
            "word [g1..gL]: x_0=identity, x_t = compose(g_t, x_{t-1}) = M[g_t] @ X_{t-1}; "
            "answer x_L; matrices act on column vectors (apply g1 first, then g2, ...)"
        ),
        "vocab": {
            "PAD": PAD, "BOS": BOS, "WORD": WORD, "QUERY": QUERY,
            "ELEM_BASE": ELEM_BASE, "ELEM_IDS": list(ELEM_IDS), "ANSWER_MARK": ANSWER_MARK, "VOCAB_SIZE": VOCAB_SIZE,
        },
        "max_seq_len": MAX_SEQ_LEN,
        "prompt_format": "BOS WORD ELEM(g1)...ELEM(gL) QUERY (length 3+L)",
        "direct_target_format": "[ELEM(x_L)]",
        "cot_target_format": "[ELEM(x_1)...ELEM(x_{L-1}), ANSWER_MARK, ELEM(x_L)]",
        "data_seed": data_seed,
        "rng_offsets": {"partition_iid_l1_l4": 101, "shuffle_train": 201, "shuffle_iid": 202, "ood_mid": 203, "ood_long": 204},
        "requested_sizes": {
            "train": train_size, "iid": iid_size, "ood_mid": ood_mid_size, "ood_long": ood_long_size,
        },
        "sizes": {s: len(exs) for s, exs in splits.items()},
        "L_histograms": l_histograms,
        "within_split_duplicates": within_duplicates,
        "overlap_counts": overlap_counts,
        "split_key": "word = tuple of generator element indices (g1..gL)",
        "split_key_sha256": {s: _words_hash(ws) for s, ws in word_sets.items()},
        "universe": {
            "words_by_L": {str(L): 8**L for L in range(1, 9)},
            "L1_L4_total": N_LE4_TOTAL,
            "L1_L4_used": len(train_words) + len(iid_words),
            "L1_L4_unused_by_L": unused_l1_l4,
            "L1_L4_unused_total": int(sum(unused_l1_l4.values())),
        },
        "split_design": {
            "feasible_balanced": False,
            "note": SPLIT_DESIGN_NOTE,
            "train_L_counts": {str(L): l_histograms["train"].get(str(L), 0) for L in (1, 2, 3, 4)},
            "iid_L_counts": {str(L): l_histograms["iid"].get(str(L), 0) for L in (1, 2, 3, 4)},
            "iid_overall_is_dominated_by_L4": True,
            "report_macro_by_L": True,
        },
        "d4_axioms": d4_report,
        "config_signature": {
            "data_seed": data_seed, "train_size": train_size, "iid_size": iid_size,
            "ood_mid_size": ood_mid_size, "ood_long_size": ood_long_size,
        },
    }
    return {"splits": splits, "meta": meta, "word_sets": word_sets}


def save_dataset(out_dir: str | Path, data: dict[str, Any]) -> Path:
    data_dir = ensure_dir(Path(out_dir) / "data")
    payload = {
        split: [list(map(int, ex["word"])) for ex in exs]
        for split, exs in data["splits"].items()
    }
    save_json(data_dir / "splits.json", payload)
    save_json(data_dir / "split_meta.json", data["meta"])
    return data_dir


def load_dataset(out_dir: str | Path) -> dict[str, Any]:
    data_dir = Path(out_dir) / "data"
    meta = load_json(data_dir / "split_meta.json")
    words = load_json(data_dir / "splits.json")
    word_sets = {s: [tuple(int(g) for g in w) for w in ws] for s, ws in words.items()}
    splits = {
        split: [make_example(w, split=split, index=i) for i, w in enumerate(ws)]
        for split, ws in word_sets.items()
    }
    return {"splits": splits, "meta": meta, "word_sets": word_sets}
