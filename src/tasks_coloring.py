"""Synthetic 6-node graph 3-coloring task with a deterministic DFS CoT oracle.

Prompt: BOS, 15 edge bits (0/1 in lexicographic edge order), QUERY_MARK.
Direct target: 6 color tokens (colors 0,1,2).
CoT target: alternating TRY(v,c) / CHECK(ok|fail) tokens from a deterministic
degree-ordered backtracking DFS, then ANSWER_MARK, then 6 color tokens.

CoT budget protocol
-------------------
At inference with trace budget T (number of TRY/CHECK tokens):
  * If T == 0: append ANSWER_MARK (forced; counted as a token, no forward call)
    and generate 6 colors.
  * If T > 0: for steps 0..T-1, generate from {TRY tokens, ANSWER_MARK} on even
    steps and {CHECK_OK, CHECK_FAIL} on odd steps. If the model emits
    ANSWER_MARK, the trace ends early. If T trace tokens are reached without a
    marker, ANSWER_MARK is force-appended. Then 6 colors are generated.
The model is trained on full traces plus truncated oracle-trace prefixes
(prompt + trace[:k] + forced ANSWER_MARK -> colors) so forced markers are
in-distribution. CoT training samples include one full-trace example and one
truncated example per training graph.
"""

from __future__ import annotations

import random
from functools import lru_cache
from typing import Any, Iterable

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------
PAD = 0
BOS = 1
BIT0 = 2
BIT1 = 3
COLOR_BASE = 4          # colors 0,1,2 -> tokens 4,5,6
QUERY_MARK = 7
ANSWER_MARK = 8
CHECK_OK = 9
CHECK_FAIL = 10
TRY_BASE = 11           # TRY(v,c) = 11 + v*3 + c, 18 tokens -> 11..28
VOCAB_SIZE = 29

COLOR_IDS = tuple(range(COLOR_BASE, COLOR_BASE + 3))
TRY_IDS = tuple(range(TRY_BASE, TRY_BASE + 18))
CHECK_IDS = (CHECK_OK, CHECK_FAIL)
TRACE_EVEN_ALLOWED = tuple(TRY_IDS) + (ANSWER_MARK,)
TRACE_ODD_ALLOWED = CHECK_IDS

N_NODES = 6
N_COLORS = 3
N_EDGES = 15
EDGES: tuple[tuple[int, int], ...] = tuple((i, j) for i in range(N_NODES) for j in range(i + 1, N_NODES))
PROMPT_LEN = 1 + N_EDGES + 1  # BOS + 15 bits + QUERY_MARK = 17
MAX_SEQ_LEN = 96              # prompt(17) + max budget(64) + marker + 6 colors = 88


def try_token(vertex: int, color: int) -> int:
    return TRY_BASE + vertex * N_COLORS + color


def decode_try_token(token: int) -> tuple[int, int] | None:
    if TRY_BASE <= token < TRY_BASE + 18:
        idx = token - TRY_BASE
        return idx // 3, idx % 3
    return None


# ---------------------------------------------------------------------------
# Graph utilities
# ---------------------------------------------------------------------------
def mask_to_adj(mask: int) -> list[int]:
    adj = [0] * N_NODES
    for k, (i, j) in enumerate(EDGES):
        if (mask >> k) & 1:
            adj[i] |= 1 << j
            adj[j] |= 1 << i
    return adj


def mask_to_edge_bits(mask: int) -> np.ndarray:
    return np.asarray([(mask >> k) & 1 for k in range(N_EDGES)], dtype=np.bool_)


def has_edge(mask: int, i: int, j: int) -> bool:
    if i > j:
        i, j = j, i
    return bool((mask >> EDGES.index((i, j))) & 1)


def is_bipartite(mask: int) -> bool:
    adj = mask_to_adj(mask)
    colors = [-1] * N_NODES
    for s in range(N_NODES):
        if colors[s] != -1:
            continue
        colors[s] = 0
        stack = [s]
        while stack:
            v = stack.pop()
            nb = adj[v]
            while nb:
                lsb = nb & -nb
                u = lsb.bit_length() - 1
                nb ^= lsb
                if colors[u] == -1:
                    colors[u] = 1 - colors[v]
                    stack.append(u)
                elif colors[u] == colors[v]:
                    return False
    return True


def enumerate_valid_colorings(mask: int) -> list[tuple[int, int, int, int, int, int]]:
    adj = mask_to_adj(mask)
    colors = [-1] * N_NODES
    out: list[tuple[int, ...]] = []

    def rec(v: int) -> None:
        if v == N_NODES:
            out.append(tuple(colors))
            return
        for c in range(N_COLORS):
            nb = adj[v] & ((1 << v) - 1)
            ok = True
            while nb:
                lsb = nb & -nb
                u = lsb.bit_length() - 1
                nb ^= lsb
                if colors[u] == c:
                    ok = False
                    break
            if ok:
                colors[v] = c
                rec(v + 1)
        colors[v] = -1

    rec(0)
    return out  # type: ignore[return-value]


def canonical_coloring(coloring: Iterable[int]) -> tuple[int, ...]:
    """Canonicalize under color permutation by order of first appearance."""
    mapping: dict[int, int] = {}
    out: list[int] = []
    for c in coloring:
        c = int(c)
        if c not in mapping:
            mapping[c] = len(mapping)
        out.append(mapping[c])
    return tuple(out)


def validity_and_violations(edge_bits: np.ndarray, colorings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized validity and violated-edge bits.

    edge_bits: bool array (..., 15); colorings: int array (..., 6).
    Returns (valid bool array (...), violations bool array (..., 15)).
    """
    edge_bits = np.asarray(edge_bits, dtype=np.bool_)
    colorings = np.asarray(colorings)
    violations = []
    for k, (i, j) in enumerate(EDGES):
        violations.append(edge_bits[..., k] & (colorings[..., i] == colorings[..., j]))
    if not violations:
        shape = colorings.shape[:-1]
        return np.ones(shape, dtype=np.bool_), np.zeros(shape + (0,), dtype=np.bool_)
    viol = np.stack(violations, axis=-1)
    valid = ~viol.any(axis=-1)
    return valid, viol


def is_valid_coloring(mask: int, coloring: Iterable[int]) -> bool:
    coloring = tuple(int(c) for c in coloring)
    if len(coloring) != N_NODES or any(c not in (0, 1, 2) for c in coloring):
        return False
    for k, (i, j) in enumerate(EDGES):
        if ((mask >> k) & 1) and coloring[i] == coloring[j]:
            return False
    return True


def oracle_vertex_order(adj: list[int]) -> list[int]:
    return sorted(range(N_NODES), key=lambda v: (-adj[v].bit_count(), v))


def oracle_trace_and_answer(mask: int) -> tuple[list[int], tuple[int, ...]]:
    """Deterministic degree-ordered DFS with TRY/CHECK trace tokens."""
    adj = mask_to_adj(mask)
    order = oracle_vertex_order(adj)
    colors = [-1] * N_NODES
    trace: list[int] = []
    answer: tuple[int, ...] | None = None

    def dfs(idx: int) -> bool:
        nonlocal answer
        if idx == N_NODES:
            answer = tuple(colors)
            return True
        v = order[idx]
        for c in range(N_COLORS):
            trace.append(try_token(v, c))
            ok = True
            for u in order[:idx]:
                if ((adj[v] >> u) & 1) and colors[u] == c:
                    ok = False
                    break
            trace.append(CHECK_OK if ok else CHECK_FAIL)
            if ok:
                colors[v] = c
                if dfs(idx + 1):
                    return True
                colors[v] = -1
        return False

    found = dfs(0)
    if not found or answer is None or not is_valid_coloring(mask, answer):
        raise RuntimeError(f"Oracle DFS failed on graph mask {mask}")
    return trace, answer


def _analyze_graph(mask: int, min_solutions: int, max_solutions: int, trace_max_len: int) -> dict[str, Any] | None:
    if is_bipartite(mask):
        return None
    colorings = enumerate_valid_colorings(mask)
    if not colorings:
        return None
    canon = sorted({canonical_coloring(c) for c in colorings})
    n_can = len(canon)
    if not (min_solutions <= n_can <= max_solutions):
        return None
    if len(colorings) != 6 * n_can:
        # Non-bipartite graphs must use all three colors in every proper
        # 3-coloring; skip any unexpected degenerate case.
        return None
    trace, answer = oracle_trace_and_answer(mask)
    if len(trace) > trace_max_len:
        return None
    return {
        "mask": int(mask),
        "canonical_solutions": canon,
        "canonical_count": int(n_can),
        "labeled_count": int(len(colorings)),
        "oracle_answer": answer,
        "trace_tokens": trace,
        "trace_len": len(trace),
    }


@lru_cache(maxsize=4)
def build_coloring_pool(
    min_solutions: int = 2,
    max_solutions: int = 12,
    trace_max_len: int = 40,
) -> tuple[dict[str, Any], ...]:
    """Enumerate all 2^15 graphs and retain eligible ones (unique graph masks)."""
    pool = []
    for mask in range(1 << N_EDGES):
        rec = _analyze_graph(mask, int(min_solutions), int(max_solutions), int(trace_max_len))
        if rec is not None:
            pool.append(rec)
    return tuple(pool)


def _pool_meta(pool: Iterable[dict[str, Any]]) -> dict[str, Any]:
    pool = list(pool)
    canon_hist: dict[str, int] = {}
    trace_lens = []
    for rec in pool:
        k = str(rec["canonical_count"])
        canon_hist[k] = canon_hist.get(k, 0) + 1
        trace_lens.append(rec["trace_len"])
    return {
        "eligible_pool_size": len(pool),
        "canonical_count_histogram": dict(sorted(canon_hist.items(), key=lambda kv: int(kv[0]))),
        "trace_len_min": int(min(trace_lens)) if trace_lens else None,
        "trace_len_max": int(max(trace_lens)) if trace_lens else None,
        "trace_len_mean": float(np.mean(trace_lens)) if trace_lens else None,
    }


def split_coloring_dataset(pool: list[dict[str, Any]] | tuple[dict[str, Any], ...], train_size: int, val_size: int, test_size: int, seed: int) -> dict[str, Any]:
    """Disjoint seeded split of eligible unique graphs into train/val/test."""
    n_total = int(train_size) + int(val_size) + int(test_size)
    if n_total > len(pool):
        raise ValueError(f"Requested {n_total} graphs but eligible pool has {len(pool)}")
    rng = random.Random(int(seed))
    idx = list(range(len(pool)))
    rng.shuffle(idx)
    train = [pool[i] for i in idx[:train_size]]
    val = [pool[i] for i in idx[train_size : train_size + val_size]]
    test = [pool[i] for i in idx[train_size + val_size : n_total]]
    masks = [set(r["mask"] for r in part) for part in (train, val, test)]
    assert not (masks[0] & masks[1]) and not (masks[0] & masks[2]) and not (masks[1] & masks[2])
    meta = _pool_meta(pool)
    meta.update(
        {
            "sizes": {"train": len(train), "val": len(val), "test": len(test)},
            "split_canonical_histograms": {
                "train": _pool_meta(train)["canonical_count_histogram"],
                "val": _pool_meta(val)["canonical_count_histogram"],
                "test": _pool_meta(test)["canonical_count_histogram"],
            },
            "test_trace_len_min": _pool_meta(test)["trace_len_min"],
            "test_trace_len_max": _pool_meta(test)["trace_len_max"],
        }
    )
    return {"train": train, "val": val, "test": test, "meta": meta}


def build_coloring_datasets(cfg: dict[str, Any], seed: int) -> dict[str, Any]:
    ccfg = cfg["coloring"]
    pool = build_coloring_pool(
        int(ccfg.get("min_canonical_solutions", 2)),
        int(ccfg.get("max_canonical_solutions", 12)),
        int(ccfg.get("trace_max_len", 40)),
    )
    data = split_coloring_dataset(
        pool,
        int(ccfg["train_size"]),
        int(ccfg["val_size"]),
        int(ccfg["test_size"]),
        int(seed) + 22000,
    )
    data["meta"]["eligible_pool_before_seed_split"] = len(pool)
    return data


# ---------------------------------------------------------------------------
# Encoding and training samples
# ---------------------------------------------------------------------------
def mask_to_prompt(mask: int) -> list[int]:
    bits = [BIT1 if ((mask >> k) & 1) else BIT0 for k in range(N_EDGES)]
    return [BOS] + bits + [QUERY_MARK]


def answer_to_tokens(answer: Iterable[int]) -> list[int]:
    return [COLOR_BASE + int(c) for c in answer]


def tokens_to_answer(tokens: Iterable[int]) -> tuple[int, ...]:
    return tuple(int(t) - COLOR_BASE for t in tokens)


def _causal_sample(prompt: list[int], target: list[int], loss_start: int | None = None) -> tuple[list[int], list[int]]:
    """Build (input_ids, labels) for next-token prediction.

    Loss applies to target positions starting at target index ``loss_start``
    (default: all target positions). Earlier target tokens after the prompt
    (if any) are context-only, e.g. a truncated trace followed by a forced
    ANSWER_MARK.
    """
    if loss_start is None:
        loss_start = 0
    full = prompt + target
    input_ids = full[:-1]
    # logits index i predicts full[i+1]. Target token j sits at full index len(prompt)+j
    # and is predicted by logits index len(prompt)+j-1.
    labels = [-100] * len(input_ids)
    for j in range(loss_start, len(target)):
        labels[len(prompt) + j - 1] = target[j]
    assert len(input_ids) == len(labels)
    return input_ids, labels


def direct_training_samples(examples: list[dict[str, Any]]) -> list[tuple[list[int], list[int]]]:
    samples = []
    for ex in examples:
        prompt = mask_to_prompt(ex["mask"])
        target = answer_to_tokens(ex["oracle_answer"])
        samples.append(_causal_sample(prompt, target))
    return samples


def cot_training_samples(
    examples: list[dict[str, Any]],
    budgets: Iterable[int],
    seed: int,
    truncation_fraction: float = 0.5,
) -> list[tuple[list[int], list[int]]]:
    """Full-trace samples plus truncated-prefix samples.

    For every graph: one full sample (loss on trace + marker + colors) and,
    with probability ``truncation_fraction``, one extra truncated sample
    (prompt + trace[:k] + forced ANSWER_MARK -> colors), where k is chosen
    from the configured budgets strictly smaller than len(trace). Truncated
    samples put ANSWER_MARK in the context and compute loss only on the colors.
    """
    rng = random.Random(int(seed))
    budgets = sorted({int(b) for b in budgets if int(b) >= 0})
    samples: list[tuple[list[int], list[int]]] = []
    for ex in examples:
        prompt = mask_to_prompt(ex["mask"])
        trace = list(ex["trace_tokens"])
        colors = answer_to_tokens(ex["oracle_answer"])
        full_target = trace + [ANSWER_MARK] + colors
        samples.append(_causal_sample(prompt, full_target))
        cutoffs = [b for b in budgets if b < len(trace)]
        if cutoffs and rng.random() < truncation_fraction:
            k = rng.choice(cutoffs)
            prefix_context = trace[:k] + [ANSWER_MARK]
            samples.append(_causal_sample(prompt, prefix_context + colors, loss_start=len(prefix_context)))
    return samples


# ---------------------------------------------------------------------------
# Constrained generation
# ---------------------------------------------------------------------------
def _make_torch_generator(seed: int | None) -> torch.Generator:
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed if seed is not None else 0) % (2**63 - 1))
    return gen


def _choose_tokens(
    logits: torch.Tensor,
    allowed: tuple[int, ...] | list[int],
    temperature: float,
    generator: torch.Generator | None,
) -> torch.Tensor:
    masked = torch.full_like(logits, float("-inf"))
    allowed_t = torch.as_tensor(list(allowed), dtype=torch.long, device=logits.device)
    masked[:, allowed_t] = logits[:, allowed_t]
    if temperature <= 0.0:
        return masked.argmax(dim=-1)
    probs = torch.softmax(masked / float(temperature), dim=-1)
    # Sample on CPU so results are reproducible across CPU/CUDA execution.
    sampled = torch.multinomial(probs.detach().float().cpu(), num_samples=1, generator=generator).squeeze(1)
    return sampled.to(device=logits.device, dtype=torch.long)


@torch.no_grad()
def generate_coloring_direct(
    model,
    prompts: np.ndarray | torch.Tensor,
    batch_size: int = 512,
    device: torch.device | str = "cpu",
    temperature: float = 0.0,
    seed: int | None = None,
) -> dict[str, Any]:
    """Direct decoding: 6 color tokens, no reasoning trace."""
    from .flops import forward_flops

    device = torch.device(device)
    model = model.to(device)
    model.eval()
    prompts_t = torch.as_tensor(prompts, dtype=torch.long)
    N, P = prompts_t.shape
    if P != PROMPT_LEN:
        raise ValueError(f"Expected prompt length {PROMPT_LEN}, got {P}")
    gen = _make_torch_generator(seed) if temperature > 0.0 else None
    spec = model.spec
    blocks = model.num_blocks
    per_example_flops = float(sum(forward_flops(P + j, blocks, spec) for j in range(N_NODES)))

    answers = np.zeros((N, N_NODES), dtype=np.int64)
    for start in range(0, N, batch_size):
        seq = prompts_t[start : start + batch_size].to(device)
        rows = seq.shape[0]
        cols: list[torch.Tensor] = []
        for _ in range(N_NODES):
            logits = model(seq)[:, -1, :]
            nxt = _choose_tokens(logits, COLOR_IDS, temperature, gen)
            seq = torch.cat([seq, nxt[:, None]], dim=1)
            cols.append(nxt)
        color_tokens = torch.stack(cols, dim=1)
        answers[start : start + rows] = (color_tokens - COLOR_BASE).cpu().numpy().astype(np.int64)
    return {
        "answers": answers,
        "trace_tokens": None,
        "trace_len": np.zeros(N, dtype=np.int64),
        "marker_emitted": np.zeros(N, dtype=bool),
        "forced_marker": np.zeros(N, dtype=bool),
        "flops": np.full(N, per_example_flops, dtype=np.float64),
    }


def _pad_sequences(seqs: list[list[int]], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    lengths = [len(s) for s in seqs]
    maxlen = max(lengths)
    ids = torch.full((len(seqs), maxlen), PAD, dtype=torch.long, device=device)
    attn = torch.zeros((len(seqs), maxlen), dtype=torch.long, device=device)
    for i, row in enumerate(seqs):
        ids[i, : len(row)] = torch.as_tensor(row, dtype=torch.long, device=device)
        attn[i, : len(row)] = 1
    return ids, attn, lengths


@torch.no_grad()
def generate_coloring_cot(
    model,
    prompts: np.ndarray | torch.Tensor,
    budget: int,
    batch_size: int = 256,
    device: torch.device | str = "cpu",
    temperature: float = 0.0,
    seed: int | None = None,
) -> dict[str, Any]:
    """CoT decoding under an explicit trace budget (see module docstring)."""
    from .flops import forward_flops

    device = torch.device(device)
    model = model.to(device)
    model.eval()
    prompts_t = torch.as_tensor(prompts, dtype=torch.long)
    N, P = prompts_t.shape
    if P != PROMPT_LEN:
        raise ValueError(f"Expected prompt length {PROMPT_LEN}, got {P}")
    budget = int(budget)
    if budget < 0:
        raise ValueError("budget must be >= 0")
    gen = _make_torch_generator(seed) if temperature > 0.0 else None
    spec = model.spec
    blocks = model.num_blocks

    answers = np.zeros((N, N_NODES), dtype=np.int64)
    trace_tokens: list[list[int]] = [[] for _ in range(N)]
    trace_len = np.zeros(N, dtype=np.int64)
    marker_emitted = np.zeros(N, dtype=bool)
    forced_marker = np.zeros(N, dtype=bool)
    flops = np.zeros(N, dtype=np.float64)

    for start in range(0, N, batch_size):
        prompt_batch = prompts_t[start : start + batch_size].to(device)
        B = prompt_batch.shape[0]
        prefix_lists: list[list[int] | None] = [None] * B
        row_trace: list[list[int]] = [[] for _ in range(B)]
        row_marker = np.zeros(B, dtype=bool)
        row_forced = np.zeros(B, dtype=bool)
        row_trace_len = np.zeros(B, dtype=np.int64)
        row_flops = np.zeros(B, dtype=np.float64)

        if budget > 0:
            active_seqs = prompt_batch.clone()  # (A, P + step)
            active_idx = torch.arange(B, dtype=torch.long, device=device)
            step = 0
            while active_idx.numel() > 0 and step < budget:
                cur_len = P + step
                logits = model(active_seqs)[:, -1, :]
                allowed = TRACE_EVEN_ALLOWED if step % 2 == 0 else TRACE_ODD_ALLOWED
                nxt = _choose_tokens(logits, allowed, temperature, gen)
                row_flops[active_idx.detach().cpu().numpy()] += forward_flops(cur_len, blocks, spec)
                is_marker = nxt == ANSWER_MARK
                active_seqs = torch.cat([active_seqs, nxt[:, None]], dim=1)
                if bool(is_marker.any()):
                    # Finalize rows that emitted ANSWER_MARK at this step.
                    marker_positions = torch.nonzero(is_marker, as_tuple=False).squeeze(1)
                    for pos_t in marker_positions:
                        pos = int(pos_t.item())
                        row = int(active_idx[pos].item())
                        row_marker[row] = True
                        row_trace_len[row] = step
                        row_trace[row] = [int(t) for t in active_seqs[pos, P:-1].detach().cpu().tolist()]
                        prefix_lists[row] = [int(t) for t in active_seqs[pos].detach().cpu().tolist()]
                    keep = ~is_marker
                    active_idx = active_idx[keep]
                    active_seqs = active_seqs[keep]
                step += 1
            if active_idx.numel() > 0:
                marker_col = torch.full((active_idx.numel(), 1), ANSWER_MARK, dtype=torch.long, device=device)
                active_seqs = torch.cat([active_seqs, marker_col], dim=1)
                for pos, row_t in enumerate(active_idx.detach().cpu().tolist()):
                    row = int(row_t)
                    row_forced[row] = True
                    row_trace_len[row] = budget
                    tokens = [int(t) for t in active_seqs[pos].detach().cpu().tolist()]
                    prefix_lists[row] = tokens
                    row_trace[row] = tokens[P:-1]
        else:
            for i in range(B):
                tokens = [int(t) for t in prompt_batch[i].detach().cpu().tolist()] + [ANSWER_MARK]
                prefix_lists[i] = tokens
                row_forced[i] = True
                row_trace_len[i] = 0

        assert all(p is not None for p in prefix_lists)
        seqs: list[list[int]] = [list(p) for p in prefix_lists]  # type: ignore[arg-type]

        # Answer phase: 6 color tokens, no KV cache.
        for _ in range(N_NODES):
            ids, attn, lengths = _pad_sequences(seqs, device)
            hidden_logits = model(ids, attention_mask=attn)
            row_index = torch.arange(B, dtype=torch.long, device=device)
            len_t = torch.as_tensor(lengths, dtype=torch.long, device=device)
            logits = hidden_logits[row_index, len_t - 1, :]
            for i, L in enumerate(lengths):
                row_flops[i] += forward_flops(int(L), blocks, spec)
            nxt = _choose_tokens(logits, COLOR_IDS, temperature, gen)
            nxt_list = nxt.detach().cpu().tolist()
            for i, tok in enumerate(nxt_list):
                seqs[i].append(int(tok))

        for i in range(B):
            row = start + i
            answers[row] = [int(t) - COLOR_BASE for t in seqs[i][-N_NODES:]]
            trace_tokens[row] = row_trace[i]
            trace_len[row] = row_trace_len[i]
            marker_emitted[row] = row_marker[i]
            forced_marker[row] = row_forced[i]
            flops[row] = row_flops[i]

    max_generated_context = P + budget + 1 + N_NODES - 1
    if max_generated_context > spec.max_seq_len:
        raise ValueError(
            f"budget {budget} needs context length {max_generated_context} > max_seq_len {spec.max_seq_len}"
        )
    return {
        "answers": answers,
        "trace_tokens": trace_tokens,
        "trace_len": trace_len,
        "marker_emitted": marker_emitted,
        "forced_marker": forced_marker,
        "flops": flops,
    }


def evaluate_colorings(examples: list[dict[str, Any]], colorings: np.ndarray) -> dict[str, Any]:
    """Validity rate for (N, 6) color arrays against example masks."""
    masks = [ex["mask"] for ex in examples]
    edges = np.stack([mask_to_edge_bits(m) for m in masks], axis=0) if masks else np.zeros((0, N_EDGES), dtype=np.bool_)
    valid, violations = validity_and_violations(edges, colorings)
    return {
        "n": int(len(examples)),
        "valid_rate": float(valid.mean()) if len(examples) else float("nan"),
        "n_valid": int(valid.sum()),
        "mean_violated_edges": float(violations.sum(axis=-1).mean()) if len(examples) else float("nan"),
        "valid": valid,
        "violations": violations,
    }
