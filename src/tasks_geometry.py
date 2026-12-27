"""Synthetic 5x5 colored-point geometry analogy task.

Task: three panels A, B, C each contain three colored points (colors 0,1,2).
A hidden grid isometry g (D4 linear part + translation) maps A to B.  The model
must output D = g(C).  Panels are ordered by color.

Splits:
* IID: 50% D4-only transforms (non-identity rotation/reflection, t=0) and
  50% pure translations (identity linear part, non-zero t).
* OOD: held-out compositions (non-identity D4 linear part + non-zero t).
Only instances where A (hence B) is non-collinear are kept, which makes g the
unique isometry mapping the coloured points of A to B.  Transform classes with
fewer than 9 feasible cells are excluded so each class has many instances.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------
PAD = 0
BOS = 1
A_MARK = 2
B_MARK = 3
C_MARK = 4
QUERY_MARK = 5
ANSWER_MARK = 6
ROT_BASE = 7      # 4 tokens: 7..10 (rotation k in 0..3)
REFL_BASE = 11    # 2 tokens: 11..12 (reflection flag 0/1)
DR_BASE = 13      # 9 tokens: 13..21 (translation dr in -4..4, encoded dr+4)
DC_BASE = 22      # 9 tokens: 22..30 (translation dc in -4..4, encoded dc+4)
POINT_BASE = 31   # 3 colors * 25 cells = 75 tokens: 31..105
CELL_BASE = 106   # 25 answer cell tokens: 106..130
VOCAB_SIZE = 131

ROT_IDS = tuple(range(ROT_BASE, ROT_BASE + 4))
REFL_IDS = tuple(range(REFL_BASE, REFL_BASE + 2))
DR_IDS = tuple(range(DR_BASE, DR_BASE + 9))
DC_IDS = tuple(range(DC_BASE, DC_BASE + 9))
CELL_IDS = tuple(range(CELL_BASE, CELL_BASE + 25))
TRACE_ALLOWED = (ROT_IDS, REFL_IDS, DR_IDS, DC_IDS)

GRID = 5
N_CELLS = 25
N_COLORS = 3
N_POINTS = 3
PROMPT_LEN = 14           # BOS + 3*(marker+3 points) + QUERY_MARK
DIRECT_TARGET_LEN = 3     # three cell tokens (colors implied by position)
COT_TRACE_LEN = 4         # rot, refl, dr, dc
COT_TARGET_LEN = 4 + 1 + 3  # trace + ANSWER_MARK + three cell tokens
MAX_SEQ_LEN = 24          # prompt + CoT target = 22 tokens
MIN_FEASIBLE_CELLS = 9

# D4 matrices acting on (r-2, c-2) centred grid coordinates.
D4_MATS: tuple[tuple[tuple[int, int], tuple[int, int]], ...] = (
    ((1, 0), (0, 1)),    # 0: identity
    ((0, -1), (1, 0)),   # 1: rot 90
    ((-1, 0), (0, -1)),  # 2: rot 180
    ((0, 1), (-1, 0)),   # 3: rot 270
    ((1, 0), (0, -1)),   # 4: reflect horizontal
    ((-1, 0), (0, 1)),   # 5: reflect vertical
    ((0, 1), (1, 0)),    # 6: reflect main diagonal
    ((0, -1), (-1, 0)),  # 7: reflect anti-diagonal
)
# d4 index -> (rotation k in 0..3, reflection flag), using g = R^k * F^f
D4_DECOMP: tuple[tuple[int, int], ...] = (
    (0, 0), (1, 0), (2, 0), (3, 0), (0, 1), (2, 1), (1, 1), (3, 1)
)
DECOMP_TO_D4 = {v: i for i, v in enumerate(D4_DECOMP)}

Cell = tuple[int, int]
Panel = tuple[Cell, Cell, Cell]  # indexed by color


def cell_to_rc(cell: int) -> Cell:
    return (cell // GRID, cell % GRID)


def rc_to_cell(r: int, c: int) -> int:
    return r * GRID + c


def _is_non_collinear(pts: tuple[Cell, Cell, Cell]) -> bool:
    (r1, c1), (r2, c2), (r3, c3) = pts
    return (r2 - r1) * (c3 - c1) - (c2 - c1) * (r3 - r1) != 0


def apply_transform_cell(cell: Cell, d4: int, dr: int, dc: int) -> Cell:
    r, c = cell
    M = D4_MATS[d4]
    x, y = r - 2, c - 2
    x2 = M[0][0] * x + M[0][1] * y
    y2 = M[1][0] * x + M[1][1] * y
    return (x2 + 2 + dr, y2 + 2 + dc)


def apply_transform_panel(panel: Panel, d4: int, dr: int, dc: int) -> Panel:
    return tuple(apply_transform_cell(p, d4, dr, dc) for p in panel)  # type: ignore[return-value]


def in_grid(cell: Cell) -> bool:
    return 0 <= cell[0] < GRID and 0 <= cell[1] < GRID


@lru_cache(maxsize=None)
def feasible_cells(d4: int, dr: int, dc: int) -> tuple[Cell, ...]:
    """Cells p such that p and g(p) are both in-grid."""
    out = []
    for r in range(GRID):
        for c in range(GRID):
            q = apply_transform_cell((r, c), d4, dr, dc)
            if in_grid(q):
                out.append((r, c))
    return tuple(out)


def _has_noncollinear_triple(cells: tuple[Cell, ...]) -> bool:
    if len(cells) < 3:
        return False
    pts = cells
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            for k in range(j + 1, len(pts)):
                if _is_non_collinear((pts[i], pts[j], pts[k])):
                    return True
    return False


@dataclass(frozen=True)
class TransformClass:
    d4: int
    dr: int
    dc: int
    family: str  # "d4_only", "translation", "composition"

    @property
    def transform(self) -> tuple[int, int, int]:
        return (self.d4, self.dr, self.dc)

    @property
    def label(self) -> str:
        k, f = D4_DECOMP[self.d4]
        return f"rot{k*90}_refl{f}_t({self.dr},{self.dc})"


@lru_cache(maxsize=None)
def get_transform_classes() -> dict[str, tuple[TransformClass, ...]]:
    """Feasible, balanced transform classes for IID and OOD splits."""
    iid_d4 = [
        TransformClass(d, 0, 0, "d4_only")
        for d in range(1, 8)
        if len(feasible_cells(d, 0, 0)) >= MIN_FEASIBLE_CELLS
    ]
    iid_trans = [
        TransformClass(0, dr, dc, "translation")
        for dr in range(-4, 5)
        for dc in range(-4, 5)
        if not (dr == 0 and dc == 0)
        and len(feasible_cells(0, dr, dc)) >= MIN_FEASIBLE_CELLS
    ]
    ood = [
        TransformClass(d, dr, dc, "composition")
        for d in range(1, 8)
        for dr in range(-4, 5)
        for dc in range(-4, 5)
        if not (dr == 0 and dc == 0)
        and len(feasible_cells(d, dr, dc)) >= MIN_FEASIBLE_CELLS
    ]
    return {
        "iid_d4_only": tuple(iid_d4),
        "iid_translation": tuple(iid_trans),
        "iid": tuple(iid_d4 + iid_trans),
        "ood": tuple(ood),
    }


def point_token(color: int, cell: Cell) -> int:
    return POINT_BASE + color * N_CELLS + rc_to_cell(*cell)


def answer_cell_token(cell: Cell) -> int:
    return CELL_BASE + rc_to_cell(*cell)


def geometry_trace_tokens(d4: int, dr: int, dc: int) -> list[int]:
    k, f = D4_DECOMP[d4]
    return [ROT_BASE + k, REFL_BASE + f, DR_BASE + (dr + 4), DC_BASE + (dc + 4)]


def decode_geometry_trace(trace: list[int] | tuple[int, ...]) -> tuple[int, int, int] | None:
    """Decode [rot, refl, dr, dc] tokens into (d4, dr, dc); None if malformed."""
    if len(trace) != COT_TRACE_LEN:
        return None
    rot, refl, dr_tok, dc_tok = (int(x) for x in trace)
    if not (ROT_BASE <= rot < ROT_BASE + 4 and REFL_BASE <= refl < REFL_BASE + 2):
        return None
    if not (DR_BASE <= dr_tok < DR_BASE + 9 and DC_BASE <= dc_tok < DC_BASE + 9):
        return None
    k = rot - ROT_BASE
    f = refl - REFL_BASE
    d4 = DECOMP_TO_D4[(k, f)]
    return d4, (dr_tok - DR_BASE) - 4, (dc_tok - DC_BASE) - 4


def _panel_tokens(panel: Panel) -> list[int]:
    return [point_token(color, panel[color]) for color in range(N_COLORS)]


def encode_prompt(panel_a: Panel, panel_b: Panel, panel_c: Panel) -> list[int]:
    return (
        [BOS, A_MARK]
        + _panel_tokens(panel_a)
        + [B_MARK]
        + _panel_tokens(panel_b)
        + [C_MARK]
        + _panel_tokens(panel_c)
        + [QUERY_MARK]
    )


def _sample_panel(cells: tuple[Cell, ...], rng: random.Random) -> Panel:
    for _ in range(1000):
        pts = tuple(rng.sample(cells, 3))
        if _is_non_collinear(pts):  # type: ignore[arg-type]
            return pts  # type: ignore[return-value]
    raise RuntimeError(f"Could not sample non-collinear triple from {len(cells)} feasible cells")


def make_example(cls: TransformClass, rng: random.Random, seen: set | None = None) -> dict[str, Any] | None:
    cells = feasible_cells(cls.d4, cls.dr, cls.dc)
    if not _has_noncollinear_triple(cells):
        return None
    for _ in range(2000):
        panel_a = _sample_panel(cells, rng)
        panel_c = _sample_panel(cells, rng)
        if panel_c == panel_a:
            continue
        key = (cls.d4, cls.dr, cls.dc, panel_a, panel_c)
        if seen is not None and key in seen:
            continue
        if seen is not None:
            seen.add(key)
        panel_b = apply_transform_panel(panel_a, cls.d4, cls.dr, cls.dc)
        panel_d = apply_transform_panel(panel_c, cls.d4, cls.dr, cls.dc)
        # Defensive checks: all in-grid, non-collinear, non-trivial.
        if not all(in_grid(p) for p in panel_b + panel_d):
            continue
        if not _is_non_collinear(panel_a) or not _is_non_collinear(panel_c):
            continue
        prompt = encode_prompt(panel_a, panel_b, panel_c)
        direct_target = [answer_cell_token(panel_d[color]) for color in range(N_COLORS)]
        cot_target = geometry_trace_tokens(cls.d4, cls.dr, cls.dc) + [ANSWER_MARK] + direct_target
        return {
            "prompt": prompt,
            "direct_target": direct_target,
            "cot_target": cot_target,
            "answer_cells": [rc_to_cell(*panel_d[color]) for color in range(N_COLORS)],
            "panel_a": panel_a,
            "panel_b": panel_b,
            "panel_c": panel_c,
            "panel_d": panel_d,
            "transform": (cls.d4, cls.dr, cls.dc),
            "family": cls.family,
            "class_label": cls.label,
            "key": key,
        }
    return None


def _balanced_class_sequence(classes: list[TransformClass] | tuple[TransformClass, ...], count: int, rng: random.Random) -> list[TransformClass]:
    if count <= 0:
        return []
    out: list[TransformClass] = []
    while len(out) < count:
        cycle = list(classes)
        rng.shuffle(cycle)
        need = count - len(out)
        out.extend(cycle[:need])
    return out


def generate_geometry_split(
    split: str,
    n: int,
    seed: int,
    seen: set | None = None,
) -> list[dict[str, Any]]:
    """Generate a split: train/val/test_iid use the IID mixture, test_ood uses OOD."""
    classes = get_transform_classes()
    rng = random.Random(int(seed))
    if split in {"test_ood", "ood"}:
        seq = _balanced_class_sequence(classes["ood"], n, rng)
    elif split in {"train", "val", "test_iid", "iid"}:
        n_d4 = n // 2
        n_trans = n - n_d4
        seq = _balanced_class_sequence(classes["iid_d4_only"], n_d4, rng)
        seq += _balanced_class_sequence(classes["iid_translation"], n_trans, rng)
        rng.shuffle(seq)
    else:
        raise ValueError(f"Unknown geometry split: {split}")

    out: list[dict[str, Any]] = []
    for cls in seq:
        ex = make_example(cls, rng, seen=seen)
        if ex is None:
            raise RuntimeError(f"Failed to generate geometry example for class {cls}")
        out.append(ex)
    return out


def build_geometry_datasets(cfg: dict[str, Any], seed: int) -> dict[str, Any]:
    """Generate train/val/test_iid/test_ood with shared duplicate exclusion."""
    gcfg = cfg["geometry"]
    seen: set = set()
    base = int(seed) + 11000
    splits = {
        "test_ood": generate_geometry_split("test_ood", int(gcfg["test_ood_size"]), base + 41, seen),
        "train": generate_geometry_split("train", int(gcfg["train_size"]), base + 1, seen),
        "val": generate_geometry_split("val", int(gcfg["val_size"]), base + 2, seen),
        "test_iid": generate_geometry_split("test_iid", int(gcfg["test_iid_size"]), base + 3, seen),
    }
    # Summary metadata for tests / results.
    def class_dist(examples: list[dict[str, Any]]) -> dict[str, int]:
        d: dict[str, int] = {}
        for ex in examples:
            d[ex["class_label"]] = d.get(ex["class_label"], 0) + 1
        return dict(sorted(d.items()))

    meta = {
        "n_classes_iid_d4_only": len(get_transform_classes()["iid_d4_only"]),
        "n_classes_iid_translation": len(get_transform_classes()["iid_translation"]),
        "n_classes_ood": len(get_transform_classes()["ood"]),
        "sizes": {k: len(v) for k, v in splits.items()},
        "families": {
            k: {fam: sum(1 for ex in v if ex["family"] == fam) for fam in sorted({ex["family"] for ex in v})}
            for k, v in splits.items()
        },
        "train_class_distribution": class_dist(splits["train"]),
    }
    return {"splits": splits, "meta": meta}


def geometry_training_samples(examples: list[dict[str, Any]], mode: str) -> list[tuple[list[int], list[int]]]:
    """Return (input_ids, labels) causal-LM pairs with loss masked to targets only."""
    target_key = "direct_target" if mode == "direct" else "cot_target"
    samples: list[tuple[list[int], list[int]]] = []
    for ex in examples:
        prompt = ex["prompt"]
        target = ex[target_key]
        full = prompt + target
        input_ids = full[:-1]
        labels = [-100] * (len(prompt) - 1) + list(target)
        assert len(input_ids) == len(labels)
        samples.append((input_ids, labels))
    return samples


def score_geometry_predictions(examples: list[dict[str, Any]], answers: np.ndarray) -> dict[str, float]:
    """answers: (N, 3) integer cell ids."""
    truth = np.asarray([ex["answer_cells"] for ex in examples], dtype=np.int64)
    answers = np.asarray(answers, dtype=np.int64)
    assert answers.shape == truth.shape
    cell_matches = answers == truth
    exact = cell_matches.all(axis=1)
    return {
        "exact_match": float(exact.mean()) if len(examples) else float("nan"),
        "cell_accuracy": float(cell_matches.mean()) if len(examples) else float("nan"),
    }


def _pick_constrained(logits: torch.Tensor, allowed: tuple[int, ...] | list[int]) -> torch.Tensor:
    masked = torch.full_like(logits, float("-inf"))
    allowed_t = torch.as_tensor(list(allowed), dtype=torch.long, device=logits.device)
    masked[:, allowed_t] = logits[:, allowed_t]
    return masked.argmax(dim=-1)


@torch.no_grad()
def generate_geometry_answers(
    model,
    prompts: np.ndarray | torch.Tensor,
    mode: str,
    batch_size: int = 512,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Greedy constrained decoding for geometry.

    direct: 3 forward calls (context lengths P..P+2), emit 3 cell tokens.
    cot:    4 trace calls constrained per position (rot, refl, dr, dc), force
            ANSWER_MARK, then 3 answer calls (context lengths P+4..P+7 skipping
            the forced marker call? see formula below), emit 3 cell tokens.
            Forward calls use context lengths [P,P+1,P+2,P+3,P+5,P+6,P+7].
    Returns answers (cell ids), trace_tokens (or None), per-example FLOPs.
    """
    from .flops import forward_flops

    device = torch.device(device)
    model = model.to(device)
    model.eval()
    prompts_t = torch.as_tensor(prompts, dtype=torch.long)
    if prompts_t.ndim != 2:
        raise ValueError("prompts must be 2D")
    N, P = prompts_t.shape
    if P != PROMPT_LEN:
        raise ValueError(f"Expected prompt length {PROMPT_LEN}, got {P}")
    if mode not in {"direct", "cot"}:
        raise ValueError("mode must be 'direct' or 'cot'")
    spec = model.spec
    blocks = model.num_blocks
    call_lengths = (
        [P, P + 1, P + 2]
        if mode == "direct"
        else [P, P + 1, P + 2, P + 3, P + 5, P + 6, P + 7]
    )
    per_example_flops = sum(forward_flops(s, blocks, spec) for s in call_lengths)

    all_answers: list[np.ndarray] = []
    all_traces: list[np.ndarray] = []
    for start in range(0, N, batch_size):
        seq = prompts_t[start : start + batch_size].to(device)
        traces = None
        if mode == "cot":
            traces_list: list[torch.Tensor] = []
            for allowed in TRACE_ALLOWED:
                logits = model(seq)[:, -1, :]
                nxt = _pick_constrained(logits, allowed)
                seq = torch.cat([seq, nxt[:, None]], dim=1)
                traces_list.append(nxt)
            traces = torch.stack(traces_list, dim=1)
            marker = torch.full((seq.shape[0], 1), ANSWER_MARK, dtype=torch.long, device=device)
            seq = torch.cat([seq, marker], dim=1)
        answer_steps: list[torch.Tensor] = []
        for _ in range(DIRECT_TARGET_LEN):
            logits = model(seq)[:, -1, :]
            nxt = _pick_constrained(logits, CELL_IDS)
            seq = torch.cat([seq, nxt[:, None]], dim=1)
            answer_steps.append(nxt)
        ans_tokens = torch.stack(answer_steps, dim=1)
        all_answers.append((ans_tokens - CELL_BASE).cpu().numpy().astype(np.int64))
        if traces is not None:
            all_traces.append(traces.cpu().numpy().astype(np.int64))
    answers = np.concatenate(all_answers, axis=0) if N else np.zeros((0, 3), dtype=np.int64)
    trace_arr = np.concatenate(all_traces, axis=0) if (mode == "cot" and N) else None
    flops = np.full(N, per_example_flops, dtype=np.float64)
    return {"answers": answers, "trace_tokens": trace_arr, "flops": flops, "mode": mode}
