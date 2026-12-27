"""Loop-wise diagnostics for a canonical looped pointer-chasing model.

Runs from a saved checkpoint + saved data splits and writes:
    <out_dir>/diagnostics/aggregate.json
    <out_dir>/diagnostics/examples.json

Contents
--------
* Selected examples stratified across k and functional-graph cycle types:
  hidden state at QUERY (last position) after each loop, residual step norms,
  logit-lens top VALUE / probability vs true x_t = f^t(s), per-head QUERY
  attention to table positions 2..7 and other positions, loop trajectories in
  2D PCA coordinates.
* Loop-wise logit-lens accuracy and multinomial logistic-regression probes
  (standardized; function-table-level 70/30 split) decoding f^t(s) from the
  QUERY hidden state after loop t, restricted to examples with t <= k (IID eval).
* Attention lookup alignment: argmax over table positions j=0..5 of QUERY
  attention equals the pointer f^{t-1}(s) (for t=1 this is the start value s).
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ..core.config import load_config, resolve_output_dir
from ..core.generate import _pad_batch
from ..core.models import _causal_key_mask
from ..core.tasks import (
    N_VALUES,
    TABLE_POSITIONS,
    VALUE_BASE,
    VALUE_IDS,
    VOCAB_SIZE,
    orbit,
    token_label,
)
from ..core.train import load_checkpoint
from ..core.utils import ensure_dir, fmt_seconds, load_json, resolve_device, save_json
from ..core.tasks import load_or_build_dataset


def _data_seed(cfg: dict[str, Any]) -> int:
    return int(cfg["seed"]) + int(cfg.get("data", {}).get("data_seed_offset", 0))


def resolve_diag_targets(diag_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Resolve diagnostics targets from config.

    Supported forms (backward compatible):
      {"condition": "looped_r8", "seed_index": 0}
      {"targets": [{"condition": "looped_r8", "seed_index": 0}, {"condition": "looped_adaptive_aux", "seed_index": 0}]}
      {"conditions": ["looped_r8", "looped_adaptive_aux"], "seed_index": 0}
    """
    targets: list[dict[str, Any]] = []
    default_seed = int(diag_cfg.get("seed_index", 0))
    raw_targets = diag_cfg.get("targets")
    raw_conditions = diag_cfg.get("conditions")
    if isinstance(raw_targets, list) and raw_targets:
        for item in raw_targets:
            if isinstance(item, str):
                targets.append({"condition": item, "seed_index": default_seed})
            elif isinstance(item, dict) and item.get("condition"):
                targets.append({"condition": str(item["condition"]), "seed_index": int(item.get("seed_index", default_seed))})
    elif isinstance(raw_conditions, list) and raw_conditions:
        for item in raw_conditions:
            if isinstance(item, str):
                targets.append({"condition": item, "seed_index": default_seed})
            elif isinstance(item, dict) and item.get("condition"):
                targets.append({"condition": str(item["condition"]), "seed_index": int(item.get("seed_index", default_seed))})
    else:
        targets.append({"condition": str(diag_cfg.get("condition", "looped_r8")), "seed_index": default_seed})
    seen: set[tuple[str, int]] = set()
    out: list[dict[str, Any]] = []
    for t in targets:
        key = (t["condition"], int(t["seed_index"]))
        if key in seen:
            continue
        seen.add(key)
        out.append({"condition": t["condition"], "seed_index": int(t["seed_index"])})
    return out


def _cycle_tuple(ex: dict[str, Any]) -> tuple[int, bool]:
    c = ex["cycle"]
    return int(c["cycle_len"]), bool(c["on_cycle"])


def select_diagnostic_examples(
    splits: dict[str, list[dict[str, Any]]],
    n_examples: int,
    seed: int,
    include_ood: bool = True,
) -> list[dict[str, Any]]:
    """Deterministic stratified selection across k and cycle types.

    Selects IID examples covering every k present (1..8) and as many
    (cycle_len, on_cycle) classes as possible, plus (when room allows) one
    OOD_MID example at k=12 and one OOD_LONG example at k=16.
    """
    rng = random.Random(int(seed))
    iid = splits.get("iid", [])
    ood_long = splits.get("ood_long", [])
    n_total = int(n_examples)
    n_ood_target = 2 if (include_ood and ood_long and n_total >= 10) else 0
    n_iid_target = max(0, n_total - n_ood_target)

    order_iid = list(range(len(iid)))
    rng.shuffle(order_iid)
    chosen_iid: list[int] = []
    used: set[int] = set()
    cycle_counts: dict[tuple[int, bool], int] = {}
    kcycle_counts: dict[tuple[int, tuple[int, bool]], int] = {}

    def _add_iid(i: int) -> None:
        chosen_iid.append(i)
        used.add(i)
        c = _cycle_tuple(iid[i])
        cycle_counts[c] = cycle_counts.get(c, 0) + 1
        kc = (int(iid[i]["k"]), c)
        kcycle_counts[kc] = kcycle_counts.get(kc, 0) + 1

    ks = sorted({int(ex["k"]) for ex in iid})
    # Pass 1: at least one example per k, preferring an unseen cycle class.
    for k in ks:
        if len(chosen_iid) >= n_iid_target:
            break
        cands = [i for i in order_iid if i not in used and int(iid[i]["k"]) == k]
        if not cands:
            continue
        pick = min(cands, key=lambda i: (cycle_counts.get(_cycle_tuple(iid[i]), 0), order_iid.index(i)))
        _add_iid(pick)

    # Pass 2: greedy coverage of (cycle class, k x cycle class) combos.
    while len(chosen_iid) < n_iid_target:
        cands = [i for i in order_iid if i not in used]
        if not cands:
            break
        pick = min(
            cands,
            key=lambda i: (
                cycle_counts.get(_cycle_tuple(iid[i]), 0),
                kcycle_counts.get((int(iid[i]["k"]), _cycle_tuple(iid[i])), 0),
                order_iid.index(i),
            ),
        )
        _add_iid(pick)

    selected: list[dict[str, Any]] = [
        {"split": "iid", "index": int(i), "uid": f"iid-{int(i)}", "example": iid[i]} for i in sorted(chosen_iid)
    ]

    if n_ood_target > 0 and len(selected) < n_total:
        ood_mid = splits.get("ood_mid", [])
        pools: list[tuple[str, list[dict[str, Any]]]] = [("ood_long", ood_long), ("ood_mid", ood_mid)]
        order_by_split: dict[str, list[int]] = {}
        used_ood: dict[str, set[int]] = {}
        for name, pool in pools:
            order = list(range(len(pool)))
            rng.shuffle(order)
            order_by_split[name] = order
            used_ood[name] = set()
        preferred_ks = [16, 12] if n_ood_target >= 2 else [16]
        for pk in preferred_ks:
            if len(selected) >= n_total:
                break
            choice: tuple[str, list[dict[str, Any]], int] | None = None
            # First try to match the preferred k exactly, preferring ood_long then ood_mid.
            for name, pool in pools:
                order = order_by_split[name]
                cands = [i for i in order if i not in used_ood[name] and int(pool[i]["k"]) == pk]
                if cands:
                    pick = min(cands, key=lambda i: (cycle_counts.get(_cycle_tuple(pool[i]), 0), order.index(i)))
                    choice = (name, pool, pick)
                    break
            if choice is None:
                # Fallback: any unused OOD example (prefer rarer cycle class).
                for name, pool in pools:
                    order = order_by_split[name]
                    cands = [i for i in order if i not in used_ood[name]]
                    if cands:
                        pick = min(cands, key=lambda i: (cycle_counts.get(_cycle_tuple(pool[i]), 0), order.index(i)))
                        choice = (name, pool, pick)
                        break
            if choice is None:
                break
            name, pool, pick = choice
            used_ood[name].add(pick)
            c = _cycle_tuple(pool[pick])
            cycle_counts[c] = cycle_counts.get(c, 0) + 1
            selected.append(
                {"split": name, "index": int(pick), "uid": f"{name}-{int(pick)}", "example": pool[pick]}
            )
    return selected


@torch.no_grad()
def _extract_example_trace(model, ex: dict[str, Any], t_max: int, device: torch.device) -> dict[str, Any]:
    prompt = list(ex["prompt"])
    P = len(prompt)
    ids = torch.as_tensor([prompt], dtype=torch.long, device=device)
    x = model.embed(ids)  # (1, P, D)
    mask = torch.ones((P, P), dtype=torch.bool, device=device).tril().view(1, 1, P, P)
    h_prev = x[0, -1].clone()
    orbit_vals = orbit(ex["table"], ex["start"], max(int(t_max), int(ex["k"])))
    table_pos = list(TABLE_POSITIONS)
    other_mask = torch.ones(P, dtype=torch.bool, device=device)
    other_mask[table_pos] = False
    loops: list[dict[str, Any]] = []
    for t in range(1, int(t_max) + 1):
        enc = model.loop_step_encoding(t - 1, device=device, dtype=x.dtype)
        x, att = model.block(x + enc, mask, return_attn=True)
        h_t = x[0, -1]
        delta = h_t - h_prev
        prev_norm = float(h_prev.norm().item())
        logits = model.head(model.ln_f(h_t.unsqueeze(0)))[0]
        value_logits = logits[list(VALUE_IDS)]
        top_val = int(value_logits.argmax().item())
        top_tok = VALUE_BASE + top_val
        full_probs = torch.softmax(logits, dim=-1)
        value_probs = torch.softmax(value_logits, dim=-1)
        true_x = int(orbit_vals[t])  # f^t(s)
        pointer = int(orbit_vals[t - 1])  # f^{t-1}(s); t=1 -> start s
        att_q = att[0, :, -1, :]  # (H, P) attention from QUERY (last position)
        table_mass = att_q[:, table_pos]  # (H, 6)
        other_mass = att_q[:, other_mask].sum(dim=-1)  # (H,)
        argmax_table = table_mass.argmax(dim=-1)  # (H,)
        aligned = argmax_table == pointer
        loops.append(
            {
                "t": int(t),
                "hidden": [float(v) for v in h_t.detach().cpu().tolist()],
                "hidden_norm": float(h_t.norm().item()),
                "delta_norm": float(delta.norm().item()),
                "prev_hidden_norm": prev_norm,
                "delta_rel_norm": float(delta.norm().item() / max(prev_norm, 1e-12)),
                "logit_lens": {
                    "top_value": int(top_val),
                    "top_value_token": int(top_tok),
                    "full_prob": float(full_probs[top_tok].item()),
                    "value_prob": float(value_probs[top_val].item()),
                    "true_x_t": int(true_x),
                    "correct": bool(top_val == true_x),
                    "within_k": bool(t <= int(ex["k"])),
                },
                "pointer_for_lookup": int(pointer),
                "pointer_note": "start value s when t=1, otherwise f^{t-1}(s)",
                "attention_query": [[float(v) for v in row] for row in att_q.detach().cpu().tolist()],
                "attention_table_mass": [[float(v) for v in row] for row in table_mass.detach().cpu().tolist()],
                "attention_other_mass": [float(v) for v in other_mass.detach().cpu().tolist()],
                "attention_table_argmax_value": [int(v) for v in argmax_table.detach().cpu().tolist()],
                "aligned_by_head": [bool(v) for v in aligned.detach().cpu().tolist()],
            }
        )
        h_prev = h_t
    return {
        "uid": None,
        "split": ex.get("split"),
        "index": ex.get("index"),
        "table_id": int(ex["table_id"]),
        "table": [int(v) for v in ex["table"]],
        "start": int(ex["start"]),
        "k": int(ex["k"]),
        "cycle": ex["cycle"],
        "prompt_tokens": [int(t) for t in prompt],
        "prompt_labels": [token_label(t) for t in prompt],
        "trajectory": [int(v) for v in orbit_vals[: int(t_max) + 1]],  # x_0=s, x_1, ..., x_t_max
        "loops": loops,
    }


@torch.no_grad()
def extract_loop_last_hidden(
    model,
    examples: list[dict[str, Any]],
    t_max: int,
    *,
    batch_size: int = 512,
    device: torch.device | str = "cpu",
) -> np.ndarray:
    """Return float32 array (t_max, N, d_model) of residual states at the last prompt token after each loop."""
    device = torch.device(device)
    model = model.to(device)
    model.eval()
    N = len(examples)
    D = int(model.spec.d_model)
    out = np.zeros((int(t_max), N, D), dtype=np.float32)
    for start in range(0, N, batch_size):
        batch = examples[start : start + batch_size]
        seqs = [list(ex["prompt"]) for ex in batch]
        ids, attn, lengths = _pad_batch(seqs, device)
        B, S = ids.shape
        x = model.embed(ids)
        mask = _causal_key_mask(attn, S, device)
        rows = torch.arange(B, device=device)
        last_idx = torch.as_tensor(lengths, dtype=torch.long, device=device) - 1
        for t in range(1, int(t_max) + 1):
            enc = model.loop_step_encoding(t - 1, device=device, dtype=x.dtype)
            x = model.block(x + enc, mask)
            h = x[rows, last_idx]
            out[t - 1, start : start + B, :] = h.detach().cpu().numpy().astype(np.float32)
    return out


def _logit_lens_from_hidden(model, hidden: np.ndarray, batch_size: int = 1024) -> np.ndarray:
    """Top VALUE (0..5) predicted by ln_f + head from residual states (N, D)."""
    model_cpu = model
    device = next(model_cpu.parameters()).device
    N = hidden.shape[0]
    top = np.zeros(N, dtype=np.int64)
    value_ids = torch.as_tensor(list(VALUE_IDS), dtype=torch.long, device=device)
    with torch.no_grad():
        for start in range(0, N, batch_size):
            h = torch.as_tensor(hidden[start : start + batch_size], dtype=next(model_cpu.parameters()).dtype, device=device)
            logits = model_cpu.head(model_cpu.ln_f(h))[:, value_ids]
            top[start : start + batch_size] = logits.argmax(dim=-1).detach().cpu().numpy()
    return top


def _true_xt_matrix(examples: list[dict[str, Any]], t_max: int) -> np.ndarray:
    T = int(t_max)
    N = len(examples)
    arr = np.zeros((T, N), dtype=np.int64)
    for i, ex in enumerate(examples):
        orb = orbit(ex["table"], ex["start"], T)
        for t in range(1, T + 1):
            arr[t - 1, i] = int(orb[t])
    return arr


def _attention_aggregate(examples_records: list[dict[str, Any]], n_heads: int, t_max: int) -> dict[str, Any]:
    by_loop: list[dict[str, Any]] = []
    for t in range(1, int(t_max) + 1):
        table_masses = []
        other_masses = []
        aligned = []
        pointers = []
        target_mass = []
        for rec in examples_records:
            lp = rec["loops"][t - 1]
            tm = np.asarray(lp["attention_table_mass"], dtype=np.float64)  # (H,6)
            om = np.asarray(lp["attention_other_mass"], dtype=np.float64)  # (H,)
            al = np.asarray(lp["aligned_by_head"], dtype=bool)  # (H,)
            ptr = int(lp["pointer_for_lookup"])
            table_masses.append(tm)
            other_masses.append(om)
            aligned.append(al)
            pointers.append(ptr)
            target_mass.append(tm[np.arange(tm.shape[0]), ptr])
        if not table_masses:
            by_loop.append({"t": t, "n_examples": 0})
            continue
        tm_arr = np.stack(table_masses, axis=0)  # (N,H,6)
        om_arr = np.stack(other_masses, axis=0)  # (N,H)
        al_arr = np.stack(aligned, axis=0)  # (N,H)
        tg_arr = np.stack(target_mass, axis=0)  # (N,H)
        N = tm_arr.shape[0]
        per_head = []
        for h in range(n_heads):
            per_head.append(
                {
                    "head": int(h),
                    "table_mass_mean": [float(v) for v in tm_arr[:, h, :].mean(axis=0)],
                    "other_mass_mean": float(om_arr[:, h].mean()),
                    "alignment_rate": float(al_arr[:, h].mean()),
                    "target_table_mass_mean": float(tg_arr[:, h].mean()),
                }
            )
        mean_head = {
            "table_mass_mean": [float(v) for v in tm_arr.mean(axis=(0, 1))],
            "other_mass_mean": float(om_arr.mean()),
            "alignment_rate": float(al_arr.mean()),
            "alignment_any_head_rate": float(al_arr.any(axis=1).mean()),
            "alignment_all_heads_rate": float(al_arr.all(axis=1).mean()),
            "target_table_mass_mean": float(tg_arr.mean()),
        }
        by_loop.append(
            {
                "t": int(t),
                "n_examples": int(N),
                "n_heads": int(n_heads),
                "pointer_definition": "start value s if t==1 else f^{t-1}(s)",
                "per_head": per_head,
                "mean_head": mean_head,
            }
        )
    return {
        "source": "selected diagnostic examples",
        "table_positions_absolute": list(TABLE_POSITIONS),
        "table_indices": list(range(N_VALUES)),
        "by_loop": by_loop,
    }


def run_diagnostics(
    cfg: dict[str, Any],
    out_dir: str | Path,
    device: torch.device | str | None = None,
    *,
    condition_id: str | None = None,
    seed_index: int | None = None,
    n_examples: int | None = None,
    out_subdir: str | Path | None = None,
    log_fn=print,
) -> dict[str, Any]:
    out_dir = Path(out_dir)
    diag_cfg = dict(cfg.get("diagnostics", {}))
    dcfg = cfg.get("device", "auto")
    if device is None:
        device_t, _ = resolve_device(
            dcfg,
            float(cfg.get("cuda_min_free_gb", 8.0)),
            float(cfg.get("cuda_max_utilization_pct", 10.0)),
            bool(cfg.get("cuda_speed_check", True)),
        )
    else:
        device_t = torch.device(device)
    cid = condition_id or diag_cfg.get("condition", "looped_r8")
    si = int(seed_index if seed_index is not None else diag_cfg.get("seed_index", 0))
    run_id = f"{cid}__s{si}"
    ckpt_path = out_dir / "checkpoints" / f"{run_id}.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"canonical diagnostics checkpoint not found: {ckpt_path}")
    n_ex = int(n_examples if n_examples is not None else diag_cfg.get("n_examples", 16))
    probe_train_frac = float(diag_cfg.get("probe_train_fraction", 0.7))
    include_ood = bool(diag_cfg.get("include_ood_examples", True))
    seed = int(cfg["seed"]) + 9001

    t_start = time.perf_counter()
    model, payload = load_checkpoint(ckpt_path, device=device_t)
    if model.spec.variant != "looped":
        raise ValueError(f"diagnostics canonical model must be looped, got variant={model.spec.variant}")
    cond_extra = payload.get("extra", {}).get("cond", {}) or {}
    variant_info = {
        "arch": cond_extra.get("arch"),
        "training_mode": cond_extra.get("training_mode"),
        "eval_mode": cond_extra.get("eval_mode"),
        "aux": cond_extra.get("aux"),
        "adaptive": cond_extra.get("eval_mode") == "adaptive_k",
    }
    spec = model.spec
    t_max = int(diag_cfg.get("t_max", spec.n_layers))
    t_max = max(1, t_max)
    log_fn(f"[diag] canonical run={run_id} params={sum(p.numel() for p in model.parameters())} t_max={t_max} device={device_t}")

    data = load_or_build_dataset(out_dir, cfg["data"], _data_seed(cfg))
    splits = data["splits"]

    # -------- selected examples: trajectories, logit lens, attention, PCA --------
    selected = select_diagnostic_examples(splits, n_ex, seed, include_ood=include_ood)
    records: list[dict[str, Any]] = []
    examples_payload_list: list[dict[str, Any]] = []
    for sel in selected:
        rec = _extract_example_trace(model, sel["example"], t_max, device_t)
        rec["uid"] = sel["uid"]
        rec["split"] = sel["split"]
        rec["index"] = int(sel["index"])
        records.append(rec)
        ex_out = dict(rec)
        ex_out["example_uid"] = sel["uid"]
        examples_payload_list.append(ex_out)
    log_fn(f"[diag] extracted trajectories for {len(records)} selected examples")

    # PCA over loop trajectories (t=1..t_max)
    hidden_stack = np.stack(
        [np.asarray([lp["hidden"] for lp in rec["loops"]], dtype=np.float64) for rec in records], axis=0
    )  # (N, T, D)
    N_sel, T_sel, D = hidden_stack.shape
    flat = hidden_stack.reshape(-1, D)
    n_comp = int(min(2, flat.shape[0], D))
    pca = PCA(n_components=n_comp, svd_solver="full", random_state=seed % (2**31 - 1))
    coords = pca.fit_transform(flat).reshape(N_sel, T_sel, n_comp)
    pca_block = {
        "method": "sklearn.decomposition.PCA(svd_solver='full') on QUERY residual states after each loop t=1..T",
        "n_components": int(n_comp),
        "n_samples": int(flat.shape[0]),
        "feature_dim": int(D),
        "explained_variance_ratio": [float(v) for v in pca.explained_variance_ratio_],
        "coords": {
            rec["uid"]: [[float(v) for v in point] for point in coords[i].tolist()] for i, rec in enumerate(records)
        },
    }

    # selected-example logit-lens summary by loop
    selected_logit_lens: list[dict[str, Any]] = []
    for t in range(1, t_max + 1):
        corr = [bool(rec["loops"][t - 1]["logit_lens"]["correct"]) for rec in records]
        within = [bool(rec["loops"][t - 1]["logit_lens"]["within_k"]) for rec in records]
        within_corr = [c for c, w in zip(corr, within) if w]
        selected_logit_lens.append(
            {
                "t": t,
                "n_examples": len(corr),
                "accuracy_all": float(np.mean(corr)) if corr else None,
                "n_within_k": len(within_corr),
                "accuracy_within_k": float(np.mean(within_corr)) if within_corr else None,
            }
        )

    # -------- loop-wise logit lens + linear probe on IID eval pool --------
    iid_examples = splits["iid"]
    pool_hidden = extract_loop_last_hidden(model, iid_examples, t_max, batch_size=512, device=device_t)  # (T,N,D)
    true_xt = _true_xt_matrix(iid_examples, t_max)  # (T,N)
    ks_pool = np.asarray([int(ex["k"]) for ex in iid_examples], dtype=np.int64)
    table_ids_pool = np.asarray([int(ex["table_id"]) for ex in iid_examples], dtype=np.int64)
    loopwise_logit_lens: list[dict[str, Any]] = []
    for t in range(1, t_max + 1):
        top = _logit_lens_from_hidden(model, pool_hidden[t - 1])
        correct = top == true_xt[t - 1]
        mask = ks_pool >= t
        loopwise_logit_lens.append(
            {
                "t": int(t),
                "protocol": "head(ln_f(h_t)) top VALUE vs true f^t(s); restricted to examples with k >= t",
                "n": int(mask.sum()),
                "accuracy_t_le_k": float(correct[mask].mean()) if mask.any() else None,
                "n_all_examples": int(len(correct)),
                "accuracy_all_examples": float(correct.mean()),
            }
        )

    unique_tables = sorted(set(table_ids_pool.tolist()))
    split_rng = random.Random(seed + 777)
    split_rng.shuffle(unique_tables)
    n_train_tables = int(round(probe_train_frac * len(unique_tables)))
    n_train_tables = max(1, min(len(unique_tables) - 1, n_train_tables)) if len(unique_tables) > 1 else len(unique_tables)
    train_tables = set(unique_tables[:n_train_tables])
    in_train_table = np.asarray([int(tid) in train_tables for tid in table_ids_pool.tolist()], dtype=bool)

    probes: list[dict[str, Any]] = []
    for t in range(1, t_max + 1):
        mask = ks_pool >= t
        n_t = int(mask.sum())
        rec: dict[str, Any] = {
            "t": int(t),
            "protocol": "multinomial logistic regression (StandardScaler + LogisticRegression lbfgs, C=1.0) on QUERY hidden state h_t; function-table-level split; restricted to k >= t",
            "n": n_t,
            "chance": 1.0 / float(N_VALUES),
        }
        if n_t < 10:
            rec["status"] = "skipped: too few examples with k >= t"
            probes.append(rec)
            continue
        X = pool_hidden[t - 1][mask].astype(np.float64)
        y = true_xt[t - 1][mask]
        grp_train = in_train_table[mask]
        Xtr, ytr = X[grp_train], y[grp_train]
        Xte, yte = X[~grp_train], y[~grp_train]
        rec.update(
            {
                "n_train": int(len(ytr)),
                "n_test": int(len(yte)),
                "n_train_tables": int(len({int(v) for v in table_ids_pool[mask][grp_train].tolist()})),
                "n_test_tables": int(len({int(v) for v in table_ids_pool[mask][~grp_train].tolist()})),
            }
        )
        classes = sorted(set(int(v) for v in ytr.tolist()))
        rec["n_classes_train"] = len(classes)
        if len(classes) < 2 or len(yte) == 0:
            rec["status"] = "skipped: <2 classes in train or empty test"
            probes.append(rec)
            continue
        scaler = StandardScaler()
        Xtr_s = scaler.fit_transform(Xtr)
        Xte_s = scaler.transform(Xte)
        clf = LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs")
        clf.fit(Xtr_s, ytr)
        pred_tr = clf.predict(Xtr_s)
        pred_te = clf.predict(Xte_s)
        rec.update(
            {
                "status": "ok",
                "train_accuracy": float(np.mean(pred_tr == ytr)),
                "test_accuracy": float(np.mean(pred_te == yte)),
                "test_majority_baseline": float(
                    max(np.mean(yte == c) for c in classes)
                ),
            }
        )
        probes.append(rec)

    attention_agg = _attention_aggregate(records, int(spec.n_heads), t_max)

    # Reference to saved per-run evaluation (if present)
    saved_eval_ref = None
    res_path = out_dir / "conditions" / f"{run_id}.json"
    if res_path.exists():
        try:
            rj = load_json(res_path)
            dev = rj.get("evaluation", {}).get("direct")
            if dev:
                ref: dict[str, Any] = {
                    "headline_t": dev.get("headline_t"),
                    "eval_mode": dev.get("eval_mode", "fixed_t"),
                    "headline_mode": dev.get("headline_mode", "fixed_t"),
                    "loop_sweep": dev.get("loop_sweep"),
                    "splits": {},
                }
                for sp, sdata in dev.get("splits", {}).items():
                    hl = sdata["headline"]
                    ref["splits"][sp] = {
                        "headline_accuracy": hl.get("overall"),
                        "accuracy_by_t": {str(t): row["overall"] for t, row in sdata["by_t"].items()},
                    }
                saved_eval_ref = ref
        except Exception as exc:  # noqa: BLE001
            saved_eval_ref = {"error": str(exc)}

    by_k_sel: dict[str, int] = {}
    by_cycle_sel: dict[str, int] = {}
    by_split_sel: dict[str, int] = {}
    for rec in records:
        by_k_sel[str(rec["k"])] = by_k_sel.get(str(rec["k"]), 0) + 1
        ct = rec["cycle"]["cycle_type"]
        by_cycle_sel[str(ct)] = by_cycle_sel.get(str(ct), 0) + 1
        by_split_sel[str(rec["split"])] = by_split_sel.get(str(rec["split"]), 0) + 1

    aggregate: dict[str, Any] = {
        "canonical_run": run_id,
        "condition": cid,
        "seed_index": si,
        "checkpoint": str(ckpt_path),
        "model_spec": spec.to_dict(),
        "params": int(sum(p.numel() for p in model.parameters())),
        "device": str(device_t),
        "variant_info": variant_info,
        "protocol": {
            "hidden_state": "residual stream at QUERY (last prompt position) after each loop t, before final ln_f",
            "logit_lens": "head(ln_f(h_t)) restricted to VALUE tokens; full_prob is softmax over full vocab at top VALUE token; value_prob is softmax over the 6 VALUE logits",
            "true_x_t": "x_t = f^t(s), defined for all t via the function table; within_k = (t <= k)",
            "residual_step_norm": "||h_t - h_{t-1}||_2 with h_0 = token + positional embedding at QUERY",
            "pointer_for_lookup": "at loop t the pointer to look up is f^{t-1}(s); for t=1 this is the start value s (x_0)",
            "alignment": "argmax over the 6 table positions (absolute positions 2..7) of QUERY attention from head h at loop t equals pointer f^{t-1}(s); mean_head averages over heads and examples",
            "probe_split": "function-table-level split of IID eval pool; all examples sharing a table_id are on the same side",
            "adaptive_variants": "for adaptive-k models, loop-wise logit-lens and probes restricted to k >= t are on-protocol (exactly the loops executed); selected-example trajectory entries with t > k are off-protocol extrapolation",
        },
        "t_max": int(t_max),
        "selection": {
            "n_requested": n_ex,
            "n_selected": len(records),
            "by_split": dict(sorted(by_split_sel.items())),
            "by_k": dict(sorted(by_k_sel.items(), key=lambda kv: int(kv[0]))),
            "by_cycle_type": dict(sorted(by_cycle_sel.items())),
            "seed": int(seed),
            "include_ood_examples": bool(include_ood),
        },
        "selected_examples": [
            {
                "uid": rec["uid"],
                "split": rec["split"],
                "index": rec["index"],
                "k": rec["k"],
                "start": rec["start"],
                "table_id": rec["table_id"],
                "cycle": rec["cycle"],
                "true_final": int(rec["trajectory"][rec["k"]]) if rec["k"] < len(rec["trajectory"]) else None,
                "logit_lens_top_value_by_loop": [lp["logit_lens"]["top_value"] for lp in rec["loops"]],
                "true_x_t_by_loop": [lp["logit_lens"]["true_x_t"] for lp in rec["loops"]],
                "logit_lens_correct_by_loop": [lp["logit_lens"]["correct"] for lp in rec["loops"]],
                "delta_norm_by_loop": [lp["delta_norm"] for lp in rec["loops"]],
            }
            for rec in records
        ],
        "pca": pca_block,
        "selected_logit_lens": selected_logit_lens,
        "loopwise_logit_lens_iid": loopwise_logit_lens,
        "linear_probes": probes,
        "probe_split": {
            "train_fraction_tables": float(probe_train_frac),
            "n_unique_tables": len(unique_tables),
            "n_train_tables": len(train_tables),
            "n_test_tables": len(unique_tables) - len(train_tables),
        },
        "attention_lookup": attention_agg,
        "saved_evaluation_reference": saved_eval_ref,
        "runtime_seconds": None,
    }

    examples_payload = {
        "canonical_run": run_id,
        "condition": cid,
        "seed_index": si,
        "vocab": {str(t): token_label(t) for t in range(VOCAB_SIZE)},
        "prompt_layout": {
            "positions": 0,
            "bos_pos": 0,
            "table_mark_pos": 1,
            "table_positions_absolute": list(TABLE_POSITIONS),
            "start_mark_pos": 8,
            "start_value_pos": 9,
            "steps_mark_pos": 10,
            "first_step_pos": 11,
            "query_pos": "11 + k (last prompt position)",
        },
        "protocol": aggregate["protocol"],
        "examples": examples_payload_list,
    }

    diag_dir = ensure_dir(out_dir / "diagnostics" / out_subdir) if out_subdir is not None else ensure_dir(out_dir / "diagnostics")
    save_json(diag_dir / "aggregate.json", aggregate)
    save_json(diag_dir / "examples.json", examples_payload)
    # Record runtime in aggregate after timing (re-save)
    elapsed = float(time.perf_counter() - t_start)
    aggregate["runtime_seconds"] = elapsed
    save_json(diag_dir / "aggregate.json", aggregate)
    log_fn(f"[diag] wrote {diag_dir / 'aggregate.json'} and examples.json ({fmt_seconds(elapsed)})")
    return aggregate


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run Phase 2 loop-wise diagnostics from a saved checkpoint.")
    p.add_argument("--config", required=True)
    p.add_argument("--output-dir", default=None)
    p.add_argument("--device", default=None, choices=["auto", "cpu", "cuda"])
    p.add_argument("--condition", default=None)
    p.add_argument("--seed-index", type=int, default=None)
    p.add_argument("--n-examples", type=int, default=None)
    p.add_argument("--output-subdir", default=None, help="Write under diagnostics/<output-subdir>/ instead of diagnostics/")
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    out_dir = resolve_output_dir(cfg, args.output_dir)
    req = args.device if args.device is not None else cfg.get("device", "auto")
    device, dev_info = resolve_device(
        req,
        float(cfg.get("cuda_min_free_gb", 8.0)),
        float(cfg.get("cuda_max_utilization_pct", 10.0)),
        bool(cfg.get("cuda_speed_check", True)),
    )
    print(f"[diag] device={device} ({dev_info.get('reason')})", flush=True)
    run_diagnostics(
        cfg,
        out_dir,
        device=device,
        condition_id=args.condition,
        seed_index=args.seed_index,
        n_examples=args.n_examples,
        out_subdir=args.output_subdir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
