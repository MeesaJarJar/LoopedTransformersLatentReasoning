# Phase 3 — Full Atlas: Clean Table-Disjoint Benchmark & Explicit-k Learned Halting

**Final atlas deliverable:** [`../LATENT_REASONING_ATLAS.html`](../LATENT_REASONING_ATLAS.html) — 9,735,014 bytes (9.25 MiB), SHA-256 `f071e296cbe47277ed688863d45f435e62b059b2525233c4c2f0559a25ef2757` — validated with **271/271** offline checks, 62 screenshots and a 106-page PDF. Official results are integrated in §7.2; this package README describes the research implementation and artifacts.

Self-contained Phase 3 package (ownership: `phase3/__init__.py`, `phase3/core/`, `phase3/experiments/`, `phase3/configs/`, `phase3/tests/`, `phase3/README.md`, `phase3/PILOT_NOTES.md`, `phase3/OFFICIAL_NOTES.md`, `phase3/LAB_NOTEBOOK_PHASE3.md`, `results/phase3/`). It reuses Phase 2 code via imports and does **not** modify Phase 1/2 research results or other Phase 3 subfolders (`implicit/`, `cost/`, `monitoring/`, `theory/`).

## What this stage adds

1. **Clean table-disjoint benchmark (fixes the Phase 2 table-reuse critique).** Same task, vocabulary, prompt/CoT targets, fixed sinusoidal position/loop-step encodings (`loop_enc_scale=0.1`), and m=6 iterated-function family as Phase 2, but the 46,656 function-table IDs are partitioned into disjoint **train** and **eval** table pools. Training prompts use only train-pool tables; IID / OOD_MID / OOD_LONG use only eval-pool tables. Zero table-ID overlap between train and every eval split and zero prompt-key `(table_id, start, k)` overlap across all splits.
2. **Explicit-k learned halting (no oracle loop schedule at inference).** Base is the Phase 2 looped shared-block Transformer run for `T_max=16` loops. The prompt still contains the unary `k`; at each loop `t=1..T_max` the QUERY residual state yields VALUE-class answer logits `z_t` and a small halting head produces hazard logit `a_t`. Two training schemes are implemented: Ponder-style mixture loss without prior/halt supervision (mixture over loops, optional compute penalty/aux; no KL/geometric prior or reconstruction term) and Halt-BCE + loop-wise answer supervision (supervised halting labels from k). At inference only learned hazards + threshold decide when to stop (`t*`); the final answer is emitted from `z_{t*}`.

## Layout

```
phase3/
  README.md
  PILOT_NOTES.md
  configs/
    pilot.json      completed clean-split + halting pilot config (5 runs)
    official.json   7-condition x 3-seed official config (approved pre-official)
  core/
    data.py         clean table-pool partition, deterministic split builder, metadata, save/load
    halting.py      HaltingLoopedModel, halting head, Ponder/BCE losses, training, halting decisions,
                    generation/evaluation, analytic costs, halting checkpoints
    config.py       config loading/expansion (Phase 2 baseline archs + halting arch), run selection
  experiments/
    run_experiment.py  CLI runner (train + evaluate + summarize), resume-safe, OOM->CPU fallback
    summarize.py       summary.json / summary.md / CSVs (per-run + multi-seed aggregates)
  tests/            19 pytest tests (clean data, halting math/losses/decisions, end-to-end, configs)
results/phase3/pilot/    pilot artifacts (5 runs: 1 clean baseline + 4 halting arms)
```

## Commands (from repository root)

```powershell
# Unit tests
D:\python312\python.exe -m pytest phase3/tests -q -p no:cacheprovider

# Pilot (already run; resume-safe, skips completed runs unless --force)
D:\python312\python.exe -m phase3.experiments.run_experiment --config phase3/configs/pilot.json

# Run / resume a subset
D:\python312\python.exe -m phase3.experiments.run_experiment --config phase3/configs/official.json --only halt_bce_lh2 --device cpu

# Rebuild summary files from existing artifacts
D:\python312\python.exe -m phase3.experiments.summarize --config phase3/configs/pilot.json --output-dir results/phase3/pilot
```

CLI: `--config`, `--output-dir`, `--device auto|cpu|cuda`, `--force`, `--only` (condition ids, run ids, or `cond:sN`). Device selection reuses Phase 2's auto policy: CUDA only if free memory >= `cuda_min_free_gb` (8 GiB), utilization <= `cuda_max_utilization_pct` (10%), and a tiny speed check shows CUDA faster; otherwise CPU. CUDA OOM falls back to CPU per run.

## Clean table-disjoint data (`phase3/core/data.py`)

- **Pool partition rule:** `pool_seed = base_seed + data.pool_seed_offset` (default offset `9001`, base seed `20261226` → pool seed `20270227`). `ids = list(range(46656))`; `random.Random(pool_seed).shuffle(ids)`; `train_pool = sorted(ids[:train_pool_size])`, `eval_pool = sorted(ids[train_pool_size:])`; default `train_pool_size=31104` (2/3), `eval_pool_size=15552` (1/3). Pool sizes and SHA-256 hashes are saved in `data/split_meta.json`.
- **Sampling:** eval splits generated first with independent RNG streams (`base_seed + 101/102/103`), balanced k schedule (e.g. 2000 IID → 250 per k; 2000 OOD_MID/LONG → 500 per k; pilot 500 IID → 63×4 + 62×4; OOD 500 → 125 each), tables uniformly from `eval_pool`, starts uniform 0..5, rejecting already-used prompt keys. Train split uses separate k-schedule and key RNG streams (`base_seed+104` and `+604`), k uniform over `train_k`, tables uniformly from `train_pool`, rejecting all eval keys and used train keys.
- **Reproducibility:** eval splits are identical across train sizes; the train key stream is sequential, so a smaller `train_size` yields an exact prefix of a larger train set (same eval config). `load_or_build_clean_dataset` reuses saved splits only when config signature (sizes, ranges, seeds, pool) matches; otherwise rebuilds.
- **Metadata (`dataset_schema = "phase3-clean-table-disjoint-v1"`):** pool sizes/hashes/rule, sizes, k histograms, unique tables, unique `(table,start)` pairs, mean/max prompts per table, tables with multiple prompts, pool usage (`train_pool_unused`, `eval_pool_unused`, cross-pool membership = 0), `overlap_counts.prompt_key` (all 6 pairs = 0), `overlap_counts.table_id` (train vs each eval split = 0), `overlap_counts.table_id_eval_eval_informational` (eval splits share the common eval pool; reported, nonzero allowed), per-split prompt-key SHA-256, config signature.
- **Pilot clean split (6,000 train / 500 each eval, base seed 20261226):** train pool 31,104 / eval pool 15,552; unique tables train 5,462, IID 488, OOD_MID 491, OOD_LONG 491; mean prompts per unique table 1.10 train, 1.02 eval; max reuse 4 train, 2 eval; all train/eval table overlaps 0; all prompt-key overlaps 0; eval-eval table overlaps 16/12/18 informational.
- **Official-size clean split (12,000 train / 2,000 each eval):** unique tables train 10,008, IID 1,892, OOD_MID 1,893, OOD_LONG 1,883; all train/eval table and prompt-key overlaps 0.

## Explicit-k learned halting (`phase3/core/halting.py`)

### Architecture
- `HaltingLoopedModel`: wraps a Phase 2 `LoopedTransformer` (`spec.variant="looped"`, `n_layers = T_max = 16`, `d_model=64`, 4 heads, `d_ff=128`, `loop_enc_scale=0.1`, tie-free LM head, fixed sinusoidal positional + loop-step encodings) and adds a **halting head**:
  - At loop t = 1..T_max, QUERY (last prompt token) residual stream `h_t` (pre-`ln_f`, d_model) is produced by the shared block.
  - Answer logits `z_t = head(ln_f(h_t))[:, VALUE_IDS]` → 6 classes (class v = `VALUE(v)` token `8+v`). Readouts for all loops are computed from stacked `H = [h_1..h_T]` with the same `ln_f`+`head` (vectorized; numerically equivalent to per-loop readouts).
  - Halting hazard logit `a_t = halt_head([h_t ; sinusoidal(t-1)])`, where `sinusoidal(t-1)` is the fixed (unscaled) sinusoidal loop-step feature for the 0-based loop index; `halt_head = Linear(2*d_model -> halt_hidden) -> GELU -> Linear(halt_hidden -> 1)`, default `halt_hidden=32`.
- **Parameters:** base 40,000 + halting head 4,161 (`2*64*32+32 + 32+1`) = **44,161** total; reported separately (`params_base`, `params_halt_head`, `params_total`).
- **Answer vocabulary:** restricted to the 6 VALUE classes for loop readouts, CE, Ponder mixture, and inference (argmax over VALUE classes at halted step). Training targets are value classes `xt = f^t(s)` in 0..5.

### Training schemes (exact losses)
Let T = T_max = 16, k = prompt steps (train k ∈ 1..8), `x_j` oracle iterates, `x_{min(t,k)}` held to `x_k` for t ≥ k.

1. **Ponder-style mixture loss without prior/halt supervision (`scheme="ponder"`)** — hazard probs λ_t = sigmoid(a_t) for t=1..T−1, λ_T = 1 (last hazard logit ignored); halt pmf p_t = λ_t ∏_{s<t}(1−λ_s); mixture `p(y) = Σ_t p_t softmax(z_t)` over VALUE classes. (This is not canonical PonderNet: no KL/geometric prior, no reconstruction term, no halt labels; hazards are shaped only through mixture CE and optional aux answer CE, which does not directly train the halt head.)
   - `loss = CE(p(y), x_k) + beta * E_p[t] + aux_lambda * mean_{t,b} CE(z_t, x_{min(t,k)})`.
   - `halt_ponder_*`: `aux_lambda=0`; `halt_ponder_aux_*`: `aux_lambda=1.0`. No KL geometric prior (per brief).
   - **Inference:** `t* = first t with Σ_{s≤t} p_s >= threshold` (0.5), fallback T_max; emit argmax `z_{t*}`. Mixture prediction argmax p(y) is also computed/reported for Ponder (`mixture_accuracy`); it uses all T_max loops and is not charged to hard-halt costs.
2. **Halt-BCE + loop-wise answer supervision (`scheme="bce"`)** — loop answer CE at every t to `x_{min(t,k)}`; halt BCE target 1 only at t=k, 0 at all other t (k must be ≤ T_max; train k ≤ 8).
   - `loss = mean_{t,b} CE(z_t, x_{min(t,k)}) + lambda_h * mean_{t,b} BCEWithLogits(a_t, 1[t=k]) + final_ce_weight * CE(z_T, x_k)`.
   - `halt_bce_*`: `final_ce_weight=0`; `halt_bce_aux_*` (implemented/tested, not in pilot): `final_ce_weight=1.0` (extra explicit final-step CE weight).
   - **Inference:** `t* = first t with sigmoid(a_t) >= threshold` (0.5), fallback T_max; emit argmax `z_{t*}`. No mixture prediction (`mixture_accuracy=None`). For diagnostics only, an implied first-halt pmf `p_t = q_t ∏_{s<t}(1−q_s)` (t<T), `p_T = ∏_{s<T}(1−q_s)` with `q_t=sigmoid(a_t)` is used for `expected_loops` / `halt_entropy`; it does not drive inference.

No oracle loop schedule is supplied at inference: only the learned hazard sequence and threshold determine `t*`. Auxiliary loop readouts are training-only.

### Training / optimization
Same as Phase 2: AdamW lr 2e-3, wd 0.01, warmup 5% + cosine to 5% of lr, grad clip 1.0, batch 128, dropout 0; pilot 40 epochs / 6000 train; official 40 epochs / 12,000 train (completed; see `OFFICIAL_NOTES.md`). Seed = base + condition seed_offset + 10000×seed_index (stride 10007); the four latent-loop/halting conditions use seed_offset 8 (paired init); std_c_r8 18, cot_l2 42. `train_halting_model` logs both training loss s and components (`mix_ce`, `loop_ce`, `halt_bce`, `expected_loops`).

### Evaluation metrics (halting)
Per split (IID/OOD_MID/OOD_LONG), overall and by k:
- `accuracy` (raw hard-halt argmax at `z_{t*}`), `noncoincident_accuracy` (excludes examples with t* < k where f^{t*}(s) = f^k(s); chance cycle coincidence), `coincidence_rate_overall`.
- `mixture_accuracy` (Ponder only; all loops), `mean_t_star`, `mean_k`, `mean_abs_t_star_minus_k`, `under_halt_rate` (t*<k), `exact_halt_rate` (t*=k), `over_halt_rate` (t*>k), `expected_loops` (mean over examples of E_p[t]; Ponder actual pmf; BCE implied pmf), `halt_entropy_nats` (natural-log entropy of that pmf), `loops_saved_vs_tmax` = 1 − mean t*/T_max.
- `oracle_horizon_accuracy_tk`: argmax `z_k` vs `x_k` for examples with k ≤ T_max (diagnostic “what if halted at oracle k”; None if no such examples in split); `final_answer_accuracy_t16`: argmax `z_T` vs `x_k`.
- `loop_target_accuracy_by_t`: accuracy of argmax `z_t` against hold target `x_{min(t,k)}` for every t=1..T_max (training-style readout diagnostic, all splits).
- `mean_no_cache_flops`, `mean_kv_cache_flops` (per-example costs with actual `t*`; see below), `n`, `n_correct`, `n_noncoincident`.

### Analytic inference costs (both kinds)
- Base: `direct_inference_costs(prompt_len, t*, spec)` (Phase 2 conventions: t* block passes over the prompt + LM head; no-cache actual path and optimistic KV-cache hypothetical as defined in Phase 2).
- Halting head: adds `t* * (4*d_model*halt_hidden + 2*halt_hidden)` FLOPs (two linear layers 2d→H→1 evaluated at QUERY for each loop `1..t*` needed to decide halting; 8,256 FLOPs per loop at d=64, H=32). Concat/GELU/LayerNorm excluded like Phase 2. Answer readout is covered conservatively by the base LM-head term (no extra head FLOPs added). Mixture accuracy is not charged to hard-halt costs. Both cost kinds are stored per eval row and per example; no-cache ≥ KV > 0.

## Configs and outputs
- `phase3/configs/pilot.json`: 1 seed, 6000 train from clean train pool, eval 500 each, clean pool settings, baseline `looped_adaptive_aux` + halting arms `halt_ponder_b0`, `halt_ponder_b01`, `halt_bce_lh2`, `halt_ponder_aux_b0` (T_max=16, halt_hidden=32, threshold 0.5). Output `results/phase3/pilot/`. Completed in ~12.2 min CPU (9.6 min initial 4-run pilot + 2.6 min follow-up aux Ponder arm).
- `phase3/configs/official.json` (approved 7-condition official config): 3 seeds `[0,1,2]`, 12,000 train, eval 2000 each, 40 direct / 20 CoT epochs, 7 conditions × 3 = 21 runs: clean baselines `looped_adaptive_aux`, `looped_adaptive`, `looped_r8`, `std_c_r8`, `cot_l2` + halting `halt_ponder_aux_b0`, `halt_bce_lh2`. `halt_ponder_b0` (canonical Ponder-collapse arm) stays pilot-only. No diagnostics. Output `results/phase3/official/`; see `OFFICIAL_NOTES.md`.
- Outputs under `<output_dir>/`: `data/{train,iid,ood_mid,ood_long}.npz` + `data/split_meta.json`; `checkpoints/<run_id>.pt`; `conditions/<run_id>.json` + `.npz` (per-example predictions, t*, k, pmf, halt_probs, expected_loops, halt_entropy, mixture_pred, noncoincident, loop_correct, oracle_horizon_correct, final_t16_correct, both costs; baseline NPZ uses Phase 2 keys); `run_meta.json`, `run_timings.json`, `run.log`; `summary.json` (`phase3-summary-v1`), `summary.md`; CSVs: `training_runs.csv`, `halting_metrics.csv`, `halting_by_k.csv`, `halting_loop_target_accuracy.csv`, `halting_aggregates.csv`, `halting_by_k_aggregates.csv`, `halting_loop_target_aggregates.csv`, plus baseline `direct_metrics.csv`, `direct_headline_aggregates.csv`, and `cot_metrics.csv` when present.
- **Summary schema (`phase3-summary-v1`)**: `meta` (config, device, wall time, conditions, clean split, cost conventions), `clean_split` (full clean-split metadata), `runs`, per-run rows `halting_rows`, `halting_by_k_rows`, `halting_loop_target_rows`, `direct_rows`, `cot_rows`, and multi-seed `aggregates` (`halting`, `halting_by_k`, `halting_loop_target_accuracy`, `direct_headline`, `cot`; every aggregate includes mean, sample SD, min, max, n_seeds, seed_indices and per-seed values where useful), `aggregates_schema`.
- Resume: existing `conditions/<run_id>.json` + `.npz` skip unless `--force`; checkpoint without results loads and evaluates; `--only` filters conditions/runs; `--force` recomputes selected runs only.

## Tests (19 passing)
`phase3/tests/test_data.py`: pool determinism/disjointness/exhaustiveness; table & prompt disjointness; balanced k; reuse metadata; nested train-size prefix reproducibility; save/load/reuse; official-size clean split metadata.
`phase3/tests/test_halting.py`: parameter counts (40,000 + 4,161 = 44,161); forward shapes; vectorized readout equivalence; padding consistency; Ponder/BCE pmf sums to 1, range, extreme hazards, T=1; halt decisions threshold/fallback/mixture; exact halt targets `x_{min(t,k)}` and `1[t=k]`; manual Ponder and BCE loss formulas (β, aux, λh, final CE weight) and gradients; training smoke + checkpoint roundtrip; cost formulas and generation/evaluation schema; per-example costs; by-k reconciliation.
`phase3/tests/test_pipeline.py`: pilot and official config expansion (24 runs, paired/varied seeds, condition lists); tiny end-to-end runner with clean baseline + 3 halting arms (artifacts, schema, NPZ, manual cost check, resume/skip, `--only --force`); multi-seed aggregate mean/SD/min/max and CSV consistency.

## Caveats / notes
- Clean distinctness is table-level for train vs eval; the three eval splits share the eval table pool (eval-eval table overlap reported informational; prompt keys and k ranges are disjoint).
- Halting training uses oracle iterates (`x_{min(t,k)}`) and/or halt labels derived from k; inference does not receive the oracle loop schedule. The Ponder-style variant has no geometric-prior KL, no reconstruction term, and no supervised halting labels (even with aux: aux CE trains loop answer readouts, not the halt head).
- Ponder mixture accuracy uses all T_max loops and is not a saved-compute metric; BCE has no mixture prediction.
- All results are tiny-model/synthetic; pilot is single-seed and descriptive.
