# Phase 3 cost workstream — real KV-cached CoT decoding and CPU latency reconciliation

This folder is self-contained and only reads Phase 2 artifacts (models, task data,
official checkpoints/summary). It implements a **real KV cache** for the Phase 2
CoT standard Transformer (`cot_l2`), verifies greedy parity with the existing
no-cache generator, measures single-stream CPU latency for CoT (no-cache vs
KV-cached) and direct models, and reconciles measured timings with the Phase 2
analytic FLOPs conventions.

**Current status (quiet rerun complete and adopted as primary):** the quiet CPU
rerun ran **2026-12-27T04:32:14Z → 04:37:50Z (336.0 s)** with log
`results/phase3/cost/benchmark_run_quiet.log` and raw
`results/phase3/cost/benchmark_raw_quiet.json`; CPU load snapshots recorded by
the run were **29.1% (start) → 41.5% (after CoT) → 16.2% (after Direct) → 17.0%
(end)**. `reconcile_costs.py --primary-run results/phase3/cost/benchmark_raw_quiet.json`
regenerated `latency_summary.json/.md` and CSVs with quiet as primary and old
shared-load run1/run2 as robustness provenance. Old raw/log files
(`benchmark_raw.json`, `benchmark_raw_run1.json`, `benchmark_raw_run2.json`,
`benchmark_run*.log`) remain untouched. Quiet config: CoT n=200/3 repeats;
direct headline n=200/5 repeats; direct sweep n=200/5 repeats, all on the same
k-stratified subset for strict budgets/headline/sweep. Verification is unchanged
(`verification.json`: 89,985/89,986 exact, tie-aware 100%, single diagnosed
float32 near-tie). The legacy seed-0-only `cot_latency_all_seeds.csv` from run1
was archived as `legacy_cot_latency_all_seeds_run1.csv`; current seed/timing
output is `cot_latency_by_timed_seed.csv`.

**Primary results:** `results/phase3/cost/latency_summary.md` and
`results/phase3/cost/latency_summary.json` (plus CSVs in that folder).
**Raw artifacts:** raw benchmark JSON(s) (per-repeat timings, selected subset
indices, env/load snapshots), `verification.json` (+ `verification.csv`,
`verification_logit_checks.csv`, `verification_mismatch_analysis.json`,
`verification_mismatches.csv`), and console logs in the same folder.

## Files

| Path | Purpose |
|---|---|
| `phase3/cost/kv_cache.py` | Preallocated per-layer KV cache, cached prefill/incremental decode, cached CoT generation, per-example no-cache mirror, logit/output comparison helpers. |
| `phase3/cost/common.py` | Paths, deterministic k-stratified subsetting, environment/CPU-load capture, JSON/CSV helpers, official lookup helpers. |
| `phase3/cost/verify_kv_cache.py` | Exhaustive/optional-subset verification: cached vs Phase 2 no-cache outputs, saved official npz cross-check, decision logits, mirror equivalence. |
| `phase3/cost/analyze_mismatches.py` | Diagnoses exact mismatches from verification (re-runs mismatching rows; compares decision logits, top-2 margins, official predictions; classifies float near-tie flips; writes `verification_mismatch_analysis.json` / `verification_mismatches.csv`). |
| `phase3/cost/benchmark_latency.py` | Reproducible latency benchmark CLI (`--n-examples`, `--repeats`, `--device cpu`, `--output-dir ...`, `--output-file`, `--direct-sweep-n-examples`, `--direct-sweep-repeats`). |
| `phase3/cost/reconcile_costs.py` | Builds `latency_summary.{json,md}` and CSV tables, matched-validity interpolation, analytic-vs-measured comparison, cross-run ratio ranges, `--primary-run` adoption. |
| `phase3/cost/test_cost.py` | Pytest unit tests (synthetic small models, CLI/reconcile helpers, optional real `cot_l2` smoke test). |
| `results/phase3/cost/` | Generated artifacts (summaries, CSVs, raw benchmark/verification JSONs, logs). |
| `results/phase3/cost/benchmark_raw_run1.json` / `benchmark_run1.log` | Shared-load run 1 (same bytes as current `benchmark_raw.json`; 153.7 s; direct sweep n=50, 3 repeats; load snapshots 70.7% → 22.4% → 17.5% → 15.6%). Retained as robustness provenance. |
| `results/phase3/cost/benchmark_raw_run2.json` / `benchmark_run2.log` | Shared-load run 2 of the same old command (170.0 s; load 78.3% → 72.6% → 12.2% → 9.4%). Retained as robustness provenance. |
| `results/phase3/cost/benchmark_raw_quiet.json` / `benchmark_run_quiet.log` | **Quiet CPU rerun — current PRIMARY** (336.0 s, 2026-12-27T04:32:14Z–04:37:50Z; CoT n=200/3r; direct headline n=200/5r; direct sweep n=200/5r on the same subset; load snapshots 29.1% → 41.5% → 16.2% → 17.0%). Old run1/run2 raw logs remain untouched. |
| `results/phase3/cost/legacy_cot_latency_all_seeds_run1.csv` | Archived legacy run1 CSV (was `cot_latency_all_seeds.csv`, seed-0 only despite old name); superseded by `cot_latency_by_timed_seed.csv`. |

## Commands (run from repository root)

```powershell
# 1. Unit tests (fast; no benchmark; no pytest cache)
python -m pytest phase3/cost/test_cost.py -q -p no:cacheprovider

# 2. Verification (already complete; kept for reference)
python -m phase3.cost.verify_kv_cache --output-dir results/phase3/cost
# Lighter subset: --n-examples 500; single seed: --seeds 0
# 2b. Diagnose any exact mismatch as float near-tie (already done; no-op if none)
python -m phase3.cost.analyze_mismatches --output-dir results/phase3/cost

# 3. QUIET CPU RERUN — COMPLETED 2026-12-27T04:32:14Z–04:37:50Z (336.0 s). Kept for reproduction;
#    writes a NEW raw file/log; old benchmark_raw.json / run1 / run2 raw artifacts stay untouched.
python -u -m phase3.cost.benchmark_latency `
  --n-examples 200 --repeats 3 --warmup-examples 5 `
  --direct-n-examples 200 --direct-repeats 5 `
  --direct-sweep-n-examples 200 --direct-sweep-repeats 5 `
  --device cpu --num-threads 1 --seeds 0 `
  --cot-budgets 0,1,2,4,8,12,16,32,64 `
  --output-dir results/phase3/cost `
  --output-file results/phase3/cost/benchmark_raw_quiet.json `
  *> results/phase3/cost/benchmark_run_quiet.log

# 4. DONE for quiet primary: adopt quiet raw as PRIMARY and regenerate summary JSON/MD/CSVs.
#    Old raw runs are read as robustness runs; old raw files stay untouched.
python -m phase3.cost.reconcile_costs `
  --output-dir results/phase3/cost `
  --primary-run results/phase3/cost/benchmark_raw_quiet.json
```

Notes on the quiet command and naming/archive plan:

- `--direct-sweep-n-examples` now defaults to `--direct-n-examples` (200) and
  `--direct-sweep-repeats` defaults to `--direct-repeats`; passing all four
  direct options explicitly as above makes the quiet run config self-documenting:
  **CoT, direct headline, and direct sweep-only configs all use the same
  200-example k-stratified subset (seed 0), and direct configs use 5 repeats**,
  fixing the earlier n=50 / 3-repeat sweep imbalance. Old shared-load runs used
  `--direct-sweep-n-examples 50 --direct-sweep-repeats 3` (explicit legacy flags
  still reproduce that behavior; their values are recorded in each raw meta).
- `--output-file` directs partial/final raw writes to `benchmark_raw_quiet.json`;
  no existing raw JSON or summary is touched by the benchmark. The quiet run
  actually took **336.0 s** (CoT phase ~80 s, direct phase ~256 s including
  untimed accuracy passes) under load snapshots 29.1% → 41.5% → 16.2% → 17.0%.
- Reconcile refuses incomplete raw files (`meta.complete != true`). With
  `--primary-run`, `benchmark_raw_quiet.json` is primary; distinct
  `benchmark_raw_run1.json` and `benchmark_raw_run2.json` are discovered as
  robustness runs (byte-identical duplicates such as legacy `benchmark_raw.json`
  are deduped so run 1 is counted once). Old raw files remain physically untouched;
  summaries/CSVs were regenerated in place when step 4 ran.
- `cot_latency_by_timed_seed.csv` replaces the misleading earlier
  `cot_latency_all_seeds.csv` (which was seed-0 only despite its name). The new
  file contains only timing seeds actually present in the primary raw benchmark
  (seed 0 in default/quiet runs), with a `seed` column; it is **not** all three
  verification seeds. The old run1 file was archived as
  `legacy_cot_latency_all_seeds_run1.csv` (not listed as a current summary file).
- The scripts can also be invoked directly (`python phase3/cost/benchmark_latency.py ...`);
  they bootstrap the repository root onto `sys.path`. No installs, no edits
  outside `phase3/cost/` and `results/phase3/cost/`.

## KV-cache implementation notes (`kv_cache.py`)

- **Architecture wrapped:** Phase 2 `StandardTransformer` (`variant='standard'`,
  e.g. `cot_l2`: 2 pre-LN blocks, `d_model=64`, 4 heads, `d_ff=128`, fixed
  sinusoidal positional encodings, untied LM head, dropout 0; inference in
  `eval()` mode). Looped models are rejected by the wrapper because their shared
  block applied at test-time loop counts is a different architecture.
- **Cache layout:** one preallocated key tensor and one value tensor per block,
  shape `(batch=1, n_heads, max_seq_len=48, head_dim=16)`, same dtype/device as
  model (float32). Total for `cot_l2`: `2 (K/V) * n_layers(2) * 4 heads * 48 *
  16 * 4 bytes = 49,152 bytes` per stream (`decoder.cache.nbytes`). Preallocation
  avoids per-step `torch.cat` copies; old entries beyond `cache.length` are never
  read and are overwritten before use.
- **Prefill:** prompt tokens go through `model.embed` and every block once with
  a causal mask; K/V for positions `0..P-1` are written to the cache. Only when
  a sampling decision is needed from prefill (`T > 0`) is the last hidden state
  sent through `ln_f` and the untied head. For `T = 0`, the prefill head is
  skipped entirely.
- **Incremental step:** one token is embedded with the sinusoidal encoding for
  its absolute position `cache.length`; Q/K/V are projected; the new K/V are
  written at that position; attention uses the single query against cached keys
  `0..length` (all are real tokens, so no mask is needed for single-stream
  decoding); softmax, weighted sum, output projection, residual, LN2, GELU FFN,
  residual; only when logits are required is the last hidden state sent through
  `ln_f` + head. Position indices are never reset mid-example; `reset()` only
  sets `cache.length = 0` (and reallocates if batch size changes).
- **CoT protocol parity (`generate_cot_cached`):**
  - Trace decisions greedily choose from `TRACE_ALLOWED = VALUE(0..5) + (ANSWER_MARK,)`;
    final answer chooses from `VALUE_IDS = VALUE(0..5)`.
  - Greedy masking is identical to Phase 2's `_choose_tokens` (masked full-vocab
    argmax, so ties break by lowest token id in vocabulary order; `ANSWER_MARK=7`
    precedes `VALUE_BASE=8..` on ties).
  - Voluntary `ANSWER_MARK`: marker is processed through the model (incremental
    step) and its logits choose the final VALUE token; `trace_len < T`.
  - Budget cutoff: after `T` trace tokens, the last trace token extends the KV
    cache **without** a head evaluation, then `ANSWER_MARK` is force-processed and
    its logits choose the final VALUE token; `trace_len == T`, `forced_marker=True`.
  - `T = 0`: prompt prefill (no head), forced `ANSWER_MARK` incremental step, head,
    final VALUE; `trace_len = 0`, `forced_marker=True`.
  - Output schema mirrors Phase 2 `generate_cot` plus cache diagnostics
    (`cached`, `completed`, `overflow`, `incremental_steps`, etc.). Costs call
    Phase 2 `cot_inference_costs` using the realized trace length/marker mode, so
    the cached decoder's `no_cache_flops`/`kv_cache_flops` arrays match Phase 2
    exactly.
- **Context limit / T=32/64:** `StandardTransformer.embed` rejects sequences longer
  than `spec.max_seq_len = 48`; Phase 2 `generate_cot` additionally preflight-rejects
  any list with `max_prompt + T + 1 > 48`. That preflight check rejects **every
  full split** for `T=32` and `T=64`; **T=64 is impossible under the strict guard
  even for the shortest prompt** (`13 + 64 + 1 = 78 > 48`). For `T=32/64` the
  scripts therefore use a clearly labeled **dynamic context check**
  (`strict_context_guard=False`): decoding is identical to the Phase 2 protocol
  but fails only if the *actual* decoded context (prompt + emitted trace +
  forced/voluntary marker) would exceed 48 tokens. Examples that fit (voluntary
  marker before the context limit) complete and are compared; overflow examples
  are flagged/excluded and counted. A per-example no-cache mirror
  (`generate_cot_nocache_relaxed`) with only this preflight relaxation is the
  reference for T=32/64; it is separately verified equal to Phase 2
  `generate_cot` on strict budgets (0,1,2,4,8,12,16) for both output tokens and
  forward-call pattern. Completed T=32/64 outputs are also cross-checked against
  saved official T=16 outputs for examples whose T=16 marker was voluntary (same
  stopping path). For all `T<=16` used by official budgets the strict guard and
  existing `generate_cot` are used unchanged.
- **Tie/float tolerance:** cached incremental attention/projection matmuls differ
  from full-sequence no-cache matmuls only by float32 summation order. Decision
  logits agree within `atol=rtol=1e-5` (max abs diff observed `1.24e-5`, order
  `1e-6–1e-5`). Greedy outputs match exactly except for diagnosed float32
  near-tie argmax flips; one such flip occurred in 89,986 compared examples (see
  verification result below). Exact greedy parity is **not** claimed at that
  near-tie.

## Verification methodology and result (`verify_kv_cache.py`, `analyze_mismatches.py`)

Defaults: seeds `0,1,2`; splits `iid,ood_mid,ood_long`; budgets `0,8,16,32,64`;
all 2000 test examples per split (or deterministic k-stratified `--n-examples`
subset if requested). For every seed/split/budget it records:

1. **Cached vs no-cache outputs:** final token/prediction, exact trace token list,
   trace length, voluntary/forced marker flags, cost arrays. (Strict budgets use
   `phase2.core.generate.generate_cot(..., batch_size=256)`; T=32/64 use the
   relaxed no-cache mirror; completion status must match.)
2. **Saved official cross-check:** `cot_l2__s*.npz` fields `pred`, `trace_len`,
   `marker_emitted`, `forced_marker` for official budgets (0,8,16 in the default
   verification budgets; subset-indexed if a subset was selected). For completed
   T=32/64 examples, compares to saved T=16 arrays restricted to examples with
   voluntary T=16 markers.
3. **Decision logits:** cached vs no-cache logits at every decision point plus
   prefill, for `--max-logit-prompts-per-split` k-spread prompts per budget
   (default 2 per split/budget/seed): max/mean abs diff, `torch.allclose` at
   `atol=rtol=1e-5`, full-vocab argmax equality, output equality.
4. **Mirror equivalence:** per-example no-cache mirror vs Phase 2 `generate_cot`
   on strict budgets (0,8,16) for a few examples per seed/split.

`verification.json` contains overall counts, first-mismatch fields, per-budget
breakdowns, per-row results, and per-check logit records; `verification.csv` /
`verification_logit_checks.csv` are flattened versions. `analyze_mismatches.py`
re-runs rows with exact mismatches, compares decision logits at the first
divergent decision, records top-2 margins/allclose/official prediction, and
classifies float near-tie flips.

**Verification result (default full run; unchanged by the quiet rerun):**

- **Parity: 89,985 / 89,986 exact greedy output matches** (exact match rate
  `0.9999888872`); **tie-aware 100%** counting the single diagnosed float32
  near-tie; **max decision-logit diff order `1e-6–1e-5`** (`1.24e-5`, prefill
  `1.91e-6`); **single float32 near-tie diagnosed**. Exact parity is **not**
  claimed at that near-tie. Requested 90,000 examples; 14 overflow-excluded;
  completion status match all=True.
- **Single exact mismatch:** seed 2, IID, T=0, example 184. Cached chooses token
  12 (value 4) vs no-cache token 9 (value 1); top-2 allowed margins `2.38e-6`
  (cached) and `1.43e-6` (no-cache); max abs logit diff `2.38e-6`, allclose over
  full vocab and allowed set at `1e-5`; saved official prediction = 1 (matches
  no-cache). No unexplained mismatches.
- **Decision logits:** 90/90 prompt/budget checks allclose, **90/90 argmax equal**,
  **90/90 outputs match**; max abs diff `1.24e-5`, mean `5.31e-7`, prefill max
  `1.91e-6`.
- **Saved official cross-check:** **88,219 / 88,220** matched (same single
  near-tie mismatch).
- **Budget details:** T=0 17,999/18,000 exact (single near-tie); T=8 18,000/18,000;
  T=16 18,000/18,000; T=32 and T=64 each 17,993/17,993 completed compared and
  exact, with 7 overflow-excluded each (= **14/90,000** total). For each of T=32
  and T=64, **17,110/17,993 completed budget-rows were official-crosschecked**
  against saved T=16 voluntary-marker outputs, and the remaining **883 per budget**
  (1,766 total) were validated only via the relaxed no-cache mirror.
- **Relaxed mirror equivalence:** 135/135 examples across 27 checks matched Phase 2
  `generate_cot` on strict budgets.
- Verification took 461.5 s under shared CPU load. `analyze_mismatches.py` run is
  required if verification ever reports an exact mismatch.

## Latency benchmark methodology (`benchmark_latency.py`)

- **Batch size 1, single stream, CPU, greedy:** each example is decoded alone so
  the measurement is single-stream per-example latency, not batched throughput.
  Default `--device cpu`, `--num-threads 1` (`torch.set_num_threads(1)` / interop
  1), documented in raw `meta.env`. Shared-machine CPU load snapshots
  (`psutil.cpu_percent` samples + timestamp) are recorded at start/between
  phases/end; rerun on a quiet machine for cleaner absolute values.
- **Timing-scope contrast (not apples-to-apples):**
  - CoT no-cache and real KV-cached timing covers the **end-to-end decode loop +
    token selection + output/cost bookkeeping** (per-subset call divided by n;
    includes prompt tensor construction, Python loop/dispatch, cache bookkeeping).
  - Direct timing covers a **forward-only single call** `model(ids, n_steps=steps)`
    on a **prebuilt prompt tensor**; LM-head argmax, accuracy pass, tensor
    construction, and bookkeeping are excluded.
  - Matching-validity measured ratios therefore compare end-to-end CoT decode vs
    forward-only direct forward, and must be labeled as such.
- **CoT (no-cache vs real KV-cached):**
  - For each `(seed, split, budget)`, a deterministic k-stratified subset of
    `--n-examples` examples is selected (`subset_seed=0`; same subset across
    strict budgets). Subsample selection is balanced across distinct `k` values
    (e.g. 200 IID = 25 per k=1..8; 200 OOD_MID = 50 per k=9..12; 200 OOD_LONG =
    50 per k=13..16).
  - No-cache calls Phase 2 `generate_cot(..., batch_size=1)` for strict budgets.
    Cached calls `generate_cot_cached` with a reused `KVCachedStandardTransformer`
    (cache reset per example; preallocation reused).
  - Warmup on `--warmup-examples` (default 5) in both modes, untimed. Then
    `--repeats` (default 3) timed passes per mode; repeat order alternates
    `no-cache -> cached` and `cached -> no-cache` to reduce drift.
  - Metrics: per-repeat ms/example; mean, median, sample SD (ddof=1), min, max;
    within-CoT speedup = mean no-cache ms / mean cached ms (median speedup,
    paired per-repeat speedup mean/SD also stored). Subset validity/trace stats
    are computed with `evaluate_cot_outputs` as sanity/trace diagnostics; cached
    vs no-cache output match, cost-array match, and repeat consistency are checked
    on every timed row.
  - **T=32/64:** strict Phase 2 preflight guard rejects full splits (T=64
    impossible under strict guard). Dynamic context check selects completed
    examples from the k-stratified pool; overflow candidates are excluded/counted.
    Timings/validity are conditional on completion; the T=32/64 subset is
    completion-feasibility filtered and can differ from T≤16 (T=32/64 can continue
    tracing past T=16 on examples forced at 16). Verifications counts above give
    full-split overflow/coverage.
- **Direct models:**
  - Requested headline labels: `looped_r8` (t=8), `looped_r2` (alias: 40,000-param
    `looped_r8` checkpoint evaluated at t=2 — no separate checkpoint), `looped_r8_aux`
    (extra direct condition, t=8), `std_c_r8` (t=8), `std_c_r2` (alias: `std_c_r8`
    checkpoint early-exit after 2 blocks, t=2; **still 8 blocks / 274,304 params**),
    `std_p` (t=1), `hrt` (t=12), `looped_adaptive` (oracle prompt horizon `k`),
    `looped_adaptive_aux` (oracle prompt horizon `k`).
  - **Adaptive rows are oracle horizon k**, not learned halting/adaptive judging:
    every example runs exactly `n_steps=k_i` from the prompt (mean 4.5/10.5/14.5
    loops on IID/OOD_MID/OOD_LONG for n=200).
  - Also measures fixed-`t` sweep latencies for `looped_r8` (official grid:
    1..10,12,14,16), `looped_adaptive` (1..16) and `looped_adaptive_aux` (1..16)
    for matched-validity interpolation. **Defaults now:** sweep-only loop-`t`
    configs use the **same** `--direct-n-examples` subset and `--direct-repeats`
    as headline configs (`--direct-sweep-n-examples` defaults to `None` → direct
    n=200; `--direct-sweep-repeats` defaults to `None` → direct repeats). Use
    explicit `--direct-sweep-n-examples 200 --direct-sweep-repeats 5` for the
    quiet run. Old shared-load run1/run2 used 50-example sweep subsets / 3 repeats
    (their raw meta records `direct_sweep_n_examples=50, direct_sweep_repeats=3`).
  - Direct timing: one `model(ids, n_steps=steps)` forward call per example, batch
    1, prebuilt prompt tensor, `torch.no_grad()`; fixed-t passes `t`, adaptive
    passes each example's oracle `k`. Warmup calls untimed; job order shuffled
    per repeat round. Each job runs its own repeats count (headline vs sweep-only);
    accuracy pass for headline configs is untimed.
  - Direct emits one output token, so incremental KV caching is irrelevant;
    analytic `kv_cache_flops` for direct (last-position head only) is reported
    only for convention consistency.
- **Accuracy provenance is mixed by design:** accuracy headlines and
  matched-validity curves use official **3-seed full-split mean raw final-answer
  accuracy** (2,000 examples/split/seed); latencies use **seed-0 timed subsets**
  (n=200 k-stratified; quiet run uses n=200 for CoT, direct headline, and direct
  sweep). Measured subset accuracy (headline configs only, in CSV/JSON) is a
  sanity check only and is **never** used as an accuracy headline or in
  matched-validity interpolation. The markdown direct table shows only official
  accuracy; subset accuracy appears only in CSV/JSON and the CoT sanity column is
  explicitly labeled.
- **Subset sizes and runtime:** shared-load run1/run2 used
  `--n-examples 200 --repeats 3 --direct-n-examples 200 --direct-repeats 3
  --direct-sweep-n-examples 50 --direct-sweep-repeats 3`; run1 took 153.7 s
  (load 70.7% → 22.4% → 17.5% → 15.6%) and run2 took 170.0 s (load 78.3% →
  72.6% → 12.2% → 9.4%). The quiet primary run used `--n-examples 200 --repeats 3
  --direct-n-examples 200 --direct-repeats 5 --direct-sweep-n-examples 200
  --direct-sweep-repeats 5` and took **336.0 s** (2026-12-27T04:32:14Z →
  04:37:50Z; load snapshots 29.1% → 41.5% → 16.2% → 17.0%; CoT ~80 s, direct ~256 s).
  All 156 direct job rows have n=200 and repeats=5; all 27 CoT rows have n=200,
  repeats=3, cached/no-cache prediction match 200/200, cost arrays equal, and
  repeat outputs consistent. Verification defaults are all test examples; run
  verification and benchmark sequentially (not concurrently).

## Analytic conventions (from `phase2/core/costs.py`)

- 1 multiply-add = 2 FLOPs; matmuls only: QKV projection, attention scores
  `q @ k^T`, attention weighted sum, output projection, FFN linears, LM head.
  Excluded: embeddings, sinusoidal encodings, LayerNorm, softmax, GELU, dropout,
  bias adds, sampling, cache writes/allocation, Python overhead.
- `no_cache_flops`: matches actual no-cache decoding — every forward call runs all
  blocks over the full growing context and the head over all positions.
- `kv_cache_flops` (optimistic hypothetical): prompt prefill through all blocks
  through the last prompt token (+ last-position head only when a trace decision
  is sampled from prefill, i.e. T>0); each incremental token costs projections +
  FFN + attention over current cache length; head only at sampled positions;
  last trace token before a forced marker still extends cache without a head;
  forced/emitted marker extends cache and its head samples the answer; final
  emitted answer token is not fed back.
- Direct: one forward at prompt length P; optimistic KV for direct saves only
  non-last-position head evaluations.

## Reconciliation, primary-run adoption, and matched-validity interpolation (`reconcile_costs.py`)

Reconcile CLI: `--primary-run PATH` selects the primary benchmark raw JSON
(default `<output-dir>/benchmark_raw.json`; `--benchmark-json` remains a
deprecated alias). It refuses incomplete raw files (`meta.complete != true`) and
incomplete verification. Distinct `benchmark_raw_*.json` files in `--output-dir`
(`run1`, `run2`, etc.) are discovered as robustness runs; byte-identical legacy
duplicates (`benchmark_raw.json` == `run1`) are deduped so run1 is counted once.
Old raw files are never modified. Outputs are regenerated in `--output-dir`.

- **CoT table/CSV:** per split/budget (timing seed 0): end-to-end ms/example
  no-cache and real KV-cached (mean/median/SD across repeats), **within-CoT**
  measured speedup, analytic no-cache/KV FLOPs and analytic speedup, subset
  validity/trace sanity stats, official full-split accuracy references,
  prediction-match counts, and verification overflow counts for T=32/64.
  `cot_latency.csv` = timing seed 0; `cot_latency_by_timed_seed.csv` = all timing
  seeds actually in the primary raw benchmark (seed 0 only in default/quiet runs;
  not all three verification seeds).
- **Within-CoT analytic vs measured (same model, no-cache vs KV-cached):**
  cached/no-cache time ratio vs analytic KV/no-cache FLOPs ratio, measured
  speedup vs analytic speedup, and `measured_speedup_over_analytic_speedup`.
  Separate headline (quiet primary): analytic optimistic-KV predicts
  **2.80–7.98×** speedup for T≥2 (T=0 ~1.05×), measured single-stream CPU
  speedup is **1.07–1.52×** for T≥2, and T=0 cached is slower (**0.69–0.72×**).
  Old shared-load run1/run2 robustness runs gave lower measured values
  (~1.05–1.48× for T≥2; ~0.62–0.66× at T=0). This within-CoT KV speedup is a
  separate quantity from matched-validity CoT/direct ratios below.
- **Direct table/CSV:** headline forward-only latency & **official 3-seed
  full-split accuracy** per requested label/split (measured subset accuracy only
  in CSV/JSON as sanity), actual steps/loops (adaptive = oracle k), alias notes
  (std_c_r2 still 8-block/274,304-param checkpoint), analytic no-cache/KV FLOPs;
  plus all unique direct timings (`direct_latency.csv`), sweep points
  (`direct_sweep_latency.csv`, with per-row n/repeats/subset_kind), and CoT
  reference rows (`direct_reference_cot.csv` in JSON/CSV and markdown table).
- **Matched-validity CoT/direct ratios (end-to-end CoT decode vs forward-only
  direct forward; not apples-to-apples):** direct looped accuracy curves
  (`looped_r8`, `looped_adaptive`, `looped_adaptive_aux` sweep `t`) vs CoT
  `cot_l2` budget curves (official budgets `0,1,2,4,8,12,16`) using official
  3-seed mean raw final-answer accuracy paired with seed-0 measured latencies.
  Thresholds 50% and 80%; same piecewise-linear first-crossing interpolation on
  accuracy-vs-cost points sorted by cost for all bases and runs. Cost bases:
  `analytic_no_cache_flops`, `analytic_optimistic_kv_flops`,
  `measured_no_cache_ms` (end-to-end CoT no-cache vs forward-only direct), and
  `measured_implemented_ms` (end-to-end CoT real KV-cached vs forward-only
  direct). Ratio = CoT cost / direct cost (`<1` CoT cheaper).
  - **50% is a raw-accuracy artifact:** raw final-answer accuracy includes cycle
    coincidence for t<k and lucky guesses. On the official curves, direct
    crossings occur at very low t (`looped_r8`: t=2→3; adaptive variants:
    t=1→2), and CoT T=0 is already >50% on IID/OOD_MID (first evaluated point)
    while OOD_LONG interpolates T=0→T=1. The 50% crossing is cost-at-equal-raw-
    accuracy, **not** genuine long-horizon solve evidence; `latency_summary.md`
    includes a crossing-segment table.
  - **80%: all 9 pair×split cells are n/r** — on IID the direct curves never
    reach 80% while CoT does; on OOD_MID and OOD_LONG neither curve reaches 80%.
  - **Interpretation (quiet primary vs old run1/run2 robustness):** analytic
    optimistic-KV predicts CoT near parity/cheaper at matched 50% validity
    (analytic ratios ~0.87–2.02×, unchanged across runs), whereas measured CPU
    timings show CoT more expensive under the implemented real KV cache:
    **quiet primary 1.33–2.40×** (no-cache **0.96–2.05×**; looped_r8 IID
    no-cache 0.96× is the only cell slightly <1). Old shared-load run1/run2
    robustness gave **1.52–2.91×** implemented (run1 alone 1.86–2.91×; run2
    alone 1.52–2.54×) and **1.02–2.14×** no-cache; combined quiet+old per-cell
    cross-run ranges are **1.33–2.91×** implemented and **0.96–2.14×**
    no-cache. Measured comparison is not apples-to-apples (end-to-end CoT
    decode vs forward-only direct forward).
  - **Cross-run robustness:** each matched row carries `ratio_by_run`,
    `ratio_runs_min/max/span/range`, `n_runs_with_ratio/available` in
    `matched_validity.csv`/JSON, and markdown includes a range column + per-run
    robustness table. Quiet is primary, so ranges cover quiet + run1 + run2. Old
    runs used n=50 sweep/3 repeats under shared load; quiet uses n=200/5 repeats —
    ranges mix load/noise and design changes and are robustness bands, not pure
    repeatability.
  - **Quiet primary headline numbers (detail in `latency_summary.md`):** within-CoT
    measured speedup (quiet) is 0.69–0.72× at T=0 (cached slower) and 1.07–1.52×
    for T≥2 vs analytic 2.80–7.98×; T=0/T=1 cached slower or near parity. Direct
    headline forward-only ms (quiet, IID / OOD_MID / OOD_LONG): looped_r8 1.43 /
    1.57 / 1.77; looped_r2 0.54 / 0.48 / 0.57; std_c_r8 1.43 / 1.59 / 1.66;
    std_c_r2 0.44 / 0.52 / 0.50; std_p 0.29 / 0.26 / 0.32; hrt 2.23 / 2.22 / 2.18;
    looped_adaptive 0.94 / 1.89 / 2.78; looped_adaptive_aux 0.86 / 1.99 / 2.86.
    Quiet matched-50% implemented ratios (CoT cached decode ÷ direct forward):
    looped_r8 1.33 / 1.85 / 1.74 (IID/OOD_MID/OOD_LONG); looped_adaptive 1.67 /
    2.14 / 2.40; looped_adaptive_aux 1.78 / 2.12 / 2.04 — all >1 (CoT more
    expensive), cross-run ranges e.g. looped_r8 1.33–2.16× IID, 1.52–2.03×
    OOD_MID, 1.74–2.01× OOD_LONG. Quiet matched-50% no-cache ratio for looped_r8
    IID is 0.96× (slightly <1; old runs 1.15–1.33×) — the only basis/cell where
    CoT appears cheaper, driven by quiet T=0 no-cache = 0.553 ms vs direct matched
    cost 0.578 ms; implemented real KV cache remains 1.33×. All 80% cells are n/r.
  - T=32/64 excluded from official accuracy-curve interpolation (no official
    full-split accuracy; plateau-equivalent for voluntary markers). These are
    single-stream CPU microbenchmark ratios, **not** production throughput/energy/GPU.

## Tests (`test_cost.py`)

`python -m pytest phase3/cost/test_cost.py -q -p no:cacheprovider` — **21 tests**
(synthetic small standard models, CLI/reconcile helpers, optional real `cot_l2`
smoke):
- prefill last-position and incremental step logits match full no-cache forward
  at absolute positions (atol/rtol 1e-5), cache shapes/memory/reset;
- cached vs no-cache synthetic outputs/costs across T=0,1,2,4; decision logits/
  allclose/argmax/prefill checks;
- deterministic forced-marker protocol with cache/head/step accounting; T=0
  forced marker with skipped prefill head;
- voluntary marker; allowed-token masking; full-vocab tie-breaking;
- strict context guard matches Phase 2 rejection; dynamic relaxed mode completes
  when actual voluntary path fits, flags/excludes overflow, raises when overflow
  skipping disabled;
- relaxed no-cache mirror equals Phase 2 `generate_cot` on strict budgets;
- protocol invariants and `cot_inference_costs` formulas;
- benchmark CLI: sweep defaults equal headline/CoT subset; quiet flags
  (`--direct-sweep-n-examples 200`, `--direct-sweep-repeats 5`, `--output-file`)
  and legacy `50/3` reproduction; reconcile `--primary-run`, duplicate-run
  discovery/dedupe, cross-run ratio ranges, verification budget stats;
- real `cot_l2__s0` cached vs no-cache smoke at T=0,8,16 + logits.

## Caveats and limitations

- **CPU microbenchmark, single stream, batch=1:** absolute latencies are for one
  example at a time on this machine; no batching, GPU, serving throughput,
  memory-bandwidth modeling, or energy measurement. Not production latency claims.
- **Shared machine / primary run selection:** old run1/run2 were recorded under
  concurrent CPU load and different sweep design (n=50/3), with ~10–20% absolute
  drift. The quiet rerun is primary (336.0 s) but still recorded residual CPU
  load 29.1% at start / 41.5% after CoT / 16.2% after Direct / 17.0% at end, and
  some direct rows have higher repeat SD (e.g. hrt IID SD 0.55 ms; OOD_LONG T=64
  cached SD 0.56 ms); old runs retained as robustness provenance and cross-run
  ranges. `torch.set_num_threads(1)` default avoids tiny-op thread-synchronization
  overhead; other thread counts change absolute latencies and may change
  cached/no-cache ratios.
- **Tiny model overhead & within-CoT separation:** at `cot_l2` scale (2 layers,
  d=64), Python/dispatch, LayerNorm/softmax/GELU, cache writes and small-op
  overhead dominate; analytic matmul FLOPs massively overpredict within-CoT KV
  speedups. T=0 cached is slower than one no-cache forward. Within-CoT KV speedup
  is distinct from matched-validity CoT/direct cost ratios; analytic optimistic-KV
  predicts CoT near parity/cheaper at matched 50% validity while measured CPU
  timings show CoT more expensive than direct.
- **Timing scope mismatch:** CoT timing is end-to-end decode loop + selection +
  bookkeeping; direct timing is forward-only prebuilt tensors (excludes
  argmax/accuracy pass). Matched-validity measured ratios are not apples-to-apples.
- **Accuracy provenance:** official 3-seed full-split mean raw accuracy is paired
  with seed-0 subset latency; subset accuracy sanity-only, never headline/matching.
- **Raw-accuracy matched-validity artifact:** 50% crossings occur at low t / T=0
  due to cycle coincidence/lucky guesses; not genuine long-horizon solve claims.
  All 9 pair×split cells at 80% are n/r (IID direct <80%; OOD neither <80%).
- **T=32/64:** strict guard rejects full splits; T=64 strict guard impossible
  (13+64+1=78>48). Dynamic context guard: 14/90,000 verification examples
  overflow-excluded (7 each at T=32/64); conditional on completion; verification
  compared 17,993/budget, 17,110/17,993 official-crosschecked per budget, 883/
  budget via relaxed mirror; benchmark T=32/64 subsets differ from T≤16.
- **Direct cache/aliases/adaptive:** direct single-token output makes incremental
  KV cache irrelevant; analytic KV FLOPs for direct are tiny non-last-head savings
  only. `looped_r2` = 40,000-param looped_r8 at t=2; `std_c_r2` = std_c_r8
  (8 blocks / 274,304 params) early-exit t=2; `looped_r8_aux` extra. Adaptive-k
  rows run oracle prompt horizon k (mean 4.5/10.5/14.5 loops), not learned
  halting/adaptive judging.
- **Float parity:** **89,985/89,986 exact** greedy outputs (exact rate
  0.9999889); **tie-aware 100%** counting the single diagnosed float32 near-tie
  (seed 2 IID T=0 example 184; margins 2.38e-6/1.43e-6, max logit diff 2.38e-6,
  allclose, official prediction matches no-cache); max decision-logit diff
  1.24e-5 (order 1e-6–1e-5). Exact greedy parity is not claimed at that near-tie.
- **CSV naming:** `cot_latency_by_timed_seed.csv` replaces legacy misleading
  `cot_latency_all_seeds.csv` (seed-0-only despite name; archived as
  `legacy_cot_latency_all_seeds_run1.csv`); new file still contains only actually
  timed seeds (seed 0 in default/quiet runs), not all verification seeds.
- **Verification uses all 3 seeds** (90,000 requested; 89,986 compared; 14
  overflow-excluded; 89,985/89,986 exact, tie-aware 100%); latency timing uses
  seed 0 checkpoints (official architecture identical across seed checkpoints;
  absolute ms drift by CPU/load). Verification was not rerun for the quiet cost
  benchmark and is unchanged; acknowledged parity wording remains qualified.
