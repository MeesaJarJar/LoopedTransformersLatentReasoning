# Phase 2 replication: coloring seeds + KV-cache cost sensitivity

Scope: replicate the Phase 1 **coloring** experiment (Claim B cost, Claim C diversity + toy probes) with two extra
training seeds and add an explicitly-labelled, optimistic, analytic KV-cache-aware cost sensitivity. No geometry is run,
and no Phase 1 / other Phase 2 files are modified.

## Seeds

| Seed | Role | Config | Output dir |
|---:|---|---|---|
| 20261226 | Official Phase 1 run (read-only input) | `configs/default.json` | `results/default/` |
| 20261227 | Replication 1 | `phase2/replication/configs/replication_seed_20261227.json` | `results/phase2/replication/seed_20261227/` |
| 20261228 | Replication 2 | `phase2/replication/configs/replication_seed_20261228.json` | `results/phase2/replication/seed_20261228/` |

Both replication configs are exact copies of `configs/default.json` except `name`, `seed`, and `output_dir`.
Every modeling, training, data and evaluation setting is unchanged. **Each seed's coloring dataset is regenerated with that
seed** (`src.tasks_coloring.build_coloring_datasets(cfg, seed)` uses `seed + 22000` for the train/val/test split, and
`src.exp_coloring` uses `train_seed = seed + 600`), so the 12,000/500/1,000 train/val/test graphs differ across seeds.
Per-seed splits therefore differ, and the SD/range reported across seeds includes **data-sampling variance** as well as
training-seed variance (initialisation and minibatch order). Direct training is deterministic given data/init, but direct
rows need not be identical across seeds because splits and initialisation/order differ. The different per-seed test splits
also change the 200 selected test graphs and hence the probe candidate counts per seed (candidates 3,223 / 3,184 / 3,191;
train 2,249 / 2,234 / 2,238; test 974 / 950 / 953 for seeds 20261226 / 20261227 / 20261228).

## Commands (run from the project root `D:\repos\NovelAI\looped-latent-poc`)

```powershell
# 1. Two replication seeds, sequentially. --only diversity prepends coloring in src.run_all
#    (coloring + diversity/probes, no geometry). Logs are redirected to run.log in each seed dir.
D:\python312\python.exe -m src.run_all --config phase2/replication/configs/replication_seed_20261227.json --only diversity --device auto *> results\phase2\replication\seed_20261227\run.log
D:\python312\python.exe -m src.run_all --config phase2/replication/configs/replication_seed_20261228.json --only diversity --device auto *> results\phase2\replication\seed_20261228\run.log

# 2. Aggregate the official + two replication seeds (coloring, no-cache cost, diversity, probes).
D:\python312\python.exe -m phase2.replication.aggregate_replication

# 3. Re-evaluate all saved checkpoints and compute the optimistic KV-cache analytic sensitivity.
D:\python312\python.exe -m phase2.replication.kv_cost_sensitivity

# 4. Sanity tests for cost formulas and output invariants (-p no:cacheprovider avoids touching root .pytest_cache).
D:\python312\python.exe -m pytest phase2/replication/test_replication.py -q -p no:cacheprovider
```

`aggregate_replication.py` verifies its recomputed official-seed (20261226) no-cache interpolation against
`results/default/summary.json` before trusting the aggregation. `kv_cost_sensitivity.py` verifies, for every seed and
every condition/budget, that greedy re-evaluation of the saved checkpoints reproduces validity, no-cache mean FLOPs and
CoT trace/marker rates from the saved per-condition JSONs, and fails loudly on any mismatch.

## Outputs (`results/phase2/replication/`)

- `seed_20261227/`, `seed_20261228/`: standard `src.run_all` output directories (coloring condition JSONs + checkpoints,
  diversity/probe JSONs, `summary.json`/`summary.md`, CSVs, `run.log`, `run_meta.json`, `run_timings.json`, `wall_time.txt`).
- `replication_summary.json` / `replication_summary.md`: 3-seed per-condition coloring validity/FLOPs, matched-validity
  no-cache cost ratios (50% and 80%, per seed + 3-seed mean curve + mean/range/SD), 11 diversity rows, 11 probe rows,
  official verification record, explicit caveats. Probe sample counts (`n_candidates`, `n_train`, `n_test`) are recorded
  per seed and per row under `probes[].counts` (with mean/min/max/range/SD), plus `probes.counts_by_seed` and a
  `counts_note`, because counts vary by seed with the regenerated dataset split.
- `coloring_replication.csv`, `cost_ratios_no_cache.csv`, `cost_curves_no_cache.csv`,
  `diversity_replication.csv`, `probes_replication.csv` (per-seed probe counts appear as `n_candidates_seed_<seed>`,
  `n_train_seed_<seed>`, `n_test_seed_<seed>` plus mean/min/max/range/SD).
- `kv_sensitivity.json` / `kv_sensitivity.md`: per-row validity, no-cache and optimistic-cached FLOPs, per-seed cached
  and no-cache matched-validity ratios, mean/range, verification and sanity checks. **Cached numbers are analytic
  hypotheticals, not measured runtime or an implemented decoder.**

## KV-cache convention (summary; full definition in `kv_cost_sensitivity.py` and `kv_sensitivity.md`)

Matmul-only FLOPs matching `src/flops.py` / `THEORY.md` PROP-COST-FORWARD and PROP-COST-KV: one multiply-add = 2 FLOPs;
embeddings, LayerNorm, softmax, GELU, dropout, biases, residual/loop-embedding adds, sampling, cache memory and bandwidth
are excluded.

- Prefill over `S` tokens: `F(S;L) = L*(8*S*d^2 + 4*S^2*d + 4*S*d*h) + 2*S*d*V` (LM head over all prefill positions).
- One cached decode token at total context length `S`: `F_dec(S;L) = L*(8*d^2 + 4*S*d + 4*d*h) + 2*d*V` for steps
  that sample a token; head omitted for a forced-marker cache-only feed.
- Direct: prefill `P=17`, then 5 decode feeds for answer tokens 1..5 (S=18..22); answer token 6 is not fed back.
- CoT `T=0` (forced marker appended to prompt): prefill `P+1=18`, then 5 colour feeds (S=19..23).
- CoT forced `T>0`: prefill `P`; `T` trace feeds `S=P+1..P+T` (heads only on feeds 1..T-1); marker feed `S=P+T+1`
  (head); 5 colour feeds `S=P+T+2..P+T+6` (heads).
- CoT voluntary marker after `m` trace tokens: prefill `P`; `m+6` decode feeds `S=P+1..P+m+6`, each with a head.

Costs are averaged over exact per-example realized paths (`trace_len`, `marker_emitted`, `forced_marker`).

## Caveats

- n=3 training seeds; means/ranges/SDs are descriptive, not high-powered CIs. SD is sample SD (ddof=1).
- Each seed's coloring dataset is regenerated with that seed, so per-seed train/test splits differ and the SD/range
  across seeds includes **data-sampling variance** as well as training-seed variance. Direct training is deterministic
  given data/init, but rows need not be identical across seeds; CoT rows can add path-dependent greedy variation.
  Probe candidate counts also vary across seeds because the selected 200 test graphs differ.
- Diversity metrics are conditional on validity under the fixed-valid-sample protocol and are not open-ended novelty.
- Phase 1 no-cache cost ratios (10.91x at 50%, 23.81x / 25.57x at 80% on the official seed) are inflated relative to
  optimistic KV-cached decoding; cached counts are analytic hypotheticals, not wall-clock. The CoT baseline is an
  8-layer model with oracle supervision, so the gap is not purely a looping-vs-serial effect.
