# Phase 3 summary - phase3_official

- Config: `D:\repos\NovelAI\looped-latent-poc\phase3\configs\official.json`
- Output: `D:\repos\NovelAI\looped-latent-poc\results\phase3\official`
- Generated: 2026-12-27T04:21:49Z
- Device requested `auto` -> selected `cpu`; total wall time 57.1m
- Seeds (indices): [0, 1, 2]; base seed 20261226
- Completed runs: 21

## Clean table-disjoint data

- Schema `phase3-clean-table-disjoint-v1`; pool rule: random.Random(base_seed + pool_seed_offset).shuffle(list(range(46656))); first train_pool_size IDs sorted -> train pool, remaining sorted -> eval pool
- Pool seed 20270227; train pool 31104 tables (sha256 `cefcbc6e8399f37d...`), eval pool 15552 tables (sha256 `d405eadc514f9c25...`); pools disjoint.
- Sizes: train=12000, iid=2000, ood_mid=2000, ood_long=2000
- `iid` k histogram {'1': 250, '2': 250, '3': 250, '4': 250, '5': 250, '6': 250, '7': 250, '8': 250}; unique tables 1892, unique (table,start) 1978, mean prompts/unique table 1.057, max prompts per table 3
- `ood_mid` k histogram {'9': 500, '10': 500, '11': 500, '12': 500}; unique tables 1893, unique (table,start) 1984, mean prompts/unique table 1.057, max prompts per table 2
- `ood_long` k histogram {'13': 500, '14': 500, '15': 500, '16': 500}; unique tables 1883, unique (table,start) 1988, mean prompts/unique table 1.062, max prompts per table 3
- Prompt-key overlaps: {'train__iid': 0, 'train__ood_mid': 0, 'train__ood_long': 0, 'iid__ood_mid': 0, 'iid__ood_long': 0, 'ood_mid__ood_long': 0}; table-ID overlaps: {'train__iid': 0, 'train__ood_mid': 0, 'train__ood_long': 0} (all zero).
- Pool usage: train pool unused 21096, eval pool unused 10541; train tables inside eval pool = 0, eval tables inside train pool = 0.

## Conditions

| Condition | Arch / kind | Config | Params (base + halt head = total) | t_max / loops |
|---|---|---|---|---:|
| looped_adaptive_aux | looped_adaptive_aux / base | eval_mode=adaptive_k, aux={'mode': 'adaptive_k', 'lambda': 1.0}, hrt=None | 40000 | 8 (headline None) |
| looped_adaptive | looped_adaptive / base | eval_mode=adaptive_k, aux=None, hrt=None | 40000 | 8 (headline None) |
| looped_r8 | looped / base | eval_mode=fixed_t, aux=None, hrt=None | 40000 | 8 (headline 8) |
| std_c_r8 | standard / base | eval_mode=fixed_t, aux=None, hrt=None | 274304 | 8 (headline 8) |
| cot_l2 | standard / base | eval_mode=fixed_t, aux=None, hrt=None | 73472 | 2 (headline 2) |
| halt_ponder_aux_b0 | halting / halting | scheme=ponder, beta=0.0, aux_lambda=1.0, lambda_h=1.0, final_ce_weight=0.0, threshold=0.5 | 40000 + 4161 = 44161 | 16 |
| halt_bce_lh2 | halting / halting | scheme=bce, beta=0.0, aux_lambda=0.0, lambda_h=2.0, final_ce_weight=0.0, threshold=0.5 | 40000 + 4161 = 44161 | 16 |

## Explicit-k learned halting (hard halt)

Hard-halt inference uses the learned hazards: Ponder = first t with cumulative halting mass >= threshold (fallback T_max); BCE = first t with sigmoid(hazard_t) >= threshold (fallback T_max); answer = argmax VALUE-class logits z_t at halted step. No oracle loop schedule is used at inference. Cells show mean +/- sample SD [min, max] across seeds when >1 seed (single seed: plain value). Non-coincident accuracy excludes examples with t* < k where returning f^{t*}(s) already equals f^k(s); mixture accuracy uses all T_max loops (Ponder only, not saved compute).

### Halting - iid

| Condition | Accuracy | Non-coincident | Mixture | mean t* | mean k | mean abs(t*-k) | under / exact / over halt | E[t] | Halt entropy (nats) | Loops saved vs T_max | No-cache FLOPs | KV-cache FLOPs* |
|---|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| halt_ponder_aux_b0 | 74.3 +/- 2.7% [71.5, 77.0] | 74.0 +/- 3.0% [70.8, 76.8] | 74.3 +/- 2.8% [71.5, 77.0] | 9.69 +/- 0.30 [9.43, 10.02] | 4.50 +/- 0.00 [4.50, 4.50] | 5.25 +/- 0.28 [5.06, 5.57] | 2.2% / 3.9% / 93.9% | 9.64 +/- 0.29 [9.39, 9.96] | 0.93 +/- 0.11 [0.83, 1.04] | 39.4% | 1.157e+07 | 1.147e+07 |
| halt_bce_lh2 | 43.8 +/- 11.0% [31.2, 51.6] | 43.8 +/- 11.0% [31.2, 51.6] | - | 4.51 +/- 0.01 [4.50, 4.53] | 4.50 +/- 0.00 [4.50, 4.50] | 0.01 +/- 0.01 [0.00, 0.03] | 0.0% / 99.8% / 0.2% | 4.68 +/- 0.27 [4.50, 4.99] | 0.09 +/- 0.07 [0.03, 0.16] | 71.8% | 5.733e+06 | 5.634e+06 |

\* KV-cache FLOPs are an optimistic analytic hypothetical, not implemented runtime. Hard-halt FLOPs include t* block passes, one LM head (Phase 2 convention), and t* halting-head evaluations.

### Halting - ood_mid

| Condition | Accuracy | Non-coincident | Mixture | mean t* | mean k | mean abs(t*-k) | under / exact / over halt | E[t] | Halt entropy (nats) | Loops saved vs T_max | No-cache FLOPs | KV-cache FLOPs* |
|---|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| halt_ponder_aux_b0 | 66.8 +/- 1.4% [65.2, 68.0] | 55.5 +/- 3.7% [51.4, 58.5] | 66.8 +/- 1.4% [65.3, 68.0] | 9.83 +/- 0.36 [9.42, 10.11] | 10.50 +/- 0.00 [10.50, 10.50] | 2.65 +/- 0.14 [2.50, 2.77] | 62.3% / 10.1% / 27.6% | 9.78 +/- 0.37 [9.37, 10.06] | 0.99 +/- 0.06 [0.93, 1.05] | 38.6% | 1.597e+07 | 1.583e+07 |
| halt_bce_lh2 | 47.2 +/- 11.1% [34.5, 55.1] | 29.9 +/- 7.3% [21.6, 34.8] | - | 7.53 +/- 0.09 [7.47, 7.63] | 10.50 +/- 0.00 [10.50, 10.50] | 3.24 +/- 0.15 [3.07, 3.36] | 94.6% / 3.5% / 2.0% | 7.64 +/- 0.22 [7.50, 7.89] | 0.18 +/- 0.13 [0.10, 0.33] | 52.9% | 1.222e+07 | 1.208e+07 |

\* KV-cache FLOPs are an optimistic analytic hypothetical, not implemented runtime. Hard-halt FLOPs include t* block passes, one LM head (Phase 2 convention), and t* halting-head evaluations.

### Halting - ood_long

| Condition | Accuracy | Non-coincident | Mixture | mean t* | mean k | mean abs(t*-k) | under / exact / over halt | E[t] | Halt entropy (nats) | Loops saved vs T_max | No-cache FLOPs | KV-cache FLOPs* |
|---|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| halt_ponder_aux_b0 | 63.9 +/- 1.4% [62.3, 64.8] | 45.3 +/- 6.7% [40.8, 53.0] | 63.9 +/- 1.3% [62.4, 64.8] | 9.42 +/- 0.42 [8.97, 9.80] | 14.50 +/- 0.00 [14.50, 14.50] | 5.40 +/- 0.25 [5.15, 5.65] | 88.3% / 3.2% / 8.5% | 9.37 +/- 0.40 [8.94, 9.75] | 0.96 +/- 0.08 [0.90, 1.05] | 41.1% | 1.829e+07 | 1.813e+07 |
| halt_bce_lh2 | 44.3 +/- 8.8% [35.1, 52.5] | 25.0 +/- 7.0% [18.0, 32.0] | - | 6.17 +/- 0.76 [5.51, 7.00] | 14.50 +/- 0.00 [14.50, 14.50] | 8.33 +/- 0.75 [7.51, 8.99] | 99.9% / 0.0% / 0.0% | 6.25 +/- 0.74 [5.52, 6.99] | 0.20 +/- 0.15 [0.05, 0.35] | 61.4% | 1.205e+07 | 1.189e+07 |

\* KV-cache FLOPs are an optimistic analytic hypothetical, not implemented runtime. Hard-halt FLOPs include t* block passes, one LM head (Phase 2 convention), and t* halting-head evaluations.

### Halting - accuracy and loop counts by k (mean over seeds)

Cells: accuracy (raw), or raw / non-coincident when they differ; `t*` is mean halted loops. Full per-k tables in `halting_by_k.csv` / `halting_by_k_aggregates.csv`.

#### iid by k

| Condition | k=1 | k=2 | k=3 | k=4 | k=5 | k=6 | k=7 | k=8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| halt_ponder_aux_b0 | 99.2% (t*=5.6) | 83.9% (t*=7.9) | 72.0% (t*=10.5) | 69.3% (t*=11.1) | 69.9% (t*=10.9) | 64.1% / 64.0% (t*=10.6) | 65.6% / 64.6% (t*=10.5) | 70.1% / 68.1% (t*=10.4) |
| halt_bce_lh2 | 27.2% (t*=1.0) | 40.4% (t*=2.0) | 47.1% (t*=3.0) | 52.0% (t*=4.0) | 44.4% (t*=5.0) | 43.9% / 43.8% (t*=6.0) | 46.4% (t*=7.0) | 49.2% / 49.1% (t*=8.1) |

#### ood_mid by k

| Condition | k=9 | k=10 | k=11 | k=12 |
|---|---:|---:|---:|---:|
| halt_ponder_aux_b0 | 67.3% / 62.3% (t*=10.2) | 66.1% / 54.4% (t*=10.0) | 68.9% / 51.5% (t*=9.6) | 65.1% / 48.3% (t*=9.4) |
| halt_bce_lh2 | 47.3% / 34.6% (t*=8.7) | 49.4% / 28.8% (t*=8.1) | 48.3% / 19.0% (t*=7.0) | 43.9% / 19.6% (t*=6.4) |

#### ood_long by k

| Condition | k=13 | k=14 | k=15 | k=16 |
|---|---:|---:|---:|---:|
| halt_ponder_aux_b0 | 63.5% / 44.2% (t*=9.5) | 66.3% / 51.2% (t*=9.6) | 64.6% / 45.8% (t*=9.4) | 61.1% / 39.0% (t*=9.1) |
| halt_bce_lh2 | 46.6% / 28.1% (t*=6.3) | 41.4% / 20.9% (t*=6.1) | 45.3% / 25.5% (t*=6.2) | 43.8% / 22.8% (t*=6.2) |

### Halting - loop-wise answer accuracy vs hold target x_{min(t,k)} (mean over seeds, IID)

Accuracy of argmax z_t against x_{min(t,k)} at each loop t (training-time readout quality; full curves for all splits in `halting_loop_target_accuracy.csv`).

| Condition | t=1 | t=2 | t=3 | t=4 | t=5 | t=6 | t=7 | t=8 | t=9 | t=10 | t=11 | t=12 | t=13 | t=14 | t=15 | t=16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| halt_ponder_aux_b0 | 42.8% | 61.6% | 70.2% | 71.4% | 74.2% | 73.5% | 73.6% | 74.1% | 74.4% | 74.5% | 74.3% | 74.4% | 74.1% | 74.1% | 74.0% | 74.0% |
| halt_bce_lh2 | 26.9% | 40.6% | 45.7% | 47.6% | 47.6% | 47.3% | 47.7% | 47.7% | 47.8% | 47.7% | 47.8% | 47.4% | 47.2% | 47.4% | 47.3% | 47.0% |

## Clean-split baselines - direct headline accuracy

Headline t: `k` = adaptive k loops per example (oracle horizon, raw = non-coincident); integer = fixed loops/blocks. Mean +/- SD [min, max] over seeds.

| Condition | t | Params | IID raw | IID non-coinc | OOD_MID raw | OOD_MID non-coinc | OOD_LONG raw | OOD_LONG non-coinc | IID no-cache FLOPs |
|---|---:|---:|---|---|---|---|---|---|---:|
| looped_adaptive_aux | k | 40000 | 66.5 +/- 1.8% [65.1, 68.5] | 66.5 +/- 1.8% [65.1, 68.5] | 64.0 +/- 1.3% [62.5, 64.8] | 64.0 +/- 1.3% [62.5, 64.8] | 59.6 +/- 2.2% [57.2, 61.7] | 59.6 +/- 2.2% [57.2, 61.7] | 5.680e+06 |
| looped_adaptive | k | 40000 | 59.1 +/- 2.8% [57.3, 62.3] | 59.1 +/- 2.8% [57.3, 62.3] | 57.9 +/- 3.1% [55.4, 61.3] | 57.9 +/- 3.1% [55.4, 61.3] | 54.9 +/- 1.8% [53.6, 57.0] | 54.9 +/- 1.8% [53.6, 57.0] | 5.680e+06 |
| looped_r8 | 8 | 40000 | 59.5 +/- 1.8% [57.4, 60.9] | 59.5 +/- 1.8% [57.4, 60.9] | 60.7 +/- 2.3% [58.5, 63.1] | 33.3 +/- 1.9% [31.4, 35.2] | 56.8 +/- 3.1% [54.3, 60.2] | 34.7 +/- 3.1% [32.1, 38.2] | 9.325e+06 |
| std_c_r8 | 8 | 274304 | 55.6 +/- 1.0% [54.5, 56.4] | 55.6 +/- 1.0% [54.5, 56.4] | 56.6 +/- 2.7% [53.5, 58.5] | 32.9 +/- 1.3% [31.4, 33.7] | 53.8 +/- 3.5% [49.9, 56.7] | 34.8 +/- 1.5% [33.2, 36.2] | 9.325e+06 |

Full fixed-t sweep rows for baselines are in `direct_metrics.csv` (per run) and `summary.json -> direct_rows`; `direct_headline_aggregates.csv` has the multi-seed headline aggregates.

## Clean-split baselines - CoT (by trace budget)

Cells: final accuracy mean [min, max] across seeds (single seed: plain mean); full mean/SD/range for all metrics in `cot_metrics.csv` / `summary.json -> aggregates.cot`.

| Condition | T | IID final | OOD_MID final | OOD_LONG final | IID trace len | IID prefix exact | IID step acc | IID FLOPs no-cache / KV* |
|---|---:|---|---|---|---:|---:|---:|---:|
| cot_l2 | 0 | 61.9% [59.6, 65.0] | 50.3% [49.5, 51.5] | 44.8% [40.0, 48.3] | 0.00 | 100.0% | - | 2.565e+06 / 2.451e+06 |
| cot_l2 | 1 | 70.8% [68.2, 74.2] | 53.6% [50.3, 56.1] | 47.0% [41.9, 53.2] | 0.88 | 97.1% | 96.7% | 5.112e+06 / 2.581e+06 |
| cot_l2 | 2 | 79.3% [77.7, 82.3] | 55.3% [51.7, 57.4] | 46.8% [41.6, 53.2] | 1.62 | 97.1% | 96.9% | 7.543e+06 / 2.693e+06 |
| cot_l2 | 4 | 88.1% [85.7, 92.0] | 56.9% [50.9, 60.8] | 46.1% [39.6, 53.2] | 2.75 | 97.1% | 97.2% | 1.183e+07 / 2.862e+06 |
| cot_l2 | 8 | 93.0% [89.4, 99.9] | 58.2% [56.4, 59.2] | 46.7% [41.4, 53.2] | 3.50 | 97.1% | 97.3% | 1.644e+07 / 2.978e+06 |
| cot_l2 | 12 | 93.0% [89.4, 99.9] | 58.3% [56.4, 59.2] | 47.6% [44.0, 53.2] | 3.50 | 97.1% | 97.3% | 1.644e+07 / 2.978e+06 |
| cot_l2 | 16 | 93.0% [89.4, 99.9] | 58.2% [56.4, 59.2] | 48.1% [45.5, 53.2] | 3.50 | 97.1% | 97.3% | 1.644e+07 / 2.978e+06 |

\* KV-cache FLOPs are analytic hypotheticals, not implemented runtime.

## Cost conventions

- **flop_convention**: 1 multiply-add = 2 FLOPs; matmuls only (QKV, attention scores, attention weighted sum, output proj, FFN, LM head)
- **excluded**: embeddings, sinusoidal encodings, LayerNorm, softmax, GELU, dropout, bias adds, sampling
- **no_cache**: matches actual no-cache generation: every forward call runs all blocks over the full growing context and the head over all positions
- **kv_cache_hypothetical**: not implemented at runtime: prefill counts all prompt tokens through all blocks plus a last-position head only when a token is sampled from prefill (trace budget > 0); every incremental step counts per-token projections/FFN + attention over the current cache; head only at positions sampled from; forced/emitted tokens extend the cache and are processed as context; final emitted answer token is not processed
- **direct**: single forward call at prompt length P (no generated token is fed back; the one-token answer ends decoding)
- **halting_base**: direct_inference_costs(prompt_len, t*, spec): t* block passes over the prompt plus one LM head (same conventions as Phase 2 direct; counts the halted-step answer readout conservatively)
- **halting_head**: adds t* * (4*d_model*halt_hidden + 2*halt_hidden) FLOPs: the two linear layers of the halting head (2d -> H -> 1) evaluated at the QUERY position for every loop 1..t* needed to make halt decisions; concat/GELU excluded
- **mixture**: Ponder mixture accuracy uses all T_max loops and is not charged to hard-halt costs

## Training summary

| Run | Kind | Samples | Epochs | Final loss | Train s | Eval s | Device |
|---|---|---:|---:|---:|---:|---:|---|
| looped_adaptive_aux__s0 | base | 12000 | 40 | 1.1403 | 107.5 | 6.7 | cpu |
| looped_adaptive_aux__s1 | base | 12000 | 40 | 1.2216 | 108.5 | 6.8 | cpu |
| looped_adaptive_aux__s2 | base | 12000 | 40 | 1.0050 | 109.9 | 6.9 | cpu |
| looped_adaptive__s0 | base | 12000 | 40 | 0.7577 | 101.9 | 7.3 | cpu |
| looped_adaptive__s1 | base | 12000 | 40 | 0.6144 | 99.9 | 6.9 | cpu |
| looped_adaptive__s2 | base | 12000 | 40 | 0.7076 | 94.7 | 6.9 | cpu |
| looped_r8__s0 | base | 12000 | 40 | 0.7150 | 116.8 | 6.1 | cpu |
| looped_r8__s1 | base | 12000 | 40 | 0.6197 | 116.3 | 6.0 | cpu |
| looped_r8__s2 | base | 12000 | 40 | 0.6394 | 116.7 | 6.0 | cpu |
| std_c_r8__s0 | base | 12000 | 40 | 0.6027 | 131.4 | 2.5 | cpu |
| std_c_r8__s1 | base | 12000 | 40 | 0.7074 | 129.5 | 2.5 | cpu |
| std_c_r8__s2 | base | 12000 | 40 | 0.7299 | 132.8 | 2.5 | cpu |
| cot_l2__s0 | base | 17295 | 20 | 0.0493 | 35.6 | 5.2 | cpu |
| cot_l2__s1 | base | 17295 | 20 | 0.0971 | 34.3 | 7.9 | cpu |
| cot_l2__s2 | base | 17295 | 20 | 0.1055 | 34.6 | 5.2 | cpu |
| halt_ponder_aux_b0__s0 | halting | 12000 | 40 | 0.9355 | 291.3 | 1.3 | cpu |
| halt_ponder_aux_b0__s1 | halting | 12000 | 40 | 0.7439 | 289.7 | 1.4 | cpu |
| halt_ponder_aux_b0__s2 | halting | 12000 | 40 | 0.7993 | 274.0 | 1.3 | cpu |
| halt_bce_lh2__s0 | halting | 12000 | 40 | 1.1676 | 272.1 | 1.2 | cpu |
| halt_bce_lh2__s1 | halting | 12000 | 40 | 1.5301 | 312.8 | 1.4 | cpu |
| halt_bce_lh2__s2 | halting | 12000 | 40 | 1.0698 | 420.2 | 1.3 | cpu |

## Output files and summary schema

- `summary.json` (`phase3-summary-v1`): `meta` (config, device, wall time, conditions, clean split, cost conventions), `clean_split`, `runs`, `halting_rows` (per-run x split), `halting_by_k_rows`, `halting_loop_target_rows`, `direct_rows` (baselines), `cot_rows` (baselines), `aggregates` (`halting`, `halting_by_k`, `halting_loop_target_accuracy`, `direct_headline`, `cot`; each with mean, SD, min, max, n_seeds and values where useful), `aggregates_schema`.
- CSVs: `training_runs.csv`, `halting_metrics.csv`, `halting_by_k.csv`, `halting_loop_target_accuracy.csv`, `halting_aggregates.csv`, `halting_by_k_aggregates.csv`, `halting_loop_target_aggregates.csv`; baseline CSVs `direct_metrics.csv`, `direct_headline_aggregates.csv`, `cot_metrics.csv` when baselines are present.
- Per-run artifacts: `conditions/<run_id>.{json,npz}`, `checkpoints/<run_id>.pt`, `data/{train,iid,ood_mid,ood_long}.npz` + `data/split_meta.json` (clean table-disjoint metadata), `run_meta.json`, `run_timings.json`, `run.log`.

## Caveats / notes

- Clean table-disjoint split: train prompts use only train-pool tables; IID/OOD_MID/OOD_LONG use only disjoint eval-pool tables; prompt keys `(table_id,start,k)` are unique with zero overlap; eval splits are identical across train sizes and a smaller train set is a prefix of a larger one.
- Halting training uses oracle information: PonderNet-style schemes use the final VALUE target and optional loop-wise oracle iterates `x_{min(t,k)}`; Halt-BCE uses loop-wise oracle iterates and halt labels `1[t=k]`. No oracle loop schedule is supplied at inference; only learned hazards + threshold decide t*.
- Answer logits z_t are restricted to the 6 VALUE classes; inference emits argmax over those classes at the halted step. Ponder mixture accuracy uses all T_max loops and is reported separately (not saved compute); BCE has no mixture prediction.
- Non-coincident accuracy for halting uses each example's actual t*: examples with t* < k are excluded when f^{t*}(s) = f^k(s); raw accuracy includes them.
- Halting-head cost is included analytically as t* halting-head evaluations at QUERY; base block/head costs follow Phase 2 conventions. KV-cache numbers are optimistic analytic hypotheticals, not implemented runtime.
- n=3 is descriptive; use ranges/SDs rather than significance claims. Baseline conditions on the clean split are retrained, not reused from Phase 2.

