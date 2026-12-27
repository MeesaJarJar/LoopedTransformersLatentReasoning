# Phase 2 summary - official

- Config: `D:\repos\NovelAI\looped-latent-poc\phase2\configs\official.json`
- Output: `D:\repos\NovelAI\looped-latent-poc\results\phase2\official`
- Generated: 2026-12-26T22:59:19Z
- Device requested `auto` -> selected `cpu`; total wall time 41.7m
- Seeds (indices): [0, 1, 2]; base seed 20261226
- Completed runs: 27

## Conditions

| Condition | Arch | Target | Loops/blocks | d_model | d_ff | Params | Headline t |
|---|---|---|---:|---:|---:|---:|---:|
| looped_r8 | looped | direct | 8 | 64 | 128 | 40000 | 8 |
| looped_adaptive | looped_adaptive | direct | 8 | 64 | 128 | 40000 | k (adaptive) |
| looped_r8_aux | looped_aux | direct | 8 | 64 | 128 | 40000 | 8 |
| looped_adaptive_aux | looped_adaptive_aux | direct | 8 | 64 | 128 | 40000 | k (adaptive) |
| hrt | hrt | direct | 12 | 64 | 128 | 40000 | 12 |
| std_c_r8 | standard | direct | 8 | 64 | 128 | 274304 | 8 |
| std_p | standard_param_matched | direct | 1 | 64 | 128 | 40000 | 1 |
| cot_l1 | standard | cot | 1 | 64 | 128 | 40000 | 1 |
| cot_l2 | standard | cot | 2 | 64 | 128 | 73472 | 2 |

## Direct models - headline accuracy

Headline t is the model's full training depth (Looped R_train, Std_c depth, HRT R_train_max). For adaptive-k variants, headline runs exactly t = k loops per example (no single fixed t; listed as `k (adaptive)`). Cells show mean +/- sample SD across seeds with [min, max] across seeds when >1 seed (single seed: plain mean; min = max = mean; full per-seed values in `summary.json` / `direct_metrics.csv`).

Raw accuracy = final VALUE match. `non-coinc` = accuracy restricted to examples with k <= t or f^t(s) != f^k(s), i.e. excluding cycle-coincident examples where returning f^t(s) already equals f^k(s) by periodicity of the functional graph.

| Condition | Target t | Params | IID | IID non-coinc | OOD_MID | OOD_MID non-coinc | OOD_LONG | OOD_LONG non-coinc | IID FLOPs no-cache | IID FLOPs KV-cache* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| looped_r8 | 8 | 40000 | 64.5 +/- 5.1% [60.2, 70.1] | 64.5 +/- 5.1% [60.2, 70.1] | 60.6 +/- 1.5% [59.2, 62.2] | 34.7 +/- 1.9% [32.7, 36.4] | 61.0 +/- 1.8% [59.6, 63.0] | 35.4 +/- 2.6% [32.4, 37.1] | 9.325e+06 | 9.225e+06 |
| looped_adaptive | k (adaptive) | 40000 | 62.5 +/- 1.3% [61.2, 63.8] | 62.5 +/- 1.3% [61.2, 63.8] | 62.6 +/- 2.2% [60.1, 64.4] | 62.6 +/- 2.2% [60.1, 64.4] | 60.9 +/- 0.9% [59.9, 61.7] | 60.9 +/- 0.9% [59.9, 61.7] | 5.680e+06 | 5.581e+06 |
| looped_r8_aux | 8 | 40000 | 63.2 +/- 5.2% [57.9, 68.2] | 63.2 +/- 5.2% [57.9, 68.2] | 59.6 +/- 5.5% [53.5, 64.1] | 37.8 +/- 4.0% [34.0, 42.0] | 56.1 +/- 9.0% [46.6, 64.5] | 33.3 +/- 6.2% [26.5, 38.5] | 9.325e+06 | 9.225e+06 |
| looped_adaptive_aux | k (adaptive) | 40000 | 69.2 +/- 7.3% [61.9, 76.3] | 69.2 +/- 7.3% [61.9, 76.3] | 63.9 +/- 1.2% [62.7, 65.1] | 63.9 +/- 1.2% [62.7, 65.1] | 61.1 +/- 1.5% [59.4, 62.0] | 61.1 +/- 1.5% [59.4, 62.0] | 5.680e+06 | 5.581e+06 |
| hrt | 12 | 40000 | 59.0 +/- 1.7% [57.1, 60.3] | 59.0 +/- 1.7% [57.1, 60.3] | 59.6 +/- 3.0% [56.5, 62.3] | 59.6 +/- 3.0% [56.5, 62.3] | 61.0 +/- 3.0% [57.6, 62.8] | 33.7 +/- 1.6% [32.0, 35.2] | 1.393e+07 | 1.384e+07 |
| std_c_r8 | 8 | 274304 | 54.8 +/- 2.2% [52.8, 57.1] | 54.8 +/- 2.2% [52.8, 57.1] | 52.6 +/- 3.8% [48.7, 56.3] | 31.3 +/- 0.9% [30.4, 32.2] | 54.5 +/- 1.6% [53.0, 56.1] | 32.8 +/- 3.2% [29.9, 36.3] | 9.325e+06 | 9.225e+06 |
| std_p | 1 | 40000 | 55.1 +/- 1.6% [54.0, 57.0] | 46.6 +/- 1.8% [45.5, 48.7] | 53.3 +/- 0.8% [52.5, 54.1] | 45.7 +/- 2.1% [43.7, 47.9] | 48.6 +/- 4.4% [43.6, 51.9] | 39.4 +/- 3.6% [35.4, 42.3] | 1.258e+06 | 1.159e+06 |

\* KV-cache FLOPs are an optimistic analytic hypothetical, not implemented runtime. See cost conventions below.

## Direct models - loop / early-exit sweep

Mean accuracy over seeds by loop/early-exit count t. `*` marks the headline t. Looped models are evaluated with t sinusoidal loops (including t > R_train); standard models use the first t blocks (t <= depth). `raw` is final-answer accuracy; `adj` is accuracy on non-coincident examples only (k <= t or f^t(s) != f^k(s)). For t < k, raw accuracy can be high from cycle coincidence plus chance/lucky guesses (e.g. f^8(s) = f^14(s) on 2-cycles); adj removes the coincident examples.

### looped_r8

| t | IID raw | IID adj | OOD_MID raw | OOD_MID adj | OOD_LONG raw | OOD_LONG adj |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 34.1% | 28.9% | 34.9% | 30.0% | 30.0% | 25.8% |
| 2 | 48.3% | 37.8% | 47.6% | 32.6% | 46.2% | 30.8% |
| 3 | 56.6% | 45.4% | 55.9% | 33.9% | 54.7% | 33.4% |
| 4 | 60.4% | 53.8% | 59.4% | 33.3% | 57.8% | 32.7% |
| 5 | 62.6% | 56.9% | 60.8% | 34.9% | 59.9% | 34.2% |
| 6 | 63.4% | 60.2% | 60.8% | 35.8% | 61.0% | 36.2% |
| 7 | 64.1% | 62.3% | 61.0% | 33.6% | 61.2% | 36.2% |
| 8 * | 64.5% | 64.5% | 60.6% | 34.7% | 61.0% | 35.4% |
| 9 | 64.5% | 64.5% | 60.9% | 48.0% | 61.1% | 37.9% |
| 10 | 64.3% | 64.3% | 60.8% | 54.0% | 60.6% | 34.4% |
| 12 | 64.0% | 64.0% | 60.1% | 60.1% | 59.9% | 35.2% |
| 14 | 63.0% | 63.0% | 59.5% | 59.5% | 59.4% | 53.1% |
| 16 | 61.8% | 61.8% | 58.6% | 58.6% | 58.7% | 58.7% |

### looped_adaptive

| t | IID raw | IID adj | OOD_MID raw | OOD_MID adj | OOD_LONG raw | OOD_LONG adj |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 41.3% | 32.2% | 40.8% | 30.5% | 39.6% | 29.0% |
| 2 | 55.9% | 44.8% | 55.9% | 38.4% | 56.6% | 37.7% |
| 3 | 59.8% | 48.1% | 60.6% | 38.4% | 61.5% | 37.5% |
| 4 | 60.7% | 52.1% | 62.3% | 34.1% | 62.3% | 34.4% |
| 5 | 60.9% | 54.5% | 62.6% | 35.7% | 62.5% | 36.3% |
| 6 | 61.4% | 57.0% | 62.7% | 34.4% | 62.6% | 33.2% |
| 7 | 61.1% | 58.9% | 62.5% | 35.3% | 62.2% | 35.2% |
| 8 | 61.2% | 61.2% | 63.0% | 33.9% | 62.3% | 33.6% |
| 9 | 60.7% | 60.7% | 62.8% | 48.6% | 62.2% | 34.3% |
| 10 | 60.2% | 60.2% | 62.9% | 55.2% | 62.0% | 32.8% |
| 11 | 60.1% | 60.1% | 62.7% | 58.9% | 61.6% | 33.7% |
| 12 | 59.6% | 59.6% | 62.6% | 62.6% | 61.7% | 32.2% |
| 13 | 59.4% | 59.4% | 62.6% | 62.6% | 61.4% | 47.4% |
| 14 | 59.0% | 59.0% | 62.6% | 62.6% | 61.2% | 53.0% |
| 15 | 58.8% | 58.8% | 62.3% | 62.3% | 60.8% | 56.8% |
| 16 | 58.2% | 58.2% | 62.1% | 62.1% | 60.6% | 60.6% |

### looped_r8_aux

| t | IID raw | IID adj | OOD_MID raw | OOD_MID adj | OOD_LONG raw | OOD_LONG adj |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 44.0% | 34.2% | 40.2% | 31.3% | 36.7% | 29.8% |
| 2 | 58.6% | 49.1% | 54.6% | 39.2% | 51.7% | 36.2% |
| 3 | 62.7% | 52.4% | 58.1% | 35.9% | 54.9% | 33.4% |
| 4 | 63.5% | 56.7% | 59.7% | 37.8% | 56.0% | 33.5% |
| 5 | 63.6% | 57.9% | 60.0% | 33.9% | 56.4% | 33.6% |
| 6 | 63.8% | 60.3% | 59.6% | 38.9% | 56.6% | 33.6% |
| 7 | 63.5% | 61.6% | 59.7% | 33.3% | 56.4% | 33.9% |
| 8 * | 63.2% | 63.2% | 59.6% | 37.8% | 56.1% | 33.3% |

### looped_adaptive_aux

| t | IID raw | IID adj | OOD_MID raw | OOD_MID adj | OOD_LONG raw | OOD_LONG adj |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 46.7% | 25.1% | 39.1% | 18.4% | 37.4% | 21.4% |
| 2 | 59.9% | 38.9% | 55.2% | 29.3% | 54.0% | 29.7% |
| 3 | 62.8% | 48.3% | 61.5% | 34.4% | 59.9% | 37.1% |
| 4 | 63.1% | 54.1% | 63.0% | 35.0% | 61.8% | 33.7% |
| 5 | 63.1% | 56.3% | 63.8% | 35.9% | 62.3% | 37.1% |
| 6 | 63.2% | 59.0% | 63.4% | 37.7% | 63.1% | 34.9% |
| 7 | 62.7% | 60.7% | 63.6% | 35.8% | 62.4% | 35.5% |
| 8 | 62.9% | 62.9% | 63.8% | 37.6% | 62.5% | 34.4% |
| 9 | 62.5% | 62.5% | 63.9% | 50.7% | 61.9% | 35.5% |
| 10 | 61.9% | 61.9% | 63.8% | 57.0% | 61.7% | 32.6% |
| 11 | 61.7% | 61.7% | 63.4% | 60.0% | 61.5% | 36.7% |
| 12 | 61.9% | 61.9% | 63.4% | 63.4% | 61.6% | 31.9% |
| 13 | 61.6% | 61.6% | 63.0% | 63.0% | 61.5% | 48.1% |
| 14 | 61.5% | 61.5% | 62.7% | 62.7% | 61.3% | 53.0% |
| 15 | 61.3% | 61.3% | 62.5% | 62.5% | 61.1% | 57.1% |
| 16 | 61.3% | 61.3% | 62.3% | 62.3% | 60.9% | 60.9% |

### hrt

| t | IID raw | IID adj | OOD_MID raw | OOD_MID adj | OOD_LONG raw | OOD_LONG adj |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 36.8% | 30.6% | 37.7% | 32.1% | 37.9% | 31.6% |
| 2 | 54.5% | 43.3% | 54.3% | 38.8% | 54.8% | 37.4% |
| 3 | 58.5% | 47.2% | 58.6% | 36.4% | 59.7% | 38.6% |
| 4 | 59.4% | 50.6% | 59.9% | 33.7% | 61.2% | 34.6% |
| 5 | 59.3% | 53.1% | 60.0% | 34.9% | 61.9% | 36.4% |
| 6 | 59.3% | 55.2% | 59.9% | 34.1% | 61.7% | 34.6% |
| 7 | 59.2% | 57.1% | 60.0% | 33.2% | 61.9% | 35.2% |
| 8 | 59.1% | 59.1% | 59.8% | 34.1% | 62.0% | 36.6% |
| 9 | 59.2% | 59.2% | 60.0% | 46.3% | 61.9% | 35.1% |
| 10 | 59.2% | 59.2% | 59.8% | 53.1% | 61.6% | 35.2% |
| 11 | 59.2% | 59.2% | 59.8% | 56.4% | 61.5% | 35.5% |
| 12 * | 59.0% | 59.0% | 59.6% | 59.6% | 61.0% | 33.7% |
| 13 | 58.7% | 58.7% | 59.6% | 59.6% | 60.8% | 46.5% |
| 14 | 58.6% | 58.6% | 59.5% | 59.5% | 60.6% | 52.2% |
| 15 | 58.5% | 58.5% | 59.5% | 59.5% | 60.5% | 56.4% |
| 16 | 58.3% | 58.3% | 59.3% | 59.3% | 60.2% | 60.2% |

### std_c_r8

| t | IID raw | IID adj | OOD_MID raw | OOD_MID adj | OOD_LONG raw | OOD_LONG adj |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 29.0% | 25.0% | 28.4% | 23.4% | 28.8% | 23.5% |
| 2 | 35.0% | 28.7% | 33.9% | 24.4% | 34.8% | 24.0% |
| 3 | 37.6% | 31.9% | 37.7% | 25.3% | 37.6% | 25.5% |
| 4 | 42.2% | 36.3% | 42.2% | 25.1% | 41.9% | 23.2% |
| 5 | 46.4% | 41.3% | 45.2% | 28.0% | 45.2% | 27.2% |
| 6 | 49.5% | 46.3% | 47.6% | 26.1% | 48.8% | 27.3% |
| 7 | 52.3% | 50.6% | 49.6% | 29.9% | 51.3% | 30.8% |
| 8 * | 54.8% | 54.8% | 52.6% | 31.3% | 54.5% | 32.8% |

### std_p

| t | IID raw | IID adj | OOD_MID raw | OOD_MID adj | OOD_LONG raw | OOD_LONG adj |
|---:|---:|---:|---:|---:|---:|---:|
| 1 * | 55.1% | 46.6% | 53.3% | 45.7% | 48.6% | 39.4% |

## Direct models - accuracy by k at headline t (mean over seeds)

Cells: raw accuracy, or `raw / non-coincident` when they differ (fixed-t models with k > t). Adaptive-k models have t = k so raw = non-coincident. Per-seed values, SD and ranges are in `direct_by_k_aggregates.csv` and `summary.json` (`aggregates.direct_by_k`).

### IID by k (headline)

| Condition | headline t | k=1 | k=2 | k=3 | k=4 | k=5 | k=6 | k=7 | k=8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| looped_r8 | 8 | 67.7% | 58.3% | 62.9% | 65.5% | 65.3% | 65.6% | 65.6% | 65.1% |
| looped_adaptive | k | 51.5% | 56.9% | 62.4% | 65.2% | 65.9% | 65.2% | 66.5% | 66.4% |
| looped_r8_aux | 8 | 67.3% | 56.1% | 60.0% | 65.5% | 62.7% | 63.2% | 66.0% | 65.1% |
| looped_adaptive_aux | k | 72.3% | 75.3% | 69.1% | 71.1% | 66.5% | 66.1% | 65.9% | 67.5% |
| hrt | 12 | 44.7% | 53.2% | 59.5% | 63.1% | 61.2% | 62.3% | 64.8% | 63.5% |
| std_c_r8 | 8 | 48.1% | 49.6% | 55.3% | 55.5% | 56.8% | 56.1% | 58.4% | 58.1% |
| std_p | 1 | 48.3% | 48.4% / 33.5% | 53.3% / 42.9% | 60.7% / 55.9% | 54.7% / 49.6% | 57.2% / 44.4% | 58.8% / 59.4% | 59.9% / 46.8% |

### OOD_MID by k (headline)

| Condition | headline t | k=9 | k=10 | k=11 | k=12 |
|---|---:|---:|---:|---:|---:|
| looped_r8 | 8 | 62.7% / 35.5% | 62.3% / 31.9% | 58.5% / 39.3% | 59.0% / 26.0% |
| looped_adaptive | k | 63.2% | 63.9% | 60.9% | 62.3% |
| looped_r8_aux | 8 | 65.0% / 40.8% | 62.2% / 28.7% | 59.1% / 44.1% | 52.0% / 26.7% |
| looped_adaptive_aux | k | 65.9% | 64.8% | 62.7% | 62.1% |
| hrt | 12 | 61.6% | 60.3% | 58.7% | 57.9% |
| std_c_r8 | 8 | 55.7% / 33.7% | 54.7% / 29.0% | 50.8% / 31.5% | 49.4% / 26.7% |
| std_p | 1 | 53.7% / 51.8% | 56.3% / 49.0% | 47.2% / 39.1% | 56.1% / 44.1% |

### OOD_LONG by k (headline)

| Condition | headline t | k=13 | k=14 | k=15 | k=16 |
|---|---:|---:|---:|---:|---:|
| looped_r8 | 8 | 62.3% / 39.6% | 61.0% / 20.8% | 59.1% / 32.9% | 61.6% / 38.2% |
| looped_adaptive | k | 63.0% | 60.4% | 59.1% | 61.1% |
| looped_r8_aux | 8 | 55.1% / 35.4% | 54.7% / 34.0% | 56.5% / 33.1% | 58.1% / 28.1% |
| looped_adaptive_aux | k | 61.1% | 60.5% | 61.1% | 61.6% |
| hrt | 12 | 61.1% / 37.2% | 58.9% / 22.9% | 62.3% / 36.5% | 62.0% / 32.6% |
| std_c_r8 | 8 | 57.5% / 36.0% | 51.6% / 21.5% | 55.0% / 32.5% | 54.1% / 30.9% |
| std_p | 1 | 50.2% / 52.4% | 45.1% / 31.3% | 47.9% / 40.3% | 51.1% / 42.8% |

Full per-k, per-t, per-seed tables: `direct_by_k.csv` (raw) and `direct_by_k_aggregates.csv` (mean/SD/min/max).

## CoT baselines - by trace budget

Budget T is the maximum number of trace VALUE tokens; at T=0 ANSWER_MARK is forced immediately. Final-accuracy cells show mean [min, max] across seeds (single seed: plain mean). Trace prefix exact counts the empty emitted trace as exact (vacuously); non-empty variant is in `cot_metrics.csv`; full mean/SD/range aggregates for every metric are in `cot_aggregates.csv` and `summary.json` (`aggregates.cot`, `aggregates.cot_by_k`).

| Condition | T | IID final | OOD_MID final | OOD_LONG final | IID trace len | IID marker em. | IID trace prefix | IID step acc | IID FLOPs no-cache | IID FLOPs KV-cache* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cot_l1 | 0 | 49.3% [46.0, 52.6] | 44.9% [43.5, 46.8] | 41.7% [39.6, 42.9] | 0.00 | 0.0% | 100.0% | - | 1.339e+06 | 1.229e+06 |
| cot_l1 | 1 | 48.8% [46.2, 51.8] | 44.3% [42.5, 46.0] | 40.3% [36.6, 42.5] | 0.88 | 12.5% | 48.5% | 41.1% | 2.668e+06 | 1.297e+06 |
| cot_l1 | 2 | 49.6% [46.4, 52.8] | 44.8% [43.1, 47.5] | 40.1% [36.8, 42.5] | 1.62 | 25.0% | 48.5% | 45.7% | 3.936e+06 | 1.355e+06 |
| cot_l1 | 4 | 50.9% [47.2, 54.9] | 46.5% [44.1, 51.2] | 40.2% [36.8, 42.7] | 2.75 | 50.0% | 48.5% | 50.8% | 6.170e+06 | 1.445e+06 |
| cot_l1 | 8 | 51.5% [47.4, 56.2] | 46.7% [44.1, 51.7] | 40.1% [36.8, 42.4] | 3.50 | 100.0% | 48.5% | 52.6% | 8.577e+06 | 1.507e+06 |
| cot_l1 | 12 | 51.5% [47.4, 56.2] | 46.7% [44.1, 51.7] | 40.1% [36.8, 42.1] | 3.50 | 100.0% | 48.5% | 52.6% | 8.577e+06 | 1.507e+06 |
| cot_l1 | 16 | 51.5% [47.4, 56.2] | 46.6% [44.1, 51.4] | 40.1% [36.8, 42.2] | 3.50 | 100.0% | 48.5% | 52.6% | 8.577e+06 | 1.507e+06 |
| cot_l2 | 0 | 64.3% [63.5, 65.2] | 52.4% [48.6, 55.0] | 45.3% [43.5, 47.6] | 0.00 | 0.0% | 100.0% | - | 2.565e+06 | 2.451e+06 |
| cot_l2 | 1 | 73.8% [72.5, 75.2] | 53.3% [46.6, 57.8] | 53.4% [46.4, 57.2] | 0.88 | 12.5% | 100.0% | 100.0% | 5.112e+06 | 2.581e+06 |
| cot_l2 | 2 | 81.5% [78.6, 84.3] | 57.9% [48.7, 65.6] | 54.9% [47.4, 59.2] | 1.62 | 25.0% | 100.0% | 100.0% | 7.543e+06 | 2.693e+06 |
| cot_l2 | 4 | 91.8% [88.7, 94.0] | 63.0% [51.1, 74.0] | 55.0% [47.8, 59.2] | 2.75 | 50.0% | 100.0% | 100.0% | 1.183e+07 | 2.862e+06 |
| cot_l2 | 8 | 99.4% [98.7, 100.0] | 62.4% [51.9, 76.7] | 54.4% [47.6, 59.2] | 3.50 | 100.0% | 100.0% | 100.0% | 1.644e+07 | 2.978e+06 |
| cot_l2 | 12 | 99.4% [98.7, 100.0] | 62.6% [52.8, 76.7] | 54.7% [47.6, 59.2] | 3.50 | 100.0% | 100.0% | 100.0% | 1.644e+07 | 2.978e+06 |
| cot_l2 | 16 | 99.4% [98.7, 100.0] | 62.4% [52.0, 76.7] | 53.7% [47.8, 59.2] | 3.50 | 100.0% | 100.0% | 100.0% | 1.644e+07 | 2.978e+06 |

\* KV-cache FLOPs are an optimistic analytic hypothetical, not implemented runtime. CoT training allows voluntary ANSWER_MARK only at k-1 trace tokens and forced-marker cutoffs drawn from budgets strictly below k-1; inference allows voluntary marker emission at any step (train/inference mismatch).

## Cost conventions

- **flop_convention**: 1 multiply-add = 2 FLOPs; matmuls only (QKV, attention scores, attention weighted sum, output proj, FFN, LM head)
- **excluded**: embeddings, sinusoidal encodings, LayerNorm, softmax, GELU, dropout, bias adds, sampling
- **no_cache**: matches actual no-cache generation: every forward call runs all blocks over the full growing context and the head over all positions
- **kv_cache_hypothetical**: not implemented at runtime: prefill counts all prompt tokens through all blocks plus a last-position head only when a token is sampled from prefill (trace budget > 0); every incremental step counts per-token projections/FFN + attention over the current cache; head only at positions sampled from; forced/emitted tokens extend the cache and are processed as context; final emitted answer token is not processed
- **direct**: single forward call at prompt length P (no generated token is fed back; the one-token answer ends decoding)

## Training summary

| Run | Target | Params | Samples | Epochs | Final loss | Train s | Eval s | Device |
|---|---|---:|---:|---:|---:|---:|---:|---|
| looped_r8__s0 | direct | 40000 | 12000 | 40 | 0.7041 | 120.4 | 5.9 | cpu |
| looped_r8__s1 | direct | 40000 | 12000 | 40 | 0.4170 | 117.9 | 5.9 | cpu |
| looped_r8__s2 | direct | 40000 | 12000 | 40 | 0.5739 | 109.6 | 5.7 | cpu |
| looped_adaptive__s0 | direct | 40000 | 12000 | 40 | 0.5805 | 85.1 | 8.4 | cpu |
| looped_adaptive__s1 | direct | 40000 | 12000 | 40 | 0.6633 | 86.6 | 8.5 | cpu |
| looped_adaptive__s2 | direct | 40000 | 12000 | 40 | 0.6671 | 93.4 | 8.7 | cpu |
| looped_r8_aux__s0 | direct | 40000 | 12000 | 40 | 1.4425 | 142.4 | 2.5 | cpu |
| looped_r8_aux__s1 | direct | 40000 | 12000 | 40 | 1.3467 | 147.1 | 2.4 | cpu |
| looped_r8_aux__s2 | direct | 40000 | 12000 | 40 | 1.0911 | 134.1 | 2.4 | cpu |
| looped_adaptive_aux__s0 | direct | 40000 | 12000 | 40 | 0.9508 | 95.2 | 8.4 | cpu |
| looped_adaptive_aux__s1 | direct | 40000 | 12000 | 40 | 1.2753 | 96.0 | 8.6 | cpu |
| looped_adaptive_aux__s2 | direct | 40000 | 12000 | 40 | 0.7266 | 100.1 | 8.6 | cpu |
| hrt__s0 | direct | 40000 | 12000 | 40 | 0.6845 | 138.8 | 7.9 | cpu |
| hrt__s1 | direct | 40000 | 12000 | 40 | 0.6708 | 137.2 | 7.8 | cpu |
| hrt__s2 | direct | 40000 | 12000 | 40 | 0.8364 | 134.6 | 7.8 | cpu |
| std_c_r8__s0 | direct | 274304 | 12000 | 40 | 0.7847 | 126.3 | 2.5 | cpu |
| std_c_r8__s1 | direct | 274304 | 12000 | 40 | 0.9037 | 127.4 | 2.5 | cpu |
| std_c_r8__s2 | direct | 274304 | 12000 | 40 | 0.7869 | 126.1 | 2.5 | cpu |
| std_p__s0 | direct | 40000 | 12000 | 40 | 0.9653 | 24.9 | 0.1 | cpu |
| std_p__s1 | direct | 40000 | 12000 | 40 | 0.8776 | 24.8 | 0.1 | cpu |
| std_p__s2 | direct | 40000 | 12000 | 40 | 0.9340 | 25.0 | 0.1 | cpu |
| cot_l1__s0 | cot | 40000 | 17368 | 20 | 0.3659 | 21.1 | 4.4 | cpu |
| cot_l1__s1 | cot | 40000 | 17368 | 20 | 0.3947 | 21.1 | 3.6 | cpu |
| cot_l1__s2 | cot | 40000 | 17368 | 20 | 0.5232 | 21.1 | 3.9 | cpu |
| cot_l2__s0 | cot | 73472 | 17368 | 20 | 0.0572 | 32.8 | 6.3 | cpu |
| cot_l2__s1 | cot | 73472 | 17368 | 20 | 0.0592 | 32.7 | 6.2 | cpu |
| cot_l2__s2 | cot | 73472 | 17368 | 20 | 0.0488 | 32.7 | 5.1 | cpu |

## Diagnostics

### Diagnostics target `hrt` (seed_index 0)

- Selected examples: 40
- PCA explained variance ratio: 0.313, 0.198
- Loop-wise logit-lens accuracy on IID (restricted to k >= t): t=1:32.1%, t=2:52.1%, t=3:60.1%, t=4:62.9%, t=5:64.9%, t=6:63.2%, t=7:64.0%, t=8:63.2%, t=9:n/a, t=10:n/a, t=11:n/a, t=12:n/a
- Loop-wise linear probe test accuracy on IID (table-level split, k >= t): t=1:36.7%, t=2:50.5%, t=3:56.7%, t=4:63.9%, t=5:62.5%, t=6:62.4%, t=7:67.1%, t=8:60.9%, t=9:n/a, t=10:n/a, t=11:n/a, t=12:n/a
- Attention-table lookup alignment rate, mean head (chance = 16.7%): t=1:17.5%, t=2:23.1%, t=3:24.4%, t=4:23.8%, t=5:28.1%, t=6:29.4%, t=7:25.0%, t=8:26.2%, t=9:25.0%, t=10:27.5%, t=11:26.9%, t=12:26.9%
- Files: `diagnostics/hrt/aggregate.json`, `diagnostics/hrt/examples.json`

### Diagnostics target `looped_adaptive` (seed_index 0)

- Selected examples: 40
- PCA explained variance ratio: 0.312, 0.171
- Loop-wise logit-lens accuracy on IID (restricted to k >= t): t=1:47.1%, t=2:53.6%, t=3:62.6%, t=4:64.6%, t=5:66.8%, t=6:66.1%, t=7:65.8%, t=8:65.2%
- Loop-wise linear probe test accuracy on IID (table-level split, k >= t): t=1:53.9%, t=2:53.4%, t=3:62.4%, t=4:66.6%, t=5:71.2%, t=6:67.3%, t=7:70.7%, t=8:59.4%
- Attention-table lookup alignment rate, mean head (chance = 16.7%): t=1:13.8%, t=2:29.4%, t=3:23.1%, t=4:25.0%, t=5:30.6%, t=6:31.2%, t=7:26.9%, t=8:28.1%
- Files: `diagnostics/looped_adaptive/aggregate.json`, `diagnostics/looped_adaptive/examples.json`

### Diagnostics target `looped_adaptive_aux` (seed_index 0)

- Selected examples: 40
- PCA explained variance ratio: 0.256, 0.199
- Loop-wise logit-lens accuracy on IID (restricted to k >= t): t=1:80.3%, t=2:77.6%, t=3:67.7%, t=4:65.7%, t=5:67.1%, t=6:65.5%, t=7:66.4%, t=8:66.8%
- Loop-wise linear probe test accuracy on IID (table-level split, k >= t): t=1:78.6%, t=2:78.5%, t=3:69.5%, t=4:67.7%, t=5:71.2%, t=6:70.8%, t=7:68.6%, t=8:66.7%
- Attention-table lookup alignment rate, mean head (chance = 16.7%): t=1:16.2%, t=2:36.9%, t=3:37.5%, t=4:22.5%, t=5:28.7%, t=6:35.0%, t=7:27.5%, t=8:26.9%
- Files: `diagnostics/looped_adaptive_aux/aggregate.json`, `diagnostics/looped_adaptive_aux/examples.json`

### Diagnostics target `looped_r8` (seed_index 0)

- Selected examples: 40
- PCA explained variance ratio: 0.250, 0.162
- Loop-wise logit-lens accuracy on IID (restricted to k >= t): t=1:26.6%, t=2:43.6%, t=3:53.9%, t=4:59.1%, t=5:62.2%, t=6:61.2%, t=7:64.6%, t=8:63.2%
- Loop-wise linear probe test accuracy on IID (table-level split, k >= t): t=1:32.2%, t=2:45.6%, t=3:56.0%, t=4:58.2%, t=5:65.3%, t=6:57.5%, t=7:65.0%, t=8:63.8%
- Attention-table lookup alignment rate, mean head (chance = 16.7%): t=1:13.1%, t=2:19.4%, t=3:21.9%, t=4:16.2%, t=5:20.0%, t=6:23.1%, t=7:26.2%, t=8:18.1%
- Files: `diagnostics/looped_r8/aggregate.json`, `diagnostics/looped_r8/examples.json`

### Diagnostics target `looped_r8_aux` (seed_index 0)

- Selected examples: 40
- PCA explained variance ratio: 0.220, 0.191
- Loop-wise logit-lens accuracy on IID (restricted to k >= t): t=1:38.2%, t=2:51.0%, t=3:58.5%, t=4:62.9%, t=5:63.0%, t=6:62.4%, t=7:63.4%, t=8:60.0%
- Loop-wise linear probe test accuracy on IID (table-level split, k >= t): t=1:39.9%, t=2:51.1%, t=3:59.9%, t=4:63.9%, t=5:63.9%, t=6:64.6%, t=7:68.6%, t=8:68.1%
- Attention-table lookup alignment rate, mean head (chance = 16.7%): t=1:13.1%, t=2:21.9%, t=3:15.6%, t=4:15.6%, t=5:25.0%, t=6:16.9%, t=7:16.2%, t=8:18.1%
- Files: `diagnostics/looped_r8_aux/aggregate.json`, `diagnostics/looped_r8_aux/examples.json`

## Output files and summary schema

- `summary.json` (`meta.summary_schema = phase2-summary-v2`): `meta` (config, device, wall time, conditions, data/split metadata, cost conventions), `runs` (per-run training/eval timing and loss), per-seed raw rows `direct_rows`, `direct_by_k_rows`, `cot_rows`, `cot_by_k_rows`, multi-seed `aggregates` (`direct_headline`, `direct_loop_sweep`, `direct_by_k`, `cot`, `cot_by_k`; each with mean, SD, min, max, n_seeds and per-seed values where applicable), `aggregates_schema`, and `diagnostics` (one entry per target with PCA EVR, loop-wise logit lens, linear probes, attention lookup mean-head metrics, files).
- CSVs: `training_runs.csv` (per-run), `direct_metrics.csv` (per-run x split x t), `direct_by_k.csv` (per-run x split x t x k), `cot_metrics.csv` (per-run x split x budget), `cot_by_k.csv` (per-run x split x budget x k); multi-seed aggregate CSVs `direct_headline_aggregates.csv`, `direct_loop_sweep_aggregates.csv`, `direct_by_k_aggregates.csv`, `cot_aggregates.csv`, `cot_by_k_aggregates.csv`.
- Diagnostics: `diagnostics/<condition>/aggregate.json` and `diagnostics/<condition>/examples.json` per configured target (single-target runs keep `diagnostics/aggregate.json` + `examples.json`).
- Per-run artifacts: `conditions/<condition>__s<seed_index>.{json,npz}` (full metrics + per-example predictions/traces/costs/non-coincidence masks), `checkpoints/<condition>__s<seed_index>.pt`, `data/{train,iid,ood_mid,ood_long}.npz` + `data/split_meta.json`, `run_meta.json`, `run_timings.json`, `run.log`.

## Caveats / notes

- `std_p` parameter search: target looped_r8 = 40000 params; selected one-block standard d_model=64, d_ff=128 -> 40000 params (0.0000% diff). With parameter-free sinusoidal encodings, Looped-R8 and one-block Std have identical parameter counts, so the parameter-matched baseline coincides with the compute-matched std_c R1 architecture.
- Standard model depth limits early exit to t <= depth; looped models can be run at any t >= 1 using the fixed sinusoidal loop-step encodings.
- Cycle coincidence: on a random function over 6 values, orbits enter short cycles quickly, so for t < k, f^t(s) = f^k(s) fairly often (e.g. f^8(s) = f^14(s) on cycles of length 1, 2, or 3). Final-answer accuracy at t < k is therefore not zero even without k pointer-chasing steps; `direct_metrics.csv` and the sweep tables also report non-coincident accuracy restricted to examples where k <= t or f^t(s) != f^k(s).
- KV-cache FLOPs are analytic hypotheticals; no cached runtime is implemented.

