# Phase 2 summary - pilot_retry

- Config: `D:\repos\NovelAI\looped-latent-poc\phase2\configs\pilot_retry.json`
- Output: `D:\repos\NovelAI\looped-latent-poc\results\phase2\iteration\pilot_retry`
- Generated: 2026-12-26T21:54:11Z
- Device requested `auto` -> selected `cpu`; total wall time 3.3m
- Seeds (indices): [0]; base seed 20261226
- Completed runs: 3

## Conditions

| Condition | Arch | Target | Loops/blocks | d_model | d_ff | Params | Headline t |
|---|---|---|---:|---:|---:|---:|---:|
| looped_adaptive | looped_adaptive | direct | 8 | 64 | 128 | 40000 | k (adaptive) |
| looped_r8_aux | looped_aux | direct | 8 | 64 | 128 | 40000 | 8 |
| looped_adaptive_aux | looped_adaptive_aux | direct | 8 | 64 | 128 | 40000 | k (adaptive) |

## Direct models - headline accuracy

Headline t is the model's full training depth (Looped R_train, Std_c depth, HRT R_train_max). For adaptive-k variants, headline runs exactly t = k loops per example (no single fixed t; listed as `k (adaptive)`). Mean +/- std over seeds (std = 0 for one seed).

Raw accuracy = final VALUE match. `non-coinc` = accuracy restricted to examples with k <= t or f^t(s) != f^k(s), i.e. excluding cycle-coincident examples where returning f^t(s) already equals f^k(s) by periodicity of the functional graph.

| Condition | Target t | Params | IID | IID non-coinc | OOD_MID | OOD_MID non-coinc | OOD_LONG | OOD_LONG non-coinc | IID FLOPs no-cache | IID FLOPs KV-cache* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| looped_adaptive | k (adaptive) | 40000 | 51.0% | 51.0% | 51.1% | 51.1% | 45.1% | 45.1% | 5.680e+06 | 5.581e+06 |
| looped_r8_aux | 8 | 40000 | 55.2% | 55.2% | 49.7% | 32.1% | 42.6% | 24.8% | 9.325e+06 | 9.225e+06 |
| looped_adaptive_aux | k (adaptive) | 40000 | 55.5% | 55.5% | 56.7% | 56.7% | 56.0% | 56.0% | 5.680e+06 | 5.581e+06 |

\* KV-cache FLOPs are an optimistic analytic hypothetical, not implemented runtime. See cost conventions below.

## Direct models - loop / early-exit sweep

Mean accuracy over seeds by loop/early-exit count t. `*` marks the headline t. Looped models are evaluated with t sinusoidal loops (including t > R_train); standard models use the first t blocks (t <= depth). `raw` is final-answer accuracy; `adj` is accuracy on non-coincident examples only (k <= t or f^t(s) != f^k(s)). For t < k, raw accuracy can be high purely from cycle coincidence (e.g. f^8(s) = f^14(s) on 2-cycles); adj removes those examples.

### looped_adaptive

| t | IID raw | IID adj | OOD_MID raw | OOD_MID adj | OOD_LONG raw | OOD_LONG adj |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 39.1% | 34.1% | 37.7% | 33.9% | 39.6% | 35.9% |
| 2 | 49.5% | 40.8% | 49.8% | 35.4% | 50.6% | 34.4% |
| 3 | 50.2% | 41.0% | 53.2% | 35.9% | 52.4% | 32.3% |
| 4 | 51.0% | 43.2% | 53.2% | 27.0% | 53.2% | 27.4% |
| 5 | 50.4% | 44.5% | 53.1% | 32.0% | 53.4% | 29.4% |
| 6 | 50.7% | 46.8% | 52.9% | 27.1% | 52.8% | 28.3% |
| 7 | 50.3% | 48.4% | 52.3% | 32.2% | 51.5% | 29.0% |
| 8 | 49.9% | 49.9% | 51.9% | 26.4% | 50.5% | 26.3% |
| 9 | 49.3% | 49.3% | 51.6% | 41.0% | 49.6% | 27.3% |
| 10 | 48.9% | 48.9% | 51.1% | 44.9% | 49.2% | 26.0% |
| 11 | 47.4% | 47.4% | 50.8% | 48.6% | 48.6% | 29.4% |
| 12 | 46.9% | 46.9% | 49.7% | 49.7% | 47.8% | 26.0% |
| 13 | 45.8% | 45.8% | 49.0% | 49.0% | 46.9% | 37.8% |
| 14 | 45.6% | 45.6% | 48.1% | 48.1% | 45.4% | 39.4% |
| 15 | 44.8% | 44.8% | 46.9% | 46.9% | 44.9% | 42.4% |
| 16 | 44.2% | 44.2% | 46.1% | 46.1% | 43.4% | 43.4% |

### looped_r8_aux

| t | IID raw | IID adj | OOD_MID raw | OOD_MID adj | OOD_LONG raw | OOD_LONG adj |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 43.0% | 37.5% | 27.3% | 25.9% | 28.1% | 25.6% |
| 2 | 52.3% | 42.8% | 39.8% | 32.6% | 34.7% | 27.1% |
| 3 | 54.1% | 44.2% | 45.1% | 30.7% | 38.4% | 24.8% |
| 4 | 53.5% | 45.3% | 47.9% | 30.5% | 40.9% | 23.4% |
| 5 | 54.4% | 49.3% | 49.6% | 32.2% | 42.6% | 25.5% |
| 6 | 54.7% | 51.0% | 49.8% | 33.4% | 42.9% | 25.9% |
| 7 | 55.1% | 53.2% | 50.0% | 30.0% | 42.9% | 23.8% |
| 8 * | 55.2% | 55.2% | 49.7% | 32.1% | 42.6% | 24.8% |

### looped_adaptive_aux

| t | IID raw | IID adj | OOD_MID raw | OOD_MID adj | OOD_LONG raw | OOD_LONG adj |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 42.2% | 33.2% | 38.3% | 28.2% | 34.4% | 24.0% |
| 2 | 55.3% | 43.8% | 55.5% | 39.1% | 53.3% | 35.5% |
| 3 | 56.4% | 45.2% | 59.4% | 37.8% | 56.9% | 34.1% |
| 4 | 56.6% | 48.4% | 59.4% | 32.4% | 58.0% | 29.5% |
| 5 | 56.2% | 50.9% | 58.9% | 35.7% | 58.0% | 32.0% |
| 6 | 55.8% | 52.0% | 58.1% | 29.0% | 58.0% | 28.4% |
| 7 | 55.7% | 53.9% | 58.5% | 35.6% | 58.7% | 35.6% |
| 8 | 56.2% | 56.2% | 58.0% | 30.9% | 57.8% | 30.8% |
| 9 | 55.8% | 55.8% | 57.4% | 44.6% | 57.3% | 31.2% |
| 10 | 55.5% | 55.5% | 56.9% | 50.6% | 57.0% | 31.1% |
| 11 | 55.0% | 55.0% | 56.7% | 53.6% | 56.8% | 33.7% |
| 12 | 54.5% | 54.5% | 56.5% | 56.5% | 57.0% | 30.0% |
| 13 | 54.8% | 54.8% | 56.1% | 56.1% | 56.4% | 43.2% |
| 14 | 54.3% | 54.3% | 55.6% | 55.6% | 56.1% | 48.8% |
| 15 | 53.8% | 53.8% | 55.4% | 55.4% | 55.9% | 52.5% |
| 16 | 53.3% | 53.3% | 55.1% | 55.1% | 55.6% | 55.6% |

## Direct models - IID accuracy by k at headline t

| Condition | k=1 | k=2 | k=3 | k=4 | k=5 | k=6 | k=7 | k=8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| looped_adaptive | 40.8% | 46.0% | 53.6% | 55.2% | 51.6% | 52.8% | 53.2% | 54.8% |
| looped_r8_aux | 41.6% | 53.2% | 54.0% | 60.0% | 60.8% | 56.0% | 55.2% | 61.2% |
| looped_adaptive_aux | 43.6% | 50.4% | 54.0% | 63.2% | 56.8% | 56.4% | 60.8% | 59.2% |

Per-split / per-t / per-k accuracy (including OOD_MID and OOD_LONG) is in `direct_by_k.csv`.

## Cost conventions

- **flop_convention**: 1 multiply-add = 2 FLOPs; matmuls only (QKV, attention scores, attention weighted sum, output proj, FFN, LM head)
- **excluded**: embeddings, sinusoidal encodings, LayerNorm, softmax, GELU, dropout, bias adds, sampling
- **no_cache**: matches actual no-cache generation: every forward call runs all blocks over the full growing context and the head over all positions
- **kv_cache_hypothetical**: not implemented at runtime: prefill counts all prompt tokens through all blocks plus a last-position head only when a token is sampled from prefill (trace budget > 0); every incremental step counts per-token projections/FFN + attention over the current cache; head only at positions sampled from; forced/emitted tokens extend the cache and are processed as context; final emitted answer token is not processed
- **direct**: single forward call at prompt length P (no generated token is fed back; the one-token answer ends decoding)

## Training summary

| Run | Target | Params | Samples | Epochs | Final loss | Train s | Eval s | Device |
|---|---|---:|---:|---:|---:|---:|---:|---|
| looped_adaptive__s0 | direct | 40000 | 6000 | 40 | 0.9691 | 47.4 | 9.0 | cpu |
| looped_r8_aux__s0 | direct | 40000 | 6000 | 40 | 1.9406 | 76.2 | 2.5 | cpu |
| looped_adaptive_aux__s0 | direct | 40000 | 6000 | 40 | 1.8514 | 48.3 | 10.0 | cpu |

## Diagnostics

### Diagnostics target `looped_adaptive` (seed_index 0)

- Selected examples: 16
- PCA explained variance ratio: 0.336, 0.176
- Loop-wise logit-lens accuracy on IID (restricted to k >= t): t=1:35.4%, t=2:45.0%, t=3:50.9%, t=4:54.2%, t=5:53.2%, t=6:54.1%, t=7:52.6%, t=8:54.8%
- Loop-wise linear probe test accuracy on IID (table-level split, k >= t): t=1:33.7%, t=2:43.7%, t=3:49.9%, t=4:50.5%, t=5:50.7%, t=6:51.3%, t=7:52.9%, t=8:52.2%
- Attention-table lookup alignment rate, mean head (chance = 16.7%): t=1:23.4%, t=2:25.0%, t=3:29.7%, t=4:23.4%, t=5:29.7%, t=6:25.0%, t=7:25.0%, t=8:29.7%
- Files: `diagnostics/looped_adaptive/aggregate.json`, `diagnostics/looped_adaptive/examples.json`

### Diagnostics target `looped_adaptive_aux` (seed_index 0)

- Selected examples: 16
- PCA explained variance ratio: 0.303, 0.255
- Loop-wise logit-lens accuracy on IID (restricted to k >= t): t=1:43.4%, t=2:51.4%, t=3:56.9%, t=4:60.5%, t=5:58.1%, t=6:58.8%, t=7:58.4%, t=8:59.2%
- Loop-wise linear probe test accuracy on IID (table-level split, k >= t): t=1:44.6%, t=2:47.2%, t=3:53.8%, t=4:57.9%, t=5:55.9%, t=6:58.8%, t=7:54.3%, t=8:50.7%
- Attention-table lookup alignment rate, mean head (chance = 16.7%): t=1:18.8%, t=2:23.4%, t=3:14.1%, t=4:12.5%, t=5:21.9%, t=6:10.9%, t=7:15.6%, t=8:15.6%
- Files: `diagnostics/looped_adaptive_aux/aggregate.json`, `diagnostics/looped_adaptive_aux/examples.json`

### Diagnostics target `looped_r8_aux` (seed_index 0)

- Selected examples: 16
- PCA explained variance ratio: 0.288, 0.239
- Loop-wise logit-lens accuracy on IID (restricted to k >= t): t=1:34.2%, t=2:48.3%, t=3:54.8%, t=4:57.0%, t=5:56.9%, t=6:58.5%, t=7:54.8%, t=8:61.2%
- Loop-wise linear probe test accuracy on IID (table-level split, k >= t): t=1:34.1%, t=2:44.5%, t=3:54.9%, t=4:58.2%, t=5:52.4%, t=6:54.9%, t=7:55.7%, t=8:53.6%
- Attention-table lookup alignment rate, mean head (chance = 16.7%): t=1:25.0%, t=2:12.5%, t=3:14.1%, t=4:15.6%, t=5:18.8%, t=6:15.6%, t=7:20.3%, t=8:14.1%
- Files: `diagnostics/looped_r8_aux/aggregate.json`, `diagnostics/looped_r8_aux/examples.json`

## Caveats / notes

- Standard model depth limits early exit to t <= depth; looped models can be run at any t >= 1 using the fixed sinusoidal loop-step encodings.
- Cycle coincidence: on a random function over 6 values, orbits enter short cycles quickly, so for t < k, f^t(s) = f^k(s) fairly often (e.g. f^8(s) = f^14(s) on cycles of length 1, 2, or 3). Final-answer accuracy at t < k is therefore not zero even without k pointer-chasing steps; `direct_metrics.csv` and the sweep tables also report non-coincident accuracy restricted to examples where k <= t or f^t(s) != f^k(s).
- KV-cache FLOPs are analytic hypotheticals; no cached runtime is implemented.

