# Phase 2 summary - pilot

- Config: `D:\repos\NovelAI\looped-latent-poc\phase2\configs\pilot.json`
- Output: `D:\repos\NovelAI\looped-latent-poc\results\phase2\iteration\pilot`
- Generated: 2026-12-26T21:38:52Z
- Device requested `auto` -> selected `cpu`; total wall time 3.8m
- Seeds (indices): [0]; base seed 20261226
- Completed runs: 7

## Conditions

| Condition | Arch | Target | Loops/blocks | d_model | d_ff | Params | Headline t |
|---|---|---|---:|---:|---:|---:|---:|
| looped_r2 | looped | direct | 2 | 64 | 128 | 40000 | 2 |
| looped_r8 | looped | direct | 8 | 64 | 128 | 40000 | 8 |
| std_c_r2 | standard | direct | 2 | 64 | 128 | 73472 | 2 |
| std_c_r8 | standard | direct | 8 | 64 | 128 | 274304 | 8 |
| std_p | standard_param_matched | direct | 1 | 64 | 128 | 40000 | 1 |
| cot_l1 | standard | cot | 1 | 64 | 128 | 40000 | 1 |
| cot_l2 | standard | cot | 2 | 64 | 128 | 73472 | 2 |

## Direct models - headline accuracy

Headline t is the model's full training depth (Looped R_train, Std_c depth, HRT R_train_max). Mean +/- std over seeds (std = 0 for one seed).

Raw accuracy = final VALUE match. `non-coinc` = accuracy restricted to examples with k <= t or f^t(s) != f^k(s), i.e. excluding cycle-coincident examples where returning f^t(s) already equals f^k(s) by periodicity of the functional graph.

| Condition | Target t | Params | IID | IID non-coinc | OOD_MID | OOD_MID non-coinc | OOD_LONG | OOD_LONG non-coinc | IID FLOPs no-cache | IID FLOPs KV-cache* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| looped_r2 | 2 | 40000 | 55.1% | 45.2% | 56.8% | 40.9% | 56.6% | 38.0% | 2.410e+06 | 2.311e+06 |
| looped_r8 | 8 | 40000 | 51.3% | 51.3% | 50.6% | 29.1% | 55.0% | 34.7% | 9.325e+06 | 9.225e+06 |
| std_c_r2 | 2 | 73472 | 51.1% | 41.9% | 51.5% | 37.5% | 48.0% | 36.4% | 2.410e+06 | 2.311e+06 |
| std_c_r8 | 8 | 274304 | 47.1% | 47.1% | 50.4% | 25.0% | 50.1% | 24.0% | 9.325e+06 | 9.225e+06 |
| std_p | 1 | 40000 | 51.3% | 43.1% | 52.9% | 45.8% | 43.5% | 36.2% | 1.258e+06 | 1.159e+06 |

\* KV-cache FLOPs are an optimistic analytic hypothetical, not implemented runtime. See cost conventions below.

## Direct models - loop / early-exit sweep

Mean accuracy over seeds by loop/early-exit count t. `*` marks the headline t. Looped models are evaluated with t sinusoidal loops (including t > R_train); standard models use the first t blocks (t <= depth). `raw` is final-answer accuracy; `adj` is accuracy on non-coincident examples only (k <= t or f^t(s) != f^k(s)). For t < k, raw accuracy can be high purely from cycle coincidence (e.g. f^8(s) = f^14(s) on 2-cycles); adj removes those examples.

### looped_r2

| t | IID raw | IID adj | OOD_MID raw | OOD_MID adj | OOD_LONG raw | OOD_LONG adj |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 37.4% | 31.8% | 42.8% | 37.7% | 42.1% | 37.8% |
| 2 * | 55.1% | 45.2% | 56.8% | 40.9% | 56.6% | 38.0% |
| 3 | 47.7% | 39.7% | 48.4% | 28.0% | 48.5% | 30.3% |
| 4 | 43.0% | 38.4% | 42.9% | 27.0% | 42.7% | 26.4% |
| 5 | 39.0% | 36.4% | 38.7% | 26.5% | 37.2% | 25.8% |
| 6 | 35.8% | 35.1% | 36.8% | 24.2% | 35.1% | 23.5% |
| 7 | 33.7% | 33.4% | 34.2% | 26.7% | 33.6% | 24.8% |
| 8 | 32.1% | 32.1% | 33.4% | 22.0% | 32.6% | 23.2% |
| 9 | 30.9% | 30.9% | 32.2% | 28.5% | 32.1% | 23.6% |
| 10 | 30.9% | 30.9% | 31.6% | 29.5% | 31.3% | 22.8% |
| 12 | 29.9% | 29.9% | 30.9% | 30.9% | 30.1% | 21.6% |
| 14 | 29.0% | 29.0% | 29.3% | 29.3% | 29.9% | 28.3% |
| 16 | 27.9% | 27.9% | 28.9% | 28.9% | 29.4% | 29.4% |

### looped_r8

| t | IID raw | IID adj | OOD_MID raw | OOD_MID adj | OOD_LONG raw | OOD_LONG adj |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 39.0% | 33.6% | 38.0% | 34.3% | 37.1% | 33.2% |
| 2 | 43.4% | 33.8% | 42.4% | 31.4% | 43.6% | 31.1% |
| 3 | 47.5% | 37.0% | 46.6% | 30.4% | 47.4% | 26.9% |
| 4 | 49.6% | 41.3% | 48.5% | 25.8% | 50.3% | 27.3% |
| 5 | 51.6% | 46.0% | 49.1% | 29.0% | 53.1% | 30.3% |
| 6 | 52.5% | 48.3% | 51.0% | 30.5% | 54.1% | 31.1% |
| 7 | 51.9% | 49.7% | 51.0% | 32.5% | 54.8% | 34.2% |
| 8 * | 51.3% | 51.3% | 50.6% | 29.1% | 55.0% | 34.7% |
| 9 | 51.1% | 51.1% | 50.8% | 43.3% | 54.0% | 33.9% |
| 10 | 50.6% | 50.6% | 50.4% | 46.5% | 53.1% | 33.6% |
| 12 | 48.8% | 48.8% | 48.9% | 48.9% | 51.5% | 33.0% |
| 14 | 47.4% | 47.4% | 46.9% | 46.9% | 49.5% | 43.8% |
| 16 | 45.1% | 45.1% | 44.9% | 44.9% | 46.9% | 46.9% |

### std_c_r2

| t | IID raw | IID adj | OOD_MID raw | OOD_MID adj | OOD_LONG raw | OOD_LONG adj |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 35.6% | 31.1% | 35.6% | 30.3% | 30.1% | 26.6% |
| 2 * | 51.1% | 41.9% | 51.5% | 37.5% | 48.0% | 36.4% |

### std_c_r8

| t | IID raw | IID adj | OOD_MID raw | OOD_MID adj | OOD_LONG raw | OOD_LONG adj |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 30.8% | 27.2% | 31.4% | 28.2% | 30.8% | 29.6% |
| 2 | 36.1% | 31.1% | 36.0% | 28.0% | 35.6% | 27.6% |
| 3 | 39.9% | 34.0% | 38.7% | 25.6% | 39.5% | 26.4% |
| 4 | 43.6% | 36.6% | 43.5% | 22.4% | 43.1% | 21.0% |
| 5 | 44.6% | 38.7% | 46.2% | 26.2% | 44.8% | 24.0% |
| 6 | 45.5% | 42.0% | 49.5% | 24.6% | 49.2% | 22.6% |
| 7 | 45.6% | 43.8% | 49.6% | 26.6% | 48.8% | 23.1% |
| 8 * | 47.1% | 47.1% | 50.4% | 25.0% | 50.1% | 24.0% |

### std_p

| t | IID raw | IID adj | OOD_MID raw | OOD_MID adj | OOD_LONG raw | OOD_LONG adj |
|---:|---:|---:|---:|---:|---:|---:|
| 1 * | 51.3% | 43.1% | 52.9% | 45.8% | 43.5% | 36.2% |

## Direct models - IID accuracy by k at headline t

| Condition | k=1 | k=2 | k=3 | k=4 | k=5 | k=6 | k=7 | k=8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| looped_r2 | 48.4% | 52.0% | 54.4% | 54.8% | 60.8% | 54.0% | 61.6% | 54.8% |
| looped_r8 | 38.4% | 42.8% | 54.4% | 55.6% | 54.8% | 51.2% | 56.0% | 57.2% |
| std_c_r2 | 44.8% | 45.2% | 52.4% | 53.6% | 57.2% | 50.8% | 53.6% | 51.6% |
| std_c_r8 | 40.4% | 44.4% | 46.0% | 50.8% | 48.8% | 48.8% | 51.2% | 46.8% |
| std_p | 40.0% | 42.4% | 54.0% | 58.0% | 52.0% | 56.4% | 54.4% | 53.2% |

Per-split / per-t / per-k accuracy (including OOD_MID and OOD_LONG) is in `direct_by_k.csv`.

## CoT baselines - by trace budget

Budget T is the maximum number of trace VALUE tokens; at T=0 ANSWER_MARK is forced immediately. Metrics are mean over seeds. Trace prefix exact counts the empty emitted trace as exact (vacuously); non-empty variant is in `cot_metrics.csv`.

| Condition | T | IID final | OOD_MID final | OOD_LONG final | IID trace len | IID marker em. | IID trace prefix | IID step acc | IID FLOPs no-cache | IID FLOPs KV-cache* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cot_l1 | 0 | 49.1% | 40.6% | 32.9% | 0.00 | 0.0% | 100.0% | - | 1.339e+06 | 1.229e+06 |
| cot_l1 | 1 | 52.4% | 45.0% | 34.4% | 0.88 | 12.5% | 50.1% | 43.0% | 2.668e+06 | 1.297e+06 |
| cot_l1 | 2 | 53.2% | 46.9% | 36.6% | 1.62 | 25.0% | 50.1% | 47.6% | 3.936e+06 | 1.355e+06 |
| cot_l1 | 4 | 54.6% | 50.0% | 40.6% | 2.75 | 50.0% | 50.1% | 52.9% | 6.170e+06 | 1.445e+06 |
| cot_l1 | 8 | 54.9% | 51.0% | 38.9% | 3.50 | 100.0% | 50.1% | 55.2% | 8.577e+06 | 1.507e+06 |
| cot_l1 | 12 | 54.9% | 49.0% | 36.8% | 3.50 | 100.0% | 50.1% | 55.2% | 8.577e+06 | 1.507e+06 |
| cot_l1 | 16 | 54.9% | 49.5% | 35.3% | 3.50 | 100.0% | 50.1% | 55.2% | 8.577e+06 | 1.507e+06 |
| cot_l2 | 0 | 56.7% | 40.3% | 40.4% | 0.00 | 0.0% | 100.0% | - | 2.565e+06 | 2.451e+06 |
| cot_l2 | 1 | 69.5% | 44.7% | 44.1% | 0.88 | 12.5% | 100.0% | 100.0% | 5.112e+06 | 2.581e+06 |
| cot_l2 | 2 | 77.5% | 49.7% | 45.8% | 1.62 | 25.0% | 100.0% | 100.0% | 7.543e+06 | 2.693e+06 |
| cot_l2 | 4 | 86.8% | 55.0% | 45.8% | 2.75 | 50.0% | 100.0% | 100.0% | 1.183e+07 | 2.862e+06 |
| cot_l2 | 8 | 98.0% | 54.5% | 45.8% | 3.50 | 100.0% | 100.0% | 100.0% | 1.644e+07 | 2.978e+06 |
| cot_l2 | 12 | 98.0% | 54.5% | 45.8% | 3.50 | 100.0% | 100.0% | 100.0% | 1.644e+07 | 2.978e+06 |
| cot_l2 | 16 | 98.0% | 54.5% | 45.8% | 3.50 | 100.0% | 100.0% | 100.0% | 1.644e+07 | 2.978e+06 |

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
| looped_r2__s0 | direct | 40000 | 6000 | 40 | 0.7602 | 20.4 | 7.6 | cpu |
| looped_r8__s0 | direct | 40000 | 6000 | 40 | 0.8864 | 51.7 | 5.7 | cpu |
| std_c_r2__s0 | direct | 73472 | 6000 | 40 | 0.9242 | 18.1 | 0.3 | cpu |
| std_c_r8__s0 | direct | 274304 | 6000 | 40 | 1.0673 | 57.8 | 2.5 | cpu |
| std_p__s0 | direct | 40000 | 6000 | 40 | 1.0482 | 12.8 | 0.1 | cpu |
| cot_l1__s0 | cot | 40000 | 8675 | 24 | 0.4079 | 13.3 | 6.0 | cpu |
| cot_l2__s0 | cot | 73472 | 8675 | 24 | 0.0759 | 21.0 | 5.7 | cpu |

## Diagnostics

- Canonical condition `looped_r8` seed_index 0; selected examples: 16
- PCA explained variance ratio: 0.352, 0.206
- Loop-wise logit-lens accuracy on IID (restricted to k >= t): t=1:29.3%, t=2:40.5%, t=3:48.4%, t=4:52.1%, t=5:55.2%, t=6:56.3%, t=7:57.6%, t=8:57.2%
- Loop-wise linear probe test accuracy on IID (table-level split, k >= t): t=1:30.4%, t=2:41.0%, t=3:50.1%, t=4:51.6%, t=5:51.7%, t=6:53.1%, t=7:55.0%, t=8:49.3%
- Attention-table lookup alignment rate, mean head (chance = 16.7%): t=1:21.9%, t=2:18.8%, t=3:28.1%, t=4:10.9%, t=5:28.1%, t=6:17.2%, t=7:26.6%, t=8:21.9%
- Files: `diagnostics/aggregate.json`, `diagnostics/examples.json`

## Caveats / notes

- `std_p` parameter search: target looped_r8 = 40000 params; selected one-block standard d_model=64, d_ff=128 -> 40000 params (0.0000% diff). With parameter-free sinusoidal encodings, Looped-R8 and one-block Std have identical parameter counts, so the parameter-matched baseline coincides with the compute-matched std_c R1 architecture.
- Standard model depth limits early exit to t <= depth; looped models can be run at any t >= 1 using the fixed sinusoidal loop-step encodings.
- Cycle coincidence: on a random function over 6 values, orbits enter short cycles quickly, so for t < k, f^t(s) = f^k(s) fairly often (e.g. f^8(s) = f^14(s) on cycles of length 1, 2, or 3). Final-answer accuracy at t < k is therefore not zero even without k pointer-chasing steps; `direct_metrics.csv` and the sweep tables also report non-coincident accuracy restricted to examples where k <= t or f^t(s) != f^k(s).
- KV-cache FLOPs are analytic hypotheticals; no cached runtime is implemented.

