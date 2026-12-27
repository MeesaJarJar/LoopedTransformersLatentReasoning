# Phase 3 summary - phase3_pilot

- Config: `D:\repos\NovelAI\looped-latent-poc\phase3\configs\pilot.json`
- Output: `D:\repos\NovelAI\looped-latent-poc\results\phase3\pilot`
- Generated: 2026-12-27T03:15:25Z
- Device requested `auto` -> selected `cpu`; total wall time 12.1m
- Seeds (indices): [0]; base seed 20261226
- Completed runs: 5

## Clean table-disjoint data

- Schema `phase3-clean-table-disjoint-v1`; pool rule: random.Random(base_seed + pool_seed_offset).shuffle(list(range(46656))); first train_pool_size IDs sorted -> train pool, remaining sorted -> eval pool
- Pool seed 20270227; train pool 31104 tables (sha256 `cefcbc6e8399f37d...`), eval pool 15552 tables (sha256 `d405eadc514f9c25...`); pools disjoint.
- Sizes: train=6000, iid=500, ood_mid=500, ood_long=500
- `iid` k histogram {'1': 63, '2': 63, '3': 63, '4': 63, '5': 62, '6': 62, '7': 62, '8': 62}; unique tables 488, unique (table,start) 496, mean prompts/unique table 1.025, max prompts per table 2
- `ood_mid` k histogram {'9': 125, '10': 125, '11': 125, '12': 125}; unique tables 491, unique (table,start) 500, mean prompts/unique table 1.018, max prompts per table 2
- `ood_long` k histogram {'13': 125, '14': 125, '15': 125, '16': 125}; unique tables 491, unique (table,start) 499, mean prompts/unique table 1.018, max prompts per table 2
- Prompt-key overlaps: {'train__iid': 0, 'train__ood_mid': 0, 'train__ood_long': 0, 'iid__ood_mid': 0, 'iid__ood_long': 0, 'ood_mid__ood_long': 0}; table-ID overlaps: {'train__iid': 0, 'train__ood_mid': 0, 'train__ood_long': 0} (all zero).
- Pool usage: train pool unused 25642, eval pool unused 14128; train tables inside eval pool = 0, eval tables inside train pool = 0.

## Conditions

| Condition | Arch / kind | Config | Params (base + halt head = total) | t_max / loops |
|---|---|---|---|---:|
| looped_adaptive_aux | looped_adaptive_aux / base | eval_mode=adaptive_k, aux={'mode': 'adaptive_k', 'lambda': 1.0}, hrt=None | 40000 | 8 (headline None) |
| halt_ponder_b0 | halting / halting | scheme=ponder, beta=0.0, aux_lambda=0.0, lambda_h=1.0, final_ce_weight=0.0, threshold=0.5 | 40000 + 4161 = 44161 | 16 |
| halt_ponder_b01 | halting / halting | scheme=ponder, beta=0.1, aux_lambda=0.0, lambda_h=1.0, final_ce_weight=0.0, threshold=0.5 | 40000 + 4161 = 44161 | 16 |
| halt_bce_lh2 | halting / halting | scheme=bce, beta=0.0, aux_lambda=0.0, lambda_h=2.0, final_ce_weight=0.0, threshold=0.5 | 40000 + 4161 = 44161 | 16 |
| halt_ponder_aux_b0 | halting / halting | scheme=ponder, beta=0.0, aux_lambda=1.0, lambda_h=1.0, final_ce_weight=0.0, threshold=0.5 | 40000 + 4161 = 44161 | 16 |

## Explicit-k learned halting (hard halt)

Hard-halt inference uses the learned hazards: Ponder = first t with cumulative halting mass >= threshold (fallback T_max); BCE = first t with sigmoid(hazard_t) >= threshold (fallback T_max); answer = argmax VALUE-class logits z_t at halted step. No oracle loop schedule is used at inference. Cells show mean +/- sample SD [min, max] across seeds when >1 seed (single seed: plain value). Non-coincident accuracy excludes examples with t* < k where returning f^{t*}(s) already equals f^k(s); mixture accuracy uses all T_max loops (Ponder only, not saved compute).

### Halting - iid

| Condition | Accuracy | Non-coincident | Mixture | mean t* | mean k | mean abs(t*-k) | under / exact / over halt | E[t] | Halt entropy (nats) | Loops saved vs T_max | No-cache FLOPs | KV-cache FLOPs* |
|---|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| halt_ponder_b0 | 51.6% | 41.6% | 51.6% | 1.01 | 4.48 | 3.48 | 87.2% / 12.6% / 0.2% | 1.01 | 0.00 | 93.7% | 1.281e+06 | 1.182e+06 |
| halt_ponder_b01 | 54.2% | 46.1% | 54.2% | 1.00 | 4.48 | 3.48 | 87.4% / 12.6% / 0.0% | 1.00 | 0.00 | 93.8% | 1.265e+06 | 1.166e+06 |
| halt_bce_lh2 | 37.0% | 37.0% | - | 4.48 | 4.48 | 0.00 | 0.0% / 100.0% / 0.0% | 4.50 | 0.02 | 72.0% | 5.693e+06 | 5.594e+06 |
| halt_ponder_aux_b0 | 57.6% | 56.5% | 57.2% | 9.83 | 4.48 | 5.46 | 5.2% / 7.0% / 87.8% | 9.58 | 1.64 | 38.6% | 1.149e+07 | 1.139e+07 |

\* KV-cache FLOPs are an optimistic analytic hypothetical, not implemented runtime. Hard-halt FLOPs include t* block passes, one LM head (Phase 2 convention), and t* halting-head evaluations.

### Halting - ood_mid

| Condition | Accuracy | Non-coincident | Mixture | mean t* | mean k | mean abs(t*-k) | under / exact / over halt | E[t] | Halt entropy (nats) | Loops saved vs T_max | No-cache FLOPs | KV-cache FLOPs* |
|---|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| halt_ponder_b0 | 49.6% | 40.9% | 49.6% | 1.06 | 10.50 | 9.44 | 100.0% / 0.0% / 0.0% | 1.06 | 0.02 | 93.4% | 1.845e+06 | 1.707e+06 |
| halt_ponder_b01 | 44.8% | 36.2% | 44.6% | 1.00 | 10.50 | 9.50 | 100.0% / 0.0% / 0.0% | 1.00 | 0.00 | 93.8% | 1.757e+06 | 1.619e+06 |
| halt_bce_lh2 | 32.4% | 28.8% | - | 8.24 | 10.50 | 2.81 | 88.0% / 7.4% / 4.6% | 8.44 | 0.29 | 48.5% | 1.338e+07 | 1.324e+07 |
| halt_ponder_aux_b0 | 61.0% | 42.0% | 60.6% | 8.44 | 10.50 | 2.86 | 77.8% / 7.4% / 14.8% | 8.30 | 1.67 | 47.3% | 1.378e+07 | 1.364e+07 |

\* KV-cache FLOPs are an optimistic analytic hypothetical, not implemented runtime. Hard-halt FLOPs include t* block passes, one LM head (Phase 2 convention), and t* halting-head evaluations.

### Halting - ood_long

| Condition | Accuracy | Non-coincident | Mixture | mean t* | mean k | mean abs(t*-k) | under / exact / over halt | E[t] | Halt entropy (nats) | Loops saved vs T_max | No-cache FLOPs | KV-cache FLOPs* |
|---|---|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| halt_ponder_b0 | 39.8% | 33.1% | 39.8% | 1.02 | 14.50 | 13.48 | 100.0% / 0.0% / 0.0% | 1.02 | 0.01 | 93.7% | 2.125e+06 | 1.962e+06 |
| halt_ponder_b01 | 33.0% | 26.4% | 33.0% | 1.00 | 14.50 | 13.50 | 100.0% / 0.0% / 0.0% | 1.00 | 0.00 | 93.8% | 2.095e+06 | 1.931e+06 |
| halt_bce_lh2 | 34.2% | 23.6% | - | 7.00 | 14.50 | 7.50 | 100.0% / 0.0% / 0.0% | 7.02 | 0.06 | 56.2% | 1.364e+07 | 1.348e+07 |
| halt_ponder_aux_b0 | 57.2% | 34.3% | 57.8% | 8.00 | 14.50 | 6.64 | 95.8% / 0.6% / 3.6% | 7.89 | 1.60 | 50.0% | 1.556e+07 | 1.540e+07 |

\* KV-cache FLOPs are an optimistic analytic hypothetical, not implemented runtime. Hard-halt FLOPs include t* block passes, one LM head (Phase 2 convention), and t* halting-head evaluations.

### Halting - accuracy and loop counts by k (mean over seeds)

Cells: accuracy (raw), or raw / non-coincident when they differ; `t*` is mean halted loops. Full per-k tables in `halting_by_k.csv` / `halting_by_k_aggregates.csv`.

#### iid by k

| Condition | k=1 | k=2 | k=3 | k=4 | k=5 | k=6 | k=7 | k=8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| halt_ponder_b0 | 41.3% (t*=1.0) | 50.8% / 36.6% (t*=1.0) | 42.9% / 31.4% (t*=1.0) | 55.6% / 55.3% (t*=1.0) | 53.2% / 44.4% (t*=1.0) | 58.1% / 40.5% (t*=1.1) | 58.1% / 52.4% (t*=1.0) | 53.2% / 37.2% (t*=1.0) |
| halt_ponder_b01 | 54.0% (t*=1.0) | 50.8% / 37.5% (t*=1.0) | 52.4% / 45.7% (t*=1.0) | 54.0% / 50.0% (t*=1.0) | 48.4% / 48.1% (t*=1.0) | 58.1% / 43.2% (t*=1.0) | 64.5% / 52.4% (t*=1.0) | 51.6% / 37.2% (t*=1.0) |
| halt_bce_lh2 | 20.6% (t*=1.0) | 27.0% (t*=2.0) | 39.7% (t*=3.0) | 49.2% (t*=4.0) | 33.9% (t*=5.0) | 40.3% (t*=6.0) | 48.4% (t*=7.0) | 37.1% (t*=8.0) |
| halt_ponder_aux_b0 | 42.9% (t*=9.0) | 71.4% (t*=9.7) | 55.6% (t*=10.7) | 55.6% (t*=10.2) | 54.8% (t*=10.6) | 61.3% (t*=9.7) | 62.9% / 62.1% (t*=9.4) | 56.5% / 46.9% (t*=9.3) |

#### ood_mid by k

| Condition | k=9 | k=10 | k=11 | k=12 |
|---|---:|---:|---:|---:|
| halt_ponder_b0 | 59.2% / 53.7% (t*=1.1) | 63.2% / 51.4% (t*=1.1) | 37.6% / 35.1% (t*=1.0) | 38.4% / 28.6% (t*=1.0) |
| halt_ponder_b01 | 57.6% / 51.9% (t*=1.0) | 52.0% / 39.2% (t*=1.0) | 38.4% / 35.1% (t*=1.0) | 31.2% / 25.3% (t*=1.0) |
| halt_bce_lh2 | 33.6% / 34.0% (t*=8.7) | 32.8% / 35.3% (t*=8.7) | 29.6% / 18.9% (t*=8.4) | 33.6% / 26.1% (t*=7.1) |
| halt_ponder_aux_b0 | 64.0% / 47.1% (t*=8.2) | 66.4% / 48.1% (t*=8.2) | 52.0% / 32.7% (t*=8.5) | 61.6% / 38.8% (t*=8.9) |

#### ood_long by k

| Condition | k=13 | k=14 | k=15 | k=16 |
|---|---:|---:|---:|---:|
| halt_ponder_b0 | 47.2% / 40.7% (t*=1.0) | 44.0% / 34.9% (t*=1.0) | 38.4% / 33.3% (t*=1.0) | 29.6% / 27.5% (t*=1.0) |
| halt_ponder_b01 | 34.4% / 29.6% (t*=1.0) | 33.6% / 25.6% (t*=1.0) | 32.8% / 22.8% (t*=1.0) | 31.2% / 29.0% (t*=1.0) |
| halt_bce_lh2 | 33.6% / 0.0% (t*=7.0) | 35.2% / 21.4% (t*=7.0) | 35.2% / 35.7% (t*=7.0) | 32.8% / 27.8% (t*=7.0) |
| halt_ponder_aux_b0 | 58.4% / 37.2% (t*=8.1) | 60.0% / 33.3% (t*=8.1) | 56.8% / 31.0% (t*=8.0) | 53.6% / 35.7% (t*=7.9) |

### Halting - loop-wise answer accuracy vs hold target x_{min(t,k)} (mean over seeds, IID)

Accuracy of argmax z_t against x_{min(t,k)} at each loop t (training-time readout quality; full curves for all splits in `halting_loop_target_accuracy.csv`).

| Condition | t=1 | t=2 | t=3 | t=4 | t=5 | t=6 | t=7 | t=8 | t=9 | t=10 | t=11 | t=12 | t=13 | t=14 | t=15 | t=16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| halt_ponder_b0 | 41.6% | 33.4% | 26.4% | 23.0% | 21.8% | 20.8% | 20.8% | 19.8% | 19.0% | 19.0% | 19.0% | 19.0% | 19.0% | 19.0% | 19.0% | 19.0% |
| halt_ponder_b01 | 41.4% | 38.4% | 31.2% | 30.6% | 28.8% | 26.4% | 24.6% | 23.2% | 23.0% | 22.0% | 21.2% | 20.8% | 20.2% | 20.4% | 19.6% | 19.2% |
| halt_bce_lh2 | 27.4% | 31.6% | 35.8% | 37.0% | 37.2% | 38.2% | 40.0% | 40.4% | 40.4% | 40.0% | 38.2% | 39.4% | 39.2% | 38.8% | 38.8% | 38.4% |
| halt_ponder_aux_b0 | 30.2% | 47.8% | 54.6% | 58.6% | 56.6% | 57.8% | 59.2% | 57.6% | 57.8% | 58.2% | 58.4% | 58.6% | 58.6% | 58.4% | 58.2% | 58.0% |

## Clean-split baselines - direct headline accuracy

Headline t: `k` = adaptive k loops per example (oracle horizon, raw = non-coincident); integer = fixed loops/blocks. Mean +/- SD [min, max] over seeds.

| Condition | t | Params | IID raw | IID non-coinc | OOD_MID raw | OOD_MID non-coinc | OOD_LONG raw | OOD_LONG non-coinc | IID no-cache FLOPs |
|---|---:|---:|---|---|---|---|---|---|---:|
| looped_adaptive_aux | k | 40000 | 58.4% | 58.4% | 57.2% | 57.2% | 55.6% | 55.6% | 5.656e+06 |

Full fixed-t sweep rows for baselines are in `direct_metrics.csv` (per run) and `summary.json -> direct_rows`; `direct_headline_aggregates.csv` has the multi-seed headline aggregates.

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
| looped_adaptive_aux__s0 | base | 6000 | 40 | 1.6734 | 77.3 | 4.8 | cpu |
| halt_ponder_b0__s0 | halting | 6000 | 40 | 0.9963 | 164.6 | 0.4 | cpu |
| halt_ponder_b01__s0 | halting | 6000 | 40 | 1.1410 | 160.9 | 0.4 | cpu |
| halt_bce_lh2__s0 | halting | 6000 | 40 | 1.5162 | 162.8 | 0.4 | cpu |
| halt_ponder_aux_b0__s0 | halting | 6000 | 40 | 1.5894 | 152.3 | 0.4 | cpu |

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

