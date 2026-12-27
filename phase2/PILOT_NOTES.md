# Phase 2 Pilot Notes — Latent Pointer Chasing

**Command:** `D:\python312\python.exe -m phase2.experiments.run_experiment --config phase2/configs/pilot.json` (run from `D:\repos\NovelAI\looped-latent-poc`)  
**Artifacts:** `results/phase2/iteration/pilot/` (`summary.md`, `summary.json`, CSVs, `conditions/`, `checkpoints/`, `diagnostics/`, `data/`, `run_meta.json`)  
**Tests:** `D:\python312\python.exe -m pytest phase2/tests -q` → **38 passed**  
**Device:** `auto` → **CPU** (`CUDA free memory 3.77 GiB < threshold 8.00 GiB; using CPU`)  
**Wall time:** **226.0 s = 3.8 min** (well inside the 6–8 min pilot target)  
**Status:** pilot only; `full.json` is proposed and has **not** been run.

---

## 1. Exact pilot settings

| Item | Value |
|---|---|
| Base seed / seed indices | 20261226 / `[0]` (one seed) |
| Data seed | 20261226 (shared across conditions) |
| Train set | 6000 examples, k uniform in {1..8}, unique `(table_id, start, k)` prompts |
| Eval sets | IID k∈1..8 (2000; 250/k), OOD_MID k∈9..12 (2000; 500/k), OOD_LONG k∈13..16 (2000; 500/k); zero overlap with train or each other (verified in `data/split_meta.json`) |
| Model width | d_model 64, 4 heads, d_ff 128, dropout 0, tie-free LM head, fixed sinusoidal positional encodings |
| Loop encodings | fixed sinusoidal loop-step encodings, **`loop_enc_scale = 0.1`** (pilot calibration; see §6) |
| Optimizer / schedule | AdamW, lr 2e-3, weight decay 0.01, warmup 5%, cosine to 5% of lr, grad clip 1.0, batch 128 |
| Direct epochs | 40 (looped_r2, looped_r8, std_c_r2, std_c_r8, std_p) |
| CoT epochs | 24 (cot_l1, cot_l2); 8675 samples = 6000 full + 2675 truncated (cutoffs: 0→1110, 1→754, 2→536, 4→275) |
| Direct loop sweep | `t ∈ {1,2,3,4,5,6,7,8,9,10,12,14,16}` for looped; `t=1..R` for standard; `t=1` for std_p |
| CoT budgets | `T ∈ {0,1,2,4,8,12,16}`, greedy decoding |
| Eval batch sizes | 512 direct, 256 CoT |
| Diagnostics | canonical `looped_r8__s0`, `t_max=8`, 16 selected examples (14 IID covering k=1..8, 1 ood_mid k=12, 1 ood_long k=16; 11 cycle types), probes on IID eval (2000), 70/30 table-level split |

Conditions (architecture facts as run):

| Condition | Arch | Effective loops/blocks | Params | Headline t | Final train loss |
|---|---|---:|---:|---:|---:|
| looped_r2 | looped shared block | 2 | 40,000 | 2 | 0.7602 |
| looped_r8 | looped shared block | 8 | 40,000 | 8 | 0.8864 |
| std_c_r2 | 2 untied blocks | 2 | 73,472 | 2 | 0.9242 |
| std_c_r8 | 8 untied blocks | 8 | 274,304 | 8 | 1.0673 |
| std_p | 1 untied block (param-matched search) | 1 | 40,000 | 1 | 1.0482 |
| cot_l1 | 1 untied block, CoT target | 1 | 40,000 | — | 0.4079 |
| cot_l2 | 2 untied blocks, CoT target | 2 | 73,472 | — | 0.0759 |

`std_p` search: target Looped-R8 = 40,000 params; best one-block standard = d_model 64, d_ff 128, **40,000 params (0.0000% diff)**. Because sinusoidal loop encodings add no parameters, Looped-R8 and a 1-block Std have identical parameter counts, so the searched `std_p` is the same architecture as a standard 1-block model (`std_c R1`); it was not forced wider because that would break parameter matching.

### Runtime breakdown (CPU)

| Stage | Train s | Eval s | Wall s |
|---|---:|---:|---:|
| data | — | — | 0.13 |
| looped_r2 | 20.4 | 7.6 | 29.3 |
| looped_r8 | 51.7 | 5.7 | 57.5 |
| std_c_r2 | 18.1 | 0.3 | 18.4 |
| std_c_r8 | 57.8 | 2.5 | 60.4 |
| std_p | 12.8 | 0.1 | 13.0 |
| cot_l1 | 13.3 | 6.0 | 19.3 |
| cot_l2 | 21.0 | 5.7 | 26.8 |
| diagnostics | — | — | 0.83 |
| summary | — | — | 0.07 |
| **total** | | | **226.0 s (3.8 min)** |

Device note: the machine's RTX 4070 (12 GiB) is shared and was fluctuating between ~0.7–8.3 GiB free and 13–100% utilization. An earlier attempt with a 2 GiB memory-only threshold selected CUDA and took **16.7 min** (e.g. cot_l1 eval alone 320 s under contention, looped_r2 train 97 s vs 20 s on CPU), so those artifacts were discarded and the pilot was re-run with the revised auto policy (`free >= 8 GiB`, `utilization <= 10%`, plus a tiny 4-loop CUDA-vs-CPU speed check; otherwise CPU). The pilot artifacts are the clean CPU run above. CUDA is still selectable explicitly (`--device cuda`) or automatically if the shared GPU is genuinely idle and faster.

---

## 2. Pilot results — direct models

### Headline accuracy (at t = R_train / depth)

`non-coinc` = accuracy on examples where k <= t or f^t(s) != f^k(s) (see §4).

| Condition | t | Params | IID raw | IID non-coinc | OOD_MID raw | OOD_MID non-coinc | OOD_LONG raw | OOD_LONG non-coinc | IID FLOPs no-cache | IID FLOPs KV-cache* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| looped_r2 | 2 | 40,000 | **55.1%** | 45.2% | **56.8%** | 40.9% | **56.6%** | 38.0% | 2.410e6 | 2.311e6 |
| looped_r8 | 8 | 40,000 | 51.3% | 51.3% | 50.6% | 29.1% | 55.0% | 34.7% | 9.325e6 | 9.225e6 |
| std_c_r2 | 2 | 73,472 | 51.1% | 41.9% | 51.5% | 37.5% | 48.0% | 36.4% | 2.410e6 | 2.311e6 |
| std_c_r8 | 8 | 274,304 | 47.1% | 47.1% | 50.4% | 25.0% | 50.1% | 24.0% | 9.325e6 | 9.225e6 |
| std_p | 1 | 40,000 | 51.3% | 43.1% | 52.9% | 45.8% | 43.5% | 36.2% | 1.258e6 | 1.159e6 |

\* KV-cache FLOPs are an optimistic analytic hypothetical, not implemented runtime.

### Accuracy by k (raw / non-coincident)

IID at headline t:

| Condition | k=1 | k=2 | k=3 | k=4 | k=5 | k=6 | k=7 | k=8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| looped_r2 (t=2) | 48/48 | 52/52 | 54/35 | 55/39 | 61/49 | 54/34 | 62/44 | 55/45 |
| looped_r8 (t=8) | 38/38 | 43/43 | 54/54 | 56/56 | 55/55 | 51/51 | 56/56 | 57/57 |
| std_c_r2 (t=2) | 45/45 | 45/45 | 52/35 | 54/48 | 57/46 | 51/36 | 54/36 | 52/41 |
| std_c_r8 (t=8) | 40/40 | 44/44 | 46/46 | 51/51 | 49/49 | 49/49 | 51/51 | 47/47 |
| std_p (t=1) | 40/40 | 42/30 | 54/41 | 58/52 | 52/46 | 56/47 | 54/58 | 53/42 |

OOD_MID at headline t (raw / non-coincident):

| Condition | k=9 | k=10 | k=11 | k=12 |
|---|---:|---:|---:|---:|
| looped_r2 (t=2) | 59/39 | 57/41 | 56/45 | 55/39 |
| looped_r8 (t=8) | 52/30 | 54/30 | 45/26 | 51/31 |
| std_c_r2 (t=2) | 52/34 | 54/41 | 50/38 | 50/41 |
| std_c_r8 (t=8) | 47/21 | 54/28 | 50/32 | 51/18 |
| std_p (t=1) | 54/49 | 56/50 | 48/41 | 54/44 |

OOD_LONG at headline t (raw / non-coincident):

| Condition | k=13 | k=14 | k=15 | k=16 |
|---|---:|---:|---:|---:|
| looped_r2 (t=2) | 59/41 | 55/51 | 54/33 | 58/37 |
| looped_r8 (t=8) | 52/35 | 53/27 | 55/35 | 59/38 |
| std_c_r2 (t=2) | 49/36 | 45/42 | 50/37 | 49/34 |
| std_c_r8 (t=8) | 53/26 | 48/15 | 48/24 | 52/23 |
| std_p (t=1) | 48/56 | 39/28 | 45/41 | 42/33 |

Looped_r8 test-time loop extrapolation at **t=16** (OOD_LONG raw = non-coincident because t >= k):

| Split | k=1/13 | k=2/14 | k=3/15 | k=4/16 | k=5 | k=6 | k=7 | k=8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| IID (t=16) | 35 | 42 | 45 | 46 | 47 | 48 | 49 | 49 |
| OOD_LONG (t=16) | 48 | 46 | 47 | 47 | — | — | — | — |

### Loop / early-exit summary

`looped_r8` (raw / non-coincident, %):

| t | IID raw | IID adj | OOD_MID raw | OOD_MID adj | OOD_LONG raw | OOD_LONG adj |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 39.0 | 33.6 | 38.0 | 34.3 | 37.1 | 33.2 |
| 2 | 43.4 | 33.8 | 42.4 | 31.4 | 43.6 | 31.1 |
| 3 | 47.5 | 37.0 | 46.6 | 30.4 | 47.4 | 26.9 |
| 4 | 49.6 | 41.3 | 48.5 | 25.8 | 50.3 | 27.3 |
| 5 | 51.6 | 46.0 | 49.1 | 29.0 | 53.1 | 30.3 |
| 6 | 52.5 | 48.3 | 51.0 | 30.5 | 54.1 | 31.1 |
| 7 | 51.9 | 49.7 | 51.0 | 32.5 | 54.8 | 34.2 |
| 8 * | 51.3 | 51.3 | 50.6 | 29.1 | 55.0 | 34.7 |
| 9 | 51.1 | 51.1 | 50.8 | 43.3 | 54.0 | 33.9 |
| 10 | 50.6 | 50.6 | 50.4 | 46.5 | 53.1 | 33.6 |
| 12 | 48.8 | 48.8 | 48.9 | 48.9 | 51.5 | 33.0 |
| 14 | 47.4 | 47.4 | 46.9 | 46.9 | 49.5 | 43.8 |
| 16 | 45.1 | 45.1 | 44.9 | 44.9 | 46.9 | 46.9 |

Other conditions (selected t; full tables in `summary.md` / `direct_metrics.csv`):

| Condition | t | IID raw / adj | OOD_MID raw / adj | OOD_LONG raw / adj |
|---|---:|---:|---:|---:|
| looped_r2 | 1 | 37.4 / 31.8 | 42.8 / 37.7 | 42.1 / 37.8 |
| looped_r2 | 2 * | 55.1 / 45.2 | 56.8 / 40.9 | 56.6 / 38.0 |
| looped_r2 | 8 | 32.1 / 32.1 | 33.4 / 22.0 | 32.6 / 23.2 |
| looped_r2 | 16 | 27.9 / 27.9 | 28.9 / 28.9 | 29.4 / 29.4 |
| std_c_r2 | 1 | 35.6 / 31.1 | 35.6 / 30.3 | 30.1 / 26.6 |
| std_c_r2 | 2 * | 51.1 / 41.9 | 51.5 / 37.5 | 48.0 / 36.4 |
| std_c_r8 | 1 | 30.8 / 27.2 | 31.4 / 28.2 | 30.8 / 29.6 |
| std_c_r8 | 4 | 43.6 / 36.6 | 43.5 / 22.4 | 43.1 / 21.0 |
| std_c_r8 | 8 * | 47.1 / 47.1 | 50.4 / 25.0 | 50.1 / 24.0 |
| std_p | 1 * | 51.3 / 43.1 | 52.9 / 45.8 | 43.5 / 36.2 |

Observations:
- Direct models are **under-trained / only partially solving the task** at pilot scale (IID raw 47–55%; non-coincident at headline 42–51%). Losses remain 0.76–1.07, far from CoT's 0.066, and there is a large train/eval gap. No claim about looped vs standard should be made from one weak pilot seed: looped_r8 is nominally above std_c_r8 on every split (IID 51.3% vs 47.1%; OOD_LONG non-coincident 34.7% vs 24.0%), and looped_r2 is nominally above std_c_r2, but differences are small, single-seed, and both models are far from ceiling.
- **Loop-count extrapolation:** looped_r8 evaluated at `t=16` (2× training loops) keeps ~45–47% raw accuracy on IID/OOD_MID/OOD_LONG, including **46.9% raw = non-coincident accuracy on OOD_LONG** (all k=13..16, t=16 ≥ k). Accuracy declines only gently beyond t=8 (IID 51.3→45.1%). By contrast looped_r2 degrades from 55.1% at t=2 to 27.9% at t=16. This is a promising signal that sinusoidal loop-step encodings give usable longer-horizon behavior, though absolute accuracy is far from solved.
- `std_p` at t=1 gets 51.3% raw IID (43.1% non-coincident); because t=1 < k for most examples, much of its OOD raw accuracy is cycle coincidence.

---

## 3. Pilot results — CoT baselines

Greedy decoding; all 7 budgets × 3 splits are in `summary.md` / `cot_metrics.csv`.

| Condition | T | IID final | OOD_MID final | OOD_LONG final | IID trace len | IID marker em. | IID prefix exact | IID step acc | IID FLOPs no-cache | IID FLOPs KV-cache* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cot_l1 | 0 | 49.1% | 40.6% | 32.9% | 0.00 | 0.0% | 100.0% | — | 1.339e6 | 1.229e6 |
| cot_l1 | 1 | 52.4% | 45.0% | 34.4% | 0.88 | 12.5% | 50.1% | 43.0% | 2.668e6 | 1.297e6 |
| cot_l1 | 2 | 53.2% | 46.9% | 36.6% | 1.62 | 25.0% | 50.1% | 47.6% | 3.936e6 | 1.355e6 |
| cot_l1 | 4 | 54.6% | 50.0% | 40.6% | 2.75 | 50.0% | 50.1% | 52.9% | 6.170e6 | 1.445e6 |
| cot_l1 | 8 | 54.9% | 51.0% | 38.9% | 3.50 | 100.0% | 50.1% | 55.2% | 8.577e6 | 1.507e6 |
| cot_l1 | 12 | 54.9% | 49.0% | 36.8% | 3.50 | 100.0% | 50.1% | 55.2% | 8.577e6 | 1.507e6 |
| cot_l1 | 16 | 54.9% | 49.5% | 35.3% | 3.50 | 100.0% | 50.1% | 55.2% | 8.577e6 | 1.507e6 |
| cot_l2 | 0 | 56.7% | 40.3% | 40.4% | 0.00 | 0.0% | 100.0% | — | 2.565e6 | 2.451e6 |
| cot_l2 | 1 | 69.5% | 44.7% | 44.1% | 0.88 | 12.5% | 100.0% | 100.0% | 5.112e6 | 2.581e6 |
| cot_l2 | 2 | 77.5% | 49.7% | 45.8% | 1.62 | 25.0% | 100.0% | 100.0% | 7.543e6 | 2.693e6 |
| cot_l2 | 4 | 86.8% | 55.0% | 45.8% | 2.75 | 50.0% | 100.0% | 100.0% | 1.183e7 | 2.862e6 |
| cot_l2 | 8 | **98.0%** | 54.5% | 45.8% | 3.50 | 100.0% | 100.0% | 100.0% | 1.644e7 | 2.978e6 |
| cot_l2 | 12 | 98.0% | 54.5% | 45.8% | 3.50 | 100.0% | 100.0% | 100.0% | 1.644e7 | 2.978e6 |
| cot_l2 | 16 | 98.0% | 54.5% | 45.8% | 3.50 | 100.0% | 100.0% | 100.0% | 1.644e7 | 2.978e6 |

\* KV-cache FLOPs are an optimistic analytic hypothetical, not implemented runtime.

Additional OOD trace metrics (T=8):
- **cot_l2**: OOD_MID final 54.5%, trace len 4.38, marker emitted 1.000, prefix exact 45.2% (non-empty same), step accuracy 61.8%; OOD_LONG final 45.8%, trace len 1.23, marker emitted 1.000, prefix exact 32.3%, step accuracy 35.3%. On OOD_LONG the model exits early (mean trace ~1.2 tokens instead of 15), so trace/final correctness is partial (and raw final accuracy at such short traces is inflated by cycle coincidence; e.g. T=2+ marker rate 0.773→1.000).
- **cot_l1**: OOD_MID T=8 final 51.0%, trace len 6.84, prefix 37.9%, step 52.0%; OOD_LONG T=8 final 38.9%, trace len 6.48, prefix 23.2%, step 44.3%; at T=16 it keeps emitting (trace len 12.16, marker 0.302) and final drops to 35.3% (prefix 8.9%, step 34.8%).
- On IID, cot_l2 emits the full oracle trace and marker after exactly k-1 steps (mean trace len 3.50) and solves 98.0% of final answers; trace full-exact rate 100.0% at T=8. cot_l1 only reaches 54.9% with 50.1% trace prefix exact and 55.2% step accuracy.

CoT protocol mismatch (documented): training puts voluntary `ANSWER_MARK` only after k-1 trace tokens and forced markers only at cutoffs strictly below k-1 (`{0,1,2,4}` for training k≤8), while inference lets the model emit the marker at any step. This likely contributes to cot_l2's early marker emission on OOD contexts.

---

## 4. Cycle coincidence: a concrete evaluation flaw found in the pilot

On random functions over 6 values, orbits enter short cycles quickly. For `t < k`, an oracle that only applies `t` steps and returns `f^t(s)` already returns the correct final answer whenever the cycle period divides `k - t`. Measured on the pilot `ood_long` split:

| t | 1 | 2 | 4 | 8 | 12 | 16 |
|---|---:|---:|---:|---:|---:|---:|
| P(f^t(s) = f^k(s)), all examples (t<k) | 0.530 | 0.611 | 0.714 | 0.679 | 0.673 | — (k≤t) |

At `t=8` by k: k=13 **50.8%**, k=14 **90.4%**, k=15 **49.4%**, k=16 **81.0%**. For `ood_mid`, `t=8` by k: 9→47.4%, 10→77.0%, 11→61.0%, 12→81.8% (overall 66.8%).

Consequence: final-answer accuracy at `t<k` is not zero, and a model that only chases `t` pointers can score highly on long-horizon OOD purely because cycles return to the same value. This explains why `std_c_r8` (depth 8, cannot execute >8 lookups) shows ~50% raw OOD_LONG accuracy at t=8, and why models at t=1–2 look surprisingly good on raw OOD accuracy. We therefore kept the required raw accuracy tables **and added non-coincident accuracy** (restricted to `k <= t` or `f^t(s) != f^k(s)`), per-k coincidence rates, and oracle-shortcut accuracy to every direct evaluation row/CSV (per-example non-coincident masks in NPZ). The task/data were not changed. Report writers should lead with non-coincident accuracy for any `t<k` claim; raw accuracy is still the literal answer accuracy of the model.

---

## 5. Diagnostics smoke (canonical `looped_r8__s0`, checkpoint + saved data)

Files: `diagnostics/aggregate.json` (60 KB) and `diagnostics/examples.json` (931 KB); diagnostics runtime 0.83 s.

- **Selection:** 16 examples = 14 IID (k=1..8 covered) + 1 ood_mid k=12 + 1 ood_long k=16; cycle types covered: `c1_oncycle` 2, `c1_tail` 2, `c2_oncycle` 2, `c2_tail` 2, `c3_oncycle` 2, `c3_tail` 1, `c4_oncycle` 1, `c4_tail` 1, `c5_oncycle` 1, `c5_tail` 1, `c6_oncycle` 1.
- **PCA** of QUERY hidden states over loops t=1..8: explained variance ratio **0.352, 0.206** (first two components); 2D coords for every example/loop in `aggregate.json → pca.coords`.
- **Loop-wise logit lens on IID eval** (top VALUE of `head(ln_f(h_t))` vs true `f^t(s)`, restricted to `k >= t`):

| t | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| n (k≥t) | 2000 | 1750 | 1500 | 1250 | 1000 | 750 | 500 | 250 |
| logit-lens acc | 29.3% | 40.5% | 48.4% | 52.1% | 55.2% | 56.3% | 57.6% | 57.2% |

  Accuracy over all 2000 IID examples (ignoring k≥t) is similar: 29.3, 39.8, 47.7, 51.2, 54.1, 54.2, 54.6, 54.6%.

- **Linear probes** (multinomial logistic regression on `h_t`, table-level 70/30 split, k≥t; chance 16.7%):

| t | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| n train / test | 1401/599 | 1233/517 | 1061/439 | 882/368 | 712/288 | 524/226 | 360/140 | 181/69 |
| probe test acc | 30.4% | 41.0% | 50.1% | 51.6% | 51.7% | 53.1% | 55.0% | 49.3% |
| probe train acc | 36.9% | 49.2% | 57.0% | 63.3% | 60.7% | 65.3% | 68.1% | 72.4% |

- **Attention lookup from QUERY** (mean over 16 selected examples; alignment = argmax over table positions 0..5 equals pointer `f^{t-1}(s)`, t=1 pointer = start `s`; chance 16.7%):

| t | mean table-position mass (indices 0..5) | other mass | alignment (mean head) | any-head aligned | mean target-table mass |
|---:|---|---:|---:|---:|---:|
| 1 | [.135, .226, .145, .117, .162, .104] | 0.111 | 21.9% | 62.5% | 0.165 |
| 2 | [.030, .122, .145, .168, .238, .214] | 0.083 | 18.8% | 68.8% | 0.161 |
| 3 | [.068, .101, .106, .139, .146, .302] | 0.138 | 28.1% | 81.2% | 0.255 |
| 4 | [.100, .104, .076, .091, .125, .338] | 0.165 | 10.9% | 37.5% | 0.097 |
| 5 | [.109, .143, .066, .101, .122, .287] | 0.173 | 28.1% | 56.2% | 0.213 |
| 6 | [.137, .118, .071, .100, .151, .230] | 0.193 | 17.2% | 56.2% | 0.145 |
| 7 | [.191, .090, .044, .098, .170, .201] | 0.206 | 26.6% | 75.0% | 0.213 |
| 8 | [.191, .081, .045, .096, .175, .191] | 0.220 | 21.9% | 68.8% | 0.148 |

- **Interpretation (pilot scale, one weak seed):** QUERY attention is heavily concentrated on the six table positions (~78–89% of mass), and loop hidden states carry linearly/logit-lens-decodable information about `f^t(s)` that rises from ~30% at loop 1 to ~57% at loops 7–8 (well above 16.7% chance), consistent with partially learned pointer chasing. However attention argmax aligns with the correct pointer only 11–28% of the time, and per-example trajectories show early loops often matching true `x_t` before drifting or collapsing to a fixed guess (e.g. `iid-36`: true `x_1..x_8 = [5,4,2,3,0,4,2,3]`, logit-lens top `[5,4,2,5,5,5,5,5]`; several examples collapse to a fixed value or true fixed point). Residual step norms are ~3–7 per loop, decaying then stabilizing.
- Saved per-example attention matrices: `examples.json → examples[i].loops[j].attention_query` (shape 4 heads × prompt length, rows sum to 1), plus `pca.coords` and hidden states (length 64).

---

## 6. Calibration experiments and design adjustments

Quick calibration runs (CPU, 6000 train unless noted):
- **Loop-encoding amplitude:** `looped_r2`, 40 epochs: scale 1.0 → IID t=2 52.5% raw / 41.3% adj, OOD_LONG t=16 20.5%, loss 1.00; scale 0.1 → IID t=2 57.5% / 49.3%, OOD_LONG t=16 28.2%, loss 0.76. Scale 0.1 also improved looped_r8 (60 epochs: IID t=8 53.5%, loss 0.57 vs scale 1.0 loss 0.68 at same budget). **Adopted `loop_enc_scale=0.1`** (still fixed, parameter-free sinusoids).
- **LR / batch:** lr 5e-3 at 40 epochs did not improve (IID t=2 53.0%, loss 0.97); batch 64 gave 55.2% / loss 0.80 vs 52.5% / 1.00 for batch 128 at equal epochs but ~25% slower per epoch; kept lr 2e-3, batch 128 per brief.
- **Data size:** looped_r2 with 14,000 train, 30 epochs: IID t=2 59.8% raw / 47.1% adj (vs 53.5–54.0% raw / 43–45% adj for 6000 train, 30–40 epochs); suggests more data helps direct generalization modestly.
- **Overfitting at long training:** looped_r2 scale 0.1 trained 120 epochs reached train loss 0.029 but IID t=2 stayed ~55% (55.5% raw / 42.2% adj), i.e. it fit the 6000 training prompts while held-out IID plateaued — direct models at this scale tend to memorize rather than fully learn the algorithm. This is why pilot direct results are modest and why full uses 12k data + 3 seeds.
- **CoT is much more sample-efficient:** cot_l2 reaches ~100% IID with exact traces within ~8–12 epochs (pilot 24 epochs: 98.0% IID at T=8, loss 0.066); cot_l1 needs more capacity/time and was still ~55% at 24 epochs.
- **Full config sizing (measured 1-epoch CPU times at 12,000 train):** looped_r2 1.95 s, looped_r8 2.93 s, hrt (per-row R_eff ∈ {k..12}) 3.71 s, std_c_r2 1.03 s, std_c_r8 3.31 s, std_p 0.66 s; cot_l1 1.11 s, cot_l2 1.73 s. At 40 direct epochs / 20 CoT epochs this is **600 s per seed → 30.0 min for 3 seeds**; plus evaluation (~35 s/seed ≈ 1.8 min), diagnostics (~2 s), data (~0.4 s) and summary ⇒ **~32 min total on CPU**, inside the 25–35 min target. (The 14,000-train configuration measured ~36 min training alone at 40/24 epochs, so full.json uses 12,000 train and 20 CoT epochs.)

Trade-off: 32 min buys only 40 direct epochs (12k examples, 3,760 steps/seed). Given the pilot's weak direct learning, full results may still be far from ceiling; the honest options are (a) run this ~32 min config now, or (b) request a larger budget (e.g. 60–80 direct epochs or 16k data → ~45–65 min CPU) if stronger direct solving is required. The pilot does not justify increasing lr above 2e-3.

---

## 7. Problems / risks found

1. **Direct models are weak and likely under-trained at pilot scale** (IID non-coincident 42–51%, OOD_LONG non-coincident 24–38% at headline; losses 0.76–1.07). Differences between looped and std baselines are small and single-seed. Multi-seed full run is needed; even then 40 epochs may not reach ceiling.
2. **Cycle coincidence confounds raw early-exit/OOD accuracy** (§4). Raw numbers at t<k (including std_c_r8 at t=8 on OOD_LONG ~50%) are inflated. Non-coincident metrics and per-example masks are included; downstream report/paper must use them for any extrapolation claim.
3. **CoT OOD early marker / train-inference mismatch:** cot_l2 emits `ANSWER_MARK` after ~1.2 trace tokens on OOD_LONG (instead of 15) and stops genuinely solving the chain there (trace prefix exact 32.3%, step acc 35.3%); raw final accuracy 45.8% is partly cycle coincidence. Training never exposes voluntary markers at those lengths/contexts.
4. **`std_p` is not a distinct architecture** from a 1-block standard model (both 40,000 params) because sinusoidal encodings are parameter-free. The parameter-matched baseline therefore coincides with the `std_c R1` architecture; pilot does not train `std_c_r1` separately.
5. **Shared GPU instability:** auto device had to be hardened (memory ≥8 GiB, utilization ≤10%, tiny CUDA-vs-CPU speed check); a first CUDA pilot attempt took 16.7 min under contention vs 3.8 min on CPU. CPU results are deterministic across runs for the same seed.
6. **Diagnostics attention alignment** is only modestly above chance (11–28% vs 16.7%) on 16 selected examples; any-head alignment 37–81% is higher but this is a small, weak checkpoint. Logit-lens/probe curves (~30→57%) are the clearer partial-pointer-chasing signal.
7. **Costs:** with no-KV-cache (actual), cot_l2 at T=8 costs 1.644e7 FLOPs on IID vs 9.325e6 for looped_r8 direct (1.76×) and 2.410e6 for looped_r2 (6.8×). Under the optimistic hypothetical KV cache, cot_l2 T=8 is 2.978e6 vs 9.225e6 for looped_r8 direct (0.32×) — the cost ranking reverses because the 2-layer CoT model is shallower than 8 loops. This sensitivity is analytic only (no cached runtime implemented) and must be labelled as such.

---

## 8. Recommended `full.json` (proposed, not run)

- **Seeds:** indices `[0, 1, 2]` (base seed 20261226, seed offsets per condition, stride 10007).
- **Data:** 12,000 train (k 1..8 uniform), 2,000 IID / 2,000 OOD_MID / 2,000 OOD_LONG, same deterministic split (no overlap).
- **Conditions (8 × 3 seeds = 24 runs):** `looped_r2`, `looped_r8`, `hrt` (R_train_max=12), `std_c_r2`, `std_c_r8`, `std_p`, `cot_l1`, `cot_l2`.
- **Training:** direct 40 epochs, CoT 20 epochs, batch 128, lr 2e-3, wd 0.01, warmup 5%, cosine to 5%, clip 1.0; CoT truncation 0.5, cutoffs `{0,1,2,4}` eligible; `loop_enc_scale=0.1`.
- **Evaluation:** direct loop sweep `[1,2,3,4,5,6,7,8,9,10,12,14,16]`; HRT sweep 1..16; CoT budgets `[0,1,2,4,8,12,16]`; all splits; raw + non-coincident + both cost kinds.
- **Diagnostics:** `looped_r8` seed 0, 40 selected examples, IID probes (70/30 table split), PCA/attention/logit-lens as in pilot.
- **Estimated runtime:** **~32 min on CPU** (measured component per-epoch rates at 12k: 30.0 min training + ~1.8 min eval + ~0.1 min data/diag/summary); could vary ±20% with CPU load. If auto selects CUDA (only when the shared GPU is genuinely free and faster on the warmup), timing may differ.
- **Not run yet** (per instructions; awaiting follow-up).

Pilot artifacts are complete and verified: 7 checkpoints, 7 condition JSON + 7 NPZ, data metadata with zero overlaps, 111 direct rows / 592 direct-by-k rows / 42 CoT rows / 224 CoT-by-k rows in the summary, both cost kinds on every row with no-cache ≥ cached > 0, diagnostics aggregate + examples JSON, and 38 passing tests.
