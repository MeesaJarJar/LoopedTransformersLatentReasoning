# Phase 2 Official Run Notes — Latent Pointer Chasing (3 seeds)

**Config (canonical):** `phase2/configs/official.json` — `phase2/configs/full.json` is a byte-identical alias (enforced by test). `full_proposed.json` is retained as the earlier 8-condition proposal; pilot configs/notes and `results/phase2/iteration/{pilot,pilot_retry}/` are intact.  
**Command:** `D:\python312\python.exe -m phase2.experiments.run_experiment --config phase2/configs/official.json` (run from `D:\repos\NovelAI\looped-latent-poc`)  
**Output dir:** `results/phase2/official/` (fresh; 27 runs, 5 diagnostics targets)  
**Device:** `auto` → **CPU** (`CUDA utilization 100% > threshold 10% (GPU busy); using CPU`). GPU was never used under contention.  
**Wall time:** **2501.7 s = 41.7 min** reported by the runner (external stopwatch 2506.9 s = 41.8 min): training 2354.4 s (39.2 min) + eval 136.9 s (2.3 min) + diagnostics 5.6 s + summary 0.3 s + data 0.2 s. Faster than the ~43–44 min estimate.  
**Tests:** `D:\python312\python.exe -m pytest phase2/tests -q` → **53 passed**.  
**No tuning after results:** hyperparameters, epochs, data size, seeds, and conditions were fixed in `official.json` before the run; no crash, blocker, OOM, NaN, or rerun occurred. All 27 runs completed on the first attempt (`checkpoint_loaded=False` everywhere).

---

## 1. Official configuration

- **Seeds:** indices `[0, 1, 2]`, base seed 20261226, stride 10007; data seed 20261226 (shared across all conditions/seeds). Shared seed offset 8 (run seed 20261234 at s0) for the four latent-loop variants (`looped_r8`, `looped_adaptive`, `looped_r8_aux`, `looped_adaptive_aux`) so their initial weights/batch order match; `hrt` offset 51; `std_c_r8` 18; `std_p` 31; `cot_l1` 41; `cot_l2` 42.
- **Data:** 12,000 train (k uniform 1..8), eval 2,000 each IID (k 1..8), OOD_MID (k 9..12), OOD_LONG (k 13..16); prompt-key `(table_id,start,k)`; all pairwise overlap counts = 0 (`data/split_meta.json`).
- **Training:** AdamW lr 2e-3, wd 0.01, warmup 5%, cosine to 5% of lr, grad clip 1.0, batch 128, 40 direct epochs / 20 CoT epochs, dropout 0, tie-free head, d_model 64 / 4 heads / d_ff 128, `loop_enc_scale=0.1`, fixed sinusoidal positional + loop-step encodings, `max_seq_len=48`. CoT: truncation fraction 0.5, cutoffs from `{0,1,2,4,8,12,16}` strictly below k-1 (effective {0,1,2,4} for k≤8); 12,000 examples → 17,368 CoT samples/epoch.
- **Conditions (9 × 3 seeds = 27 runs):** `looped_r8`, `looped_adaptive`, `looped_r8_aux` (λ=1.0, sweep t=1..8), `looped_adaptive_aux` (λ=1.0), `hrt` (R_train_max=12), `std_c_r8`, `std_p` (40,000-param 1-block match; identical architecture to std R1), `cot_l1`, `cot_l2`. Low-horizon `looped_r2` / `std_c_r2` remain pilot-only by design.
- **Diagnostics targets (seed 0, 40 selected examples each, IID probes, 70/30 function-table split):** `looped_r8`, `looped_adaptive`, `looped_r8_aux`, `looped_adaptive_aux`, `hrt`. `hrt` was compatible with loop extraction (`t_max=12`); for IID probes/logit lens at t=9..12 there are zero IID examples with k≥t, so those entries are recorded as `n=0`/`accuracy_t_le_k=null` and `status="skipped: too few examples with k >= t"` (no error).

---

## 2. Headline results — direct models (3-seed mean ± sample SD [min, max])

Raw accuracy = final VALUE match. Non-coincident (`non-coinc`) = restricted to examples with k ≤ t or f^t(s) ≠ f^k(s). Adaptive variants run exactly `t=k` loops per example on every split, so for them t ≥ k always and **raw = non-coincident (no cycle-coincidence inflation)**.

| Condition | t | Params | IID raw | IID non-coinc | OOD_MID raw | OOD_MID non-coinc | OOD_LONG raw | OOD_LONG non-coinc |
|---|---:|---:|---|---|---|---|---|---|
| **looped_adaptive_aux** | k | 40,000 | **69.2 ± 7.3 [61.9, 76.3]** | **69.2 ± 7.3 [61.9, 76.3]** | **63.9 ± 1.2 [62.7, 65.1]** | **63.9 ± 1.2 [62.7, 65.1]** | **61.1 ± 1.5 [59.4, 62.0]** | **61.1 ± 1.5 [59.4, 62.0]** |
| looped_adaptive | k | 40,000 | 62.5 ± 1.3 [61.2, 63.8] | 62.5 ± 1.3 [61.2, 63.8] | 62.6 ± 2.2 [60.1, 64.4] | 62.6 ± 2.2 [60.1, 64.4] | 60.9 ± 0.9 [59.9, 61.7] | 60.9 ± 0.9 [59.9, 61.7] |
| looped_r8_aux | 8 | 40,000 | 63.2 ± 5.2 [57.9, 68.2] | 63.2 ± 5.2 [57.9, 68.2] | 59.6 ± 5.5 [53.5, 64.1] | 37.8 ± 4.0 [34.0, 42.0] | 56.1 ± 9.0 [46.6, 64.5] | 33.3 ± 6.2 [26.5, 38.5] |
| looped_r8 | 8 | 40,000 | 64.5 ± 5.1 [60.2, 70.1] | 64.5 ± 5.1 [60.2, 70.1] | 60.6 ± 1.5 [59.2, 62.2] | 34.7 ± 1.9 [32.7, 36.4] | 61.0 ± 1.8 [59.6, 63.0] | 35.4 ± 2.6 [32.4, 37.1] |
| hrt | 12 | 40,000 | 59.0 ± 1.7 [57.1, 60.3] | 59.0 ± 1.7 [57.1, 60.3] | 59.6 ± 3.0 [56.5, 62.3] | 59.6 ± 3.0 [56.5, 62.3] | 61.0 ± 3.0 [57.6, 62.8] | 33.7 ± 1.6 [32.0, 35.2] |
| std_c_r8 | 8 | 274,304 | 54.8 ± 2.2 [52.8, 57.1] | 54.8 ± 2.2 [52.8, 57.1] | 52.6 ± 3.8 [48.7, 56.3] | 31.3 ± 0.9 [30.4, 32.2] | 54.5 ± 1.6 [53.0, 56.1] | 32.8 ± 3.2 [29.9, 36.3] |
| std_p | 1 | 40,000 | 55.1 ± 1.6 [54.0, 57.0] | 46.6 ± 1.8 [45.5, 48.7] | 53.3 ± 0.8 [52.5, 54.1] | 45.7 ± 2.1 [43.7, 47.9] | 48.6 ± 4.4 [43.6, 51.9] | 39.4 ± 3.6 [35.4, 42.3] |

(Chance = 16.7%. Per-seed values are in `summary.json → aggregates.direct_headline[*].accuracy_values` and `direct_metrics.csv`.)

**Main comparisons (honest reading):**
- **Adaptive horizon is the main driver.** `looped_adaptive` (no aux) reaches 62.5 / 62.6 / 60.9% at t=k, and `looped_adaptive_aux` reaches 69.2 / 63.9 / 61.1%. Auxiliary supervision adds **+6.7 pp IID** (69.2 vs 62.5), **+1.3 pp OOD_MID**, and **+0.2 pp OOD_LONG** (within OOD seed variability; the two adaptive variants are not distinguishable on OOD at n=3). The clear aux gain is IID, plus much stronger loop-1 state readability (diagnostics; partly by construction, see caveats). Note: "adaptive" here means **oracle-horizon / k-conditioned looping** (loop count = k given by the prompt at train/test), not learned halting.
- **Fixed-R models at t=8 show inflated raw OOD_LONG accuracy.** `looped_r8` and `looped_r8_aux` at t=8 have raw OOD_LONG 61.0 / 56.1% but non-coincident 35.4 ± 2.6 / 33.3 ± 6.2% (the difference is cycle coincidence; non-coincident accuracy is still above 16.7% chance, ~21–44% by k for looped_r8: k=13 39.6%, k=14 20.8%, k=15 32.9%, k=16 38.2%). `looped_adaptive_aux` at t=k reaches 61.1% genuine OOD_LONG (k=13: 61.1, k=14: 60.5, k=15: 61.1, k=16: 61.6), flat to k=16; this is the best genuine long-horizon OOD_LONG accuracy at t=k, while HRT reaches comparable OOD_LONG only at extrapolated t=16 (60.2% genuine).
- **looped_r8_aux at fixed R=8 does not improve long-horizon OOD** relative to looped_r8 (non-coinc OOD_LONG 33.3 vs 35.4; OOD_MID 37.8 vs 34.7; IID 63.2 vs 64.5 — not distinguishable at n=3). Its effect is on loop-state tracking (diagnostics), not final long-horizon accuracy. Auxiliary readouts are **training-only oracle supervision** of intermediate iterates; only the final VALUE token is emitted at inference.
- **Compute-matched / parameter-matched standard controls:** `looped_adaptive_aux` beats `std_c_r8` (274k params, same FLOPs at t=8) by +14.4 pp IID (69.2 vs 54.8) and reaches 61.1% genuine OOD_LONG vs std_c_r8's 32.8% non-coincident at t=8 (note different t: adaptive runs k loops; std_c_r8 at t=8 already has depth 8 and its raw 54.5% OOD_LONG is inflated by cycle coincidence; at t=16 adaptive/HRT variants are compared like-for-like below). `std_p` (40k, 1 block) is 46.6% non-coincident IID and 39.4% non-coincident OOD_LONG at t=1; its raw OOD_LONG accuracy is 48.6% because 53.0% of OOD_LONG examples are cycle-coincident at t=1, and those coincident examples account for 61.7–62.2% of its correct predictions (per seed 61.69% / 61.86% / 62.18% — a substantial share, though not "mostly": its non-coincident accuracy 39.4% is still well above 16.7% chance).
- **Still partial, not mastery:** best official model makes ~31% IID / ~39% OOD errors; its **total training objective** (final CE + aux CE) at the last epoch is 0.73–1.28 across seeds, while final-only CE is 0.355–0.553 (per seed s0/s1/s2: 0.4546 / 0.5533 / 0.3552; aux CE 0.4962 / 0.7220 / 0.3714); seed spread for adaptive_aux IID is large (61.9–76.3, SD 7.3) while OOD spread is tight (OOD_MID 62.7–65.1; OOD_LONG 59.4–62.0).

### HRT (exploratory horizon-randomised arm)

- Headline t=12 (`R_train_max`): IID **59.0 ± 1.7 [57.1, 60.3]**, OOD_MID **59.6 ± 3.0 [56.5, 62.3]** (t=12 ≥ k for all OOD_MID, so genuine), OOD_LONG **raw 61.0 ± 3.0 [57.6, 62.8] / non-coincident 33.7 ± 1.6 [32.0, 35.2]** (t=12 < k for OOD_LONG, so raw is inflated by cycle coincidence; by k non-coincident: 37.2 / 22.9 / 36.5 / 32.6%).
- Fixed-t sweep: at t=16 (now t ≥ k for every split) HRT reaches IID 58.3%, OOD_MID **59.3%**, OOD_LONG **60.2%** genuine. Compare like-for-like at fixed t=16: adaptive-only gets IID 58.2% (headline adaptive t=k is 62.5%), OOD_MID 62.1%, OOD_LONG 60.6%; adaptive_aux gets 61.3% / 62.3% / 60.9% (headline t=k 69.2%). So HRT learns a usable multi-horizon policy and reaches OOD_MID/OOD_LONG genuine accuracy comparable to adaptive variants at extrapolated t=16 (59.3/60.2% vs 62.1/60.6% adaptive-only and 62.3/60.9% adaptive_aux), but is below adaptive variants on IID and costs more FLOPs at headline (t=12: 1.393e7 no-cache IID, 2.317e7 OOD_LONG). At n=3 these OOD differences are descriptive, not significance claims.
- HRT diagnostics ran cleanly (t_max=12; IID probes/logit lens valid for t=1..8: logit lens 32.1→63.2%, probes 36.7→60.9%; t=9..12 have no IID examples with k≥t and are recorded as skipped/null).

### Loop / early-exit curves (3-seed mean, raw / non-coincident %)

Selected t; full tables for all conditions in `summary.md` and `direct_loop_sweep_aggregates.csv` / `summary.json → aggregates.direct_loop_sweep`.

| Condition | Split | t=1 | t=2 | t=4 | t=8 | t=12 | t=16 |
|---|---|---:|---:|---:|---:|---:|---:|
| looped_adaptive_aux | IID | 46.7/25.1 | 59.9/38.9 | 63.1/54.1 | 62.9/62.9 | 61.9/61.9 | 61.3/61.3 |
| looped_adaptive_aux | OOD_LONG | 37.4/21.4 | 54.0/29.7 | 61.8/33.7 | 62.5/34.4 | 61.6/31.9 | 60.9/60.9 |
| looped_adaptive_aux | OOD_MID | 39.1/18.4 | 55.2/29.3 | 63.0/35.0 | 63.8/37.6 | 63.4/63.4 | 62.3/62.3 |
| looped_adaptive | IID | 41.3/32.2 | 55.9/44.8 | 60.7/52.1 | 61.2/61.2 | 59.6/59.6 | 58.2/58.2 |
| looped_adaptive | OOD_LONG | 39.6/29.0 | 56.6/37.7 | 62.3/34.4 | 62.3/33.6 | 61.7/32.2 | 60.6/60.6 |
| looped_r8 | IID | 34.1/28.9 | 48.3/37.8 | 60.4/53.8 | 64.5/64.5 | 64.0/64.0 | 61.8/61.8 |
| looped_r8 | OOD_LONG | 30.0/25.8 | 46.2/30.8 | 57.8/32.7 | 61.0/35.4 | 59.9/35.2 | 58.7/58.7 |
| looped_r8_aux | IID | 44.0/34.2 | 58.6/49.1 | 63.5/56.7 | 63.2/63.2 | — | — |
| looped_r8_aux | OOD_LONG | 36.7/29.8 | 51.7/36.2 | 56.0/33.5 | 56.1/33.3 | — | — |
| hrt | IID | 36.8/30.6 | 54.5/43.3 | 59.4/50.6 | 59.1/59.1 | 59.0/59.0 | 58.3/58.3 |
| hrt | OOD_LONG | 37.9/31.6 | 54.8/37.4 | 61.2/34.6 | 62.0/36.6 | 61.0/33.7 | 60.2/60.2 |
| std_c_r8 | IID | 29.0/25.0 | 35.0/28.7 | 42.2/36.3 | 54.8/54.8 | — (t≤8) | — |
| std_c_r8 | OOD_LONG | 28.8/23.5 | 34.8/24.0 | 41.9/23.2 | 54.5/32.8 | — | — |
| std_p | IID | 55.1/46.6 | — | — | — | — | — |
| std_p | OOD_LONG | 48.6/39.4 | — | — | — | — | — |

Fixed-t 16 costs (no-cache / KV-hyp): IID 1.854e7 / 1.844e7, OOD_LONG 3.084e7 / 3.068e7 for all looped/HRT variants; adaptive_aux at t=k costs less on IID (5.680e6 / 5.581e6, mean k=4.5) and slightly less on OOD_LONG (2.806e7 / 2.790e7, mean k=14.5). At fixed t=k-adaptive, adaptive_aux clearly dominates fixed-t16 in accuracy/cost on IID and matches on OOD_LONG.

### Per-k headline accuracy (3-seed mean raw; non-coincident in parentheses only where it differs)

IID (k=1..8):

| Condition | k=1 | k=2 | k=3 | k=4 | k=5 | k=6 | k=7 | k=8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| looped_adaptive_aux (t=k) | 72.3 | 75.3 | 69.1 | 71.1 | 66.5 | 66.1 | 65.9 | 67.5 |
| looped_adaptive (t=k) | 51.5 | 56.9 | 62.4 | 65.2 | 65.9 | 65.2 | 66.5 | 66.4 |
| looped_r8 (t=8) | 67.7 | 58.3 | 62.9 | 65.5 | 65.3 | 65.6 | 65.6 | 65.1 |
| looped_r8_aux (t=8) | 67.3 | 56.1 | 60.0 | 65.5 | 62.7 | 63.2 | 66.0 | 65.1 |
| hrt (t=12) | 44.7 | 53.2 | 59.5 | 63.1 | 61.2 | 62.3 | 64.8 | 63.5 |
| std_c_r8 (t=8) | 48.1 | 49.6 | 55.3 | 55.5 | 56.8 | 56.1 | 58.4 | 58.1 |
| std_p (t=1) | 48.3 | 48.4 (33.5) | 53.3 (42.9) | 60.7 (55.9) | 54.7 (49.6) | 57.2 (44.4) | 58.8 (59.4) | 59.9 (46.8) |

OOD_MID (k=9..12, raw; non-coincident in parentheses when different):

| Condition | k=9 | k=10 | k=11 | k=12 |
|---|---:|---:|---:|---:|
| looped_adaptive_aux | 65.9 | 64.8 | 62.7 | 62.1 |
| looped_adaptive | 63.2 | 63.9 | 60.9 | 62.3 |
| looped_r8 | 62.7 (35.5) | 62.3 (31.9) | 58.5 (39.3) | 59.0 (26.0) |
| looped_r8_aux | 65.0 (40.8) | 62.2 (28.7) | 59.1 (44.1) | 52.0 (26.7) |
| hrt (t=12, all genuine) | 61.6 | 60.3 | 58.7 | 57.9 |
| std_c_r8 | 55.7 (33.7) | 54.7 (29.0) | 50.8 (31.5) | 49.4 (26.7) |
| std_p | 53.7 (51.8) | 56.3 (49.0) | 47.2 (39.1) | 56.1 (44.1) |

OOD_LONG (k=13..16, raw; non-coincident in parentheses when different):

| Condition | k=13 | k=14 | k=15 | k=16 |
|---|---:|---:|---:|---:|
| looped_adaptive_aux | 61.1 | 60.5 | 61.1 | 61.6 |
| looped_adaptive | 63.0 | 60.4 | 59.1 | 61.1 |
| looped_r8 | 62.3 (39.6) | 61.0 (20.8) | 59.1 (32.9) | 61.6 (38.2) |
| looped_r8_aux | 55.1 (35.4) | 54.7 (34.0) | 56.5 (33.1) | 58.1 (28.1) |
| hrt (t=12) | 61.1 (37.2) | 58.9 (22.9) | 62.3 (36.5) | 62.0 (32.6) |
| std_c_r8 | 57.5 (36.0) | 51.6 (21.5) | 55.0 (32.5) | 54.1 (30.9) |
| std_p | 50.2 (52.4) | 45.1 (31.3) | 47.9 (40.3) | 51.1 (42.8) |

All per-k mean/SD/min/max across seeds (including full sweep t) are in `summary.json → aggregates.direct_by_k` and `direct_by_k_aggregates.csv`; per-seed raw values in `direct_by_k.csv`.

---

## 3. CoT baselines (3-seed, greedy, budget T)

Final-answer accuracy is raw final VALUE accuracy; trace metrics are defined in README (prefix exact counts empty emitted trace as exact).

| Condition | T | IID final | OOD_MID final | OOD_LONG final | IID trace len | IID prefix / full exact | IID step acc | IID FLOPs no-cache / KV* | OOD_LONG trace len / prefix / step |
|---|---:|---|---|---|---:|---|---|---:|---|
| cot_l1 | 0 | 49.3 [46.0,52.6] | 44.9 [43.5,46.8] | 41.7 [39.6,42.9] | 0.00 | 100 / 12.5 | — | 1.339e6 / 1.229e6 | 0.00 / 100 / — |
| cot_l1 | 1 | 48.8 [46.2,51.8] | 44.3 [42.5,46.0] | 40.3 [36.6,42.5] | 0.88 | 48.5 / 17.8 | 41.1 | 2.668e6 / 1.297e6 | 1.00 / 33.6 / 33.6 |
| cot_l1 | 2 | 49.6 [46.4,52.8] | 44.8 [43.1,47.5] | 40.1 [36.8,42.5] | 1.62 | 48.5 / 22.9 | 45.7 | 3.936e6 / 1.355e6 | 1.29 / 33.6 / 36.1 |
| cot_l1 | 4 | 50.9 [47.2,54.9] | 46.5 [44.1,51.2] | 40.2 [36.8,42.7] | 2.75 | 48.5 / 33.2 | 50.8 | 6.170e6 / 1.445e6 | 1.43 / 33.6 / 37.1 |
| cot_l1 | 8 | 51.5 [47.4,56.2] | 46.7 [44.1,51.7] | 40.1 [36.8,42.4] | 3.50 | 48.5 / 48.5 | 52.6 | 8.577e6 / 1.507e6 | 1.54 / 33.3 / 37.5 |
| cot_l1 | 12/16 | 51.5 [47.4,56.2] | 46.7 / 46.6 | 40.1 / 40.1 | 3.50 | 48.5 / 48.5 | 52.6 | 8.577e6 / 1.507e6 | 1.57 / 32.7 / 37.3 |
| cot_l2 | 0 | 64.3 [63.5,65.2] | 52.4 [48.6,55.0] | 45.3 [43.5,47.6] | 0.00 | 100 / 12.5 | — | 2.565e6 / 2.451e6 | 0.00 / 100 / — |
| cot_l2 | 1 | 73.8 [72.5,75.2] | 53.3 [46.6,57.8] | 53.4 [46.4,57.2] | 0.88 | 100 / 25.0 | 100.0 | 5.112e6 / 2.581e6 | 0.95 / 62.4 / 61.1 |
| cot_l2 | 2 | 81.5 [78.6,84.3] | 57.9 [48.7,65.6] | 54.9 [47.4,59.2] | 1.62 | 100 / 37.5 | 100.0 | 7.543e6 / 2.693e6 | 1.36 / 62.3 / 61.9 |
| cot_l2 | 4 | 91.8 [88.7,94.0] | 63.0 [51.1,74.0] | 55.0 [47.8,59.2] | 2.75 | 100 / 62.5 | 100.0 | 1.183e7 / 2.862e6 | 1.58 / 62.2 / 63.6 |
| cot_l2 | 8 | **99.4 [98.7,100.0]** | 62.4 [51.9,76.7] | 54.4 [47.6,59.2] | 3.50 | 100 / 100.0 | 100.0 | 1.644e7 / 2.978e6 | 1.84 / 62.0 / 65.7 |
| cot_l2 | 12 | 99.4 [98.7,100.0] | 62.6 [52.8,76.7] | 54.7 [47.6,59.2] | 3.50 | 100 / 100.0 | 100.0 | 1.644e7 / 2.978e6 | 2.06 / 61.9 / 66.9 |
| cot_l2 | 16 | 99.4 [98.7,100.0] | 62.4 [52.0,76.7] | 53.7 [47.8,59.2] | 3.50 | 100 / 100.0 | 100.0 | 1.644e7 / 2.978e6 | 2.27 / 58.6 / 64.3 |

- **IID:** `cot_l2` reaches 99.4 ± 0.7% [98.7, 100.0] at T=8 with 100% trace prefix/full-exact and 100% step accuracy; trace len 3.50 (exact k-1). `cot_l1` only reaches 51.5 ± 4.2% [47.4, 56.2] at T=8 (prefix 48.5%, step 52.6%).
- **OOD:** `cot_l2` T=8 raw final OOD_MID 62.4 ± 12.8% [51.9, 76.7], OOD_LONG 54.4 ± 6.0% [47.6, 59.2]. On OOD_LONG it emits ANSWER_MARK early (mean emitted trace len 1.84; per-example needed traces are 12–15, mean 13.5; marker emitted 94.6%, forced 5.4%), yet emitted tokens are often right (prefix exact 62.0%, step acc 65.7%); full chain exact 0.0%. OOD_MID at T=8: mean emitted trace len 5.32; per-example needed traces are 8–11 (mean 9.5); marker 88.8%, prefix 69.1%, full 0.9%, step 78.1%. Raw OOD final accuracy at short trace lengths is subject to cycle coincidence; trace prefix/step metrics show partial genuine chain solving. **Huge seed variance on OOD_MID** (range 24.8 pp, SD 12.8) — report ranges, not just means.
- **cot_l2 vs adaptive_aux:** CoT has the higher IID ceiling (99.4% vs 69.2%, at 1.644e7 vs 5.680e6 no-cache IID FLOPs) and comparable OOD_MID final (62.4 vs 63.9 raw, but CoT trace exactness is partial and seed-variable); on OOD_LONG adaptive_aux has higher final accuracy (61.1 genuine vs 54.4 raw with early marker; trace prefix 62%). Under the hypothetical KV cache, cot_l2 T=8 IID costs 2.978e6 vs adaptive_aux 5.581e6. Cost/accuracy comparisons must state both cache assumptions and trace-faithfulness caveats.

### Cost table (analytic FLOPs; no-cache actual / KV-cache optimistic hypothetical)

| Condition | Headline | Split | No-cache FLOPs | KV-cache FLOPs* |
|---|---|---|---:|---:|
| looped_adaptive_aux / looped_adaptive | t=k | IID (mean k=4.5) | 5.680e6 | 5.581e6 |
| looped_adaptive_aux / looped_adaptive | t=k | OOD_MID (mean k=10.5) | 1.709e7 | 1.695e7 |
| looped_adaptive_aux / looped_adaptive | t=k | OOD_LONG (mean k=14.5) | 2.806e7 | 2.790e7 |
| looped_r8 / looped_r8_aux | t=8 | IID | 9.325e6 | 9.225e6 |
| looped_r8 / looped_r8_aux | t=8 | OOD_MID | 1.298e7 | 1.284e7 |
| looped_r8 / looped_r8_aux | t=8 | OOD_LONG | 1.550e7 | 1.534e7 |
| hrt | t=12 | IID | 1.393e7 | 1.384e7 |
| hrt | t=12 | OOD_MID | 1.940e7 | 1.926e7 |
| hrt | t=12 | OOD_LONG | 2.317e7 | 2.301e7 |
| std_c_r8 | t=8 | IID | 9.325e6 | 9.225e6 |
| std_p | t=1 | IID | 1.258e6 | 1.159e6 |
| cot_l2 | T=8 | IID | 1.644e7 | 2.978e6 |
| cot_l2 | T=8 | OOD_MID | 2.780e7 | 4.168e6 |
| cot_l2 | T=8 | OOD_LONG | 1.620e7 | 4.272e6 |

\* KV-cache numbers are optimistic analytic hypotheticals, not implemented runtime. All per-row cost values (per run, split, t/budget) are in `direct_metrics.csv`, `cot_metrics.csv` and `summary.json`; no-cache ≥ KV > 0 holds for every row and every NPZ per-example array (verified).

---

## 4. Diagnostics summary (5 targets, seed 0, 40 selected examples each)

Files: `results/phase2/official/diagnostics/<condition>/{aggregate,examples}.json`; summary of each target also embedded in `summary.json → diagnostics.targets`. Selection per target: 40 examples = 38 IID (k=1..8; 7/5/2/2/5/7/4/6) + 1 ood_mid k=12 + 1 ood_long k=16.

| Target | t_max | PCA EVR (2 comps) | Logit-lens IID t=1/2/4/8 (%) | Probe test t=1/2/4/8 (%) | Attention alignment t=1..8 range (mean head) | Any-head alignment at t=2 |
|---|---:|---|---|---|---|---:|
| looped_r8 | 8 | 0.250, 0.162 | 26.6 / 43.6 / 59.1 / 63.2 | 32.2 / 45.6 / 58.2 / 63.8 | 13.1–26.3% | 65.0% |
| looped_adaptive | 8 | 0.312, 0.171 | 47.1 / 53.6 / 64.6 / 65.2 | 53.9 / 53.4 / 66.6 / 59.4 | 13.8–31.2% | 77.5% |
| looped_r8_aux | 8 | 0.220, 0.191 | 38.2 / 51.0 / 62.9 / 60.0 | 39.9 / 51.1 / 63.9 / 68.1 | 13.1–25.0% | 70.0% |
| looped_adaptive_aux | 8 | 0.256, 0.199 | **80.3 / 77.6 / 65.7 / 66.8** | **78.6 / 78.5 / 67.7 / 66.7** | 16.3–37.5% | **92.5%** |
| hrt | 12 | 0.313, 0.198 | 32.1 / 52.1 / 62.9 / 63.2 (t=9..12 n=0) | 36.7 / 50.5 / 63.9 / 60.9 (t=9..12 skipped) | 17.5–29.4% (t=1..12) | 70.0% |

- **Aux supervision makes loop-1 states track x_1 strongly:** `looped_adaptive_aux` logit-lens t=1 80.3% and probe 78.6% (vs adaptive-only 47.1/53.9, looped_r8_aux 38.2/39.9, looped_r8 26.6/32.2). By t=2 adaptive_aux is 77.6% logit-lens / 78.5% probe; from t≥4 all variants plateau ~60–68% (final-answer accuracy ~61–69%). This directly supports the intended mechanism: auxiliary readouts teach each loop's QUERY state to carry the intermediate iterate.
- **Attention lookup:** mean-head alignment with `f^{t-1}(s)` is highest for adaptive_aux at t=2–3 (36.9%, 37.5%; any-head 92.5%, 87.5%) and still modest overall (11–38% vs 16.7% chance); at t=1 total table-position attention mass is 0.44 (adaptive_aux) vs 0.52–0.79 (others) and declines by t=8 to 0.52–0.69 across all targets including HRT (0.52–0.67 across the four t_max=8 targets). Distributed across heads/loops rather than a clean single-head lookup.
- **PCA:** two components explain 41–51% of loop-trajectory variance across targets (`hrt` 0.313/0.198 = 0.511; adaptive 0.483; adaptive_aux 0.455; r8_aux 0.411; looped_r8 0.412).
- **HRT diagnostics caveat:** `hrt` t_max=12; loops t=9..12 are on-protocol loop horizons for HRT (trained with R_eff ≤ 12). What is off-protocol for selected examples with k<12 is interpreting their t>k states/logit-lens as iterates of the k-step prompt (iterate targets `f^t(s)` are only defined as such for t≤k); those selected-example entries are exploratory. On IID probes/logit lens, rows t=9..12 have no IID examples with k≥t (max IID k=8) and are recorded as skipped/null (the same caveat applies to adaptive variants at t>k).

---

## 5. Official vs pilot_retry (same seed 0, 6,000 → 12,000 train)

| Condition | Split | pilot_retry s0 raw / non-coinc | official s0 raw / non-coinc | official 3-seed mean |
|---|---|---:|---:|---:|
| looped_adaptive | IID | 51.0 / 51.0 | 63.8 / 63.8 | 62.5 |
| looped_adaptive | OOD_MID | 51.1 / 51.1 | 64.4 / 64.4 | 62.6 |
| looped_adaptive | OOD_LONG | 45.1 / 45.1 | 61.7 / 61.7 | 60.9 |
| looped_r8_aux | IID | 55.2 / 55.2 | 57.9 / 57.9 | 63.2 |
| looped_r8_aux | OOD_MID | 49.7 / 32.1 | 53.5 / 37.2 | 59.6 / 37.8 |
| looped_r8_aux | OOD_LONG | 42.6 / 24.8 | 46.6 / 26.5 | 56.1 / 33.3 |
| looped_adaptive_aux | IID | 55.5 / 55.5 | 69.5 / 69.5 | 69.2 |
| looped_adaptive_aux | OOD_MID | 56.7 / 56.7 | 63.7 / 63.7 | 63.9 |
| looped_adaptive_aux | OOD_LONG | 56.0 / 56.0 | 61.9 / 61.9 | 61.1 |

Doubling training data (6k→12k) raised adaptive/adaptive_aux accuracy by +5–17 pp in seed 0; the pilot_retry qualitative ordering (adaptive_aux best, adaptive second on OOD_LONG, fixed-R aux without long-horizon gain) is preserved and sharpened in the 3-seed official results. Official 3-seed `looped_adaptive_aux` (69.2 / 63.9 / 61.1) is above the pilot_retry single-seed numbers (55.5 / 56.7 / 56.0) on every split, so pilot_retry was conservative.

---

## 6. Anomalies, caveats, deviations

1. **No blockers/crashes/anomalies in execution:** 27/27 runs on CPU, 0 checkpoint loads, no OOM, all losses finite, no NaN/Inf; all 27 checkpoints/conditions/NPZ present; data overlaps zero; all per-row and aggregate no-cache ≥ KV > 0; all by-k n sums equal 2,000 per split and weighted by-k accuracy equals overall (verified script).
2. **Device:** auto selected CPU due to 100% GPU utilization at start; runtime 41.7 min (slightly under estimate). No GPU under contention.
3. **`full.json` is now identical to `official.json`** (single source of truth; test enforces equality). `full_proposed.json` kept as prior proposal; pilot configs/notes/artifacts (`results/phase2/iteration/pilot`, `pilot_retry`) untouched.
4. **Summary schema upgraded to `phase2-summary-v2`** before the run: multi-seed aggregates now include mean, sample SD (ddof=1), min, max, n_seeds, per-seed values (headline/sweep), plus new aggregate CSVs; existing per-run rows/CSVs retained.
5. **Seed variance:** adaptive_aux IID range 61.9–76.3 (SD 7.3; driven by s1=61.9 vs s2=76.3) while its OOD ranges are tight (62.7–65.1, 59.4–62.0). `cot_l2` OOD_MID final at T=8 spans 51.9–76.7 (SD 12.8). `looped_r8_aux` OOD_LONG raw spans 46.6–64.5 (SD 9.0). Single-seed pilot values should not be over-interpreted; official 3-seed means/ranges are authoritative.
6. **Cycle coincidence remains essential for interpreting raw t<k numbers:** e.g. `looped_r8` headline OOD_LONG raw 61.0% vs non-coincident 35.4%; `looped_r8_aux` 56.1% vs 33.3%; `hrt` t=12 OOD_LONG 61.0% vs non-coincident 33.7%; `std_p` OOD_LONG 48.6% vs 39.4%. Adaptive headlines are immune (t=k). Report non-coincident accuracy for any fixed-t early-exit/OOD claim.
7. **Aux gain is mainly IID + loop-state readability**, not OOD_LONG final accuracy (61.1 vs 60.9 adaptive-only; not distinguishable at n=3). Fixed-R aux (`looped_r8_aux`) does not improve long-horizon OOD at t=8 (non-coincident 33.3% vs 35.4% for looped_r8). Adaptive variants have the best genuine long-horizon OOD_LONG accuracy at t=k (`looped_adaptive_aux` 61.1%); HRT reaches comparable OOD_LONG genuine accuracy only at extrapolated t=16 (60.2%; OOD_MID 59.3%), and fixed-t non-coincident baselines (~31–39% by condition/k) are also above 16.7% chance.
8. **CoT train/inference mismatch and OOD early marker:** `cot_l2` at T=8 emits marker after ~5.3 tokens on OOD_MID and ~1.8 on OOD_LONG (per-example needed traces: 8–11, mean 9.5 for OOD_MID; 12–15, mean 13.5 for OOD_LONG), with partial trace correctness (prefix exact 69.1%/62.0%, step accuracy 78.1%/65.7%); OOD_LONG raw final 54.4% is partly cycle coincidence. `cot_l2` IID is exact 99.4% with full trace exact 100%.
9. **HRT diagnostics t=9..12 on IID:** loops t=9..12 are valid HRT horizons, but there are n=0 IID examples with k≥t, so logit-lens accuracy is null and probes are skipped (recorded honestly, not errors). HRT is informative and reaches comparable OOD_LONG at t=16, but is below adaptive_aux at t=k.
10. **Low-horizon `looped_r2` / `std_c_r2`** are pilot-only, not in official.json; pilot single-seed results remain in `PILOT_NOTES.md`.
11. **Design/interpretation caveats (audit):**
    - "Adaptive" = **oracle-horizon / k-conditioned looping** (loop count equals the prompt's k; no learned halting/early-exit policy is trained).
    - Aux losses are **training-only oracle supervision** of intermediate iterates (`x_{min(t,k)}` for fixed R=8, `x_t` for adaptive); no auxiliary readout is used at inference.
    - **One shared dataset across seeds** (and across all conditions): the 3 seeds vary training seed/init/batch order only, not the data split.
    - **Disjointness is prompt-key level** `(table_id, start, k)`, not table-level: table IDs seen in training account for 22.3% / 22.2% / 22.9% of IID / OOD_MID / OOD_LONG eval examples; only 4.3% / 4.4% / 4.3% share a `(table, start)` pair with a different-k training example; same-k prompt-key overlap is 0.
    - **Pairing:** the four latent-loop variants share seed offset 8 (paired init); the other conditions (HRT, std_c_r8, std_p, cot_l1, cot_l2) use different seed offsets (unpaired controls).
    - **Diagnostics are seed-0 only** (not averaged over seeds), and the aux logit-lens/probe advantage is partly by construction: the aux readout is trained to predict `x_t` from the loop-t QUERY state using the same `ln_f + head`, so logit-lens at loop t is effectively the aux training objective and probes are fitted on states shaped by it.
    - **n=3 is descriptive:** use ranges/SDs and "not distinguishable at n=3", not "statistically tied"/significance claims.
    - Adaptive-k rows' `oracle_shortcut_accuracy` field is a structural placeholder (set to 1.0 because t=k by construction) and should not be interpreted as a measurement; use `accuracy`/`noncoincident_accuracy` for adaptive rows.

---

## 7. Output files, exact paths, and summary schema

Everything is under `results/phase2/official/`:

- **Summaries:** `summary.json` (5.3 MB, schema `meta.summary_schema = "phase2-summary-v2"`), `summary.md` (human-readable tables + schema notes), `run_meta.json` (config, device policy info, timings, diagnostics targets, versions, split metadata), `run_timings.json`, `run.log` (419 lines, no errors).
- **Per-run raw CSVs:** `training_runs.csv` (27 rows), `direct_metrics.csv` (720 rows = 27 direct runs × splits × t/adaptive headline), `direct_by_k.csv` (3,840 rows), `cot_metrics.csv` (126 rows = 6 CoT runs × 3 splits × 7 budgets), `cot_by_k.csv` (672 rows).
- **Multi-seed aggregate CSVs (new, mean/SD/min/max across seeds):** `direct_headline_aggregates.csv` (21 rows = 7 direct conditions × 3 splits), `direct_loop_sweep_aggregates.csv` (234 rows), `direct_by_k_aggregates.csv` (1,280 rows), `cot_aggregates.csv` (42 rows), `cot_by_k_aggregates.csv` (224 rows).
- **Per-run artifacts:** `conditions/<condition>__s<seed_index>.json` (27; full evaluation tables, training history, sample stats, cond/model spec) and `.npz` (27; per-example predictions, correctness, non-coincidence masks, trace stats for CoT, both per-example cost arrays); `checkpoints/<condition>__s<seed_index>.pt` (27; state dict + model_spec + cond/train metadata).
- **Data:** `data/split_meta.json` (sizes 12,000/2,000/2,000/2,000; k/cycle histograms; key SHA-256; all zero overlaps) and `data/{train,iid,ood_mid,ood_long}.npz`.
- **Diagnostics:** `diagnostics/<condition>/{aggregate.json,examples.json}` for `looped_r8`, `looped_adaptive`, `looped_r8_aux`, `looped_adaptive_aux`, `hrt` (each aggregate has protocol, variant_info, selection, PCA EVR + 2D coords, selected logit lens, loop-wise IID logit lens, table-split linear probes, attention lookup by loop/per head/mean head, saved-evaluation reference; examples has 40 selected trajectories with hidden states and attention matrices).

**`summary.json` top-level schema (v2):**
- `meta`: `summary_schema`, `name` ("official"), `config_path` (`phase2/configs/official.json`), `output_dir`, `generated_at`, `seeds` `[0,1,2]`, `base_seed` 20261226, `device_requested`/`device_selected` ("cpu"), `total_seconds`, `conditions` (9 expanded condition metadata incl. `params`, `eval_mode`, `headline_t`, `aux`, `hrt`, `param_match`), `data` (split metadata), `cost_conventions`, `config` (full public config).
- `runs`: 27 entries with run_id, condition_id, seed_index, seed, arch, target, params, dims, epochs, n_samples, batch_size, lr, final_loss, train/eval/total seconds, device, checkpoint_loaded.
- `direct_rows` (per-run per-split per-t raw rows: accuracy, noncoincident_accuracy, coincidence_rate_overall, n_noncoincident, oracle_shortcut_accuracy [structural placeholder for adaptive rows, not a measurement], both mean FLOPs, eval_mode/headline_mode, is_headline), `direct_by_k_rows`, `cot_rows`, `cot_by_k_rows`.
- `aggregates`:
  - `direct_headline`: per (condition_id, split): `t`, `eval_mode`, `headline_mode`, `params`, `n_seeds`, `seed_indices`, `accuracy_{mean,std,min,max}`, `accuracy_values`, `noncoincident_accuracy_{mean,std,min,max}`, `noncoincident_accuracy_values`, `noncoincident_n`, `no_cache_flops_{mean,std,min,max}`, `kv_cache_flops_{mean,std,min,max}` (+ values arrays).
  - `direct_loop_sweep`: per (condition_id, split, t): same accuracy/noncoincident/coincidence/cost stats (fixed-t sweep only; adaptive headline rows with t="k" excluded).
  - `direct_by_k`: per (condition_id, split, t, k) including headline and sweep rows (`t` int or `"k"`): `is_headline`, `eval_mode`, `n`, `n_seeds`, accuracy/noncoincident mean/std/min/max, `cycle_coincidence_rate_mean/std`.
  - `cot`: per (condition_id, budget, split): mean/std/min/max for final_accuracy, mean_trace_len, marker_emitted_rate, forced_marker_rate, trace_prefix_exact_rate, trace_prefix_exact_nonempty_rate, trace_full_exact_rate, trace_step_accuracy_micro, trace_step_fraction_mean_nonempty, mean_no_cache_flops, mean_kv_cache_flops, plus `final_accuracy_values`.
  - `cot_by_k`: per (condition_id, budget, split, k): mean/std/min/max for final_accuracy, trace length, marker/forced rates, trace prefix/full exact, step accuracy.
- `aggregates_schema`: inline description of the above.
- `diagnostics`: `targets` list (5 entries: condition, seed_index, variant_info, t_max, n_selected_examples, selection, pca_explained_variance_ratio, selected_logit_lens, loopwise_logit_lens_iid, linear_probe_accuracy_by_loop, probe_split, attention_lookup_mean_head, alignment_rate_by_loop_mean_head, protocol, saved_evaluation_reference, runtime_seconds, files) — plus legacy first-target fields at top level.

**Tests:** `phase2/tests` now has 53 tests (new checks: multiseed mean/SD/range aggregate consistency and CSV schema, official/full alias equality, 27-run expansion, 9-condition official layout, diagnostics targets incl. hrt). All pass; all earlier pilot tests continue to pass.

---

## 8. Audit

An independent audit of the official output found **no blocking or numeric errors**:
- **0 mismatches** across **720 direct rows**, **3,840 direct-by-k rows**, **126 CoT rows**, and **672 CoT-by-k rows** (per-run condition JSONs/NPZ, aggregates, CSVs, cost identities, and by-k/overall reconciliation all agree).
- **Diagnostics recomputed** independently for all 5 targets and agree with the saved aggregate/example JSONs.
- **66 combined tests pass** (Phase 2 suite plus the replication/other suites in the audit environment; `phase2/tests` alone: 53 passed).
- Audit caveats and wording corrections have been incorporated above: aux last-epoch numbers are the **total training objective** (final CE + aux CE), with final-only CE listed separately; std_p's OOD_LONG raw lift is only partly cycle coincidence (53.0% coincident examples contributing 61.7–62.2% of correct predictions, per seed 61.69/61.86/62.18; non-coincident 39.4% still above chance); attention-mass ranges include HRT (0.52–0.69 at t=8); HRT t=9..12 are valid loop horizons (only treating f^t(s) as an iterate when t>k is off-protocol); HRT is compared like-for-like at fixed t=16; non-adaptive/fixed-t and HRT baselines above chance are acknowledged; CoT early-exit needs are stated as per-example needed traces (OOD_LONG 12–15, mean 13.5; OOD_MID 8–11, mean 9.5) against emitted means 1.84 / 5.32; and the design/interpretation caveats (oracle k-conditioned adaptive loops, training-only aux oracle supervision, shared dataset across seeds, prompt-key-level disjointness with training table IDs appearing in 22.3%/22.2%/22.9% of IID/OOD_MID/OOD_LONG eval examples and same-`(table,start)` different-k reuse of 4.3%/4.4%/4.3%, paired looped inits vs unpaired controls, seed-0-only diagnostics with aux advantage partly by construction, descriptive n=3, placeholder `oracle_shortcut_accuracy` for adaptive rows) are documented in §6 item 11.
- **Coloring replication erratum wording (cross-reference, outside this run):** under T=64 the seed-20261227 example emits voluntarily at 36 tokens, so T=64 is still non-binding; what is exceptional is that T=32 forced it.
