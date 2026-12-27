# Phase 3 Official Run Notes — Clean Table-Disjoint Benchmark & Explicit-k Learned Halting

**Config (canonical):** `phase3/configs/official.json` — 7 conditions × 3 seeds = **21 runs** (approved pre-official hygiene: `halt_ponder_b0` removed; exactly `looped_adaptive_aux`, `looped_adaptive`, `looped_r8`, `std_c_r8`, `cot_l2`, `halt_ponder_aux_b0`, `halt_bce_lh2`).  
**Command:** `D:\python312\python.exe -m phase3.experiments.run_experiment --config phase3/configs/official.json --output-dir results/phase3/official` (run from `D:\repos\NovelAI\looped-latent-poc`)  
**Output dir:** fresh `results/phase3/official/` (21 runs; no diagnostics; no `--only`; no stale artifacts)  
**Device:** `auto` → **CPU** (`NVIDIA GeForce RTX 4070` visible, CUDA available; free memory 7.624 GiB < 8.00 GiB threshold and utilization 45% > 10%; policy selected CPU). No GPU under contention.  
**Wall time:** runner-reported **3428.0 s = 57.13 min** (started `2026-12-27T03:24:41Z`, finished `2026-12-27T04:21:49Z`); external stopwatch **3431.8 s = 57.20 min**. Training 3330.4 s (55.51 min) + evaluation 93.4 s (1.56 min) + data/summary/overhead 4.2 s. This is inside/slightly below the ~58–62 min audit estimate.  
**Tests:** `D:\python312\python.exe -m pytest phase3/tests -q -p no:cacheprovider` → **19 passed**; `phase2/tests -q -p no:cacheprovider` → **53 passed** (Phase 2 untouched).  
**Audit:** independent recomputation from condition JSON/NPZ/checkpoint/CSV artifacts found **0 issues** (details in §7).  
**No tuning after results:** config was fixed before launch; no hyperparameters, epochs, data, seeds, or conditions changed after seeing results. No crash, OOM, NaN/Inf, fallback, or rerun; all 21 runs completed on the first attempt (`checkpoint_loaded=False` everywhere).  
**Summary schema:** `phase3-summary-v1`; **dataset schema:** `phase3-clean-table-disjoint-v1` (consistent across this official run; pilot-only schema drift is noted in §8).

---

## 1. Official configuration and clean table-disjoint data

- **Seeds:** indices `[0, 1, 2]`, base seed `20261226`, stride `10007`; shared data seed `20261226`. Run seeds at s0/s1/s2: `20261234` (offset 8: `looped_adaptive_aux`, `looped_adaptive`, `looped_r8`, `halt_ponder_aux_b0`, `halt_bce_lh2`; paired initialization/batch order), `20261244` (offset 18: `std_c_r8`; unpaired), `20261268` (offset 42: `cot_l2`; unpaired).
- **Data:** 12,000 train (k uniform 1..8, train-pool tables only), 2,000 each eval split (IID k=1..8; OOD_MID k=9..12; OOD_LONG k=13..16; eval-pool tables only). Same clean dataset across all seeds and conditions.
- **Model/optimization:** d_model=64, 4 heads, d_ff=128, dropout 0, tie-free LM head, fixed sinusoidal positional + loop-step encodings, `loop_enc_scale=0.1`, `max_seq_len=48`; AdamW lr 2e-3, wd 0.01, warmup 5%, cosine to 5% of lr, grad clip 1.0, batch 128; 40 direct epochs / 20 CoT epochs. CoT: 12,000 train examples → 17,295 CoT samples/epoch; truncation fraction 0.5; configured cutoffs `{0,1,2,4,8,12,16}`, but the **effective training cutoffs are `{0,1,2,4}` for k≤8** (larger configured budgets are ineligible; truncation cutoffs are selected strictly below k−1).
- **Conditions:** 5 clean baselines (`looped_adaptive_aux`, `looped_adaptive`, `looped_r8`, `std_c_r8`, `cot_l2`) + 2 halting arms (`halt_ponder_aux_b0`, `halt_bce_lh2`). HRT, std_p, cot_l1, looped_r8_aux, looped_r2, std_c_r2 and the pilot-only `halt_ponder_b0` are excluded from official. All baselines were retrained on the clean split.
- **Exact halting protocols (summary; full specification in `phase3/README.md`):**
  - **`halt_ponder_aux_b0`** — Ponder-style mixture loss **without prior/halt supervision** (`scheme=ponder`, β=0.0, `aux_lambda=1.0`; no KL/geometric prior, no reconstruction term, no halt labels). For loops t=1..16: λ_t=sigmoid(a_t) for t<16, λ_16=1; p_t=λ_t∏_{s<t}(1−λ_s); training loss = CE(mixture Σ_t p_t softmax(z_t), x_k) + 1.0·mean_{t,b} CE(z_t, x_{min(t,k)}), where loop answer logits z_t are restricted to the 6 VALUE classes. Inference: t* = first t with cumulative Σ_{s≤t} p_s ≥ 0.5 (fallback 16); hard answer = argmax z_{t*}; the mixture prediction argmax Σ_t p_t softmax(z_t) is reported separately and integrates all 16 loops (uncharged to hard-halt costs).
  - **`halt_bce_lh2`** — specific independent-BCE hazard parameterization + loop-wise hold-target CE: mean_{t=1..16,b} CE(z_t, x_{min(t,k)}) + 2.0·mean_{t,b} BCEWithLogits(a_t, 1[t=k]), with `final_ce_weight=0.0`, target 1 only at t=k and 0 at all other t (including t>k), no per-example loop masking. Inference: t* = first t with sigmoid(a_t) ≥ 0.5 (fallback 16); hard answer = argmax z_{t*}; no mixture prediction. `expected_loops`/`halt_entropy_nats` for BCE use an implied first-halt pmf p_t=q_t∏_{s<t}(1−q_s) (t<16), p_16=∏_{s<16}(1−q_s), q_t=sigmoid(a_t), as diagnostics only; they do not drive inference.
  - **Shared params:** base 40,000 + halting head 4,161 (`Linear(2·64→32) → GELU → Linear(32→1)` on `[h_t ; sinusoidal(t−1)]`) = **44,161**; T_max=16; prompt still contains the unary STEP `k` (explicit-k learned halting). Inference uses learned hazards only; no oracle loop count/schedule is supplied. Training uses prompt k, oracle answer x_k, and aux iterates/hold targets as specified.

### Clean split metadata

| Split | n | k range / histogram | Unique tables | Unique (table,start) | Mean / max prompts per table |
|---|---:|---|---:|---:|---|
| train | 12,000 | 1..8 (1,486 / 1,560 / 1,471 / 1,462 / 1,562 / 1,440 / 1,553 / 1,466) | 10,008 | 11,668 | 1.20 / 5 |
| iid | 2,000 | 1..8 (250 each) | 1,892 | 1,978 | 1.06 / 3 |
| ood_mid | 2,000 | 9..12 (500 each) | 1,893 | 1,984 | 1.06 / 2 |
| ood_long | 2,000 | 13..16 (500 each) | 1,883 | 1,988 | 1.06 / 3 |

- Pool rule: `pool_seed = 20261226 + 9001 = 20270227`; `random.Random(pool_seed).shuffle(list(range(46656)))`; first 31,104 sorted IDs = train pool, remaining 15,552 sorted IDs = eval pool. Train-pool sha256 `cefcbc6e8399f37d8df6ca173666913aba8fd042df211542a6c05024163a1355`; eval-pool sha256 `d405eadc514f9c254abf6425f320e149f931d43b4282500aa27b96ad8484456d`.
- **Overlaps:** prompt-key `(table_id,start,k)` overlap = 0 for all six split pairs; train-vs-eval table-ID overlaps `train__iid = 0`, `train__ood_mid = 0`, `train__ood_long = 0`; train tables inside eval pool = 0; eval tables inside train pool = 0. Eval splits share the common eval pool (informational eval-eval table overlaps: `iid__ood_mid=236`, `iid__ood_long=227`, `ood_mid__ood_long=221`); their k ranges are disjoint.
- **Pool usage:** train tables used 10,008 (unused 21,096); eval tables used union 5,011 (unused 10,541).
- **Split prompt-key SHA-256:** train `d3d72cfc4fabb8059254c301c81e1ddfac59024d0315c58e08389797b37716c3`; iid `88ceb493e14779f393a685f2726fdf911b1df407d525d332bbbd4e919fffd911`; ood_mid `a62bc8396138cf691fc58f4fb39476f83bf38ea5fa1b8db17e32796906aec3f0`; ood_long `4e9d859bff4de22e377a54daccf4af991383cfe48d9ada70b0e9360a1b457fc5`.
- **Reproducibility:** eval splits are identical across train sizes; a smaller train_size is an exact prefix of a larger one (independent k-schedule and key RNG streams; unit-tested). The same rules/split code were verified in the pilot with the same pool hashes.

---

## 2. Clean-split baseline results

### 2.1 Headline accuracy (3-seed mean ± sample SD [min, max])

| Condition | Headline t | Params | IID raw | IID non-coinc | OOD_MID raw | OOD_MID non-coinc | OOD_LONG raw | OOD_LONG non-coinc |
|---|---:|---:|---|---|---|---|---|---|
| looped_adaptive_aux | k | 40,000 | **66.52 ± 1.81 [65.10, 68.55]%** | **66.52 ± 1.81 [65.10, 68.55]%** | **63.97 ± 1.27 [62.50, 64.75]%** | **63.97 ± 1.27 [62.50, 64.75]%** | **59.57 ± 2.24 [57.20, 61.65]%** | **59.57 ± 2.24 [57.20, 61.65]%** |
| looped_adaptive | k | 40,000 | 59.13 ± 2.75 [57.30, 62.30]% | 59.13 ± 2.75 [57.30, 62.30]% | 57.85 ± 3.09 [55.35, 61.30]% | 57.85 ± 3.09 [55.35, 61.30]% | 54.90 ± 1.83 [53.65, 57.00]% | 54.90 ± 1.83 [53.65, 57.00]% |
| looped_r8 | 8 | 40,000 | 59.45 ± 1.81 [57.40, 60.85]% | 59.45 ± 1.81 [57.40, 60.85]% | 60.67 ± 2.33 [58.45, 63.10]% | 33.28 ± 1.92 [31.36, 35.21]% | 56.75 ± 3.11 [54.30, 60.25]% | 34.70 ± 3.13 [32.12, 38.18]% |
| std_c_r8 | 8 | 274,304 | 55.63 ± 0.99 [54.50, 56.35]% | 55.63 ± 0.99 [54.50, 56.35]% | 56.63 ± 2.69 [53.55, 58.50]% | 32.89 ± 1.33 [31.36, 33.73]% | 53.78 ± 3.54 [49.85, 56.70]% | 34.85 ± 1.54 [33.18, 36.21]% |

Adaptive rows run **t=k** per example (oracle horizon / k-conditioned looping; raw = non-coincident). Fixed-t rows run 8 loops; their OOD raw accuracy is inflated by cycle coincidence, so quote non-coincident (e.g., `looped_r8` OOD_LONG raw 56.75% vs non-coincident 34.70%; `std_c_r8` raw 53.78% vs non-coincident 34.85%).

**Clean-split readings:**
- **Aux adaptive horizon is the strongest clean baseline.** `looped_adaptive_aux` beats `looped_adaptive` by **+7.39 pp IID, +6.12 pp OOD_MID, +4.67 pp OOD_LONG** at t=k (raw = non-coincident for both).
- `looped_r8` and `std_c_r8` are far below adaptive variants on genuine OOD accuracy; fixed-t raw OOD numbers are cycle-coincidence-inflated. `std_c_r8` has 6.9× more parameters than `looped_adaptive_aux` yet is lower on IID (55.63% vs 66.52%) and genuine OOD (32.89/34.85% vs 63.97/59.57%).
- Clean split is still partial, not mastery: best baseline makes ~33% IID / ~40% OOD_LONG errors; IID `looped_adaptive_aux` seed spread is tight (SD 1.81, range 65.10–68.55) on this clean split.

### 2.2 Costs by split (analytic FLOPs; no-cache actual / KV-cache optimistic hypothetical*)

| Condition | Headline | IID no-cache / KV | OOD_MID no-cache / KV | OOD_LONG no-cache / KV |
|---|---|---:|---:|---:|
| looped_adaptive_aux | t=k | 5.680e6 / 5.581e6 | 1.709e7 / 1.695e7 | 2.806e7 / 2.790e7 |
| looped_adaptive | t=k | 5.680e6 / 5.581e6 | 1.709e7 / 1.695e7 | 2.806e7 / 2.790e7 |
| looped_r8 | t=8 | 9.325e6 / 9.225e6 | 1.298e7 / 1.284e7 | 1.550e7 / 1.534e7 |
| std_c_r8 | t=8 | 9.325e6 / 9.225e6 | 1.298e7 / 1.284e7 | 1.550e7 / 1.534e7 |
| cot_l2 | T=8 | 1.644e7 / 2.978e6 | 2.519e7 / 4.080e6 | 2.002e7 / 4.408e6 |
| cot_l2 | T=16 | 1.644e7 / 2.978e6 | 3.090e7 / 4.237e6 | 2.823e7 / 4.609e6 |

\* KV-cache FLOPs are optimistic analytic hypotheticals, not implemented runtime. FLOP convention: 1 multiply-add = 2 FLOPs; matmuls only (QKV, attention scores, weighted sum, output projection, FFN, LM head); embeddings, sinusoidal encodings, LayerNorm, softmax, GELU, dropout, bias adds, sampling excluded. Direct costs use prompt length P for each example. CoT costs reflect each seed's emitted/forced trace lengths (so vary by split/budget). All per-row and per-example costs satisfy no-cache ≥ KV > 0.

### 2.3 Fixed-t loop sweep (3-seed mean raw / non-coincident %; selected t)

| Condition | Split | t=1 | t=2 | t=4 | t=8 | t=12 | t=16 |
|---|---|---:|---:|---:|---:|---:|---:|
| looped_adaptive_aux | iid | 43.9 / 28.0 | 59.5 / 40.8 | 62.3 / 54.2 | 62.0 / 62.0 | 61.4 / 61.4 | 60.5 / 60.5 |
| looped_adaptive_aux | ood_mid | 41.2 / 23.1 | 55.9 / 30.7 | 63.5 / 36.1 | 64.2 / 36.5 | 63.9 / 63.9 | 63.7 / 63.7 |
| looped_adaptive_aux | ood_long | 36.1 / 27.0 | 52.3 / 34.6 | 59.9 / 35.2 | 60.9 / 34.7 | 59.9 / 31.8 | 59.7 / 59.7 |
| looped_adaptive | iid | 39.1 / 32.7 | 55.4 / 44.7 | 58.3 / 51.2 | 58.0 / 58.0 | 56.7 / 56.7 | 54.7 / 54.7 |
| looped_adaptive | ood_mid | 37.6 / 27.5 | 54.0 / 35.3 | 58.3 / 30.5 | 58.6 / 32.0 | 57.6 / 57.6 | 56.0 / 56.0 |
| looped_adaptive | ood_long | 36.8 / 29.2 | 51.7 / 37.0 | 56.6 / 32.8 | 56.6 / 30.6 | 55.4 / 30.6 | 54.3 / 54.3 |
| looped_r8 | iid | 34.6 / 29.2 | 45.8 / 35.1 | 56.1 / 48.9 | 59.5 / 59.5 | 57.8 / 57.8 | 55.4 / 55.4 |
| looped_r8 | ood_mid | 35.4 / 28.0 | 46.2 / 29.0 | 57.8 / 32.3 | 60.7 / 33.3 | 59.1 / 59.1 | 57.0 / 57.0 |
| looped_r8 | ood_long | 32.9 / 29.6 | 44.2 / 31.9 | 53.8 / 30.2 | 56.8 / 34.7 | 55.0 / 34.1 | 52.5 / 52.5 |
| std_c_r8 | iid | 35.4 / 29.1 | 39.9 / 31.9 | 48.2 / 41.9 | 55.6 / 55.6 | — | — |
| std_c_r8 | ood_mid | 36.3 / 30.2 | 41.4 / 28.1 | 50.1 / 25.4 | 56.6 / 32.9 | — | — |
| std_c_r8 | ood_long | 34.3 / 29.4 | 40.2 / 30.2 | 48.2 / 28.2 | 53.8 / 34.8 | — | — |

Full sweep rows for all conditions/all t (t=1,2,3,4,5,6,7,8,9,10,12,14,16; adaptive k headlines included) are in `direct_metrics.csv` (441 rows), `direct_headline_aggregates.csv` (12 rows), and `summary.json → direct_rows` / `aggregates.direct_headline`. `std_c_r8` was evaluated only t ≤ 8; for `looped_r8` t=8 is the headline row. For adaptive variants, t=1..8 fixed sweeps are off-protocol early exits once t<k and raw is cycle-coincidence-inflated; use non-coincident.

### 2.4 CoT baseline (`cot_l2`) — final accuracy by trace budget T (3-seed mean ± SD [min, max] %)

| T | IID final | OOD_MID final | OOD_LONG final |
|---:|---|---|---|
| 0 | 61.88 ± 2.79 [59.60, 65.00] | 50.30 ± 1.07 [49.45, 51.50] | 44.75 ± 4.28 [40.00, 48.30] |
| 1 | 70.80 ± 3.09 [68.15, 74.20] | 53.63 ± 2.98 [50.35, 56.15] | 47.05 ± 5.70 [41.95, 53.20] |
| 2 | 79.28 ± 2.66 [77.70, 82.35] | 55.32 ± 3.10 [51.75, 57.35] | 46.78 ± 5.90 [41.60, 53.20] |
| 4 | 88.10 ± 3.45 [85.70, 92.05] | 56.90 ± 5.24 [50.95, 60.80] | 46.10 ± 6.84 [39.55, 53.20] |
| 8 | **93.00 ± 5.98 [89.40, 99.90]** | **58.25 ± 1.65 [56.35, 59.25]** | 46.73 ± 5.96 [41.45, 53.20] |
| 12 | 93.00 ± 5.98 [89.40, 99.90] | 58.27 ± 1.66 [56.35, 59.25] | 47.57 ± 4.94 [43.95, 53.20] |
| 16 | 93.00 ± 5.98 [89.40, 99.90] | 58.23 ± 1.63 [56.35, 59.25] | **48.08 ± 4.43 [45.50, 53.20]** |

**CoT trace metrics and costs at T=8 (mean over seeds; full all-budget metrics in `cot_metrics.csv` / `summary.json`):**

| Split | Trace len | Marker emitted | Forced marker | Prefix exact | Full trace exact | Step acc (micro) | No-cache / KV FLOPs |
|---|---:|---:|---:|---:|---:|---:|---:|
| iid | 3.50 | 100.0% | 0.0% | 97.1% | 97.1% | 97.3% | 1.644e7 / 2.978e6 |
| ood_mid | 4.74 | 85.0% | 15.0% | 63.8% | 2.8% | 76.8% | 2.519e7 / 4.080e6 |
| ood_long | 2.72 | 79.5% | 20.5% | 51.2% | 0.0% | 58.2% | 2.002e7 / 4.408e6 |

CoT readings:
- **IID:** `cot_l2` reaches 93.00 ± 5.98% [89.40, 99.90] at T=8 with mean trace length 3.50 (exact k−1), marker 100%, prefix/full exact 97.1%, step accuracy 97.3%. Seed s0 reaches 99.90%, but s1/s2 are 89.70/89.40%; this is lower/more variable than Phase 2 original split (99.43% mean; see §4).
- **OOD:** Raw OOD final numbers involve early markers and cycle coincidence; trace faithfulness is partial. At T=8, OOD_LONG emits mean trace length 2.72 (needed mean 13.5), marker emitted 79.5%, forced marker 20.5%, prefix exact 51.2%, full trace exact 0.0%, step accuracy 58.2%. OOD_MID trace length 4.74 (needed mean 9.5), marker 85.0%, prefix exact 63.8%, full trace exact 2.8%, step accuracy 76.8%. Do not read raw OOD final accuracy as faithful chain solving.
- Cost/accuracy: `cot_l2` T=8 has higher IID ceiling than adaptive baselines (93.00% vs 66.52%) at higher no-cache IID FLOPs (1.644e7 vs 5.680e6), but under the hypothetical KV cache it is cheaper (2.978e6 vs 5.581e6); see cost conventions/caveats.

---

## 3. Explicit-k learned halting results

### 3.1 Overall performance, halting behavior, and calibration (3-seed mean ± SD [min, max])

| Condition | Split | Accuracy (raw) | Non-coincident | Mixture | mean t* | mean k | MAE \|t*−k\| | under / exact / over halt | E[t] | Halt entropy (nats) | Loops saved vs 16 |
|---|---|---|---|---:|---:|---:|---|---:|---:|---:|
| halt_ponder_aux_b0 | iid | 74.27 ± 2.70 [71.55, 76.95]% | 73.96 ± 2.99 [70.83, 76.79]% | 74.30 ± 2.75 [71.50, 77.00]% | 9.69 ± 0.30 [9.43, 10.02] | 4.50 ± 0.00 | 5.25 ± 0.28 [5.06, 5.57] | 2.2 ± 1.9% / 3.9 ± 1.1% / 93.9 ± 2.4% | 9.64 ± 0.29 [9.39, 9.96] | 0.93 ± 0.11 [0.83, 1.04] | 39.4 ± 1.9 [37.3, 41.0]% |
| halt_ponder_aux_b0 | ood_mid | 66.85 ± 1.44 [65.25, 68.05]% | 55.49 ± 3.69 [51.36, 58.47]% | 66.83 ± 1.35 [65.35, 68.00]% | 9.83 ± 0.36 [9.42, 10.11] | 10.50 ± 0.00 | 2.65 ± 0.14 [2.50, 2.77] | 62.3 ± 7.8% / 10.1 ± 1.2% / 27.6 ± 6.9% | 9.78 ± 0.37 [9.37, 10.06] | 0.99 ± 0.06 [0.93, 1.05] | 38.6 ± 2.3 [36.8, 41.1]% |
| halt_ponder_aux_b0 | ood_long | 63.87 ± 1.41 [62.25, 64.85]% | 45.31 ± 6.68 [40.81, 52.99]% | 63.87 ± 1.28 [62.40, 64.75]% | 9.42 ± 0.42 [8.97, 9.80] | 14.50 ± 0.00 | 5.40 ± 0.25 [5.15, 5.65] | 88.3 ± 5.4% / 3.2 ± 1.0% / 8.5 ± 4.4% | 9.37 ± 0.40 [8.94, 9.75] | 0.96 ± 0.08 [0.90, 1.05] | 41.1 ± 2.6 [38.7, 43.9]% |
| halt_bce_lh2 | iid | 43.82 ± 10.99 [31.25, 51.65]% | 43.80 ± 10.98 [31.25, 51.65]% | — (none) | 4.51 ± 0.01 [4.50, 4.53] | 4.50 ± 0.00 | 0.01 ± 0.01 [0.00, 0.03] | 0.0 ± 0.1% / **99.8 ± 0.2%** / 0.2 ± 0.1% | 4.68 ± 0.27 [4.50, 4.99] | 0.09 ± 0.07 [0.03, 0.16] | 71.8 ± 0.1 [71.7, 71.9]% |
| halt_bce_lh2 | ood_mid | 47.25 ± 11.14 [34.50, 55.10]% | 29.93 ± 7.27 [21.56, 34.78]% | — (none) | 7.53 ± 0.09 [7.47, 7.63] | 10.50 ± 0.00 | 3.24 ± 0.15 [3.07, 3.36] | 94.6 ± 4.9% / 3.5 ± 3.7% / 2.0 ± 1.3% | 7.64 ± 0.22 [7.50, 7.89] | 0.18 ± 0.13 [0.10, 0.33] | 52.9 ± 0.5 [52.3, 53.3]% |
| halt_bce_lh2 | ood_long | 44.28 ± 8.76 [35.10, 52.55]% | 24.95 ± 6.98 [18.00, 31.96]% | — (none) | 6.17 ± 0.76 [5.51, 7.00] | 14.50 ± 0.00 | 8.33 ± 0.75 [7.51, 8.99] | 99.9 ± 0.1% / 0.0 ± 0.1% / 0.0 ± 0.0% | 6.25 ± 0.74 [5.52, 6.99] | 0.20 ± 0.15 [0.05, 0.35] | 61.4 ± 4.7 [56.3, 65.5]% |

### 3.2 Costs and model diagnostics (3-seed mean ± SD [min, max])

| Condition | Split | No-cache FLOPs | KV-cache FLOPs* | Oracle-horizon acc at k (diag) | Final t=16 acc (diag) |
|---|---|---:|---:|---|---|
| halt_ponder_aux_b0 | iid | 1.157e7 ± 2.642e5 [1.133e7, 1.185e7] | 1.147e7 ± 2.642e5 [1.123e7, 1.175e7] | 62.0 ± 1.7 [61.0, 63.9]% | 74.0 ± 2.5 [71.8, 76.7]% |
| halt_ponder_aux_b0 | ood_mid | 1.597e7 ± 5.767e5 [1.532e7, 1.644e7] | 1.583e7 ± 5.767e5 [1.519e7, 1.630e7] | 66.7 ± 1.6 [65.0, 68.0]% | 67.2 ± 2.0 [65.0, 68.9]% |
| halt_ponder_aux_b0 | ood_long | 1.829e7 ± 7.957e5 [1.744e7, 1.901e7] | 1.813e7 ± 7.957e5 [1.728e7, 1.885e7] | 64.0 ± 1.4 [62.5, 65.2]% | 64.1 ± 1.6 [62.4, 65.6]% |
| halt_bce_lh2 | iid | 5.733e6 ± 1.645e4 [5.723e6, 5.752e6] | 5.634e6 ± 1.645e4 [5.623e6, 5.653e6] | 43.8 ± 11.0 [31.2, 51.6]% | 47.0 ± 10.4 [35.1, 54.4]% |
| halt_bce_lh2 | ood_mid | 1.222e7 ± 1.297e5 [1.210e7, 1.235e7] | 1.208e7 ± 1.297e5 [1.196e7, 1.222e7] | 47.5 ± 9.9 [36.1, 54.5]% | 47.2 ± 9.8 [36.0, 54.0]% |
| halt_bce_lh2 | ood_long | 1.205e7 ± 1.456e6 [1.078e7, 1.364e7] | 1.189e7 ± 1.456e6 [1.061e7, 1.347e7] | 43.1 ± 6.1 [37.0, 49.2]% | 43.1 ± 6.4 [36.6, 49.5]% |

\* KV-cache FLOPs are optimistic analytic hypotheticals, not implemented runtime. Hard-halt costs are analytic **as-if-hard-halted at t***: t* block passes over the prompt + one LM-head term (Phase 2 direct convention) + t* halting-head evaluations of 8,256 FLOPs each (t* × [4·d·H + 2·H], d=64, H=32). Actual `forward_loops` executes all 16 loops during training/eval, so these are not measured runtime/energy. Mixture accuracy integrates all 16 loops and is not charged to costs. Oracle-horizon at k (`oracle_horizon_accuracy_tk`: argmax z_k vs x_k) and final t=16 (`final_answer_accuracy_t16`: argmax z_16 vs x_k) are **model diagnostics, not halting-policy accuracy**.

Rounding notes: BCE IID over-halt mean is exactly **0.15%** (per-seed 0.30/0.05/0.10%; sample SD 0.13%), displayed as `0.2 ± 0.1%` at one-decimal table precision; BCE IID final-t16 mean is exactly **46.95%** (per-seed 51.35/35.10/54.40%; sample SD 10.38%), displayed as `47.0 ± 10.4% [35.1, 54.4]`.

### 3.3 Halting by k (3-seed mean; raw accuracy and t* also shown as mean ± SD [min,max])

| Condition | k (split) | Raw accuracy | Non-coincident | Mixture | t* | MAE | under / exact / over halt | E[t] | Loops saved | No-cache FLOPs | KV FLOPs* |
|---|---:|---|---|---|---:|---:|---|---:|---:|---:|---:|
| halt_ponder_aux_b0 | 1 (iid) | 99.20 ± 1.06 [98.00, 100.00]% | 99.20% | 99.47% | 5.57 ± 2.21 [3.88, 8.07] | 4.57 | 0.0% / 0.0% / 100.0% | 5.56 | 65.2% | 5.111e6 | 5.035e6 |
| halt_ponder_aux_b0 | 2 (iid) | 83.87 ± 14.83 [67.20, 95.60]% | 83.87% | 83.87% | 7.86 ± 0.95 [7.11, 8.93] | 5.86 | 0.0% / 0.0% / 100.0% | 7.82 | 50.9% | 7.759e6 | 7.676e6 |
| halt_ponder_aux_b0 | 3 (iid) | 72.00 ± 4.00 [68.00, 76.00]% | 72.00% | 71.60% | 10.49 ± 0.37 [10.07, 10.77] | 7.49 | 0.0% / 0.0% / 100.0% | 10.42 | 34.5% | 1.109e7 | 1.100e7 |
| halt_ponder_aux_b0 | 4 (iid) | 69.33 ± 2.66 [66.40, 71.60]% | 69.33% | 69.73% | 11.12 ± 0.39 [10.71, 11.48] | 7.12 | 0.0% / 0.0% / 100.0% | 11.06 | 30.5% | 1.258e7 | 1.249e7 |
| halt_ponder_aux_b0 | 5 (iid) | 69.87 ± 1.67 [68.00, 71.20]% | 69.87% | 69.60% | 10.90 ± 0.15 [10.73, 11.03] | 5.90 | 0.0% / 0.4% / 99.6% | 10.82 | 31.9% | 1.314e7 | 1.304e7 |
| halt_ponder_aux_b0 | 6 (iid) | 64.13 ± 1.29 [63.20, 65.60]% | 63.99% | 63.60% | 10.62 ± 0.31 [10.32, 10.94] | 4.63 | 0.4% / 2.7% / 96.9% | 10.58 | 33.6% | 1.361e7 | 1.351e7 |
| halt_ponder_aux_b0 | 7 (iid) | 65.60 ± 1.20 [64.40, 66.80]% | 64.62% | 65.60% | 10.54 ± 0.15 [10.38, 10.66] | 3.63 | 3.9% / 8.1% / 88.0% | 10.50 | 34.1% | 1.431e7 | 1.420e7 |
| halt_ponder_aux_b0 | 8 (iid) | 70.13 ± 3.00 [67.20, 73.20]% | 68.06% | 70.93% | 10.42 ± 0.36 [10.07, 10.80] | 2.80 | 13.2% / 20.0% / 66.8% | 10.37 | 34.9% | 1.494e7 | 1.482e7 |
| halt_ponder_aux_b0 | 9 (ood_mid) | 67.33 ± 1.75 [65.40, 68.80]% | 62.30% | 67.27% | 10.20 ± 0.62 [9.53, 10.76] | 2.27 | 34.7% / 18.5% / 46.9% | 10.15 | 36.3% | 1.540e7 | 1.527e7 |
| halt_ponder_aux_b0 | 10 (ood_mid) | 66.07 ± 3.41 [62.80, 69.60]% | 54.45% | 66.07% | 10.03 ± 0.58 [9.42, 10.58] | 2.32 | 57.1% / 11.3% / 31.5% | 9.99 | 37.3% | 1.592e7 | 1.579e7 |
| halt_ponder_aux_b0 | 11 (ood_mid) | 68.93 ± 0.42 [68.60, 69.40]% | 51.49% | 68.87% | 9.64 ± 0.29 [9.38, 9.95] | 2.65 | 74.6% / 6.9% / 18.5% | 9.60 | 39.8% | 1.606e7 | 1.592e7 |
| halt_ponder_aux_b0 | 12 (ood_mid) | 65.07 ± 3.42 [62.80, 69.00]% | 48.27% | 65.13% | 9.45 ± 0.60 [8.91, 10.09] | 3.38 | 82.8% / 3.6% / 13.6% | 9.40 | 41.0% | 1.648e7 | 1.634e7 |
| halt_ponder_aux_b0 | 13 (ood_long) | 63.47 ± 3.06 [60.80, 66.80]% | 44.25% | 63.53% | 9.50 ± 0.54 [8.89, 9.91] | 4.17 | 85.3% / 1.9% / 12.9% | 9.44 | 40.7% | 1.731e7 | 1.716e7 |
| halt_ponder_aux_b0 | 14 (ood_long) | 66.27 ± 5.49 [61.80, 72.40]% | 51.17% | 66.13% | 9.60 ± 0.58 [8.97, 10.10] | 4.83 | 86.8% / 1.5% / 11.7% | 9.55 | 40.0% | 1.827e7 | 1.811e7 |
| halt_ponder_aux_b0 | 15 (ood_long) | 64.60 ± 4.13 [60.20, 68.40]% | 45.84% | 64.60% | 9.45 ± 0.41 [9.10, 9.90] | 5.74 | 89.3% / 1.3% / 9.4% | 9.40 | 41.0% | 1.873e7 | 1.856e7 |
| halt_ponder_aux_b0 | 16 (ood_long) | 61.13 ± 2.16 [59.60, 63.60]% | 39.04% | 61.20% | 9.13 ± 0.19 [8.91, 9.28] | 6.87 | 91.8% / 8.2% / 0.0% | 9.10 | 42.9% | 1.885e7 | 1.868e7 |
| halt_bce_lh2 | 1 (iid) | 27.20 ± 2.23 [24.80, 29.20]% | 27.20% | — | 1.00 ± 0.00 [1.00, 1.00] | 0.00 | 0.0% / 100.0% / 0.0% | 1.39 | 93.8% | 9.867e5 | 9.099e5 |
| halt_bce_lh2 | 2 (iid) | 40.40 ± 12.14 [26.40, 48.00]% | 40.40% | — | 2.04 ± 0.03 [2.00, 2.06] | 0.04 | 0.0% / 99.6% / 0.4% | 2.30 | 87.3% | 2.079e6 | 1.996e6 |
| halt_bce_lh2 | 3 (iid) | 47.07 ± 14.11 [30.80, 56.00]% | 47.07% | — | 3.00 ± 0.00 [3.00, 3.00] | 0.00 | 0.0% / 100.0% / 0.0% | 3.15 | 81.2% | 3.243e6 | 3.153e6 |
| halt_bce_lh2 | 4 (iid) | 52.00 ± 13.00 [37.20, 61.60]% | 52.00% | — | 4.02 ± 0.03 [4.00, 4.05] | 0.02 | 0.0% / 99.9% / 0.1% | 4.20 | 74.9% | 4.610e6 | 4.514e6 |
| halt_bce_lh2 | 5 (iid) | 44.40 ± 10.96 [32.00, 52.80]% | 44.40% | — | 5.00 ± 0.00 [5.00, 5.00] | 0.00 | 0.0% / 100.0% / 0.0% | 5.12 | 68.8% | 6.091e6 | 5.988e6 |
| halt_bce_lh2 | 6 (iid) | 43.87 ± 12.17 [30.00, 52.80]% | 43.80% | — | 6.00 ± 0.00 [6.00, 6.00] | 0.00 | 0.1% / 99.9% / 0.0% | 6.09 | 62.5% | 7.739e6 | 7.630e6 |
| halt_bce_lh2 | 7 (iid) | 46.40 ± 11.15 [33.60, 54.00]% | 46.40% | — | 7.00 ± 0.00 [7.00, 7.00] | 0.00 | 0.0% / 100.0% / 0.0% | 7.08 | 56.2% | 9.543e6 | 9.427e6 |
| halt_bce_lh2 | 8 (iid) | 49.20 ± 12.71 [35.20, 60.00]% | 49.14% | — | 8.05 ± 0.06 [8.00, 8.12] | 0.05 | 0.1% / 99.2% / 0.7% | 8.14 | 49.7% | 1.157e7 | 1.145e7 |
| halt_bce_lh2 | 9 (ood_mid) | 47.33 ± 12.06 [33.60, 56.20]% | 34.57% | — | 8.66 ± 0.58 [8.00, 9.09] | 1.25 | 79.7% / 13.9% / 6.5% | 8.84 | 45.9% | 1.310e7 | 1.297e7 |
| halt_bce_lh2 | 10 (ood_mid) | 49.40 ± 11.66 [36.00, 57.20]% | 28.82% | — | 8.05 ± 0.11 [7.98, 8.18] | 2.12 | 98.6% / 0.0% / 1.4% | 8.14 | 49.7% | 1.282e7 | 1.268e7 |
| halt_bce_lh2 | 11 (ood_mid) | 48.33 ± 12.79 [33.60, 56.60]% | 19.00% | — | 7.01 ± 0.03 [7.00, 7.05] | 3.99 | 100.0% / 0.0% / 0.0% | 7.09 | 56.2% | 1.173e7 | 1.159e7 |
| halt_bce_lh2 | 12 (ood_mid) | 43.93 ± 8.13 [34.80, 50.40]% | 19.64% | — | 6.40 ± 0.52 [6.01, 7.00] | 5.60 | 100.0% / 0.0% / 0.0% | 6.49 | 60.0% | 1.122e7 | 1.107e7 |
| halt_bce_lh2 | 13 (ood_long) | 46.60 ± 8.70 [36.80, 53.40]% | 28.13% | — | 6.26 ± 0.66 [5.77, 7.02] | 6.74 | 99.9% / 0.0% / 0.1% | 6.34 | 60.9% | 1.147e7 | 1.132e7 |
| halt_bce_lh2 | 14 (ood_long) | 41.40 ± 9.04 [31.20, 48.40]% | 20.88% | — | 6.10 ± 0.84 [5.33, 7.00] | 7.90 | 100.0% / 0.0% / 0.0% | 6.20 | 61.8% | 1.168e7 | 1.152e7 |
| halt_bce_lh2 | 15 (ood_long) | 45.33 ± 8.40 [37.00, 53.80]% | 25.52% | — | 6.16 ± 0.78 [5.47, 7.00] | 8.84 | 99.9% / 0.0% / 0.1% | 6.24 | 61.5% | 1.228e7 | 1.211e7 |
| halt_bce_lh2 | 16 (ood_long) | 43.80 ± 9.82 [35.40, 54.60]% | 22.76% | — | 6.17 ± 0.75 [5.49, 6.97] | 9.83 | 99.9% / 0.1% / 0.0% | 6.23 | 61.5% | 1.278e7 | 1.261e7 |

Rows are IID (k=1..8), OOD_MID (k=9..12), OOD_LONG (k=13..16) within each condition. Full per-k mean/SD/min/max for all metrics is in `halting_by_k_aggregates.csv` (32 rows × 71 columns) and `summary.json → aggregates.halting_by_k`; per-run per-k values are in `halting_by_k.csv` (96 rows).

### 3.4 Loop-wise readout accuracy vs hold target x_{min(t,k)} — IID (3-seed mean)

| Condition | t=1 | t=2 | t=3 | t=4 | t=5 | t=6 | t=7 | t=8 | t=9 | t=10 | t=11 | t=12 | t=13 | t=14 | t=15 | t=16 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| halt_ponder_aux_b0 | 42.8% | 61.6% | 70.2% | 71.4% | 74.2% | 73.5% | 73.6% | 74.1% | 74.4% | 74.5% | 74.3% | 74.4% | 74.1% | 74.1% | 74.0% | 74.0% |
| halt_bce_lh2 | 26.9% | 40.6% | 45.7% | 47.6% | 47.6% | 47.3% | 47.7% | 47.7% | 47.8% | 47.7% | 47.8% | 47.4% | 47.2% | 47.4% | 47.3% | 47.0% |

Full loop-target curves for IID/OOD_MID/OOD_LONG: `halting_loop_target_accuracy.csv` (288 rows), `halting_loop_target_aggregates.csv` (96 rows), `summary.json → aggregates.halting_loop_target_accuracy`. These are readout diagnostics against the training hold target, not halting-policy accuracy.

### 3.5 Interpretation of halting results (honest reading)

- **`halt_ponder_aux_b0` does not learn sharp k-conditioned halting.** Its learned exit behaves like a nearly constant horizon around **9.4–9.8 loops** on every split (mean t* 9.69 IID / 9.83 OOD_MID / 9.42 OOD_LONG), not a function that tracks k. It **over-halts IID** (93.9% of examples t* > k; exact only 3.9%, MAE 5.25) and **under-halts long OOD** (88.3% t* < k on OOD_LONG; exact 3.2%; MAE 5.40). Because t* > k for almost all IID examples, its IID accuracy is genuine (non-coincident 73.96% ≈ raw 74.27%) and **higher than the clean oracle-horizon baseline** (66.52%): the model uses extra loops here, and the all-loop hold-target aux supervision co-drives this late-horizon/hold behavior (alongside the mixture CE and extra loop computation), at IID no-cache cost 1.157e7 vs 5.680e6 for the baseline (~2.04× cost; loops saved 39.4% vs T_max=16, but not vs oracle k). Its Ponder mixture prediction (all 16 loops, uncharged) is nearly identical: 74.30% IID / 66.83% OOD_MID / 63.87% OOD_LONG.
- On OOD, `halt_ponder_aux_b0` raw accuracy (66.85% OOD_MID, 63.87% OOD_LONG) exceeds the clean baseline raw (63.97/59.57), **but this is cycle-coincidence-inflated by early exits**: non-coincident accuracy is only **55.49% OOD_MID** and **45.31% OOD_LONG**, below the clean baseline's genuine 63.97%/59.57%. Always pair raw OOD halting accuracy with non-coincident.
- **`halt_bce_lh2` learns exact in-distribution halting** (IID exact halt 99.8% mean; per-k exact 99.2–100.0%; MAE 0.01; t* ≈ k; saves 71.8% of T_max=16 loops; IID no-cache cost 5.733e6, slightly above baseline's 5.680e6 due to tiny extra loops [mean t*=4.51 vs mean k=4.50] plus the halting-head evaluations), **but its answer accuracy is far below the clean baseline** (43.82 ± 10.99% IID vs 66.52 ± 1.81%; huge seed spread 31.25–51.65%). Under this parameterization, all-16-loop hold-target CE plus the halt objective is associated with weaker iterative answer computation relative to adaptive_aux (hold targets, halt objective, 16-loop compute and optimisation all differ, so this is not a single-factor attribution); loop-target readout plateaus ~47%.
- **`halt_bce_lh2` fails to extrapolate the halt horizon**: OOD_MID t* saturates at 7.53 (vs k=10.50; 94.6% under-halt, exact 3.5%), OOD_LONG at 6.17 (vs k=14.50; 99.9% under-halt, exact 0.0%); non-coincident OOD accuracy only 29.93%/24.95%. Raw OOD 47.25%/44.28% is cycle-coincidence-inflated.
- **No halting arm dominates the clean oracle-horizon baseline across accuracy/cost/OOD:** Ponder-aux has a genuine IID accuracy gain at ~2× IID FLOPs and lower genuine OOD accuracy; BCE has near-baseline IID cost but much lower accuracy and poor extrapolation. **Neither result is a general impossibility claim for learned halting** — Ponder-style here lacks prior/halt supervision, and BCE uses a specific independent-BCE + all-loop hold-target parameterization (see §8).
- **Diagnostics:** For `halt_ponder_aux_b0`, oracle-horizon-at-k accuracy (62.0/66.7/64.0%) is much lower than its late-halt accuracy on IID (74.3%), reflecting training the readout to hold/refine x_k through loops; final-t16 accuracy (74.0/67.2/64.1%) is close to its hard-halt accuracy. For BCE, oracle-at-k and final-t16 track its weak ~44–47% accuracy. These are not policy accuracies.

---

## 4. Clean split vs Phase 2 original split

Shared conditions only (Phase 2 official had 9 conditions including HRT/std_p/cot_l1/looped_r8_aux; clean official has 5 baselines + 2 halting). Values are 3-seed means; Δ = clean − Phase 2 in percentage points (pp).

| Condition | Metric/split | Phase 2 original split | Clean split | Δ (clean − Phase 2) |
|---|---|---:|---:|---:|
| looped_adaptive_aux | iid | 69.22% | 66.52% | −2.70 pp |
| looped_adaptive_aux | ood_mid | 63.88% | 63.97% | +0.08 pp |
| looped_adaptive_aux | ood_long | 61.08% | 59.57% | −1.52 pp |
| looped_adaptive | iid | 62.50% | 59.13% | −3.37 pp |
| looped_adaptive | ood_mid | 62.55% | 57.85% | −4.70 pp |
| looped_adaptive | ood_long | 60.92% | 54.90% | −6.02 pp |
| looped_r8 | iid | 64.50% | 59.45% | −5.05 pp |
| looped_r8 | ood_mid raw | 60.62% | 60.67% | +0.05 pp |
| looped_r8 | ood_mid non-coincident | 34.69% | 33.28% | −1.40 pp |
| looped_r8 | ood_long raw | 61.00% | 56.75% | −4.25 pp |
| looped_r8 | ood_long non-coincident | 35.36% | 34.70% | −0.66 pp |
| std_c_r8 | iid | 54.75% | 55.63% | +0.88 pp |
| std_c_r8 | ood_mid raw | 52.65% | 56.63% | +3.98 pp |
| std_c_r8 | ood_mid non-coincident | 31.28% | 32.89% | +1.61 pp |
| std_c_r8 | ood_long raw | 54.53% | 53.78% | −0.75 pp |
| std_c_r8 | ood_long non-coincident | 32.81% | 34.85% | +2.03 pp |
| cot_l2 T=8 final | iid | 99.43% | 93.00% | −6.43 pp |
| cot_l2 T=8 final | ood_mid | 62.43% | 58.25% | −4.18 pp |
| cot_l2 T=8 final | ood_long | 54.45% | 46.73% | −7.72 pp |

Phase 2 original-split values are from `results/phase2/official/summary.json` (`phase2-summary-v2`); clean values are from `results/phase3/official/summary.json` (`phase3-summary-v1`). Matching t has identical costs; omitted.

**Reading the comparison, with caveats:**
- **The clean split removes all train↔eval table-ID reuse.** Phase 2's original split was prompt-key-disjoint only: training table IDs appeared in 22.3%/22.2%/22.9% of IID/OOD_MID/OOD_LONG eval examples, and 4.3%/4.4%/4.3% shared a `(table_id,start)` pair with a different-k training example. Clean split has zero train↔eval table overlaps (and zero prompt overlap).
- **`looped_adaptive_aux` is relatively robust** (IID −2.70 pp, OOD_MID +0.08 pp, OOD_LONG −1.52 pp), while `looped_adaptive` drops more (IID −3.37, OOD_MID −4.70, OOD_LONG −6.02 pp), widening the aux advantage on the clean split (+7.39/+6.12/+4.67 pp vs Phase 2 +6.7/+1.3/+0.2 pp).
- **CoT `cot_l2` drops most clearly** (IID −6.43 pp; OOD_MID −4.18 pp; OOD_LONG −7.72 pp): T=8 IID full trace exact 97.1% / step 97.3% vs Phase 2 100%/100%; seeds s1/s2 are 89.70/89.40% vs s0 99.90%. OOD_MID trace prefix 63.8% / step 76.8% / full 2.8% (Phase 2 T=8: 69.1% / 78.1% / 0.9%); OOD_LONG trace length 2.72, marker 79.5%, prefix 51.2%, step 58.2%, full 0.0% (Phase 2 T=8: length 1.84, marker 94.6%, prefix 62.0%, step 65.7%, full 0.0%). Raw OOD final accuracy is affected by early markers and cycle coincidence.
- **Fixed-t baselines:** `looped_r8` IID drops 5.05 pp while its OOD non-coincident is roughly flat/slightly lower; `std_c_r8` is mixed/slightly improved on genuine OOD (+1.61/+2.03 pp) and IID (+0.88 pp), while raw OOD_MID rises +3.98 pp. Do not overread small n=3 shifts.
- **Important qualification:** the clean split changes **both** the train table pool (restricted to 31,104 train-pool IDs) and the eval table pool (15,552 disjoint eval-pool IDs, hence different eval tables from Phase 2). The deltas therefore combine removal of train↔eval table reuse with new finite-pool sampling and different train examples, not a pure one-factor causal estimate of memorization.

---

## 5. Pilot vs official (clean split)

Pilot clean 6k single-seed s0 numbers are from `results/phase3/pilot/summary.json` (pre-readout-vectorization code, 40 direct epochs; values unchanged). Official s0 uses the same seed offset 8 (run seed 20261234) and 12k train.

| Condition | Pilot clean s0 (6k) | Official s0 (12k) | Official 3-seed mean |
|---|---:|---:|---:|
| looped_adaptive_aux IID raw=nonc | 58.4% | 65.9% | 66.5% |
| looped_adaptive_aux OOD_MID raw=nonc | 57.2% | 62.5% | 64.0% |
| looped_adaptive_aux OOD_LONG raw=nonc | 55.6% | 57.2% | 59.6% |
| halt_ponder_aux_b0 IID raw / nonc / mix | 57.6 / 56.5 / 57.2% | 71.5 / 70.8 / 71.5% | 74.3 / 74.0 / 74.3% |
| halt_ponder_aux_b0 IID t* / exact / over | 9.83 / 7.0 / 87.8% | 9.43 / 3.8 / 92.1% | 9.69 / 3.9 / 93.9% |
| halt_ponder_aux_b0 OOD_MID raw / nonc / mix | 61.0 / 42.0 / 60.6% | 65.2 / 51.4 / 65.3% | 66.8 / 55.5 / 66.8% |
| halt_ponder_aux_b0 OOD_MID t* / exact / over | 8.44 / 7.4 / 14.8% | 10.11 / 10.2 / 33.1% | 9.83 / 10.1 / 27.6% |
| halt_ponder_aux_b0 OOD_LONG raw / nonc / mix | 57.2 / 34.3 / 57.8% | 62.3 / 42.1 / 62.4% | 63.9 / 45.3 / 63.9% |
| halt_ponder_aux_b0 OOD_LONG t* / exact / over | 8.00 / 0.6 / 3.6% | 9.49 / 3.9 / 10.5% | 9.42 / 3.2 / 8.5% |
| halt_bce_lh2 IID raw / nonc | 37.0 / 37.0% | 48.5 / 48.5% | 43.8 / 43.8% |
| halt_bce_lh2 IID t* / exact / over | 4.48 / 100.0 / 0.0% | 4.53 / 99.6 / 0.3% | 4.51 / 99.8 / 0.2% |
| halt_bce_lh2 OOD_MID raw / nonc | 32.4 / 28.8% | 52.1 / 33.4% | 47.2 / 29.9% |
| halt_bce_lh2 OOD_MID t* / exact / over | 8.24 / 7.4 / 4.6% | 7.63 / 7.3 / 3.0% | 7.53 / 3.5 / 2.0% |
| halt_bce_lh2 OOD_LONG raw / nonc | 34.2 / 23.6% | 45.2 / 24.9% | 44.3 / 25.0% |
| halt_bce_lh2 OOD_LONG t* / exact / over | 7.00 / 0.0 / 0.0% | 6.01 / 0.1 / 0.1% | 6.17 / 0.0 / 0.0% |

- **Baselines improve with 12k train:** official 3-seed `looped_adaptive_aux` is +8.1/+6.8/+4.0 pp over pilot s0 on IID/OOD_MID/OOD_LONG (s0 +7.5/+5.3/+1.6 pp); the clean split remains learnable and pilot was conservative.
- **Ponder-aux pattern persists and sharpens:** more data raises IID accuracy (57.6% → 74.3% mean raw; non-coincident 56.5% → 74.0%) and OOD non-coincident (42.0% → 55.5% MID; 34.3% → 45.3% LONG), but exact halting stays poor (IID 3.9% mean vs 7.0% pilot; OOD_LONG 3.2% vs 0.6%) and over-/under-halting persists (93.9% over IID; 88.3% under OOD_LONG). Entropy falls (1.64 → 0.93 nats IID) as hazards sharpen, but toward a near-constant ~9.5-loop horizon rather than k.
- **BCE pattern persists:** IID exact halting stays ~100% (99.8% mean), t*≈k; answer accuracy improves with data/pilot+s0 (37.0% → 43.8% mean; s0 48.5%) but remains far below baseline and highly seed-variable (31.25–51.65%). OOD saturation remains: t* 7.53/6.17 vs k 10.5/14.5, non-coincident 29.9/25.0% (pilot 28.8/23.6%).
- **Pilot-only collapse arm (`halt_ponder_b0`, not in official):** single-seed 6k Phase 3 Ponder-style mixture loss (not canonical PonderNet; no prior, reconstruction, or halt labels) with β=0 and no aux collapsed to ~1 loop: raw IID/OOD_MID/OOD_LONG 51.6/49.6/39.8%; non-coincident 41.6/40.9/33.1%; mean t* 1.01/1.06/1.02; exact halt 12.6/0/0%; E[t] 1.01/1.06/1.02; loops saved 93.7/93.4/93.7%. It stays pilot-only and is not part of official results.

---

## 6. Per-seed results

### 6.1 Baselines — per-seed headline raw / non-coincident (%)

| Condition | Seed | IID raw / nonc | OOD_MID raw / nonc | OOD_LONG raw / nonc |
|---|---:|---|---|---|
| looped_adaptive_aux | s0 | 65.90 / 65.90 | 62.50 / 62.50 | 57.20 / 57.20 |
| looped_adaptive_aux | s1 | 65.10 / 65.10 | 64.75 / 64.75 | 59.85 / 59.85 |
| looped_adaptive_aux | s2 | 68.55 / 68.55 | 64.65 / 64.65 | 61.65 / 61.65 |
| looped_adaptive | s0 | 57.80 / 57.80 | 56.90 / 56.90 | 53.65 / 53.65 |
| looped_adaptive | s1 | 62.30 / 62.30 | 61.30 / 61.30 | 57.00 / 57.00 |
| looped_adaptive | s2 | 57.30 / 57.30 | 55.35 / 55.35 | 54.05 / 54.05 |
| looped_r8 | s0 | 57.40 / 57.40 | 58.45 / 31.36 | 55.70 / 32.12 |
| looped_r8 | s1 | 60.10 / 60.10 | 60.45 / 33.28 | 60.25 / 38.18 |
| looped_r8 | s2 | 60.85 / 60.85 | 63.10 / 35.21 | 54.30 / 33.79 |
| std_c_r8 | s0 | 54.50 / 54.50 | 53.55 / 31.36 | 49.85 / 33.18 |
| std_c_r8 | s1 | 56.05 / 56.05 | 58.50 / 33.58 | 56.70 / 35.15 |
| std_c_r8 | s2 | 56.35 / 56.35 | 57.85 / 33.73 | 54.80 / 36.21 |

### 6.2 CoT — per-seed final accuracy (%) by budget T

| Seed | Split | T=0 | T=1 | T=2 | T=4 | T=8 | T=12 | T=16 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| s0 | iid | 65.00 | 74.20 | 82.35 | 92.05 | 99.90 | 99.90 | 99.90 |
| s0 | ood_mid | 49.95 | 56.15 | 56.85 | 60.80 | 59.25 | 59.25 | 59.25 |
| s0 | ood_long | 45.95 | 53.20 | 53.20 | 53.20 | 53.20 | 53.20 | 53.20 |
| s1 | iid | 59.60 | 70.05 | 77.80 | 86.55 | 89.70 | 89.70 | 89.70 |
| s1 | ood_mid | 49.45 | 54.40 | 57.35 | 58.95 | 59.15 | 59.20 | 59.10 |
| s1 | ood_long | 40.00 | 41.95 | 41.60 | 39.55 | 41.45 | 43.95 | 45.50 |
| s2 | iid | 61.05 | 68.15 | 77.70 | 85.70 | 89.40 | 89.40 | 89.40 |
| s2 | ood_mid | 51.50 | 50.35 | 51.75 | 50.95 | 56.35 | 56.35 | 56.35 |
| s2 | ood_long | 48.30 | 46.00 | 45.55 | 45.55 | 45.55 | 45.55 | 45.55 |

### 6.3 Halting — per-seed run/split results (all 18 rows)

| Run | Split | Acc raw | Nonc | Mix | t* | k | MAE | under / exact / over | E[t] | H | saved | No-cache | KV* |
|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| halt_ponder_aux_b0__s0 | iid | 71.55% | 70.83% | 71.50% | 9.43 | 4.50 | 5.06 | 4.2% / 3.8% / 92.1% | 9.39 | 0.83 | 41.0% | 1.133e7 | 1.123e7 |
| halt_ponder_aux_b0__s0 | ood_mid | 65.25% | 51.36% | 65.35% | 10.11 | 10.50 | 2.77 | 56.8% / 10.2% / 33.1% | 10.06 | 0.93 | 36.8% | 1.644e7 | 1.630e7 |
| halt_ponder_aux_b0__s0 | ood_long | 62.25% | 42.12% | 62.40% | 9.49 | 14.50 | 5.41 | 85.5% / 3.9% / 10.5% | 9.43 | 0.90 | 40.7% | 1.842e7 | 1.825e7 |
| halt_ponder_aux_b0__s1 | iid | 76.95% | 76.79% | 77.00% | 10.02 | 4.50 | 5.57 | 1.9% / 5.1% / 93.0% | 9.96 | 1.04 | 37.3% | 1.185e7 | 1.175e7 |
| halt_ponder_aux_b0__s1 | ood_mid | 68.05% | 58.47% | 68.00% | 9.42 | 10.50 | 2.70 | 71.2% / 8.8% / 19.9% | 9.37 | 1.05 | 41.1% | 1.532e7 | 1.519e7 |
| halt_ponder_aux_b0__s1 | ood_long | 64.85% | 52.99% | 64.75% | 9.80 | 14.50 | 5.15 | 84.8% / 3.7% / 11.5% | 9.75 | 1.05 | 38.7% | 1.901e7 | 1.885e7 |
| halt_ponder_aux_b0__s2 | iid | 74.30% | 74.25% | 74.40% | 9.61 | 4.50 | 5.12 | 0.4% / 2.9% / 96.7% | 9.57 | 0.92 | 39.9% | 1.153e7 | 1.143e7 |
| halt_ponder_aux_b0__s2 | ood_mid | 67.25% | 56.64% | 67.15% | 9.96 | 10.50 | 2.50 | 58.9% / 11.2% / 29.9% | 9.92 | 0.99 | 37.8% | 1.614e7 | 1.600e7 |
| halt_ponder_aux_b0__s2 | ood_long | 64.50% | 40.81% | 64.45% | 8.97 | 14.50 | 5.65 | 94.5% / 2.1% / 3.4% | 8.94 | 0.92 | 43.9% | 1.744e7 | 1.728e7 |
| halt_bce_lh2__s0 | iid | 48.55% | 48.50% | — | 4.53 | 4.50 | 0.03 | 0.1% / 99.6% / 0.3% | 4.99 | 0.16 | 71.7% | 5.752e6 | 5.653e6 |
| halt_bce_lh2__s0 | ood_mid | 52.15% | 33.43% | — | 7.63 | 10.50 | 3.28 | 89.7% / 7.3% / 3.0% | 7.89 | 0.33 | 52.3% | 1.235e7 | 1.222e7 |
| halt_bce_lh2__s0 | ood_long | 45.20% | 24.89% | — | 6.01 | 14.50 | 8.49 | 99.9% / 0.1% / 0.1% | 6.25 | 0.20 | 62.4% | 1.174e7 | 1.158e7 |
| halt_bce_lh2__s1 | iid | 31.25% | 31.25% | — | 4.50 | 4.50 | 0.00 | 0.0% / 100.0% / 0.1% | 4.50 | 0.08 | 71.9% | 5.723e6 | 5.623e6 |
| halt_bce_lh2__s1 | ood_mid | 34.50% | 21.56% | — | 7.49 | 10.50 | 3.07 | 99.5% / 0.0% / 0.5% | 7.50 | 0.10 | 53.2% | 1.219e7 | 1.205e7 |
| halt_bce_lh2__s1 | ood_long | 35.10% | 18.00% | — | 7.00 | 14.50 | 7.51 | 100.0% / 0.0% / 0.1% | 6.99 | 0.05 | 56.3% | 1.364e7 | 1.347e7 |
| halt_bce_lh2__s2 | iid | 51.65% | 51.65% | — | 4.51 | 4.50 | 0.01 | 0.0% / 99.9% / 0.1% | 4.56 | 0.03 | 71.8% | 5.724e6 | 5.625e6 |
| halt_bce_lh2__s2 | ood_mid | 55.10% | 34.78% | — | 7.47 | 10.50 | 3.36 | 94.5% / 3.1% / 2.4% | 7.53 | 0.13 | 53.3% | 1.210e7 | 1.196e7 |
| halt_bce_lh2__s2 | ood_long | 52.55% | 31.96% | — | 5.51 | 14.50 | 8.99 | 100.0% / 0.0% / 0.0% | 5.52 | 0.35 | 65.5% | 1.078e7 | 1.061e7 |

All 21 training runs with timing/loss are listed in §7; per-seed NPZ/JSON artifacts allow any further slicing.

---

## 7. Runtime, timings, audit, and anomalies

### 7.1 All runs — timing and final loss

| Run | Kind | Samples | Epochs | Final loss | Train s | Eval s | Device | Checkpoint loaded |
|---|---|---:|---:|---:|---:|---:|---|---|
| looped_adaptive_aux__s0 | base | 12,000 | 40 | 1.1403 | 107.5 | 6.7 | cpu | False |
| looped_adaptive_aux__s1 | base | 12,000 | 40 | 1.2216 | 108.5 | 6.8 | cpu | False |
| looped_adaptive_aux__s2 | base | 12,000 | 40 | 1.0050 | 109.9 | 6.9 | cpu | False |
| looped_adaptive__s0 | base | 12,000 | 40 | 0.7577 | 101.9 | 7.3 | cpu | False |
| looped_adaptive__s1 | base | 12,000 | 40 | 0.6144 | 99.9 | 6.9 | cpu | False |
| looped_adaptive__s2 | base | 12,000 | 40 | 0.7076 | 94.7 | 6.9 | cpu | False |
| looped_r8__s0 | base | 12,000 | 40 | 0.7150 | 116.8 | 6.1 | cpu | False |
| looped_r8__s1 | base | 12,000 | 40 | 0.6197 | 116.3 | 6.0 | cpu | False |
| looped_r8__s2 | base | 12,000 | 40 | 0.6394 | 116.7 | 6.0 | cpu | False |
| std_c_r8__s0 | base | 12,000 | 40 | 0.6027 | 131.4 | 2.5 | cpu | False |
| std_c_r8__s1 | base | 12,000 | 40 | 0.7074 | 129.5 | 2.5 | cpu | False |
| std_c_r8__s2 | base | 12,000 | 40 | 0.7299 | 132.8 | 2.5 | cpu | False |
| cot_l2__s0 | base | 17,295 | 20 | 0.0493 | 35.6 | 5.2 | cpu | False |
| cot_l2__s1 | base | 17,295 | 20 | 0.0971 | 34.3 | 7.9 | cpu | False |
| cot_l2__s2 | base | 17,295 | 20 | 0.1055 | 34.6 | 5.2 | cpu | False |
| halt_ponder_aux_b0__s0 | halting | 12,000 | 40 | 0.9355 | 291.3 | 1.3 | cpu | False |
| halt_ponder_aux_b0__s1 | halting | 12,000 | 40 | 0.7439 | 289.7 | 1.4 | cpu | False |
| halt_ponder_aux_b0__s2 | halting | 12,000 | 40 | 0.7993 | 274.0 | 1.3 | cpu | False |
| halt_bce_lh2__s0 | halting | 12,000 | 40 | 1.1676 | 272.1 | 1.2 | cpu | False |
| halt_bce_lh2__s1 | halting | 12,000 | 40 | 1.5301 | 312.8 | 1.4 | cpu | False |
| halt_bce_lh2__s2 | halting | 12,000 | 40 | 1.0698 | 420.2 | 1.3 | cpu | False |

- **Totals:** train 3330.4 s (55.51 min; baselines 1470.3 s = 24.5 min, halting arms 1860.0 s = 31.0 min) + eval 93.4 s (1.56 min; baselines 85.5 s, halting 7.9 s) + data 0.2 s + summary 0.1 s + misc 3.9 s = **3428.0 s = 57.13 min** runner total; external **3431.8 s = 57.20 min**. This is slightly faster than the 58–62 min audit estimate.
- Per condition training totals: `looped_adaptive_aux` 325.9 s, `looped_adaptive` 296.5 s, `looped_r8` 349.8 s, `std_c_r8` 393.6 s, `cot_l2` 104.5 s, `halt_ponder_aux_b0` 855.0 s, `halt_bce_lh2` 1005.1 s.

### 7.2 Independent audit (0 issues)

- **Files/runs:** 21/21 `conditions/*.json`, 21/21 `conditions/*.npz`, 21/21 `checkpoints/*.pt`, 21 runs in `summary.json`; `run_meta.json` has `runs_order = runs_selected = runs_completed = 21` (all expected run IDs; no stale `--only` metadata); 7 conditions × 3 seeds as approved; no extra diagnostics dirs (only `checkpoints/`, `conditions/`, `data/`).
- **Checkpoints/losses:** all 21 checkpoints load; all state-dict tensors finite; parameter counts match (40,000 baseline; 274,304 `std_c_r8`; 73,472 `cot_l2`; 40,000 + 4,161 = 44,161 halting); halting checkpoints contain `halt_head*` keys, baselines do not; all 21 loss histories have the expected length (40 direct/40 halting, 20 CoT), all values finite, `final_loss` equals last-epoch mean loss; 0 `checkpoint_loaded=True`.
- **Clean data:** rebuilt pools from `pool_seed=20270227`, pool hashes match metadata; all four split NPZs load; 12,000/2,000/2,000/2,000 rows; prompt keys unique within each split; train tables only in train pool, eval tables only in eval pool; all six prompt-key overlaps 0; train↔eval table overlaps 0; eval-eval overlaps match informational metadata; k histograms, unique counts, reuse stats, split key hashes match.
- **Summary/rows recomputation:** 441 direct rows, 63 CoT rows, and 18 halting rows in `summary.json` were independently recomputed from NPZ arrays: accuracy, non-coincident accuracy/mask/counts, coincidence rate, t*/k/MAE/under/exact/over, expected loops, entropy, loops saved, costs, mixture accuracy (Ponder) vs condition JSON, oracle/final diagnostics, loop-target accuracy — all match. Per-example halting cost arrays equal `direct_inference_costs(prompt_len, t*, spec)` + `t* × 8,256` for all 36,000 held-out halting examples; direct costs spot-checked exactly (adaptive_aux s0, 3 splits × t∈{k,1,8,16}). Pmf normalizes to 1 (within float32), E[t]/H identities hold, and `t*` equals the stated threshold rule on every example (Ponder cumulative pmf ≥0.5; BCE raw hazard q_t≥0.5 fallback 16; fallback tested).
- **By-k/aggregates/CSVs:** halting by-k n sums to 2,000/split and weighted accuracy reconciles with overall; halt rates sum to 1; halting aggregate mean/SD/min/max recomputed from 3 seeds; direct/cot aggregates recomputed; CSV row counts: `training_runs.csv` 21, `direct_metrics.csv` 441, `direct_headline_aggregates.csv` 12, `cot_metrics.csv` 63, `halting_metrics.csv` 18, `halting_aggregates.csv` 6, `halting_by_k.csv` 96, `halting_by_k_aggregates.csv` 32, `halting_loop_target_accuracy.csv` 288, `halting_loop_target_aggregates.csv` 96; aggregate CSV fields match `summary.json`; training CSV fields match run rows.
- **Summary schema:** `phase3-summary-v1`; `clean_split` embedded; runs/rows/aggregates counts as listed; `run.log` 287 lines with 0 error/traceback lines. NPZ float32 `expected_loops`/`halt_entropy_nats` differ from float64 summary means by at most 1.14e-6 (float32 storage rounding, not a metric mismatch).
- **Tests:** Phase 3 19 passed; Phase 2 53 passed. No other agents' folders (`phase3/implicit`, `phase3/cost`, `phase3/monitoring`, `phase3/theory`, `phase2/paper`) or Phase 1/2 files were modified.

### 7.3 Anomalies / notable observations

1. **`halt_bce_lh2__s2` training took 420.2 s** vs 272.1/312.8 s for s0/s1 (and Ponder-aux 274.0–291.3 s). All runs were CPU under shared-machine load and no OOM/fallback/error occurred; total runtime stayed below estimate. Treated as machine-load variance, not a numerical anomaly.
2. **Clean CoT is lower and more seed-variable than Phase 2 original split** (IID 93.00% vs 99.43%; seeds 89.4/89.7/99.9; OOD drops 4.2–7.7 pp). This is consistent with removing train↔eval table reuse and changing train/eval pools, but the split also changes both pools, so it is not a single-factor causal attribution; no post-hoc tuning was done.
3. **Ponder-aux IID accuracy exceeds the clean oracle-horizon baseline** (74.27% raw / 73.96% non-coincident vs 66.52%) at ~2.04× IID no-cache FLOPs; this is a genuine IID result (no coincidence inflation because t*>k mostly), but it is not an efficient halting result — it over-halts IID, under-halts OOD_LONG, and has lower genuine OOD accuracy. Its raw OOD accuracy is cycle-coincidence-inflated (non-coincident 55.49/45.31%).
4. **`halt_bce_lh2` IID answer accuracy is highly seed-variable** (SD 10.99, range 31.25–51.65) while its IID exact-halting rate is uniformly high (99.6–100.0% across seeds); this reinforces that exact IID halting learned does not imply strong answer computation.
5. **No execution blockers:** 21/21 runs on CPU, no crash, no OOM, no NaN/Inf, no rerun, no config changes after launch, no stale output-dir artifacts.

---

## 8. Audit caveats and required wording (for this note and the paper)

1. **Ponder arm is not canonical PonderNet.** `halt_ponder_aux_b0` has **no KL/geometric prior, no reconstruction term, and no halt labels**; call it **"Ponder-style mixture loss without prior/halt supervision."** `halt_ponder_b0` (β=0, no aux) collapsed to ~1 loop but is **pilot-only single-seed** and is not in official results.
2. **`halt_ponder_aux_b0` has no halting supervision** (β=0, aux=1). Its halt hazards receive no direct halting loss; they are shaped only through the mixture CE (the aux loop CE trains answer readouts/states). Halting is expected to be broad/poorly calibrated, and indeed it is. Hard accuracy uses z_{t*}; **mixture accuracy integrates all 16 loops (uncharged to cost)** — report hard-halt and mixture accuracy separately.
3. **`halt_bce_lh2` is a specific scheme:** independent-BCE hazard parameterization + loop-wise hold-target (`x_{min(t,k)}`) CE across **all 16 loops**, λ_h=2, **no per-example loop masking**; halt target 1 only at t=k and 0 at all other steps including t>k. This is **not a general impossibility claim** for learned halting: exact IID halting is learned (99.8% mean), while OOD halt horizon saturates (~7.5 OOD_MID, ~6.2 OOD_LONG) and answer accuracy is weak.
4. **Halting costs are analytic as-if-hard-halted at t***: t* block passes over the prompt + t* halting-head evaluations (8,256 FLOPs each) + one LM-head term (Phase 2 convention). Actual `forward_loops` executes **all 16 loops** during training/eval, so these costs are **not measured runtime/energy**. KV-cache costs remain **hypothetical** (not implemented runtime). Mixture accuracy is uncharged.
5. **Two different threshold rules:** Ponder hard halt = first t with cumulative pmf ≥ 0.5 (median rule; fallback 16); BCE hard halt = first t with raw hazard q_t=sigmoid(a_t) ≥ 0.5 (fallback 16). `expected_loops` for BCE comes from an implied first-halt pmf p_t=q_t∏_{s<t}(1−q_s), residual at 16 — not from the threshold-rule expectation. Ponder `expected_loops` uses its p_t pmf.
6. **Inference uses learned hazards only** (no oracle loop count/schedule is supplied). Training uses prompt k, oracle answer x_k, auxiliary iterates and/or hold targets; the prompt still includes the unary STEP k — this is **explicit-k learned halting**. Do **not** call the adaptive/oracle-horizon baselines (`looped_adaptive`, `looped_adaptive_aux`) learned halting; they run t=k by construction.
7. **Halting OOD raw accuracy is cycle-coincidence-inflated** whenever t* < k; always quote **non-coincident** accuracy for t* < k and pair raw with non-coincident. Clean adaptive baselines run t=k so raw = non-coincident; fixed-t baselines (`looped_r8`, `std_c_r8`) also show cycle-coincidence inflation on OOD raw at t=8 and must be reported with non-coincident.
8. **Clean split and pairing:** train↔eval table IDs are disjoint, zero prompt overlap; the three eval splits share the common eval pool with disjoint k ranges; train table reuse max 5 (mean 1.20 prompts/table; 10,008 unique tables in 12,000 prompts); the same clean dataset is used across seeds/conditions. `looped_adaptive_aux`, `looped_adaptive`, `looped_r8`, `halt_ponder_aux_b0`, `halt_bce_lh2` share seed offset 8 (paired init/batch order with clean adaptive_aux); `std_c_r8` uses offset 18 and `cot_l2` offset 42 (unpaired controls). **n=3 is descriptive** — use means/ranges/SDs and do not make significance claims.
9. **`oracle_horizon_accuracy_tk` and `final_answer_accuracy_t16` are model diagnostics, not halting-policy accuracy.** Oracle-at-k asks what argmax z_k would give against x_k (diagnostic of loop-state readout); final-t16 asks argmax z_16 against x_k. Neither is the learned halting policy's accuracy.
10. **Pilot JSON schema drift stays pilot-only.** Official artifacts use consistent metrics (`phase3-summary-v1`; overall halting keys `expected_loops`, `halt_entropy_nats`; per-run BCE rows omit `mixture_accuracy`/have none by design; aggregates represent it as None/`—`). Pilot summary retains its earlier schema/`*_mean` overall key names and is not mixed into official tables.
11. **CoT OOD caveat:** `cot_l2` raw OOD final accuracy involves early ANSWER_MARK emission and cycle coincidence; quote trace prefix/full/step metrics with it (T=8 OOD_LONG full trace exact 0.0%, prefix 51.2%, step 58.2%; OOD_MID full 2.8%, prefix 63.8%, step 76.8%, marker emitted 85.0%). IID full trace exact 97.1%, not 100% on the clean split.
12. **Fixed-R/adaptive interpretations:** adaptive/oracle-horizon baselines use the prompt's k at inference by design, not learned early exit; aux/hold losses are training-only oracle supervision. `looped_r8`/`std_c_r8` at t=8 are fixed-depth/loop controls, not adaptive. Auxiliary readouts are not used at inference.

---

## 9. Output files, paths, and summary schema

Everything is under `results/phase3/official/`:

- **Summaries:** `summary.json` (schema `meta.summary_schema = "phase3-summary-v1"`; `meta`, `clean_split`, `runs` (21), `halting_rows` (18), `halting_by_k_rows` (96), `halting_loop_target_rows` (288), `direct_rows` (441), `cot_rows` (63), `aggregates` (`halting` 6, `halting_by_k` 32, `halting_loop_target_accuracy` 96, `direct_headline` 12, `cot` 21), `aggregates_schema`), `summary.md`, `run_meta.json` (21 runs; device info; timings; no stale selection), `run_timings.json`, `run.log` (287 lines, 0 errors).
- **CSVs:** `training_runs.csv` (21), `direct_metrics.csv` (441), `direct_headline_aggregates.csv` (12), `cot_metrics.csv` (63), `halting_metrics.csv` (18), `halting_aggregates.csv` (6), `halting_by_k.csv` (96), `halting_by_k_aggregates.csv` (32), `halting_loop_target_accuracy.csv` (288), `halting_loop_target_aggregates.csv` (96).
- **Per-run artifacts:** `conditions/<run_id>.json` (21; full config, model spec, training history, evaluation tables, cost conventions) and `.npz` (21; per-example predictions/correctness, non-coincidence masks, per-example costs, halting t*/pmf/hazards/E[t]/entropy/loop-correct/mixture/diagnostics as applicable); `checkpoints/<run_id>.pt` (21; state dict + model spec + metadata).
- **Data:** `data/split_meta.json` (`phase3-clean-table-disjoint-v1`, pools, hashes, overlap counts, reuse stats, key hashes, config signature) and `data/{train,iid,ood_mid,ood_long}.npz`.
- **No diagnostics** were generated for official.
- **Notes/README:** `phase3/OFFICIAL_NOTES.md` (this file), `phase3/PILOT_NOTES.md` (pilot, kept separate), `phase3/README.md`, `phase3/configs/official.json`, `phase3/configs/pilot.json`.

No Phase 1/2 files or other agents' folders were modified; no git commit was made.
