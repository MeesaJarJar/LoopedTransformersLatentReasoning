# Phase 3 Pilot Notes — Clean Table-Disjoint Benchmark & Explicit-k Learned Halting

**Config:** `phase3/configs/pilot.json` (5 runs)  
**Command:** `D:\python312\python.exe -m phase3.experiments.run_experiment --config phase3/configs/pilot.json` (initial 4 runs), then `--only halt_ponder_aux_b0` (focused follow-up after diagnosing PonderNet collapse; same output dir, resume-safe)  
**Artifacts:** `results/phase3/pilot/` (`data/split_meta.json`, 5 checkpoints, 5 condition JSON+NPZ, `summary.json/.md`, 9 CSVs, `run_meta.json`, `run_timings.json`, `run.log`)  
**Device:** `auto` → **CPU** (initial: CUDA 100% utilized, 2.6 GiB free; follow-up: 7.47 GiB free < 8.0 GiB threshold)  
**Wall time:** **~12.2 min external** = 9.6 min for the initial 4-run pilot (576.2 s) + 2.6 min for the follow-up aux-Ponder arm (157.7 s). Aggregated artifact timings: **724.4 s = 12.1 min** (train 718.0 s, eval 6.3 s, data/summary ~0.2 s; reconstructed from per-run condition JSONs because the follow-up `--only` overwrote `run_timings.json`).  
**Tests:** `D:\python312\python.exe -m pytest phase3/tests -q -p no:cacheprovider` → **19 passed**.  
**Official 3-seed run:** this file records the pre-official pilot. The official run was subsequently approved (7 conditions × 3 seeds = 21 runs) and completed; see `phase3/OFFICIAL_NOTES.md` for official results. No Phase 1/2 or other-agent folders were modified.

---

## 1. Clean table-disjoint split (pilot metadata)

- **Dataset schema:** `phase3-clean-table-disjoint-v1`; base seed 20261226; pool seed `base_seed + 9001 = 20270227`.
- **Pool rule:** `ids = list(range(46656))`; `random.Random(20270227).shuffle(ids)`; first **31,104** sorted IDs = train pool (2/3); remaining **15,552** sorted IDs = eval pool (1/3). Train-pool sha256 `cefcbc6e8399f37d8df6ca173666913aba8fd042df211542a6c05024163a1355`; eval-pool sha256 `d405eadc514f9c254abf6425f320e149f931d43b4282500aa27b96ad8484456d`.
- **Pilot sizes:** train 6,000 (k uniform 1..8, only train-pool tables); IID 500 (k 1..8; counts 63×4 + 62×4), OOD_MID 500 (125 per k=9..12), OOD_LONG 500 (125 per k=13..16) — only eval-pool tables.
- **Disjointness checks (all in `data/split_meta.json`):** train-vs-eval table-ID overlaps `train__iid=0, train__ood_mid=0, train__ood_long=0`; prompt-key `(table_id,start,k)` overlaps = 0 for all six split pairs; train table IDs inside eval pool = 0; eval table IDs inside train pool = 0. Eval splits share the common eval pool (eval-eval table overlaps 16/12/18, informational; k ranges are disjoint).
- **Unique tables / reuse:** train 5,462 unique tables (5,914 unique `(table,start)` pairs; mean 1.10 prompts/table; max reuse 4; 510 tables reused); IID 488 unique (mean 1.02, max 2); OOD_MID 491 unique (mean 1.02, max 2); OOD_LONG 491 unique (mean 1.02, max 2). Eval pool unused 14,128 tables.
- **Official-size clean split (precomputed for `official.json`, same pools/hashes):** train 12,000 (10,008 unique tables; mean 1.20 prompts/table; max reuse 5; 11,668 unique `(table,start)`), IID 2,000 (1,892 unique, 250/k), OOD_MID 2,000 (1,893 unique, 500/k), OOD_LONG 2,000 (1,883 unique, 500/k); all train/eval table and prompt-key overlaps 0.
- **Reproducibility:** eval splits identical across train sizes; smaller train_size is an exact prefix of a larger one (separate RNG streams for k schedule and key sampling); unit-tested.

## 2. Exact pilot protocols

- Shared with Phase 2: m=6 iterated function, unary STEP prompt, fixed sinusoidal positional + loop-step encodings, `loop_enc_scale=0.1`, d_model 64 / 4 heads / d_ff 128, dropout 0, tie-free LM head, `max_seq_len=48`; AdamW lr 2e-3, wd 0.01, warmup 5%, cosine to 5%, clip 1.0, batch 128, 40 direct epochs. Same run seed as Phase 2 latent arms: base 20261226 + seed_offset 8 = 20261234 (paired initialization across the clean looped baseline and all halting arms).
- **Clean baseline `looped_adaptive_aux`:** Phase 2 adaptive-k + aux model (base 40,000 params), each example runs k loops, loop-wise hold-target CE + final CE, headline t=k, fixed-t sweep 1..16 on clean eval splits.
- **Halting model:** `HaltingLoopedModel` = Phase 2 looped block applied for T_max=16 loops + halting head `Linear(2*64 -> 32) -> GELU -> Linear(32 -> 1)` on `[h_t ; sinusoidal(t-1)]`; answer logits `z_t = head(ln_f(h_t))[:, VALUE_IDS]` (6 VALUE classes). Params **40,000 base + 4,161 halt head = 44,161 total**.
- **Four halting arms piloted:**
  1. `halt_ponder_b0`: Ponder-style mixture loss without prior/halt supervision (`scheme=ponder`), β=0.0, no aux (`aux_lambda=0`). Loss = CE(mixture p(y), x_k) + 0·E[t].
  2. `halt_ponder_b01`: Ponder-style mixture loss, β=0.10, no aux. Loss = CE(p(y), x_k) + 0.1·E[t].
  3. `halt_bce_lh2`: Halt-BCE, λh=2.0, final_ce_weight=0. Loss = mean_{t=1..16} CE(z_t, x_{min(t,k)}) + 2.0·mean_t BCEWithLogits(a_t, 1[t=k]).
  4. `halt_ponder_aux_b0`: Ponder-style mixture loss, β=0.0, `aux_lambda=1.0` (follow-up arm). Loss = CE(p(y), x_k) + 1.0·mean_t CE(z_t, x_{min(t,k)}).
  - Ponder inference: λ_t=sigmoid(a_t) for t<16, λ_T=1; p_t=λ_t∏_{s<t}(1−λ_s); t* = first t with cumulative halting mass ≥ 0.5 (fallback 16); hard prediction = argmax z_{t*}; Ponder mixture prediction = argmax Σ p_t softmax(z_t) over 6 VALUE classes (reported separately; uses all 16 loops).
  - BCE inference: t* = first t with sigmoid(a_t) ≥ 0.5 (fallback 16); hard prediction = argmax z_{t*}; no mixture prediction.
- **Answer vocabulary:** restricted to 6 VALUE classes for all loop readouts/losses/inference. **Aux/loop targets are training-only**; no oracle loop schedule is supplied at inference.
- **Metrics:** accuracy raw and non-coincident (examples with t*<k and f^{t*}(s)=f^k(s) excluded), mixture accuracy, mean t*, mean k, mean |t*−k|, under/exact/over-halt rates, E[t] and halt entropy (nats) from pmf (BCE uses implied first-halt pmf diagnostic), loops saved vs 16, oracle-horizon accuracy (argmax z_k vs x_k where k≤16), final t=16 accuracy, loop-target accuracy by t (argmax z_t vs x_{min(t,k)}), and both cost kinds with actual t* + t* halting-head evaluations (8,256 FLOPs/loop at d=64, H=32).

## 3. Pilot results (single seed, clean eval 500/split)

### Clean baseline (clean split learnability check)

| Condition | Headline | IID | OOD_MID | OOD_LONG | IID no-cache / KV FLOPs | Train s |
|---|---|---:|---:|---:|---:|---:|
| looped_adaptive_aux | t=k | **58.4%** | **57.2%** | **55.6%** | 5.656e6 / 5.557e6 | 77.3 |

Raw = non-coincident (t=k). By k: IID 54.0 / 52.4 / 52.4 / 61.9 / 56.5 / 71.0 / 64.5 / 54.8%; OOD_MID 61.6 / 64.8 / 51.2 / 51.2%; OOD_LONG 56.8 / 55.2 / 55.2 / 55.2%. Task learnability on the clean table-disjoint split is confirmed at roughly the Phase 2 pilot level (55.5/56.7/56.0 with 6k train on the old split).

### Learned halting arms

| Condition | Split | Acc raw | Non-coinc | Mixture | mean t* (mean k) | under / exact / over halt | E[t] | Halt entropy (nats) | Loops saved vs 16 | No-cache / KV FLOPs |
|---|---|---:|---:|---:|---|---|---:|---:|---:|---:|
| halt_ponder_b0 | IID | 51.6% | 41.6% | 51.6% | 1.01 (4.48) | 87.2 / 12.6 / 0.2% | 1.01 | 0.00 | 93.7% | 1.281e6 / 1.182e6 |
| halt_ponder_b0 | OOD_MID | 49.6% | 40.9% | 49.6% | 1.06 (10.50) | 100 / 0 / 0% | 1.06 | 0.02 | 93.4% | 1.845e6 / 1.707e6 |
| halt_ponder_b0 | OOD_LONG | 39.8% | 33.1% | 39.8% | 1.02 (14.50) | 100 / 0 / 0% | 1.02 | 0.01 | 93.7% | 2.125e6 / 1.962e6 |
| halt_ponder_b01 | IID | 54.2% | 46.1% | 54.2% | 1.00 (4.48) | 87.4 / 12.6 / 0% | 1.00 | 0.00 | 93.8% | 1.265e6 / 1.166e6 |
| halt_ponder_b01 | OOD_MID | 44.8% | 36.2% | 44.6% | 1.00 (10.50) | 100 / 0 / 0% | 1.00 | 0.00 | 93.8% | 1.757e6 / 1.619e6 |
| halt_ponder_b01 | OOD_LONG | 33.0% | 26.4% | 33.0% | 1.00 (14.50) | 100 / 0 / 0% | 1.00 | 0.00 | 93.8% | 2.095e6 / 1.931e6 |
| halt_ponder_aux_b0 | IID | 57.6% | 56.5% | 57.2% | 9.83 (4.48) | 5.2 / 7.0 / 87.8% | 9.58 | 1.64 | 38.6% | 1.149e7 / 1.139e7 |
| halt_ponder_aux_b0 | OOD_MID | 61.0% | 42.0% | 60.6% | 8.44 (10.50) | 77.8 / 7.4 / 14.8% | 8.30 | 1.67 | 47.3% | 1.378e7 / 1.364e7 |
| halt_ponder_aux_b0 | OOD_LONG | 57.2% | 34.3% | 57.8% | 8.00 (14.50) | 95.8 / 0.6 / 3.6% | 7.89 | 1.60 | 50.0% | 1.556e7 / 1.540e7 |
| halt_bce_lh2 | IID | 37.0% | 37.0% | — | **4.48** (4.48) | **0 / 100 / 0%** | 4.50 | 0.02 | 72.0% | 5.693e6 / 5.594e6 |
| halt_bce_lh2 | OOD_MID | 32.4% | 28.8% | — | 8.24 (10.50) | 88.0 / 7.4 / 4.6% | 8.44 | 0.29 | 48.5% | 1.338e7 / 1.324e7 |
| halt_bce_lh2 | OOD_LONG | 34.2% | 23.6% | — | 7.00 (14.50) | 100 / 0 / 0% | 7.02 | 0.06 | 56.2% | 1.364e7 / 1.348e7 |

Other per-k evidence:
- `halt_bce_lh2` exact-halt = **1.000 for every IID k=1..8** (mean t* = k exactly: 1,2,3,4,5,6,7,8); IID accuracy by k: 20.6 / 27.0 / 39.7 / 49.2 / 33.9 / 40.3 / 48.4 / 37.1%. OOD halting under-extrapolates: mean t* by k = 8.74, 8.71, 8.41, 7.10 (OOD_MID k=9..12) and 7.00 for every k=13..16; exact-halt 0–30% (only k=9 partial 30%). OOD accuracy flat ~30–35%, non-coincident 24–29%.
- `halt_ponder_aux_b0` mean t* IID ≈ 9.0–10.8 across k=1..8 (over-halts most examples; k=1 t*=9.0), IID accuracy by k 42.9 / 71.4 / 55.6 / 55.6 / 54.8 / 61.3 / 62.9 / 56.5%; OOD non-coincident by k 47.1 / 48.1 / 32.7 / 38.8% (MID) and 37.2 / 33.3 / 31.0 / 35.7% (LONG), with raw 52–66% inflated by under-halt cycle coincidence (95.8% under-halt on OOD_LONG).
- `halt_ponder_b0/b01` collapse to t*≈1 for every k (IID exact halt only 12.6% = k=1 examples; OOD exact 0%).
- Loop-target accuracy (IID, argmax z_t vs x_{min(t,k)}): `halt_ponder_aux_b0` 0.302 (t=1), 0.478 (t=2), 0.546 (t=3), 0.586 (t=4), 0.576 (t=8), 0.580 (t=16); oracle-horizon-at-k accuracy 0.534, final t=16 0.580. `halt_bce_lh2`: 0.274 (t=1), 0.316 (t=2), 0.370 (t=4), 0.404 (t=8), 0.384 (t=16); oracle-horizon-at-k 0.370, final t=16 0.384. `halt_ponder_b0/b01` never train intermediate loops (loop-target accuracy decays 0.416→0.198 and 0.414→0.192; final t=16 0.19). Baseline aux loop accuracy ~0.58–0.59 around k (by construction).

### Per-run timing (pilot, pre-optimization code for halting)

| Run | Train s | Eval s | Wall s | Final loss |
|---|---:|---:|---:|---:|
| looped_adaptive_aux__s0 | 77.3 | 4.8 | 82.1 | 1.6734 (final CE 0.736, aux CE 0.937) |
| halt_ponder_b0__s0 | 164.6 | 0.4 | 165.0 | 0.9963 (mix CE 0.9963) |
| halt_ponder_b01__s0 | 160.9 | 0.4 | 161.3 | 1.1410 (mix CE 1.0410 + 0.1·E[t]=0.10) |
| halt_bce_lh2__s0 | 162.8 | 0.4 | 163.2 | 1.5162 (loop CE 1.5151 + 2·halt BCE 0.0005) |
| halt_ponder_aux_b0__s0 | 152.3 | 0.4 | 152.7 | 1.5894 (mix CE 0.7275 + loop CE 0.8619) |

Data 0.1–0.2 s; summary <0.1 s per invocation. Halting T=16 training is ~2× the 8-loop direct baseline cost per epoch at equal train size.

---

## 4. Diagnosis / problems found

1. **Ponder-style mixture loss without prior/halt supervision (no aux) collapses to ~1 loop.** With loss = CE(mixture, y) + β·E[t] and no halting labels or aux iterate supervision, the simplest way to reduce mixture CE is to put almost all halting mass on loop 1 (`halt_ponder_b0`: E[t]=1.01, t*=1.01 IID, t*=1.00–1.06 OOD, entropy ~0; exact halt only 12.6% = k=1). β=0.1 pushes even harder to 1 loop and slightly reduces accuracy. Hazard logits saturate in the "halt now" direction; loop 1 readout alone is trained directly on final answers and reaches 51.6–54.2% IID. This is a scheme limitation of the specified PonderNet loss (no geometric-prior KL, no halt supervision).
2. **Aux loop supervision prevents Ponder collapse but does not produce sharp k-conditioned halting.** `halt_ponder_aux_b0` (added as a focused follow-up after diagnosing (1)) learns real iterates (loop-target accuracy ~0.58 from t≥4) and gets IID hard/mixture accuracy 57.6/57.2% (non-coincident 56.5%), close to the clean oracle baseline 58.4%, but its halting distribution is broad (H≈1.64 nats) and badly calibrated: over-halts on IID (mean t*=9.83 vs mean k=4.48; exact 7.0%, over 87.8%, saved only 38.6% loops) and under-halts on OOD (mean t*=8.44/8.00 vs mean k=10.5/14.5; exact 7.4%/0.6%). Raw OOD accuracy 61.0/57.2% is cycle-coincidence-inflated by early halting (non-coincident only 42.0/34.3%); loop 1 is the weakest readout (0.30). β was not re-swept with aux; β>0 would push exits earlier on this already over-halting IID distribution and under-halting OOD distribution, so not an obvious fix.
3. **Halt-BCE learns exact halting on the training horizon but not horizon extrapolation, and its answer computation is weak.** `halt_bce_lh2` achieves 100% exact-halt on IID k=1..8 (t*=k for every example; halt BCE→0.0005), but for OOD k=9..16 the halt head saturates at ~7–8 loops (exact 0–30%, under-halt 88–100%): the halting head does not learn unary-STEP counting beyond the k range seen in training. Its answer accuracy at the halted step is only 37.0% IID (oracle-horizon 0.370) vs clean baseline 58.4%. The loop-wise hold-target CE over all 16 loops + halt BCE (loop CE 1.515 at epoch 40) learns iterates more weakly than adaptive_aux (which trains only active loops up to k with final+aux CE): forcing small-k examples to hold x_k through loops up to 16 and sharing the readout across 16 supervised steps appears to hurt iterative computation; the halting objective also competes for shared block/readout capacity.
4. **No piloted halting arm beats the clean oracle-horizon baseline on genuine accuracy.** Best IID hard accuracy is `halt_ponder_aux_b0` 57.6% raw / 56.5% non-coincident vs baseline 58.4%; OOD non-coincident 42.0/34.3% vs baseline 57.2/55.6%; `halt_bce_lh2` is far below (37.0% IID). Halting/cost savings are real (PonderNet collapse saves 94% loops; BCE 72% IID; ponder_aux 39% IID) but at accuracy cost, and Ponder raw OOD accuracy at early halting is inflated by cycle coincidence.
5. **Runtime:** halting arms cost ~2.5× the clean 8-loop direct baseline per seed at equal train size (T_max=16 loops × per-loop readouts/heads). Pilot hit its ~10–12 min target only because it used 3 halting arms at 6k train, then one 2.6 min follow-up. After the pilot, `forward_loops` was vectorized (stack residual states then apply ln_f/head/halt_head once; numerically equivalent — unit-tested and benchmarked 3.45–3.54 s/epoch at 6k vs ~4.0–4.1 s before, with identical loss to 4 decimals). Pilot timings above are from the pre-optimization code; official estimates below use the optimized code (measured 7.89 s/epoch at 12k, 1 epoch).
6. **Single seed only:** all pilot numbers are descriptive; no multi-seed variance estimates yet. Clean baseline uses same seed as halting arms (paired init); evaluation splits 500/split (IID 63×4 + 62×4 per k, OOD 125/k).
7. **Untested arms:** `halt_ponder_aux` with β>0, `halt_bce_lh1`, `halt_bce_aux_lh2` (final_ce_weight=1.0), and `halt_ponder` with other β values (0.02, 0.05) are implemented/tested but were not piloted due to time budget.

---

## 5. Recommended official config at pilot time (historically proposed; superseded by approved 7-condition config and completed official run — see `OFFICIAL_NOTES.md`)

Historical pilot proposal: 8 conditions × 3 seeds `[0,1,2]` = 24 runs; 12,000 clean train, 2,000 eval each split; 40 direct / 20 CoT epochs; same model/hyperparams; seeds offset 8 for all latent/halting arms (paired init), std_c_r8 offset 18, cot_l2 offset 42. The approved official config dropped `halt_ponder_b0` (7 conditions × 3 = 21 runs).

| Condition | Role | Est. training s/seed at 12k | Est. eval s/seed |
|---|---|---:|---:|
| looped_adaptive_aux | clean oracle-horizon + aux reference | 97 | 10 |
| looped_adaptive | oracle plain | 95 | 9 |
| looped_r8 | fixed-R looped baseline | 117 | 5.7 |
| std_c_r8 | compute-matched untied standard | 132 | 2.5 |
| cot_l2 | practical CoT baseline | 35 | 5.7 |
| halt_ponder_b0 | Ponder-style mixture loss (β=0, no aux; no prior/halt labels) — collapse/failure reference (pilot-only) | 300 | 1.6 |
| halt_ponder_aux_b0 | Ponder-style mixture + aux (best Ponder-style arm; non-sharp halting) | 300 | 1.6 |
| halt_bce_lh2 | Halt-BCE λh=2 (exact IID halting, weak answer accuracy) | 300 | 1.6 |
| **total per seed** | | **1376 s (22.9 min)** | **~38 s** |

- **Estimated runtime (CPU, optimized halting readout): ~70–72 min** (3 × 1376 s = 68.9 min training + 1.9 min eval + data/summary), i.e. **~1.6× the 45 min target**. The 24-run target assumed Phase-2-like timings, but T_max=16 halting training is ~5 min/seed per halting arm (vs ~1.6–2.2 min for direct baselines), so 3 halting arms × 3 seeds add ~45 min training on their own over 5 baselines (~24 min).
- **Budget options if <=45 min is a hard cap:**
  - **7 conditions, ~56 min CPU:** drop `halt_ponder_b0` (canonical Ponder collapse remains a single-seed pilot result); keeps 5 baselines + 2 halting arms (`halt_ponder_aux_b0`, `halt_bce_lh2`).
  - **5 conditions, ~43 min CPU:** keep `looped_adaptive_aux`, `looped_adaptive`, `cot_l2`, `halt_ponder_aux_b0`, `halt_bce_lh2` and drop `std_c_r8` + `looped_r8` (loses the compute-matched untied standard and fixed-R looped baseline on the clean split).
  - Keeping `std_c_r8` but dropping `looped_r8` (6 conditions: 5 baselines minus looped_r8 + 2 halting): ~48–50 min.
  - Reducing halting epochs to 30 or seeds to 2 would save ~10–15 min but is not recommended without a principled calibration (pilot loss curves still decreasing at epoch 40) and breaks the 3-seed requirement.
- **Recommendation (post-pilot decision):** the lead approved the 7-condition version (~56–62 min CPU): all 5 required clean baselines + both halting schemes (`halt_ponder_aux_b0`, `halt_bce_lh2`), dropping `halt_ponder_b0` (its 1-loop collapse remains a single-seed pilot-only result). `phase3/configs/official.json` was updated to this 7-condition × 3-seed = 21-run configuration before the official launch; no diagnostics are included in the official run. See `OFFICIAL_NOTES.md` for official results.
- **Framing for the paper (pilot-time reading; see `OFFICIAL_NOTES.md` for official numbers):** on the clean table-disjoint benchmark, oracle-horizon adaptive loops + aux remain the strongest latent arms (~58% IID / ~56% OOD_LONG pilot; official clean run in `OFFICIAL_NOTES.md`); explicit-k learned halting (a) learns exact in-distribution halting from prompt k under Halt-BCE in this parameterization (100% exact IID pilot; 99.8% mean official) but fails to generalize the halt horizon to k>8 and yields weak answer accuracy, and (b) Ponder-style mixture loss without prior/halt supervision collapses to 1 loop without aux (pilot-only single seed); with aux it improves IID accuracy but halts too broadly/late on IID and too early on OOD. Neither halting scheme dominates oracle-horizon latent loops across accuracy/cost/OOD; halting saves loops (especially Ponder collapse and BCE IID) but at accuracy cost, and halting OOD raw accuracy is inflated by cycle coincidence.
