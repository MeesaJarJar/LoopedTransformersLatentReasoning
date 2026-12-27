# Phase 2 Pilot-Retry Notes — Adaptive-k Loops and Latent Auxiliary Supervision

**Command:** `D:\python312\python.exe -m phase2.experiments.run_experiment --config phase2/configs/pilot_retry.json` (run from `D:\repos\NovelAI\looped-latent-poc`)  
**Artifacts:** `results/phase2/iteration/pilot_retry/` (3 checkpoints, 3 condition JSON+NPZ, data splits, `diagnostics/<condition>/`, `summary.json/.md`, CSVs, `run_meta.json`, `run_timings.json`, `run.log`)  
**Device:** `auto` → **CPU** (`CUDA free memory 2.52 GiB < threshold 8.00 GiB`; GPU was at 100% utilization by other processes)  
**Wall time:** **197.9 s = 3.3 min** (target ≤ 6–8 min met)  
**Tests:** `D:\python312\python.exe -m pytest phase2/tests -q` → **52 passed** (38 prior + 14 new/extended)  
**Official 3-seed run:** **not run**. `results/phase2/iteration/pilot/` and all Phase 1 / other-agent files are untouched.

---

## 1. Exact protocols

Shared with pilot: m=6 iterated finite function, domain/values 0..5, same prompt/vocab, data seed 20261226, train 6000 (k uniform 1..8), eval 2000 each IID (k 1..8) / OOD_MID (k 9..12) / OOD_LONG (k 13..16), zero-overlap splits; d_model 64, 4 heads, d_ff 128, dropout 0, tie-free head, fixed sinusoidal positional + loop-step encodings with **`loop_enc_scale=0.1`**; AdamW lr 2e-3, wd 0.01, warmup 5% + cosine to 5%, clip 1.0, batch 128, 40 direct epochs, 1 seed index 0. **All three new conditions use `seed_offset=8`, i.e. run seed 20261234, identical to pilot `looped_r8__s0`** (same data order, same initial weights). All use 40,000-parameter looped models (only `spec.n_layers=8` as nominal horizon; looped forward accepts arbitrary t ≥ 1).

1. **`looped_adaptive` (oracle-horizon latent loops, no aux)**
   - One shared block. Each training example runs exactly `k` loops via the per-row `n_steps=k` tensor (rows stop after their k-th loop; verified equivalent to individual forwards at k).
   - Direct final-VALUE loss only, at loop `k`, against `VALUE(f^k(s))`; no intermediate supervisision or readouts.
   - Headline evaluation: **t=k per example** (`generate_direct(n_steps=[k_i])`) on IID, OOD_MID, OOD_LONG (OOD runs 9–12 or 13–16 loops at test time; loop-step sinusoids are defined for arbitrary t; max t=16).
   - Also fixed-t early-exit sweep `t=1..16` on all splits with raw + non-coincident + both cost kinds.

2. **`looped_r8_aux` (fixed R=8 + latent process supervision)**
   - Fixed 8 loops per example. At every loop `t=1..8`, the shared readout (`ln_f + head`, same weights as final) is applied to the QUERY/last-token residual state after loop `t` and predicts `VALUE(x_{min(t,k)})`: the true intermediate iterate `x_t` for `t<k`, holding `x_k` for `t>=k`.
   - Per-example auxiliary loss = `(1/8) * sum_{t=1..8} CE_t`; batch aux loss = mean over examples. Batch final loss = `CE_final(t=8)` on the final-VALUE target (last real token). **Total = `CE_final + 1.0 * aux`** (`λ=1.0` exactly).
   - Inference: only the final loop's answer is emitted; no aux readouts at test time. Headline at `t=8` on all splits; loop sweep `t=1..8`.

3. **`looped_adaptive_aux` (adaptive loops + aux)**
   - Each example runs exactly `k` loops. Aux readout after every executed loop `t=1..k` predicts `VALUE(x_t)`.
   - Per-example aux loss = `(1/k) * sum_{t=1..k} CE_t`; batch aux = mean over examples. **Total = `CE_final(t=k) + 1.0 * aux`**.
   - Headline at `t=k` on all splits; fixed-t sweep `t=1..16` on all splits.

Loss implementation: `phase2.core.train.looped_aux_loss`; training dispatches on `training_mode` / `aux` / `adaptive` in `train_model`. Rows are right-padded; all losses use only each row's last real token (QUERY position), with padding masked. Fixed-t sweep for `looped_r8_aux` uses `loop_sweep=[1..8]`; adaptive variants use `loop_sweep=[1..16]`. Because adaptive headlines use `t=k` per example, `t >= k` always and there are **zero cycle-coincident examples**: raw accuracy = non-coincident accuracy for those rows.

### Runtime (CPU, auto-selected)

| Run | Train s | Eval s | Wall s | Final loss |
|---|---:|---:|---:|---:|
| looped_adaptive__s0 | 47.4 | 9.0 | 57.7 | 0.9691 (direct only) |
| looped_r8_aux__s0 | 76.2 | 2.5 | 78.7 | 1.9406 total (final CE 0.8835, aux CE 1.0571) |
| looped_adaptive_aux__s0 | 48.3 | 10.0 | 58.5 | 1.8514 total (final CE 0.8245, aux CE 1.0270) |
| data | — | — | 0.2 | — |
| diagnostics (3 targets) | — | — | 2.6 | 0.84 + 1.00 + 0.75 s |
| summary | — | — | 0.1 | — |
| **total** | | | **197.9 s (3.3 min)** | |

Aux training costs ~60% more than adaptive-only at fixed R=8 (76.2 vs 47.4 s) because 8 readouts are computed; adaptive-aux (48.3 s) is about as fast as adaptive-only.

---

## 2. Headline accuracy (raw = non-coincident where applicable)

Pilot baselines (from `results/phase2/iteration/pilot/`, same data/seed, one seed) are included for comparison.

| Condition | Headline t | Params | IID | IID non-coinc | OOD_MID | OOD_MID non-coinc | OOD_LONG | OOD_LONG non-coinc |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **looped_adaptive_aux** | **k** | 40,000 | **55.5%** | **55.5%** | **56.7%** | **56.7%** | **56.0%** | **56.0%** |
| looped_adaptive | k | 40,000 | 51.0% | 51.0% | 51.1% | 51.1% | 45.1% | 45.1% |
| looped_r8_aux | 8 | 40,000 | 55.2% | 55.2% | 49.7% | 32.1% | 42.6% | 24.8% |
| *pilot* looped_r8 | 8 | 40,000 | 51.3% | 51.3% | 50.6% | 29.1% | 55.0% | 34.7% |
| *pilot* std_c_r8 | 8 | 274,304 | 47.1% | 47.1% | 50.4% | 25.0% | 50.1% | 24.0% |
| *pilot* std_p (1 block) | 1 | 40,000 | 51.3% | 43.1% | 52.9% | 45.8% | 43.5% | 36.2% |
| *pilot* cot_l2 | T=8 | 73,472 | 98.0% (trace exact 100%) | — | 54.5% | — | 45.8% | — |

**Reading:** `looped_adaptive_aux` is the clear best latent variant: 55.5% IID, 56.7% OOD_MID, 56.0% OOD_LONG with **exactly k loops at test time** (k=13–16 on OOD_LONG). These are genuine non-coincident final answers — well above 1/6 = 16.7% chance and above adaptive-only by +4.5 / +5.6 / +10.9 pp (IID / OOD_MID / OOD_LONG). It is still partial (≈56%, not mastered; final CE 0.82, ~44% errors), so the honest framing is *partial latent pointer chasing with genuine length extrapolation*, not solved. `looped_adaptive` alone already reaches 45.1% on OOD_LONG at k=13–16 versus fixed-R8 non-coincident 34.7% (pilot) / 24.8% (aux). `looped_r8_aux` improves IID (55.2% vs pilot 51.3%) but cannot genuinely solve k>8: its OOD_LONG raw 42.6% is inflated by cycle coincidence (non-coincident 24.8%, below pilot looped_r8's 34.7% point estimate; both are weak single-seed estimates). Note pilot looped_r8's raw 55.0% OOD_LONG at t=8 was mostly cycle coincidence (34.7% non-coincident).

### Accuracy by k (headline, raw = non-coincident for adaptive; raw/non-coinc for r8_aux)

IID (k=1..8):

| Condition | k=1 | k=2 | k=3 | k=4 | k=5 | k=6 | k=7 | k=8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| looped_adaptive (t=k) | 40.8 | 46.0 | 53.6 | 55.2 | 51.6 | 52.8 | 53.2 | 54.8 |
| looped_r8_aux (t=8, non-coinc = raw) | 41.6 | 53.2 | 54.0 | 60.0 | 60.8 | 56.0 | 55.2 | 61.2 |
| looped_adaptive_aux (t=k) | 43.6 | 50.4 | 54.0 | 63.2 | 56.8 | 56.4 | 60.8 | 59.2 |

OOD_MID (k=9..12, raw / non-coincident):

| Condition | k=9 | k=10 | k=11 | k=12 |
|---|---:|---:|---:|---:|
| looped_adaptive (t=k) | 50.8 / 50.8 | 53.0 / 53.0 | 52.0 / 52.0 | 48.8 / 48.8 |
| looped_r8_aux (t=8) | 55.6 / 35.4 | 53.6 / 29.6 | 46.2 / 31.8 | 43.4 / 26.4 |
| looped_adaptive_aux (t=k) | 56.4 / 56.4 | 60.4 / 60.4 | 52.2 / 52.2 | 57.8 / 57.8 |

OOD_LONG (k=13..16, raw / non-coincident):

| Condition | k=13 | k=14 | k=15 | k=16 |
|---|---:|---:|---:|---:|
| looped_adaptive (t=k) | 48.2 / 48.2 | 43.0 / 43.0 | 45.8 / 45.8 | 43.4 / 43.4 |
| looped_r8_aux (t=8) | 43.8 / 23.6 | 39.8 / 20.8 | 43.0 / 24.5 | 44.0 / 30.5 |
| looped_adaptive_aux (t=k) | 57.4 / 57.4 | 54.2 / 54.2 | 56.0 / 56.0 | 56.2 / 56.2 |

Accuracy is remarkably flat across k=9..16 (~55–60% for adaptive_aux), i.e. running 13–16 loops at test time does not degrade beyond the k≤8 level. k=1 is weaker (~41–44%) because only 1/8 of training examples have k=1.

### Fixed-t loop / early-exit sweep (raw / non-coincident, %)

`looped_adaptive_aux` (trained adaptively; fixed t applies t loops to every example):

| t | IID raw | IID adj | OOD_MID raw | OOD_MID adj | OOD_LONG raw | OOD_LONG adj |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 42.2 | 33.2 | 38.3 | 28.2 | 34.4 | 24.0 |
| 2 | 55.3 | 43.8 | 55.5 | 39.1 | 53.3 | 35.5 |
| 4 | 56.6 | 48.4 | 59.4 | 32.4 | 58.0 | 29.5 |
| 8 | 56.2 | 56.2 | 58.0 | 30.9 | 57.8 | 30.8 |
| 12 | 54.5 | 54.5 | 56.5 | 56.5 | 57.0 | 30.0 |
| 16 | 53.3 | 53.3 | 55.1 | 55.1 | 55.6 | 55.6 |

`looped_adaptive` fixed-t: IID adj 34.1 (t=1), 43.2 (t=4), 49.9 (t=8), 46.9 (t=12), **44.2 (t=16)**; OOD_LONG adj 27.4 (t=4), 26.3 (t=8), 26.0 (t=12), **43.4 (t=16)**. It degrades gently with extra loops but reaches 43–44% at t=16 even for k≥13.
`looped_r8_aux` fixed-t (1..8): IID raw/adj 43.0/37.5 (t=1), 53.5/45.3 (t=4), 55.1/53.2 (t=7), 55.2/55.2 (t=8); OOD_LONG raw/adj 28.1/25.6 (t=1), 40.9/23.4 (t=4), 42.9/23.8 (t=7), 42.6/24.8 (t=8).

Full tables: `results/phase2/iteration/pilot_retry/summary.md`, `direct_metrics.csv`, `direct_by_k.csv`.

---

## 3. Auxiliary-loss / full-trace implications

- Training loss trajectories (final epoch): `looped_adaptive` direct CE 0.9691; `looped_r8_aux` final CE 0.8835 and aux CE 1.0571 (total 1.9406); `looped_adaptive_aux` final CE 0.8245 and aux CE 1.0270 (total 1.8514). Compare pilot `looped_r8` final CE 0.8864. So aux supervision lowers final CE most in the adaptive variant (0.969 → 0.824), and lifts IID/OOD top-1 substantially.
- **Latent states track iterates much better with aux** (diagnostics, IID eval pool, restricted to k≥t):

| t | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| logit lens: looped_adaptive | 35.4 | 45.0 | 50.9 | 54.2 | 53.2 | 54.1 | 52.6 | 54.8 |
| logit lens: looped_r8_aux | 34.2 | 48.3 | 54.8 | 57.0 | 56.9 | 58.5 | 54.8 | 61.2 |
| logit lens: looped_adaptive_aux | **43.4** | **51.4** | **56.9** | **60.5** | **58.1** | **58.8** | **58.4** | **59.2** |
| probe test: looped_adaptive | 33.7 | 43.7 | 49.9 | 50.5 | 50.7 | 51.3 | 52.9 | 52.2 |
| probe test: looped_r8_aux | 34.1 | 44.5 | 54.9 | 58.2 | 52.4 | 54.9 | 55.7 | 53.6 |
| probe test: looped_adaptive_aux | **44.6** | **47.2** | **53.8** | **57.9** | **55.9** | **58.8** | **54.3** | **50.7** |

  Compare pilot looped_r8 logit lens 29.3→57.2% and probe 30.4→49.3%. Aux raises early-loop decoding (t=1: 43.4% vs 35.4% adaptive-only; t=2: 51.4% vs 45.0%) — the loop states actually carry intermediate iterates. Full-chain correctness is not evaluated for direct models by design (only final VALUE is supervised at inference); aux targets are training-only and are not emitted at test time.
- Attention lookup alignment (mean head, chance 16.7%) remains modest: looped_adaptive 23.4–29.7%; looped_r8_aux 12.5–25.0%; looped_adaptive_aux 10.9–23.4% (per-loop tables in the aggregate JSONs). Table-position attention mass is high at t=1 (0.71–0.93) and declines to 0.50–0.66 by t=8. So top-1 answer accuracy (~56%) is higher than single-head argmax table lookup (~15–30%): the model partially integrates table information across heads/loops rather than a clean one-step attention lookup.

---

## 4. Costs (analytic matmul FLOPs; no-cache actual / KV-cache hypothetical)

| Condition | Headline | Split | Mean trace/loop depth | No-cache FLOPs | KV-cache FLOPs* |
|---|---|---|---:|---:|---:|
| looped_adaptive | t=k | IID | mean k=4.5 | 5.680e6 | 5.581e6 |
| looped_adaptive | t=k | OOD_MID | mean k=10.5 | 1.709e7 | 1.695e7 |
| looped_adaptive | t=k | OOD_LONG | mean k=14.5 | 2.806e7 | 2.790e7 |
| looped_adaptive_aux | t=k | IID | mean k=4.5 | 5.680e6 | 5.581e6 |
| looped_adaptive_aux | t=k | OOD_MID | mean k=10.5 | 1.709e7 | 1.695e7 |
| looped_adaptive_aux | t=k | OOD_LONG | mean k=14.5 | 2.806e7 | 2.790e7 |
| looped_r8_aux | t=8 | IID | 8 | 9.325e6 | 9.225e6 |
| looped_r8_aux | t=8 | OOD_MID | 8 | 1.298e7 | 1.284e7 |
| looped_r8_aux | t=8 | OOD_LONG | 8 | 1.550e7 | 1.534e7 |

\* KV-cache numbers are optimistic analytic hypotheticals, not implemented runtime. Costs for adaptive variants are averaged over each example's exact realized loop count `k` (prompt length 12+k also grows with k). Adaptive test-time compute scales with k: ~0.61x fixed-R8 on IID but ~1.81x on OOD_LONG. For context, pilot `cot_l2` IID T=8 was 1.644e7 no-cache / 2.978e6 KV at 98.0% final accuracy (100% trace exact), and 1.347e7 / 4.178e6 on OOD_LONG at 45.8% (trace prefix exact 32.3%). So adaptive_aux (~56% at 5.68e6 no-cache IID) is cheaper than cot_l2 T=8 in no-cache terms and much cheaper than cot_l2 at matched accuracy? (Not matched: cot_l2 reaches 98% IID.) Under hypothetical KV caching, cot_l2 T=8 (2.98e6) is cheaper than adaptive_aux (5.58e6) because adaptive runs more sequential loops. Same caveats as before: matmul counts only, no cached runtime implemented.

Other loop-sweep costs are in `direct_metrics.csv` (both cost kinds per row; e.g. adaptive_aux at fixed t=16 IID ≈ 1.55e7 vs 5.68e6 adaptive).

---

## 5. Diagnostics viability and checkpoint/report hook

- Multi-target diagnostics ran automatically for all three new checkpoints in the same pilot command (2.6 s total, 0.75–1.00 s each), writing:
  - `diagnostics/looped_adaptive/{aggregate,examples}.json`
  - `diagnostics/looped_r8_aux/{aggregate,examples}.json`
  - `diagnostics/looped_adaptive_aux/{aggregate,examples}.json`
- `aggregate.json` includes `variant_info` (arch, training_mode, eval_mode, aux, adaptive flag) and `saved_evaluation_reference` (uses adaptive headline at `t=k` when applicable). Selection: 16 examples each (14 IID covering k=1..8, 1 ood_mid k=12, 1 ood_long k=16; 11 cycle types). PCA EVR: adaptive 0.336/0.176, r8_aux 0.288/0.239, adaptive_aux 0.303/0.255. All aggregate/example fields validated (hidden vectors finite, attention rows sum to 1, probes run for t=1..8, alignments in [0,1]).
- Caveat: for adaptive-k models, selected-example loop entries with `t > k` are off-protocol extrapolation (the model would stop at k); logit-lens and probes restricted to `k >= t` are on-protocol (exactly the executed loops). This is recorded in the aggregate protocol and `variant_info`.
- **Report hook:** config `diagnostics` accepts `targets: [{"condition": ..., "seed_index": ...}, ...]` (or `conditions: [...]`), writing `diagnostics/<condition>/` when multiple targets are configured; single-target configs keep the old `diagnostics/aggregate.json` paths. Standalone CLI:
  `D:\python312\python.exe -m phase2.experiments.diagnostics --config phase2/configs/pilot_retry.json --output-dir results/phase2/iteration/pilot_retry --device cpu --condition looped_adaptive_aux --output-subdir looped_adaptive_aux_recheck`
  `summary.json/.md` and `run_meta.json` aggregate all diagnostic targets. Tests cover config resolution, multi-target end-to-end output, and the standalone hook.

---

## 6. Recommendation for the official full run

**Does a variant clearly learn?** Yes, partially: `looped_adaptive_aux` reaches **55.5% IID, 56.7% OOD_MID, 56.0% OOD_LONG at t=k** (all genuine/non-coincident; chance 16.7%), with flat accuracy across k=9..16 (54.2–57.4% per k) and strong aux/logit-lens loop-state tracking. It clearly beats adaptive-only on OOD_LONG (+10.9 pp) and beats pilot fixed-R baselines on genuine OOD_LONG non-coincident accuracy (34.7% looped_r8 / 24.0% std_c_r8 at t=8). It is **not** a solved task (~44% errors, final CE 0.82) and this is one seed, so the official run should be framed as *partial latent pointer chasing with genuine test-time loop-count generalisation*, not mastery.

**Proposed official config:** saved as `phase2/configs/full_proposed.json` (recommended replacement for `full.json`; existing `full.json` and its tests were left intact for approval). It keeps 3 seeds, 12,000 train, 40 direct / 20 CoT epochs, and 8 conditions (24 runs):

| Condition | Why kept | Est. train s/seed (12k) | Est. eval s/seed |
|---|---|---:|---:|
| looped_adaptive_aux | headline latent variant (best; partial solver) | 97 | 10.0 |
| looped_adaptive | ablation: aux contribution under adaptive loops | 95 | 9.0 |
| looped_r8_aux | ablation: adaptive horizon vs fixed R=8 with aux | 152 | 2.5 |
| looped_r8 | fixed-R reference (same seed offset 8) | 117 | 5.7 |
| std_c_r8 | compute-matched untied standard (274k params) | 132 | 2.5 |
| std_p | parameter-matched 1-block standard (40k; = std_c R1) | 26 | 0.1 |
| cot_l1 | small CoT baseline (40k params) | 22 | 6.0 |
| cot_l2 | practical CoT baseline (73k params) | 35 | 5.7 |
| **per seed** | | **676 s (11.3 min)** | **41.5 s** |

- **Estimated total runtime: ~36 min CPU** (3 × 676 s = 33.8 min training + 3 × 41.5 s = 2.1 min eval + ~0.2 min data/diagnostics(4 targets)/summary), comfortably ≤ 45 min; 12k train scaling estimated from measured 6k→12k linear factors (pilot_retry 6k training × ~2 for adaptive variants; earlier 12k measurements for legacy conditions). CPU load could move this ±15–20%.
- **Dropped vs `full.json`, justified to stay within 45 min / focus the study:**
  - `hrt` (est. +7.4 min): exploratory; horizon randomisation is superseded by exact per-example adaptive k; never piloted.
  - `looped_r2`, `std_c_r2` (est. +4.3 and +2.1 min): low-horizon controls not central to the extrapolation question; pilot single-seed results remain available, `std_p` already provides a 1-block standard reference, and `looped_r8`/`std_c_r8` anchor fixed-R compute/parameter comparisons. If ~3–6 extra minutes are acceptable, adding them back brings the estimate to ~42 min, still ≤45; adding `hrt` would push to ~50 min (over budget).
- **Diagnostics targets in the proposal:** `looped_r8`, `looped_adaptive`, `looped_r8_aux`, `looped_adaptive_aux` (seed 0, 40 examples each) — hook tested; multi-target output goes to `diagnostics/<condition>/`.
- **Not run** (awaiting follow-up). Command once approved: `D:\python312\python.exe -m phase2.experiments.run_experiment --config phase2/configs/full_proposed.json` (after promoting it to `full.json` if desired).

---

## 7. Problems / risks / caveats

1. **Partial learning only:** adaptive_aux ~56% final accuracy; ~44% errors. One seed; multi-seed official run needed to quantify variance. Do not claim mastery or that looping beats CoT in accuracy (cot_l2 is 98% IID / 45.8% OOD_LONG raw, at higher FLOPs).
2. **Aux is training-only supervision:** inference emits only the final VALUE token; no trace. It changes training loss and loop representations, not test-time sequence format. Exact protocol: `CE_final + 1.0 * mean_t CE_aux`, with `x_{min(t,k)}` for fixed R=8 and `x_t` for adaptive.
3. **Fixed-R aux does not solve long-horizon OOD:** `looped_r8_aux` still cannot chase >8 steps; its OOD_LONG raw 42.6% is 17.8 pp cycle coincidence (non-coincident 24.8%). Report non-coincident metrics for any t<k claim (adaptive headlines avoid this by construction since t=k).
4. **Adaptive loop cost scales with k:** OOD_LONG costs 2.806e7 no-cache FLOPs (1.81× fixed-R8; 2.806e7 vs 1.550e7) while IID costs 0.61×; both cost kinds are stored per row. KV-cache numbers remain hypothetical.
5. **Attention alignment remains weak** (~11–30% vs 16.7% chance) even though logit-lens/probes reach ~59–60%; the mechanism is distributed across loops/heads, not a clean single-head table lookup.
6. **`looped_r8_aux` non-coincident OOD_LONG (24.8%) is below pilot looped_r8 (34.7%)** in this single seed, even though IID improved (55.2% vs 51.3%). Single-seed noise and heuristic differences; official 3-seed run will clarify.
7. **Full runtime estimate assumes CPU throughput similar to pilot**; auto device may select CUDA only if it passes memory ≥8 GiB, utilization ≤10%, and tiny speed check. If CPU is heavily loaded, wall time could rise.
