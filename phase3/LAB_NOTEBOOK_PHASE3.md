# Phase 3 Lab Notebook — Learned Halting, Real Costs, and Causal Monitoring

| Field | Record |
|---|---|
| Project | Looped-latent reasoning POC extension, Phase 3 (`D:\repos\NovelAI\looped-latent-poc`) |
| Dates | 2026-12-26 to 2026-12-27 (theory revision 2026-12-26; official and benchmark runs 2026-12-27 UTC) |
| Environment | Windows; Python 3.12.10; PyTorch 2.11.0+cu128; NumPy 2.4.6; RTX 4070 12 GiB shared; deterministic CPU auto policy; Playwright/Chromium/Plotly/MathJax atlas tooling |
| Epistemic status | Append-only research log synthesised from saved notes and artifacts. It is not a polished results section; failed pilots, audit corrections, and scope limits remain visible. |

## 1. Phase 3 objectives — approved Full Phase 3 scope

Phase 3 extended the atlas along seven linked workstreams: (1) **explicit-k learned halting** on pointer chasing, where learned hazards rather than an oracle loop count choose when to answer; (2) a **clean table-disjoint benchmark** removing the Phase 2 train/eval table reuse; (3) a real **KV-cached CoT decoder** and single-stream CPU latency measurement, reconciled against analytic FLOPs; (4) a **causal-monitoring toy** using latent-state patching, exhaustive CoT trace corruption, and a state-only probe baseline; (5) an exploratory **implicit-depth** task where the model must stop when a target value is first hit and report the step count; (6) a **theory addendum** on halting, KV equivalence, patching and clean splits; and (7) **atlas Part III** integration with exploratory latency and patching widgets. No forecasting or frontier-scale claim was in scope.

## 2. Chronological entries

### 2.1 Theory addendum

Seven items extended the Phase 2 atlas: one theorem, one lemma, five propositions (`P3-HALT-DIST`, `P3-HALT-THRESHOLD`, `P3-HAZARD-THRESHOLD`, `P3-TARGET-STOP`, `P3-KV-EQUIV`, `P3-PATCH`, `P3-CLEAN-SPLIT`). `check_phase3_theory.py` ran D01–D08 on 2026-12-26 (post-audit revision): **8/8 checks passed, 0 failed, 0 skipped**, under 1 s, covering exact rational halting/threshold identities, abstract patching iterations, small-map hitting times, and a tiny custom NumPy KV-cache logit check (max diff 1.75e-15). D01 also checked JSON/Markdown sync, the 4,458-token length against a 4,500 limit, and delimiter parity; it is not a LaTeX parser.

An independent mathematical audit led to corrections and a recheck PASS:

- **Two threshold rules:** added `P3-HAZARD-THRESHOLD` for the BCE-style rule (`t* = min{t : q_t >= theta}` on raw sigmoid hazards, fallback T), distinct from the Ponder cumulative-pmf rule (`tau = min{t : F_t >= theta}`). Example: `q=(0.3,0.3,0.3)`, `theta=0.5` gives hazard fallback 3 versus implied-pmf cumulative 2.
- **Caveats fixed:** `P3-HALT-DIST`'s linear expected-loop penalty is a stylised LP, not the nonlinear empirical Ponder objective, so no empirical β-monotonicity follows; multi-observation likelihoods use a shared-τ mixture of products unless each observation draws its own τ; `P3-TARGET-STOP` separates K=0 zero-loop termination from K≥1 and boundary hazards (K=1 is the allowed edge case); `P3-PATCH` assumes the transition condition for **every** state in the patch-reachable domain; multi-head notation and exact KV scope (untied decoder, fixed positions) were made explicit.
- **Clean-split claim narrowed:** the table-keyed memoriser bound is 1/6 only under conditional label uniformity given `(s,k)`; only k=2 non-uniformity is proved (self 11/36, others 5/36). The actual split is uniform-table + k-balanced, not conditionally label-balanced, so 1/6 is not exact chance for actual k≥2 rows. Universe counts (46,656 tables; 279,936K pairs) are not dataset sizes.

### 2.2 Halting pilot and pre-official audit

The clean split partitions 46,656 tables using pool seed 20270227 into **31,104 train-pool** and **15,552 eval-pool** IDs (pool SHA-256 prefixes `cefcbc6e…` / `d405eadc…`; full hashes in `data/split_meta.json`). Official data are 12,000 train (train-pool tables only) and 2,000 each IID/OOD_MID/OOD_LONG (eval-pool only), with zero train↔eval table overlap and zero prompt-key `(table_id,start,k)` overlap across all six pairs. Eval splits share the eval pool with disjoint k ranges; eval-eval table overlaps (236/227/221) are informational.

The pilot (`phase3/configs/pilot.json`) used 6,000 train and 500 per eval split on CPU: external ≈12.2 min; aggregated timing 724.4 s = **12.1 min**. Tests: **19 passed**. Clean `looped_adaptive_aux` reached **58.4 / 57.2 / 55.6%** (IID/OOD_MID/OOD_LONG, t=k), confirming learnability. Learned-halting findings:

- **Ponder without aux collapsed to ~1 loop.** `halt_ponder_b0`/`halt_ponder_b01` (β=0/0.10, no aux, no prior or halt labels) had t*≈1.0 on all splits; b0 scored 51.6/49.6/39.8% raw (41.6/40.9/33.1% non-coincident), exact halt 12.6% IID (the k=1 examples) and 0% OOD. A follow-up added `halt_ponder_aux_b0`.
- **Aux Ponder learned iterates, not calibrated halting.** `halt_ponder_aux_b0` averaged t*=9.83/8.44/8.00 versus k=4.50/10.50/14.50: 87.8% over-halt IID (exact 7.0%), 95.8% under-halt OOD_LONG (exact 0.6%). Raw/non-coincident accuracy was 57.6/56.5% IID, 61.0/42.0% OOD_MID, 57.2/34.3% OOD_LONG; loop-target readout reached ~0.58 from t≥4.
- **Halt-BCE learned exact IID timing but weak answers.** `halt_bce_lh2` (λ_h=2, hold-target CE over all 16 loops, no final CE weight) had 100% exact halt on every IID k=1..8, yet only 37.0% IID accuracy (37.0% non-coincident), 32.4/28.8% OOD_MID and 34.2/23.6% OOD_LONG; OOD t* saturated near 7–8. `oracleK` 100% is time-feature confounded (harness sanity check only); `fixed12` collapsed to constant `COUNT_2`.

**Pre-official audit and decision.** The auditor found 0 discrepancies. Config hygiene dropped `halt_ponder_b0` (collapse documented at single seed) and fixed **seven conditions × three seeds = 21 runs**: five clean baselines plus `halt_ponder_aux_b0` and `halt_bce_lh2`. The official config was fixed before launch.

### 2.3 Official clean-split and learned-halting run

Run 2026-12-27T03:24:41Z → 04:21:49Z, 21/21 first-try runs on CPU (GPU free 7.624 GiB < 8 threshold, 45% utilized). Runner **3,428.0 s = 57.13 min** (external 3,431.8 s; train 3,330.4 s, eval 93.4 s, overhead 4.2 s). Tests **19 passed**; Phase 2's 53 also passed. Seeds 0/1/2, 12k train, 40 direct / 20 CoT epochs, 17,295 CoT samples/epoch, effective CoT cutoffs `{0,1,2,4}` for k≤8. Base parameters 40,000 (73,472 `cot_l2`; 274,304 `std_c_r8`); halting head adds 4,161 → **44,161**.

Three-seed means ± SD, direct (raw = non-coincident for adaptive rows):

| Condition | IID | OOD_MID | OOD_LONG |
|---|---:|---:|---:|
| `looped_adaptive_aux` | **66.52 ± 1.81** | **63.97 ± 1.27** | **59.57 ± 2.24** |
| `looped_adaptive` | 59.13 ± 2.75 | 57.85 ± 3.09 | 54.90 ± 1.83 |
| `looped_r8` (t=8) | 59.45 ± 1.81 | 33.28 ± 1.92 nonc (60.67 raw) | 34.70 ± 3.13 nonc (56.75 raw) |
| `std_c_r8` (t=8) | 55.63 ± 0.99 | 32.89 ± 1.33 nonc (56.63 raw) | 34.85 ± 1.54 nonc (53.78 raw) |
| `cot_l2` T=8 | 93.00 ± 5.98 | 58.25 ± 1.65 | 46.73 ± 5.96 |
| `halt_ponder_aux_b0` | 74.27 ± 2.70 / 73.96 nonc | 66.85 ± 1.44 / 55.49 nonc | 63.87 ± 1.41 / 45.31 nonc |
| `halt_bce_lh2` | 43.82 ± 10.99 | 47.25 ± 11.14 / 29.93 nonc | 44.28 ± 8.76 / 24.95 nonc |

- **Auxiliary supervision still helped the oracle-horizon baseline:** +7.39 / +6.12 / +4.67 pp over adaptive-only. It remained partial (about 33% IID and 40% OOD_LONG errors).
- **Clean CoT was lower and more seed-variable than Phase 2:** T=8 IID trace prefix/full exact 97.1%, step 97.3%, trace length 3.50; OOD_MID prefix 63.8%, full 2.8%, step 76.8%, trace 4.74; OOD_LONG prefix 51.2%, full 0.0%, step 58.2%, trace 2.72 (early markers). T=16 OOD_LONG final was 48.08 ± 4.43%.
- **Ponder-aux learned no direct halting supervision.** Mean t*=9.69/9.83/9.42 versus k=4.50/10.50/14.50; over-halt 93.9% IID, under-halt 88.3% OOD_LONG; exact 3.9/10.1/3.2%; MAE 5.25/2.65/5.40; loops saved 39.4/38.6/41.1%. Mixture accuracy (all 16 loops, uncharged) was 74.30/66.83/63.87%. IID no-cache cost 1.157e7 FLOPs (~2.04× baseline).
- **Halt-BCE learned exact IID halting but not horizon extrapolation:** IID exact 99.8 ± 0.2%, t*=4.51 versus k=4.50, loops saved 71.8%, no-cache 5.733e6; OOD_MID/OOD_LONG t*=7.53/6.17 versus 10.50/14.50, under-halt 94.6%/99.9%, exact 3.5%/0.0%. IID accuracy SD was 10.99.
- **Costs are analytic as-if-hard-halted at t***; actual `forward_loops` executes all 16 loops, KV costs are hypothetical, and mixture accuracy is uncharged. Oracle-at-k and final-t16 scores are diagnostics, not policy accuracy.
- **Clean versus Phase 2 is not a one-factor causal test:** both train and eval pools changed. Deltas (clean − Phase 2): `looped_adaptive_aux` −2.70/+0.08/−1.52 pp (IID/MID/LONG); `looped_adaptive` −3.37/−4.70/−6.02; `cot_l2` T=8 −6.43/−4.18/−7.72; `looped_r8` IID −5.05, non-coincident OOD −1.40/−0.66; `std_c_r8` IID +0.88, non-coincident OOD +1.61/+2.03. Five looped/halting arms share offset 8 (paired init); `std_c_r8`/`cot_l2` are unpaired; n=3 is descriptive.

**Independent audit:** 0 blocking or numeric issues across 21/21 condition JSON/NPZ/checkpoints; 441 direct rows, 63 CoT rows, 18 halting rows, 96 by-k halting rows, 288 loop-target rows, and costs for all 36,000 held-out halting examples matched recomputation. Wording fixes were patched: Ponder arm is not canonical PonderNet; no direct halting supervision; BCE is one specific scheme, not a general impossibility result; two threshold rules; halting-cost caveat; oracle diagnostics; cycle coincidence at t*<k; clean split/pairing; pilot-only schema drift; clean CoT is 93.00%, not Phase 2's 99.43%. Rounding: BCE IID over-halt 0.15% displays as 0.2%, final-t16 46.95% as 47.0%.

### 2.4 Implicit-depth exploratory pilot

Task: follow a random m=6 orbit until target value g is first hit and output the step count. **Feasibility deviation:** unique first hit at K requires K+1 distinct states, so K≤5 for m=6; K=6 is impossible. K∈1..5 is used with 5 COUNT tokens and vocabulary 53; there is no k/length OOD, only unseen tables/prompts. Tables split 80/20 into pools 37,325/9,331; train 6,000 and IID 2,000 (balanced 1,200/400 per K), zero table/prompt overlap, prompt length 13 with no STEP/k token. Seven single-seed conditions (seed 20261226, 40 epochs, 41,542 params, T_max=12, CPU) ran in **446.0 s = 7.43 min** (+0.9 s re-evaluation); **8 tests** passed. No `std_c_r12` or CoT baseline was run.

The halting objective was a **simplified PonderNet-style** `CE(mixture, COUNT_K) + β·E[t]` (λ_12=1, zero-bias hazard head, no per-loop reconstruction, KL prior or exploration), not canonical PonderNet. `looped_halt` hard accuracy was **27.4–29.5%** versus 20% chance (β=0 28.1%, 0.02 29.5%, 0.05 27.7%, 0.10 27.4%); halts were at t*=1 for **98.45%** (1,969/2,000) at β=0 and **100%** for β≥0.02. The “exact/early” rates 20.0–20.1% / 79.8–80.0% merely classify those t*=1 halts into K=1 versus K>1. BCE fell back to T=12 on 100% of examples (acc 21.9%, mean hazard 0.228 at K vs 0.072 elsewhere); `fixed12` collapsed to constant `COUNT_2` (20.0%); `oracleK` 100% is time-feature-confounded (harness sanity check only). Partial accuracy came mostly from K=1 and K=5 shortcuts.

**Fix:** evaluation initially compared 0-based count indices with 1-based K; it was corrected and all metrics re-evaluated from saved checkpoints without retraining. `run.log` preserves pre-fix `[result]` lines marked stale. Audit corrections were prose-only: failure is scoped to this simplified objective, single seed, 6k train, 40 epochs, 41.5k params and K≤5; informal overfit checks were unsaved and not evidence of impossibility.

### 2.5 Real KV cache and quiet latency benchmark

A real preallocated per-layer KV cache was implemented for Phase 2 `cot_l2` and compared against the no-cache generator on all seeds/splits and budgets 0, 8, 16, 32, 64. **Parity:** 90,000 requested, 14 overflow-excluded at T=32/64 (dynamic context guard; strict guard makes T=64 impossible at max_seq_len 48), 89,986 compared, **89,985 exact greedy matches**; the single mismatch (seed 2, IID, T=0, example 184) is a diagnosed float32 near-tie (cached token 12/value 4 vs no-cache token 9/value 1; margins 2.384e-6 and 1.431e-6; max logit diff 2.384e-6; official prediction 1 matches no-cache), so tie-aware parity is 100%. Decision logits: 90/90 allclose and argmax-equal, max abs diff 1.24e-5. Official crosscheck 88,219/88,220; relaxed mirror 135/135. Verification took 461.5 s; **21 cost tests** passed.

Three benchmark runs were retained; the **quiet CPU rerun** is primary: 2026-12-27T04:32:14Z → 04:37:50Z, **336.0 s**, load 29.1→41.5→16.2→17.0%, n=200 (k-stratified, seed 0), 3 repeats CoT / 5 direct headline/sweep on the same subset. Run1/run2 (153.7 s/170.0 s, shared load, sweep n=50/3) remain robustness provenance. Timing is single-stream CPU, batch=1, torch threads=1. **Scope mismatch:** CoT timing is end-to-end decode + selection/bookkeeping; direct timing is forward-only on a prebuilt prompt tensor. Accuracy curves use official 3-seed full-split raw accuracy with seed-0 subset latency; subset accuracy is sanity-only.

- **Within-CoT caching:** at T≥2, measured speedup was **1.07–1.52×** versus analytic 2.80–7.98×; at T=0 caching was slower (**0.69–0.72×**). IID: T=8 2.761→1.854 ms (1.489×), T=16 2.686→1.896 ms (1.417×), T=0 0.553→0.769 ms (0.719×).
- **Matched raw validity (CoT measured vs direct forward):** at 50%, implemented cached ratios were **1.33–2.40×** (CoT more expensive; `looped_r8` 1.33/1.85/1.74× and `looped_adaptive_aux` 1.78/2.12/2.04× on IID/MID/LONG), no-cache 0.96–2.05×, analytic no-cache 0.92–2.02×, analytic optimistic-KV 0.87–1.69×. Cross-run range for `looped_r8` IID implemented was 1.33–2.16×. All nine pair×split cells at **80% were n/r**. 50% crossings occur at very low t and T=0 because raw accuracy includes cycle coincidence, not genuine long-horizon solving.
- **Audit/wording fixes:** quiet rerun primary, old runs kept; T=32/64 conditional on completion; official accuracy versus seed-0 latency separated; not apples-to-apples; analytic FLOPs overpredict measured speedups at tiny scale; no production/GPU/energy claims.

### 2.6 Causal monitoring toy

Read-only Phase 2 checkpoints, CPU, 4 threads; full pipeline **28.7 s** (exp1 14.1 s, exp2 12.0 s, state probes 2.7 s; earlier identical run 33.4 s); **13 tests** passed.

**Experiment 1 — latent-state patching.** Three looped models × three seeds × t=1,2,3 = 27 configurations, 1,000 deterministic cyclic pairs each (27,000 pair evaluations; 11,744 informative pairs). Custom forward matched stock logits exactly; clean predictions matched saved official NPZ 100%; self-patch reproduced clean predictions exactly. Zero-patch changed 80.2–88.6% of informative predictions. Donor-state patching reached the ideal recipient carry `f_B^{T-t}(x_t^D)` on only **17.1–31.4%** (seed-mean per model×t; per-seed 16.3–34.0%), retained the clean recipient answer on **28.3–60.4%**, and matched donor continuation on **18.7–53.9%** overall (48.7–53.9% at t=3); donor-clean prediction reached 51.7–61.0% at t=3. At t=3 donor continuation is the largest marginal but not a majority or exclusive category. Target/retention/other are a disjoint partition; donor references overlap heavily and are non-exclusive (`donor_continuation == donor_oracle` for adaptive models, not `looped_r8`). Matched-norm noise changed only 19.9–30.1%, and logit-lens readability was positively but modestly associated with causal carry, not sufficient.

**State-only baseline:** patched states are literally clean donor states and donor indices are a permutation, so clean/patched state multisets are identical. Across 18 configs supervised binary probe test AUROC is **0.5 exactly**, clean-only density AUROC 0.5 (TPR=FPR), and the semantic probe reads patched states as donor iterates with the same accuracy as clean states while disagreeing with the recipient prompt's iterate 82–87% of the time. State-only identity; prompt-aware monitors are outside the baseline.

**Experiment 2 — CoT trace corruption vs verifier.** Official `cot_l2` seeds 0/1/2, IID k=4..8 (1,250 examples): 31,250 single-token substitution contexts per seed per variant (full trace and truncated prefix), plus 6,250 clean truncated controls/seed. The transition-based stepwise verifier detected **31,250/31,250 (100%)** in both variants with **0/1,250** and **0/6,250** clean false positives—by construction for substitutions, not an empirical noisy-trace estimate. **34.08%** (10,650/31,250) were answer-preserving. Full-trace corruption changed the final answer on 14.6 ± 1.2% overall (85.0 ± 1.7% remained oracle); late positions mattered for seeds 0/2 (j=7 changed 66.5%/65.3%) but not seed 1 (12.2%). Truncated corruption changed 47.9 ± 5.1% versus clean full (43.3 ± 6.6% vs clean truncated same-j; corrupted-chain 53.8 ± 3.8%; oracle 52.0 ± 5.1%), partly because clean truncated prefixes are only **73.2–81.3%** accurate and often one-step (68.9–75.4%). An exploratory 64-d `ANSWER_MARK` probe reached test AUROC **0.635 / 0.648 / 0.558** by seed, not a validated detector. Audit fixes were wording/scope: state-only AUROC is an identity; patching finds context-blended states; verifier results are corruption-class-specific; no real safety, deception, or hidden-goal evidence.

### 2.7 Atlas Part III preparation and final integration

The Phase 3 prep pass wired the theory addendum, real-cost lab, causal-monitoring explorer, implicit-depth pilot and pending official hook; the official 3-seed clean-split run was pending in that prep-only build. The final integration pass activates the audited official summary, renders the baseline/CoT-trace/halting/comparison tables and interactive halting/compute explorer, adds the Phase 3 continuation notebook alongside the Phase 2 notebook, refreshes the front matter/TL;DR/ELI5, and adds the additive **W.O.F.T.** hero verdict badge linked to the claim scorecard under the looping-lattice emblem. Exact final root validation facts are recorded in `## Final build status` below.

## 3. Validation and audit ledger

| Workstream | Checks / tests | Result | Auditor |
|---|---|---|---|
| Phase 3 theory | D01–D08; independent audit then recheck | 8/8; corrections applied; recheck PASS | Project + independent math |
| Core/Pilot | 19 Phase 3 tests; pre-official audit | 19 passed; 0 discrepancies; `halt_ponder_b0` dropped | Project + independent audit |
| Official clean/halting | 19 Phase 3 tests (+53 Phase 2 passed); independent recomputation | 21/21 runs; 441/63/18/96/288 rows + 36k halting costs; 0 issues; wording/rounding patched | Independent + project |
| Implicit pilot | 8 tests; eval off-by-one re-evaluated | 8 passed; metrics corrected; prose-only audit fixes | Project + independent audit |
| Cost/KV | 21 tests; 90,000 requested → 89,986 compared | 89,985 exact + 1 diagnosed near-tie (tie-aware 100%); 135/135 mirror; wording fixes | Project + independent audit |
| Monitoring | 13 tests; verifier, patching, probes verified | 13 passed; 27,000 pair evals; exact hook/self-patch; prose fixes | Project + independent audit |
| Atlas Part III | Final root atlas offline Playwright/static/loader | 277/277 passed; 0 console/page errors; 0 warnings; 0 failed/non-file requests; 26 theory cards (19+7); 33 Plotly charts; 2,089 MathJax containers / 0 errors; 25 fallback tables; 64 screenshots; 106-page PDF; 12/3/6/15 official tables + active halting explorer; both notebooks; all-pair CSV reconciliation + first/mid/last pair inspector checks; additive 5-point Phase 3 ELI5 sub-block + additive W.O.F.T. hero verdict badge checks | Automated validator |

## 4. Decisions and lessons learned

- **Clean table-disjoint evaluation preserved the pointer-chasing ordering.** `looped_adaptive_aux` remained strongest; clean-vs-Phase-2 deltas are descriptive because both pools changed.
- **Explicit-k does not solve learned halting.** Halt-BCE learned exact IID timing but weak answers and failed OOD; Ponder-aux improved IID accuracy by over-halting, not sharp k tracking.
- **Ponder without aux collapses because early halting pays.** Without halt labels, prior KL or reconstruction, mixture CE rewards loop 1; this is a scheme failure, not evidence canonical PonderNet fails.
- **Aux supervision does two jobs.** Hold-target CE prevents collapse and trains iterates, but confounds halting with answer computation.
- **Halting costs need a warning label.** Analytic costs assume hard halting at t*; code executes all 16 loops, mixture predictions are uncharged, and KV costs remain hypothetical.
- **Implicit-depth K>5 is infeasible for m=6.** Scope became K∈1..5; under the simplified objective halting collapsed to t*=1. Failure is scoped to this budget and objective.
- **Real KV caching helps, but Python overhead dominates this tiny model.** Measured within-CoT speedup was 1.07–1.52× versus analytic 2.8–8.0×; T=0 was slower.
- **Cached CoT was not cheaper than direct forward in measured single-stream CPU timing at 50% raw validity** (1.33–2.40×), while analytic optimistic-KV suggested parity or savings. The 50% crossing is a raw-accuracy artifact; 80% was n/r; timing scopes differ.
- **KV parity must be reported tie-aware.** One diagnosed float32 argmax flip plus exact logit checks supports 100% tie-aware parity, not exact parity at the near-tie.
- **Latent patching is not clean value transplant.** Donor states carry table/context; ideal carry is modest, donor continuation rises without dominating, and readability does not imply causal sufficiency.
- **State-only monitoring is structurally blind to clean donor transplants** (AUROC 0.5 by construction); the prompt-aware verifier catches single-token substitutions by construction. Neither is field-ready; answer-preserving corruptions justify step-level checks.
- **Keep heterogeneity and negative results.** Clean CoT dropped and widened; monitoring seed 1 differed at late positions; implicit is one seed. Ponder collapse, weak BCE answers, modest patching carry, and n/r ratios were retained; wording fixes changed no numbers.

## 5. Reproducibility and artifact map

Run from `D:\repos\NovelAI\looped-latent-poc` with `D:\python312\python.exe`; synthetic data only, no pretrained models or external data.

```powershell
# Phase 3 core tests, pilot, official run, summary
D:\python312\python.exe -m pytest phase3/tests -q -p no:cacheprovider
D:\python312\python.exe -m phase3.experiments.run_experiment --config phase3/configs/pilot.json
D:\python312\python.exe -m phase3.experiments.run_experiment --config phase3/configs/official.json --output-dir results/phase3/official
D:\python312\python.exe -m phase3.experiments.summarize --config phase3/configs/official.json --output-dir results/phase3/official

# Theory addendum checker (from any directory)
D:\python312\python.exe D:\repos\NovelAI\looped-latent-poc\phase3\theory\check_phase3_theory.py

# Implicit-depth pilot and tests
D:\python312\python.exe -m phase3.implicit.run_pilot --output-dir results/phase3/implicit --train-size 6000 --eval-size 2000 --epochs 40 --batch-size 128 --lr 2e-3 --t-max 12 --device auto --log-every 5
D:\python312\python.exe -m pytest phase3/implicit/tests -q

# Monitoring and tests
D:\python312\python.exe -m phase3.monitoring.run_monitoring --threads 4
D:\python312\python.exe -m pytest phase3/monitoring/tests -q

# Cost tests, verification, quiet benchmark, reconciliation
D:\python312\python.exe -m pytest phase3/cost/test_cost.py -q -p no:cacheprovider
D:\python312\python.exe -m phase3.cost.verify_kv_cache --output-dir results/phase3/cost
D:\python312\python.exe -u -m phase3.cost.benchmark_latency --n-examples 200 --repeats 3 --warmup-examples 5 --direct-n-examples 200 --direct-repeats 5 --direct-sweep-n-examples 200 --direct-sweep-repeats 5 --device cpu --num-threads 1 --seeds 0 --cot-budgets 0,1,2,4,8,12,16,32,64 --output-dir results/phase3/cost --output-file results/phase3/cost/benchmark_raw_quiet.json
D:\python312\python.exe -m phase3.cost.reconcile_costs --output-dir results/phase3/cost --primary-run results/phase3/cost/benchmark_raw_quiet.json

# Final atlas build and validation (root, preview and report refresh)
D:\python312\python.exe phase2\paper\build_paper.py --out LATENT_REASONING_ATLAS.html --phase2-manifest phase2\paper\phase2_manifest.json
D:\python312\python.exe phase2\paper\validate_preview.py --target LATENT_REASONING_ATLAS.html --report phase2\paper\validation_report.json --screenshots-dir phase2\paper\screenshots
# In-paper preview build (validation target during development)
D:\python312\python.exe phase2\paper\build_paper.py --phase2-manifest phase2\paper\phase2_manifest.json
```

**Artifact map.** Clean benchmark + halting: `results/phase3/pilot/`, `results/phase3/official/` (21 checkpoints/condition JSON+NPZ, summaries, CSVs), `phase3/configs/official.json`, `phase3/OFFICIAL_NOTES.md`/`PILOT_NOTES.md`. Theory: `phase3/theory/`. Implicit: `results/phase3/implicit/`. Cost: `results/phase3/cost/` (`latency_summary.json/.md`, `benchmark_raw_quiet.json` primary + run1/run2, `verification.json`, CSVs). Monitoring: `results/phase3/monitoring/`. Atlas: `phase2/paper/` (`build_paper.py`, `phase2_data.py`, `phase3_data.py`, manifest, validation harness, `validation_report.json`, `screenshots/` with 64 PNGs + 106-page PDF) and final root `LATENT_REASONING_ATLAS.html`; both notebooks rendered in §10.3.

## 6. Open limitations and next steps

Everything remains toy-scale: 40k/44k/73k/274k-parameter models, synthetic pointer chasing over six values, three seeds (one for implicit-depth), CPU runs, and no hidden-goal, deception, or frontier-scale claim. Halting arms use oracle iterates/hold targets during training; the Ponder arm is not canonical PonderNet; BCE is one supervised parameterisation. Cost results are single-stream CPU microbenchmarks with mismatched timing scopes. Monitoring uses deterministic oracle traces and substitution corruptions only; state-only probes are structurally blind to clean donor transplants.

Next steps: test canonical Ponder-style objectives (prior KL, reconstruction, delay/penalty annealing, initialisation and threshold sweeps) and alternative halting heads with multiple seeds; test learned horizon selection without supplying k; test larger m (≥9) for K up to 8 or redefine target-stop semantics; add `std_c_r12`/CoT baselines and multi-seed implicit-depth runs; implement `oracleK_no_time_feature`; benchmark batched/GPU and production-style timing with separate decode/forward scopes; and extend monitoring to prompt-aware probes, insertion/deletion/multi-token and adversarial corruptions, richer tasks, and hidden-goal/deception scenarios before any safety claim.

## Final build status

> **Final Phase 3 root atlas validated.** The final validation run passed **277/277** offline Playwright/static/loader checks against `LATENT_REASONING_ATLAS.html` with **0** console errors, **0** page errors, **0** warnings, **0** failed requests and **0** non-file requests (one local `file://` request). Counts: **26 theory cards** (19 Phase 2, C01–C19 19/19 + 7 Phase 3, D01–D08 8/8; independent re-audit PASS), **20 references**, **2,089 MathJax containers / 0 errors**, **33 Plotly charts**, **25 fallback tables**, **12/3/6/15 official Phase 3 baseline/CoT-T=8/halting/comparison table rows**, **27 cost rows / 72 matched-validity rows**, **9 patching aggregates / 3,926 seed-0 informative pairs** (all 3,926 reconciled field-by-field against the CSV; pair inspector first/mid/last checks), **7 implicit-depth conditions**, **two lab notebooks** (Phase 2: 8 entries/4 tables; Phase 3: 7 entries/3 tables), **11 TL;DR bullets**, **5 existing ELI5 paragraphs plus the additive five-point Phase 3 ELI5 sub-block** (all unchanged by this pass), an **additive W.O.F.T. hero verdict badge** linked to the claim scorecard under the looping-lattice emblem (desktop/mobile/dark/print/emblem-integrity checks), **64 screenshots**, and a **106-page PDF**. Code tests: Phase 3 core 19 passed; Phase 3 implicit-depth, monitoring and cost tests passed per ledger above; Phase 2 tests 53 passed. **Hash/self-reference note:** embedding a file's own SHA-256 changes its bytes/hash, so the final atlas and PDF byte sizes/SHA-256 live in `phase2/paper/validation_report.json`, `README.md`, `phase2/paper/README.md` and `phase2/paper/SOURCES.md`; this notebook records the stable counts and validation facts. This status note was refreshed after the first validation, then the root was rebuilt and revalidated so the embedded metadata/facts match the final report.
