# Check results for `phase3/theory`

**Date:** 2026-12-26 (post-audit revision)  
**Command (run from an arbitrary working directory):**

```powershell
D:\python312\python.exe D:\repos\NovelAI\looped-latent-poc\phase3\theory\check_phase3_theory.py
```

**Environment:** Windows; Python 3.12.10; numpy 2.4.6 (used only for D04; skipped cleanly if absent). No packages installed; no files outside `phase3/theory/` written.  
**Result:** **8 / 8 checks passed, 0 failed, 0 skipped** (exit code 0, under 1 s).

## Per-check summary

| Check | Status | What ran (actual report detail) |
|---|---|---|
| D01 | PASS | `proofs_phase3.json` vs `THEORY_PHASE3.md`: 7 items, ids/kinds/titles/order match; all 52 full normalized field texts (statements, plain summaries, assumptions, proofs, verification, widget hints) match each item block; whitespace tokens = 4,458 including LaTeX (limit 4,500; expanded per audit); 12 `$$` display delimiters outside inline code (even count; basic delimiter check only) |
| D02 | PASS | 40 rational hazard sequences (T=1..4; lambda_t in {1/4,1/2,3/4} for t<T, lambda_T=1): pmf=1, p_t>0, p_t=S_t-S_{t+1}, survival/tail-sum, 1<=E[tau]<=T, general loop-cost identity, inverse hazard<->pmf bijection; 13 sequences x 4 joint coordinates = 52 mixture checks (single-observation marginal plus shared-tau joint vs independent product; shared != product in 48 of 52 coordinates) |
| D03 | PASS | 98 positive rational pmfs (denominator 8, T=2..5) x 8 thresholds for the **cumulative-pmf** rule: threshold identities, theta-monotonicity, saved loops; 2 threshold-vs-mean + 2 binary hard-vs-mixture exact examples (mixture marginals only in those 2; broad rational mixture checks are in D02); 1,360 loss vectors (T=2..5) x 6 betas: optimal expected loops nonincreasing in beta and 20,400 exact midpoint-concavity checks |
| D04 | PASS | Custom tiny **untied NumPy** causal Transformer (float64, L=3, d=8, 2 heads, d_ff=12, sinusoidal absolute positions, **no biases or dropout**, logits only, unbatched; **not** the repository PyTorch model), 45 (seed,N,P) cases (5 seeds, N in {5,8,12}, P in {1,N/2,N-1}): prefill + single-token cached logits match full no-cache logits; max abs diff = 1.75e-15 (tolerance 1e-10) |
| D05 | PASS | 1,620 **abstract iteration checks** (all 27 functions f_B on m=3, all donor states, all 0<=t<=T<=5): f^r(x_t^D) = f_B^r(x_t^D) via repeated application; this is not actual hidden-state patch induction. Extra-hidden-memory XOR counterexample: donor next=0 vs patched next=1 |
| D06 | PASS | N=6^6=46,656; 6K query types; 6^7K=279,936K pairs; 6 toy disjoint-pool splits checking binomial==trinomial **formula identities only** (not subset enumeration) and prompt counts; k=1 marginal 6^5/6^6=1/6; k=2 counts 14,256 (11/36) and 6,480 (5/36) summing to 46,656; brute-force k=2 formula for m=2,3 over all **13 (s,y) pairs** (not m=6) |
| D07 | PASS | 1,105 orbits over all 27 functions on m=3 and 256 on m=4, 2,425 visited (s,y) pairs: K<=mu+lambda-1<=m-1, x_K=y, no earlier hit, later hits>=K, unique first visit; boundary conventions: K=0 zero-loop termination x1,105; K=1 boundary hazard (T=1,lambda_1=1) allowed x822; K>1 zero-hazard boundary x498 outside strict positivity |
| D08 | PASS | 780 rational **raw-hazard** vectors (T=1..4, entries in {1/10,3/10,1/2,7/10,9/10}) x 6 thresholds for the **per-step hazard** rule: loop-count identity with fallback T, theta-monotonicity, saved loops; non-equivalence example q=(0.3,0.3,0.3), theta=0.5: hazard fallback 3 vs implied-pmf cumulative 2 |

## What is exhaustive vs numerically spot-checked vs proof-only

**Exact finite (`Fraction` or exhaustive enumeration):**
- D02: all 40 rational hazard sequences on the grid; 13 sequences x 4 joint coordinates = 52 single/shared/independent mixture checks (shared-tau joint vs independent product differ in 48).
- D03: all 98 positive denominator-8 pmfs x 8 thresholds; 4 exact hand-checkable examples; all 1,360 loss vectors in {-1,0,1,2}^T (T=2..5) x 6 betas, plus 20,400 midpoint-concavity checks.
- D05: all 27 maps on m=3, all donor states, all 0<=t<=T<=5.
- D06: exact integer counting arithmetic; k=2 brute force for all functions on m=2,3 over all (s,y).
- D07: all functions on m=3,4, all starts/targets, including boundary conventions.
- D08: all 780 raw-hazard vectors on the grid x 6 thresholds; exact non-equivalence example.
- D01: full normalized JSON/THEORY field-text consistency (52 fields), word-count bound, basic even-count `$$` delimiter guard.

**Numerically spot-checked only:** D04 (a custom tiny untied NumPy model, float64, logits only, no biases/dropout, unbatched; not the repository PyTorch model and not a proof for arbitrary architectures).

**Proof-only (not machine-checked):**
1. `P3-HALT-DIST` for general T, arbitrary real hazards, general output laws, and the LP concavity/monotonicity beyond finite grids. Part (v) is a stylised linear-penalty LP, **not** the Phase 3 empirical Ponder objective `mixture_CE + beta*E_p[t] + aux*loop_CE` (nonlinear in p); no beta-monotonicity is guaranteed for empirical Ponder runs.
2. `P3-HALT-THRESHOLD` (cumulative-pmf/Ponder rule) for general distributions and arbitrary per-step laws; empirical learned-halting accuracy/calibration is out of scope.
3. `P3-HAZARD-THRESHOLD` (per-step raw-hazard/BCE-style rule) for general q in [0,1]^T and thresholds; only the grid and one non-equivalence example are checked. No cumulative-pmf identities may be transferred to this rule.
4. `P3-TARGET-STOP` for general m and non-exact/correctness-based targets; D07 is exhaustive only for m=3,4 exact state equality. The K=0 zero-loop convention is checked as a convention; K=1 is the allowed (T=1,lambda_1=1) edge case; K>1 zero hazards lie outside P3-HALT-DIST's strict 0<lambda_t<1.
5. `P3-KV-EQUIV` for arbitrary untied architectures, widths, layers, heads and parameters, plus the floating-point-rounding qualification. D04 is only a tiny custom NumPy spot check; no claim for weight-shared loop iterations, loop-aware caches, compressed/approximate attention, batched padding or non-fixed positions.
6. `P3-PATCH` for actual Transformer latent patching/monitoring; D05 checks abstract iteration on tiny finite maps and an extra-memory counterexample, not hidden-state patch induction. The proposition assumes the transition condition for every state z in Z (including donor and patched-reachable states).
7. `P3-CLEAN-SPLIT` for general pools and learned models. The memoriser baseline is: always-abstain accuracy 0; always-guess (non-abstaining) accuracy <= max_y Pr(f^k(s)=y | s,k), equal to 1/6 only under **conditional** label uniformity given (s,k), not overall label balance. Only k=2 nonuniformity is proved (11/36 self vs 5/36 others for m=6); no k>=3 claim. The actual Phase 3 clean split uses uniform tables + k-balanced horizons, not conditional label balance, so 1/6 must not be reported as exact chance for actual k>=2 splits; use actual label marginals. Universe/product counts (46,656; 279,936K) are not sampled dataset sizes (12k/2k). Pool checks are formula identities, not subset enumeration; brute force covers m=2,3 over all (s,y), not m=6.

## Honest notes

- D01's word-count bound was raised from 3,500 to 4,500 because the audit required a seventh item and explicit scope fixes; the document is 4,458 whitespace tokens including LaTeX. This is a guard, not a semantic check.
- `$$` checking is a basic even-count delimiter guard outside inline code, not a LaTeX parser.
- All universal/idealised claims rest on the written proofs and stated assumptions; finite checks only cover the grids/enumerations listed above.
