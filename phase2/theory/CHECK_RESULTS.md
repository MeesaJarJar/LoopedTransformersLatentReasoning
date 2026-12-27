# Check results for `phase2/theory`

**Date:** 2026-12-26 (post-audit revision)  
**Command (run from an arbitrary working directory, here `C:\Users\meesa\AppData\Local\Temp\opencode`):**

```powershell
D:\python312\python.exe D:\repos\NovelAI\looped-latent-poc\phase2\theory\check_theory.py
```

**Environment:** Windows; Python 3.12.10; numpy 2.4.6; torch 2.11.0+cu128; repository `src.models`, `src.flops`, `src.tasks_geometry` imported read-only. No packages were installed and no Phase 1 files were modified.  
**Result:** **19 / 19 checks passed, 0 failed, 0 skipped** (exit code 0; about 2–3 s wall time).

## Per-check summary

| Check | Status | What ran (actual report detail) |
|---|---|---|
| C01 | PASS | 19 `proofs.json` items; ids, kinds, titles and order match; all 149 full normalized field texts (statement, plain_summary, assumptions, proof, verification, widget_hint) match each item's `THEORY.md` block; 184 `$$` markers with even count (basic delimiter-presence check only, not a LaTeX parser) |
| C02 | PASS | Exact unrolling: 8 configs (R=1,2,3,5 x zero/random loop embeddings), 2 sequences each; `torch.equal` bitwise between `LoopedTransformer` and a manually unrolled network of deep-copied blocks; max difference 0.0 |
| C03 | PASS | Parameter counts: 26 formula cases, 18 `torch` `count_parameters` checks (geometry/colouring R=1,2,4,8 looped/standard and both `std_p` widths), 48 finite-precision exponent checks |
| C04 | PASS | 192 exact FLOP comparisons against `src.flops` (`block_forward_flops`, `forward_flops`), including looped == standard at R=1,2,4,8 |
| C05 | PASS | 883 functions (all 27 on m=3, all 256 on m=4, 600 random on m=5,6,7), 4,705 orbits, 107,247 closed-form power checks; bounds, minimality, periodicity and global lcm period |
| C06 | PASS | 5,910 permutations for m=3..7: all mu=0, order = lcm(cycle lengths) and minimal, counts = m!; Landau g(1..10) = 1,2,3,4,6,6,12,15,20,30 |
| C07 | PASS | Abstract lookup register: 9,945 (function, start, t) cases on m=3,4 (t=0..8); lookup iteration equals direct iteration and closed form |
| C08 | PASS | Softmax margin bound (numerical, synthetic logits): 240 random trials at S in {2,3,5,8,16,32} (40 each), L1/L2/Linf norms; 12 sharp-gap checks; 31 orthonormal beta=20 checks for S=2..32; eta(20,32)=6.390e-08 (< 6.4e-8); repository `CausalSelfAttention.scale == 1/sqrt(head_dim)` checked=True; max(err-bound)=8.88e-16 |
| C09 | PASS | Contraction bounds (numerical): 200 random affine contractions in dim 1..6 with L<0.99, 100 perturbed maps, 200 tolerance-count checks using `eps_tol = D * L**20`; max(err-bound)=5.33e-15 |
| C10 | PASS | Finite strict contractions: all 283 functions on m=3,4 (discrete metric) and 27 functions on a non-uniform 3-point metric: L<1 iff constant; 2-cycle has L=1 |
| C11 | PASS | No-cache cost: 200 random closed-form vs call-sum cases, 200 vs `src.flops`, 7 exact repository assertions (5 distinct values: geometry 6,999,424 / 70,448,896; colouring 8,690,560 / 16,946,816 / 70,143,872) |
| C12 | PASS | KV cache: 200 toy grids (G=1 equality x3, G>=2 strict x197), exact saving identity; 100 `src.flops.forward_flops` checks on prefill/no-cache sums; repo cached geometry R2 2,481,664 vs no-cache 6,999,424; colouring R2 3,164,416 vs 16,946,816; illustrative consecutive 7-token geometry path (P=14,L=8): no-cache 68,586,112 (ratio 9.799 vs direct R2), cached 11,437,568 (ratio 4.609); attention scaling P->2P at G=P: no-cache x8.02, cached x4.01 |
| C13 | PASS | Block passes: geometry direct 6 vs CoT 56 (ratio 28/3, real loop-equivalent 56/3, ceil 19, FLOP ratio 10.065); colouring direct 12, CoT T=0 48, voluntary m=23 240, forced T=32 304; T=0 FLOP ratio 4.139 |
| C14 | PASS | Occupancy/protocol: 1,255 brute-force raw outcome sequences across 4 exact rational configurations (including non-uniform p, one uniform-p case and the K=1 edge case) plus 194 occupancy sequences; all expectations match exact `Fraction` formulas |
| C15 | PASS | Entropy: 170 exhaustive count vectors (bounds and equality conditions), 871 normalisation cases including C=1 and K=1 (`Hhat_norm = 0` checked), 240 random distributions plus uniform/edge cases |
| C16 | PASS | Diversity-ranking counterexample: exact `Fraction` binomial/occupancy arithmetic; A, A', B conditional vs production orderings; quoted decimals and rational E[U(M)\|M>=1] verified |
| C17 | PASS | D4: 8 matrices, closure (64 pairs), inverses, associativity (512 triples), normal forms, orders, non-abelian; `D4_MATS`/`D4_DECOMP` match 8/8; affine law 1,024 pairs x 25 points and 32 inverses |
| C18 | PASS | Isometry uniqueness: all 2,311 non-identity relative transforms (t in [-8,8]^2), fixed sets contain no non-collinear triple (103 nonempty, max 5 fixed cells); 100 random non-collinear triples x 648 transforms injective; collinear witness **column c=2** fixed by identity and `F(r,c)=(r,4-c)` |
| C19 | PASS | Geometry classes: 648 in-box transforms + 2,312 extended t in [-8,8]^2 formula checks (nonnegative, zero outside box); 7 D4-only / 28 translations / 196 mixed; all 231 classes have a non-collinear triple; 1,225 seen-class compositions closed (discard id/<9; 44 left box -> 0 feasible); 196 OOD classes with both decompositions; 80/28/52 translation split; source `get_transform_classes` matches |

Actual final lines of the run:

```text
Theory checker | 19 checks | root=D:\repos\NovelAI\looped-latent-poc
...
[PASS] C19 | geometry class counts 7/28/196 and OOD composition closure | 648 in-box transforms + 2312 extended t in [-8,8]^2 formula checks (nonnegative, zero outside box); classes d4=7, trans=28, mixed=196; all 231 classes have a non-collinear feasible triple; 1225 seen-class compositions closed (discard id/<9; 44 left box -> 0 feasible); 196 OOD classes have both decompositions (order sets=196); explicit 80/28/52 translation split; source match=True

Summary: 19 passed, 0 failed, 0 skipped (of 19 checks)
```

## Exhaustively checked finite claims

- **All self-maps on m=3 (27) and m=4 (256)** for tail/cycle decomposition, bounds, minimality, closed form for k=0..3m+5, periodicity, periodic iff mu=0, global lcm period and cycle partition (C05), and for the abstract lookup simulation over all starts and t=0..8 (C07). Random 600 maps on m=5,6,7 are the only non-exhaustive part of C05.
- **All permutations on m=3..7** (5,910) for mu=0, cycle partition, order = lcm(cycle lengths) and minimality, plus Landau g(m) from all partitions for m=1..10 (C06).
- **All functions on m=3,4 with the discrete metric** (283) and all 27 functions on a non-uniform 3-point metric for strict-contraction collapse (C10).
- **All D4 group tables**: 8 matrices, 64 products, 512 associativity triples, 8 inverse formulas, orders, source `D4_MATS`/`D4_DECOMP`; affine composition law on 1,024 (M1,M2,t1,t2) pairs across all 25 grid points (C17).
- **All 2,311 non-identity relative affine transforms with translations in [-8,8]^2** for the fixed-set non-collinearity property (which covers all pairs of the 648 grid transforms); direct injectivity is also checked on 100 random non-collinear triples times all 648 transforms (C18).
- **All 648 in-box grid transforms and all 2,312 (M,t) pairs with t in [-8,8]^2** for the extended feasible-cell formula, plus **all 231 admissible classes, all 1,225 compositions of the 35 seen classes in D4 x Z^2, and all 196 OOD decompositions** (C19), cross-checked against `src.tasks_geometry`.
- **All raw draw outcomes for four small protocol configurations** (243 + 729 + 256 + 27 = 1,255 sequences) and three occupancy enumerations (194 sequences) with exact rational probabilities (C14).
- **All count vectors for small (C,m)** (170 vectors) and **all normalisation cases** over C in {1,2,3,4}, K in {1,2,4,8}, m=1..K (871 cases, including C=1/K=1 where `Hhat_norm = 0` is asserted) (C15).
- **Full normalized text of every `proofs.json` field** (statements, plain summaries, assumptions, proofs, verification, widget hints; 149 checks) against each item's `THEORY.md` block, plus structural/schema/order checks (C01). The even count of `$$` markers is only a basic delimiter-presence check, not a LaTeX parser.
- **Exact integer model-specific checks**: parameter counts for 18 repository model configurations vs `torch` (C03), 192 FLOP identities vs `src.flops` (C04), and worked geometry/colouring FLOPs (C11, C12, C13).

## Numerically spot-checked (not exhaustive, not a proof)

- **C02 (unrolling)** uses randomly initialised tiny models for R=1,2,3,5 and two sequences per case: representative finite checks of bitwise equivalence; the general claim is proof-only plus the real-arithmetic induction.
- **C08 (softmax margin)** uses 240 random synthetic scaled-logit/value draws at S in {2,3,5,8,16,32} (40 each) with L1/L2/Linf norms, 12 constructed sharp-gap cases (S in {2,5,10}) and an orthonormal beta=20 loop covering every S=2..32 in float64. It also checks the repository scale constant `1/sqrt(head_dim)` from `src.models.CausalSelfAttention`. It does **not** test the repository's end-to-end attention or any full block; the bound for all S, scaled logits, values and norms is proved in `LEM-SOFTMAX-LOOKUP`.
- **C09 (contractions)** uses 200 random Euclidean affine contractions in dim 1..6 with spectral-norm L<0.99, 100 random uniform perturbations and 200 tolerance-count checks with `eps_tol = D * L**20` in float64. General complete metric spaces are proof-only.
- **C11/C12 random toy grids** (200 each) are exact integer arithmetic on sampled parameter values, not an exhaustive sweep of all integers; the formulas are proved algebraically. C12 also compares 100 sampled prefill/no-cache sums against `src.flops.forward_flops`.
- **C15 random distributions** (240 exponential-normalised vectors, C in {1,2,3,5,10,50}) are a numerical check of 0 <= H <= ln C; the general inequality is proof-only.
- **C16 empirical entropies** use exact rational weights but floating logarithms; the rational expectations and probabilities are exact.
- **C17 source comparison** and **C19 source comparison** are optional when torch/numpy are absent (the independent checks remain); in this environment both ran and matched.

## Claims not machine-checked (proof-only)

These are proved on paper in `THEORY.md` (or explicitly stated as non-claims); the finite verifier does not establish the universal quantifiers:

1. **`THM-UNROLL`** for arbitrary R, widths and real weights, including the statement that differently fused floating-point implementations need only agree up to rounding.
2. **`COR-UNROLL-PARAMS`** for arbitrary architecture sizes and bit widths; the counting argument that the parameter map is single-valued and the exponent inequality for general d, h, V, Smax, R and integer b >= 1.
3. **`PROP-UNROLL-FLOPS`** for arbitrary parameters and arbitrary call-length multisets.
4. **`THM-FINITE-ORBIT`** and **`COR-FINITE-PERM`** for all m and all self-maps/permutations; Landau's function for all m (only m<=10 computed).
5. **`PROP-LOOKUP`** for all m and all tables. This is an idealised exact-lookup register machine, not a Transformer construction.
6. **`LEM-SOFTMAX-LOOKUP`** for all S, scaled logits, values and norms, and the sharpness statement; moreover, applying this one-head bound to a real multi-layer block is an architecture-level target, not proved. No finite-weight softmax/MLP lookup construction for `src/models.py` is given or checked.
7. **`LEM-CONTRACTION`** and **`COR-CONTRACTION-BOUNDS`** in arbitrary complete metric spaces, and the general perturbation bound for every t.
8. **`COR-CONTRACTION-FINITE`** for all finite metric spaces; the proof that no non-constant finite-state map is a strict contraction. The illustrative non-contractive map `F(x) = x/2 + x^2/4` on `[0, 3/2]` is an explicit hand-checked example, not machine-searched.
9. **`PROP-COST-KV`** for all parameters P,G,L,d,h,V, the asymptotic scaling statements, and the general cached-decoding accounting principle for non-consecutive/forced-token CoT paths. Cached CoT FLOPs are not tabulated and not machine-checked. The illustrative consecutive 7-token geometry comparison is 9.80x no-cache vs 4.61x optimistic cached versus direct Looped-R2; the actual forced-marker geometry CoT path is 10.07x no-cache and is not tabulated under caching.
10. **`PROP-COST-BLOCKPASS`** for arbitrary call paths and mixed voluntary/forced marker behaviour; only representative repository paths and formulas are checked. The 56/3 real loop-equivalent and its ceiling 19 are checked arithmetically.
11. **`PROP-OCCUPANCY`**, **`PROP-ENTROPY-NORM`** and **`PROP-DIVERSITY-RANKING`** for general C, N, K, v, p, including the v > 0 requirement for part (iii). Only small brute-force cases and the exact counterexample are machine-checked; the Jensen/Gibbs entropy proof, the universal-upper-bound equality condition (including C | m for full support), and the general binomial/occupancy derivations are proof-only.
12. **`THM-D4-GROUP`** general matrix identities; **`LEM-ISO-UNIQUE`** for arbitrary real points and arbitrary (possibly singular) linear parts (the exhaustive check is on the 5x5 grid and the 648 grid transforms); **`PROP-GEOMETRY-CLASSES`** for general grids (the 5x5 case and the extended t in [-8,8]^2 formula range are enumerated; no general-grid theorem is claimed).
13. **Architecture-level targets and empirical hypotheses** (Section 8.4 of `THEORY.md`): pointer chasing by a finite-weight softmax Transformer; contraction of trained loopers; looping improving reasoning, sample efficiency, length generalisation or composition; cached decoding speed-ups; diversity as novelty. None is proved or machine-checked here.
