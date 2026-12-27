# `phase3/theory` — addendum to the Phase 2 theory

Compact Phase 3 theory addendum. It reuses the style, rigor and JSON schema of `phase2/theory/` and contains **seven** items. Nothing here modifies Phase 2 files or other Phase 3 folders.

## Files

| File | Purpose |
|---|---|
| `THEORY_PHASE3.md` | Human-readable notes (7 items; 4,458 whitespace tokens including LaTeX): statements, plain summaries, assumptions, proofs, "what this does / does not imply" notes, machine-verification lines and widget hints, plus verified vs proof-only summary. |
| `proofs_phase3.json` | JSON list of the same seven items with the exact Phase 2 fields: `id`, `kind`, `title`, `statement_latex`, `plain_summary`, `assumptions`, `proof_markdown`, `verification`, `widget_hint`. Text uses `$...$` / `$$...$$` math. |
| `check_phase3_theory.py` | Standalone verifier (`python check_phase3_theory.py`); checks `D01`–`D08`, prints PASS/FAIL and exits nonzero on failure. numpy is optional (used only for `D04`). |
| `CHECK_RESULTS_PHASE3.md` | Command, date, 8/8 pass summary, exhaustive vs numeric spot-check inventory, proof-only claims. |
| `README.md` | This navigation and wording note. |

## Items

- `P3-HALT-DIST` (proposition): PonderNet soft-halting identities and hazard parametrisation — halt pmf, survival, tail-sum expectation/compute, hazard↔pmf bijection, single/shared-τ/independent-τ mixture laws, and a **stylised linear expected-loop penalty LP** (explicitly not the empirical Ponder objective).
- `P3-HALT-THRESHOLD` (proposition): **cumulative-pmf thresholding (Ponder-style)** `tau = min{t : F_t >= theta}` for a halting pmf `p` on `{1..T}` (`p_t>0`, `sum_t p_t=1`, so `F_T=1`) vs the halting mixture — loop-count identities, monotonicity in `theta`, loop savings, non-comparable loop count and accuracy examples. Does not cover raw-hazard thresholding.
- `P3-HAZARD-THRESHOLD` (proposition): **per-step hazard thresholding (Phase 3 BCE-style)** `tau_haz = min{t : q_t >= theta}` with fallback `T` for raw sigmoid hazards `q_t` (not an implied pmf) — exact loop-count identity, monotonicity in `theta`, saved loops, and a concrete non-equivalence example vs cumulative-pmf thresholding.
- `P3-TARGET-STOP` (lemma): first hitting time on a finite orbit (`K <= mu + lambda - 1 <= m - 1`) and idealised target-stop halting; separates `K=0` (zero-loop termination, outside positive-horizon halting laws) from `K>=1` boundary hazards (`K=1` is the allowed `T=1, lambda_1=1` case; `K>1` zero hazards lie outside strict positivity).
- `P3-KV-EQUIV` (theorem): exact per-layer, **per-head** KV-cache equivalence for an untied causal decoder-only Transformer with fixed absolute position encodings (multi-head attention, concatenation and output projection defined explicitly).
- `P3-PATCH` (proposition): idealised latent-patch prediction `pi(z_{t+r}^patch) = f_B^r(x_t^D)` when the recipient transition holds for **every** state `z` in the loop-state domain `Z` at loops `u >= t` (including donor and patched-reachable states).
- `P3-CLEAN-SPLIT` (proposition): clean table-disjoint evaluation — `6^6 = 46,656` tables, `6^7 K = 279,936 K` universe pairs, pool counts, table-keyed memoriser baseline and the `k=2` non-uniformity caveat.

## Run

```powershell
D:\python312\python.exe D:\repos\NovelAI\looped-latent-poc\phase3\theory\check_phase3_theory.py
```

Runs from any working directory. Exact rational arithmetic (`Fraction`) is used for `D02`, `D03`, `D06`, `D08`. `D04` is a float64 NumPy spot check of a custom tiny untied model (logits only, **no biases/dropout**, unbatched, not the repository PyTorch model). `D05` enumerates abstract iterations on tiny finite maps plus an extra-memory XOR counterexample (not hidden-state patch induction). `D07` exhaustively checks hitting times and boundary conventions on `m=3,4`. `D01` checks the full normalized text of every JSON field against its `THEORY_PHASE3.md` block, the whitespace token count (`<= 4500`, raised from 3500 after the audit-required seventh item and scope fixes), and an even count of `$$` delimiters outside inline code (basic delimiter guard, not a LaTeX parser).

## Wording cautions for the paper

- **Two distinct threshold rules.** Ponder-style inference uses the **cumulative-pmf** threshold `tau = min{t : F_t >= theta}` (`P3-HALT-THRESHOLD`). The Phase 3 BCE arm uses the **per-step hazard** threshold `t* = min{t : q_t >= theta}` with fallback `T`, on raw sigmoid hazards `q_t` that are not an implied pmf (`P3-HAZARD-THRESHOLD`). They are not equivalent (e.g. `q=(0.3,0.3,0.3)`, `theta=0.5`: hazard fallback `3` vs implied-pmf cumulative `2`). Do not apply cumulative-pmf identities to the BCE arm.
- **No empirical-Ponder β monotonicity.** `P3-HALT-DIST(v)` is a stylised linear expected-loop penalty LP over the simplex, not the empirical Phase 3 Ponder objective `mixture_CE + beta*E_p[t] + aux*loop_CE` (its mixture CE is nonlinear in `p`); no monotonicity in `beta` is guaranteed for empirical Ponder runs.
- **Mixture likelihood convention.** One observation gives `sum_t p_t q_t(y|x)`. Multiple observations sharing one halt step `tau~p` give a **mixture of products** `sum_t p_t prod_i q_t(y_i|x)`; only if each observation draws an independent `tau_i~p` is the joint a **product of mixtures**.
- **KV-cache scope.** `P3-KV-EQUIV` is lossless across distinct layers, heads and autoregressive positions of an untied causal model with fixed absolute positions (custom tiny NumPy check only). It does **not** remove weight-shared loop passes per token; loop-aware caching needs separate construction/verification; batched padding, compressed caches and approximate attention are out of scope.
- **Latent patching is idealised.** `P3-PATCH` requires the transition to hold for all states in `Z`; a real Transformer re-attends to prompt tokens, recomputes K/V every loop and patches only the query vector, so empirical mismatch is informative about carry/context, not a contradiction.
- **Clean-split baseline.** For a table-keyed memoriser on unseen tables: any policy that abstains on some queries and guesses on others has accuracy at most the largest conditional label marginal `M(s,k) = max_y Pr(f^k(s)=y | s,k)` (abstained queries contribute 0; always-abstain scores 0; always-guess attains at most `M(s,k)`, with equality if guessing an argmax). The bound is `1/6` only under uniform targets **conditional on `(s,k)`** — overall label balance does not imply this. Only `k=2` non-uniformity is proved under uniform tables (`Pr(f^2(s)=s)=11/36`, `Pr(f^2(s)=y)=5/36` for `y != s`, summing to 1). The actual Phase 3 clean split is uniform-table + k-balanced, **not** conditionally label-balanced, so do not report `1/6` as exact chance for actual `k>=2` splits; use actual label marginals. `46,656` tables and `279,936K` pairs are universe/product counts, not sampled dataset sizes (12k/2k); disjointness removes table recall but does not guarantee or forbid learning an algorithm.
- **Target-stop boundaries.** `K=0` (`s=y`) is immediate zero-loop termination and has no representation in `P3-HALT-DIST` (`T>=1`). For `K=1`, `(T=1, lambda_1=1)` is allowed by `P3-HALT-DIST`; only zero-hazard entries (`K>1`) lie outside its strict `0 < lambda_t < 1`. Learned heads may stop early, late or never.
