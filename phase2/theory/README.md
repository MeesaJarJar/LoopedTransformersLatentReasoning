# `phase2/theory` — mathematical foundation for the interactive paper

This folder owns the theory/proofs component of the Phase 2 extension. It is self-contained: nothing here modifies Phase 1 files or other Phase 2 folders.

## Files

| File | Purpose |
|---|---|
| `THEORY.md` | Human-readable, self-contained notes: 19 theorem/lemma/proposition/corollary items with statements, plain summaries, assumptions, proofs, "what this does / does not imply" notes, and connections to the Phase 1 tasks and protocol. |
| `proofs.json` | Machine-readable JSON list of the same 19 items, generated from the same source text so statements, plain summaries, assumptions and proofs match `THEORY.md` exactly. |
| `check_theory.py` | Standalone finite verifier (`python check_theory.py`). Uses stdlib plus numpy/torch/repository `src` modules if available, writes nothing, prints PASS/FAIL lines, and exits nonzero on failure. |
| `CHECK_RESULTS.md` | Command, date, 19/19 pass summary, exhaustive vs numerical-spot-check inventory, and the honest list of proof-only claims. |
| `README.md` | This navigation note. |

## Reading order

1. `THEORY.md` §Scope and status, then §1–§7 by topic; §8 collects what is proved, what is machine-checked, and what is only an architecture-level target or empirical hypothesis.
2. `CHECK_RESULTS.md` for the verification scope and caveats.
3. `proofs.json` if you are building the paper/interactive widgets; the `id`s in the JSON match the `### <ID> · <Kind> — <Title>` headings in `THEORY.md`.

## `proofs.json` schema

Top-level value is a JSON array of 19 objects, each with exactly these fields:

- `id` (string): e.g. `THM-UNROLL`, `COR-UNROLL-PARAMS`, `PROP-COST-KV`, `LEM-SOFTMAX-LOOKUP`.
- `kind` (string): one of `theorem`, `lemma`, `proposition`, `corollary`.
- `title` (string).
- `statement_latex` (string): the full statement as Markdown+LaTeX using `$...$` and `$$...$$` delimiters (directly renderable by MathJax/KaTeX or a Markdown pipeline).
- `plain_summary` (string): one-paragraph non-specialist summary (also rendered in `THEORY.md`).
- `assumptions` (list of strings).
- `proof_markdown` (string): proof or derivation, Markdown+LaTeX with the same delimiters.
- `verification` (string): names the checker IDs and finite scope, or says proof-only.
- `widget_hint` (string): short tag for an interactive widget (e.g. `unroll-toggle`, `functional-graph-orbit`, `softmax-margin-explorer`, `kv-cache-comparator`, `conditional-vs-raw-validity`, `d4-cayley-table`, `geometry-class-grid`).

## Item map

- **Unrolling / parameter / FLOP accounting:** `THM-UNROLL`, `COR-UNROLL-PARAMS`, `PROP-UNROLL-FLOPS`.
- **Finite dynamics:** `THM-FINITE-ORBIT`, `COR-FINITE-PERM`.
- **Pointer chasing / lookup:** `PROP-LOOKUP` (idealised register machine), `LEM-SOFTMAX-LOOKUP` (one-head scaled-logit margin bound). Not a finite-weight Transformer construction.
- **Contraction:** `LEM-CONTRACTION`, `COR-CONTRACTION-BOUNDS`, `COR-CONTRACTION-FINITE`.
- **Cost accounting:** `PROP-COST-FORWARD`, `PROP-COST-KV`, `PROP-COST-BLOCKPASS`.
- **Diversity / entropy:** `PROP-OCCUPANCY`, `PROP-ENTROPY-NORM`, `PROP-DIVERSITY-RANKING`.
- **Geometry / D4:** `THM-D4-GROUP`, `LEM-ISO-UNIQUE`, `PROP-GEOMETRY-CLASSES`.

## Run the checker

```powershell
D:\python312\python.exe D:\repos\NovelAI\looped-latent-poc\phase2\theory\check_theory.py
```

It can be run from any working directory. `numpy` and `torch` are optional; when absent, dependent checks report `SKIP` rather than failing, while the pure-stdlib exact checks still run. C01 checks the full normalized text of every JSON field against its `THEORY.md` item block; its `$$` even-count test is only a basic delimiter-presence check, not a full LaTeX parser.

## Word-carefully notes for the paper writer

- **Looping at fixed horizon saves parameters, not FLOPs, and ties block weights only.** `THM-UNROLL` / `COR-UNROLL-PARAMS` / `PROP-UNROLL-FLOPS`: the block weights are tied across layers while the step shifts `U_t` remain layer-specific and are shared with the step-conditioned untied comparison. The parameter saving is `(R-1)P_blk` relative to that step-conditioned untying, or `(R-1)P_blk - R d` relative to the repository's `std_c` baseline (which has no loop embeddings). Forward block-pass FLOPs are identical at equal `R,d,h`. Any accuracy benefit is an empirical/optimisation claim. The strict finite-precision exponent inequality requires integer `b >= 1`.
- **Pointer chasing / finite horizon.** `PROP-LOOKUP` is an idealised exact-lookup register machine (not a Transformer theorem). Its notes state the horizon correctly: the maximum transient is `mu_* <= m-1`, so every orbit is on its own eventual cycle by `t >= m-1`, not "every cycle". `LEM-SOFTMAX-LOOKUP` bounds one head's readout given a **scaled-logit** margin `Delta`; the repository logits carry `scale = 1/sqrt(d_head)`, so a raw inner-product gap `beta` gives `Delta = beta/sqrt(d_head)`. C08 checks synthetic scaled logits and the repository scale constant only, not full attention blocks.
- **Contractions are sufficient conditions, not a description of trained loopers.** Step embeddings make updates non-autonomous; strict contractions on finite state spaces collapse to a constant, so non-contraction is necessary for a nonconstant finite-state update, but nontrivial cycles are permitted rather than forced (a non-contractive map can still have a unique attracting fixed point). The perturbation corollary's finite-time fixed-point bound is `L^t d(z_0,z*) + (1-L^t) epsilon/(1-L)`; `epsilon/(1-L)` is the orbit-separation/asymptotic bound. It applies to a uniform one-step defect, not automatically to arbitrary step embeddings.
- **Costs are analytic FLOPs, not wall-clock.** Phase 1's reported ratios are no-KV-cache implementation counts. `PROP-COST-KV` gives optimistic cached arithmetic (cached <= no-cache for consecutive generation). For an illustrative consecutive 7-token geometry path (P=14, L=8) the CoT/direct ratio is 9.80x no-cache vs 4.61x optimistic cached; the actual forced-marker geometry CoT path is 10.07x no-cache and is not tabulated under caching. This is tied to those paths, not a universal ordering of cached CoT/direct ratios. A forced marker may add an O(1) number of token feeds/calls, not an O(1) FLOP overhead. Block-pass parity is not FLOP parity; the geometry real loop-equivalent 56/3 corresponds to 19 integer loops to match-or-exceed.
- **Entropy normalisation.** `ln min(m,C)` is a universal upper bound on plug-in entropy, not always attained: equality requires equal counts on `min(m,C)` occupied categories (for full support `C`, `C | m`). For `min(K,C) > 1`, `0 <= Hhat_norm <= ln min(m,C)/ln min(K,C) <= 1`; for `min(K,C) = 1` the convention is `Hhat_norm = 0`. The normalised ceiling is strictly below 1 exactly when `m < min(K,C)` (with `min(K,C) > 1`); it can equal 1 even with `m < K`, for example `C=2`, `K=8`, `m=2`.
- **Diversity counterexample.** `PROP-DIVERSITY-RANKING`: conditional metrics can rank models oppositely to valid-solution production when raw validity differs. In part (a), B has higher expected valid draws and higher probability of any valid draw, while A has the larger expected number of distinct valid solutions over all raw draws; A' is the low-validity model where B wins all three production measures. Always show raw validity, reach-K and collected counts alongside conditional unique/coverage/normalised entropy.
- **Geometry.** `LEM-ISO-UNIQUE` allows arbitrary (possibly singular) linear parts; its proof subtracts the two affine equations directly. The collinear witness `g_{F,0}(r,c)=(r,4-c)` fixes the **column `c=2`** (not a row). `PROP-GEOMETRY-CLASSES` extends translations to `Z^2` with feasible-cell count `max(5-|dr|,0) max(5-|dc|,0)` (zero outside the `[-4,4]^2` box, never negative) so composition closure is formal. The 196 OOD classes are exactly mixed D4+translation compositions of seen classes, held out as net transforms; near-floor OOD accuracy in Phase 1 is empirical, not a theorem.
