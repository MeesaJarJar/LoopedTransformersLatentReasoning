# KV-cache-aware analytic cost sensitivity — coloring (3 seeds)

_Generated: 2026-12-26T21:43:57+00:00_

## What this is

Every saved coloring checkpoint from the official run (`results/default`) and the two replication seeds (`seed_20261227`, `seed_20261228`) was re-evaluated greedily on that seed's deterministic test split. Validity and no-cache FLOPs reproduce the saved JSONs; cached FLOPs are then computed analytically from each example's realized generation path (trace length and voluntary/forced marker).

Device for re-evaluation: `cuda` (CUDA free memory 10.85 GiB >= threshold 1.50 GiB).

### Conventions (optimistic KV cache; analytic, not implemented)

- FLOP convention identical to `src/flops.py` and `THEORY.md` PROP-COST-FORWARD / PROP-COST-KV: 1 multiply-add = 2 FLOPs; matmuls only. Embeddings, LayerNorm, softmax, GELU, dropout, biases, residual/loop-embedding adds, sampling, cache memory and memory bandwidth are excluded.
- Prefill over S tokens: `F(S;L) = L*(8*S*d^2 + 4*S^2*d + 4*S*d*h) + 2*S*d*V` (LM head over all prefill positions, matching the no-cache counter).
- One cached decode token at total context length S: `F_dec(S;L) = L*(8*d^2 + 4*S*d + 4*d*h) + 2*d*V` (`2*d*V` only when a token is sampled from that step).
- **Direct (6 answer tokens, prompt P=17):** prefill P, then 5 decode feeds for answer tokens 1–5 at S=18..22, each with a one-position head; answer token 6 is emitted and not fed back. Equals the PROP-COST-KV closed form `C_kv(P,G;L)`.
- **CoT forced at T=0:** forced `ANSWER_MARK` is appended to the prompt before decoding, so prefill covers P+1=18 tokens (`F(18;L)`, head over all 18 positions), then 5 colour feeds at S=19..23 with a one-position head.
- **CoT forced at T>0 (trace length = T):** prefill P; T trace feeds at S=P+1..P+T (the first T−1 pay a one-position head to sample trace tokens 2..T; the T-th only populates the cache, no head); forced marker feed at S=P+T+1 (samples colour 1); 5 colour feeds at S=P+T+2..P+T+6. All colour-feeding steps pay a one-position head.
- **CoT voluntary marker at trace length m (< T; m may be 0):** prefill P; m trace feeds at S=P+1..P+m (the last samples the marker); marker feed at S=P+m+1 (samples colour 1); 5 colour feeds at S=P+m+2..P+m+6. Every decode step carries a one-position head; total m+6 decode steps.
- Cached cost is averaged over exact per-example realized paths, not a mean-trace-length approximation. All conditions run `L=R` loops (Looped-R) or `L=R` untied blocks (Std_c-R), and CoT uses `L=8` untied blocks.

## Caveats

- Cached FLOPs are an optimistic analytic hypothetical, not an implemented decoder, runtime, wall-clock, latency, energy or production-LLM cost. They assume an exact KV cache, one prefill, single-token decode passes, and ignore cache memory/bandwidth, kernel overhead and sampling.
- Both no-cache and cached counts are analytic matmul-only counts under the src/flops.py + THEORY.md PROP-COST-FORWARD/PROP-COST-KV convention (1 multiply-add = 2 FLOPs; embeddings, LayerNorm, softmax, GELU, dropout, biases, residual/loop-embedding adds and sampling excluded).
- Pre-fill applies the LM head over all prefill positions (matching F(S;L) in src/flops.py and THEORY.md); decode steps pay a one-position head only when a token is sampled. A last-position-only prefill head would reduce direct costs slightly.
- Phase 1 no-KV-cache ratios are inflated relative to cached decoding because they re-run the whole growing prefix for every generated token; the cached sensitivity shows how much of the CoT/direct gap is due to that implementation detail. Ratios remain implementation- and baseline-specific even after caching.
- The CoT baseline is an 8-layer standard model trained with oracle DFS traces; at T=0 it is already 8 layers while Looped-R1 is 1 layer, so part of the cost gap reflects the baseline depth choice and oracle supervision, not latent looping per se.
- n=3 training seeds; per-seed values, means, ranges and SDs are descriptive (SD is sample SD across seeds, ddof=1), not high-powered confidence intervals. Each seed also has its own coloring train/test split (build_coloring_datasets uses seed+22000).
- Matched-validity costs use the same interpolation as src/summarize.py: sort evaluated points by FLOPs ascending, take the first point with validity >= target (boundary value if it is the lowest point), otherwise linear validity vs log10(FLOPs) between bracketing points. No extrapolation. At 50% the direct curves hit the lowest-point boundary.
- Validity-authoritative checks: every seed's checkpoints were re-evaluated greedily on that seed's test split; validity and no-cache mean FLOPs match the saved official JSONs exactly (within 1e-9 relative tolerance).

## Verification and sanity checks

- Saved checkpoints re-evaluated: **30** across 3 seeds × 10 conditions; CoT budgets evaluated: [0, 8, 16, 32, 64].
- Validity and no-cache mean FLOPs match saved per-seed JSONs for every condition/budget/seed: **PASS** (max validity abs diff 0.000e+00; max no-cache FLOPs rel diff 0.000e+00; tolerance 1e-9).
- Per-example no-cache path cross-check (recomputed call lengths vs generator `flops`): **PASS** (42000 example-paths, max abs diff 0.000e+00).
- Cached ≤ no-cache for every example-path: **PASS** (42000 comparisons; minimum saving 7.068e+06 FLOPs; equality only where expected, e.g. none here).
- Budget monotonicity of mean no-cache and mean cached FLOPs (T=0≤8≤16≤32≤64) per seed: **PASS**.
- Direct cost monotonicity in R (R1<R2<R4<R8 for Looped and Std_c, both regimes): **PASS**.
- Official-seed no-cache interpolation matches `results/default/summary.json` exactly: **PASS** (max abs diff 0.000e+00).
- Theory worked checks (Looped-R2 direct no-cache 16,946,816 / cached 3,164,416; CoT R8 T=0 no-cache 70,143,872 / cached 13,022,592): **PASS**.
- Cross-check against `replication_summary.json` no-cache interpolation: **PASS** (max abs diff 0.000e+00).

## Per-row validity, no-cache FLOPs and cached FLOPs (3-seed mean [min, max])

Seeds: 20261226, 20261227, 20261228. No-cache/cached ratio < 1 is the cached fraction of no-cache cost.

| Row | Kind | Budget | Valid rate | No-cache FLOPs | Cached FLOPs | Cached / no-cache | Mean trace len | Forced marker rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| looped_r1 | looped | — | 0.721 [0.583, 0.791] | 8.691e+06 [8.691e+06, 8.691e+06] | 1.623e+06 [1.623e+06, 1.623e+06] | 0.187 [0.187, 0.187] | — | — |
| looped_r2 | looped | — | 0.869 [0.850, 0.881] | 1.695e+07 [1.695e+07, 1.695e+07] | 3.164e+06 [3.164e+06, 3.164e+06] | 0.187 [0.187, 0.187] | — | — |
| looped_r4 | looped | — | 0.818 [0.781, 0.854] | 3.346e+07 [3.346e+07, 3.346e+07] | 6.247e+06 [6.247e+06, 6.247e+06] | 0.187 [0.187, 0.187] | — | — |
| looped_r8 | looped | — | 0.825 [0.789, 0.845] | 6.648e+07 [6.648e+07, 6.648e+07] | 1.241e+07 [1.241e+07, 1.241e+07] | 0.187 [0.187, 0.187] | — | — |
| std_c_r1 | std_c | — | 0.736 [0.685, 0.790] | 8.691e+06 [8.691e+06, 8.691e+06] | 1.623e+06 [1.623e+06, 1.623e+06] | 0.187 [0.187, 0.187] | — | — |
| std_c_r2 | std_c | — | 0.854 [0.848, 0.859] | 1.695e+07 [1.695e+07, 1.695e+07] | 3.164e+06 [3.164e+06, 3.164e+06] | 0.187 [0.187, 0.187] | — | — |
| std_c_r4 | std_c | — | 0.873 [0.845, 0.907] | 3.346e+07 [3.346e+07, 3.346e+07] | 6.247e+06 [6.247e+06, 6.247e+06] | 0.187 [0.187, 0.187] | — | — |
| std_c_r8 | std_c | — | 0.918 [0.914, 0.925] | 6.648e+07 [6.648e+07, 6.648e+07] | 1.241e+07 [1.241e+07, 1.241e+07] | 0.187 [0.187, 0.187] | — | — |
| std_p | std_p | — | 0.780 [0.753, 0.797] | 8.699e+06 [8.699e+06, 8.699e+06] | 1.623e+06 [1.623e+06, 1.623e+06] | 0.187 [0.187, 0.187] | — | — |
| cot_std_c_r8__T0 | cot | 0 | 0.477 [0.455, 0.490] | 7.014e+07 [7.014e+07, 7.014e+07] | 1.302e+07 [1.302e+07, 1.302e+07] | 0.186 [0.186, 0.186] | 0.00 | 1.000 |
| cot_std_c_r8__T8 | cot | 8 | 0.610 [0.604, 0.619] | 1.939e+08 [1.939e+08, 1.939e+08] | 1.766e+07 [1.766e+07, 1.766e+07] | 0.091 [0.091, 0.091] | 8.00 | 1.000 |
| cot_std_c_r8__T16 | cot | 16 | 0.787 [0.765, 0.803] | 3.594e+08 [3.594e+08, 3.594e+08] | 2.246e+07 [2.246e+07, 2.246e+07] | 0.063 [0.063, 0.063] | 16.00 | 1.000 |
| cot_std_c_r8__T32 | cot | 32 | 0.932 [0.874, 0.993] | 5.612e+08 [5.601e+08, 5.626e+08] | 2.669e+07 [2.666e+07, 2.672e+07] | 0.048 [0.047, 0.048] | 22.84 | 0.000 |
| cot_std_c_r8__T64 | cot | 64 | 0.932 [0.874, 0.993] | 5.613e+08 [5.601e+08, 5.628e+08] | 2.669e+07 [2.666e+07, 2.672e+07] | 0.048 [0.047, 0.048] | 22.85 | 0.000 |

Per-seed cached FLOPs (no-cache FLOPs are identical across seeds for direct rows and budget-determined for CoT):

| Row | Cached seed 20261226 | Cached seed 20261227 | Cached seed 20261228 | Valid seed 20261226 | Valid seed 20261227 | Valid seed 20261228 |
|---|---:|---:|---:|---:|---:|---:|
| looped_r1 | 1.623e+06 | 1.623e+06 | 1.623e+06 | 0.583 | 0.789 | 0.791 |
| looped_r2 | 3.164e+06 | 3.164e+06 | 3.164e+06 | 0.850 | 0.881 | 0.876 |
| looped_r4 | 6.247e+06 | 6.247e+06 | 6.247e+06 | 0.820 | 0.854 | 0.781 |
| looped_r8 | 1.241e+07 | 1.241e+07 | 1.241e+07 | 0.841 | 0.845 | 0.789 |
| std_c_r1 | 1.623e+06 | 1.623e+06 | 1.623e+06 | 0.685 | 0.734 | 0.790 |
| std_c_r2 | 3.164e+06 | 3.164e+06 | 3.164e+06 | 0.848 | 0.859 | 0.856 |
| std_c_r4 | 6.247e+06 | 6.247e+06 | 6.247e+06 | 0.907 | 0.866 | 0.845 |
| std_c_r8 | 1.241e+07 | 1.241e+07 | 1.241e+07 | 0.914 | 0.914 | 0.925 |
| std_p | 1.623e+06 | 1.623e+06 | 1.623e+06 | 0.790 | 0.797 | 0.753 |
| cot_std_c_r8__T0 | 1.302e+07 | 1.302e+07 | 1.302e+07 | 0.455 | 0.490 | 0.486 |
| cot_std_c_r8__T8 | 1.766e+07 | 1.766e+07 | 1.766e+07 | 0.607 | 0.619 | 0.604 |
| cot_std_c_r8__T16 | 2.246e+07 | 2.246e+07 | 2.246e+07 | 0.803 | 0.792 | 0.765 |
| cot_std_c_r8__T32 | 2.668e+07 | 2.672e+07 | 2.666e+07 | 0.993 | 0.929 | 0.874 |
| cot_std_c_r8__T64 | 2.668e+07 | 2.672e+07 | 2.666e+07 | 0.993 | 0.929 | 0.874 |

## Cost at matched validity: no-cache vs optimistic cached

Same interpolation as `src/summarize.py` (lowest compute reaching target, else linear validity vs log10 FLOPs; no extrapolation). `Aggregate` interpolates the 3-seed mean curves. Ratio > 1 means CoT used more FLOPs than the direct reference.

### Per-seed ratios and mean [min, max]

| Target | Regime | Ratio | Seed 20261226 | Seed 20261227 | Seed 20261228 | Mean [min, max] | SD | Aggregate |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 50pct | no_cache | cot_over_looped | 10.91 | 8.73 | 9.11 | 9.58 [8.73, 10.91] | 1.16 | 9.62 |
| 50pct | no_cache | cot_over_std_c | 10.91 | 8.73 | 9.11 | 9.58 [8.73, 10.91] | 1.16 | 9.62 |
| 50pct | cached | cot_over_looped | 8.78 | 8.22 | 8.32 | 8.44 [8.22, 8.78] | 0.30 | 8.46 |
| 50pct | cached | cot_over_std_c | 8.78 | 8.22 | 8.32 | 8.44 [8.22, 8.78] | 0.30 | 8.46 |
| 80pct | no_cache | cot_over_looped | 23.81 | 39.19 | 44.43 | 35.81 [23.81, 44.43] | 10.72 | 30.16 |
| 80pct | no_cache | cot_over_std_c | 25.57 | 29.84 | 43.10 | 32.83 [25.57, 43.10] | 9.14 | 30.05 |
| 80pct | cached | cot_over_looped | 8.01 | 12.91 | 13.63 | 11.52 [8.01, 13.63] | 3.05 | 9.85 |
| 80pct | cached | cot_over_std_c | 8.61 | 9.83 | 13.22 | 10.55 [8.61, 13.22] | 2.39 | 9.81 |

### Matched-validity FLOPs by regime (3-seed mean curve and per-seed mean [min, max])

| Target | Regime | Looped FLOPs (aggregate) | Std_c FLOPs (aggregate) | CoT FLOPs (aggregate) | CoT FLOPs per-seed mean [min, max] |
|---:|---|---:|---:|---:|---:|
| 50pct | no_cache | 8.691e+06 | 8.691e+06 | 8.363e+07 | 8.327e+07 [7.590e+07, 9.478e+07] |
| 50pct | cached | 1.623e+06 | 1.623e+06 | 1.373e+07 | 1.370e+07 [1.333e+07, 1.425e+07] |
| 80pct | no_cache | 1.241e+07 | 1.246e+07 | 3.744e+08 | 3.798e+08 [3.560e+08, 4.144e+08] |
| 80pct | cached | 2.318e+06 | 2.327e+06 | 2.282e+07 | 2.294e+07 [2.238e+07, 2.373e+07] |

### How much caching changes the ratio (per-seed mean [min, max])

| Target | Ratio | No-cache mean [min, max] | Cached mean [min, max] | Cached / no-cache ratio | Bracketing rows (no-cache, official seed) | Bracketing rows (cached, official seed) |
|---:|---|---:|---:|---:|---|---|
| 50pct | cot_over_looped | 9.58 [8.73, 10.91] | 8.44 [8.22, 8.78] | 0.886 [0.805, 0.941] | cot_T0→cot_T8 / looped_r1→looped_r1 | cot_T0→cot_T8 / looped_r1→looped_r1 |
| 50pct | cot_over_std_c | 9.58 [8.73, 10.91] | 8.44 [8.22, 8.78] | 0.886 [0.805, 0.941] | cot_T0→cot_T8 / std_c_r1→std_c_r1 | cot_T0→cot_T8 / std_c_r1→std_c_r1 |
| 80pct | cot_over_looped | 35.81 [23.81, 44.43] | 11.52 [8.01, 13.63] | 0.324 [0.307, 0.337] | cot_T8→cot_T16 / looped_r1→looped_r2 | cot_T8→cot_T16 / looped_r1→looped_r2 |
| 80pct | cot_over_std_c | 32.83 [25.57, 43.10] | 10.55 [8.61, 13.22] | 0.324 [0.307, 0.337] | cot_T8→cot_T16 / std_c_r1→std_c_r2 | cot_T8→cot_T16 / std_c_r1→std_c_r2 |

## Per-seed matched-validity detail

| Target | Regime | Seed | Looped FLOPs | Std_c FLOPs | CoT FLOPs | CoT / Looped | CoT / Std_c | CoT bracketing |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 50pct | no_cache | 20261226 | 8.691e+06 | 8.691e+06 | 9.478e+07 | 10.91 | 10.91 | cot_T0→cot_T8 |
| 50pct | no_cache | 20261227 | 8.691e+06 | 8.691e+06 | 7.590e+07 | 8.73 | 8.73 | cot_T0→cot_T8 |
| 50pct | no_cache | 20261228 | 8.691e+06 | 8.691e+06 | 7.914e+07 | 9.11 | 9.11 | cot_T0→cot_T8 |
| 50pct | cached | 20261226 | 1.623e+06 | 1.623e+06 | 1.425e+07 | 8.78 | 8.78 | cot_T0→cot_T8 |
| 50pct | cached | 20261227 | 1.623e+06 | 1.623e+06 | 1.333e+07 | 8.22 | 8.22 | cot_T0→cot_T8 |
| 50pct | cached | 20261228 | 1.623e+06 | 1.623e+06 | 1.350e+07 | 8.32 | 8.32 | cot_T0→cot_T8 |
| 80pct | no_cache | 20261226 | 1.495e+07 | 1.392e+07 | 3.560e+08 | 23.81 | 25.57 | cot_T8→cot_T16 |
| 80pct | no_cache | 20261227 | 9.413e+06 | 1.236e+07 | 3.689e+08 | 39.19 | 29.84 | cot_T16→cot_T32 |
| 80pct | no_cache | 20261228 | 9.327e+06 | 9.616e+06 | 4.144e+08 | 44.43 | 43.10 | cot_T16→cot_T32 |
| 80pct | cached | 20261226 | 2.792e+06 | 2.600e+06 | 2.238e+07 | 8.01 | 8.61 | cot_T8→cot_T16 |
| 80pct | cached | 20261227 | 1.758e+06 | 2.309e+06 | 2.269e+07 | 12.91 | 9.83 | cot_T16→cot_T32 |
| 80pct | cached | 20261228 | 1.742e+06 | 1.796e+06 | 2.373e+07 | 13.63 | 13.22 | cot_T16→cot_T32 |

Files: `results/phase2/replication/kv_sensitivity.json` (full per-row, per-seed data and checks), `results/phase2/replication/kv_sensitivity.md` (this file).
