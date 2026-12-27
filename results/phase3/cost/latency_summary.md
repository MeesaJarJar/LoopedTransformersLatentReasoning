# Phase 3 cost summary — real KV-cached CoT decoding and CPU latency reconciliation

- Generated: 2026-12-27T04:50:52Z
- Official Phase 2 dir: `D:\repos\NovelAI\looped-latent-poc\results\phase2\official`
- Primary benchmark raw: `results/phase3/cost/benchmark_raw_quiet.json` (label `quiet`)
- Verification: `results/phase3/cost/verification.json`
- Environment: CPU device, batch size 1, torch 2.11.0+cu128, Python 3.12.10, torch threads=1 (interop=1), logical CPUs=16, platform=Windows-11-10.0.26300-SP0
- Timing seed: 0 (latency tables); verification seeds: [0, 1, 2]
- Primary benchmark settings: CoT n_examples=200, repeats=3, warmup_examples=5; direct headline n_examples=200, repeats=5; direct sweep-only n_examples=200, repeats=5; sweep same subset as headline=True
- Benchmark run `quiet` (primary (quiet CPU rerun); PRIMARY; `results/phase3/cost/benchmark_raw_quiet.json`; total 336.0 s; n_examples=200, repeats=3; direct headline n=200, repeats=5; direct sweep n=200, repeats=5; load snapshots: benchmark start=29.1%, after CoT seed=0=41.5%, after Direct seed=0=16.2%, benchmark end=17.0%).
- Benchmark run `run1` (robustness run (retained; shared-load / prior design); robustness/provenance; `results/phase3/cost/benchmark_raw_run1.json`; total 153.7 s; n_examples=200, repeats=3; direct headline n=200, repeats=3; direct sweep n=50, repeats=3; load snapshots: benchmark start=70.7%, after CoT seed=0=22.4%, after Direct seed=0=17.5%, benchmark end=15.6%).
- Benchmark run `run2` (robustness run (retained; shared-load / prior design); robustness/provenance; `results/phase3/cost/benchmark_raw_run2.json`; total 170.0 s; n_examples=200, repeats=3; direct headline n=200, repeats=3; direct sweep n=50, repeats=3; load snapshots: benchmark start=78.3%, after CoT seed=0=72.6%, after Direct seed=0=12.2%, benchmark end=9.4%).
- Run selection note: Quiet CPU rerun (`quiet`, `results/phase3/cost/benchmark_raw_quiet.json`) is the primary run; old shared-load robustness runs ['run1', 'run2'] are retained for provenance. Run settings: `quiet`: CoT n=200/3r, direct headline n=200/5r, direct sweep n=200/5r; `run1`: CoT n=200/3r, direct headline n=200/3r, direct sweep n=50/3r; `run2`: CoT n=200/3r, direct headline n=200/3r, direct sweep n=50/3r. Matched-validity ratios include cross-run min/max/range across all runs (mixed run conditions/load). Verification is unchanged (same verified 89,985/89,986 exact + single diagnosed float32 near-tie; tie-aware 100%).
- **Accuracy provenance (mixed by design):** accuracy headlines and matched-validity curves use official 3-seed full-split mean raw final-answer accuracy (2,000 examples/split/seed). Latencies use seed-0 timed subsets (n=200 k-stratified CoT per split/budget; n=200 direct headline; direct sweep n=200 in primary). Measured subset accuracies are sanity checks only and are never used as accuracy headlines or in matched-validity interpolation.
- **Timing-scope contrast (not apples-to-apples):** CoT no-cache and KV-cached ms are **end-to-end decode loop + token selection + output/cost bookkeeping**; direct ms are **forward-only on prebuilt prompt tensors** (excludes LM-head argmax, accuracy pass, tensor construction, and bookkeeping). Matched-validity measured ratios therefore compare end-to-end CoT decode vs forward-only direct forward.
- **Scope warning:** single-stream CPU microbenchmark on a shared machine (batch=1); not production throughput, GPU latency, batched serving, or energy. See caveats at the end and `phase3/cost/README.md`.

## 1. KV-cache verification (cached vs Phase 2 no-cache)

- Cached vs no-cache greedy outputs: **89,985/89,986 exact** (exact match rate **0.999989**; **tie-aware 100%** counting the 1 single diagnosed float32 near-tie; max logit diff order 1e-6–1e-5; single float32 near-tie diagnosed). Requested examples=90,000; overflow-excluded=14; completion status match all=True; exact mismatch count=1; first exact mismatch: **{'seed': 2, 'split': 'iid', 'budget': 0, 'example_index': 184, 'n_mismatch': 1}**.
  - seed=2 iid T=0 example_index=184 (final_answer, decision 0): cached token 12 vs no-cache token 9; top-2 margins cached=2.384e-06 / no-cache=1.431e-06; max abs logit diff=2.384e-06, allclose full/allowed=True/True; predictions cached/no-cache=4/1, official pred=1; classification `near_tie_float_rounding`.
- Mismatch diagnosis: near-tie float rounding=1, unexplained=0; all exact mismatches explained by float32 near-tie=True; tie-aware match=89986/89986 (1.000000). Exact greedy parity is **not** claimed at the near-tie; no unexplained mismatches were found.
- Cross-check against saved official Phase 2 outputs: 88,219/88,220 matched (first mismatch: {'seed': 2, 'split': 'iid', 'budget': 0, 'example_index': 184}).
- Decision logits (cached vs no-cache): 90 prompt/budget checks, allclose(atol=1e-05, rtol=1e-05) 90/90, argmax equal 90/90, outputs match 90/90, max abs logit diff=1.240e-05 (order 1e-6–1e-5; prefill max=1.907e-06), first logit mismatch: none.
- Relaxed no-cache mirror vs Phase 2 `generate_cot` on strict budgets: 135/135 examples matched across 27 checks (first mismatch: none).

| Budget T | Runs | Requested | Compared/completed | Exact matched | Exact rate | Overflow excluded | Official checked/matched | Relaxed-mirror-only |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 9 | 18,000 | 18,000 | 17,999 | 0.999944 | 0 | 17,999/18,000 | 0 |
| 8 | 9 | 18,000 | 18,000 | 18,000 | 1.000000 | 0 | 18,000/18,000 | 0 |
| 16 | 9 | 18,000 | 18,000 | 18,000 | 1.000000 | 0 | 18,000/18,000 | 0 |
| 32 | 9 | 18,000 | 17,993 | 17,993 | 1.000000 | 7 | 17,110/17,110 | 883 |
| 64 | 9 | 18,000 | 17,993 | 17,993 | 1.000000 | 7 | 17,110/17,110 | 883 |

**Parity summary:** **89,985/89,986 exact** greedy output matches (exact match rate 0.999989); **tie-aware 100%** counting the single diagnosed float32 near-tie; max decision-logit diff 1.240e-05 (order 1e-6–1e-5). The single exact mismatch is a float32 near-tie argmax flip (top-2 margins 2.384e-06; logits allclose at 1e-5; official prediction matches no-cache). Exact parity is not claimed at that near-tie; no unexplained mismatches.

Protocol note: T<=16 (including 0,8,16) uses the strict Phase 2 preflight guard and existing `generate_cot` unchanged. For T=32/64 the Phase 2 guard `max_prompt + T + 1 <= max_seq_len=48` rejects every full split, and T=64 is impossible under the strict guard even for the shortest prompt (13+64+1=78>48). Documented dynamic context guard is used: decoding completes only if the actual context fits in 48 tokens; 14/90,000 requested verification examples were overflow-excluded (7 at T=32, 7 at T=64). In verification, T=32 compared 17,993 completed budget-rows with 17,110/17,993 official-crosschecked against saved T=16 voluntary-marker outputs and 883 validated only via the relaxed no-cache mirror; T=64 likewise 17,993 completed, 17,110/17,993 official-crosschecked, 883 via relaxed mirror. T=32/64 latency/validity are conditional on completion; their benchmark subsets are completion-feasibility filtered and differ from T<=16 (T=32/64 can continue tracing past T=16 on examples forced at 16). In the primary benchmark, T<=16 strict budgets, direct headline, and direct sweep-only configs share the same 200-example k-stratified subset (seed 0), so the n-imbalance critique is fixed.

## 2. CoT (`cot_l2`) within-model latency, analytic costs, and subset validity (single-stream CPU, batch=1)

Timing scope: **end-to-end CoT decode loop + token selection + output/cost bookkeeping** (not forward-only). Seed 0, k-stratified subset, alternating no-cache/cached repeat order, mean over repeat per-example means (SD over repeats in parentheses). Speedup = no-cache ms / real KV-cached ms (>1 cached faster; <1 cached slower). Analytic FLOPs follow Phase 2 matmul-only conventions. Subset accuracy and trace stats are on the timed subset and are **sanity/trace diagnostics only**; accuracy headlines and matched-validity curves use official 3-seed full-split accuracy below/CSV.

### IID

| T | n | No-cache ms (end-to-end decode, mean ± SD) | KV-cached ms (end-to-end decode, mean ± SD) | Within-CoT measured speedup | Analytic no-cache FLOPs | Analytic KV FLOPs | Analytic speedup | Subset acc (sanity only) | Mean trace len | Marker / forced | Prefix exact |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 200 | 0.553 ± 0.124 | 0.769 ± 0.070 | 0.719× | 2.565e+06 | 2.451e+06 | 1.047× | 59.500% | 0.00 | 0.00% / 100.00% | 100.000% |
| 1 | 200 | 1.002 ± 0.086 | 1.129 ± 0.144 | 0.887× | 5.112e+06 | 2.581e+06 | 1.981× | 72.000% | 0.88 | 12.50% / 87.50% | 100.000% |
| 2 | 200 | 1.386 ± 0.086 | 1.217 ± 0.010 | 1.139× | 7.543e+06 | 2.693e+06 | 2.801× | 77.000% | 1.62 | 25.00% / 75.00% | 100.000% |
| 4 | 200 | 2.020 ± 0.070 | 1.573 ± 0.006 | 1.284× | 1.183e+07 | 2.862e+06 | 4.133× | 87.500% | 2.75 | 50.00% / 50.00% | 100.000% |
| 8 | 200 | 2.761 ± 0.231 | 1.854 ± 0.046 | 1.489× | 1.644e+07 | 2.978e+06 | 5.522× | 100.000% | 3.50 | 100.00% / 0.00% | 100.000% |
| 12 | 200 | 2.650 ± 0.035 | 1.902 ± 0.043 | 1.393× | 1.644e+07 | 2.978e+06 | 5.522× | 100.000% | 3.50 | 100.00% / 0.00% | 100.000% |
| 16 | 200 | 2.686 ± 0.096 | 1.896 ± 0.063 | 1.417× | 1.644e+07 | 2.978e+06 | 5.522× | 100.000% | 3.50 | 100.00% / 0.00% | 100.000% |
| 32* | 200 | 2.424 ± 0.015 | 1.875 ± 0.048 | 1.292× | 1.644e+07 | 2.978e+06 | 5.522× | 100.000% | 3.50 | 100.00% / 0.00% | 100.000% |
| 64* | 200 | 2.474 ± 0.059 | 2.129 ± 0.333 | 1.162× | 1.644e+07 | 2.978e+06 | 5.522× | 100.000% | 3.50 | 100.00% / 0.00% | 100.000% |

### OOD_MID

| T | n | No-cache ms (end-to-end decode, mean ± SD) | KV-cached ms (end-to-end decode, mean ± SD) | Within-CoT measured speedup | Analytic no-cache FLOPs | Analytic KV FLOPs | Analytic speedup | Subset acc (sanity only) | Mean trace len | Marker / forced | Prefix exact |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 200 | 0.710 ± 0.035 | 1.028 ± 0.023 | 0.690× | 3.514e+06 | 3.358e+06 | 1.046× | 51.000% | 0.00 | 0.00% / 100.00% | 100.000% |
| 1 | 200 | 1.251 ± 0.081 | 1.376 ± 0.188 | 0.909× | 7.029e+06 | 3.508e+06 | 2.003× | 54.000% | 1.00 | 0.00% / 100.00% | 82.500% |
| 2 | 200 | 1.638 ± 0.168 | 1.531 ± 0.113 | 1.070× | 1.071e+07 | 3.659e+06 | 2.926× | 56.500% | 2.00 | 0.00% / 100.00% | 82.500% |
| 4 | 200 | 3.168 ± 0.106 | 2.708 ± 0.024 | 1.170× | 1.855e+07 | 3.959e+06 | 4.685× | 64.500% | 3.98 | 1.50% / 98.50% | 82.500% |
| 8 | 200 | 4.473 ± 0.537 | 3.154 ± 0.482 | 1.418× | 3.023e+07 | 4.248e+06 | 7.117× | 60.500% | 5.84 | 92.00% / 8.00% | 81.000% |
| 12 | 200 | 5.157 ± 0.446 | 3.857 ± 0.483 | 1.337× | 3.163e+07 | 4.288e+06 | 7.376× | 59.500% | 6.10 | 93.50% / 6.50% | 75.500% |
| 16 | 200 | 5.462 ± 0.396 | 3.610 ± 0.098 | 1.513× | 3.311e+07 | 4.327e+06 | 7.651× | 60.000% | 6.35 | 94.00% / 6.00% | 75.500% |
| 32* | 200 | 5.038 ± 0.383 | 3.487 ± 0.527 | 1.445× | 3.477e+07 | 4.354e+06 | 7.984× | 55.500% | 6.51 | 100.00% / 0.00% | 75.500% |
| 64* | 200 | 4.669 ± 0.388 | 3.414 ± 0.551 | 1.368× | 3.477e+07 | 4.354e+06 | 7.984× | 55.500% | 6.51 | 100.00% / 0.00% | 75.500% |

### OOD_LONG

| T | n | No-cache ms (end-to-end decode, mean ± SD) | KV-cached ms (end-to-end decode, mean ± SD) | Within-CoT measured speedup | Analytic no-cache FLOPs | Analytic KV FLOPs | Analytic speedup | Subset acc (sanity only) | Mean trace len | Marker / forced | Prefix exact |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 200 | 0.747 ± 0.066 | 1.065 ± 0.021 | 0.702× | 4.168e+06 | 3.985e+06 | 1.046× | 48.500% | 0.00 | 0.00% / 100.00% | 100.000% |
| 1 | 200 | 1.150 ± 0.122 | 1.208 ± 0.140 | 0.952× | 8.338e+06 | 4.137e+06 | 2.015× | 55.000% | 1.00 | 0.00% / 100.00% | 77.000% |
| 2 | 200 | 1.718 ± 0.051 | 1.552 ± 0.056 | 1.107× | 1.261e+07 | 4.235e+06 | 2.978× | 55.000% | 1.62 | 37.50% / 62.50% | 77.000% |
| 4 | 200 | 2.502 ± 0.332 | 1.741 ± 0.255 | 1.437× | 1.625e+07 | 4.283e+06 | 3.795× | 52.500% | 1.92 | 92.50% / 7.50% | 77.000% |
| 8 | 200 | 2.342 ± 0.195 | 1.635 ± 0.182 | 1.432× | 1.748e+07 | 4.318e+06 | 4.048× | 51.500% | 2.14 | 94.50% / 5.50% | 76.500% |
| 12 | 200 | 2.979 ± 0.294 | 1.963 ± 0.078 | 1.518× | 1.877e+07 | 4.352e+06 | 4.313× | 52.500% | 2.36 | 94.50% / 5.50% | 76.000% |
| 16 | 200 | 3.268 ± 0.295 | 2.227 ± 0.307 | 1.468× | 2.022e+07 | 4.387e+06 | 4.608× | 51.500% | 2.58 | 94.50% / 5.50% | 72.000% |
| 32* | 200 | 3.342 ± 0.208 | 2.497 ± 0.310 | 1.338× | 2.302e+07 | 4.445e+06 | 5.179× | 49.000% | 2.94 | 100.00% / 0.00% | 70.500% |
| 64* | 200 | 3.015 ± 0.325 | 2.151 ± 0.561 | 1.401× | 2.302e+07 | 4.445e+06 | 5.179× | 49.000% | 2.94 | 100.00% / 0.00% | 70.500% |

\* T=32/64 use the documented dynamic context guard (see protocol note); timing/validity are conditional on examples completing within max_seq_len=48, and overflow candidates during subset selection are excluded. Their benchmark subset is completion-feasibility filtered and may differ from T<=16; T=32/64 paths are identical to T=16 only for examples whose marker is emitted voluntarily before 16 (forced-at-16 examples continue tracing and can change answer).

Official full-split accuracy reference for `cot_l2` (3-seed mean, Phase 2 summary) at measured budgets:

| Split | T | Official seed-0 acc | Official 3-seed mean acc | Subset acc (sanity only) | Mean no-cache FLOPs (subset) | Mean KV FLOPs (subset) |
|---|---:|---:|---:|---:|---:|---:|
| IID | 0 | 64.050% | 64.267% | 59.500% | 2.565e+06 | 2.451e+06 |
| IID | 1 | 72.450% | 73.750% | 72.000% | 5.112e+06 | 2.581e+06 |
| IID | 2 | 78.650% | 81.467% | 77.000% | 7.543e+06 | 2.693e+06 |
| IID | 4 | 88.700% | 91.767% | 87.500% | 1.183e+07 | 2.862e+06 |
| IID | 8 | 99.650% | 99.433% | 100.000% | 1.644e+07 | 2.978e+06 |
| IID | 12 | 99.650% | 99.433% | 100.000% | 1.644e+07 | 2.978e+06 |
| IID | 16 | 99.650% | 99.433% | 100.000% | 1.644e+07 | 2.978e+06 |
| OOD_MID | 0 | 53.500% | 52.383% | 51.000% | 3.514e+06 | 3.358e+06 |
| OOD_MID | 1 | 55.400% | 53.250% | 54.000% | 7.029e+06 | 3.508e+06 |
| OOD_MID | 2 | 59.250% | 57.850% | 56.500% | 1.071e+07 | 3.659e+06 |
| OOD_MID | 4 | 63.750% | 62.950% | 64.500% | 1.855e+07 | 3.959e+06 |
| OOD_MID | 8 | 58.700% | 62.433% | 60.500% | 3.023e+07 | 4.248e+06 |
| OOD_MID | 12 | 58.200% | 62.550% | 59.500% | 3.163e+07 | 4.288e+06 |
| OOD_MID | 16 | 58.400% | 62.383% | 60.000% | 3.311e+07 | 4.327e+06 |
| OOD_LONG | 0 | 47.650% | 45.317% | 48.500% | 4.168e+06 | 3.985e+06 |
| OOD_LONG | 1 | 57.250% | 53.383% | 55.000% | 8.338e+06 | 4.137e+06 |
| OOD_LONG | 2 | 58.300% | 54.950% | 55.000% | 1.261e+07 | 4.235e+06 |
| OOD_LONG | 4 | 58.150% | 55.017% | 52.500% | 1.625e+07 | 4.283e+06 |
| OOD_LONG | 8 | 56.550% | 54.450% | 51.500% | 1.748e+07 | 4.318e+06 |
| OOD_LONG | 12 | 57.400% | 54.733% | 52.500% | 1.877e+07 | 4.352e+06 |
| OOD_LONG | 16 | 54.000% | 53.650% | 51.500% | 2.022e+07 | 4.387e+06 |

## 3. Within-CoT KV-cache speedup: analytic vs measured (same model, no-cache vs KV-cached)

**Within-CoT KV speedup** (same model, T>=2): analytic optimistic-KV predicts **2.80–7.98×** FLOPs speedup, but measured single-stream CPU speedup is **1.07–1.52×**; at T=0 analytic predicts 1.05–1.05× while measured is 0.69–0.72× (real KV caching is slower than one no-cache forward). This is a within-model decoding comparison, separate from the matched-validity CoT/direct ratios in section 5.

Time ratio = cached ms / no-cache ms (end-to-end decode loops); analytic ratio = KV FLOPs / no-cache FLOPs. The optimistic-KV analytic prediction is a matmul-only FLOPs lower bound (no LayerNorm/softmax/GELU, cache writes, Python/dispatch overhead); `measured_speedup / analytic_speedup` near 1 would mean wall-clock tracked FLOPs, while here it is far below 1, especially at small T, because this tiny model is overhead-dominated.

| Split | T | No-cache ms (end-to-end) | Cached ms (end-to-end) | Time ratio (cached/no-cache) | Analytic ratio (KV/no-cache) | Within-CoT measured speedup | Analytic speedup (FLOPs) | Measured/analytic speedup |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| IID | 0 | 0.553 | 0.769 | 1.390 | 0.956 | 0.719× | 1.047× | 0.687 |
| IID | 1 | 1.002 | 1.129 | 1.127 | 0.505 | 0.887× | 1.981× | 0.448 |
| IID | 2 | 1.386 | 1.217 | 0.878 | 0.357 | 1.139× | 2.801× | 0.407 |
| IID | 4 | 2.020 | 1.573 | 0.779 | 0.242 | 1.284× | 4.133× | 0.311 |
| IID | 8 | 2.761 | 1.854 | 0.672 | 0.181 | 1.489× | 5.522× | 0.270 |
| IID | 12 | 2.650 | 1.902 | 0.718 | 0.181 | 1.393× | 5.522× | 0.252 |
| IID | 16 | 2.686 | 1.896 | 0.706 | 0.181 | 1.417× | 5.522× | 0.257 |
| IID | 32 | 2.424 | 1.875 | 0.774 | 0.181 | 1.292× | 5.522× | 0.234 |
| IID | 64 | 2.474 | 2.129 | 0.861 | 0.181 | 1.162× | 5.522× | 0.210 |
| OOD_MID | 0 | 0.710 | 1.028 | 1.449 | 0.956 | 0.690× | 1.046× | 0.660 |
| OOD_MID | 1 | 1.251 | 1.376 | 1.100 | 0.499 | 0.909× | 2.003× | 0.454 |
| OOD_MID | 2 | 1.638 | 1.531 | 0.935 | 0.342 | 1.070× | 2.926× | 0.366 |
| OOD_MID | 4 | 3.168 | 2.708 | 0.855 | 0.213 | 1.170× | 4.685× | 0.250 |
| OOD_MID | 8 | 4.473 | 3.154 | 0.705 | 0.141 | 1.418× | 7.117× | 0.199 |
| OOD_MID | 12 | 5.157 | 3.857 | 0.748 | 0.136 | 1.337× | 7.376× | 0.181 |
| OOD_MID | 16 | 5.462 | 3.610 | 0.661 | 0.131 | 1.513× | 7.651× | 0.198 |
| OOD_MID | 32 | 5.038 | 3.487 | 0.692 | 0.125 | 1.445× | 7.984× | 0.181 |
| OOD_MID | 64 | 4.669 | 3.414 | 0.731 | 0.125 | 1.368× | 7.984× | 0.171 |
| OOD_LONG | 0 | 0.747 | 1.065 | 1.425 | 0.956 | 0.702× | 1.046× | 0.671 |
| OOD_LONG | 1 | 1.150 | 1.208 | 1.050 | 0.496 | 0.952× | 2.015× | 0.472 |
| OOD_LONG | 2 | 1.718 | 1.552 | 0.903 | 0.336 | 1.107× | 2.978× | 0.372 |
| OOD_LONG | 4 | 2.502 | 1.741 | 0.696 | 0.264 | 1.437× | 3.795× | 0.379 |
| OOD_LONG | 8 | 2.342 | 1.635 | 0.698 | 0.247 | 1.432× | 4.048× | 0.354 |
| OOD_LONG | 12 | 2.979 | 1.963 | 0.659 | 0.232 | 1.518× | 4.313× | 0.352 |
| OOD_LONG | 16 | 3.268 | 2.227 | 0.681 | 0.217 | 1.468× | 4.608× | 0.318 |
| OOD_LONG | 32 | 3.342 | 2.497 | 0.747 | 0.193 | 1.338× | 5.179× | 0.258 |
| OOD_LONG | 64 | 3.015 | 2.151 | 0.714 | 0.193 | 1.401× | 5.179× | 0.271 |

## 4. Direct-model headline latency (forward-only, batch=1) and official full-split accuracy

Timing scope: **forward-only single call** `model(ids, n_steps=steps)` with a prebuilt prompt tensor (batch 1, torch threads=1); LM-head argmax, the accuracy pass, tensor construction, and bookkeeping are excluded. Adaptive-k rows (`looped_adaptive`, `looped_adaptive_aux`) execute each example's **oracle prompt horizon k** (mean 4.5/10.5/14.5 loops on IID/OOD_MID/OOD_LONG), not learned halting/adaptive judging. Accuracy headline = **official 3-seed full-split mean** (2,000 examples/split/seed); measured subset accuracy is sanity-only (in CSV/JSON, never shown as headline). `looped_r2` = 40,000-param `looped_r8` checkpoint evaluated at t=2; `std_c_r2` = `std_c_r8` checkpoint (**still 8 blocks / 274,304 params**) early-exiting after 2 blocks; no separate checkpoints exist in Phase 2 official. `looped_r8_aux` is included as an extra headline condition.

| Requested condition | Source checkpoint | t / loops | Split | n | Direct ms/example (forward-only, mean ± SD) | Official 3-seed full-split acc | Analytic no-cache FLOPs | Analytic KV FLOPs | KV/no-cache FLOPs ratio |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| looped_r8 | looped_r8__s0.pt | 8 | IID | 200 | 1.427 ± 0.127 | 64.500% | 9.325e+06 | 9.225e+06 | 0.989 |
| looped_r8 | looped_r8__s0.pt | 8 | OOD_MID | 200 | 1.568 ± 0.189 | 60.617% | 1.298e+07 | 1.284e+07 | 0.989 |
| looped_r8 | looped_r8__s0.pt | 8 | OOD_LONG | 200 | 1.765 ± 0.438 | 61.000% | 1.550e+07 | 1.534e+07 | 0.989 |
| looped_r2 | looped_r8__s0.pt | 2 | IID | 200 | 0.542 ± 0.088 | 48.283% | 2.410e+06 | 2.311e+06 | 0.959 |
| looped_r2 | looped_r8__s0.pt | 2 | OOD_MID | 200 | 0.478 ± 0.043 | 47.633% | 3.353e+06 | 3.215e+06 | 0.959 |
| looped_r2 | looped_r8__s0.pt | 2 | OOD_LONG | 200 | 0.574 ± 0.087 | 46.250% | 4.003e+06 | 3.840e+06 | 0.959 |
| looped_r8_aux | looped_r8_aux__s0.pt | 8 | IID | 200 | 1.441 ± 0.094 | 63.233% | 9.325e+06 | 9.225e+06 | 0.989 |
| looped_r8_aux | looped_r8_aux__s0.pt | 8 | OOD_MID | 200 | 1.565 ± 0.245 | 59.583% | 1.298e+07 | 1.284e+07 | 0.989 |
| looped_r8_aux | looped_r8_aux__s0.pt | 8 | OOD_LONG | 200 | 1.655 ± 0.147 | 56.117% | 1.550e+07 | 1.534e+07 | 0.989 |
| std_c_r8 | std_c_r8__s0.pt | 8 | IID | 200 | 1.431 ± 0.245 | 54.750% | 9.325e+06 | 9.225e+06 | 0.989 |
| std_c_r8 | std_c_r8__s0.pt | 8 | OOD_MID | 200 | 1.589 ± 0.172 | 52.650% | 1.298e+07 | 1.284e+07 | 0.989 |
| std_c_r8 | std_c_r8__s0.pt | 8 | OOD_LONG | 200 | 1.664 ± 0.518 | 54.533% | 1.550e+07 | 1.534e+07 | 0.989 |
| std_c_r2 | std_c_r8__s0.pt | 2 | IID | 200 | 0.444 ± 0.080 | 35.033% | 2.410e+06 | 2.311e+06 | 0.959 |
| std_c_r2 | std_c_r8__s0.pt | 2 | OOD_MID | 200 | 0.516 ± 0.087 | 33.900% | 3.353e+06 | 3.215e+06 | 0.959 |
| std_c_r2 | std_c_r8__s0.pt | 2 | OOD_LONG | 200 | 0.503 ± 0.097 | 34.767% | 4.003e+06 | 3.840e+06 | 0.959 |
| std_p | std_p__s0.pt | 1 | IID | 200 | 0.285 ± 0.019 | 55.150% | 1.258e+06 | 1.159e+06 | 0.921 |
| std_p | std_p__s0.pt | 1 | OOD_MID | 200 | 0.264 ± 0.029 | 53.350% | 1.748e+06 | 1.611e+06 | 0.921 |
| std_p | std_p__s0.pt | 1 | OOD_LONG | 200 | 0.321 ± 0.077 | 48.567% | 2.086e+06 | 1.923e+06 | 0.922 |
| hrt | hrt__s0.pt | 12 | IID | 200 | 2.232 ± 0.547 | 59.017% | 1.393e+07 | 1.384e+07 | 0.993 |
| hrt | hrt__s0.pt | 12 | OOD_MID | 200 | 2.220 ± 0.232 | 59.617% | 1.940e+07 | 1.926e+07 | 0.993 |
| hrt | hrt__s0.pt | 12 | OOD_LONG | 200 | 2.184 ± 0.243 | 61.050% | 2.317e+07 | 2.301e+07 | 0.993 |
| looped_adaptive | looped_adaptive__s0.pt | k oracle (mean 4.50) | IID | 200 | 0.944 ± 0.136 | 62.500% | 5.680e+06 | 5.581e+06 | 0.983 |
| looped_adaptive | looped_adaptive__s0.pt | k oracle (mean 10.50) | OOD_MID | 200 | 1.891 ± 0.217 | 62.550% | 1.709e+07 | 1.695e+07 | 0.992 |
| looped_adaptive | looped_adaptive__s0.pt | k oracle (mean 14.50) | OOD_LONG | 200 | 2.782 ± 0.380 | 60.917% | 2.806e+07 | 2.790e+07 | 0.994 |
| looped_adaptive_aux | looped_adaptive_aux__s0.pt | k oracle (mean 4.50) | IID | 200 | 0.858 ± 0.081 | 69.217% | 5.680e+06 | 5.581e+06 | 0.983 |
| looped_adaptive_aux | looped_adaptive_aux__s0.pt | k oracle (mean 10.50) | OOD_MID | 200 | 1.987 ± 0.119 | 63.883% | 1.709e+07 | 1.695e+07 | 0.992 |
| looped_adaptive_aux | looped_adaptive_aux__s0.pt | k oracle (mean 14.50) | OOD_LONG | 200 | 2.864 ± 0.241 | 61.083% | 2.806e+07 | 2.790e+07 | 0.994 |

Notes: alias: no separate looped_r2 checkpoint; alias: std_c_r8 checkpoint with early exit after 2 blocks (t=2); looped_r8 checkpoint evaluated at t=2

### CoT reference rows (cot_l2; end-to-end decode loop, not forward-only)

| CoT budget T | Split | No-cache ms (end-to-end) | KV-cached ms (end-to-end) | Within-CoT speedup | Official 3-seed full-split acc | Analytic no-cache FLOPs | Analytic KV FLOPs |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | IID | 0.553 | 0.769 | 0.719× | 64.267% | 2.565e+06 | 2.451e+06 |
| 2 | IID | 1.386 | 1.217 | 1.139× | 81.467% | 7.543e+06 | 2.693e+06 |
| 8 | IID | 2.761 | 1.854 | 1.489× | 99.433% | 1.644e+07 | 2.978e+06 |
| 16 | IID | 2.686 | 1.896 | 1.417× | 99.433% | 1.644e+07 | 2.978e+06 |
| 32* | IID | 2.424 | 1.875 | 1.292× | n/r | 1.644e+07 | 2.978e+06 |
| 64* | IID | 2.474 | 2.129 | 1.162× | n/r | 1.644e+07 | 2.978e+06 |
| 0 | OOD_MID | 0.710 | 1.028 | 0.690× | 52.383% | 3.514e+06 | 3.358e+06 |
| 2 | OOD_MID | 1.638 | 1.531 | 1.070× | 57.850% | 1.071e+07 | 3.659e+06 |
| 8 | OOD_MID | 4.473 | 3.154 | 1.418× | 62.433% | 3.023e+07 | 4.248e+06 |
| 16 | OOD_MID | 5.462 | 3.610 | 1.513× | 62.383% | 3.311e+07 | 4.327e+06 |
| 32* | OOD_MID | 5.038 | 3.487 | 1.445× | n/r | 3.477e+07 | 4.354e+06 |
| 64* | OOD_MID | 4.669 | 3.414 | 1.368× | n/r | 3.477e+07 | 4.354e+06 |
| 0 | OOD_LONG | 0.747 | 1.065 | 0.702× | 45.317% | 4.168e+06 | 3.985e+06 |
| 2 | OOD_LONG | 1.718 | 1.552 | 1.107× | 54.950% | 1.261e+07 | 4.235e+06 |
| 8 | OOD_LONG | 2.342 | 1.635 | 1.432× | 54.450% | 1.748e+07 | 4.318e+06 |
| 16 | OOD_LONG | 3.268 | 2.227 | 1.468× | 53.650% | 2.022e+07 | 4.387e+06 |
| 32* | OOD_LONG | 3.342 | 2.497 | 1.338× | n/r | 2.302e+07 | 4.445e+06 |
| 64* | OOD_LONG | 3.015 | 2.151 | 1.401× | n/r | 2.302e+07 | 4.445e+06 |

\* CoT T=32/64 conditional on dynamic-context completion (see §1 protocol note). CoT timing is end-to-end decode; direct timing is forward-only. Subset sanity accuracy/trace stats for CoT reference rows are in `cot_latency.csv` / `latency_summary.json`.

## 5. Matched-validity CoT/direct cost ratios (end-to-end CoT decode vs forward-only direct forward; single-stream CPU estimates)

**Validity and provenance:** validity metric = **official 3-seed full-split mean raw final-answer accuracy** (2,000 examples/split/seed), paired with seed-0 subset latencies (n=200 k-stratified CoT; direct headline n=200; direct sweep n=200 in primary). Measured subset accuracy is never used for accuracy or matching. Interpolation = piecewise-linear accuracy-vs-cost points sorted by cost, first threshold crossing; same method for all cost bases and all runs. Cell = `Direct / CoT / (CoT ÷ Direct)`; ratio <1 means CoT cheaper at equal raw accuracy, >1 means direct cheaper. **Timing scope is not apples-to-apples:** measured CoT cost is the end-to-end decode loop + token selection/bookkeeping; measured direct cost is forward-only on prebuilt tensors (excludes argmax/accuracy pass).

**Raw-accuracy artifact (50% threshold):** raw final-answer accuracy includes cycle coincidence for t<k and lucky guesses. Direct curves cross 50% at very low t (looped_r8 t=2→3; adaptive variants t=1→2 — far below the prompt horizon on OOD splits), and CoT T=0 already exceeds 50% on IID and OOD_MID while OOD_LONG interpolates T=0→T=1. The 50% matched-validity crossing is therefore a raw-accuracy artifact and cost-at-equal-raw-accuracy comparison, **not evidence of genuine long-horizon solving**; see crossing table below. **At 80% validity: all 9 pair×split cells are n/r** — on IID the direct curves never reach 80% while CoT does; on OOD_MID and OOD_LONG neither curve reaches 80%. CoT accuracy curve uses official budgets 0,1,2,4,8,12,16 (T=32/64 excluded: no official full-split accuracy and plateau-equivalent for voluntary-marker examples). **These are single-stream CPU microbenchmark ratios, not production throughput or energy.**

| Pair (direct vs cot_l2) | Split | Target validity | Analytic no-cache FLOPs (D / CoT / ratio) | Analytic optimistic-KV FLOPs (D / CoT / ratio) | Measured no-cache ms (CoT decode vs direct forward; D / CoT / ratio) | Measured implemented ms (CoT cached decode vs direct forward; D / CoT / ratio) | Cross-run range, measured implemented ratio |
|---|---|---:|---:|---:|---:|---:|---:|
| looped_r8_vs_cot_l2 | IID | 50% | 2.649e+06 / 2.565e+06 / 0.97× | 2.550e+06 / 2.451e+06 / 0.96× | 0.578 / 0.553 / 0.96× | 0.578 / 0.769 / 1.33× | 1.33–2.16× (3 runs) |
| looped_r8_vs_cot_l2 | IID | 80% | n/r (direct<target; CoT ok) | n/r (direct<target; CoT ok) | n/r (direct<target; CoT ok) | n/r (direct<target; CoT ok) | n/r |
| looped_r8_vs_cot_l2 | OOD_MID | 50% | 3.813e+06 / 3.514e+06 / 0.92× | 3.676e+06 / 3.358e+06 / 0.91× | 0.556 / 0.710 / 1.28× | 0.556 / 1.028 / 1.85× | 1.52–2.03× (3 runs) |
| looped_r8_vs_cot_l2 | OOD_MID | 80% | n/r (neither reaches target) | n/r (neither reaches target) | n/r (neither reaches target) | n/r (neither reaches target) | n/r |
| looped_r8_vs_cot_l2 | OOD_LONG | 50% | 4.854e+06 / 6.584e+06 / 1.36× | 4.691e+06 / 4.069e+06 / 0.87× | 0.660 / 0.981 / 1.49× | 0.660 / 1.148 / 1.74× | 1.74–2.01× (3 runs) |
| looped_r8_vs_cot_l2 | OOD_LONG | 80% | n/r (neither reaches target) | n/r (neither reaches target) | n/r (neither reaches target) | n/r (neither reaches target) | n/r |
| looped_adaptive_vs_cot_l2 | IID | 50% | 1.943e+06 / 2.565e+06 / 1.32× | 1.844e+06 / 2.451e+06 / 1.33× | 0.461 / 0.553 / 1.20× | 0.461 / 0.769 / 1.67× | 1.67–2.78× (3 runs) |
| looped_adaptive_vs_cot_l2 | IID | 80% | n/r (direct<target; CoT ok) | n/r (direct<target; CoT ok) | n/r (direct<target; CoT ok) | n/r (direct<target; CoT ok) | n/r |
| looped_adaptive_vs_cot_l2 | OOD_MID | 50% | 2.728e+06 / 3.514e+06 / 1.29× | 2.590e+06 / 3.358e+06 / 1.30× | 0.480 / 0.710 / 1.48× | 0.480 / 1.028 / 2.14× | 2.05–2.59× (3 runs) |
| looped_adaptive_vs_cot_l2 | OOD_MID | 80% | n/r (neither reaches target) | n/r (neither reaches target) | n/r (neither reaches target) | n/r (neither reaches target) | n/r |
| looped_adaptive_vs_cot_l2 | OOD_LONG | 50% | 3.260e+06 / 6.584e+06 / 2.02× | 3.097e+06 / 4.069e+06 / 1.31× | 0.478 / 0.981 / 2.05× | 0.478 / 1.148 / 2.40× | 2.40–2.47× (3 runs) |
| looped_adaptive_vs_cot_l2 | OOD_LONG | 80% | n/r (neither reaches target) | n/r (neither reaches target) | n/r (neither reaches target) | n/r (neither reaches target) | n/r |
| looped_adaptive_aux_vs_cot_l2 | IID | 50% | 1.546e+06 / 2.565e+06 / 1.66× | 1.447e+06 / 2.451e+06 / 1.69× | 0.433 / 0.553 / 1.28× | 0.433 / 0.769 / 1.78× | 1.78–2.91× (3 runs) |
| looped_adaptive_aux_vs_cot_l2 | IID | 80% | n/r (direct<target; CoT ok) | n/r (direct<target; CoT ok) | n/r (direct<target; CoT ok) | n/r (direct<target; CoT ok) | n/r |
| looped_adaptive_aux_vs_cot_l2 | OOD_MID | 50% | 2.837e+06 / 3.514e+06 / 1.24× | 2.699e+06 / 3.358e+06 / 1.24× | 0.484 / 0.710 / 1.46× | 0.484 / 1.028 / 2.12× | 2.02–2.50× (3 runs) |
| looped_adaptive_aux_vs_cot_l2 | OOD_MID | 80% | n/r (neither reaches target) | n/r (neither reaches target) | n/r (neither reaches target) | n/r (neither reaches target) | n/r |
| looped_adaptive_aux_vs_cot_l2 | OOD_LONG | 50% | 3.544e+06 / 6.584e+06 / 1.86× | 3.381e+06 / 4.069e+06 / 1.20× | 0.562 / 0.981 / 1.74× | 0.562 / 1.148 / 2.04× | 2.04–2.54× (3 runs) |
| looped_adaptive_aux_vs_cot_l2 | OOD_LONG | 80% | n/r (neither reaches target) | n/r (neither reaches target) | n/r (neither reaches target) | n/r (neither reaches target) | n/r |

Cross-run range covers all benchmark runs in provenance: `quiet` (sweep n=200/5r), `run1` (sweep n=50/3r), `run2` (sweep n=50/3r) (primary first). Runs may differ in sweep subset size, repeat count, and shared-machine load; the range is a robustness band across conditions, not pure repeatability.

### 50% crossing segments (primary run, measured implemented basis; raw accuracy)

| Pair (direct vs cot_l2) | Split | Direct crossing (accuracy curve) | CoT cot_l2 crossing (accuracy curve) |
|---|---|---|---|
| looped_r8_vs_cot_l2 | IID | t=2→t=3 | T=0 (first point) |
| looped_r8_vs_cot_l2 | OOD_MID | t=2→t=3 | T=0 (first point) |
| looped_r8_vs_cot_l2 | OOD_LONG | t=2→t=3 | T=0→T=1 |
| looped_adaptive_vs_cot_l2 | IID | t=1→t=2 | T=0 (first point) |
| looped_adaptive_vs_cot_l2 | OOD_MID | t=1→t=2 | T=0 (first point) |
| looped_adaptive_vs_cot_l2 | OOD_LONG | t=1→t=2 | T=0→T=1 |
| looped_adaptive_aux_vs_cot_l2 | IID | t=1→t=2 | T=0 (first point) |
| looped_adaptive_aux_vs_cot_l2 | OOD_MID | t=1→t=2 | T=0 (first point) |
| looped_adaptive_aux_vs_cot_l2 | OOD_LONG | t=1→t=2 | T=0→T=1 |

This table makes the raw-accuracy artifact explicit: crossing labels are evaluated t/budget points, not long-horizon solve evidence; direct OOD curves cross at t=1→2 or t=2→3 and CoT T=0/T=1 are already above 50%.

### Cross-run robustness of 50% measured ratios (CoT ÷ direct; lower = CoT cheaper)

| Pair (direct vs cot_l2) | Split | Impl. `quiet` | Impl. `run1` | Impl. `run2` | Impl. range | No-cache range |
|---|---|---:|---:|---:|---:|---:|
| looped_r8_vs_cot_l2 | IID | 1.33× | 2.16× | 1.78× | 1.33–2.16× (3 runs) | 0.96–1.33× (3 runs) |
| looped_r8_vs_cot_l2 | OOD_MID | 1.85× | 2.03× | 1.52× | 1.52–2.03× (3 runs) | 1.02–1.34× (3 runs) |
| looped_r8_vs_cot_l2 | OOD_LONG | 1.74× | 1.86× | 2.01× | 1.74–2.01× (3 runs) | 1.49–1.69× (3 runs) |
| looped_adaptive_vs_cot_l2 | IID | 1.67× | 2.78× | 2.15× | 1.67–2.78× (3 runs) | 1.20–1.71× (3 runs) |
| looped_adaptive_vs_cot_l2 | OOD_MID | 2.14× | 2.59× | 2.05× | 2.05–2.59× (3 runs) | 1.38–1.71× (3 runs) |
| looped_adaptive_vs_cot_l2 | OOD_LONG | 2.40× | 2.40× | 2.47× | 2.40–2.47× (3 runs) | 1.98–2.07× (3 runs) |
| looped_adaptive_aux_vs_cot_l2 | IID | 1.78× | 2.91× | 2.51× | 1.78–2.91× (3 runs) | 1.28–1.79× (3 runs) |
| looped_adaptive_aux_vs_cot_l2 | OOD_MID | 2.12× | 2.50× | 2.02× | 2.02–2.50× (3 runs) | 1.36–1.65× (3 runs) |
| looped_adaptive_aux_vs_cot_l2 | OOD_LONG | 2.04× | 2.38× | 2.54× | 2.04–2.54× (3 runs) | 1.74–2.14× (3 runs) |

**Interpretation / separation of comparisons:** Within-CoT KV speedup (same model, no-cache vs KV-cached; §2–3) is much smaller than analytic optimistic-KV FLOPs predict (quiet primary: analytic 2.80–7.98× vs measured 1.07–1.52× for T>=2; T=0 cached slower at 0.69–0.72×; old shared-load run1/run2 robustness measured ~1.05–1.48× for T>=2, ~0.62–0.66× at T=0). Separately, matched-validity CoT/direct ratios at 50% show analytic optimistic-KV predicts CoT near parity/cheaper (analytic no-cache 0.92–2.02×; analytic optimistic-KV 0.87–1.69×), whereas quiet-primary measured CPU timings show CoT more expensive (no-cache 0.96–2.05×; implemented real KV cache 1.33–2.40×; old shared-load run1/run2 robustness gave 1.52–2.91× implemented and 1.02–2.14× no-cache; combined quiet+old per-cell cross-run ranges are 1.33–2.91× implemented and 0.96–2.14× no-cache). The measured comparison is end-to-end CoT decode vs forward-only direct forward (not apples-to-apples). At 80% all 9 cells are n/r. See `matched_validity.csv` for units, per-run ratios, interpolation segments/statuses, and raw-accuracy provenance.

## 6. Caveats and limitations

- Single-stream CPU microbenchmark at batch size 1; not production throughput, batched serving, GPU latency, or energy.
- Shared machine: other CPU-heavy training jobs may run concurrently; timestamps, psutil CPU load snapshots, torch thread settings, and per-repeat SDs are recorded. The quiet rerun is primary (336.0 s; residual load snapshots 29.1% → 41.5% → 16.2% → 17.0%) and old shared-load run1/run2 (sweep n=50/3 repeats) are retained as robustness provenance; matched-validity ratio ranges include all three runs (which differ in sweep subset size/repeats, e.g. old n=50/3 vs quiet n=200/5). Rerun benchmark_latency.py on a quieter machine if still cleaner absolute values are needed.
- torch.set_num_threads(1) is used by default to avoid tiny-op thread-synchronization overhead and reduce interference; different thread settings will change absolute latencies (and may change cached/no-cache ratios).
- Timing scope contrast (not apples-to-apples): CoT no-cache and real KV-cached timing is the end-to-end decode loop + token selection + output/cost bookkeeping; direct timing is forward-only on prebuilt prompt tensors and excludes LM-head argmax, accuracy pass, tensor construction, and bookkeeping. Matched-validity measured ratios compare end-to-end CoT decode vs forward-only direct forward.
- Within-CoT KV speedup (same model, no-cache vs real KV-cached) is a separate quantity from matched-validity CoT/direct cost ratios. Quiet primary: analytic optimistic-KV predicts 2.80–7.98× within-CoT speedup for T≥2 (T=0 ~1.05×); measured single-stream CPU within-CoT speedup is 1.07–1.52× for T≥2, and T=0 cached is slower (0.69–0.72×). Old shared-load run1/run2 robustness runs gave lower measured values (~1.05–1.48× for T≥2; ~0.62–0.66× at T=0). At matched 50% validity, analytic optimistic-KV predicts CoT near parity/cheaper, whereas quiet-primary measured CPU timings show CoT more expensive under the implemented real KV cache (quiet primary 1.33–2.40×; no-cache 0.96–2.05×, only looped_r8 IID no-cache 0.96× slightly <1). Old shared-load run1/run2 robustness gave 1.52–2.91× implemented (run1 alone 1.86–2.91×; run2 alone 1.52–2.54×) and 1.02–2.14× no-cache; combined quiet+old per-cell cross-run ranges are 1.33–2.91× implemented and 0.96–2.14× no-cache. These are different comparisons (matched-validity measured ratios compare end-to-end CoT decode vs forward-only direct forward).
- Analytic FLOPs count matmuls only (1 MAC = 2 FLOPs); they exclude embeddings, sinusoidal encodings, LayerNorm, softmax, GELU, dropout, bias adds, cache writes/allocations, Python overhead, and sampling. Measured wall-clock speedups are therefore much smaller than analytic FLOPs ratios for this tiny model, and at T=0 real KV caching is slower than a single no-cache forward.
- Phase 2's strict context preflight guard max_prompt + budget + 1 <= max_seq_len=48 rejects every full split for T=32/64; T=64 is impossible under the strict guard even for the shortest prompt (13+64+1=78>48). Those budgets use a documented dynamic context check: decoding completes only if the actual context fits in 48 tokens (voluntary marker before overflow); overflow examples are excluded/counted (14/90,000 requested verification examples; 7 at T=32, 7 at T=64) and T=32/64 latency/validity are conditional on completion. In verification, each of T=32 and T=64 compared 17,993 completed budget-rows: 17,110/17,993 were official-crosschecked against saved T=16 voluntary-marker outputs and the remaining 883 per budget rely on the relaxed no-cache mirror. Benchmark T=32/64 subsets are completion-feasibility filtered and differ from T≤16; T≤16 uses the strict Phase 2 generator unchanged.
- Direct models emit a single token from one forward call, so incremental KV caching does not apply; analytic optimistic-KV FLOPs for direct only save LM-head evaluations on non-last positions and are shown for convention consistency only, not as a runtime speedup.
- Phase 2 official has no separate looped_r2 or std_c_r2 checkpoints: looped_r2 is the 40,000-param looped_r8 checkpoint evaluated at t=2; std_c_r2 is the std_c_r8 checkpoint (8 blocks / 274,304 params) with early exit after 2 blocks (t=2) — it is still an 8-block parameter-matched/capacity baseline, only 2 blocks execute. looped_r8_aux is included as an extra headline direct condition. Adaptive-k rows (looped_adaptive, looped_adaptive_aux) run each example's oracle prompt horizon k (mean 4.5/10.5/14.5 loops on IID/OOD_MID/OOD_LONG), NOT learned halting or adaptive judging.
- Accuracy provenance is mixed by design: official full-split 3-seed mean accuracy (2,000 examples/split/seed) is paired with seed-0 subset latency measurements (n_examples k-stratified; quiet primary uses n=200 for CoT, direct headline, and direct sweep). Measured subset accuracy is a sanity check only and is never used as an accuracy headline or in matched-validity interpolation.
- Matched-validity interpolation uses official 3-seed mean RAW final-answer accuracy curves (direct loop sweep t grid; CoT official budgets 0,1,2,4,8,12,16) and piecewise-linear interpolation on accuracy-vs-cost points sorted by cost (first threshold crossing). T=32/64 are excluded from official curve interpolation. Raw final-answer accuracy includes cycle coincidence for t<k and lucky guesses: direct curves cross 50% at very low t (looped_r8 t=2→3; adaptive variants t=1→2) and CoT T=0 is already >50% on IID/OOD_MID while OOD_LONG interpolates T=0→T=1. The 50% matched-validity crossing is therefore a raw-accuracy artifact, NOT evidence of genuine long-horizon solving; all 9 pair×split cells at 80% are n/r (IID direct curves never reach 80%; on OOD_MID/OOD_LONG neither curve reaches 80%).
- Cached vs no-cache float32 parity: verified 89,985/89,986 exact greedy output matches (exact match rate 0.9999889; tie-aware 100% counting the single diagnosed float32 near-tie; decision-logit max abs diff order 1e-6–1e-5; logit checks allclose at 1e-5). One exact mismatch (seed 2 IID T=0 example 184) is a diagnosed float32 near-tie flip (top-2 margins 2.38e-6 / 1.43e-6, max logit diff 2.38e-6; official prediction matches no-cache); see verification_mismatch_analysis.json. Exact parity is not claimed at that near-tie.
- Latency is measured for the official checkpoints (timing seed 0 by default; verification covers seeds 0,1,2). Weight values do not change op shapes, but absolute timings drift with CPU frequency/load/turbo. `cot_latency.csv` is timing seed 0; `cot_latency_by_timed_seed.csv` contains only the timing seeds actually benchmarked (seed 0 in default/quiet runs), NOT all three verification seeds.

## Files

- `results/phase3/cost/latency_summary.json`
- `results/phase3/cost/latency_summary.md`
- `results/phase3/cost/cot_latency.csv`
- `results/phase3/cost/cot_latency_by_timed_seed.csv`
- `results/phase3/cost/analytic_vs_measured.csv`
- `results/phase3/cost/direct_latency.csv`
- `results/phase3/cost/direct_headline_latency.csv`
- `results/phase3/cost/direct_sweep_latency.csv`
- `results/phase3/cost/direct_reference_cot.csv`
- `results/phase3/cost/matched_validity.csv`
- `results/phase3/cost/verification.json`
- `results/phase3/cost/verification.csv`
- `results/phase3/cost/verification_logit_checks.csv`
- `results/phase3/cost/verification_mismatch_analysis.json`
- `results/phase3/cost/verification_mismatches.csv`
- `results/phase3/cost/verify_run.log`
- `results/phase3/cost/benchmark_raw_quiet.json`
- `results/phase3/cost/benchmark_raw_run1.json`
- `results/phase3/cost/benchmark_raw_run2.json`
- `results/phase3/cost/benchmark_run.log`
- `results/phase3/cost/benchmark_run1.log`
- `results/phase3/cost/benchmark_run2.log`
- `results/phase3/cost/benchmark_run_quiet.log`
