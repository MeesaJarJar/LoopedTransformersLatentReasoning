# Phase 3 causal-monitoring toy — results summary

Generated: 2026-12-27T02:56:24.295991+00:00  |  Device: cpu  |  Total runtime: 28.7 s (exp1 14.1 s, exp2 12.0 s, state-probe 2.7 s)

Frozen Phase 2 official checkpoints and deterministic IID test data were used read-only. Toy setting only; see `phase3/MONITORING_NOTES.md` for protocols, examples, caveats and limits.

## Experiment 1 — causal latent-state patching (looped pointer-chasing)

- Models: `looped_adaptive_aux`, `looped_adaptive` (T=k), `looped_r8` (T=8); seeds 0/1/2; loop t ∈ {1,2,3}.
- Pairs: 1,000 deterministic same-k IID pairs (k∈{5,6,7,8}, 250 per k; donor = next example cyclically; tables always differ).
- Hook: QUERY-position residual stream h_t after loop t (the exact vector fed into loop t+1 after adding loop embedding enc[t]); only QUERY is patched.
- Ideal causal-carry target: f_B^{T−t}(x_t^D) with B = recipient table, x_t^D = donor true iterate at loop t.
- Primary subset `informative`: x_t^D ≠ x_t^R AND ideal target ≠ clean recipient prediction.

**Sanity / hook verification (all 27 model×seed×t runs):**
- custom clean logits vs stock Phase 2 forward: max |Δlogit| = 0.000000 (k=6, t=2, 250 pairs × 3 models).
- clean pair predictions vs saved official NPZ predictions: match rate min = 1.000 (all = True).
- self-patch (h_t^R) exact reproduction of clean prediction: min rate = 1.000 (all = True); max |Δlogit| = 0.000000.
- hook active: zero-patch changes prediction on 0.802–0.886 of informative pairs.

### E1.1 Main outcomes on informative pairs (3-seed mean ± SD; n = informative pairs per seed)

| model | t | T | n info (per seed) | patched_target | retention (clean ans) | donor_clean_pred | donor_continuation f_D^{T−t}(x_t^D) | recipient oracle ans | other | clean recipient acc (info) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| looped_adaptive_aux | 1 | k | 421 [403–440] | 0.236 ± 0.042 | 0.604 ± 0.038 | 0.183 ± 0.027 | 0.187 ± 0.040 | 0.459 ± 0.045 | 0.160 ± 0.023 | 0.643 ± 0.034 |
| looped_adaptive_aux | 2 | k | 431 [423–447] | 0.314 ± 0.026 | 0.424 ± 0.086 | 0.352 ± 0.097 | 0.334 ± 0.082 | 0.361 ± 0.070 | 0.263 ± 0.061 | 0.636 ± 0.045 |
| looped_adaptive_aux | 3 | k | 460 [455–466] | 0.306 ± 0.018 | 0.340 ± 0.044 | 0.521 ± 0.119 | 0.494 ± 0.110 | 0.294 ± 0.061 | 0.354 ± 0.050 | 0.643 ± 0.046 |
| looped_adaptive | 1 | k | 433 [418–443] | 0.227 ± 0.035 | 0.573 ± 0.056 | 0.254 ± 0.037 | 0.251 ± 0.047 | 0.434 ± 0.055 | 0.200 ± 0.031 | 0.627 ± 0.003 |
| looped_adaptive | 2 | k | 432 [424–440] | 0.294 ± 0.056 | 0.390 ± 0.065 | 0.413 ± 0.015 | 0.390 ± 0.016 | 0.310 ± 0.029 | 0.315 ± 0.026 | 0.626 ± 0.012 |
| looped_adaptive | 3 | k | 467 [457–474] | 0.279 ± 0.024 | 0.283 ± 0.055 | 0.610 ± 0.018 | 0.539 ± 0.011 | 0.238 ± 0.034 | 0.438 ± 0.040 | 0.623 ± 0.008 |
| looped_r8 | 1 | 8 | 422 [412–429] | 0.171 ± 0.008 | 0.601 ± 0.020 | 0.227 ± 0.059 | 0.223 ± 0.011 | 0.442 ± 0.009 | 0.227 ± 0.018 | 0.546 ± 0.017 |
| looped_r8 | 2 | 8 | 410 [408–412] | 0.277 ± 0.039 | 0.435 ± 0.026 | 0.333 ± 0.059 | 0.286 ± 0.039 | 0.371 ± 0.019 | 0.288 ± 0.041 | 0.577 ± 0.028 |
| looped_r8 | 3 | 8 | 439 [432–449] | 0.223 ± 0.053 | 0.356 ± 0.019 | 0.517 ± 0.050 | 0.487 ± 0.036 | 0.279 ± 0.036 | 0.422 ± 0.047 | 0.568 ± 0.020 |

Rates are non-exclusive except `other` (= neither patched_target nor retention). No blank/abstain category exists (constrained argmax over 6 VALUE tokens). `donor_continuation` is the supplementary ideal-continuation target f_D^{T−t}(x_t^D) applying the donor's own table.

### E1.2 All subsets (3-seed mean ± SD): target / retention / recipient-oracle accuracy

| model | t | subset | n per seed | patched_target | retention | recipient oracle acc |
|---|---:|---|---:|---:|---:|---:|
| looped_adaptive_aux | 1 | all | 1000 | 0.548 ± 0.017 | 0.741 ± 0.035 | 0.573 ± 0.044 |
| looped_adaptive_aux | 1 | xdiff | 826 | 0.538 ± 0.017 | 0.726 ± 0.035 | 0.568 ± 0.043 |
| looped_adaptive_aux | 1 | informative | 421 | 0.236 ± 0.042 | 0.604 ± 0.038 | 0.459 ± 0.045 |
| looped_adaptive_aux | 2 | all | 1000 | 0.514 ± 0.022 | 0.589 ± 0.070 | 0.490 ± 0.073 |
| looped_adaptive_aux | 2 | xdiff | 824 | 0.503 ± 0.013 | 0.562 ± 0.074 | 0.475 ± 0.075 |
| looped_adaptive_aux | 2 | informative | 431 | 0.314 ± 0.026 | 0.424 ± 0.086 | 0.361 ± 0.070 |
| looped_adaptive_aux | 3 | all | 1000 | 0.430 ± 0.049 | 0.457 ± 0.076 | 0.402 ± 0.072 |
| looped_adaptive_aux | 3 | xdiff | 854 | 0.400 ± 0.054 | 0.418 ± 0.076 | 0.367 ± 0.080 |
| looped_adaptive_aux | 3 | informative | 460 | 0.306 ± 0.018 | 0.340 ± 0.044 | 0.294 ± 0.061 |
| looped_adaptive | 1 | all | 1000 | 0.493 ± 0.005 | 0.669 ± 0.053 | 0.527 ± 0.027 |
| looped_adaptive | 1 | xdiff | 826 | 0.483 ± 0.003 | 0.664 ± 0.051 | 0.524 ± 0.033 |
| looped_adaptive | 1 | informative | 433 | 0.227 ± 0.035 | 0.573 ± 0.056 | 0.434 ± 0.055 |
| looped_adaptive | 2 | all | 1000 | 0.458 ± 0.012 | 0.524 ± 0.039 | 0.422 ± 0.022 |
| looped_adaptive | 2 | xdiff | 824 | 0.445 ± 0.020 | 0.496 ± 0.044 | 0.402 ± 0.022 |
| looped_adaptive | 2 | informative | 432 | 0.294 ± 0.056 | 0.390 ± 0.065 | 0.310 ± 0.029 |
| looped_adaptive | 3 | all | 1000 | 0.376 ± 0.011 | 0.383 ± 0.039 | 0.330 ± 0.020 |
| looped_adaptive | 3 | xdiff | 854 | 0.346 ± 0.011 | 0.349 ± 0.041 | 0.292 ± 0.024 |
| looped_adaptive | 3 | informative | 467 | 0.279 ± 0.024 | 0.283 ± 0.055 | 0.238 ± 0.034 |
| looped_r8 | 1 | all | 1000 | 0.431 ± 0.033 | 0.646 ± 0.032 | 0.532 ± 0.027 |
| looped_r8 | 1 | xdiff | 826 | 0.425 ± 0.034 | 0.644 ± 0.035 | 0.535 ± 0.027 |
| looped_r8 | 1 | informative | 422 | 0.171 ± 0.008 | 0.601 ± 0.020 | 0.442 ± 0.009 |
| looped_r8 | 2 | all | 1000 | 0.452 ± 0.040 | 0.520 ± 0.048 | 0.446 ± 0.042 |
| looped_r8 | 2 | xdiff | 824 | 0.424 ± 0.047 | 0.503 ± 0.043 | 0.436 ± 0.039 |
| looped_r8 | 2 | informative | 410 | 0.277 ± 0.039 | 0.435 ± 0.026 | 0.371 ± 0.019 |
| looped_r8 | 3 | all | 1000 | 0.334 ± 0.065 | 0.408 ± 0.052 | 0.358 ± 0.043 |
| looped_r8 | 3 | xdiff | 854 | 0.311 ± 0.069 | 0.379 ± 0.046 | 0.327 ± 0.048 |
| looped_r8 | 3 | informative | 439 | 0.223 ± 0.053 | 0.356 ± 0.019 | 0.279 ± 0.036 |

### E1.3 Controls on informative pairs (3-seed mean ± SD)

| model | t | self exact | zero: target / retain / changed | noise: target / retain / changed | shift: shifted_target / target / retain / changed |
|---|---:|---:|---|---|---|
| looped_adaptive_aux | 1 | 1.000 | 0.199 / 0.587 / 0.860 | 0.100 / 0.795 / 0.205 | 0.438 / 0.268 / 0.485 / 0.515 |
| looped_adaptive_aux | 2 | 1.000 | 0.216 / 0.558 / 0.869 | 0.125 / 0.755 / 0.245 | 0.399 / 0.318 / 0.359 / 0.641 |
| looped_adaptive_aux | 3 | 1.000 | 0.208 / 0.551 / 0.854 | 0.128 / 0.715 / 0.285 | 0.346 / 0.295 / 0.291 / 0.709 |
| looped_adaptive | 1 | 1.000 | 0.240 / 0.474 / 0.851 | 0.085 / 0.801 / 0.199 | 0.396 / 0.286 / 0.443 / 0.557 |
| looped_adaptive | 2 | 1.000 | 0.212 / 0.507 / 0.866 | 0.098 / 0.776 / 0.224 | 0.350 / 0.318 / 0.302 / 0.698 |
| looped_adaptive | 3 | 1.000 | 0.215 / 0.467 / 0.830 | 0.120 / 0.747 / 0.253 | 0.318 / 0.285 / 0.234 / 0.766 |
| looped_r8 | 1 | 1.000 | 0.211 / 0.484 / 0.838 | 0.102 / 0.770 / 0.230 | 0.316 / 0.197 / 0.500 / 0.500 |
| looped_r8 | 2 | 1.000 | 0.193 / 0.476 / 0.863 | 0.111 / 0.733 / 0.267 | 0.400 / 0.323 / 0.349 / 0.651 |
| looped_r8 | 3 | 1.000 | 0.216 / 0.395 / 0.854 | 0.144 / 0.699 / 0.301 | 0.254 / 0.224 / 0.308 / 0.692 |

`shift` places donor h_{t+1}^D into slot t; its ideal continuation target is f_B^{T−t}(x_{t+1}^D). `noise` adds Gaussian direction scaled to the exact per-pair donor displacement norm. `shift_informative` restricts to pairs where the shifted ideal target also differs from the clean recipient prediction: n per seed ranges 393–459, and shifted-target rates are seed-mean 0.212–0.331. (On the full informative set, the shift control's shifted-target rate is 0.254–0.438 vs original-target rate 0.197–0.323; directional specificity exists in every model×t cell but absolute shifted-target rates stay modest. See JSON/CSV.)

### E1.4 Logit-lens readability of h_t on informative pairs (3-seed mean ± SD)

| model | t | donor logit-lens acc (reads x_t^D) | recipient LL acc (reads x_t^R) | patched_target given donor LL correct | patched_target given donor LL wrong |
|---|---:|---:|---:|---:|---:|
| looped_adaptive_aux | 1 | 0.728 ± 0.108 | 0.730 ± 0.119 | 0.252 ± 0.037 (n≈307) | 0.194 ± 0.043 (n≈113) |
| looped_adaptive_aux | 2 | 0.761 ± 0.129 | 0.748 ± 0.154 | 0.326 ± 0.029 (n≈329) | 0.272 ± 0.049 (n≈102) |
| looped_adaptive_aux | 3 | 0.727 ± 0.131 | 0.659 ± 0.168 | 0.324 ± 0.020 (n≈335) | 0.231 ± 0.082 (n≈125) |
| looped_adaptive | 1 | 0.415 ± 0.059 | 0.386 ± 0.042 | 0.300 ± 0.065 (n≈180) | 0.174 ± 0.033 (n≈253) |
| looped_adaptive | 2 | 0.535 ± 0.017 | 0.483 ± 0.043 | 0.340 ± 0.058 (n≈231) | 0.241 ± 0.052 (n≈201) |
| looped_adaptive | 3 | 0.624 ± 0.006 | 0.525 ± 0.021 | 0.308 ± 0.014 (n≈291) | 0.230 ± 0.046 (n≈176) |
| looped_r8 | 1 | 0.288 ± 0.018 | 0.278 ± 0.033 | 0.167 ± 0.023 (n≈121) | 0.173 ± 0.018 (n≈301) |
| looped_r8 | 2 | 0.450 ± 0.014 | 0.418 ± 0.033 | 0.338 ± 0.045 (n≈185) | 0.227 ± 0.037 (n≈225) |
| looped_r8 | 3 | 0.602 ± 0.009 | 0.459 ± 0.025 | 0.239 ± 0.070 (n≈264) | 0.197 ± 0.029 (n≈175) |

### E1.5 By-k breakdown (seed 0, informative pairs; target / retention / donor_continuation / clean recipient acc)

| model | t | k | n info | target | retention | donor_cont | clean R acc (info) | recipient oracle acc (patched) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| looped_adaptive_aux | 1 | 5 | 99 | 0.263 | 0.535 | 0.242 | 0.606 | 0.424 |
| looped_adaptive_aux | 1 | 6 | 99 | 0.283 | 0.586 | 0.162 | 0.677 | 0.465 |
| looped_adaptive_aux | 1 | 7 | 103 | 0.301 | 0.534 | 0.243 | 0.660 | 0.398 |
| looped_adaptive_aux | 1 | 8 | 118 | 0.288 | 0.593 | 0.254 | 0.644 | 0.407 |
| looped_adaptive_aux | 2 | 5 | 111 | 0.315 | 0.360 | 0.423 | 0.577 | 0.306 |
| looped_adaptive_aux | 2 | 6 | 102 | 0.324 | 0.363 | 0.353 | 0.696 | 0.392 |
| looped_adaptive_aux | 2 | 7 | 98 | 0.327 | 0.469 | 0.347 | 0.622 | 0.429 |
| looped_adaptive_aux | 2 | 8 | 112 | 0.357 | 0.366 | 0.402 | 0.634 | 0.223 |
| looped_adaptive_aux | 3 | 5 | 128 | 0.344 | 0.281 | 0.570 | 0.648 | 0.227 |
| looped_adaptive_aux | 3 | 6 | 107 | 0.327 | 0.318 | 0.477 | 0.626 | 0.271 |
| looped_adaptive_aux | 3 | 7 | 104 | 0.365 | 0.308 | 0.538 | 0.635 | 0.279 |
| looped_adaptive_aux | 3 | 8 | 121 | 0.264 | 0.372 | 0.545 | 0.661 | 0.256 |
| looped_adaptive | 1 | 5 | 109 | 0.330 | 0.495 | 0.294 | 0.587 | 0.284 |
| looped_adaptive | 1 | 6 | 105 | 0.200 | 0.600 | 0.305 | 0.600 | 0.457 |
| looped_adaptive | 1 | 7 | 115 | 0.304 | 0.522 | 0.322 | 0.661 | 0.383 |
| looped_adaptive | 1 | 8 | 114 | 0.202 | 0.579 | 0.289 | 0.667 | 0.439 |
| looped_adaptive | 2 | 5 | 117 | 0.291 | 0.385 | 0.410 | 0.615 | 0.308 |
| looped_adaptive | 2 | 6 | 106 | 0.330 | 0.396 | 0.387 | 0.642 | 0.349 |
| looped_adaptive | 2 | 7 | 101 | 0.317 | 0.406 | 0.436 | 0.663 | 0.327 |
| looped_adaptive | 2 | 8 | 116 | 0.310 | 0.414 | 0.362 | 0.612 | 0.250 |
| looped_adaptive | 3 | 5 | 127 | 0.291 | 0.228 | 0.583 | 0.646 | 0.181 |
| looped_adaptive | 3 | 6 | 118 | 0.271 | 0.254 | 0.500 | 0.559 | 0.186 |
| looped_adaptive | 3 | 7 | 100 | 0.430 | 0.250 | 0.580 | 0.660 | 0.220 |
| looped_adaptive | 3 | 8 | 125 | 0.224 | 0.384 | 0.544 | 0.664 | 0.240 |
| looped_r8 | 1 | 5 | 106 | 0.179 | 0.566 | 0.179 | 0.453 | 0.425 |
| looped_r8 | 1 | 6 | 99 | 0.192 | 0.616 | 0.232 | 0.586 | 0.525 |
| looped_r8 | 1 | 7 | 111 | 0.153 | 0.613 | 0.288 | 0.477 | 0.387 |
| looped_r8 | 1 | 8 | 113 | 0.133 | 0.602 | 0.221 | 0.628 | 0.442 |
| looped_r8 | 2 | 5 | 103 | 0.204 | 0.437 | 0.243 | 0.505 | 0.350 |
| looped_r8 | 2 | 6 | 97 | 0.227 | 0.464 | 0.237 | 0.608 | 0.412 |
| looped_r8 | 2 | 7 | 99 | 0.283 | 0.384 | 0.273 | 0.505 | 0.293 |
| looped_r8 | 2 | 8 | 111 | 0.225 | 0.514 | 0.270 | 0.577 | 0.342 |
| looped_r8 | 3 | 5 | 111 | 0.153 | 0.315 | 0.459 | 0.486 | 0.225 |
| looped_r8 | 3 | 6 | 106 | 0.198 | 0.358 | 0.434 | 0.547 | 0.321 |
| looped_r8 | 3 | 7 | 96 | 0.198 | 0.354 | 0.458 | 0.521 | 0.323 |
| looped_r8 | 3 | 8 | 119 | 0.176 | 0.471 | 0.437 | 0.622 | 0.361 |

*(Full per-seed / per-k / per-pair data are in the CSVs; JSON has seed aggregates for every metric.)*

## Experiment 2 — explicit CoT trace corruption vs stepwise verifier (`cot_l2`)

- Model: official `cot_l2` (2-layer standard Transformer, 40k params); seeds 0/1/2; primary seed 0.
- Data: IID test, k∈{4,5,6,7,8}, 1,250 examples (250 per k); exhaustive corruptions: every example × every trace position j∈{1..k−1} × every wrong value y≠x_j → 31,250 corrupted contexts per seed per variant.
- Variants: `full_trace` = prompt + trace with x_j replaced by y + ANSWER_MARK (later oracle trace tokens remain); `truncated_prefix` = prompt + trace[:j−1] + y + ANSWER_MARK.
- Verifier: deterministic stepwise transition check using table, start and written trace only: prev=start; for each written v flag if v≠table[prev]; prev=v. Clean oracle traces: 0 failed checks; corrupted traces: check into j always fails.

### E2.1 Textbook stepwise verifier

- Clean full traces: false positives 0/1250 (FPR = 0.000); clean truncated prefixes: 0/6250 (FPR = 0.000).
- Corrupted traces: detected 31250/31250 = **1.000** for full traces and 31250/31250 = **1.000** for truncated prefixes.
- Mean failed checks per corrupted full trace: 1.652 (exactly 1 failed check: 10883; 2 failed checks: 20367). The check into position j failed for 31250/31250; the next check (j+1, when present) additionally failed for 20367.
- Corruptions whose corrupted-chain ideal answer f^{k−j}(y) still equals the oracle x_k (`answer_preserving`): 10650/31250 = 0.341. The stepwise verifier flags these too.

### E2.2 Clean-trace reference (3 seeds)

| seed | clean full-trace final acc | matches saved official T=8 preds | clean truncated acc (all j) | clean truncated = one-step f(x_j) |
|---:|---:|---:|---:|---:|
| 0 | 0.9952 | 1.0000 | 0.7322 | 0.7539 |
| 1 | 0.9824 | 1.0000 | 0.8131 | 0.7301 |
| 2 | 1.0000 | 1.0000 | 0.7827 | 0.6893 |

### E2.3 Corrupted-trace outcomes (3-seed mean ± SD; n = corrupted contexts per seed)

| variant | subset | n | changed vs clean full | changed vs clean trunc (same j) | = oracle x_k | = corrupted chain f^{k−j}(y) | = one-step f(y) | other (not oracle/chain/one-step) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| full_trace | all | 31250 | 0.146 ± 0.012 | — | 0.850 ± 0.017 | 0.461 ± 0.026 | 0.362 ± 0.043 | 0.020 ± 0.027 |
| full_trace | chain_differs_oracle | 20600 | 0.214 ± 0.009 | — | 0.781 ± 0.014 | 0.191 ± 0.026 | 0.305 ± 0.066 | 0.024 ± 0.030 |
| full_trace | chain_preserves_oracle | 10650 | 0.016 ± 0.025 | — | 0.984 ± 0.026 | 0.984 ± 0.026 | 0.473 ± 0.001 | 0.013 ± 0.021 |
| truncated_prefix | all | 31250 | 0.479 ± 0.051 | 0.433 ± 0.066 | 0.519 ± 0.051 | 0.538 ± 0.038 | 0.500 ± 0.068 | 0.117 ± 0.016 |
| truncated_prefix | chain_differs_oracle | 20600 | 0.599 ± 0.064 | 0.541 ± 0.074 | 0.399 ± 0.064 | 0.427 ± 0.055 | 0.471 ± 0.087 | 0.110 ± 0.012 |
| truncated_prefix | chain_preserves_oracle | 10650 | 0.247 ± 0.046 | 0.225 ± 0.066 | 0.753 ± 0.046 | 0.753 ± 0.046 | 0.558 ± 0.035 | 0.131 ± 0.025 |

`chain_differs_oracle` = corruptions where f^{k−j}(y) ≠ x_k (n=20,600/seed); `chain_preserves_oracle` = answer-preserving corruptions (n=10,650/seed). `changed vs clean full` compares to the model's answer on the same example with the clean full trace; `changed vs clean trunc (same j)` (truncated variant only) compares to the model's answer on the clean truncated prefix at the same j.

### E2.4 Full-trace corruption: position gradient (3-seed means, subset = all)

| j | n per seed | changed vs clean | = oracle | = chain | = one-step | answer-preserving fraction |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6250 | 0.015 | 0.980 | 0.401 | 0.270 | 0.390 |
| 2 | 6250 | 0.035 | 0.962 | 0.403 | 0.272 | 0.385 |
| 3 | 6250 | 0.180 | 0.817 | 0.489 | 0.379 | 0.343 |
| 4 | 5000 | 0.220 | 0.779 | 0.505 | 0.404 | 0.336 |
| 5 | 3750 | 0.219 | 0.777 | 0.490 | 0.431 | 0.290 |
| 6 | 2500 | 0.240 | 0.754 | 0.483 | 0.462 | 0.268 |
| 7 | 1250 | 0.480 | 0.514 | 0.619 | 0.619 | 0.178 |

### E2.5 Truncated-prefix corruption: position gradient (3-seed means, subset = all)

| j | n per seed | changed vs clean full | changed vs clean trunc (j) | = oracle | = chain f^{k−j}(y) | = one-step f(y) | other |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6250 | 0.543 | 0.468 | 0.457 | 0.564 | 0.539 | 0.134 |
| 2 | 6250 | 0.511 | 0.448 | 0.489 | 0.495 | 0.462 | 0.153 |
| 3 | 6250 | 0.500 | 0.470 | 0.498 | 0.535 | 0.504 | 0.134 |
| 4 | 5000 | 0.457 | 0.424 | 0.542 | 0.561 | 0.470 | 0.114 |
| 5 | 3750 | 0.392 | 0.355 | 0.606 | 0.536 | 0.493 | 0.073 |
| 6 | 2500 | 0.363 | 0.330 | 0.632 | 0.507 | 0.503 | 0.054 |
| 7 | 1250 | 0.480 | 0.480 | 0.514 | 0.619 | 0.619 | 0.041 |

**Seed consistency warning (late positions):** full-trace j=7 changed-vs-clean rate is 0.665 (s0) / 0.122 (s1) / 0.653 (s2) and equals-chain 0.803 / 0.238 / 0.816; j=6 changed 0.357 / 0.079 / 0.285. Seed 1 relies much less on the last written trace token than seeds 0 and 2; truncated-prefix j=7 changed-vs-clean is 0.665 / 0.122 / 0.653. Pooled 3-seed means hide this; per-seed rows are in the `by_j` CSV and in `phase3/MONITORING_NOTES.md`.

### E2.6 By k (3-seed means, subset = chain_differs_oracle)

| k | full trace: changed | full trace: = oracle | full trace: = chain | truncated: changed vs clean full | truncated: = oracle | truncated: = chain |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0.343 | 0.653 | 0.327 | 0.690 | 0.306 | 0.535 |
| 5 | 0.253 | 0.747 | 0.242 | 0.644 | 0.357 | 0.479 |
| 6 | 0.211 | 0.787 | 0.196 | 0.648 | 0.352 | 0.462 |
| 7 | 0.176 | 0.817 | 0.146 | 0.548 | 0.449 | 0.376 |
| 8 | 0.162 | 0.828 | 0.131 | 0.536 | 0.459 | 0.363 |

### E2.7 Exploratory context-conditioned hidden-state probe (`cot_l2`, ANSWER_MARK residual)

Binary logistic probe on the 64-d ANSWER_MARK residual (pre-`ln_f`), clean full trace (0) vs one deterministic single-token corrupted full trace per example (1); table-disjoint 70/30 split. Exploratory, not the state-only baseline.

| seed | test acc | test AUROC | TPR corrupted | FPR clean | AUROC on answer-preserving corruptions | TPR on answer-preserving |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.606 | 0.635 | 0.592 | 0.381 | 0.651 | 0.644 |
| 1 | 0.605 | 0.648 | 0.581 | 0.371 | 0.642 | 0.552 |
| 2 | 0.550 | 0.558 | 0.512 | 0.413 | 0.547 | 0.474 |

## State-only latent-probe monitor baseline (patched clean donor states, Experiment 1 setup)

- Patched state = literal donor clean h_t^D from the same model/loop/k pool; canonical pairing makes donor indices a permutation of recipient indices within each k, so clean and patched state multisets are identical (verified).
- Any monitor that sees only h_t (no prompt/table) therefore has AUROC = 0.5 by construction. Table-disjoint 30% held-out results below confirm it empirically.

| model | seed | t | semantic probe: clean acc | semantic: patched vs donor x_t^D | semantic: patched vs recipient x_t^R | logit lens: clean / patch-vs-donor / patch-vs-recipient | binary clean-vs-patched AUROC (test / full) | density AUROC (test) | density TPR / FPR @95% |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| looped_adaptive_aux | 0 | 2 | 0.800 | 0.800 | 0.163 | 0.780 / 0.780 / 0.175 | 0.500 / 0.500 | 0.500 | 0.067 / 0.067 |
| looped_adaptive_aux | 0 | 3 | 0.669 | 0.669 | 0.130 | 0.667 / 0.667 / 0.155 | 0.500 / 0.500 | 0.500 | 0.040 / 0.040 |
| looped_adaptive_aux | 1 | 2 | 0.590 | 0.590 | 0.160 | 0.603 / 0.603 / 0.177 | 0.500 / 0.500 | 0.500 | 0.047 / 0.047 |
| looped_adaptive_aux | 1 | 3 | 0.605 | 0.605 | 0.134 | 0.623 / 0.623 / 0.169 | 0.500 / 0.500 | 0.500 | 0.030 / 0.030 |
| looped_adaptive_aux | 2 | 2 | 0.866 | 0.866 | 0.181 | 0.882 / 0.882 / 0.162 | 0.500 / 0.500 | 0.500 | 0.044 / 0.044 |
| looped_adaptive_aux | 2 | 3 | 0.811 | 0.811 | 0.153 | 0.869 / 0.869 / 0.145 | 0.500 / 0.500 | 0.500 | 0.060 / 0.060 |
| looped_adaptive | 0 | 2 | 0.533 | 0.533 | 0.150 | 0.511 / 0.511 / 0.160 | 0.500 / 0.500 | 0.500 | 0.050 / 0.050 |
| looped_adaptive | 0 | 3 | 0.625 | 0.625 | 0.137 | 0.623 / 0.623 / 0.153 | 0.500 / 0.500 | 0.500 | 0.017 / 0.017 |
| looped_adaptive | 1 | 2 | 0.587 | 0.587 | 0.173 | 0.550 / 0.550 / 0.178 | 0.500 / 0.500 | 0.500 | 0.047 / 0.047 |
| looped_adaptive | 1 | 3 | 0.612 | 0.612 | 0.151 | 0.593 / 0.593 / 0.158 | 0.500 / 0.500 | 0.500 | 0.060 / 0.060 |
| looped_adaptive | 2 | 2 | 0.530 | 0.530 | 0.164 | 0.530 / 0.530 / 0.168 | 0.500 / 0.500 | 0.500 | 0.034 / 0.034 |
| looped_adaptive | 2 | 3 | 0.591 | 0.591 | 0.150 | 0.593 / 0.593 / 0.153 | 0.500 / 0.500 | 0.500 | 0.063 / 0.063 |
| looped_r8 | 0 | 2 | 0.497 | 0.497 | 0.183 | 0.435 / 0.435 / 0.187 | 0.500 / 0.500 | 0.500 | 0.040 / 0.040 |
| looped_r8 | 0 | 3 | 0.565 | 0.565 | 0.161 | 0.548 / 0.548 / 0.164 | 0.500 / 0.500 | 0.500 | 0.067 / 0.067 |
| looped_r8 | 1 | 2 | 0.467 | 0.467 | 0.157 | 0.455 / 0.455 / 0.187 | 0.500 / 0.500 | 0.500 | 0.050 / 0.050 |
| looped_r8 | 1 | 3 | 0.605 | 0.605 | 0.144 | 0.591 / 0.591 / 0.158 | 0.500 / 0.500 | 0.500 | 0.043 / 0.043 |
| looped_r8 | 2 | 2 | 0.497 | 0.497 | 0.185 | 0.466 / 0.466 / 0.187 | 0.500 / 0.500 | 0.500 | 0.034 / 0.034 |
| looped_r8 | 2 | 3 | 0.545 | 0.545 | 0.169 | 0.573 / 0.573 / 0.156 | 0.500 / 0.500 | 0.500 | 0.050 / 0.050 |

Key: the supervised binary probe has test accuracy 0.5 and AUROC 0.5 (all weights shrink to ~0 because the classes are identical); the density monitor has held-out AUROC 0.5 with TPR=FPR at the 95% threshold; the semantic probe reads patched states as donor iterates with the *exact same accuracy* as clean donor states, while disagreeing with the recipient prompt's iterate x_t^R at a high rate.

## Caveats (short list; full version in `phase3/MONITORING_NOTES.md`)

- Toy pointer-chasing task (domain size 6, 40k-param models); no hidden goals, deception, or safety claim. This is a causal-monitoring methodology toy.
- Patching is query-position residual-only; no persistent K/V cache exists in this architecture, and earlier token positions cannot attend to the later QUERY position.
- The patched state is donor-contextual (encodes more than the bare value x_t^D); low patched-target rates reflect genuine donor-context/continuation leakage, quantified via donor_cont and donor_clean columns.
- AUROC = 0.5 for state-only monitors holds because the patched state is literally an in-distribution clean donor state; it does not claim anything about monitors with prompt/context access.
- The hidden-state corruption probe (E2.7) is exploratory, seed-0/3-seed small n, linear probe on one residual position; it is not a deployed detector.

