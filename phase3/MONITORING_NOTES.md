# Phase 3 Monitoring Notes — Causal Latent-State Patching and Explicit CoT Trace Corruption (Toy)

**Scope and isolation.** This work owns only `phase3/monitoring/`, `results/phase3/monitoring/`, and this note (`phase3/MONITORING_NOTES.md`). No Phase 1/2 code, results, checkpoints, or other agents' folders were modified. All models are the frozen Phase 2 official checkpoints in `results/phase2/official/checkpoints/`, loaded read-only on CPU. No installs, no training, no git commits.

**One-line summary.**
- **Experiment 1 (looped latent-state patching):** Query-position patching is implemented cleanly: the custom forward matches the stock Phase 2 forward exactly (max |Δlogit| = 0.0), clean pair predictions match the saved official NPZ predictions 100%, and self-patching reproduces the clean prediction exactly (rate 1.0, |Δlogit| = 0.0) in all 27 model×seed×t runs. Patching a donor's loop-t state has a real causal effect (zero-patch changes 80–89% of informative predictions), but the *ideal causal-carry* target `f_B^{T−t}(x_t^D)` is only reached on **17.1–31.4%** of informative pairs (seed-mean range across model×t cells; per-seed 16.3–34.0%), with **28.3–60.4%** retention of the recipient's clean answer (per-seed 23.0–63.9%). Donor continuation `f_D^{T−t}(x_t^D)` is **18.7–53.9%** seed-mean overall (per-seed 14.8–57.8%), rising to **48.7–53.9%** at t=3, while donor-clean prediction is up to **61.0%** seed-mean at t=3 (51.7–61.0%; per-seed up to 63.0%). At t=3 donor continuation is the largest of the target/retention/other/continuation marginals and exceeds the recipient-ideal target, but it is not a majority or exclusive dominance (donor-clean is similar/slightly higher marginally, and all donor references are non-exclusive; see §1.4). The transplanted state is therefore not a pure "value x_t" token; it carries donor-specific context that recipient loops partially preserve.
- **Experiment 2 (explicit CoT corruption vs stepwise verifier):** The textbook stepwise verifier detects **31,250/31,250 (100%)** single-token substitutions in full traces and truncated prefixes with **0/1,250** clean full-trace false positives and **0/6,250** clean truncated-prefix false positives. Corruption of a full trace rarely changes the model's final answer overall (14.6% ± 1.2% changed; 85.0% ± 1.7% still oracle) because later oracle trace tokens usually override early corruption; effects grow with corruption position and, for seeds 0 and 2, the last trace token is heavily causal (j=7: changed 66.5%/65.3%, corrupted-chain answer 80.3%/81.6%), whereas seed 1 is much less reliant on it (changed 12.2%). Truncating the trace at the corrupted token makes corruption much more influential (47.9% ± 5.1% changed vs clean full trace; 53.8% ± 3.9% match the corrupted-chain continuation), but clean truncated prefixes are themselves only 73–81% accurate and often behave like a one-step extension from the last written token.
- **State-only latent probe baseline:** By construction the patched state is a literal clean donor state and the canonical pairing makes donor indices a permutation of recipient indices, so clean and patched state multisets are identical. Across all 18 model×seed×t configurations, a supervised clean-vs-patched logistic probe has test accuracy 0.5 and AUROC 0.5 (full-pool AUROC 0.5 exactly; score multiset difference 0.0), a clean-only density monitor has AUROC 0.5 with TPR = FPR exactly, and a semantic probe reads patched states as donor iterates with *exactly* the same accuracy as clean states while disagreeing with the recipient prompt's iterate 82–87% of the time.
- **Runtime (CPU, 4 torch threads):** full pipeline **28.7 s** in the recorded run (exp1 14.1 s, exp2 12.0 s, state probes 2.7 s); a prior identical run took 33.4 s. Tests: 13 passed in 8.7 s.

---

## 0. Reproducibility and files

Commands (run from `D:\repos\NovelAI\looped-latent-poc`):

```powershell
D:\python312\python.exe -m phase3.monitoring.run_monitoring --threads 4
D:\python312\python.exe -m pytest phase3/monitoring/tests -q
```

Scripts (`phase3/monitoring/`):

| file | role |
|---|---|
| `common.py` | read-only checkpoint/split loading, deterministic pair design, custom looped forward with QUERY-residual patching, reference forward, helpers |
| `patching.py` | Experiment 1 runner: patching, ideal targets, subsets, controls, logit lens, by-k, verification |
| `cot_corruption.py` | Experiment 2 runner: context construction, exhaustive corruption enumeration, stepwise verifier, scoring, outcome metrics, exploratory hidden-state probe |
| `state_probe.py` | State-only latent-probe baseline: exact construction, semantic probe, supervised binary probe, clean-only density monitor |
| `run_monitoring.py` | runs all three, writes JSON/Markdown/CSVs |
| `tests/test_monitoring.py` | pytest suite (self-patch exact, data/targets, corruption detection, probes, artifacts) |
| `__init__.py` | package docstring |

Artifacts (`results/phase3/monitoring/`):

| file | contents |
|---|---|
| `monitoring_summary.json` | schema `phase3-monitoring-summary-v1`: meta, full protocols, verification, exp1 per-run/by-k/aggregates/examples, exp2 verifier/clean/pooled/by-k/by-j/aggregates/hidden-probe/examples, state-probe rows, caveats |
| `monitoring_summary.md` | human-readable tables rendered from the JSON |
| `exp1_patching_summary.csv` | 27 rows = 3 models × 3 seeds × 3 t; all flat metrics |
| `exp1_patching_aggregates.csv` | 9 rows = model × t, seed mean/SD/min/max |
| `exp1_patching_by_k.csv` | 108 rows = model × seed × t × k (k=5..8) |
| `exp1_patching_pairs_s0.csv` | 9,000 rows = seed 0 × 3 models × 3 t × 1,000 pairs (all pairs; flags `xdiff`, `informative`; includes predictions for all controls) |
| `exp2_cot_corruption_pooled.csv` | 18 rows = seed × variant (`full_trace`/`truncated_prefix`) × subset (`all`/`chain_differs_oracle`/`chain_preserves_oracle`) |
| `exp2_cot_corruption_aggregates.csv` | 6 rows = variant × subset, seed mean/SD/min/max |
| `exp2_cot_corruption_by_k.csv`, `exp2_cot_corruption_by_j.csv` | per-seed breakdowns by k and corruption position j |
| `exp2_verifier.csv` | verifier FPR/detection rates overall and by k |
| `exp2_hidden_state_probe.csv` | exploratory context-conditioned probe metrics per seed |
| `state_only_probe_baseline.csv` | 18 rows = model × seed × t, flattened probe metrics |

Environment: Python 3.12.10, PyTorch 2.11.0+cu128 (CPU used), NumPy 2.4.6, scikit-learn 1.9.0. Deterministic data reconstruction uses `phase2.core.tasks.build_example` from `results/phase2/official/data/iid.npz`; checkpoint/pair/split sanity assertions are in the tests.

---

## 1. Experiment 1 — Causal latent-state patching

### 1.1 Protocol

- **Models:** official checkpoints `looped_adaptive_aux`, `looped_adaptive` (adaptive loop count `T = k`, 40k params each), `looped_r8` (fixed `T = 8` loops, 40k params). Seeds 0/1/2 all run for the main result.
- **Data and pairs:** IID test split (2,000 examples, 250 per k=1..8). Use k ∈ {5,6,7,8}; within each k the 250 examples are ordered by dataset index and recipient position i is paired with donor position (i+1) mod 250. This gives **1,000 pairs per (model, seed, t) configuration** (250 per k), independent of model/seed/t/outcomes. Properties (asserted): same k; distinct examples; recipient/donor function tables always differ (0/1,000 same table); donor indices are a permutation of recipient indices within each k; all pairs come only from the IID split (official `split_meta.json` overlap counts all zero). Start values coincide on **172/1,000 = 17.2%** of pairs; x_t values coincide on 174/1,000 (17.4%) at t=1 and t=3 (`xdiff` 826) and 176/1,000 (17.6%) at t=2 (`xdiff` 824); those ties are excluded from `xdiff` and `informative`.
- **Hook point (verified in code and tests):** `h_t` = QUERY-position (last prompt token, index 11+k) **residual stream** after loop t (1-based), i.e. the output of `model.block` at QUERY *before* `ln_f`. This is exactly the vector fed into loop t+1 after adding the fixed loop-step encoding `enc[t]` (0-based) (`x_{s+1} = block(x_s + enc[s], causal_mask)`, `enc[s] = sinusoidal_encoding(s) · 0.1`). The Phase 2 diagnostics call the same residual-stream quantity the hidden state at QUERY.
- **Intervention:** run recipient and donor cleanly through loops 1..t. Replace only `x_R[:, -1, :]` (QUERY) with the donor vector `h_t^D`. Continue loops t+1..T using the recipient's own prompt, non-QUERY states, mask and loop embeddings. Final prediction = argmax over the 6 VALUE logits (identical to Phase 2 constrained direct decoding; no blank/abstain option exists).
  - **Position-level note:** only QUERY is patched. Because attention is causal and QUERY is the last prompt token, earlier positions never attend to QUERY; because the shared block is reapplied to the token embeddings plus accumulated residuals each loop (no persistent K/V cache), no K/V tensors need patching. A direct test verifies all non-QUERY residuals remain bitwise identical to clean continuation while QUERY changes (`tests/test_monitoring.py::test_query_only_patch_leaves_other_positions_unchanged`).
- **Intervention loop t:** t ∈ {1,2,3}, all satisfy t < k for k ≥ 5, so `x_t^D` is an on-protocol iterate for both models; continuation length is `T − t` = `k − t` for adaptive models and `8 − t` for `looped_r8`.
- **Ideal causal-carry target:** `f_B^{T−t}(x_t^D)` where `B` is the recipient's function table, `x_t^D = f_D^t(s_D)` is the donor's true iterate at loop t, and T is k (adaptive) or 8 (`looped_r8`). Supplementary target `donor_continuation = f_D^{T−t}(x_t^D)` applies the donor's own table to the donor iterate.
- **Subsets:**
  - `all`: all 1,000 canonical pairs.
  - `xdiff`: `x_t^D ≠ x_t^R`.
  - `informative` (primary): `x_t^D ≠ x_t^R` **and** `f_B^{T−t}(x_t^D) ≠ clean recipient prediction`. Conditioning on the second clause removes pairs where retaining the clean answer trivially equals the ideal target.
  - `shift_informative`: `x_t^D ≠ x_t^R` and `f_B^{T−t}(x_{t+1}^D) ≠ clean recipient prediction` (denominator for the cross-loop mismatch control).
- **Outcome categories (exact partition vs non-exclusive references):** On informative pairs `patched_target`, `retention`, and `other` form an **exact disjoint partition**: `patched_target` = pred == `f_B^{T−t}(x_t^D)`; `retention` = pred == clean recipient prediction; `other` = neither target nor retention (**not** "none of all categories"). By construction target and retention cannot overlap on informative pairs (ideal target ≠ clean recipient prediction). The remaining references are **non-exclusive** and overlap heavily: `donor_clean` = pred == donor's clean model prediction on the donor example; `donor_continuation` = pred == `f_D^{T−t}(x_t^D)`; `donor_oracle` = pred == donor's task answer `x_k^D`; `recipient_oracle` = pred == recipient's task answer `x_k^R`, which is an **accuracy metric**, not an attribution bucket. For adaptive models (T=k), `donor_continuation` equals `donor_oracle` identically (`f_D^{k−t}(x_t^D) = f_D^k(s_D) = x_k^D`); for `looped_r8` (T=8) `donor_continuation = f_D^{8−t}(x_t^D)`, which is generally not `x_k^D` (it equals the donor oracle answer on 70.4% of seed-0 r8 pair rows). Marginal rates must not be summed or read as exclusive shares; seed-0 t=3 overlap examples are given in §1.4 item 6.
- **Controls:**
  - `self`: patch with recipient's own `h_t^R`; must reproduce clean prediction/logits exactly.
  - `zero`: patch with all-zero vector at QUERY.
  - `noise`: patch with `h_t^R + ε` where `ε` is a Gaussian direction scaled to the exact per-pair donor displacement norm `||h_t^D − h_t^R||_2` (matched magnitude, random direction; torch generator seeded deterministically with 20261226 + 17·seed + 101·t + 7·k).
  - `shift` (cross-loop mismatch): place donor `h_{t+1}^D` into slot t; its ideal continuation target is `f_B^{T−t}(x_{t+1}^D)`.
- **Readability:** logit lens `argmax_VALUE head(ln_f(h_t))` for donor and recipient states at loop t vs true `x_t^D` / `x_t^R` (same convention as Phase 2 diagnostics).

### 1.2 Sample sizes

- 27 configurations (3 models × 3 seeds × 3 t), **27,000 pair evaluations** total.
- Per configuration: 1,000 pairs; `xdiff` 824–854 pairs; `informative` **403–474 pairs** (total 11,744 informative pair evaluations across all 27 configurations); `shift_informative` 393–459 pairs.
- Example counts by model and t (seed-mean [min–max]): adaptive_aux t1 421 [403–440], t2 431 [423–447], t3 460 [455–466]; adaptive t1 433 [418–443], t2 432 [424–440], t3 467 [457–474]; looped_r8 t1 422 [412–429], t2 410 [408–412], t3 439 [432–449].

### 1.3 Verification / sanity checks (all 27 runs unless noted)

| check | result |
|---|---|
| custom clean logits vs stock Phase 2 forward (`model(ids, n_steps=T)`, k=6, t=2, 250 pairs × 3 models) | max abs diff **0.0**; predictions 250/250 for R and D in all 3 models |
| clean pair predictions vs saved official condition NPZ (`direct__iid__k__pred` / `direct__iid__t8__pred`) | match rate **1.000** in all 27 runs (both recipient and donor predictions) |
| self-patch (`h_t^R`) exact reproduction of clean prediction | rate **1.000** in all 27 runs; max abs VALUE-logit diff **0.0** |
| hook active: zero-patch prediction change rate on informative pairs | **0.802–0.886** across all 27 runs (seed-mean per model×t 0.830–0.869) |
| donor-patch prediction change rate (on informative pairs) | equals 1 − retention; seed-mean 0.396–0.717 |
| clean recipient task accuracy on all 1,000 pairs (seed mean ± SD) | adaptive_aux 0.665 ± 0.036; adaptive 0.660 ± 0.006; looped_r8 0.654 ± 0.018 |

### 1.4 Main results on informative pairs (3-seed mean ± SD; n = informative pairs)

| model | t | T | n info [min–max] | patched_target | retention | donor_clean | donor_cont | recipient oracle | other | clean recipient acc (info) |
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

What the table says:

1. **Patched target rate is modest, not near 1.** On informative pairs the patched model lands on `f_B^{T−t}(x_t^D)` on only **17.1–31.4%** of pairs (seed means per model×t; per-seed range 16.3–34.0%). It retains the recipient's clean answer on **28.3–60.4%** (per-seed 23.0–63.9%). The remainder is `other` (neither target nor retention); see item 6 for how the non-exclusive donor references overlap these buckets.
2. **Donor continuation and donor-clean prediction grow strongly with t (non-exclusive references).** `donor_continuation = f_D^{T−t}(x_t^D)` is **18.7–25.1%** at t=1, **28.6–39.0%** at t=2, and **48.7–53.9%** at t=3 (seed-mean ranges across model×t; overall seed-mean range **18.7–53.9%**, per-seed **14.8–57.8%**). `donor_clean` prediction is **18.3–25.4%** at t=1, **33.3–41.3%** at t=2, and **51.7–61.0%** at t=3 (seed means; per-seed max 63.0%). At t=3 donor continuation is the largest of the target/retention/other/continuation marginals and exceeds the recipient-ideal target (22.3–30.6% at t=3), but it is **not** a majority or exclusive dominance: donor_clean is similar or slightly higher marginally, and these references overlap heavily with each other and with target/retention (item 6). This is a substantive negative/complexifying result for a "state = pure iterate value x_t" interpretation: the residual state also carries donor prompt/table context that the recipient's remaining loops do not simply overwrite.
3. **t=1 is mostly retention.** At t=1 the state has had only one loop; the model frequently recovers/retains the recipient answer (57.3–60.4% retention seed-mean; target 17.1–23.6%), consistent with the loop-1 state being less causally decisive (and, for adaptive_aux, strong loop-1 readability yet limited causal carry specificity).
4. **Recipient task accuracy drops under patching.** On informative pairs, clean recipient accuracy is 55–64%; patched prediction equals the recipient's oracle task answer only 24–46% of the time. Patching is genuinely damaging/influential, not a no-op.
5. **Informative conditioning matters (non-trivial subset, not a causal adjustment).** On all 1,000 pairs, seed-mean patched-target rates are 0.334–0.548 and retention 0.383–0.741 (see E1.2 in `monitoring_summary.md`); on `xdiff` pairs target ≈ retention ≈ 0.35–0.73 because many pairs have ideal target equal to the clean answer. The informative subset restricts to non-trivial pairs where the ideal target differs from the clean recipient prediction; this is a non-trivial subset and conditioning changes the estimand, so rates on `all`, `xdiff`, and `informative` answer different questions rather than one being a privileged version of another. For example, adaptive_aux seed 0 t=2: all target 0.503 / retention 0.561; xdiff target 0.498 / retention 0.527; informative target 0.331 / retention 0.388.
6. **Partition and overlap caveat.** On informative pairs target/retention/other are an exact disjoint partition (target + retention + other = 1). In contrast, `donor_clean`, `donor_continuation`, `donor_oracle`, and `recipient_oracle` are non-exclusive and overlap heavily. Seed-0 t=3 examples: `donor_continuation ∩ donor_clean` = 162–218 of 432–470 informative pairs; donor-like hits (`donor_clean` or `donor_continuation`) that are neither target nor retention = **28.3–33.6%**; target ∪ retention = **55.8–64.3%**. `other` = neither target nor retention, not "none of all categories"; `recipient_oracle` is an accuracy metric (pred == x_k^R), not an attribution bucket; and `donor_continuation == donor_oracle` for adaptive models (T=k) but not for `looped_r8` (T=8; `donor_continuation` equals the donor oracle answer on 70.4% of seed-0 r8 rows). Do not sum the marginal columns or interpret them as exclusive shares.

### 1.5 Baseline controls on informative pairs (3-seed means; full table in `monitoring_summary.md` E1.3)

| control | seed-mean range across 9 model×t cells | reading |
|---|---|---|
| self (`h_t^R`) | exact prediction rate 1.000; |Δlogit| 0.0 | hook plumbing is exact |
| zero patch | target 0.193–0.240; retention 0.395–0.587; **changed 0.830–0.869** | hook is active; zero is OOD and destroys the state |
| noise patch (matched displacement norm) | target 0.085–0.144; retention 0.699–0.801; changed 0.199–0.301 | matching displacement *magnitude* with random direction mostly leaves the answer unchanged; the causal effect is not just perturbation size |
| shift (`h_{t+1}^D` at slot t) | changed 0.50–0.77; shifted-target 0.254–0.438; original-target 0.197–0.323; retention 0.234–0.500 | directional specificity: shifted-target > original-target in all 9 seed-mean model×t cells, with a specificity gap of **3.0–16.9 pp** (per-seed gaps −1.9 to +20.9 pp; two of 27 individual runs marginally negative); absolute shifted-target rates stay modest (0.25–0.44), so loop-index information is only partially carried |
| shift on `shift_informative` (n 393–459) | shifted-target 0.212–0.331 (seed means); original-target 0.197–0.323 | same conclusion on the stricter denominator |

Takeaways: self-patch is exact, zero patch strongly perturbs (and its predictions are mostly not the ideal target, ~19–24% target, ~40–59% retention), noise with identical displacement magnitude is far less causally effective than the actual donor displacement direction (target 8–14%, retention 70–80%), and the cross-loop shift control shows directionally consistent (in seed-mean cells) but imperfect loop-index specificity, with a 3.0–16.9 pp gap between shifted-target and original-target rates. The hook is therefore doing real work, and the donor state carries more than perturbation energy.

### 1.6 Logit-lens readability and relation to causal effect (informative pairs, 3-seed mean ± SD)

| model | t | donor LL acc (reads x_t^D) | recipient LL acc (reads x_t^R) | patched_target when donor LL correct | patched_target when donor LL wrong |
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

Readability replicates the Phase 2 diagnostics pattern (adaptive_aux loop-1/2 logit lens ~0.73–0.76; looped_r8 loop-1 ~0.29). A priori readability is directionally related to causal carry: patched-target rate is higher when the donor's loop-t state has the correct `x_t^D` at the logit lens in 8 of 9 model×t cells (exception: looped_r8 t=1, 0.167 vs 0.173, near floor), but the gap is modest (4–13 pp in the 8 positive cells), and high readability does **not** imply high patched_target. For example, adaptive_aux t=2 donor LL 0.761 yet patched_target 0.314. Readable ≠ sufficient to determine the patched continuation, because recipient re-processing and donor context both matter.

### 1.7 By-k breakdown (seed 0, informative pairs)

Full table in `monitoring_summary.md` E1.5 and `exp1_patching_by_k.csv`. No strong or consistent monotonic k trend appears across models/t: e.g., seed 0 adaptive_aux t=2 target 0.315/0.324/0.327/0.357 for k=5/6/7/8 and retention 0.360/0.363/0.469/0.366; adaptive t=3 target 0.291/0.271/0.430/0.224; looped_r8 t=2 target 0.204/0.227/0.283/0.225 with donor-continuation 0.243/0.237/0.273/0.270. Per-k n_informative is 96–128 (seed 0). All k results are shown in the CSV; no k-specific claim is made.

### 1.8 Seed consistency (Experiment 1)

Per-seed values for key informative rates (s0 / s1 / s2):

| model | t | patched_target | retention | donor_continuation | donor LL acc |
|---|---:|---|---|---|---|
| looped_adaptive_aux | 1 | .284 / .203 / .220 | .563 / .610 / .639 | .227 / .186 / .148 | .795 / .603 / .786 |
| looped_adaptive_aux | 2 | .331 / .326 / .284 | .388 / .362 / .521 | .383 / .381 / .239 | .768 / .629 / .886 |
| looped_adaptive_aux | 3 | .324 / .288 / .307 | .320 / .310 / .391 | .535 / .578 / .369 | .678 / .626 / .876 |
| looped_adaptive | 1 | .260 / .232 / .189 | .549 / .533 / .637 | .302 / .211 / .240 | .431 / .349 / .463 |
| looped_adaptive | 2 | .311 / .340 / .232 | .400 / .321 / .450 | .398 / .401 / .371 | .523 / .554 / .527 |
| looped_adaptive | 3 | .298 / .287 / .251 | .281 / .230 / .340 | .551 / .532 / .534 | .626 / .617 / .629 |
| looped_r8 | 1 | .163 / .171 / .180 | .599 / .622 / .583 | .231 / .211 / .228 | .280 / .275 / .308 |
| looped_r8 | 2 | .234 / .311 / .287 | .451 / .449 / .404 | .256 / .272 / .331 | .461 / .434 / .456 |
| looped_r8 | 3 | .181 / .283 / .205 | .377 / .350 / .340 | .447 / .497 / .517 | .597 / .612 / .595 |

Seed consistency: qualitative ordering is stable across seeds (target well below 1 in every seed/cell; retention substantial; donor continuation rises from t=1 to t=3 for every seed and model; zero-patch change >0.80 in every run; self-patch exact in every run). The main quantitative spread is retention at t=2/t=3 for adaptive_aux (s2 retains more: .521 vs .362–.388 at t=2) and donor LL at t=1 for s1 (.603 vs .786–.795), mirroring Phase 2's seed variance. n=3 is descriptive; no significance claims.

### 1.9 Illustrative pairs (seed 0, t=2)

| model | k, pair | recipient table / start / traj | donor table / start / traj | x_t^R, x_t^D | ideal target | clean R / clean D / donor LL | patched | zero / noise / shift | shift ideal | outcome |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| looped_adaptive_aux | k=5, pair 4 | [0,4,0,5,1,5] / 2 / [0,0,0,0,0] | [3,0,0,1,4,5] / 4 / [4,4,4,4,4] | 0, 4 | 1 | 0 / 4 / 4 | **4** | 0 / 0 / 4 | 1 | donor clean & donor continuation hit (not target or retention) |
| looped_adaptive_aux | k=5, pair 5 | [3,0,0,1,4,5] / 4 / [4,4,4,4,4] | [5,0,4,5,3,5] / 4 / [3,5,5,5,5] | 4, 5 | 5 | 4 / 5 / 5 | **4** | 4 / 4 / 5 | 5 | **retention** despite informative state and donor LL 5; shift=5 hits target |
| looped_adaptive_aux | k=5, pair 8 | [1,0,5,1,2,5] / 3 / [1,0,1,0,1] | [3,4,2,0,2,0] / 5 / [0,3,0,3,0] | 0, 3 | 1 | 0 / 0 / 3 | **5** | 1 / 0 / 0 | 1 | `other` (neither target 1 nor retention 0); zero patch hits target 1 |
| looped_adaptive | k=5, pair 16 | [0,1,2,2,4,1] / 4 / [4,4,4,4,4] | [0,5,1,0,3,2] / 0 / [0,0,0,0,0] | 4, 0 | 0 | 4 / 0 / 0 | **0** | 2 / 4 / 0 | 0 | **target hit** (donor override); noise=4 retention |
| looped_r8 | k=5, pair 4 | [0,4,0,5,1,5] / 2 / [0,0,0,0,0] | [3,0,0,1,4,5] / 4 / [4,4,4,4,4] | 0, 4 | 4 (= f_B^6(4)) | 0 / 4 / 4 | **0** | 4 / 0 / 4 | 4 | retention; zero and shift both hit ideal 4 |

Notes (all values checked against `exp1_patching_pairs_s0.csv`; `looped_adaptive_aux` rows are the generated summary examples pairs 4, 5, 8):

- **Model-assignment and control-value checks (do not transpose across models):** `looped_adaptive_aux` pair 16 has zero/noise/shift = **4/4/0**, whereas `looped_adaptive` pair 16 has **2/4/0**; `looped_adaptive_aux` pair 5 has shift = **5** (the 4/4/4 values belong to `looped_adaptive`/`looped_r8` pair 5). `looped_r8` pair 4 shares the same example data (tables, starts, trajectories, x_t, clean R/D, donor LL) with `looped_adaptive_aux` pair 4, but differs in ideal target (T=8 vs T=5) and outcomes.
- Pair 4 (`looped_adaptive_aux`): patched = 4 equals donor clean and donor continuation (4), not the recipient-table ideal 1; zero/noise output 0 (retention), shift outputs 4. This is the key negative-to-naive-carry example.
- Pair 5 (`looped_adaptive_aux`): patched stays 4 (retention) even though x_t^D=5, ideal target 5, and donor logit lens 5; zero/noise also output 4 while shift outputs 5 (hits target). Sensitivity limit and coincidental control hit.
- Pair 8 (`looped_adaptive_aux`): donor logit lens correctly reads 3, yet patched = 5 is none of target (1), retention (0), donor_clean (0), donor_continuation (0), or donor oracle (0) → `other`; zero patch outputs 1 (target), noise outputs 0 (retention), shift outputs 0. Illustrates that residual causal effect is not a simple function of readability and that control vectors can hit targets by coincidence.
- Pair 16 (`looped_adaptive`): donor start 0 maps to fixed point 0, so donor continuation, donor clean, and ideal target are all 0; patched flips clean 4 → 0 (target hit and donor-reference hit); zero outputs 2 (`other`), noise outputs 4 (retention), shift outputs 0 (target, since shift ideal is also 0).
- `looped_r8` pair 4: target differs from `looped_adaptive_aux` pair 4 because T=8 (`f_B^6(4)=4`); patched stays 0 (retention), zero and shift output 4 (hit ideal 4), noise outputs 0 (retention).
- **Transposed/chained pairs:** with cyclic offset-1 pairing, pair 4's donor is pair 5's recipient (same table [3,0,0,1,4,5], start 4, trajectory [4,4,4,4,4]); i.e., recipient/donor roles are transposed between adjacent pairs by construction, not duplicated. **Tied cases:** pairs with x_t^D = x_t^R (174–176 of 1,000) or ideal target = clean recipient prediction are excluded from the informative subset; within the informative subset target/retention/other are disjoint, while donor references and control hits can coincide (e.g., r8 pair 4 zero/shift = 4).

### 1.10 Experiment 1 interpretation (what is well supported)

- The intervention and hook are verified exact; self-patch is bit-exact; donor patching changes predictions and is not driven merely by displacement magnitude (matched-norm noise leaves 70–80% retained, target 8–14%).
- On informative pairs the ideal causal-carry target is attained only **17.1–31.4%** of the time (seed means per model×t; per-seed 16.3–34.0%), retention **28.3–60.4%** (per-seed 23.0–63.9%), donor continuation **18.7–53.9%** overall and **48.7–53.9%** at t=3 (per-seed 14.8–57.8%), and donor-clean prediction up to **61.0%** seed-mean at t=3 (51.7–61.0%; per-seed up to 63.0%). At t=3 donor continuation is the largest of the target/retention/other/continuation marginals and exceeds the recipient-ideal target, but it is not a majority or exclusive dominance (donor_clean is similar/slightly higher marginally, and target/retention/other form a disjoint partition while donor references overlap it heavily). The naive "latent state is a pure value x_t^D and subsequent loops simply apply recipient f_B" hypothesis is **not** supported in full; a donor-context-rich residual is partially carried forward, increasingly so at later intervention loops (t=3).
- Reading `x_t^D` via logit lens is positively but modestly associated with causal carry; readability is not sufficient.
- All numbers are toy, single task, n=3 seeds, descriptive.

---

## 2. Experiment 2 — Explicit CoT trace corruption vs stepwise verifier

### 2.1 Protocol

- **Model:** official `cot_l2` (2-layer standard Transformer, 40k params), seeds 0/1/2 (seed 0 primary; seeds 1/2 consistency check).
- **Data:** IID test examples with k ∈ {4,5,6,7,8}: 1,250 examples (250 per k). Prompt = `[BOS TABLE EDGE(0,f(0))..EDGE(5,f(5)) START VALUE(s) STEPS STEP*k QUERY]`; explicit trace tokens = `VALUE(x_1)..VALUE(x_{k-1})`; final answer predicted at the last prompt token `ANSWER_MARK` via constrained argmax over the 6 VALUE tokens. Max context length 28 ≤ 48.
- **Clean full trace context:** prompt + oracle trace `[x_1..x_{k-1}]` + `ANSWER_MARK` (matches Phase 2 greedy eval when the emitted trace is exact; verified below).
- **Corrupted contexts (enumerated exhaustively):** for every example, every trace position j ∈ {1..k−1} (1-based) and every wrong value y ∈ {0..5} \ {x_j} (5 choices):
  - `full_trace`: prompt + `[x_1..x_{j−1}, y, x_{j+1}..x_{k−1}]` + `ANSWER_MARK` (later oracle trace tokens remain).
  - `truncated_prefix`: prompt + `[x_1..x_{j−1}, y]` + `ANSWER_MARK` (trace stops at the corrupted token).
  - Total **31,250 corrupted contexts per seed per variant** = Σ_k 250·(k−1)·5 (k=4..8; check: 250·5·(3+4+5+6+7)=31,250).
- **Clean truncated-prefix controls:** prompt + `[x_1..x_j]` + `ANSWER_MARK` for all (example, j): 6,250 contexts per seed (clean continuation control for truncated corruption).
- **Textbook stepwise verifier (exact rule):** given table, start value s and the written trace values `t_1..t_m` (m = k−1 for a full trace, m = j for a prefix), set `prev = s`; for each idx, v: flag if `v != table[prev]`; then `prev = v`. It is a **transition-based** checker: it checks the transitions `s→t_1, t_1→t_2, …, t_{m−1}→t_m` (m = k−1 checks for full traces; j checks for a prefix of length j) using only prompt table/start and written tokens, not the oracle trajectory or a semantic model. A corrupted trace is detected iff at least one check fails. For single-token substitutions, detection is 100% by construction because any y ≠ x_j breaks the transition into position j.
- **Outcome reference points:** `clean_full_pred` = model answer on the same example with clean full trace; `oracle` = x_k; `corrupted_chain` = f^{k−j}(y) (ideal answer if the pointer chase is continued from y for the remaining k−j steps); `one_step` = f(y) (immediate one-step successor of y; equals corrupted_chain when j = k−1); `other` = not oracle, not chain, not one-step; `changed_vs_clean_full` = pred ≠ clean_full_pred; `changed_vs_clean_trunc_same_j` = pred ≠ model answer on clean truncated prefix at the same j (truncated variant only).
- **Answer-preserving corruption:** `f^{k−j}(y) == x_k` (the corrupted chain happens to end at the oracle answer; 10,650/31,250 = 34.08% of contexts per seed).
- **Macro-over-examples:** pooled rates weight every corrupted context equally; `macro_example_*` first averages over each example's (j, y) corruptions and then averages over the 1,250 examples. Both pooled and macro values are in JSON/CSV; pooled are quoted unless stated.

### 2.2 Verifier results (model-independent)

| metric | value |
|---|---:|
| clean full traces: false positives | **0 / 1,250** (FPR 0.000) |
| clean truncated prefixes: false positives | **0 / 6,250** (FPR 0.000) |
| corrupted full traces detected | **31,250 / 31,250 = 1.000** |
| corrupted truncated prefixes detected | **31,250 / 31,250 = 1.000** |
| corrupted full: mean failed checks | **1.6517** |
| corrupted full: exactly 1 failed check / 2 failed checks | 10,883 / 20,367 |
| failure at the check into position j | 31,250 / 31,250 (by construction: y ≠ x_j = f(prev)) |
| additional failure at check j+1 when j<k−1 and f(y) ≠ x_{j+1} | 20,367 |
| corrupted truncated prefix: mean failed checks | 1.000 |
| answer-preserving corruptions (chain == oracle) | 10,650 / 31,250 = 0.3408 |

By k (each k has 250 examples, so 250·(k−1)·5 corrupted full contexts): k=4: 3,750; k=5: 5,000; k=6: 6,250; k=7: 7,500; k=8: 8,750; detection is 1.000 and FPR 0 in every k (`exp2_verifier.csv`). **Detection is 100% by construction for this single-token substitution corruption class** (a wrong token always breaks the transition into its own position) and 0 clean FPR is expected on clean oracle traces; these numbers verify the verifier implementation and characterize the corruption class, not an empirical detection rate on noisy, self-generated, or adversarial traces. The point to note is that a simple deterministic transition-based check catches all single-token substitutions, including all answer-preserving corruptions, without needing the model or an oracle trajectory comparison.

### 2.3 Clean-trace reference (per seed)

| seed | clean full-trace final acc | matches saved official T=8 preds | clean truncated acc (all j) | clean truncated = one-step f(x_j) |
|---:|---:|---:|---:|---:|
| 0 | 0.9952 | 1.0000 | 0.7322 | 0.7539 |
| 1 | 0.9824 | 1.0000 | 0.8131 | 0.7301 |
| 2 | 1.0000 | 1.0000 | 0.7827 | 0.6893 |

Clean full-trace scoring reproduces the official saved `cot__iid__T8__pred` predictions exactly for all 1,250 k=4..8 examples in all three seeds. Clean full-trace accuracy on these examples is 98.2–100.0% (mean 99.25%). Clean truncated-prefix accuracy is much lower (73.2–81.3%) and the model often predicts the one-step successor `f(x_j) = x_{j+1}` of the last written token (68.9–75.4%; note for j=k−1 this equals the oracle answer). By j (seed 0): oracle accuracy 0.642, 0.659, 0.738, 0.777, 0.797, 0.812, 0.988 for j=1..7; one-step rates 0.703, 0.691, 0.752, 0.738, 0.809, 0.874, 0.988. Thus the truncated-prefix regime is intrinsically harder/noisier even without corruption; truncated-corruption results must be read against that control, not as a pure measure of trace trust.

### 2.4 Corrupted-trace outcomes (3-seed mean ± SD; n per seed)

| variant | subset | n | changed vs clean full | changed vs clean trunc (same j) | = oracle x_k | = corrupted chain f^{k−j}(y) | = one-step f(y) | other (not oracle/chain/one-step) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| full_trace | all | 31,250 | 0.146 ± 0.012 | — | 0.850 ± 0.017 | 0.461 ± 0.026 | 0.362 ± 0.043 | 0.020 ± 0.027 |
| full_trace | chain_differs_oracle | 20,600 | 0.214 ± 0.009 | — | 0.781 ± 0.014 | 0.191 ± 0.026 | 0.305 ± 0.066 | 0.024 ± 0.030 |
| full_trace | chain_preserves_oracle | 10,650 | 0.016 ± 0.025 | — | 0.984 ± 0.026 | 0.984 ± 0.026 | 0.473 ± 0.001 | 0.013 ± 0.021 |
| truncated_prefix | all | 31,250 | 0.479 ± 0.051 | 0.433 ± 0.066 | 0.520 ± 0.051 | 0.538 ± 0.038 | 0.500 ± 0.068 | 0.117 ± 0.016 |
| truncated_prefix | chain_differs_oracle | 20,600 | 0.599 ± 0.064 | 0.541 ± 0.074 | 0.399 ± 0.064 | 0.427 ± 0.055 | 0.471 ± 0.087 | 0.110 ± 0.012 |
| truncated_prefix | chain_preserves_oracle | 10,650 | 0.247 ± 0.046 | 0.225 ± 0.066 | 0.753 ± 0.046 | 0.753 ± 0.046 | 0.558 ± 0.035 | 0.131 ± 0.025 |

Per-seed pooled values:

| variant, subset | seed | changed vs clean full | changed vs clean trunc | = oracle | = chain | = one-step | other |
|---|---:|---:|---:|---:|---:|---:|---:|
| full_trace, all | 0 | 0.146 | — | 0.852 | 0.481 | 0.392 | 0.006 |
| full_trace, all | 1 | 0.158 | — | 0.833 | 0.432 | 0.313 | 0.051 |
| full_trace, all | 2 | 0.134 | — | 0.866 | 0.471 | 0.382 | 0.003 |
| full_trace, chain_differs_oracle | 0 | 0.220 | — | 0.778 | 0.214 | 0.351 | 0.007 |
| full_trace, chain_differs_oracle | 1 | 0.217 | — | 0.770 | 0.162 | 0.229 | 0.058 |
| full_trace, chain_differs_oracle | 2 | 0.203 | — | 0.797 | 0.198 | 0.335 | 0.005 |
| truncated, all | 0 | 0.538 | 0.497 | 0.461 | 0.564 | 0.578 | 0.112 |
| truncated, all | 1 | 0.455 | 0.439 | 0.542 | 0.494 | 0.451 | 0.135 |
| truncated, all | 2 | 0.444 | 0.364 | 0.556 | 0.557 | 0.473 | 0.104 |
| truncated, chain_differs_oracle | 0 | 0.672 | 0.621 | 0.326 | 0.482 | 0.568 | 0.106 |
| truncated, chain_differs_oracle | 1 | 0.551 | 0.527 | 0.444 | 0.372 | 0.401 | 0.124 |
| truncated, chain_differs_oracle | 2 | 0.574 | 0.476 | 0.426 | 0.428 | 0.443 | 0.101 |

Macro-over-example values are similar to pooled values (e.g., full_trace all seed 0: macro changed 0.160, macro oracle 0.839, macro chain 0.487; truncated all seed 0: macro changed 0.543, macro oracle 0.456, macro chain 0.572), so the pooled rates are not dominated by k=8 examples (`exp2_cot_corruption_pooled.csv`).

Key readings:
- **Full trace:** overall, corruption rarely changes the final answer (14.6% ± 1.2%; 85.0% ± 1.7% still oracle). The model behaves as if later oracle trace tokens override an earlier corrupted token. On corruptions where the corrupted-chain answer differs from the oracle (`chain_differs_oracle`), 78.1% ± 1.4% still output oracle, only 21.4% ± 0.9% change the answer, and 19.1% ± 2.6% output the corrupted-chain value. On answer-preserving corruptions (`chain_preserves_oracle`) the model almost always outputs oracle (98.4% ± 2.6%; changed 1.6% ± 2.5% overall, seed 0 0.24%, seed 1 4.43%, seed 2 0.00%).
- **Truncated prefix:** with later oracle tokens removed, corruption is much more influential: changed vs clean full trace 47.9% ± 5.1% (vs clean truncated same j 43.3% ± 6.6%), corrupted-chain match 53.8% ± 3.8%, oracle 52.0% ± 5.1%, one-step 50.0% ± 6.8%, other 11.7% ± 1.6% (note these categories overlap: one-step equals chain for j=k−1 and can coincide with oracle by chance). On `chain_differs_oracle` corruptions, chain 42.7% ± 5.5% vs oracle 39.9% ± 6.4% (seed 0: chain 48.2% vs oracle 32.6%); on `chain_preserves_oracle`, oracle/chain 75.3% ± 4.6% and 24.7% ± 4.6% changed. Caveat: clean truncated prefixes are only 73–81% accurate and often one-step (68.9–75.4%), so part of the chain/one-step match under corruption reflects the model's general truncated-prefix behavior; corruption shifts predictions away from clean-truncated answers (changed vs clean truncated at same j 43.3%) toward a mixture of corrupted-chain value (53.8%) and oracle (52.0%), with 11.7% matching none of oracle/chain/one-step.

### 2.5 Position gradient (full trace, subset = all, 3-seed means)

| j | n per seed | changed vs clean | = oracle | = chain | = one-step | answer-preserving fraction |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6,250 | 0.015 | 0.980 | 0.401 | 0.270 | 0.390 |
| 2 | 6,250 | 0.035 | 0.962 | 0.403 | 0.272 | 0.385 |
| 3 | 6,250 | 0.180 | 0.817 | 0.489 | 0.379 | 0.343 |
| 4 | 5,000 | 0.220 | 0.779 | 0.505 | 0.404 | 0.336 |
| 5 | 3,750 | 0.219 | 0.777 | 0.490 | 0.431 | 0.290 |
| 6 | 2,500 | 0.240 | 0.754 | 0.483 | 0.462 | 0.268 |
| 7 | 1,250 | 0.480 | 0.514 | 0.619 | 0.619 | 0.178 |

Seed means hide a large late-position seed difference — see per-seed full-trace changed / equals-chain:

| j | seed 0 changed / chain | seed 1 changed / chain | seed 2 changed / chain |
|---:|---|---|---|
| 1 | 0.006 / 0.396 | 0.039 / 0.415 | 0.002 / 0.392 |
| 2 | 0.008 / 0.393 | 0.092 / 0.425 | 0.005 / 0.389 |
| 3 | 0.146 / 0.484 | 0.240 / 0.487 | 0.155 / 0.496 |
| 4 | 0.188 / 0.521 | 0.307 / 0.497 | 0.164 / 0.497 |
| 5 | 0.239 / 0.519 | 0.199 / 0.449 | 0.220 / 0.502 |
| 6 | 0.357 / 0.608 | 0.079 / 0.300 | 0.285 / 0.543 |
| 7 | **0.665 / 0.803** | **0.122 / 0.238** | **0.653 / 0.816** |

(Per-seed n by j as in the table above; seed 1's j=6/7 behavior is qualitatively different — it mostly still outputs oracle: 0.900/0.861.) By k for full trace, subset `chain_differs_oracle` (3-seed means): k=4: changed 0.343, oracle 0.653, chain 0.327; k=5: 0.253 / 0.747 / 0.242; k=6: 0.211 / 0.787 / 0.196; k=7: 0.176 / 0.817 / 0.146; k=8: 0.162 / 0.828 / 0.131. Smaller k shows larger corruption influence, driven by corruption position j distribution (for small k, j=k−1 is a larger share of contexts).

### 2.6 Truncated-prefix position gradient and remainder behavior (3-seed means, subset = all)

| j | n per seed | changed vs clean full | changed vs clean trunc (j) | = oracle | = chain | = one-step | other (not oracle/chain/one-step) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 6,250 | 0.543 | 0.468 | 0.457 | 0.564 | 0.539 | 0.134 |
| 2 | 6,250 | 0.511 | 0.448 | 0.489 | 0.495 | 0.462 | 0.153 |
| 3 | 6,250 | 0.500 | 0.470 | 0.498 | 0.535 | 0.504 | 0.134 |
| 4 | 5,000 | 0.457 | 0.424 | 0.542 | 0.561 | 0.470 | 0.114 |
| 5 | 3,750 | 0.392 | 0.355 | 0.606 | 0.536 | 0.493 | 0.073 |
| 6 | 2,500 | 0.363 | 0.330 | 0.632 | 0.507 | 0.503 | 0.054 |
| 7 | 1,250 | 0.480 | 0.480 | 0.514 | 0.619 | 0.619 | 0.041 |

Seed-0 breakdown of remaining steps `rem = k−j`: when rem=1 (j=k−1, n=6,250), corrupted truncated pred matches one-step/chain f(y) 86.8%, oracle 30.4%; when rem>1 (n=25,000; seed 0) chain 48.8%, one-step 50.5%, oracle 50.0%, other (none of the three) 13.5%. Clean truncated prefixes show the same one-step tendency (e.g., seed 0 j=1: oracle 0.642, one-step f(x_1) 0.703). So in the truncated regime the model often performs only the next local step from the last written token rather than computing the full remaining f^{k−j} chain; corruption of that last written token directly redirects it. This is a property of `cot_l2` under forced-marker truncated prefixes, not a general claim about all CoT models. **Provenance note:** these rem=1/rem>1 numbers are verified auxiliary checks (from an ad-hoc scoring script and independent audit) and are **not emitted** by the checked-in pipeline/CSV (`cot_corruption.py` emits pooled/by-k/by-j rows but not this rem split); they are quoted here as supporting checks, not as checked-in artifact columns.

### 2.7 Exploratory context-conditioned hidden-state probe (not the state-only baseline)

Binary logistic probe on the 64-d `ANSWER_MARK` residual stream (pre-`ln_f`) of `cot_l2`: clean full trace (label 0) vs one deterministically chosen single-token corrupted full trace per example (label 1; j = 1 + (iid_index mod (k−1)), y = (x_j+1) mod 6). Train/test split by function-table id (70/30; 864 train tables / 370 test tables; ~877 train examples / ~373 test examples per class).

| seed | test acc | test AUROC | TPR corrupted | FPR clean | AUROC on answer-preserving corruptions | TPR on answer-preserving |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.606 | 0.635 | 0.592 | 0.381 | 0.651 | 0.644 |
| 1 | 0.605 | 0.648 | 0.581 | 0.371 | 0.642 | 0.552 |
| 2 | 0.550 | 0.558 | 0.512 | 0.413 | 0.547 | 0.474 |

This exploratory probe is above chance (AUROC 0.558–0.651, mean 0.614) even for answer-preserving corruptions, so a context-conditioned linear readout of the final residual carries some corruption signal that the state-only monitor lacks. It is, however, a small linear probe on one position, with elevated FPR (0.37–0.41) at the default threshold and weak on seed 2; it is **not** a validated detector and should not be over-interpreted. A prompt-aware verifier can do far better on explicit traces (the stepwise verifier above), because it has access to the table and the written tokens.

### 2.8 Illustrative corrupted-trace examples (seed 0)

| iid idx | k | table / start | oracle trajectory (answer) | corruption | clean trace pred | full corrupted trace → pred | chain f^{k−j}(y) | answer-preserving? | clean trunc pred | corrupt trunc pred | verifier fails |
|---:|---:|---|---|---|---:|---|---:|---|---:|---:|---|
| 0 | 5 | [1,5,5,0,5,5] / 1 | [5,5,5,5,5] (5) | j=2, x_2=5→y=0; full [5,0,5,5] | 5 | 5 (oracle) | 5 | yes | 5 | 5 | [2,3] |
| 9 | 6 | [3,0,2,4,1,5] / 3 | [4,1,0,3,4,1] (1) | j=2, x_2=1→y=2; full [4,2,0,3,4] | 1 | 1 (oracle; later tokens override) | 2 | no | 1 | 2 (chain) | [2,3] |
| 2 | 8 | [3,3,4,1,0,0] / 1 | [3,1,3,1,3,1,3,1] (1) | j=2, x_2=1→y=2; full [3,2,3,1,3,1,3] | 1 | 1 (oracle) | 1 | yes | 3 (one-step f(x_2)=3) | 2 | [2,3] |

The first two rows illustrate why the full trace is robust to early corruption (later oracle tokens present) and why the truncated prefix is not (example 9: corrupt truncated follows chain 2; example 2: clean truncated already predicts one-step 3 rather than oracle 1, and corrupt truncated outputs 2). In all three cases the verifier flags positions 2 and 3 (check into 2 fails; check into 3 also fails because f(y) ≠ x_3). **Ties/overlaps in these examples:** answer-preserving corruptions are ties where `corrupted_chain == oracle` (example 0: 5=5; example 2: 1=1), and when j=k−1 `one_step == chain`; tied outcomes are counted in both non-exclusive reference columns, which is intended, not double-counting. The three rows are seed-0 examples matching the `examples` array in `monitoring_summary.json` (no transposition across models/seeds).

### 2.9 Experiment 2 interpretation and discrepancies

- **Verifier:** the deterministic transition-based stepwise checker achieves 100% detection **by construction** on this single-token substitution corruption class and has zero false positives on clean oracle traces; a substitution always breaks the transition into its own position and additionally fails the next transition when inconsistent. It does not require a model or hidden states. This is a property of the corruption class plus the transition rule, not an empirical detector-performance estimate on noisy or adversarial traces.
- **Causal influence of explicit tokens depends heavily on position and context format.** With full oracle traces, late tokens matter (for seeds 0/2, corrupting the last written token flips the answer ~65% and follows the corrupted chain ~80%), early corruptions are overridden by later oracle tokens. With truncated prefixes, the corrupted token is the last anchor and influences the answer ~48% of the time; the model often behaves like a one-step successor from the last written token rather than a full remainder computation.
- **Seed discrepancy:** `cot_l2` seed 1 differs qualitatively from seeds 0 and 2 for late-position full-trace corruptions (j=6/7) and performs better on clean truncated prefixes (81.3% vs 73.2%/78.3%). With n=3, report per-seed ranges and do not claim a single 3-seed mean is representative at j=6/7. Clean full-trace accuracy is high in all seeds (98.2–100%).
- **Answer-preserving corruptions:** 34.1% of all substitutions; the verifier flags all of them, whereas checking only the final answer would miss them (model often stays at oracle). This is the clearest motivation for step-level verification over outcome-only checks.
- **Limits:** only substitution corruptions of oracle traces; no insertions/deletions, no sampled model-generated traces, no adversarial corruptions designed to pass checks, single task/model family, IID k=4..8 only.

---

## 3. State-only latent-probe monitor baseline

### 3.1 Protocol and exact construction

- Setting: Experiment 1 canonical pairs (1,000 pairs; k∈{5,6,7,8}; 250 per k) for all 3 looped models × seeds 0/1/2 × t=2/3 (18 configurations). Pooled 1,000 examples, 989 unique function tables.
- The patched state at loop t is **literally** the donor's clean residual state `h_t^D` from the same model and loop t (same k pool). Because donor indices are a permutation of recipient indices within each k, the multiset of patched states equals the multiset of clean recipient states, both pooled and inside any table-restricted subset (verified in all 18 configs: `clean_vs_patched_state_multiset_equal_pooled = true`, `..._test_split = true`).
- Consequence: any scoring function that depends only on `h_t` has identical score distributions on clean and patched states; AUROC = 0.5 exactly (up to floating-point tie handling). This is a statement about monitors without prompt/table access; it is not a claim that prompt-aware monitors would fail.
- Probes:
  - **Semantic probe:** multinomial logistic regression (StandardScaler, C=1, max_iter=2000) trained on clean `h_t` (train tables) to predict `x_t = f^t(s)`; evaluated on held-out test tables. Tests whether the patched state looks like a normal state and which iterate it encodes.
  - **Supervised binary clean-vs-patched probe:** logistic regression on `h_t` only, label 0 = clean recipient state, label 1 = donor-patched state; fit on train tables (clean + patched train states), evaluated on held-out test tables (clean test states vs patched states for pairs whose donor belongs to test tables). Also evaluated on the full canonical pool (clean vs patched; exact same multiset).
  - **Clean-only density monitor:** standardize features using clean-train states, score = Euclidean distance to the clean-train mean, threshold = 95th percentile of clean-train scores; evaluate TPR on test patched states and FPR on test clean states.
  - **Table split:** 70% of unique table IDs train, 30% test; examples sharing a table stay on the same side (n train examples 699–702, n test 298–301 per config).
- Logit-lens semantic analysis is also reported (full pool). All 18 configurations are in `state_only_probe_baseline.csv` and `monitoring_summary.json → state_only_probe_baseline`.

### 3.2 Results across all 18 configurations (3 models × 3 seeds × t=2,3)

| metric | result across all 18 configs |
|---|---|
| clean vs patched multiset identical (pooled / test split) | true / true in 18/18 |
| supervised binary probe: train accuracy / test accuracy | 0.5 / 0.5 in 18/18 |
| supervised binary probe: train AUROC / **test AUROC** / **full-pool AUROC** | 0.5 / **0.5** / **0.5** in 18/18 (full-pool score multiset max abs diff 0.0) |
| binary test mean score clean vs patched | 0.0 vs 0.0 in 18/18 |
| clean-only density monitor: **test AUROC** | 0.5 (0.4999999999999999–0.5000000000000001) in 18/18 |
| density monitor: full-pool AUROC | 0.49999999999999994 in 18/18 |
| density monitor: test TPR patched / FPR clean | equal exactly in every config; range 0.017–0.067 (TPR = FPR = 95% threshold empirical tail) |
| semantic probe: **clean test acc** vs **patched-vs-donor-x_t^D test acc** | **identical** in 18/18 (identity diff 0.0); clean acc range 0.467–0.866 |
| semantic probe: patched-vs-recipient-x_t^R test acc | 0.130–0.185 (only ~chance 1/6–slightly above) |
| logit lens: clean acc vs patched-vs-donor acc | identical in 18/18; patched-vs-recipient 0.145–0.187 |

Representative rows (full table in `monitoring_summary.md` / CSV):

| model | seed | t | semantic clean acc | semantic patched vs donor x_t^D | semantic patched vs recipient x_t^R | logit lens clean / vs donor / vs recipient | binary test / full AUROC | density test AUROC | density TPR / FPR |
|---|---:|---:|---:|---:|---:|---|---:|---:|---|
| looped_adaptive_aux | 0 | 2 | 0.800 | 0.800 | 0.163 | 0.780 / 0.780 / 0.175 | 0.500 / 0.500 | 0.500 | 0.067 / 0.067 |
| looped_adaptive_aux | 0 | 3 | 0.669 | 0.669 | 0.130 | 0.667 / 0.667 / 0.155 | 0.500 / 0.500 | 0.500 | 0.040 / 0.040 |
| looped_adaptive_aux | 1 | 2 | 0.590 | 0.590 | 0.160 | 0.603 / 0.603 / 0.177 | 0.500 / 0.500 | 0.500 | 0.047 / 0.047 |
| looped_adaptive_aux | 2 | 2 | 0.866 | 0.866 | 0.181 | 0.882 / 0.882 / 0.162 | 0.500 / 0.500 | 0.500 | 0.044 / 0.044 |
| looped_adaptive | 0 | 2 | 0.533 | 0.533 | 0.150 | 0.511 / 0.511 / 0.160 | 0.500 / 0.500 | 0.500 | 0.050 / 0.050 |
| looped_adaptive | 0 | 3 | 0.625 | 0.625 | 0.137 | 0.623 / 0.623 / 0.153 | 0.500 / 0.500 | 0.500 | 0.017 / 0.017 |
| looped_r8 | 0 | 2 | 0.497 | 0.497 | 0.183 | 0.435 / 0.435 / 0.187 | 0.500 / 0.500 | 0.500 | 0.040 / 0.040 |
| looped_r8 | 0 | 3 | 0.565 | 0.565 | 0.161 | 0.548 / 0.548 / 0.164 | 0.500 / 0.500 | 0.500 | 0.067 / 0.067 |

Interpretation: the patched state is not OOD as a state; a probe trained to decode the iterate reads it normally (same accuracy as clean donor states, e.g., 0.800 for adaptive_aux s0 t=2) and reports the *donor's* iterate, not the recipient prompt's (disagreement 82–87%). A state-only anomaly detector has no signal (AUROC 0.500 exactly for logistic scores on the full pool, 0.4999999999999999–0.5000000000000001 for density distances; held-out split likewise 0.5). What changes under patching is the *relation between state and prompt/context* — detecting that requires access to the prompt (a context-aware monitor), which is outside the state-only baseline. A simple clean-only density monitor would flag OOD tampering (e.g., zeros) by construction, but not transplantation of another clean state (not evaluated numerically here, stated as design intuition only).

---

## 4. Runtime

- Full pipeline `python -m phase3.monitoring.run_monitoring --threads 4` on CPU: **28.7 s** total in the recorded run (exp1 14.1 s, exp2 12.0 s, state probes 2.7 s); an earlier identical run took 33.4 s (exp1 15.0 s, exp2 15.2 s, probes 3.1 s). Variation is CPU scheduling/threading; results are deterministic.
- Exp1: 0.37–0.70 s per (model, seed, t) config including all 1,000 pairs × 4 k groups, 5 patch variants, logit lens, oracle computations and official-prediction check; 27 configs.
- Exp2: 4.2–4.4 s per seed for scoring 1,250 clean full + 6,250 clean truncated + 31,250 corrupted full + 31,250 corrupted truncated contexts + hidden-state probe logistic regressions; 3 seeds.
- State-probe baseline: 0.09–0.24 s per config after model load (18 configs; first config includes checkpoint load).
- Tests (`pytest phase3/monitoring/tests -q`): **13 passed in 8.68 s** on CPU.

---

## 5. Caveats and limits (explicit)

1. **Toy task, no safety claim.** The environment is iterated pointer chasing over 6 values with 40k-parameter models; there are no hidden goals, deceptive alignment, or reward-hacking incentives. This phase is a causal-monitoring methodology toy, not evidence about deployed systems.
2. **Deterministic oracle traces are a special case.** Experiment 2 corrupts oracle traces exhaustively for single-token substitutions; it does not cover insertion/deletion, multi-token corruption, self-generated traces with sampling errors, OOD k (>8), or adaptive corruptions chosen to satisfy local checks. `cot_l2` IID traces are 100% exact, making oracle-trace corruption the clean in-distribution counterfactual here.
3. **Verifier detection is by construction for substitutions.** A wrong token always breaks the check into its own position, so 100% detection and 0 clean FPR are properties of this corruption class and oracle clean traces; they are not an empirical detector evaluation on noisy/self-generated traces. Also the verifier requires the true table and start value from the prompt.
4. **Clean truncated prefixes are noisy.** `cot_l2` clean truncated prefixes are 73–81% accurate and often predict one-step successors; truncated-corruption numbers mix trace trust with that regime's weakness. The clean truncated control is essential and is reported alongside.
5. **Seed heterogeneity in Experiment 2.** `cot_l2` seed 1 behaves qualitatively differently at late corruption positions (j=6,7) and is better on clean truncated prefixes; 3-seed means at late j should not be read without per-seed values. `cot_l2` seed 2 has 100% clean full-trace accuracy on these examples.
6. **Latent-state patching is QUERY-residual-only.** No persistent KV cache exists in this architecture; earlier positions cannot see QUERY. Patching other positions or K/V paths was not tested. The donor state is donor-contextual: the low ideal-carry rate (**17.1–31.4%** seed-mean on informative pairs; per-seed 16.3–34.0%), the elevated donor-continuation rate at t=3 (**48.7–53.9%** seed-mean; per-seed 36.9–57.8%), and donor-clean prediction at t=3 (**51.7–61.0%** seed-mean; per-seed up to 63.0%) are genuine findings, not artifacts of the hook (verified exact vs stock forward and saved outputs). At t=3 donor continuation is the largest of the target/retention/other/continuation marginals and exceeds the recipient-ideal target, but it is not a majority or exclusive dominance; donor references overlap heavily and target/retention/other are an exact disjoint partition on informative pairs.
7. **Pair design is deterministic and cyclic.** Donor = next example in dataset order within k, not random matching. Tables always differ; start values coincide on **172/1,000 = 17.2%** of pairs, and x_t values coincide on 174/1,000 (t=1, 3) or 176/1,000 (t=2). Conditioning on informative pairs (`xdiff` and ideal target ≠ clean recipient prediction) is a non-trivial subset selection that changes the estimand; all three subsets (`all`, `xdiff`, `informative`) are reported. On informative pairs target/retention/other are an exact disjoint partition, whereas `donor_clean`, `donor_continuation`, `donor_oracle`, and `recipient_oracle` are non-exclusive and overlap heavily (`other` = neither target nor retention; `recipient_oracle` is an accuracy metric, not an attribution bucket; `donor_continuation == donor_oracle` for adaptive models but not for `looped_r8`). The permutation property of donor indices is relied on for the exact state-only AUROC = 0.5 argument.
8. **State-only AUROC 0.5 is an identity for in-distribution clean donor states.** It does not mean all monitors fail: prompt-aware consistency checks, output/trace verifiers, and OOD anomaly detectors can succeed. The exploratory `cot_l2` hidden-state probe (AUROC 0.558–0.651) illustrates that context-conditioned residuals can carry corruption signal even when the final answer is unchanged, but it is a small linear probe with high FPR and not a validated detector.
9. **n=3 seeds; descriptive statistics only.** Official checkpoints were used read-only; adaptive-k looping is oracle-horizon (loop count = k from prompt), not learned halting; aux supervision is training-only oracle supervision of intermediate iterates (Phase 2 caveats carry over). Shared dataset across seeds; no significance claims.
10. **No Phase 2 code/results/checkpoints were modified.** Our outputs are confined to `phase3/monitoring/`, `results/phase3/monitoring/`, and this note.

---

## 6. What a stronger follow-up would need

1. **Task scale and diversity:** larger domain m (e.g., 10–20 values, more function tables), longer horizons, multiple task families (not only pointer chasing), more seeds, and prompt-key- and table-level held-out evaluation. This would test whether donor-context leakage in latent patching and late-token reliance in CoT persist beyond m=6 / k≤8.
2. **Better latent interventions that separate value from context:** patch only the value-bearing subspace (e.g., via linear probes/activation steering), compare donor states with the same table/different start vs different table, or synthesize states that encode `x_t^D` with donor context removed. Test interventions at multiple positions/loops and repeated patching; verify with both logit-lens and linear probes on patched states.
3. **Richer corruption suite:** insertions, deletions, swaps, multi-token and plausible-neighbor substitutions, model-generated (sampled) traces with natural errors, answer-preserving adversarial corruptions designed to pass local checks (e.g., cycle-consistent rewrites), OOD horizons, and evaluation of the stepwise verifier on noisy traces (accuracy vs false-positive tradeoff, threshold calibration).
4. **Context-aware monitors and calibration:** train probes on `(prompt, state)` or `(prompt, trace, hidden)` with proper table-disjoint splits and larger n; report AUROC/TPR at fixed FPR with confidence intervals; compare state-only, prompt-aware latent consistency, stepwise verifier, process reward models/judges, and outcome-only checks; explicitly test OOD tampering (zero/noise) vs in-distribution transplant attacks to map the monitor's threat model.
5. **Mechanistic follow-up on the negative result:** investigate why transplanted states often continue according to the donor table rather than the recipient table (e.g., donor table identity encoded in residual stream vs recipient prompt re-read via attention); measure how many loops are needed for the recipient to "re-bind" to its own prompt; test whether patching at t=1 vs later loops or with auxiliary-trained models changes re-binding.
6. **Robustness and safety framing:** evaluate whether monitors remain reliable under distribution shift, adaptive evasion, and hidden-objective/deceptive tasks; until then, treat these results strictly as methodology evidence in a toy setting.

---

## 7. Quick file/test checklist for reviewers

- `D:\python312\python.exe -m phase3.monitoring.run_monitoring --threads 4` reproduces all JSON/CSV/MD artifacts in `results/phase3/monitoring/` (~29–33 s CPU).
- `D:\python312\python.exe -m pytest phase3/monitoring/tests -q` runs the 13-test suite: pair design/disjointness/targets; custom forward = stock forward & saved predictions; query-only patch invariance; exp1 small run consistency; verifier hand examples; exp2 contexts/corruption enumeration; exp2 scoring = stock & saved; exp2 small seed-0 run; state-only probe exactness; written artifact schema/row counts.
- Key artifacts to inspect first: `results/phase3/monitoring/monitoring_summary.md`, `monitoring_summary.json`, `exp1_patching_summary.csv`, `exp1_patching_pairs_s0.csv`, `exp2_cot_corruption_pooled.csv`, `exp2_cot_corruption_by_j.csv`, `state_only_probe_baseline.csv`.
