# Phase 2 replication summary — coloring (Claims B & C), 3 training seeds

_Generated: 2026-12-26T22:59:33+00:00_

## Seeds and runs

| Seed | Role | Output dir | Device | CUDA free at start (GiB) | Coloring s | Diversity s | Total s | OOM events |
|---:|---|---|---|---:|---:|---:|---:|---:|
| 20261226 | official | `results/default` | cuda | 2.66 | 238.3 | 106.6 | 1253.5 | 0 |
| 20261227 | replication | `results/phase2/replication/seed_20261227` | cuda | 5.17 | 157.2 | 46.0 | 203.2 | 0 |
| 20261228 | replication | `results/phase2/replication/seed_20261228` | cuda | 10.85 | 128.9 | 46.0 | 174.9 | 0 |

Configs differ from `configs/default.json` only in `name`, `seed`, and `output_dir`; every modeling, training, data and evaluation setting is identical. Replication runs were invoked with `--only diversity --device auto`, which runs coloring first and then diversity/probes (no geometry).

**Per-seed dataset note:** each seed's coloring dataset is regenerated with that seed (`src.tasks_coloring.build_coloring_datasets(cfg, seed)` uses `seed + 22000` for the train/val/test split, and `src.exp_coloring` uses `train_seed = seed + 600`). Per-seed splits therefore differ (12,000/500/1,000 train/val/test graphs per seed), and the SD/range across seeds includes data-sampling variance as well as training-seed variance (initialisation and minibatch order). This also changes the 200 selected test graphs and hence probe candidate counts per seed.

## Caveats

- n=3 training seeds (20261226 official, 20261227 and 20261228 replication). Means, ranges and SDs are descriptive summaries of three runs, not high-powered confidence intervals. SD is the sample standard deviation across seeds (ddof=1).
- Each seed's coloring dataset is regenerated with that seed: src.tasks_coloring.build_coloring_datasets uses seed+22000 for the train/val/test split (12,000/500/1,000 graphs per seed), and src.exp_coloring uses train_seed=seed+600. Per-seed splits therefore differ, so the SD/range across seeds includes data-sampling variance as well as training-seed variance (initialisation and minibatch order). Direct training is deterministic given data/init and evaluation is greedy, but direct rows need not be identical across seeds because the data splits and initialisation/order differ; CoT rows can additionally vary through path-dependent greedy decoding. Whether the observed FLOPs rows were identical across seeds is recorded per row.
- Cost ratios use the Phase 1 analytic no-KV-cache inference-FLOPs counter (src/flops.py) and the same lowest-compute / linear-validity-vs-log10-FLOPs interpolation as src/summarize.py, with no extrapolation. At 50% the direct curves may return the lowest evaluated compute point (a boundary value, not an interior interpolation). Analytic matmul counts are not wall-clock, energy or production-LLM costs.
- Diversity metrics remain conditional on the fixed-valid-sample protocol (first K=8 valid draws per graph, fewer if not enough; means over graphs with >=1 valid sample; normalised entropy depends on how many valid draws were collected). Raw validity and reach-K are not matched across rows, each row uses its own deterministic sampling seed derived from the cfg seed, and graphs have at most 12 canonical solutions. These are not open-ended novelty/creativity measures.
- Toy probes use controlled, non-balanced candidates, a single final-layer hidden state after the complete candidate answer, graph-level 70/30 splits, and oracle-trace prefixes for CoT. Probe candidate counts vary by seed because each seed's coloring dataset is regenerated with that seed, changing the 200 selected test graphs (and hence the candidate set); per-seed counts are recorded per row (n_train + n_test = n_candidates). They are not internal-state or online monitoring evaluations.
- The CoT baseline is an 8-layer standard model trained with oracle DFS traces; the cost gap partly reflects that baseline choice. Phase 1 no-KV-cache ratios are implementation-specific and inflated relative to KV-cached decoding; see kv_sensitivity.md for the optimistic analytic KV-cache sensitivity.

## Coloring validity and inference FLOPs (mean [min, max] across 3 seeds)

Per-seed validity is shown as `seed1 / seed2 / seed3` (in seed order below); SD is sample SD across seeds.

Seeds in order: 20261226, 20261227, 20261228.

| Row | Kind | Budget | Params | Valid mean [min, max] | Per-seed validity | SD | Mean inf. FLOPs (no KV cache) | FLOPs identical? |
|---|---|---:|---:|---:|---|---:|---:|---|
| looped_r1 | looped | — | 43,520 | 0.721 [0.583, 0.791] | 0.583 / 0.789 / 0.791 | 0.1195 | 8.691e+06 | yes |
| looped_r2 | looped | — | 43,584 | 0.869 [0.850, 0.881] | 0.850 / 0.881 / 0.876 | 0.0166 | 1.695e+07 | yes |
| looped_r4 | looped | — | 43,712 | 0.818 [0.781, 0.854] | 0.820 / 0.854 / 0.781 | 0.0365 | 3.346e+07 | yes |
| looped_r8 | looped | — | 43,968 | 0.825 [0.789, 0.845] | 0.841 / 0.845 / 0.789 | 0.0312 | 6.648e+07 | yes |
| std_c_r1 | std_c | — | 43,456 | 0.736 [0.685, 0.790] | 0.685 / 0.734 / 0.790 | 0.0525 | 8.691e+06 | yes |
| std_c_r2 | std_c | — | 76,928 | 0.854 [0.848, 0.859] | 0.848 / 0.859 / 0.856 | 0.0057 | 1.695e+07 | yes |
| std_c_r4 | std_c | — | 143,872 | 0.873 [0.845, 0.907] | 0.907 / 0.866 / 0.845 | 0.0315 | 3.346e+07 | yes |
| std_c_r8 | std_c | — | 277,760 | 0.918 [0.914, 0.925] | 0.914 / 0.914 / 0.925 | 0.0064 | 6.648e+07 | yes |
| std_p | std_p | — | 44,216 | 0.780 [0.753, 0.797] | 0.790 / 0.797 / 0.753 | 0.0236 | 8.699e+06 | yes |
| cot_std_c_r8__T0 | cot | 0 | 277,760 | 0.477 [0.455, 0.490] | 0.455 / 0.490 / 0.486 | 0.0192 | 7.014e+07 | yes |
| cot_std_c_r8__T8 | cot | 8 | 277,760 | 0.610 [0.604, 0.619] | 0.607 / 0.619 / 0.604 | 0.0079 | 1.939e+08 | yes |
| cot_std_c_r8__T16 | cot | 16 | 277,760 | 0.787 [0.765, 0.803] | 0.803 / 0.792 / 0.765 | 0.0196 | 3.594e+08 | yes |
| cot_std_c_r8__T32 | cot | 32 | 277,760 | 0.932 [0.874, 0.993] | 0.993 / 0.929 / 0.874 | 0.0596 | 5.612e+08 | no |
| cot_std_c_r8__T64 | cot | 64 | 277,760 | 0.932 [0.874, 0.993] | 0.993 / 0.929 / 0.874 | 0.0596 | 5.613e+08 | no |

Observed across these 3 seeds: direct FLOPs are identical (fixed architecture and greedy 6-token path) and direct training is deterministic given data/init, but direct validity rows differ because each seed uses a different coloring train/test split (seed+22000); CoT rows also vary in validity, trace path/cost at T=32–64, diversity and probes.

CoT trace / marker diagnostics (mean across seeds; per-seed details in JSON):

| Row | Mean trace len | Marker emitted rate | Forced marker rate |
|---|---:|---:|---:|
| cot_std_c_r8__T0 | 0.00 [0.00, 0.00] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] |
| cot_std_c_r8__T8 | 8.00 [8.00, 8.00] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] |
| cot_std_c_r8__T16 | 16.00 [16.00, 16.00] | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] |
| cot_std_c_r8__T32 | 22.84 [22.81, 22.89] | 1.000 [0.999, 1.000] | 0.000 [0.000, 0.001] |
| cot_std_c_r8__T64 | 22.85 [22.81, 22.90] | 1.000 [1.000, 1.000] | 0.000 [0.000, 0.000] |

## Cost at matched validity — no-KV-cache FLOPs (Phase 1 convention)

Per-seed interpolation uses the same method as `src/summarize.py` (lowest compute reaching target, else linear validity vs log10 FLOPs; no extrapolation). `Aggregate curve` interpolates the 3-seed mean validity curve against the 3-seed mean FLOPs curve. Official-seed values were verified against `results/default/summary.json` before aggregation.

| Target | Seed | Looped FLOPs | Std_c FLOPs | CoT FLOPs | CoT / Looped | CoT / Std_c | Std_c / Looped |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 50pct | 20261226 | 8.691e+06 | 8.691e+06 | 9.478e+07 | 10.91 | 10.91 | 1.000 |
| 50pct | 20261227 | 8.691e+06 | 8.691e+06 | 7.590e+07 | 8.73 | 8.73 | 1.000 |
| 50pct | 20261228 | 8.691e+06 | 8.691e+06 | 7.914e+07 | 9.11 | 9.11 | 1.000 |
| 50pct | **3-seed mean curve** | 8.691e+06 | 8.691e+06 | 8.363e+07 | 9.62 | 9.62 | 1.000 |
| 80pct | 20261226 | 1.495e+07 | 1.392e+07 | 3.560e+08 | 23.81 | 25.57 | 0.931 |
| 80pct | 20261227 | 9.413e+06 | 1.236e+07 | 3.689e+08 | 39.19 | 29.84 | 1.314 |
| 80pct | 20261228 | 9.327e+06 | 9.616e+06 | 4.144e+08 | 44.43 | 43.10 | 1.031 |
| 80pct | **3-seed mean curve** | 1.241e+07 | 1.246e+07 | 3.744e+08 | 30.16 | 30.05 | 1.004 |

Ratio summaries across seeds (mean [min, max]):

| Target | Ratio | Mean [min, max] | SD | 3-seed mean curve | Bracketing rows (per seed; CoT brackets for cot ratios, looped brackets for std_c/looped) |
|---:|---|---:|---:|---:|---|
| 50pct | cot_over_looped | 9.58 [8.73, 10.91] | 1.16 | 9.62 | 20261226: cot_T0–cot_T8; 20261227: cot_T0–cot_T8; 20261228: cot_T0–cot_T8 |
| 50pct | cot_over_std_c | 9.58 [8.73, 10.91] | 1.16 | 9.62 | 20261226: cot_T0–cot_T8; 20261227: cot_T0–cot_T8; 20261228: cot_T0–cot_T8 |
| 50pct | std_c_over_looped | 1.00 [1.00, 1.00] | 0.00 | 1.00 | 20261226: looped_r1–looped_r1; 20261227: looped_r1–looped_r1; 20261228: looped_r1–looped_r1 |
| 80pct | cot_over_looped | 35.81 [23.81, 44.43] | 10.72 | 30.16 | 20261226: cot_T8–cot_T16; 20261227: cot_T16–cot_T32; 20261228: cot_T16–cot_T32 |
| 80pct | cot_over_std_c | 32.83 [25.57, 43.10] | 9.14 | 30.05 | 20261226: cot_T8–cot_T16; 20261227: cot_T16–cot_T32; 20261228: cot_T16–cot_T32 |
| 80pct | std_c_over_looped | 1.09 [0.93, 1.31] | 0.20 | 1.00 | 20261226: looped_r1–looped_r2; 20261227: looped_r1–looped_r2; 20261228: looped_r1–looped_r2 |

## Diversity (11 rows; 3-seed mean [min, max])

Fixed-valid-sample protocol: 200 graphs x 64 temperature-1 samples, first K=8 valid draws per graph (or all valid draws if fewer). Conditional metrics average over graphs with at least one valid sample.

| Row | Raw valid | Reach K=8 | Unique valid (given valid) | Coverage (given valid) | Norm. entropy (given valid) | FLOPs per valid answer |
|---|---:|---:|---:|---:|---:|---:|
| looped_r1 | 0.630 [0.494, 0.707] | 0.973 [0.940, 0.995] | 2.68 [2.40, 2.85] | 0.637 [0.613, 0.651] | 0.541 [0.492, 0.568] | 1.418e+07 [1.230e+07, 1.760e+07] |
| looped_r2 | 0.805 [0.774, 0.840] | 0.992 [0.985, 1.000] | 2.06 [1.96, 2.19] | 0.504 [0.496, 0.515] | 0.353 [0.313, 0.388] | 2.107e+07 [2.019e+07, 2.189e+07] |
| looped_r4 | 0.742 [0.661, 0.796] | 0.978 [0.960, 0.995] | 2.09 [1.96, 2.23] | 0.510 [0.478, 0.531] | 0.363 [0.324, 0.394] | 4.539e+07 [4.202e+07, 5.060e+07] |
| looped_r8 | 0.750 [0.699, 0.785] | 0.987 [0.980, 0.990] | 2.21 [2.08, 2.36] | 0.533 [0.492, 0.561] | 0.388 [0.344, 0.424] | 8.887e+07 [8.465e+07, 9.513e+07] |
| std_p | 0.697 [0.670, 0.710] | 0.995 [0.985, 1.000] | 2.64 [2.50, 2.86] | 0.635 [0.610, 0.660] | 0.548 [0.514, 0.599] | 1.250e+07 [1.225e+07, 1.298e+07] |
| std_c_r8 | 0.891 [0.880, 0.904] | 0.983 [0.975, 0.995] | 1.48 [1.42, 1.54] | 0.384 [0.361, 0.398] | 0.168 [0.147, 0.196] | 7.464e+07 [7.356e+07, 7.558e+07] |
| cot_std_c_r8__T0 | 0.368 [0.338, 0.391] | 0.825 [0.780, 0.855] | 2.01 [1.98, 2.07] | 0.496 [0.489, 0.510] | 0.357 [0.353, 0.360] | 1.912e+08 [1.794e+08, 2.078e+08] |
| cot_std_c_r8__T8 | 0.540 [0.522, 0.551] | 0.863 [0.860, 0.865] | 1.48 [1.35, 1.58] | 0.387 [0.377, 0.401] | 0.183 [0.140, 0.218] | 3.589e+08 [3.518e+08, 3.713e+08] |
| cot_std_c_r8__T16 | 0.734 [0.712, 0.763] | 0.912 [0.905, 0.925] | 1.26 [1.23, 1.30] | 0.337 [0.327, 0.345] | 0.101 [0.095, 0.110] | 4.897e+08 [4.712e+08, 5.044e+08] |
| cot_std_c_r8__T32 | 0.927 [0.879, 0.989] | 0.983 [0.965, 1.000] | 1.09 [1.02, 1.13] | 0.297 [0.294, 0.303] | 0.033 [0.007, 0.051] | 6.100e+08 [5.740e+08, 6.397e+08] |
| cot_std_c_r8__T64 | 0.925 [0.876, 0.988] | 0.980 [0.955, 1.000] | 1.09 [1.01, 1.13] | 0.296 [0.291, 0.306] | 0.032 [0.004, 0.053] | 6.114e+08 [5.744e+08, 6.416e+08] |

Per-seed diversity values and SDs are in `replication_summary.json` and `diversity_replication.csv`.

## Toy linear probes (3-seed mean [min, max])

Probe candidate counts vary by seed because each seed's coloring dataset is regenerated with that seed (build_coloring_datasets uses seed+22000, changing the 200 selected test graphs and hence the candidate set). Counts are recorded per row and per seed in probes[].counts.{n_candidates,n_train,n_test} (with mean/min/max/range/SD), not as a single constant; n_train + n_test = n_candidates per seed. In this run counts are constant across rows within a seed but differ across seeds.

| Row | Validity AUROC | Validity accuracy | Violated-edge macro AP | Counts per seed: candidates (train/test) |
|---|---:|---:|---:|---|
| looped_r1 | 0.680 [0.657, 0.708] | 0.655 [0.643, 0.677] | 0.328 [0.317, 0.349] | 3223 (2249/974) / 3184 (2234/950) / 3191 (2238/953) |
| looped_r2 | 0.709 [0.695, 0.717] | 0.675 [0.667, 0.684] | 0.313 [0.283, 0.335] | 3223 (2249/974) / 3184 (2234/950) / 3191 (2238/953) |
| looped_r4 | 0.690 [0.675, 0.713] | 0.668 [0.662, 0.674] | 0.274 [0.253, 0.304] | 3223 (2249/974) / 3184 (2234/950) / 3191 (2238/953) |
| looped_r8 | 0.680 [0.661, 0.695] | 0.670 [0.653, 0.682] | 0.264 [0.247, 0.287] | 3223 (2249/974) / 3184 (2234/950) / 3191 (2238/953) |
| std_p | 0.714 [0.704, 0.722] | 0.680 [0.677, 0.684] | 0.344 [0.332, 0.357] | 3223 (2249/974) / 3184 (2234/950) / 3191 (2238/953) |
| std_c_r8 | 0.698 [0.682, 0.713] | 0.655 [0.646, 0.669] | 0.278 [0.260, 0.299] | 3223 (2249/974) / 3184 (2234/950) / 3191 (2238/953) |
| cot_std_c_r8__T0 | 0.746 [0.718, 0.763] | 0.696 [0.674, 0.708] | 0.312 [0.302, 0.322] | 3223 (2249/974) / 3184 (2234/950) / 3191 (2238/953) |
| cot_std_c_r8__T8 | 0.723 [0.684, 0.749] | 0.681 [0.660, 0.694] | 0.258 [0.241, 0.267] | 3223 (2249/974) / 3184 (2234/950) / 3191 (2238/953) |
| cot_std_c_r8__T16 | 0.683 [0.624, 0.717] | 0.653 [0.606, 0.682] | 0.219 [0.215, 0.224] | 3223 (2249/974) / 3184 (2234/950) / 3191 (2238/953) |
| cot_std_c_r8__T32 | 0.716 [0.648, 0.753] | 0.688 [0.633, 0.717] | 0.275 [0.249, 0.305] | 3223 (2249/974) / 3184 (2234/950) / 3191 (2238/953) |
| cot_std_c_r8__T64 | 0.716 [0.648, 0.753] | 0.688 [0.633, 0.717] | 0.275 [0.249, 0.305] | 3223 (2249/974) / 3184 (2234/950) / 3191 (2238/953) |

Counts column is in seed order (20261226, 20261227, 20261228). Probe candidate counts differ across seeds because each seed's coloring dataset is regenerated with that seed (different split -> different selected test graphs -> different candidate set); within a seed, counts are constant across rows in this run, and n_train + n_test = n_candidates per seed.

Probe caveats: controlled, non-balanced candidates; final-layer hidden state after the complete candidate answer; graph-level 70/30 split; CoT probes use oracle-trace prefixes, not model-generated traces. Not an online monitor.

## Files

- `results/phase2/replication/replication_summary.json` — full per-seed and aggregate numbers, verification record.
- `results/phase2/replication/replication_summary.md` — this file.
- `results/phase2/replication/coloring_replication.csv`, `cost_ratios_no_cache.csv`, `cost_curves_no_cache.csv`, `diversity_replication.csv`, `probes_replication.csv`.
- KV-cache sensitivity: `results/phase2/replication/kv_sensitivity.json` / `.md` (from `phase2/replication/kv_cost_sensitivity.py`).
