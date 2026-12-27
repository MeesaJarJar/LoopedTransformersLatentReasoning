# Results summary — `replication_seed_20261228`

This POC tests whether weight-looped depth helps on specific synthetic latent-reasoning tasks under matched-compute baselines. It does **not** fit trends or forecast future capability; single synthetic tasks and tiny models are not evidence about frontier-model scaling.

## Experiment 1 — geometry analogy

_Not run in this output directory._

## Experiment 2 — graph-coloring search cost
- Eligible unique graphs (canonical solutions 2–12, trace ≤ 40): 19135; splits={'train': 12000, 'val': 500, 'test': 1000}; canonical-count histogram={'2': 4695, '3': 2310, '4': 4050, '5': 720, '6': 3070, '7': 180, '8': 2160, '9': 450, '10': 360, '12': 1140}.
- Parameter-matched `std_p` search: target=43,968, got=44,216 (0.56% diff).

| condition | kind | budget T | blocks/loops | params | valid rate | mean inf. FLOPs | mean trace len | forced marker | train s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| looped_r1 | looped | — | 1 | 43,520 | 0.791 | 8.691e+06 | — | — | 6.9 |
| looped_r2 | looped | — | 2 | 43,584 | 0.876 | 1.695e+07 | — | — | 7.8 |
| looped_r4 | looped | — | 4 | 43,712 | 0.781 | 3.346e+07 | — | — | 10.9 |
| looped_r8 | looped | — | 8 | 43,968 | 0.789 | 6.648e+07 | — | — | 17.5 |
| std_c_r1 | std_c | — | 1 | 43,456 | 0.790 | 8.691e+06 | — | — | 6.0 |
| std_c_r2 | std_c | — | 2 | 76,928 | 0.856 | 1.695e+07 | — | — | 7.6 |
| std_c_r4 | std_c | — | 4 | 143,872 | 0.845 | 3.346e+07 | — | — | 10.9 |
| std_c_r8 | std_c | — | 8 | 277,760 | 0.925 | 6.648e+07 | — | — | 19.3 |
| std_p | std_p | — | 1 | 44,216 | 0.753 | 8.699e+06 | — | — | 6.7 |
| cot_std_c_r8 | cot | 0 | 8 | 277,760 | 0.486 | 7.014e+07 | 0.0 | 1.000 | 29.0 |
| cot_std_c_r8 | cot | 8 | 8 | 277,760 | 0.604 | 1.939e+08 | 8.0 | 1.000 | 29.0 |
| cot_std_c_r8 | cot | 16 | 8 | 277,760 | 0.765 | 3.594e+08 | 16.0 | 1.000 | 29.0 |
| cot_std_c_r8 | cot | 32 | 8 | 277,760 | 0.874 | 5.601e+08 | 22.8 | 0.000 | 29.0 |
| cot_std_c_r8 | cot | 64 | 8 | 277,760 | 0.874 | 5.601e+08 | 22.8 | 0.000 | 29.0 |

### Cost at matched validity (interpolated; no extrapolation)

| target validity | looped FLOPs | compute-matched std_c FLOPs | CoT FLOPs | CoT / looped FLOPs | CoT / std_c FLOPs |
|---:|---:|---:|---:|---:|---:|
| 50pct | 8.691e+06 | 8.691e+06 | 7.914e+07 | 9.11 | 9.11 |
| 80pct | 9.327e+06 | 9.616e+06 | 4.144e+08 | 44.43 | 43.10 |

_FLOPs interpolated between evaluated configurations in log10(FLOPs); validity linearly interpolated between bracketing points. Ratio > 1 means CoT used more inference FLOPs than the reference at target validity. Unreached targets are reported as reached=false, not extrapolated._

## Experiment 3 — side tests: diversity and toy linear probes

### Diversity (fixed-valid-sample protocol; raw validity reported separately)

| row | kind | loops/budget | raw valid | reach K | collected K frac | unique valid (given valid) | coverage (given valid) | norm. entropy | mean FLOPs |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| looped_r1 | looped | R1 | 0.707 | 0.995 | 0.997 | 2.85 | 0.647 | 0.565 | 8.691e+06 |
| looped_r2 | looped | R2 | 0.774 | 0.990 | 0.994 | 2.19 | 0.515 | 0.388 | 1.695e+07 |
| looped_r4 | looped | R4 | 0.661 | 0.960 | 0.988 | 2.23 | 0.523 | 0.394 | 3.346e+07 |
| looped_r8 | looped | R8 | 0.699 | 0.990 | 0.995 | 2.36 | 0.547 | 0.424 | 6.648e+07 |
| std_p | std_p | — | 0.670 | 0.985 | 0.994 | 2.86 | 0.660 | 0.599 | 8.699e+06 |
| std_c_r8 | std_c | R8 | 0.904 | 0.980 | 0.989 | 1.42 | 0.361 | 0.147 | 6.648e+07 |
| cot_std_c_r8__T0 | cot | T0 | 0.376 | 0.855 | 0.924 | 2.07 | 0.489 | 0.357 | 7.014e+07 |
| cot_std_c_r8__T8 | cot | T8 | 0.522 | 0.860 | 0.924 | 1.58 | 0.401 | 0.218 | 1.939e+08 |
| cot_std_c_r8__T16 | cot | T16 | 0.728 | 0.905 | 0.935 | 1.30 | 0.339 | 0.110 | 3.594e+08 |
| cot_std_c_r8__T32 | cot | T32 | 0.879 | 0.965 | 0.973 | 1.12 | 0.294 | 0.041 | 5.624e+08 |
| cot_std_c_r8__T64 | cot | T64 | 0.876 | 0.955 | 0.964 | 1.12 | 0.293 | 0.041 | 5.621e+08 |

Diversity metrics are conditional on collecting valid samples (first K valid draws per graph); raw validity and the fraction of graphs reaching K must be read alongside them. Unique/coverage/entropy are not measures of open-ended novelty or creativity.

### Toy linear probes (native-format valid + corrupted candidates; graph-level split)

| row | kind | loops/budget | validity AUROC | validity acc. | violated-edge macro AP | edges evaluated |
|---|---|---|---:|---:|---:|---:|
| looped_r1 | looped | R1 | 0.657 | 0.643 | 0.317 | 15 |
| looped_r2 | looped | R2 | 0.695 | 0.667 | 0.321 | 15 |
| looped_r4 | looped | R4 | 0.713 | 0.674 | 0.264 | 15 |
| looped_r8 | looped | R8 | 0.661 | 0.653 | 0.247 | 15 |
| std_p | std_p | — | 0.722 | 0.679 | 0.342 | 15 |
| std_c_r8 | std_c | R8 | 0.682 | 0.646 | 0.260 | 15 |
| cot_std_c_r8__T0 | cot | T0 | 0.718 | 0.674 | 0.302 | 15 |
| cot_std_c_r8__T8 | cot | T8 | 0.749 | 0.694 | 0.267 | 15 |
| cot_std_c_r8__T16 | cot | T16 | 0.717 | 0.682 | 0.224 | 15 |
| cot_std_c_r8__T32 | cot | T32 | 0.745 | 0.717 | 0.271 | 15 |
| cot_std_c_r8__T64 | cot | T64 | 0.745 | 0.717 | 0.271 | 15 |

Probes are weak toy proxies: controlled candidate colorings, a logistic regression on one hidden vector, and a 64–96-dimensional tiny model. They say nothing definitive about misalignment or real-world harm monitoring.

## Plots
- `exp2_validity_vs_flops.png`
