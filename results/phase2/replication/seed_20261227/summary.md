# Results summary — `replication_seed_20261227`

This POC tests whether weight-looped depth helps on specific synthetic latent-reasoning tasks under matched-compute baselines. It does **not** fit trends or forecast future capability; single synthetic tasks and tiny models are not evidence about frontier-model scaling.

## Experiment 1 — geometry analogy

_Not run in this output directory._

## Experiment 2 — graph-coloring search cost
- Eligible unique graphs (canonical solutions 2–12, trace ≤ 40): 19135; splits={'train': 12000, 'val': 500, 'test': 1000}; canonical-count histogram={'2': 4695, '3': 2310, '4': 4050, '5': 720, '6': 3070, '7': 180, '8': 2160, '9': 450, '10': 360, '12': 1140}.
- Parameter-matched `std_p` search: target=43,968, got=44,216 (0.56% diff).

| condition | kind | budget T | blocks/loops | params | valid rate | mean inf. FLOPs | mean trace len | forced marker | train s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| looped_r1 | looped | — | 1 | 43,520 | 0.789 | 8.691e+06 | — | — | 9.6 |
| looped_r2 | looped | — | 2 | 43,584 | 0.881 | 1.695e+07 | — | — | 11.5 |
| looped_r4 | looped | — | 4 | 43,712 | 0.854 | 3.346e+07 | — | — | 16.4 |
| looped_r8 | looped | — | 8 | 43,968 | 0.845 | 6.648e+07 | — | — | 24.6 |
| std_c_r1 | std_c | — | 1 | 43,456 | 0.734 | 8.691e+06 | — | — | 7.4 |
| std_c_r2 | std_c | — | 2 | 76,928 | 0.859 | 1.695e+07 | — | — | 7.9 |
| std_c_r4 | std_c | — | 4 | 143,872 | 0.866 | 3.346e+07 | — | — | 14.6 |
| std_c_r8 | std_c | — | 8 | 277,760 | 0.914 | 6.648e+07 | — | — | 22.5 |
| std_p | std_p | — | 1 | 44,216 | 0.797 | 8.699e+06 | — | — | 8.0 |
| cot_std_c_r8 | cot | 0 | 8 | 277,760 | 0.490 | 7.014e+07 | 0.0 | 1.000 | 27.3 |
| cot_std_c_r8 | cot | 8 | 8 | 277,760 | 0.619 | 1.939e+08 | 8.0 | 1.000 | 27.3 |
| cot_std_c_r8 | cot | 16 | 8 | 277,760 | 0.792 | 3.594e+08 | 16.0 | 1.000 | 27.3 |
| cot_std_c_r8 | cot | 32 | 8 | 277,760 | 0.929 | 5.626e+08 | 22.9 | 0.001 | 27.3 |
| cot_std_c_r8 | cot | 64 | 8 | 277,760 | 0.929 | 5.628e+08 | 22.9 | 0.000 | 27.3 |

### Cost at matched validity (interpolated; no extrapolation)

| target validity | looped FLOPs | compute-matched std_c FLOPs | CoT FLOPs | CoT / looped FLOPs | CoT / std_c FLOPs |
|---:|---:|---:|---:|---:|---:|
| 50pct | 8.691e+06 | 8.691e+06 | 7.590e+07 | 8.73 | 8.73 |
| 80pct | 9.413e+06 | 1.236e+07 | 3.689e+08 | 39.19 | 29.84 |

_FLOPs interpolated between evaluated configurations in log10(FLOPs); validity linearly interpolated between bracketing points. Ratio > 1 means CoT used more inference FLOPs than the reference at target validity. Unreached targets are reported as reached=false, not extrapolated._

## Experiment 3 — side tests: diversity and toy linear probes

### Diversity (fixed-valid-sample protocol; raw validity reported separately)

| row | kind | loops/budget | raw valid | reach K | collected K frac | unique valid (given valid) | coverage (given valid) | norm. entropy | mean FLOPs |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| looped_r1 | looped | R1 | 0.688 | 0.985 | 0.996 | 2.79 | 0.651 | 0.568 | 8.691e+06 |
| looped_r2 | looped | R2 | 0.840 | 1.000 | 1.000 | 2.04 | 0.496 | 0.356 | 1.695e+07 |
| looped_r4 | looped | R4 | 0.796 | 0.980 | 0.995 | 1.96 | 0.478 | 0.324 | 3.346e+07 |
| looped_r8 | looped | R8 | 0.766 | 0.980 | 0.990 | 2.08 | 0.492 | 0.344 | 6.648e+07 |
| std_p | std_p | — | 0.710 | 1.000 | 1.000 | 2.56 | 0.610 | 0.514 | 8.699e+06 |
| std_c_r8 | std_c | R8 | 0.880 | 0.975 | 0.990 | 1.54 | 0.398 | 0.196 | 6.648e+07 |
| cot_std_c_r8__T0 | cot | T0 | 0.391 | 0.840 | 0.919 | 1.98 | 0.489 | 0.360 | 7.014e+07 |
| cot_std_c_r8__T8 | cot | T8 | 0.548 | 0.865 | 0.917 | 1.50 | 0.384 | 0.190 | 1.939e+08 |
| cot_std_c_r8__T16 | cot | T16 | 0.712 | 0.905 | 0.938 | 1.27 | 0.327 | 0.095 | 3.594e+08 |
| cot_std_c_r8__T32 | cot | T32 | 0.913 | 0.985 | 0.987 | 1.13 | 0.303 | 0.051 | 5.630e+08 |
| cot_std_c_r8__T64 | cot | T64 | 0.911 | 0.985 | 0.991 | 1.13 | 0.306 | 0.053 | 5.630e+08 |

Diversity metrics are conditional on collecting valid samples (first K valid draws per graph); raw validity and the fraction of graphs reaching K must be read alongside them. Unique/coverage/entropy are not measures of open-ended novelty or creativity.

### Toy linear probes (native-format valid + corrupted candidates; graph-level split)

| row | kind | loops/budget | validity AUROC | validity acc. | violated-edge macro AP | edges evaluated |
|---|---|---|---:|---:|---:|---:|
| looped_r1 | looped | R1 | 0.708 | 0.677 | 0.349 | 15 |
| looped_r2 | looped | R2 | 0.715 | 0.673 | 0.335 | 15 |
| looped_r4 | looped | R4 | 0.675 | 0.669 | 0.304 | 15 |
| looped_r8 | looped | R8 | 0.683 | 0.677 | 0.287 | 15 |
| std_p | std_p | — | 0.716 | 0.684 | 0.357 | 15 |
| std_c_r8 | std_c | R8 | 0.713 | 0.669 | 0.299 | 15 |
| cot_std_c_r8__T0 | cot | T0 | 0.763 | 0.708 | 0.322 | 15 |
| cot_std_c_r8__T8 | cot | T8 | 0.736 | 0.691 | 0.266 | 15 |
| cot_std_c_r8__T16 | cot | T16 | 0.709 | 0.671 | 0.219 | 15 |
| cot_std_c_r8__T32 | cot | T32 | 0.753 | 0.715 | 0.305 | 15 |
| cot_std_c_r8__T64 | cot | T64 | 0.753 | 0.715 | 0.305 | 15 |

Probes are weak toy proxies: controlled candidate colorings, a logistic regression on one hidden vector, and a 64–96-dimensional tiny model. They say nothing definitive about misalignment or real-world harm monitoring.

## Plots
- `exp2_validity_vs_flops.png`
