# Results summary — `default`

This POC tests whether weight-looped depth helps on specific synthetic latent-reasoning tasks under matched-compute baselines. It does **not** fit trends or forecast future capability; single synthetic tasks and tiny models are not evidence about frontier-model scaling.

## Experiment 1 — geometry analogy (5×5 grid)
- Transform classes: IID D4-only=7, IID pure-translation=28, OOD compositions=196.
- Split sizes: {'test_ood': 2000, 'train': 20000, 'val': 1000, 'test_iid': 2000}; families: {'test_ood': {'composition': 2000}, 'train': {'d4_only': 10000, 'translation': 10000}, 'val': {'d4_only': 500, 'translation': 500}, 'test_iid': {'d4_only': 1000, 'translation': 1000}}.
- Parameter-matched `std_p` search: target=52,416, got=52,680 (0.50% diff), checked 122 configs.

| condition | kind | blocks/loops | params | IID exact | OOD exact | IID cell | OOD cell | IID D4-only | IID trans | mean inf. FLOPs | train s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| looped_r1 | looped | 1 | 51,968 | 0.602 | 0.001 | 0.733 | 0.159 | 0.343 | 0.860 | 3.877e+06 | 188.6 |
| looped_r2 | looped | 2 | 52,032 | 1.000 | 0.003 | 1.000 | 0.175 | 0.999 | 1.000 | 6.999e+06 | 129.2 |
| looped_r4 | looped | 4 | 52,160 | 0.999 | 0.018 | 1.000 | 0.206 | 0.999 | 0.999 | 1.324e+07 | 67.2 |
| looped_r8 | looped | 8 | 52,416 | 0.736 | 0.009 | 0.852 | 0.168 | 0.508 | 0.964 | 2.573e+07 | 87.2 |
| std_c_r1 | std_c | 1 | 51,904 | 0.679 | 0.004 | 0.792 | 0.152 | 0.445 | 0.914 | 3.877e+06 | 29.3 |
| std_c_r2 | std_c | 2 | 85,376 | 0.975 | 0.006 | 0.987 | 0.186 | 0.960 | 0.989 | 6.999e+06 | 37.5 |
| std_c_r4 | std_c | 4 | 152,320 | 0.999 | 0.016 | 1.000 | 0.192 | 1.000 | 0.997 | 1.324e+07 | 73.4 |
| std_c_r8 | std_c | 8 | 286,208 | 0.997 | 0.013 | 0.999 | 0.189 | 0.999 | 0.995 | 2.573e+07 | 138.8 |
| std_p | std_p | 1 | 52,680 | 0.412 | 0.001 | 0.522 | 0.127 | 0.325 | 0.499 | 4.037e+06 | 90.1 |
| cot_std_c_r8 | cot | 8 | 286,208 | 0.998 | 0.007 | 0.999 | 0.090 | 0.997 | 0.999 | 7.045e+07 | 60.7 |

## Experiment 2 — graph-coloring search cost
- Eligible unique graphs (canonical solutions 2–12, trace ≤ 40): 19135; splits={'train': 12000, 'val': 500, 'test': 1000}; canonical-count histogram={'2': 4695, '3': 2310, '4': 4050, '5': 720, '6': 3070, '7': 180, '8': 2160, '9': 450, '10': 360, '12': 1140}.
- Parameter-matched `std_p` search: target=43,968, got=44,216 (0.56% diff).

| condition | kind | budget T | blocks/loops | params | valid rate | mean inf. FLOPs | mean trace len | forced marker | train s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| looped_r1 | looped | — | 1 | 43,520 | 0.583 | 8.691e+06 | — | — | 12.3 |
| looped_r2 | looped | — | 2 | 43,584 | 0.850 | 1.695e+07 | — | — | 12.1 |
| looped_r4 | looped | — | 4 | 43,712 | 0.820 | 3.346e+07 | — | — | 20.2 |
| looped_r8 | looped | — | 8 | 43,968 | 0.841 | 6.648e+07 | — | — | 27.9 |
| std_c_r1 | std_c | — | 1 | 43,456 | 0.685 | 8.691e+06 | — | — | 8.6 |
| std_c_r2 | std_c | — | 2 | 76,928 | 0.848 | 1.695e+07 | — | — | 10.7 |
| std_c_r4 | std_c | — | 4 | 143,872 | 0.907 | 3.346e+07 | — | — | 20.1 |
| std_c_r8 | std_c | — | 8 | 277,760 | 0.914 | 6.648e+07 | — | — | 43.2 |
| std_p | std_p | — | 1 | 44,216 | 0.790 | 8.699e+06 | — | — | 10.6 |
| cot_std_c_r8 | cot | 0 | 8 | 277,760 | 0.455 | 7.014e+07 | 0.0 | 1.000 | 63.6 |
| cot_std_c_r8 | cot | 8 | 8 | 277,760 | 0.607 | 1.939e+08 | 8.0 | 1.000 | 63.6 |
| cot_std_c_r8 | cot | 16 | 8 | 277,760 | 0.803 | 3.594e+08 | 16.0 | 1.000 | 63.6 |
| cot_std_c_r8 | cot | 32 | 8 | 277,760 | 0.993 | 5.609e+08 | 22.8 | 0.000 | 63.6 |
| cot_std_c_r8 | cot | 64 | 8 | 277,760 | 0.993 | 5.609e+08 | 22.8 | 0.000 | 63.6 |

### Cost at matched validity (interpolated; no extrapolation)

| target validity | looped FLOPs | compute-matched std_c FLOPs | CoT FLOPs | CoT / looped FLOPs | CoT / std_c FLOPs |
|---:|---:|---:|---:|---:|---:|
| 50pct | 8.691e+06 | 8.691e+06 | 9.478e+07 | 10.91 | 10.91 |
| 80pct | 1.495e+07 | 1.392e+07 | 3.560e+08 | 23.81 | 25.57 |

_FLOPs interpolated between evaluated configurations in log10(FLOPs); validity linearly interpolated between bracketing points. Ratio > 1 means CoT used more inference FLOPs than the reference at target validity. Unreached targets are reported as reached=false, not extrapolated._

## Experiment 3 — side tests: diversity and toy linear probes

### Diversity (fixed-valid-sample protocol; raw validity reported separately)

| row | kind | loops/budget | raw valid | reach K | collected K frac | unique valid (given valid) | coverage (given valid) | norm. entropy | mean FLOPs |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| looped_r1 | looped | R1 | 0.494 | 0.940 | 0.974 | 2.40 | 0.613 | 0.492 | 8.691e+06 |
| looped_r2 | looped | R2 | 0.802 | 0.985 | 0.993 | 1.96 | 0.501 | 0.313 | 1.695e+07 |
| looped_r4 | looped | R4 | 0.768 | 0.995 | 0.998 | 2.08 | 0.531 | 0.371 | 3.346e+07 |
| looped_r8 | looped | R8 | 0.785 | 0.990 | 0.996 | 2.19 | 0.561 | 0.396 | 6.648e+07 |
| std_p | std_p | — | 0.710 | 1.000 | 1.000 | 2.50 | 0.636 | 0.530 | 8.699e+06 |
| std_c_r8 | std_c | R8 | 0.889 | 0.995 | 0.995 | 1.48 | 0.392 | 0.160 | 6.648e+07 |
| cot_std_c_r8__T0 | cot | T0 | 0.338 | 0.780 | 0.891 | 1.98 | 0.510 | 0.353 | 7.014e+07 |
| cot_std_c_r8__T8 | cot | T8 | 0.551 | 0.865 | 0.929 | 1.35 | 0.377 | 0.140 | 1.939e+08 |
| cot_std_c_r8__T16 | cot | T16 | 0.763 | 0.925 | 0.948 | 1.23 | 0.345 | 0.097 | 3.594e+08 |
| cot_std_c_r8__T32 | cot | T32 | 0.989 | 1.000 | 1.000 | 1.02 | 0.294 | 0.007 | 5.677e+08 |
| cot_std_c_r8__T64 | cot | T64 | 0.988 | 1.000 | 1.000 | 1.01 | 0.291 | 0.004 | 5.678e+08 |

Diversity metrics are conditional on collecting valid samples (first K valid draws per graph); raw validity and the fraction of graphs reaching K must be read alongside them. Unique/coverage/entropy are not measures of open-ended novelty or creativity.

### Toy linear probes (native-format valid + corrupted candidates; graph-level split)

| row | kind | loops/budget | validity AUROC | validity acc. | violated-edge macro AP | edges evaluated |
|---|---|---|---:|---:|---:|---:|
| looped_r1 | looped | R1 | 0.675 | 0.644 | 0.318 | 15 |
| looped_r2 | looped | R2 | 0.717 | 0.684 | 0.283 | 15 |
| looped_r4 | looped | R4 | 0.681 | 0.662 | 0.253 | 15 |
| looped_r8 | looped | R8 | 0.695 | 0.682 | 0.257 | 15 |
| std_p | std_p | — | 0.704 | 0.677 | 0.332 | 15 |
| std_c_r8 | std_c | R8 | 0.699 | 0.648 | 0.273 | 15 |
| cot_std_c_r8__T0 | cot | T0 | 0.757 | 0.706 | 0.311 | 15 |
| cot_std_c_r8__T8 | cot | T8 | 0.684 | 0.660 | 0.241 | 15 |
| cot_std_c_r8__T16 | cot | T16 | 0.624 | 0.606 | 0.215 | 15 |
| cot_std_c_r8__T32 | cot | T32 | 0.648 | 0.633 | 0.249 | 15 |
| cot_std_c_r8__T64 | cot | T64 | 0.648 | 0.633 | 0.249 | 15 |

Probes are weak toy proxies: controlled candidate colorings, a logistic regression on one hidden vector, and a 64–96-dimensional tiny model. They say nothing definitive about misalignment or real-world harm monitoring.

## Plots
- `exp1_accuracy_vs_flops.png`
- `exp2_validity_vs_flops.png`
