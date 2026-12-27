# Results summary — `smoke`

This POC tests whether weight-looped depth helps on specific synthetic latent-reasoning tasks under matched-compute baselines. It does **not** fit trends or forecast future capability; single synthetic tasks and tiny models are not evidence about frontier-model scaling.

## Experiment 1 — geometry analogy (5×5 grid)
- Transform classes: IID D4-only=7, IID pure-translation=28, OOD compositions=196.
- Split sizes: {'test_ood': 200, 'train': 640, 'val': 128, 'test_iid': 200}; families: {'test_ood': {'composition': 200}, 'train': {'d4_only': 320, 'translation': 320}, 'val': {'d4_only': 64, 'translation': 64}, 'test_iid': {'d4_only': 100, 'translation': 100}}.
- Parameter-matched `std_p` search: target=52,416, got=52,680 (0.50% diff), checked 122 configs.

| condition | kind | blocks/loops | params | IID exact | OOD exact | IID cell | OOD cell | IID D4-only | IID trans | mean inf. FLOPs | train s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| looped_r1 | looped | 1 | 51,968 | 0.000 | 0.000 | 0.037 | 0.047 | 0.000 | 0.000 | 3.877e+06 | 0.6 |
| looped_r2 | looped | 2 | 52,032 | 0.000 | 0.000 | 0.037 | 0.047 | 0.000 | 0.000 | 6.999e+06 | 0.3 |
| looped_r4 | looped | 4 | 52,160 | 0.000 | 0.000 | 0.037 | 0.047 | 0.000 | 0.000 | 1.324e+07 | 0.6 |
| looped_r8 | looped | 8 | 52,416 | 0.000 | 0.000 | 0.037 | 0.047 | 0.000 | 0.000 | 2.573e+07 | 1.4 |
| std_c_r1 | std_c | 1 | 51,904 | 0.000 | 0.000 | 0.037 | 0.047 | 0.000 | 0.000 | 3.877e+06 | 0.3 |
| std_c_r2 | std_c | 2 | 85,376 | 0.000 | 0.000 | 0.037 | 0.047 | 0.000 | 0.000 | 6.999e+06 | 0.4 |
| std_c_r4 | std_c | 4 | 152,320 | 0.000 | 0.000 | 0.037 | 0.047 | 0.000 | 0.000 | 1.324e+07 | 0.7 |
| std_c_r8 | std_c | 8 | 286,208 | 0.000 | 0.000 | 0.037 | 0.047 | 0.000 | 0.000 | 2.573e+07 | 1.2 |
| std_p | std_p | 1 | 52,680 | 0.000 | 0.000 | 0.037 | 0.047 | 0.000 | 0.000 | 4.037e+06 | 0.4 |
| cot_std_c_r8 | cot | 8 | 286,208 | 0.000 | 0.000 | 0.037 | 0.047 | 0.000 | 0.000 | 7.045e+07 | 0.9 |

## Experiment 2 — graph-coloring search cost
- Eligible unique graphs (canonical solutions 2–12, trace ≤ 40): 19135; splits={'train': 1200, 'val': 100, 'test': 300}; canonical-count histogram={'2': 4695, '3': 2310, '4': 4050, '5': 720, '6': 3070, '7': 180, '8': 2160, '9': 450, '10': 360, '12': 1140}.
- Parameter-matched `std_p` search: target=43,968, got=44,216 (0.56% diff).

| condition | kind | budget T | blocks/loops | params | valid rate | mean inf. FLOPs | mean trace len | forced marker | train s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| looped_r1 | looped | — | 1 | 43,520 | 0.130 | 8.691e+06 | — | — | 1.6 |
| looped_r2 | looped | — | 2 | 43,584 | 0.080 | 1.695e+07 | — | — | 2.2 |
| looped_r4 | looped | — | 4 | 43,712 | 0.103 | 3.346e+07 | — | — | 3.1 |
| looped_r8 | looped | — | 8 | 43,968 | 0.137 | 6.648e+07 | — | — | 5.1 |
| std_c_r1 | std_c | — | 1 | 43,456 | 0.193 | 8.691e+06 | — | — | 1.6 |
| std_c_r2 | std_c | — | 2 | 76,928 | 0.253 | 1.695e+07 | — | — | 2.1 |
| std_c_r4 | std_c | — | 4 | 143,872 | 0.263 | 3.346e+07 | — | — | 3.0 |
| std_c_r8 | std_c | — | 8 | 277,760 | 0.223 | 6.648e+07 | — | — | 4.9 |
| std_p | std_p | — | 1 | 44,216 | 0.257 | 8.699e+06 | — | — | 1.6 |
| cot_std_c_r8 | cot | 0 | 8 | 277,760 | 0.070 | 7.014e+07 | 0.0 | 1.000 | 5.4 |
| cot_std_c_r8 | cot | 8 | 8 | 277,760 | 0.087 | 1.939e+08 | 8.0 | 1.000 | 5.4 |
| cot_std_c_r8 | cot | 16 | 8 | 277,760 | 0.097 | 3.594e+08 | 16.0 | 1.000 | 5.4 |
| cot_std_c_r8 | cot | 32 | 8 | 277,760 | 0.103 | 5.794e+08 | 23.5 | 0.000 | 5.4 |
| cot_std_c_r8 | cot | 64 | 8 | 277,760 | 0.103 | 5.794e+08 | 23.5 | 0.000 | 5.4 |

### Cost at matched validity (interpolated; no extrapolation)

| target validity | looped FLOPs | compute-matched std_c FLOPs | CoT FLOPs | CoT / looped FLOPs | CoT / std_c FLOPs |
|---:|---:|---:|---:|---:|---:|
| 50pct | — | — | — | — | — |
| 80pct | — | — | — | — | — |

_FLOPs interpolated between evaluated configurations in log10(FLOPs); validity linearly interpolated between bracketing points. Ratio > 1 means CoT used more inference FLOPs than the reference at target validity. Unreached targets are reported as reached=false, not extrapolated._

## Experiment 3 — side tests: diversity and toy linear probes

### Diversity (fixed-valid-sample protocol; raw validity reported separately)

| row | kind | loops/budget | raw valid | reach K | collected K frac | unique valid (given valid) | coverage (given valid) | norm. entropy | mean FLOPs |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| looped_r1 | looped | R1 | 0.089 | 0.042 | 0.344 | 1.87 | 0.307 | 0.339 | 8.691e+06 |
| looped_r2 | looped | R2 | 0.081 | 0.000 | 0.323 | 1.29 | 0.292 | 0.130 | 1.695e+07 |
| looped_r4 | looped | R4 | 0.081 | 0.042 | 0.323 | 1.53 | 0.295 | 0.230 | 3.346e+07 |
| looped_r8 | looped | R8 | 0.076 | 0.042 | 0.281 | 1.50 | 0.297 | 0.227 | 6.648e+07 |
| std_p | std_p | — | 0.154 | 0.292 | 0.583 | 1.95 | 0.436 | 0.423 | 8.699e+06 |
| std_c_r8 | std_c | R8 | 0.159 | 0.333 | 0.562 | 2.00 | 0.446 | 0.447 | 6.648e+07 |
| cot_std_c_r8__T0 | cot | T0 | 0.070 | 0.083 | 0.240 | 1.75 | 0.313 | 0.308 | 7.014e+07 |
| cot_std_c_r8__T8 | cot | T8 | 0.078 | 0.083 | 0.281 | 1.57 | 0.285 | 0.237 | 1.920e+08 |
| cot_std_c_r8__T16 | cot | T16 | 0.062 | 0.042 | 0.250 | 1.33 | 0.288 | 0.150 | 3.553e+08 |
| cot_std_c_r8__T32 | cot | T32 | 0.081 | 0.000 | 0.323 | 1.59 | 0.363 | 0.265 | 5.512e+08 |

Diversity metrics are conditional on collecting valid samples (first K valid draws per graph); raw validity and the fraction of graphs reaching K must be read alongside them. Unique/coverage/entropy are not measures of open-ended novelty or creativity.

### Toy linear probes (native-format valid + corrupted candidates; graph-level split)

| row | kind | loops/budget | validity AUROC | validity acc. | violated-edge macro AP | edges evaluated |
|---|---|---|---:|---:|---:|---:|
| looped_r1 | looped | R1 | 0.779 | 0.679 | 0.322 | 15 |
| looped_r2 | looped | R2 | 0.770 | 0.697 | 0.329 | 15 |
| looped_r4 | looped | R4 | 0.760 | 0.661 | 0.306 | 15 |
| looped_r8 | looped | R8 | 0.706 | 0.679 | 0.301 | 15 |
| std_p | std_p | — | 0.752 | 0.670 | 0.234 | 15 |
| std_c_r8 | std_c | R8 | 0.672 | 0.651 | 0.241 | 15 |
| cot_std_c_r8__T0 | cot | T0 | 0.797 | 0.725 | 0.344 | 15 |
| cot_std_c_r8__T8 | cot | T8 | 0.746 | 0.706 | 0.286 | 15 |
| cot_std_c_r8__T16 | cot | T16 | 0.803 | 0.697 | 0.262 | 15 |
| cot_std_c_r8__T32 | cot | T32 | 0.866 | 0.798 | 0.277 | 15 |

Probes are weak toy proxies: controlled candidate colorings, a logistic regression on one hidden vector, and a 64–96-dimensional tiny model. They say nothing definitive about misalignment or real-world harm monitoring.

## Plots
- `exp1_accuracy_vs_flops.png`
- `exp2_validity_vs_flops.png`
