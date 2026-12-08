# Additional analyses B, C, E, F (HMC test)

Mean ± sample SD over seeds 1–3; paired Δ are seed-paired. Intervals: 2,000-draw subject-cluster bootstrap (seed 20260909) resampling whole test subjects jointly across models and seeds, conditional on the checkpoints.

## B. Per-stage test scores (HMC)

| Stage | Global recall | Pooled recall | Δ recall | 95% subject interval | Global F1 | Pooled F1 |
|---|---:|---:|---:|---:|---:|---:|
| W | 84.1 ± 3.4 | 85.1 ± 2.2 | +0.9 | [-1.3, +3.2] | 82.0 ± 1.8 | 85.7 ± 0.4 |
| N1 | 46.2 ± 5.3 | 50.9 ± 4.8 | +4.7 | [+2.7, +6.9] | 44.8 ± 2.5 | 49.8 ± 2.0 |
| N2 | 67.8 ± 0.8 | 76.4 ± 2.1 | +8.6 | [+4.4, +12.9] | 74.1 ± 0.9 | 78.7 ± 0.8 |
| N3 | 84.4 ± 1.4 | 85.9 ± 2.2 | +1.5 | [-0.6, +4.1] | 78.1 ± 1.9 | 83.4 ± 1.0 |
| REM | 85.1 ± 3.0 | 85.9 ± 4.2 | +0.8 | [-1.5, +3.3] | 80.9 ± 0.1 | 83.9 ± 1.2 |

Row-normalized confusion matrices (counts summed over seeds; rows are the true stage).

**global**

| True \ Pred | W | N1 | N2 | N3 | REM |
|---|---:|---:|---:|---:|---:|
| W | 84.1% | 14.0% | 0.5% | 0.7% | 0.7% |
| N1 | 20.9% | 46.2% | 17.2% | 2.8% | 12.8% |
| N2 | 1.6% | 9.3% | 67.8% | 15.5% | 5.8% |
| N3 | 0.2% | 1.5% | 13.6% | 84.4% | 0.3% |
| REM | 1.1% | 8.0% | 5.1% | 0.7% | 85.1% |

**pooled**

| True \ Pred | W | N1 | N2 | N3 | REM |
|---|---:|---:|---:|---:|---:|
| W | 85.1% | 14.1% | 0.3% | 0.0% | 0.5% |
| N1 | 15.0% | 50.9% | 23.8% | 0.8% | 9.5% |
| N2 | 0.7% | 8.1% | 76.4% | 10.4% | 4.4% |
| N3 | 0.1% | 0.6% | 13.5% | 85.9% | 0.0% |
| REM | 0.3% | 6.7% | 6.8% | 0.2% | 85.9% |

## C. Pooled-statistic subsets

| Model | Params | Best epochs | Val BAC | Test BAC | Test κ | Test wF1 |
|---|---:|---:|---:|---:|---:|---:|
| global (tf64) | 2,433,349 | 16/16/14 | 73.56 ± 0.63 | 73.53 ± 0.60 | 0.6603 ± 0.0068 | 73.68 ± 0.79 |
| full pooled (4-s, log) | 2,630,213 | 12/14/19 | 76.74 ± 0.76 | 76.82 ± 0.46 | 0.7129 ± 0.0054 | 78.05 ± 0.32 |
| mean + std | 2,564,677 | 16/12/19 | 76.39 ± 0.76 | 77.05 ± 0.31 | 0.7088 ± 0.0063 | 77.57 ± 0.92 |
| max | 2,499,141 | 20/20/10 | 75.77 ± 0.32 | 75.96 ± 1.13 | 0.6985 ± 0.0146 | 76.98 ± 1.30 |
| mean | 2,499,141 | 12/20/15 | 74.42 ± 1.01 | 75.90 ± 1.02 | 0.6952 ± 0.0121 | 76.66 ± 0.89 |
| std | 2,499,141 | 13/15/8 | 76.16 ± 0.89 | 76.32 ± 1.17 | 0.7027 ± 0.0124 | 76.97 ± 1.21 |
| mean + max | 2,564,677 | 16/15/13 | 76.70 ± 1.49 | 76.93 ± 0.84 | 0.7095 ± 0.0079 | 77.81 ± 0.78 |
| std + max | 2,564,677 | 15/19/14 | 77.13 ± 0.21 | 76.78 ± 0.57 | 0.7006 ± 0.0076 | 77.27 ± 0.82 |

| Contrast | Test ΔBAC ± seed SD | Positive seeds | 95% subject interval | Val ΔBAC | Share of pooled gain |
|---|---:|---:|---:|---:|---:|
| mean + std − full pooled | +0.23 ± 0.73 | 1/3 | [-0.67, +1.05] | -0.35 |  |
| mean + std − global | +3.52 ± 0.41 | 3/3 | [+2.36, +4.75] | +2.83 | 107% |
| max − full pooled | -0.86 ± 1.56 | 1/3 | [-1.60, -0.16] | -0.96 |  |
| max − global | +2.43 ± 0.62 | 3/3 | [+1.36, +3.61] | +2.22 | 74% |
| mean − full pooled | -0.92 ± 1.45 | 1/3 | [-1.85, +0.01] | -2.32 |  |
| mean − global | +2.37 ± 0.52 | 3/3 | [+1.35, +3.51] | +0.86 | 72% |
| std − full pooled | -0.50 ± 1.35 | 1/3 | [-1.20, +0.24] | -0.58 |  |
| std − global | +2.79 ± 1.20 | 3/3 | [+1.82, +3.82] | +2.60 | 85% |
| mean + max − full pooled | +0.11 ± 1.30 | 2/3 | [-0.89, +0.87] | -0.04 |  |
| mean + max − global | +3.40 ± 0.25 | 3/3 | [+2.43, +4.47] | +3.14 | 103% |
| std + max − full pooled | -0.04 ± 0.64 | 2/3 | [-0.94, +0.74] | +0.40 |  |
| std + max − global | +3.25 ± 0.93 | 3/3 | [+2.42, +4.10] | +3.58 | 99% |

## E. Log vs linear power

| Model | Params | Best epochs | Val BAC | Test BAC | Test κ | Test wF1 |
|---|---:|---:|---:|---:|---:|---:|
| full pooled (4-s, log) | 2,630,213 | 12/14/19 | 76.74 ± 0.76 | 76.82 ± 0.46 | 0.7129 ± 0.0054 | 78.05 ± 0.32 |
| linear power | 2,630,213 | 17/11/14 | 71.86 ± 0.72 | 72.78 ± 1.09 | 0.6552 ± 0.0095 | 73.20 ± 0.84 |

| Contrast | Test ΔBAC ± seed SD | Positive seeds | 95% subject interval | Val ΔBAC | Share of pooled gain |
|---|---:|---:|---:|---:|---:|
| linear power − full pooled | -4.04 ± 1.38 | 0/3 | [-5.59, -2.74] | -4.88 |  |

## F. Frame length

| Model | Params | Best epochs | Val BAC | Test BAC | Test κ | Test wF1 |
|---|---:|---:|---:|---:|---:|---:|
| full pooled (4-s, log) | 2,630,213 | 12/14/19 | 76.74 ± 0.76 | 76.82 ± 0.46 | 0.7129 ± 0.0054 | 78.05 ± 0.32 |
| 2-s frames, 1-s hop (J = 29) | 2,630,213 | 16/17/14 | 76.65 ± 0.26 | 77.07 ± 0.42 | 0.7168 ± 0.0025 | 78.59 ± 0.37 |
| 8-s frames, 4-s hop (J = 6) | 2,630,213 | 13/14/14 | 77.03 ± 0.70 | 76.98 ± 0.20 | 0.7042 ± 0.0019 | 77.52 ± 0.26 |

| Contrast | Test ΔBAC ± seed SD | Positive seeds | 95% subject interval | Val ΔBAC | Share of pooled gain |
|---|---:|---:|---:|---:|---:|
| 2-s frames, 1-s hop (J = 29) − full pooled | +0.25 ± 0.09 | 3/3 | [-0.57, +0.95] | -0.09 |  |
| 8-s frames, 4-s hop (J = 6) − full pooled | +0.16 ± 0.29 | 2/3 | [-0.53, +0.77] | +0.30 |  |

