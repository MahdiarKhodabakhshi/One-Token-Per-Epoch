# Paper tables

Mean ± sample SD over seeds 1–3. Intervals: 2,000-draw subject-cluster bootstrap (seed 20260909), conditional on the trained checkpoints.

## Table 1: HMC test

| Model | BAC (%) | κ | wF1 (%) |
|---|---:|---:|---:|
| tf64 Trans. | 73.53 ± 0.60 | 0.6603 ± 0.0068 | 73.68 ± 0.79 |
| Pooled GRU | 76.30 ± 0.18 | 0.6951 ± 0.0107 | 76.57 ± 1.12 |
| Pooled Trans. | 76.82 ± 0.46 | 0.7129 ± 0.0054 | 78.05 ± 0.32 |

| Contrast (BAC (%)) | Paired Δ ± seed SD | Positive seeds | 95% subject interval |
|---|---:|---:|---:|
| Pooled Trans. − tf64 Trans. | +3.29 ± 1.07 | 3/3 | [+2.17, +4.48] |
| Pooled Trans. − Pooled GRU | +0.52 ± 0.63 | 2/3 | [-1.09, +2.59] |

## Table 2: Sleep-EDF reserved outer fold 0, test

| Model | Acc. (%) | κ | wF1 (%) |
|---|---:|---:|---:|
| tf64 Trans. | 76.31 ± 1.16 | 0.6869 ± 0.0151 | 77.13 ± 0.90 |
| Pooled GRU | 76.25 ± 0.79 | 0.6873 ± 0.0114 | 76.93 ± 0.96 |
| Pooled Trans. | 77.59 ± 0.41 | 0.7018 ± 0.0050 | 78.12 ± 0.23 |

| Contrast (Acc. (%)) | Paired Δ ± seed SD | Positive seeds | 95% subject interval |
|---|---:|---:|---:|
| Pooled Trans. − tf64 Trans. | +1.28 ± 0.81 | 3/3 | [-1.35, +2.94] |
| Pooled Trans. − Pooled GRU | +1.34 ± 0.65 | 3/3 | [+0.37, +2.33] |

## Table 3: validation ablations (paired Δ ± seed SD, percentage points)

| Contrast | HMC BAC Δ | Sleep-EDF A acc. Δ | Sleep-EDF B acc. Δ |
|---|---:|---:|---:|
| pooled − tf64 | +3.18 ± 1.39 | +1.61 ± 0.29 | +1.77 ± 0.17 |
| local CNN − tf64 | +1.51 ± 0.63 | +1.14 ± 0.13 | +1.40 ± 0.03 |
| transformer − epoch MLP | +4.94 ± 1.28 | +5.57 ± 0.43 | +3.54 ± 0.28 |
| GRU − epoch MLP | +5.16 ± 0.11 | +4.30 ± 0.67 | +2.63 ± 0.51 |
| transformer − GRU | -0.22 ± 1.34 | +1.28 ± 0.25 | +0.91 ± 0.56 |
