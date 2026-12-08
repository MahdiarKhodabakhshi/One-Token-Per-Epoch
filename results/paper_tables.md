# Paper tables

Regenerated from the run directories by `python scripts/summarize_paper.py`. HMC intervals are 2,000-draw subject-cluster bootstrap 95% intervals (seed 20260909), conditional on the trained checkpoints.

## Table 1. HMC test (26 subjects; 23,871 epochs), mean ± sample SD over seeds 1–3

| Model | Params | BAC (%) | κ | wF1 (%) |
|---|---:|---:|---:|---:|
| Global Trans. | 2,433,349 | 73.53 ± 0.60 | 0.6603 ± 0.0068 | 73.68 ± 0.79 |
| Global + MLP Trans. | 2,630,084 | 74.18 ± 0.21 | 0.6721 ± 0.0038 | 74.85 ± 0.48 |
| Pooled GRU | 2,632,709 | 76.30 ± 0.18 | 0.6951 ± 0.0107 | 76.57 ± 1.12 |
| Pooled Trans. | 2,630,213 | 76.82 ± 0.46 | 0.7129 ± 0.0054 | 78.05 ± 0.32 |

| Paired contrast (BAC) | Δ ± seed SD | Positive seeds | 95% subject interval |
|---|---:|---:|---:|
| Pooled Trans. − Global Trans. | +3.29 ± 1.07 | 3/3 | [+2.17, +4.48] |
| Pooled Trans. − Global + MLP Trans. | +2.64 ± 0.47 | 3/3 | [+1.70, +3.65] |
| Pooled Trans. − Pooled GRU | +0.52 ± 0.63 | 2/3 | [-1.09, +2.59] |

## Table 2. Sleep-EDF test over five outer subject folds (78 subjects; 195,469 epochs), training seed 1

Mean ± sample SD across folds.

| Model | Acc. (%) | κ | wF1 (%) |
|---|---:|---:|---:|
| Global Trans. | 78.47 ± 2.30 | 0.7072 ± 0.0274 | 79.14 ± 2.10 |
| Pooled Trans. | 80.68 ± 2.29 | 0.7379 ± 0.0295 | 81.31 ± 2.26 |

Paired accuracy Δ (Pooled − Global): +2.21 ± 0.32, higher in 5/5 folds. Test folds cover 78 subjects and 195,469 epochs.

| Fold | Test subjects | Test epochs | Global acc. | Pooled acc. | Δ |
|---:|---:|---:|---:|---:|---:|
| 0 | 16 | 38,269 | 75.27 | 77.39 | +2.12 |
| 1 | 16 | 43,277 | 81.39 | 83.71 | +2.32 |
| 2 | 16 | 36,771 | 79.10 | 81.32 | +2.22 |
| 3 | 15 | 39,466 | 77.33 | 79.97 | +2.64 |
| 4 | 15 | 37,686 | 79.26 | 81.02 | +1.76 |

## Table 3. Validation comparisons (paired Δ ± sample SD over seeds 1–3, absolute %)

| Comparison | HMC ΔBAC | SEDF-A ΔAcc. | SEDF-B ΔAcc. |
|---|---:|---:|---:|
| Pooled − global spectrum | +3.18 ± 1.39 | +1.61 ± 0.29 | +1.77 ± 0.17 |
| Local CNN − global spectrum | +1.51 ± 0.63 | +1.14 ± 0.13 | +1.40 ± 0.03 |
| Transformer − epoch MLP | +4.94 ± 1.28 | +5.57 ± 0.43 | +3.54 ± 0.28 |
| GRU − epoch MLP | +5.16 ± 0.11 | +4.30 ± 0.67 | +2.63 ± 0.51 |
| Transformer − GRU | -0.22 ± 1.34 | +1.28 ± 0.25 | +0.91 ± 0.56 |

The paper's Table 3 shows the HMC and SEDF-A columns; the SEDF-B values for the two spectral rows are quoted in its text.

## Differences from the submitted paper

All Table 1 and Table 2 entries, paired differences and intervals match the paper, except one rounding: the Pooled GRU HMC BAC mean is 76.3037, printed as 76.31 in the paper. Four validation entries, all involving GRU or CNN runs, differ from the paper in the last digit; the values here are the ones the released runs produce:

| Entry | This repository | Paper |
|---|---:|---:|
| Table 3, Local CNN − global spectrum, HMC | +1.51 ± 0.63 | +1.49 ± 0.61 |
| Table 3, Transformer − GRU, HMC | −0.22 ± 1.34 | −0.22 ± 1.33 |
| Table 3, Transformer − GRU, SEDF-A | +1.28 ± 0.25 | +1.27 ± 0.26 |
| Text, Local CNN − global spectrum, SEDF-B | +1.40 ± 0.03 | +1.39 ± 0.02 |
