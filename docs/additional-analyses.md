# Additional analyses

Six follow-up analyses on HMC. Each one changes a single factor of the pooled model and
reports every run. Thresholds and choices were fixed before the test results were computed.
Full tables are in [`results/analyses/`](../results/analyses). Intervals are 2,000-draw
subject-cluster bootstrap 95% intervals, conditional on the trained checkpoints (see
[evaluation](evaluation.md)).

```bash
python scripts/jobs.py analyses-train > jobs.txt && python scripts/run_parallel.py jobs.txt --per-gpu 3
python scripts/jobs.py analyses-test  > jobs.txt && python scripts/run_parallel.py jobs.txt
python scripts/analyses/cost.py all                 # A (uses one GPU and all CPU threads)
python scripts/analyses/summarize.py                # B, C, E, F
python scripts/analyses/artifacts.py                # D (reads the raw HMC test recordings)
```

## A. Inference cost and real-time feasibility

Per new 30-s epoch at batch 1, with 50 warm-up and 1,000 timed iterations (median and p95).
The decoder is timed two ways: as a full recompute over a 400-epoch context (the worst case),
and as an incremental step that reuses the key/value cache (transformer) or the hidden state
(GRU). Both give the same logits as the full recompute.

Measured on an Intel Xeon 6738P (128 logical CPUs) and an NVIDIA H200 NVL, with PyTorch 2.7.0 (CUDA 12.6), NumPy 2.2.6, SciPy 1.15.3 and transformers 5.12.0. The 2,630,213-parameter transformer uses about 0.17% of the 30-s budget on one CPU thread in the worst case, and 0.015% with the KV cache. CPU peak RSS is mostly the Python/PyTorch runtime (about 670 MiB before the model is built).

Feature extraction (raw 4 × 7,680 µV epoch to standardized global and pooled features, 1 CPU thread): median 1.86 ms, p95 1.93 ms.

| Model | Decoding | Device | Median (ms) | p95 (ms) | FLOPs | Peak memory | End to end (ms) | Share of 30 s |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pooled transformer | full recompute, 400 epochs | CPU, 1 thread | 48.83 | 49.23 | 3.08 G | 711 MiB (RSS) | 50.69 | 0.169% |
| Pooled transformer | full recompute, 400 epochs | CPU, 128 threads | 40.83 | 42.65 | 3.08 G | 731 MiB (RSS) | 42.69 | 0.142% |
| Pooled transformer | full recompute, 400 epochs | GPU | 3.32 | 3.35 | 3.08 G | 56 MiB (GPU) | 5.18 | 0.017% |
| Pooled transformer | incremental step | CPU, 1 thread | 2.69 | 2.78 | 7.7 M | 709 MiB (RSS) | 4.55 | 0.015% |
| Pooled transformer | incremental step | CPU, 128 threads | 3.22 | 3.34 | 7.7 M | 734 MiB (RSS) | 5.08 | 0.017% |
| Pooled transformer | incremental step | GPU | 2.90 | 2.93 | 7.7 M | 56 MiB (GPU) | 4.76 | 0.016% |
| Pooled GRU | full recompute, 400 epochs | CPU, 1 thread | 78.53 | 79.14 | 2.10 G | 709 MiB (RSS) | 80.39 | 0.268% |
| Pooled GRU | full recompute, 400 epochs | CPU, 128 threads | 182.58 | 304.04 | 2.10 G | 720 MiB (RSS) | 184.44 | 0.615% |
| Pooled GRU | full recompute, 400 epochs | GPU | 15.06 | 15.18 | 2.10 G | 107 MiB (GPU) | 16.92 | 0.056% |
| Pooled GRU | incremental step | CPU, 1 thread | 0.66 | 0.67 | 5.2 M | 702 MiB (RSS) | 2.52 | 0.008% |
| Pooled GRU | incremental step | CPU, 128 threads | 1.02 | 1.05 | 5.2 M | 715 MiB (RSS) | 2.88 | 0.010% |
| Pooled GRU | incremental step | GPU | 0.32 | 0.35 | 5.2 M | 107 MiB (GPU) | 2.18 | 0.007% |

The analytic FLOP count (multiply-add = 2) is the one to quote. `FlopCounterMode` misses
scaled-dot-product attention on CPU and the cuDNN GRU on GPU. Using all CPU threads does not
help at batch 1.

## B. Per-stage results

Pooled vs. global (tf64), test recall per stage, in percentage points:

| Stage | Global recall | Pooled recall | Δ recall | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| W | 84.1 ± 3.4 | 85.1 ± 2.2 | +0.9 | [−1.3, +3.2] |
| N1 | 46.2 ± 5.3 | 50.9 ± 4.8 | +4.7 | [+2.7, +6.9] |
| N2 | 67.8 ± 0.8 | 76.4 ± 2.1 | +8.6 | [+4.4, +12.9] |
| N3 | 84.4 ± 1.4 | 85.9 ± 2.2 | +1.5 | [−0.6, +4.1] |
| REM | 85.1 ± 3.0 | 85.9 ± 4.2 | +0.8 | [−1.5, +3.3] |

The gain is concentrated in N2 and N1. For W, N3 and REM the intervals include zero. Per-stage
F1 is higher for the pooled model on all five stages. For example, the global model labels
true N2 as N3 15.5% of the time, against 10.4% for the pooled model.

## C. Which pooled statistics matter

Only the pooled part of the token changes; W<sub>r</sub>'s input width becomes k·C·B.

| Statistics | Test BAC | Δ vs. full pooled [95%] | Share of the pooled gain over global |
| --- | ---: | ---: | ---: |
| mean, std, max (full) | 76.82 ± 0.46 | — | 100% |
| mean, std | 77.05 ± 0.31 | +0.23 [−0.67, +1.05] | 107% |
| mean, max | 76.93 ± 0.84 | +0.11 [−0.89, +0.87] | 103% |
| std, max | 76.78 ± 0.57 | −0.04 [−0.94, +0.74] | 99% |
| std | 76.32 ± 1.17 | −0.50 [−1.20, +0.24] | 85% |
| max | 75.96 ± 1.13 | −0.86 [−1.60, −0.16] | 74% |
| mean | 75.90 ± 1.02 | −0.92 [−1.85, +0.01] | 72% |
| none (global only) | 73.53 ± 0.60 | −3.29 | 0% |

Any two statistics match the full model, and max is not needed: mean and std alone keep the
whole gain. A single statistic recovers 72–85% of it. Seed SDs (about 1 BAC point) are as
large as the differences between subsets.

## D. Artifact sensitivity

A test epoch is flagged when any channel of the raw µV signal meets any of three rules:
peak-to-peak > 500 µV; SD < 0.5 µV over any 5-s window; or mean 20–49 Hz log power above the
channel's training-set 99th percentile. A sensitivity setting uses 300 µV and the 99.5th
percentile. Both settings are reported.

| Setting | Flagged epochs | Pooled − global, all epochs | Pooled − global, clean epochs |
| --- | ---: | ---: | ---: |
| 500 µV / P99 | 16.4% | +3.29 [+2.17, +4.48] | +2.27 [+1.22, +3.38] |
| 300 µV / P99.5 | 31.0% | +3.29 [+2.17, +4.48] | +1.47 [+0.55, +2.45] |

The pooled model's advantage stays positive on clean epochs but shrinks, because the global
model improves on clean epochs while the pooled model does not change (76.8 BAC). Part of the
gain is therefore robustness to high-amplitude epochs. The amplitude rule acts on the
unfiltered signal, so it also flags physiological high-amplitude sleep: 18% of N3 epochs at
500 µV. The flat-signal rule flags no epochs; the smallest 5-s SD in the test set is 2.9 µV.

## E. Log vs. linear power

Removing the log from both the global and the local features (same standardization and
pooling) lowers test BAC from 76.82 to 72.78 ± 1.09. That is Δ −4.04 [−5.59, −2.74], with all
three seeds lower, and below the log-power global model.

## F. Frame length

| Frames | J | Test BAC | Δ vs. 4-s frames [95%] |
| --- | ---: | ---: | ---: |
| 2-s Hann, 1-s hop | 29 | 77.07 ± 0.42 | +0.25 [−0.57, +0.95] |
| 4-s Hann, 2-s hop (default) | 14 | 76.82 ± 0.46 | — |
| 8-s Hann, 4-s hop | 6 | 76.98 ± 0.20 | +0.16 [−0.53, +0.77] |

The result does not depend on the frame length.
