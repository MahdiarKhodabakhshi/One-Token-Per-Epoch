# Data preparation

## Feature caches

Spectral frames are extracted once per corpus and stored as one `frames.npy` /
`labels.npy` pair per recording, with a `manifest.json` holding SHA-256 hashes.

```bash
python scripts/build_cache.py --corpus hmc  --raw data/raw/hmc  --out data/cache/hmc_4s
python scripts/build_cache.py --corpus sedf --raw data/raw/sleep-edf/sleep-cassette --out data/cache/sedf_4s
# Frame-length analysis only:
python scripts/build_cache.py --corpus hmc --raw data/raw/hmc --out data/cache/hmc_2s --frame-sec 2
python scripts/build_cache.py --corpus hmc --raw data/raw/hmc --out data/cache/hmc_8s --frame-sec 8
```

Each takes about a minute with 32 workers (`--workers`). HMC yields 137,243 epochs and Sleep-EDF 195,469.

## What is extracted

For each 30-s epoch and EEG channel (amplitudes in µV):

- 4-s Hann frames with a 2-s hop, kept inside the epoch (J = 14). Each frame's mean is removed.
- Power spectral density averaged into B = 64 log-spaced bins from 0.5 to 49 Hz. A bin that
  contains no Fourier frequency uses the nearest one.
- Natural log with ε = 1e-12.
- Slot 0 holds the log of the frame-averaged (Welch) spectrum, the **global** feature.
  Slots 1..J hold the log power of each frame, the **local** features.

The array per recording is `(epochs, channels, 1 + J, 64)`. Standardization is applied at
training time, per channel × bin, with training-set statistics. For local features those
statistics are pooled over epochs and frames, and the variance is floored at 1e-6. They are
saved with each run and reused unchanged for validation and test.

## Corpora and splits

| Corpus | Channels | Rate | Split | Train / val / test |
|---|---|---|---|---|
| HMC v1.1 | F4-M1, C4-M1, O2-M1, C3-M2 | 256 Hz | `hmc`: NeuroLM positional split (first 100 sorted recordings train, next 25 validation, last 26 test) | 91,248 / 22,124 / 23,871 epochs |
| Sleep-EDF Expanded (cassette) | Fpz-Cz, Pz-Oz | 100 Hz | `sedf_a` / `sedf_b`: outer fold 0 of a 5-fold subject split (seed 42) is the test set (16 subjects, 38,269 epochs); the remaining subjects are split into train / validation with seed 20260908 (A) or 20260909 (B) | A: 125,028 / 32,172 / 38,269 epochs |

HMC keeps all scored epochs. Sleep-EDF merges R&K stages 3 and 4 into N3, drops movement
and unknown epochs, and keeps 30 minutes of wake around the sleep period. Both nights of a
Sleep-EDF subject always stay in the same split. Split roles are computed from subject IDs
when a cache is loaded (`otpe.datasets.split_roles`). The cache itself is split-agnostic,
and test recordings are only loaded by `scripts/evaluate.py`.
