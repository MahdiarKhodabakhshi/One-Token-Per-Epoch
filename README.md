# One Token Per Epoch

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](requirements.txt)

This is the official repository for **"One Token Per Epoch: Pooled Local Spectral Statistics for
Compact EEG Sleep Staging"** (ICASSP 2027). It contains the feature extraction, the models
(global-spectrum and pooled-statistics tokenizers, causal TimesFM-2.5 decoder, GRU / MLP
controls), the training and evaluation pipelines for HMC and Sleep-EDF, and the additional
analyses (inference cost, per-stage scores, statistic ablation, artifact sensitivity,
log vs. linear power, frame length).

<p align="center">
  <img src="docs/assets/pipeline.gif" width="900" alt="Each 30-s EEG epoch is cut into 14 overlapping 4-s frames; their log spectra give a global Welch spectrum and order-free local statistics (max, mean, std), which are projected and summed into one 256-d token per epoch and decoded by a 6-layer causal transformer.">
</p>

Each 30-s epoch becomes **one token**. The token combines the epoch's global log spectrum with
the mean, standard deviation and maximum of its 4-s local log spectra:
z<sub>t</sub> = W<sub>g</sub> g̃<sub>t</sub> + W<sub>r</sub> r<sub>t</sub> + b.
A 6-layer causal decoder (2.63M parameters) reads the sequence of tokens and predicts each
epoch's stage from the current and past epochs only.

## Documentation

| Guide | Description |
| --- | --- |
| [Downloads and environment](docs/downloads-and-environment.md) | Install the environment and download HMC and Sleep-EDF from PhysioNet. |
| [Data preparation](docs/data-preparation.md) | Build the spectral feature caches; feature definition and subject splits. |
| [Training](docs/training.md) | Train one model or every paper run in parallel across GPUs. |
| [Evaluation](docs/evaluation.md) | Score checkpoints on test and rebuild the paper tables; metrics and bootstrap. |
| [Additional analyses](docs/additional-analyses.md) | Cost and real-time feasibility, per-stage results, ablations, artifact sensitivity. |

## Quick start

```bash
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt

# HMC v1.1 from PhysioNet (about 16 GB)
wget -r -N -c -np -nH --cut-dirs=3 -P data/raw/hmc https://physionet.org/files/hmc-sleep-staging/1.1/recordings/

python scripts/build_cache.py --corpus hmc --raw data/raw/hmc --out data/cache/hmc_4s
python scripts/train.py --cache data/cache/hmc_4s --split hmc --frontend pooled --seed 1 --out runs/hmc/pooled_seed1
python scripts/evaluate.py --run runs/hmc/pooled_seed1
```

Training takes about 2 minutes on one H200. To reproduce every table:

```bash
python scripts/jobs.py paper-train > jobs.txt && python scripts/run_parallel.py jobs.txt --per-gpu 3
python scripts/jobs.py paper-test  > jobs.txt && python scripts/run_parallel.py jobs.txt
python scripts/summarize_paper.py
```

## Results

HMC test (26 subjects, 23,871 epochs), mean ± SD over seeds 1–3:

| Model | BAC (%) | κ | wF1 (%) |
| --- | ---: | ---: | ---: |
| tf64 transformer (global spectrum only) | 73.53 ± 0.60 | 0.6603 ± 0.0068 | 73.68 ± 0.79 |
| Pooled GRU | 76.30 ± 0.18 | 0.6951 ± 0.0107 | 76.57 ± 1.12 |
| **Pooled transformer** | **76.82 ± 0.46** | **0.7129 ± 0.0054** | **78.05 ± 0.32** |

Pooling improves BAC over the global spectrum by 3.29 ± 1.07 points (3/3 seeds; 95% subject
interval [2.17, 4.48]). All tables, including the Sleep-EDF reserved fold and the validation
ablations, are in [`results/paper_tables.md`](results/paper_tables.md), and the additional analyses are in
[`results/analyses/`](results/analyses).

## Repository layout

```
otpe/            package: features, datasets and splits, models, training, evaluation, streaming
scripts/         build_cache, train, evaluate, run_parallel, jobs, summarize_paper
scripts/analyses cost, per-stage / ablation summaries, artifact sensitivity
tests/           CPU unit tests (shapes, causality, streaming equivalence)
results/         tables and CSVs produced by the scripts above
```

## Citation

```bibtex
@inproceedings{khodabakhshi2027onetoken,
  title     = {One Token Per Epoch: Pooled Local Spectral Statistics for Compact {EEG} Sleep Staging},
  author    = {Khodabakhshi, Mahdiar and Khan, Naimul},
  booktitle = {IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  year      = {2027}
}
```

## License

Released under the [MIT License](LICENSE). The HMC and Sleep-EDF data are distributed by
PhysioNet under their own licenses.
