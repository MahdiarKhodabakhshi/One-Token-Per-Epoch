# Downloads and environment

## Environment

Python 3.10 or newer and one CUDA GPU. The paper results were produced with Python 3.12,
PyTorch 2.7.0 (CUDA 12.6) and transformers 5.12.0.

```bash
git clone https://github.com/MahdiarKhodabakhshi/One-Token-Per-Epoch.git
cd One-Token-Per-Epoch
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r requirements.txt
python -m pytest -q          # shape, causality and streaming checks (CPU, a few seconds)
```

`transformers` is used only for the TimesFM-2.5 decoder layer definition. No pretrained
weights are downloaded; every model is trained from scratch.

## Datasets

Both corpora are public on PhysioNet. Download them into `data/raw/` (about 16 GB for HMC and
7 GB for the Sleep-EDF cassette subset).

**HMC** (Haaglanden Medisch Centrum sleep staging database, v1.1, 151 recordings):

```bash
wget -r -N -c -np -nH --cut-dirs=3 -P data/raw/hmc \
  https://physionet.org/files/hmc-sleep-staging/1.1/recordings/
# -> data/raw/hmc/recordings/SN001.edf, SN001_sleepscoring.edf, ...
```

**Sleep-EDF Expanded** (cassette subset, 153 recordings from 78 subjects):

```bash
wget -r -N -c -np -nH --cut-dirs=3 -P data/raw/sleep-edf \
  https://physionet.org/files/sleep-edfx/1.0.0/sleep-cassette/
# -> data/raw/sleep-edf/sleep-cassette/SC4001E0-PSG.edf, SC4001EC-Hypnogram.edf, ...
```

## Checkpoints

The trained checkpoints (all seeds of every model reported on test) will be published on
Hugging Face. Each checkpoint directory has the same layout as a training run
(`config.json`, `best.pt`, `train_statistics.npz`, `result.json`). Place it under `runs/` and
evaluate it as described in [evaluation](evaluation.md).
