# Training

## One run

```bash
python scripts/train.py --cache data/cache/hmc_4s --split hmc --frontend pooled --seed 1 \
  --out runs/hmc/pooled_seed1
```

| Option | Values | Meaning |
|---|---|---|
| `--frontend` | `global`, `global_mlp`, `pooled`, `cnn` | global spectrum only; plus a residual MLP on the global spectrum (parameter-comparable control); plus pooled local statistics; plus a local 1-D CNN |
| `--stats` | e.g. `mean,std` | pooled statistics (default `mean,std,max`) |
| `--sequence` | `transformer`, `gru`, `mlp` | causal decoder, or the GRU / epoch-only MLP controls |
| `--power` | `log`, `linear` | log power (default), or linear power for the ablation |
| `--split` | `hmc`, `sedf_a`, `sedf_b` | see [data preparation](data-preparation.md) |
| `--fold` | `0`–`4` | Sleep-EDF outer test fold (default 0) |

The fixed recipe is as follows.
- **Chunking:** chunks of at most 400 epochs, with context and positions reset at each chunk.
- **Loss:** class-weighted cross-entropy with ω_k = N / (5·n_k) from the training labels.
- **Optimization:** AdamW (lr 1e-4, weight decay 0.01), batch 8, gradient clipping at 1.0,
  float32, 20 epochs.
- **Selection:** the checkpoint with the best validation Cohen's κ is kept, the earliest
  epoch on a tie.

Within a seed, every variant starts from the same decoder, input-projection and classifier
weights and sees the same chunk order.

An HMC run takes about 2 minutes on one H200, and a Sleep-EDF CNN run about 30 minutes.

A run directory contains the following files.

| File | Content |
|---|---|
| `config.json` | full configuration, parameter count, environment |
| `history.jsonl` | training loss and all validation metrics per epoch |
| `best.pt` | selected checkpoint (and its epoch) |
| `train_statistics.npz` | standardization statistics and class weights |
| `result.json` | selected epoch and its validation metrics |
| `best_validation_predictions.npz` | validation logits of the selected checkpoint |

## All runs, in parallel

`scripts/jobs.py` prints the exact commands and `scripts/run_parallel.py` runs them across all
visible GPUs (`--per-gpu` concurrent jobs per GPU). Finished runs are skipped, so a job list
can be re-run safely.

```bash
python scripts/jobs.py paper-train    > jobs_train.txt   # 56 runs (listed below)
python scripts/run_parallel.py jobs_train.txt --per-gpu 3
python scripts/jobs.py analyses-train > jobs_extra.txt   # 27 runs for the additional analyses
python scripts/run_parallel.py jobs_extra.txt --per-gpu 3
```

The 56 paper runs are:
- **Table 3 (validation):** global, pooled, local CNN, pooled GRU and epoch MLP on HMC and on
  Sleep-EDF inner splits A and B, seeds 1–3 (45 runs).
- **Table 1:** the Global + MLP control on HMC, seeds 1–3 (3 runs).
- **Table 2:** global and pooled on Sleep-EDF outer folds 1–4, seed 1 (8 runs). Fold 0 reuses
  the split-A seed-1 runs (`runs/sedf_a/*_seed1`), as in the paper.

On 4 H200 GPUs this takes about an hour, dominated by the CNN. The additional runs take about 15 minutes.

Model sizes on HMC (4 channels; the pooled transformer has 2.50M parameters on 2-channel Sleep-EDF):

| Model | Parameters |
|---|---:|
| global transformer | 2,433,349 |
| global + MLP transformer | 2,630,084 |
| pooled transformer | 2,630,213 |
| pooled GRU | 2,632,709 |
| pooled transformer, two statistics | 2,564,677 |
| pooled transformer, one statistic | 2,499,141 |
