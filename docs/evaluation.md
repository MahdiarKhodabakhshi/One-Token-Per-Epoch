# Evaluation

## Test scores

```bash
python scripts/evaluate.py --run runs/hmc/pooled_seed1
# or every model reported on test:
python scripts/jobs.py paper-test > jobs_test.txt && python scripts/run_parallel.py jobs_test.txt   # 22 runs
```

The selected checkpoint is first re-scored on validation, and it must reproduce the stored
validation metrics before the test set is touched. Test metrics are computed once, with the
training-set statistics, and nothing is selected on test. Each run gets two new files:

- `test_result.json`: accuracy, BAC, κ, macro-F1, weighted F1, per-class F1, confusion matrix.
- `test_epochs.npz`: one row per test epoch, with recording ID, subject ID, epoch index,
  true label, predicted label, class probabilities and logits.

## Paper tables

```bash
python scripts/summarize_paper.py        # -> results/paper_tables.md, results/paper_tables.csv
```

## Metrics and uncertainty

- Test epochs are pooled across recordings before computing accuracy, balanced accuracy (BAC,
  the mean recall over W, N1, N2, N3 and REM), Cohen's κ and support-weighted F1.
- HMC results are mean ± sample SD over seeds 1–3. Sleep-EDF results are mean ± sample SD over the
  five outer folds with training seed 1, so that SD describes variation across subject folds, not seeds.
  A paired Δ is the mean ± SD of the within-seed (or within-fold) differences.
- HMC intervals are percentile 95% intervals from 2,000 subject-cluster bootstrap draws
  (seed 20260909, `otpe.evaluation.paired_bootstrap`).
  - Each draw resamples whole test subjects jointly for both models and all seeds.
    Both Sleep-EDF nights of a subject move together.
  - Each draw recomputes the pooled metric per seed and averages the paired difference over
    the seeds.
  - The intervals are conditional on the trained checkpoints: they do not include
    training-seed variability.
- Primary metrics are BAC for HMC and accuracy for Sleep-EDF.

## Online use

The model is causal, so each epoch is scored from the current and past epochs only.
`otpe.streaming.transformer_step` scores one new epoch with a key/value cache, and
`otpe.streaming.gru_step` does the same with the GRU state. Both match the full recompute
(`tests/test_models.py`). Costs are in [additional analyses](additional-analyses.md).
