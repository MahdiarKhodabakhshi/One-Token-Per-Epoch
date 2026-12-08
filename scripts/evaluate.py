#!/usr/bin/env python3
"""Score a trained run (or released checkpoint directory) on the test recordings of its split.

The checkpoint is first re-scored on validation and must reproduce the stored validation
metrics. Writes test_result.json and test_epochs.npz (per-epoch recording ID, subject,
epoch index, label, prediction, probabilities, logits) into the run directory.

    python scripts/evaluate.py --run runs/hmc/pooled_seed1 --cache data/cache/hmc_4s
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from otpe.data import load_split
from otpe.evaluation import evaluate_records, per_epoch_table
from otpe.training import load_run


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--cache", type=Path, default=None, help="defaults to the cache recorded in config.json")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--force", action="store_true", help="overwrite an existing test_result.json")
    args = ap.parse_args()
    if (args.run / "test_result.json").exists() and not args.force:
        print(f"skip {args.run} (test_result.json exists)")
        return
    model, stats, config, epoch = load_run(args.run, args.device)
    cache = args.cache or config["cache"]
    groups, manifest = load_split(cache, config["split"], ("val", "test"), config.get("power", "log"), config.get("fold", 0))

    validation, _ = evaluate_records(model, groups["val"], stats, args.device, config["max_len"])
    stored = json.loads((args.run / "result.json").read_text())["metrics"]
    if any(not np.isclose(validation[k], stored[k], rtol=0, atol=1e-9) for k in ("acc", "bal_acc", "kappa")):
        raise SystemExit(f"Validation replay differs from the stored metrics: {validation['bal_acc']} vs {stored['bal_acc']}")

    metrics, predictions = evaluate_records(model, groups["test"], stats, args.device, config["max_len"])
    table = per_epoch_table(predictions)
    subject = {r["key"]: r["subject"] for r in manifest["records"]}
    table["subject_id"] = np.array([subject[k] for k in table["recording_id"]], dtype=np.int64)
    np.savez_compressed(args.run / "test_epochs.npz", **table)
    result = dict(split="test", data_split=config["split"], fold=config.get("fold", 0), metrics=metrics, best_epoch=epoch,
                  parameters=config["parameters"], validation_metrics=validation,
                  test_recordings=len(groups["test"]), test_subjects=len(set(table["subject_id"].tolist())))
    (args.run / "test_result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"{args.run}: test acc {metrics['acc']:.2f}  BAC {metrics['bal_acc']:.2f}  "
          f"kappa {metrics['kappa']:.4f}  wF1 {metrics['weighted_f1']:.2f}")


if __name__ == "__main__":
    main()
