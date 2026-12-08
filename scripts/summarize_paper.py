#!/usr/bin/env python3
"""Rebuild the paper tables from runs/ and write results/paper_tables.{md,csv}.

Table 1: HMC test. Table 2: Sleep-EDF reserved fold test. Table 3: validation ablations.
Paired test contrasts carry 2,000-draw subject-cluster bootstrap 95% intervals.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from otpe.evaluation import paired_bootstrap, subject_confusions

SEEDS = (1, 2, 3)
PRIMARY = {"hmc": "bal_acc", "sedf_a": "acc", "sedf_b": "acc"}
LABEL = {"tf64": "tf64 Trans.", "pooled": "Pooled Trans.", "pooled_gru": "Pooled GRU", "cnn": "Local CNN Trans.",
         "pooled_mlp": "Pooled epoch MLP"}


def mean_sd(values):
    a = np.asarray(values, dtype=float)
    return float(a.mean()), float(a.std(ddof=1))


def test_runs(runs, split, name):
    out = []
    for s in SEEDS:
        d = runs / split / f"{name}_seed{s}"
        r = json.loads((d / "test_result.json").read_text())
        with np.load(d / "test_epochs.npz") as z:
            out.append(dict(metrics=r["metrics"], labels=z["labels"], predictions=z["predictions"],
                            subjects=z["subject_id"], recordings=z["recording_id"], epochs=z["epoch_in_recording"]))
    return out


def val_metric(runs, split, name, metric):
    return [json.loads((runs / split / f"{name}_seed{s}" / "result.json").read_text())["metrics"][metric] for s in SEEDS]


def paired_test(lead, ref, metric):
    for a, b in zip(lead, ref):
        if not (np.array_equal(a["recordings"], b["recordings"]) and np.array_equal(a["epochs"], b["epochs"])):
            raise SystemExit("Test epochs are not aligned between models")
    mats = [[subject_confusions(r["labels"], r["predictions"], r["subjects"])[1] for r in rows] for rows in (ref, lead)]
    boot = paired_bootstrap(np.asarray(mats), metric)
    deltas = [a["metrics"][metric] - b["metrics"][metric] for a, b in zip(lead, ref)]
    m, sd = mean_sd(deltas)
    return dict(delta_mean=m, delta_sd=sd, positive_seeds=int(np.sum(np.array(deltas) > 0)),
                ci_low=float(boot["ci_low"]), ci_high=float(boot["ci_high"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    rows, md = [], ["# Paper tables", "", "Mean ± sample SD over seeds 1–3. Intervals: 2,000-draw subject-cluster bootstrap "
                    "(seed 20260909), conditional on the trained checkpoints.", ""]
    for table, split, metrics, models in (
        ("Table 1: HMC test", "hmc", ("bal_acc", "kappa", "weighted_f1"), ("tf64", "pooled_gru", "pooled")),
        ("Table 2: Sleep-EDF reserved outer fold 0, test", "sedf_a", ("acc", "kappa", "weighted_f1"), ("tf64", "pooled_gru", "pooled")),
    ):
        loaded = {m: test_runs(args.runs, split, m) for m in models}
        names = {"bal_acc": "BAC (%)", "acc": "Acc. (%)", "kappa": "κ", "weighted_f1": "wF1 (%)"}
        md += [f"## {table}", "", "| Model | " + " | ".join(names[k] for k in metrics) + " |", "|---|" + "---:|" * len(metrics)]
        for m in models:
            cells = []
            for k in metrics:
                mean, sd = mean_sd([r["metrics"][k] for r in loaded[m]])
                cells.append(f"{mean:.4f} ± {sd:.4f}" if k == "kappa" else f"{mean:.2f} ± {sd:.2f}")
                rows.append(dict(table=table, split=split, model=m, metric=k, mean=mean, sd=sd))
            md.append(f"| {LABEL[m]} | " + " | ".join(cells) + " |")
        md += ["", f"| Contrast ({names[PRIMARY[split]]}) | Paired Δ ± seed SD | Positive seeds | 95% subject interval |", "|---|---:|---:|---:|"]
        for ref in ("tf64", "pooled_gru"):
            p = paired_test(loaded["pooled"], loaded[ref], PRIMARY[split])
            md.append(f"| Pooled Trans. − {LABEL[ref]} | {p['delta_mean']:+.2f} ± {p['delta_sd']:.2f} | {p['positive_seeds']}/3 | "
                      f"[{p['ci_low']:+.2f}, {p['ci_high']:+.2f}] |")
            rows.append(dict(table=table, split=split, model=f"pooled-{ref}", metric=f"delta_{PRIMARY[split]}", mean=p["delta_mean"],
                             sd=p["delta_sd"], ci_low=p["ci_low"], ci_high=p["ci_high"]))
        md.append("")
    md += ["## Table 3: validation ablations (paired Δ ± seed SD, percentage points)", "",
           "| Contrast | HMC BAC Δ | Sleep-EDF A acc. Δ | Sleep-EDF B acc. Δ |", "|---|---:|---:|---:|"]
    for lead, ref, label in (("pooled", "tf64", "pooled − tf64"), ("cnn", "tf64", "local CNN − tf64"),
                             ("pooled", "pooled_mlp", "transformer − epoch MLP"), ("pooled_gru", "pooled_mlp", "GRU − epoch MLP"),
                             ("pooled", "pooled_gru", "transformer − GRU")):
        cells = []
        for split in ("hmc", "sedf_a", "sedf_b"):
            metric = PRIMARY[split]
            d = np.subtract(val_metric(args.runs, split, lead, metric), val_metric(args.runs, split, ref, metric))
            mean, sd = mean_sd(d)
            cells.append(f"{mean:+.2f} ± {sd:.2f}")
            rows.append(dict(table="Table 3: validation", split=split, model=f"{lead}-{ref}", metric=f"delta_{metric}", mean=mean, sd=sd))
        md.append(f"| {label} | " + " | ".join(cells) + " |")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "paper_tables.md").write_text("\n".join(md) + "\n")
    with (args.out / "paper_tables.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["table", "split", "model", "metric", "mean", "sd", "ci_low", "ci_high"])
        writer.writeheader()
        writer.writerows(rows)
    print("\n".join(md))


if __name__ == "__main__":
    main()
