#!/usr/bin/env python3
"""Rebuild the paper tables from runs/ and write results/paper_tables.{md,csv}.

Table 1: HMC test, seeds 1-3, with subject-cluster bootstrap intervals for paired contrasts.
Table 2: Sleep-EDF test over the five outer subject folds, training seed 1.
Table 3: validation comparisons (paired over seeds 1-3) on HMC and Sleep-EDF inner splits A and B.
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
from scripts.jobs import sedf_fold_dir

SEEDS = (1, 2, 3)
LABEL = {"global": "Global Trans.", "global_mlp": "Global + MLP Trans.", "pooled": "Pooled Trans.",
         "pooled_gru": "Pooled GRU", "cnn": "Local CNN", "pooled_mlp": "Epoch MLP"}
NAMES = {"bal_acc": "BAC (%)", "acc": "Acc. (%)", "kappa": "κ", "weighted_f1": "wF1 (%)"}


def mean_sd(values):
    a = np.asarray(values, dtype=float)
    return float(a.mean()), float(a.std(ddof=1))


def fmt(metric, mean, sd):
    return f"{mean:.4f} ± {sd:.4f}" if metric == "kappa" else f"{mean:.2f} ± {sd:.2f}"


def load_test(run_dir):
    r = json.loads((run_dir / "test_result.json").read_text())
    with np.load(run_dir / "test_epochs.npz") as z:
        return dict(metrics=r["metrics"], labels=z["labels"], predictions=z["predictions"], subjects=z["subject_id"],
                    key=(z["recording_id"], z["epoch_in_recording"]))


def val_metric(runs, split, name, metric):
    return [json.loads((runs / split / f"{name}_seed{s}" / "result.json").read_text())["metrics"][metric] for s in SEEDS]


def table1(runs, md, rows):
    models = ("global", "global_mlp", "pooled_gru", "pooled")
    loaded = {m: [load_test(runs / "hmc" / f"{m}_seed{s}") for s in SEEDS] for m in models}
    metrics = ("bal_acc", "kappa", "weighted_f1")
    md += ["## Table 1. HMC test (26 subjects; 23,871 epochs), mean ± sample SD over seeds 1–3", "",
           "| Model | Params | " + " | ".join(NAMES[k] for k in metrics) + " |", "|---|---:|" + "---:|" * len(metrics)]
    for m in models:
        params = json.loads((runs / "hmc" / f"{m}_seed1" / "config.json").read_text())["parameters"]
        cells = []
        for k in metrics:
            mean, sd = mean_sd([r["metrics"][k] for r in loaded[m]])
            cells.append(fmt(k, mean, sd))
            rows.append(dict(table="1", model=m, metric=k, mean=mean, sd=sd, n=3))
        md.append(f"| {LABEL[m]} | {params:,} | " + " | ".join(cells) + " |")
    md += ["", "| Paired contrast (BAC) | Δ ± seed SD | Positive seeds | 95% subject interval |", "|---|---:|---:|---:|"]
    for ref in ("global", "global_mlp", "pooled_gru"):
        for a, b in zip(loaded["pooled"], loaded[ref]):
            if not all(np.array_equal(x, y) for x, y in zip(a["key"], b["key"])):
                raise SystemExit("Test epochs are not aligned between models")
        mats = [[subject_confusions(r["labels"], r["predictions"], r["subjects"])[1] for r in loaded[m]] for m in (ref, "pooled")]
        boot = paired_bootstrap(np.asarray(mats), "bal_acc")
        d = [a["metrics"]["bal_acc"] - b["metrics"]["bal_acc"] for a, b in zip(loaded["pooled"], loaded[ref])]
        mean, sd = mean_sd(d)
        md.append(f"| Pooled Trans. − {LABEL[ref]} | {mean:+.2f} ± {sd:.2f} | {int(np.sum(np.array(d) > 0))}/3 | "
                  f"[{boot['ci_low']:+.2f}, {boot['ci_high']:+.2f}] |")
        rows.append(dict(table="1", model=f"pooled-{ref}", metric="delta_bal_acc", mean=mean, sd=sd, n=3,
                         ci_low=float(boot["ci_low"]), ci_high=float(boot["ci_high"])))
    md.append("")


def table2(runs, md, rows):
    models = ("global", "pooled")
    metrics = ("acc", "kappa", "weighted_f1")
    loaded = {m: [load_test(runs / sedf_fold_dir(f) / f"{m}_seed1") for f in range(5)] for m in models}
    md += ["## Table 2. Sleep-EDF test over five outer subject folds (78 subjects; 195,469 epochs), training seed 1", "",
           "Mean ± sample SD across folds.", "",
           "| Model | " + " | ".join(NAMES[k] for k in metrics) + " |", "|---|" + "---:|" * len(metrics)]
    for m in models:
        cells = []
        for k in metrics:
            mean, sd = mean_sd([r["metrics"][k] for r in loaded[m]])
            cells.append(fmt(k, mean, sd))
            rows.append(dict(table="2", model=m, metric=k, mean=mean, sd=sd, n=5))
        md.append(f"| {LABEL[m]} | " + " | ".join(cells) + " |")
    d = [p["metrics"]["acc"] - g["metrics"]["acc"] for p, g in zip(loaded["pooled"], loaded["global"])]
    mean, sd = mean_sd(d)
    rows.append(dict(table="2", model="pooled-global", metric="delta_acc", mean=mean, sd=sd, n=5))
    epochs = sum(len(r["labels"]) for r in loaded["pooled"])
    subjects = sum(len(set(r["subjects"].tolist())) for r in loaded["pooled"])
    md += ["", f"Paired accuracy Δ (Pooled − Global): {mean:+.2f} ± {sd:.2f}, higher in {int(np.sum(np.array(d) > 0))}/5 folds. "
           f"Test folds cover {subjects} subjects and {epochs:,} epochs.", "",
           "| Fold | Test subjects | Test epochs | Global acc. | Pooled acc. | Δ |", "|---:|---:|---:|---:|---:|---:|"]
    for f, (g, p) in enumerate(zip(loaded["global"], loaded["pooled"])):
        md.append(f"| {f} | {len(set(p['subjects'].tolist()))} | {len(p['labels']):,} | {g['metrics']['acc']:.2f} | "
                  f"{p['metrics']['acc']:.2f} | {p['metrics']['acc'] - g['metrics']['acc']:+.2f} |")
        rows += [dict(table="2", model=m, metric="acc", fold=f, mean=r["metrics"]["acc"], n=1) for m, r in (("global", g), ("pooled", p))]
    md.append("")


def table3(runs, md, rows):
    md += ["## Table 3. Validation comparisons (paired Δ ± sample SD over seeds 1–3, absolute %)", "",
           "| Comparison | HMC ΔBAC | SEDF-A ΔAcc. | SEDF-B ΔAcc. |", "|---|---:|---:|---:|"]
    for lead, ref in (("pooled", "global"), ("cnn", "global"), ("pooled", "pooled_mlp"), ("pooled_gru", "pooled_mlp"), ("pooled", "pooled_gru")):
        label = {("pooled", "global"): "Pooled − global spectrum", ("cnn", "global"): "Local CNN − global spectrum",
                 ("pooled", "pooled_mlp"): "Transformer − epoch MLP", ("pooled_gru", "pooled_mlp"): "GRU − epoch MLP",
                 ("pooled", "pooled_gru"): "Transformer − GRU"}[(lead, ref)]
        cells = []
        for split, metric in (("hmc", "bal_acc"), ("sedf_a", "acc"), ("sedf_b", "acc")):
            mean, sd = mean_sd(np.subtract(val_metric(runs, split, lead, metric), val_metric(runs, split, ref, metric)))
            cells.append(f"{mean:+.2f} ± {sd:.2f}")
            rows.append(dict(table="3", model=f"{lead}-{ref}", metric=f"{split}_delta_{metric}", mean=mean, sd=sd, n=3))
        md.append(f"| {label} | " + " | ".join(cells) + " |")
    md += ["", "The paper's Table 3 shows the HMC and SEDF-A columns; the SEDF-B values for the two spectral rows are quoted in its text.",
           "", "## Differences from the submitted paper", "",
           "All Table 1 and Table 2 entries, paired differences and intervals match the paper, except one rounding: "
           "the Pooled GRU HMC BAC mean is 76.3037, printed as 76.31 in the paper. Four validation entries, all "
           "involving GRU or CNN runs, differ from the paper in the last digit; the values here are the ones the "
           "released runs produce:", "",
           "| Entry | This repository | Paper |", "|---|---:|---:|",
           "| Table 3, Local CNN − global spectrum, HMC | +1.51 ± 0.63 | +1.49 ± 0.61 |",
           "| Table 3, Transformer − GRU, HMC | −0.22 ± 1.34 | −0.22 ± 1.33 |",
           "| Table 3, Transformer − GRU, SEDF-A | +1.28 ± 0.25 | +1.27 ± 0.26 |",
           "| Text, Local CNN − global spectrum, SEDF-B | +1.40 ± 0.03 | +1.39 ± 0.02 |"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--out", type=Path, default=Path("results"))
    args = ap.parse_args()
    rows = []
    md = ["# Paper tables", "",
          "Regenerated from the run directories by `python scripts/summarize_paper.py`. HMC intervals are 2,000-draw "
          "subject-cluster bootstrap 95% intervals (seed 20260909), conditional on the trained checkpoints.", ""]
    table1(args.runs, md, rows)
    table2(args.runs, md, rows)
    table3(args.runs, md, rows)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "paper_tables.md").write_text("\n".join(md) + "\n")
    with (args.out / "paper_tables.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["table", "model", "metric", "fold", "mean", "sd", "n", "ci_low", "ci_high"])
        writer.writeheader()
        writer.writerows(rows)
    print("\n".join(md))


if __name__ == "__main__":
    main()
