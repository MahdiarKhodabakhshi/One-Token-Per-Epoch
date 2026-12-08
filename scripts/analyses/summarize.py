#!/usr/bin/env python3
"""Additional analyses B, C, E and F from runs/ -> results/analyses/*.csv and tables.md.

B: per-stage recall / F1, global (tf64) vs pooled, with paired recall intervals and confusions.
C: pooled-statistic subsets vs the full pooled and the global model.
E: linear instead of log power.  F: 2-s and 8-s frames instead of 4-s.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from otpe.datasets import STAGES
from otpe.evaluation import paired_bootstrap, per_class, subject_confusions

SEEDS = (1, 2, 3)
ARMS = {  # experiment, label: run directory under runs/
    "C": {"mean + std": "hmc/pooled_mean_std", "max": "hmc/pooled_max", "mean": "hmc/pooled_mean",
          "std": "hmc/pooled_std", "mean + max": "hmc/pooled_mean_max", "std + max": "hmc/pooled_std_max"},
    "E": {"linear power": "hmc/pooled_linear"},
    "F": {"2-s frames, 1-s hop (J = 29)": "hmc_2s/pooled", "8-s frames, 4-s hop (J = 6)": "hmc_8s/pooled"},
}
REFERENCE = {"global": "hmc/tf64", "pooled": "hmc/pooled"}


def mean_sd(values):
    a = np.asarray(values, dtype=float)
    return float(a.mean()), float(a.std(ddof=1))


def load(runs, run):
    rows = []
    for s in SEEDS:
        d = runs / f"{run}_seed{s}"
        result = json.loads((d / "result.json").read_text())
        test = json.loads((d / "test_result.json").read_text())
        with np.load(d / "test_epochs.npz") as z:
            rows.append(dict(seed=s, parameters=test["parameters"], best_epoch=test["best_epoch"],
                             val_bac=result["metrics"]["bal_acc"], test=test["metrics"], labels=z["labels"],
                             predictions=z["predictions"], subjects=z["subject_id"],
                             key=(z["recording_id"], z["epoch_in_recording"])))
    return rows


def confusions(rows):
    return np.stack([subject_confusions(r["labels"], r["predictions"], r["subjects"])[1] for r in rows])


def check_aligned(*groups):
    ref = groups[0][0]["key"]
    for rows in groups:
        for r in rows:
            if not (np.array_equal(r["key"][0], ref[0]) and np.array_equal(r["key"][1], ref[1])):
                raise SystemExit("Test epochs are not aligned across runs")


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def experiment_b(refs, out, md):
    g, p = refs["global"], refs["pooled"]
    rows = []
    for model, group in (("global", g), ("pooled", p)):
        for r in group:
            rec, f1 = per_class(r["labels"], r["predictions"])
            rows += [dict(model=model, seed=r["seed"], stage=s, recall=a, f1=b) for s, a, b in zip(STAGES, rec, f1)]
    boot = paired_bootstrap(np.stack([confusions(g), confusions(p)]), "recall")
    md += ["## B. Per-stage test scores (HMC)", "",
           "| Stage | Global recall | Pooled recall | Δ recall | 95% subject interval | Global F1 | Pooled F1 |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for i, stage in enumerate(STAGES):
        cell = lambda m, k: "{:.1f} ± {:.1f}".format(*[100 * v for v in mean_sd(
            [r[k] for r in rows if r["model"] == m and r["stage"] == stage])])
        md.append(f"| {stage} | {cell('global', 'recall')} | {cell('pooled', 'recall')} | {100 * boot['delta'][i]:+.1f} | "
                  f"[{100 * boot['ci_low'][i]:+.1f}, {100 * boot['ci_high'][i]:+.1f}] | {cell('global', 'f1')} | {cell('pooled', 'f1')} |")
        rows.append(dict(model="pooled_minus_global", stage=stage, recall=float(boot["delta"][i]),
                         ci_low=float(boot["ci_low"][i]), ci_high=float(boot["ci_high"][i])))
    md += ["", "Row-normalized confusion matrices (counts summed over seeds; rows are the true stage).", ""]
    for model, group in (("global", g), ("pooled", p)):
        cm = confusions(group).sum((0, 1))
        norm = cm / cm.sum(1, keepdims=True)
        md += [f"**{model}**", "", "| True \\ Pred | " + " | ".join(STAGES) + " |", "|---|" + "---:|" * 5]
        md += [f"| {s} | " + " | ".join(f"{100 * v:.1f}%" for v in norm[i]) + " |" for i, s in enumerate(STAGES)]
        md.append("")
        np.save(out / f"B_{model}_confusion_counts.npy", cm)
    write_csv(out / "B_per_stage.csv", rows)


def experiment(name, title, runs, refs, out, md):
    arms = {label: load(runs, run) for label, run in ARMS[name].items()}
    check_aligned(refs["pooled"], *arms.values())
    rows = []
    md += [f"## {title}", "", "| Model | Params | Best epochs | Val BAC | Test BAC | Test κ | Test wF1 |", "|---|---:|---:|---:|---:|---:|---:|"]
    shown = {**({"global (tf64)": refs["global"]} if name == "C" else {}), "full pooled (4-s, log)": refs["pooled"], **arms}
    for label, group in shown.items():
        cells = [f"{group[0]['parameters']:,}", "/".join(str(r["best_epoch"]) for r in group),
                 "{:.2f} ± {:.2f}".format(*mean_sd([r["val_bac"] for r in group])),
                 "{:.2f} ± {:.2f}".format(*mean_sd([r["test"]["bal_acc"] for r in group])),
                 "{:.4f} ± {:.4f}".format(*mean_sd([r["test"]["kappa"] for r in group])),
                 "{:.2f} ± {:.2f}".format(*mean_sd([r["test"]["weighted_f1"] for r in group]))]
        md.append(f"| {label} | " + " | ".join(cells) + " |")
        rows += [dict(experiment=name, model=label, seed=r["seed"], parameters=r["parameters"], best_epoch=r["best_epoch"],
                      val_bac=r["val_bac"], test_bac=r["test"]["bal_acc"], test_kappa=r["test"]["kappa"],
                      test_weighted_f1=r["test"]["weighted_f1"], test_acc=r["test"]["acc"]) for r in group]
    gain = np.mean([a["test"]["bal_acc"] - b["test"]["bal_acc"] for a, b in zip(refs["pooled"], refs["global"])])
    md += ["", "| Contrast | Test ΔBAC ± seed SD | Positive seeds | 95% subject interval | Val ΔBAC | Share of pooled gain |",
           "|---|---:|---:|---:|---:|---:|"]
    for label, group in arms.items():
        for ref in (("pooled", "global") if name == "C" else ("pooled",)):
            boot = paired_bootstrap(np.stack([confusions(refs[ref]), confusions(group)]), "bal_acc")
            d = [a["test"]["bal_acc"] - b["test"]["bal_acc"] for a, b in zip(group, refs[ref])]
            v = [a["val_bac"] - b["val_bac"] for a, b in zip(group, refs[ref])]
            m, sd = mean_sd(d)
            share = f"{100 * m / gain:.0f}%" if ref == "global" else ""
            md.append(f"| {label} − {'full pooled' if ref == 'pooled' else 'global'} | {m:+.2f} ± {sd:.2f} | {int(np.sum(np.array(d) > 0))}/3 | "
                      f"[{boot['ci_low']:+.2f}, {boot['ci_high']:+.2f}] | {mean_sd(v)[0]:+.2f} | {share} |")
            rows.append(dict(experiment=name, model=f"{label} minus {ref}", test_bac=m, test_bac_sd=sd,
                             ci_low=float(boot["ci_low"]), ci_high=float(boot["ci_high"]), val_bac=mean_sd(v)[0]))
    md.append("")
    write_csv(out / {"C": "C_statistic_subsets.csv", "E": "E_linear_power.csv", "F": "F_frame_length.csv"}[name], rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--out", type=Path, default=Path("results/analyses"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    refs = {k: load(args.runs, v) for k, v in REFERENCE.items()}
    check_aligned(refs["global"], refs["pooled"])
    md = ["# Additional analyses B, C, E, F (HMC test)", "",
          "Mean ± sample SD over seeds 1–3; paired Δ are seed-paired. Intervals: 2,000-draw subject-cluster bootstrap "
          "(seed 20260909) resampling whole test subjects jointly across models and seeds, conditional on the checkpoints.", ""]
    experiment_b(refs, args.out, md)
    experiment("C", "C. Pooled-statistic subsets", args.runs, refs, args.out, md)
    experiment("E", "E. Log vs linear power", args.runs, refs, args.out, md)
    experiment("F", "F. Frame length", args.runs, refs, args.out, md)
    (args.out / "tables_BCEF.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
