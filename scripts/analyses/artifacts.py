#!/usr/bin/env python3
"""Analysis D: score global, pooled and no-max models on all vs artifact-free HMC test epochs.

A test epoch is flagged when any channel meets any rule on the raw µV signal:
  (a) peak-to-peak amplitude > A µV
  (b) population SD < 0.5 µV over any 5-s window inside the epoch (stride 1 sample)
  (c) mean global log power over bins intersecting [20, 49) Hz above the
      per-channel training-set percentile P
Primary setting A = 500, P = 99; sensitivity setting A = 300, P = 99.5. Both are reported.

    python scripts/analyses/artifacts.py --raw data/raw/hmc --cache data/cache/hmc_4s
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from otpe.data import load_split
from otpe.datasets import HMC_CHANNELS, HMC_STAGES, STAGES, epoch_labels, read_eeg
from otpe.evaluation import classification_metrics, paired_bootstrap, per_class, subject_confusions
from otpe.features import epoch_spectral_frames, log_spaced_edges

SETTINGS = {"primary": dict(ptp_uv=500.0, percentile=99.0), "sensitivity": dict(ptp_uv=300.0, percentile=99.5)}
FLAT_SD_UV, FLAT_WINDOW = 0.5, 5 * 256
EPOCH = 30 * 256
MODELS = {"global": "hmc/global", "pooled": "hmc/pooled", "no_max": "hmc/pooled_mean_std"}
SEEDS = (1, 2, 3)


def high_band(frames):
    edges = log_spaced_edges()
    bins = np.flatnonzero((edges[1:] > 20.) & (edges[:-1] < 49.))
    return np.asarray(frames[:, :, 0, :], dtype=np.float64)[:, :, bins].mean(-1)


def min_window_sd(epochs, window):
    x = epochs - epochs.mean(-1, keepdims=True)
    zero = np.zeros(x.shape[:-1] + (1,))
    s1 = np.concatenate([zero, np.cumsum(x, -1)], -1)
    s2 = np.concatenate([zero, np.cumsum(x * x, -1)], -1)
    m1 = (s1[..., window:] - s1[..., :-window]) / window
    m2 = (s2[..., window:] - s2[..., :-window]) / window
    return np.sqrt(np.maximum(m2 - m1 * m1, 0)).min(-1)


def raw_epochs(job):
    """Raw µV epochs aligned to the cached test epochs; alignment is checked on labels and features."""
    import mne
    key, raw_root, labels, frames = job
    rec = Path(raw_root) / "recordings"
    eeg, sfreq = read_eeg(rec / f"{key}.edf", HMC_CHANNELS)
    n = len(range(0, eeg.shape[1] - EPOCH + 1, EPOCH))
    kept = np.flatnonzero(epoch_labels(mne.read_annotations(rec / f"{key}_sleepscoring.edf"), n, HMC_STAGES, True) != -1)
    epochs = np.stack([eeg[:, k * EPOCH:(k + 1) * EPOCH] for k in kept])
    probe = np.unique(np.linspace(0, len(kept) - 1, 5).astype(int))
    if len(kept) != len(labels):
        raise ValueError(f"{key}: raw epochs do not align with the cache")
    np.testing.assert_allclose(np.concatenate([epoch_spectral_frames(epochs[i], sfreq) for i in probe]),
                               np.asarray(frames[probe]), rtol=1e-5, atol=1e-5)
    return key, np.ptp(epochs, axis=-1), min_window_sd(epochs, FLAT_WINDOW)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="data/raw/hmc")
    ap.add_argument("--cache", default="data/cache/hmc_4s")
    ap.add_argument("--runs", type=Path, default=Path("runs"))
    ap.add_argument("--out", type=Path, default=Path("results/analyses"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    groups, _ = load_split(args.cache, "hmc", ("train", "test"))
    train_high = np.concatenate([high_band(x) for x, _, _ in groups["train"]])
    thresholds = {k: np.percentile(train_high, s["percentile"], axis=0) for k, s in SETTINGS.items()}
    with ProcessPoolExecutor(args.workers) as pool:
        raw = {k: (p, f) for k, p, f in pool.map(raw_epochs, [(key, args.raw, y, x) for x, y, key in groups["test"]])}
    ptp = np.concatenate([raw[key][0] for _, _, key in groups["test"]])
    flat = np.concatenate([raw[key][1] for _, _, key in groups["test"]])
    high = np.concatenate([high_band(x) for x, _, _ in groups["test"]])
    labels = np.concatenate([y for _, y, _ in groups["test"]])
    rules = {k: np.stack([(ptp > s["ptp_uv"]).any(-1), (flat < FLAT_SD_UV).any(-1), (high > thresholds[k]).any(-1)], -1)
             for k, s in SETTINGS.items()}

    preds = {}
    for model, run in MODELS.items():
        preds[model] = []
        for s in SEEDS:
            with np.load(args.runs / f"{run}_seed{s}" / "test_epochs.npz") as z:
                if not np.array_equal(z["labels"], labels):
                    raise SystemExit(f"{run}: test epochs are not aligned with the cache")
                preds[model].append((z["predictions"], z["subject_id"]))

    flag_rows, score_rows, delta_rows = [], [], []
    md = ["# D. Artifact sensitivity (HMC test)", "",
          "Rule (c) training-set thresholds (log power) per channel " + ", ".join(HMC_CHANNELS) + ": "
          + "; ".join(f"{k} " + ", ".join(f"{v:.3f}" for v in t) for k, t in thresholds.items()), ""]
    for setting, s in SETTINGS.items():
        flagged = rules[setting].any(-1)
        md += [f"## {setting.capitalize()}: peak-to-peak > {s['ptp_uv']:.0f} µV, flat SD < {FLAT_SD_UV} µV over 5 s, "
               f"20–49 Hz power > train P{s['percentile']}", "",
               "| Scope | Epochs | Flagged | Share | (a) p-p | (b) flat | (c) high band |", "|---|---:|---:|---:|---:|---:|---:|"]
        for scope, mask in [("all", np.ones_like(flagged))] + [(st, labels == i) for i, st in enumerate(STAGES)]:
            r = rules[setting][mask]
            flag_rows.append(dict(setting=setting, scope=scope, epochs=int(mask.sum()), flagged=int(flagged[mask].sum()),
                                  share=float(flagged[mask].mean()), rule_a=int(r[:, 0].sum()), rule_b=int(r[:, 1].sum()),
                                  rule_c=int(r[:, 2].sum())))
            f = flag_rows[-1]
            md.append(f"| {scope} | {f['epochs']} | {f['flagged']} | {100 * f['share']:.1f}% | {f['rule_a']} | {f['rule_b']} | {f['rule_c']} |")
        md += ["", "| Epochs | Model | BAC | κ | " + " | ".join(f"{st} recall" for st in STAGES) + " |", "|---|---|---:|---:|" + "---:|" * 5]
        for subset, keep in (("all", np.ones_like(flagged)), ("clean", ~flagged)):
            mats = {}
            for model, runs in preds.items():
                per_seed = []
                for seed, (p, subj) in zip(SEEDS, runs):
                    m = classification_metrics(labels[keep], p[keep])
                    rec, _ = per_class(labels[keep], p[keep])
                    score_rows.append(dict(setting=setting, epochs=subset, model=model, seed=seed, n=int(keep.sum()),
                                           bac=m["bal_acc"], kappa=m["kappa"], **{f"recall_{st}": v for st, v in zip(STAGES, rec)}))
                    per_seed.append(subject_confusions(labels[keep], p[keep], subj[keep])[1])
                mats[model] = np.stack(per_seed)
                sel = [r for r in score_rows if (r["setting"], r["epochs"], r["model"]) == (setting, subset, model)]
                cell = lambda k, scale=1, d=1: "{:.{d}f} ± {:.{d}f}".format(*(scale * v for v in (np.mean([r[k] for r in sel]),
                                                                                                 np.std([r[k] for r in sel], ddof=1))), d=d)
                md.append(f"| {subset} | {model} | {cell('bac', d=2)} | {cell('kappa', d=4)} | "
                          + " | ".join(cell(f"recall_{st}", 100) for st in STAGES) + " |")
            for lead in ("pooled", "no_max"):
                boot = paired_bootstrap(np.stack([mats["global"], mats[lead]]), "bal_acc")
                d = [a["bac"] - b["bac"] for a, b in zip(
                    [r for r in score_rows if (r["setting"], r["epochs"], r["model"]) == (setting, subset, lead)],
                    [r for r in score_rows if (r["setting"], r["epochs"], r["model"]) == (setting, subset, "global")])]
                delta_rows.append(dict(setting=setting, epochs=subset, contrast=f"{lead} - global", delta_bac=float(np.mean(d)),
                                       seed_sd=float(np.std(d, ddof=1)), ci_low=float(boot["ci_low"]), ci_high=float(boot["ci_high"])))
        md += ["", "| Epochs | Contrast | ΔBAC ± seed SD | 95% subject interval |", "|---|---|---:|---:|"]
        md += [f"| {r['epochs']} | {r['contrast']} | {r['delta_bac']:+.2f} ± {r['seed_sd']:.2f} | [{r['ci_low']:+.2f}, {r['ci_high']:+.2f}] |"
               for r in delta_rows if r["setting"] == setting]
        md.append("")
    args.out.mkdir(parents=True, exist_ok=True)
    rows = [dict(table="flags", **r) for r in flag_rows] + [dict(table="scores", **r) for r in score_rows] + \
           [dict(table="deltas", **r) for r in delta_rows]
    with (args.out / "D_artifacts.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "tables_D.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
