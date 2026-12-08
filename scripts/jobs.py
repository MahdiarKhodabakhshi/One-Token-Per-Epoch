#!/usr/bin/env python3
"""Print the commands for one experiment group, one per line, for scripts/run_parallel.py.

Groups:
  paper-train     every training run behind the paper tables (56 runs)
  paper-test      test evaluation of every model reported on test (22 runs)
  analyses-train  statistic subsets, linear power and frame-length runs (27 runs)
  analyses-test   test evaluation of the analysis runs

    python scripts/jobs.py paper-train > jobs.txt && python scripts/run_parallel.py jobs.txt
"""
from __future__ import annotations

import argparse

SEEDS = (1, 2, 3)
CACHE = {"hmc": "data/cache/hmc_4s", "sedf_a": "data/cache/sedf_4s", "sedf_b": "data/cache/sedf_4s"}
MODELS = {  # run name: train.py arguments
    "global": "--frontend global",
    "global_mlp": "--frontend global_mlp",
    "pooled": "--frontend pooled",
    "cnn": "--frontend cnn",
    "pooled_gru": "--frontend pooled --sequence gru",
    "pooled_mlp": "--frontend pooled --sequence mlp",
}
VALIDATION = ("global", "pooled", "cnn", "pooled_gru", "pooled_mlp")  # Table 3, seeds 1-3, HMC and Sleep-EDF A/B
HMC_TEST = ("global", "global_mlp", "pooled_gru", "pooled")         # Table 1, seeds 1-3
SEDF_FOLD_MODELS = ("global", "pooled")                             # Table 2, five outer folds, seed 1
SUBSETS = ("mean,std", "max", "mean", "std", "mean,max", "std,max")


def sedf_fold_dir(fold):
    """Fold 0 with inner split A is the development split; its seed-1 runs are reused for Table 2."""
    return "sedf_a" if fold == 0 else f"sedf_fold{fold}"


def train_cmd(split_dir, name, args, seed, cache=None, split=None, fold=0):
    split = split or ("hmc" if split_dir.startswith("hmc") else split_dir)
    cache = cache or CACHE[split]
    fold_arg = f" --fold {fold}" if fold else ""
    return (f"python scripts/train.py --cache {cache} --split {split}{fold_arg} {args} --seed {seed} "
            f"--out runs/{split_dir}/{name}_seed{seed}")


def analysis_runs():
    for stats in SUBSETS:
        yield "hmc", f"pooled_{stats.replace(',', '_')}", CACHE["hmc"], f"--frontend pooled --stats {stats}"
    yield "hmc", "pooled_linear", CACHE["hmc"], "--frontend pooled --power linear"
    for frame in ("2s", "8s"):
        yield f"hmc_{frame}", "pooled", f"data/cache/hmc_{frame}", "--frontend pooled"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("group", choices=("paper-train", "paper-test", "analyses-train", "analyses-test"))
    group = ap.parse_args().group
    evaluate = "python scripts/evaluate.py --run runs/{}/{}_seed{}"
    if group == "paper-train":
        lines = [train_cmd(split, name, MODELS[name], seed) for split in CACHE for name in VALIDATION for seed in SEEDS]
        lines += [train_cmd("hmc", "global_mlp", MODELS["global_mlp"], seed) for seed in SEEDS]
        lines += [train_cmd(sedf_fold_dir(fold), name, MODELS[name], 1, split="sedf_a", fold=fold)
                  for fold in range(1, 5) for name in SEDF_FOLD_MODELS]
    elif group == "paper-test":
        lines = [evaluate.format("hmc", name, seed) for name in HMC_TEST for seed in SEEDS]
        lines += [evaluate.format(sedf_fold_dir(fold), name, 1) for fold in range(5) for name in SEDF_FOLD_MODELS]
    elif group == "analyses-train":
        lines = [train_cmd(split, name, args, seed, cache=cache) for split, name, cache, args in analysis_runs() for seed in SEEDS]
    else:
        lines = [evaluate.format(split, name, seed) for split, name, _cache, _args in analysis_runs() for seed in SEEDS]
    print("\n".join(lines))


if __name__ == "__main__":
    main()
