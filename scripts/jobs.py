#!/usr/bin/env python3
"""Print the commands for one experiment group, one per line, for scripts/run_parallel.py.

Groups:
  paper-train    every training run behind the paper tables (45 runs)
  paper-test     test evaluation of the models reported on test (18 runs)
  analyses-train statistic subsets, linear power and frame-length runs (27 runs)
  analyses-test  test evaluation of the analysis runs

    python scripts/jobs.py paper-train > jobs.txt && python scripts/run_parallel.py jobs.txt
"""
from __future__ import annotations

import argparse

SEEDS = (1, 2, 3)
CACHE = {"hmc": "data/cache/hmc_4s", "sedf_a": "data/cache/sedf_4s", "sedf_b": "data/cache/sedf_4s"}
PAPER = {  # run name: train.py arguments
    "tf64": "--frontend tf64",
    "pooled": "--frontend pooled",
    "cnn": "--frontend cnn",
    "pooled_gru": "--frontend pooled --sequence gru",
    "pooled_mlp": "--frontend pooled --sequence mlp",
}
PAPER_TEST = {"hmc": ("tf64", "pooled", "pooled_gru"), "sedf_a": ("tf64", "pooled", "pooled_gru")}
SUBSETS = ("mean,std", "max", "mean", "std", "mean,max", "std,max")


def analysis_runs():
    for stats in SUBSETS:
        yield "hmc", f"pooled_{stats.replace(',', '_')}", CACHE["hmc"], f"--frontend pooled --stats {stats}"
    yield "hmc", "pooled_linear", CACHE["hmc"], "--frontend pooled --power linear"
    for frame in ("2s", "8s"):
        yield f"hmc_{frame}", "pooled", f"data/cache/hmc_{frame}", "--frontend pooled"


def train_cmd(split_dir, name, cache, args, seed):
    split = "hmc" if split_dir.startswith("hmc") else split_dir
    return (f"python scripts/train.py --cache {cache} --split {split} {args} --seed {seed} "
            f"--out runs/{split_dir}/{name}_seed{seed}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("group", choices=("paper-train", "paper-test", "analyses-train", "analyses-test"))
    group = ap.parse_args().group
    lines = []
    if group == "paper-train":
        lines = [train_cmd(split, name, CACHE[split], args, seed)
                 for split in CACHE for name, args in PAPER.items() for seed in SEEDS]
    elif group == "paper-test":
        lines = [f"python scripts/evaluate.py --run runs/{split}/{name}_seed{seed}"
                 for split, names in PAPER_TEST.items() for name in names for seed in SEEDS]
    elif group == "analyses-train":
        lines = [train_cmd(split, name, cache, args, seed) for split, name, cache, args in analysis_runs() for seed in SEEDS]
    else:
        lines = [f"python scripts/evaluate.py --run runs/{split}/{name}_seed{seed}"
                 for split, name, _cache, _args in analysis_runs() for seed in SEEDS]
    print("\n".join(lines))


if __name__ == "__main__":
    main()
