#!/usr/bin/env python3
"""Train one model and keep the checkpoint with the best validation kappa.

    python scripts/train.py --cache data/cache/hmc_4s --split hmc --frontend pooled --seed 1 \
        --out runs/hmc/pooled_seed1
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from otpe.models import FRONTENDS, SEQUENCE_MODELS, STATISTICS
from otpe.training import TrainConfig, train


def statistics(text):
    stats = tuple(text.split(","))
    if not stats or any(s not in STATISTICS for s in stats):
        raise argparse.ArgumentTypeError(f"Choose from {','.join(STATISTICS)}")
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--split", choices=("hmc", "sedf_a", "sedf_b"), required=True)
    ap.add_argument("--fold", type=int, choices=range(5), default=0, help="Sleep-EDF outer test fold")
    ap.add_argument("--out", required=True)
    ap.add_argument("--frontend", choices=FRONTENDS, default="pooled")
    ap.add_argument("--stats", type=statistics, default=STATISTICS, help="pooled statistics, e.g. mean,std")
    ap.add_argument("--sequence", choices=SEQUENCE_MODELS, default="transformer")
    ap.add_argument("--power", choices=("log", "linear"), default="log")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    result = train(TrainConfig(**vars(args)))
    print(f"best epoch {result['best_epoch']}: validation BAC {result['metrics']['bal_acc']:.2f}, "
          f"kappa {result['metrics']['kappa']:.4f}")


if __name__ == "__main__":
    main()
