#!/usr/bin/env python3
"""Extract spectral frames for every recording of a corpus into a feature cache.

    python scripts/build_cache.py --corpus hmc  --raw data/raw/hmc  --out data/cache/hmc_4s
    python scripts/build_cache.py --corpus sedf --raw data/raw/sleep-edf/sleep-cassette --out data/cache/sedf_4s
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from otpe.data import build_cache


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", choices=("hmc", "sedf"), required=True)
    ap.add_argument("--raw", type=Path, required=True, help="HMC root (with recordings/) or the Sleep-EDF sleep-cassette folder")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--frame-sec", type=float, default=4.0, help="Hann frame length; the hop is half a frame")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    manifest = build_cache(args.corpus, args.raw, args.out, args.frame_sec, args.workers)
    epochs = sum(r["n_epochs"] for r in manifest["records"])
    print(json.dumps(dict(out=str(args.out), recordings=len(manifest["records"]), epochs=epochs,
                          local_frames=manifest["n_local_frames"]), indent=2))


if __name__ == "__main__":
    main()
