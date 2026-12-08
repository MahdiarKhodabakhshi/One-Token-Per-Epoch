#!/usr/bin/env python3
"""Run a list of shell commands (one per line) across the visible GPUs.

    python scripts/run_parallel.py jobs.txt --per-gpu 3

Each worker is pinned to one GPU from CUDA_VISIBLE_DEVICES (default: all GPUs). Logs go
to --logdir. The first failure stops new launches; running jobs are allowed to finish.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import threading
from pathlib import Path


def visible_gpus():
    env = os.environ.get("CUDA_VISIBLE_DEVICES")
    if env:
        return [d for d in env.split(",") if d]
    out = subprocess.run(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], capture_output=True, text=True)
    return out.stdout.split() or ["0"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("jobs", type=Path)
    ap.add_argument("--per-gpu", type=int, default=2)
    ap.add_argument("--logdir", type=Path, default=Path("logs"))
    args = ap.parse_args()
    commands = [l.strip() for l in args.jobs.read_text().splitlines() if l.strip() and not l.startswith("#")]
    gpus = visible_gpus()
    args.logdir.mkdir(parents=True, exist_ok=True)
    lock, failed = threading.Lock(), []
    queue = list(enumerate(commands))

    def worker(gpu):
        while True:
            with lock:
                if failed or not queue:
                    return
                i, cmd = queue.pop(0)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, OMP_NUM_THREADS="4", PYTHONUNBUFFERED="1")
            with (args.logdir / f"job{i:03d}.log").open("w") as log:
                log.write(cmd + "\n")
                log.flush()
                code = subprocess.run(cmd, shell=True, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
            print(f"[gpu {gpu}] {'ok  ' if code == 0 else 'FAIL'} job{i:03d}: {cmd}", flush=True)
            if code:
                with lock:
                    failed.append(cmd)

    threads = [threading.Thread(target=worker, args=(g,)) for g in gpus for _ in range(args.per_gpu)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if failed:
        sys.exit(f"{len(failed)} job(s) failed; see {args.logdir}")
    print(f"all {len(commands)} jobs finished")


if __name__ == "__main__":
    main()
