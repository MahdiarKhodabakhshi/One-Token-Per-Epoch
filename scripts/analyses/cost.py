#!/usr/bin/env python3
"""Analysis A: cost per new 30-s epoch (HMC: 4 channels, 256 Hz).

Every measurement runs in a fresh process (clean peak RSS and thread settings):
feature extraction on 1 CPU thread, and the pooled transformer / pooled GRU on
1 CPU thread, all CPU threads and one GPU, both as a full recompute over a
400-epoch context and as an incremental step (KV cache / GRU state).
50 warm-up and 1,000 timed iterations; median and p95 in ms.

    python scripts/analyses/cost.py all --raw data/raw/hmc --transformer runs/hmc/pooled_seed1 \
        --gru runs/hmc/pooled_gru_seed1
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
WARMUP, TIMED, CONTEXT = 50, 1000, 400
MEASUREMENTS = [dict(name="features_cpu1", kind="features", device="cpu", threads=1)] + [
    dict(name=f"{model}_{mode}_{dev}", kind="decoder", model=model, mode=mode,
         device="cuda" if dev == "gpu" else "cpu", threads=0 if dev == "cpuall" else 1)
    for model in ("pooled_transformer", "pooled_gru") for mode in ("full", "incremental")
    for dev in ("cpu1", "cpuall", "gpu")]


def vm_kib(field):
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(field):
            return int(line.split()[1]) * 1024
    return None


def timed(fn, sync):
    import numpy as np
    import torch
    for _ in range(WARMUP):
        fn()
    samples = np.empty(TIMED)
    for i in range(TIMED):
        if sync:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        fn()
        if sync:
            torch.cuda.synchronize()
        samples[i] = (time.perf_counter() - t0) * 1000
    return dict(median_ms=float(np.median(samples)), p95_ms=float(np.quantile(samples, .95)))


def analytic_flops(model, mode, d=256, n_cb=256, layers=6):
    """Multiply-add = 2 FLOPs; dense attention as SDPA computes it; pooling ignored."""
    tokenize = 2 * (n_cb * d + 3 * n_cb * d) + 2 * d * 5
    per_token = layers * 2 * 6 * d * d  # transformer: q, k, v, o + 2 FFN; GRU: 3 gates x 2 matrices
    attention = (lambda q, k: layers * 4 * q * k * d) if model == "pooled_transformer" else (lambda q, k: 0)
    if mode == "full":
        return CONTEXT * (tokenize + per_token) + attention(CONTEXT, CONTEXT)
    return tokenize + per_token + attention(1, CONTEXT)


def measure_features(args):
    import numpy as np
    import torch
    from otpe.datasets import HMC_CHANNELS, read_eeg
    from otpe.features import epoch_spectral_frames
    torch.set_num_threads(1)
    with np.load(Path(args.transformer) / "train_statistics.npz") as z:
        mean, std = z["mean"], z["std"]
    eeg, sfreq = read_eeg(Path(args.raw) / "recordings" / "SN001.edf", HMC_CHANNELS)
    epoch = np.ascontiguousarray(eeg[:, 600 * 256:630 * 256])

    def run():
        frames = epoch_spectral_frames(epoch, sfreq)[0]
        g = (frames[:, 0] - mean[0]) / std[0]
        local = ((frames[:, 1:] - mean[1][:, None]) / std[1][:, None]).transpose(0, 2, 1).reshape(-1, frames.shape[1] - 1)
        return g, np.concatenate([local.mean(-1), local.std(-1), local.max(-1)])

    return dict(timed(run, False), peak_bytes=vm_kib("VmHWM:"), memory="cpu_peak_rss")


def measure_decoder(spec, args):
    import torch
    from torch.utils.flop_counter import FlopCounterMode
    from transformers.cache_utils import DynamicCache
    from otpe.streaming import gru_step, transformer_step
    from otpe.training import load_run
    threads = spec["threads"] or len(os.sched_getaffinity(0))
    torch.set_num_threads(threads)
    device = torch.device(spec["device"])
    sync = device.type == "cuda"
    baseline = vm_kib("VmRSS:")
    model = load_run(args.transformer if spec["model"] == "pooled_transformer" else args.gru, device)[0]
    params = sum(p.numel() for p in model.parameters())
    x = torch.randn(1, CONTEXT, 4, 15, 64, generator=torch.Generator().manual_seed(0)).to(device)
    valid = torch.ones(1, CONTEXT, dtype=torch.long, device=device)
    if sync:
        torch.cuda.reset_peak_memory_stats(device)
    error = None
    with torch.no_grad():
        full = model(x, valid)
        last = x[:, CONTEXT - 1:]
        if spec["mode"] == "full":
            run = lambda: model(x, valid)
        elif spec["model"] == "pooled_transformer":
            cache = DynamicCache(config=model.decoder.config)
            for t in range(CONTEXT - 1):
                transformer_step(model, x[:, t:t + 1], cache, t)
            error = float((transformer_step(model, last, cache, CONTEXT - 1)[0, 0] - full[0, -1]).abs().max())
            cache.crop(CONTEXT - 1)

            def run():
                out = transformer_step(model, last, cache, CONTEXT - 1)
                cache.crop(CONTEXT - 1)
                return out
        else:
            state = None
            for t in range(CONTEXT - 1):
                state = gru_step(model, x[:, t:t + 1], state)[1]
            error = float((gru_step(model, last, state)[0][0, 0] - full[0, -1]).abs().max())
            run = lambda: gru_step(model, last, state)
        if error is not None and error > 1e-3:
            raise SystemExit(f"Incremental logits differ from the full recompute by {error}")
        with FlopCounterMode(display=False) as counter:
            run()
        result = timed(run, sync)
    peak = (torch.cuda.max_memory_allocated(device), "gpu_max_allocated") if sync else (vm_kib("VmHWM:"), "cpu_peak_rss")
    return dict(result, threads_used=threads, parameters=params, flops_counter=int(counter.get_total_flops()),
                flops_analytic=analytic_flops(spec["model"], spec["mode"]), peak_bytes=int(peak[0]), memory=peak[1],
                baseline_rss_bytes=baseline, incremental_max_logit_error=error)


def hardware():
    import numpy as np
    import scipy
    import torch
    import transformers
    cpu = next((l.split(":", 1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
                if l.startswith("model name")), platform.processor())
    return dict(cpu=cpu, logical_cpus=len(os.sched_getaffinity(0)),
                gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None, cuda=torch.version.cuda,
                python=platform.python_version(), torch=torch.__version__, numpy=np.__version__,
                scipy=scipy.__version__, transformers=transformers.__version__, warmup=WARMUP, timed=TIMED)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["all"] + [m["name"] for m in MEASUREMENTS])
    ap.add_argument("--raw", default="data/raw/hmc", help="HMC root, for one real epoch of SN001")
    ap.add_argument("--transformer", default="runs/hmc/pooled_seed1")
    ap.add_argument("--gru", default="runs/hmc/pooled_gru_seed1")
    ap.add_argument("--out", type=Path, default=Path("results/analyses"))
    args = ap.parse_args()
    sys.path.insert(0, str(ROOT))
    if args.command != "all":
        spec = next(m for m in MEASUREMENTS if m["name"] == args.command)
        row = measure_features(args) if spec["kind"] == "features" else measure_decoder(spec, args)
        print("ROW " + json.dumps(dict(spec, **row)), flush=True)
        return
    rows = []
    for spec in MEASUREMENTS:
        threads = str(spec["threads"] or len(os.sched_getaffinity(0)))
        env = dict(os.environ, OMP_NUM_THREADS=threads, MKL_NUM_THREADS=threads, OPENBLAS_NUM_THREADS=threads)
        if spec["device"] == "cpu":
            env["CUDA_VISIBLE_DEVICES"] = ""
        cmd = [sys.executable, __file__, spec["name"], "--raw", args.raw, "--transformer", args.transformer, "--gru", args.gru]
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if proc.returncode:
            sys.exit(proc.stdout + proc.stderr)
        row = json.loads(next(l for l in proc.stdout.splitlines() if l.startswith("ROW "))[4:])
        print(f"{spec['name']}: median {row['median_ms']:.3f} ms, p95 {row['p95_ms']:.3f} ms", flush=True)
        rows.append(row)
    features = rows[0]
    for r in rows[1:]:
        r["end_to_end_median_ms"] = features["median_ms"] + r["median_ms"]
        r["end_to_end_share_of_30s"] = r["end_to_end_median_ms"] / 30000
    args.out.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (args.out / "A_cost.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (args.out / "A_hardware.json").write_text(json.dumps(hardware(), indent=2) + "\n")


if __name__ == "__main__":
    main()
