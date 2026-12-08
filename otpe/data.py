"""Feature caches, train-only standardization, padding and context chunking."""
from __future__ import annotations

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from .datasets import hmc_pairs, load_recording, sedf_pairs, split_roles
from .features import epoch_spectral_frames

VARIANCE_FLOOR = 1e-6


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _extract(job):
    corpus, psg, hyp, out, frame_sec = job
    rec = load_recording(corpus, psg, hyp, partial(epoch_spectral_frames, frame_sec=frame_sec))
    if not np.isfinite(rec.values).all():
        raise ValueError(f"{rec.key}: non-finite features")
    directory = Path(out) / rec.key
    directory.mkdir(parents=True, exist_ok=False)
    np.save(directory / "frames.npy", rec.values, allow_pickle=False)
    np.save(directory / "labels.npy", rec.labels, allow_pickle=False)
    return dict(key=rec.key, subject=rec.subject, night=rec.night, n_epochs=len(rec.labels),
                shape=list(rec.values.shape), source=Path(psg).name,
                frames_sha256=sha256(directory / "frames.npy"), labels_sha256=sha256(directory / "labels.npy"))


def build_cache(corpus: str, raw_root, out, frame_sec: float = 4.0, workers: int = 8) -> dict:
    """Features for every recording of a corpus. Split roles are assigned at load time."""
    out = Path(out)
    if (out / "manifest.json").exists():
        raise FileExistsError(f"{out} already holds a cache")
    out.mkdir(parents=True, exist_ok=False)
    pairs = hmc_pairs(raw_root) if corpus == "hmc" else sedf_pairs(raw_root)
    if not pairs:
        raise FileNotFoundError(f"No {corpus} recordings under {raw_root}")
    jobs = [(corpus, psg, hyp, str(out), frame_sec) for psg, hyp in pairs]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(_extract, jobs))
    manifest = dict(corpus=corpus, frame_sec=frame_sec, hop_sec=frame_sec / 2, n_bins=64, fmin=.5, fmax=49.,
                    n_local_frames=records[0]["shape"][2] - 1, records=records)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def load_split(cache, split: str, roles=("train", "val"), power: str = "log", fold: int = 0):
    """Records (frames, labels, key) per role. Test records are returned only when asked for."""
    cache = Path(cache)
    manifest = json.loads((cache / "manifest.json").read_text())
    assigned = split_roles(manifest["corpus"], [r["subject"] for r in manifest["records"]], split, fold)
    groups = {role: [] for role in roles}
    for record, role in zip(manifest["records"], assigned):
        if role not in groups:
            continue
        directory = cache / record["key"]
        for name in ("frames", "labels"):
            if sha256(directory / f"{name}.npy") != record[f"{name}_sha256"]:
                raise ValueError(f"Cache file changed: {directory}/{name}.npy")
        x = np.load(directory / "frames.npy", mmap_mode="r", allow_pickle=False)
        y = np.load(directory / "labels.npy", allow_pickle=False)
        if power == "linear":
            x = np.exp(np.asarray(x, dtype=np.float64)).astype(np.float32)
        elif power != "log":
            raise ValueError(power)
        groups[role].append((x, y, record["key"]))
    if any(not records for records in groups.values()):
        raise ValueError(f"Empty role in split {split}")
    return groups, manifest


def fit_train_statistics(train) -> dict:
    """Per channel x bin mean/std on training data: global slot over epochs, local slots over epochs and frames."""
    sums = squares = None
    counts = np.zeros(2, dtype=np.int64)
    label_counts = np.zeros(5, dtype=np.int64)
    for x, y, _ in train:
        a = np.asarray(x, dtype=np.float64)
        parts = (a[:, :, 0, :], a[:, :, 1:, :].transpose(0, 2, 1, 3).reshape(-1, a.shape[1], a.shape[-1]))
        if sums is None:
            sums = np.zeros((2, a.shape[1], a.shape[-1]))
            squares = np.zeros_like(sums)
        for i, part in enumerate(parts):
            sums[i] += part.sum(0)
            squares[i] += np.square(part).sum(0)
            counts[i] += len(part)
        label_counts += np.bincount(y, minlength=5)
    if sums is None or not label_counts.all():
        raise ValueError("Training data must contain all five stages")
    mean = sums / counts[:, None, None]
    std = np.sqrt(np.maximum(squares / counts[:, None, None] - mean ** 2, VARIANCE_FLOOR))
    weights = label_counts.sum() / (5 * label_counts)
    return dict(mean=mean.astype(np.float32), std=std.astype(np.float32), counts=counts,
                label_counts=label_counts, weights=weights.astype(np.float32))


def collate(pairs, stats):
    """Standardize, then right-pad to the longest chunk. Labels -100 and valid 0 on padding."""
    import torch
    length = max(len(x) for x, _, _ in pairs)
    xout = np.zeros((len(pairs), length, *pairs[0][0].shape[1:]), dtype=np.float32)
    yout = np.full((len(pairs), length), -100, dtype=np.int64)
    valid = np.zeros((len(pairs), length), dtype=np.int64)
    for i, (x, y, _) in enumerate(pairs):
        n = len(y)
        xout[i, :n, :, 0, :] = (x[:, :, 0, :] - stats["mean"][0]) / stats["std"][0]
        xout[i, :n, :, 1:, :] = (x[:, :, 1:, :] - stats["mean"][1, :, None, :]) / stats["std"][1, :, None, :]
        yout[i, :n], valid[i, :n] = y, 1
    return torch.from_numpy(xout), torch.from_numpy(yout), torch.from_numpy(valid)


def chunk_records(records, max_len: int):
    """Non-overlapping chunks of at most `max_len` epochs; context and positions restart in each."""
    return [(x[s:s + max_len], y[s:s + max_len], f"{key}:{s}")
            for x, y, key in records for s in range(0, len(y), max_len)]
