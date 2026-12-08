"""HMC and Sleep-EDF readers, epoch labels and subject splits."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

EPOCH_SEC = 30.0
DROP = -1
STAGES = ("W", "N1", "N2", "N3", "REM")

HMC_CHANNELS = ("EEG F4-M1", "EEG C4-M1", "EEG O2-M1", "EEG C3-M2")
HMC_STAGES = {"Sleep stage W": 0, "Sleep stage N1": 1, "Sleep stage N2": 2, "Sleep stage N3": 3, "Sleep stage R": 4}
# NeuroLM positional split on the v1.1 roster: first 100 sorted recordings train, next 25 validation, last 26 test.
HMC_TRAIN_MAX_SUBJECT = 102
HMC_VAL_MAX_SUBJECT = 127

SEDF_CHANNELS = ("EEG Fpz-Cz", "EEG Pz-Oz")
SEDF_STAGES = {"Sleep stage W": 0, "Sleep stage 1": 1, "Sleep stage 2": 2, "Sleep stage 3": 3,
               "Sleep stage 4": 3, "Sleep stage R": 4}
SEDF_TRIM_WAKE_MIN = 30.0
SEDF_FOLD_SEED = 42
SEDF_INNER_SEEDS = {"sedf_a": 20260908, "sedf_b": 20260909}


@dataclass
class Recording:
    key: str
    subject: int
    night: int
    values: np.ndarray   # (epochs, channels, 1 + J, bins)
    labels: np.ndarray   # (epochs,) in 0..4


def epoch_labels(annotations, n_epochs: int, vocabulary: dict, skip_unknown: bool) -> np.ndarray:
    """Expand stage annotations into one label per 30-s epoch (DROP where unscored)."""
    labels = np.full(n_epochs, DROP, dtype=np.int64)
    for onset, duration, desc in zip(annotations.onset, annotations.duration, annotations.description):
        label = vocabulary.get(desc, DROP)
        if skip_unknown and label == DROP:
            continue
        start = int(round(onset / EPOCH_SEC))
        count = int(round(duration / EPOCH_SEC))
        if start < n_epochs:
            labels[start:min(start + count, n_epochs)] = label
    return labels


def trim_wake(labels: np.ndarray, keep_min: float | None) -> np.ndarray:
    """Keep scored epochs, limiting wake to `keep_min` minutes around the first/last sleep epoch."""
    keep = labels != DROP
    if keep_min is None:
        return keep
    sleep = np.flatnonzero((labels != 0) & (labels != DROP))
    if not sleep.size:
        return keep
    pad = int(round(keep_min * 60.0 / EPOCH_SEC))
    window = np.zeros_like(keep)
    window[max(0, sleep[0] - pad):min(labels.size, sleep[-1] + pad + 1)] = True
    return keep & window


def hmc_pairs(root: str | Path) -> list[tuple[Path, Path]]:
    rec = Path(root) / "recordings"
    return [(p, rec / f"{p.stem}_sleepscoring.edf") for p in sorted(rec.glob("SN[0-9][0-9][0-9].edf"))
            if (rec / f"{p.stem}_sleepscoring.edf").exists()]


def sedf_pairs(root: str | Path) -> list[tuple[Path, Path]]:
    root = Path(root)
    psgs = {p.name[:6]: p for p in sorted(root.glob("*-PSG.edf"))}
    hyps = {p.name[:6]: p for p in sorted(root.glob("*-Hypnogram.edf"))}
    return [(psgs[k], hyps[k]) for k in sorted(psgs) if k in hyps]


def read_eeg(psg: Path, channels: tuple[str, ...]) -> tuple[np.ndarray, float]:
    """Selected channels in µV, in the given order."""
    import mne
    raw = mne.io.read_raw_edf(psg, preload=True, verbose="ERROR")
    missing = [c for c in channels if c not in raw.ch_names]
    if missing:
        raise ValueError(f"{psg.name}: missing channels {missing}")
    raw.pick(list(channels))
    return raw.get_data() * 1e6, float(raw.info["sfreq"])


def load_recording(corpus: str, psg: Path, hyp: Path, feature_fn) -> Recording:
    """Epoch one night: features for every complete 30-s epoch, keep scored (and, for Sleep-EDF, wake-trimmed) epochs."""
    import mne
    psg, hyp = Path(psg), Path(hyp)
    if corpus == "hmc":
        channels, vocabulary, skip_unknown, trim = HMC_CHANNELS, HMC_STAGES, True, None
        key, subject, night = psg.stem, int(psg.stem[2:]), 1
    elif corpus == "sedf":
        channels, vocabulary, skip_unknown, trim = SEDF_CHANNELS, SEDF_STAGES, False, SEDF_TRIM_WAKE_MIN
        key, subject, night = psg.name[:6], int(psg.name[3:5]), int(psg.name[5])
    else:
        raise ValueError(corpus)
    eeg, sfreq = read_eeg(psg, channels)
    values = feature_fn(eeg, sfreq)
    labels = epoch_labels(mne.read_annotations(hyp), len(values), vocabulary, skip_unknown)
    keep = trim_wake(labels, trim)
    if not keep.any():
        raise ValueError(f"{key}: no scored epochs")
    return Recording(key, subject, night, values[keep].astype(np.float32), labels[keep])


SEDF_FOLDS = 5


def split_roles(corpus: str, subjects: np.ndarray, split: str, fold: int = 0) -> np.ndarray:
    """'train' / 'val' / 'test' per recording for a named split.

    hmc: the fixed NeuroLM split. sedf_a / sedf_b: Sleep-EDF outer fold `fold` (0-4) is the
    test set; the remaining subjects are split into train / validation with inner seed A or B.
    """
    subjects = np.asarray(subjects)
    if corpus == "hmc" and split == "hmc":
        if fold != 0:
            raise ValueError("HMC has a single fixed split")
        return np.where(subjects <= HMC_TRAIN_MAX_SUBJECT, "train",
                        np.where(subjects <= HMC_VAL_MAX_SUBJECT, "val", "test"))
    if corpus == "sedf" and split in SEDF_INNER_SEEDS:
        if fold not in range(SEDF_FOLDS):
            raise ValueError(f"Sleep-EDF outer fold must be 0-{SEDF_FOLDS - 1}")
        unique = np.unique(subjects)
        folds = np.array_split(np.random.default_rng(SEDF_FOLD_SEED).permutation(unique), SEDF_FOLDS)
        test = np.isin(subjects, folds[fold])
        pool = np.unique(subjects[~test])
        val_subjects = np.random.default_rng(SEDF_INNER_SEEDS[split]).permutation(pool)[:int(np.ceil(.2 * len(pool)))]
        val = np.isin(subjects, val_subjects)
        return np.where(test, "test", np.where(val, "val", "train"))
    raise ValueError(f"Unknown split {split!r} for corpus {corpus!r}")
