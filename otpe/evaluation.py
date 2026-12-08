"""Metrics on epochs pooled across recordings, and the subject-cluster bootstrap."""
from __future__ import annotations

import numpy as np
import torch

from .data import chunk_records, collate

BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 20260909


def classification_metrics(labels, predictions) -> dict:
    from sklearn.metrics import accuracy_score, cohen_kappa_score, confusion_matrix, f1_score, recall_score
    classes = list(range(5))
    return dict(
        acc=100 * accuracy_score(labels, predictions),
        bal_acc=100 * recall_score(labels, predictions, labels=classes, average="macro", zero_division=0),
        kappa=cohen_kappa_score(labels, predictions, labels=classes),
        macro_f1=100 * f1_score(labels, predictions, labels=classes, average="macro", zero_division=0),
        weighted_f1=100 * f1_score(labels, predictions, labels=classes, average="weighted", zero_division=0),
        per_class_f1=(100 * f1_score(labels, predictions, labels=classes, average=None, zero_division=0)).tolist(),
        confusion_matrix=confusion_matrix(labels, predictions, labels=classes).tolist(),
        n_epochs=len(labels),
    )


@torch.no_grad()
def predict(model, chunks, stats, device):
    """Score chunk by chunk (batch 1). Returns metrics and chunked logits/labels."""
    model.eval()
    labels, predictions, logits_all, keys, lengths = [], [], [], [], []
    for chunk in chunks:
        x, y, valid = collate([chunk], stats)
        logits = model(x.to(device), valid.to(device))[0].float().cpu().numpy()
        labels.append(y[0].numpy())
        predictions.append(logits.argmax(-1))
        logits_all.append(logits)
        keys.append(chunk[2])
        lengths.append(len(chunk[1]))
    labels, predictions = np.concatenate(labels), np.concatenate(predictions)
    return classification_metrics(labels, predictions), dict(
        labels=labels, predictions=predictions, logits=np.concatenate(logits_all),
        chunk_keys=np.asarray(keys), chunk_lengths=np.asarray(lengths))


def softmax(logits):
    z = np.asarray(logits, dtype=np.float64)
    e = np.exp(z - z.max(-1, keepdims=True))
    return (e / e.sum(-1, keepdims=True)).astype(np.float32)


def per_epoch_table(predictions) -> dict:
    """Chunked predictions -> per-epoch recording ID, epoch index, label, prediction, probabilities, logits."""
    recording, index = [], []
    for key, length in zip(predictions["chunk_keys"], predictions["chunk_lengths"]):
        rec, start = str(key).rsplit(":", 1)
        recording.append(np.full(int(length), rec))
        index.append(np.arange(int(start), int(start) + int(length)))
    return dict(recording_id=np.concatenate(recording), epoch_in_recording=np.concatenate(index).astype(np.int64),
                labels=predictions["labels"], predictions=predictions["predictions"],
                probability=softmax(predictions["logits"]), logits=predictions["logits"])


def evaluate_records(model, records, stats, device, max_len=400):
    return predict(model, chunk_records(records, max_len), stats, device)


def per_class(labels, predictions):
    """Recall and F1 per stage (fractions)."""
    labels, predictions = np.asarray(labels), np.asarray(predictions)
    recall, f1 = [], []
    for k in range(5):
        tp = np.sum((labels == k) & (predictions == k))
        fn = np.sum((labels == k) & (predictions != k))
        fp = np.sum((labels != k) & (predictions == k))
        r = tp / (tp + fn) if tp + fn else 0.0
        p = tp / (tp + fp) if tp + fp else 0.0
        recall.append(float(r))
        f1.append(float(2 * p * r / (p + r)) if p + r else 0.0)
    return recall, f1


def subject_confusions(labels, predictions, subjects):
    """(n_subjects, 5, 5) confusion counts. All nights of a subject form one resampling unit."""
    order = np.unique(subjects)
    index = np.searchsorted(order, subjects)
    flat = 5 * np.asarray(labels) + np.asarray(predictions)
    out = np.zeros((len(order), 25), dtype=np.int64)
    np.add.at(out, (index, flat), 1)
    return order, out.reshape(len(order), 5, 5)


def metric_from_confusion(cm, metric):
    diag = np.diagonal(cm, axis1=-2, axis2=-1).astype(np.float64)
    row = cm.sum(-1)
    recall = np.divide(diag, row, out=np.zeros_like(diag), where=row != 0)
    if metric == "acc":
        return 100 * diag.sum(-1) / cm.sum((-1, -2))
    if metric == "bal_acc":
        return 100 * recall.mean(-1)
    if metric == "recall":
        return recall
    raise ValueError(metric)


def paired_bootstrap(matrices, metric="bal_acc", draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    """matrices: (2 models, seeds, subjects, 5, 5). Model 1 minus model 0.

    Each draw resamples whole subjects (shared across models and seeds), recomputes the
    pooled metric per seed and averages the paired difference over seeds.
    Returns the point difference and the 2.5 / 97.5 percentile interval.
    """
    matrices = np.asarray(matrices)
    n = matrices.shape[2]
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=draws)
    sampled = np.einsum("bs,mnsij->bmnij", weights, matrices, optimize=True)
    scores = metric_from_confusion(sampled, metric).mean(2)        # draws, models[, classes]
    point = metric_from_confusion(matrices.sum(2), metric).mean(1)  # models[, classes]
    delta = scores[:, 1] - scores[:, 0]
    lo, hi = np.quantile(delta, [0.025, 0.975], axis=0)
    return dict(delta=point[1] - point[0], ci_low=lo, ci_high=hi)
