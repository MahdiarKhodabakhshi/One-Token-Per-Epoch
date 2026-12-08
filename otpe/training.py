"""Supervised training: class-weighted CE, AdamW, best validation kappa (earliest on ties)."""
from __future__ import annotations

import json
import logging
import platform
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .data import chunk_records, collate, fit_train_statistics, load_split
from .evaluation import predict
from .models import STATISTICS, build_model

LOG = logging.getLogger(__name__)


@dataclass
class TrainConfig:
    cache: str
    split: str                      # hmc | sedf_a | sedf_b
    out: str
    fold: int = 0                   # Sleep-EDF outer test fold, 0-4
    frontend: str = "pooled"        # global | global_mlp | pooled | cnn
    stats: tuple = STATISTICS       # pooled statistics, any subset of mean,std,max
    sequence: str = "transformer"   # transformer | gru | mlp
    power: str = "log"              # log | linear
    seed: int = 1
    epochs: int = 20
    lr: float = 1e-4
    weight_decay: float = 0.01
    batch: int = 8
    max_len: int = 400
    grad_clip: float = 1.0
    device: str = "cuda"
    threads: int = 4
    extra: dict = field(default_factory=dict)


def _git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True,
                                       cwd=Path(__file__).parent, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def train(cfg: TrainConfig) -> dict:
    out = Path(cfg.out)
    if (out / "result.json").exists():
        LOG.info("skip %s (result.json exists)", out)
        return json.loads((out / "result.json").read_text())
    out.mkdir(parents=True, exist_ok=False)
    device = torch.device(cfg.device)
    torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    groups, manifest = load_split(cfg.cache, cfg.split, ("train", "val"), cfg.power, cfg.fold)
    stats = fit_train_statistics(groups["train"])
    np.savez(out / "train_statistics.npz", **stats)
    train_chunks = chunk_records(groups["train"], cfg.max_len)
    val_chunks = chunk_records(groups["val"], cfg.max_len)
    n_ch, _, n_bins = groups["train"][0][0].shape[1:]
    model = build_model(n_ch, n_bins, cfg.frontend, cfg.stats, cfg.sequence).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=cfg.lr, weight_decay=cfg.weight_decay)
    weights = torch.as_tensor(stats["weights"], device=device)

    config = asdict(cfg) | dict(
        stats=list(model.stats), corpus=manifest["corpus"], n_channels=int(n_ch), n_bins=int(n_bins),
        n_local_frames=int(groups["train"][0][0].shape[2]) - 1, frame_sec=manifest["frame_sec"],
        parameters=sum(p.numel() for p in model.parameters()),
        train_recordings=len(groups["train"]), validation_recordings=len(groups["val"]),
        train_epochs=sum(len(y) for _, y, _ in groups["train"]),
        validation_epochs=sum(len(y) for _, y, _ in groups["val"]),
        selection="best validation kappa, earliest epoch on ties", precision="float32",
        python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(device) if device.type == "cuda" else None, git_commit=_git_commit())
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    LOG.info("%s fold %d %s/%s seed %d: %d parameters", cfg.split, cfg.fold, cfg.frontend, cfg.sequence, cfg.seed, config["parameters"])

    best_kappa, best_epoch, best_metrics = -float("inf"), None, None
    start = time.monotonic()
    for epoch in range(1, cfg.epochs + 1):
        model.train()
        order = np.random.default_rng(cfg.seed * 1000 + epoch - 1).permutation(len(train_chunks))
        losses, t0 = [], time.monotonic()
        for b0 in range(0, len(order), cfg.batch):
            x, y, valid = collate([train_chunks[i] for i in order[b0:b0 + cfg.batch]], stats)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x.to(device), valid.to(device))
            loss = F.cross_entropy(logits.reshape(-1, 5), y.to(device).reshape(-1), weight=weights, ignore_index=-100)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            losses.append(float(loss.detach()))
        metrics, predictions = predict(model, val_chunks, stats, device)
        record = dict(epoch=epoch, train_loss=float(np.mean(losses)), seconds=time.monotonic() - t0, validation=metrics)
        with (out / "history.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
        LOG.info("epoch %d/%d loss %.4f val BAC %.2f kappa %.4f (%.1fs)", epoch, cfg.epochs,
                 record["train_loss"], metrics["bal_acc"], metrics["kappa"], record["seconds"])
        if metrics["kappa"] > best_kappa:
            best_kappa, best_epoch, best_metrics = metrics["kappa"], epoch, metrics
            torch.save(dict(state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()}, epoch=epoch),
                       out / "best.pt")
            np.savez_compressed(out / "best_validation_predictions.npz", **predictions)
    result = dict(split="validation", best_epoch=best_epoch, metrics=best_metrics, parameters=config["parameters"],
                  seconds=time.monotonic() - start)
    (out / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def load_run(run_dir, device="cpu"):
    """Model, training statistics and config of a finished run (or a released checkpoint directory)."""
    run_dir = Path(run_dir)
    config = json.loads((run_dir / "config.json").read_text())
    model = build_model(config["n_channels"], config["n_bins"], config["frontend"], config["stats"], config["sequence"])
    state = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)
    model.load_state_dict(state["state_dict"], strict=True)
    with np.load(run_dir / "train_statistics.npz") as z:
        stats = {k: z[k] for k in z.files}
    return model.to(device).eval(), stats, config, int(state["epoch"])
