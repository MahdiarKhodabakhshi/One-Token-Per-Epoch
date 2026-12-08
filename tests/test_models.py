"""Shape, causality and streaming checks (CPU, a few seconds)."""
import numpy as np
import pytest
import torch
from transformers.cache_utils import DynamicCache

from otpe.features import epoch_spectral_frames
from otpe.models import build_model
from otpe.streaming import gru_step, transformer_step


@pytest.mark.parametrize("frame_sec,frames", [(2.0, 29), (4.0, 14), (8.0, 6)])
def test_frames_per_epoch(frame_sec, frames):
    eeg = np.random.default_rng(0).normal(size=(4, 3 * 30 * 256)) * 20
    out = epoch_spectral_frames(eeg, 256.0, frame_sec=frame_sec)
    assert out.shape == (3, 4, 1 + frames, 64)
    assert np.isfinite(out).all()


@pytest.mark.parametrize("frontend,stats,sequence,params", [
    ("global", ("mean", "std", "max"), "transformer", 2_433_349),
    ("global_mlp", ("mean", "std", "max"), "transformer", 2_630_084),
    ("pooled", ("mean", "std", "max"), "transformer", 2_630_213),
    ("pooled", ("mean", "std"), "transformer", 2_564_677),
    ("pooled", ("max",), "transformer", 2_499_141),
    ("pooled", ("mean", "std", "max"), "gru", 2_632_709),
])
def test_parameter_counts(frontend, stats, sequence, params):
    model = build_model(4, 64, frontend, stats, sequence)
    assert sum(p.numel() for p in model.parameters()) == params


@pytest.mark.parametrize("sequence", ["transformer", "gru", "mlp"])
def test_no_future_leakage(sequence):
    torch.manual_seed(0)
    model = build_model(4, 64, "pooled", sequence=sequence).eval()
    x = torch.randn(1, 12, 4, 15, 64)
    changed = x.clone()
    changed[:, 8:] += 5
    with torch.no_grad():
        a, b = model(x), model(changed)
    torch.testing.assert_close(a[:, :8], b[:, :8])
    assert not torch.allclose(a[:, 8:], b[:, 8:])


def test_kv_cache_matches_full_recompute():
    torch.manual_seed(0)
    model = build_model(4, 64, "pooled").eval()
    x = torch.randn(1, 20, 4, 15, 64)
    with torch.no_grad():
        full = model(x)
    cache = DynamicCache(config=model.decoder.config)
    steps = torch.cat([transformer_step(model, x[:, t:t + 1], cache, t) for t in range(20)], 1)
    torch.testing.assert_close(steps, full, atol=1e-4, rtol=1e-4)


def test_gru_state_matches_full_recompute():
    torch.manual_seed(0)
    model = build_model(4, 64, "pooled", sequence="gru").eval()
    x = torch.randn(1, 20, 4, 15, 64)
    with torch.no_grad():
        full = model(x)
    state, steps = None, []
    for t in range(20):
        out, state = gru_step(model, x[:, t:t + 1], state)
        steps.append(out)
    torch.testing.assert_close(torch.cat(steps, 1), full, atol=1e-5, rtol=1e-5)
