"""Incremental (online) decoding: one new epoch at a time, reusing past computation."""
from __future__ import annotations

import torch

from .models import SleepStager


@torch.no_grad()
def transformer_step(model: SleepStager, x_new: torch.Tensor, cache, position: int) -> torch.Tensor:
    """Logits for one new epoch given a `transformers.DynamicCache` holding epochs 0..position-1.

    x_new: (batch, 1, channels, 1 + J, bins), standardized. The cache is extended in place.
    A single query attends to every cached key, so no causal mask is needed.
    """
    dec = model.decoder
    h = model.epoch_tokens(x_new)
    position_ids = torch.full((h.shape[0], 1), position, dtype=torch.long, device=h.device)
    pos_emb = dec.rotary_emb(h, position_ids)
    for layer in dec.layers:
        h = layer(h, position_embeddings=pos_emb, attention_mask=None, position_ids=position_ids, past_key_values=cache)
    return model.classifier(dec.out_norm(h))


@torch.no_grad()
def gru_step(model: SleepStager, x_new: torch.Tensor, state: torch.Tensor | None):
    """Logits and next hidden state for one new epoch of the GRU control."""
    dec = model.decoder
    h, state = dec.core(model.epoch_tokens(x_new), state)
    return model.classifier(dec.out_norm(h)), state
