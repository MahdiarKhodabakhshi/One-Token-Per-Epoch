"""One token per 30-s epoch, decoded by a causal sequence model.

Tokenizers (frontends): `global` uses the global spectrum only; `global_mlp` adds a
residual MLP on the global spectrum (the parameter-comparable control); `pooled` adds
mean / population-std / max over local frames (or any subset); `cnn` encodes the local
frames with a small 1-D CNN. Sequence models: the 6-layer TimesFM-2.5 decoder
(trained from scratch), or the GRU / epoch-only MLP controls.

All variants build modules in the same order, so for a given seed the shared
decoder, input projection and classifier start from identical weights.
"""
from __future__ import annotations

import torch
from torch import nn
from transformers import TimesFm2_5Config
from transformers.masking_utils import create_causal_mask
from transformers.models.timesfm2_5.modeling_timesfm2_5 import (
    TimesFm2_5DecoderLayer, TimesFm2_5RMSNorm, TimesFm2_5RotaryEmbedding,
)

STATISTICS = ("mean", "std", "max")
FRONTENDS = ("global", "global_mlp", "pooled", "cnn")
SEQUENCE_MODELS = ("transformer", "gru", "mlp")


def decoder_config(hidden: int = 256, layers: int = 6, heads: int = 8) -> TimesFm2_5Config:
    cfg = TimesFm2_5Config(
        hidden_size=hidden, num_hidden_layers=layers, num_attention_heads=heads,
        num_key_value_heads=heads, head_dim=hidden // heads, intermediate_size=hidden,
        attention_bias=False, use_bias=False, activation="swish", rms_norm_eps=1e-6,
        max_position_embeddings=4096, attention_dropout=0.0,
        rope_parameters={"rope_theta": 10000.0, "rope_type": "default"},
    )
    cfg._attn_implementation = "sdpa"
    return cfg


class CausalDecoder(nn.Module):
    """Input projection -> TimesFM-2.5 decoder layers (causal, RoPE) -> RMSNorm."""

    def __init__(self, n_in: int, hidden: int = 256, layers: int = 6, heads: int = 8):
        super().__init__()
        self.config = decoder_config(hidden, layers, heads)
        self.layers = nn.ModuleList([TimesFm2_5DecoderLayer(self.config, i) for i in range(layers)])
        self.rotary_emb = TimesFm2_5RotaryEmbedding(self.config)
        for layer in self.layers:
            for m in layer.modules():
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, std=0.02)
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)
            nn.init.zeros_(layer.self_attn.scaling)  # softplus(0)*1.442695 = 1/sqrt(head_dim)
            layer.self_attn.is_causal = True
        self.patch_in = nn.Linear(n_in, hidden)
        nn.init.normal_(self.patch_in.weight, std=0.02)
        nn.init.zeros_(self.patch_in.bias)
        self.out_norm = TimesFm2_5RMSNorm(hidden, eps=self.config.rms_norm_eps)
        # The released checkpoints were initialized with a 16-step forecasting head here.
        # It is drawn and discarded so a given seed reproduces their initial weights.
        _unused = nn.Linear(hidden, 16 * n_in)
        nn.init.normal_(_unused.weight, std=0.02)

    def encode_embeddings(self, emb: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
        b, t, _ = emb.shape
        if valid is None:
            valid = torch.ones(b, t, dtype=torch.long, device=emb.device)
        position_ids = torch.arange(t, device=emb.device).unsqueeze(0).expand(b, -1)
        mask = create_causal_mask(self.config, emb, valid, past_key_values=None)
        pos_emb = self.rotary_emb(emb, position_ids)
        h = emb
        for layer in self.layers:
            h = layer(h, position_embeddings=pos_emb, attention_mask=mask, position_ids=position_ids)
        return self.out_norm(h)


class EpochResidualMLP(nn.Module):
    """Pre-norm residual FFN applied to each epoch token independently."""

    def __init__(self, hidden: int, expansion: int):
        super().__init__()
        self.norm = TimesFm2_5RMSNorm(hidden, eps=1e-6)
        self.up = nn.Linear(hidden, expansion, bias=False)
        self.down = nn.Linear(expansion, hidden, bias=False)
        nn.init.normal_(self.up.weight, std=.02)
        nn.init.normal_(self.down.weight, std=.02)

    def forward(self, x):
        return x + self.down(nn.functional.silu(self.up(self.norm(x))))


class ControlDecoder(nn.Module):
    """GRU or epoch-only MLP in place of the transformer, reusing its input projection and output norm."""

    def __init__(self, patch_in: nn.Linear, out_norm: nn.Module, kind: str, hidden: int, layers: int):
        super().__init__()
        self.patch_in, self.out_norm, self.kind = patch_in, out_norm, kind
        if kind == "gru":
            self.core = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True, bidirectional=False)
        elif kind == "mlp":
            self.core = nn.Sequential(*[EpochResidualMLP(hidden, 3 * hidden) for _ in range(layers)])
        else:
            raise ValueError(kind)

    def encode_embeddings(self, emb: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
        if valid is not None and torch.any(valid[:, 1:].long() > valid[:, :-1].long()):
            raise ValueError("Sequences must be right-padded")
        h = self.core(emb)[0] if self.kind == "gru" else self.core(emb)
        return self.out_norm(h)


class SleepStager(nn.Module):
    """Input (batch, epochs, channels, 1 + J, bins): standardized global (slot 0) and local log spectra.

    token z_t = W_g g_t + b_g + W_r r_t + b_r, decoded causally, then a linear 5-stage head.
    No operation mixes frames of different epochs.
    """

    def __init__(self, n_ch: int, n_bins: int = 64, frontend: str = "pooled",
                 stats: tuple[str, ...] = STATISTICS, sequence: str = "transformer",
                 hidden: int = 256, layers: int = 6, heads: int = 8, cnn_width: int = 64):
        super().__init__()
        if frontend not in FRONTENDS or sequence not in SEQUENCE_MODELS:
            raise ValueError(f"Unknown frontend/sequence model: {frontend}/{sequence}")
        stats = tuple(s for s in STATISTICS if s in stats)
        if frontend == "pooled" and not stats:
            raise ValueError("Pooled frontend needs at least one statistic")
        self.frontend, self.n_ch, self.n_bins = frontend, n_ch, n_bins
        self.stats = stats if frontend == "pooled" else ()
        self.sequence = sequence
        n_cb = n_ch * n_bins
        self.decoder = CausalDecoder(n_cb, hidden, layers, heads)
        self.classifier = nn.Linear(hidden, 5)
        if frontend == "pooled":
            self.local_projection = nn.Linear(3 * n_cb, hidden)
            if self.stats != STATISTICS:
                self.local_projection = nn.Linear(len(self.stats) * n_cb, hidden)
        elif frontend == "cnn":
            self.local_encoder = nn.Sequential(
                nn.Conv1d(n_cb, cnn_width, 3, padding=1), nn.GELU(),
                nn.Conv1d(cnn_width, cnn_width, 3, padding=2, dilation=2), nn.GELU(),
                nn.Conv1d(cnn_width, cnn_width, 3, padding=1), nn.GELU(),
            )
            self.local_projection = nn.Linear(2 * cnn_width, hidden)
        elif frontend == "global_mlp":
            # Width matches the pooled projection's parameter count: 3*CB*d / (CB + d + 1).
            width = max(1, round(3 * n_cb * hidden / (n_cb + hidden + 1)))
            self.global_residual = nn.Sequential(nn.Linear(n_cb, width), nn.GELU(), nn.Linear(width, hidden))
            for m in self.global_residual:
                if isinstance(m, nn.Linear):
                    nn.init.normal_(m.weight, std=.02)
                    nn.init.zeros_(m.bias)
        if sequence != "transformer":
            self.decoder = ControlDecoder(self.decoder.patch_in, self.decoder.out_norm, sequence, hidden, layers)

    def epoch_tokens(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c, slots, f = x.shape
        if (c, f) != (self.n_ch, self.n_bins) or slots < 2:
            raise ValueError(f"Unexpected spectral shape: {tuple(x.shape)}")
        global_spectrum = x[:, :, :, 0, :].reshape(b, t, c * f)
        token = self.decoder.patch_in(global_spectrum)
        if self.frontend == "global":
            return token
        if self.frontend == "global_mlp":
            return token + self.global_residual(global_spectrum)
        local = x[:, :, :, 1:, :].permute(0, 1, 2, 4, 3).reshape(b * t, c * f, slots - 1)
        if self.frontend == "pooled":
            pooled = {"mean": lambda: local.mean(-1), "std": lambda: local.std(-1, unbiased=False),
                      "max": lambda: local.amax(-1)}
            features = torch.cat([pooled[s]() for s in self.stats], -1)
        else:
            h = self.local_encoder(local)
            features = torch.cat((h.mean(-1), h.amax(-1)), -1)
        return token + self.local_projection(features).reshape(b, t, -1)

    def forward(self, x: torch.Tensor, valid: torch.Tensor | None = None) -> torch.Tensor:
        return self.classifier(self.decoder.encode_embeddings(self.epoch_tokens(x), valid))


def build_model(n_ch: int, n_bins: int, frontend: str, stats=STATISTICS, sequence: str = "transformer") -> SleepStager:
    return SleepStager(n_ch, n_bins, frontend=frontend, stats=tuple(stats), sequence=sequence)
