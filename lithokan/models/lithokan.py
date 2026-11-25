"""LithoKAN (revised): depth-token KAN encoder + self-attention + latent-memory
cross-attention + KAN head, and the neural baselines that share its input.

Tensor flow (B = batch, W = 2k+1 depth tokens, F = per-depth features):

    x [B, W, F] (+ GROUP/FORMATION embeddings)        per-depth inputs
    -> token encoder applied to every depth           [B, W, d]
         dual:   KAN_G1(F -> d/2) || KAN_G2(F -> d/2)
         coarse / fine / matched (single grid, matched params) / mlp (matched params)
    -> fusion Linear + LayerNorm + GELU                [B, W, d]
    -> + relative-depth encoding (metres from centre)  [B, W, d]
    -> n_blocks x [ self-attention over the W tokens (padding-masked)
                    -> cross-attention to M learned memory slots [M, d]
                    -> FFN ]                           [B, W, d]
       (removing a module removes only its residual sub-layer; LayerNorm,
        residuals, FFN and the head are unchanged)
    -> readout: centre token || masked mean           [B, 2d]
    -> KAN head                                       [B, 12] logits

There is no temperature inside the model; calibration is post hoc
(see train/calibrate.py).
"""
from __future__ import annotations

import math
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import ModelConfig
from .kan_layer import KANLinear


class TokenInput(nn.Module):
    """Concatenate numeric per-depth features with bounded categorical embeddings."""

    def __init__(self, n_num: int, cat_cardinality: List[int], emb_dim: int):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(c, emb_dim) for c in cat_cardinality])
        for e in self.embs:
            nn.init.uniform_(e.weight, -0.5, 0.5)
        self.out_dim = n_num + emb_dim * len(cat_cardinality)

    def forward(self, batch) -> torch.Tensor:
        x = batch["x"]
        if self.embs:
            e = [torch.tanh(emb(batch["cat"][..., i])) for i, emb in enumerate(self.embs)]
            x = torch.cat([x] + e, -1)
        return x * batch["mask"][..., None]


def _kan(cfg: ModelConfig, i, o, grid, hidden=False):
    return KANLinear(i, o, grid_size=grid, spline_order=cfg.spline_order,
                     grid_range=cfg.hidden_grid_range if hidden else cfg.input_grid_range,
                     scale_noise=cfg.scale_noise, scale_base=cfg.scale_base, scale_spline=cfg.scale_spline)


class TokenEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig, f_in: int):
        super().__init__()
        d, k = cfg.d_model, cfg.spline_order
        self.kind = cfg.encoder
        if cfg.encoder == "dual":
            self.branches = nn.ModuleList([_kan(cfg, f_in, d // 2, cfg.grid_coarse), _kan(cfg, f_in, d - d // 2, cfg.grid_fine)])
        elif cfg.encoder == "coarse":
            self.branches = nn.ModuleList([_kan(cfg, f_in, d, cfg.grid_coarse)])
        elif cfg.encoder == "fine":
            self.branches = nn.ModuleList([_kan(cfg, f_in, d, cfg.grid_fine)])
        elif cfg.encoder == "matched":   # single grid with the dual encoder's parameter count
            self.branches = nn.ModuleList([_kan(cfg, f_in, d, (cfg.grid_coarse + cfg.grid_fine) // 2)])
        elif cfg.encoder == "mlp":       # MLP with ~ the dual KAN encoder's parameter count
            p_dual = f_in * d * ((cfg.grid_coarse + cfg.grid_fine) / 2 + k + 2)
            h = max(d, int(p_dual / (f_in + d)))
            self.branches = nn.ModuleList([nn.Sequential(nn.Linear(f_in, h), nn.GELU(), nn.Linear(h, d))])
        else:
            raise ValueError(cfg.encoder)
        self.fusion = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(cfg.dropout))

    def forward(self, x):
        return self.fusion(torch.cat([b(x) for b in self.branches], -1))


class DepthEncoding(nn.Module):
    """Sinusoidal features of the relative depth (m) of each token -> d."""

    def __init__(self, d: int, periods=(0.25, 0.5, 1.0, 2.0, 4.0, 8.0)):
        super().__init__()
        self.register_buffer("freq", 2 * math.pi / torch.tensor(periods))
        self.proj = nn.Linear(2 * len(periods) + 1, d)

    def forward(self, rel):
        a = rel[..., None] * self.freq
        return self.proj(torch.cat([torch.sin(a), torch.cos(a), rel[..., None]], -1))


def _ffn(d, hidden, dropout):
    return nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, d))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d, h, p = cfg.d_model, cfg.num_heads, cfg.dropout
        self.memory_kind = cfg.memory
        if cfg.memory in ("learned", "frozen"):
            self.ln_m = nn.LayerNorm(d)
            self.memory = nn.Parameter(torch.randn(cfg.memory_slots, d), requires_grad=cfg.memory == "learned")
            self.cross_attn = nn.MultiheadAttention(d, h, dropout=p, batch_first=True)
            self.register_buffer("slot_off", torch.zeros(cfg.memory_slots, dtype=torch.bool), persistent=False)
        elif cfg.memory == "ffn":       # capacity control: residual FFN with ~ the cross-attention's parameters
            self.ln_m = nn.LayerNorm(d)
            self.mem_ffn = _ffn(d, 2 * d + cfg.memory_slots // 2, p)
        elif cfg.memory != "off":
            raise ValueError(cfg.memory)
        self.ln_f = nn.LayerNorm(d)
        self.ffn = _ffn(d, 2 * d, p)
        self.drop = nn.Dropout(p)
        self.record = False
        self.last_mem_attn = None

    def forward(self, h, pad, need_mem=False):
        mem_w = None
        if self.memory_kind in ("learned", "frozen"):
            q = self.ln_m(h)
            mem = self.memory.unsqueeze(0).expand(h.shape[0], -1, -1)
            kpm = self.slot_off.unsqueeze(0).expand(h.shape[0], -1) if self.slot_off.any() else None
            a, w = self.cross_attn(q, mem, mem, key_padding_mask=kpm, need_weights=self.record or need_mem,
                                   average_attn_weights=True)
            h = h + self.drop(a)
            mem_w = w
            if self.record:
                self.last_mem_attn = w          # [B, W, M]
        elif self.memory_kind == "ffn":
            h = h + self.drop(self.mem_ffn(self.ln_m(h)))
        h = h + self.drop(self.ffn(self.ln_f(h)))
        return (h, mem_w) if need_mem else h


def readout(h, mask, center, kind):
    c = h[:, center]
    if kind == "center":
        return c
    m = mask[..., None].to(h.dtype)
    mean = (h * m).sum(1) / m.sum(1).clamp_min(1)
    return torch.cat([c, mean], -1)


class LithoKAN(nn.Module):
    def __init__(self, cfg: ModelConfig, n_num: int, cat_cardinality: List[int], n_classes: int = 12, width: int = 7):
        super().__init__()
        self.cfg = cfg
        self.inp = TokenInput(n_num, cat_cardinality, cfg.cat_emb_dim)
        self.encoder = TokenEncoder(cfg, self.inp.out_dim)
        self.depth_enc = DepthEncoding(cfg.d_model) if cfg.depth_encoding else None
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_blocks)])
        self.ln_out = nn.LayerNorm(cfg.d_model)
        r = cfg.d_model * (1 if cfg.readout == "center" else 2)
        self.head_drop = nn.Dropout(cfg.dropout)
        self.head = _kan(cfg, r, n_classes, cfg.grid_coarse, hidden=True)

    def features(self, batch, need_mem=False):
        h = self.encoder(self.inp(batch))
        if self.depth_enc is not None:
            h = h + self.depth_enc(batch["rel"])
        pad = ~batch["mask"]
        mem = []
        for blk in self.blocks:
            if need_mem:
                h, w = blk(h, pad, need_mem=True)
                if w is not None:
                    mem.append(w[:, batch["center"]])          # [B, M] centre-token attention
            else:
                h = blk(h, pad)
        r = readout(self.ln_out(h), batch["mask"], batch["center"], self.cfg.readout)
        return (r, mem) if need_mem else r

    def forward(self, batch):
        return self.head(self.head_drop(self.features(batch)))


# ----------------------------------------------------------------------------- baselines
class FlatMLP(nn.Module):
    """MLP on the flattened window (centre-only when window_k = 0)."""

    def __init__(self, cfg: ModelConfig, n_num, cat_cardinality, width, n_classes=12, hidden=256):
        super().__init__()
        self.inp = TokenInput(n_num, cat_cardinality, cfg.cat_emb_dim)
        d_in = self.inp.out_dim * width + width
        layers = []
        for _ in range(cfg.hidden_layers):
            layers += [nn.Linear(d_in, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(cfg.dropout)]
            d_in = hidden
        self.net = nn.Sequential(*layers, nn.Linear(d_in, n_classes))

    def forward(self, batch):
        x = self.inp(batch)
        return self.net(torch.cat([x.flatten(1), batch["mask"].to(x.dtype)], -1))


class FlatKAN(nn.Module):
    """Vanilla KAN on the flattened window: KAN -> LN -> KAN -> LN -> KAN."""

    def __init__(self, cfg: ModelConfig, n_num, cat_cardinality, width, n_classes=12, hidden=256):
        super().__init__()
        self.inp = TokenInput(n_num, cat_cardinality, cfg.cat_emb_dim)
        d_in = self.inp.out_dim * width + width
        layers, first = [], True
        for _ in range(cfg.hidden_layers - 1):
            layers += [_kan(cfg, d_in, hidden, cfg.grid_coarse, hidden=not first), nn.LayerNorm(hidden), nn.Dropout(cfg.dropout)]
            d_in, first = hidden, False
        layers.append(_kan(cfg, d_in, n_classes, cfg.grid_coarse, hidden=True))
        self.net = nn.Sequential(*layers)

    def forward(self, batch):
        x = self.inp(batch)
        return self.net(torch.cat([x.flatten(1), batch["mask"].to(x.dtype)], -1))


class TCN(nn.Module):
    """Dilated residual 1-D convolutions over the depth tokens."""

    def __init__(self, cfg: ModelConfig, n_num, cat_cardinality, n_classes=12):
        super().__init__()
        d = cfg.d_model
        self.cfg = cfg
        self.inp = TokenInput(n_num, cat_cardinality, cfg.cat_emb_dim)
        self.proj = nn.Linear(self.inp.out_dim, d)
        self.convs = nn.ModuleList([nn.Conv1d(d, d, 3, padding=2 ** i, dilation=2 ** i) for i in range(cfg.hidden_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(cfg.hidden_layers)])
        self.drop = nn.Dropout(cfg.dropout)
        self.head = nn.Linear(d * (1 if cfg.readout == "center" else 2), n_classes)

    def forward(self, batch):
        m = batch["mask"][..., None].to(batch["x"].dtype)
        h = self.proj(self.inp(batch)) * m
        for conv, ln in zip(self.convs, self.norms):
            h = ln(h + self.drop(F.gelu(conv(h.transpose(1, 2)).transpose(1, 2)))) * m
        return self.head(readout(h, batch["mask"], batch["center"], self.cfg.readout))


class BiGRU(nn.Module):
    def __init__(self, cfg: ModelConfig, n_num, cat_cardinality, n_classes=12):
        super().__init__()
        d = cfg.d_model
        self.cfg = cfg
        self.inp = TokenInput(n_num, cat_cardinality, cfg.cat_emb_dim)
        self.proj = nn.Linear(self.inp.out_dim, d)
        self.gru = nn.GRU(d, d // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=cfg.dropout)
        self.head = nn.Linear(d * (1 if cfg.readout == "center" else 2), n_classes)

    def forward(self, batch):
        h, _ = self.gru(self.proj(self.inp(batch)))
        return self.head(readout(h, batch["mask"], batch["center"], self.cfg.readout))


def build_model(cfg: ModelConfig, n_num: int, cat_cardinality: List[int], width: int, n_classes: int = 12) -> nn.Module:
    if cfg.name == "lithokan":
        return LithoKAN(cfg, n_num, cat_cardinality, n_classes, width)
    if cfg.name == "mlp":
        return FlatMLP(cfg, n_num, cat_cardinality, width, n_classes)
    if cfg.name == "kan":
        return FlatKAN(cfg, n_num, cat_cardinality, width, n_classes)
    if cfg.name == "tcn":
        return TCN(cfg, n_num, cat_cardinality, n_classes)
    if cfg.name == "bigru":
        return BiGRU(cfg, n_num, cat_cardinality, n_classes)
    raise ValueError(f"unknown model '{cfg.name}'")


def kan_layers(model: nn.Module):
    return [(n, m) for n, m in model.named_modules() if isinstance(m, KANLinear)]
