#!/usr/bin/env python3
"""Clean-room Stage G optimization, representation, and Phase B distillation components:
  - CMuon (Chunked Muon, Aug 2026): 5-step Newton-Schulz orthogonalization on hidden Conv2d/Linear
    weights with explicit chunking of fused FiLM (`*.t`, `*.sp` -> 2) and QKV (`*.qkv` -> 3) tensors.
  - PerChannelUncertainty(sigma): learned [B, 3] log-variance balancing [y_base, y_res, y_logS].
  - dispersive_loss: parameter-free InfoNCE-L2 repulsion on bottleneck features (ICLR 2026).
  - PowerEma & sqrt_lr (clean-room).
  - Phase B: 4-scale MultiScaleDiscHead ([128, 64, 32, 16] taps), DemGradDiscHead, R3GAN + feature-space
    R1/R2, decoupled non-relativistic BCE FDistillBCEHead (w_JS = sigmoid(+D_bce)), and 4 differentiable
    physical DEM regularizers (8x8 detrended spread, 6-band spectral RMS, per-window soft-sink match,
    and overlapping-crop shift consistency).

    ~/Code/Pilgrim/build/td-venv/bin/python stage_g/g2_optim.py --selftest
"""
from __future__ import annotations

import argparse
import copy
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import geometry as G  # noqa: E402


# ---- Clean-room PowerEma & sqrt_lr ----

class PowerEma:
    """Power-function EMA: beta_t = (1 - 1/t)^(gamma + 1), gamma solved from sigma_rel."""

    def __init__(self, net: nn.Module, sigma_rel: float = 0.05):
        self.sigma_rel = float(sigma_rel)
        self.gamma = float(np.roots([1.0, 7.0, 16.0 - sigma_rel ** -2, 12.0 - sigma_rel ** -2]).real.max())
        self.net = copy.deepcopy(net).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, net: nn.Module, step: int):
        if step <= 1:
            for e, q in zip(self.net.parameters(), net.parameters()):
                e.copy_(q.detach())
        else:
            beta = (1.0 - 1.0 / float(step)) ** (self.gamma + 1.0)
            mine = list(self.net.parameters())
            theirs = [p.detach() for p in net.parameters()]
            if mine and all(e.device == q.device and e.dtype == q.dtype for e, q in zip(mine, theirs)):
                torch._foreach_lerp_(mine, theirs, 1.0 - beta)
            else:
                for e, q in zip(mine, theirs):
                    e.lerp_(q, 1.0 - beta)
        for e, b in zip(self.net.buffers(), net.buffers()):
            e.copy_(b)


def sqrt_lr(base_lr: float, step: int, warmup_steps: int = 1000, ref_steps: int = 4000) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(warmup_steps, 1))
    if step <= ref_steps:
        return base_lr
    return base_lr / math.sqrt(float(step) / float(max(ref_steps, 1)))


# ---- CMuon (Chunked Muon) Optimizer ----

def _newton_schulz_5_batched(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Batched 5-step quintic Newton-Schulz orthogonalization [N, M, K] (bf16 on CUDA, fp32 on CPU/MPS)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    use_bf16 = g.device.type == "cuda"
    x = g.to(torch.bfloat16) if use_bf16 else g.float()
    transposed = x.size(-2) > x.size(-1)
    if transposed:
        x = x.transpose(-2, -1)
    x = x / (x.flatten(1).norm(dim=1).view(-1, 1, 1) + eps)
    for _ in range(steps):
        aa = torch.bmm(x, x.transpose(-2, -1))
        bb = b * aa + c * torch.bmm(aa, aa)
        x = a * x + torch.bmm(bb, x)
    if transposed:
        x = x.transpose(-2, -1)
    return x.to(g.dtype)


def _newton_schulz_5(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Single-matrix wrapper around batched Newton-Schulz."""
    return _newton_schulz_5_batched(g.unsqueeze(0), steps=steps, eps=eps).squeeze(0)


class CMuon(torch.optim.Optimizer):
    """Chunked Muon + paired AdamW optimizer.

    Each param group carries `mode`:
      - `"muon"`: hidden 2D/4D weights with optional `chunks` (2 for fused FiLM scale/shift, 3 for fused QKV).
      - `"adamw"`: embeddings, norms, biases, input/output layers, and Uncertainty head.
    """

    def __init__(self, param_groups: list[dict], lr: float = 1.5e-3, momentum: float = 0.95,
                 ns_steps: int = 5, betas: tuple[float, float] = (0.9, 0.99), eps: float = 1e-8,
                 weight_decay: float = 0.0):
        defaults = dict(lr=lr, momentum=momentum, ns_steps=ns_steps, betas=betas, eps=eps,
                        weight_decay=weight_decay, mode="adamw", chunks=1)
        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            mode = group.get("mode", "adamw")
            lr = float(group["lr"])
            wd = float(group.get("weight_decay", 0.0))

            if mode == "muon":
                beta = float(group.get("momentum", 0.95))
                ns_steps = int(group.get("ns_steps", 5))
                n_chunks = int(group.get("chunks", 1))
                # Bucket chunks by 2D shape so Newton-Schulz runs in a handful of batched bmm calls
                buckets: dict[tuple[int, int], list[tuple[torch.Tensor, int, int, torch.Tensor]]] = {}
                updates: dict[int, list[torch.Tensor | None]] = {}
                param_list: dict[int, torch.Tensor] = {}
                for pi, p in enumerate(group["params"]):
                    if p.grad is None:
                        continue
                    g = p.grad
                    st = self.state[p]
                    if "buf" not in st:
                        st["buf"] = torch.zeros_like(g)
                    buf = st["buf"]
                    buf.mul_(beta).add_(g)
                    u2d = g.add(buf, alpha=beta).reshape(g.size(0), -1)
                    param_list[pi] = p
                    if n_chunks > 1 and (u2d.size(0) % n_chunks == 0):
                        chs = u2d.chunk(n_chunks, dim=0)
                    else:
                        chs = (u2d,)
                    updates[pi] = [None] * len(chs)
                    for ci, ch_t in enumerate(chs):
                        key = (int(ch_t.size(0)), int(ch_t.size(1)))
                        buckets.setdefault(key, []).append((ch_t, pi, ci, p))

                for (m, n), items in buckets.items():
                    stacked = torch.stack([it[0] for it in items], dim=0)
                    orth_b = _newton_schulz_5_batched(stacked, steps=ns_steps)
                    scale = 0.2 * math.sqrt(max(m, n))
                    orth_b = orth_b * scale
                    for bi, (_, pi, ci, _) in enumerate(items):
                        updates[pi][ci] = orth_b[bi]

                for pi, p in param_list.items():
                    upd = torch.cat(updates[pi], dim=0).reshape_as(p)
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_(upd, alpha=-lr)
            else:
                b1, b2 = group.get("betas", (0.9, 0.99))
                eps = float(group.get("eps", 1e-8))
                for p in group["params"]:
                    if p.grad is None:
                        continue
                    g = p.grad.float()
                    st = self.state[p]
                    if "step" not in st:
                        st["step"] = 0
                        st["m"] = torch.zeros_like(p, dtype=torch.float32)
                        st["v"] = torch.zeros_like(p, dtype=torch.float32)
                    st["step"] += 1
                    t = st["step"]
                    m, v = st["m"], st["v"]
                    m.mul_(b1).add_(g, alpha=1.0 - b1)
                    v.mul_(b2).addcmul_(g, g, value=1.0 - b2)
                    m_hat = m / (1.0 - b1 ** t)
                    v_hat = v / (1.0 - b2 ** t)
                    if wd > 0.0:
                        p.mul_(1.0 - lr * wd)
                    p.add_((m_hat / (v_hat.sqrt() + eps)).to(p.dtype), alpha=-lr)
        return loss


def build_g2_optimizer(net: nn.Module, unc: nn.Module | None = None, use_cmuon: bool = True,
                       adam_lr: float = 3e-4, muon_lr: float = 1.5e-3, wd: float = 0.0) -> torch.optim.Optimizer:
    """Build either CMuon (chunked FiLM/QKV + hidden Conv/Linear + AdamW sidecar) or plain AdamW."""
    if not use_cmuon:
        params = list(net.parameters()) + (list(unc.parameters()) if unc is not None else [])
        return torch.optim.AdamW(params, lr=adam_lr, betas=(0.9, 0.99), weight_decay=wd)

    muon_1, muon_2, muon_3, adam_p = [], [], [], []
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        is_io_or_emb = (
            name.startswith("inp.") or name.startswith("out.")
            or name.startswith("temb.") or name.startswith("cemb.")
            or "rel_bias" in name or name.endswith(".bias")
            or p.ndim < 2
        )
        if is_io_or_emb:
            adam_p.append(p)
        elif name.endswith(".qkv.weight"):
            muon_3.append(p)
        elif name.endswith(".t.weight") or name.endswith(".sp.weight"):
            muon_2.append(p)
        else:
            muon_1.append(p)

    if unc is not None:
        adam_p.extend(p for p in unc.parameters() if p.requires_grad)

    groups = []
    if muon_1:
        groups.append({"params": muon_1, "mode": "muon", "chunks": 1, "lr": muon_lr, "weight_decay": wd})
    if muon_2:
        groups.append({"params": muon_2, "mode": "muon", "chunks": 2, "lr": muon_lr, "weight_decay": wd})
    if muon_3:
        groups.append({"params": muon_3, "mode": "muon", "chunks": 3, "lr": muon_lr, "weight_decay": wd})
    if adam_p:
        groups.append({"params": adam_p, "mode": "adamw", "lr": adam_lr, "betas": (0.9, 0.99), "weight_decay": wd})
    return CMuon(groups)


# ---- Per-channel uncertainty & Dispersive Loss ----

class PerChannelUncertainty(nn.Module):
    """Learned sigma-conditioned per-channel log-variance [B, n_ch] balancing [y_base, y_res, y_logS]."""

    def __init__(self, n_ch: int = G.OUT_CH, dim: int = 64):
        super().__init__()
        self.dim = int(dim)
        self.net = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, n_ch))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, sigma: torch.Tensor) -> torch.Tensor:
        t = torch.log(sigma.float().clamp(min=1e-4)) / 4.0
        h2 = self.dim // 2
        f = torch.exp(-torch.arange(h2, device=sigma.device, dtype=torch.float32) * (9.2 / h2))
        ang = t[:, None] * f[None, :] * 100.0
        emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=1)
        return self.net(emb).clamp(-4.0, 4.0)


def dispersive_loss(h_mid: torch.Tensor, tau: float = 0.5) -> torch.Tensor:
    """Parameter-free InfoNCE-L2 dispersive repulsion on bottleneck features (Wang & He, ICLR 2026)."""
    B = int(h_mid.shape[0])
    if B < 2:
        return h_mid.new_zeros(())
    z = F.normalize(h_mid.float().mean(dim=(-2, -1)), dim=1, eps=1e-6)
    d2 = torch.cdist(z, z, p=2.0).pow(2)
    eye = torch.eye(B, device=z.device, dtype=torch.bool)
    off = d2[~eye]
    return torch.logsumexp(-off / float(tau), dim=0) - math.log(float(B * (B - 1)))


# ---- Phase B Discriminators (4-scale + decoded DEM gradient + decoupled f-distill BCE) ----

class MultiScaleDiscHead(nn.Module):
    """Spectral-normed multi-scale PatchGAN heads across all 4 U-Net taps [128, 64, 32, 16]."""

    def __init__(self, tap_ch: list[int] | tuple[int, ...], hidden: int = 192):
        super().__init__()
        self.heads = nn.ModuleList([
            nn.Sequential(
                spectral_norm(nn.Conv2d(c, hidden, 3, padding=1, padding_mode="replicate")),
                nn.LeakyReLU(0.2, inplace=True),
                spectral_norm(nn.Conv2d(hidden, hidden, 3, stride=2, padding=1, padding_mode="replicate")),
                nn.LeakyReLU(0.2, inplace=True),
                spectral_norm(nn.Conv2d(hidden, 1, 3, padding=1, padding_mode="replicate")),
            )
            for c in tap_ch
        ])

    def forward(self, feats: list[torch.Tensor]) -> list[torch.Tensor]:
        return [h(f.float()) for h, f in zip(self.heads, feats)]


class DemGradDiscHead(nn.Module):
    """Lightweight spectral-normed patch discriminator on decoded DEM [h_hp, sobel_x, sobel_y, lap]."""

    def __init__(self, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            spectral_norm(nn.Conv2d(4, hidden, 3, stride=2, padding=1, padding_mode="replicate")),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(hidden, hidden * 2, 3, stride=2, padding=1, padding_mode="replicate")),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(hidden * 2, hidden * 2, 3, stride=2, padding=1, padding_mode="replicate")),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(hidden * 2, 1, 3, padding=1, padding_mode="replicate")),
        )

    @staticmethod
    def dem_features(h: torch.Tensor) -> torch.Tensor:
        """Build 4-channel normalized terrain derivatives [B, 4, H, W] from elevation metres [B, H, W]."""
        hf = h.float()
        hp = hf - G.gauss_t(hf, 4.0)
        p = F.pad(hf[:, None], (1, 1, 1, 1), mode="replicate")[:, 0]
        gx = 0.5 * (p[:, 1:-1, 2:] - p[:, 1:-1, :-2])
        gy = 0.5 * (p[:, 2:, 1:-1] - p[:, :-2, 1:-1])
        lap = p[:, :-2, 1:-1] + p[:, 2:, 1:-1] + p[:, 1:-1, :-2] + p[:, 1:-1, 2:] - 4.0 * hf
        return torch.stack([hp, gx, gy, lap], dim=1) / 50.0

    def forward(self, feats_4ch: torch.Tensor) -> torch.Tensor:
        return self.net(feats_4ch.float())


class FDistillBCEHead(nn.Module):
    """Decoupled non-relativistic BCE head on `fake_net`'s s_dm bottleneck features for f-distill (JS).

    Trained strictly with standard BCE `softplus(-D_r) + softplus(+D_f)` (never shift-invariant R3GAN)
    so D_bce estimates log(p_real / p_fake) and w_JS = sigmoid(+D_bce) upweights under-covered real modes.
    """

    def __init__(self, c_mid: int, hidden: int = 192):
        super().__init__()
        self.net = nn.Sequential(
            spectral_norm(nn.Conv2d(c_mid, hidden, 3, padding=1, padding_mode="replicate")),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(hidden, 1, 3, padding=1, padding_mode="replicate")),
        )

    def forward(self, f_mid: torch.Tensor) -> torch.Tensor:
        return self.net(f_mid.float())

    @staticmethod
    def bce_d_loss(d_real: torch.Tensor, d_fake: torch.Tensor) -> torch.Tensor:
        return 0.5 * (F.softplus(-d_real).mean() + F.softplus(d_fake).mean())

    @staticmethod
    def js_weight(d_fake_at_xgen: torch.Tensor, lo: float = 0.25, hi: float = 2.0) -> torch.Tensor:
        """Exact JS f-distill weight w_JS = sigmoid(+D_bce), mean-normalized to 1.0."""
        w = torch.sigmoid(d_fake_at_xgen.detach().float()).mean(dim=(1, 2, 3), keepdim=True)
        return (w / w.mean().clamp(min=1e-4)).clamp(lo, hi)


def r3gan_d_loss(disc_head: nn.Module, feats_r: list[torch.Tensor], feats_f: list[torch.Tensor],
                 gamma_r12: float = 0.5, eps_std: float = 0.05) -> torch.Tensor:
    """Relativistic R3GAN D-loss with fast feature-space approximated R1/R2 (<1% overhead)."""
    lr_list = disc_head(feats_r)
    lf_list = disc_head(feats_f)
    loss_rel = sum(F.softplus(-(lr - lf)).mean() for lr, lf in zip(lr_list, lf_list)) / len(lr_list)
    if gamma_r12 <= 0.0:
        return loss_rel
    fr_p = [f + torch.randn_like(f) * eps_std for f in feats_r]
    ff_p = [f + torch.randn_like(f) * eps_std for f in feats_f]
    lr_p = disc_head(fr_p)
    lf_p = disc_head(ff_p)
    r12 = sum(
        ((a - b).pow(2).mean() + (c - d).pow(2).mean())
        for a, b, c, d in zip(lr_p, lr_list, lf_p, lf_list)
    ) / (2.0 * len(lr_list) * (eps_std ** 2))
    return loss_rel + 0.5 * float(gamma_r12) * r12


def r3gan_g_loss(lr_list: list[torch.Tensor], lf_list: list[torch.Tensor]) -> torch.Tensor:
    return sum(F.softplus(-(lf - lr.detach())).mean() for lr, lf in zip(lr_list, lf_list)) / len(lf_list)


# ---- 4 Differentiable Physical DEM Regularizers (Phase B G-step) ----

_DETREND_PT: dict[str, tuple[torch.Tensor, torch.Tensor, float, float]] = {}


def _detrend_spread_t(h: torch.Tensor) -> torch.Tensor:
    """Differentiable 8x8 plane-detrended spread [B, H//8, W//8] matching geometry.detrended_spread_240_to_1920."""
    dev_key = str(h.device)
    if dev_key not in _DETREND_PT:
        coord = torch.arange(G.COARSE_FACTOR, device=h.device, dtype=torch.float32) - 0.5 * (G.COARSE_FACTOR - 1.0)
        yy, xx = torch.meshgrid(coord, coord, indexing="ij")
        _DETREND_PT[dev_key] = (yy, xx, float((yy ** 2).sum()), float((xx ** 2).sum()))
    yy, xx, ny, nx = _DETREND_PT[dev_key]
    B, H, W = h.shape
    c = G.COARSE_FACTOR
    mh, mw = H // c, W // c
    blk = h.float().reshape(B, mh, c, mw, c).permute(0, 1, 3, 2, 4)  # (B, mh, mw, 8, 8)
    mean = blk.mean(dim=(-2, -1), keepdim=True)
    bx = (blk * xx).sum(dim=(-2, -1), keepdim=True) / nx
    by = (blk * yy).sum(dim=(-2, -1), keepdim=True) / ny
    res = blk - (mean + by * yy + bx * xx)
    return torch.sqrt(res.pow(2).mean(dim=(-2, -1)) + 1e-4)


def spread_consistency_loss(h_gen: torch.Tensor, ps_target_240: torch.Tensor, sea_mask: torch.Tensor) -> torch.Tensor:
    """Lock 8x8 plane-detrended spread of decoded `h_gen` to target `S_m` on land."""
    sp_gen = _detrend_spread_t(h_gen)
    sp_tgt = F.avg_pool2d(ps_target_240.float()[:, None], G.COARSE_FACTOR)[:, 0]
    land = (F.avg_pool2d(sea_mask.float()[:, None], G.COARSE_FACTOR)[:, 0] < 0.25).float()
    diff = (torch.log(sp_gen.clamp(min=G.S_M_FLOOR)) - torch.log(sp_tgt.clamp(min=G.S_M_FLOOR))).abs()
    return (diff * land).sum() / land.sum().clamp(min=1.0)


def spectral_6band_loss(h_gen: torch.Tensor, h_real: torch.Tensor, sea_mask: torch.Tensor) -> torch.Tensor:
    """Match up to 6 Gaussian octave bands on interior land (2x weight on band0 = 0.48-1.0 km for lv30)."""
    min_hw = min(int(h_gen.shape[-2]), int(h_gen.shape[-1]))
    pairs = [(s, w) for s, w in ((1.0, 2.0), (2.0, 1.2), (4.0, 1.0), (8.0, 1.0), (16.0, 0.8), (32.0, 0.6)) if int(round(4.0 * s)) < min_hw]
    hg, hr = h_gen.float(), h_real.float()
    gg = [hg] + [G.gauss_t(hg, s) for s, _ in pairs]
    gr = [hr] + [G.gauss_t(hr, s) for s, _ in pairs]
    sl = slice(16, -16)
    land = (sea_mask[:, sl, sl] < 0.5).float()
    denom = land.sum(dim=(1, 2)).clamp(min=16.0)
    tot, wsum = hg.new_zeros(()), 0.0
    for i, (_, w) in enumerate(pairs):
        bg = (gg[i] - gg[i + 1])[:, sl, sl]
        br = (gr[i] - gr[i + 1])[:, sl, sl]
        sg = torch.sqrt(((bg * land).pow(2).sum(dim=(1, 2)) / denom) + 1e-4)
        sr = torch.sqrt(((br * land).pow(2).sum(dim=(1, 2)) / denom) + 1e-4)
        tot = tot + w * (torch.log(sg + 0.5) - torch.log(sr + 0.5)).abs().mean()
        wsum += w
    return tot / max(wsum, 1e-6)


def soft_sink_match_loss(h_gen: torch.Tensor, h_real: torch.Tensor, sea_mask: torch.Tensor) -> torch.Tensor:
    """Scale-invariant log-ratio 8-neighbor soft-sink match (crushes 3-7x excess valley pits, keeps real karst)."""
    def _mean_soft_sink(h: torch.Tensor, land_i: torch.Tensor) -> torch.Tensor:
        p = F.pad(h.float()[:, None], (1, 1, 1, 1), mode="replicate")[:, 0]
        H, W = h.shape[-2], h.shape[-1]
        nb = None
        for di in (0, 1, 2):
            for dj in (0, 1, 2):
                if di == 1 and dj == 1:
                    continue
                sl = p[:, di:di + H, dj:dj + W]
                nb = sl if nb is None else torch.minimum(nb, sl)
        depth = F.relu(nb - h.float())[:, 16:-16, 16:-16]
        return (depth * land_i).sum(dim=(1, 2)) / land_i.sum(dim=(1, 2)).clamp(min=16.0)

    land_i = (sea_mask[:, 16:-16, 16:-16] < 0.5).float()
    sg = _mean_soft_sink(h_gen, land_i)
    sr = _mean_soft_sink(h_real.detach(), land_i)
    return (torch.log(sg + 0.01) - torch.log(sr + 0.01)).abs().mean()


def coherence_match_loss(h_gen: torch.Tensor, h_real: torch.Tensor, sea_mask: torch.Tensor) -> torch.Tensor:
    """Match per-window 2x2 structure-tensor ridge coherence (rewards continuous ridges/valleys over choppy pebbles)."""
    def _mean_coh(h: torch.Tensor, land_i: torch.Tensor) -> torch.Tensor:
        p = F.pad(h.float()[:, None], (1, 1, 1, 1), mode="replicate")[:, 0]
        gx = 0.5 * (p[:, 1:-1, 2:] - p[:, 1:-1, :-2]) / G.DX
        gy = 0.5 * (p[:, 2:, 1:-1] - p[:, :-2, 1:-1]) / G.DX
        jxx = G.gauss_t(gx * gx, 2.0)
        jyy = G.gauss_t(gy * gy, 2.0)
        jxy = G.gauss_t(gx * gy, 2.0)
        tr = jxx + jyy
        disc = torch.sqrt(((jxx - jyy).pow(2) + 4.0 * jxy.pow(2)).clamp(min=1e-12))
        coh = (disc / (tr + 1e-6))[:, 16:-16, 16:-16]
        return (coh * land_i).sum(dim=(1, 2)) / land_i.sum(dim=(1, 2)).clamp(min=16.0)

    land_i = (sea_mask[:, 16:-16, 16:-16] < 0.5).float()
    return (_mean_coh(h_gen, land_i) - _mean_coh(h_real.detach(), land_i)).abs().mean()


def overlap_consistency_loss(h_a: torch.Tensor, h_b: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    """L1 shift-consistency loss on overlapping interior strip between two shifted crops."""
    H, W = h_a.shape[-2], h_a.shape[-1]
    ya0, ya1 = max(0, dy), min(H, H + dy)
    xa0, xa1 = max(0, dx), min(W, W + dx)
    yb0, yb1 = max(0, -dy), min(H, H - dy)
    xb0, xb1 = max(0, -dx), min(W, W - dx)
    # Trim 16-px outer edge of overlap so only interior core pixels are compared
    a = h_a[:, ya0 + 16:ya1 - 16, xa0 + 16:xa1 - 16]
    b = h_b[:, yb0 + 16:yb1 - 16, xb0 + 16:xb1 - 16]
    return (a - b).abs().mean()


def selftest():
    import g2_net as N

    torch.manual_seed(0)
    net = N.G2UNet(ch=(16, 32, 64, 96, 128), blocks=2, td=64)
    unc = PerChannelUncertainty(G.OUT_CH)
    opt = build_g2_optimizer(net, unc, use_cmuon=True, adam_lr=3e-4, muon_lr=1.5e-3)
    modes = {g.get("mode"): g.get("chunks", 1) for g in opt.param_groups}
    counts = [(g["mode"], g.get("chunks", 1), len(g["params"])) for g in opt.param_groups]
    assert any(m == "muon" and c == 2 for m, c, _ in counts), f"Missing chunk=2 FiLM group: {counts}"
    assert any(m == "muon" and c == 3 for m, c, _ in counts), f"Missing chunk=3 QKV group: {counts}"

    B = 4
    y = torch.randn(B, G.OUT_CH, 128, 128)
    csp = torch.randn(B, G.COND_SP_CH, 128, 128)
    cv = torch.randn(B, G.COND_DIM)
    sig = torch.tensor([0.5, 1.5, 4.0, 12.0])
    pred, feats = N.denoise_g2(net, y + sig.view(B, 1, 1, 1) * torch.randn_like(y), sig, csp, cv, return_feats=True)
    uw = unc(sig)
    per_ch = (pred - y).pow(2).mean(dim=(2, 3))
    loss = (per_ch / torch.exp(uw) + uw).mean() + 0.25 * dispersive_loss(feats[-1])
    opt.zero_grad()
    loss.backward()
    opt.step()

    # Phase B heads + 4 physical losses
    tap_ch = [f.shape[1] for f in feats]
    disc = MultiScaleDiscHead(tap_ch, hidden=32)
    dem_disc = DemGradDiscHead(hidden=16)
    bce_head = FDistillBCEHead(tap_ch[-1], hidden=32)
    fr = [f.detach() for f in feats]
    ff = [f.detach() + 0.2 * torch.randn_like(f) for f in feats]
    dl = r3gan_d_loss(disc, fr, ff)
    dr_bce, df_bce = bce_head(fr[-1]), bce_head(ff[-1])
    bl = bce_head.bce_d_loss(dr_bce, df_bce)
    w_js = bce_head.js_weight(df_bce)
    assert float(w_js.mean()) > 0.5 and torch.isfinite(dl) and torch.isfinite(bl)

    hg = (torch.randn(B, 256, 256) * 40.0 + 400.0).requires_grad_(True)
    hr = torch.randn(B, 256, 256) * 40.0 + 400.0
    ps = torch.full((B, 256, 256), 35.0)
    sea = torch.zeros(B, 256, 256)
    phys = (
        spread_consistency_loss(hg, ps, sea)
        + spectral_6band_loss(hg, hr, sea)
        + soft_sink_match_loss(hg, hr, sea)
        + coherence_match_loss(hg, hr, sea)
        + overlap_consistency_loss(hg, hg.detach(), 16, 16)
        + dem_disc(dem_disc.dem_features(hg)).mean() * 0.01
    )
    phys.backward()
    assert hg.grad is not None and torch.isfinite(hg.grad).all()
    print(f"g2_optim selftest OK | groups={counts} | loss={loss.item():.4f} | r3gan={dl.item():.4f} | phys={phys.item():.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    if ap.parse_args().selftest:
        selftest()
