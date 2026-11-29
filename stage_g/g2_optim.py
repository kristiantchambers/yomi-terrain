#!/usr/bin/env python3
"""Clean-room Stage G2 optimization and Phase B distillation components:
  - Bounded AdamW optimizer builder (matched LR on all blocks including `cemb`).
  - PerChannelUncertainty(sigma): learned [B, 1] sigma-conditioned log-variance (matching lv30-v2).
  - PowerEma & sqrt_lr (clean-room).
  - Phase B discriminators with GroupNorm(8, c) input normalization on every branch:
      * MultiScaleDiscHead on [128, 64, 32, 16] U-Net taps
      * 2-scale log-compressed DemGradDiscHead on decoded DEM derivatives
      * Decoupled non-relativistic BCE FDistillBCEHead (w_JS = sigmoid(+D_bce))
  - Differentiable physical DEM regularizers:
      * 6-band spectral RMS + explicit Nyquist 0.48-1.0 km radial PSD & 1-px Laplacian sharpness loss
      * Overlapping-crop shift consistency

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


def sqrt_lr(base_lr: float, step: int, warmup_steps: int = 2000, ref_steps: int = 20000) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(warmup_steps, 1))
    if step <= ref_steps:
        return base_lr
    return base_lr / math.sqrt(float(step) / float(max(ref_steps, 1)))


def build_g2_optimizer(net: nn.Module, unc: nn.Module | None = None,
                       adam_lr: float = 2e-4, wd: float = 0.0) -> torch.optim.Optimizer:
    """Bounded AdamW optimizer matching Pilgrim's proven `lv30`/`lv75`/`lv-walk` recipe."""
    decay_p, no_decay_p = [], []
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        if wd > 0.0 and p.ndim >= 2 and not (name.startswith("temb.") or name.startswith("cemb.") or "norm" in name or "rel_bias" in name):
            decay_p.append(p)
        else:
            no_decay_p.append(p)
    if unc is not None:
        no_decay_p.extend(p for p in unc.parameters() if p.requires_grad)
    groups = []
    if decay_p:
        groups.append({"params": decay_p, "lr": adam_lr, "weight_decay": wd})
    if no_decay_p:
        groups.append({"params": no_decay_p, "lr": adam_lr, "weight_decay": 0.0})
    use_fused = any(p.is_cuda for g in groups for p in g["params"])
    if use_fused:
        try:
            return torch.optim.AdamW(groups, lr=adam_lr, betas=(0.9, 0.99), fused=True)
        except Exception:
            pass
    return torch.optim.AdamW(groups, lr=adam_lr, betas=(0.9, 0.99))


# ---- Sigma-conditioned uncertainty weighting ----

class PerChannelUncertainty(nn.Module):
    """Learned sigma-conditioned log-variance [B, n_ch] (scalar for 1-ch lv30-mirror G2)."""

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
        return self.net(emb).clamp(-6.0, 6.0)


# ---- Phase B Discriminators ----

class MultiScaleDiscHead(nn.Module):
    """GroupNorm + spectral-normed multi-scale PatchGAN heads across all 4 U-Net taps [128, 64, 32, 16]."""

    def __init__(self, tap_ch: list[int] | tuple[int, ...], hidden: int = 192):
        super().__init__()
        self.heads = nn.ModuleList([
            nn.Sequential(
                nn.GroupNorm(8, c),
                nn.SiLU(),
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
    """3-scale spectral-normed patch discriminator on log-compressed DEM derivatives.
    Includes full-resolution stride-1 pixel head (`head_px`) so 1-pixel canyon rims,
    incised gorges, and sharp cliff edges are directly supervised instead of blurred by 4x striding."""

    def __init__(self, hidden: int = 64):
        super().__init__()
        self.px_stem = nn.Sequential(
            spectral_norm(nn.Conv2d(6, hidden, 3, stride=1, padding=1, padding_mode="replicate")),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(hidden, hidden, 3, stride=1, padding=1, padding_mode="replicate")),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.head_px = spectral_norm(nn.Conv2d(hidden, 1, 3, padding=1, padding_mode="replicate"))
        self.stem = nn.Sequential(
            spectral_norm(nn.Conv2d(6, hidden, 3, stride=2, padding=1, padding_mode="replicate")),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(hidden, hidden * 2, 3, stride=2, padding=1, padding_mode="replicate")),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.head_fine = spectral_norm(nn.Conv2d(hidden * 2, 1, 3, padding=1, padding_mode="replicate"))
        self.down = nn.Sequential(
            spectral_norm(nn.Conv2d(hidden * 2, hidden * 2, 3, stride=2, padding=1, padding_mode="replicate")),
            nn.LeakyReLU(0.2, inplace=True),
            spectral_norm(nn.Conv2d(hidden * 2, hidden * 2, 3, stride=2, padding=1, padding_mode="replicate")),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.head_coarse = spectral_norm(nn.Conv2d(hidden * 2, 1, 3, padding=1, padding_mode="replicate"))

    @staticmethod
    def dem_features(h: torch.Tensor, sea_mask: torch.Tensor | None = None, ref_m: float | torch.Tensor = 5.0) -> torch.Tensor:
        hf = h.float()
        if isinstance(ref_m, torch.Tensor):
            rm = ref_m.float().to(hf.device)
            if rm.ndim == 1:
                rm = rm[:, None, None]
            rm = rm.clamp(min=0.5)
        else:
            rm = float(ref_m)
        rl = 0.4 * rm
        hp = hf - G.gauss_t(hf, 4.0)
        p = F.pad(hf[:, None], (1, 1, 1, 1), mode="replicate")[:, 0]
        gx = 0.5 * (p[:, 1:-1, 2:] - p[:, 1:-1, :-2])
        gy = 0.5 * (p[:, 2:, 1:-1] - p[:, :-2, 1:-1])
        lap = p[:, :-2, 1:-1] + p[:, 2:, 1:-1] + p[:, 1:-1, :-2] + p[:, 1:-1, 2:] - 4.0 * hf
        sl = torch.sqrt(gx * gx + gy * gy + 1e-6)
        feats = torch.stack([
            torch.arcsinh(hp / rm),
            torch.arcsinh(gx / rm),
            torch.arcsinh(gy / rm),
            torch.arcsinh(lap / rm),
            torch.log1p(sl / rl),
            torch.log1p(lap.abs() / rl),
        ], dim=1)
        if sea_mask is not None:
            land = (1.0 - sea_mask.float()).clamp(0.0, 1.0)[:, None]
            feats = feats * land
        return feats

    def forward(self, feats_6ch: torch.Tensor) -> list[torch.Tensor]:
        x = feats_6ch.float()
        h_px = self.px_stem(x)
        h_fine = self.stem(x)
        h_coarse = self.down(h_fine)
        return [self.head_px(h_px), self.head_fine(h_fine), self.head_coarse(h_coarse)]


class FDistillBCEHead(nn.Module):
    """GroupNorm + decoupled non-relativistic BCE head on `fake_net`'s s_dm bottleneck features for f-distill (JS)."""

    def __init__(self, c_mid: int, hidden: int = 192):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(8, c_mid),
            nn.SiLU(),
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
        w = torch.sigmoid(d_fake_at_xgen.detach().float()).mean(dim=(1, 2, 3), keepdim=True)
        return (w / w.mean().clamp(min=1e-4)).clamp(lo, hi)


def _masked_mean(x: torch.Tensor, spatial_mask: torch.Tensor | None = None) -> torch.Tensor:
    if spatial_mask is None:
        return x.mean()
    m = spatial_mask.float()
    if m.ndim == 3:
        m = m[:, None]
    if m.shape[-2:] != x.shape[-2:]:
        m = F.adaptive_avg_pool2d(m, x.shape[-2:])
    denom = m.sum()
    if float(denom.detach()) < 1e-3:
        return x.sum() * 0.0
    return (x * m).sum() / denom.clamp(min=1e-3)


def r3gan_d_loss(disc_head: nn.Module, feats_r: list[torch.Tensor], feats_f: list[torch.Tensor],
                 gamma_r12: float = 0.5, eps_std: float = 0.05,
                 spatial_mask: torch.Tensor | None = None) -> torch.Tensor:
    lr_list = disc_head(feats_r)
    lf_list = disc_head(feats_f)
    loss_rel = sum(_masked_mean(F.softplus(-(lr - lf)), spatial_mask) for lr, lf in zip(lr_list, lf_list)) / len(lr_list)
    if gamma_r12 <= 0.0:
        return loss_rel
    fr_p = [f + torch.randn_like(f) * eps_std for f in feats_r]
    ff_p = [f + torch.randn_like(f) * eps_std for f in feats_f]
    lr_p = disc_head(fr_p)
    lf_p = disc_head(ff_p)
    r12 = sum(
        (_masked_mean((a - b).pow(2), spatial_mask) + _masked_mean((c - d).pow(2), spatial_mask))
        for a, b, c, d in zip(lr_p, lr_list, lf_p, lf_list)
    ) / (2.0 * len(lr_list) * (eps_std ** 2))
    return loss_rel + 0.5 * float(gamma_r12) * r12


def r3gan_g_loss(lr_list: list[torch.Tensor], lf_list: list[torch.Tensor],
                 spatial_mask: torch.Tensor | None = None) -> torch.Tensor:
    return sum(_masked_mean(F.softplus(-(lf - lr.detach())), spatial_mask) for lr, lf in zip(lr_list, lf_list)) / len(lf_list)


# ---- Differentiable Physical DEM Regularizers (Phase B G-step) ----

def spectral_6band_loss(h_gen: torch.Tensor, h_real: torch.Tensor, sea_mask: torch.Tensor,
                        eps: float = 0.10, deficit_mult: float = 1.0) -> torch.Tensor:
    """Match up to 6 Gaussian octave bands on interior land (symmetric by default: zero +20% upward bias!)."""
    min_hw = min(int(h_gen.shape[-2]), int(h_gen.shape[-1]))
    pairs = [(s, w) for s, w in ((1.0, 2.5), (2.0, 1.4), (4.0, 1.0), (8.0, 1.0), (16.0, 0.8), (32.0, 0.6)) if int(round(4.0 * s)) < min_hw]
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
        diff = torch.log(sg + float(eps)) - torch.log(sr + float(eps))
        asym = torch.where(diff < 0.0, float(deficit_mult) * (-diff), diff)
        tot = tot + w * asym.mean()
        wsum += w
    return tot / max(wsum, 1e-6)


_FFT_BANDS_CACHE: dict[tuple[int, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def nyquist_sharpness_loss(h_gen: torch.Tensor, h_real: torch.Tensor, sea_mask: torch.Tensor,
                           eps: float = 0.10, deficit_mult: float = 1.0) -> torch.Tensor:
    """Match land-masked fine radial Fourier energy (2-4 px) & 1-px Laplacian RMS (symmetric by default)."""
    hg = h_gen.float()[:, 16:-16, 16:-16]
    hr = h_real.float().detach()[:, 16:-16, 16:-16]
    land = (sea_mask[:, 16:-16, 16:-16] < 0.5).float()
    l_cnt = land.sum(dim=(1, 2), keepdim=True).clamp(min=16.0)
    n = int(hg.shape[-1])
    key = (n, str(hg.device))
    if key not in _FFT_BANDS_CACHE:
        w1 = torch.hann_window(n, device=hg.device, dtype=torch.float32)
        win = (w1[:, None] * w1[None, :])
        win = win / torch.sqrt((win ** 2).mean())
        ky = torch.fft.fftfreq(n, d=G.DX / 1000.0, device=hg.device)
        kx = torch.fft.rfftfreq(n, d=G.DX / 1000.0, device=hg.device)
        k = torch.hypot(ky[:, None], kx[None, :])
        m48 = ((k > 1.0 / 0.70) & (k <= 1.0 / 0.48)).float()
        m70 = ((k > 1.0 / 1.00) & (k <= 1.0 / 0.70)).float()
        _FFT_BANDS_CACHE[key] = (win, m48, m70)
    win, m48, m70 = _FFT_BANDS_CACHE[key]

    mg = (hg * land).sum(dim=(1, 2), keepdim=True) / l_cnt
    mr = (hr * land).sum(dim=(1, 2), keepdim=True) / l_cnt
    ag = (hg - mg) * land * win[None]
    ar = (hr - mr) * land * win[None]
    Fg = torch.fft.rfft2(ag)
    Fr = torch.fft.rfft2(ar)
    Pg = Fg.real.pow(2) + Fg.imag.pow(2)
    Pr = Fr.real.pow(2) + Fr.imag.pow(2)

    loss_fft = hg.new_zeros(())
    for m_b, w_b in ((m48, 2.5), (m70, 1.0)):
        denom = m_b.sum().clamp(min=1.0)
        eg = torch.sqrt((Pg * m_b[None]).sum(dim=(1, 2)) / denom + 1e-4)
        er = torch.sqrt((Pr * m_b[None]).sum(dim=(1, 2)) / denom + 1e-4)
        diff = torch.log(eg + float(eps)) - torch.log(er + float(eps))
        asym = torch.where(diff < 0.0, float(deficit_mult) * (-diff), diff)
        loss_fft = loss_fft + w_b * asym.mean()
    loss_fft = loss_fft / 3.5

    def _lap_rms(x: torch.Tensor) -> torch.Tensor:
        p = F.pad(x[:, None], (1, 1, 1, 1), mode="replicate")[:, 0]
        lap = p[:, :-2, 1:-1] + p[:, 2:, 1:-1] + p[:, 1:-1, :-2] + p[:, 1:-1, 2:] - 4.0 * x
        return torch.sqrt(((lap * land).pow(2).sum(dim=(1, 2)) / land.sum(dim=(1, 2)).clamp(min=16.0)) + 1e-4)

    ldiff = torch.log(_lap_rms(hg) + float(eps)) - torch.log(_lap_rms(hr) + float(eps))
    loss_lap = torch.where(ldiff < 0.0, float(deficit_mult) * (-ldiff), ldiff).mean()
    return 0.60 * loss_fft + 0.40 * loss_lap


def crest_sharpness_loss(h_gen: torch.Tensor, h_real: torch.Tensor, sea_mask: torch.Tensor,
                         eps: float = 0.25, deficit_mult: float = 1.0) -> torch.Tensor:
    """Land-masked 1-pixel edge, fine-octave, and L4 sharp cliff-crest peak matching (unpaired-safe!).
    Directly sharpens incised canyon rims, alpine ridges, and mesa walls without roughening flat basins."""
    hg = h_gen.float()
    hr = h_real.float().detach()
    B = hg.shape[0]
    sl = slice(16, -16)
    land = (sea_mask[:, sl, sl] < 0.25).float()
    cnt = land.sum(dim=(1, 2))
    valid = (cnt >= 64.0).float()
    if float(valid.sum()) == 0.0:
        return hg.new_zeros(())
    denom = cnt.clamp(min=64.0)

    f1_g = (hg - G.gauss_t(hg, 1.0))[:, sl, sl]
    f1_r = (hr - G.gauss_t(hr, 1.0))[:, sl, sl]
    s1_g = torch.sqrt((f1_g.pow(2) * land).sum(dim=(1, 2)) / denom + 1e-8)
    s1_r = torch.sqrt((f1_r.pow(2) * land).sum(dim=(1, 2)) / denom + 1e-8)

    def _lap(x: torch.Tensor) -> torch.Tensor:
        p = F.pad(x[:, None], (1, 1, 1, 1), mode="replicate")[:, 0]
        return (p[:, :-2, 1:-1] + p[:, 2:, 1:-1] + p[:, 1:-1, :-2] + p[:, 1:-1, 2:] - 4.0 * x)[:, sl, sl]

    lg = _lap(hg)
    lr = _lap(hr)
    sl_g = torch.sqrt((lg.pow(2) * land).sum(dim=(1, 2)) / denom + 1e-8)
    sl_r = torch.sqrt((lr.pow(2) * land).sum(dim=(1, 2)) / denom + 1e-8)
    c4_g = ((lg.abs().pow(4) * land).sum(dim=(1, 2)) / denom + 1e-10).pow(0.25)
    c4_r = ((lr.abs().pow(4) * land).sum(dim=(1, 2)) / denom + 1e-10).pow(0.25)

    def _log_err(gv, rv):
        d = torch.log(gv + float(eps)) - torch.log(rv + float(eps))
        e = torch.where(d < 0.0, float(deficit_mult) * (-d), d)
        return (e * valid).sum() / float(B)

    return 0.30 * _log_err(s1_g, s1_r) + 0.30 * _log_err(sl_g, sl_r) + 0.40 * _log_err(c4_g, c4_r)


def overlap_consistency_loss(h_a: torch.Tensor, h_b: torch.Tensor, dy: int, dx: int, halo: int = G.HALO) -> torch.Tensor:
    """L1 shift-consistency loss on the halo-cropped interior overlap between two shifted crops."""
    H, W = h_a.shape[-2], h_a.shape[-1]
    ya0, ya1 = max(0, dy), min(H, H + dy)
    xa0, xa1 = max(0, dx), min(W, W + dx)
    yb0, yb1 = max(0, -dy), min(H, H - dy)
    xb0, xb1 = max(0, -dx), min(W, W - dx)
    m = min(int(halo), max(16, (min(ya1 - ya0, xa1 - xa0) - 32) // 2))
    a = h_a[:, ya0 + m:ya1 - m, xa0 + m:xa1 - m]
    b = h_b[:, yb0 + m:yb1 - m, xb0 + m:xb1 - m]
    return (a - b).abs().mean()


def lake_flatness_loss(h_gen: torch.Tensor, lake_mask: torch.Tensor, lake_told: torch.Tensor) -> torch.Tensor:
    """Enforce flat lake surfaces strictly on 1-px-eroded WBM lake interiors (lake_mask > 0.90) when lake_told == 1.

    NEVER applied to rivers (WBM code 3) or shorelines. Penalizes local gradient & Laplacian inside pure lakes.
    """
    hg = h_gen.float()
    lk = (lake_mask.float() > 0.90).float()
    # 1-px morphological erosion via min-pool (-max_pool(-lk))
    eroded = -F.max_pool2d(-lk[:, None], kernel_size=3, stride=1, padding=1)[:, 0]
    lt = lake_told.float().view(-1, 1, 1) if lake_told.ndim == 1 else lake_told.float()
    active = eroded * (lt > 0.5).float()
    denom = active.sum()
    if float(denom.item()) < 8.0:
        return hg.new_zeros(())
    p = F.pad(hg[:, None], (1, 1, 1, 1), mode="replicate")[:, 0]
    gx = 0.5 * (p[:, 1:-1, 2:] - p[:, 1:-1, :-2])
    gy = 0.5 * (p[:, 2:, 1:-1] - p[:, :-2, 1:-1])
    lap = p[:, :-2, 1:-1] + p[:, 2:, 1:-1] + p[:, 1:-1, :-2] + p[:, 1:-1, 2:] - 4.0 * hg
    grad_mag = torch.sqrt(gx.pow(2) + gy.pow(2) + 1e-4)
    return ((grad_mag + 0.5 * lap.abs()) * active).sum() / denom.clamp(min=8.0)


def minpool_soft_sink_loss(h_gen: torch.Tensor, h_real: torch.Tensor, sc_eff: torch.Tensor,
                           sea_mask: torch.Tensor, is_karst: torch.Tensor | None = None,
                           sample_w: torch.Tensor | None = None, batch_denom: float | None = None) -> torch.Tensor:
    """Scale-normalized excess soft-sink across 2x/4x/8x macro thalweg min-pools on non-karst dry land.
    Drops k=1 so Nyquist rock peaks/karst towers/buttes are never damped, clamps sc_eff in [3, 12] so 1-2 m
    floodplains (Amazon/Mississippi) aren't flattened by 1/sc, applies per-sample taper weighting (sample_w / batch_denom) so noisy
    high-sigma samples never dominate low-sigma samples, and uses 3x3 tolerance at k=2 with exact 1x1 at k=(4,8)."""
    hg, hr = h_gen.float(), h_real.float().detach()
    sc = sc_eff.float().clamp(3.0, 12.0)
    land = (sea_mask.float() < 0.10).float()
    if is_karst is not None:
        land = land * (1.0 - is_karst.float().view(-1, 1, 1))
    sw = sample_w.float().reshape(-1) if sample_w is not None else None
    if sw is not None and sw.shape[0] != hg.shape[0]:
        raise ValueError(f"sample_w length {sw.shape[0]} != batch {hg.shape[0]}")
    denom_b = float(batch_denom) if (batch_denom is not None and batch_denom > 0.0) else float(max(hg.shape[0], 1))
    tot = hg.new_zeros(())
    for k in (2, 4, 8):
        g_k = -F.max_pool2d(-hg[:, None], kernel_size=k, stride=k)[:, 0]
        r_k = -F.max_pool2d(-hr[:, None], kernel_size=k, stride=k)[:, 0]
        l_k = -F.max_pool2d(-land[:, None], kernel_size=k, stride=k)[:, 0]
        s_k = F.avg_pool2d(sc[:, None], kernel_size=k, stride=k)[:, 0].clamp(3.0, 12.0)
        # 8-neighbor minimum via 3x3 min-pool with center masked out
        def _ss(x):
            p = F.pad(x[:, None], (1, 1, 1, 1), mode="replicate")[:, 0]
            nb = torch.stack([
                p[:, :-2, :-2], p[:, :-2, 1:-1], p[:, :-2, 2:],
                p[:, 1:-1, :-2],                 p[:, 1:-1, 2:],
                p[:, 2:, :-2],  p[:, 2:, 1:-1],  p[:, 2:, 2:],
            ], dim=0).amin(dim=0)
            return F.relu(nb - x)
        ss_g = _ss(g_k)
        ss_r = F.max_pool2d(_ss(r_k)[:, None], kernel_size=3, stride=1, padding=1)[:, 0] if k <= 2 else _ss(r_k)
        excess = F.relu(ss_g - ss_r) / s_k
        sl = slice(1, -1)
        m = l_k[:, sl, sl]
        if sw is not None:
            m_cnt = m.sum(dim=(1, 2))
            has_m = (m_cnt >= 16.0).float()
            per_b = (excess[:, sl, sl] * m).sum(dim=(1, 2)) / m_cnt.clamp(min=16.0) * has_m
            tot = tot + (per_b * sw).sum() / denom_b
        else:
            tot = tot + (excess[:, sl, sl] * m).sum() / m.sum().clamp(min=16.0)
    return tot / 3.0


def dem_ref_from_sc(sc: torch.Tensor, sea: torch.Tensor, fixed_ref_m: float = 0.0,
                    mult: float = 0.25, lo: float = 0.6, hi: float = 20.0) -> float | torch.Tensor:
    """Per-tile land-mean relief scale `ref_m` for DemGrad so low-relief basins and steep canyons both get 1-px supervision."""
    if float(fixed_ref_m) > 0.0:
        return float(fixed_ref_m)
    land = (sea.float() < 0.5).float()
    sc_m = (sc.float() * land).sum(dim=(1, 2)) / land.sum(dim=(1, 2)).clamp(min=1.0)
    return (sc_m * float(mult)).clamp(min=float(lo), max=float(hi))[:, None, None]


def two_bucket_flat_rms_loss(
    h_gen: torch.Tensor, h_true: torch.Tensor, sea_mask: torch.Tensor,
    dx_m: float, eps: float = 0.05,
    slope_mid_deg: float = 0.5, slope_max_deg: float = 2.0,
    mid_over_mult: float = 1.6, mid_weight: float = 0.85, min_cnt: float = 64.0,
    sample_w: torch.Tensor | None = None, batch_denom: float | None = None,
    patch_k: int = 7, min_den: float = 0.5, slope_sigma: float = 3.0,
    under_mult: float = 1.0, excess_margin: float = 0.0, excess_power: float = 1.0,
) -> torch.Tensor:
    """Masked local patch flat-floor 1-px Laplacian RMS matching across two gentle macro-slope bands
    (ZERO pixel-aligned lap_t selection bias!):
    - [0, slope_mid_deg): flat-floor protection (lifts under-textured plains when under_mult > 0).
    - [slope_mid_deg, slope_max_deg): `mid_over_mult` overshoot emphasis on local coastal benches/mesa tops.
    - Diffusion teachers pass `under_mult=0.0, excess_margin=0.05, excess_power=2.0` (one-sided C1-smooth
      squared excess respecting Law of Total Variance on `E[x_0 | x_t]`), while GAN students keep `(1.0, 0.0, 1.0)`.
    """
    hg, ht = h_gen.float(), h_true.float().detach()
    bs = hg.shape[0]
    sw = sample_w.float().reshape(-1) if sample_w is not None else None
    if sw is not None and sw.shape[0] != bs:
        raise ValueError(f"sample_w length {sw.shape[0]} != batch {bs}")
    denom_b = float(batch_denom) if (batch_denom is not None and batch_denom > 0.0) else float(max(bs, 1))
    with torch.no_grad():
        h_sm = ht if float(slope_sigma) <= 0.0 else G.gauss_t(ht, float(slope_sigma))
        gy_t = h_sm[:, 2:, 1:-1] - h_sm[:, :-2, 1:-1]
        gx_t = h_sm[:, 1:-1, 2:] - h_sm[:, 1:-1, :-2]
        sl_t = 0.5 * torch.hypot(gx_t, gy_t)
        land_in = (sea_mask[:, 1:-1, 1:-1] < 0.25).float()
        t_mid = float(dx_m) * math.tan(math.radians(slope_mid_deg))
        t_max = float(dx_m) * math.tan(math.radians(slope_max_deg))
        m05 = ((sl_t < t_mid).float() * land_in)[:, 15:-15, 15:-15]
        m20 = (((sl_t >= t_mid) & (sl_t < t_max)).float() * land_in)[:, 15:-15, 15:-15]
    lap_p = (hg[:, :-2, 1:-1] + hg[:, 2:, 1:-1] + hg[:, 1:-1, :-2] + hg[:, 1:-1, 2:] - 4.0 * hg[:, 1:-1, 1:-1])[:, 15:-15, 15:-15]
    lap_t = (ht[:, :-2, 1:-1] + ht[:, 2:, 1:-1] + ht[:, 1:-1, :-2] + ht[:, 1:-1, 2:] - 4.0 * ht[:, 1:-1, 1:-1])[:, 15:-15, 15:-15]
    lap_p2 = lap_p.pow(2)
    lap_t2 = lap_t.pow(2)
    pk = int(patch_k)
    pad = pk // 2
    md = float(min_den)
    den_min = max(md, 1e-4)

    def _bucket_err(m: torch.Tensor, over_mult: float) -> torch.Tensor:
        den = F.avg_pool2d(m[:, None], kernel_size=pk, stride=1, padding=pad)[:, 0]
        valid = ((m > 0.5).float() * (den >= md).float()) if md < 0.5 else (den >= md).float()
        v_cnt = valid.sum(dim=(1, 2))
        has = (v_cnt >= float(min_cnt)).float()
        w = has * sw if sw is not None else has
        den_c = den.clamp(min=den_min)
        rms_p = torch.sqrt(F.avg_pool2d((lap_p2 * m)[:, None], kernel_size=pk, stride=1, padding=pad)[:, 0] / den_c + 1e-8)
        rms_t = torch.sqrt(F.avg_pool2d((lap_t2 * m)[:, None], kernel_size=pk, stride=1, padding=pad)[:, 0] / den_c + 1e-8)
        diff = torch.log(rms_p + float(eps)) - torch.log(rms_t + float(eps))
        ex = F.relu(diff - float(excess_margin))
        err_over = float(over_mult) * (ex.pow(2) if float(excess_power) == 2.0 else ex)
        if float(under_mult) > 0.0:
            err_map = err_over + float(under_mult) * F.relu(-diff)
        else:
            err_map = err_over
        per = (err_map * valid).sum(dim=(1, 2)) / v_cnt.clamp(min=float(min_cnt))
        return (per * w).sum() / denom_b

    return _bucket_err(m05, 1.0) + float(mid_weight) * _bucket_err(m20, mid_over_mult)


def ocean_excess_roughness_loss(
    h_gen: torch.Tensor, h_true: torch.Tensor, sea_mask: torch.Tensor, sc_eff: torch.Tensor,
    hp_thresh: float = 8.0, lap_thresh: float = 12.0, sc_min: float = 5.0, err_cap: float = 4.0,
    flat_weight: float = 0.15, sample_w: torch.Tensor | None = None, batch_denom: float | None = None,
) -> torch.Tensor:
    """ReLU excess-roughness across ALL sea > 0.55 + flat_weight * flat-shelf matching.
    Forbids sharpening bathymetry ship-track scars anywhere in the sea without over-damping smooth bathymetry."""
    hg, ht = h_gen.float(), h_true.float().detach()
    bs = hg.shape[0]
    sw = sample_w.float().reshape(-1) if sample_w is not None else None
    if sw is not None and sw.shape[0] != bs:
        raise ValueError(f"sample_w length {sw.shape[0]} != batch {bs}")
    denom_b = float(batch_denom) if (batch_denom is not None and batch_denom > 0.0) else float(max(bs, 1))
    sea_m = (sea_mask[:, 1:-1, 1:-1] > 0.55).float()
    o_cnt = sea_m.sum(dim=(1, 2))
    has_o = (o_cnt >= 16.0).float()
    w_o = has_o * sw if sw is not None else has_o
    lap_p_o = hg[:, :-2, 1:-1] + hg[:, 2:, 1:-1] + hg[:, 1:-1, :-2] + hg[:, 1:-1, 2:] - 4.0 * hg[:, 1:-1, 1:-1]
    lap_t_o = ht[:, :-2, 1:-1] + ht[:, 2:, 1:-1] + ht[:, 1:-1, :-2] + ht[:, 1:-1, 2:] - 4.0 * ht[:, 1:-1, 1:-1]
    hp_p_o = (hg - G.gauss_t(hg, 1.0))[:, 1:-1, 1:-1]
    hp_t_o = (ht - G.gauss_t(ht, 1.0))[:, 1:-1, 1:-1]
    sc_oc = sc_eff.float()[:, 1:-1, 1:-1].clamp(min=float(sc_min))

    ex_hp = F.relu(hp_p_o.abs() - hp_t_o.abs()) / sc_oc
    ex_lap = F.relu(lap_p_o.abs() - lap_t_o.abs()) / sc_oc
    err_ex = (ex_hp.pow(2) + 0.15 * ex_lap.pow(2)).clamp(max=float(err_cap))
    l_oc_ex = ((err_ex * sea_m).sum(dim=(1, 2)) / o_cnt.clamp(min=16.0) * w_o).sum() / denom_b

    if float(flat_weight) <= 0.0:
        return l_oc_ex
    flat_oc = sea_m * (hp_t_o.abs() < float(hp_thresh)).float() * (lap_t_o.abs() < float(lap_thresh)).float()
    fo_cnt = flat_oc.sum(dim=(1, 2))
    has_fo = (fo_cnt >= 16.0).float()
    w_fo = has_fo * sw if sw is not None else has_fo
    err_fl = (((hp_p_o - hp_t_o) / sc_oc).pow(2) + 0.1 * ((lap_p_o - lap_t_o) / sc_oc).pow(2)).clamp(max=float(err_cap))
    l_oc_fl = ((err_fl * flat_oc).sum(dim=(1, 2)) / fo_cnt.clamp(min=16.0) * w_fo).sum() / denom_b
    return l_oc_ex + float(flat_weight) * l_oc_fl


def sample_split_sigma(
    bs: int, n_fine: int, p_mean: float, p_std: float,
    smin: float, smax: float, split_sig: float,
    dev: torch.device, gpu_gen: torch.Generator,
) -> torch.Tensor:
    """Static-shape split-precision sigma sampler on GPU (ZERO pile-up spike at split_sig):
    [:n_fine] log-uniform on [smin, split_sig) (strict FP32);
    [n_fine:] exact truncated EDM lognormal on [split_sig, smax] (bf16)."""
    u_lo = torch.rand(n_fine, device=dev, generator=gpu_gen)
    sig_lo = torch.exp(math.log(smin) + u_lo * (math.log(split_sig) - math.log(smin)))
    z_lo = (math.log(split_sig) - p_mean) / p_std
    z_hi = (math.log(smax) - p_mean) / p_std
    cdf_lo = 0.5 * (1.0 + math.erf(z_lo / math.sqrt(2.0)))
    cdf_hi = 0.5 * (1.0 + math.erf(z_hi / math.sqrt(2.0)))
    u_hi = cdf_lo + (cdf_hi - cdf_lo) * torch.rand(bs - n_fine, device=dev, generator=gpu_gen).clamp(1e-6, 1.0 - 1e-6)
    z_draw = math.sqrt(2.0) * torch.erfinv((2.0 * u_hi - 1.0).clamp(-1.0 + 1e-6, 1.0 - 1e-6))
    sig_hi = torch.exp(p_mean + p_std * z_draw).clamp(split_sig, smax)
    return torch.cat([sig_lo, sig_hi], dim=0)


def selftest():
    import g2_net as N

    torch.manual_seed(0)
    net = N.build_g2_net(N.default_arch_meta(dry_run=True))
    unc = PerChannelUncertainty(G.OUT_CH)
    opt = build_g2_optimizer(net, unc, adam_lr=2e-4, wd=0.0)

    B = 4
    y = torch.randn(B, G.OUT_CH, 128, 128)
    csp = torch.randn(B, G.COND_SP_CH, 128, 128)
    cv = torch.randn(B, G.COND_DIM)
    sig = torch.tensor([0.5, 1.5, 4.0, 12.0])
    pred, feats = N.denoise_g2(net, y + sig.view(B, 1, 1, 1) * torch.randn_like(y), sig, csp, cv, return_feats=True)
    uw = unc(sig)
    per_ch = (pred - y).pow(2).mean(dim=(2, 3))
    loss = (per_ch / torch.exp(uw) + uw).mean()
    opt.zero_grad()
    loss.backward()
    opt.step()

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
    sea = torch.zeros(B, 256, 256)
    phys = (
        spectral_6band_loss(hg, hr, sea)
        + nyquist_sharpness_loss(hg, hr, sea)
        + overlap_consistency_loss(hg, hg.detach(), 16, 16)
        + sum(o.mean() for o in dem_disc(dem_disc.dem_features(hg, sea))) * 0.01
    )
    phys.backward()
    assert hg.grad is not None and torch.isfinite(hg.grad).all()
    print(f"g2_optim selftest OK | groups={len(opt.param_groups)} | loss={loss.item():.4f} | r3gan={dl.item():.4f} | phys={phys.item():.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    if ap.parse_args().selftest:
        selftest()
