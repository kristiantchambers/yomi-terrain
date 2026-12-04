#!/usr/bin/env python3
"""Shared Stage F (Tier B) Phase B helpers:
  - 2-scale spectral-normed log-compressed DEM derivative discriminator (`DemGradDiscHead`) + R3GAN losses
  - Frozen upstream on-policy coarse synthesizers for unpaired Phase B cascade alignment:
      * `G2 v2` (1-step 960 m -> 240 m) -> synthetic `s240` (64x64 @ 240 m) for `lv30 v3`
      * `lv30 v3` (1-step 240 m -> 30 m) -> synthetic `c30` (96x96 @ 30 m) for `lv75 v3`
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

HERE = Path(__file__).resolve().parent
REPO = HERE.parent


def _gauss_2d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0.0:
        return x
    r = max(1, int(math.ceil(3.0 * sigma)))
    k = torch.arange(-r, r + 1, device=x.device, dtype=torch.float32)
    w = torch.exp(-0.5 * (k / sigma) ** 2)
    w = w / w.sum()
    x4 = x[:, None] if x.ndim == 3 else x
    c = x4.shape[1]
    wx = w.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    wy = w.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    out = F.conv2d(F.pad(x4, (r, r, 0, 0), mode="reflect"), wx, groups=c)
    out = F.conv2d(F.pad(out, (0, 0, r, r), mode="reflect"), wy, groups=c)
    return out[:, 0] if x.ndim == 3 else out


class DemGradDiscHead(nn.Module):
    """3-scale spectral-normed patch discriminator on log-compressed DEM derivatives (unpaired-safe!).
    Includes a full-resolution stride-1 pixel head (`head_px`) so 1-pixel rock edges, pebble grit, and
    cliff crests are directly supervised instead of being blurred away by 4x strided downsampling."""

    def __init__(self, hidden: int = 64, ref_m: float = 5.0):
        super().__init__()
        self.ref_m = float(ref_m)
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

    def dem_features(self, h: torch.Tensor, scale_ref: float | torch.Tensor | None = None) -> torch.Tensor:
        """Compute 6-ch scale-normalized DEM derivative features [B, 6, H, W] from height map [B, H, W]."""
        hf = h.float()
        if scale_ref is None:
            ref = self.ref_m
        elif torch.is_tensor(scale_ref):
            ref = scale_ref.float().view(-1, 1, 1).clamp(min=0.03)
        else:
            ref = max(float(scale_ref), 0.03)
        hp = hf - _gauss_2d(hf, 4.0)
        p = F.pad(hf[:, None], (1, 1, 1, 1), mode="replicate")[:, 0]
        gx = 0.5 * (p[:, 1:-1, 2:] - p[:, 1:-1, :-2])
        gy = 0.5 * (p[:, 2:, 1:-1] - p[:, :-2, 1:-1])
        lap = p[:, :-2, 1:-1] + p[:, 2:, 1:-1] + p[:, 1:-1, :-2] + p[:, 1:-1, 2:] - 4.0 * hf
        sl = torch.sqrt(gx * gx + gy * gy + 1e-6)
        r_sl = ref * 0.4
        return torch.stack([
            torch.arcsinh(hp / ref),
            torch.arcsinh(gx / ref),
            torch.arcsinh(gy / ref),
            torch.arcsinh(lap / ref),
            torch.log1p(sl / r_sl),
            torch.log1p(lap.abs() / r_sl),
        ], dim=1)

    def forward(self, feats_6ch: torch.Tensor) -> list[torch.Tensor]:
        h_px = self.px_stem(feats_6ch.float())
        h_fine = self.stem(feats_6ch.float())
        h_coarse = self.down(h_fine)
        return [self.head_px(h_px), self.head_fine(h_fine), self.head_coarse(h_coarse)]


def _laplacian(x: torch.Tensor, sl: slice = slice(8, -8)) -> torch.Tensor:
    p = F.pad(x[:, None], (1, 1, 1, 1), mode="replicate")[:, 0]
    return (p[:, :-2, 1:-1] + p[:, 2:, 1:-1] + p[:, 1:-1, :-2] + p[:, 1:-1, 2:] - 4.0 * x)[:, sl, sl]


def _macro_slope2(h: torch.Tensor, dx: float | torch.Tensor, sigma: float = 4.0) -> torch.Tensor:
    hs = _gauss_2d(h, float(sigma))
    ps = F.pad(hs[:, None], (1, 1, 1, 1), mode="replicate")[:, 0]
    dx_v = dx.to(h.device, dtype=torch.float32).view(-1, 1, 1) if torch.is_tensor(dx) else float(dx)
    gx = 0.5 * (ps[:, 1:-1, 2:] - ps[:, 1:-1, :-2]) / dx_v
    gy = 0.5 * (ps[:, 2:, 1:-1] - ps[:, :-2, 1:-1]) / dx_v
    return gx * gx + gy * gy


def pixel_sharpness_loss(h_gen: torch.Tensor, h_real: torch.Tensor,
                         scale_ref: float | torch.Tensor = 1.0,
                         deficit_mult: float = 1.8,
                         dx: float | torch.Tensor = 0.0, min_deg: float = 0.0,
                         unpaired: bool = False,
                         overshoot_mult: float = 1.0,
                         slope_sigma: float = 4.0) -> torch.Tensor:
    """Scale-invariant 1-pixel edge, fine-octave, and sharp crest-peak matching (unpaired-safe!).
    When `min_deg > 0`, restricts sharpness strictly to macro slopes >= `min_deg` (using `dx` m pixel
    spacing — scalar or [B] tensor — smoothed at `slope_sigma` cells) so flat ground stays solely under `flat_quietness_loss`."""
    hg = h_gen.float()
    hr = h_real.float().detach()
    B = hg.shape[0]
    if torch.is_tensor(scale_ref):
        eps = scale_ref.to(hg.device, dtype=torch.float32).view(-1).clamp(min=0.02) * 0.15
    else:
        eps = max(float(scale_ref), 0.02) * 0.15

    sl = slice(8, -8)
    f1_g = (hg - _gauss_2d(hg, 1.0))[:, sl, sl]
    f1_r = (hr - _gauss_2d(hr, 1.0))[:, sl, sl]
    lg = _laplacian(hg, sl)
    lr = _laplacian(hr, sl)

    if float(min_deg) > 0.0:
        if torch.is_tensor(dx):
            if bool((dx <= 0.0).any()):
                raise ValueError("dx tensor must be strictly > 0 when min_deg > 0")
        elif float(dx) <= 0.0:
            raise ValueError(f"dx must be > 0 when min_deg > 0 (got dx={dx})")
        with torch.no_grad():
            tan_min2 = math.tan(math.radians(float(min_deg))) ** 2
            st_r = (_macro_slope2(hr, dx, sigma=slope_sigma)[:, sl, sl] >= tan_min2).float()
            cnt_r = st_r.sum(dim=(1, 2))
            if unpaired:
                st_g = (_macro_slope2(hg.detach(), dx, sigma=slope_sigma)[:, sl, sl] >= tan_min2).float()
                cnt_g = st_g.sum(dim=(1, 2))
                valid = (cnt_r >= 128.0) & (cnt_g >= 128.0)
            else:
                st_g, cnt_g = st_r, cnt_r
                valid = cnt_r >= 128.0
        if not bool(valid.any()):
            return torch.zeros((), device=hg.device, dtype=torch.float32)
        dg = cnt_g.clamp(min=1.0)
        dr = cnt_r.clamp(min=1.0)
        s1_g = torch.sqrt((f1_g * f1_g * st_g).sum(dim=(1, 2)) / dg + 1e-8)
        s1_r = torch.sqrt((f1_r * f1_r * st_r).sum(dim=(1, 2)) / dr + 1e-8)
        sl_g = torch.sqrt((lg * lg * st_g).sum(dim=(1, 2)) / dg + 1e-8)
        sl_r = torch.sqrt((lr * lr * st_r).sum(dim=(1, 2)) / dr + 1e-8)
        c4_g = ((lg.abs().pow(4) * st_g).sum(dim=(1, 2)) / dg + 1e-10).pow(0.25)
        c4_r = ((lr.abs().pow(4) * st_r).sum(dim=(1, 2)) / dr + 1e-10).pow(0.25)
        v = valid.float()
    else:
        s1_g = torch.sqrt((f1_g * f1_g).mean(dim=(1, 2)) + 1e-8)
        s1_r = torch.sqrt((f1_r * f1_r).mean(dim=(1, 2)) + 1e-8)
        sl_g = torch.sqrt((lg * lg).mean(dim=(1, 2)) + 1e-8)
        sl_r = torch.sqrt((lr * lr).mean(dim=(1, 2)) + 1e-8)
        c4_g = (lg.abs().pow(4).mean(dim=(1, 2)) + 1e-10).pow(0.25)
        c4_r = (lr.abs().pow(4).mean(dim=(1, 2)) + 1e-10).pow(0.25)
        v = torch.ones((B,), device=hg.device, dtype=torch.float32)

    denom = v.sum().clamp(min=1.0)

    def _asym_log(g_val, r_val):
        d = torch.log(g_val + eps) - torch.log(r_val + eps)
        err = torch.where(d < 0.0, float(deficit_mult) * (-d), float(overshoot_mult) * d)
        return (err * v).sum() / denom

    return 0.35 * _asym_log(s1_g, s1_r) + 0.40 * _asym_log(sl_g, sl_r) + 0.25 * _asym_log(c4_g, c4_r)


def flat_quietness_loss(h_gen: torch.Tensor, h_real: torch.Tensor,
                        dx: float | torch.Tensor = 30.0, max_deg: float = 3.0,
                        eps: float | torch.Tensor = 0.03,
                        unpaired: bool = False, overshoot_mult: float = 1.0,
                        min_deg: float = 0.0, local_w: float = 0.5) -> torch.Tensor:
    """Strictly [min_deg, max_deg) macro-slope masked 1-pixel Laplacian RMS matching (zero cliff dulling).
    Supports scalar or per-sample [B] tensor `dx` and `eps`. Normalizes by valid flat tile count
    (`valid.sum()`) and adds an 8x8-block localized hotspot term (`local_w`) so noisy flat pockets
    cannot hide inside tile-wide averages."""
    hg = h_gen.float()
    hr = h_real.float().detach()
    sl = slice(8, -8)
    eps_1d = eps.to(hg.device, dtype=torch.float32).view(-1) if torch.is_tensor(eps) else float(eps)
    eps_3d = eps_1d.view(-1, 1, 1) if torch.is_tensor(eps_1d) else eps_1d

    with torch.no_grad():
        tan_max2 = math.tan(math.radians(float(max_deg))) ** 2
        tan_min2 = math.tan(math.radians(float(min_deg))) ** 2 if float(min_deg) > 0.0 else 0.0

        def _flat_mask(h):
            sl2 = _macro_slope2(h, dx)
            if tan_min2 > 0.0:
                fl = ((sl2 >= tan_min2) & (sl2 < tan_max2))[:, sl, sl].float()
            else:
                fl = (sl2 < tan_max2)[:, sl, sl].float()
            return fl, fl.sum(dim=(1, 2))

        fl_r, cnt_r = _flat_mask(hr)
        if unpaired:
            fl_g, cnt_g = _flat_mask(hg.detach())
            valid = (cnt_r >= 128.0) & (cnt_g >= 128.0)
        else:
            fl_g, cnt_g = fl_r, cnt_r
            valid = cnt_r >= 128.0

    if not bool(valid.any()):
        return torch.zeros((), device=hg.device, dtype=torch.float32)

    lg = _laplacian(hg, sl)
    lr = _laplacian(hr, sl)
    rms_g = torch.sqrt((lg * lg * fl_g).sum(dim=(1, 2)) / cnt_g.clamp(min=1.0) + 1e-8)
    rms_r = torch.sqrt((lr * lr * fl_r).sum(dim=(1, 2)) / cnt_r.clamp(min=1.0) + 1e-8)
    d = torch.log(rms_g + eps_1d) - torch.log(rms_r + eps_1d)
    err = torch.where(d > 0.0, float(overshoot_mult) * d, -d)
    v = valid.float()
    loss_glob = (err * v).sum() / v.sum().clamp(min=1.0)

    if float(local_w) <= 0.0:
        return loss_glob

    blk_cov_g = F.avg_pool2d(fl_g[:, None], 8, 8)[:, 0]
    blk_cov_r = F.avg_pool2d(fl_r[:, None], 8, 8)[:, 0]
    blk_rms_g = torch.sqrt(F.avg_pool2d((lg * lg * fl_g)[:, None], 8, 8)[:, 0] / blk_cov_g.clamp(min=1e-4) + 1e-8)
    blk_rms_r = torch.sqrt(F.avg_pool2d((lr * lr * fl_r)[:, None], 8, 8)[:, 0] / blk_cov_r.clamp(min=1e-4) + 1e-8)

    loss_loc = torch.zeros((), device=hg.device, dtype=torch.float32)
    if unpaired:
        bm_g = (blk_cov_g >= 0.5).float()
        bm_r = (blk_cov_r >= 0.5).float()
        bc_g = bm_g.sum(dim=(1, 2))
        bc_r = bm_r.sum(dim=(1, 2))
        bvalid = valid & (bc_g >= 2.0) & (bc_r >= 2.0)
        if bool(bvalid.any()):
            hot_g = ((blk_rms_g.pow(4) * bm_g).sum(dim=(1, 2)) / bc_g.clamp(min=1.0) + 1e-10).pow(0.25)
            hot_r = ((blk_rms_r.pow(4) * bm_r).sum(dim=(1, 2)) / bc_r.clamp(min=1.0) + 1e-10).pow(0.25)
            bd = torch.log(hot_g + eps_1d) - torch.log(hot_r + eps_1d)
            berr = torch.where(bd > 0.0, float(overshoot_mult) * bd, -bd)
            bv = bvalid.float()
            loss_loc = (berr * bv).sum() / bv.sum().clamp(min=1.0)
    else:
        bmask = (blk_cov_r >= 0.5).float()
        bcnt = bmask.sum(dim=(1, 2))
        bvalid = valid & (bcnt >= 2.0)
        if bool(bvalid.any()):
            bd = torch.log(blk_rms_g + eps_3d) - torch.log(blk_rms_r + eps_3d)
            berr = torch.where(bd > 0.0, float(overshoot_mult) * bd, -bd)
            err_loc = ((berr.pow(4) * bmask).sum(dim=(1, 2)) / bcnt.clamp(min=1.0) + 1e-10).pow(0.25)
            bv = bvalid.float()
            loss_loc = (err_loc * bv).sum() / bv.sum().clamp(min=1.0)

    return loss_glob + float(local_w) * loss_loc


def r3gan_d_loss(disc_fn, feats_r: torch.Tensor, feats_f: torch.Tensor,
                 gamma_r12: float = 0.5, eps_std: float = 0.05) -> torch.Tensor:
    lr_list = disc_fn(feats_r)
    lf_list = disc_fn(feats_f)
    loss_rel = sum(F.softplus(-(lr - lf)).mean() for lr, lf in zip(lr_list, lf_list)) / len(lr_list)
    if gamma_r12 <= 0.0:
        return loss_rel
    lr_p = disc_fn(feats_r + torch.randn_like(feats_r) * eps_std)
    lf_p = disc_fn(feats_f + torch.randn_like(feats_f) * eps_std)
    r12 = sum(
        ((a - b).pow(2).mean() + (c - d).pow(2).mean())
        for a, b, c, d in zip(lr_p, lr_list, lf_p, lf_list)
    ) / (2.0 * len(lr_list) * (eps_std ** 2))
    return loss_rel + 0.5 * float(gamma_r12) * r12


def r3gan_g_loss(lr_list: list[torch.Tensor], lf_list: list[torch.Tensor]) -> torch.Tensor:
    return sum(F.softplus(-(lf - lr.detach())).mean() for lr, lf in zip(lr_list, lf_list)) / len(lr_list)


def load_frozen_g2(ckpt_path: str | Path, dev: torch.device, guide_ckpt: str | Path | None = None,
                   compile_for_multistep: bool = False):
    """Load frozen Stage G2 checkpoint (1/2-step student OR baked multi-step teacher + optional guide net)
    for lv30 on-policy Phase B synthesis."""
    sg_dir = str(REPO / "stage_g")
    if sg_dir not in sys.path:
        sys.path.insert(0, sg_dir)
    import g2_net as N2
    net, info = N2.load_g2_from_ckpt(Path(ckpt_path), dev)
    net.eval().requires_grad_(False)
    guide_net = None
    if guide_ckpt and Path(guide_ckpt).is_file():
        guide_net, _ = N2.load_g2_from_ckpt(Path(guide_ckpt), dev)
        guide_net.eval().requires_grad_(False)
    if compile_for_multistep and dev.type == "cuda":
        net = net.to(memory_format=torch.channels_last)
        net = torch.compile(net, dynamic=True)
        if guide_net is not None:
            guide_net = guide_net.to(memory_format=torch.channels_last)
            guide_net = torch.compile(guide_net, dynamic=True)
    meta = dict(info["meta"])
    if guide_net is not None:
        meta["_guide_net"] = guide_net
    return net, meta, N2.extract_scale_meta(info["meta"])


def _reflect_pad_any(x4: torch.Tensor, pad: int) -> torch.Tensor:
    """Iterative reflect-pad supporting pad >= input spatial size cleanly without PyTorch reflect limit."""
    rem = int(pad)
    while rem > 0:
        step = min(rem, int(x4.shape[-1]) - 1, int(x4.shape[-2]) - 1)
        x4 = F.pad(x4, (step, step, step, step), mode="reflect")
        rem -= step
    return x4


@torch.no_grad()
def synthesize_g2_s240_gpu(g2_net, g2_meta: dict, g2_scale: dict, s240: torch.Tensor,
                           gen: torch.Generator, amp: bool = True,
                           steps: int = 0, guide: float = 1.0, guide_net=None,
                           fam_oh: torch.Tensor | None = None,
                           use_drain: bool = True) -> torch.Tensor:
    """Coarsen s240 [B, 64, 64] @ 240 m -> 16x16 @ 960 m -> reflect-pad 80x80 -> G2 (1/2-step or multi-step baked teacher) -> center crop [64, 64].
    Passes real D8 960 m drainage (`use_drain=True`) and 19-family one-hot+told conditioning (`fam_oh` [B, 20]) when provided."""
    sg_dir = str(REPO / "stage_g")
    if sg_dir not in sys.path:
        sys.path.insert(0, sg_dir)
    from concurrent.futures import ThreadPoolExecutor
    import geometry as G
    import g2_net as N2

    dev = s240.device
    B = s240.shape[0]
    c960_16 = F.avg_pool2d(s240[:, None].float(), 4, 4)[:, 0]              # [B, 16, 16] @ 960 m
    c960_80 = _reflect_pad_any(c960_16[:, None], 32)[:, 0]                 # [B, 80, 80] @ 960 m
    sk_pad = G.up_plan_t(c960_80)                                          # [B, 320, 320] @ 240 m
    sc_pad, hp_pad = G.compute_scale_t(sk_pad, g2_scale, blur_s=0.0)
    # Smoothed flat-water coastal ocean mask matching stage_g/pack_data.py (sea-level [-2, 0.5] m flat water only; NEVER marks dry sub-sea basins like Death Valley as ocean!)
    s_flat_sea = ((s240 >= -2.0) & (s240 <= 0.5) & ((s240.float() - G.gauss_t(s240.float(), 1.0)).abs() < 1.5)).float()
    sea_16 = (F.avg_pool2d(s_flat_sea[:, None], 4, 4) >= 0.5).float()
    sea_80 = _reflect_pad_any(sea_16, 32)
    oc_pad = G.gauss_t(
        F.interpolate(sea_80, scale_factor=G.COARSE_FACTOR, mode="bilinear", align_corners=False), 1.5
    )[:, 0].clamp(0.0, 1.0)
    zeros = torch.zeros_like(sk_pad)
    if use_drain:
        c80_np = c960_80.detach().cpu().numpy()
        if B > 1:
            with ThreadPoolExecutor(max_workers=min(B, 8)) as ex:
                dr80_np = np.stack(list(ex.map(G.log_area960, [c80_np[j] for j in range(B)])), axis=0)
        else:
            dr80_np = G.log_area960(c80_np[0])[None]
        dr80_t = torch.from_numpy(dr80_np).to(dev, non_blocking=True)
        dr_pad = F.interpolate(dr80_t[:, None], scale_factor=G.COARSE_FACTOR, mode="bilinear", align_corners=False)[:, 0]
        keep_dr = 1.0
    else:
        dr_pad = zeros
        keep_dr = 0.0
    cin = int(g2_meta.get("spatial_in", G.SPATIAL_IN))
    if cin == 10:
        csp_pad = G.build_cond_sp_t(
            sk_pad, hp_pad, sc_pad, dr_pad, oc_pad,
            blur_s=0.0, keep_hp=1.0, keep_dr=keep_dr, keep_all=1.0,
            lake_mask=zeros, keep_lake=0.0,
        )
    else:
        u_plan = torch.arcsinh(sk_pad / G.H0) / 3.0
        plan_hp = (hp_pad / G.HP_DIV).clamp(-30.0, 30.0)
        log_sc = (torch.log(sc_pad.clamp(min=1e-4)) / 3.0).clamp(-4.0, 4.0)
        kd_plane = torch.full_like(sk_pad, keep_dr)
        csp_pad = torch.stack([u_plan, plan_hp, log_sc, dr_pad * keep_dr, kd_plane, zeros, oc_pad], dim=1)

    sl = slice(G.PAD_MARGIN, G.PAD_MARGIN + G.WIN)
    csp = csp_pad[:, :, sl, sl].contiguous()
    sk_w = sk_pad[:, sl, sl]
    sc_w = sc_pad[:, sl, sl]
    cv = torch.zeros((B, int(g2_meta.get("cond_dim", G.COND_DIM))), device=dev, dtype=torch.float32)
    if cin == 10:
        # G2 v2/v3: source_is_lidar=1.0, source_told=1.0 (sharp bare-earth LiDAR target style)
        cv[:, 0] = 1.0
        cv[:, 1] = 1.0
    if fam_oh is not None and cv.shape[1] >= 22:
        cv[:, 2:22] = fam_oh.to(dev, dtype=torch.float32)

    z = torch.randn((B, 1, G.WIN, G.WIN), generator=gen).to(dev, non_blocking=True)
    n_steps = int(steps) if int(steps) > 0 else int(g2_meta.get("student_steps", 1))
    gnet = guide_net if guide_net is not None else g2_meta.get("_guide_net", None)
    if n_steps > 2:
        y = N2.sample_g2(
            g2_net, csp, cv, steps=n_steps, noise=z,
            guide=float(guide), guide_net=gnet, amp=amp,
        ).float()
    else:
        s_max = torch.full((B,), N2.SMAX, device=dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
            y = N2.denoise_g2(g2_net, z * N2.SMAX, s_max, csp, cv).float()
        if n_steps >= 2:
            smid = float(g2_meta.get("sigma_mid", g2_meta.get("mid_sigma", N2.SIGMA_MID_2STEP)))
            z2 = torch.randn((B, 1, G.WIN, G.WIN), generator=gen).to(dev, non_blocking=True)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda" and smid >= 0.25):
                y = N2.denoise_g2(g2_net, y + z2 * smid, torch.full((B,), smid, device=dev), csp, cv).float()
    h240 = G.decode_target_t(y, sk_w, sc_w, g2_scale)                      # [B, 256, 256] @ 240 m
    s240_syn = h240[:, 96:160, 96:160]                                     # exact [B, 64, 64] center!
    # Anchor tile mean to real s240 so global elevation offset stays exact
    s240_syn = s240_syn + (s240.mean((-2, -1), keepdim=True) - s240_syn.mean((-2, -1), keepdim=True))
    return s240_syn.contiguous()


def load_frozen_lv30(ckpt_path: str | Path, meta_path: str | Path | None, dev: torch.device):
    """Load frozen Stage F lv30 v3 1-step/2-step student for lv75 on-policy Phase B synthesis."""
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import level_net as LN

    cp = Path(ckpt_path)
    mp = Path(meta_path) if meta_path else (cp.parent / "meta.json")
    sd_raw = torch.load(cp, map_location="cpu", weights_only=False)
    if isinstance(sd_raw, dict) and "meta" in sd_raw and not mp.is_file():
        meta = sd_raw["meta"]
    else:
        meta = json.loads(mp.read_text())
    if not bool(meta.get("distilled", False)):
        raise ValueError(f"load_frozen_lv30 requires a distilled 1/2-step student checkpoint, got non-distilled meta from {cp}")
    sd = sd_raw
    if isinstance(sd_raw, dict):
        for k in ("ema", "net", "state_dict"):
            if k in sd_raw and isinstance(sd_raw[k], dict):
                sd = sd_raw[k].get("0.05", sd_raw[k]) if k == "ema" and "0.05" in sd_raw[k] else sd_raw[k]
                break
    sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
    attn_levels = tuple(meta["attn_levels"]) if meta.get("attn_levels") is not None else None
    sp_slice = tuple(meta["sp_slice"]) if meta.get("sp_slice") is not None else None
    net = LN.LevelUNet(
        cin=int(meta["spatial_in"]), cond_dim=int(meta["cond_dim"]),
        ch=tuple(meta["ch"]), blocks=tuple(meta["blocks"]), td=int(meta["td"]),
        attn=bool(meta["attn"]), attn_levels=attn_levels, sp_slice=sp_slice,
    ).to(dev)
    net.load_state_dict(sd, strict=True)
    net.eval().requires_grad_(False)
    return net, meta


@torch.no_grad()
def synthesize_lv30_c30_gpu(lv30_net, lv30_meta: dict, c30: torch.Tensor,
                            gen: torch.Generator, amp: bool = True,
                            c_mean: torch.Tensor | None = None,
                            fam_oh: torch.Tensor | None = None) -> torch.Tensor:
    """Coarsen c30 [B, 96, 96] @ 30 m -> 12x12 @ 240 m -> reflect-pad 64x64 -> lv30 student 256x256 -> center crop [96, 96].
    Pass true elevation `c_mean` (m above sea level) whenever `c30` is pre-centered so water_coast_mask_t never floods inland tiles."""
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import level_net as LN
    import lv30_inputs as I30

    dev = c30.device
    B = c30.shape[0]
    c30_m = c30.mean((-2, -1), keepdim=True)
    elev_m = (c_mean.to(dev, dtype=torch.float32).view(B, 1, 1) if c_mean is not None else c30_m)
    c240_12 = F.avg_pool2d((c30 - c30_m)[:, None].float(), 8, 8)[:, 0]             # [B, 12, 12] @ 240 m
    s240_64 = _reflect_pad_any(c240_12[:, None], 26)[:, 0]                         # [B, 64, 64] @ 240 m
    sk512 = I30.up240_t(s240_64)
    hp_c = float(lv30_meta.get("hp_cells", I30.HP_CELLS))
    bd_c = float(lv30_meta.get("band_cells", I30.BAND_CELLS))
    sf_c = float(lv30_meta.get("s_floor", I30.S_FLOOR))
    hp512 = sk512 - I30.gauss_t(sk512, hp_c)
    sc512 = float(lv30_meta["a0"]) * torch.sqrt(
        I30.gauss_t(hp512 ** 2, bd_c).clamp(min=sf_c ** 2)
    ) ** float(lv30_meta["beta"])
    sl = slice(I30.I0, I30.I0 + I30.WIN)
    sk_w, hp_w, sc_w = sk512[:, sl, sl], hp512[:, sl, sl], sc512[:, sl, sl]
    skel0 = (sk_w - sk_w.mean((-2, -1), keepdim=True)) / float(lv30_meta["skel_div"])
    skel_hp = (hp_w / float(lv30_meta["hp_div"])).clamp(-30.0, 30.0)
    lsc = (torch.log(sc_w) / 3.0).clamp(-4.0, 4.0)
    zeros = torch.zeros_like(skel0)
    wc = I30.water_coast_mask_t(s240_64 + elev_m)
    sp_planes = [skel0, skel_hp, lsc, zeros, zeros, zeros, wc]
    if lv30_meta.get("mesa_env", False) or (int(lv30_meta.get("spatial_in", 8)) == 10 and not lv30_meta.get("hybrid_hydro", False)):
        cap_d, flr_d = I30.morph_envelope_t(s240_64, sk_w, hp_div=float(lv30_meta.get("hp_div", I30.HP_DIV)))
        sp_planes.extend([cap_d, flr_d])
    elif lv30_meta.get("hybrid_hydro", False) or int(lv30_meta.get("spatial_in", 8)) >= 11:
        from concurrent.futures import ThreadPoolExecutor
        import hybrid_hydro as HH
        s_abs_np = (s240_64 + elev_m).detach().cpu().numpy()
        fam_names = [""] * B
        if fam_oh is not None and fam_oh.shape[1] >= 20:
            fo_np = fam_oh[:, :20].detach().cpu().numpy()
            for j in range(B):
                if float(fo_np[j, 19]) > 0.5:
                    fi = int(np.argmax(fo_np[j, :19]))
                    if float(fo_np[j, fi]) > 0.5:
                        fam_names[j] = I30.FAMILIES[fi]

        def _hy_res(j):
            _, pr_j, _ = HH.compute_physics_prior_res_30(
                s_abs_np[j], family=fam_names[j], seed=42 + j, return_full=False, prior_mode="v1",
            )
            return pr_j

        if B > 1:
            with ThreadPoolExecutor(max_workers=min(B, 8)) as ex:
                pr_np = np.stack(list(ex.map(_hy_res, range(B))), axis=0)
        else:
            pr_np = _hy_res(0)[None]
        pr_t = torch.from_numpy(pr_np).to(dev, non_blocking=True)
        phys_norm = (pr_t / (sc_w * float(lv30_meta["y_scale"]))).clamp(-6.0, 6.0)
        # Keep river_sdf=0, hydro_told=0 cleanly (reflect-padded s240_64 mirrors watersheds)
        sp_planes.extend([phys_norm, zeros, zeros])
    csp = torch.nan_to_num(torch.stack(sp_planes, dim=1), nan=0.0)
    cv = torch.zeros((B, int(lv30_meta["cond_dim"])), device=dev, dtype=torch.float32)
    if fam_oh is not None and fam_oh.shape[1] >= 20 and cv.shape[1] >= 26:
        cv[:, 6:26] = fam_oh[:, :20].to(dev, dtype=torch.float32)
    # Request sharp bare-earth LiDAR style (is_lidar=1, is_lidar_told=1)
    cv[:, 26] = 1.0
    cv[:, 27] = 1.0

    z = torch.randn((B, 1, I30.WIN, I30.WIN), generator=gen).to(dev, non_blocking=True)
    s_max = torch.full((B,), LN.SMAX, device=dev)
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
        y = LN.denoise(lv30_net, z * LN.SMAX, s_max, csp, cv).float()
    if int(lv30_meta.get("student_steps", 1)) >= 2:
        smid = float(lv30_meta.get("mid_sigma", 1.8))
        z2 = torch.randn((B, 1, I30.WIN, I30.WIN), generator=gen).to(dev, non_blocking=True)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda" and smid >= 0.25):
            y = LN.denoise(lv30_net, y + z2 * smid, torch.full((B,), smid, device=dev), csp, cv).float()
    y = y[:, 0]
    g30 = sk_w + y * sc_w * float(lv30_meta["y_scale"])                             # [B, 256, 256] @ 30 m
    c30_syn = g30[:, 80:176, 80:176]                                                # exact [B, 96, 96] center!
    c30_syn = c30_syn + (c30_m - c30_syn.mean((-2, -1), keepdim=True))
    return c30_syn.contiguous()


def load_frozen_lv75(ckpt_path: str | Path, meta_path: str | Path | None, dev: torch.device):
    """Load frozen Stage F lv75 1-step student for Walkable (7.5m -> 2m) on-policy Phase B synthesis."""
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import level_net as LN

    cp = Path(ckpt_path)
    mp = Path(meta_path) if meta_path else (cp.parent / "meta.json")
    sd_raw = torch.load(cp, map_location="cpu", weights_only=False)
    if isinstance(sd_raw, dict) and "meta" in sd_raw and not mp.is_file():
        meta = sd_raw["meta"]
    else:
        meta = json.loads(mp.read_text())
    if not bool(meta.get("distilled", False)):
        raise ValueError(f"load_frozen_lv75 requires a distilled 1/2-step student checkpoint, got non-distilled meta from {cp}")
    sd = sd_raw
    if isinstance(sd_raw, dict):
        for k in ("ema", "net", "state_dict"):
            if k in sd_raw and isinstance(sd_raw[k], dict):
                sd = sd_raw[k].get("0.05", sd_raw[k]) if k == "ema" and "0.05" in sd_raw[k] else sd_raw[k]
                break
    sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
    attn_levels = tuple(meta["attn_levels"]) if meta.get("attn_levels") is not None else None
    sp_slice = tuple(meta["sp_slice"]) if meta.get("sp_slice") is not None else None
    net = LN.LevelUNet(
        cin=int(meta["spatial_in"]), cond_dim=int(meta["cond_dim"]),
        ch=tuple(meta["ch"]), blocks=tuple(meta["blocks"]), td=int(meta["td"]),
        attn=bool(meta["attn"]), attn_levels=attn_levels, sp_slice=sp_slice,
    ).to(dev)
    net.load_state_dict(sd, strict=True)
    net.eval().requires_grad_(False)
    return net, meta


@torch.no_grad()
def synthesize_lv75_c8_gpu(lv75_net, lv75_meta: dict, c96: torch.Tensor,
                           gen: torch.Generator, amp: bool = True,
                           fam_vec: torch.Tensor | None = None) -> torch.Tensor:
    """Coarsen c96 [B, 96, 96] @ 8 m -> 24x24 @ 32 m -> reflect-pad 96x96 @ 30 m -> lv75 1-step 256x256 -> center crop [96, 96]."""
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import level_inputs as LI
    import level_net as LN

    dev = c96.device
    B = c96.shape[0]
    c_m = c96.mean((-2, -1), keepdim=True)
    c30_24 = F.avg_pool2d((c96 - c_m)[:, None].float(), 4, 4)[:, 0]               # [B, 24, 24] @ ~30 m
    c30_96 = _reflect_pad_any(c30_24[:, None], 36)[:, 0]                          # [B, 96, 96] @ ~30 m
    cop_pad = LI.up30_t(c30_96, n=384, first=0)                                   # [B, 384, 384] @ ~7.5 m
    hp_c = float(lv75_meta.get("hp_cells", LI.HP))
    bd_c = float(lv75_meta.get("band_cells", LI.BAND))
    sf_c = float(lv75_meta.get("s_floor", LI.S_FLOOR))
    hp_pad = cop_pad - LI.gauss_t(cop_pad, hp_c)
    s_pad = torch.sqrt(LI.gauss_t(hp_pad ** 2, bd_c).clamp(min=sf_c ** 2))
    sl = slice(LI.MARGIN7, LI.MARGIN7 + 256)
    cop7 = cop_pad[:, sl, sl]
    hp_div = float(lv75_meta.get("hp_div", 20.0))
    skel_div = float(lv75_meta.get("skel_div", 200.0))
    cop_hp = (hp_pad[:, sl, sl] / hp_div).clamp(-30.0, 30.0)
    sc = float(lv75_meta["a0"]) * s_pad[:, sl, sl] ** float(lv75_meta["beta"])
    cop0 = ((cop7 - cop7.mean((-2, -1), keepdim=True)) / skel_div).clamp(-30.0, 30.0)
    lsc = (torch.log(sc.clamp(min=1e-5)) / 3.0).clamp(-4.0, 4.0)
    zeros = torch.zeros_like(cop0)
    # Keep drain=0, beds=0 cleanly (reflect-padded c30_96 would mirror watersheds)
    csp = torch.nan_to_num(torch.stack([cop0, cop_hp, lsc, zeros, zeros, zeros, zeros], dim=1), nan=0.0)
    cv = torch.zeros((B, int(lv75_meta["cond_dim"])), device=dev, dtype=torch.float32)
    if fam_vec is not None and fam_vec.shape[1] >= 26 and cv.shape[1] >= 26:
        cv[:, 6:26] = fam_vec[:, 6:26]

    z = torch.randn((B, 1, 256, 256), generator=gen).to(dev, non_blocking=True)
    s_max = torch.full((B,), LN.SMAX, device=dev)
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
        y = LN.denoise(lv75_net, z * LN.SMAX, s_max, csp, cv).float()
    if int(lv75_meta.get("student_steps", 1)) >= 2:
        smid = float(lv75_meta.get("mid_sigma", 1.8))
        z2 = torch.randn((B, 1, 256, 256), generator=gen).to(dev, non_blocking=True)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda" and smid >= 0.25):
            y = LN.denoise(lv75_net, y + z2 * smid, torch.full((B,), smid, device=dev), csp, cv).float()
    h75 = cop7 + y[:, 0] * sc * float(lv75_meta["y_scale"])                       # [B, 256, 256] @ 7.5 m
    c8_syn = h75[:, 80:176, 80:176]                                               # exact [B, 96, 96] center!
    c8_syn = c8_syn + (c_m - c8_syn.mean((-2, -1), keepdim=True))
    return c8_syn.contiguous()
