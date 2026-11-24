#!/usr/bin/env python3
"""Stage G 240 m conditional terrain U-Net (`G2UNet`):
  - Per-pixel channel RMSNorm (`PixelRMSNorm`) in place of spatial GroupNorm (zero window-global statistics).
  - Replicate padding + bilinear upsampling for clean shift-equivariant overlap boundaries.
  - Multi-scale spatial FiLM injection of [log_spread, spread_told, strength_s, ocean_mask] at every resolution.
  - Dual-level shift-equivariant Local Neighborhood Attention (`L3 3x3` + `L4 5x5`) + dilated local bottleneck
    context (`LocalContextBlock`), with bit-identical fast CUDA `F.unfold` and pure-4D ANE/dynamic-ONNX slice modes.
  - 4-scale feature taps (`[128x128, 64x64, 32x32, 16x16]`) for Phase B multi-scale PatchGAN (including 480 m Nyquist).
  - Guidance Interval + Adaptive Projected Guidance (APG) in `sample_g2`.
  - Order-free overlap-tile stitching on STRIDE=128 lattice (HALO=56, FEATHER=16) using world-hashed noise.

    ~/Code/Pilgrim/build/td-venv/bin/python stage_g/g2_net.py --selftest
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import geometry as G  # noqa: E402

SMIN, SMAX = 0.002, 80.0


class PixelRMSNorm(nn.Module):
    """Per-pixel RMS normalization across channels (zero spatial statistics, shift-equivariant).

    Uses fp16-safe pre-scaling (`inv_scale = 1 / fp16_scale`) so channel sums of squares stay well
    below float16 overflow (65504) on Neural Engine while canceling identically in the ratio.
    """

    def __init__(self, c: int, eps: float = 1e-4, fp16_scale: float = 4.0):
        super().__init__()
        self.c = int(c)
        self.inv_scale = 1.0 / float(fp16_scale)
        self.eps_scaled = float(eps) * (self.inv_scale ** 2)
        self.weight = nn.Parameter(torch.ones(1, self.c, 1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xs = x * self.inv_scale
        ms = torch.mean(xs * xs, dim=1, keepdim=True) + self.eps_scaled
        return (xs * torch.rsqrt(ms)) * self.weight


class AdaRMSRB(nn.Module):
    """Residual block with AdaRMS/FiLM from global embedding `te` and optional spatial FiLM from `sp`."""

    def __init__(self, ci: int, co: int, td: int, sp_ch: int = 0):
        super().__init__()
        self.n1 = PixelRMSNorm(ci)
        self.c1 = nn.Conv2d(ci, co, 3, padding=1, padding_mode="replicate")
        self.t = nn.Linear(td, co * 2)
        nn.init.normal_(self.t.weight, std=0.02)
        nn.init.zeros_(self.t.bias)
        self.sp = nn.Conv2d(sp_ch, co * 2, 1) if sp_ch else None
        if self.sp is not None:
            nn.init.normal_(self.sp.weight, std=0.02)
            nn.init.zeros_(self.sp.bias)
        self.n2 = PixelRMSNorm(co)
        self.c2 = nn.Conv2d(co, co, 3, padding=1, padding_mode="replicate")
        with torch.no_grad():
            self.c2.weight.mul_(0.1)
        nn.init.zeros_(self.c2.bias)
        self.sk = nn.Conv2d(ci, co, 1) if ci != co else nn.Identity()

    def forward(self, x: torch.Tensor, te: torch.Tensor, sp: torch.Tensor | None = None) -> torch.Tensor:
        h = self.c1(F.silu(self.n1(x)))
        s, b = self.t(te).chunk(2, dim=1)
        h = self.n2(h) * (1.0 + s[:, :, None, None]) + b[:, :, None, None]
        if self.sp is not None and sp is not None:
            ss, sb = self.sp(sp).chunk(2, dim=1)
            h = h * (1.0 + ss) + sb
        return self.c2(F.silu(h)) + self.sk(x)


class LocalNeighborhoodAttn(nn.Module):
    """Strictly shift-equivariant local multi-head neighborhood attention with relative position bias.

    - `ane_mode=False` (CUDA training): fast `F.unfold` over replicate-padded K/V.
    - `ane_mode=True` (Core ML ANE & dynamic ONNX): bit-identical pure-4D shifted slices with
      negative end indices (zero `int(x.shape)`, zero 5D tensors -> 100% Neural Engine).
    """

    def __init__(self, c: int, ks: int = 3, dilation: int = 1, heads: int = 4):
        super().__init__()
        if c % heads != 0:
            raise ValueError(f"c={c} must be divisible by heads={heads}")
        self.c = int(c)
        self.ks = int(ks)
        self.dilation = int(dilation)
        self.heads = int(heads)
        self.hd = self.c // self.heads
        self.pad = (self.ks // 2) * self.dilation
        self.k_tot = self.ks * self.ks
        self.scale = float(self.hd ** -0.5)
        self.ane_mode = False

        self.norm = PixelRMSNorm(self.c)
        self.qkv = nn.Conv2d(self.c, self.c * 3, 1)
        self.rel_bias = nn.Parameter(torch.zeros(self.heads, self.k_tot, 1, 1))
        self.proj = nn.Conv2d(self.c, self.c, 1)
        with torch.no_grad():
            self.proj.weight.mul_(0.1)
        nn.init.zeros_(self.proj.bias)

        # Row-major (dy, ey, dx, ex) slices matching F.unfold kernel order without reading H/W
        p2 = 2 * self.pad
        offs = [i * self.dilation for i in range(self.ks)]
        self._slices = [
            (dy, None if dy == p2 else dy - p2, dx, None if dx == p2 else dx - p2)
            for dy in offs for dx in offs
        ]

    def _forward_unfold(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        B, C, H, W = q.shape
        p = self.pad
        kp = F.pad(k, (p, p, p, p), mode="replicate")
        vp = F.pad(v, (p, p, p, p), mode="replicate")
        ku = F.unfold(kp, kernel_size=self.ks, dilation=self.dilation).view(B, self.heads, self.hd, self.k_tot, H, W)
        vu = F.unfold(vp, kernel_size=self.ks, dilation=self.dilation).view(B, self.heads, self.hd, self.k_tot, H, W)
        qh = q.view(B, self.heads, self.hd, 1, H, W)
        scores = (qh * ku).sum(dim=2) * self.scale + self.rel_bias.view(1, self.heads, self.k_tot, 1, 1)
        attn = F.softmax(scores, dim=2)
        return (attn.unsqueeze(2) * vu).sum(dim=3).reshape(B, C, H, W)

    def _forward_ane_4d(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        p = self.pad
        kp = F.pad(k, (p, p, p, p), mode="replicate")
        vp = F.pad(v, (p, p, p, p), mode="replicate")
        k_shifts = [kp[:, :, dy:ey, dx:ex] for dy, ey, dx, ex in self._slices]
        v_shifts = [vp[:, :, dy:ey, dx:ex] for dy, ey, dx, ex in self._slices]
        outs = []
        for hi in range(self.heads):
            c0, c1 = hi * self.hd, (hi + 1) * self.hd
            qh = q[:, c0:c1]
            dots = [(qh * ks_t[:, c0:c1]).sum(dim=1, keepdim=True) for ks_t in k_shifts]
            scores = torch.cat(dots, dim=1) * self.scale + self.rel_bias[hi:hi + 1]
            attn = F.softmax(scores, dim=1)
            acc = attn[:, 0:1] * v_shifts[0][:, c0:c1]
            for m in range(1, self.k_tot):
                acc = acc + attn[:, m:m + 1] * v_shifts[m][:, c0:c1]
            outs.append(acc)
        return torch.cat(outs, dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = self.qkv(F.silu(self.norm(x)))
        q, k, v = qkv.chunk(3, dim=1)
        out = self._forward_ane_4d(q, k, v) if self.ane_mode else self._forward_unfold(q, k, v)
        return x + self.proj(out)


class LocalContextBlock(nn.Module):
    """Strictly local dilated convolutional residual block for bottleneck ridge/drainage continuity."""

    def __init__(self, c: int, td: int, dilation: int = 2):
        super().__init__()
        self.n1 = PixelRMSNorm(c)
        self.c1 = nn.Conv2d(c, c, 3, padding=dilation, dilation=dilation, padding_mode="replicate")
        self.n2 = PixelRMSNorm(c)
        self.t = nn.Linear(td, c * 2)
        nn.init.normal_(self.t.weight, std=0.02)
        nn.init.zeros_(self.t.bias)
        self.c2 = nn.Conv2d(c, c, 3, padding=1, padding_mode="replicate")
        with torch.no_grad():
            self.c2.weight.mul_(0.1)
        nn.init.zeros_(self.c2.bias)

    def forward(self, x: torch.Tensor, te: torch.Tensor) -> torch.Tensor:
        h = self.c1(F.silu(self.n1(x)))
        s, b = self.t(te).chunk(2, dim=1)
        h = self.n2(h) * (1.0 + s[:, :, None, None]) + b[:, :, None, None]
        return x + self.c2(F.silu(h))


class G2UNet(nn.Module):
    """5-level shift-equivariant U-Net with dual-level Local Neighborhood Attention for 240 m terrain."""

    def __init__(self, cin: int = G.SPATIAL_IN, cout: int = G.OUT_CH, cond_dim: int = G.COND_DIM,
                 ch: tuple[int, ...] = (48, 96, 192, 256, 384),
                 blocks: tuple[int, ...] | int = (2, 2, 2, 3, 3),
                 td: int = 192, dilations: tuple[int, ...] = (2,),
                 l3_attn: bool = True, l4_dilations: tuple[int, ...] = (1,)):
        super().__init__()
        b_list = [blocks] * len(ch) if isinstance(blocks, int) else list(blocks)
        if len(b_list) != len(ch):
            raise ValueError(f"blocks {b_list} must match ch {ch}")
        self.cin = cin
        self.cout = cout
        self.cond_dim = cond_dim
        self.ch = tuple(ch)
        self.blocks = b_list
        self.td = td
        self.dilations = tuple(dilations)
        self.l3_attn = bool(l3_attn)
        self.l4_dilations = tuple(l4_dilations)
        sp_ch = G.SP_SLICE[1] - G.SP_SLICE[0]

        self.temb = nn.Sequential(nn.Linear(td, td), nn.SiLU(), nn.Linear(td, td))
        self.cemb = nn.Sequential(nn.Linear(cond_dim, td), nn.SiLU(), nn.Linear(td, td))
        self.inp = nn.Conv2d(cin, ch[0], 3, padding=1, padding_mode="replicate")

        self.down = nn.ModuleList()
        c = ch[0]
        sk = []
        for co, nb in zip(ch, b_list):
            self.down.append(nn.ModuleList([AdaRMSRB(c if k == 0 else co, co, td, sp_ch=(sp_ch if k == 0 else 0)) for k in range(nb)]))
            sk.append(co)
            c = co

        l3_heads = 4 if (len(ch) >= 4 and ch[3] % 4 == 0) else 2
        l4_heads = 6 if c % 6 == 0 else (4 if c % 4 == 0 else 2)
        self.l3_down_attn = LocalNeighborhoodAttn(ch[3], ks=3, dilation=1, heads=l3_heads) if (self.l3_attn and len(ch) >= 4) else None
        self.l3_up_attn = LocalNeighborhoodAttn(ch[3], ks=3, dilation=1, heads=l3_heads) if (self.l3_attn and len(ch) >= 4) else None

        self.mid1 = AdaRMSRB(c, c, td, sp_ch=sp_ch)
        self.l4_attn = nn.ModuleList([LocalNeighborhoodAttn(c, ks=5, dilation=d, heads=l4_heads) for d in self.l4_dilations])
        self.ctx = nn.ModuleList([LocalContextBlock(c, td, dilation=d) for d in self.dilations])
        self.mid2 = AdaRMSRB(c, c, td, sp_ch=0)

        self.up = nn.ModuleList()
        for i in reversed(range(len(ch))):
            co, nb = ch[i], b_list[i]
            self.up.append(nn.ModuleList([AdaRMSRB((c + sk[i]) if k == 0 else co, co, td, sp_ch=(sp_ch if k == 0 else 0)) for k in range(nb)]))
            c = co

        self.out_norm = PixelRMSNorm(c)
        self.out = nn.Conv2d(c, cout, 3, padding=1, padding_mode="replicate")
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def set_ane_mode(self, flag: bool = True):
        for m in self.modules():
            if isinstance(m, LocalNeighborhoodAttn):
                m.ane_mode = bool(flag)
        return self

    def embed(self, t: torch.Tensor, cond_vec: torch.Tensor) -> torch.Tensor:
        h2 = self.td // 2
        f = torch.exp(-torch.arange(h2, device=t.device, dtype=torch.float32) * (9.2 / h2))
        ang = t.float()[:, None] * f[None, :] * 100.0
        te = self.temb(torch.cat([torch.sin(ang), torch.cos(ang)], dim=1).to(cond_vec.dtype))
        return te + self.cemb(cond_vec)

    def forward_with_emb(self, x: torch.Tensor, te: torch.Tensor, return_feats: bool = False):
        sp0 = x[:, G.SP_SLICE[0]:G.SP_SLICE[1]]
        sps = [sp0]
        for _ in range(len(self.down) - 1):
            sps.append(F.avg_pool2d(sps[-1], 2))

        h = self.inp(x)
        hs = []
        for i, bs in enumerate(self.down):
            for k, b in enumerate(bs):
                h = b(h, te, sps[i] if k == 0 else None)
            if i == 3 and self.l3_down_attn is not None:
                h = self.l3_down_attn(h)
            hs.append(h)
            if i < len(self.down) - 1:
                h = F.avg_pool2d(h, 2)

        h = self.mid1(h, te, sps[-1])
        for attn in self.l4_attn:
            h = attn(h)
        for blk in self.ctx:
            h = blk(h, te)
        h = self.mid2(h, te)
        h_mid = h

        for j, bs in enumerate(self.up):
            i = len(self.down) - 1 - j
            if j > 0:
                h = F.interpolate(h, scale_factor=2, mode="bilinear", align_corners=False)
            h = torch.cat([h, hs[i]], dim=1)
            for k, b in enumerate(bs):
                h = b(h, te, sps[i] if k == 0 else None)
            if i == 3 and self.l3_up_attn is not None:
                h = self.l3_up_attn(h)

        y = self.out(F.silu(self.out_norm(h)))
        if return_feats:
            # 4 scales: [128x128 (480 m Nyquist), 64x64, 32x32, 16x16] for 256x256 input
            taps = [hs[1], hs[2], hs[3], h_mid] if len(hs) >= 4 else [h_mid]
            return y, taps
        return y

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond_vec: torch.Tensor, return_feats: bool = False):
        return self.forward_with_emb(x, self.embed(t, cond_vec), return_feats=return_feats)


def denoise_g2(net: nn.Module, x: torch.Tensor, sigma: torch.Tensor, cond_sp: torch.Tensor,
               cond_vec: torch.Tensor, sd: float = 1.0, return_feats: bool = False):
    """EDM x0-preconditioned denoiser for 3-channel G2 output."""
    s = sigma.view(-1, 1, 1, 1)
    c_skip = sd ** 2 / (s ** 2 + sd ** 2)
    c_out = s * sd / torch.sqrt(s ** 2 + sd ** 2)
    c_in = 1.0 / torch.sqrt(s ** 2 + sd ** 2)
    xin = torch.cat([c_in * x, cond_sp], dim=1)
    t = torch.log(sigma) / 4.0
    if return_feats:
        f, feats = net(xin, t, cond_vec, return_feats=True)
        return c_skip * x + c_out * f, feats
    return c_skip * x + c_out * net(xin, t, cond_vec)


def apply_apg(d: torch.Tensor, u: torch.Tensor, guide: float,
              apg_eta: float = 1.0, apg_r: float = 0.0) -> torch.Tensor:
    """Adaptive Projected Guidance (Sadat et al., ICLR 2025).

    `apg_eta=1.0, apg_r=0.0` reduces identically to standard guidance `u + guide * (d - u)`.
    Smaller `apg_eta` (e.g. 0.25 or 0.0) suppresses amplitude inflation while keeping geometric sharpening.
    """
    delta = d - u
    if apg_r > 0.0:
        dn = torch.linalg.vector_norm(delta.flatten(1), dim=1).view(-1, 1, 1, 1).clamp(min=1e-6)
        delta = delta * torch.clamp(apg_r / dn, max=1.0)
    if apg_eta != 1.0:
        d_norm = torch.linalg.vector_norm(d.flatten(1), dim=1).view(-1, 1, 1, 1).clamp(min=1e-6)
        d_unit = d / d_norm
        d_par = (delta * d_unit).sum(dim=(1, 2, 3), keepdim=True) * d_unit
        delta = (delta - d_par) + float(apg_eta) * d_par
    return d + (float(guide) - 1.0) * delta


@torch.no_grad()
def sample_g2(net: nn.Module, cond_sp: torch.Tensor, cond_vec: torch.Tensor, steps: int = 1,
              noise: torch.Tensor | None = None, seed: int = 11, guide: float = 1.0,
              guide_net: nn.Module | None = None, sig_lo: float = 0.4, sig_hi: float = 25.0,
              apg_eta: float = 1.0, apg_r: float = 0.0, amp: bool = False) -> torch.Tensor:
    """1-step distilled or multi-step Heun sampler with Guidance Interval and APG."""
    dev = cond_sp.device
    B, _, H, W = cond_sp.shape
    if noise is None:
        g = torch.Generator(device="cpu").manual_seed(seed)
        noise = torch.randn((B, G.OUT_CH, H, W), generator=g).to(dev)

    if steps == 1:
        sig = torch.full((B,), SMAX, device=dev, dtype=torch.float32)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type in ("cuda", "cpu")):
            return denoise_g2(net, noise * SMAX, sig, cond_sp, cond_vec).float()

    ts = (SMAX ** (1 / 7) + torch.arange(steps, dtype=torch.float32) / (steps - 1) * (SMIN ** (1 / 7) - SMAX ** (1 / 7))) ** 7
    ts = torch.cat([ts, torch.zeros(1)]).to(dev)
    x = noise * ts[0]
    zero_vec = torch.zeros_like(cond_vec) if (guide != 1.0 and guide_net is None) else None

    def step_fn(xi, ti):
        sig = ti.expand(B)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type in ("cuda", "cpu")):
            d = denoise_g2(net, xi, sig, cond_sp, cond_vec).float()
            if guide != 1.0 and (sig_lo <= float(ti) <= sig_hi):
                u = (denoise_g2(guide_net, xi, sig, cond_sp, cond_vec).float() if guide_net is not None
                     else denoise_g2(net, xi, sig, cond_sp, zero_vec).float())
                d = apply_apg(d, u, guide, apg_eta=apg_eta, apg_r=apg_r)
        return d

    for i in range(steps):
        t, tn = ts[i], ts[i + 1]
        d = (x - step_fn(x, t)) / t
        xn = x + (tn - t) * d
        if tn > 0:
            d2 = (xn - step_fn(xn, tn)) / tn
            xn = x + (tn - t) * (d + d2) / 2.0
        x = xn
    return x


def _feather_weights_2d(core_sz: int = G.WIN - 2 * G.HALO, feather: int = G.FEATHER) -> np.ndarray:
    """Separable linear ramp over `feather` edge pixels, 1.0 everywhere in the core interior."""
    w1 = np.ones(core_sz, dtype=np.float64)
    ramp = (np.arange(feather, dtype=np.float64) + 0.5) / feather
    w1[:feather] = ramp
    w1[-feather:] = ramp[::-1]
    return w1[:, None] * w1[None, :]


def tile_stitch_g2(draw_tile_fn, full_plan_mean: np.ndarray, full_plan_spread: np.ndarray,
                   full_ocean_mask: np.ndarray, seed: int = 11, strength_s: float = 0.0,
                   spread_told: bool = True, dial_mult: float = 1.0, fam_idx: int = -1,
                   reverse_order: bool = False) -> np.ndarray:
    """Order-free overlap-tile stitching over a padded region on the STRIDE=128 lattice."""
    H, W = full_plan_mean.shape
    S = G.STRIDE
    core_sz = G.WIN - 2 * G.HALO   # 144
    w2d = _feather_weights_2d(core_sz, G.FEATHER)

    ti_list = list(range(0, (H - G.WIN) // S + 1))
    tj_list = list(range(0, (W - G.WIN) // S + 1))
    coords = [(ti, tj) for ti in ti_list for tj in tj_list]
    if reverse_order:
        coords.reverse()

    acc = np.zeros((H, W), dtype=np.float64)
    wsum = np.zeros((H, W), dtype=np.float64)
    for ti, tj in coords:
        r0, c0 = ti * S, tj * S
        pm = full_plan_mean[r0:r0 + G.WIN, c0:c0 + G.WIN]
        ps = full_plan_spread[r0:r0 + G.WIN, c0:c0 + G.WIN]
        oc = full_ocean_mask[r0:r0 + G.WIN, c0:c0 + G.WIN]
        z = G.world_noise(seed, r0, c0, G.WIN, G.WIN, G.OUT_CH)
        tile_h = draw_tile_fn(pm, ps, oc, z, strength_s=strength_s, spread_told=spread_told,
                              dial_mult=dial_mult, fam_idx=fam_idx)
        core = np.asarray(tile_h, dtype=np.float64)[G.HALO:G.WIN - G.HALO, G.HALO:G.WIN - G.HALO]
        rr0, cc0 = r0 + G.HALO, c0 + G.HALO
        acc[rr0:rr0 + core_sz, cc0:cc0 + core_sz] += core * w2d
        wsum[rr0:rr0 + core_sz, cc0:cc0 + core_sz] += w2d

    valid = wsum > 1e-8
    out = np.zeros((H, W), dtype=np.float64)
    out[valid] = acc[valid] / wsum[valid]
    return out


def selftest():
    torch.manual_seed(0)
    # 1. Forward + dynamic shape + 4-scale taps + backward grads into all blocks (incl. L3/L4 local attn)
    net = G2UNet(ch=(16, 32, 64, 96, 128), blocks=2, td=64)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    cv = torch.randn(2, G.COND_DIM)
    for _ in range(2):
        opt.zero_grad()
        y, feats = denoise_g2(net, torch.randn(2, G.OUT_CH, 128, 128), torch.tensor([1.0, 4.0]),
                              torch.randn(2, G.COND_SP_CH, 128, 128), cv, return_feats=True)
        assert len(feats) == 4 and [tuple(f.shape[-2:]) for f in feats] == [(64, 64), (32, 32), (16, 16), (8, 8)]
        loss = (y ** 2).mean() + sum((f ** 2).mean() for f in feats) * 0.01
        loss.backward()
        opt.step()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.cemb.parameters()), "cemb got no grad"
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.mid1.sp.parameters()), "spatial FiLM got no grad"
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.l3_down_attn.parameters()), "l3_down_attn got no grad"
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.l3_up_attn.parameters()), "l3_up_attn got no grad"
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.l4_attn[0].parameters()), "l4_attn got no grad"
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.ctx[0].c1.parameters()), "ctx got no grad"

    # 2. Exact parity between CUDA F.unfold path (ane_mode=False) and 4D ANE slice path (ane_mode=True)
    net.eval()
    with torch.no_grad():
        nn.init.kaiming_normal_(net.out.weight, nonlinearity="linear")
        x256 = torch.randn(1, G.SPATIAL_IN, 256, 256)
        t256 = torch.tensor([0.5])
        cv1 = torch.randn(1, G.COND_DIM)
        net.set_ane_mode(False)
        y_unf = net(x256, t256, cv1)
        net.set_ane_mode(True)
        y_ane = net(x256, t256, cv1)
        mode_diff = float((y_unf - y_ane).abs().max())
        assert mode_diff < 1e-5, f"unfold vs ane_4d mismatch: {mode_diff}"

        y128 = net(torch.randn(2, G.SPATIAL_IN, 128, 128), torch.tensor([0.5, -0.2]), torch.randn(2, G.COND_DIM))
        assert y_ane.shape == (1, G.OUT_CH, 256, 256) and y128.shape == (2, G.OUT_CH, 128, 128)
        net.set_ane_mode(False)

        # 3. Order-invariance on 2x2 stitched lattice (384x384)
        H = G.WIN + G.STRIDE
        rng = np.random.default_rng(7)
        pm_c = rng.normal(800.0, 250.0, size=(H // 8, H // 8))
        ps_c = rng.uniform(20.0, 120.0, size=(H // 8, H // 8))
        pm = G.up1920_np(pm_c)
        ps = G.upsample_spread_np(ps_c)
        oc = np.zeros((H, H), dtype=np.float32)

        def draw_tile(pm_t, ps_t, oc_t, z_t, strength_s=0.0, spread_told=True, dial_mult=1.0, fam_idx=-1):
            csp = torch.from_numpy(G.build_cond_sp_np(pm_t, ps_t, oc_t, strength_s, 1.0 if spread_told else 0.0))[None]
            cv_t = torch.from_numpy(G.build_cond_vec_np(fam_idx, fam_idx >= 0, strength_s, spread_told))[None]
            y_t = sample_g2(net, csp, cv_t, steps=1, noise=torch.from_numpy(z_t)[None])[0].numpy()
            return G.decode_targets_np(y_t, pm_t, ps_t, spread_told=spread_told, dial_mult=dial_mult, strength_s=strength_s)

        fwd = tile_stitch_g2(draw_tile, pm, ps, oc, seed=11, reverse_order=False)
        rev = tile_stitch_g2(draw_tile, pm, ps, oc, seed=11, reverse_order=True)
        order_err = float(np.abs(fwd - rev).max())
        assert order_err < 1e-12, f"Order-invariance broken: {order_err}"

    p_d1 = sum(p.numel() for p in G2UNet().parameters())
    p_d12 = sum(p.numel() for p in G2UNet(l4_dilations=(1, 2), dilations=(2, 3)).parameters())
    print(f"g2_net selftest OK | d1_params={p_d1 / 1e6:.2f}M | d12_params={p_d12 / 1e6:.2f}M | "
          f"unfold_vs_ane={mode_diff:.1e} | order_err={order_err:.1e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    if ap.parse_args().selftest:
        selftest()
