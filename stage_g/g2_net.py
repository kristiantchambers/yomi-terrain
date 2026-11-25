#!/usr/bin/env python3
"""Stage G 240 m terrain U-Net architectures, EDM denoiser, samplers, and order-free lattice stitching.

Clean-room architectures sharing one identical `(x, t, cond_vec)` / `denoise_g2` / Core ML ANE / ONNX contract
for the clean-Earth A/B test (`--arch level_v2` vs `--arch g2_fixed`):
  - `LevelG2UNet` (`arch="level_v2"`, primary): Pilgrim `LevelUNet-v2` adapted for 5-level 240 m terrain:
      * `GroupNorm(8, c)` everywhere (bounded O(1) activations, zero skip crushing, zero ANE FP16 overflow).
      * Global multi-head self-attention at L4 (16x16) and L3 (32x32, down+up): full 61.44 km watershed & ridge ERF.
      * 3 attention execution modes: FlashAttention SDPA (CUDA), 4D einsum (`ane_mode=True`, 100% ANE), and
        shape-dynamic matmul (`onnx_mode=True`, dynamic `(B, H, W)` ONNX).
      * 2-step half-stride lattice fusion (`tile_stitch_g2_2step`) for exact order-free infinite tiling.
  - `G2UNet` (`arch="g2_fixed"`, shift-equivariant A/B challenger):
      * `PixelRMSNorm` with separate pre-concat normalization of decoder `h` and encoder skip `hs[i]`
        (eliminates 4x-10x skip crushing), plus expanded L4 dilated local attention `(1, 2)` and context `(2, 3)`.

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
SIGMA_MID_2STEP = 1.5


# ---- Shared GroupNorm + Global Self-Attention Blocks (`level_v2`) ----

class AdaRB(nn.Module):
    """Residual block with AdaGN/FiLM from global embedding `te` and optional spatial FiLM from `sp`."""

    def __init__(self, ci: int, co: int, td: int, sp_ch: int = 0):
        super().__init__()
        self.n1 = nn.GroupNorm(8, ci)
        self.c1 = nn.Conv2d(ci, co, 3, padding=1, padding_mode="replicate")
        self.t = nn.Linear(td, co * 2)
        nn.init.normal_(self.t.weight, std=0.02)
        nn.init.zeros_(self.t.bias)
        self.sp = nn.Conv2d(sp_ch, co * 2, 1) if sp_ch else None
        if self.sp is not None:
            nn.init.normal_(self.sp.weight, std=0.02)
            nn.init.zeros_(self.sp.bias)
        self.n2 = nn.GroupNorm(8, co)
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


class GlobalAttn(nn.Module):
    """Multi-head global self-attention with bit-identical CUDA SDPA, Core ML 4D ANE einsum, and dynamic ONNX paths."""

    def __init__(self, c: int, heads: int = 8):
        super().__init__()
        if c % heads != 0:
            heads = 4 if c % 4 == 0 else 2
        self.c = int(c)
        self.heads = int(heads)
        self.dh = self.c // self.heads
        self.scale = float(self.dh ** -0.5)
        self.norm = nn.GroupNorm(8, self.c)
        self.qkv = nn.Conv2d(self.c, self.c * 3, 1)
        self.proj = nn.Conv2d(self.c, self.c, 1)
        with torch.no_grad():
            self.proj.weight.mul_(0.1)
        nn.init.zeros_(self.proj.bias)
        self.ane_mode = False
        self.onnx_mode = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.qkv(self.norm(x)).chunk(3, dim=1)
        if self.ane_mode:
            B, C, H, W = int(x.shape[0]), int(x.shape[1]), int(x.shape[2]), int(x.shape[3])
            q = q.reshape(B, self.heads, self.dh, H * W)
            k = k.reshape(B, self.heads, self.dh, H * W)
            v = v.reshape(B, self.heads, self.dh, H * W)
            attn = F.softmax(torch.einsum("bhcn,bhcm->bhnm", q * self.scale, k), dim=-1)
            out = torch.einsum("bhcm,bhnm->bhcn", v, attn).reshape(B, C, H, W)
        elif self.onnx_mode:
            B = x.shape[0]
            q = q.reshape(B, self.heads, self.dh, -1).transpose(-2, -1)
            k = k.reshape(B, self.heads, self.dh, -1)
            v = v.reshape(B, self.heads, self.dh, -1).transpose(-2, -1)
            attn = F.softmax(torch.matmul(q * self.scale, k), dim=-1)
            out = torch.matmul(attn, v).transpose(-2, -1).reshape_as(x)
        else:
            B, C, H, W = x.shape
            q = q.reshape(B, self.heads, self.dh, H * W).transpose(-2, -1)
            k = k.reshape(B, self.heads, self.dh, H * W).transpose(-2, -1)
            v = v.reshape(B, self.heads, self.dh, H * W).transpose(-2, -1)
            out = F.scaled_dot_product_attention(q, k, v).transpose(-2, -1).reshape(B, C, H, W)
        return x + self.proj(out)


class LevelG2UNet(nn.Module):
    """5-level GroupNorm U-Net with global L4 (16x16) and L3 (32x32) self-attention for 240 m terrain."""

    def __init__(self, cin: int = G.SPATIAL_IN, cout: int = G.OUT_CH, cond_dim: int = G.COND_DIM,
                 ch: tuple[int, ...] = (48, 96, 192, 256, 384),
                 blocks: tuple[int, ...] | int = (2, 2, 2, 3, 3),
                 td: int = 192, l3_attn: bool = True):
        super().__init__()
        b_list = [blocks] * len(ch) if isinstance(blocks, int) else list(blocks)
        if len(b_list) != len(ch):
            raise ValueError(f"blocks {b_list} must match ch {ch}")
        self.arch = "level_v2"
        self.cin = cin
        self.cout = cout
        self.cond_dim = cond_dim
        self.ch = tuple(ch)
        self.blocks = b_list
        self.td = td
        self.l3_attn = bool(l3_attn)
        sp_ch = G.SP_SLICE[1] - G.SP_SLICE[0]

        self.temb = nn.Sequential(nn.Linear(td, td), nn.SiLU(), nn.Linear(td, td))
        self.cemb = nn.Sequential(nn.Linear(cond_dim, td), nn.SiLU(), nn.Linear(td, td))
        self.inp = nn.Conv2d(cin, ch[0], 3, padding=1, padding_mode="replicate")

        self.down = nn.ModuleList()
        c = ch[0]
        sk = []
        for co, nb in zip(ch, b_list):
            self.down.append(nn.ModuleList([AdaRB(c if k == 0 else co, co, td, sp_ch=(sp_ch if k == 0 else 0)) for k in range(nb)]))
            sk.append(co)
            c = co

        self.l3_down_attn = GlobalAttn(ch[3], heads=8) if (self.l3_attn and len(ch) >= 4) else None
        self.l3_up_attn = GlobalAttn(ch[3], heads=8) if (self.l3_attn and len(ch) >= 4) else None

        self.mid1 = AdaRB(c, c, td, sp_ch=sp_ch)
        self.attn = GlobalAttn(c, heads=8)
        self.mid2 = AdaRB(c, c, td, sp_ch=0)

        self.up = nn.ModuleList()
        for i in reversed(range(len(ch))):
            co, nb = ch[i], b_list[i]
            self.up.append(nn.ModuleList([AdaRB((c + sk[i]) if k == 0 else co, co, td, sp_ch=(sp_ch if k == 0 else 0)) for k in range(nb)]))
            c = co

        self.out_norm = nn.GroupNorm(8, c)
        self.out = nn.Conv2d(c, cout, 3, padding=1, padding_mode="replicate")
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def set_ane_mode(self, flag: bool = True):
        for m in self.modules():
            if isinstance(m, GlobalAttn):
                m.ane_mode = bool(flag)
                if flag:
                    m.onnx_mode = False
        return self

    def set_onnx_mode(self, flag: bool = True):
        for m in self.modules():
            if isinstance(m, GlobalAttn):
                m.onnx_mode = bool(flag)
                if flag:
                    m.ane_mode = False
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
        h = self.attn(h)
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
            taps = [hs[1], hs[2], hs[3], h_mid] if len(hs) >= 4 else [h_mid]
            return y, taps
        return y

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond_vec: torch.Tensor, return_feats: bool = False):
        return self.forward_with_emb(x, self.embed(t, cond_vec), return_feats=return_feats)


# ---- Shift-Equivariant A/B Challenger (`g2_fixed`: separate pre-concat RMSNorm + expanded local ERF) ----

class PixelRMSNorm(nn.Module):
    """Per-pixel RMS normalization across channels (zero spatial statistics, shift-equivariant)."""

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
    """Strictly shift-equivariant local multi-head neighborhood attention with relative position bias."""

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
    """5-level shift-equivariant U-Net with separate pre-concat skip RMSNorm and dilated local attention."""

    def __init__(self, cin: int = G.SPATIAL_IN, cout: int = G.OUT_CH, cond_dim: int = G.COND_DIM,
                 ch: tuple[int, ...] = (48, 96, 192, 256, 384),
                 blocks: tuple[int, ...] | int = (2, 2, 2, 3, 3),
                 td: int = 192, dilations: tuple[int, ...] = (2, 3),
                 l3_attn: bool = True, l4_dilations: tuple[int, ...] = (1, 2),
                 pre_cat_norm: bool = True):
        super().__init__()
        b_list = [blocks] * len(ch) if isinstance(blocks, int) else list(blocks)
        if len(b_list) != len(ch):
            raise ValueError(f"blocks {b_list} must match ch {ch}")
        self.arch = "g2_fixed"
        self.cin = cin
        self.cout = cout
        self.cond_dim = cond_dim
        self.ch = tuple(ch)
        self.blocks = b_list
        self.td = td
        self.dilations = tuple(dilations)
        self.l3_attn = bool(l3_attn)
        self.l4_dilations = tuple(l4_dilations)
        self.pre_cat_norm = bool(pre_cat_norm)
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

        self.up_norm_h = nn.ModuleList() if self.pre_cat_norm else None
        self.up_norm_sk = nn.ModuleList() if self.pre_cat_norm else None
        self.up = nn.ModuleList()
        for i in reversed(range(len(ch))):
            co, nb = ch[i], b_list[i]
            if self.pre_cat_norm:
                self.up_norm_h.append(PixelRMSNorm(c))
                self.up_norm_sk.append(PixelRMSNorm(sk[i]))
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

    def set_onnx_mode(self, flag: bool = True):
        return self.set_ane_mode(flag)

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
            if self.pre_cat_norm:
                h = torch.cat([self.up_norm_h[j](h), self.up_norm_sk[j](hs[i])], dim=1)
            else:
                h = torch.cat([h, hs[i]], dim=1)
            for k, b in enumerate(bs):
                h = b(h, te, sps[i] if k == 0 else None)
            if i == 3 and self.l3_up_attn is not None:
                h = self.l3_up_attn(h)

        y = self.out(F.silu(self.out_norm(h)))
        if return_feats:
            taps = [hs[1], hs[2], hs[3], h_mid] if len(hs) >= 4 else [h_mid]
            return y, taps
        return y

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond_vec: torch.Tensor, return_feats: bool = False):
        return self.forward_with_emb(x, self.embed(t, cond_vec), return_feats=return_feats)


# ---- Canonical architecture metadata, factory, and checkpoint loader ----

def default_arch_meta(arch: str = "level_v2", dry_run: bool = False) -> dict:
    if arch == "level_v2":
        if dry_run:
            return {"arch": "level_v2", "ch": [16, 32, 64, 96, 128], "blocks": [2, 2, 2, 2, 2], "td": 64, "l3_attn": True}
        return {"arch": "level_v2", "ch": [48, 96, 192, 256, 384], "blocks": [2, 2, 2, 3, 3], "td": 192, "l3_attn": True}
    if arch == "g2_fixed":
        if dry_run:
            return {
                "arch": "g2_fixed", "ch": [16, 32, 64, 96, 128], "blocks": [2, 2, 2, 2, 2], "td": 64,
                "dilations": [2, 3], "l3_attn": True, "l4_dilations": [1, 2], "pre_cat_norm": True,
            }
        return {
            "arch": "g2_fixed", "ch": [48, 96, 192, 256, 384], "blocks": [2, 2, 2, 3, 3], "td": 192,
            "dilations": [2, 3], "l3_attn": True, "l4_dilations": [1, 2], "pre_cat_norm": True,
        }
    raise ValueError(f"Unknown Stage G arch: {arch}")


def build_g2_net(meta: dict | None = None) -> nn.Module:
    m = dict(meta or {})
    arch = m.get("arch", "g2_fixed")
    ch = tuple(m.get("ch", (48, 96, 192, 256, 384)))
    blocks = tuple(m.get("blocks", (2, 2, 2, 3, 3)))
    td = int(m.get("td", 192))
    l3_attn = bool(m.get("l3_attn", True))
    if arch == "level_v2":
        return LevelG2UNet(ch=ch, blocks=blocks, td=td, l3_attn=l3_attn)
    dilations = tuple(m.get("dilations", (2, 3)))
    l4_dilations = tuple(m.get("l4_dilations", (1, 2)))
    pre_cat_norm = bool(m.get("pre_cat_norm", True))
    return G2UNet(
        ch=ch, blocks=blocks, td=td, dilations=dilations,
        l3_attn=l3_attn, l4_dilations=l4_dilations, pre_cat_norm=pre_cat_norm,
    )


def load_g2_from_ckpt(ckpt_path: Path | str, dev: torch.device | str = "cpu") -> tuple[nn.Module, dict]:
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = dict(sd.get("meta", {})) if isinstance(sd, dict) else {}
    w = sd["ema"] if (isinstance(sd, dict) and "ema" in sd and isinstance(sd["ema"], dict) and "inp.weight" in sd["ema"]) else (
        sd["net"] if (isinstance(sd, dict) and "net" in sd) else sd
    )
    if "arch" not in meta:
        meta["arch"] = "level_v2" if "attn.qkv.weight" in w else "g2_fixed"
    if meta["arch"] == "g2_fixed" and "pre_cat_norm" not in meta:
        meta["pre_cat_norm"] = any(k.startswith("up_norm_h.") for k in w.keys())
    net = build_g2_net(meta).to(dev).eval()
    net.load_state_dict(w)
    info = {k: v for k, v in sd.items() if k not in ("ema", "net", "opt", "student", "student_ema", "target_ema", "anchor_net", "fake_net")} if isinstance(sd, dict) else {}
    info["meta"] = meta
    return net, info


# ---- EDM Denoiser, Guidance, Samplers, and Order-Free Tiling ----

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
    """Adaptive Projected Guidance (Sadat et al., ICLR 2025)."""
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
              noise: torch.Tensor | None = None, noise_mid: torch.Tensor | None = None,
              seed: int = 11, guide: float = 1.0, guide_net: nn.Module | None = None,
              sig_lo: float = 0.4, sig_hi: float = 25.0, apg_eta: float = 1.0, apg_r: float = 0.0,
              sigma_mid: float = SIGMA_MID_2STEP, amp: bool = False) -> torch.Tensor:
    """1-step, 2-step consistency, or multi-step Heun sampler with Guidance Interval and APG."""
    dev = cond_sp.device
    B, _, H, W = cond_sp.shape
    if noise is None:
        g = torch.Generator(device="cpu").manual_seed(seed)
        noise = torch.randn((B, G.OUT_CH, H, W), generator=g).to(dev)

    if steps == 1:
        sig = torch.full((B,), SMAX, device=dev, dtype=torch.float32)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type in ("cuda", "cpu")):
            return denoise_g2(net, noise * SMAX, sig, cond_sp, cond_vec).float()

    if steps == 2 and guide == 1.0 and guide_net is None:
        sig1 = torch.full((B,), SMAX, device=dev, dtype=torch.float32)
        sig2 = torch.full((B,), float(sigma_mid), device=dev, dtype=torch.float32)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type in ("cuda", "cpu")):
            x0_1 = denoise_g2(net, noise * SMAX, sig1, cond_sp, cond_vec).float()
            z_m = noise if noise_mid is None else noise_mid
            x_mid = x0_1 + float(sigma_mid) * z_m
            return denoise_g2(net, x_mid, sig2, cond_sp, cond_vec).float()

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


@torch.no_grad()
def tile_stitch_g2_2step(net: nn.Module, dev: torch.device, full_plan_mean: np.ndarray,
                         full_plan_spread: np.ndarray, full_ocean_mask: np.ndarray,
                         seed: int = 11, strength_s: float = 0.0, spread_told: bool = True,
                         dial_mult: float = 1.0, fam_idx: int = -1, sigma_mid: float = SIGMA_MID_2STEP,
                         reverse_order: bool = False, amp: bool = False) -> np.ndarray:
    """Order-free 2-step half-stride lattice fusion: Pass 1 fuses x0 across STRIDE=128 tiles before Pass 2."""
    H, W = full_plan_mean.shape
    S = G.STRIDE
    core_sz = G.WIN - 2 * G.HALO
    w_full = _feather_weights_2d(G.WIN, G.FEATHER * 2)
    w_core = _feather_weights_2d(core_sz, G.FEATHER)

    ti_list = list(range(0, (H - G.WIN) // S + 1))
    tj_list = list(range(0, (W - G.WIN) // S + 1))
    coords = [(ti, tj) for ti in ti_list for tj in tj_list]
    if reverse_order:
        coords.reverse()

    cv = torch.from_numpy(G.build_cond_vec_np(fam_idx, fam_idx >= 0, strength_s, spread_told))[None].to(dev)
    sig1 = torch.full((1,), SMAX, device=dev, dtype=torch.float32)
    sig2 = torch.full((1,), float(sigma_mid), device=dev, dtype=torch.float32)

    # Pass 1: denoise from SMAX -> blend x0_1 seamlessly across the whole lattice
    acc1 = np.zeros((G.OUT_CH, H, W), dtype=np.float64)
    wsum1 = np.zeros((H, W), dtype=np.float64)
    csps: dict[tuple[int, int], torch.Tensor] = {}
    for ti, tj in coords:
        r0, c0 = ti * S, tj * S
        pm = full_plan_mean[r0:r0 + G.WIN, c0:c0 + G.WIN]
        ps = full_plan_spread[r0:r0 + G.WIN, c0:c0 + G.WIN]
        oc = full_ocean_mask[r0:r0 + G.WIN, c0:c0 + G.WIN]
        csp = torch.from_numpy(G.build_cond_sp_np(pm, ps, oc, strength_s, 1.0 if spread_told else 0.0))[None].to(dev)
        csps[(ti, tj)] = csp
        z1 = torch.from_numpy(G.world_noise(seed, r0, c0, G.WIN, G.WIN, G.OUT_CH))[None].to(dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type in ("cuda", "cpu")):
            x0_1 = denoise_g2(net, z1 * SMAX, sig1, csp, cv).float()[0].cpu().numpy()
        acc1[:, r0:r0 + G.WIN, c0:c0 + G.WIN] += x0_1.astype(np.float64) * w_full[None]
        wsum1[r0:r0 + G.WIN, c0:c0 + G.WIN] += w_full
    x0_canvas = (acc1 / np.maximum(wsum1[None], 1e-8)).astype(np.float32)

    # Pass 2: add world-hashed z2 at sigma_mid and fuse final elevation cores
    acc2 = np.zeros((H, W), dtype=np.float64)
    wsum2 = np.zeros((H, W), dtype=np.float64)
    for ti, tj in coords:
        r0, c0 = ti * S, tj * S
        pm = full_plan_mean[r0:r0 + G.WIN, c0:c0 + G.WIN]
        ps = full_plan_spread[r0:r0 + G.WIN, c0:c0 + G.WIN]
        z2 = G.world_noise(seed + 1000003, r0, c0, G.WIN, G.WIN, G.OUT_CH)
        x_mid = torch.from_numpy(x0_canvas[:, r0:r0 + G.WIN, c0:c0 + G.WIN] + float(sigma_mid) * z2)[None].to(dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type in ("cuda", "cpu")):
            x0_2 = denoise_g2(net, x_mid, sig2, csps[(ti, tj)], cv).float()[0].cpu().numpy()
        tile_h = G.decode_targets_np(x0_2, pm, ps, spread_told=spread_told, dial_mult=dial_mult, strength_s=strength_s)
        core = tile_h[G.HALO:G.WIN - G.HALO, G.HALO:G.WIN - G.HALO]
        rr0, cc0 = r0 + G.HALO, c0 + G.HALO
        acc2[rr0:rr0 + core_sz, cc0:cc0 + core_sz] += core * w_core
        wsum2[rr0:rr0 + core_sz, cc0:cc0 + core_sz] += w_core

    valid = wsum2 > 1e-8
    out = np.zeros((H, W), dtype=np.float64)
    out[valid] = acc2[valid] / wsum2[valid]
    return out


def selftest():
    torch.manual_seed(0)
    for arch in ("level_v2", "g2_fixed"):
        meta = default_arch_meta(arch, dry_run=True)
        net = build_g2_net(meta)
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
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.cemb.parameters()), f"{arch} cemb no grad"
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.mid1.sp.parameters()), f"{arch} sp no grad"

        net.eval()
        with torch.no_grad():
            nn.init.kaiming_normal_(net.out.weight, nonlinearity="linear")
            x256 = torch.randn(1, G.SPATIAL_IN, 256, 256)
            t256 = torch.tensor([0.5])
            cv1 = torch.randn(1, G.COND_DIM)
            net.set_ane_mode(False)
            y_sdpa = net(x256, t256, cv1)
            net.set_ane_mode(True)
            y_ane = net(x256, t256, cv1)
            net.set_onnx_mode(True)
            y_onnx = net(x256, t256, cv1)
            net.set_ane_mode(False)
            net.set_onnx_mode(False)
            d_ane = float((y_sdpa - y_ane).abs().max())
            d_onnx = float((y_sdpa - y_onnx).abs().max())
            assert d_ane < 1e-4 and d_onnx < 1e-4, f"{arch} mode mismatch: ane={d_ane}, onnx={d_onnx}"

            # Order-invariance on 384x384 (both 1-step and 2-step lattice fusion)
            H = G.WIN + G.STRIDE
            rng = np.random.default_rng(7)
            pm = G.up1920_np(rng.normal(800.0, 250.0, size=(H // 8, H // 8))).astype(np.float32)
            ps = G.upsample_spread_np(rng.uniform(20.0, 120.0, size=(H // 8, H // 8))).astype(np.float32)
            oc = np.zeros((H, H), dtype=np.float32)
            fwd2 = tile_stitch_g2_2step(net, torch.device("cpu"), pm, ps, oc, seed=11, reverse_order=False)
            rev2 = tile_stitch_g2_2step(net, torch.device("cpu"), pm, ps, oc, seed=11, reverse_order=True)
            ord2 = float(np.abs(fwd2 - rev2).max())
            assert ord2 < 1e-12, f"{arch} 2-step order error: {ord2}"

        full_p = sum(p.numel() for p in build_g2_net(default_arch_meta(arch, dry_run=False)).parameters())
        print(f"g2_net [{arch}] OK | full_params={full_p / 1e6:.2f}M | ane_diff={d_ane:.1e} | onnx_diff={d_onnx:.1e} | ord2={ord2:.1e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    if ap.parse_args().selftest:
        selftest()
