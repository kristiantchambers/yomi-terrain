#!/usr/bin/env python3
"""Stage G2 960 m -> 240 m terrain U-Net (`LevelG2UNet`), EDM denoiser, samplers, and order-free tiling.

Clean-room Pilgrim `LevelUNet-v2` 1-to-1 mirror for 960 m -> 240 m (4x):
  - `SPATIAL_IN = 8` (`[c_in*x, u_plan, plan_hp, log_scale, drain, drain_told, blur_s, ocean_mask]`), `OUT_CH = 1`.
  - `SP_SLICE = (4, 8)` injects `[drain, drain_told, blur_s, ocean_mask]` via spatial FiLM at every resolution.
  - `GroupNorm(8, c)` everywhere + global multi-head self-attention at L3 (32x32) and L4 (16x16).
  - 3 bit-identical attention execution modes: FlashAttention SDPA (CUDA), 4D einsum (`ane_mode=True`, 100% ANE),
    and shape-dynamic matmul (`onnx_mode=True`, dynamic `(B, H, W)` ONNX).
  - Shared-canvas conditioning (`prepare_canvas_cond`) + order-free 1-step / 2-step overlap stitching.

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
from scipy import ndimage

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
    """5-level GroupNorm U-Net with global L3 (32x32) and L4 (16x16) self-attention for 960 m -> 240 m terrain."""

    def __init__(self, cin: int = G.SPATIAL_IN, cout: int = G.OUT_CH, cond_dim: int = G.COND_DIM,
                 ch: tuple[int, ...] = (48, 96, 192, 256, 384),
                 blocks: tuple[int, ...] | int = (2, 2, 2, 3, 3),
                 td: int = 192, l3_attn: bool = True,
                 sp_slice: tuple[int, int] = G.SP_SLICE):
        super().__init__()
        b_list = [blocks] * len(ch) if isinstance(blocks, int) else list(blocks)
        if len(b_list) != len(ch):
            raise ValueError(f"blocks {b_list} must match ch {ch}")
        self.arch = "level_v2"
        self.cin = int(cin)
        self.cout = int(cout)
        self.cond_dim = int(cond_dim)
        self.ch = tuple(ch)
        self.blocks = b_list
        self.td = int(td)
        self.l3_attn = bool(l3_attn)
        self.sp_slice = (int(sp_slice[0]), int(sp_slice[1]))
        sp_ch = self.sp_slice[1] - self.sp_slice[0]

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
        sp0 = x[:, self.sp_slice[0]:self.sp_slice[1]]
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


# ---- Canonical architecture metadata, factory, and checkpoint loader ----

def default_arch_meta(dry_run: bool = False, scale_meta: dict | None = None) -> dict:
    sc = {**G.DEFAULT_SCALE_META, **(scale_meta or {})}
    hp_c = float(sc.get("hp_cells", G.HP_CELLS))
    bd_c = float(sc.get("band_cells", G.BAND_CELLS))
    sc["hp_cells"] = hp_c
    sc["band_cells"] = bd_c
    base = {
        "arch": "level_v2",
        "recipe": "g2_v3_tight_scale_fresh" if (hp_c != G.HP_CELLS or bd_c != G.BAND_CELLS) else "g2_v2_sharp_lake_lidar",
        "plan_dx": G.PLAN_DX,
        "coarse_factor": G.COARSE_FACTOR,
        "spatial_in": G.SPATIAL_IN,
        "sp_slice": list(G.SP_SLICE),
        "out_ch": G.OUT_CH,
        "cond_dim": G.COND_DIM,
        "hp_cells": hp_c,
        "band_cells": bd_c,
        "s_floor": G.S_FLOOR,
        "scale": sc,
    }
    if dry_run:
        return {**base, "ch": [16, 32, 64, 96, 128], "blocks": [2, 2, 2, 2, 2], "td": 64, "l3_attn": True}
    return {**base, "ch": [48, 96, 192, 256, 384], "blocks": [2, 2, 2, 3, 3], "td": 192, "l3_attn": True}


def build_g2_net(meta: dict | None = None) -> LevelG2UNet:
    m = dict(meta or {})
    cin = int(m.get("spatial_in", G.SPATIAL_IN))
    default_slice = (4, cin) if cin in (8, 10) else G.SP_SLICE
    return LevelG2UNet(
        cin=cin,
        cout=int(m.get("out_ch", G.OUT_CH)),
        cond_dim=int(m.get("cond_dim", G.COND_DIM)),
        ch=tuple(m.get("ch", (48, 96, 192, 256, 384))),
        blocks=tuple(m.get("blocks", (2, 2, 2, 3, 3))),
        td=int(m.get("td", 192)),
        l3_attn=bool(m.get("l3_attn", True)),
        sp_slice=tuple(m.get("sp_slice", default_slice)),
    )


def adapt_state_dict_for_warmstart(sd: dict[str, torch.Tensor], net: nn.Module, zero_cond_slots: tuple[int, ...] = (0, 1)) -> dict[str, torch.Tensor]:
    """Zero-pad new spatial/FiLM input channels (e.g. 8-ch G2 v4 -> 10-ch G2 v2) and zero repurposed cond_vec slots."""
    tgt_sd = net.state_dict()
    out = {}
    for k, t_w in tgt_sd.items():
        if k not in sd:
            out[k] = t_w.clone()
            continue
        s_w = sd[k].to(dtype=t_w.dtype, device=t_w.device)
        if s_w.shape == t_w.shape:
            w = s_w.clone()
            if k == "cemb.0.weight" and zero_cond_slots:
                for col in zero_cond_slots:
                    if col < w.shape[1]:
                        w[:, col] = 0.0
            out[k] = w
        elif s_w.ndim == 4 and t_w.ndim == 4 and s_w.shape[0] == t_w.shape[0] and s_w.shape[2:] == t_w.shape[2:] and s_w.shape[1] < t_w.shape[1]:
            w = torch.zeros_like(t_w)
            w[:, :s_w.shape[1]] = s_w
            out[k] = w
        elif s_w.ndim == 2 and t_w.ndim == 2 and s_w.shape[0] == t_w.shape[0] and s_w.shape[1] < t_w.shape[1]:
            w = torch.zeros_like(t_w)
            w[:, :s_w.shape[1]] = s_w
            out[k] = w
        else:
            raise ValueError(f"Incompatible warm-start shape for {k}: src={tuple(s_w.shape)} dst={tuple(t_w.shape)}")
    return out


def extract_scale_meta(meta: dict | None) -> dict:
    m = dict(meta or {})
    out = {**G.DEFAULT_SCALE_META, **(m.get("scale") or {})}
    if "hp_cells" not in out and "hp_cells" in m:
        out["hp_cells"] = float(m["hp_cells"])
    if "band_cells" not in out and "band_cells" in m:
        out["band_cells"] = float(m["band_cells"])
    return out


def load_g2_from_ckpt(ckpt_path: Path | str, dev: torch.device | str = "cpu") -> tuple[LevelG2UNet, dict]:
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = dict(sd.get("meta", {})) if isinstance(sd, dict) else {}
    w = sd["ema"] if (isinstance(sd, dict) and "ema" in sd and isinstance(sd["ema"], dict) and "inp.weight" in sd["ema"]) else (
        sd["net"] if (isinstance(sd, dict) and "net" in sd) else sd
    )
    w = {k.replace("_orig_mod.", ""): v for k, v in w.items()}
    if "inp.weight" in w and "spatial_in" not in meta:
        meta["spatial_in"] = int(w["inp.weight"].shape[1])
    meta.setdefault("arch", "level_v2")
    net = build_g2_net(meta).to(dev).eval()
    net.load_state_dict(w)
    info = {k: v for k, v in sd.items() if k not in ("ema", "net", "opt", "student", "student_ema", "target_ema", "anchor_net", "fake_net")} if isinstance(sd, dict) else {}
    info["meta"] = meta
    return net, info


# ---- Shared-canvas conditioning builder (exact match between training, exam, export, and tiling) ----

def prepare_canvas_cond(
    c960: np.ndarray,
    sea_c: np.ndarray,
    scale_meta: dict | None = None,
    blur_s: float = 0.0,
    drain_keep: bool = True,
    apply_blur: bool = False,
    lake_240: np.ndarray | None = None,
    lake_keep: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """From coarse 960 m (M, M) grid `c960` and `sea_c`, build 240 m (4M, 4M) `(sk, sc_eff, cond_sp)`."""
    c_in = np.asarray(c960, dtype=np.float64)
    if apply_blur and blur_s > 0.0:
        c_in = ndimage.gaussian_filter(c_in, float(blur_s), mode="mirror")
    sk = G.up_plan_np(c_in).astype(np.float32)
    sc_eff, hp = G.compute_scale_np(sk, scale_meta=scale_meta, blur_s=blur_s)
    dr_c = G.log_area960(c_in) if drain_keep else np.zeros_like(c_in, dtype=np.float32)
    dr_240 = G.upsample_bilinear_np(dr_c).astype(np.float32)
    oc_240 = G.upsample_mask_np(sea_c).astype(np.float32)
    lk_240 = np.clip(np.asarray(lake_240, dtype=np.float32), 0.0, 1.0) if (lake_240 is not None and lake_keep) else None
    csp = G.build_cond_sp_np(
        sk, hp, sc_eff, dr_240, oc_240,
        blur_s=float(blur_s), keep_hp=1.0, keep_dr=(1.0 if drain_keep else 0.0),
        lake_mask=lk_240, keep_lake=(1.0 if (lake_keep and lake_240 is not None) else 0.0),
    )
    return sk, sc_eff.astype(np.float32), csp


# ---- EDM Denoiser, Guidance, Samplers, and Order-Free Tiling ----

def denoise_g2(net: nn.Module, x: torch.Tensor, sigma: torch.Tensor, cond_sp: torch.Tensor,
               cond_vec: torch.Tensor, sd: float = 1.0, return_feats: bool = False):
    """EDM x0-preconditioned denoiser for 1-channel G2 output (auto-slices cond_sp for legacy 8-ch checkpoints)."""
    s = sigma.view(-1, 1, 1, 1)
    c_skip = sd ** 2 / (s ** 2 + sd ** 2)
    c_out = s * sd / torch.sqrt(s ** 2 + sd ** 2)
    c_in = 1.0 / torch.sqrt(s ** 2 + sd ** 2)
    need_sp = int(getattr(net, "cin", G.SPATIAL_IN)) - int(x.shape[1])
    if cond_sp.shape[1] > need_sp:
        cond_sp = cond_sp[:, :need_sp]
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
        if noise_mid is None:
            g2 = torch.Generator(device="cpu").manual_seed(int(seed) + 1000003)
            z_m = torch.randn((B, G.OUT_CH, H, W), generator=g2).to(dev)
        else:
            z_m = noise_mid
        x_mid = x0_1 + float(sigma_mid) * z_m
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and float(sigma_mid) >= 0.25 and dev.type in ("cuda", "cpu")):
            return denoise_g2(net, x_mid, sig2, cond_sp, cond_vec).float()

    ts = (SMAX ** (1 / 7) + torch.arange(steps, dtype=torch.float32) / (steps - 1) * (SMIN ** (1 / 7) - SMAX ** (1 / 7))) ** 7
    ts = torch.cat([ts, torch.zeros(1)]).to(dev)
    x = noise * ts[0]
    zero_sp = torch.zeros_like(cond_sp) if (guide != 1.0 and guide_net is None) else None
    zero_vec = torch.zeros_like(cond_vec) if (guide != 1.0 and guide_net is None) else None

    def step_fn(xi, ti):
        sig = ti.expand(B)
        use_amp = bool(amp and (float(ti) >= 0.25) and dev.type in ("cuda", "cpu"))
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_amp):
            d = denoise_g2(net, xi, sig, cond_sp, cond_vec).float()
            if guide != 1.0 and (sig_lo <= float(ti) <= sig_hi):
                u = (denoise_g2(guide_net, xi, sig, cond_sp, cond_vec).float() if guide_net is not None
                     else denoise_g2(net, xi, sig, zero_sp, zero_vec).float())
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


def tile_stitch_g2(
    draw_tile_fn,
    full_sk: np.ndarray,
    full_sc: np.ndarray,
    full_csp: np.ndarray,
    seed: int = 11,
    fam_idx: int = -1,
    amount: float = 0.0,
    amount_keep: bool = False,
    reverse_order: bool = False,
) -> np.ndarray:
    """Order-free overlap-tile stitching over a padded shared canvas on the STRIDE=128 lattice."""
    H, W = full_sk.shape
    S = G.STRIDE
    core_sz = G.WIN - 2 * G.HALO
    w2d = _feather_weights_2d(core_sz, G.FEATHER)

    coords = [(ti, tj) for ti in range((H - G.WIN) // S + 1) for tj in range((W - G.WIN) // S + 1)]
    if reverse_order:
        coords.reverse()

    acc = np.zeros((H, W), dtype=np.float64)
    wsum = np.zeros((H, W), dtype=np.float64)
    for ti, tj in coords:
        r0, c0 = ti * S, tj * S
        sk = full_sk[r0:r0 + G.WIN, c0:c0 + G.WIN]
        sc = full_sc[r0:r0 + G.WIN, c0:c0 + G.WIN]
        csp = full_csp[:, r0:r0 + G.WIN, c0:c0 + G.WIN]
        z = G.world_noise(seed, r0, c0, G.WIN, G.WIN, G.OUT_CH)
        tile_h = draw_tile_fn(sk, sc, csp, z, fam_idx=fam_idx, amount=amount, amount_keep=amount_keep)
        core = np.asarray(tile_h, dtype=np.float64)[G.HALO:G.WIN - G.HALO, G.HALO:G.WIN - G.HALO]
        rr0, cc0 = r0 + G.HALO, c0 + G.HALO
        acc[rr0:rr0 + core_sz, cc0:cc0 + core_sz] += core * w2d
        wsum[rr0:rr0 + core_sz, cc0:cc0 + core_sz] += w2d

    valid = wsum > 1e-8
    out = np.zeros((H, W), dtype=np.float64)
    out[valid] = acc[valid] / wsum[valid]
    return out


@torch.no_grad()
def tile_stitch_g2_2step(
    net: nn.Module,
    dev: torch.device,
    full_sk: np.ndarray,
    full_sc: np.ndarray,
    full_csp: np.ndarray,
    scale_meta: dict | None = None,
    seed: int = 11,
    fam_idx: int = -1,
    amount: float = 0.0,
    amount_keep: bool = False,
    sigma_mid: float = SIGMA_MID_2STEP,
    reverse_order: bool = False,
    amp: bool = False,
) -> np.ndarray:
    """Order-free 2-step half-stride lattice fusion on shared canvas conditioning."""
    H, W = full_sk.shape
    S = G.STRIDE
    core_sz = G.WIN - 2 * G.HALO
    w_full = _feather_weights_2d(G.WIN, G.FEATHER * 2)
    w_core = _feather_weights_2d(core_sz, G.FEATHER)

    coords = [(ti, tj) for ti in range((H - G.WIN) // S + 1) for tj in range((W - G.WIN) // S + 1)]
    if reverse_order:
        coords.reverse()

    cv = torch.from_numpy(G.build_cond_vec_np(fam_idx, fam_idx >= 0, amount, amount_keep))[None].to(dev)
    sig1 = torch.full((1,), SMAX, device=dev, dtype=torch.float32)
    sig2 = torch.full((1,), float(sigma_mid), device=dev, dtype=torch.float32)

    acc1 = np.zeros((G.OUT_CH, H, W), dtype=np.float64)
    wsum1 = np.zeros((H, W), dtype=np.float64)
    for ti, tj in coords:
        r0, c0 = ti * S, tj * S
        csp = torch.from_numpy(full_csp[:, r0:r0 + G.WIN, c0:c0 + G.WIN])[None].to(dev)
        z1 = torch.from_numpy(G.world_noise(seed, r0, c0, G.WIN, G.WIN, G.OUT_CH))[None].to(dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type in ("cuda", "cpu")):
            x0_1 = denoise_g2(net, z1 * SMAX, sig1, csp, cv).float()[0].cpu().numpy()
        acc1[:, r0:r0 + G.WIN, c0:c0 + G.WIN] += x0_1.astype(np.float64) * w_full[None]
        wsum1[r0:r0 + G.WIN, c0:c0 + G.WIN] += w_full
    x0_canvas = (acc1 / np.maximum(wsum1[None], 1e-8)).astype(np.float32)

    acc2 = np.zeros((H, W), dtype=np.float64)
    wsum2 = np.zeros((H, W), dtype=np.float64)
    for ti, tj in coords:
        r0, c0 = ti * S, tj * S
        sk = full_sk[r0:r0 + G.WIN, c0:c0 + G.WIN]
        sc = full_sc[r0:r0 + G.WIN, c0:c0 + G.WIN]
        csp = torch.from_numpy(full_csp[:, r0:r0 + G.WIN, c0:c0 + G.WIN])[None].to(dev)
        z2 = G.world_noise(seed + 1000003, r0, c0, G.WIN, G.WIN, G.OUT_CH)
        x_mid = torch.from_numpy(x0_canvas[:, r0:r0 + G.WIN, c0:c0 + G.WIN] + float(sigma_mid) * z2)[None].to(dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and float(sigma_mid) >= 0.25 and dev.type in ("cuda", "cpu")):
            x0_2 = denoise_g2(net, x_mid, sig2, csp, cv).float()[0].cpu().numpy()
        tile_h = G.decode_target_np(x0_2, sk, sc, scale_meta=scale_meta)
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
    meta = default_arch_meta(dry_run=True)
    net = build_g2_net(meta)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    cv = torch.randn(2, G.COND_DIM)
    for _ in range(2):
        opt.zero_grad()
        y, feats = denoise_g2(net, torch.randn(2, G.OUT_CH, 128, 128), torch.tensor([1.0, 4.0]),
                              torch.randn(2, G.COND_SP_CH, 128, 128), cv, return_feats=True)
        assert y.shape == (2, 1, 128, 128)
        assert len(feats) == 4 and [tuple(f.shape[-2:]) for f in feats] == [(64, 64), (32, 32), (16, 16), (8, 8)]
        loss = (y ** 2).mean() + sum((f ** 2).mean() for f in feats) * 0.01
        loss.backward()
        opt.step()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.cemb.parameters()), "cemb no grad"
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.mid1.sp.parameters()), "sp no grad"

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
        assert d_ane < 1e-4 and d_onnx < 1e-4, f"mode mismatch: ane={d_ane}, onnx={d_onnx}"

        H = G.WIN + G.STRIDE
        rng = np.random.default_rng(7)
        c_n = H // G.COARSE_FACTOR
        c960 = rng.normal(800.0, 250.0, size=(c_n, c_n)).astype(np.float32)
        sea_c = np.zeros((c_n, c_n), dtype=np.float32)
        sk, sc, csp = prepare_canvas_cond(c960, sea_c, meta["scale"])
        fwd2 = tile_stitch_g2_2step(net, torch.device("cpu"), sk, sc, csp, meta["scale"], seed=11, reverse_order=False)
        rev2 = tile_stitch_g2_2step(net, torch.device("cpu"), sk, sc, csp, meta["scale"], seed=11, reverse_order=True)
        ord2 = float(np.abs(fwd2 - rev2).max())
        assert ord2 < 1e-12, f"2-step order error: {ord2}"

    full_p = sum(p.numel() for p in build_g2_net(default_arch_meta(dry_run=False)).parameters())
    print(f"g2_net [lv30-mirror 1ch @ {int(G.PLAN_DX)}m] OK | full_params={full_p / 1e6:.2f}M | ane_diff={d_ane:.1e} | onnx_diff={d_onnx:.1e} | ord2={ord2:.1e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    if ap.parse_args().selftest:
        selftest()
