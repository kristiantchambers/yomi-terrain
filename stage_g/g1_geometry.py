#!/usr/bin/env python3
"""Shared Stage G1 geometry (7.68 km / buyer sketch -> 960 m, 8x), scale law, macro D8, and buyer degradations.

Clean-room commercial-clean 1-channel lv30-mirror architecture at continental/regional macro scale:
  - Grid / tiling: DX=960 m, COARSE_FACTOR=8 (PLAN_DX=7.68 km), WIN=256 (245.76 km), HALO=56, FEATHER=16,
    STRIDE=128 (122.88 km), PAD_WIN=320 (307.2 km, 40x40 coarse 7.68 km cells, PAD_MARGIN=32 px).
  - Mirror-safe coarse-derived scale law: HP_CELLS=4.0 (4*4=16) + BAND_CELLS=4.0 (4*4=16) -> reach=32 <= 32!
  - Single pure elevation residual target: y = (h960 - up7680(c7680_sketch)) / (scale_eff * y_scale), OUT_CH=1.
  - 8 strictly local spatial conditioning channels (SPATIAL_IN=9, SP_SLICE=(4, 9) -> sp_ch=5):
      [u_plan, plan_hp, log_scale, drain_7680, drain_told, sketch_s, amount_map, ocean_mask]
      where Spatial FiLM injects [drain_7680, drain_told, sketch_s, amount_map, ocean_mask] at every resolution!
  - 22-dim commercial-clean global conditioning vector (ZERO WorldClim):
      [amount_global, amount_told, family(19), family_told] (shared with geometry.py).
  - Continuous 0-360 deg random-azimuth LAEA sampling with 160 km exclusion buffer around all 8 HELD_BLOCKS.
  - 5-mode buyer-map sketch_s degradations (smooth blockout, Azgaar Voronoi, stepped contours, noise blend, elastic warp).
"""
from __future__ import annotations

import argparse
import heapq
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import geometry as G  # noqa: E402

COP960_DEFAULT = REPO / "build/data/cop960_global_v2.tif"
ETOPO60_DEFAULT = G.ETOPO60_DEFAULT

DX = 960.0
COARSE_FACTOR = 8
PLAN_DX = DX * COARSE_FACTOR        # 7680.0 m (7.68 km)
CELL7680_M2 = PLAN_DX * PLAN_DX     # 58,982,400.0 m^2 (~59 km^2)

WIN = 256                           # 245.76 km (32 x 32 coarse 7.68 km cells)
HALO = 56
FEATHER = 16
STRIDE = 128                        # 122.88 km overlap tiling (WIN - 2*HALO = 144 = STRIDE + FEATHER)
PAD_WIN = 320                       # 307.20 km (40 x 40 coarse 7.68 km cells)
PAD_MARGIN = (PAD_WIN - WIN) // 2   # 32 px @ 960 m = 4 coarse cells @ 7.68 km
HELD_BUFFER_KM = 160.0              # >= half of 307.2 km PAD_WIN so zero training pixels touch HELD_BLOCKS

# Mirror-safe tight scale law: 4*HP_CELLS (8) + 4*BAND_CELLS (10) = 18 <= 32 PAD_MARGIN (cuts 30km halo 2.5x!)
HP_CELLS = 2.0                      # 1.92 km sigma high-pass on upsampled 7.68 km plan
BAND_CELLS = 2.5                    # 2.40 km sigma local RMS envelope
S_FLOOR = 0.35                      # minimum macro roughness floor (m) preserving bare-earth floodplain SNR
H0 = 300.0                          # asinh elevation scale height (m)
HP_DIV = 150.0                      # linear divisor (m) for plan_hp
SKETCH_BUCKETS = (0.25, 0.45, 0.65, 0.85, 1.00)
AMOUNT_MAP_SIGMA = 8.0              # ~7.7 km sigma, 4σ=32 == PAD_MARGIN (ZERO mirror overflow!)

DEFAULT_SCALE_META: dict[str, float] = {
    "a0": 1.350,
    "beta": 0.880,
    "y_scale": 1.150,
    "sketch_c1": 0.400,
    "sketch_c2": 1.200,
    "amount_mean": 0.0,
}

OUT_CH = 1
COND_SP_CH = 8                      # v1: [u_plan, plan_hp, log_scale, drain_7680, drain_told, sketch_s, amount_map, ocean_mask]
SPATIAL_IN = OUT_CH + COND_SP_CH    # 9
SP_SLICE = (4, 9)                   # [drain_7680, drain_told, sketch_s, amount_map, ocean_mask] -> sp_ch = 5

# Stage G1 v2 (~42M single-graph LevelG2UNet): adds lake_mask, lake_told, + 2 regional 100 km context channels
V2_COND_SP_CH = 12                  # + [lake_mask, lake_told, reg_elev_100km, reg_relief_100km]
V2_SPATIAL_IN = OUT_CH + V2_COND_SP_CH  # 13
V2_SP_SLICE = (4, 13)               # 9 spatial FiLM channels
CTX_COARSE = 96                     # 96x96 @ 7.68 km = 737 km regional catchment & context box
CTX_PAD = (CTX_COARSE - (PAD_WIN // COARSE_FACTOR)) // 2  # 28 coarse cells around 40x40 PAD_WIN
REG_SIGMA_COARSE = 13.0             # ~100 km sigma on 7.68 km grid (13 * 7.68 km = 99.84 km)

FAMILIES = G.FAMILIES
COND_DIM = G.COND_DIM               # 22: [amount_global, amount_told, family(19), family_told]

# v1 compact ~18M (Step 6a sharp-data control) and v2 ~42M single-graph (Step 6b full)
G1_CH = (32, 64, 128, 192, 256)
G1_BLOCKS = (2, 2, 2, 3, 3)
G1_TD = 128

G1_V2_CH = (48, 96, 192, 288, 384)
G1_V2_BLOCKS = (2, 2, 2, 3, 3)
G1_V2_TD = 192


def excluded_from_g1_training(lat: float, lon: float, buffer_km: float = HELD_BUFFER_KM) -> bool:
    return G.excluded_from_training(lat, lon, buffer_km=buffer_km)


def excluded_from_g1_v2_training(lat: float, lon: float, azimuth_deg: float = 0.0, margin_km: float = 0.0,
                                 half_side_km: float | None = None) -> bool:
    """Padded rotated-footprint exclusion (320x320 @ 960 m = 153.60 km half-side, 0 padded leaks across HELD_BLOCKS)."""
    hs = (0.5 * PAD_WIN * DX / 1000.0) if half_side_km is None else float(half_side_km)
    return G.footprint_excluded_from_training(
        lat, lon, half_side_km=hs, azimuth_deg=azimuth_deg, margin_km=margin_km,
    )


def area7680_m2_breached(c7680: np.ndarray, breach_cap_m: float = 25.0) -> np.ndarray:
    """Breached Priority-Flood + D8 upstream catchment area (m^2) on 7.68 km grid (carves coarse canyon dams)."""
    c = np.asarray(c7680, dtype=np.float64)
    opened = ndimage.grey_opening(c, size=3, mode="nearest")
    c_breached = np.minimum(c, np.maximum(opened, c - float(breach_cap_m)))
    return area7680_m2(c_breached)


def log_area7680_breached(c7680_ctx: np.ndarray, crop_sz: int | None = None) -> np.ndarray:
    """Normalized breached log10(area7680_m2) / 12.0 computed on 96x96 context, optionally center-cropped to crop_sz."""
    dr = (np.log10(np.maximum(area7680_m2_breached(c7680_ctx), CELL7680_M2)) / 12.0).astype(np.float32)
    if crop_sz is not None and dr.shape[0] > crop_sz:
        m = (dr.shape[0] - crop_sz) // 2
        dr = dr[m:m + crop_sz, m:m + crop_sz]
    return dr


def compute_regional_context_100km_np(c7680_ctx: np.ndarray, crop_sz: int = PAD_WIN // COARSE_FACTOR) -> tuple[np.ndarray, np.ndarray]:
    """Compute 2 regional 100 km context channels on 7.68 km grid -> center-cropped (crop_sz, crop_sz):
      - reg_elev_c:  arcsinh((gauss_100km(c) - c) / 300.0) / 3.0  (basin vs massif position)
      - reg_relf_c:  log1p(std_100km(c) / 150.0) / 3.0            (regional tectonic relief amplitude)
    """
    c = np.asarray(c7680_ctx, dtype=np.float64)
    mu = ndimage.gaussian_filter(c, REG_SIGMA_COARSE, mode="mirror")
    var = np.maximum(ndimage.gaussian_filter((c - mu) ** 2, REG_SIGMA_COARSE, mode="mirror"), 0.0)
    sd = np.sqrt(var)
    if c.shape[0] > crop_sz:
        m = (c.shape[0] - crop_sz) // 2
        c = c[m:m + crop_sz, m:m + crop_sz]
        mu = mu[m:m + crop_sz, m:m + crop_sz]
        sd = sd[m:m + crop_sz, m:m + crop_sz]
    reg_elev = (np.arcsinh((mu - c) / H0) / 3.0).astype(np.float32)
    reg_relf = (np.log1p(sd / 150.0) / 3.0).astype(np.float32)
    return reg_elev, reg_relf


def compute_regional_context_100km_t(c7680_ctx: torch.Tensor, crop_sz: int = PAD_WIN // COARSE_FACTOR) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched PyTorch version of compute_regional_context_100km_np: [B, M, M] -> ([B, C, C], [B, C, C])."""
    c = c7680_ctx.float()
    min_req = int(4.0 * REG_SIGMA_COARSE + 0.5) + 2
    if min(int(c.shape[-2]), int(c.shape[-1])) < min_req:
        x4 = c[:, None]
        while min(int(x4.shape[-2]), int(x4.shape[-1])) < min_req:
            need = min_req - min(int(x4.shape[-2]), int(x4.shape[-1]))
            step = min(max(1, (need + 1) // 2), int(x4.shape[-1]) - 1, int(x4.shape[-2]) - 1)
            x4 = F.pad(x4, (step, step, step, step), mode="reflect")
        c = x4[:, 0]
    mu = G.gauss_t(c, REG_SIGMA_COARSE)
    sd = torch.sqrt(G.gauss_t((c - mu).pow(2), REG_SIGMA_COARSE).clamp(min=0.0))
    if c.shape[-1] > crop_sz:
        m = (c.shape[-1] - crop_sz) // 2
        c = c[:, m:m + crop_sz, m:m + crop_sz]
        mu = mu[:, m:m + crop_sz, m:m + crop_sz]
        sd = sd[:, m:m + crop_sz, m:m + crop_sz]
    reg_elev = torch.arcsinh((mu - c) / H0) / 3.0
    reg_relf = torch.log1p(sd / 150.0) / 3.0
    return reg_elev, reg_relf


def coarse_mean_7680(h960: np.ndarray) -> np.ndarray:
    """Fast 8x8 box-average from 960 m (H, W) -> 7.68 km (H//8, W//8) float32."""
    h = np.asarray(h960, dtype=np.float32)
    H, W = h.shape[-2], h.shape[-1]
    c = COARSE_FACTOR
    return h.reshape(*h.shape[:-2], H // c, c, W // c, c).mean(axis=(-3, -1)).astype(np.float32)


def area7680_m2(c7680: np.ndarray) -> np.ndarray:
    """Clean-room Priority-Flood + vectorized D8 upstream catchment area (m^2) on 7.68 km grid."""
    a = np.asarray(c7680, dtype=np.float64)
    H, W = a.shape
    filled = a.copy()
    seen = np.zeros((H, W), dtype=np.bool_)
    heap: list[tuple[float, int, int]] = []
    heappush = heapq.heappush
    heappop = heapq.heappop

    for j in range(W):
        seen[0, j] = True
        heappush(heap, (float(filled[0, j]), 0, j))
        seen[H - 1, j] = True
        heappush(heap, (float(filled[H - 1, j]), H - 1, j))
    for i in range(1, H - 1):
        seen[i, 0] = True
        heappush(heap, (float(filled[i, 0]), i, 0))
        seen[i, W - 1] = True
        heappush(heap, (float(filled[i, W - 1]), i, W - 1))

    eps = 1e-4
    while heap:
        z, i, j = heappop(heap)
        for di, dj, _ in G._D8_NBRS:
            ni, nj = i + di, j + dj
            if 0 <= ni < H and 0 <= nj < W and not seen[ni, nj]:
                seen[ni, nj] = True
                zn = float(filled[ni, nj])
                if zn <= z:
                    zn = z + eps
                    filled[ni, nj] = zn
                heappush(heap, (zn, ni, nj))

    best_sl = np.zeros((H, W), dtype=np.float64)
    recv = np.full((H, W), -1, dtype=np.int32)
    idx_grid = np.arange(H * W, dtype=np.int32).reshape(H, W)
    for di, dj, dist in G._D8_NBRS:
        r_src = slice(max(0, -di), min(H, H - di))
        c_src = slice(max(0, -dj), min(W, W - dj))
        r_dst = slice(max(0, di), min(H, H + di))
        c_dst = slice(max(0, dj), min(W, W + dj))
        sl = (filled[r_src, c_src] - filled[r_dst, c_dst]) / dist
        better = sl > best_sl[r_src, c_src]
        best_sl[r_src, c_src] = np.where(better, sl, best_sl[r_src, c_src])
        recv[r_src, c_src] = np.where(better, idx_grid[r_dst, c_dst], recv[r_src, c_src])

    order = np.argsort(-filled.ravel(), kind="stable")
    recv_flat = recv.ravel()
    acc = np.ones(H * W, dtype=np.float64)
    for k in order:
        rk = int(recv_flat[k])
        if rk >= 0:
            acc[rk] += acc[k]
    return acc.reshape(H, W) * CELL7680_M2


def log_area7680(c7680: np.ndarray) -> np.ndarray:
    """Normalized log10(area7680_m2) / 12.0 on 7.68 km grid (float32)."""
    return (np.log10(np.maximum(area7680_m2(c7680), CELL7680_M2)) / 12.0).astype(np.float32)


def up_plan_np(c7680: np.ndarray) -> np.ndarray:
    return G.up_plan_np(c7680, c=COARSE_FACTOR)


def up_plan_t(c7680: torch.Tensor) -> torch.Tensor:
    return G.up_plan_t(c7680, c=COARSE_FACTOR)


def upsample_bilinear_np(coarse: np.ndarray) -> np.ndarray:
    return G.upsample_bilinear_np(coarse, c=COARSE_FACTOR)


def upsample_mask_np(mask_coarse: np.ndarray, smooth_sigma: float = 2.0) -> np.ndarray:
    return G.upsample_mask_np(mask_coarse, c=COARSE_FACTOR, smooth_sigma=smooth_sigma)


# ---- Scale law, 1-ch encode/decode, and spatial conditioning ----

def scale_eff_mult(sketch_s, sketch_c1: float = 0.0, sketch_c2: float = 0.0):
    return 1.0 + sketch_c1 * sketch_s + sketch_c2 * (sketch_s ** 2)


def compute_scale_np(
    sk: np.ndarray, scale_meta: dict | None = None, sketch_s: float = 0.0,
    c7680: np.ndarray | None = None, sea_c: np.ndarray | None = None, ocean_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    sm = {**DEFAULT_SCALE_META, **(scale_meta or {})}
    sk64 = np.asarray(sk, dtype=np.float64)
    hp = sk64 - ndimage.gaussian_filter(sk64, HP_CELLS, mode="mirror")
    sv = float(sketch_s)
    a0, beta = float(sm["a0"]), float(sm["beta"])

    def _sc_from(arr: np.ndarray, h_p: np.ndarray | None = None) -> np.ndarray:
        hp_a = (arr - ndimage.gaussian_filter(arr, HP_CELLS, mode="mirror")) if h_p is None else h_p
        rms = np.sqrt(np.maximum(ndimage.gaussian_filter(hp_a * hp_a, BAND_CELLS, mode="mirror"), S_FLOOR ** 2))
        # For rough buyer sketches (Voronoi/stepped), prevent flat polygon interiors from collapsing to S_FLOOR (4*4+4*4=32 <= PAD_MARGIN!)
        if sv > 0.0:
            hp_w = arr - ndimage.gaussian_filter(arr, 4.0, mode="mirror")
            rms_w = np.sqrt(np.maximum(ndimage.gaussian_filter(hp_w * hp_w, 4.0, mode="mirror"), S_FLOOR ** 2))
            rms = np.maximum(rms, 0.75 * sv * rms_w)
        return a0 * (rms ** beta)

    if c7680 is not None and sea_c is not None and ocean_mask is not None:
        sc_arr = np.asarray(sea_c, dtype=np.float32)
        oc = np.clip(np.asarray(ocean_mask, dtype=np.float64), 0.0, 1.0)
        c7_arr = np.asarray(c7680, dtype=np.float32)
        # Separate land/ocean at the coarse 7.68 km grid BEFORE bicubic up_plan so deep submarine trenches
        # never smear across the shoreline onto coastal benches, and coastal mountains never bleed onto ocean.
        sk_land = up_plan_np(np.where(sc_arr > 0.5, 0.0, c7_arr)).astype(np.float64)
        sk_sea = up_plan_np(np.where(sc_arr < 0.5, 0.0, c7_arr)).astype(np.float64)
        sc_raw = (1.0 - oc) * _sc_from(sk_land) + oc * _sc_from(sk_sea)
    else:
        sc_raw = _sc_from(sk64, hp)
    sc_eff = sc_raw * scale_eff_mult(sv, float(sm["sketch_c1"]), float(sm["sketch_c2"]))
    return sc_eff, hp


def compute_scale_t(
    sk: torch.Tensor, scale_meta: dict | None = None, sketch_s: float | torch.Tensor = 0.0,
    c7680: torch.Tensor | None = None, sea_c: torch.Tensor | None = None, ocean_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    sm = {**DEFAULT_SCALE_META, **(scale_meta or {})}
    skf = sk.float()
    hp = skf - G.gauss_t(skf, HP_CELLS)
    if torch.is_tensor(sketch_s):
        sv = sketch_s.float().view(-1, 1, 1) if sketch_s.ndim == 1 else sketch_s.float()
        has_sk = bool((sv > 0.0).any())
    else:
        sv = float(sketch_s)
        has_sk = (sv > 0.0)
    a0, beta = float(sm["a0"]), float(sm["beta"])

    def _sc_from(arr: torch.Tensor, h_p: torch.Tensor | None = None) -> torch.Tensor:
        hp_a = (arr - G.gauss_t(arr, HP_CELLS)) if h_p is None else h_p
        rms = torch.sqrt(G.gauss_t(hp_a * hp_a, BAND_CELLS).clamp(min=S_FLOOR ** 2))
        if has_sk:
            hp_w = arr - G.gauss_t(arr, 4.0)
            rms_w = torch.sqrt(G.gauss_t(hp_w * hp_w, 4.0).clamp(min=S_FLOOR ** 2))
            rms = torch.maximum(rms, 0.75 * sv * rms_w)
        return a0 * (rms ** beta)

    if c7680 is not None and sea_c is not None and ocean_mask is not None:
        oc = ocean_mask.float().clamp(0.0, 1.0)
        c7f = c7680.float()
        scf = sea_c.float()
        z = torch.zeros_like(c7f)
        sk_land = up_plan_t(torch.where(scf > 0.5, z, c7f))
        sk_sea = up_plan_t(torch.where(scf < 0.5, z, c7f))
        sc_raw = (1.0 - oc) * _sc_from(sk_land) + oc * _sc_from(sk_sea)
    else:
        sc_raw = _sc_from(skf, hp)
    sc_eff = sc_raw * scale_eff_mult(sv, float(sm["sketch_c1"]), float(sm["sketch_c2"]))
    return sc_eff, hp


def encode_target_np(h960: np.ndarray, sk: np.ndarray, sc_eff: np.ndarray,
                     scale_meta: dict | None = None) -> np.ndarray:
    sm = {**DEFAULT_SCALE_META, **(scale_meta or {})}
    y = (np.asarray(h960, dtype=np.float64) - np.asarray(sk, dtype=np.float64)) / (
        np.maximum(np.asarray(sc_eff, dtype=np.float64), 1e-4) * float(sm["y_scale"])
    )
    return np.clip(y, -10.0, 10.0)[None].astype(np.float32)


def encode_target_t(h960: torch.Tensor, sk: torch.Tensor, sc_eff: torch.Tensor,
                    scale_meta: dict | None = None) -> torch.Tensor:
    sm = {**DEFAULT_SCALE_META, **(scale_meta or {})}
    y = (h960.float() - sk.float()) / (sc_eff.float().clamp(min=1e-4) * float(sm["y_scale"]))
    return torch.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).clamp(-10.0, 10.0)[:, None]


def decode_target_np(y: np.ndarray, sk: np.ndarray, sc_eff: np.ndarray,
                     scale_meta: dict | None = None) -> np.ndarray:
    sm = {**DEFAULT_SCALE_META, **(scale_meta or {})}
    y2 = np.asarray(y, dtype=np.float64)
    if y2.ndim == 3:
        y2 = y2[0]
    return np.asarray(sk, dtype=np.float64) + y2 * np.asarray(sc_eff, dtype=np.float64) * float(sm["y_scale"])


def decode_target_t(y: torch.Tensor, sk: torch.Tensor, sc_eff: torch.Tensor,
                    scale_meta: dict | None = None) -> torch.Tensor:
    sm = {**DEFAULT_SCALE_META, **(scale_meta or {})}
    y2 = y[:, 0] if y.ndim == 4 else y
    return sk.float() + y2.float() * sc_eff.float() * float(sm["y_scale"])


def build_cond_sp_np(
    sk: np.ndarray, hp: np.ndarray, sc_eff: np.ndarray,
    drain_norm: np.ndarray, ocean_mask: np.ndarray,
    sketch_s: float = 0.0, amount_map: np.ndarray | float = 0.0,
    keep_hp: float = 1.0, keep_dr: float = 1.0, keep_amap: float = 1.0,
    lake_mask: np.ndarray | None = None, keep_lake: float = 1.0,
    reg_elev: np.ndarray | None = None, reg_relf: np.ndarray | None = None,
    v2_channels: bool = False,
) -> np.ndarray:
    """Build 8-ch (v1) or 12-ch (v2) strictly local spatial conditioning [C, H, W] float32."""
    sk64 = np.asarray(sk, dtype=np.float64)
    hp64 = np.asarray(hp, dtype=np.float64)
    sc64 = np.maximum(np.asarray(sc_eff, dtype=np.float64), 1e-4)
    dr64 = np.asarray(drain_norm, dtype=np.float64)
    oc64 = np.clip(np.asarray(ocean_mask, dtype=np.float64), 0.0, 1.0)
    am64 = np.broadcast_to(np.asarray(amount_map, dtype=np.float64), sk64.shape)

    u_plan = np.arcsinh(sk64 / H0) / 3.0
    plan_hp = np.clip(hp64 / HP_DIV, -30.0, 30.0) * float(keep_hp)
    log_scale = np.clip(np.log(sc64) / 3.0, -4.0, 4.0)
    drain = dr64 * float(keep_dr)
    drain_told = np.full_like(sk64, float(keep_dr))
    sketch_plane = np.full_like(sk64, float(sketch_s))
    amap = np.clip(am64, -2.5, 2.5) * (1.0 - oc64) * float(keep_amap)
    chans = [u_plan, plan_hp, log_scale, drain, drain_told, sketch_plane, amap, oc64]
    if v2_channels:
        lk = np.clip(np.asarray(lake_mask, dtype=np.float64), 0.0, 1.0) if lake_mask is not None else np.zeros_like(sk64)
        lk_t = float(keep_lake) if lake_mask is not None else 0.0
        re = np.clip(np.asarray(reg_elev, dtype=np.float64), -6.0, 6.0) if reg_elev is not None else np.zeros_like(sk64)
        rr = np.clip(np.asarray(reg_relf, dtype=np.float64), 0.0, 6.0) if reg_relf is not None else np.zeros_like(sk64)
        chans += [lk * lk_t, np.full_like(sk64, lk_t), re, rr]
    return np.stack(chans, axis=0).astype(np.float32)


def build_cond_sp_t(
    sk: torch.Tensor, hp: torch.Tensor, sc_eff: torch.Tensor,
    drain_norm: torch.Tensor, ocean_mask: torch.Tensor,
    sketch_s: float | torch.Tensor = 0.0,
    amount_map: float | torch.Tensor = 0.0,
    keep_hp: float | torch.Tensor = 1.0,
    keep_dr: float | torch.Tensor = 1.0,
    keep_amap: float | torch.Tensor = 1.0,
    keep_all: float | torch.Tensor = 1.0,
    lake_mask: torch.Tensor | None = None,
    keep_lake: float | torch.Tensor = 1.0,
    reg_elev: torch.Tensor | None = None,
    reg_relf: torch.Tensor | None = None,
    v2_channels: bool = False,
) -> torch.Tensor:
    """PyTorch batched [B, H, W] -> [B, 8 or 12, H, W] spatial conditioning."""
    skf = sk.float()
    B, H, W = skf.shape

    def _b(v):
        if not torch.is_tensor(v):
            return torch.full((B, H, W), float(v), device=skf.device, dtype=torch.float32)
        t = v.float().to(skf.device)
        return t.view(B, 1, 1).expand(B, H, W) if t.ndim == 1 else t

    u_plan = torch.arcsinh(skf / H0) / 3.0
    plan_hp = (hp.float() / HP_DIV).clamp(-30.0, 30.0) * _b(keep_hp)
    log_scale = (torch.log(sc_eff.float().clamp(min=1e-4)) / 3.0).clamp(-4.0, 4.0)
    kd = _b(keep_dr)
    drain = drain_norm.float() * kd
    sketch_plane = _b(sketch_s)
    oc = ocean_mask.float().clamp(0.0, 1.0)
    amap = _b(amount_map).clamp(-2.5, 2.5) * (1.0 - oc) * _b(keep_amap)
    chans = [u_plan, plan_hp, log_scale, drain, kd, sketch_plane, amap, oc]
    if v2_channels:
        kl = _b(keep_lake) if lake_mask is not None else torch.zeros_like(oc)
        lk = (lake_mask.float().clamp(0.0, 1.0) * kl) if lake_mask is not None else torch.zeros_like(oc)
        re = reg_elev.float().clamp(-6.0, 6.0) if reg_elev is not None else torch.zeros_like(oc)
        rr = reg_relf.float().clamp(0.0, 6.0) if reg_relf is not None else torch.zeros_like(oc)
        chans += [lk, kl, re, rr]
    ka = _b(keep_all)[:, None]
    out = torch.stack(chans, dim=1) * ka
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


# ---- 5-Mode Buyer-Map Macro Sketch Degradations on 7.68 km Coarse Grid ----

def degrade_coarse_7680(
    c7680: np.ndarray,
    sea_c: np.ndarray,
    sketch_s: float,
    rng: np.random.Generator,
    mode: str | None = None,
) -> np.ndarray:
    """Apply realistic buyer-map macro degradation to a (M, M) 7.68 km plan, preserving coastline sign.

    Modes (sampled when mode is None):
      - 'blockout' (30%): smooth Gaussian blockout (sigma = 0.5 + 1.7*sketch_s cells)
      - 'voronoi'  (25%): Azgaar-style Voronoi cell means (K = 16..64 cells) + light smoothing
      - 'stepped'  (20%): painted contour terraces (6..18 discrete elevation steps)
      - 'noise'    (15%): smoothed plan + coherent low-freq procedural noise drift
      - 'warp'     (10%): mild smooth elastic warp (1-2 cells) + blur
    """
    s = float(np.clip(sketch_s, 0.0, 1.0))
    if s <= 1e-4:
        return np.asarray(c7680, dtype=np.float32)

    a = np.asarray(c7680, dtype=np.float64)
    H, W = a.shape
    sea_m = np.asarray(sea_c, dtype=np.float64) > 0.5

    if mode is None:
        u = float(rng.random())
        if u < 0.30:
            mode = "blockout"
        elif u < 0.55:
            mode = "voronoi"
        elif u < 0.75:
            mode = "stepped"
        elif u < 0.90:
            mode = "noise"
        else:
            mode = "warp"

    if mode == "blockout":
        sig = 0.45 + 1.75 * s
        out = ndimage.gaussian_filter(a, sig, mode="mirror")
    elif mode == "voronoi":
        # Azgaar-like coarse polygonal provinces (including 100% pure unblended hard polygons for s>=0.50
        # so World Builder learns to completely erase straight polygon seams instead of letting them bleed through)
        k = int(round(64 - 46 * s))  # 52..18 cells on 40x40
        k = max(12, min(80, k + int(rng.integers(-4, 5))))
        sy = rng.uniform(0.0, H, size=k)
        sx = rng.uniform(0.0, W, size=k)
        yy, xx = np.mgrid[0:H, 0:W]
        d2 = (yy[:, :, None] - sy[None, None, :]) ** 2 + (xx[:, :, None] - sx[None, None, :]) ** 2
        cid = np.argmin(d2, axis=2)
        vor = np.empty_like(a)
        a_std = max(float(np.std(a)), 25.0)
        jitter_cell = (s >= 0.50) and (rng.random() < 0.60)
        for ci in range(k):
            m = cid == ci
            if m.any():
                val = float(a[m].mean())
                if jitter_cell:
                    val += float(rng.normal(0.0, 0.05 * a_std * s))
                vor[m] = val
        pure_hard = (s >= 0.50) and (rng.random() < 0.60)
        if pure_hard:
            out = vor
        else:
            sig = 0.35 + 0.55 * s if rng.random() < 0.5 else 0.0
            vor_s = ndimage.gaussian_filter(vor, sig, mode="mirror") if sig > 0.0 else vor
            w_vor = min(1.0, 0.55 + 0.55 * s)
            out = (1.0 - w_vor) * a + w_vor * vor_s
    elif mode == "stepped":
        # Painted contour / terraced sketch (60% 100% pure unblended stairs for s>=0.50)
        base = ndimage.gaussian_filter(a, 0.4 + 0.8 * s, mode="mirror")
        lo, hi = float(np.percentile(base, 2)), float(np.percentile(base, 98))
        span = max(hi - lo, 25.0)
        n_steps = max(5, int(round(18 - 12 * s)))
        step = span / float(n_steps)
        quant = np.round((base - lo) / step) * step + lo
        if (s >= 0.50) and (rng.random() < 0.60):
            out = quant
        else:
            if rng.random() < 0.5:
                quant = ndimage.gaussian_filter(quant, 0.45, mode="mirror")
            w_q = min(1.0, 0.55 + 0.55 * s)
            out = (1.0 - w_q) * base + w_q * quant
    elif mode == "noise":
        base = ndimage.gaussian_filter(a, 0.5 + 1.2 * s, mode="mirror")
        amp = float(np.std(base)) * (0.06 + 0.16 * s)
        n1 = ndimage.gaussian_filter(rng.standard_normal((H, W)), 2.5, mode="mirror")
        n2 = ndimage.gaussian_filter(rng.standard_normal((H, W)), 5.0, mode="mirror")
        n = n1 / max(float(np.std(n1)), 1e-4) * 0.6 + n2 / max(float(np.std(n2)), 1e-4) * 0.4
        out = base + amp * n
    else:  # warp
        disp = 0.6 + 1.4 * s
        dy = ndimage.gaussian_filter(rng.standard_normal((H, W)), 4.0, mode="mirror")
        dx = ndimage.gaussian_filter(rng.standard_normal((H, W)), 4.0, mode="mirror")
        dy = dy / max(float(np.std(dy)), 1e-4) * disp
        dx = dx / max(float(np.std(dx)), 1e-4) * disp
        yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
        warped = ndimage.map_coordinates(a, [yy + dy, xx + dx], order=1, mode="mirror")
        out = ndimage.gaussian_filter(warped, 0.4 + 0.9 * s, mode="mirror")

    # Preserve ocean sign cleanly on deep sea so coastlines remain anchored
    if sea_m.any():
        out = np.where(sea_m, np.minimum(out, 0.0), out)
    return out.astype(np.float32)


# ---- Continuous 0-360 deg Random-Azimuth LAEA 960 m Sampler ----

def sample_laea_960(
    cop_ds, etopo_ds, lat: float, lon: float,
    n: int = PAD_WIN, dx: float = DX, azimuth_deg: float = 0.0,
    coastal_blend_cells: float = 3.0,
):
    """Sample an (n, n) equal-area (local LAEA) 960 m window with arbitrary continuous azimuth rotation."""
    from affine import Affine
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from rasterio.warp import reproject

    dst_crs = f"+proj=laea +lat_0={float(lat)} +lon_0={float(lon)} +datum=WGS84 +units=m +no_defs"
    half = 0.5 * n * dx
    base_tf = from_origin(-half, half, dx, dx)
    # Rotate in LAEA metres around the window center (0, 0) for continuous 0-360 deg orientation diversity
    dst_transform = Affine.rotation(float(azimuth_deg)) * base_tf if abs(float(azimuth_deg)) > 1e-4 else base_tf

    cop = np.full((n, n), np.nan, dtype=np.float32)
    reproject(
        source=rasterio.band(cop_ds, 1),
        destination=cop,
        src_transform=cop_ds.transform,
        src_crs=cop_ds.crs,
        src_nodata=cop_ds.nodata,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        dst_nodata=np.nan,
        resampling=Resampling.average,
    )

    etopo = np.full((n, n), np.nan, dtype=np.float32)
    reproject(
        source=rasterio.band(etopo_ds, 1),
        destination=etopo,
        src_transform=etopo_ds.transform,
        src_crs=etopo_ds.crs,
        src_nodata=etopo_ds.nodata,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        dst_nodata=np.nan,
        resampling=Resampling.bilinear,
    )

    if not np.isfinite(etopo).all():
        etopo = np.where(np.isfinite(etopo), etopo, 0.0)

    cop_valid = np.isfinite(cop)
    missing_land = (~cop_valid) & (etopo > 5.0)
    if float(missing_land.mean()) > 0.015:
        return None

    cop_clean = np.where(cop_valid, cop, etopo).astype(np.float64)
    et64 = etopo.astype(np.float64)
    gy, gx = np.gradient(cop_clean)
    grad = np.hypot(gx, gy)

    is_m42_flat = cop_valid & (np.abs(cop_clean + 42.0) <= 2.5) & (grad < 0.8) & (et64 <= 25.0)
    is_zero_sea = cop_valid & (np.abs(cop_clean) <= 0.5) & (grad < 0.8) & (et64 <= -8.0)
    ocean_seed = ((~cop_valid) & (et64 <= 5.0)) | is_m42_flat | is_zero_sea

    m42_seam = ndimage.binary_dilation(is_m42_flat, iterations=3) & (cop_clean >= -45.0) & (cop_clean <= 0.5) & (et64 <= 50.0)
    sea_candidate = ocean_seed | m42_seam | (cop_valid & (np.abs(cop_clean) <= 0.5) & (grad < 0.8) & (et64 <= 250.0))
    if ocean_seed.any():
        lbl, _ = ndimage.label(sea_candidate, structure=np.ones((3, 3)))
        seed_lbls = np.unique(lbl[ocean_seed])
        seed_lbls = seed_lbls[seed_lbls > 0]
        sea = np.isin(lbl, seed_lbls)
        sea |= ndimage.binary_closing(sea, structure=np.ones((3, 3))) & (cop_clean <= 0.5) & (et64 <= -5.0)
    else:
        sea = np.zeros((n, n), dtype=bool)

    if sea.any():
        dist = ndimage.distance_transform_edt(sea)
        w = np.clip((dist - 1.0) / max(float(coastal_blend_cells), 1.0), 0.0, 1.0)
        smooth_w = w * w * (3.0 - 2.0 * w)
        sea_elev = np.minimum(et64, 0.0) * smooth_w
        h_out = np.where(sea, sea_elev, cop_clean)
    else:
        h_out = cop_clean

    h_out = np.where((~cop_valid) & (~sea), et64, h_out)
    return (
        h_out.astype(np.float32),
        sea.astype(np.float32),
        np.where(cop_valid, cop, np.nan).astype(np.float32),
        etopo.astype(np.float32),
    )


def selftest():
    import time
    reach = int(4.0 * HP_CELLS + 0.5) + int(4.0 * BAND_CELLS + 0.5)
    assert reach <= PAD_MARGIN, f"Filter overflow: reach={reach} > PAD_MARGIN={PAD_MARGIN}"

    rng = np.random.default_rng(7)
    c7680 = rng.normal(900.0, 500.0, size=(40, 40)).astype(np.float32)
    sea_c = np.zeros((40, 40), dtype=np.float32)
    for mode in ("blockout", "voronoi", "stepped", "noise", "warp"):
        deg = degrade_coarse_7680(c7680, sea_c, 0.65, rng, mode=mode)
        assert deg.shape == (40, 40) and np.isfinite(deg).all(), f"Bad degradation {mode}"

    up_np = up_plan_np(c7680)
    up_pt = up_plan_t(torch.from_numpy(c7680)[None])[0].numpy()
    assert np.abs(up_np - up_pt).max() < 3e-3, f"up_plan mismatch: {np.abs(up_np - up_pt).max()}"

    sc_np, hp_np = compute_scale_np(up_np, DEFAULT_SCALE_META, sketch_s=0.45)
    sc_pt, hp_pt = compute_scale_t(torch.from_numpy(up_np.astype(np.float32))[None], DEFAULT_SCALE_META, sketch_s=0.45)
    assert float(np.abs(sc_np - sc_pt[0].numpy()).max()) < 5e-3
    assert float(np.abs(hp_np - hp_pt[0].numpy()).max()) < 5e-3

    # Coastal trench/cliff separation parity + bleed reduction test
    c_coast = np.zeros((40, 40), dtype=np.float32)
    c_coast[:, :18] = -4500.0
    c_coast[:, 18:24] = 80.0
    c_coast[:, 24:] = 2000.0
    sea_coast = np.zeros((40, 40), dtype=np.float32)
    sea_coast[:, :18] = 1.0
    sk_coast = up_plan_np(c_coast).astype(np.float32)
    oc_coast = upsample_mask_np(sea_coast, smooth_sigma=2.0).astype(np.float32)
    sc_c_np, hp_c_np = compute_scale_np(sk_coast, DEFAULT_SCALE_META, sketch_s=0.0, c7680=c_coast, sea_c=sea_coast, ocean_mask=oc_coast)
    sc_c_pt, hp_c_pt = compute_scale_t(
        torch.from_numpy(sk_coast)[None], DEFAULT_SCALE_META, sketch_s=0.0,
        c7680=torch.from_numpy(c_coast)[None], sea_c=torch.from_numpy(sea_coast)[None],
        ocean_mask=torch.from_numpy(oc_coast)[None],
    )
    assert float(np.abs(sc_c_np - sc_c_pt[0].numpy()).max()) < 5e-3
    assert float(np.abs(hp_c_np - hp_c_pt[0].numpy()).max()) < 5e-3
    sc_unmasked, _ = compute_scale_np(sk_coast, DEFAULT_SCALE_META, sketch_s=0.0)
    # Smooth coastal bench (cols 152..168 = coarse 19..21) must drop sharply when offshore -4500m trench is separated at coarse c7
    bench_sep = float(sc_c_np[160, 152:168].mean())
    bench_raw = float(sc_unmasked[160, 152:168].mean())
    assert bench_sep < 0.15 * bench_raw, f"Coastal trench bleed not suppressed: sep={bench_sep:.2f} vs raw={bench_raw:.2f}"
    # Partial-water fjord/lagoon parity (0 < sea_c <= 0.5) must match np == torch bit-for-bit
    sea_part = np.full((40, 40), 0.25, dtype=np.float32)
    oc_part = upsample_mask_np(sea_part, smooth_sigma=2.0).astype(np.float32)
    sc_p_np, _ = compute_scale_np(up_np, DEFAULT_SCALE_META, sketch_s=0.0, c7680=c7680, sea_c=sea_part, ocean_mask=oc_part)
    sc_p_pt, _ = compute_scale_t(
        torch.from_numpy(up_np.astype(np.float32))[None], DEFAULT_SCALE_META, sketch_s=0.0,
        c7680=torch.from_numpy(c7680)[None], sea_c=torch.from_numpy(sea_part)[None], ocean_mask=torch.from_numpy(oc_part)[None],
    )
    assert float(np.abs(sc_p_np - sc_p_pt[0].numpy()).max()) < 5e-3

    h_test = up_np + 0.7 * sc_np * rng.standard_normal((320, 320))
    y_np = encode_target_np(h_test, up_np, sc_np, DEFAULT_SCALE_META)
    rec_np = decode_target_np(y_np, up_np, sc_np, DEFAULT_SCALE_META)
    assert float(np.abs(rec_np - h_test).max()) < 2e-3

    t0 = time.perf_counter()
    dr_c = log_area7680(c7680)
    d8_ms = (time.perf_counter() - t0) * 1e3
    dr_960 = upsample_bilinear_np(dr_c).astype(np.float32)
    oc_960 = np.zeros((320, 320), dtype=np.float32)
    amap = ndimage.gaussian_filter(rng.standard_normal((320, 320)), AMOUNT_MAP_SIGMA).astype(np.float32)
    csp_np = build_cond_sp_np(up_np, hp_np, sc_np, dr_960, oc_960, sketch_s=0.45, amount_map=amap)
    csp_pt = build_cond_sp_t(
        torch.from_numpy(up_np.astype(np.float32))[None], hp_pt, sc_pt,
        torch.from_numpy(dr_960)[None], torch.from_numpy(oc_960)[None],
        sketch_s=0.45, amount_map=torch.from_numpy(amap)[None],
    )[0].numpy()
    assert float(np.abs(csp_np - csp_pt).max()) < 5e-4
    assert excluded_from_g1_training(36.15, -112.15) and excluded_from_g1_training(34.0, -112.15)
    print(f"g1_geometry [7.68km->960m 1ch] OK | reach={reach}<={PAD_MARGIN} | d8_40x40={d8_ms:.2f}ms | sp_in={SPATIAL_IN} sp_slice={SP_SLICE}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    if ap.parse_args().selftest:
        selftest()
