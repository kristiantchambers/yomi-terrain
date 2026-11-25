#!/usr/bin/env python3
"""Shared Stage G geometry, targets, detrended spread, held-out blocks, and mosaic/ETOPO reader.

Single source of truth for G2 (960 m -> 240 m level, 4x):
  - Window / tiling geometry: WIN=256 (61.44 km), HALO=56, FEATHER=16, STRIDE=128 (kept [56:200] = 144 px).
  - Plane-detrended spread S_m over 4x4 (960 m) blocks.
  - Metric pm-anchored target encoding / decoding (zero 960 m mean drift at s=0).
  - Strictly local spatial conditioning (no window-global mean/std statistics) + world-hashed noise.
  - 8 contiguous held-out macro-blocks (6 <= 60 deg, 2 > 60 deg) with 50 km exclusion buffer.
  - Local LAEA 240 m reader combining cop240_global.tif + ETOPO 2022 60s with coastal artifact cleanup.

    ~/Code/Pilgrim/build/td-venv/bin/python stage_g/geometry.py --selftest
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

REPO = Path(__file__).resolve().parents[1]
PILGRIM_REPO = Path("/Users/krisalberic/Code/Pilgrim")
COP240_DEFAULT = PILGRIM_REPO / "build/td-train/cop240_global.tif"
ETOPO60_DEFAULT = REPO / "build/data/etopo_60s_surface.tif"

DX = 240.0
COARSE_FACTOR = 4
PLAN_DX = DX * COARSE_FACTOR   # 960.0 m

WIN = 256                      # 61.44 km (64 x 64 coarse 960 m cells)
HALO = 56
FEATHER = 16
STRIDE = 128                   # WIN - 2*HALO = 144 = STRIDE + FEATHER; multiple of 2^4 = 16
PAD_WIN = 320                  # 80 x 80 coarse 960 m cells = 76.80 km (32 px margin >= 4*PLAN_HP_SIGMA=16)

H0 = 75.0                      # asinh scale height (m) for altitude context & metric plan HP
BAND_SIGMA = 4.0               # 960 m Gaussian (retained for multi-band exam diagnostics)
PLAN_HP_SIGMA = 4.0            # 960 m local high-pass on upsampled plan (4*sigma=16 <= random-crop margin)
SPREAD_SMOOTH_SIGMA = 1.0      # tight bilinear+Gaussian upsampling preserving sharp mesa/cliff transitions

S_M_FLOOR = 1.0                # minimum detrended spread (m)
S_U_FLOOR = 0.005              # retained for diagnostics (unused in linear metric residual)
LOGS_MEAN = 2.2                # log(S_m) centering at 960 m (~9 m global land)
LOGS_STD = 1.4
BASE_SCALE_A = 20.0            # elevation-invariant asinh(delta_m / (A + B*s)) scale for s>0 y_base
BASE_SCALE_B = 140.0
RES_SCALE = 1.50               # scale for metric y_res = (h - pm_clean) / (S_m * RES_SCALE) so std(y_res) ~ 1.0

OUT_CH = 3                     # [y_base, y_res, y_logS]
COND_SP_CH = 7                 # [u_plan_norm, u_plan_hp, log_spread, spread_told, strength_s, ocean_mask, plan_slope_norm]
SPATIAL_IN = OUT_CH + COND_SP_CH  # 10
SP_SLICE = (5, 9)              # [log_spread, spread_told, strength_s, ocean_mask] in 10-ch input

FAMILIES = [
    "canyon", "glacial", "karst", "karst_plateau", "sandstone_hills", "basin_and_range", "sandstone_pillars",
    "badlands", "volcanic_islands", "sand_sea", "table_mountains", "granite_domes", "shield_lake_country",
    "volcanic_highlands", "fjords", "limestone_downs", "shale_hills", "plains", "start_valley",
]
COND_DIM = len(FAMILIES) + 3   # 19 family onehot + family_told + strength_global + spread_told_global = 22

# 8 contiguous held-out macro-blocks (500-1000 km scale): 6 <= 60 deg, 2 > 60 deg
# (name, lat_min, lat_max, lon_min, lon_max, above_60)
HELD_BLOCKS = [
    ("colorado_plateau",  35.0,  40.0, -114.0, -109.0, False),
    ("alps_dolomites",    44.5,  48.0,    6.0,   12.5, False),
    ("himalaya_tibet",    27.0,  31.5,   83.5,   89.5, False),
    ("guilin_karst",      22.5,  26.5,  107.0,  112.0, False),
    ("sahara_tassili",    21.5,  26.5,    6.5,   12.5, False),
    ("andes_coast",      -23.5, -18.5,  -71.5,  -66.0, False),
    ("norway_fjords_gt60", 60.5, 65.5,    4.5,   13.0, True),
    ("alaska_brooks_gt60", 62.0, 67.0, -153.0, -143.0, True),
]


def norm_family(fam: str | None) -> str:
    if not fam:
        return ""
    s = str(fam).strip().lower().replace(" ", "_").replace("-", "_")
    return s if s in FAMILIES else ""


def excluded_from_training(lat: float, lon: float, buffer_km: float = 50.0) -> bool:
    """True if (lat, lon) lies inside or within buffer_km of any of the 8 contiguous held-out macro-blocks."""
    if not (math.isfinite(lat) and math.isfinite(lon)):
        return True
    dlat = buffer_km / 111.0
    dlon = buffer_km / max(111.0 * math.cos(math.radians(float(lat))), 15.0)
    for _, la0, la1, lo0, lo1, _ in HELD_BLOCKS:
        if (la0 - dlat) <= lat <= (la1 + dlat) and (lo0 - dlon) <= lon <= (lo1 + dlon):
            return True
    return False


# ---- Plane-detrended spread (240 m -> 960 m plan) ----

_DETREND_COORD = np.arange(COARSE_FACTOR, dtype=np.float64) - 0.5 * (COARSE_FACTOR - 1.0)
_DETREND_YY, _DETREND_XX = np.meshgrid(_DETREND_COORD, _DETREND_COORD, indexing="ij")
_DETREND_XX_NORM = float(np.sum(_DETREND_XX ** 2))
_DETREND_YY_NORM = float(np.sum(_DETREND_YY ** 2))


def detrended_spread_240_to_plan(h240: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute (plan_mean_m, plan_spread_m) on 4x4 (960 m) cells from 240 m heights.

    `plan_spread_m` is the exact RMS residual about the least-squares plane z = a + by*y + bx*x
    fitted inside each 4x4 block (identically zero on any tilted linear ramp).
    """
    h = np.asarray(h240, dtype=np.float64)
    H, W = h.shape
    c = COARSE_FACTOR
    if H % c != 0 or W % c != 0:
        raise ValueError(f"Expected multiples of {c}, got {h.shape}")
    mh, mw = H // c, W // c
    blocks = h.reshape(mh, c, mw, c).transpose(0, 2, 1, 3)  # (mh, mw, 4, 4)
    mean = blocks.mean(axis=(-2, -1))
    bx = np.sum(blocks * _DETREND_XX, axis=(-2, -1)) / _DETREND_XX_NORM
    by = np.sum(blocks * _DETREND_YY, axis=(-2, -1)) / _DETREND_YY_NORM
    plane = mean[..., None, None] + by[..., None, None] * _DETREND_YY + bx[..., None, None] * _DETREND_XX
    res = blocks - plane
    spread = np.sqrt(np.maximum(np.mean(res ** 2, axis=(-2, -1)), 0.0))
    return mean, spread


def reconstruct_sea_plan_np(h240: np.ndarray, sea_coarse: np.ndarray) -> np.ndarray:
    """Return sea mask at (H//COARSE_FACTOR, W//COARSE_FACTOR); refines legacy 1.92 km masks cleanly via h240 <= 0."""
    H, W = h240.shape[-2], h240.shape[-1]
    mh, mw = H // COARSE_FACTOR, W // COARSE_FACTOR
    sc = np.asarray(sea_coarse, dtype=np.float32)
    if sc.shape == (mh, mw):
        return sc
    r_h = H // sc.shape[0]
    r_w = W // sc.shape[1]
    near_sea = np.repeat(np.repeat(sc > 0.02, r_h, axis=0), r_w, axis=1)
    sea240 = ((np.asarray(h240) <= 0.0) & near_sea).astype(np.float32)
    return sea240.reshape(mh, COARSE_FACTOR, mw, COARSE_FACTOR).mean(axis=(1, 3)).astype(np.float32)


# ---- Separable cubic B-spline & linear spread upsampling (960 m -> 240 m) ----

_UP_CACHE: dict[tuple, np.ndarray | torch.Tensor] = {}


def _build_cubic_up_matrix(m: int, c: int = COARSE_FACTOR) -> np.ndarray:
    n = m * c
    u = (np.arange(n, dtype=np.float64) + 0.5) / c - 0.5
    M = np.zeros((n, m), dtype=np.float64)
    eye = np.eye(m, dtype=np.float64)
    for j in range(m):
        coef = ndimage.spline_filter1d(eye[j], order=3, mode="grid-mirror")
        M[:, j] = ndimage.map_coordinates(coef, [u], order=3, mode="grid-mirror", prefilter=False)
    return M


def _build_linear_up_matrix(m: int, c: int = COARSE_FACTOR) -> np.ndarray:
    n = m * c
    u = np.clip((np.arange(n, dtype=np.float64) + 0.5) / c - 0.5, 0.0, max(m - 1, 0))
    M = np.zeros((n, m), dtype=np.float64)
    i0 = np.floor(u).astype(np.int64)
    i1 = np.minimum(i0 + 1, m - 1)
    w = u - i0
    idx = np.arange(n)
    M[idx, i0] += (1.0 - w)
    M[idx, i1] += w
    return M


def up_plan_np(plan_mean: np.ndarray, c: int = COARSE_FACTOR) -> np.ndarray:
    """Separable cubic B-spline upsampling (..., M, M) 960 m -> (..., 4M, 4M) 240 m."""
    a = np.asarray(plan_mean, dtype=np.float64)
    mh, mw = a.shape[-2], a.shape[-1]
    for m in (mh, mw):
        if ("cub_np", m, c) not in _UP_CACHE:
            _UP_CACHE[("cub_np", m, c)] = _build_cubic_up_matrix(m, c)
    Mh = _UP_CACHE[("cub_np", mh, c)]
    Mw = _UP_CACHE[("cub_np", mw, c)]
    return np.matmul(np.matmul(Mh, a), Mw.T)


def up_plan_t(plan_mean: torch.Tensor, c: int = COARSE_FACTOR) -> torch.Tensor:
    """Separable cubic B-spline upsampling in PyTorch: (..., M, M) -> (..., 4M, 4M) float32."""
    mh, mw = int(plan_mean.shape[-2]), int(plan_mean.shape[-1])
    dev_key = str(plan_mean.device)
    for m in (mh, mw):
        key = ("cub_pt", m, c, dev_key)
        if key not in _UP_CACHE:
            _UP_CACHE[key] = torch.from_numpy(_build_cubic_up_matrix(m, c).astype(np.float32)).to(plan_mean.device)
    Mh = _UP_CACHE[("cub_pt", mh, c, dev_key)]
    Mw = _UP_CACHE[("cub_pt", mw, c, dev_key)]
    return torch.matmul(torch.matmul(Mh, plan_mean.float()), Mw.t())


def upsample_spread_np(plan_spread: np.ndarray, c: int = COARSE_FACTOR,
                       smooth_sigma: float = SPREAD_SMOOTH_SIGMA) -> np.ndarray:
    """Bilinear + Gaussian(sigma=2.0) upsampling of coarse spread to 240 m, clamped >= S_M_FLOOR."""
    a = np.asarray(plan_spread, dtype=np.float64)
    mh, mw = a.shape[-2], a.shape[-1]
    for m in (mh, mw):
        if ("lin_np", m, c) not in _UP_CACHE:
            _UP_CACHE[("lin_np", m, c)] = _build_linear_up_matrix(m, c)
    Mh = _UP_CACHE[("lin_np", mh, c)]
    Mw = _UP_CACHE[("lin_np", mw, c)]
    up = np.matmul(np.matmul(Mh, a), Mw.T)
    if smooth_sigma > 0.0:
        if up.ndim == 2:
            up = ndimage.gaussian_filter(up, smooth_sigma, mode="mirror")
        else:
            up = ndimage.gaussian_filter(up, (0.0,) * (up.ndim - 2) + (smooth_sigma, smooth_sigma), mode="mirror")
    return np.maximum(up, S_M_FLOOR)


def upsample_spread_t(plan_spread: torch.Tensor, c: int = COARSE_FACTOR,
                      smooth_sigma: float = SPREAD_SMOOTH_SIGMA) -> torch.Tensor:
    """PyTorch bilinear + reflect-Gaussian upsampling of coarse spread [B, M, M] -> [B, 8M, 8M]."""
    x = plan_spread.float()
    squeeze = x.ndim == 2
    if squeeze:
        x = x[None]
    up = F.interpolate(x[:, None], scale_factor=c, mode="bilinear", align_corners=False)
    if smooth_sigma > 0.0:
        up = gauss_t(up, smooth_sigma)
    out = up[:, 0].clamp(min=S_M_FLOOR)
    return out[0] if squeeze else out


def upsample_mask_np(mask_coarse: np.ndarray, c: int = COARSE_FACTOR, smooth_sigma: float = 1.5) -> np.ndarray:
    """Smooth bilinear upsampling of coarse [0, 1] sea mask to 240 m."""
    a = np.asarray(mask_coarse, dtype=np.float64)
    mh, mw = a.shape[-2], a.shape[-1]
    for m in (mh, mw):
        if ("lin_np", m, c) not in _UP_CACHE:
            _UP_CACHE[("lin_np", m, c)] = _build_linear_up_matrix(m, c)
    up = np.matmul(np.matmul(_UP_CACHE[("lin_np", mh, c)], a), _UP_CACHE[("lin_np", mw, c)].T)
    if smooth_sigma > 0.0:
        up = ndimage.gaussian_filter(up, (0.0,) * (up.ndim - 2) + (smooth_sigma, smooth_sigma), mode="mirror")
    return np.clip(up, 0.0, 1.0)


# ---- Separable reflect-padded Gaussian in PyTorch ----

_KER_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor, int]] = {}


def gauss_t(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable reflect-padded Gaussian blur on [B, H, W] or [B, C, H, W], 4*sigma radius."""
    if sigma <= 0.0:
        return x
    squeeze = x.ndim == 3
    y = x[:, None] if squeeze else x
    c_ch = int(y.shape[1])
    rad = max(1, int(4.0 * sigma + 0.5))
    key = (round(float(sigma), 4), c_ch, str(y.device), str(y.dtype))
    if key not in _KER_CACHE:
        d = torch.arange(-rad, rad + 1, device=y.device, dtype=torch.float32)
        k = torch.exp(-0.5 * (d / sigma) ** 2)
        k = (k / k.sum()).to(y.dtype)
        kh = k.view(1, 1, 1, -1).expand(c_ch, 1, 1, -1).contiguous()
        kv = k.view(1, 1, -1, 1).expand(c_ch, 1, -1, 1).contiguous()
        _KER_CACHE[key] = (kh, kv, rad)
    kh, kv, r = _KER_CACHE[key]
    y = F.pad(y, (r, r, 0, 0), mode="reflect")
    y = F.conv2d(y, kh, groups=c_ch)
    y = F.pad(y, (0, 0, r, r), mode="reflect")
    y = F.conv2d(y, kv, groups=c_ch)
    return y[:, 0] if squeeze else y


# ---- Metric pm-anchored target encoding / decoding (zero BAND_SIGMA bleed, zero asinh skew) ----

def asinh_h(h: np.ndarray | torch.Tensor):
    return torch.arcsinh(h / H0) if torch.is_tensor(h) else np.arcsinh(np.asarray(h, dtype=np.float64) / H0)


def inv_asinh_h(u: np.ndarray | torch.Tensor):
    return H0 * torch.sinh(u) if torch.is_tensor(u) else H0 * np.sinh(np.asarray(u, dtype=np.float64))


def _pm_clean_from_h_np(h: np.ndarray) -> np.ndarray:
    """Exact 960 m cubic plan of `h` (..., H, W): box-average 4x4 -> cubic B-spline upsample."""
    H, W = h.shape[-2], h.shape[-1]
    c = COARSE_FACTOR
    mh, mw = H // c, W // c
    coarse = h.reshape(*h.shape[:-2], mh, c, mw, c).mean(axis=(-3, -1))
    return up_plan_np(coarse, c=c)


def _pm_clean_from_h_t(h: torch.Tensor) -> torch.Tensor:
    """PyTorch version of `_pm_clean_from_h_np` for [B, H, W] -> [B, H, W] float32."""
    coarse = F.avg_pool2d(h.float()[:, None], COARSE_FACTOR)[:, 0]
    return up_plan_t(coarse, c=COARSE_FACTOR)


def encode_targets_np(h240: np.ndarray, plan_mean_240: np.ndarray, S_m_240: np.ndarray,
                      strength_s: float | np.ndarray = 0.0) -> np.ndarray:
    """Encode 240 m heights (..., H, W) into [y_base, y_res, y_logS].

    Anchors `y_res` directly to the exact 960 m cubic plan `pm_clean = up_plan(box4(h))` so at `s=0`
    `y_base == 0` identically (zero 1-3 km cancellation and zero 960 m mean drift), while at `s>0`
    `y_base = asinh((pm_clean - pm_deg) / (25 + 180*s))` stays elevation-invariant and unit-std across
    all biomes and sketch strengths.
    """
    h = np.asarray(h240, dtype=np.float64)
    pm = np.asarray(plan_mean_240, dtype=np.float64)
    sm = np.maximum(np.asarray(S_m_240, dtype=np.float64), S_M_FLOOR)
    pm_clean = _pm_clean_from_h_np(h)
    sc = np.clip(np.asarray(strength_s, dtype=np.float64), 0.0, 1.0)
    if np.ndim(sc) == 1 and h.ndim == 3:
        sc = sc[:, None, None]
    bscale = BASE_SCALE_A + BASE_SCALE_B * sc
    y_base = np.where(sc > 1e-4, np.arcsinh((pm_clean - pm) / bscale), 0.0)
    y_res = (h - pm_clean) / (sm * RES_SCALE)
    y_logS = (np.log(sm) - LOGS_MEAN) / LOGS_STD
    axis = -3 if h.ndim >= 3 else 0
    return np.stack([y_base, y_res, y_logS], axis=axis)


def encode_targets_t(h240: torch.Tensor, plan_mean_240: torch.Tensor, S_m_240: torch.Tensor,
                     strength_s: float | torch.Tensor = 0.0) -> torch.Tensor:
    """PyTorch version of encode_targets for batched training [B, H, W] -> [B, 3, H, W]."""
    h = h240.float()
    pm = plan_mean_240.float()
    sm = S_m_240.float().clamp(min=S_M_FLOOR)
    pm_clean = _pm_clean_from_h_t(h)
    sc = torch.as_tensor(strength_s, device=h.device, dtype=torch.float32).clamp(0.0, 1.0)
    if sc.ndim == 1:
        sc = sc.view(-1, 1, 1)
    bscale = BASE_SCALE_A + BASE_SCALE_B * sc
    y_base = torch.where(sc > 1e-4, torch.arcsinh((pm_clean - pm) / bscale), torch.zeros_like(pm))
    y_res = (h - pm_clean) / (sm * RES_SCALE)
    y_logS = (torch.log(sm) - LOGS_MEAN) / LOGS_STD
    return torch.stack([y_base, y_res, y_logS], dim=1)


def decode_targets_np(y: np.ndarray, plan_mean_240: np.ndarray, S_m_240: np.ndarray | None = None,
                      spread_told: bool = True, dial_mult: float = 1.0,
                      strength_s: float | np.ndarray = 0.0) -> np.ndarray:
    """Decode [3, H, W] or [B, 3, H, W] predictions back into 240 m elevation (metres)."""
    y = np.asarray(y, dtype=np.float64)
    pm = np.asarray(plan_mean_240, dtype=np.float64)
    y_base = y[..., 0, :, :]
    y_res = y[..., 1, :, :]
    y_logS = y[..., 2, :, :]
    sc = np.clip(np.asarray(strength_s, dtype=np.float64), 0.0, 1.0)
    if np.ndim(sc) == 1 and pm.ndim == 3:
        sc = sc[:, None, None]
    if spread_told and S_m_240 is not None:
        S_m_use = np.maximum(np.asarray(S_m_240, dtype=np.float64), S_M_FLOOR) * float(dial_mult)
    else:
        S_m_use = np.maximum(np.exp(np.clip(y_logS * LOGS_STD + LOGS_MEAN, -4.0, 10.0)), S_M_FLOOR) * float(dial_mult)
    s_gate = np.clip(sc / 0.02, 0.0, 1.0)
    base_delta = (BASE_SCALE_A + BASE_SCALE_B * sc) * np.sinh(np.clip(y_base, -6.0, 6.0)) * s_gate
    return pm + base_delta + y_res * S_m_use * RES_SCALE


def decode_targets_t(y: torch.Tensor, plan_mean_240: torch.Tensor, S_m_240: torch.Tensor | None = None,
                     spread_told: bool | torch.Tensor = True, dial_mult: float = 1.0,
                     strength_s: float | torch.Tensor = 0.0) -> torch.Tensor:
    """PyTorch version of decode_targets [B, 3, H, W] -> [B, H, W] metres."""
    y = y.float()
    pm = plan_mean_240.float()
    y_base, y_res, y_logS = y[:, 0], y[:, 1], y[:, 2]
    sc = torch.as_tensor(strength_s, device=pm.device, dtype=torch.float32).clamp(0.0, 1.0)
    if sc.ndim == 1:
        sc = sc.view(-1, 1, 1)
    S_m_pred = torch.exp((y_logS * LOGS_STD + LOGS_MEAN).clamp(-4.0, 10.0)).clamp(min=S_M_FLOOR)
    if S_m_240 is None:
        S_m_use = S_m_pred * float(dial_mult)
    elif isinstance(spread_told, bool):
        S_m_use = (S_m_240.float().clamp(min=S_M_FLOOR) if spread_told else S_m_pred) * float(dial_mult)
    else:
        told = spread_told.float()
        if told.ndim == 1:
            told = told.view(-1, 1, 1)
        S_m_use = (told * S_m_240.float().clamp(min=S_M_FLOOR) + (1.0 - told) * S_m_pred) * float(dial_mult)
    s_gate = (sc / 0.02).clamp(0.0, 1.0)
    base_delta = (BASE_SCALE_A + BASE_SCALE_B * sc) * torch.sinh(y_base.clamp(-6.0, 6.0)) * s_gate
    return pm + base_delta + y_res * S_m_use * RES_SCALE


# ---- Spatial and global conditioning builders (strictly local, elevation-invariant metric channels) ----

def build_cond_sp_np(plan_mean_240: np.ndarray, S_m_240: np.ndarray, ocean_mask_240: np.ndarray,
                     strength_s: float | np.ndarray = 0.0, spread_told: float | np.ndarray = 1.0) -> np.ndarray:
    """Build 7 spatial conditioning channels [7, H, W] float32 with zero window-global statistics.

    Channels: [u_plan_norm, plan_hp_norm, log_spread, spread_told, strength_s, ocean_mask, plan_slope_norm].
    `plan_hp_norm` and `plan_slope_norm` are computed in metric metres (elevation-invariant from coast to Everest).
    """
    pm = np.asarray(plan_mean_240, dtype=np.float64)
    sm = np.maximum(np.asarray(S_m_240, dtype=np.float64), S_M_FLOOR)
    oc = np.clip(np.asarray(ocean_mask_240, dtype=np.float64), 0.0, 1.0)
    st = np.broadcast_to(np.asarray(spread_told, dtype=np.float64), pm.shape)
    ss = np.broadcast_to(np.asarray(strength_s, dtype=np.float64), pm.shape)

    u_plan_norm = np.arcsinh(pm / H0) / 3.0
    pm_hp_m = pm - ndimage.gaussian_filter(pm, PLAN_HP_SIGMA, mode="mirror")
    plan_hp_norm = np.arcsinh(pm_hp_m / H0) / 1.5
    log_spread = ((np.log(sm) - LOGS_MEAN) / LOGS_STD) * st
    gy, gx = np.gradient(pm, DX / 1000.0)   # m / km (elevation-invariant)
    plan_slope_norm = np.log1p(np.hypot(gx, gy) / 40.0)
    return np.stack([u_plan_norm, plan_hp_norm, log_spread, st, ss, oc, plan_slope_norm], axis=0).astype(np.float32)


def build_cond_sp_t(plan_mean_240: torch.Tensor, S_m_240: torch.Tensor, ocean_mask_240: torch.Tensor,
                    strength_s: float | torch.Tensor = 0.0, spread_told: float | torch.Tensor = 1.0) -> torch.Tensor:
    """PyTorch version of build_cond_sp: [B, H, W] inputs -> [B, 7, H, W] float32."""
    pm = plan_mean_240.float()
    B, H, W = pm.shape
    sm = S_m_240.float().clamp(min=S_M_FLOOR)
    oc = ocean_mask_240.float().clamp(0.0, 1.0)
    st = (torch.full_like(pm, float(spread_told)) if not torch.is_tensor(spread_told)
          else spread_told.float().view(B, 1, 1).expand(B, H, W))
    ss = (torch.full_like(pm, float(strength_s)) if not torch.is_tensor(strength_s)
          else strength_s.float().view(B, 1, 1).expand(B, H, W))

    u_plan_norm = torch.arcsinh(pm / H0) / 3.0
    pm_hp_m = pm - gauss_t(pm, PLAN_HP_SIGMA)
    plan_hp_norm = torch.arcsinh(pm_hp_m / H0) / 1.5
    log_spread = ((torch.log(sm) - LOGS_MEAN) / LOGS_STD) * st

    # Central finite difference matching np.gradient at dx = 0.24 km (m / km)
    dx_km = DX / 1000.0
    pp = F.pad(pm[:, None], (1, 1, 1, 1), mode="replicate")[:, 0]
    gy = (pp[:, 2:, 1:-1] - pp[:, :-2, 1:-1]) / (2.0 * dx_km)
    gx = (pp[:, 1:-1, 2:] - pp[:, 1:-1, :-2]) / (2.0 * dx_km)
    gy[:, 0, :] = (pm[:, 1, :] - pm[:, 0, :]) / dx_km
    gy[:, -1, :] = (pm[:, -1, :] - pm[:, -2, :]) / dx_km
    gx[:, :, 0] = (pm[:, :, 1] - pm[:, :, 0]) / dx_km
    gx[:, :, -1] = (pm[:, :, -1] - pm[:, :, -2]) / dx_km
    plan_slope_norm = torch.log1p(torch.hypot(gx, gy) / 40.0)
    return torch.stack([u_plan_norm, plan_hp_norm, log_spread, st, ss, oc, plan_slope_norm], dim=1)


def build_cond_vec_np(fam_idx: int = -1, family_keep: bool = True,
                      strength_s: float = 0.0, spread_told: bool = True) -> np.ndarray:
    """Build global conditioning vector [COND_DIM=22]: family(19), family_told, strength_s, spread_told."""
    cv = np.zeros(COND_DIM, dtype=np.float32)
    if family_keep and 0 <= fam_idx < len(FAMILIES):
        cv[fam_idx] = 1.0
        cv[19] = 1.0
    cv[20] = float(np.clip(strength_s, 0.0, 1.0))
    cv[21] = 1.0 if spread_told else 0.0
    return cv


# ---- World-hashed deterministic Gaussian noise ----

def _splitmix64(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        x = np.asarray(x, dtype=np.uint64)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return x ^ (x >> np.uint64(31))


def world_noise(seed: int, iy0: int, ix0: int, h: int = WIN, w: int = WIN, c: int = OUT_CH) -> np.ndarray:
    """Deterministic world-cell Gaussian N(0, 1) noise of shape (c, h, w) float32.

    Every (ch, iy, ix) is hashed independently via SplitMix64 + Box-Muller, so any overlapping
    windows sharing world cells receive bitwise-identical noise values.
    """
    iy = (np.arange(h, dtype=np.int64) + int(iy0)).astype(np.uint64)[None, :, None]
    ix = (np.arange(w, dtype=np.int64) + int(ix0)).astype(np.uint64)[None, None, :]
    ch = np.arange(c, dtype=np.uint64)[:, None, None]
    with np.errstate(over="ignore"):
        base = (np.uint64(seed) * np.uint64(0x9E3779B97F4A7C15)
                ^ (ch * np.uint64(0xD6E8FEB86659FD93))
                ^ (iy * np.uint64(0xA0761D6478BD642F))
                ^ (ix * np.uint64(0xE7037ED1A0B428DB)))
        h1 = _splitmix64(base + np.uint64(0x9E3779B97F4A7C15))
        h2 = _splitmix64(base + np.uint64(0xBF58476D1CE4E5B9))
    u1 = ((h1 >> np.uint64(11)).astype(np.float64) + 0.5) * (1.0 / (1 << 53))
    u2 = ((h2 >> np.uint64(11)).astype(np.float64) + 0.5) * (1.0 / (1 << 53))
    z = np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * math.pi * u2)
    return z.astype(np.float32)


# ---- Mosaic + ETOPO 2022 local LAEA reader & coastal join ----

def sample_laea_240(cop_ds, etopo_ds, lat: float, lon: float, n: int = PAD_WIN,
                    dx: float = DX, coastal_blend_cells: float = 6.0):
    """Sample an (n, n) equal-area (local LAEA) 240 m window centered at (lat, lon).

    Returns (h240 [float32], sea_mask [float32 in 0..1], raw_cop [float32], etopo_240 [float32]),
    or None if populated land (> 5 m in ETOPO) is missing from cop240_global.tif.

    Fixes two artifacts in cop240_global.tif:
      1) Missing land tiles outside Copernicus coverage (> 1% land with cop nodata) -> rejected (None).
      2) Coastal -42 m ocean artifact (Meta CHM offset on open water) & 0 m ocean shelf -> replaced by
         smooth zero-step transition into ETOPO 2022 bathymetry while preserving inland depressions
         such as the Dead Sea and Death Valley.
    """
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from rasterio.warp import reproject

    dst_crs = f"+proj=laea +lat_0={float(lat)} +lon_0={float(lon)} +datum=WGS84 +units=m +no_defs"
    half = 0.5 * n * dx
    dst_transform = from_origin(-half, half, dx, dx)

    cop = np.full((n, n), np.nan, dtype=np.float32)
    reproject(
        source=cop_ds.read(1) if not hasattr(cop_ds, "name") else __import__("rasterio").band(cop_ds, 1),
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
        source=__import__("rasterio").band(etopo_ds, 1),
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
    # Reject windows where Copernicus lacks real land (> 5 m in ETOPO) over > 1% of cells
    missing_land = (~cop_valid) & (etopo > 5.0)
    if float(missing_land.mean()) > 0.01:
        return None

    cop_clean = np.where(cop_valid, cop, etopo).astype(np.float64)
    et64 = etopo.astype(np.float64)

    # Local gradient to distinguish flat -42 m / 0 m ocean artifact shelves from real slopes
    gy, gx = np.gradient(cop_clean)
    grad = np.hypot(gx, gy)

    # Definitive ocean seeds:
    #   (a) Open ocean nodata in cop240 where ETOPO <= 5 m
    #   (b) Flat -42 m coastal ocean artifact (cop near -42 m and locally flat, distinct from inland canyons)
    #   (c) Sea-surface pixels (|cop| <= 0.5 m) where ETOPO indicates offshore water (<= -8 m)
    is_m42_flat = cop_valid & (np.abs(cop_clean + 42.0) <= 2.5) & (grad < 0.8) & (et64 <= 25.0)
    is_zero_sea = cop_valid & (np.abs(cop_clean) <= 0.5) & (grad < 0.8) & (et64 <= -8.0)
    ocean_seed = ((~cop_valid) & (et64 <= 5.0)) | is_m42_flat | is_zero_sea

    # Flood-fill through connected flat sea-surface (|cop| <= 0.5, plus 4-px -42/0 tile seam) adjacent to ocean_seed
    m42_seam = ndimage.binary_dilation(is_m42_flat, iterations=4) & (cop_clean >= -45.0) & (cop_clean <= 0.5) & (et64 <= 50.0)
    sea_candidate = ocean_seed | m42_seam | (cop_valid & (np.abs(cop_clean) <= 0.5) & (grad < 0.8) & (et64 <= 250.0))
    if ocean_seed.any():
        lbl, n_comp = ndimage.label(sea_candidate, structure=np.ones((3, 3)))
        seed_lbls = np.unique(lbl[ocean_seed])
        seed_lbls = seed_lbls[seed_lbls > 0]
        sea = np.isin(lbl, seed_lbls)
        # Close tiny 1-2 px tile-seam strips where cop <= 0.5 and ETOPO is clearly underwater
        sea |= ndimage.binary_closing(sea, structure=np.ones((5, 5))) & (cop_clean <= 0.5) & (et64 <= -5.0)
    else:
        sea = np.zeros((n, n), dtype=bool)

    # Smooth coastal join: shoreline pixels (dist=1) stay at 0.0 m and ramp smoothly into ETOPO offshore
    if sea.any():
        dist = ndimage.distance_transform_edt(sea)
        w = np.clip((dist - 1.0) / max(float(coastal_blend_cells), 1.0), 0.0, 1.0)
        smooth_w = w * w * (3.0 - 2.0 * w)
        sea_elev = np.minimum(et64, 0.0) * smooth_w
        h_out = np.where(sea, sea_elev, cop_clean)
    else:
        h_out = cop_clean

    # If any isolated missing cop cells remained on tiny islets (<= 1% land), fill from ETOPO
    h_out = np.where((~cop_valid) & (~sea), et64, h_out)
    return (
        h_out.astype(np.float32),
        sea.astype(np.float32),
        np.where(cop_valid, cop, np.nan).astype(np.float32),
        etopo.astype(np.float32),
    )


def selftest():
    # 1. Plane-detrended spread must be 0 on arbitrary tilted linear ramps
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float64)
    ramp = 350.0 + 18.0 * yy - 11.5 * xx
    pm, ps = detrended_spread_240_to_plan(ramp)
    assert float(ps.max()) < 1e-10, f"Ramp spread non-zero: {ps.max()}"

    # 2. Cubic B-spline and spread upsampling NumPy vs PyTorch parity
    rng = np.random.default_rng(42)
    coarse_m = rng.normal(800.0, 400.0, size=(64, 64))
    coarse_s = rng.uniform(5.0, 200.0, size=(64, 64))
    up_np = up_plan_np(coarse_m)
    up_pt = up_plan_t(torch.from_numpy(coarse_m.astype(np.float32))[None])[0].numpy()
    assert np.abs(up_np - up_pt).max() < 2e-3, f"up_plan mismatch: {np.abs(up_np - up_pt).max()}"

    sp_np = upsample_spread_np(coarse_s)
    sp_pt = upsample_spread_t(torch.from_numpy(coarse_s.astype(np.float32))[None])[0].numpy()
    assert np.abs(sp_np - sp_pt).max() < 2e-4, f"upsample_spread mismatch: {np.abs(sp_np - sp_pt).max()}"

    # 3. Metric pm-anchored round-trip from -5000 m to +8500 m
    g256 = np.mgrid[0:256, 0:256].astype(np.float64)
    h_test = 1500.0 + 4000.0 * np.sin(g256[0] * 0.025) + 1200.0 * np.cos(g256[1] * 0.04) + 25.0 * rng.normal(size=(256, 256))
    pm_c, ps_c = detrended_spread_240_to_plan(h_test)
    pm_240 = up_plan_np(pm_c)
    sm_240 = upsample_spread_np(ps_c)
    y_np = encode_targets_np(h_test, pm_240, sm_240, strength_s=0.0)
    rec_told = decode_targets_np(y_np, pm_240, sm_240, spread_told=True, strength_s=0.0)
    rec_untold = decode_targets_np(y_np, pm_240, None, spread_told=False, strength_s=0.0)
    err_told = float(np.abs(rec_told - h_test).max())
    err_untold = float(np.abs(rec_untold - h_test).max())
    assert err_told < 1e-8 and err_untold < 1e-8, f"Round-trip failed: told={err_told}, untold={err_untold}"

    # s=0.7 roundtrip + extreme dial linearity (S_in = 600 m and 3000 m, zero sinh blowup!)
    y_s7 = encode_targets_np(h_test, pm_240, sm_240, strength_s=0.7)
    rec_s7 = decode_targets_np(y_s7, pm_240, sm_240, spread_told=True, strength_s=0.7)
    assert float(np.abs(rec_s7 - h_test).max()) < 1e-8
    y_unit = np.stack([np.zeros((256, 256)), rng.standard_normal((256, 256)), np.zeros((256, 256))], axis=0)
    pm_flat = np.full((256, 256), 600.0)
    h600 = decode_targets_np(y_unit, pm_flat, np.full((256, 256), 600.0), spread_told=True)
    h3000 = decode_targets_np(y_unit, pm_flat, np.full((256, 256), 3000.0), spread_told=True)
    dial_ratio = float(np.std(h3000 - 600.0) / max(np.std(h600 - 600.0), 1e-6))
    assert abs(dial_ratio - 5.0) < 1e-6 and float(np.abs(h3000).max()) < 25000.0, f"Dial blowup: ratio={dial_ratio}, max={np.abs(h3000).max()}"

    # Torch encode/decode parity
    y_pt = encode_targets_t(torch.from_numpy(h_test.astype(np.float32))[None],
                            torch.from_numpy(pm_240.astype(np.float32))[None],
                            torch.from_numpy(sm_240.astype(np.float32))[None],
                            strength_s=torch.tensor([0.7]))
    rec_pt = decode_targets_t(y_pt, torch.from_numpy(pm_240.astype(np.float32))[None],
                              torch.from_numpy(sm_240.astype(np.float32))[None],
                              spread_told=True, strength_s=torch.tensor([0.7]))[0].numpy()
    err_pt = float(np.abs(rec_pt - h_test).max())
    assert err_pt < 5e-3, f"Torch float32 round-trip err={err_pt}"

    # 4. World-hashed noise shift invariance
    n0 = world_noise(1234, 100, 200, 256, 256, 3)
    n1 = world_noise(1234, 100 + STRIDE, 200 + STRIDE, 256, 256, 3)
    overlap_diff = float(np.abs(n0[:, STRIDE:, STRIDE:] - n1[:, :WIN - STRIDE, :WIN - STRIDE]).max())
    assert overlap_diff == 0.0, f"World noise overlap mismatch: {overlap_diff}"
    assert abs(float(n0.mean())) < 0.02 and abs(float(n0.std()) - 1.0) < 0.02

    # 5. Spatial conditioning local parity (np vs torch, and overlap interior identity)
    oc = np.zeros((256, 256), dtype=np.float32)
    csp_np = build_cond_sp_np(pm_240, sm_240, oc, strength_s=0.4, spread_told=1.0)
    csp_pt = build_cond_sp_t(torch.from_numpy(pm_240.astype(np.float32))[None],
                             torch.from_numpy(sm_240.astype(np.float32))[None],
                             torch.from_numpy(oc)[None],
                             strength_s=0.4, spread_told=1.0)[0].numpy()
    csp_diff = float(np.abs(csp_np - csp_pt).max())
    assert csp_diff < 5e-5, f"cond_sp np vs pt diff: {csp_diff}"

    # 6. Held-out exclusion check
    assert excluded_from_training(36.10, -112.10)   # Grand Canyon
    assert excluded_from_training(34.70, -112.10)   # ~33 km south of colorado_plateau (within 50 km buffer)
    assert excluded_from_training(62.50, 7.00)      # Norway > 60
    assert not excluded_from_training(40.0, -75.0)  # Appalachians / East Coast

    # 7. Mosaic + ETOPO test (if both files are present)
    extra = ""
    if COP240_DEFAULT.exists() and ETOPO60_DEFAULT.exists():
        import rasterio
        with rasterio.open(COP240_DEFAULT) as cds, rasterio.open(ETOPO60_DEFAULT) as eds:
            gc = sample_laea_240(cds, eds, 36.10, -112.10, 288)
            andes = sample_laea_240(cds, eds, -20.5, -70.5, 288)
            norway = sample_laea_240(cds, eds, 61.5, 5.5, 288)
            dead_sea = sample_laea_240(cds, eds, 31.5, 35.5, 288)
            siberia = sample_laea_240(cds, eds, 65.0, 130.0, 288)
            assert gc is not None and gc[0].max() > 2000.0
            assert andes is not None and andes[1].mean() > 0.2 and not np.any((andes[0] < -35) & (andes[1] > 0.5) & (andes[3] > -35))
            assert norway is not None and norway[1].mean() > 0.1
            assert dead_sea is not None and dead_sea[1].mean() == 0.0 and dead_sea[0].min() < -350.0, f"Dead Sea marked as sea! sea_frac={dead_sea[1].mean()}"
            assert siberia is None, "Missing Siberia land should be rejected"
            extra = (f" | GC_max={gc[0].max():.0f}m Andes_sea={andes[1].mean():.2f} "
                     f"DeadSea_min={dead_sea[0].min():.0f}m(sea={dead_sea[1].mean():.2f}) Siberia=None")

    print(f"geometry selftest OK | ramp_spread={ps.max():.1e} | roundtrip_pt={err_pt:.1e}m | "
          f"noise_overlap={overlap_diff:.1e} | csp_diff={csp_diff:.1e}{extra}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    if ap.parse_args().selftest:
        selftest()
