#!/usr/bin/env python3
"""Shared Stage G2 geometry, 1-channel lv30-mirror scale law, fast D8 drainage, held-out blocks, and mosaic reader.

Single source of truth for G2 (960 m -> 240 m, 4x, Pilgrim lv30-v2 mirror):
  - Window / tiling geometry: WIN=256 (61.44 km), HALO=56, FEATHER=16, STRIDE=128, PAD_WIN=320 (margin=32 px).
  - Mirror-safe coarse-derived scale law: HP_CELLS=3.0 (4*sigma=12) + BAND_CELLS=5.0 (4*sigma=20) -> reach 32 <= 32!
  - Single pure elevation residual target: y = (h240 - up960(c960_blur)) / (scale_eff * y_scale), OUT_CH=1.
  - 7 strictly local spatial conditioning channels (no window-global mean/std):
      [u_plan, plan_hp, log_scale, drain, drain_told, blur_s, ocean_mask]
      with SP_SLICE=(4, 8) injecting [drain, drain_told, blur_s, ocean_mask] via multi-scale spatial FiLM.
  - 22-dim commercial-clean global conditioning vector (ZERO WorldClim):
      [amount, amount_told, family(19), family_told]
  - 8 contiguous held-out macro-blocks (6 <= 60 deg, 2 > 60 deg) with 50 km exclusion buffer.

    ~/Code/Pilgrim/build/td-venv/bin/python stage_g/geometry.py --selftest
"""
from __future__ import annotations

import argparse
import heapq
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
PLAN_DX = DX * COARSE_FACTOR      # 960.0 m
CELL960_M2 = PLAN_DX * PLAN_DX    # 921,600.0 m^2

WIN = 256                         # 61.44 km (64 x 64 coarse 960 m cells)
HALO = 56
FEATHER = 16
STRIDE = 128                      # WIN - 2*HALO = 144 = STRIDE + FEATHER
PAD_WIN = 320                     # 80 x 80 coarse 960 m cells = 76.80 km
PAD_MARGIN = (PAD_WIN - WIN) // 2  # 32 px @ 240 m = 8 coarse cells @ 960 m

# Mirror-safe lv30-style coarse-derived scale law: 4*HP_CELLS (12) + 4*BAND_CELLS (20) = 32 <= PAD_MARGIN!
HP_CELLS = 3.0                    # 720 m sigma high-pass on upsampled 960 m plan
BAND_CELLS = 5.0                  # 1.2 km sigma local RMS envelope (tight enough to avoid flat-valley bleed)
S_FLOOR = 0.20                    # minimum local roughness floor (m), matching lv30-v2
H0 = 150.0                        # asinh elevation scale height (m) for strictly local u_plan
HP_DIV = 60.0                     # linear divisor (m) for plan_hp channel
BLUR_BUCKETS = (0.20, 0.35, 0.50, 0.65, 0.75)

# Fallback scale parameters (overridden empirically by fit_scale_g2 on the training shards)
DEFAULT_SCALE_META: dict[str, float] = {
    "a0": 1.330,
    "beta": 0.878,
    "y_scale": 1.076,
    "blur_c1": 1.250,
    "blur_c2": 2.400,
    "amount_mean": 0.0,
}

OUT_CH = 1                        # single pure elevation residual target y
COND_SP_CH = 9                    # [u_plan, plan_hp, log_scale, drain, drain_told, blur_plane, ocean_mask, lake_mask, lake_told]
SPATIAL_IN = OUT_CH + COND_SP_CH  # 10 (G2 v2: adds WBM lake_mask + 50%-dropped lake_told)
SP_SLICE = (4, 10)                # [drain, drain_told, blur_plane, ocean_mask, lake_mask, lake_told] in 10-ch input

FAMILIES = [
    "canyon", "glacial", "karst", "karst_plateau", "sandstone_hills", "basin_and_range", "sandstone_pillars",
    "badlands", "volcanic_islands", "sand_sea", "table_mountains", "granite_domes", "shield_lake_country",
    "volcanic_highlands", "fjords", "limestone_downs", "shale_hills", "plains", "start_valley",
]
COND_DIM = len(FAMILIES) + 3      # [source_is_lidar, source_told, family(19), family_told] = 22 (zero WorldClim)

# 11 contiguous held-out macro-blocks: 8 original + 3 missing-biome blocks (lowland river, rainforest, rolling plains)
HELD_BLOCKS = [
    ("colorado_plateau",       35.0,  40.0, -114.0, -109.0, False),
    ("alps_dolomites",         44.5,  48.0,    6.0,   12.5, False),
    ("himalaya_tibet",         27.0,  31.5,   83.5,   89.5, False),
    ("guilin_karst",           22.5,  26.5,  107.0,  112.0, False),
    ("sahara_tassili",         21.5,  26.5,    6.5,   12.5, False),
    ("andes_coast",           -23.5, -18.5,  -71.5,  -66.0, False),
    ("norway_fjords_gt60",     60.5,  65.5,    4.5,   13.0, True),
    ("alaska_brooks_gt60",     62.0,  67.0, -153.0, -143.0, True),
    ("mississippi_floodplain", 32.0,  35.5,  -92.0,  -89.0, False),
    ("amazon_rainforest",      -4.5,  -1.0,  -65.0,  -60.0, False),
    ("great_plains_steppe",    42.5,  46.0, -103.5,  -98.5, False),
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


def _sat_poly_box_intersect(poly_xy: np.ndarray, x0: float, x1: float, y0: float, y1: float) -> bool:
    """Exact 2D separating-axis test between a convex polygon (N,2) and an axis-aligned box [x0,x1]x[y0,y1]."""
    box = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float64)
    if poly_xy[:, 0].max() < x0 or poly_xy[:, 0].min() > x1 or poly_xy[:, 1].max() < y0 or poly_xy[:, 1].min() > y1:
        return False
    n = len(poly_xy)
    for i in range(n):
        edge = poly_xy[(i + 1) % n] - poly_xy[i]
        ax = np.array([-edge[1], edge[0]], dtype=np.float64)
        p1 = poly_xy @ ax
        p2 = box @ ax
        if p1.max() < p2.min() or p2.max() < p1.min():
            return False
    return True


def footprint_excluded_from_training(
    lat: float,
    lon: float,
    half_side_km: float,
    azimuth_deg: float = 0.0,
    margin_km: float = 10.0,
    blocks: list | tuple = HELD_BLOCKS,
) -> bool:
    """Exact rotated-footprint exclusion using exact LAEA->WGS84 perimeter coordinates when pyproj/rasterio is available."""
    if not (math.isfinite(lat) and math.isfinite(lon)):
        return True
    th = math.radians(float(azimuth_deg))
    ct, st = math.cos(th), math.sin(th)
    hs_m = (float(half_side_km) + float(margin_km)) * 1000.0
    # 8 perimeter points (4 corners + 4 edge midpoints) in rotated LAEA metres
    pts_local = np.array([
        [-hs_m, -hs_m], [0.0, -hs_m], [hs_m, -hs_m], [hs_m, 0.0],
        [hs_m, hs_m], [0.0, hs_m], [-hs_m, hs_m], [-hs_m, 0.0],
    ], dtype=np.float64)
    rot = np.array([[ct, -st], [st, ct]], dtype=np.float64)
    pts_m = pts_local @ rot.T
    try:
        from rasterio.warp import transform as r_transform
        crs_laea = f"+proj=laea +lat_0={float(lat)} +lon_0={float(lon)} +datum=WGS84 +units=m +no_defs"
        lons_w, lats_w = r_transform(crs_laea, "EPSG:4326", pts_m[:, 0].tolist(), pts_m[:, 1].tolist())
        # Represent polygon in degrees relative to (lon, lat) cleanly handling antimeridian
        dlons = np.array([((lo - lon + 180.0) % 360.0) - 180.0 for lo in lons_w], dtype=np.float64)
        dlats = np.array([la - lat for la in lats_w], dtype=np.float64)
        poly_deg = np.stack([dlons, dlats], axis=1)
        for blk in blocks:
            _, la0, la1, lo0, lo1 = blk[:5]
            x0 = ((lo0 - lon + 180.0) % 360.0) - 180.0
            x1 = ((lo1 - lon + 180.0) % 360.0) - 180.0
            if x1 < x0:
                x1 += 360.0
            y0, y1 = la0 - lat, la1 - lat
            if _sat_poly_box_intersect(poly_deg, x0, x1, y0, y1):
                return True
        return False
    except Exception:
        poly_km = pts_m[[0, 2, 4, 6]] / 1000.0
        km_per_lat = 111.32
        km_per_lon = max(111.32 * math.cos(math.radians(float(lat))), 10.0)
        for blk in blocks:
            _, la0, la1, lo0, lo1 = blk[:5]
            dlo0 = ((lo0 - lon + 180.0) % 360.0) - 180.0
            dlo1 = ((lo1 - lon + 180.0) % 360.0) - 180.0
            if dlo1 < dlo0:
                dlo1 += 360.0
            if _sat_poly_box_intersect(poly_km, dlo0 * km_per_lon, dlo1 * km_per_lon, (la0 - lat) * km_per_lat, (la1 - lat) * km_per_lat):
                return True
        return False


# ---- Coarse 960 m mean & diagnostic plane-detrended spread ----

_DETREND_COORD = np.arange(COARSE_FACTOR, dtype=np.float64) - 0.5 * (COARSE_FACTOR - 1.0)
_DETREND_YY, _DETREND_XX = np.meshgrid(_DETREND_COORD, _DETREND_COORD, indexing="ij")
_DETREND_XX_NORM = float(np.sum(_DETREND_XX ** 2))
_DETREND_YY_NORM = float(np.sum(_DETREND_YY ** 2))


def detrended_spread_240_to_plan(h240: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute (plan_mean_m, plan_spread_m) on 4x4 (960 m) cells from 240 m heights."""
    h = np.asarray(h240, dtype=np.float64)
    H, W = h.shape
    c = COARSE_FACTOR
    if H % c != 0 or W % c != 0:
        raise ValueError(f"Expected multiples of {c}, got {h.shape}")
    mh, mw = H // c, W // c
    blocks = h.reshape(mh, c, mw, c).transpose(0, 2, 1, 3)
    mean = blocks.mean(axis=(-2, -1))
    bx = np.sum(blocks * _DETREND_XX, axis=(-2, -1)) / _DETREND_XX_NORM
    by = np.sum(blocks * _DETREND_YY, axis=(-2, -1)) / _DETREND_YY_NORM
    plane = mean[..., None, None] + by[..., None, None] * _DETREND_YY + bx[..., None, None] * _DETREND_XX
    res = blocks - plane
    spread = np.sqrt(np.maximum(np.mean(res ** 2, axis=(-2, -1)), 0.0))
    return mean, spread


def coarse_mean_960(h240: np.ndarray) -> np.ndarray:
    """Fast 4x4 box-average from 240 m (H, W) -> 960 m (H//4, W//4) float32."""
    h = np.asarray(h240, dtype=np.float32)
    H, W = h.shape[-2], h.shape[-1]
    c = COARSE_FACTOR
    return h.reshape(*h.shape[:-2], H // c, c, W // c, c).mean(axis=(-3, -1)).astype(np.float32)


def reconstruct_sea_plan_np(h240: np.ndarray, sea_coarse: np.ndarray) -> np.ndarray:
    """Return sea mask at (H//4, W//4); refines legacy 1.92 km masks cleanly via h240 <= 0."""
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


# ---- Clean-room fast Priority-Flood + vectorized D8 drainage on 960 m grid ----

_D8_NBRS = ((-1, -1, 1.41421356237), (-1, 0, 1.0), (-1, 1, 1.41421356237),
            (0, -1, 1.0), (0, 1, 1.0),
            (1, -1, 1.41421356237), (1, 0, 1.0), (1, 1, 1.41421356237))


def area960_m2(c960: np.ndarray) -> np.ndarray:
    """Clean-room Priority-Flood depression fill + vectorized D8 upstream catchment area (m^2) on 960 m grid."""
    a = np.asarray(c960, dtype=np.float64)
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
        for di, dj, _ in _D8_NBRS:
            ni = i + di
            nj = j + dj
            if 0 <= ni < H and 0 <= nj < W and not seen[ni, nj]:
                seen[ni, nj] = True
                zn = float(filled[ni, nj])
                if zn <= z:
                    zn = z + eps
                    filled[ni, nj] = zn
                heappush(heap, (zn, ni, nj))

    # Vectorized D8 steepest-descent receiver across all 8 neighbors
    best_sl = np.zeros((H, W), dtype=np.float64)
    recv = np.full((H, W), -1, dtype=np.int32)
    idx_grid = np.arange(H * W, dtype=np.int32).reshape(H, W)
    for di, dj, dist in _D8_NBRS:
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
    return acc.reshape(H, W) * CELL960_M2


def log_area960(c960: np.ndarray) -> np.ndarray:
    """Normalized log10(area960_m2) / 10.0 on 960 m grid (float32, matching lv30 drain scale)."""
    return (np.log10(np.maximum(area960_m2(c960), CELL960_M2)) / 10.0).astype(np.float32)


# ---- Separable cubic B-spline & bilinear upsampling (960 m -> 240 m) ----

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
    return np.matmul(np.matmul(_UP_CACHE[("cub_np", mh, c)], a), _UP_CACHE[("cub_np", mw, c)].T)


def up_plan_t(plan_mean: torch.Tensor, c: int = COARSE_FACTOR) -> torch.Tensor:
    """Separable cubic B-spline upsampling in PyTorch: (..., M, M) -> (..., 4M, 4M) float32."""
    mh, mw = int(plan_mean.shape[-2]), int(plan_mean.shape[-1])
    dev_key = str(plan_mean.device)
    for m in (mh, mw):
        key = ("cub_pt", m, c, dev_key)
        if key not in _UP_CACHE:
            _UP_CACHE[key] = torch.from_numpy(_build_cubic_up_matrix(m, c).astype(np.float32)).to(plan_mean.device)
    return torch.matmul(torch.matmul(_UP_CACHE[("cub_pt", mh, c, dev_key)], plan_mean.float()),
                        _UP_CACHE[("cub_pt", mw, c, dev_key)].t())


def upsample_bilinear_np(coarse: np.ndarray, c: int = COARSE_FACTOR) -> np.ndarray:
    """Exact align_corners=False bilinear upsampling (..., M, M) -> (..., 4M, 4M)."""
    a = np.asarray(coarse, dtype=np.float64)
    mh, mw = a.shape[-2], a.shape[-1]
    for m in (mh, mw):
        if ("lin_np", m, c) not in _UP_CACHE:
            _UP_CACHE[("lin_np", m, c)] = _build_linear_up_matrix(m, c)
    return np.matmul(np.matmul(_UP_CACHE[("lin_np", mh, c)], a), _UP_CACHE[("lin_np", mw, c)].T)


def upsample_mask_np(mask_coarse: np.ndarray, c: int = COARSE_FACTOR, smooth_sigma: float = 1.5) -> np.ndarray:
    """Smooth bilinear upsampling of coarse [0, 1] ocean/coast mask to 240 m."""
    up = upsample_bilinear_np(mask_coarse, c=c)
    if smooth_sigma > 0.0:
        if up.ndim == 2:
            up = ndimage.gaussian_filter(up, smooth_sigma, mode="mirror")
        else:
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


# ---- lv30-Mirror Scale Law, 1-Ch Encode / Decode, and Spatial / Global Conditioning ----

def scale_eff_mult(blur_s, blur_c1: float = 0.0, blur_c2: float = 0.0):
    """Quadratic blur compensation multiplier keeping std(y) ~ 1 across blur_s."""
    return 1.0 + blur_c1 * blur_s + blur_c2 * (blur_s ** 2)


def compute_scale_np(sk: np.ndarray, scale_meta: dict | None = None,
                     blur_s: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Compute (scale_eff_m, hp_m) on 240 m grid from cubic-upsampled 960 m plan `sk`."""
    sm = {**DEFAULT_SCALE_META, **(scale_meta or {})}
    hp_c = float(sm.get("hp_cells", HP_CELLS))
    bd_c = float(sm.get("band_cells", BAND_CELLS))
    sk64 = np.asarray(sk, dtype=np.float64)
    hp = sk64 - ndimage.gaussian_filter(sk64, hp_c, mode="mirror")
    h_rms = np.sqrt(np.maximum(ndimage.gaussian_filter(hp * hp, bd_c, mode="mirror"), S_FLOOR ** 2))
    sc_raw = float(sm["a0"]) * (h_rms ** float(sm["beta"]))
    sc_eff = sc_raw * scale_eff_mult(float(blur_s), float(sm["blur_c1"]), float(sm["blur_c2"]))
    return sc_eff, hp


def compute_scale_t(sk: torch.Tensor, scale_meta: dict | None = None,
                    blur_s: float | torch.Tensor = 0.0) -> tuple[torch.Tensor, torch.Tensor]:
    """PyTorch version of compute_scale for [B, H, W] -> (scale_eff [B, H, W], hp [B, H, W])."""
    sm = {**DEFAULT_SCALE_META, **(scale_meta or {})}
    hp_c = float(sm.get("hp_cells", HP_CELLS))
    bd_c = float(sm.get("band_cells", BAND_CELLS))
    skf = sk.float()
    hp = skf - gauss_t(skf, hp_c)
    h_rms = torch.sqrt(gauss_t(hp * hp, bd_c).clamp(min=S_FLOOR ** 2))
    sc_raw = float(sm["a0"]) * (h_rms ** float(sm["beta"]))
    if torch.is_tensor(blur_s):
        bv = blur_s.float().view(-1, 1, 1) if blur_s.ndim == 1 else blur_s.float()
    else:
        bv = float(blur_s)
    sc_eff = sc_raw * scale_eff_mult(bv, float(sm["blur_c1"]), float(sm["blur_c2"]))
    return sc_eff, hp


def encode_target_np(h240: np.ndarray, sk: np.ndarray, sc_eff: np.ndarray,
                     scale_meta: dict | None = None) -> np.ndarray:
    """Encode 240 m elevation (H, W) into single normalized residual channel [1, H, W]."""
    sm = {**DEFAULT_SCALE_META, **(scale_meta or {})}
    y = (np.asarray(h240, dtype=np.float64) - np.asarray(sk, dtype=np.float64)) / (
        np.maximum(np.asarray(sc_eff, dtype=np.float64), 1e-4) * float(sm["y_scale"])
    )
    return np.clip(y, -10.0, 10.0)[None].astype(np.float32)


def encode_target_t(h240: torch.Tensor, sk: torch.Tensor, sc_eff: torch.Tensor,
                    scale_meta: dict | None = None) -> torch.Tensor:
    """PyTorch encode [B, H, W] -> [B, 1, H, W] float32."""
    sm = {**DEFAULT_SCALE_META, **(scale_meta or {})}
    y = (h240.float() - sk.float()) / (sc_eff.float().clamp(min=1e-4) * float(sm["y_scale"]))
    return torch.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).clamp(-10.0, 10.0)[:, None]


def decode_target_np(y: np.ndarray, sk: np.ndarray, sc_eff: np.ndarray,
                     scale_meta: dict | None = None,
                     relief_mult: float | np.ndarray = 1.0) -> np.ndarray:
    """Decode [1, H, W] or [H, W] normalized residual back into 240 m elevation metres.

    `relief_mult` (scalar or 2D array) provides free, smooth artist relief scaling (recommended 0.65-1.40).
    """
    sm = {**DEFAULT_SCALE_META, **(scale_meta or {})}
    y2 = np.asarray(y, dtype=np.float64)
    if y2.ndim == 3:
        y2 = y2[0]
    return np.asarray(sk, dtype=np.float64) + y2 * np.asarray(sc_eff, dtype=np.float64) * float(sm["y_scale"]) * relief_mult


def smooth_coarse_project_np(h: np.ndarray, c_target: np.ndarray,
                             factor: int = COARSE_FACTOR, iters: int = 3, omega: float = 1.35) -> np.ndarray:
    """Over-relaxed pixel-center-aligned bilinear coarse-cell mean projection (zero block steps, <3% residual)."""
    out = np.asarray(h, dtype=np.float64).copy()
    ct = np.asarray(c_target, dtype=np.float64)
    H, W = out.shape
    mh, mw = H // factor, W // factor
    w = float(omega)
    for _ in range(max(1, int(iters))):
        c_cur = out.reshape(mh, factor, mw, factor).mean(axis=(1, 3))
        dc = c_cur - ct
        out -= w * ndimage.zoom(dc, factor, order=1, mode="nearest", grid_mode=True)
    return out


def decode_target_t(y: torch.Tensor, sk: torch.Tensor, sc_eff: torch.Tensor,
                    scale_meta: dict | None = None) -> torch.Tensor:
    """PyTorch decode [B, 1, H, W] or [B, H, W] -> [B, H, W] elevation metres."""
    sm = {**DEFAULT_SCALE_META, **(scale_meta or {})}
    y2 = y[:, 0] if y.ndim == 4 else y
    return sk.float() + y2.float() * sc_eff.float() * float(sm["y_scale"])


def build_cond_sp_np(sk: np.ndarray, hp: np.ndarray, sc_eff: np.ndarray,
                     drain_norm: np.ndarray, ocean_mask: np.ndarray,
                     blur_s: float = 0.0, keep_hp: float = 1.0, keep_dr: float = 1.0,
                     lake_mask: np.ndarray | None = None, keep_lake: float = 0.0) -> np.ndarray:
    """Build 9 strictly local spatial conditioning channels [9, H, W] float32.

    Channels: [u_plan, plan_hp, log_scale, drain, drain_told, blur_plane, ocean_mask, lake_mask, lake_told].
    """
    sk64 = np.asarray(sk, dtype=np.float64)
    hp64 = np.asarray(hp, dtype=np.float64)
    sc64 = np.maximum(np.asarray(sc_eff, dtype=np.float64), 1e-4)
    dr64 = np.asarray(drain_norm, dtype=np.float64)
    oc64 = np.clip(np.asarray(ocean_mask, dtype=np.float64), 0.0, 1.0)
    kl = float(keep_lake)
    lk64 = np.clip(np.asarray(lake_mask, dtype=np.float64), 0.0, 1.0) * kl if lake_mask is not None else np.zeros_like(sk64)

    u_plan = np.arcsinh(sk64 / H0) / 3.0
    plan_hp = np.clip(hp64 / HP_DIV, -30.0, 30.0) * float(keep_hp)
    log_scale = np.clip(np.log(sc64) / 3.0, -4.0, 4.0)
    drain = dr64 * float(keep_dr)
    drain_told = np.full_like(sk64, float(keep_dr))
    blur_plane = np.full_like(sk64, float(blur_s))
    lake_told = np.full_like(sk64, kl)
    return np.stack([u_plan, plan_hp, log_scale, drain, drain_told, blur_plane, oc64, lk64, lake_told], axis=0).astype(np.float32)


def build_cond_sp_t(sk: torch.Tensor, hp: torch.Tensor, sc_eff: torch.Tensor,
                    drain_norm: torch.Tensor, ocean_mask: torch.Tensor,
                    blur_s: float | torch.Tensor = 0.0,
                    keep_hp: float | torch.Tensor = 1.0,
                    keep_dr: float | torch.Tensor = 1.0,
                    keep_all: float | torch.Tensor = 1.0,
                    lake_mask: torch.Tensor | None = None,
                    keep_lake: float | torch.Tensor = 0.0) -> torch.Tensor:
    """PyTorch batched [B, H, W] -> [B, 9, H, W] spatial conditioning."""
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
    blur_plane = _b(blur_s)
    oc = ocean_mask.float().clamp(0.0, 1.0)
    kl = _b(keep_lake)
    lk = (lake_mask.float().clamp(0.0, 1.0) * kl) if lake_mask is not None else torch.zeros_like(oc)
    ka = _b(keep_all)[:, None]
    out = torch.stack([u_plan, plan_hp, log_scale, drain, kd, blur_plane, oc, lk, kl], dim=1) * ka
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


def build_cond_vec_np(fam_idx: int = -1, family_keep: bool = True,
                      amount: float = 0.0, amount_keep: bool = False,
                      source_is_lidar: float | None = None, source_told: bool | None = None) -> np.ndarray:
    """Build commercial-clean global conditioning vector [COND_DIM=22].

    G2 v2 layout: [source_is_lidar, source_told, family(19), family_told].
    Backward-compatible with legacy callers passing (amount, amount_keep) when source_is_lidar is None.
    """
    cv = np.zeros(COND_DIM, dtype=np.float32)
    if source_is_lidar is not None or source_told is not None:
        told = True if source_told is None else bool(source_told)
        if told:
            cv[0] = float(np.clip(0.0 if source_is_lidar is None else source_is_lidar, 0.0, 1.0))
            cv[1] = 1.0
    elif amount_keep:
        cv[0] = float(np.clip(amount, -2.5, 2.5))
        cv[1] = 1.0
    if family_keep and 0 <= fam_idx < len(FAMILIES):
        cv[2 + fam_idx] = 1.0
        cv[2 + len(FAMILIES)] = 1.0
    return cv


# ---- World-hashed deterministic Gaussian noise ----

def _splitmix64(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        x = np.asarray(x, dtype=np.uint64)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return x ^ (x >> np.uint64(31))


def world_noise(seed: int, iy0: int, ix0: int, h: int = WIN, w: int = WIN, c: int = OUT_CH) -> np.ndarray:
    """Deterministic world-cell Gaussian N(0, 1) noise of shape (c, h, w) float32."""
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
    """Sample an (n, n) equal-area (local LAEA) 240 m window centered at (lat, lon)."""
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
    missing_land = (~cop_valid) & (etopo > 5.0)
    if float(missing_land.mean()) > 0.01:
        return None

    cop_clean = np.where(cop_valid, cop, etopo).astype(np.float64)
    et64 = etopo.astype(np.float64)
    gy, gx = np.gradient(cop_clean)
    grad = np.hypot(gx, gy)

    is_m42_flat = cop_valid & (np.abs(cop_clean + 42.0) <= 2.5) & (grad < 0.8) & (et64 <= 25.0)
    is_zero_sea = cop_valid & (np.abs(cop_clean) <= 0.5) & (grad < 0.8) & (et64 <= -8.0)
    ocean_seed = ((~cop_valid) & (et64 <= 5.0)) | is_m42_flat | is_zero_sea

    m42_seam = ndimage.binary_dilation(is_m42_flat, iterations=4) & (cop_clean >= -45.0) & (cop_clean <= 0.5) & (et64 <= 50.0)
    sea_candidate = ocean_seed | m42_seam | (cop_valid & (np.abs(cop_clean) <= 0.5) & (grad < 0.8) & (et64 <= 250.0))
    if ocean_seed.any():
        lbl, _ = ndimage.label(sea_candidate, structure=np.ones((3, 3)))
        seed_lbls = np.unique(lbl[ocean_seed])
        seed_lbls = seed_lbls[seed_lbls > 0]
        sea = np.isin(lbl, seed_lbls)
        sea |= ndimage.binary_closing(sea, structure=np.ones((5, 5))) & (cop_clean <= 0.5) & (et64 <= -5.0)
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

    # 1. Mirror-safe filter reach check
    reach = int(4.0 * HP_CELLS + 0.5) + int(4.0 * BAND_CELLS + 0.5)
    assert reach <= PAD_MARGIN, f"Filter overflow: reach={reach} > PAD_MARGIN={PAD_MARGIN}"

    # 2. Cubic B-spline & scale law NumPy vs PyTorch parity
    rng = np.random.default_rng(42)
    c960 = rng.normal(800.0, 350.0, size=(80, 80))
    up_np = up_plan_np(c960)
    up_pt = up_plan_t(torch.from_numpy(c960.astype(np.float32))[None])[0].numpy()
    assert np.abs(up_np - up_pt).max() < 2e-3, f"up_plan mismatch: {np.abs(up_np - up_pt).max()}"

    sc_np, hp_np = compute_scale_np(up_np, DEFAULT_SCALE_META, blur_s=0.35)
    sc_pt, hp_pt = compute_scale_t(torch.from_numpy(up_np.astype(np.float32))[None], DEFAULT_SCALE_META, blur_s=0.35)
    sc_diff = float(np.abs(sc_np - sc_pt[0].numpy()).max())
    hp_diff = float(np.abs(hp_np - hp_pt[0].numpy()).max())
    assert sc_diff < 5e-3 and hp_diff < 5e-3, f"scale/hp mismatch: sc={sc_diff} hp={hp_diff}"

    # 3. 1-channel encode/decode round-trip (NumPy & PyTorch)
    h_test = up_np + 0.8 * sc_np * rng.standard_normal((320, 320))
    y_np = encode_target_np(h_test, up_np, sc_np, DEFAULT_SCALE_META)
    rec_np = decode_target_np(y_np, up_np, sc_np, DEFAULT_SCALE_META)
    err_np = float(np.abs(rec_np - h_test).max())
    y_pt = encode_target_t(torch.from_numpy(h_test.astype(np.float32))[None],
                           torch.from_numpy(up_np.astype(np.float32))[None],
                           sc_pt, DEFAULT_SCALE_META)
    rec_pt = decode_target_t(y_pt, torch.from_numpy(up_np.astype(np.float32))[None], sc_pt, DEFAULT_SCALE_META)[0].numpy()
    err_pt = float(np.abs(rec_pt - h_test).max())
    assert err_np < 1e-3 and err_pt < 5e-3, f"Roundtrip failed: np={err_np} pt={err_pt}"

    # 4. Fast D8 drainage on 80x80 (speed + physical sanity on sloped valley)
    yy, xx = np.mgrid[0:80, 0:80].astype(np.float64)
    valley = 500.0 + 10.0 * np.abs(xx - 40.0) + 2.0 * yy
    t0 = time.perf_counter()
    a960 = area960_m2(valley)
    d8_ms = (time.perf_counter() - t0) * 1e3
    assert a960[0, 40] > 4000 * CELL960_M2 and a960[79, 0] == CELL960_M2, f"Bad D8 valley: {a960[0, 40]/CELL960_M2}"

    # 5. Spatial conditioning np vs pt parity
    dr_240 = upsample_bilinear_np(log_area960(c960)).astype(np.float32)
    oc_240 = np.zeros((320, 320), dtype=np.float32)
    csp_np = build_cond_sp_np(up_np, hp_np, sc_np, dr_240, oc_240, blur_s=0.35, keep_hp=1.0, keep_dr=1.0)
    csp_pt = build_cond_sp_t(
        torch.from_numpy(up_np.astype(np.float32))[None], hp_pt, sc_pt,
        torch.from_numpy(dr_240)[None], torch.from_numpy(oc_240)[None],
        blur_s=0.35, keep_hp=1.0, keep_dr=1.0,
    )[0].numpy()
    csp_diff = float(np.abs(csp_np - csp_pt).max())
    assert csp_diff < 5e-4, f"cond_sp mismatch: {csp_diff}"

    # 6. World noise overlap, decode projection, & exact rotated-footprint exclusion
    n0 = world_noise(1234, 100, 200, 256, 256, OUT_CH)
    n1 = world_noise(1234, 100 + STRIDE, 200 + STRIDE, 256, 256, OUT_CH)
    assert float(np.abs(n0[:, STRIDE:, STRIDE:] - n1[:, :WIN - STRIDE, :WIN - STRIDE]).max()) == 0.0
    assert excluded_from_training(36.10, -112.10) and not excluded_from_training(40.0, -75.0)
    # Rotated 384x384 @ 960 m window (half-side 184.3 km) centered 200 km north of Colorado Plateau:
    # north-up (az=0) clears cleanly, while 45-deg rotated corner (half-diag 260.7 km) penetrates and MUST be excluded!
    test_lat = 40.0 + 200.0 / 111.32
    assert not footprint_excluded_from_training(test_lat, -111.5, half_side_km=184.3, azimuth_deg=0.0, margin_km=5.0)
    assert footprint_excluded_from_training(test_lat, -111.5, half_side_km=184.3, azimuth_deg=45.0, margin_km=5.0)
    h_proj = smooth_coarse_project_np(h_test, c960, factor=COARSE_FACTOR, iters=3)
    proj_drift = float(np.sqrt(np.mean((coarse_mean_960(h_proj) - c960) ** 2)))
    raw_drift = float(np.sqrt(np.mean((coarse_mean_960(h_test) - c960) ** 2)))
    assert proj_drift < 0.35 * max(raw_drift, 1e-6), f"Projection did not shrink drift: {proj_drift} vs {raw_drift}"

    print(f"geometry [lv30-mirror 1ch @ 960m] OK | reach={reach}<={PAD_MARGIN} | d8_80x80={d8_ms:.2f}ms | "
          f"roundtrip_pt={err_pt:.1e}m | csp_diff={csp_diff:.1e} | proj_drift={raw_drift:.1f}->{proj_drift:.1f}m")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    if ap.parse_args().selftest:
        selftest()
