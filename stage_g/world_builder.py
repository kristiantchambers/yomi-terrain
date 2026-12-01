#!/usr/bin/env python3
"""Deterministic Physics-Based 1 km (960 m) World Builder (`stage_g/world_builder.py`).

Replaces neural G1 (dropped after Voronoi/Azgaar oatmeal artifacts) with a fast,
100% commercial-clean geomorphological solver built on:
  1. Multi-scale domain-warped tectonic uplift & crustal fault ridges (zero Voronoi)
  2. Unconditionally stable O(N) implicit Braun-Willett (2013) Stream-Power fluvial incision
     with exact Priority-Flood depression routing (zero artificial sinks, genuine dendritic rivers)
  3. Elevation-stratified rock hardness K(z) for flat-topped table mountains & terraced canyons
  4. Glacial U-valley / drowned fjord carving for alpine & coastal fjord worlds
  5. Thermal talus relaxation & alluvial floodplain smoothing for quiet < 2 deg valley floors
  6. Direct real-Earth commercial-clean DEM import (`from_earth_region`)

Outputs exact Stage G2 (`240 m`) conditioning tensors (`960 m` heightmap, normalized D8 drainage,
ocean & lake masks, and 19-family global conditioning) matching `stage_g/geometry.py`.

    ~/Code/Pilgrim/build/td-venv/bin/python stage_g/world_builder.py --selftest
"""
from __future__ import annotations

import argparse
import heapq
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import geometry as G  # noqa: E402


@dataclass
class World960:
    """Simulated or imported 960 m world tile ready to feed Stage G2 (240 m)."""
    h960: np.ndarray        # (H, W) float32 elevation in meters (<= 0 m = ocean)
    sea_mask: np.ndarray    # (H, W) float32 in [0, 1]
    lake_mask: np.ndarray   # (H, W) float32 in [0, 1]
    drain_log: np.ndarray   # (H, W) float32 log10(area960_m2) / 10.0
    family: str             # canonical G.FAMILIES name
    dx_m: float = G.PLAN_DX


# ---- Smooth band-limited fractal value noise & domain warping (zero grid/Voronoi artifacts) ----

def _smooth_noise(shape: tuple[int, int], period_px: float, rng: np.random.Generator) -> np.ndarray:
    H, W = shape
    gh = max(3, int(math.ceil(H / max(period_px, 1.0))) + 3)
    gw = max(3, int(math.ceil(W / max(period_px, 1.0))) + 3)
    grid = rng.standard_normal((gh, gw)).astype(np.float64)
    yy = np.linspace(1.0, gh - 2.0, H)
    xx = np.linspace(1.0, gw - 2.0, W)
    Y, X = np.meshgrid(yy, xx, indexing="ij")
    out = ndimage.map_coordinates(grid, [Y, X], order=3, mode="nearest")
    std = float(out.std())
    return out / max(std, 1e-6)


def _fbm(shape: tuple[int, int], base_period: float, octaves: int, persistence: float,
         rng: np.random.Generator, ridged: bool = False) -> np.ndarray:
    acc = np.zeros(shape, dtype=np.float64)
    amp = 1.0
    norm = 0.0
    per = max(5.0, float(base_period))
    for _ in range(octaves):
        n = _smooth_noise(shape, per, rng)
        if ridged:
            # C^inf smooth ridge folds so fluvial erosion carves 1-2 px ridges organically
            n = 1.0 - np.sqrt(n * n + 0.06)
            n = np.clip(n, 0.0, 1.0) ** 1.4
        acc += amp * n
        norm += amp
        amp *= persistence
        per = max(5.0, per * 0.55)
    return acc / max(norm, 1e-6)


def _domain_warp(field: np.ndarray, amp_px: float, period_px: float, rng: np.random.Generator) -> np.ndarray:
    H, W = field.shape
    dy = _smooth_noise((H, W), period_px, rng) * amp_px
    dx = _smooth_noise((H, W), period_px, rng) * amp_px
    Y, X = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
    return ndimage.map_coordinates(field, [np.clip(Y + dy, 0, H - 1), np.clip(X + dx, 0, W - 1)], order=3, mode="nearest")


# ---- Priority-Flood D8 routing + O(N) Braun-Willett (2013) implicit stream-power solver ----

_D8_NBRS = (
    (-1, -1, math.sqrt(2.0)), (-1, 0, 1.0), (-1, 1, math.sqrt(2.0)),
    (0, -1, 1.0),                           (0, 1, 1.0),
    (1, -1, math.sqrt(2.0)),  (1, 0, 1.0),  (1, 1, math.sqrt(2.0)),
)


def _d8_route_and_fill(h: np.ndarray, ocean: np.ndarray,
                       rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Priority-Flood depression filling (with ocean & boundary outlets) + Rho8/D8 receiver/distance/area.

    When `rng` is supplied, uses Fairfield & Leymarie (1991) Rho8 unbiased stochastic diagonal weighting
    so flow on planar slopes never locks into 0/90-deg parallel washboard grooves or 1-px comb teeth.
    """
    H, W = h.shape
    filled = np.asarray(h, dtype=np.float64).copy()
    seen = np.zeros((H, W), dtype=np.bool_)
    heap: list[tuple[float, int, int]] = []
    heappush = heapq.heappush
    heappop = heapq.heappop

    for i in range(H):
        for j in (0, W - 1):
            if not seen[i, j]:
                seen[i, j] = True
                heappush(heap, (float(filled[i, j]), i, j))
    for j in range(1, W - 1):
        for i in (0, H - 1):
            if not seen[i, j]:
                seen[i, j] = True
                heappush(heap, (float(filled[i, j]), i, j))
    oi, oj = np.nonzero(ocean)
    for i, j in zip(oi.tolist(), oj.tolist()):
        if not seen[i, j]:
            seen[i, j] = True
            heappush(heap, (float(filled[i, j]), i, j))

    eps = 1e-4
    while heap:
        z, i, j = heappop(heap)
        for di, dj, _ in _D8_NBRS:
            ni, nj = i + di, j + dj
            if 0 <= ni < H and 0 <= nj < W and not seen[ni, nj]:
                seen[ni, nj] = True
                nz = float(filled[ni, nj])
                if nz <= z:
                    nz = z + eps
                    filled[ni, nj] = nz
                heappush(heap, (nz, ni, nj))

    idx_grid = np.arange(H * W, dtype=np.int32).reshape(H, W)
    recv = np.full((H, W), -1, dtype=np.int32)
    dist = np.ones((H, W), dtype=np.float64)
    best_sl = np.zeros((H, W), dtype=np.float64)
    # Symmetric slope jitter in [0.72, 1.28] across all 8 neighbors enables ~35-40% diagonal capture
    # even on pure N-S / E-W cliff walls, forcing rills to coalesce into dendritic alcoves (zero comb teeth)
    for di, dj, d_cell in _D8_NBRS:
        r_src = slice(max(0, -di), min(H, H - di))
        c_src = slice(max(0, -dj), min(W, W - dj))
        r_dst = slice(max(0, di), min(H, H + di))
        c_dst = slice(max(0, dj), min(W, W + dj))
        dh = filled[r_src, c_src] - filled[r_dst, c_dst]
        sl = dh / d_cell
        if rng is not None:
            sl = sl * rng.uniform(0.72, 1.28, size=dh.shape)
        better = sl > best_sl[r_src, c_src]
        best_sl[r_src, c_src] = np.where(better, sl, best_sl[r_src, c_src])
        recv[r_src, c_src] = np.where(better, idx_grid[r_dst, c_dst], recv[r_src, c_src])
        dist[r_src, c_src] = np.where(better, d_cell, dist[r_src, c_src])

    recv[ocean] = -1
    order = np.argsort(-filled.ravel(), kind="stable")
    recv_flat = recv.ravel()
    acc = np.ones(H * W, dtype=np.float64)
    for k in order:
        rk = int(recv_flat[k])
        if rk >= 0:
            acc[rk] += acc[k]
    return filled, recv_flat, dist.ravel(), acc, order


def _max_one_sided_slope(h: np.ndarray, dx_m: float) -> np.ndarray:
    """Checkerboard-aware slope magnitude (max of forward/backward finite differences)."""
    p = np.pad(h, 1, mode="edge")
    gx = np.maximum(np.abs(p[1:-1, 2:] - h), np.abs(h - p[1:-1, :-2])) / dx_m
    gy = np.maximum(np.abs(p[2:, 1:-1] - h), np.abs(h - p[:-2, 1:-1])) / dx_m
    return np.hypot(gx, gy)


def _laplacian_9pt(h: np.ndarray) -> np.ndarray:
    """Isotropic 9-point stencil (damps (-1)^(i+j) checkerboard modes cleanly)."""
    p = np.pad(h, 1, mode="edge")
    ortho = p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]
    diag = p[:-2, :-2] + p[:-2, 2:] + p[2:, :-2] + p[2:, 2:]
    lap = (0.20 * ortho + 0.05 * diag) - h
    lap[0, :] = lap[-1, :] = lap[:, 0] = lap[:, -1] = 0.0
    return lap


def _erode_braun_willett(h0: np.ndarray, uplift: np.ndarray, ocean: np.ndarray,
                         k_base: float = 0.12, m_sp: float = 0.48,
                         steps: int = 40, dt: float = 1.0,
                         strata_amp: float = 0.0, strata_period_m: float = 280.0,
                         talus_max_slope: float = 0.35, diff_alpha: float = 0.03,
                         glacial_strength: float = 0.0, dx_m: float = G.PLAN_DX,
                         rng: np.random.Generator | None = None) -> np.ndarray:
    """Implicit Braun-Willett (2013) stream-power fluvial erosion + Rho8 routing + isotropic 9-pt talus."""
    h = np.asarray(h0, dtype=np.float64).copy()
    land = ~ocean
    H, W = h.shape
    sa = float(np.clip(strata_amp, 0.0, 0.42))
    glacial_end = max(steps // 2, steps - 8)
    erode_rng = rng if rng is not None else np.random.default_rng(1337)
    # Smooth spatial rock-fracture heterogeneity so mesa/canyon rims erode into irregular amphitheaters
    frac_map = (1.0 + 0.35 * _fbm((H, W), base_period=max(10.0, min(H, W) * 0.14), octaves=2, persistence=0.5, rng=erode_rng)).ravel()
    frac_map = np.clip(frac_map, 0.55, 1.55)
    # Distance-tapered shelf & coastal uplift taper prevent 500 m 1-cell coastal step walls / Gibbs ringing
    if ocean.any():
        sea_dist = ndimage.distance_transform_edt(ocean)
        land_dist = ndimage.distance_transform_edt(land)
        shelf_cap = -2.5 - 57.5 * np.clip((sea_dist - 1.0) / 4.0, 0.0, 1.0)
        uplift_eff = uplift * np.clip(land_dist / 2.2, 0.20, 1.0)
    else:
        shelf_cap = np.zeros((H, W), dtype=np.float64)
        uplift_eff = uplift

    for step in range(steps):
        # 1) Tectonic uplift on land (smoothly tapered toward shoreline)
        h[land] += uplift_eff[land] * dt

        # 2) Symmetric stochastic D8 routing & multi-flow smoothed drainage area (wider early for coalescence)
        filled, recv, dist_cells, acc_cells, order = _d8_route_and_fill(h, ocean, rng=erode_rng)
        acc_2d = acc_cells.reshape(H, W)
        sig_acc = 1.0 if step < (steps // 2) else 0.70
        acc_eff = (0.50 * acc_2d + 0.50 * ndimage.gaussian_filter(acc_2d, sigma=sig_acc, mode="nearest")).ravel()

        # 3) Rock erodibility K (fracture-modulated + gently smoothed strata to forbid 1-px oscillations)
        h_flat = h.ravel()
        if sa > 0.0:
            h_ref = ndimage.gaussian_filter(h, sigma=0.8, mode="nearest").ravel()
            band = 0.5 * (1.0 + np.cos(2.0 * math.pi * h_ref / max(strata_period_m, 60.0)))
            k_eff = k_base * frac_map * (1.0 - sa * (band ** 1.5))
        else:
            k_eff = k_base * frac_map

        # 4) Downstream-to-upstream exact implicit stream-power solve: h_i = (h_i + a*h_r) / (1 + a)
        coeff = k_eff * (acc_eff ** m_sp) * dt / dist_cells
        land_flat = land.ravel()
        for k in order[::-1]:
            if not land_flat[k]:
                continue
            rk = int(recv[k])
            if rk < 0:
                continue
            a = float(coeff[k])
            if a > 0.0:
                hr = float(h_flat[rk])
                if h_flat[k] > hr:
                    h_flat[k] = (h_flat[k] + a * hr) / (1.0 + a)
        h = h_flat.reshape(H, W)

        # 5) Optional glacial U-valley carving (bounded in mid-run, followed by 8 fluvial breach steps)
        if glacial_strength > 0.0 and (steps // 2 <= step < glacial_end):
            ice_flux = np.log1p(np.maximum(acc_2d - 6.0, 0.0))
            u_zone = ndimage.gaussian_filter(np.clip((ice_flux - 1.5) / 2.8, 0.0, 1.0), sigma=0.8)
            carve = glacial_strength * u_zone * np.clip((h + 160.0) / 700.0, 0.0, 1.0)
            h[land] -= carve[land]

        # 6) Isotropic 9-point thermal talus relaxation (eliminates 1-px checkerboard modes cleanly)
        if diff_alpha > 0.0:
            lap = _laplacian_9pt(h)
            sl = _max_one_sided_slope(h, dx_m)
            excess = np.clip((sl - talus_max_slope) / max(talus_max_slope, 0.05), 0.0, 2.0)
            h[land] += (diff_alpha * (0.45 + 1.6 * excess) * lap)[land]

        # Smooth distance-tapered shelf offshore (zero Gibbs ringing across shoreline)
        h[ocean] = np.minimum(h[ocean], shelf_cap[ocean])

    return h


# ---- Biome Presets ----

PRESETS = (
    "alpine_spine",
    "canyon_plateau",
    "table_mountains",
    "fjords_coast",
    "plains_basin",
    "volcanic_island",
    "karst_towers",
    "karst_plateau",
    "badlands_scarp",
    "basin_and_range",
    "sand_sea",
    "granite_domes",
    "sandstone_pillars",
    "shield_lake_country",
    "volcanic_highlands",
    "shale_hills",
)


def build_world(preset: str = "alpine_spine", size: int = 160, seed: int = 42) -> World960:
    """Synthesize a clean, physically eroded 960 m world tile (`size x size`, e.g. 160 -> 153.6 km)."""
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}; choose from {PRESETS}")
    rng = np.random.default_rng(int(seed))
    H = W = int(size)
    Y, X = np.meshgrid(np.linspace(-1.0, 1.0, H), np.linspace(-1.0, 1.0, W), indexing="ij")

    if preset == "alpine_spine":
        # Hierarchical alpine massif with sweeping C^inf arêtes and breached glacial U-valleys
        ang = rng.uniform(-0.5, 0.5)
        u_rot = X * math.cos(ang) + Y * math.sin(ang)
        v_rot = -X * math.sin(ang) + Y * math.cos(ang)
        envelope = np.exp(-((u_rot - 0.16 * np.sin(2.5 * v_rot)) / 0.56) ** 2)
        envelope = _domain_warp(envelope, amp_px=size * 0.11, period_px=size * 0.34, rng=rng)
        ridged_macro = _fbm((H, W), base_period=size * 0.24, octaves=4, persistence=0.52, rng=rng, ridged=True)
        broad = _fbm((H, W), base_period=size * 0.42, octaves=3, persistence=0.45, rng=rng, ridged=False)
        h0 = 320.0 + 2450.0 * (0.22 + 0.78 * envelope) * (0.35 + 0.65 * ridged_macro) + 220.0 * np.clip(broad + 0.4, 0.0, 1.6)
        uplift = 36.0 * (0.25 + 0.75 * envelope) * (0.45 + 0.70 * ridged_macro) + 3.5
        ocean = np.zeros((H, W), dtype=np.bool_)
        h = _erode_braun_willett(
            h0, uplift, ocean, k_base=0.12, m_sp=0.48, steps=44, dt=1.0,
            talus_max_slope=0.38, diff_alpha=0.04, glacial_strength=11.0,
        )
        family = "glacial"

    elif preset == "canyon_plateau":
        # Uplifted Colorado-style horizontal sedimentary plateau incised by a warped dendritic canyon network
        plat = 2100.0 + 70.0 * _fbm((H, W), base_period=size * 0.52, octaves=3, persistence=0.40, rng=rng)
        seed_micro = 14.0 * _fbm((H, W), base_period=size * 0.16, octaves=3, persistence=0.45, rng=rng)
        tilt = 150.0 * (0.50 * X + 0.50 * Y)
        # Domain-warped coordinates give natural meandering rivers & branching canyon networks
        Xw = _domain_warp(X, amp_px=size * 0.09, period_px=size * 0.26, rng=rng)
        Yw = _domain_warp(Y, amp_px=size * 0.09, period_px=size * 0.26, rng=rng)
        trunk = -940.0 * np.exp(-(((Xw - 0.15 * np.sin(2.8 * Yw)) / 0.095) ** 2))
        t1 = -560.0 * np.exp(-(((Yw + 0.34 - 0.45 * Xw) / 0.075) ** 2)) * np.clip((Xw + 0.10) * 3.0, 0.0, 1.0)
        t2 = -500.0 * np.exp(-(((Yw - 0.30 + 0.52 * Xw) / 0.075) ** 2)) * np.clip((-Xw + 0.15) * 3.0, 0.0, 1.0)
        t3 = -410.0 * np.exp(-(((Yw - 0.05 - 0.72 * Xw) / 0.065) ** 2)) * np.clip((Xw - 0.05) * 3.5, 0.0, 1.0)
        t4 = -360.0 * np.exp(-(((Yw + 0.12 + 0.65 * Xw) / 0.065) ** 2)) * np.clip((-Xw - 0.02) * 3.5, 0.0, 1.0)
        incision = np.minimum.reduce([trunk, t1, t2, t3, t4])
        h0 = plat + tilt + seed_micro + incision
        ocean = np.zeros((H, W), dtype=np.bool_)
        in_canyon = np.clip(-incision / 300.0, 0.0, 1.0)
        uplift = 4.0 + 14.0 * in_canyon
        uplift[-2:, :] = 0.0
        uplift[:2, :] = 0.0
        h = _erode_braun_willett(
            h0, uplift, ocean, k_base=0.085, m_sp=0.50, steps=36, dt=1.0,
            strata_amp=0.38, strata_period_m=240.0, talus_max_slope=0.45, diff_alpha=0.045,
        )
        # Continuous sigmoid flat-rim preservation (zero discontinuous step boundary)
        sl = _max_one_sided_slope(h, G.PLAN_DX)
        rim_w = 1.0 / (1.0 + np.exp((sl - 0.06) / 0.02))
        h_sm = ndimage.gaussian_filter(h, sigma=1.1, mode="nearest")
        h = (1.0 - 0.65 * rim_w) * h + (0.65 * rim_w) * h_sm
        family = "canyon"

    elif preset == "table_mountains":
        # Broad flat-topped sandstone tepui / Saharan Akakus massifs with fracture-jointed alcoves (arid caprock)
        plain = 480.0 + 35.0 * _fbm((H, W), base_period=size * 0.55, octaves=3, persistence=0.40, rng=rng)
        massif_raw = _fbm((H, W), base_period=size * 0.42, octaves=3, persistence=0.45, rng=rng)
        # Irregular geological jointing & embayments break straight scarps into natural promontories & alcoves
        joints = 0.28 * _fbm((H, W), base_period=size * 0.15, octaves=3, persistence=0.50, rng=rng)
        massif_w = _domain_warp(massif_raw + joints, amp_px=size * 0.09, period_px=size * 0.26, rng=rng)
        mesa_mask = 1.0 / (1.0 + np.exp(-9.5 * (massif_w - 0.04)))
        tier2 = 1.0 / (1.0 + np.exp(-10.5 * (massif_w - 0.52)))
        cap_detail = 14.0 * _fbm((H, W), base_period=size * 0.22, octaves=3, persistence=0.42, rng=rng)
        h0 = plain + 560.0 * mesa_mask + 260.0 * tier2 + cap_detail * mesa_mask
        uplift = 6.0 * mesa_mask + 1.0
        ocean = np.zeros((H, W), dtype=np.bool_)
        # Arid caprock erodes gently along joint embayments (zero alpine comb-flute parallel grooves!)
        h = _erode_braun_willett(
            h0, uplift, ocean, k_base=0.032, m_sp=0.46, steps=16, dt=1.0,
            strata_amp=0.35, strata_period_m=200.0, talus_max_slope=0.48, diff_alpha=0.055,
        )
        sl = _max_one_sided_slope(h, G.PLAN_DX)
        flat_w = 1.0 / (1.0 + np.exp((sl - 0.055) / 0.018))
        h_sm = ndimage.gaussian_filter(h, sigma=1.0, mode="nearest")
        h = (1.0 - 0.65 * flat_w) * h + (0.65 * flat_w) * h_sm
        family = "table_mountains"

    elif preset == "fjords_coast":
        # Glaciated western coast with continuous shelf bathymetry and deep drowned fjords cutting inland
        coast_line = -0.22 + 0.16 * np.sin(2.8 * Y + rng.uniform(0, 6.28))
        coast_line = _domain_warp(coast_line.copy(), size * 0.08, size * 0.28, rng)
        inland = X - coast_line
        ridged = _fbm((H, W), base_period=size * 0.22, octaves=4, persistence=0.52, rng=rng, ridged=True)
        # Angled + domain-warped glacial fjord troughs (22-32 deg, zero 90-deg L-bends or straight spits)
        fj = np.zeros((H, W), dtype=np.float64)
        for fy, slope_ang in ((-0.48, 0.42), (0.04, -0.38), (0.50, 0.34)):
            wiggle = fy + slope_ang * X + 0.08 * np.sin(3.8 * X + rng.uniform(0, 6.28))
            trough = np.exp(-(((Y - wiggle) / 0.080) ** 2)) * np.clip((0.68 - inland) / 0.45, 0.0, 1.0)
            fj = np.maximum(fj, trough)
        fj = _domain_warp(fj, amp_px=size * 0.05, period_px=size * 0.24, rng=rng)
        # Smooth continuous continental shelf (-2.5 m -> -220 m, zero offshore Gibbs ringing)
        h_land = 1720.0 * np.clip(inland / 0.65, 0.0, 1.25) ** 0.72 * (0.42 + 0.80 * ridged) - 1220.0 * fj
        h_sea = -2.5 - 220.0 * np.clip(-inland / 0.60, 0.0, 1.0) ** 0.90
        h0 = np.where(inland < 0.0, h_sea, h_land)
        ocean = h0 <= 0.0
        uplift = np.where(ocean, 0.0, 28.0 * (0.45 + 0.70 * ridged))
        h = _erode_braun_willett(
            h0, uplift, ocean, k_base=0.12, m_sp=0.48, steps=38, dt=1.0,
            talus_max_slope=0.44, diff_alpha=0.035, glacial_strength=18.0,
        )
        ocean = (h <= 0.0)
        family = "fjords"

    elif preset == "plains_basin":
        # Broad continental river basin with subtle 25-75 m floodplain terraces, meanders, and gentle bluffs
        broad = _fbm((H, W), base_period=size * 0.38, octaves=4, persistence=0.48, rng=rng)
        terrace = _fbm((H, W), base_period=size * 0.16, octaves=3, persistence=0.46, rng=rng)
        basin = 150.0 + 165.0 * (X * X + 0.35 * Y * Y) + 95.0 * broad + 34.0 * terrace
        Yw = _domain_warp(Y, amp_px=size * 0.07, period_px=size * 0.28, rng=rng)
        meander = 0.24 * np.sin(2.9 * Yw + rng.uniform(0, 6.28))
        basin -= 78.0 * np.exp(-(((X - meander) / 0.11) ** 2))
        uplift = np.full((H, W), 7.5, dtype=np.float64) * (0.55 + 0.75 * np.abs(X))
        ocean = np.zeros((H, W), dtype=np.bool_)
        h = _erode_braun_willett(
            basin, uplift, ocean, k_base=0.14, m_sp=0.48, steps=30, dt=1.0,
            talus_max_slope=0.14, diff_alpha=0.025,
        )
        family = "plains"

    elif preset == "volcanic_island":
        # Ocean-ringed volcanic stratovolcano + flank cone with radial azimuthal ridges & intact summit caldera
        dx1 = (X + 0.05) * 1.25
        dy1 = (Y - 0.03) * 1.25
        r1 = np.hypot(dx1, dy1)
        theta1 = np.arctan2(dy1, dx1)
        # Smooth multi-frequency azimuthal perturbation prevents D8 horizontal washboard lock-in
        az_mod = 1.0 + 0.10 * np.sin(5.0 * theta1 + 0.7) + 0.07 * np.cos(9.0 * theta1 - 1.1) + 0.05 * np.sin(13.0 * theta1 + 2.3)
        r1_w = _domain_warp(r1 * az_mod, amp_px=size * 0.06, period_px=size * 0.24, rng=rng)
        r2 = np.hypot((X - 0.34) * 1.85, (Y + 0.28) * 1.85)
        cone1 = 3050.0 * np.exp(-((r1_w / 0.38) ** 1.38))
        cone2 = 1380.0 * np.exp(-((r2 / 0.28) ** 1.45))
        # Subtle radial ribs guide organic barrancos without pinching the summit into an X-crease
        radial_ribs = 80.0 * np.exp(-((r1_w - 0.22) / 0.16) ** 2) * (0.5 * np.sin(7.0 * theta1 + 0.4) + 0.5 * np.cos(11.0 * theta1 - 0.9))
        ridged = _fbm((H, W), base_period=size * 0.22, octaves=4, persistence=0.50, rng=rng, ridged=True)
        shield = np.maximum(cone1, cone2) + radial_ribs - 240.0
        h0 = shield + np.clip((shield + 80.0) / 500.0, 0.0, 1.0) * 260.0 * (ridged - 0.3)
        ocean = h0 <= 0.0
        uplift = np.where(ocean, 0.0, 24.0 * np.exp(-((r1_w / 0.44) ** 2)) + 9.0 * np.exp(-((r2 / 0.32) ** 2)))
        h = _erode_braun_willett(
            h0, uplift, ocean, k_base=0.13, m_sp=0.48, steps=36, dt=1.0,
            talus_max_slope=0.38, diff_alpha=0.035,
        )
        # Clear circular volcanic caldera rim lip + bowl preserved post-erosion
        caldera_rim = 140.0 * np.exp(-(((r1 - 0.088) / 0.030) ** 2)) * np.clip((h - 700.0) / 700.0, 0.0, 1.0)
        caldera_bowl = 520.0 * np.exp(-((r1 / 0.072) ** 2)) * np.clip((h - 700.0) / 700.0, 0.0, 1.0)
        h = h + caldera_rim - caldera_bowl
        ocean = h <= 0.0
        family = "volcanic_islands"

    elif preset == "karst_towers":
        # Guilin / Fenglin tropical residual cone-and-tower karst rising abruptly from a flat meandering polje plain
        polje = 180.0 + 14.0 * _fbm((H, W), base_period=size * 0.50, octaves=3, persistence=0.40, rng=rng)
        Xw = _domain_warp(X, amp_px=size * 0.09, period_px=size * 0.28, rng=rng)
        Yw = _domain_warp(Y, amp_px=size * 0.09, period_px=size * 0.28, rng=rng)
        river = -55.0 * np.exp(-(((Xw - 0.22 * np.sin(2.7 * Yw + 0.5)) / 0.080) ** 2))
        belt = np.clip(1.0 - np.exp(-(((Xw - 0.22 * np.sin(2.7 * Yw + 0.5)) / 0.14) ** 2)), 0.0, 1.0)
        cones_a = np.clip(_fbm((H, W), base_period=size * 0.075, octaves=4, persistence=0.56, rng=rng, ridged=True), 0.0, 1.0)
        cones_b = np.clip(0.45 + 0.65 * _fbm((H, W), base_period=size * 0.22, octaves=3, persistence=0.48, rng=rng), 0.0, 1.2)
        mogotes = (cones_a ** 1.55) * cones_b * belt
        h0 = polje + river + 1150.0 * mogotes
        ocean = np.zeros((H, W), dtype=np.bool_)
        uplift = 1.0 + 14.0 * mogotes
        h = _erode_braun_willett(
            h0, uplift, ocean, k_base=0.045, m_sp=0.46, steps=16, dt=1.0,
            talus_max_slope=0.58, diff_alpha=0.022, rng=rng,
        )
        # Keep alluvial polje floor flat & quiet around steep karst cone bases
        sl = _max_one_sided_slope(h, G.PLAN_DX)
        fl_w = 1.0 / (1.0 + np.exp((sl - 0.045) / 0.015))
        h = (1.0 - 0.75 * fl_w) * h + (0.75 * fl_w) * ndimage.gaussian_filter(h, sigma=1.1, mode="nearest")
        family = "karst"

    elif preset == "karst_plateau":
        # Dinaric / Causse limestone plateau cut by a deep meandering karst gorge and smooth closed solution uvalas
        plat = 920.0 + 95.0 * _fbm((H, W), base_period=size * 0.45, octaves=3, persistence=0.44, rng=rng)
        Xw = _domain_warp(X, amp_px=size * 0.08, period_px=size * 0.26, rng=rng)
        Yw = _domain_warp(Y, amp_px=size * 0.08, period_px=size * 0.26, rng=rng)
        gorge = -480.0 * np.exp(-(((Yw - 0.20 * np.sin(3.1 * Xw)) / 0.075) ** 2))
        doline_raw = _fbm((H, W), base_period=size * 0.09, octaves=2, persistence=0.45, rng=rng)
        uvalas = -115.0 * (np.clip(-doline_raw - 0.35, 0.0, 1.2) ** 1.4) * np.clip(1.0 + gorge / 240.0, 0.0, 1.0)
        h0 = plat + 45.0 * X + gorge + uvalas
        ocean = np.zeros((H, W), dtype=np.bool_)
        uplift = 3.5 + 8.0 * np.clip(-gorge / 300.0, 0.0, 1.0)
        h = _erode_braun_willett(
            h0, uplift, ocean, k_base=0.060, m_sp=0.48, steps=22, dt=1.0,
            strata_amp=0.25, strata_period_m=180.0, talus_max_slope=0.44, diff_alpha=0.035, rng=rng,
        )
        # Re-impress gentle closed karst uvala bowls after stream-power breach
        h = h + 0.55 * uvalas
        family = "karst_plateau"

    elif preset == "badlands_scarp":
        # Retreating Painted Desert / White River badlands scarp between an upper table bench and a quiet desert wash
        Xw = _domain_warp(X, amp_px=size * 0.10, period_px=size * 0.24, rng=rng)
        Yw = _domain_warp(Y, amp_px=size * 0.10, period_px=size * 0.24, rng=rng)
        scarp_pos = Xw - 0.18 * np.sin(2.6 * Yw)
        bench = 1.0 / (1.0 + np.exp(-7.5 * (scarp_pos - 0.08)))
        outliers = np.clip(_fbm((H, W), base_period=size * 0.12, octaves=3, persistence=0.52, rng=rng, ridged=True), 0.0, 1.0)
        scarp_band = np.exp(-((scarp_pos / 0.36) ** 2))
        pediment = 420.0 + 55.0 * np.clip(scarp_pos + 0.8, 0.0, 2.0) + 16.0 * _fbm((H, W), base_period=size * 0.32, octaves=3, persistence=0.45, rng=rng)
        h0 = pediment + 310.0 * bench + 135.0 * outliers * scarp_band
        ocean = np.zeros((H, W), dtype=np.bool_)
        uplift = 1.0 + 11.0 * bench + 6.0 * scarp_band
        h = _erode_braun_willett(
            h0, uplift, ocean, k_base=0.165, m_sp=0.46, steps=34, dt=1.0,
            strata_amp=0.22, strata_period_m=110.0, talus_max_slope=0.36, diff_alpha=0.022, rng=rng,
        )
        # Smooth < 2 deg lower desert pediment wash
        wash_mask = np.clip((-scarp_pos - 0.18) / 0.25, 0.0, 1.0) * (1.0 / (1.0 + np.exp((_max_one_sided_slope(h, G.PLAN_DX) - 0.04) / 0.015)))
        h = (1.0 - 0.65 * wash_mask) * h + (0.65 * wash_mask) * ndimage.gaussian_filter(h, sigma=1.2, mode="nearest")
        family = "badlands"

    elif preset == "basin_and_range":
        # Great Basin parallel NNW-trending normal-fault horst ranges separated by wide bajada/playa graben valleys
        ang = rng.uniform(0.22, 0.38)
        u_rot = X * math.cos(ang) + Y * math.sin(ang)
        v_rot = -X * math.sin(ang) + Y * math.cos(ang)
        u_w = _domain_warp(u_rot, amp_px=size * 0.06, period_px=size * 0.30, rng=rng)
        # Asymmetric tilted fault-block ranges (~3 ranges across 150 km)
        phase = 3.1 * math.pi * u_w
        horst = np.clip(np.sin(phase) + 0.22 * np.sin(2.0 * phase + 0.6), 0.0, 1.3) ** 1.45
        along_mod = 0.55 + 0.45 * np.clip(0.5 + 0.5 * _fbm((H, W), base_period=size * 0.36, octaves=3, persistence=0.45, rng=rng), 0.0, 1.2)
        crest_detail = _fbm((H, W), base_period=size * 0.16, octaves=3, persistence=0.50, rng=rng, ridged=True)
        range_h = 1480.0 * horst * along_mod * (0.55 + 0.45 * crest_detail)
        playa_base = 1180.0 + 35.0 * (v_rot * v_rot) + 18.0 * _fbm((H, W), base_period=size * 0.45, octaves=2, persistence=0.40, rng=rng)
        h0 = playa_base + range_h
        ocean = np.zeros((H, W), dtype=np.bool_)
        uplift = 1.0 + 22.0 * horst * along_mod
        h = _erode_braun_willett(
            h0, uplift, ocean, k_base=0.095, m_sp=0.47, steps=32, dt=1.0,
            talus_max_slope=0.38, diff_alpha=0.040, rng=rng,
        )
        # Smooth alluvial fan -> flat playa floor transition in grabens
        in_basin = np.clip(1.0 - horst * 2.5, 0.0, 1.0)
        sl = _max_one_sided_slope(h, G.PLAN_DX)
        playa_w = in_basin * (1.0 / (1.0 + np.exp((sl - 0.035) / 0.012)))
        h = (1.0 - 0.75 * playa_w) * h + (0.75 * playa_w) * ndimage.gaussian_filter(h, sigma=1.4, mode="nearest")
        family = "basin_and_range"

    elif preset == "sand_sea":
        # Rub' al Khali / Namib macro-draa linear & star dune corridors over flat interdune sabkha (eolian, non-fluvial)
        ang = rng.uniform(-0.45, 0.45)
        u_rot = X * math.cos(ang) + Y * math.sin(ang)
        v_rot = -X * math.sin(ang) + Y * math.cos(ang)
        u_w = _domain_warp(u_rot, amp_px=size * 0.07, period_px=size * 0.28, rng=rng)
        v_w = _domain_warp(v_rot, amp_px=size * 0.07, period_px=size * 0.28, rng=rng)
        # Asymmetric eolian draa wave (~4.5 km spacing = ~4.7 cells @ 960 m) + secondary star-arm interference
        ph = 2.0 * math.pi * u_w * (size / 5.2) / 2.0
        asym = np.sin(ph + 0.38 * np.sin(ph))
        draa = np.clip(0.52 + 0.48 * asym, 0.0, 1.0) ** 1.75
        cross = np.clip(0.5 + 0.5 * np.sin(2.0 * math.pi * v_w * (size / 9.5) / 2.0), 0.0, 1.0) ** 1.4
        env = np.clip(0.55 + 0.55 * _fbm((H, W), base_period=size * 0.42, octaves=3, persistence=0.45, rng=rng), 0.15, 1.2)
        sabkha = 310.0 + 28.0 * X + 18.0 * _fbm((H, W), base_period=size * 0.55, octaves=2, persistence=0.40, rng=rng)
        h = sabkha + (135.0 * draa + 42.0 * draa * cross) * env
        # Gentle isotropic eolian crest smoothing (zero D8 fluvial stream gullies in hyper-arid erg!)
        h = ndimage.gaussian_filter(h, sigma=0.55, mode="nearest")
        ocean = np.zeros((H, W), dtype=np.bool_)
        family = "sand_sea"

    elif preset == "granite_domes":
        # Yosemite / Sierra batholith exfoliation pluton domes cut by deep glacial-fluvial U-troughs & master joints
        batholith = 1250.0 + 1150.0 * np.clip(0.55 + 0.48 * _fbm((H, W), base_period=size * 0.44, octaves=3, persistence=0.45, rng=rng), 0.0, 1.3)
        domes_raw = _fbm((H, W), base_period=size * 0.15, octaves=3, persistence=0.46, rng=rng)
        domes = 480.0 * (np.clip(0.55 + 0.50 * domes_raw, 0.0, 1.2) ** 1.6)
        Xw = _domain_warp(X, amp_px=size * 0.07, period_px=size * 0.28, rng=rng)
        Yw = _domain_warp(Y, amp_px=size * 0.07, period_px=size * 0.28, rng=rng)
        trough1 = -820.0 * np.exp(-(((Yw - 0.16 * np.sin(2.6 * Xw)) / 0.090) ** 2))
        trough2 = -520.0 * np.exp(-(((Xw + 0.15 - 0.35 * Yw) / 0.075) ** 2)) * np.clip((Yw + 0.15) * 2.5, 0.0, 1.0)
        h0 = batholith + domes + np.minimum(trough1, trough2)
        ocean = np.zeros((H, W), dtype=np.bool_)
        uplift = 6.0 + 18.0 * np.clip((h0 - 1200.0) / 1400.0, 0.0, 1.0)
        h = _erode_braun_willett(
            h0, uplift, ocean, k_base=0.075, m_sp=0.48, steps=30, dt=1.0,
            talus_max_slope=0.48, diff_alpha=0.055, glacial_strength=13.0, rng=rng,
        )
        family = "granite_domes"

    elif preset == "sandstone_pillars":
        # Canyonlands / Zhangjiajie fracture-dissected sandstone labyrinth with isolated buttes & continuous canyon drainage
        base_plain = 1220.0 + 45.0 * _fbm((H, W), base_period=size * 0.50, octaves=3, persistence=0.40, rng=rng)
        massif_raw = _fbm((H, W), base_period=size * 0.28, octaves=3, persistence=0.48, rng=rng)
        joint_net = 0.36 * _fbm((H, W), base_period=size * 0.11, octaves=3, persistence=0.52, rng=rng, ridged=True)
        labyrinth = _domain_warp(massif_raw + joint_net - 0.18, amp_px=size * 0.08, period_px=size * 0.24, rng=rng)
        buttes = 1.0 / (1.0 + np.exp(-10.5 * (labyrinth - 0.08)))
        spires = 1.0 / (1.0 + np.exp(-12.0 * (labyrinth - 0.42)))
        Xw = _domain_warp(X, amp_px=size * 0.09, period_px=size * 0.26, rng=rng)
        Yw = _domain_warp(Y, amp_px=size * 0.09, period_px=size * 0.26, rng=rng)
        river = -380.0 * np.exp(-(((Yw - 0.18 * np.sin(2.7 * Xw)) / 0.090) ** 2))
        h0 = base_plain + 520.0 * buttes + 240.0 * spires + river
        ocean = np.zeros((H, W), dtype=np.bool_)
        uplift = 2.0 + 9.0 * buttes
        h = _erode_braun_willett(
            h0, uplift, ocean, k_base=0.048, m_sp=0.47, steps=20, dt=1.0,
            strata_amp=0.35, strata_period_m=180.0, talus_max_slope=0.50, diff_alpha=0.040, rng=rng,
        )
        sl = _max_one_sided_slope(h, G.PLAN_DX)
        fl_w = 1.0 / (1.0 + np.exp((sl - 0.05) / 0.016))
        h = (1.0 - 0.60 * fl_w) * h + (0.60 * fl_w) * ndimage.gaussian_filter(h, sigma=1.0, mode="nearest")
        family = "sandstone_pillars"

    elif preset == "shield_lake_country":
        # Glacially scoured Canadian / Fennoscandian Precambrian shield with lineament troughs & bedrock lake chains
        shield = 280.0 + 95.0 * _fbm((H, W), base_period=size * 0.34, octaves=4, persistence=0.48, rng=rng)
        whalebacks = 52.0 * _fbm((H, W), base_period=size * 0.14, octaves=3, persistence=0.48, rng=rng, ridged=True)
        Xw = _domain_warp(X, amp_px=size * 0.08, period_px=size * 0.26, rng=rng)
        Yw = _domain_warp(Y, amp_px=size * 0.08, period_px=size * 0.26, rng=rng)
        rock_basins = -95.0 * (np.clip(-_fbm((H, W), base_period=size * 0.13, octaves=3, persistence=0.50, rng=rng) - 0.22, 0.0, 1.2) ** 1.35)
        lineament = -65.0 * np.exp(-(((Yw - 0.32 * Xw - 0.12 * np.sin(3.4 * Xw)) / 0.065) ** 2))
        h0 = shield + whalebacks + 30.0 * X + lineament
        ocean = np.zeros((H, W), dtype=np.bool_)
        uplift = np.full((H, W), 3.5, dtype=np.float64)
        h = _erode_braun_willett(
            h0, uplift, ocean, k_base=0.085, m_sp=0.47, steps=22, dt=1.0,
            talus_max_slope=0.22, diff_alpha=0.045, glacial_strength=5.5, rng=rng,
        )
        # Glacial overdeepening creates genuine bedrock basins filled to spill-point by Priority-Flood below
        h = h + rock_basins
        family = "shield_lake_country"

    elif preset == "volcanic_highlands":
        # Ethiopian / Andean flood-basalt highland plateau crowned by shield cones & cut by dendritic radial gorges
        dome_env = np.exp(-((X * X + 0.85 * Y * Y) / 0.85))
        dome_env = _domain_warp(dome_env, amp_px=size * 0.11, period_px=size * 0.28, rng=rng)
        ridged_flank = _fbm((H, W), base_period=size * 0.20, octaves=4, persistence=0.52, rng=rng, ridged=True)
        basalt = 1550.0 + 980.0 * dome_env * (0.55 + 0.45 * ridged_flank) + 180.0 * _fbm((H, W), base_period=size * 0.32, octaves=3, persistence=0.46, rng=rng)
        r_c1 = _domain_warp(np.hypot(X + 0.18, Y - 0.14), amp_px=size * 0.04, period_px=size * 0.20, rng=rng)
        r_c2 = _domain_warp(np.hypot(X - 0.26, Y + 0.20), amp_px=size * 0.04, period_px=size * 0.20, rng=rng)
        c1 = 680.0 * np.exp(-((r_c1 / 0.22) ** 1.45))
        c2 = 520.0 * np.exp(-((r_c2 / 0.18) ** 1.45))
        Xw = _domain_warp(X, amp_px=size * 0.09, period_px=size * 0.26, rng=rng)
        Yw = _domain_warp(Y, amp_px=size * 0.09, period_px=size * 0.26, rng=rng)
        gorge = -640.0 * np.exp(-(((Yw + 0.25 * Xw - 0.16 * np.sin(3.0 * Xw)) / 0.085) ** 2)) * np.clip((Xw + 0.65) * 1.4, 0.0, 1.0)
        h0 = basalt + c1 + c2 + gorge
        ocean = np.zeros((H, W), dtype=np.bool_)
        uplift = 4.0 + 18.0 * dome_env * (0.50 + 0.50 * ridged_flank)
        h = _erode_braun_willett(
            h0, uplift, ocean, k_base=0.105, m_sp=0.49, steps=34, dt=1.0,
            strata_amp=0.26, strata_period_m=210.0, talus_max_slope=0.42, diff_alpha=0.045, rng=rng,
        )
        family = "volcanic_highlands"

    else:  # shale_hills
        # Appalachian / Coast Range humid soil-creep dendritic shale hills & folded ridge-and-valley belts
        ang = rng.uniform(-0.4, 0.4)
        u_rot = X * math.cos(ang) + Y * math.sin(ang)
        u_w = _domain_warp(u_rot, amp_px=size * 0.08, period_px=size * 0.28, rng=rng)
        folds = 0.5 + 0.5 * np.sin(2.0 * math.pi * u_w * 2.1)
        hills = _fbm((H, W), base_period=size * 0.20, octaves=4, persistence=0.52, rng=rng, ridged=True)
        broad = _fbm((H, W), base_period=size * 0.42, octaves=3, persistence=0.45, rng=rng)
        h0 = 260.0 + 420.0 * (0.35 + 0.65 * folds) * (0.40 + 0.60 * hills) + 110.0 * broad
        ocean = np.zeros((H, W), dtype=np.bool_)
        uplift = 14.0 * (0.40 + 0.60 * folds) + 4.0
        h = _erode_braun_willett(
            h0, uplift, ocean, k_base=0.145, m_sp=0.48, steps=38, dt=1.0,
            talus_max_slope=0.26, diff_alpha=0.065, rng=rng,
        )
        family = "shale_hills"

    # Compute final clean D8 drainage (natural basin lakes only for shield_lake_country — zero accidental paint blobs)
    filled, _, _, acc_cells, _ = _d8_route_and_fill(h, ocean)
    dep_m = filled - h
    sl_fin = _max_one_sided_slope(h, G.PLAN_DX)
    allow_lakes = family in ("shield_lake_country",)
    lake_mask = ((~ocean) & (dep_m > 35.0) & (sl_fin < 0.035) & (acc_cells.reshape(H, W) >= 8.0) & allow_lakes).astype(np.float32)
    h_final = np.where(lake_mask > 0.5, filled, h).astype(np.float32)

    # Fractional [0, 1] sub-pixel coastal coverage (suppressing deep-ocean cubic Gibbs overshoot!)
    h240_cubic = G.up_plan_np(h_final.astype(np.float64))
    deep_ocean_960 = ndimage.binary_erosion(ocean, iterations=1)
    deep_ocean_240 = np.repeat(np.repeat(deep_ocean_960, G.COARSE_FACTOR, axis=0), G.COARSE_FACTOR, axis=1)
    sea240 = (h240_cubic <= 0.0) | deep_ocean_240
    sea_mask = sea240.reshape(H, G.COARSE_FACTOR, W, G.COARSE_FACTOR).mean(axis=(1, 3)).astype(np.float32)
    drain_log = (np.log10(np.maximum(acc_cells.reshape(H, W) * G.CELL960_M2, G.CELL960_M2)) / 10.0).astype(np.float32)
    return World960(h960=h_final, sea_mask=sea_mask, lake_mask=lake_mask, drain_log=drain_log, family=family)


def from_earth_region(lat: float, lon: float, family: str = "", size_960: int = 80,
                      cop_path: Path = G.COP240_DEFAULT, etopo_path: Path = G.ETOPO60_DEFAULT) -> World960:
    """Import a commercial-clean real-Earth 960 m window (e.g. 80x80 = 76.8 km) directly for Stage G2."""
    import rasterio
    n240 = int(size_960) * G.COARSE_FACTOR
    with rasterio.open(cop_path) as cop_ds, rasterio.open(etopo_path) as etopo_ds:
        res = G.sample_laea_240(cop_ds, etopo_ds, lat, lon, n=n240)
    if res is None:
        raise RuntimeError(f"Could not sample Earth region at lat={lat}, lon={lon}")
    h240_pad, sea_pad = res[0], res[1]
    c960 = G.coarse_mean_960(h240_pad).astype(np.float32)
    sea_c = (G.reconstruct_sea_plan_np(h240_pad, sea_pad) if sea_pad.shape != c960.shape else sea_pad).astype(np.float32)
    drain_log = G.log_area960(c960)
    lake_mask = np.zeros_like(c960, dtype=np.float32)
    return World960(h960=c960, sea_mask=sea_c, lake_mask=lake_mask, drain_log=drain_log, family=G.norm_family(family))


def build_g2_conditioning(world: World960, g2_scale: dict,
                          cy: int | None = None, cx: int | None = None,
                          source_is_lidar: float = 0.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract an 80x80 (76.8 km) 960 m slice centered at (cy, cx) and build exact Stage G2 conditioning.

    Returns (csp [9, 256, 256], cv [22], sk_w [256, 256], sc_w [256, 256], c960_win [64, 64]).
    """
    H, W = world.h960.shape
    pad_c = G.PAD_WIN // G.COARSE_FACTOR  # 80 cells @ 960 m
    if H < pad_c or W < pad_c:
        raise ValueError(f"World960 must be at least {pad_c}x{pad_c} @ 960 m (got {H}x{W})")
    cy = H // 2 if cy is None else int(np.clip(cy, pad_c // 2, H - pad_c // 2))
    cx = W // 2 if cx is None else int(np.clip(cx, pad_c // 2, W - pad_c // 2))
    y0, x0 = cy - pad_c // 2, cx - pad_c // 2

    c960 = world.h960[y0:y0 + pad_c, x0:x0 + pad_c].astype(np.float64)
    sea_c = world.sea_mask[y0:y0 + pad_c, x0:x0 + pad_c].astype(np.float64)
    lake_c = world.lake_mask[y0:y0 + pad_c, x0:x0 + pad_c].astype(np.float64)
    dr960 = world.drain_log[y0:y0 + pad_c, x0:x0 + pad_c].astype(np.float64)

    sk_pad = G.up_plan_np(c960)
    # Suppress cubic B-spline Gibbs sidelobe overshoot (>0 m) on strictly open ocean (`sea_c >= 0.99`)
    if float(sea_c.max()) > 0.01:
        open_sea_240 = np.repeat(np.repeat(sea_c >= 0.99, G.COARSE_FACTOR, axis=0), G.COARSE_FACTOR, axis=1)
        sk_pad = np.where(open_sea_240, np.minimum(sk_pad, -2.5), sk_pad)
    sc_pad, hp_pad = G.compute_scale_np(sk_pad, g2_scale, blur_s=0.0)
    dr_pad = G.upsample_bilinear_np(dr960)
    # Exact parity with stage_g/g2_net.py:prepare_canvas_cond (`G.upsample_mask_np(sea_c, smooth_sigma=1.5)`)
    oc_pad = G.upsample_mask_np(sea_c, smooth_sigma=1.5) if float(sea_c.max()) > 0.01 else np.zeros_like(sk_pad, dtype=np.float64)
    has_lake = float(lake_c.max() > 0.5)
    lk_pad = (G.upsample_mask_np(lake_c, smooth_sigma=0.5) > 0.5).astype(np.float64) if has_lake > 0.5 else None
    csp_pad = G.build_cond_sp_np(
        sk_pad, hp_pad, sc_pad, dr_pad, oc_pad,
        blur_s=0.0, keep_hp=1.0, keep_dr=1.0,
        lake_mask=lk_pad, keep_lake=has_lake,
    )
    sl = slice(G.PAD_MARGIN, G.PAD_MARGIN + G.WIN)
    fam = G.norm_family(world.family)
    fam_idx = G.FAMILIES.index(fam) if fam in G.FAMILIES else -1
    cv = G.build_cond_vec_np(
        fam_idx=fam_idx, family_keep=(fam_idx >= 0),
        source_is_lidar=float(source_is_lidar), source_told=True,
    )
    m_c = G.PAD_MARGIN // G.COARSE_FACTOR  # 8
    c960_win = c960[m_c:m_c + G.WIN // G.COARSE_FACTOR, m_c:m_c + G.WIN // G.COARSE_FACTOR].astype(np.float32)
    return (
        csp_pad[:, sl, sl].astype(np.float32),
        cv.astype(np.float32),
        sk_pad[sl, sl].astype(np.float32),
        sc_pad[sl, sl].astype(np.float32),
        c960_win,
    )


def clamp_g2_ocean(h240: np.ndarray, csp: np.ndarray, threshold: float = 0.55) -> np.ndarray:
    """Keep strictly open ocean (`oc_w > threshold`) cleanly below sea level, matching `geometry.py:675`.

    Eliminates `+0.5 m` residual speckles/needles on shallow shelf water without touching coastal cliffs.
    """
    oc_w = np.asarray(csp[6], dtype=np.float32)
    h = np.asarray(h240, dtype=np.float32).copy()
    deep = oc_w > float(threshold)
    if deep.any():
        h[deep] = np.minimum(h[deep], -1.0 * oc_w[deep])
    return h


def selftest():
    import time
    for p in PRESETS:
        t0 = time.time()
        w = build_world(p, size=128, seed=7)
        csp, cv, sk_w, sc_w, c960_win = build_g2_conditioning(w, G.DEFAULT_SCALE_META)
        assert csp.shape == (G.COND_SP_CH, G.WIN, G.WIN) and np.isfinite(csp).all()
        assert cv.shape == (G.COND_DIM,) and np.isfinite(cv).all()
        assert c960_win.shape == (64, 64)
        gy, gx = np.gradient(w.h960, G.PLAN_DX)
        sl_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
        land = w.sea_mask < 0.5
        print(
            f"OK {p:<16} fam={w.family:<17} | elev=[{w.h960.min():6.0f}, {w.h960.max():5.0f}] m "
            f"| slope p50={np.median(sl_deg[land]):4.2f} p95={np.percentile(sl_deg[land], 95):5.2f} deg "
            f"| sea={100*w.sea_mask.mean():4.1f}% | {time.time()-t0:.2f}s"
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--preset", choices=PRESETS, default="alpine_spine")
    ap.add_argument("--size", type=int, default=160)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    w = build_world(a.preset, size=a.size, seed=a.seed)
    if a.out:
        np.savez_compressed(a.out, h960=w.h960, sea_mask=w.sea_mask, lake_mask=w.lake_mask, drain_log=w.drain_log, family=w.family)
        print(f"Saved {a.out} ({w.h960.shape}, fam={w.family})")


if __name__ == "__main__":
    main()
