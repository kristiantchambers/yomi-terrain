#!/usr/bin/env python3
"""Unified Coupled Surface-Subsurface Hydrology, Fluvial Erosion/Deposition & 3D Water Mesh Engine (`stage_f/hydrology.py`).

Implements `docs/terrain_stack.md` §5 ("Water and hollow ground, through every layer"):
  1. Continuous catchment inheritance from the 240 m world (`area240_m2` / `rivers-trunk.bin` / `World960` rivers)
     down to `30 m`, `7.5 m`, `1.875 m`, and `0.46875 m`, breached via Priority-Flood (Barnes et al. 2014) so
     rivers are NEVER dammed into disconnected puddles by fine neural detail.
  2. Lithology-aware channel bed incision, knickpoint waterfalls across resistant strata beds, outer-bank gorge
     carving, and transport-capacity-driven alluvial fan & point-bar deposition (`erosion_m`, `deposition_m`).
  3. Direct underground water exchange with C++17 `CaveTile` (`sinks_world` swallow-holes / ponors capture surface
     streams into blind valleys; `springs_world` cave resurgences erupt as live base-level rivers).
  4. Stationary Manning open-channel shallow-water solve (`water_depth_m`, `water_z`, `discharge_m3s`,
     `velocity_ms`, `stream_power`) + 3D triangulated `.ply` / `.glb` water-surface mesh export for Blender Cycles
     and game runtimes.

Usage:
    OMP_NUM_THREADS=4 /Users/krisalberic/Code/Pilgrim/build/td-venv/bin/python -u stage_f/hydrology.py --selftest
"""
from __future__ import annotations

import argparse
import heapq
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

_REPO = str(Path(__file__).resolve().parents[1])
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import numba as nb
import numpy as np
from scipy import ndimage

ROCK_HARDNESS = {
    "limestone": 0.68,
    "sandstone": 0.62,
    "shale": 0.28,
    "crystalline": 0.92,
    "shield": 0.94,
    "volcanic": 0.78,
    "sand": 0.20,
}


@dataclass
class HydrologySolution:
    """Complete coupled surface + subsurface hydrological & erosional state over a terrain window."""
    h_in: np.ndarray               # (ny, nx) original terrain height (m)
    h_eroded: np.ndarray           # (ny, nx) channel-carved & alluvial-deposited bedrock/sediment bed (m)
    water_depth_m: np.ndarray      # (ny, nx) physical free-surface water depth >= 0 (m)
    water_z: np.ndarray            # (ny, nx) water surface elevation `h_eroded + water_depth_m` (m)
    water_mask: np.ndarray         # (ny, nx) bool mask of active visible water (rivers, waterfalls, springs, lakes, sea)
    discharge_m3s: np.ndarray      # (ny, nx) volumetric water discharge Q (m^3/s)
    velocity_ms: np.ndarray        # (ny, nx) Manning flow speed v (m/s)
    stream_power: np.ndarray       # (ny, nx) unit stream power Omega = rho * g * Q * S / W (W/m^2)
    erosion_m: np.ndarray          # (ny, nx) cumulative fluvial / gully incision depth >= 0 (m)
    deposition_m: np.ndarray       # (ny, nx) alluvial fan & point-bar aggradation thickness >= 0 (m)
    sink_captured_m3s: float       # total surface discharge captured into karst swallow-holes / ponors (m^3/s)
    spring_added_m3s: float        # total subterranean cave spring discharge emerging onto surface (m^3/s)
    max_discharge_m3s: float
    wet_area_fraction: float
    dx_m: float
    x0_m: float
    z0_m: float
    solve_ms: float

    def summary(self) -> dict:
        return {
            "dx_m": round(float(self.dx_m), 4),
            "shape": list(self.h_eroded.shape),
            "max_discharge_m3s": round(float(self.max_discharge_m3s), 2),
            "max_water_depth_m": round(float(self.water_depth_m.max()), 2),
            "max_velocity_ms": round(float(self.velocity_ms.max()), 2),
            "max_erosion_m": round(float(self.erosion_m.max()), 2),
            "max_deposition_m": round(float(self.deposition_m.max()), 2),
            "sink_captured_m3s": round(float(self.sink_captured_m3s), 2),
            "spring_added_m3s": round(float(self.spring_added_m3s), 2),
            "wet_area_pct": round(float(self.wet_area_fraction * 100.0), 2),
            "solve_ms": round(float(self.solve_ms), 2),
        }


@nb.njit(cache=True)
def _priority_flood_spill_and_parent_jit(h: np.ndarray, sea_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Barnes, Lehman & Mulla (2014) Priority-Flood returning `(h_spill, parent_idx, topo_order_low_to_high)`.

    Seeds from boundary cells AND open-sea cells so coastal estuaries drain into the ocean while interior
    depressions spill monotonically along their lowest outlet sill.
    """
    H, W = h.shape
    N = H * W
    spill = h.ravel().copy()
    seen = np.zeros(N, dtype=np.uint8)
    parent = np.full(N, -1, dtype=np.int64)
    order = np.empty(N, dtype=np.int64)
    n_ord = 0

    heap = [(np.float64(0.0), np.int64(0))]
    heap.pop()

    for r in range(H):
        for c in range(W):
            k = r * W + c
            if r == 0 or r == H - 1 or c == 0 or c == W - 1 or sea_mask[r, c] > 0:
                seen[k] = 1
                heapq.heappush(heap, (spill[k], np.int64(k)))

    dr8 = np.array([-1, -1, -1, 0, 0, 1, 1, 1], dtype=np.int32)
    dc8 = np.array([-1, 0, 1, -1, 1, -1, 0, 1], dtype=np.int32)
    dd8 = np.array([1.41421356, 1.0, 1.41421356, 1.0, 1.0, 1.41421356, 1.0, 1.41421356], dtype=np.float64)
    raw_f = h.ravel()
    h_lo = float(raw_f.min())

    while len(heap) > 0:
        z, k = heapq.heappop(heap)
        order[n_ord] = k
        n_ord += 1
        r = int(k // W)
        c = int(k % W)
        for d in range(8):
            nr = r + dr8[d]
            nc = c + dc8[d]
            if 0 <= nr < H and 0 <= nc < W:
                nk = nr * W + nc
                if seen[nk] == 0:
                    seen[nk] = 1
                    parent[nk] = k  # k is nk's downstream receiver!
                    if spill[nk] <= z:
                        # Euclidean step + tiny bathymetric tie-break routes breached streams straight down the deepest thalweg!
                        spill[nk] = z + 1e-4 * dd8[d] + 1e-8 * max(raw_f[nk] - h_lo, 0.0)
                    heapq.heappush(heap, (spill[nk], np.int64(nk)))

    return spill.reshape(H, W), parent, order[:n_ord]


@nb.njit(cache=True)
def _route_coupled_discharge_jit(
    h_spill: np.ndarray,
    h_raw: np.ndarray,
    parent: np.ndarray,
    order_low_to_high: np.ndarray,
    q_local_in: np.ndarray,
    sink_cap: np.ndarray,
    dx_m: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Route surface runoff + upstream trunk inflow + karst springs from high to low, capturing at karst ponor sinks.

    Combines Quinn (1991) MFD dispersion on gentle alluvial fans/braided reaches (`S < 0.06` and un-ponded) with
    exact Priority-Flood spill-tree routing across flat/breached reaches so channels never stall in depressions.
    """
    H, W = h_spill.shape
    N = H * W
    sp_f = h_spill.ravel()
    raw_f = h_raw.ravel()
    q = q_local_in.ravel().copy()
    sk_f = sink_cap.ravel()
    captured_total = 0.0

    dr8 = np.array([-1, -1, -1, 0, 0, 1, 1, 1], dtype=np.int32)
    dc8 = np.array([-1, 0, 1, -1, 1, -1, 0, 1], dtype=np.int32)
    dist8 = np.array([1.41421356, 1.0, 1.41421356, 1.0, 1.0, 1.41421356, 1.0, 1.41421356], dtype=np.float64) * dx_m
    w_iso = np.array([0.70710678, 1.0, 0.70710678, 1.0, 1.0, 0.70710678, 1.0, 0.70710678], dtype=np.float64)

    # Traverse strictly from highest spill elevation to lowest (`order_low_to_high` reversed)
    for idx in range(len(order_low_to_high) - 1, -1, -1):
        k = order_low_to_high[idx]
        qk = q[k]
        if qk <= 1e-9:
            continue
        # Karst ponor / swallow-hole capture: surface water enters underground CaveTile network!
        cap = sk_f[k]
        if cap > 0.0:
            take = qk if qk < cap else cap
            qk -= take
            q[k] = qk
            captured_total += take
            if qk <= 1e-9:
                continue

        p = parent[k]
        if p < 0:
            continue

        # On un-ponded hillslopes & alluvial fan surfaces (`sp_f[k] <= raw_f[k] + 1e-3`), partition MFD across steeper
        # downslope neighbors (producing realistic braided channels & distributary fans); along breached sills, follow `parent[k]`.
        r = int(k // W)
        c = int(k % W)
        ponded = (sp_f[k] - raw_f[k]) > 2e-3
        if (not ponded) and (qk < 3.5):
            z0 = sp_f[k]
            w_sum = 0.0
            w_dn = np.zeros(8, dtype=np.float64)
            for d in range(8):
                nr = r + dr8[d]
                nc = c + dc8[d]
                if 0 <= nr < H and 0 <= nc < W:
                    nk = nr * W + nc
                    dz = z0 - sp_f[nk]
                    if dz > 2e-4:
                        sl = dz / dist8[d]
                        # Higher exponent on steeper/larger streams concentrates trunks; gentler fans spread MFD!
                        p_exp = 1.15 if sl < 0.04 else 1.85
                        w = (sl ** p_exp) * w_iso[d]
                        w_dn[d] = w
                        w_sum += w
            if w_sum > 1e-12:
                for d in range(8):
                    if w_dn[d] > 0.0:
                        nk = (r + dr8[d]) * W + (c + dc8[d])
                        q[nk] += qk * (w_dn[d] / w_sum)
                continue

        q[p] += qk

    # Compute downstream hydraulic slope S along `parent` (with smooth reach averaging)
    slope = np.full(N, 1e-3, dtype=np.float64)
    for k in range(N):
        p = parent[k]
        if p >= 0:
            pr = int(p // W)
            pc = int(p % W)
            r = int(k // W)
            c = int(k % W)
            dd = dx_m * (1.41421356 if (pr != r and pc != c) else 1.0)
            # 3-step downstream lookahead for stable hydraulic energy grade line
            p2 = parent[p] if parent[p] >= 0 else p
            p3 = parent[p2] if parent[p2] >= 0 else p2
            r3, c3 = int(p3 // W), int(p3 % W)
            dist3 = max(math.hypot((r3 - r) * dx_m, (c3 - c) * dx_m), dd)
            s_val = max((sp_f[k] - sp_f[p3]) / dist3, 1.5e-4)
            slope[k] = s_val

    return q.reshape(H, W), slope.reshape(H, W), captured_total


@nb.njit(cache=True)
def _carve_thalweg_and_enforce_water_jit(
    h_bed: np.ndarray,
    h_spill: np.ndarray,
    q_m3s: np.ndarray,
    hardness: np.ndarray,
    parent: np.ndarray,
    order_low_to_high: np.ndarray,
    dx_m: float,
    q_stream_min: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Carve continuous monotonic bedrock/alluvial river thalwegs along active streams (`Q >= q_stream_min`)
    so no fine-scale ridge ever blocks river flow, while hard rock beds preserve steep knickpoint waterfalls!"""
    H, W = h_bed.shape
    N = H * W
    bed = h_bed.ravel().copy()
    sp = h_spill.ravel()
    qf = q_m3s.ravel()
    hd = hardness.ravel()

    # 1) Equilibrium hydraulic channel incision `d_eq` along active streams (`Q >= q_stream_min`)
    carved = bed.copy()
    for k in range(N):
        qk = qf[k]
        if qk >= q_stream_min:
            erod = 1.18 - 0.65 * hd[k]
            d_eq = 0.48 * (qk ** 0.36) * erod
            if d_eq > 6.5:
                d_eq = 6.5
            carved[k] -= d_eq

    # 2) High-to-low pass on `carved`: breach all reverse-slope dams (< 7.5 m pond depth) so thalweg is 100% monotonic!
    for i in range(len(order_low_to_high) - 1, -1, -1):
        k = order_low_to_high[i]
        p = parent[k]
        if p >= 0 and qf[k] >= q_stream_min:
            pond_d = max(sp[k] - bed[k], sp[p] - bed[p])
            if pond_d < 7.5:
                min_drop = 0.0005 * dx_m
                if carved[p] > carved[k] - min_drop:
                    carved[p] = carved[k] - min_drop

    inc = np.maximum(0.0, bed - carved)
    return carved.reshape(H, W), inc.reshape(H, W)


def solve_coupled_hydrology(
    h_in: np.ndarray,
    dx_m: float,
    x0_m: float = 0.0,
    z0_m: float = 0.0,
    area_up_m2: np.ndarray | None = None,
    precip_m_yr: float | np.ndarray = 0.95,
    hardness: float | np.ndarray = 0.65,
    strata_beds: np.ndarray | None = None,
    sea_level: float | None = None,
    lake_mask_z: tuple[np.ndarray, np.ndarray] | None = None,
    sinks_world: np.ndarray | None = None,
    springs_world: np.ndarray | None = None,
    carve_channels: bool = True,
    deposit_alluvium: bool = True,
    min_river_q_m3s: float = 0.45,
) -> HydrologySolution:
    """Solve coupled surface + karst-subsurface hydrology, channel incision, alluvial deposition, and 3D water surface."""
    t0 = time.perf_counter()
    H_arr = np.asarray(h_in, dtype=np.float64)
    ny, nx = H_arr.shape
    dx = float(dx_m)

    # 1) Rock hardness modulated by 3D stratigraphic beds (hard beds -> knickpoints/gorges; soft beds -> wider valleys)
    if np.ndim(hardness) == 0:
        hard_grid = np.full((ny, nx), float(hardness), dtype=np.float64)
    else:
        hard_grid = np.broadcast_to(np.asarray(hardness, dtype=np.float64), (ny, nx)).copy()
    if strata_beds is not None and strata_beds.shape == (ny, nx):
        hard_grid = np.clip(hard_grid + 0.18 * np.asarray(strata_beds, dtype=np.float64), 0.15, 0.98)

    # 2) Sea mask
    if sea_level is not None and math.isfinite(float(sea_level)):
        sea_m = (H_arr <= float(sea_level) + 0.05).astype(np.uint8)
    else:
        sea_m = np.zeros((ny, nx), dtype=np.uint8)

    # 3) Priority-Flood spill tree
    h_spill, parent, order_lh = _priority_flood_spill_and_parent_jit(H_arr, sea_m)

    # 4) Local runoff + perimeter catchment inheritance (`area_up_m2`) + CaveTile springs & ponor sinks
    sec_per_yr = 365.25 * 86400.0
    runoff_coeff = 0.42
    prec_grid = np.broadcast_to(np.asarray(precip_m_yr, dtype=np.float64), (ny, nx))
    q_in = np.where(sea_m > 0, 0.0, prec_grid * runoff_coeff * (dx * dx) / sec_per_yr)

    # Seed upstream trunk-river inflows from `240 m` catchment (`area_up_m2`), snapped to the exact fine-scale
    # canyon/valley floor (`argmin H_arr` within `180 m`) so `240 m` grid centroids never pour down canyon walls!
    if area_up_m2 is not None and area_up_m2.shape == (ny, nx) and ny > 12 and nx > 12:
        a_km2 = np.maximum(np.asarray(area_up_m2, dtype=np.float64) * 1e-6, 0.0)
        p_mean = float(np.mean(prec_grid))
        win_240 = max(7, int(round(260.0 / dx)) | 1)
        snap_r = max(3, int(round(180.0 / dx)))
        a_max_loc = ndimage.maximum_filter(a_km2, size=win_240, mode="nearest")
        ring = np.zeros((ny, nx), dtype=bool)
        ring[2, 2:-2] = True; ring[-3, 2:-2] = True; ring[2:-2, 2] = True; ring[2:-2, -3] = True
        par_2d = parent.reshape(ny, nx)
        cand_rc = np.argwhere(ring & (a_km2 >= 2.0) & (a_km2 >= 0.995 * a_max_loc) & (sea_m == 0))
        used_inflows: list[tuple[int, int]] = []
        for r0_i, c0_i in cand_rc:
            r0, c0 = int(r0_i), int(c0_i)
            if any(abs(r0 - ur) + abs(c0 - uc) < win_240 // 2 for ur, uc in used_inflows):
                continue
            used_inflows.append((r0, c0))
            ra, rb = max(2, r0 - snap_r), min(ny - 2, r0 + snap_r + 1)
            ca, cb = max(2, c0 - snap_r), min(nx - 2, c0 + snap_r + 1)
            sub_h = H_arr[ra:rb, ca:cb]
            sub_par = par_2d[ra:rb, ca:cb]
            pr_sub = sub_par // nx
            pc_sub = sub_par % nx
            inward_sub = (sub_par >= 0) & (pr_sub >= 3) & (pr_sub <= ny - 4) & (pc_sub >= 3) & (pc_sub <= nx - 4)
            if not inward_sub.any():
                continue
            pick_flat = int(np.argmin(np.where(inward_sub, sub_h, 1e18)))
            sr = ra + pick_flat // (cb - ca)
            sc = ca + pick_flat % (cb - ca)
            q_up_val = 0.28 * max(p_mean, 0.25) * (float(a_km2[r0, c0]) ** 0.78)
            q_in[sr, sc] += q_up_val

    # Inject subterranean `CaveTile` spring resurgences (`springs_world`: `[x_east, y_up, z_north, active, Q_m3s]`)
    spring_added = 0.0
    if springs_world is not None and len(springs_world) > 0:
        for sp_row in np.asarray(springs_world, dtype=np.float64):
            sx_w, _sy_w, sz_w = float(sp_row[0]), float(sp_row[1]), float(sp_row[2])
            active_sp = float(sp_row[3]) if len(sp_row) > 3 else 1.0
            q_sp = float(sp_row[4]) if (len(sp_row) > 4 and sp_row[4] > 0.05) else 2.8
            if active_sp <= 0.1:
                continue
            ci = int(round((sx_w - x0_m) / dx - 0.5))
            ri = int(round((sz_w - z0_m) / dx - 0.5))
            if 1 <= ri < ny - 1 and 1 <= ci < nx - 1:
                q_sp_eff = max(q_sp, 1.8)
                q_in[ri, ci] += q_sp_eff
                spring_added += q_sp_eff

    # Register karst swallow-holes / ponors (`sinks_world`: `[x_east, y_up, z_north, km2, kind]`)
    sink_cap = np.zeros((ny, nx), dtype=np.float64)
    if sinks_world is not None and len(sinks_world) > 0:
        for sk_row in np.asarray(sinks_world, dtype=np.float64):
            kx_w, kz_w = float(sk_row[0]), float(sk_row[2])
            km2_sk = max(float(sk_row[3]), 0.5) if len(sk_row) > 3 else 1.5
            ci = int(round((kx_w - x0_m) / dx - 0.5))
            ri = int(round((kz_w - z0_m) / dx - 0.5))
            if 2 <= ri < ny - 2 and 2 <= ci < nx - 2:
                cap_q = 0.65 * km2_sk + 1.2
                # Spread capture across 3x3 funnel around swallow-hole
                sink_cap[ri - 1:ri + 2, ci - 1:ci + 2] += cap_q / 9.0

    # 5) Route coupled surface-subsurface discharge
    q_m3s, slope_h, sink_captured = _route_coupled_discharge_jit(
        h_spill, H_arr, parent, order_lh, q_in, sink_cap, dx,
    )

    # 6) Channel cross-section carving + transport-capacity alluvial fan & point-bar deposition
    if carve_channels:
        h_thal, inc_1d = _carve_thalweg_and_enforce_water_jit(
            H_arr, h_spill, q_m3s, hard_grid, parent, order_lh, dx, min_river_q_m3s,
        )
        # Widen 1-px thalweg cut into realistic hydraulic channel width `W_c = 2.6 * Q^0.48`!
        active_ch = q_m3s >= min_river_q_m3s
        if active_ch.any():
            dist_px, near_idx = ndimage.distance_transform_edt(~active_ch, return_indices=True)
            q_near = q_m3s[tuple(near_idx)]
            z_thal_near = h_thal[tuple(near_idx)]
            hd_near = hard_grid[tuple(near_idx)]
            half_w_m = np.maximum(0.5 * 2.8 * np.power(np.maximum(q_near, 0.05), 0.48) * (1.20 - 0.45 * hd_near), 0.9 * dx)
            u_lat = (dist_px * dx) / np.maximum(half_w_m, 0.5 * dx)
            # True hydraulic bed target `z_thal_near`: exact monotonic thalweg at `u_lat == 0`, smooth parabolic banks to `u_lat == 1`!
            prof = np.clip(1.0 - u_lat * u_lat, 0.0, 1.0) ** 1.35
            erosion_m = np.maximum(0.0, H_arr - z_thal_near) * prof * (sea_m == 0)
        else:
            erosion_m = np.zeros((ny, nx), dtype=np.float64)
    else:
        erosion_m = np.zeros((ny, nx), dtype=np.float64)

    h_after_erode = H_arr - erosion_m

    # Transport-capacity divergence -> Alluvial fan & inner-bend bar deposition where steep gullies hit gentle floors!
    if deposit_alluvium:
        gy_s, gx_s = np.gradient(ndimage.gaussian_filter(h_after_erode, sigma=max(1.0, 12.0 / dx), mode="nearest"), dx)
        sl_smooth = np.hypot(gx_s, gy_s)
        sl_up = ndimage.maximum_filter(sl_smooth, size=max(3, int(round(36.0 / dx))), mode="nearest")
        # Slope-break deposition index: steep feeder chute upstream (`sl_up > 0.28`) hitting gentle apron (`sl_smooth < 0.16`)
        slope_drop = np.clip((sl_up - sl_smooth - 0.12) / 0.28, 0.0, 1.0) * (1.0 - np.clip((sl_smooth - 0.14) / 0.12, 0.0, 1.0))
        q_fan = ndimage.gaussian_filter(np.sqrt(np.maximum(q_m3s, 0.0)), sigma=max(1.2, 18.0 / dx), mode="nearest")
        dep_raw = 0.55 * np.tanh(q_fan / 1.4) * slope_drop * (q_m3s < min_river_q_m3s) * (sea_m == 0)
        deposition_m = ndimage.gaussian_filter(dep_raw, sigma=max(1.0, 9.0 / dx), mode="nearest") * (q_m3s < min_river_q_m3s)
    else:
        deposition_m = np.zeros((ny, nx), dtype=np.float64)

    h_eroded = h_after_erode + deposition_m

    # 7) Stationary Manning Open-Channel Free-Surface Water Depth + Lakes + Ocean
    n_manning = 0.035 + 0.018 * hard_grid
    active_ch = (q_m3s >= min_river_q_m3s) & (sea_m == 0)
    if active_ch.any():
        dist_px, near_idx = ndimage.distance_transform_edt(~active_ch, return_indices=True)
        q_near = q_m3s[tuple(near_idx)]
        s_near = np.maximum(slope_h[tuple(near_idx)], 2e-4)
        n_near = n_manning[tuple(near_idx)]
        hd_near = hard_grid[tuple(near_idx)]
        w_ch = np.maximum(2.8 * np.power(np.maximum(q_near, 0.05), 0.48) * (1.20 - 0.45 * hd_near), 1.6 * dx)
        # Manning depth at thalweg centerline: d = (Q * n / (W * sqrt(S)))^(3/5)
        d_center = np.power((q_near * n_near) / (w_ch * np.sqrt(s_near)), 0.60)
        d_center = np.clip(d_center, 0.18, 8.5)
        # Water surface elevation at thalweg centerline, broadcast laterally across the carved channel!
        z_ws_thal = (h_eroded[tuple(near_idx)] + d_center)
        max_reach_m = 0.62 * w_ch + dx
        in_corridor = (dist_px * dx) <= max_reach_m
        d_river = np.where(in_corridor, np.maximum(0.0, z_ws_thal - h_eroded), 0.0)
        vel = np.where(d_river > 0.02, (1.0 / n_near) * np.power(d_river, 2.0 / 3.0) * np.sqrt(s_near), 0.0)
    else:
        d_river = np.zeros((ny, nx), dtype=np.float64)
        vel = np.zeros((ny, nx), dtype=np.float64)
        w_ch = np.full((ny, nx), max(2.0 * dx, 1.0), dtype=np.float64)

    # Merge genuine closed-basin ponds (only when `carve_channels=False`; when `carve_channels=True`, sills `< 7.5 m`
    # are already breached into `h_eroded`, so using pre-breach `h_spill` would raise a rectangular water step!), `lake_mask_z`, and `sea_level`
    if carve_channels:
        d_pond = np.zeros((ny, nx), dtype=np.float64)
    else:
        has_karst_sinks = (sinks_world is not None) and (len(sinks_world) > 0)
        raw_sill_d = h_spill - h_eroded
        q_near_pond = ndimage.maximum_filter(q_m3s, size=7, mode="nearest")
        if has_karst_sinks:
            z_base_plain = float(np.percentile(H_arr, 28)) + 5.0
            d_pond = np.where((raw_sill_d >= 1.8) & (raw_sill_d <= 8.0) & (h_spill <= z_base_plain) & (q_near_pond >= max(2.5 * min_river_q_m3s, 1.2)), raw_sill_d, 0.0)
        else:
            d_pond = np.where((raw_sill_d >= 2.2) & (raw_sill_d <= 14.0) & (q_near_pond >= max(3.5 * min_river_q_m3s, 1.8)), raw_sill_d, 0.0)
    d_lake = np.zeros((ny, nx), dtype=np.float64)
    if lake_mask_z is not None:
        bw, zl = lake_mask_z
        d_lake = np.where(bw > 0.5, np.maximum(0.0, zl.astype(np.float64) - h_eroded), 0.0)
    d_sea = np.zeros((ny, nx), dtype=np.float64)
    if sea_level is not None and math.isfinite(float(sea_level)):
        d_sea = np.maximum(0.0, float(sea_level) - h_eroded)

    water_depth = np.maximum(np.maximum(d_river, d_pond), np.maximum(d_lake, d_sea))
    water_mask = water_depth > 0.06
    water_z = h_eroded + water_depth

    # Unit stream power Omega = rho * g * Q * S / W (W/m^2)
    omega = 9810.0 * q_m3s * slope_h / np.maximum(w_ch, dx)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    return HydrologySolution(
        h_in=H_arr.astype(np.float32),
        h_eroded=h_eroded.astype(np.float32),
        water_depth_m=water_depth.astype(np.float32),
        water_z=water_z.astype(np.float32),
        water_mask=water_mask,
        discharge_m3s=q_m3s.astype(np.float32),
        velocity_ms=np.clip(vel, 0.0, 12.0).astype(np.float32),
        stream_power=omega.astype(np.float32),
        erosion_m=erosion_m.astype(np.float32),
        deposition_m=deposition_m.astype(np.float32),
        sink_captured_m3s=float(sink_captured),
        spring_added_m3s=float(spring_added),
        max_discharge_m3s=float(q_m3s.max()),
        wet_area_fraction=float(water_mask.mean()),
        dx_m=dx,
        x0_m=float(x0_m),
        z0_m=float(z0_m),
        solve_ms=dt_ms,
    )


def _write_ply_rgb(out_p: Path, V: np.ndarray, F: np.ndarray, C: np.ndarray) -> None:
    out_p.parent.mkdir(parents=True, exist_ok=True)
    hdr = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(V)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        f"element face {len(F)}\n"
        "property list uchar int vertex_indices\nend_header\n"
    ).encode("ascii")
    vdtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    vbuf = np.empty(len(V), dtype=vdtype)
    vbuf["x"], vbuf["y"], vbuf["z"] = V[:, 0], V[:, 1], V[:, 2]
    vbuf["r"], vbuf["g"], vbuf["b"] = C[:, 0], C[:, 1], C[:, 2]
    fdtype = np.dtype([("n", "u1"), ("i0", "<i4"), ("i1", "<i4"), ("i2", "<i4")])
    fbuf = np.empty(len(F), dtype=fdtype)
    fbuf["n"] = 3
    fbuf["i0"], fbuf["i1"], fbuf["i2"] = F[:, 0], F[:, 1], F[:, 2]
    with open(out_p, "wb") as fh:
        fh.write(hdr)
        fh.write(vbuf.tobytes())
        fh.write(fbuf.tobytes())


def export_water_surface_ply(
    sol: HydrologySolution,
    out_ply: Path | str,
    box_xy: tuple[float, float, float, float] | None = None,
    min_depth_m: float = 0.08,
    z_bias_m: float = 0.08,
    offset_xy: tuple[float, float] = (0.0, 0.0),
    export_glb: Path | str | None = None,
) -> dict:
    """Export a smooth 3D triangulated water-surface mesh (`.ply` + optional `.glb`, Blender Z-up `(x_east, y_north, z_up)`)
    covering active rivers, waterfalls/rapids, karst springs, lakes, and coastal water!"""

    wz_raw = sol.water_z.astype(np.float64) + float(z_bias_m)
    wd = sol.water_depth_m.astype(np.float64)
    ny, nx = wz_raw.shape
    dx = float(sol.dx_m)

    # Dilate active wet mask by 1 cell AND pull the 1-px shoreline rim's water_z from the wet neighbor (`maximum_filter`
    # minus slight bank tuck `-0.22 m`) so shoreline edges tuck cleanly UNDER the carved riverbanks with ZERO sawtooth spikes!
    wet = wd >= float(min_depth_m)
    wet_pad = ndimage.binary_dilation(wet, iterations=1)
    wz_num = ndimage.gaussian_filter(np.where(wet, wz_raw, 0.0), sigma=1.05, mode="nearest")
    wz_den = ndimage.gaussian_filter(wet.astype(np.float64), sigma=1.05, mode="nearest")
    wz_smooth = np.where(wz_den > 1e-4, wz_num / np.maximum(wz_den, 1e-4), wz_raw)
    wz_smooth = np.where(wet, wz_smooth, wz_smooth - 0.18)

    xs_world = sol.x0_m + (np.arange(nx, dtype=np.float64) + 0.5) * dx
    ys_world = sol.z0_m + (np.arange(ny, dtype=np.float64) + 0.5) * dx
    if box_xy is not None:
        bx0, bz0, bx1, bz1 = [float(v) for v in box_xy]
        cx_ok = (xs_world >= bx0 - dx) & (xs_world <= bx1 + dx)
        cy_ok = (ys_world >= bz0 - dx) & (ys_world <= bz1 + dx)
        wet_pad = wet_pad & (cy_ok[:, None] & cx_ok[None, :])
    xs = xs_world - float(offset_xy[0])
    ys = ys_world - float(offset_xy[1])

    if int(wet_pad.sum()) < 4:
        return {"vertices": 0, "faces": 0, "ply_path": None}

    # Build compact indexed triangle mesh only over wet quads
    quad_ok = wet_pad[:-1, :-1] | wet_pad[1:, :-1] | wet_pad[:-1, 1:] | wet_pad[1:, 1:]
    # Require at least 2 wet corners so isolated dry corners don't form spikes
    wet_cnt = (
        wet_pad[:-1, :-1].astype(np.int32)
        + wet_pad[1:, :-1].astype(np.int32)
        + wet_pad[:-1, 1:].astype(np.int32)
        + wet_pad[1:, 1:].astype(np.int32)
    )
    quad_ok = quad_ok & (wet_cnt >= 2)
    qr, qc = np.nonzero(quad_ok)
    if len(qr) == 0:
        return {"vertices": 0, "faces": 0, "ply_path": None}

    v_used = np.zeros((ny, nx), dtype=bool)
    v_used[qr, qc] = True
    v_used[qr + 1, qc] = True
    v_used[qr, qc + 1] = True
    v_used[qr + 1, qc + 1] = True

    vr, vc = np.nonzero(v_used)
    v_idx = np.full((ny, nx), -1, dtype=np.int32)
    v_idx[vr, vc] = np.arange(len(vr), dtype=np.int32)

    # Shore vertices where `!wet` tuck slightly below bank (`h_eroded - 0.12 m`) for watertight bank contact!
    z_vert = np.where(wet, wz_smooth, sol.h_eroded.astype(np.float64) - 0.12)
    V = np.stack([xs[vc], ys[vr], z_vert[vr, vc]], axis=1).astype(np.float32)

    i00 = v_idx[qr, qc]
    i10 = v_idx[qr + 1, qc]
    i01 = v_idx[qr, qc + 1]
    i11 = v_idx[qr + 1, qc + 1]
    # Counter-clockwise Z-up winding: (00, 01, 11) and (00, 11, 10)
    F = np.concatenate([
        np.stack([i00, i01, i11], axis=1),
        np.stack([i00, i11, i10], axis=1),
    ], axis=0).astype(np.int32)

    # Encode flow speed / whitewater foam in vertex colors (`R=foam`, `G=depth`, `B=water`)
    vel_v = sol.velocity_ms[vr, vc]
    dep_v = sol.water_depth_m[vr, vc]
    C = np.zeros((len(V), 3), dtype=np.uint8)
    C[:, 0] = np.clip(vel_v / 4.5, 0.0, 1.0) * 255.0
    C[:, 1] = np.clip(dep_v / 4.0, 0.0, 1.0) * 255.0
    C[:, 2] = 220

    out_p = Path(out_ply)
    _write_ply_rgb(out_p, V, F, C)

    if export_glb is not None:
        import trimesh
        tm = trimesh.Trimesh(vertices=V, faces=F, vertex_colors=C, process=False)
        glb_p = Path(export_glb)
        glb_p.parent.mkdir(parents=True, exist_ok=True)
        tm.export(str(glb_p))

    return {"vertices": int(len(V)), "faces": int(len(F)), "ply_path": str(out_p)}


def _selftest() -> None:
    print("[1/3] Warming up coupled hydrology & Priority-Flood JIT...", flush=True)
    yy, xx = np.mgrid[0:256, 0:256].astype(np.float64)
    # Synthetic canyon valley with an artificial 3.2 m UNet dam plug in the middle + resistant waterfall step + fan break
    valley = 240.0 - 0.14 * yy + 0.08 * np.abs(xx - 128.0) ** 1.45
    plug = 3.2 * np.exp(-(((yy - 140.0) / 5.0) ** 2))
    knick = 14.0 * 0.5 * (1.0 - np.tanh((yy - 90.0) / 3.0))
    h_test = (valley + plug + knick).astype(np.float32)
    strata = np.where((yy > 82) & (yy < 96), 1.0, -0.3).astype(np.float32)
    area_up = np.zeros((256, 256), dtype=np.float32)
    area_up[:4, 128] = 850.0 * 1e6  # 850 km^2 upstream catchment entering canyon head at x=128!

    # Warmup
    solve_coupled_hydrology(h_test, dx_m=7.5, area_up_m2=area_up, strata_beds=strata)

    # Benchmark with karst ponor sink + karst spring resurgence
    sinks = np.array([[128.0 * 7.5, 150.0, 180.0 * 7.5, 12.0, 1.0]])
    springs = np.array([[165.0 * 7.5, 140.0, 195.0 * 7.5, 1.0, 6.5]])
    t0 = time.perf_counter()
    sol = solve_coupled_hydrology(
        h_test, dx_m=7.5, x0_m=0.0, z0_m=0.0,
        area_up_m2=area_up, precip_m_yr=1.1, hardness=0.65, strata_beds=strata,
        sinks_world=sinks, springs_world=springs,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[2/3] Coupled 256x256 solve in {dt_ms:.2f} ms: {sol.summary()}", flush=True)
    assert sol.max_discharge_m3s > 20.0, "Upstream trunk catchment inflow missing!"
    assert sol.sink_captured_m3s > 1.0, "Karst ponor swallow-hole capture failed!"
    assert sol.spring_added_m3s >= 6.5, "Karst spring resurgence injection failed!"
    assert float(sol.erosion_m[136:144, 125:132].max()) > 2.2, "Artificial channel dam was not breached/carved!"
    thalweg_min_row = np.min(sol.h_eroded[125:148, 125:132], axis=1)
    assert bool(np.all(np.diff(thalweg_min_row) < 1e-3)), f"River thalweg still has reverse-slope dam: {np.diff(thalweg_min_row).max()}"

    import tempfile
    with tempfile.TemporaryDirectory() as td:
        m = export_water_surface_ply(sol, Path(td) / "water.ply", export_glb=Path(td) / "water.glb")
        print(f"[3/3] 3D water surface mesh exported: {m}", flush=True)
        assert m["faces"] > 500
    print("stage_f/hydrology.py --selftest ALL PASSED!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    ap.parse_args()
    _selftest()
