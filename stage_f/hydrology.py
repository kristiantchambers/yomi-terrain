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

    def crop(self, pad_px: int) -> "HydrologySolution":
        """Crop a solved halo collar of `pad_px` pixels from all 4 borders for seamless tile-boundary hydrology."""
        p = int(pad_px)
        if p <= 0:
            return self
        s = (slice(p, -p), slice(p, -p))
        wm = self.water_mask[s]
        qd = self.discharge_m3s[s]
        return HydrologySolution(
            h_in=np.ascontiguousarray(self.h_in[s]),
            h_eroded=np.ascontiguousarray(self.h_eroded[s]),
            water_depth_m=np.ascontiguousarray(self.water_depth_m[s]),
            water_z=np.ascontiguousarray(self.water_z[s]),
            water_mask=np.ascontiguousarray(wm),
            discharge_m3s=np.ascontiguousarray(qd),
            velocity_ms=np.ascontiguousarray(self.velocity_ms[s]),
            stream_power=np.ascontiguousarray(self.stream_power[s]),
            erosion_m=np.ascontiguousarray(self.erosion_m[s]),
            deposition_m=np.ascontiguousarray(self.deposition_m[s]),
            sink_captured_m3s=self.sink_captured_m3s,
            spring_added_m3s=self.spring_added_m3s,
            max_discharge_m3s=float(qd.max()) if qd.size else 0.0,
            wet_area_fraction=float(wm.mean()) if wm.size else 0.0,
            dx_m=self.dx_m,
            x0_m=float(self.x0_m + p * self.dx_m),
            z0_m=float(self.z0_m + p * self.dx_m),
            solve_ms=self.solve_ms,
        )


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
                        # Balance tiny Euclidean step with real micro-topography so flat floodplains follow subtle swales instead of 45/90 deg octilinear stars!
                        spill[nk] = z + 2e-6 * dd8[d] + 5e-7 * max(raw_f[nk] - h_lo, 0.0)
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

    # 2) High-to-low pass on `carved`: breach reverse-slope canyon channel plugs (`<= 8.5 m` pond depth, capped at `6.8 m` cut)
    for i in range(len(order_low_to_high) - 1, -1, -1):
        k = order_low_to_high[i]
        p = parent[k]
        if p >= 0 and qf[k] >= q_stream_min:
            pond_d = max(sp[k] - bed[k], sp[p] - bed[p])
            if pond_d <= 8.5:
                min_drop = 0.0005 * dx_m
                tgt = carved[k] - min_drop
                if tgt < bed[p] - 6.8:
                    tgt = bed[p] - 6.8
                if carved[p] > tgt:
                    carved[p] = tgt

    inc = np.maximum(0.0, bed - carved)
    return carved.reshape(H, W), inc.reshape(H, W)


def _extract_and_meander_river_curves(
    H_arr: np.ndarray,
    h_spill: np.ndarray,
    h_thal: np.ndarray,
    q_m3s: np.ndarray,
    slope_h: np.ndarray,
    hard_grid: np.ndarray,
    parent: np.ndarray,
    dx: float,
    x0_m: float,
    z0_m: float,
    min_river_q_m3s: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list] | None:
    """Extract ordered stream branches (`Q >= min_river_q_m3s`), apply pinned-endpoint C^2 centerline smoothing +
    terrain-constrained Leopold & Wolman (1960) alluvial floodplain meandering (`lambda_m ~ 10.8 W_c`), and return
    dense sub-pixel river curve samples `(ry, cx, q_s, z_thal_s, slope_s, tx_s, ty_s, kappa_s)` for asymmetric
    Ikeda-Parker-Sawai (1981) outer cut-bank / inner point-bar channel & water synthesis!"""
    ny, nx = H_arr.shape
    # Exclude deep enclosed lakes/calderas (`h_spill - H_arr > 8.5 m`) while keeping canyon channel plugs continuous!
    active = (q_m3s >= min_river_q_m3s) & ((h_spill - H_arr) <= 8.5)
    if int(active.sum()) < 4:
        return None

    act_flat = active.ravel()
    par_1d = parent.ravel()
    qf = q_m3s.ravel()
    zf = h_thal.ravel()
    sf = slope_h.ravel()

    in_deg = np.zeros(ny * nx, dtype=np.int32)
    act_indices = np.nonzero(act_flat)[0]
    for k in act_indices:
        p = int(par_1d[k])
        if p >= 0 and act_flat[p]:
            in_deg[p] += 1

    heads = [int(k) for k in act_indices if in_deg[k] == 0]
    if not heads:
        heads = [int(act_indices[int(np.argmax(qf[act_indices]))])]
    heads.sort(key=lambda k: -float(qf[k]))

    visited = np.zeros(ny * nx, dtype=bool)
    all_ry, all_cx, all_q, all_z, all_inc, all_s, all_tx, all_ty, all_kap = [], [], [], [], [], [], [], [], []
    plunge_pools: list[tuple[float, float, float, float]] = []  # (ry_px, cx_px, q_m3s, w_ch_m)

    # True lateral floodplain flatness check (`~45 m` box relief `< 2.8 m`):
    # Confined V-valleys & bedrock canyons keep their natural thalweg; broad flat floodplains meander freely!
    cor_px = max(5, int(round(45.0 / dx)) | 1)
    cor_rel = ndimage.maximum_filter(H_arr, size=cor_px, mode="nearest") - ndimage.minimum_filter(H_arr, size=cor_px, mode="nearest")

    for hd in heads:
        chain = []
        cur = hd
        while cur >= 0 and act_flat[cur]:
            chain.append(cur)
            if visited[cur]:
                break
            visited[cur] = True
            cur = int(par_1d[cur])
        if len(chain) < 4:
            continue

        ch_arr = np.asarray(chain, dtype=np.int64)
        ry = (ch_arr // nx).astype(np.float64)
        cx = (ch_arr % nx).astype(np.float64)
        qc = qf[ch_arr].astype(np.float64)
        zc = zf[ch_arr].astype(np.float64)
        incc = np.maximum(0.25, H_arr.ravel()[ch_arr].astype(np.float64) - zc)
        sc = sf[ch_arr].astype(np.float64)
        hc = hard_grid.ravel()[ch_arr].astype(np.float64)
        wc_m = np.maximum(2.8 * np.power(np.maximum(qc, 0.05), 0.48) * (1.20 - 0.45 * hc), 1.8 * dx)

        # 1) Pinned-endpoint Gaussian spline smoothing erases ALL 45/90-deg D8 octilinear kinks!
        sig_sm = min(max(2.5, 22.0 / dx), max(1.2, 0.20 * len(ry)))
        w_pin = np.ones(len(ry), dtype=np.float64)
        taper_n = min(6, len(ry) // 3)
        if taper_n > 0:
            ramp = np.linspace(0.0, 1.0, taper_n)
            w_pin[:taper_n] = ramp
            w_pin[-taper_n:] = ramp[::-1]

        ry_sm = ry + w_pin * (ndimage.gaussian_filter1d(ry, sigma=sig_sm, mode="nearest") - ry)
        cx_sm = cx + w_pin * (ndimage.gaussian_filter1d(cx, sigma=sig_sm, mode="nearest") - cx)

        for _ in range(2):
            ri_c = np.clip(np.round(ry_sm).astype(np.int32), 0, ny - 1)
            ci_c = np.clip(np.round(cx_sm).astype(np.int32), 0, nx - 1)
            climb = np.maximum(0.0, H_arr[ri_c, ci_c] - (H_arr.ravel()[ch_arr] + 1.2))
            pull = np.clip(climb / 2.5, 0.0, 0.92)
            ry_sm = (1.0 - pull) * ry_sm + pull * ry
            cx_sm = (1.0 - pull) * cx_sm + pull * cx

        # 2) Leopold & Wolman (1960) Kinematic Floodplain Meanders (`lambda_m = 10.8 * W_c`) strictly on true flat floodplains!
        ds_px = np.hypot(np.gradient(cx_sm), np.gradient(ry_sm))
        arc_m = np.cumsum(np.maximum(ds_px * dx, 0.2 * dx))
        tx = np.gradient(cx_sm)
        ty = np.gradient(ry_sm)
        tn = np.maximum(np.hypot(tx, ty), 1e-6)
        tx /= tn; ty /= tn
        nx_perp, ny_perp = -ty, tx

        ri_s = np.clip(np.round(ry_sm).astype(np.int32), 0, ny - 1)
        ci_s = np.clip(np.round(cx_sm).astype(np.int32), 0, nx - 1)
        w_flat = np.clip((3.2 - cor_rel[ri_s, ci_s]) / 2.0, 0.0, 1.0) * w_pin
        if float(w_flat.max()) > 0.05 and float(arc_m[-1]) > 80.0:
            w_med = float(np.median(wc_m))
            lam_m = np.clip(10.8 * w_med, 140.0, 620.0)
            ph0 = ((x0_m + cx_sm[0] * dx) * 0.0071 + (z0_m + ry_sm[0] * dx) * 0.0113) % (2.0 * math.pi)
            th_m = 2.0 * math.pi * arc_m / lam_m + ph0
            wave = np.sin(th_m) + 0.22 * np.sin(2.0 * th_m + 1.1) - 0.12 * np.cos(3.0 * th_m)
            max_amp_px = (1.55 * wc_m / dx) * w_flat
            disp_px = wave * max_amp_px
            for shrink in (1.0, 0.65, 0.35, 0.0):
                try_y = np.clip(ry_sm + disp_px * shrink * ny_perp, 1.0, ny - 2.0)
                try_x = np.clip(cx_sm + disp_px * shrink * nx_perp, 1.0, nx - 2.0)
                ok_m = H_arr[np.round(try_y).astype(np.int32), np.round(try_x).astype(np.int32)] <= (H_arr.ravel()[ch_arr] + 1.8)
                if shrink == 0.0:
                    break
                disp_px = np.where(ok_m, disp_px, disp_px * 0.50)
            ry_sm = np.clip(ry_sm + ndimage.gaussian_filter1d(disp_px, sigma=max(2.0, 10.0 / dx), mode="nearest") * ny_perp, 1.0, ny - 2.0)
            cx_sm = np.clip(cx_sm + ndimage.gaussian_filter1d(disp_px, sigma=max(2.0, 10.0 / dx), mode="nearest") * nx_perp, 1.0, nx - 2.0)

        # 3) Resample smoothed meandering curve to dense `0.45 px` spacing & compute exact tangent + curvature `kappa (1/m)`!
        seg_d = np.hypot(np.diff(cx_sm), np.diff(ry_sm))
        cum_px = np.concatenate([[0.0], np.cumsum(np.maximum(seg_d, 1e-4))])
        tot_px = float(cum_px[-1])
        n_dense = max(len(ry_sm) * 2, int(math.ceil(tot_px / 0.45)) + 1)
        u_q = np.linspace(0.0, tot_px, n_dense)
        ry_d = np.interp(u_q, cum_px, ry_sm)
        cx_d = np.interp(u_q, cum_px, cx_sm)
        q_d = np.interp(u_q, cum_px, qc)
        z_d = np.maximum.accumulate(np.interp(u_q, cum_px, zc)[::-1])[::-1]
        inc_d = np.interp(u_q, cum_px, incc)
        s_d = np.interp(u_q, cum_px, sc)

        d_cx = np.gradient(cx_d)
        d_ry = np.gradient(ry_d)
        ds_m = np.maximum(np.hypot(d_cx, d_ry) * dx, 1e-4)
        tx_d = d_cx / np.maximum(np.hypot(d_cx, d_ry), 1e-6)
        ty_d = d_ry / np.maximum(np.hypot(d_cx, d_ry), 1e-6)
        dd_cx = np.gradient(tx_d)
        dd_ry = np.gradient(ty_d)
        kappa_d = ndimage.gaussian_filter1d((tx_d * dd_ry - ty_d * dd_cx) / ds_m, sigma=3.0, mode="nearest")

        all_ry.append(ry_d); all_cx.append(cx_d); all_q.append(q_d); all_z.append(z_d); all_inc.append(inc_d)
        all_s.append(s_d); all_tx.append(tx_d); all_ty.append(ty_d); all_kap.append(kappa_d)

        # Detect bedrock waterfall / cascade knickpoint toes along this branch (`dz >= 3.2 m` over `~22 m` reach)
        # for circular hydraulic jet plunge-pool excavation (Whipple et al. 2000; Scheingross & Lamb 2017)!
        step_k = max(3, int(round((22.0 / dx) / 0.45)))
        min_sep_k = max(6, int(round((48.0 / dx) / 0.45)))
        last_pool_k = -min_sep_k * 2
        if len(z_d) > step_k + 4:
            hc_d = np.interp(u_q, cum_px, hc)
            for kk in range(2, len(z_d) - step_k - 2):
                if kk - last_pool_k < min_sep_k:
                    continue
                dz_drop = float(z_d[kk] - z_d[kk + step_k])
                if dz_drop >= 3.2 and float(q_d[kk + step_k]) >= max(min_river_q_m3s, 0.75) and float(np.max(s_d[kk:kk + step_k])) >= 0.22:
                    # Walk slightly downstream to the exact cascade toe where local bed slope relaxes
                    k_toe = kk + step_k
                    while k_toe + 3 < len(z_d) and (z_d[k_toe] - z_d[k_toe + 3]) > 0.28 * (1.35 * dx):
                        k_toe += 1
                    qt = float(q_d[k_toe])
                    wt = max(2.8 * (max(qt, 0.05) ** 0.48) * (1.20 - 0.45 * float(hc_d[k_toe])), 2.0 * dx)
                    plunge_pools.append((float(ry_d[k_toe]), float(cx_d[k_toe]), qt, wt))
                    last_pool_k = k_toe

    if not all_ry:
        return None
    return (
        np.concatenate(all_ry),
        np.concatenate(all_cx),
        np.concatenate(all_q),
        np.concatenate(all_z),
        np.concatenate(all_inc),
        np.concatenate(all_s),
        np.concatenate(all_tx),
        np.concatenate(all_ty),
        np.concatenate(all_kap),
        plunge_pools,
    )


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

    # Seed upstream trunk-river inflows from `240 m` / planetary catchment (`area_up_m2`), snapped to the exact fine-scale
    # canyon/valley floor (`argmin H_arr` within `180 m`) whose Priority-Flood path travels deep (`>= 18 steps`) into the tile!
    if area_up_m2 is not None and area_up_m2.shape == (ny, nx) and ny > 16 and nx > 16:
        a_km2 = np.maximum(np.asarray(area_up_m2, dtype=np.float64) * 1e-6, 0.0)
        p_mean = float(np.mean(prec_grid))
        win_240 = max(7, int(round(240.0 / dx)) | 1)
        snap_r = max(4, min(ny // 3, int(round(190.0 / dx))))
        m_in = min(max(3, int(round(24.0 / dx))), ny // 6)
        a_eff = ndimage.maximum_filter(a_km2, size=2 * m_in + 1, mode="nearest")
        a_max_loc = ndimage.maximum_filter(a_eff, size=win_240, mode="nearest")
        ring = np.zeros((ny, nx), dtype=bool)
        ring[m_in, m_in:-m_in] = True; ring[-m_in - 1, m_in:-m_in] = True
        ring[m_in:-m_in, m_in] = True; ring[m_in:-m_in, -m_in - 1] = True
        par_1d_in = parent.ravel()
        cand_rc = np.argwhere(ring & (a_eff >= 6.0) & (a_eff >= 0.98 * a_max_loc) & (sea_m == 0))
        used_inflows: list[tuple[int, int]] = []
        min_run = min(22, max(4, min(ny, nx) // 8))
        for r0_i, c0_i in cand_rc:
            r0, c0 = int(r0_i), int(c0_i)
            if any(abs(r0 - ur) + abs(c0 - uc) < win_240 // 2 for ur, uc in used_inflows):
                continue
            ra, rb = max(2, r0 - snap_r), min(ny - 2, r0 + snap_r + 1)
            ca, cb = max(2, c0 - snap_r), min(nx - 2, c0 + snap_r + 1)
            # Evaluate candidate floor cells in `[ra:rb, ca:cb]` that stay interior for at least `min_run` steps!
            sub_h = H_arr[ra:rb, ca:cb]
            order_cand = np.argsort(sub_h.ravel())
            picked_rc = None
            for flat_c in order_cand[:64]:
                sr_t = ra + int(flat_c) // (cb - ca)
                sc_t = ca + int(flat_c) % (cb - ca)
                cur_k = sr_t * nx + sc_t
                steps_ok = 0
                for _st in range(min_run):
                    cur_k = int(par_1d_in[cur_k])
                    if cur_k < 0:
                        break
                    rr_k, cc_k = int(cur_k // nx), int(cur_k % nx)
                    if rr_k <= 1 or rr_k >= ny - 2 or cc_k <= 1 or cc_k >= nx - 2:
                        break
                    steps_ok += 1
                if steps_ok >= min_run:
                    picked_rc = (sr_t, sc_t)
                    break
            if picked_rc is not None:
                used_inflows.append((r0, c0))
                sr, sc = picked_rc
                q_up_val = 0.28 * max(p_mean, 0.25) * (float(a_eff[r0, c0]) ** 0.78)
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

    # 6) Smooth Meandering River Curves + Asymmetric Ikeda-Parker-Sawai (1981) Cut-Bank / Point-Bar Channel Carving!
    from scipy.spatial import cKDTree

    h_thal_raw, _ = _carve_thalweg_and_enforce_water_jit(
        H_arr, h_spill, q_m3s, hard_grid, parent, order_lh, dx, min_river_q_m3s,
    )
    curves = _extract_and_meander_river_curves(
        H_arr, h_spill, h_thal_raw, q_m3s, slope_h, hard_grid, parent, dx, float(x0_m), float(z0_m), min_river_q_m3s,
    )

    point_bar_dep = np.zeros((ny, nx), dtype=np.float64)
    plunge_scour = np.zeros((ny, nx), dtype=np.float64)
    curve_fields = None
    if curves is not None:
        ry_c, cx_c, q_c, z_c, inc_c, s_c, tx_c, ty_c, kap_c, plunge_pools = curves
        tree = cKDTree(np.column_stack([ry_c, cx_c]))
        gy_idx, gx_idx = np.mgrid[0:ny, 0:nx]
        dist_px_1d, idx_1d = tree.query(np.column_stack([gy_idx.ravel(), gx_idx.ravel()]), workers=1)
        dist_m = dist_px_1d.reshape(ny, nx) * dx
        c_idx = idx_1d.reshape(ny, nx)

        q_near = q_c[c_idx]
        z_thal_near = z_c[c_idx]
        inc_near = inc_c[c_idx]
        s_near = np.maximum(s_c[c_idx], 2e-4)
        kap_near = kap_c[c_idx]
        dx_p = (gx_idx - cx_c[c_idx]) * dx
        dy_p = (gy_idx - ry_c[c_idx]) * dx
        lat_m = dx_p * (-ty_c[c_idx]) + dy_p * tx_c[c_idx]

        w_ch = np.maximum(2.8 * np.power(np.maximum(q_near, 0.05), 0.48) * (1.20 - 0.45 * hard_grid), 2.0 * dx)
        half_w = 0.5 * w_ch
        hw_safe = np.maximum(half_w, 0.5 * dx)
        u_signed = lat_m / hw_safe
        # Cap `u_abs` by true Euclidean `dist_m / half_w` so branch endpoints round off cleanly instead of projecting infinite tangent rays!
        u_end_cap = dist_m / hw_safe
        u_abs = np.maximum(np.abs(u_signed), u_end_cap)

        bend_asym = np.tanh(3.8 * kap_near * w_ch)
        u_thal = -0.34 * bend_asym
        span_side = np.where(u_signed >= u_thal, np.maximum(1.0 - u_thal, 0.35), np.maximum(1.0 + u_thal, 0.35))
        u_rel = np.maximum(np.abs(u_signed - u_thal) / span_side, u_end_cap)
        core_u = np.minimum(0.45, np.maximum(0.28, 0.85 * dx / np.maximum(half_w, dx)))
        u_wall = np.clip((u_rel - core_u) / np.maximum(1.0 - core_u, 0.25), 0.0, 1.0)
        exp_bank = np.where((u_signed * bend_asym) < 0.0, 2.2, 1.15)
        prof = np.where(u_abs < 1.05, np.power(np.clip(1.0 - u_wall * u_wall, 0.0, 1.0), 1.0 / exp_bank), 0.0)

        if carve_channels:
            raw_cut = np.maximum(0.0, H_arr - z_thal_near)
            erosion_m = np.minimum(raw_cut, inc_near + 3.6) * prof * (sea_m == 0)
            for py_p, px_p, q_p, w_p in plunge_pools:
                r_pool = float(np.clip(1.15 * w_p, max(6.5, 2.2 * dx), 26.0))
                d_scour = float(np.clip(1.25 * (q_p ** 0.33), 1.1, 5.2))
                d2_p = ((gx_idx - px_p) * dx) ** 2 + ((gy_idx - py_p) * dx) ** 2
                bowl = np.power(np.clip(1.0 - d2_p / (r_pool * r_pool), 0.0, 1.0), 1.45)
                plunge_scour = np.maximum(plunge_scour, d_scour * bowl * (sea_m == 0))
            erosion_m = erosion_m + plunge_scour
        else:
            erosion_m = np.zeros((ny, nx), dtype=np.float64)

        if deposit_alluvium:
            # Sandy/gravelly inner-bend point-bar aggradation (`0.85..1.65 * half_w` on the inside of curved bends!)
            inner_side = np.maximum(0.0, np.sign(bend_asym) * u_signed)
            bar_ring = np.exp(-(((u_abs - 1.08) / 0.38) ** 2)) * np.abs(bend_asym) * (inner_side > 0.1)
            point_bar_dep = 0.65 * np.clip(bar_ring, 0.0, 1.0) * (sea_m == 0)

        curve_fields = (dist_m, q_near, z_thal_near, s_near, w_ch, prof, u_abs)
    else:
        erosion_m = np.zeros((ny, nx), dtype=np.float64)
        w_ch = np.full((ny, nx), max(2.0 * dx, 1.0), dtype=np.float64)

    h_after_erode = H_arr - erosion_m

    # Transport-capacity divergence -> Alluvial fan & inner-bend point-bar deposition!
    if deposit_alluvium:
        gy_s, gx_s = np.gradient(ndimage.gaussian_filter(h_after_erode, sigma=max(1.0, 12.0 / dx), mode="nearest"), dx)
        sl_smooth = np.hypot(gx_s, gy_s)
        sl_up = ndimage.maximum_filter(sl_smooth, size=max(3, int(round(36.0 / dx))), mode="nearest")
        slope_drop = np.clip((sl_up - sl_smooth - 0.12) / 0.28, 0.0, 1.0) * (1.0 - np.clip((sl_smooth - 0.14) / 0.12, 0.0, 1.0))
        q_fan = ndimage.gaussian_filter(np.sqrt(np.maximum(q_m3s, 0.0)), sigma=max(1.2, 18.0 / dx), mode="nearest")
        in_wet_core = ((curve_fields[6] < 0.92) | (plunge_scour > 0.05)) if curve_fields is not None else (q_m3s >= min_river_q_m3s)
        dep_raw = 0.55 * np.tanh(q_fan / 1.4) * slope_drop * (~in_wet_core) * (sea_m == 0)
        deposition_m = (ndimage.gaussian_filter(dep_raw, sigma=max(1.0, 9.0 / dx), mode="nearest") + point_bar_dep) * (~in_wet_core)
    else:
        deposition_m = np.zeros((ny, nx), dtype=np.float64)

    h_eroded = h_after_erode + deposition_m

    # 7) Smooth Hydraulic Energy Grade Line Free-Surface Water Depth along meandering river + Lakes + Ocean!
    n_manning = 0.035 + 0.018 * hard_grid
    if curve_fields is not None:
        dist_m, q_near, z_thal_near, s_near, w_ch, _prof, u_abs = curve_fields
        # Smooth `z_thal_near` spatially along channel (`sigma ~ 18 m`) before adding Manning depth so water surface
        # follows a glass-smooth hydraulic energy grade line with ZERO 1-pixel riffle steps across the channel!
        d_center = np.clip(np.power((q_near * n_manning) / (w_ch * np.sqrt(s_near)), 0.60), 0.22, 8.5)
        z_ws_raw = z_thal_near + d_center
        z_ws_thal = ndimage.gaussian_filter(z_ws_raw, sigma=max(2.0, 16.0 / dx), mode="nearest")
        in_corridor = ((u_abs <= 1.28) | (plunge_scour > 0.06)) & (sea_m == 0)
        d_river = np.where(in_corridor, np.maximum(0.0, z_ws_thal - h_eroded), 0.0)
        vel = np.where(d_river > 0.02, (1.0 / n_manning) * np.power(d_river, 2.0 / 3.0) * np.sqrt(s_near), 0.0)
    else:
        d_river = np.zeros((ny, nx), dtype=np.float64)
        vel = np.zeros((ny, nx), dtype=np.float64)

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
        # Streamed ocean heightfields clamp open sea to `h == sea_level`; assign >= 2.0 m marine depth on `sea_m > 0`
        # while keeping exact `water_z = sea_level` via `h_eroded_bathy`!
        sl_f = float(sea_level)
        is_open_sea = sea_m > 0
        h_eroded = np.where(is_open_sea, np.minimum(h_eroded, sl_f - 2.2), h_eroded)
        d_sea = np.maximum(0.0, sl_f - h_eroded)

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

    # Smooth water surface across wet cells AND extend smoothly into 2-px dry bank collar via nearest/Gaussian weight
    # so we can project shoreline boundary vertices onto the exact zero-contour `phi(x, y) = z_ws - h_eroded = -0.05 m`
    # (eliminating ALL Cartesian grid-staircase teeth along riverbanks and lakeshores!)
    wet = wd >= float(min_depth_m)
    wet_pad = ndimage.binary_dilation(wet, iterations=1)
    _, near_w = ndimage.distance_transform_edt(~wet, return_indices=True)
    wz_ext = ndimage.gaussian_filter(wz_raw[tuple(near_w)], sigma=1.15, mode="nearest")
    h_terr = sol.h_eroded.astype(np.float64)
    phi = wz_ext - h_terr  # > 0 in water, < 0 on dry bank!
    gy_phi, gx_phi = np.gradient(phi, dx)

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

    quad_ok = wet_pad[:-1, :-1] | wet_pad[1:, :-1] | wet_pad[:-1, 1:] | wet_pad[1:, 1:]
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

    # Exact 2D Newton contour projection on dry-collar shoreline vertices (`~wet[vr, vc]`):
    # Slides boundary vertices off the Cartesian grid directly onto `phi(x, y) = -0.06 m` (tucked 6 cm into the bank -> ZERO staircase teeth!)
    vx_f = xs[vc].copy()
    vy_f = ys[vr].copy()
    vz_f = wz_ext[vr, vc].copy()
    shore_m = ~wet[vr, vc]
    if shore_m.any():
        sr_s, sc_s = vr[shore_m], vc[shore_m]
        p_val = phi[sr_s, sc_s] + 0.06  # target phi = -0.06 m (clean bank tuck!)
        gxp = gx_phi[sr_s, sc_s]
        gyp = gy_phi[sr_s, sc_s]
        gn2 = gxp * gxp + gyp * gyp + 1e-4
        step_x = np.clip(-p_val * gxp / gn2, -0.78 * dx, 0.78 * dx)
        step_y = np.clip(-p_val * gyp / gn2, -0.78 * dx, 0.78 * dx)
        # Keep perimeter edge vertices pinned at tile borders so adjacent water chunks stitch seamlessly
        not_border = (sr_s > 1) & (sr_s < ny - 2) & (sc_s > 1) & (sc_s < nx - 2)
        vx_f[shore_m] += np.where(not_border, step_x, 0.0)
        vy_f[shore_m] += np.where(not_border, step_y, 0.0)
        vz_f[shore_m] -= 0.05

    V = np.stack([vx_f, vy_f, vz_f], axis=1).astype(np.float32)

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
    assert float(sol.water_depth_m[92:104, 124:133].max()) > 3.0, "Waterfall knickpoint plunge-pool excavation failed!"
    sol_crop = sol.crop(16)
    assert sol_crop.h_eroded.shape == (224, 224) and abs(sol_crop.x0_m - 120.0) < 1e-5
    thalweg_min_row = np.min(sol.h_eroded[125:148, 125:132], axis=1)
    assert bool(np.all(np.diff(thalweg_min_row) < 1e-3)), f"River thalweg still has reverse-slope dam: {np.diff(thalweg_min_row).max()}"

    import tempfile
    with tempfile.TemporaryDirectory() as td:
        m = export_water_surface_ply(sol, Path(td) / "water.ply", export_glb=Path(td) / "water.glb")
        print(f"[3/3] 3D water surface mesh exported: {m}", flush=True)
        assert m["faces"] > 500
    # [4] Verify smooth Leopold-Wolman alluvial meandering on a flat karst floodplain (eliminating 45/90-deg D8 canals!)
    h_plain = (130.0 - 0.003 * yy + 0.0005 * (xx - 128.0) ** 2).astype(np.float32)
    sol_m = solve_coupled_hydrology(h_plain, dx_m=3.75, area_up_m2=area_up, precip_m_yr=1.5, hardness=0.55)
    wet_cols = [float(np.mean(np.nonzero(sol_m.water_depth_m[r] > 0.2)[0])) for r in range(32, 224) if (sol_m.water_depth_m[r] > 0.2).any()]
    meander_span_px = max(wet_cols) - min(wet_cols)
    print(f"[4/4] Alluvial floodplain meander lateral sweep: {meander_span_px * 3.75:.1f} m ({meander_span_px:.1f} px), max point-bar={sol_m.deposition_m.max():.2f} m", flush=True)
    assert meander_span_px > 6.0, f"Expected sinuous floodplain meander > 6 px, got {meander_span_px:.2f} px!"
    print("stage_f/hydrology.py --selftest ALL PASSED!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    ap.parse_args()
    _selftest()
