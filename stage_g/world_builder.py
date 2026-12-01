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
    """Simulated or imported 960 m world tile ready to feed Stage G2 (240 m) & Hybrid 30 m."""
    h960: np.ndarray                         # (H, W) float32 elevation in meters (<= 0 m = ocean)
    sea_mask: np.ndarray                     # (H, W) float32 in [0, 1]
    lake_mask: np.ndarray                    # (H, W) float32 in [0, 1]
    drain_log: np.ndarray                    # (H, W) float32 log10(area960_m2) / 10.0
    family: str                              # canonical primary G.FAMILIES name
    dx_m: float = G.PLAN_DX
    family_map: np.ndarray | None = None     # optional (H, W) int16 G.FAMILIES index per cell (multi-biome!)
    rivers_world_m: list[dict] | None = None # continuous world-coordinate river polylines for 240m->30m->7.5m

    def family_at_cell(self, cy: int, cx: int, half_win: int = 16) -> str:
        """Return dominant land biome family around `(cy, cx)` for spatially varying G2 / 30 m physics."""
        if self.family_map is None:
            return G.norm_family(self.family)
        H, W = self.family_map.shape
        y0, y1 = max(0, int(cy) - half_win), min(H, int(cy) + half_win + 1)
        x0, x1 = max(0, int(cx) - half_win), min(W, int(cx) + half_win + 1)
        patch = self.family_map[y0:y1, x0:x1]
        land = self.sea_mask[y0:y1, x0:x1] < 0.85
        vals = patch[land] if land.any() else patch.ravel()
        vals = vals[vals >= 0]
        if len(vals) == 0:
            return G.norm_family(self.family)
        uniq, cnts = np.unique(vals, return_counts=True)
        return G.FAMILIES[int(uniq[int(np.argmax(cnts))])]

    def family_at_world_m(self, wx_m: float, wy_m: float, radius_m: float = 4000.0) -> str:
        cx = int(round(wx_m / self.dx_m))
        cy = int(round(wy_m / self.dx_m))
        return self.family_at_cell(cy, cx, half_win=max(1, int(round(radius_m / self.dx_m))))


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


def _eikonal_scarp_960(h: np.ndarray, mask: np.ndarray | float = 1.0,
                       strata_period_m: float = 260.0, steps: int = 6, rate: float = 0.22) -> np.ndarray:
    """Macro 960 m TVD Godunov Upwind Stratigraphic Scarp-Retreat pass: turns smooth mesa/canyon ramps
    into crisp flat-topped caprock escarpments above sloping talus aprons (zero overshoot, < 5 ms!)."""
    out = np.asarray(h, dtype=np.float64).copy()
    m = np.broadcast_to(np.asarray(mask, dtype=np.float64), out.shape)
    for _ in range(int(steps)):
        p = np.pad(out, 1, mode="edge")
        hL, hR, hU, hD = p[1:-1, :-2], p[1:-1, 2:], p[:-2, 1:-1], p[2:, 1:-1]
        sl = np.hypot(0.5 * (hR - hL), 0.5 * (hD - hU)) / G.PLAN_DX
        gate = 1.0 / (1.0 + np.exp(-(sl - 0.04) / 0.015))
        # Periodic caprock resistance at 960 m macro elevation bands
        r_rock = (0.5 + 0.5 * np.cos(2.0 * math.pi * out / max(float(strata_period_m), 120.0))) ** 1.5
        v = float(rate) * m * gate * (0.42 - r_rock)
        v = np.clip(v, -0.28, 0.28)
        g_er = np.hypot(np.maximum(np.maximum(out - hL, 0.0), np.maximum(out - hR, 0.0)),
                        np.maximum(np.maximum(out - hU, 0.0), np.maximum(out - hD, 0.0)))
        g_dl = np.hypot(np.maximum(np.maximum(hL - out, 0.0), np.maximum(hR - out, 0.0)),
                        np.maximum(np.maximum(hU - out, 0.0), np.maximum(hD - out, 0.0)))
        dh = np.where(v >= 0.0, -v * g_er, (-v) * g_dl)
        out = out + dh
    return out


def _erode_braun_willett(h0: np.ndarray, uplift: np.ndarray, ocean: np.ndarray,
                         k_base: float | np.ndarray = 0.12, m_sp: float = 0.48,
                         steps: int = 40, dt: float = 1.0,
                         strata_amp: float | np.ndarray = 0.0, strata_period_m: float = 280.0,
                         talus_max_slope: float | np.ndarray = 0.35, diff_alpha: float = 0.03,
                         glacial_strength: float | np.ndarray = 0.0, dx_m: float = G.PLAN_DX,
                         rng: np.random.Generator | None = None) -> np.ndarray:
    """Implicit Braun-Willett (2013) stream-power fluvial erosion + Rho8 routing + isotropic 9-pt talus.
    Supports both scalar and spatially varying `(H, W)` maps for `k_base`, `strata_amp`, `talus_max_slope`,
    and `glacial_strength` so multi-biome continents erode seamlessly in a single coupled simulation."""
    h = np.asarray(h0, dtype=np.float64).copy()
    land = ~ocean
    H, W = h.shape
    k_map = np.broadcast_to(np.asarray(k_base, dtype=np.float64), (H, W)).ravel()
    sa_map = np.clip(np.broadcast_to(np.asarray(strata_amp, dtype=np.float64), (H, W)), 0.0, 0.42).ravel()
    has_strata = bool(float(sa_map.max()) > 0.0)
    gl_map = np.broadcast_to(np.asarray(glacial_strength, dtype=np.float64), (H, W))
    has_glacial = bool(float(gl_map.max()) > 0.0)
    talus_map = np.maximum(np.broadcast_to(np.asarray(talus_max_slope, dtype=np.float64), (H, W)), 0.05)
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
        if has_strata:
            h_ref = ndimage.gaussian_filter(h, sigma=0.8, mode="nearest").ravel()
            band = 0.5 * (1.0 + np.cos(2.0 * math.pi * h_ref / max(strata_period_m, 60.0)))
            k_eff = k_map * frac_map * (1.0 - sa_map * (band ** 1.5))
        else:
            k_eff = k_map * frac_map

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
        if has_glacial and (steps // 2 <= step < glacial_end):
            ice_flux = np.log1p(np.maximum(acc_2d - 6.0, 0.0))
            u_zone = ndimage.gaussian_filter(np.clip((ice_flux - 1.5) / 2.8, 0.0, 1.0), sigma=0.8)
            carve = gl_map * u_zone * np.clip((h + 160.0) / 700.0, 0.0, 1.0)
            h[land] -= carve[land]

        # 6) Isotropic 9-point thermal talus relaxation (eliminates 1-px checkerboard modes cleanly)
        if diff_alpha > 0.0:
            lap = _laplacian_9pt(h)
            sl = _max_one_sided_slope(h, dx_m)
            excess = np.clip((sl - talus_map) / talus_map, 0.0, 2.0)
            h[land] += (diff_alpha * (0.45 + 1.6 * excess) * lap)[land]

        # Smooth distance-tapered shelf offshore (zero Gibbs ringing across shoreline)
        h[ocean] = np.minimum(h[ocean], shelf_cap[ocean])

    return h


# ---- Cross-Scale Vector River Extraction & Artist Authoring Primitives ----

def _chaikin_smooth(pts: np.ndarray, widths: np.ndarray, iters: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Subdivide & smooth a discrete grid river path with Chaikin corner-cutting (pinning endpoints!).
    Eliminates 960 m / 240 m D8 stair-steps so rivers flow smoothly at 30 m, 7.5 m, and 2 m!"""
    p = np.asarray(pts, dtype=np.float64)
    w = np.asarray(widths, dtype=np.float64)
    for _ in range(int(iters)):
        if len(p) < 3:
            break
        out_p = [p[0]]
        out_w = [w[0]]
        for i in range(len(p) - 1):
            q = 0.75 * p[i] + 0.25 * p[i + 1]
            r = 0.25 * p[i] + 0.75 * p[i + 1]
            wq = 0.75 * w[i] + 0.25 * w[i + 1]
            wr = 0.25 * w[i] + 0.75 * w[i + 1]
            out_p.append(q)
            out_p.append(r)
            out_w.append(wq)
            out_w.append(wr)
        out_p.append(p[-1])
        out_w.append(w[-1])
        p = np.asarray(out_p, dtype=np.float64)
        w = np.asarray(out_w, dtype=np.float64)
    return p, w


def extract_world_river_polylines(
    h: np.ndarray,
    dx_m: float = G.PLAN_DX,
    sea_mask: np.ndarray | None = None,
    origin_m: tuple[float, float] = (0.0, 0.0),
    min_acc_cells: float = 16.0,
    max_rivers: int = 24,
    smooth_iters: int = 3,
) -> list[dict]:
    """Trace topologically connected dendritic river polylines from any `960 m` or `240 m` heightfield
    and export smooth world-coordinate splines directly compatible with `hybrid_hydro.pack_world_rivers`."""
    H, W = h.shape
    ocean = (sea_mask > 0.5) if sea_mask is not None else (h <= 0.0)
    _, recv, _, acc_flat, _ = _d8_route_and_fill(h, ocean, rng=None)
    acc = acc_flat.reshape(H, W)
    land = ~ocean
    is_ch = land & (acc >= float(min_acc_cells))
    if not is_ch.any():
        return []

    # Sort all river outlets / highest-discharge mouths first, then walk upstream / downstream cleanly:
    # Build upstream tributary lists among channel cells so we trace mainstem longest trunks first, then tributaries.
    up_map: dict[int, list[int]] = {}
    mouths: list[int] = []
    ch_flat = is_ch.ravel()
    for k in np.flatnonzero(ch_flat).tolist():
        rk = int(recv[k])
        if rk >= 0 and ch_flat[rk]:
            up_map.setdefault(rk, []).append(k)
        else:
            mouths.append(k)

    # Order mouths by largest drainage area so main continental rivers are always kept
    mouths.sort(key=lambda idx: float(acc_flat[idx]), reverse=True)
    visited = np.zeros(H * W, dtype=np.bool_)
    ox_m, oy_m = float(origin_m[0]), float(origin_m[1])
    cell_km2 = (float(dx_m) / 1000.0) ** 2
    rivers: list[dict] = []

    def trace_upstream_trunk(start_k: int, include_tail: int | None = None):
        path = []
        if include_tail is not None:
            path.append(include_tail)
        cur = start_k
        while cur >= 0 and not visited[cur]:
            visited[cur] = True
            path.append(cur)
            ups = [u for u in up_map.get(cur, ()) if not visited[u]]
            if not ups:
                break
            # Mainstem follows largest upstream contributing area
            ups.sort(key=lambda idx: float(acc_flat[idx]), reverse=True)
            cur = ups[0]
        if len(path) < 3:
            return
        # Reverse so polyline runs strictly headwater -> mouth
        path.reverse()
        pts = np.empty((len(path), 2), dtype=np.float64)
        ws = np.empty(len(path), dtype=np.float64)
        for ti, idx in enumerate(path):
            yi, xi = divmod(idx, W)
            pts[ti, 0] = ox_m + (xi + 0.5) * dx_m
            pts[ti, 1] = oy_m + (yi + 0.5) * dx_m
            area_km2 = max(float(acc_flat[idx]) * cell_km2, 1.0)
            ws[ti] = float(np.clip(18.0 * (area_km2 ** 0.36), 55.0, 380.0))
        pts_s, ws_s = _chaikin_smooth(pts, ws, iters=smooth_iters)
        seg_w = 0.5 * (ws_s[:-1] + ws_s[1:])
        rivers.append({
            "points_world_m": pts_s.astype(np.float64),
            "widths_m": seg_w.astype(np.float64),
            "width_m": float(np.median(seg_w)),
            "max_area_km2": float(acc_flat[path[-1]] * cell_km2),
        })

    # 1) Trace every independent river basin mainstem from its mouth
    for m in mouths:
        if not visited[m]:
            trace_upstream_trunk(m)

    # 2) Trace major unvisited tributaries entering already-traced trunks (sorted by discharge!)
    trib_candidates: list[tuple[float, int, int]] = []
    for k in np.flatnonzero(visited).tolist():
        for u in up_map.get(k, ()):
            if not visited[u]:
                trib_candidates.append((float(acc_flat[u]), u, k))
    trib_candidates.sort(key=lambda t: t[0], reverse=True)
    for _, u, parent in trib_candidates:
        if len(rivers) >= int(max_rivers):
            break
        if not visited[u]:
            trace_upstream_trunk(u, include_tail=parent)

    rivers.sort(key=lambda r: r["max_area_km2"], reverse=True)
    return rivers[:int(max_rivers)]


def _polyline_distance_norm(X: np.ndarray, Y: np.ndarray, pts_norm: np.ndarray) -> np.ndarray:
    """Exact Euclidean distance from grid `(X, Y)` in `[-1, 1]` to a polyline `pts_norm` `(K, 2)`."""
    pts = np.asarray(pts_norm, dtype=np.float64)
    d2_min = np.full(X.shape, 1e12, dtype=np.float64)
    for k in range(len(pts) - 1):
        ax, ay = float(pts[k, 0]), float(pts[k, 1])
        bx, by = float(pts[k + 1, 0]), float(pts[k + 1, 1])
        abx, aby = bx - ax, by - ay
        ab2 = max(abx * abx + aby * aby, 1e-8)
        t = np.clip(((X - ax) * abx + (Y - ay) * aby) / ab2, 0.0, 1.0)
        dx = X - (ax + t * abx)
        dy = Y - (ay + t * aby)
        d2_min = np.minimum(d2_min, dx * dx + dy * dy)
    return np.sqrt(d2_min)


def _apply_artist_guides(
    h0: np.ndarray,
    uplift: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    size: int,
    rng: np.random.Generator,
    custom_ridges: list[dict] | None = None,
    custom_rivers: list[dict] | None = None,
    dx_m: float = G.PLAN_DX,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    """Inject optional artist-drawn tectonic ridges and river splines into the initial heightfield + uplift
    BEFORE coupled Braun-Willett erosion, and return world-coordinate spline records for custom rivers."""
    h = h0.copy()
    u = uplift.copy()
    Xw = _domain_warp(X, amp_px=size * 0.04, period_px=size * 0.22, rng=rng)
    Yw = _domain_warp(Y, amp_px=size * 0.04, period_px=size * 0.22, rng=rng)
    if custom_ridges:
        ridged_tex = _fbm(h.shape, base_period=size * 0.16, octaves=3, persistence=0.52, rng=rng, ridged=True)
        for rg in custom_ridges:
            pts = np.asarray(rg["points_norm"], dtype=np.float64)
            if len(pts) < 2:
                continue
            d = _polyline_distance_norm(Xw, Yw, pts)
            w_n = float(rg.get("width_norm", 0.16))
            h_m = float(rg.get("height_m", 1200.0))
            sharp = float(rg.get("sharpness", 1.5))
            env = np.exp(-((d / max(w_n, 0.03)) ** sharp))
            h += h_m * env * (0.55 + 0.55 * ridged_tex)
            u += (0.015 * h_m) * env

    artist_world_rivers: list[dict] = []
    if custom_rivers:
        for rv in custom_rivers:
            pts = np.asarray(rv["points_norm"], dtype=np.float64)
            if len(pts) < 2:
                continue
            d = _polyline_distance_norm(X, Y, pts)
            w_n = float(rv.get("width_norm", 0.065))
            depth_m = float(rv.get("depth_m", 320.0))
            carve = depth_m * np.exp(-((d / max(w_n, 0.02)) ** 2))
            h -= carve
            u *= (1.0 - 0.55 * np.exp(-((d / max(w_n * 1.4, 0.03)) ** 2)))
            # Convert [-1, 1] normalized coords -> exact world meters `(0 .. size * dx_m)`
            pts_m = (0.5 * (pts + 1.0)) * float(size - 1) * float(dx_m) + 0.5 * float(dx_m)
            w_m = float(rv.get("width_m", 140.0))
            pts_s, ws_s = _chaikin_smooth(pts_m, np.full(len(pts_m), w_m, dtype=np.float64), iters=2)
            artist_world_rivers.append({
                "points_world_m": pts_s.astype(np.float64),
                "widths_m": (0.5 * (ws_s[:-1] + ws_s[1:])).astype(np.float64),
                "width_m": w_m,
                "max_area_km2": 99999.0,  # Artist splines always have top priority
            })
    return h, u, artist_world_rivers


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

MULTI_BIOME_PRESETS = (
    "valdris_divide",
    "redstone_frontier",
    "solaris_archipelago",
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
    rivers = [] if family == "sand_sea" else extract_world_river_polylines(
        h_final, dx_m=G.PLAN_DX, sea_mask=sea_mask, min_acc_cells=16.0, max_rivers=20,
    )
    return World960(
        h960=h_final, sea_mask=sea_mask, lake_mask=lake_mask,
        drain_log=drain_log, family=family, rivers_world_m=rivers,
    )


def _finalize_world960(
    h: np.ndarray,
    ocean: np.ndarray,
    family: str,
    family_map: np.ndarray | None = None,
    allow_lakes: bool = False,
    extra_rivers: list[dict] | None = None,
    min_acc_cells: float = 14.0,
) -> World960:
    """Compute final Priority-Flood drainage, coastal sea_mask, and smooth cross-scale river polylines."""
    H, W = h.shape
    filled, _, _, acc_cells, _ = _d8_route_and_fill(h, ocean)
    dep_m = filled - h
    sl_fin = _max_one_sided_slope(h, G.PLAN_DX)
    lake_mask = ((~ocean) & (dep_m > 35.0) & (sl_fin < 0.035) & (acc_cells.reshape(H, W) >= 8.0) & allow_lakes).astype(np.float32)
    h_final = np.where(lake_mask > 0.5, filled, h).astype(np.float32)

    h240_cubic = G.up_plan_np(h_final.astype(np.float64))
    deep_ocean_960 = ndimage.binary_erosion(ocean, iterations=1)
    deep_ocean_240 = np.repeat(np.repeat(deep_ocean_960, G.COARSE_FACTOR, axis=0), G.COARSE_FACTOR, axis=1)
    sea240 = (h240_cubic <= 0.0) | deep_ocean_240
    sea_mask = sea240.reshape(H, G.COARSE_FACTOR, W, G.COARSE_FACTOR).mean(axis=(1, 3)).astype(np.float32)
    drain_log = (np.log10(np.maximum(acc_cells.reshape(H, W) * G.CELL960_M2, G.CELL960_M2)) / 10.0).astype(np.float32)
    rivers = extract_world_river_polylines(
        h_final, dx_m=G.PLAN_DX, sea_mask=sea_mask, min_acc_cells=min_acc_cells, max_rivers=24,
    )
    if extra_rivers:
        # Clip artist river splines cleanly at the ocean shoreline so rivers terminate right at their estuary/mouth!
        clipped = []
        for rv in extra_rivers:
            pts = np.asarray(rv["points_world_m"], dtype=np.float64)
            ws = np.asarray(rv.get("widths_m", np.full(max(len(pts) - 1, 1), rv.get("width_m", 120.0))), dtype=np.float64)
            keep_pts = []
            keep_w = []
            for idx_p, pt in enumerate(pts):
                xi = int(np.clip(pt[0] / G.PLAN_DX, 0, W - 1))
                yi = int(np.clip(pt[1] / G.PLAN_DX, 0, H - 1))
                if sea_mask[yi, xi] > 0.55 and len(keep_pts) >= 2:
                    keep_pts.append(pt)  # land one vertex cleanly at the mouth, then stop
                    break
                if sea_mask[yi, xi] <= 0.55:
                    keep_pts.append(pt)
                    if idx_p < len(ws):
                        keep_w.append(ws[idx_p])
            if len(keep_pts) >= 2:
                kp = np.asarray(keep_pts, dtype=np.float64)
                kw = np.asarray(keep_w[:len(kp) - 1] if len(keep_w) >= len(kp) - 1 else np.full(len(kp) - 1, rv.get("width_m", 120.0)), dtype=np.float64)
                clipped.append({**rv, "points_world_m": kp, "widths_m": kw})
        rivers = clipped + rivers
    return World960(
        h960=h_final, sea_mask=sea_mask, lake_mask=lake_mask,
        drain_log=drain_log, family=family, family_map=family_map, rivers_world_m=rivers,
    )


def build_multi_biome_world(
    preset: str = "valdris_divide",
    size: int = 160,
    seed: int = 42,
    custom_ridges: list[dict] | None = None,
    custom_rivers: list[dict] | None = None,
) -> World960:
    """Synthesize a physically coupled multi-biome continent (153.6 km @ size=160) where spatially varying
    rock erodibility, strata, glacial carving, and one continuous river system span multiple biomes seamlessly!

    Available hero worlds (`MULTI_BIOME_PRESETS`):
      - `valdris_divide`: Glacial Alpine Spine -> Red Sandstone Canyon Plateau -> Alluvial Plains -> Coastal Fjords
      - `redstone_frontier`: Flat-Topped Table Mesas -> Moab Sandstone Pillars -> Dendritic Badlands -> Sand Sea
      - `solaris_archipelago`: Volcanic Caldera Island + Tropical Karst Mogote Peninsula + Shallow Shelf Sea
    """
    if preset not in MULTI_BIOME_PRESETS:
        raise ValueError(f"Unknown multi-biome preset {preset!r}; choose from {MULTI_BIOME_PRESETS}")
    rng = np.random.default_rng(int(seed))
    H = W = int(size)
    Y, X = np.meshgrid(np.linspace(-1.0, 1.0, H), np.linspace(-1.0, 1.0, W), indexing="ij")
    Xw = _domain_warp(X, amp_px=size * 0.08, period_px=size * 0.28, rng=rng)
    Yw = _domain_warp(Y, amp_px=size * 0.08, period_px=size * 0.28, rng=rng)

    def _fam_id(name: str) -> int:
        return G.FAMILIES.index(G.norm_family(name))

    if preset == "valdris_divide":
        # Continuous E->W continental transect:
        #   East (Xw > 0.34): Glacial Alpine Spine (up to ~3,100 m)
        #   Center (-0.12 <= Xw <= 0.34): Uplifted Sandstone Caprock Canyon Plateau (~1,350 m)
        #   West-Center (-0.54 <= Xw < -0.12): Broad Alluvial River Plains (~220-450 m)
        #   Far West (Xw < -0.54): Glaciated Coastal Fjords plunging into Western Sea (h <= 0 m)
        w_alp = 1.0 / (1.0 + np.exp(-9.0 * (Xw - 0.36)))
        w_sea_coast = 1.0 / (1.0 + np.exp(9.5 * (Xw + 0.56)))
        w_plat = (1.0 / (1.0 + np.exp(-9.0 * (Xw + 0.14)))) * (1.0 - w_alp)
        w_plain = np.clip(1.0 - w_alp - w_plat - w_sea_coast, 0.0, 1.0)

        ridged = _fbm((H, W), base_period=size * 0.20, octaves=4, persistence=0.52, rng=rng, ridged=True)
        broad = _fbm((H, W), base_period=size * 0.38, octaves=3, persistence=0.45, rng=rng)
        butte_tex = _fbm((H, W), base_period=size * 0.13, octaves=3, persistence=0.50, rng=rng, ridged=True)

        # Continental grand river cutting straight from the Alpine Divide -> Sandstone Gorge -> Alluvial Plain -> Fjord!
        river_y = 0.08 * np.sin(2.6 * Xw + 0.4) - 0.12 * Xw
        grand_riv = np.exp(-(((Yw - river_y) / 0.075) ** 2))
        trib_y = -0.45 + 0.42 * Xw + 0.08 * np.sin(3.4 * Xw)
        trib_n = np.exp(-(((Yw - trib_y) / 0.060) ** 2)) * np.clip((Xw + 0.45) * 2.5, 0.0, 1.0)

        # Glacial fjord troughs along western coast (aligned cleanly with grand river mouth!)
        fj_mouth = np.exp(-(((Yw - river_y) / 0.085) ** 2)) * np.clip((-Xw - 0.36) / 0.32, 0.0, 1.0)
        fj_north = np.exp(-(((Yw + 0.54 - 0.24 * Xw) / 0.075) ** 2)) * np.clip((-Xw - 0.42) / 0.30, 0.0, 1.0)
        fj_south = np.exp(-(((Yw - 0.52 + 0.22 * Xw) / 0.075) ** 2)) * np.clip((-Xw - 0.42) / 0.30, 0.0, 1.0)
        fj = np.maximum.reduce([fj_mouth, fj_north, fj_south])

        # Continuous elevation field across all 4 zones
        coast_line = -0.68 + 0.12 * np.sin(3.2 * Yw + 0.8)
        inland = Xw - coast_line
        h_sea = -3.0 - 210.0 * np.clip(-inland / 0.36, 0.0, 1.0) ** 0.90

        h_alp = 680.0 + 2350.0 * (0.35 + 0.65 * ridged) + 180.0 * broad
        h_plat = 1280.0 + 260.0 * (1.0 / (1.0 + np.exp(-8.0 * (butte_tex - 0.42)))) + 75.0 * broad
        h_plain = 210.0 + 220.0 * np.clip((Xw + 0.58) / 0.55, 0.0, 1.0) + 65.0 * broad
        h_fjord = 980.0 * np.clip(inland / 0.35, 0.0, 1.2) ** 0.72 * (0.45 + 0.75 * ridged) - 1080.0 * fj

        # Normalize blend weights cleanly
        w_sum = np.maximum(w_alp + w_plat + w_plain + w_sea_coast, 1e-6)
        h_land = (w_alp * h_alp + w_plat * h_plat + w_plain * h_plain + w_sea_coast * h_fjord) / w_sum
        # Pre-incise continuous continental grand river corridor (deeper canyon in plateau, gentle trough in plains!)
        riv_depth = 680.0 * w_plat + 460.0 * w_alp + 95.0 * w_plain + 220.0 * w_sea_coast
        h_land = h_land - riv_depth * np.maximum(grand_riv, 0.65 * trib_n)

        h0 = np.where(inland < 0.0, h_sea, h_land)
        ocean = h0 <= 0.0
        uplift = np.where(
            ocean, 0.0,
            (32.0 * w_alp * (0.45 + 0.65 * ridged) + 9.0 * w_plat + 4.5 * w_plain + 18.0 * w_sea_coast * (0.5 + 0.5 * ridged)),
        )
        k_map = (0.115 * w_alp + 0.068 * w_plat + 0.135 * w_plain + 0.120 * w_sea_coast) / w_sum
        strata_map = (0.08 * w_alp + 0.38 * w_plat + 0.04 * w_plain + 0.06 * w_sea_coast) / w_sum
        talus_map = (0.40 * w_alp + 0.48 * w_plat + 0.16 * w_plain + 0.44 * w_sea_coast) / w_sum
        glacial_map = 12.0 * w_alp + 15.0 * w_sea_coast

        h0, uplift, artist_rivs = _apply_artist_guides(
            h0, uplift, X, Y, size, rng, custom_ridges=custom_ridges, custom_rivers=custom_rivers,
        )
        ocean = h0 <= 0.0
        h = _erode_braun_willett(
            h0, uplift, ocean, k_base=k_map, m_sp=0.48, steps=40, dt=1.0,
            strata_amp=strata_map, strata_period_m=220.0, talus_max_slope=talus_map,
            diff_alpha=0.042, glacial_strength=glacial_map, rng=rng,
        )
        # Crisp 960 m TVD Godunov stratigraphic scarp rims on sandstone plateau + preserve flat caprock tops
        h = _eikonal_scarp_960(h, mask=w_plat, strata_period_m=240.0, steps=6, rate=0.22)
        sl = _max_one_sided_slope(h, G.PLAN_DX)
        cap_w = w_plat * (1.0 / (1.0 + np.exp((sl - 0.055) / 0.018)))
        h = (1.0 - 0.60 * cap_w) * h + (0.60 * cap_w) * ndimage.gaussian_filter(h, sigma=1.0, mode="nearest")
        ocean = h <= 0.0

        # Per-cell biome family map (dominant weight at each cell)
        stack = np.stack([w_alp, w_plat, w_plain, w_sea_coast], axis=0)
        ids = np.array([_fam_id("glacial"), _fam_id("sandstone_pillars"), _fam_id("plains"), _fam_id("fjords")], dtype=np.int16)
        fam_map = ids[np.argmax(stack, axis=0)]
        return _finalize_world960(h, ocean, family="glacial", family_map=fam_map, extra_rivers=artist_rivs, min_acc_cells=14.0)

    elif preset == "redstone_frontier":
        # Arid Colorado/Painted-Desert epic (N -> S):
        #   North (Yw < -0.28): Flat-topped Caprock Table Mesas (`table_mountains`)
        #   Center (-0.28 <= Yw <= 0.30): Dissected Sandstone Pillars & Box Canyon River (`sandstone_pillars`)
        #   South (Yw > 0.30): Retreating Badlands Scarp opening to Dune Erg (`badlands` / `sand_sea`)
        w_tab = 1.0 / (1.0 + np.exp(9.5 * (Yw + 0.26)))
        w_bad = 1.0 / (1.0 + np.exp(-9.0 * (Yw - 0.28)))
        w_pil = np.clip(1.0 - w_tab - w_bad, 0.0, 1.0)
        w_sum = np.maximum(w_tab + w_pil + w_bad, 1e-6)

        broad = _fbm((H, W), base_period=size * 0.44, octaves=3, persistence=0.42, rng=rng)
        massif = _domain_warp(
            _fbm((H, W), base_period=size * 0.30, octaves=3, persistence=0.48, rng=rng)
            + 0.30 * _fbm((H, W), base_period=size * 0.12, octaves=3, persistence=0.52, rng=rng, ridged=True),
            amp_px=size * 0.07, period_px=size * 0.24, rng=rng,
        )
        mesa_step = 1.0 / (1.0 + np.exp(-10.0 * (massif - 0.05)))
        spire_step = 1.0 / (1.0 + np.exp(-11.5 * (massif - 0.38)))
        bad_rills = np.clip(_fbm((H, W), base_period=size * 0.12, octaves=3, persistence=0.54, rng=rng, ridged=True), 0.0, 1.0)

        # Winding diagonal desert river draining SE -> SW from table mesas through pillar canyons into badlands!
        rx = -0.28 * Yw + 0.26 * np.sin(3.4 * Yw + 0.65)
        gorge = -620.0 * np.exp(-(((Xw - rx) / 0.082) ** 2))
        trib = -360.0 * np.exp(-(((Yw + 0.06 - 0.52 * Xw) / 0.068) ** 2)) * np.clip((Xw - rx + 0.06) * 3.0, 0.0, 1.0)

        h_tab = 1480.0 + 680.0 * mesa_step + 260.0 * spire_step + 65.0 * broad
        h_pil = 1120.0 + 540.0 * mesa_step + 310.0 * spire_step + 55.0 * broad
        h_bad = 540.0 + 340.0 * (1.0 / (1.0 + np.exp(7.5 * (Yw - 0.52)))) + 240.0 * bad_rills * np.exp(-(((Yw - 0.46) / 0.28) ** 2))

        h0 = (w_tab * h_tab + w_pil * h_pil + w_bad * h_bad) / w_sum + 95.0 * Xw + np.minimum(gorge, trib) * (0.48 + 0.52 * (1.0 - 0.45 * w_bad))
        ocean = np.zeros((H, W), dtype=np.bool_)
        uplift = (5.0 * w_tab * mesa_step + 8.0 * w_pil * mesa_step + 11.0 * w_bad) + 2.0
        k_map = (0.036 * w_tab + 0.058 * w_pil + 0.155 * w_bad) / w_sum
        strata_map = (0.40 * w_tab + 0.36 * w_pil + 0.24 * w_bad) / w_sum
        talus_map = (0.50 * w_tab + 0.48 * w_pil + 0.34 * w_bad) / w_sum

        h0, uplift, artist_rivs = _apply_artist_guides(
            h0, uplift, X, Y, size, rng, custom_ridges=custom_ridges, custom_rivers=custom_rivers,
        )
        h = _erode_braun_willett(
            h0, uplift, ocean, k_base=k_map, m_sp=0.47, steps=30, dt=1.0,
            strata_amp=strata_map, strata_period_m=185.0, talus_max_slope=talus_map,
            diff_alpha=0.040, rng=rng,
        )
        h = _eikonal_scarp_960(h, mask=(w_tab + 0.85 * w_pil), strata_period_m=240.0, steps=7, rate=0.24)
        sl = _max_one_sided_slope(h, G.PLAN_DX)
        flat_w = (w_tab + 0.75 * w_pil) * (1.0 / (1.0 + np.exp((sl - 0.055) / 0.016)))
        h = (1.0 - 0.65 * flat_w) * h + (0.65 * flat_w) * ndimage.gaussian_filter(h, sigma=1.0, mode="nearest")

        stack = np.stack([w_tab, w_pil, w_bad], axis=0)
        ids = np.array([_fam_id("table_mountains"), _fam_id("sandstone_pillars"), _fam_id("badlands")], dtype=np.int16)
        fam_map = ids[np.argmax(stack, axis=0)]
        return _finalize_world960(h, ocean, family="sandstone_pillars", family_map=fam_map, extra_rivers=artist_rivs, min_acc_cells=14.0)

    else:  # solaris_archipelago
        # Ocean archipelago combining a soaring volcanic caldera island (West) + tropical karst mogote peninsula (East)!
        dx_v = (X + 0.34) * 1.55
        dy_v = (Y + 0.06) * 1.55
        rv = np.hypot(dx_v, dy_v)
        th_v = np.arctan2(dy_v, dx_v)
        az_mod = 1.0 + 0.09 * np.sin(5.0 * th_v + 0.6) + 0.06 * np.cos(9.0 * th_v - 1.2)
        rv_w = _domain_warp(rv * az_mod, amp_px=size * 0.05, period_px=size * 0.22, rng=rng)
        volc_cone = 2950.0 * np.exp(-((rv_w / 0.42) ** 1.38)) - 220.0
        volc_ribs = 75.0 * np.exp(-(((rv_w - 0.22) / 0.16) ** 2)) * np.sin(7.0 * th_v + 0.3)

        # East karst limestone island/peninsula with dramatic Guilin mogote towers over a flat turquoise polje coast
        dx_k = (X - 0.42) * 1.32
        dy_k = (Y - 0.04) * 1.18
        rk = _domain_warp(np.hypot(dx_k, dy_k), amp_px=size * 0.08, period_px=size * 0.24, rng=rng)
        karst_shelf = 260.0 * np.exp(-((rk / 0.58) ** 2.3)) - 135.0
        cones_a = np.clip(_fbm((H, W), base_period=size * 0.105, octaves=4, persistence=0.56, rng=rng, ridged=True), 0.0, 1.0)
        cones_b = np.clip(0.55 + 0.65 * _fbm((H, W), base_period=size * 0.22, octaves=3, persistence=0.48, rng=rng), 0.0, 1.3)
        karst_land = np.clip((karst_shelf + 15.0) / 85.0, 0.0, 1.0)
        mogote_relief = 1280.0 * (cones_a ** 1.30) * cones_b * karst_land
        karst_h = karst_shelf + mogote_relief

        ridged = _fbm((H, W), base_period=size * 0.20, octaves=4, persistence=0.50, rng=rng, ridged=True)
        h_volc = volc_cone + volc_ribs + np.clip((volc_cone + 60.0) / 500.0, 0.0, 1.0) * 230.0 * (ridged - 0.3)
        h0 = np.maximum(h_volc, karst_h)

        w_volc = 1.0 / (1.0 + np.exp(-6.0 * (h_volc - karst_h) / 180.0))
        w_karst = 1.0 - w_volc
        ocean = h0 <= 0.0
        uplift = np.where(ocean, 0.0, 22.0 * w_volc * np.exp(-((rv_w / 0.45) ** 2)) + 22.0 * w_karst * (cones_a ** 1.30) * karst_land)
        k_map = 0.125 * w_volc + 0.025 * w_karst
        talus_map = 0.38 * w_volc + 0.64 * w_karst

        h0, uplift, artist_rivs = _apply_artist_guides(
            h0, uplift, X, Y, size, rng, custom_ridges=custom_ridges, custom_rivers=custom_rivers,
        )
        ocean = h0 <= 0.0
        h = _erode_braun_willett(
            h0, uplift, ocean, k_base=k_map, m_sp=0.48, steps=32, dt=1.0,
            talus_max_slope=talus_map, diff_alpha=0.028, rng=rng,
        )
        # Preserve intact summit caldera on the western volcano & crisp residual karst towers on the eastern island
        cal_rim = 135.0 * np.exp(-(((rv - 0.088) / 0.030) ** 2)) * np.clip((h - 650.0) / 650.0, 0.0, 1.0) * w_volc
        cal_bowl = 490.0 * np.exp(-((rv / 0.072) ** 2)) * np.clip((h - 650.0) / 650.0, 0.0, 1.0) * w_volc
        h = h + cal_rim - cal_bowl + 0.42 * mogote_relief * w_karst * (~ocean)
        ocean = h <= 0.0

        fam_map = np.where(w_volc >= 0.5, _fam_id("volcanic_islands"), _fam_id("karst")).astype(np.int16)
        return _finalize_world960(h, ocean, family="volcanic_islands", family_map=fam_map, extra_rivers=artist_rivs, min_acc_cells=12.0)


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
    fam = world.family_at_cell(cy, cx, half_win=28)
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
        n_riv = len(w.rivers_world_m or [])
        print(
            f"OK {p:<19} fam={w.family:<17} | elev=[{w.h960.min():6.0f}, {w.h960.max():5.0f}] m "
            f"| slope p50={np.median(sl_deg[land]):4.2f} p95={np.percentile(sl_deg[land], 95):5.2f} deg "
            f"| sea={100*w.sea_mask.mean():4.1f}% | rivers={n_riv:2d} | {time.time()-t0:.2f}s"
        )
    # Multi-biome worlds + artist custom ridge/river authoring
    artist_ridge = [{"points_norm": np.array([[-0.2, -0.7], [0.1, -0.3], [0.4, 0.1]]), "height_m": 900.0, "width_norm": 0.12}]
    artist_river = [{"points_norm": np.array([[0.7, -0.2], [0.1, 0.05], [-0.45, 0.12], [-0.85, 0.08]]), "depth_m": 280.0, "width_m": 160.0}]
    for mp in MULTI_BIOME_PRESETS:
        t0 = time.time()
        w = build_multi_biome_world(
            mp, size=128, seed=42,
            custom_ridges=(artist_ridge if mp == "valdris_divide" else None),
            custom_rivers=(artist_river if mp == "valdris_divide" else None),
        )
        assert w.family_map is not None and w.family_map.shape == (128, 128)
        uniq_fams = [G.FAMILIES[i] for i in np.unique(w.family_map)]
        csp, cv, sk_w, sc_w, c960_win = build_g2_conditioning(w, G.DEFAULT_SCALE_META, cy=64, cx=64)
        assert csp.shape == (G.COND_SP_CH, G.WIN, G.WIN) and np.isfinite(csp).all()
        assert w.rivers_world_m and len(w.rivers_world_m) >= 3
        print(
            f"OK MULTI {mp:<19} biomes={uniq_fams} | elev=[{w.h960.min():6.0f}, {w.h960.max():5.0f}] m "
            f"| rivers={len(w.rivers_world_m):2d} | local_center_fam={w.family_at_cell(64, 64)} | {time.time()-t0:.2f}s"
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--preset", choices=PRESETS + MULTI_BIOME_PRESETS, default="alpine_spine")
    ap.add_argument("--size", type=int, default=160)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    if a.preset in MULTI_BIOME_PRESETS:
        w = build_multi_biome_world(a.preset, size=a.size, seed=a.seed)
    else:
        w = build_world(a.preset, size=a.size, seed=a.seed)
    if a.out:
        np.savez_compressed(a.out, h960=w.h960, sea_mask=w.sea_mask, lake_mask=w.lake_mask, drain_log=w.drain_log, family=w.family)
        print(f"Saved {a.out} ({w.h960.shape}, fam={w.family})")


if __name__ == "__main__":
    main()
