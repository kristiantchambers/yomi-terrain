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

try:
    import numba
    _HAS_NUMBA = True
except Exception:
    numba = None
    _HAS_NUMBA = False

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
for _p in (str(HERE), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import geometry as G  # noqa: E402
import physics as PH  # noqa: E402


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
    # ---- Coupled 10-Pillar Physical State Fields (optional, populated by physical world solvers!) ----
    lithology_cfg: PH.LithologyConfig | None = None
    hardness_960: np.ndarray | None = None      # Pillar 1: 3D structural rock hardness [0.08, 1.0]
    sediment_960: np.ndarray | None = None      # Pillar 2: SGT alluvium / fan / delta / talus thickness (m)
    regolith_960: np.ndarray | None = None      # Pillar 9: Heimsath soil/regolith + peat mantle (m)
    ice_960: np.ndarray | None = None           # Pillar 4: Glen SIA glacier equilibrium ice thickness (m)
    moraine_960: np.ndarray | None = None       # Pillar 4: Glacial terminal/lateral moraine till (m)
    sand_960: np.ndarray | None = None          # Pillar 5+7: Coastal beach/spit + aeolian erg sand (m)
    wave_power_960: np.ndarray | None = None    # Pillar 5: Snell wave-refraction coastline energy focusing
    precip_960: np.ndarray | None = None        # Pillar 9: Orographic precipitation & rain shadow
    biomass_960: np.ndarray | None = None       # Pillar 9: Equilibrium biogeomorphic vegetation density [0, 1]
    root_cohesion_960: np.ndarray | None = None # Pillar 9: Vegetation root-cohesion slope stabilization [0, 1]

    def sample_field_world_m(self, field_name: str, wx_m: float, wy_m: float, default: float = 0.0) -> float:
        """Bilinearly sample any coupled physical field (e.g. 'wave_power_960', 'precip_960') at world `(wx_m, wy_m)`."""
        arr = getattr(self, field_name, None)
        if arr is None:
            return float(default)
        H, W = arr.shape
        fx = float(np.clip(wx_m / self.dx_m - 0.5, 0.0, W - 1.0))
        fy = float(np.clip(wy_m / self.dx_m - 0.5, 0.0, H - 1.0))
        return float(ndimage.map_coordinates(arr.astype(np.float64), [[fy], [fx]], order=1, mode="nearest")[0])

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
            # Smooth C^inf exponential ridge fold over all n in (-inf, inf): crisp arêtes, zero hard-zero flat pancakes
            n = np.exp(-np.sqrt(n * n + 0.025) / 0.68)
        acc += amp * n
        norm += amp
        amp *= persistence
        per = max(5.0, per * 0.55)
    return acc / max(norm, 1e-6)


def _ridged_multifractal(shape: tuple[int, int], base_period: float, octaves: int,
                         persistence: float, rng: np.random.Generator) -> np.ndarray:
    """Hierarchical Musgrave-style C^inf ridged multifractal: sharp branching alpine arêtes & sculpted valleys."""
    acc = np.zeros(shape, dtype=np.float64)
    amp = 1.0
    norm = 0.0
    weight = np.ones(shape, dtype=np.float64)
    per = max(5.0, float(base_period))
    for oct_i in range(octaves):
        n = _smooth_noise(shape, per, rng)
        eps = 0.015 if oct_i < 2 else 0.025
        r = np.exp(-np.sqrt(n * n + eps) / 0.65)
        r_w = r * weight
        acc += amp * r_w
        norm += amp
        # Keep valley floors moderately modulated (0.50 floor) so foothills & inland valleys never flatten out
        weight = np.clip(0.50 + 0.72 * r, 0.45, 1.15)
        amp *= persistence
        per = max(4.5, per * 0.53)
    return acc / max(norm, 1e-6)


def _clean_ocean_mask(h: np.ndarray, min_comp_cells: int = 80, min_comp_frac: float = 0.03) -> tuple[np.ndarray, np.ndarray]:
    """Keep only genuine border-connected open-ocean bodies; lift isolated ponds & 1-px inland holes smoothly above 0 m."""
    h_out = np.asarray(h, dtype=np.float64).copy()
    raw_oc = h_out <= 0.0
    if not raw_oc.any():
        return h_out, raw_oc
    H, W = h_out.shape
    lbl, ncomp = ndimage.label(raw_oc)  # 4-connectivity prevents 1-px diagonal corner leaks
    if ncomp == 0:
        return h_out, raw_oc

    total_oc = int(raw_oc.sum())
    min_keep = max(int(min_comp_cells), int(min_comp_frac * total_oc))
    border_labels = set(np.unique(np.concatenate([lbl[0, :], lbl[-1, :], lbl[:, 0], lbl[:, -1]])).tolist())
    border_labels.discard(0)

    sizes = np.bincount(lbl.ravel())
    keep = np.zeros(ncomp + 1, dtype=np.bool_)
    best_bl = -1
    best_sz = -1
    for bl in border_labels:
        sz = int(sizes[bl])
        if sz > best_sz:
            best_sz = sz
            best_bl = bl
        if sz >= min_keep:
            keep[bl] = True
    if best_bl > 0:
        keep[best_bl] = True

    ocean = keep[lbl]
    bad = raw_oc & (~ocean)
    if bad.any():
        # Smoothly lift rejected isolated ponds/holes above sea level using nearby land elevation
        land_h = np.where(raw_oc, 0.0, h_out)
        land_w = (~raw_oc).astype(np.float64)
        num = ndimage.gaussian_filter(land_h, sigma=2.5, mode="nearest")
        den = np.maximum(ndimage.gaussian_filter(land_w, sigma=2.5, mode="nearest"), 1e-4)
        fill_z = np.maximum(num / den, 10.0)
        h_out = np.where(bad, np.maximum(fill_z, 8.0), h_out)
    return h_out, ocean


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


if _HAS_NUMBA:
    @numba.njit(cache=True)
    def _wb_heap_push(hz, hidx, size, z, packed_ij):
        """4-ary min-heap push (half the tree height of a binary heap, sequential L1 cache children)."""
        idx = size
        size += 1
        while idx > 0:
            p = (idx - 1) >> 2
            if z < hz[p]:
                hz[idx] = hz[p]
                hidx[idx] = hidx[p]
                idx = p
            else:
                break
        hz[idx] = z
        hidx[idx] = packed_ij
        return size

    @numba.njit(cache=True)
    def _wb_heap_pop(hz, hidx, size):
        """4-ary min-heap pop (hole-sift down, zero redundant swaps)."""
        z_out = hz[0]
        ij_out = hidx[0]
        size -= 1
        if size > 0:
            z_last = hz[size]
            ij_last = hidx[size]
            idx = 0
            while True:
                c0 = (idx << 2) + 1
                if c0 >= size:
                    break
                s = c0
                zs = hz[c0]
                c1 = c0 + 1
                if c1 < size and hz[c1] < zs:
                    s = c1
                    zs = hz[c1]
                c2 = c0 + 2
                if c2 < size and hz[c2] < zs:
                    s = c2
                    zs = hz[c2]
                c3 = c0 + 3
                if c3 < size and hz[c3] < zs:
                    s = c3
                    zs = hz[c3]
                if zs < z_last:
                    hz[idx] = zs
                    hidx[idx] = hidx[s]
                    idx = s
                else:
                    break
            hz[idx] = z_last
            hidx[idx] = ij_last
        return z_out, ij_out, size

    @numba.njit(cache=True)
    def _wb_pf_fill_only_jit(h_in, ocean_u8):
        """Exact Barnes (2014) Priority-Flood with 4-ary heap + O(1) FIFO pit queue + bit-packed coords."""
        H, W = h_in.shape
        N = H * W
        filled = h_in.copy()
        f_flat = filled.ravel()
        oc_flat = ocean_u8.ravel()
        seen = np.zeros(N, dtype=np.uint8)
        parent = np.full(N, -1, dtype=np.int32)
        hz = np.empty(N, dtype=np.float64)
        hidx = np.empty(N, dtype=np.int32)
        pit_z = np.empty(N, dtype=np.float64)
        pit_q = np.empty(N, dtype=np.int32)
        hsize = 0
        q_head = 0
        q_tail = 0

        for i in range(H):
            row = i * W
            ish = i << 16
            c0 = row
            if seen[c0] == 0:
                seen[c0] = 1
                hsize = _wb_heap_push(hz, hidx, hsize, f_flat[c0], ish)
            c1 = row + (W - 1)
            if seen[c1] == 0:
                seen[c1] = 1
                hsize = _wb_heap_push(hz, hidx, hsize, f_flat[c1], ish | (W - 1))
        bot_row = (H - 1) * W
        bot_sh = (H - 1) << 16
        for j in range(1, W - 1):
            if seen[j] == 0:
                seen[j] = 1
                hsize = _wb_heap_push(hz, hidx, hsize, f_flat[j], j)
            c1 = bot_row + j
            if seen[c1] == 0:
                seen[c1] = 1
                hsize = _wb_heap_push(hz, hidx, hsize, f_flat[c1], bot_sh | j)
        for i in range(1, H - 1):
            row = i * W
            ish = i << 16
            for j in range(1, W - 1):
                c = row + j
                if oc_flat[c] != 0 and seen[c] == 0:
                    seen[c] = 1
                    hsize = _wb_heap_push(hz, hidx, hsize, f_flat[c], ish | j)

        di_arr = np.array([-1, -1, -1, 0, 0, 1, 1, 1], dtype=np.int32)
        dj_arr = np.array([-1, 0, 1, -1, 1, -1, 0, 1], dtype=np.int32)

        order = np.empty(N, dtype=np.int32)
        o_idx = 0
        eps = 1e-4
        while hsize > 0 or q_head < q_tail:
            if q_head < q_tail and (hsize == 0 or pit_z[q_head] <= hz[0]):
                z = pit_z[q_head]
                pij = pit_q[q_head]
                q_head += 1
            else:
                z, pij, hsize = _wb_heap_pop(hz, hidx, hsize)
            i = pij >> 16
            j = pij & 0xFFFF
            cur = i * W + j
            order[o_idx] = cur
            o_idx += 1
            if 0 < i < H - 1 and 0 < j < W - 1:
                for d in range(8):
                    ni = i + di_arr[d]
                    nj = j + dj_arr[d]
                    nc = ni * W + nj
                    if seen[nc] == 0:
                        seen[nc] = 1
                        parent[nc] = cur
                        nz = f_flat[nc]
                        npij = (ni << 16) | nj
                        if nz <= z:
                            nz = z + eps
                            f_flat[nc] = nz
                            pit_z[q_tail] = nz
                            pit_q[q_tail] = npij
                            q_tail += 1
                        else:
                            hsize = _wb_heap_push(hz, hidx, hsize, nz, npij)
            else:
                for d in range(8):
                    ni = i + di_arr[d]
                    nj = j + dj_arr[d]
                    if 0 <= ni < H and 0 <= nj < W:
                        nc = ni * W + nj
                        if seen[nc] == 0:
                            seen[nc] = 1
                            parent[nc] = cur
                            nz = f_flat[nc]
                            npij = (ni << 16) | nj
                            if nz <= z:
                                nz = z + eps
                                f_flat[nc] = nz
                                pit_z[q_tail] = nz
                                pit_q[q_tail] = npij
                                q_tail += 1
                            else:
                                hsize = _wb_heap_push(hz, hidx, hsize, nz, npij)

        return filled, order, parent

    @numba.njit(cache=True)
    def _wb_pf_core_jit(h_in, ocean_u8, use_jitter, seed_u64):
        """Fast Numba Priority-Flood + O(N) Kahn pit-free fast-path + Rho8/D8 routing & accumulation."""
        H, W = h_in.shape
        N = H * W
        di_arr = np.array([-1, -1, -1, 0, 0, 1, 1, 1], dtype=np.int32)
        dj_arr = np.array([-1, 0, 1, -1, 1, -1, 0, 1], dtype=np.int32)
        dc_arr = np.array([1.41421356, 1.0, 1.41421356, 1.0, 1.0, 1.41421356, 1.0, 1.41421356], dtype=np.float64)

        # Fast-path: check if h_in is already strictly pit-free (true on most erosion & finalization calls!)
        recv = np.full(N, -1, dtype=np.int32)
        dist = np.ones(N, dtype=np.float64)
        has_pit = False
        for i in range(1, H - 1):
            row = i * W
            for j in range(1, W - 1):
                if ocean_u8[i, j] != 0:
                    continue
                zi = h_in[i, j]
                best = 0.0
                best_r = -1
                best_d = 1.0
                for d in range(8):
                    ni = i + di_arr[d]
                    nj = j + dj_arr[d]
                    dz = zi - h_in[ni, nj]
                    if dz > 0.0:
                        sl = dz / dc_arr[d]
                        if use_jitter != 0:
                            hh = (np.uint64(i) * np.uint64(0x9E3779B97F4A7C15)
                                  ^ np.uint64(j) * np.uint64(0xBF58476D1CE4E5B9)
                                  ^ (seed_u64 ^ np.uint64(d * 2654435761)))
                            hh ^= hh >> np.uint64(30)
                            hh *= np.uint64(0xBF58476D1CE4E5B9)
                            hh ^= hh >> np.uint64(27)
                            u = float(hh >> np.uint64(40)) * (1.0 / 16777216.0)
                            sl *= (0.72 + 0.56 * u)
                        if sl > best:
                            best = sl
                            best_r = ni * W + nj
                            best_d = dc_arr[d]
                if best_r < 0:
                    has_pit = True
                    break
                idx = row + j
                recv[idx] = best_r
                dist[idx] = best_d
            if has_pit:
                break

        if not has_pit:
            # O(N) Kahn topological sort & exact drainage accumulation — ZERO Priority-Flood heap needed!
            indeg = np.zeros(N, dtype=np.int32)
            for k in range(N):
                rk = recv[k]
                if rk >= 0:
                    indeg[rk] += 1
            order_desc = np.empty(N, dtype=np.int32)
            tail = 0
            for k in range(N):
                if indeg[k] == 0:
                    order_desc[tail] = k
                    tail += 1
            acc = np.ones(N, dtype=np.float64)
            head = 0
            while head < tail:
                k = order_desc[head]
                head += 1
                rk = recv[k]
                if rk >= 0:
                    acc[rk] += acc[k]
                    indeg[rk] -= 1
                    if indeg[rk] == 0:
                        order_desc[tail] = rk
                        tail += 1
            return h_in.copy(), recv, dist, acc, order_desc, np.full(N, -1, dtype=np.int32)

        # Fallback: exact 4-ary Barnes Priority-Flood for surfaces containing local depressions
        filled, order, parent = _wb_pf_fill_only_jit(h_in, ocean_u8)
        recv.fill(-1)
        dist.fill(1.0)
        for i in range(1, H - 1):
            row = i * W
            for j in range(1, W - 1):
                if ocean_u8[i, j] != 0:
                    continue
                zi = filled[i, j]
                best = 0.0
                best_r = -1
                best_d = 1.0
                for d in range(8):
                    ni = i + di_arr[d]
                    nj = j + dj_arr[d]
                    dz = zi - filled[ni, nj]
                    if dz > 0.0:
                        sl = dz / dc_arr[d]
                        if use_jitter != 0:
                            hh = (np.uint64(i) * np.uint64(0x9E3779B97F4A7C15)
                                  ^ np.uint64(j) * np.uint64(0xBF58476D1CE4E5B9)
                                  ^ (seed_u64 ^ np.uint64(d * 2654435761)))
                            hh ^= hh >> np.uint64(30)
                            hh *= np.uint64(0xBF58476D1CE4E5B9)
                            hh ^= hh >> np.uint64(27)
                            u = float(hh >> np.uint64(40)) * (1.0 / 16777216.0)
                            sl *= (0.72 + 0.56 * u)
                        if sl > best:
                            best = sl
                            best_r = ni * W + nj
                            best_d = dc_arr[d]
                idx = row + j
                recv[idx] = best_r
                dist[idx] = best_d

        acc = np.ones(N, dtype=np.float64)
        order_desc = np.empty(N, dtype=np.int32)
        for t in range(N):
            k = order[N - 1 - t]
            order_desc[t] = k
            rk = recv[k]
            if rk >= 0:
                acc[rk] += acc[k]
        return filled, recv, dist, acc, order_desc, parent

    @numba.njit(cache=True)
    def _wb_breach_depressions_jit(h_in, ocean_u8, preserve_u8, min_grad_m=0.05, max_breach_depth=260.0):
        """Exact Lindsay (2016) Least-Cost Priority-Flood Breaching + gentle floor grading.
        Carves monotonic downhill outlet notches through damming rims so ZERO unintended closed pits remain,
        while leaving cells marked in `preserve_u8` (karst, volcanic, sand_sea, glacial/fjord basins) intact."""
        H, W = h_in.shape
        N = H * W
        h = h_in.copy()
        filled, order_asc, parent = _wb_pf_fill_only_jit(h, ocean_u8)
        h_flat = h.ravel()
        f_flat = filled.ravel()
        oc_flat = ocean_u8.ravel()
        pr_flat = preserve_u8.ravel()

        # Pass 1: Least-cost breach from deepest non-preserved pit cells along Priority-Flood parent path
        path = np.empty(N, dtype=np.int32)
        n_dep = 0
        for t in range(N):
            k = order_asc[t]  # lowest-to-highest pop order
            if oc_flat[k] != 0 or pr_flat[k] != 0:
                continue
            if f_flat[k] <= h_flat[k] + 0.05:
                continue
            n_dep += 1
            z0 = h_flat[k]
            p = parent[k]
            plen = 0
            found_low = False
            while p >= 0 and plen < N - 1:
                if pr_flat[p] != 0:
                    break
                path[plen] = p
                plen += 1
                if oc_flat[p] != 0 or h_flat[p] < z0 - min_grad_m:
                    found_low = True
                    break
                if h_flat[p] - z0 > max_breach_depth:
                    break
                p = parent[p]
            if found_low and plen > 0:
                z_end = h_flat[path[plen - 1]]
                if z_end < 0.0 and oc_flat[path[plen - 1]] != 0:
                    z_end = 0.0
                # Monotonic linear notch strictly downward (h_new <= h_old: ZERO positive lift!)
                for s in range(plen - 1):
                    node = path[s]
                    if oc_flat[node] != 0 or pr_flat[node] != 0:
                        break
                    frac = float(s + 1) / float(plen)
                    z_tgt = z0 + frac * (z_end - z0)
                    if z_tgt > z0 - min_grad_m * float(s + 1):
                        z_tgt = z0 - min_grad_m * float(s + 1)
                    if z_tgt < h_flat[node]:
                        h_flat[node] = z_tgt

        if n_dep == 0:
            return h

        # Pass 2: Smoothly fill any rare sub-outlet basin bottom outside preserved provinces
        h = h_flat.reshape(H, W)
        filled2, _, _ = _wb_pf_fill_only_jit(h, ocean_u8)
        for i in range(H):
            for j in range(W):
                if ocean_u8[i, j] == 0 and preserve_u8[i, j] == 0 and filled2[i, j] > h[i, j] + 0.02:
                    h[i, j] = filled2[i, j]
        return h

    @numba.njit(cache=True)
    def _wb_bw_sweep_jit(h_flat, land_u8, order_desc, recv, coeff):
        """Downstream-to-upstream implicit Braun-Willett sweep (order_desc is highest->lowest, so reverse!).
        Respects sea-level base level (0.0 m) when draining into ocean cells so deep bathymetry never drags
        coastal land below sea level into 1-px shoreline sawteeth."""
        N = order_desc.shape[0]
        for t in range(N - 1, -1, -1):
            k = order_desc[t]
            if land_u8[k] == 0:
                continue
            rk = recv[k]
            if rk < 0:
                continue
            a = coeff[k]
            if a > 0.0:
                hr = h_flat[rk]
                if land_u8[rk] == 0 and hr < 0.0:
                    hr = 0.0
                if h_flat[k] > hr:
                    h_flat[k] = (h_flat[k] + a * hr) / (1.0 + a)


# Families whose defining landforms include genuine closed basins (dolines, calderas, glacial tarns, interdune hollows)
PIT_PRESERVE_FAMILIES = frozenset({
    "shield_lake_country", "karst", "karst_plateau",
    "volcanic_islands", "volcanic_highlands", "sand_sea",
    "glacial", "fjords",
})


def _pit_preserve_mask_from_family_map(family_map: np.ndarray) -> np.ndarray:
    pres_ids = np.array([G.FAMILIES.index(nm) for nm in PIT_PRESERVE_FAMILIES if nm in G.FAMILIES], dtype=np.int16)
    return np.isin(family_map, pres_ids)


def _breach_depressions(h: np.ndarray, ocean: np.ndarray, min_grad_m: float = 0.05,
                        max_breach_depth: float = 260.0,
                        preserve_mask: np.ndarray | None = None) -> np.ndarray:
    """Enforce monotonic downhill drainage by breaching damming rims along Priority-Flood spill paths,
    leaving cells in `preserve_mask` (if supplied) untouched."""
    h64 = np.ascontiguousarray(h, dtype=np.float64)
    oc8 = np.ascontiguousarray(ocean, dtype=np.uint8)
    pr_b = np.zeros(h64.shape, dtype=np.bool_) if preserve_mask is None else np.asarray(preserve_mask, dtype=np.bool_)
    if _HAS_NUMBA:
        pr8 = np.ascontiguousarray(pr_b, dtype=np.uint8)
        return _wb_breach_depressions_jit(h64, oc8, pr8, float(min_grad_m), float(max_breach_depth))
    filled, _, _, _, _ = _d8_route_and_fill(h64, ocean, rng=None)
    return np.where(ocean | pr_b, h64, np.maximum(h64, filled))


def _d8_route_and_fill(h: np.ndarray, ocean: np.ndarray,
                       rng: np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Priority-Flood depression filling (with ocean & boundary outlets) + Rho8/D8 receiver/distance/area.

    When `rng` is supplied, uses Fairfield & Leymarie (1991) Rho8 unbiased stochastic diagonal weighting
    so flow on planar slopes never locks into 0/90-deg parallel washboard grooves or 1-px comb teeth.
    """
    h64 = np.ascontiguousarray(h, dtype=np.float64)
    if _HAS_NUMBA:
        oc8 = np.ascontiguousarray(ocean, dtype=np.uint8)
        use_jit = 1 if rng is not None else 0
        seed_u64 = np.uint64(int(rng.integers(1, 2**62))) if rng is not None else np.uint64(0)
        filled, recv, dist, acc, order_desc, _ = _wb_pf_core_jit(h64, oc8, use_jit, seed_u64)
        return filled, recv, dist, acc, order_desc
    H, W = h64.shape
    filled = h64.copy()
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
                       strata_period_m: float = 280.0, steps: int = 4, rate: float = 0.16,
                       valley_protect: np.ndarray | None = None) -> np.ndarray:
    """Macro 960 m TVD Godunov Upwind Stratigraphic Scarp-Retreat pass: turns smooth mesa/canyon ramps
    into crisp flat-topped caprock escarpments above sloping talus aprons (protects active river valleys!)."""
    out = np.asarray(h, dtype=np.float64).copy()
    m = np.broadcast_to(np.asarray(mask, dtype=np.float64), out.shape)
    if valley_protect is not None:
        m = m * np.asarray(valley_protect, dtype=np.float64)
    per = max(float(strata_period_m), 180.0)
    for _ in range(int(steps)):
        p = np.pad(out, 1, mode="edge")
        hL, hR, hU, hD = p[1:-1, :-2], p[1:-1, 2:], p[:-2, 1:-1], p[2:, 1:-1]
        sl = np.hypot(0.5 * (hR - hL), 0.5 * (hD - hU)) / G.PLAN_DX
        gate = 1.0 / (1.0 + np.exp(-(sl - 0.065) / 0.022))
        # Lightly filtered elevation phase prevents checkerboard sign oscillation on steep scarps
        h_phase = ndimage.gaussian_filter(out, sigma=0.55, mode="nearest")
        r_rock = (0.5 + 0.5 * np.cos(2.0 * math.pi * h_phase / per)) ** 1.5
        v = float(rate) * m * gate * (0.42 - r_rock)
        v = np.clip(v, -0.18, 0.18)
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
                         rng: np.random.Generator | None = None,
                         breach_pits: bool = True,
                         cirque_strength: float | np.ndarray = 0.0) -> np.ndarray:
    """Implicit Braun-Willett (2013) stream-power fluvial erosion + Rho8 routing + isotropic 9-pt talus
    + glacial U-valley/cirque carving + periodic Priority-Flood depression breaching (zero 100 m dammed pits!)."""
    h = np.asarray(h0, dtype=np.float64).copy()
    land = ~ocean
    has_ocean = bool(ocean.any())
    H, W = h.shape
    k_map = np.broadcast_to(np.asarray(k_base, dtype=np.float64), (H, W)).ravel()
    sa_map = np.clip(np.broadcast_to(np.asarray(strata_amp, dtype=np.float64), (H, W)), 0.0, 0.42).ravel()
    has_strata = bool(float(sa_map.max()) > 0.0)
    gl_map = np.broadcast_to(np.asarray(glacial_strength, dtype=np.float64), (H, W))
    has_glacial = bool(float(gl_map.max()) > 0.0)
    cq_map = np.broadcast_to(np.asarray(cirque_strength, dtype=np.float64), (H, W))
    has_cirque = bool(float(cq_map.max()) > 0.0)
    talus_map = np.maximum(np.broadcast_to(np.asarray(talus_max_slope, dtype=np.float64), (H, W)), 0.05)
    glacial_start = max(4, steps // 2 - 2)
    glacial_end = max(steps // 2, steps - 10)
    erode_rng = rng if rng is not None else np.random.default_rng(1337)
    frac_map = (1.0 + 0.35 * _fbm((H, W), base_period=max(10.0, min(H, W) * 0.14), octaves=2, persistence=0.5, rng=erode_rng)).ravel()
    frac_map = np.clip(frac_map, 0.55, 1.55)
    if has_ocean:
        sea_dist = ndimage.distance_transform_edt(ocean)
        land_dist = ndimage.distance_transform_edt(land)
        shelf_cap = -2.5 - 57.5 * np.clip((sea_dist - 1.0) / 4.0, 0.0, 1.0)
        uplift_eff = uplift * np.clip(land_dist / 2.2, 0.20, 1.0)
    else:
        shelf_cap = np.zeros((H, W), dtype=np.float64)
        uplift_eff = uplift

    land_u8 = np.ascontiguousarray(land.ravel(), dtype=np.uint8)
    prev_acc_2d: np.ndarray | None = None
    for step in range(steps):
        # 1) Tectonic uplift on land (smoothly tapered toward shoreline)
        h[land] += uplift_eff[land] * dt

        # 2) Optional glacial U-valley & alpine cirque headwall carving (reusing prev_acc_2d -> zero extra PF calls!)
        if (has_glacial or has_cirque) and (glacial_start <= step < glacial_end) and prev_acc_2d is not None:
            if has_glacial and step >= steps // 2:
                ice_flux = np.log1p(np.maximum(prev_acc_2d - 5.0, 0.0))
                u_zone = ndimage.gaussian_filter(np.clip((ice_flux - 1.35) / 2.6, 0.0, 1.0), sigma=1.15)
                if has_ocean:
                    # Subaerial glacial troughs stay above sea level so coastal fjords never develop 1-px sawteeth!
                    elev_w = np.clip((h - 20.0) / 650.0, 0.0, 1.0)
                    h[land] = np.maximum(h[land] - (gl_map * u_zone * elev_w)[land], 2.0)
                else:
                    elev_w = np.clip((h + 160.0) / 700.0, 0.0, 1.0)
                    h[land] -= (gl_map * u_zone * elev_w)[land]
            if has_cirque:
                # Carve high-elevation scalloped glacial cirque bowls into headwater flanks (`acc` 2..20)
                h_land = h[land]
                z_lo = float(np.percentile(h_land, 52))
                z_hi = max(float(np.percentile(h_land, 94)), z_lo + 200.0)
                alt_w = np.clip((h - z_lo) / (z_hi - z_lo), 0.0, 1.0)
                # Headwater band: excludes peaks (acc == 1) and main trunk valleys (acc > 28) -> carves cirques!
                head_w = np.clip((prev_acc_2d - 1.5) / 2.5, 0.0, 1.0) * np.exp(-((np.maximum(prev_acc_2d - 6.0, 0.0)) / 14.0) ** 2)
                cirque_zone = ndimage.gaussian_filter(alt_w * head_w, sigma=0.95, mode="nearest")
                carve_cq = cq_map * cirque_zone
                if has_ocean:
                    h[land] = np.maximum(h[land] - carve_cq[land], 2.0)
                else:
                    h[land] -= carve_cq[land]

        # 3) Isotropic 9-point thermal talus relaxation (runs BEFORE fluvial sweep so talus never dams valleys!)
        if diff_alpha > 0.0 and step < steps - 2:
            lap = _laplacian_9pt(h)
            sl = _max_one_sided_slope(h, dx_m)
            excess = np.clip((sl - talus_map) / talus_map, 0.0, 2.0)
            h[land] += (diff_alpha * (0.45 + 1.6 * excess) * lap)[land]

        # 4) Periodic least-cost Priority-Flood depression breaching so glacial bowls & talus never trap rivers!
        if breach_pits and (step % 8 == 7 or ((has_glacial or has_cirque) and step == glacial_end)):
            h = _breach_depressions(h, ocean, min_grad_m=0.05)

        # 5) Symmetric stochastic D8 routing & multi-flow smoothed drainage area
        filled, recv, dist_cells, acc_cells, order = _d8_route_and_fill(h, ocean, rng=erode_rng)
        acc_2d = acc_cells.reshape(H, W)
        prev_acc_2d = acc_2d
        sig_acc = 1.0 if step < (steps // 2) else 0.70
        acc_eff = (0.50 * acc_2d + 0.50 * ndimage.gaussian_filter(acc_2d, sigma=sig_acc, mode="nearest")).ravel()

        # 6) Rock erodibility K
        h_flat = h.ravel()
        if has_strata:
            h_ref = ndimage.gaussian_filter(h, sigma=0.8, mode="nearest").ravel()
            band = 0.5 * (1.0 + np.cos(2.0 * math.pi * h_ref / max(strata_period_m, 60.0)))
            k_eff = k_map * frac_map * (1.0 - sa_map * (band ** 1.5))
        else:
            k_eff = k_map * frac_map

        # 7) Downstream-to-upstream exact implicit stream-power solve: h_i = (h_i + a*h_r) / (1 + a)
        coeff = k_eff * (acc_eff ** m_sp) * dt / dist_cells
        if _HAS_NUMBA:
            _wb_bw_sweep_jit(h_flat, land_u8, order, recv, coeff)
        else:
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
                    if not land_flat[rk] and hr < 0.0:
                        hr = 0.0
                    if h_flat[k] > hr:
                        h_flat[k] = (h_flat[k] + a * hr) / (1.0 + a)
        h = h_flat.reshape(H, W)

        # Smooth distance-tapered shelf offshore (zero Gibbs ringing across shoreline)
        if has_ocean:
            h[ocean] = np.minimum(h[ocean], shelf_cap[ocean])

    if breach_pits:
        h = _breach_depressions(h, ocean, min_grad_m=0.05)
    return h


# ---- Cross-Scale Vector River Extraction & Artist Authoring Primitives ----

def _chaikin_smooth(
    pts: np.ndarray,
    widths: np.ndarray,
    iters: int = 3,
    zs: np.ndarray | None = None,
) -> tuple:
    """Vectorized Chaikin corner-cutting subdivision (pinning endpoints!).
    Eliminates 960 m / 240 m D8 stair-steps and mathematically preserves strict monotonicity of `zs`."""
    p = np.asarray(pts, dtype=np.float64)
    w = np.asarray(widths, dtype=np.float64)
    z = np.asarray(zs, dtype=np.float64) if zs is not None else None
    for _ in range(int(iters)):
        n = len(p)
        if n < 3:
            break
        m = 2 * n
        out_p = np.empty((m, 2), dtype=np.float64)
        out_p[0] = p[0]
        out_p[1:-1:2] = 0.75 * p[:-1] + 0.25 * p[1:]
        out_p[2:-1:2] = 0.25 * p[:-1] + 0.75 * p[1:]
        out_p[-1] = p[-1]
        out_w = np.empty(m, dtype=np.float64)
        out_w[0] = w[0]
        out_w[1:-1:2] = 0.75 * w[:-1] + 0.25 * w[1:]
        out_w[2:-1:2] = 0.25 * w[:-1] + 0.75 * w[1:]
        out_w[-1] = w[-1]
        p, w = out_p, out_w
        if z is not None:
            out_z = np.empty(m, dtype=np.float64)
            out_z[0] = z[0]
            out_z[1:-1:2] = 0.75 * z[:-1] + 0.25 * z[1:]
            out_z[2:-1:2] = 0.25 * z[:-1] + 0.75 * z[1:]
            out_z[-1] = z[-1]
            z = out_z
    if zs is not None:
        return p, w, z
    return p, w


def _bilinear_sample(arr: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """Fast vectorized bilinear lookup (avoids per-call SciPy map_coordinates dispatch overhead)."""
    H, W = arr.shape
    y = np.clip(ys, 0.0, H - 1.000001)
    x = np.clip(xs, 0.0, W - 1.000001)
    y0 = y.astype(np.int32)
    x0 = x.astype(np.int32)
    y1 = np.minimum(y0 + 1, H - 1)
    x1 = np.minimum(x0 + 1, W - 1)
    fy = y - y0
    fx = x - x0
    return (
        arr[y0, x0] * ((1.0 - fy) * (1.0 - fx))
        + arr[y0, x1] * ((1.0 - fy) * fx)
        + arr[y1, x0] * (fy * (1.0 - fx))
        + arr[y1, x1] * (fy * fx)
    )


def _enforce_strict_monotonic_z(z_cand: np.ndarray, z_start: float, z_end: float) -> np.ndarray:
    """Project a river vertex elevation profile onto a strictly decreasing downstream grade (`np.diff(z) < 0`)
    pinned at `(z_start, z_end)` by running-minimum clamping + linear interpolation across any flat runs."""
    K = len(z_cand)
    if K <= 1:
        return np.asarray(z_cand, dtype=np.float64).copy()
    ze = float(z_end)
    zs = max(float(z_start), ze + max(0.05, 0.005 * (K - 1)))
    min_step = min(0.02, 0.25 * (zs - ze) / max(K - 1, 1))
    idx_rem = np.arange(K - 1, -1, -1, dtype=np.float64)
    floor = ze + min_step * idx_rem
    z_work = np.maximum(np.asarray(z_cand, dtype=np.float64), floor)
    z_work[0] = zs
    z_work[-1] = ze
    z_mon = np.minimum.accumulate(z_work)
    z_mon[-1] = ze
    # Smoothly interpolate across any flat plateaus so every step descends strictly (`z[i+1] < z[i]`)
    i = 0
    while i < K - 1:
        if z_mon[i + 1] < z_mon[i] - 1e-12:
            i += 1
            continue
        j = i + 1
        while j < K - 1 and z_mon[j] >= z_mon[i] - 1e-12:
            j += 1
        # Now z_mon[j] < z_mon[i] strictly (guaranteed since z_mon[i] >= floor[i] > ze == z_mon[-1])
        span = j - i
        dz = (z_mon[j] - z_mon[i]) / float(span)
        for s in range(1, span):
            z_mon[i + s] = z_mon[i] + dz * float(s)
        i = j
    return z_mon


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
    and export smooth world-coordinate splines directly compatible with `hybrid_hydro.pack_world_rivers`.

    Guarantees:
      - Zero dead-end mid-slope terminations (every river terminates cleanly at the ocean shoreline, map
        boundary, or snapped vertex-for-vertex onto an already-accepted downstream parent river junction)
      - Explicit per-segment `widths_m` (`K-1`) and strictly monotonic downstream per-vertex `z_m` (`K`)
        so downstream `240 m` and `30 m` stages can grade directly into the exact macro river elevation.
    """
    h64 = np.asarray(h, dtype=np.float64)
    H, W = h64.shape
    ocean = ((h64 <= 0.0) | (sea_mask > 0.5)) if sea_mask is not None else (h64 <= 0.0)
    filled, recv, _, acc_flat, _ = _d8_route_and_fill(h64, ocean, rng=None)
    acc = acc_flat.reshape(H, W)
    land = ~ocean
    is_ch = land & (acc >= float(min_acc_cells))
    if not is_ch.any():
        return []

    h_flat = h64.ravel()
    f_flat = filled.ravel()
    oc_flat = ocean.ravel()
    ch_flat = is_ch.ravel()

    # Build upstream tributary adjacency among channel cells and record every basin mouth
    up_map: dict[int, list[int]] = {}
    mouths: list[tuple[int, int]] = []  # (mouth_cell, ocean_cell_or_-1)
    for k in np.flatnonzero(ch_flat).tolist():
        rk = int(recv[k])
        if rk >= 0 and ch_flat[rk]:
            up_map.setdefault(rk, []).append(k)
        else:
            oc_rk = rk if (rk >= 0 and oc_flat[rk]) else -1
            mouths.append((k, oc_rk))

    ox_m, oy_m = float(origin_m[0]), float(origin_m[1])
    cell_km2 = (float(dx_m) / 1000.0) ** 2
    # Precompute terrain gradient ONCE (not per river!)
    gy_h, gx_h = np.gradient(h64)

    visited = np.zeros(H * W, dtype=np.bool_)
    rivers: list[dict] = []

    # Max-heap (using negative own discharge) guarantees topologically closed extraction:
    # tributaries are only enqueued AFTER their parent river has been accepted into `rivers`!
    # Tuple: (-own_acc, seq_tiebreak, start_k, parent_rv_idx, tail_k)
    heap: list[tuple[float, int, int, int, int]] = []
    seq = 0
    for m, oc_rk in mouths:
        heapq.heappush(heap, (-float(acc_flat[m]), seq, m, -1, oc_rk))
        seq += 1

    while heap and len(rivers) < int(max_rivers):
        _, _, start_k, parent_rv_idx, tail_k = heapq.heappop(heap)
        if visited[start_k]:
            continue

        # Trace mainstem upstream from `start_k` along largest unvisited contributing area
        raw_path: list[int] = []
        cur = start_k
        while cur >= 0 and not visited[cur]:
            visited[cur] = True
            raw_path.append(cur)
            ups = [u for u in up_map.get(cur, ()) if not visited[u]]
            if not ups:
                break
            if len(ups) > 1:
                ups.sort(key=lambda idx: float(acc_flat[idx]), reverse=True)
            cur = ups[0]

        has_extra_tail = (parent_rv_idx >= 0) or (tail_k >= 0)
        if len(raw_path) + (1 if has_extra_tail else 0) < 5:
            continue

        # Reverse so polyline runs strictly headwater -> mouth/junction
        raw_path.reverse()
        n_core = len(raw_path)
        n_pts = n_core + (1 if has_extra_tail else 0)
        idx_arr = np.asarray(raw_path, dtype=np.int32)
        yi_arr = idx_arr // W
        xi_arr = idx_arr - yi_arr * W

        pts = np.empty((n_pts, 2), dtype=np.float64)
        ws = np.empty(n_pts, dtype=np.float64)
        zs_raw = np.empty(n_pts, dtype=np.float64)

        pts[:n_core, 0] = ox_m + (xi_arr + 0.5) * dx_m
        pts[:n_core, 1] = oy_m + (yi_arr + 0.5) * dx_m
        area_km2 = np.maximum(acc_flat[idx_arr] * cell_km2, 1.0)
        ws[:n_core] = np.clip(18.0 * (area_km2 ** 0.36), 55.0, 380.0)
        # Prefer actual incised valley floor (<= filled) along raw D8 nodes
        zs_raw[:n_core] = np.minimum(h_flat[idx_arr], f_flat[idx_arr])

        if parent_rv_idx >= 0:
            # Snap tributary tail vertex-for-vertex onto exact accepted parent river junction (zero gap / zero jump!)
            parent_rv = rivers[parent_rv_idx]
            p_pts = parent_rv["points_world_m"]
            p_zs = parent_rv["z_m"]
            ty, tx = divmod(tail_k, W)
            tx_m = ox_m + (tx + 0.5) * dx_m
            ty_m = oy_m + (ty + 0.5) * dx_m
            d2 = (p_pts[:, 0] - tx_m) ** 2 + (p_pts[:, 1] - ty_m) ** 2
            j_idx = int(np.argmin(d2))
            pts[-1] = p_pts[j_idx]
            ws[-1] = ws[n_core - 1]
            zs_raw[-1] = float(p_zs[j_idx])
        elif tail_k >= 0:
            # Ocean mouth: interpolate exact h == 0.0 shoreline crossing between last land cell and ocean cell
            oy_t, ox_t = divmod(tail_k, W)
            h_land = float(h_flat[raw_path[-1]])
            h_sea = float(h_flat[tail_k])
            t_sh = float(np.clip(h_land / max(h_land - h_sea, 1e-3), 0.20, 0.95)) if h_land > 0.0 else 0.5
            pts[-1, 0] = pts[n_core - 1, 0] + t_sh * ((ox_m + (ox_t + 0.5) * dx_m) - pts[n_core - 1, 0])
            pts[-1, 1] = pts[n_core - 1, 1] + t_sh * ((oy_m + (oy_t + 0.5) * dx_m) - pts[n_core - 1, 1])
            ws[-1] = ws[n_core - 1] * 1.15
            zs_raw[-1] = 0.0

        # Ensure raw discrete elevation profile descends monotonically to its exact mouth/junction elevation
        z_end = float(zs_raw[-1])
        z_start = max(float(zs_raw[0]), z_end + max(0.25, 0.05 * (n_pts - 1)))
        zs_raw_mon = _enforce_strict_monotonic_z(zs_raw, z_start, z_end)

        # Vectorized Chaikin corner-cutting (preserves exact endpoints & strict monotonicity of `z_ch`!)
        pts_s, ws_s, z_ch = _chaikin_smooth(pts, ws, iters=smooth_iters, zs=zs_raw_mon)

        # Vectorized downhill-only valley snapping for interior vertices (hugs canyon thalweg, never climbs banks!)
        if len(pts_s) > 2:
            p_init = pts_s[1:-1].copy()
            p_cur = p_init.copy()
            inv_dx = 1.0 / dx_m
            max_disp = 0.45 * dx_m
            cx = np.clip((p_cur[:, 0] - ox_m) * inv_dx - 0.5, 0.0, W - 1.0)
            cy = np.clip((p_cur[:, 1] - oy_m) * inv_dx - 0.5, 0.0, H - 1.0)
            z_cur = _bilinear_sample(h64, cy, cx)
            for _ in range(3):
                vx = _bilinear_sample(gx_h, cy, cx)
                vy = _bilinear_sample(gy_h, cy, cx)
                vm = np.hypot(vx, vy)
                valid = vm > 1.5
                if not valid.any():
                    break
                step_m = np.where(valid, np.minimum(0.18, 0.22 * (vm / (vm + 35.0))) * dx_m, 0.0)
                nx = p_cur[:, 0] - np.where(valid, (vx / np.maximum(vm, 1e-6)) * step_m, 0.0)
                ny = p_cur[:, 1] - np.where(valid, (vy / np.maximum(vm, 1e-6)) * step_m, 0.0)
                # Clamp total lateral excursion from smooth Chaikin spline
                ddx = nx - p_init[:, 0]
                ddy = ny - p_init[:, 1]
                dd = np.hypot(ddx, ddy)
                shrink = np.minimum(1.0, max_disp / np.maximum(dd, 1e-6))
                nx = p_init[:, 0] + ddx * shrink
                ny = p_init[:, 1] + ddy * shrink
                ncx = np.clip((nx - ox_m) * inv_dx - 0.5, 0.0, W - 1.0)
                ncy = np.clip((ny - oy_m) * inv_dx - 0.5, 0.0, H - 1.0)
                z_new = _bilinear_sample(h64, ncy, ncx)
                accept = valid & (z_new < z_cur - 0.02)
                if not accept.any():
                    break
                p_cur[accept, 0] = nx[accept]
                p_cur[accept, 1] = ny[accept]
                cx[accept] = ncx[accept]
                cy[accept] = ncy[accept]
                z_cur[accept] = z_new[accept]
            pts_s[1:-1] = p_cur

        # Sample snapped terrain elevation and project onto strictly monotonic downstream `z_m`
        cx_all = np.clip((pts_s[:, 0] - ox_m) / dx_m - 0.5, 0.0, W - 1.0)
        cy_all = np.clip((pts_s[:, 1] - oy_m) / dx_m - 0.5, 0.0, H - 1.0)
        z_surf = _bilinear_sample(h64, cy_all, cx_all)
        z_cand = np.minimum(z_surf, z_ch)
        z_cand[0] = z_ch[0]
        z_cand[-1] = z_ch[-1]
        z_m = _enforce_strict_monotonic_z(z_cand, float(z_ch[0]), float(z_ch[-1]))

        seg_w = 0.5 * (ws_s[:-1] + ws_s[1:])
        rv_idx = len(rivers)
        rivers.append({
            "points_world_m": pts_s.astype(np.float64),
            "widths_m": seg_w.astype(np.float64),
            "z_m": z_m.astype(np.float64),
            "width_m": float(np.median(seg_w)),
            "max_area_km2": float(acc_flat[start_k] * cell_km2),
        })

        # Enqueue all unvisited tributaries entering this newly accepted river!
        for node in raw_path:
            for u in up_map.get(node, ()):
                if not visited[u]:
                    heapq.heappush(heap, (-float(acc_flat[u]), seq, u, rv_idx, node))
                    seq += 1

    return rivers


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
            land_mask = h > 0.0
            h = np.where(land_mask, np.maximum(h - carve, 4.0), h)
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
    "yomi_prime",
)


def build_world(preset: str = "alpine_spine", size: int = 160, seed: int = 42) -> World960:
    """Synthesize a clean, physically eroded 960 m world tile (`size x size`, e.g. 160 -> 153.6 km)."""
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset {preset!r}; choose from {PRESETS}")
    rng = np.random.default_rng(int(seed))
    H = W = int(size)
    Y, X = np.meshgrid(np.linspace(-1.0, 1.0, H), np.linspace(-1.0, 1.0, W), indexing="ij")

    if preset == "alpine_spine":
        # Sharp hierarchical alpine massif: cusped tectonic spine + transverse spurs + Musgrave arêtes + glacial cirques
        ang = rng.uniform(-0.45, 0.45)
        u_rot = X * math.cos(ang) + Y * math.sin(ang)
        v_rot = -X * math.sin(ang) + Y * math.cos(ang)
        uw = _domain_warp(u_rot, amp_px=size * 0.08, period_px=size * 0.30, rng=rng)
        vw = _domain_warp(v_rot, amp_px=size * 0.08, period_px=size * 0.30, rng=rng)
        d_main = np.abs(uw - 0.16 * np.sin(2.4 * vw) - 0.06 * np.cos(4.1 * vw))
        spine_main = np.exp(-np.sqrt(d_main * d_main + 0.0025) / 0.36)
        d_sp1 = np.abs((vw + 0.28) - 0.55 * uw)
        d_sp2 = np.abs((vw - 0.32) + 0.52 * uw)
        spurs = 0.74 * np.maximum(
            np.exp(-np.sqrt(d_sp1 * d_sp1 + 0.003) / 0.26) * np.exp(-((uw - 0.18) / 0.52) ** 2),
            np.exp(-np.sqrt(d_sp2 * d_sp2 + 0.003) / 0.26) * np.exp(-((uw + 0.16) / 0.52) ** 2),
        )
        envelope = np.maximum(spine_main, spurs)
        aretes = _ridged_multifractal((H, W), base_period=size * 0.22, octaves=4, persistence=0.54, rng=rng)
        aretes_fine = _ridged_multifractal((H, W), base_period=size * 0.11, octaves=3, persistence=0.52, rng=rng)
        ridge_net = 0.68 * aretes + 0.32 * aretes_fine
        h0 = 360.0 + 2750.0 * (0.18 + 0.82 * envelope) * (0.24 + 0.86 * ridge_net)
        uplift = 40.0 * (0.20 + 0.80 * envelope) * (0.30 + 0.85 * ridge_net) + 3.0
        ocean = np.zeros((H, W), dtype=np.bool_)
        h = _erode_braun_willett(
            h0, uplift, ocean, k_base=0.135, m_sp=0.49, steps=44, dt=1.0,
            talus_max_slope=0.52, diff_alpha=0.022, glacial_strength=13.0,
            cirque_strength=11.0, rng=rng,
        )
        family = "glacial"

    elif preset == "canyon_plateau":
        # Uplifted Colorado-style horizontal sedimentary plateau incised by a warped dendritic canyon network
        plat = 2100.0 + 70.0 * _fbm((H, W), base_period=size * 0.52, octaves=3, persistence=0.40, rng=rng)
        seed_micro = 18.0 * _fbm((H, W), base_period=size * 0.14, octaves=3, persistence=0.48, rng=rng)
        # Gentle regional tilt + slight inward drainage bowl toward the central canyon trunk (prevents border comb-teeth!)
        Xw = _domain_warp(X, amp_px=size * 0.09, period_px=size * 0.26, rng=rng)
        Yw = _domain_warp(Y, amp_px=size * 0.09, period_px=size * 0.26, rng=rng)
        canyon_cx = 0.15 * np.sin(2.8 * Yw)
        tilt = 140.0 * Y + 125.0 * np.abs(Xw - canyon_cx)
        trunk = -920.0 * np.exp(-(((Xw - canyon_cx) / 0.095) ** 2))
        t1 = -560.0 * np.exp(-(((Yw + 0.34 - 0.45 * Xw) / 0.075) ** 2)) * np.clip((Xw + 0.10) * 3.0, 0.0, 1.0)
        t2 = -500.0 * np.exp(-(((Yw - 0.30 + 0.52 * Xw) / 0.075) ** 2)) * np.clip((-Xw + 0.15) * 3.0, 0.0, 1.0)
        t3 = -410.0 * np.exp(-(((Yw - 0.05 - 0.72 * Xw) / 0.065) ** 2)) * np.clip((Xw - 0.05) * 3.5, 0.0, 1.0)
        t4 = -360.0 * np.exp(-(((Yw + 0.12 + 0.65 * Xw) / 0.065) ** 2)) * np.clip((-Xw - 0.02) * 3.5, 0.0, 1.0)
        incision = np.minimum.reduce([trunk, t1, t2, t3, t4])
        h0 = plat + tilt + seed_micro + incision
        ocean = np.zeros((H, W), dtype=np.bool_)
        in_canyon = np.clip(-incision / 300.0, 0.0, 1.0)
        # Uplift the plateau rim HIGHER than the canyon floor so the canyon naturally incises instead of damming!
        uplift = 14.0 * (1.0 - 0.72 * in_canyon) + 2.0
        uplift[-2:, :] = 0.0
        uplift[:2, :] = 0.0
        h = _erode_braun_willett(
            h0, uplift, ocean, k_base=0.092, m_sp=0.50, steps=40, dt=1.0,
            strata_amp=0.34, strata_period_m=280.0, talus_max_slope=0.45, diff_alpha=0.040,
            rng=rng, breach_pits=True,
        )
        # Restrict plateau-top smoothing strictly to flat upland divides (acc < 3) so canyon gorges never dam!
        _, _, _, acc_c, _ = _d8_route_and_fill(h, ocean)
        sl = _max_one_sided_slope(h, G.PLAN_DX)
        rim_w = (1.0 / (1.0 + np.exp((sl - 0.055) / 0.018))) * (acc_c.reshape(H, W) < 3.5)
        h_sm = ndimage.gaussian_filter(h, sigma=0.9, mode="nearest")
        h = (1.0 - 0.55 * rim_w) * h + (0.55 * rim_w) * h_sm
        h = _breach_depressions(h, ocean, min_grad_m=0.05)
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
        # Glaciated Norwegian western coast with deep branching C^inf SDF drowned fjords (zero sawteeth, zero flat inland!)
        Xw = _domain_warp(X, amp_px=size * 0.06, period_px=size * 0.28, rng=rng)
        Yw = _domain_warp(Y, amp_px=size * 0.06, period_px=size * 0.28, rng=rng)
        coast_line = -0.28 + 0.09 * np.sin(2.5 * Yw + rng.uniform(0, 6.28))
        inland = Xw - coast_line
        ridged = (
            0.72 * _ridged_multifractal((H, W), base_period=size * 0.22, octaves=4, persistence=0.54, rng=rng)
            + 0.28 * _fbm((H, W), base_period=size * 0.13, octaves=3, persistence=0.50, rng=rng, ridged=True)
        )
        # Three deep sinuous narrow-medium glacial fjord trunks penetrating 50-65% inland + branching side arms
        fj_cut = np.zeros((H, W), dtype=np.float64)
        for fy, slope_ang, depth_c, half_w, reach in (
            (-0.48, 0.34, 0.72, 0.046, 0.85),
            (0.02, -0.30, 0.82, 0.052, 0.92),
            (0.50, 0.26, 0.70, 0.045, 0.82),
        ):
            wiggle = fy + slope_ang * (Xw + 0.28) + 0.055 * np.sin(4.2 * Xw + rng.uniform(0, 6.28))
            taper_w = half_w * (0.68 + 0.32 * np.clip((reach - inland) / reach, 0.0, 1.0))
            trough = np.exp(-(((Yw - wiggle) / taper_w) ** 2)) * np.clip((reach - inland) / 0.38, 0.0, 1.0)
            fj_cut = np.maximum(fj_cut, depth_c * trough)
        # Branching tributary fjord arms at realistic 35-45 deg angles
        arm1 = 0.62 * np.exp(-((((Yw + 0.22) + 0.65 * (Xw - 0.08)) / 0.036) ** 2)) * np.clip((0.68 - inland) / 0.30, 0.0, 1.0) * np.clip((Xw + 0.14) * 5.0, 0.0, 1.0)
        arm2 = 0.58 * np.exp(-((((Yw - 0.26) - 0.60 * (Xw - 0.05)) / 0.036) ** 2)) * np.clip((0.66 - inland) / 0.30, 0.0, 1.0) * np.clip((Xw + 0.14) * 5.0, 0.0, 1.0)
        arm3 = 0.54 * np.exp(-((((Yw + 0.06) - 0.58 * (Xw - 0.12)) / 0.034) ** 2)) * np.clip((0.62 - inland) / 0.28, 0.0, 1.0) * np.clip((Xw + 0.05) * 5.0, 0.0, 1.0)
        fj_cut = np.maximum.reduce([fj_cut, arm1, arm2, arm3])
        # Gentle SDF smoothing (sigma=0.90) keeps crisp curving fjords & zero 1-px coastal sawteeth
        coast_sdf = ndimage.gaussian_filter(inland - fj_cut, sigma=0.90, mode="nearest")
        # Smooth asymptotic rise + inland mountain ramp (ZERO hard flat plateau ceiling!)
        pos_sdf = np.maximum(coast_sdf, 0.0)
        coast_rise = (1.0 - np.exp(-pos_sdf / 0.18)) + 0.28 * pos_sdf
        h_land = 18.0 + 1850.0 * coast_rise * (0.34 + 0.90 * ridged)
        h_sea = -3.0 - 245.0 * (np.clip(-coast_sdf / 0.52, 0.0, 1.0) ** 0.85)
        h0 = np.where(coast_sdf <= 0.0, h_sea, h_land)
        h0, ocean = _clean_ocean_mask(h0)
        uplift = np.where(ocean, 0.0, 32.0 * (0.38 + 0.78 * ridged))
        h = _erode_braun_willett(
            h0, uplift, ocean, k_base=0.125, m_sp=0.48, steps=38, dt=1.0,
            talus_max_slope=0.48, diff_alpha=0.028, glacial_strength=16.0,
            cirque_strength=7.5, rng=rng,
        )
        h, ocean = _clean_ocean_mask(h)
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
        h0, ocean = _clean_ocean_mask(h0)
        uplift = np.where(ocean, 0.0, 24.0 * np.exp(-((r1_w / 0.44) ** 2)) + 9.0 * np.exp(-((r2 / 0.32) ** 2)))
        h = _erode_braun_willett(
            h0, uplift, ocean, k_base=0.13, m_sp=0.48, steps=36, dt=1.0,
            talus_max_slope=0.38, diff_alpha=0.035, rng=rng,
        )
        # Clear circular volcanic caldera rim lip + bowl centered on true eroded volcanic summit
        pk_y, pk_x = np.unravel_index(int(np.argmax(h)), (H, W))
        r_pk = np.hypot((X - X[pk_y, pk_x]) * 1.25, (Y - Y[pk_y, pk_x]) * 1.25)
        h_pk = float(h[pk_y, pk_x])
        cal_gate = np.clip((h - 650.0) / 600.0, 0.0, 1.0)
        # Truncate sharp summit tip gently so the 360-deg circular caldera rim reads cleanly at 960 m
        rim_z = h_pk - 220.0
        trunc_w = np.exp(-((r_pk / 0.125) ** 4)) * cal_gate
        h = (1.0 - trunc_w) * h + trunc_w * np.minimum(h, rim_z)
        caldera_rim = 185.0 * np.exp(-(((r_pk - 0.118) / 0.028) ** 2)) * cal_gate
        caldera_bowl = 480.0 * np.exp(-((r_pk / 0.088) ** 2.4)) * cal_gate
        h = h + caldera_rim - caldera_bowl
        h, ocean = _clean_ocean_mask(h)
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

    # Enforce monotonic zero-pit drainage outside pit-preserving biomes (karst, volcanic, sand_sea, glacial/fjords)
    allow_lakes = family in ("shield_lake_country",)
    preserve_pits = allow_lakes or (family in PIT_PRESERVE_FAMILIES)
    if not preserve_pits:
        h = _breach_depressions(h, ocean, min_grad_m=0.05)

    # Compute final clean D8 drainage (natural basin lakes only for shield_lake_country — zero accidental paint blobs)
    filled, _, _, acc_cells, _ = _d8_route_and_fill(h, ocean)
    dep_m = filled - h
    sl_fin = _max_one_sided_slope(h, G.PLAN_DX)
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
    if not allow_lakes:
        if family_map is not None:
            pres_mask = _pit_preserve_mask_from_family_map(family_map)
            if not bool(pres_mask.all()):
                h = _breach_depressions(h, ocean, min_grad_m=0.05, preserve_mask=pres_mask)
        elif family not in PIT_PRESERVE_FAMILIES:
            h = _breach_depressions(h, ocean, min_grad_m=0.05)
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
        # Clip artist river splines cleanly at the ocean shoreline & attach strictly monotonic reference `z_m`
        clipped = []
        h64_f = h_final.astype(np.float64)
        for rv in extra_rivers:
            pts = np.asarray(rv["points_world_m"], dtype=np.float64)
            ws = np.asarray(rv.get("widths_m", np.full(max(len(pts) - 1, 1), rv.get("width_m", 120.0))), dtype=np.float64)
            keep_pts = []
            keep_w = []
            hit_sea = False
            for idx_p, pt in enumerate(pts):
                xi = int(np.clip(pt[0] / G.PLAN_DX, 0, W - 1))
                yi = int(np.clip(pt[1] / G.PLAN_DX, 0, H - 1))
                if (sea_mask[yi, xi] > 0.55 or h64_f[yi, xi] <= 0.0) and len(keep_pts) >= 2:
                    keep_pts.append(pt)  # land one vertex cleanly at the mouth, then stop
                    hit_sea = True
                    break
                if sea_mask[yi, xi] <= 0.55 and h64_f[yi, xi] > 0.0:
                    keep_pts.append(pt)
                    if idx_p < len(ws):
                        keep_w.append(ws[idx_p])
            if len(keep_pts) >= 2:
                kp = np.asarray(keep_pts, dtype=np.float64)
                kw = np.asarray(keep_w[:len(kp) - 1] if len(keep_w) >= len(kp) - 1 else np.full(len(kp) - 1, rv.get("width_m", 120.0)), dtype=np.float64)
                cx_a = np.clip(kp[:, 0] / G.PLAN_DX - 0.5, 0.0, W - 1.0)
                cy_a = np.clip(kp[:, 1] / G.PLAN_DX - 0.5, 0.0, H - 1.0)
                zs_a = ndimage.map_coordinates(h64_f, [cy_a, cx_a], order=1, mode="nearest")
                ze_a = 0.0 if hit_sea else float(min(zs_a[-1], zs_a[0] - 0.25))
                zm_a = _enforce_strict_monotonic_z(zs_a, float(max(zs_a[0], ze_a + 0.5)), ze_a)
                clipped.append({**rv, "points_world_m": kp, "widths_m": kw, "z_m": zm_a})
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
    Xw = _domain_warp(X, amp_px=size * 0.075, period_px=size * 0.28, rng=rng)
    Yw = _domain_warp(Y, amp_px=size * 0.075, period_px=size * 0.28, rng=rng)

    def _fam_id(name: str) -> int:
        return G.FAMILIES.index(G.norm_family(name))

    if preset == "valdris_divide":
        # Continuous E->W continental transect:
        #   East (Xw > 0.34): Glacial Alpine Spine (up to ~3,200 m)
        #   Center (-0.12 <= Xw <= 0.34): Uplifted Sandstone Caprock Canyon Plateau (~1,350 m)
        #   West-Center (-0.54 <= Xw < -0.12): Broad Alluvial River Plains (~220-450 m)
        #   Far West (Xw < -0.54): Glaciated Coastal Fjords plunging into Western Sea (h <= 0 m)
        w_alp = 1.0 / (1.0 + np.exp(-9.0 * (Xw - 0.36)))
        w_sea_coast = 1.0 / (1.0 + np.exp(9.5 * (Xw + 0.54)))
        w_plat = (1.0 / (1.0 + np.exp(-9.0 * (Xw + 0.14)))) * (1.0 - w_alp)
        w_plain = np.clip(1.0 - w_alp - w_plat - w_sea_coast, 0.0, 1.0)

        ridged = _ridged_multifractal((H, W), base_period=size * 0.20, octaves=4, persistence=0.53, rng=rng)
        broad = _fbm((H, W), base_period=size * 0.38, octaves=3, persistence=0.45, rng=rng)
        butte_tex = _fbm((H, W), base_period=size * 0.13, octaves=3, persistence=0.50, rng=rng, ridged=True)

        # Continental grand river cutting straight from the Alpine Divide -> Sandstone Gorge -> Alluvial Plain -> Fjord!
        river_y = 0.07 * np.sin(2.5 * Xw + 0.4) - 0.10 * Xw
        grand_riv = np.exp(-(((Yw - river_y) / 0.078) ** 2))
        trib_y = -0.36 + 0.36 * Xw + 0.07 * np.sin(3.2 * Xw)
        trib_n = np.exp(-(((Yw - trib_y) / 0.062) ** 2)) * np.clip((Xw + 0.42) * 2.6, 0.0, 1.0)

        # Smooth SDF glacial fjord coastline anchored cleanly to western border (zero isolated top-border ponds or sawteeth!)
        border_taper = np.clip((np.abs(Y) - 0.68) / 0.32, 0.0, 1.0) ** 2
        coast_line = -0.68 + 0.08 * np.sin(2.5 * Yw + 0.5) - 0.16 * border_taper
        inland = Xw - coast_line

        # Deep, sinuous branching glacial fjord bays aligned with the continental grand river mouth + N/S flank fjords
        fj_mouth = 0.62 * np.exp(-(((Yw - river_y) / 0.048) ** 2)) * np.clip((0.72 - inland) / 0.36, 0.0, 1.0)
        fj_arm1 = 0.44 * np.exp(-((((Yw - river_y) + 0.56 * (Xw + 0.44)) / 0.036) ** 2)) * np.clip((0.55 - inland) / 0.28, 0.0, 1.0) * np.clip((Xw + 0.62) * 4.5, 0.0, 1.0)
        fj_arm2 = 0.38 * np.exp(-((((Yw - river_y) - 0.52 * (Xw + 0.40)) / 0.034) ** 2)) * np.clip((0.50 - inland) / 0.26, 0.0, 1.0) * np.clip((Xw + 0.58) * 4.5, 0.0, 1.0)
        fj_north = 0.50 * np.exp(-(((Yw + 0.44 - 0.26 * (Xw + 0.58)) / 0.042) ** 2)) * np.clip((0.58 - inland) / 0.30, 0.0, 1.0) * (1.0 - border_taper)
        fj_south = 0.52 * np.exp(-(((Yw - 0.52 + 0.26 * (Xw + 0.58)) / 0.044) ** 2)) * np.clip((0.60 - inland) / 0.30, 0.0, 1.0) * (1.0 - border_taper)
        fj_cut = np.maximum.reduce([fj_mouth, fj_arm1, fj_arm2, fj_north, fj_south])
        coast_sdf = ndimage.gaussian_filter(inland - fj_cut, sigma=0.88, mode="nearest")

        # Continuous shelf bathymetry (-3 m .. -225 m) and steep glaciated land rising cleanly above sea level
        h_sea = -3.0 - 220.0 * (np.clip(-coast_sdf / 0.42, 0.0, 1.0) ** 0.85)
        pos_sdf = np.maximum(coast_sdf, 0.0)
        coast_ramp = 1.0 - np.exp(-pos_sdf / 0.11)

        h_alp = 720.0 + 2500.0 * (0.30 + 0.78 * ridged) + 160.0 * broad
        h_plat = 1280.0 + 260.0 * (1.0 / (1.0 + np.exp(-8.0 * (butte_tex - 0.42)))) + 75.0 * broad
        h_plain = 210.0 + 220.0 * np.clip((Xw + 0.58) / 0.55, 0.0, 1.0) + 65.0 * broad
        h_fjord = 18.0 + 1150.0 * ((1.0 - np.exp(-pos_sdf / 0.16)) + 0.22 * pos_sdf) * (0.38 + 0.85 * ridged)

        w_sum = np.maximum(w_alp + w_plat + w_plain + w_sea_coast, 1e-6)
        h_land = (w_alp * h_alp + w_plat * h_plat + w_plain * h_plain + w_sea_coast * h_fjord) / w_sum
        # Taper land gently toward the smooth fjord shoreline while pre-incising the grand river corridor
        h_land = h_land * (0.06 + 0.94 * coast_ramp)
        riv_depth = 680.0 * w_plat + 460.0 * w_alp + 95.0 * w_plain + 160.0 * w_sea_coast
        h_land = np.maximum(h_land - riv_depth * np.maximum(grand_riv, 0.65 * trib_n), 8.0)

        h0 = np.where(coast_sdf <= 0.0, h_sea, h_land)
        h0, ocean = _clean_ocean_mask(h0)
        uplift = np.where(
            ocean, 0.0,
            (34.0 * w_alp * (0.38 + 0.72 * ridged) + 9.0 * w_plat + 4.5 * w_plain + 18.0 * w_sea_coast * (0.45 + 0.65 * ridged)),
        )
        k_map = (0.120 * w_alp + 0.068 * w_plat + 0.135 * w_plain + 0.120 * w_sea_coast) / w_sum
        strata_map = (0.08 * w_alp + 0.38 * w_plat + 0.04 * w_plain + 0.06 * w_sea_coast) / w_sum
        talus_map = (0.48 * w_alp + 0.48 * w_plat + 0.16 * w_plain + 0.44 * w_sea_coast) / w_sum
        glacial_map = 12.0 * w_alp + 14.0 * w_sea_coast
        cirque_map = 8.0 * w_alp

        h0, uplift, artist_rivs = _apply_artist_guides(
            h0, uplift, X, Y, size, rng, custom_ridges=custom_ridges, custom_rivers=custom_rivers,
        )
        h0, ocean = _clean_ocean_mask(h0)
        h = _erode_braun_willett(
            h0, uplift, ocean, k_base=k_map, m_sp=0.48, steps=40, dt=1.0,
            strata_amp=strata_map, strata_period_m=220.0, talus_max_slope=talus_map,
            diff_alpha=0.036, glacial_strength=glacial_map, cirque_strength=cirque_map, rng=rng,
        )
        # Crisp 960 m TVD Godunov stratigraphic scarp rims on sandstone plateau (smoothly masked outside active rivers!)
        _, _, _, acc_v, _ = _d8_route_and_fill(h, ocean)
        val_prot = np.clip((4.5 - acc_v.reshape(H, W)) / 2.5, 0.0, 1.0)
        h = _eikonal_scarp_960(h, mask=w_plat, strata_period_m=280.0, steps=4, rate=0.16, valley_protect=val_prot)
        sl = _max_one_sided_slope(h, G.PLAN_DX)
        cap_w = w_plat * val_prot * (1.0 / (1.0 + np.exp((sl - 0.055) / 0.018)))
        h = (1.0 - 0.55 * cap_w) * h + (0.55 * cap_w) * ndimage.gaussian_filter(h, sigma=0.9, mode="nearest")
        h, ocean = _clean_ocean_mask(h)
        h = _breach_depressions(h, ocean, min_grad_m=0.05)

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

        # Winding sinuous desert river draining N -> S from table mesas through pillar canyons & badlands scarp!
        rx = -0.16 * Yw + 0.25 * np.sin(4.1 * Yw + 0.55) + 0.06 * np.cos(7.5 * Yw)
        gorge = -600.0 * np.exp(-(((Xw - rx) / 0.078) ** 2))
        trib = -360.0 * np.exp(-(((Yw + 0.06 - 0.52 * Xw) / 0.068) ** 2)) * np.clip((Xw - rx + 0.06) * 3.0, 0.0, 1.0)

        h_tab = 1720.0 + 660.0 * mesa_step + 260.0 * spire_step + 65.0 * broad
        h_pil = 1340.0 + 540.0 * mesa_step + 310.0 * spire_step + 55.0 * broad
        h_bad = 820.0 + 260.0 * (1.0 / (1.0 + np.exp(7.5 * (Yw - 0.52)))) + 230.0 * bad_rills * np.exp(-(((Yw - 0.46) / 0.28) ** 2))

        incision_r = np.minimum(gorge, trib)
        # Regional southward tilt + full canyon incision through the badlands scarp prevents damming & straight breach chutes!
        h0 = (w_tab * h_tab + w_pil * h_pil + w_bad * h_bad) / w_sum + 85.0 * Xw - 135.0 * Yw + incision_r * (0.58 + 0.42 * (1.0 - 0.35 * w_bad))
        ocean = np.zeros((H, W), dtype=np.bool_)
        in_canyon_r = np.clip(-incision_r / 280.0, 0.0, 1.0)
        # Uplift mesas/badlands benches higher than the active canyon floor so the river meanders organically to the southern exit
        uplift = (5.5 * w_tab * mesa_step + 8.5 * w_pil * mesa_step + 9.0 * w_bad) * (1.0 - 0.72 * in_canyon_r) + 1.5
        uplift[-2:, :] = 0.0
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
        _, _, _, acc_r, _ = _d8_route_and_fill(h, ocean)
        val_prot_r = np.clip((4.5 - acc_r.reshape(H, W)) / 2.5, 0.0, 1.0)
        h = _eikonal_scarp_960(h, mask=(w_tab + 0.85 * w_pil), strata_period_m=280.0, steps=4, rate=0.16, valley_protect=val_prot_r)
        sl = _max_one_sided_slope(h, G.PLAN_DX)
        flat_w = (w_tab + 0.75 * w_pil) * val_prot_r * (1.0 / (1.0 + np.exp((sl - 0.055) / 0.016)))
        h = (1.0 - 0.55 * flat_w) * h + (0.55 * flat_w) * ndimage.gaussian_filter(h, sigma=0.9, mode="nearest")
        h = _breach_depressions(h, ocean, min_grad_m=0.05)

        stack = np.stack([w_tab, w_pil, w_bad], axis=0)
        ids = np.array([_fam_id("table_mountains"), _fam_id("sandstone_pillars"), _fam_id("badlands")], dtype=np.int16)
        fam_map = ids[np.argmax(stack, axis=0)]
        return _finalize_world960(h, ocean, family="sandstone_pillars", family_map=fam_map, extra_rivers=artist_rivs, min_acc_cells=14.0)

    elif preset == "solaris_archipelago":
        # Ocean archipelago combining a soaring volcanic caldera island (West) + tropical karst mogote peninsula (East)!
        dx_v = (X + 0.34) * 1.55
        dy_v = (Y + 0.06) * 1.55
        rv = np.hypot(dx_v, dy_v)
        th_v = np.arctan2(dy_v, dx_v)
        az_mod = 1.0 + 0.09 * np.sin(5.0 * th_v + 0.6) + 0.06 * np.cos(9.0 * th_v - 1.2)
        rv_w = _domain_warp(rv * az_mod, amp_px=size * 0.045, period_px=size * 0.24, rng=rng)
        volc_cone = 2950.0 * np.exp(-((rv_w / 0.42) ** 1.38)) - 220.0
        volc_ribs = 75.0 * np.exp(-(((rv_w - 0.22) / 0.16) ** 2)) * np.sin(7.0 * th_v + 0.3)

        # East karst limestone island with dramatic Guilin mogote towers separated by a narrow scenic strait
        dx_k = (X - 0.48) * 1.42
        dy_k = (Y - 0.04) * 1.24
        rk = _domain_warp(np.hypot(dx_k, dy_k), amp_px=size * 0.07, period_px=size * 0.25, rng=rng)
        karst_shelf = 250.0 * np.exp(-((rk / 0.56) ** 2.4)) - 135.0
        cones_a = np.clip(_fbm((H, W), base_period=size * 0.068, octaves=4, persistence=0.58, rng=rng, ridged=True), 0.0, 1.0)
        cones_b = np.clip(0.55 + 0.65 * _fbm((H, W), base_period=size * 0.20, octaves=3, persistence=0.48, rng=rng), 0.0, 1.3)
        karst_land = np.clip((karst_shelf + 6.0) / 72.0, 0.0, 1.0)
        mogote_relief = 1520.0 * (cones_a ** 1.45) * cones_b * karst_land
        karst_h = karst_shelf + mogote_relief

        ridged = _fbm((H, W), base_period=size * 0.20, octaves=4, persistence=0.50, rng=rng, ridged=True)
        h_volc = volc_cone + volc_ribs + np.clip((volc_cone + 40.0) / 520.0, 0.0, 1.0) * 220.0 * (ridged - 0.3)
        h0 = np.maximum(h_volc, karst_h)

        w_volc = 1.0 / (1.0 + np.exp(-6.0 * (h_volc - karst_h) / 180.0))
        w_karst = 1.0 - w_volc
        h0, ocean = _clean_ocean_mask(h0)
        uplift = np.where(ocean, 0.0, 22.0 * w_volc * np.exp(-((rv_w / 0.45) ** 2)) + 24.0 * w_karst * (cones_a ** 1.45) * karst_land)
        k_map = 0.125 * w_volc + 0.025 * w_karst
        talus_map = 0.38 * w_volc + 0.64 * w_karst

        h0, uplift, artist_rivs = _apply_artist_guides(
            h0, uplift, X, Y, size, rng, custom_ridges=custom_ridges, custom_rivers=custom_rivers,
        )
        h0, ocean = _clean_ocean_mask(h0)
        h = _erode_braun_willett(
            h0, uplift, ocean, k_base=k_map, m_sp=0.48, steps=32, dt=1.0,
            talus_max_slope=talus_map, diff_alpha=0.028, rng=rng,
        )
        # Preserve crisp circular summit caldera centered on true eroded volcanic summit & residual karst mogotes
        pk_y, pk_x = np.unravel_index(int(np.argmax(np.where(w_volc > 0.5, h, -1e9))), (H, W))
        r_pk = np.hypot((X - X[pk_y, pk_x]) * 1.55, (Y - Y[pk_y, pk_x]) * 1.55)
        h_pk = float(h[pk_y, pk_x])
        cal_gate = np.clip((h - 600.0) / 600.0, 0.0, 1.0) * w_volc
        rim_z = h_pk - 240.0
        trunc_w = np.exp(-((r_pk / 0.130) ** 4)) * cal_gate
        h = (1.0 - trunc_w) * h + trunc_w * np.minimum(h, rim_z)
        cal_rim = 195.0 * np.exp(-(((r_pk - 0.122) / 0.028) ** 2)) * cal_gate
        cal_bowl = 490.0 * np.exp(-((r_pk / 0.090) ** 2.4)) * cal_gate
        h = h + cal_rim - cal_bowl + 0.55 * mogote_relief * w_karst * (~ocean)
        h, ocean = _clean_ocean_mask(h)

        fam_map = np.where(w_volc >= 0.5, _fam_id("volcanic_islands"), _fam_id("karst")).astype(np.int16)
        return _finalize_world960(h, ocean, family="volcanic_islands", family_map=fam_map, extra_rivers=artist_rivs, min_acc_cells=12.0)

    else:  # yomi_prime
        # ONE cohesive 153.6 km multi-province geological super-world uniting ALL 4 iconic Earth systems:
        #   - NW Coastal Fjords (`fjords`): branching drowned glacial fjords with sheer crystalline sea-cave headlands
        #   - NE Chinese Karst (`karst`): Guilin/Wulong limestone mogote spires, incised karst gorge, aquifers & caves
        #   - SE/S Utah Sandstone Plateau (`sandstone_pillars`): stratified Wingate canyon, mesas, pillars & natural arches
        #   - SW Offshore Volcanic Island Arc (`volcanic_islands`): stratovolcano summit caldera, radial flanks & lava tubes
        # Connected by ONE continuous continental river system draining SE Utah Canyon + NE Karst Gorge -> NW Fjord Sea!

        # 1) Mainland coastline SDF (open sea on West & wide SW strait framing the offshore volcanic caldera island!)
        border_taper_n = np.clip((-Y - 0.66) / 0.34, 0.0, 1.0) ** 2
        sw_bay = 0.66 * (1.0 / (1.0 + np.exp(-8.5 * (Yw - 0.12))))
        coast_x = -0.60 + sw_bay + 0.06 * np.sin(3.2 * Yw + 0.4) - 0.36 * border_taper_n
        inland_raw = Xw - coast_x

        # Grand continental canyon river draining SE -> NW straight into the main NW glacial fjord!
        grand_y = 0.56 * Xw + 0.09 * np.sin(3.6 * Xw - 0.3) - 0.02
        grand_riv = np.exp(-(((Yw - grand_y) / 0.066) ** 2)) * np.clip((Xw + 0.65) * 2.5, 0.0, 1.0)
        # NE Chinese Karst gorge tributary flowing NE -> central confluence!
        karst_riv_y = -0.50 - 0.34 * (Xw - 0.48) + 0.07 * np.sin(4.4 * Xw)
        karst_riv = np.exp(-(((Yw - karst_riv_y) / 0.058) ** 2)) * np.clip((Xw + 0.16) * 3.0, 0.0, 1.0) * np.clip((0.16 - Yw) * 3.0, 0.0, 1.0)

        # Deep branching NW drowned glacial fjords anchored cleanly to Western Sea (zero border ponds!)
        in_nw = (1.0 / (1.0 + np.exp(8.5 * (Yw - 0.10)))) * (1.0 - border_taper_n)
        fj_main = 0.54 * np.exp(-(((Yw - grand_y) / 0.044) ** 2)) * np.clip((0.64 - inland_raw) / 0.32, 0.0, 1.0) * in_nw
        fj_n1 = 0.46 * np.exp(-(((Yw + 0.44 - 0.24 * (Xw + 0.48)) / 0.038) ** 2)) * np.clip((0.58 - inland_raw) / 0.28, 0.0, 1.0) * in_nw
        fj_n2 = 0.42 * np.exp(-(((Yw + 0.64 - 0.16 * (Xw + 0.46)) / 0.036) ** 2)) * np.clip((0.52 - inland_raw) / 0.26, 0.0, 1.0) * in_nw
        fj_arm = 0.38 * np.exp(-((((Yw - grand_y) + 0.54 * (Xw + 0.36)) / 0.034) ** 2)) * np.clip((0.50 - inland_raw) / 0.26, 0.0, 1.0) * in_nw
        mainland_sdf = ndimage.gaussian_filter(inland_raw - np.maximum.reduce([fj_main, fj_n1, fj_n2, fj_arm]), sigma=0.80, mode="nearest")
        # Guarantee zero detached top-edge ocean ovals
        mainland_sdf = np.where((Y < -0.78) & (X > -0.82), np.maximum(mainland_sdf, 0.08), mainland_sdf)

        # 2) Smooth mainland province weights (NW Fjords, NE Chinese Karst, SE/S Utah Sandstone Plateau)
        w_nw_mask = (1.0 / (1.0 + np.exp(8.5 * (Xw + 0.04)))) * (1.0 / (1.0 + np.exp(8.0 * (Yw - 0.14))))
        w_karst_m = (1.0 / (1.0 + np.exp(-8.5 * (Xw + 0.04)))) * (1.0 / (1.0 + np.exp(8.5 * (Yw - 0.04))))
        w_utah_m = (1.0 / (1.0 + np.exp(-8.0 * (Xw + 0.06)))) * (1.0 / (1.0 + np.exp(-8.5 * (Yw - 0.04))))
        w_m_sum = np.maximum(w_nw_mask + w_karst_m + w_utah_m, 1e-6)
        w_fjord = w_nw_mask / w_m_sum
        w_karst = w_karst_m / w_m_sum
        w_utah = w_utah_m / w_m_sum

        # 3) Province geomorphology fields
        ridged = _ridged_multifractal((H, W), base_period=size * 0.19, octaves=4, persistence=0.54, rng=rng)
        broad = _fbm((H, W), base_period=size * 0.38, octaves=3, persistence=0.44, rng=rng)
        # Chinese Karst (Guilin / Wulong towering mogote cones + polje valleys)
        cones_a = np.clip(_fbm((H, W), base_period=size * 0.064, octaves=4, persistence=0.58, rng=rng, ridged=True), 0.0, 1.0)
        cones_b = np.clip(0.55 + 0.65 * _fbm((H, W), base_period=size * 0.20, octaves=3, persistence=0.48, rng=rng), 0.0, 1.3)
        mogote_relief = 1480.0 * (cones_a ** 1.48) * cones_b
        # Utah Sandstone Pillars & Mesas (flat caprock benches + sharp fracture-dissected fins/pillars)
        massif_u = _domain_warp(
            _fbm((H, W), base_period=size * 0.28, octaves=3, persistence=0.48, rng=rng)
            + 0.36 * _fbm((H, W), base_period=size * 0.10, octaves=3, persistence=0.54, rng=rng, ridged=True),
            amp_px=size * 0.06, period_px=size * 0.22, rng=rng,
        )
        mesa_step = 1.0 / (1.0 + np.exp(-10.0 * (massif_u - 0.04)))
        pillar_step = 1.0 / (1.0 + np.exp(-11.5 * (massif_u - 0.36)))

        pos_sdf = np.maximum(mainland_sdf, 0.0)
        # Steep coastal headland ramp (rises sharply out of fjord water -> real sheer cliffs for C++17 sea caves!)
        coast_ramp = 1.0 - np.exp(-pos_sdf / 0.055)
        h_sea_m = -6.0 - 210.0 * (np.clip(-mainland_sdf / 0.36, 0.0, 1.0) ** 0.85)

        h_fjord = 28.0 + 1320.0 * ((1.0 - np.exp(-pos_sdf / 0.11)) + 0.18 * pos_sdf) * (0.42 + 0.82 * ridged)
        h_karst = 360.0 + mogote_relief + 70.0 * broad
        h_utah = 1180.0 + 520.0 * mesa_step + 290.0 * pillar_step + 55.0 * broad

        h_main_land = (w_fjord * h_fjord + w_karst * h_karst + w_utah * h_utah) * (0.08 + 0.92 * coast_ramp)
        # Incise continuous grand river canyon & karst gorge smoothly toward the NW fjord sea
        riv_cut = (640.0 * w_utah + 340.0 * w_karst + 170.0 * w_fjord) * grand_riv + (390.0 * w_karst + 240.0 * w_utah) * karst_riv
        h_main_land = np.maximum(h_main_land - riv_cut, 10.0)
        h_main = np.where(mainland_sdf <= 0.0, h_sea_m, h_main_land)

        # 4) SW Offshore Volcanic Caldera Island (freestanding island surrounded 360 deg by strait & open SW sea!)
        dx_v = (X + 0.54) * 2.40
        dy_v = (Y - 0.52) * 2.40
        rv = np.hypot(dx_v, dy_v)
        th_v = np.arctan2(dy_v, dx_v)
        az_v = 1.0 + 0.08 * np.sin(5.0 * th_v + 0.5) + 0.05 * np.cos(9.0 * th_v - 1.1)
        rv_w = _domain_warp(rv * az_v, amp_px=size * 0.032, period_px=size * 0.22, rng=rng)
        volc_cone = 2950.0 * np.exp(-((rv_w / 0.40) ** 1.50)) - 280.0
        volc_ribs = 72.0 * np.exp(-(((rv_w - 0.21) / 0.15) ** 2)) * np.sin(7.0 * th_v + 0.4)
        h_volc = volc_cone + volc_ribs + np.clip((volc_cone + 40.0) / 500.0, 0.0, 1.0) * 200.0 * (ridged - 0.3)

        h0 = np.maximum(h_main, h_volc)
        w_volc = 1.0 / (1.0 + np.exp(-6.0 * (h_volc - h_main) / 120.0))
        w_m_keep = 1.0 - w_volc
        wf = w_fjord * w_m_keep
        wk = w_karst * w_m_keep
        wu = w_utah * w_m_keep

        h0, ocean = _clean_ocean_mask(h0)
        in_riv = np.clip(np.maximum(grand_riv, karst_riv), 0.0, 1.0)
        uplift = np.where(
            ocean, 0.0,
            24.0 * wf * (0.42 + 0.70 * ridged)
            + 22.0 * wk * (cones_a ** 1.45) * (1.0 - 0.70 * in_riv)
            + (9.5 * wu * (0.35 + 0.65 * mesa_step)) * (1.0 - 0.75 * in_riv)
            + 22.0 * w_volc * np.exp(-((rv_w / 0.44) ** 2)),
        )
        k_map = 0.115 * wf + 0.028 * wk + 0.055 * wu + 0.125 * w_volc
        strata_map = 0.06 * wf + 0.14 * wk + 0.42 * wu + 0.05 * w_volc
        talus_map = 0.48 * wf + 0.64 * wk + 0.50 * wu + 0.38 * w_volc
        glacial_map = 14.0 * wf
        cirque_map = 8.0 * wf

        h0, uplift, artist_rivs = _apply_artist_guides(
            h0, uplift, X, Y, size, rng, custom_ridges=custom_ridges, custom_rivers=custom_rivers,
        )
        h0, ocean = _clean_ocean_mask(h0)
        h = _erode_braun_willett(
            h0, uplift, ocean, k_base=k_map, m_sp=0.48, steps=34, dt=1.0,
            strata_amp=strata_map, strata_period_m=220.0, talus_max_slope=talus_map,
            diff_alpha=0.030, glacial_strength=glacial_map, cirque_strength=cirque_map, rng=rng,
        )
        # Apply NE Karst elevation BEFORE computing hydrology `acc_yp`, `Lithology`, and `Biogeomorphology`
        # so rock hardness, precipitation, and drainage see the true karst topography (`03_recovered_scouts.md:378`).
        h = h + 0.48 * mogote_relief * wk * (1.0 - 0.85 * in_riv) * (~ocean)
        h, ocean = _clean_ocean_mask(h)

        # Crisp Utah caprock scarps + flat mesas
        _, _, _, acc_yp, _ = _d8_route_and_fill(h, ocean)
        val_prot = np.clip((4.5 - acc_yp.reshape(H, W)) / 2.5, 0.0, 1.0)
        h = _eikonal_scarp_960(h, mask=wu, strata_period_m=260.0, steps=4, rate=0.16, valley_protect=val_prot)
        sl = _max_one_sided_slope(h, G.PLAN_DX)
        cap_w = wu * val_prot * (1.0 / (1.0 + np.exp((sl - 0.055) / 0.016)))
        h = (1.0 - 0.50 * cap_w) * h + (0.50 * cap_w) * ndimage.gaussian_filter(h, sigma=0.85, mode="nearest")

        # Preserve crisp SW volcanic caldera via Pillar 8 Ring-Fault Collapse (Lipman 1997 / Acocella 2007:
        # D / subsidence < 14 cliff-walled regime, ZERO unphysical Gaussian rim uplift per `02_replacements.md:117`!)
        # + Exhumed Shiprock Neck & Dikes + ALL COUPLED C++17 PHYSICAL WORLD-BUILDING PILLARS!
        span_m_yp = float(size) * G.PLAN_DX
        pk_y, pk_x = np.unravel_index(int(np.argmax(np.where(w_volc > 0.5, h, -1e9))), (H, W))
        cal_cx = (float(pk_x) + 0.5) * G.PLAN_DX
        cal_cy = (float(pk_y) + 0.5) * G.PLAN_DX
        h = PH.apply_ring_fault_caldera(
            h, 0.0, 0.0, G.PLAN_DX,
            PH.CalderaConfig(
                cx=cal_cx, cy=cal_cy, rx=4200.0, ry=3800.0, angle_rad=0.35,
                drop_m=840.0, rim_uplift_m=0.0, trapdoor_tilt=0.22, resurgent_m=165.0, n_benches=2, seed=seed + 81,
            ),
        )
        # Pillar 1: Continent-wide 3D Structural Geology Volume (folded/dipping strata + 2 crustal faults + Shiprock intrusion!)
        neck_cx = cal_cx + 6400.0
        neck_cy = cal_cy + 6800.0
        litho_yp = PH.LithologyConfig(
            seed=seed + 101, dip_x=0.028, dip_y=0.012, fold_amp_m=55.0, fold_wl_m=14000.0, fold_az_rad=0.42,
            bed_period_m=110.0, strata_contrast=0.88, joint_spacing_m=64.0, joint_az_rad=0.30,
            joint_throw_m=0.35, joint_weakness=0.52, solubility_base=0.65,
            faults=[
                PH.FaultSpec(0.65 * span_m_yp, 0.80 * span_m_yp, strike_rad=0.48, dip_rad=1.02, throw_m=190.0, half_len_m=24000.0, damage_width_m=1200.0),
                PH.FaultSpec(0.66 * span_m_yp, 0.38 * span_m_yp, strike_rad=-0.55, dip_rad=0.95, throw_m=-140.0, half_len_m=22000.0, damage_width_m=1100.0),
            ],
            intrusions=[
                PH.IntrusionSpec(kind=2, cx=neck_cx, cy=neck_cy, cz=950.0, rx=1400.0, ry=1400.0, rz=900.0, hardness=0.96),
                PH.IntrusionSpec(kind=1, cx=0.72 * span_m_yp, cy=0.68 * span_m_yp, cz=1250.0, rx=4500.0, ry=4200.0, rz=650.0, hardness=0.94, dome_lift_m=140.0),
            ],
            # The plateau province's rock column and its one datum (docs/atlas_contract.md, step 1.1). The datum is
            # the top of the Kayenta Formation at the highest ground of this 960 m world within five cells of the
            # canyon pin: cell (row 132, col 113), 2,310 m. Lohman 1974 has the Kayenta capping most high mesas.
            # The column does not enter the hardness used to build this 960 m world; that still comes from the
            # periodic beds of the native function.
            column=PH.PLATEAU_COLUMN,
            datum_unit="Kayenta Formation",
            datum_xyz_m=(108960.0, 127200.0, 2310.0),
        )
        litho_s = PH.eval_lithology_surface(h, 0.0, 0.0, G.PLAN_DX, litho_yp)
        hard_960 = litho_s["hardness"].copy()

        # Pillar 8B: Exhumed Shiprock Volcanic Neck & Radiating Feeder Dikes on the volcanic arc flank!
        h, hard_960 = PH.apply_exhumed_volcanic_neck(
            h, 0.0, 0.0, G.PLAN_DX,
            PH.VolcanicNeckConfig(
                cx=neck_cx, cy=neck_cy, neck_radius_m=1450.0, neck_height_m=560.0,
                n_dikes=4, dike_len_m=9500.0, dike_width_m=520.0, dike_height_m=230.0, base_angle_rad=0.55, seed=seed + 89,
            ),
            hardness=hard_960,
        )
        h, ocean = _clean_ocean_mask(h)

        # Pillar 9: Orographic Precipitation (westerly sea winds -> wet NW Fjords/Karst, dry leeward SE Erg!) + Regolith + Root Cohesion!
        bio_yp = PH.run_biogeomorphology(
            h, None, dx_m=G.PLAN_DX,
            cfg=PH.BiogeomorphConfig(
                steps=22, wind_dir_rad=0.14, sea_level=0.0, base_precip=1.05,
                orog_lift_gain=1.55, rain_shadow_decay=0.014, treeline_m=2050.0,
                p0_weather=0.26, h_star_m=3.5, creep_coeff=0.12, peat_rate=0.14, max_regolith_m=14.0,
            ),
            hardness=hard_960, flow=acc_yp.reshape(H, W),
        )
        h_bed = bio_yp["h_bed"]
        h_reg = bio_yp["h_reg"]

        # Pillar 4: Higher-Order Lateral-Drag Membrane-Stress Glacier (Cordonnier 2023 / Herman 2015 / Egholm 2012)
        # across NW Fjord/Alpine province -> broad U-shaped troughs & cirques from Level 1 (960 m)!
        gl_yp = PH.run_glacial_dynamics(
            h_bed, dx_m=G.PLAN_DX,
            cfg=PH.GlacialConfig(
                steps=52, dt_yr=120.0, ela_m=900.0, accum_max=2.0, ablation_grad=0.008,
                k_quarry=0.0022, k_frost=0.0045, moraine_ratio=0.35, sea_level=0.0, calving_rate=0.45,
            ),
            hardness=hard_960, mask=wf,
        )
        h_bed = gl_yp["h_bed"]
        h_mor = gl_yp["h_moraine"]
        h_ice = gl_yp["h_ice"]

        # Pillar 2: SIGGRAPH 2026 Momentum-Conserving SGT + Mass Wasting (driven by Pillar 9 precip & root cohesion + Pillar 1 hardness!)
        sgt_yp = PH.run_sgt_transport(
            h_bed + h_mor, h_reg, dx_m=G.PLAN_DX,
            cfg=PH.SGTConfig(
                n_particles=220000, max_steps=110, inertia=0.54, k_capacity=3.6,
                k_erode_sed=0.32, k_erode_bed=0.09, k_deposit=0.45, meander_bias=0.20,
                sea_level=0.0, delta_decel=0.75, talus_iters=10, rock_crit_tan=0.82, sed_repose_tan=0.58, seed=seed + 202,
            ),
            hardness=hard_960, precip=bio_yp["precip"], root_cohesion=bio_yp["root_cohesion"],
        )
        h_bed = sgt_yp["h_bed"]
        h_sed = sgt_yp["h_sed"]

        # Pillar 5: Snell's-Law Wave-Ray Refraction (focuses energy onto NW headlands & SW volcano!) + CERC Longshore Drift!
        h_sand_c = np.where((np.abs(h_bed + h_sed) < 28.0) & (~ocean), 6.0, 0.0)
        co_yp = PH.run_coastal_waves(
            h_bed + h_sed, h_sand_c, dx_m=G.PLAN_DX,
            cfg=PH.CoastalConfig(
                n_rays=36000, morph_steps=16, sea_level=0.0, wave_dir_rad=0.18,
                wave_spread_rad=0.30, k_cliff=0.50, k_longshore=0.55, seed=seed + 505,
            ),
            hardness=hard_960,
        )
        h_post_co = co_yp["h_bed"]
        h_sand = co_yp["h_sand"]
        wave_p_960 = co_yp["wave_power"]

        # Pillar 7: Leeward Rain-Shadow Aeolian Erg Sand Supply Boundary Field (`sand_sea` in dry far-SE corner).
        # Per `02_replacements.md:107`, delete the unphysical 960 m dune call (dunes cannot resolve at 960 m cells!):
        # `h_sand` carries the true sand-supply thickness boundary condition for fine-scale KSH/Parteli continuum dunes!
        w_erg = (1.0 / (1.0 + np.exp(-9.0 * (Xw - 0.56)))) * (1.0 / (1.0 + np.exp(-8.5 * (Yw - 0.16)))) * (~ocean)
        erg_seed_sand = w_erg * (28.0 + 10.0 * np.clip(_fbm((H, W), base_period=size * 0.18, octaves=3, persistence=0.5, rng=rng), -1.0, 1.0))
        h_sand = h_sand + np.maximum(erg_seed_sand, 0.0)
        h = h_post_co + h_sand
        h, ocean = _clean_ocean_mask(h)

        wf_f = wf * (1.0 - w_erg)
        wk_f = wk * (1.0 - w_erg)
        wu_f = wu * (1.0 - w_erg)
        stack = np.stack([wf_f, wk_f, wu_f, w_volc, w_erg], axis=0)
        ids = np.array([
            _fam_id("fjords"), _fam_id("karst"), _fam_id("sandstone_pillars"),
            _fam_id("volcanic_islands"), _fam_id("sand_sea"),
        ], dtype=np.int16)
        fam_map = ids[np.argmax(stack, axis=0)]
        w_out = _finalize_world960(h, ocean, family="sandstone_pillars", family_map=fam_map, extra_rivers=artist_rivs, min_acc_cells=12.0)
        w_out.lithology_cfg = litho_yp
        w_out.hardness_960 = hard_960.astype(np.float32)
        w_out.sediment_960 = h_sed.astype(np.float32)
        w_out.regolith_960 = h_reg.astype(np.float32)
        w_out.ice_960 = h_ice.astype(np.float32)
        w_out.moraine_960 = h_mor.astype(np.float32)
        w_out.sand_960 = h_sand.astype(np.float32)
        w_out.wave_power_960 = wave_p_960.astype(np.float32)
        w_out.precip_960 = bio_yp["precip"].astype(np.float32)
        w_out.biomass_960 = bio_yp["biomass"].astype(np.float32)
        w_out.root_cohesion_960 = bio_yp["root_cohesion"].astype(np.float32)
        return w_out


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

    def _audit_world(name: str, w: World960, expect_zero_pits: bool, is_multi: bool = False):
        h64 = w.h960.astype(np.float64)
        oc = h64 <= 0.0
        filled, _, _, _, _ = _d8_route_and_fill(h64, oc, rng=None)
        dep = np.where(~oc, filled - h64, 0.0)
        if w.family_map is not None:
            pres_m = _pit_preserve_mask_from_family_map(w.family_map)
            dep_chk = np.where(~pres_m, dep, 0.0)
        else:
            dep_chk = dep
        pits10 = int((dep_chk > 10.0).sum())
        max_pit = float(dep_chk.max())
        if expect_zero_pits:
            assert pits10 == 0, f"{name}: expected non-preserved pits>10m == 0, got {pits10} (max={max_pit:.1f}m)"

        # Verify connected ocean (no isolated ponds or 1-px inland ocean holes)
        if oc.any():
            lbl, ncomp = ndimage.label(oc)
            assert ncomp == 1, f"{name}: expected single connected ocean, got {ncomp} components"

        # Verify every extracted river has widths_m + strictly monotonic downstream z_m + zero dead-end terminations
        H, W = h64.shape
        dx = w.dx_m
        rivs = w.rivers_world_m or []
        for ri, rv in enumerate(rivs):
            pts = np.asarray(rv["points_world_m"], dtype=np.float64)
            ws = np.asarray(rv["widths_m"], dtype=np.float64)
            zm = np.asarray(rv["z_m"], dtype=np.float64)
            assert len(pts) >= 2 and pts.ndim == 2 and pts.shape[1] == 2
            assert len(ws) == len(pts) - 1 and np.isfinite(ws).all() and (ws > 0.0).all()
            assert len(zm) == len(pts) and np.isfinite(zm).all()
            dz = np.diff(zm)
            assert float(dz.max()) < 0.0, f"{name} river #{ri}: non-monotonic z_m (max dz={dz.max():.4f}m)"
            # Check endpoint: must terminate at ocean shoreline, map boundary, or snapped onto another river
            ex = pts[-1, 0] / dx - 0.5
            ey = pts[-1, 1] / dx - 0.5
            on_border = (ex <= 1.2 or ex >= W - 2.2 or ey <= 1.2 or ey >= H - 2.2)
            ix = int(np.clip(round(ex), 0, W - 1))
            iy = int(np.clip(round(ey), 0, H - 1))
            at_ocean = bool(zm[-1] <= 0.05 or oc[max(0, iy - 1):min(H, iy + 2), max(0, ix - 1):min(W, ix + 2)].any())
            at_junction = False
            if not (on_border or at_ocean):
                for rj, rv2 in enumerate(rivs):
                    if rj == ri:
                        continue
                    p2 = rv2["points_world_m"]
                    if float(np.hypot(p2[:, 0] - pts[-1, 0], p2[:, 1] - pts[-1, 1]).min()) <= dx * 1.1:
                        at_junction = True
                        break
            assert on_border or at_ocean or at_junction, (
                f"{name} river #{ri}: dead-end termination at ({ex:.1f},{ey:.1f}) z_end={zm[-1]:.1f}m"
            )
        return pits10, max_pit

    pit_preserved = PIT_PRESERVE_FAMILIES

    for p in PRESETS:
        t0 = time.time()
        w = build_world(p, size=128, seed=7)
        dt = time.time() - t0
        csp, cv, sk_w, sc_w, c960_win = build_g2_conditioning(w, G.DEFAULT_SCALE_META)
        assert csp.shape == (G.COND_SP_CH, G.WIN, G.WIN) and np.isfinite(csp).all()
        assert cv.shape == (G.COND_DIM,) and np.isfinite(cv).all()
        assert c960_win.shape == (64, 64)
        pits10, max_pit = _audit_world(p, w, expect_zero_pits=(w.family not in pit_preserved))
        gy, gx = np.gradient(w.h960, G.PLAN_DX)
        sl_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
        land = w.sea_mask < 0.5
        n_riv = len(w.rivers_world_m or [])
        print(
            f"OK {p:<19} fam={w.family:<19} | elev=[{w.h960.min():5.0f}, {w.h960.max():5.0f}] m "
            f"| pits>10={pits10:3d} (max={max_pit:5.1f}m) | p50={np.median(sl_deg[land]):4.2f} p95={np.percentile(sl_deg[land], 95):5.2f} deg "
            f"| sea={100*w.sea_mask.mean():4.1f}% | riv={n_riv:2d} | {dt:.2f}s"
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
        dt = time.time() - t0
        assert w.family_map is not None and w.family_map.shape == (128, 128)
        uniq_fams = [G.FAMILIES[i] for i in np.unique(w.family_map)]
        csp, cv, sk_w, sc_w, c960_win = build_g2_conditioning(w, G.DEFAULT_SCALE_META, cy=64, cx=64)
        assert csp.shape == (G.COND_SP_CH, G.WIN, G.WIN) and np.isfinite(csp).all()
        assert w.rivers_world_m and len(w.rivers_world_m) >= 3
        pits10, max_pit = _audit_world(mp, w, expect_zero_pits=(w.family not in pit_preserved), is_multi=True)
        print(
            f"OK MULTI {mp:<19} biomes={uniq_fams} | elev=[{w.h960.min():5.0f}, {w.h960.max():5.0f}] m "
            f"| pits>10={pits10:3d} (max={max_pit:5.1f}m) | riv={len(w.rivers_world_m):2d} | local_center={w.family_at_cell(64, 64)} | {dt:.2f}s"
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
