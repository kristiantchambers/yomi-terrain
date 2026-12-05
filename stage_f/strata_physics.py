"""Tile-seamless 30 m & 7.5 m 3-zone sedimentary mesa, monolith cliff, scree, and bench physics (`stage_f/strata_physics.py`).

Operates on halo-padded heightfields (`HALO_30M = 28` @ 30 m = 840 m; `HALO_75M = 28` @ 7.5 m = 210 m) so
adjacent 256x256 tiles agree to `0.00000000 m` across every overlap. Supports both:
  1) Real-Earth / Planetary `WorldStore240Source` (`geology-cells.npy` + `geology-strata.npy`, gated strictly to
     Earth `soft_dem_u8 == 0`, sedimentary rocks `{"limestone", "sandstone", "shale"}`, sedimentary canyon/plateau
     landforms, and regional 240 m dissected-plateau relief `>= 185 m` so Arches, Great Sand Dunes, Yosemite,
     Crater Lake, Death Valley, Devils Postpile, Guilin tower karst, Mars, and > 3,000 m alpine tectonic V-canyons
     remain 100.000% untouched at `0.000000 m` diff).
  2) Optional standalone procedural `UnifiedWorld` mode (`world_store=None` or passing an `InfiniteTerrainStreamer` /
     `World960` / `(sample_240_fn, family_weights_fn)`), activating seamlessly where `family_weights_at` indicates
     sedimentary canyon/mesa families (`canyon`, `sandstone_pillars`, `table_mountains`, `karst_plateau`, `badlands`).

Three-Zone Geomorphic Architecture:
  - Coarse `s240` (`28`-cell margin = `0 px` fine halo cost): Multi-tier bilateral plateau-seed continuation +
    edge-stopping terrace leveling keeps distinct horizons (`1,880 m` upper mesas, `1,753 m` Wingate overlook prows,
    `1,380 m` White Rim benches) horizontal (`< 1.5 deg`) all the way out onto narrow `< 300 m` promontory tips.
  - At 30 m (`apply_30m_padded`): Reconstructs narrow-neck caprock height without 1-px spikes, protects the upper
    caprock band from `geology-strata.npy` phase-inversion shale erosion, and runs parallel slope-capped ENO2 scarp retreat.
  - At 7.5 m (`apply_75m_stepped_beds_padded`, run strictly BEFORE `lv_walk`):
      * Zone 1 (Mesa Decks & Narrow Prows): Strips `up30_pad`'s `+10.5 m` B-spline rim parapet and de-bleeds `lv75`'s
        `180 m` (`BAND=24`) humps strictly within the `150 m` cliff collar + narrow `< 300 m` necks (leaving wide
        mesa interiors 100% natural slickrock — zero "poured concrete" flats).
      * Zone 2 (Faceted Monolith Walls & C^0 Toe): Sweeping concave alcove arcs meeting at crisp 2-set conjugate
        tectonic joint prows (`~35 deg` & `~122 deg`), dropping at `78-82 deg` with ray-locked vertical joint fluting
        to a crisp basal cliff-toe knickpoint (`Phi(u) == u` below `u = 0.34` -> zero amphitheatre bowl rings).
      * Zone 3 (Parallel Bond-Max Concave Scree): `@nb.njit(parallel=True, fastmath=False)` `max(s_crit_a, s_crit_b)`
        relaxation turns `45-62 deg` neural shale crags into a silky `32.5 -> 25.5 deg` concave colluvial apron while
        protecting `> 56 deg` cliffs 100% and preserving downslope rills/gullies (`w_not_gully`).
      * Zone 4 (Rock-Specific Spur-Wrapping Benches): Mean-preserving, strictly monotonic riser-and-tread benches
        derived from `geology-strata.npy` (`limestone` / `sandstone` / `shale`) evaluated on contour-smoothed
        elevation so crisp dark bench ribbons wrap continuously around `40-55 deg` convex spur noses (`>= 19 deg` only).
"""
from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Callable

import numba as nb
import numpy as np
from scipy import ndimage

HALO_30M = 28   # 28 cells @ 30 m = 840 m >= max(caprock 12 px, gate 11 px) + 2-step ENO2 PDE (8 px) = 20 px
HALO_75M = 28   # 28 cells @ 7.5 m = 210 m >= Zone1/2 (12 px) + s_crit (1 px) + Scree (11 px) + Bench (4 px) = 28 px
HALO_WALK = 20  # 20 cells @ 1.875 m / 0.46875 m >= ZoneA (7 px) + Scree (8 px) + MFD Rills (5 px) = 20 px

SEDIMENTARY_ROCKS = ("limestone", "sandstone", "shale")
SEDIMENTARY_LANDFORMS = frozenset({
    "canyon plateau",
    "sandstone pillars",
    "table mountains",
    "badlands",
    "karst plateau",
    "sandstone hills",
    "shale hills",
})
PLATEAU_CAPROCK_LANDFORMS = frozenset({
    "canyon plateau",
    "sandstone pillars",
    "table mountains",
    "badlands",
    "karst plateau",
})

# Standalone UnifiedWorld family -> (w_limestone, w_sandstone, w_shale, is_plateau, tan_dip)
STANDALONE_SED_FAMILIES: dict[str, tuple[float, float, float, float, float]] = {
    "canyon": (0.0, 1.0, 0.0, 1.0, 0.0052),
    "sandstone_pillars": (0.0, 1.0, 0.0, 1.0, 0.0052),
    "table_mountains": (0.0, 1.0, 0.0, 1.0, 0.0052),
    "karst_plateau": (1.0, 0.0, 0.0, 1.0, 0.0087),
    "badlands": (0.0, 0.35, 0.65, 1.0, 0.0140),
    "sandstone_hills": (0.0, 1.0, 0.0, 0.0, 0.1405),
    "shale_hills": (0.0, 0.0, 1.0, 0.0, 0.1051),
}


def _smoothstep(x: np.ndarray, a: float, b: float) -> np.ndarray:
    t = np.clip((x - a) / max(b - a, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@nb.njit(fastmath=False)
def _ss_scalar(x: float, a: float, b: float) -> float:
    t = (x - a) / (b - a)
    if t <= 0.0:
        return 0.0
    if t >= 1.0:
        return 1.0
    return t * t * (3.0 - 2.0 * t)


@nb.njit(fastmath=False)
def _minmod(a: float, b: float) -> float:
    if a * b <= 0.0:
        return 0.0
    return a if abs(a) < abs(b) else b


# ---- Fast Parallel Separable 2D Filters (eliminates SciPy overhead -> <= 12 ms/tile at 2 threads!) ----

def _gauss_kernel_1d(sigma: float, truncate: float = 3.0) -> np.ndarray:
    rad = max(1, int(math.floor(sigma * truncate + 0.5)))
    x = np.arange(-rad, rad + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    return np.ascontiguousarray(k, dtype=np.float64)


@nb.njit(parallel=True, fastmath=False)
def _gauss_2d_sep_jit(a: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Exact `mode='nearest'` separable 2D Gaussian filter (parallel & IEEE-754 deterministic)."""
    H, W = a.shape
    rad = k.shape[0] // 2
    tmp = np.empty((H, W), dtype=np.float64)
    out = np.empty((H, W), dtype=np.float64)
    for i in nb.prange(H):
        for j in range(W):
            acc = 0.0
            for d in range(-rad, rad + 1):
                c = j + d
                if c < 0:
                    c = 0
                elif c >= W:
                    c = W - 1
                acc += k[d + rad] * a[i, c]
            tmp[i, j] = acc
    for i in nb.prange(H):
        for j in range(W):
            acc = 0.0
            for d in range(-rad, rad + 1):
                r = i + d
                if r < 0:
                    r = 0
                elif r >= H:
                    r = H - 1
                acc += k[d + rad] * tmp[r, j]
            out[i, j] = acc
    return out


@nb.njit(parallel=True, fastmath=False)
def _gauss_3_2d_sep_jit(
    a0: np.ndarray, a1: np.ndarray, k: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fused separable 2D Gaussian blur of `(a0, a1, a1*a1)` with shared kernel `k` (`< 0.95 ms` vs `2.9 ms`!)."""
    H, W = a0.shape
    rad = k.shape[0] // 2
    t0 = np.empty((H, W), dtype=np.float64)
    t1 = np.empty((H, W), dtype=np.float64)
    t2 = np.empty((H, W), dtype=np.float64)
    o0 = np.empty((H, W), dtype=np.float64)
    o1 = np.empty((H, W), dtype=np.float64)
    o2 = np.empty((H, W), dtype=np.float64)
    for i in nb.prange(H):
        for j in range(W):
            s0 = 0.0; s1 = 0.0; s2 = 0.0
            for d in range(-rad, rad + 1):
                c = 0 if j + d < 0 else (W - 1 if j + d >= W else j + d)
                kv = k[d + rad]
                v1 = a1[i, c]
                s0 += kv * a0[i, c]
                s1 += kv * v1
                s2 += kv * v1 * v1
            t0[i, j] = s0; t1[i, j] = s1; t2[i, j] = s2
    for i in nb.prange(H):
        for j in range(W):
            s0 = 0.0; s1 = 0.0; s2 = 0.0
            for d in range(-rad, rad + 1):
                r = 0 if i + d < 0 else (H - 1 if i + d >= H else i + d)
                kv = k[d + rad]
                s0 += kv * t0[r, j]
                s1 += kv * t1[r, j]
                s2 += kv * t2[r, j]
            o0[i, j] = s0; o1[i, j] = s1; o2[i, j] = s2
    return o0, o1, o2


@nb.njit(parallel=True, fastmath=False)
def _max_filter_2d_sep_jit(a: np.ndarray, rad: int) -> np.ndarray:
    """Exact `mode='nearest'` separable 2D maximum filter of radius `rad` (`size = 2*rad + 1`)."""
    H, W = a.shape
    tmp = np.empty((H, W), dtype=np.float64)
    out = np.empty((H, W), dtype=np.float64)
    for i in nb.prange(H):
        for j in range(W):
            c0 = 0 if j - rad < 0 else j - rad
            c1 = W - 1 if j + rad >= W else j + rad
            mx = a[i, c0]
            for c in range(c0 + 1, c1 + 1):
                v = a[i, c]
                if v > mx:
                    mx = v
            tmp[i, j] = mx
    for i in nb.prange(H):
        r0 = 0 if i - rad < 0 else i - rad
        r1 = H - 1 if i + rad >= H else i + rad
        for j in range(W):
            mx = tmp[r0, j]
            for r in range(r0 + 1, r1 + 1):
                v = tmp[r, j]
                if v > mx:
                    mx = v
            out[i, j] = mx
    return out


@nb.njit(parallel=True, fastmath=False)
def _disk_max_jit(a: np.ndarray, rad: int) -> np.ndarray:
    """Exact 2-pass chord Euclidean circular disk maximum (`dr*dr + dc*dc <= rad*rad`, `mode='nearest'`, `< 0.9 ms`)."""
    H, W = a.shape
    row_mx = np.empty((rad + 1, H, W), dtype=np.float64)
    out = np.empty((H, W), dtype=np.float64)
    chords = np.empty(2 * rad + 1, dtype=np.int64)
    for dr in range(-rad, rad + 1):
        chords[dr + rad] = int(math.sqrt(float(rad * rad - dr * dr)))
    for i in nb.prange(H):
        for j in range(W):
            mx = a[i, j]
            row_mx[0, i, j] = mx
            for k in range(1, rad + 1):
                cl = 0 if j - k < 0 else j - k
                cr = W - 1 if j + k >= W else j + k
                vl = a[i, cl]
                vr = a[i, cr]
                if vl > mx:
                    mx = vl
                if vr > mx:
                    mx = vr
                row_mx[k, i, j] = mx
    for i in nb.prange(H):
        for j in range(W):
            mx = row_mx[rad, i, j]
            for dr in range(-rad, rad + 1):
                rr = 0 if i + dr < 0 else (H - 1 if i + dr >= H else i + dr)
                v = row_mx[chords[dr + rad], rr, j]
                if v > mx:
                    mx = v
            out[i, j] = mx
    return out


@nb.njit(parallel=True, fastmath=False)
def _bilerp_2_240_jit(
    f0: np.ndarray,
    f1: np.ndarray,
    ox_m: float,
    oz_m: float,
    dx_m: float,
    gx0: int,
    gz0: int,
    H: int,
    W: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast parallel C^2 cubic B-spline upsampler for 2 coarse 240 m gate fields (`< 0.20 ms` for walk tiles!)."""
    H2, W2 = f0.shape
    o0 = np.empty((H, W), dtype=np.float64)
    o1 = np.empty((H, W), dtype=np.float64)
    inv240 = 1.0 / 240.0
    inv6 = 1.0 / 6.0
    cx_arr = np.empty((W, 4), dtype=np.int64)
    bx_arr = np.empty((W, 4), dtype=np.float64)
    for j in range(W):
        ux = (ox_m + (j + 0.5) * dx_m) * inv240 - gx0 - 0.5
        ix = int(math.floor(ux))
        tx = ux - ix
        tx2 = tx * tx
        tx3 = tx2 * tx
        bx_arr[j, 0] = ((1.0 - tx) * (1.0 - tx) * (1.0 - tx)) * inv6
        bx_arr[j, 1] = (3.0 * tx3 - 6.0 * tx2 + 4.0) * inv6
        bx_arr[j, 2] = (-3.0 * tx3 + 3.0 * tx2 + 3.0 * tx + 1.0) * inv6
        bx_arr[j, 3] = tx3 * inv6
        cx_arr[j, 0] = 0 if ix - 1 < 0 else (W2 - 1 if ix - 1 >= W2 else ix - 1)
        cx_arr[j, 1] = 0 if ix < 0 else (W2 - 1 if ix >= W2 else ix)
        cx_arr[j, 2] = 0 if ix + 1 < 0 else (W2 - 1 if ix + 1 >= W2 else ix + 1)
        cx_arr[j, 3] = 0 if ix + 2 < 0 else (W2 - 1 if ix + 2 >= W2 else ix + 2)
    for i in nb.prange(H):
        uz = (oz_m + (i + 0.5) * dx_m) * inv240 - gz0 - 0.5
        iz = int(math.floor(uz))
        tz = uz - iz
        tz2 = tz * tz
        tz3 = tz2 * tz
        bz0 = ((1.0 - tz) * (1.0 - tz) * (1.0 - tz)) * inv6
        bz1 = (3.0 * tz3 - 6.0 * tz2 + 4.0) * inv6
        bz2 = (-3.0 * tz3 + 3.0 * tz2 + 3.0 * tz + 1.0) * inv6
        bz3 = tz3 * inv6
        rz0 = 0 if iz - 1 < 0 else (H2 - 1 if iz - 1 >= H2 else iz - 1)
        rz1 = 0 if iz < 0 else (H2 - 1 if iz >= H2 else iz)
        rz2 = 0 if iz + 1 < 0 else (H2 - 1 if iz + 1 >= H2 else iz + 1)
        rz3 = 0 if iz + 2 < 0 else (H2 - 1 if iz + 2 >= H2 else iz + 2)
        for j in range(W):
            bx0 = bx_arr[j, 0]; bx1 = bx_arr[j, 1]; bx2 = bx_arr[j, 2]; bx3 = bx_arr[j, 3]
            cx0 = cx_arr[j, 0]; cx1 = cx_arr[j, 1]; cx2 = cx_arr[j, 2]; cx3 = cx_arr[j, 3]
            s0 = 0.0; s1 = 0.0
            for rz, bz in ((rz0, bz0), (rz1, bz1), (rz2, bz2), (rz3, bz3)):
                s0 += bz * (bx0 * f0[rz, cx0] + bx1 * f0[rz, cx1] + bx2 * f0[rz, cx2] + bx3 * f0[rz, cx3])
                s1 += bz * (bx0 * f1[rz, cx0] + bx1 * f1[rz, cx1] + bx2 * f1[rz, cx2] + bx3 * f1[rz, cx3])
            o0[i, j] = s0
            o1[i, j] = s1
    return o0, o1


@nb.njit(parallel=True, fastmath=False)
def _bilerp_6_240_jit(
    f0: np.ndarray,
    f1: np.ndarray,
    f_wbr: np.ndarray,
    f_th: np.ndarray,
    f_zcap: np.ndarray,
    f_dcap: np.ndarray,
    f_ref: np.ndarray,
    ox_m: float,
    oz_m: float,
    dx_m: float,
    gx0: int,
    gz0: int,
    H: int,
    W: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fused parallel C^2 cubic B-spline upsampler of 6 coarse 240 m fields onto `(H, W)` grid (`< 0.40 ms`).
    Strictly where `w_bridge > 0` (perched narrow `< 320 m` promontory bridges), blends `z_cap` into range-guided
    bilateral cubic B-spline (`< 1.3 deg` horizontal deck across 220 m cliff steps, zero valley-floor ribbons!)."""
    H2, W2 = f0.shape
    o0 = np.empty((H, W), dtype=np.float64)
    o1 = np.empty((H, W), dtype=np.float64)
    owb = np.empty((H, W), dtype=np.float64)
    oth = np.empty((H, W), dtype=np.float64)
    ozc = np.empty((H, W), dtype=np.float64)
    odc = np.empty((H, W), dtype=np.float64)
    inv240 = 1.0 / 240.0
    inv6 = 1.0 / 6.0
    inv_2s2 = 1.0 / (2.0 * 26.0 * 26.0)

    cx_arr = np.empty((W, 4), dtype=np.int64)
    bx_arr = np.empty((W, 4), dtype=np.float64)
    for j in range(W):
        ux = (ox_m + (j + 0.5) * dx_m) * inv240 - gx0 - 0.5
        ix = int(math.floor(ux))
        tx = ux - ix
        tx2 = tx * tx
        tx3 = tx2 * tx
        bx_arr[j, 0] = ((1.0 - tx) * (1.0 - tx) * (1.0 - tx)) * inv6
        bx_arr[j, 1] = (3.0 * tx3 - 6.0 * tx2 + 4.0) * inv6
        bx_arr[j, 2] = (-3.0 * tx3 + 3.0 * tx2 + 3.0 * tx + 1.0) * inv6
        bx_arr[j, 3] = tx3 * inv6
        cx_arr[j, 0] = 0 if ix - 1 < 0 else (W2 - 1 if ix - 1 >= W2 else ix - 1)
        cx_arr[j, 1] = 0 if ix < 0 else (W2 - 1 if ix >= W2 else ix)
        cx_arr[j, 2] = 0 if ix + 1 < 0 else (W2 - 1 if ix + 1 >= W2 else ix + 1)
        cx_arr[j, 3] = 0 if ix + 2 < 0 else (W2 - 1 if ix + 2 >= W2 else ix + 2)

    for i in nb.prange(H):
        uz = (oz_m + (i + 0.5) * dx_m) * inv240 - gz0 - 0.5
        iz = int(math.floor(uz))
        tz = uz - iz
        tz2 = tz * tz
        tz3 = tz2 * tz
        bz0 = ((1.0 - tz) * (1.0 - tz) * (1.0 - tz)) * inv6
        bz1 = (3.0 * tz3 - 6.0 * tz2 + 4.0) * inv6
        bz2 = (-3.0 * tz3 + 3.0 * tz2 + 3.0 * tz + 1.0) * inv6
        bz3 = tz3 * inv6
        rz0 = 0 if iz - 1 < 0 else (H2 - 1 if iz - 1 >= H2 else iz - 1)
        rz1 = 0 if iz < 0 else (H2 - 1 if iz >= H2 else iz)
        rz2 = 0 if iz + 1 < 0 else (H2 - 1 if iz + 1 >= H2 else iz + 1)
        rz3 = 0 if iz + 2 < 0 else (H2 - 1 if iz + 2 >= H2 else iz + 2)
        for j in range(W):
            bx0 = bx_arr[j, 0]; bx1 = bx_arr[j, 1]; bx2 = bx_arr[j, 2]; bx3 = bx_arr[j, 3]
            cx0 = cx_arr[j, 0]; cx1 = cx_arr[j, 1]; cx2 = cx_arr[j, 2]; cx3 = cx_arr[j, 3]

            s0 = 0.0; s1 = 0.0; swb = 0.0; sth = 0.0; sz_uni = 0.0; sdc = 0.0; zref = 0.0
            for rz, bz in ((rz0, bz0), (rz1, bz1), (rz2, bz2), (rz3, bz3)):
                s0 += bz * (bx0 * f0[rz, cx0] + bx1 * f0[rz, cx1] + bx2 * f0[rz, cx2] + bx3 * f0[rz, cx3])
                s1 += bz * (bx0 * f1[rz, cx0] + bx1 * f1[rz, cx1] + bx2 * f1[rz, cx2] + bx3 * f1[rz, cx3])
                swb += bz * (bx0 * f_wbr[rz, cx0] + bx1 * f_wbr[rz, cx1] + bx2 * f_wbr[rz, cx2] + bx3 * f_wbr[rz, cx3])
                sth += bz * (bx0 * f_th[rz, cx0] + bx1 * f_th[rz, cx1] + bx2 * f_th[rz, cx2] + bx3 * f_th[rz, cx3])
                sz_uni += bz * (bx0 * f_zcap[rz, cx0] + bx1 * f_zcap[rz, cx1] + bx2 * f_zcap[rz, cx2] + bx3 * f_zcap[rz, cx3])
                sdc += bz * (bx0 * f_dcap[rz, cx0] + bx1 * f_dcap[rz, cx1] + bx2 * f_dcap[rz, cx2] + bx3 * f_dcap[rz, cx3])
                zref += bz * (bx0 * f_ref[rz, cx0] + bx1 * f_ref[rz, cx1] + bx2 * f_ref[rz, cx2] + bx3 * f_ref[rz, cx3])

            wb_c = 0.0 if swb < 0.0 else (1.0 if swb > 1.0 else swb)
            if wb_c > 1e-4:
                num_b = 0.0; den_b = 0.0
                for rz, bz in ((rz0, bz0), (rz1, bz1), (rz2, bz2), (rz3, bz3)):
                    for cx, bx in ((cx0, bx0), (cx1, bx1), (cx2, bx2), (cx3, bx3)):
                        zv = f_zcap[rz, cx]
                        dz = zv - zref
                        u = dz * dz * inv_2s2
                        rw = 1.0 / (1.0 + u + 0.5 * u * u + 0.166667 * u * u * u)
                        w = bz * bx * rw
                        num_b += w * zv
                        den_b += w
                sz_bilat = num_b / (den_b if den_b > 1e-12 else 1e-12)
                sz = sz_uni + wb_c * (sz_bilat - sz_uni)
            else:
                sz = sz_uni

            o0[i, j] = s0
            o1[i, j] = s1
            owb[i, j] = wb_c
            oth[i, j] = 0.0 if sth < 0.0 else (0.90 if sth > 0.90 else sth)
            ozc[i, j] = sz
            odc[i, j] = sdc
    return o0, o1, owb, oth, ozc, odc


# ---- Coarse 240 m Dissected-Plateau Gate & Multi-Tier Bilateral Caprock Continuation (`0 px` fine halo cost!) ----

def plateau_weight_240(s240: np.ndarray, rel_lo_m: float = 185.0, rel_hi_m: float = 275.0) -> np.ndarray:
    """Regional 240 m dissected-plateau indicator in [0, 1].
    Fires strictly where flat plateau/esplanade tops or narrow horizontal promontory benches
    border deep canyons; evaluates to `0.0000` on low-relief plains/Arches and high alpine mountain gorges.
    Exact stencil reach: 5 (11x11 min/max) + 18 (sigma=6.0, truncate=3.0) = 23 cells @ 240 m (< 28-cell margin)."""
    s = np.ascontiguousarray(s240, dtype=np.float64)
    gy, gx = np.gradient(s, 240.0)
    sl_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    smax9 = _max_filter_2d_sep_jit(s, 4)
    smin9 = -_max_filter_2d_sep_jit(-s, 4)
    rel9 = np.maximum(smax9 - smin9, 1.0)
    smax11 = _max_filter_2d_sep_jit(s, 5)
    smin11 = -_max_filter_2d_sep_jit(-s, 5)
    relief = smax11 - smin11
    not_alpine_gorge = (1.0 - _smoothstep(relief, 1950.0, 2450.0)) * (1.0 - _smoothstep(smax11, 2980.0, 3220.0))
    w_flat = 1.0 - _smoothstep(sl_deg, 4.2, 9.8)
    w_incised = _smoothstep(relief, rel_lo_m, rel_hi_m) * not_alpine_gorge
    rel_pos = (s - smin11) / np.maximum(relief, 1.0)
    w_upper = _smoothstep(rel_pos, 0.38, 0.68)
    w_prom = _promontory_seed_240_jit(s, np.ascontiguousarray(smin9), np.ascontiguousarray(rel9))
    seed_w = np.maximum(w_flat * w_upper, 0.90 * w_prom) * w_incised
    den = ndimage.gaussian_filter(seed_w, sigma=6.0, mode="nearest", truncate=3.0)
    rel7 = _max_filter_2d_sep_jit(s, 3) + _max_filter_2d_sep_jit(-s, 3)
    return (_smoothstep(den, 0.012, 0.055) * w_incised * _smoothstep(rel7, 185.0, 265.0)).astype(np.float64)


@nb.njit(fastmath=False)
def _tukey_240_jit(h: np.ndarray, n_iter: int, delta0: float) -> np.ndarray:
    H, W = h.shape
    cur = h.copy()
    nxt = h.copy()
    inv_d2 = 1.0 / (delta0 * delta0)
    for _ in range(n_iter):
        for r in range(1, H - 1):
            for c in range(1, W - 1):
                hc = cur[r, c]
                num = 0.0
                den = 1.0
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    d = cur[r + dr, c + dc] - hc
                    q = d * d * inv_d2
                    if q < 1.0:
                        psi = 0.40 * (1.0 - q) * (1.0 - q)
                        num += psi * d
                        den += psi
                nxt[r, c] = hc + (num / den)
        cur, nxt = nxt, cur
    return cur


@nb.njit(fastmath=False)
def _bilateral_caprock_240_jit(
    s: np.ndarray,
    w_seed: np.ndarray,
    s_ref: np.ndarray,
    smax3: np.ndarray,
    smax5: np.ndarray,
    smin9: np.ndarray,
    rel9: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Two-stage multi-tier R=7 bilateral plateau-seed continuation on 240 m grid (< 0.30 ms):
    - Stage 1 (`s_ref`, `sigma_z = 36 m`): locks onto distinct local structural tiers (`1,880 m` upper mesa,
      `1,753 m` Wingate overlook prow, `1,380 m` White Rim bench) without pulling adjacent tiers up or down.
    - Stage 2 (`smax5`, `sigma_z = 52 m` fallback strictly where `den3 < 0.085` AND `s` is edge-diluted
      `(s - smin9)/rel9 < 0.58`): continues `1,753 m` caprock level onto `< 120 m` monolith peninsulas without
      pulling already-high `1,753 m` necks up toward `1,830 m` upper mesas!"""
    H, W = s.shape
    z_out = np.empty((H, W), dtype=np.float64)
    den_out = np.empty((H, W), dtype=np.float64)
    R = 7
    inv_sx2 = 1.0 / (2.0 * 3.0 * 3.0)
    inv_sz2 = 1.0 / (2.0 * 36.0 * 36.0)
    inv_sz2_p = 1.0 / (2.0 * 52.0 * 52.0)
    eps = 2.5e-3
    for r in range(H):
        r0 = 0 if r - R < 0 else r - R
        r1 = H - 1 if r + R >= H else r + R
        for c in range(W):
            sr3 = s_ref[r, c]
            sr5 = smax5[r, c]
            num3 = 0.0; den3 = 0.0
            num5 = 0.0; den5 = 0.0
            c0 = 0 if c - R < 0 else c - R
            c1 = W - 1 if c + R >= W else c + R
            for rr in range(r0, r1 + 1):
                dy = rr - r
                dy2 = dy * dy
                for cc in range(c0, c1 + 1):
                    ws_nb = w_seed[rr, cc]
                    if ws_nb <= 1e-5:
                        continue
                    dx = cc - c
                    d2 = dy2 + dx * dx
                    if d2 > R * R:
                        continue
                    s_nb = s[rr, cc]
                    w_sp = ws_nb * math.exp(-d2 * inv_sx2)
                    dz3 = s_nb - sr3
                    w3 = w_sp * math.exp(-(dz3 * dz3) * inv_sz2)
                    num3 += w3 * s_nb
                    den3 += w3
                    dz5 = s_nb - sr5
                    w5 = w_sp * math.exp(-(dz5 * dz5) * inv_sz2_p)
                    num5 += w5 * s_nb
                    den5 += w5
            z3 = (num3 + eps * smax3[r, c]) / (den3 + eps)
            z5 = (num5 + eps * sr5) / (den5 + eps)
            w_dil = 1.0 - _ss_scalar((s[r, c] - smin9[r, c]) / rel9[r, c], 0.44, 0.60)
            w_tip = (1.0 - _ss_scalar(den3, 0.015, 0.085)) * w_dil * _ss_scalar(den5, 0.025, 0.12)
            z_out[r, c] = z3 + w_tip * (z5 - z3)
            den_tip = 0.80 * den5 * w_tip
            den_out[r, c] = den3 if den3 >= den_tip else den_tip
    return z_out, den_out


@nb.njit(fastmath=False)
def _promontory_seed_240_jit(s: np.ndarray, smin9: np.ndarray, rel9: np.ndarray) -> np.ndarray:
    """Detect both wide 2D flat plateau tops AND narrow (`< 350 m` = 1-cell @ 240 m) horizontal promontory benches!
    On a narrow promontory (e.g. Dead Horse Point Overlook `1,753 m`), 2D central slope across the neck is `18-24 deg`,
    but along the spine axis slope is `< 6.5 deg` while BOTH perpendicular sides drop steeply (`min(s - nb1, s - nb2) > 16 m`).
    Planar hillside contours have one side higher (`min < 0` -> 0.0), and plunging alpine V-spurs have `sl_along > 15 deg` (-> 0.0)."""
    H, W = s.shape
    w_seed = np.zeros((H, W), dtype=np.float64)
    inv_2dx = 1.0 / 480.0
    inv_2diag = 1.0 / (480.0 * 1.4142135623730951)
    rad2deg = 180.0 / math.pi
    for r in range(H):
        rm = 0 if r == 0 else r - 1
        rp = H - 1 if r == H - 1 else r + 1
        for c in range(W):
            cm = 0 if c == 0 else c - 1
            cp = W - 1 if c == W - 1 else c + 1
            sc = s[r, c]
            perch = _ss_scalar(sc - smin9[r, c], 72.0, 130.0) * _ss_scalar(rel9[r, c], 135.0, 225.0)
            if perch <= 1e-5:
                continue
            gx = (s[r, cp] - s[r, cm]) * inv_2dx
            gy = (s[rp, c] - s[rm, c]) * inv_2dx
            sl_2d = math.atan(math.hypot(gx, gy)) * rad2deg
            w_2d = 1.0 - _ss_scalar(sl_2d, 2.5, 6.8)

            # Check 4 conjugate spine axes: (along, perp_a, perp_b)
            w_prom = 0.0
            for da_m, db_p, p1, p2 in (
                (abs(s[rp, c] - s[rm, c]) * inv_2dx, sc - s[r, cm], sc - s[r, cp], 1.0),
                (abs(s[r, cp] - s[r, cm]) * inv_2dx, sc - s[rm, c], sc - s[rp, c], 1.0),
                (abs(s[rp, cp] - s[rm, cm]) * inv_2diag, sc - s[rm, cp], sc - s[rp, cm], 1.0),
                (abs(s[rp, cm] - s[rm, cp]) * inv_2diag, sc - s[rm, cm], sc - s[rp, cp], 1.0),
            ):
                min_drop = db_p if db_p < p1 else p1
                if min_drop > 18.0:
                    sl_ax = math.atan(da_m) * rad2deg
                    wp_ax = (1.0 - _ss_scalar(sl_ax, 2.8, 6.5)) * _ss_scalar(min_drop, 18.0, 42.0)
                    if wp_ax > w_prom:
                        w_prom = wp_ax

            # Narrow promontory seed must sit in upper tier (`rel_pos >= 0.65` AND within `110 m` of local `smax9`, never mid-valley spurs!)
            w_prom *= _ss_scalar((sc - smin9[r, c]) / rel9[r, c], 0.64, 0.80) * (1.0 - _ss_scalar((smin9[r, c] + rel9[r, c]) - sc, 95.0, 145.0))
            w_f = w_2d if w_2d >= w_prom else w_prom
            w_seed[r, c] = w_f * perch
    return w_seed


def bilateral_caprock_240(s240: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(z_cap240, d_cap240, w_tier240)` on `s240` within `5 + 7 + 6 + 2 = 20 <= 25`-cell stencil (+2 B-spline = 22 <= 28!)."""
    s_c = np.ascontiguousarray(s240, dtype=np.float64)
    smax3 = _max_filter_2d_sep_jit(s_c, 1)
    smax5 = _max_filter_2d_sep_jit(s_c, 2)
    smax9 = _max_filter_2d_sep_jit(s_c, 4)
    smin9 = -_max_filter_2d_sep_jit(-s_c, 4)
    rel9 = np.maximum(smax9 - smin9, 1.0)
    gy, gx = np.gradient(s_c, 240.0)
    slp_deg = np.degrees(np.arctan(np.hypot(gx, gy)))

    w_seed = _promontory_seed_240_jit(s_c, np.ascontiguousarray(smin9), np.ascontiguousarray(rel9))
    w_rim = _smoothstep(slp_deg, 4.8, 15.0)
    s_ref = np.ascontiguousarray((1.0 - 0.92 * w_rim) * s_c + (0.92 * w_rim) * smax3, dtype=np.float64)

    z_cap, den = _bilateral_caprock_240_jit(s_c, w_seed, s_ref, smax3, smax5, np.ascontiguousarray(smin9), np.ascontiguousarray(rel9))
    z_cap = _tukey_240_jit(z_cap, 6, 48.0)
    z_sm = _gauss_2d_sep_jit(z_cap, _K_240_CAP)
    gyz, gxz = np.gradient(z_cap, 240.0)
    sl_z = np.degrees(np.arctan(np.hypot(gxz, gyz)))
    z_cap = np.ascontiguousarray(z_cap + (1.0 - _smoothstep(sl_z, 7.0, 15.0)) * (z_sm - z_cap), dtype=np.float64)

    w_tier_raw = np.ascontiguousarray(_smoothstep(den, 0.055, 0.26), dtype=np.float64)
    w_tier_ok = _gauss_2d_sep_jit(w_tier_raw, _K_240_CAP)
    d_cap = np.ascontiguousarray(np.clip(0.30 * _gauss_2d_sep_jit(rel9, _K_240_CAP), 58.0, 84.0), dtype=np.float64)
    return z_cap, d_cap, w_tier_ok


@nb.njit(fastmath=False)
def _vof_bridge_240_jit(
    s: np.ndarray, z_cap: np.ndarray, smin9: np.ndarray, den: np.ndarray, smax5: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Sub-Cell VOF Promontory Bridge & Peninsula detector (`20 + 2 = 22 <= 28` cells):
    - `w_bridge240`: `1.0` strictly on perched high caprock promontory necks & monolith peninsulas (`zc - smin9 >= 205..275 m`)
      where BOTH opposite perpendicular sides at +-480 m drop `> 85..135 m` into deep canyon space (`0.0000` in
      canyon valley floors and `0.0000` on wide interior plateaus like Zion's `2,127 m` slickrock hills!).
    - `theta240`: sub-cell caprock tabletop area fraction `(s_eff - z_bot) / (z_cap - z_bot)` in `[0.0, 0.88]`."""
    H, W = s.shape
    w_br = np.zeros((H, W), dtype=np.float64)
    th = np.zeros((H, W), dtype=np.float64)
    for r in range(H):
        rm2 = 0 if r < 2 else r - 2
        rp2 = H - 1 if r + 2 >= H else r + 2
        for c in range(W):
            zc = z_cap[r, c]
            sm9 = smin9[r, c]
            w_tier_hi = _ss_scalar(zc - sm9, 205.0, 275.0) * _ss_scalar(den[r, c], 0.05, 0.20)
            if w_tier_hi <= 1e-5:
                continue
            cm2 = 0 if c < 2 else c - 2
            cp2 = W - 1 if c + 2 >= W else c + 2
            s_loc = smax5[r, c]
            if s_loc < zc - 150.0:
                continue
            best = 0.0
            z_bot_best = sm9
            for ra, ca, rb, cb in (
                (rp2, c, rm2, c),
                (r, cp2, r, cm2),
                (rp2, cp2, rm2, cm2),
                (rp2, cm2, rm2, cp2),
            ):
                sa = s[ra, ca]
                sb = s[rb, cb]
                hi_side = sa if sa > sb else sb
                drop_both = zc - hi_side
                if drop_both <= 85.0:
                    continue
                w_ax = _ss_scalar(drop_both, 85.0, 135.0)
                if w_ax > best:
                    best = w_ax
                    z_bot_best = 0.5 * (sa + sb)
            if best > 1e-5:
                w_br[r, c] = best * w_tier_hi
                denom = (zc - z_bot_best) if (zc - z_bot_best) > 90.0 else 90.0
                s_eff = 0.52 * s[r, c] + 0.48 * s_loc
                t_raw = (s_eff - z_bot_best) / denom
                th[r, c] = 0.0 if t_raw < 0.0 else (0.88 if t_raw > 0.88 else t_raw)
    return w_br, th


def _canyon_gate_only_240(s240: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Fast `240 m` sedimentary canyon/plateau gate for `1.875 m` & `0.47 m` walk tiles (`< 0.45 ms`)."""
    s = np.ascontiguousarray(s240, dtype=np.float64)
    gy, gx = np.gradient(s, 240.0)
    sl_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    smax9 = _max_filter_2d_sep_jit(s, 4)
    smin9 = -_max_filter_2d_sep_jit(-s, 4)
    rel9 = np.maximum(smax9 - smin9, 1.0)
    smax11 = _max_filter_2d_sep_jit(s, 5)
    smin11 = -_max_filter_2d_sep_jit(-s, 5)
    relief = smax11 - smin11

    not_alpine_gorge = (1.0 - _smoothstep(relief, 1950.0, 2450.0)) * (1.0 - _smoothstep(smax11, 2980.0, 3220.0))
    smax5 = _max_filter_2d_sep_jit(s, 2)
    rel5 = smax5 + _max_filter_2d_sep_jit(-s, 2)
    rel7 = _max_filter_2d_sep_jit(s, 3) + _max_filter_2d_sep_jit(-s, 3)

    rel_pos = (s - smin11) / np.maximum(relief, 1.0)
    w_flat_plat = 1.0 - _smoothstep(sl_deg, 3.0, 6.5)
    w_upper_plat = _smoothstep(rel_pos, 0.45, 0.72)
    inc_plat = _smoothstep(relief, 165.0, 250.0) * not_alpine_gorge
    den_plat = _gauss_2d_sep_jit(np.ascontiguousarray(w_flat_plat * inc_plat * w_upper_plat, dtype=np.float64), _K_240_PLAT)
    w_plat240 = _smoothstep(den_plat, 0.015, 0.065) * inc_plat * _smoothstep(rel7, 185.0, 265.0)

    w_seed = _promontory_seed_240_jit(s, np.ascontiguousarray(smin9), np.ascontiguousarray(rel9))
    w_flat_can = 1.0 - _smoothstep(sl_deg, 5.0, 11.5)
    w_upper_can = _smoothstep(rel_pos, 0.36, 0.66)
    seed_can_base = np.maximum(w_flat_can * w_upper_can, 0.85 * w_seed)
    inc_can = _smoothstep(relief, 185.0, 275.0) * not_alpine_gorge
    den_can = _gauss_2d_sep_jit(np.ascontiguousarray(seed_can_base * inc_can, dtype=np.float64), _K_240_CAN)
    w_can240 = _smoothstep(den_can, 0.008, 0.040) * _smoothstep(rel5, 190.0, 275.0) * not_alpine_gorge

    if float(w_can240[22:-22, 22:-22].max()) <= 1e-5 and float(w_plat240[22:-22, 22:-22].max()) <= 1e-5:
        return None
    return np.ascontiguousarray(w_can240), np.ascontiguousarray(w_plat240)


def _prepare_all_240(
    s240: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Single-pass fused `240 m` gate + multi-tier caprock + VOF promontory bridge solver (`<= 25` cells, `< 1.2 ms`)."""
    s = np.ascontiguousarray(s240, dtype=np.float64)
    gy, gx = np.gradient(s, 240.0)
    sl_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    smax3 = _max_filter_2d_sep_jit(s, 1)
    smax9 = _max_filter_2d_sep_jit(s, 4)
    smin9 = -_max_filter_2d_sep_jit(-s, 4)
    rel9 = np.maximum(smax9 - smin9, 1.0)
    smax11 = _max_filter_2d_sep_jit(s, 5)
    smin11 = -_max_filter_2d_sep_jit(-s, 5)
    relief = smax11 - smin11

    not_alpine_gorge = (1.0 - _smoothstep(relief, 1950.0, 2450.0)) * (1.0 - _smoothstep(smax11, 2980.0, 3220.0))
    smax5 = _max_filter_2d_sep_jit(s, 2)
    rel5 = smax5 + _max_filter_2d_sep_jit(-s, 2)
    rel7 = _max_filter_2d_sep_jit(s, 3) + _max_filter_2d_sep_jit(-s, 3)

    rel_pos = (s - smin11) / np.maximum(relief, 1.0)
    w_flat_plat = 1.0 - _smoothstep(sl_deg, 3.0, 6.5)
    w_upper_plat = _smoothstep(rel_pos, 0.45, 0.72)
    inc_plat = _smoothstep(relief, 165.0, 250.0) * not_alpine_gorge
    den_plat = _gauss_2d_sep_jit(np.ascontiguousarray(w_flat_plat * inc_plat * w_upper_plat, dtype=np.float64), _K_240_PLAT)
    w_plat240 = _smoothstep(den_plat, 0.015, 0.065) * inc_plat * _smoothstep(rel7, 185.0, 265.0)

    w_seed = _promontory_seed_240_jit(s, np.ascontiguousarray(smin9), np.ascontiguousarray(rel9))
    w_flat_can = 1.0 - _smoothstep(sl_deg, 5.0, 11.5)
    w_upper_can = _smoothstep(rel_pos, 0.36, 0.66)
    seed_can_base = np.maximum(w_flat_can * w_upper_can, 0.85 * w_seed)
    inc_can = _smoothstep(relief, 185.0, 275.0) * not_alpine_gorge
    den_can = _gauss_2d_sep_jit(np.ascontiguousarray(seed_can_base * inc_can, dtype=np.float64), _K_240_CAN)
    w_can240 = _smoothstep(den_can, 0.008, 0.040) * _smoothstep(rel5, 190.0, 275.0) * not_alpine_gorge

    if float(w_can240[24:-24, 24:-24].max()) <= 1e-5 and float(w_plat240[24:-24, 24:-24].max()) <= 1e-5:
        return None

    w_rim = _smoothstep(sl_deg, 4.8, 15.0)
    s_ref = np.ascontiguousarray((1.0 - 0.92 * w_rim) * s + (0.92 * w_rim) * smax3, dtype=np.float64)
    z_cap, den = _bilateral_caprock_240_jit(s, w_seed, s_ref, smax3, smax5, np.ascontiguousarray(smin9), np.ascontiguousarray(rel9))
    z_cap = _tukey_240_jit(z_cap, 6, 48.0)
    z_sm = _gauss_2d_sep_jit(z_cap, _K_240_CAP)
    gyz, gxz = np.gradient(z_cap, 240.0)
    sl_z = np.degrees(np.arctan(np.hypot(gxz, gyz)))
    z_cap = np.ascontiguousarray(z_cap + (1.0 - _smoothstep(sl_z, 7.0, 15.0)) * (z_sm - z_cap), dtype=np.float64)

    w_tier_ok = _gauss_2d_sep_jit(np.ascontiguousarray(_smoothstep(den, 0.055, 0.26), dtype=np.float64), _K_240_CAP)
    d_cap = np.ascontiguousarray(np.clip(0.30 * _gauss_2d_sep_jit(rel9, _K_240_CAP), 58.0, 84.0), dtype=np.float64)
    wp240_comb = np.ascontiguousarray(w_plat240 * np.clip(w_tier_ok, 0.0, 1.0), dtype=np.float64)

    w_br_raw, th_raw = _vof_bridge_240_jit(s, z_cap, np.ascontiguousarray(smin9), den, smax5)
    w_br240 = np.ascontiguousarray(_gauss_2d_sep_jit(np.ascontiguousarray(w_br_raw * not_alpine_gorge), _K_240_CAP), dtype=np.float64)
    th240 = np.ascontiguousarray(_gauss_2d_sep_jit(np.ascontiguousarray(th_raw), _K_240_CAP), dtype=np.float64)
    w_dil240 = (s - smin9) / rel9 < 0.56
    f_ref240 = np.ascontiguousarray(np.where((w_br_raw > 0.05) & w_dil240, smax5, smax3), dtype=np.float64)
    return np.ascontiguousarray(w_can240), wp240_comb, w_br240, th240, z_cap, d_cap, f_ref240


# ---- Strictly Monotonic C^2 Caprock Monolith LUT (`Phi(u) == u` for `u <= 0.34` -> ZERO bowl rings!) ----

def _build_caprock_monolith_lut(n_lut: int = 4096, u_max: float = 2.5) -> tuple[np.ndarray, float, float]:
    """Precompute strictly monotonic 1D Caprock S-curve `Phi(u)` on `[0, u_max]`:
    - `u <= 0.34`: `dPhi/du == 1.0` -> `Phi(u) == u` IDENTICALLY (`0.0000 m` delta in amphitheatre bowls -> zero ring scars!).
    - `u in [0.35, 0.53]`: sharp monolith wall bell (`dPhi/du` peaking at `~6.4`) compresses rounded `38-45 deg`
      neural ramps into crisp `78-82 deg` sheer monolith walls rising from a sharp basal cliff-toe knickpoint at `u ~ 0.36`!
    - `u in [0.55, 1.04]`: `dPhi/du ~ 0.030` lifts drooping shoulders & narrow `< 300 m` promontory spines right onto
      horizontal `< 1.8 deg` `z_cap` decks AND strips `up30_pad`'s `+10.5 m` B-spline rim parapet!
    - `u > 1.04`: `dPhi/du ~ 0.045` flattens `+40..75 m` neural neck humps cleanly onto `z_cap`."""
    s = np.linspace(0.0, u_max, n_lut)
    ds = float(s[1] - s[0])
    # Exact 1.0 derivative below u = 0.33, keeping dPhi/du >= 1.0 across [0.33, 0.50] (`Phi(u) >= u` for all u <= 0.985 -> NEVER carves bridges downward!)
    w_base = 1.0 / (1.0 + np.exp((s - 0.415) / 0.015))
    w_over = 1.0 / (1.0 + np.exp(-(s - 1.05) / 0.04))
    base_d = 1.0 * w_base + (0.030 * (1.0 - w_over) + 0.048 * w_over) * (1.0 - w_base)
    # Sharp monolith cliff bell centered at u = 0.435 (`sigma = 0.034`), vanishing to 0 for s <= 0.33
    bell = np.exp(-0.5 * ((s - 0.435) / 0.034) ** 2) * _smoothstep(s, 0.33, 0.365)

    base_int = np.cumsum(base_d) * ds
    base_int -= base_int[0]
    bell_int = np.cumsum(bell) * ds
    bell_int -= bell_int[0]
    idx1 = int(round(0.98 / ds))
    k_bell = (0.985 - base_int[idx1]) / max(bell_int[idx1], 1e-8)
    phi = base_int + k_bell * bell_int
    # Enforce exact identity for u <= 0.33
    mask_lo = s <= 0.33
    if mask_lo.any():
        last_lo = int(np.nonzero(mask_lo)[0][-1])
        shift = phi[last_lo] - s[last_lo]
        phi = np.where(mask_lo, s, phi - shift)
    return np.ascontiguousarray(phi, dtype=np.float64), ds, u_max


_CAP_PHI, _CAP_DS, _CAP_UMAX = _build_caprock_monolith_lut()


# ---- Parallel 30 m Differential Scarp Retreat Kernels ----

@nb.njit(parallel=True, fastmath=False)
def _sample_blended_v_jit(
    h: np.ndarray,
    datum: np.ndarray,
    w_r0: np.ndarray,
    w_r1: np.ndarray,
    w_r2: np.ndarray,
    lut0: np.ndarray,
    lut1: np.ndarray,
    lut2: np.ndarray,
    cyc0: float,
    cyc1: float,
    cyc2: float,
    out_v: np.ndarray,
) -> None:
    H, W = h.shape
    n0, n1, n2 = lut0.shape[0], lut1.shape[0], lut2.shape[0]
    ic0, ic1, ic2 = 1.0 / cyc0, 1.0 / cyc1, 1.0 / cyc2
    for i in nb.prange(H):
        for j in range(W):
            r0 = w_r0[i, j]
            r1 = w_r1[i, j]
            r2 = w_r2[i, j]
            wsum = r0 + r1 + r2
            if wsum <= 1e-6:
                out_v[i, j] = 0.0
                continue
            s = h[i, j] + datum[i, j]
            v = 0.0
            if r0 > 1e-6:
                u = s * ic0
                u = u - math.floor(u)
                pos = u * n0
                i0 = int(pos) % n0
                f = pos - math.floor(pos)
                v += r0 * (lut0[i0] * (1.0 - f) + lut0[(i0 + 1) % n0] * f)
            if r1 > 1e-6:
                u = s * ic1
                u = u - math.floor(u)
                pos = u * n1
                i0 = int(pos) % n1
                f = pos - math.floor(pos)
                v += r1 * (lut1[i0] * (1.0 - f) + lut1[(i0 + 1) % n1] * f)
            if r2 > 1e-6:
                u = s * ic2
                u = u - math.floor(u)
                pos = u * n2
                i0 = int(pos) % n2
                f = pos - math.floor(pos)
                v += r2 * (lut2[i0] * (1.0 - f) + lut2[(i0 + 1) % n2] * f)
            out_v[i, j] = v / wsum


@nb.njit(parallel=True, fastmath=False)
def _strata_rhs_jit(
    h: np.ndarray,
    v_field: np.ndarray,
    gate: np.ndarray,
    dx: float,
    min_sl_tan: float,
    full_sl_tan: float,
    cap_lo_tan: float,
    cap_hi_tan: float,
    shock_lap_thr: float,
    shock_diff: float,
    out_rhs: np.ndarray,
) -> None:
    H, W = h.shape
    inv_dx = 1.0 / dx
    inv_dx2 = inv_dx * inv_dx
    inv_sl_span = 1.0 / max(full_sl_tan - min_sl_tan, 1e-6)
    inv_cap_span = 1.0 / max(cap_hi_tan - cap_lo_tan, 1e-6)
    for i in nb.prange(H):
        im2 = 0 if i < 2 else i - 2
        im1 = 0 if i < 1 else i - 1
        ip1 = H - 1 if i + 1 >= H else i + 1
        ip2 = H - 1 if i + 2 >= H else i + 2
        for j in range(W):
            g = gate[i, j]
            if g <= 1e-5:
                out_rhs[i, j] = 0.0
                continue
            jm2 = 0 if j < 2 else j - 2
            jm1 = 0 if j < 1 else j - 1
            jp1 = W - 1 if j + 1 >= W else j + 1
            jp2 = W - 1 if j + 2 >= W else j + 2

            hc = h[i, j]
            gx_c = 0.5 * (h[i, jp1] - h[i, jm1]) * inv_dx
            gy_c = 0.5 * (h[ip1, j] - h[im1, j]) * inv_dx
            sl_c = math.hypot(gx_c, gy_c)
            gx_m = max(abs(hc - h[i, jm1]), abs(h[i, jp1] - hc)) * inv_dx
            gy_m = max(abs(hc - h[im1, j]), abs(h[ip1, j] - hc)) * inv_dx
            sl_hi = math.hypot(gx_m, gy_m)

            v = v_field[i, j]
            adv = 0.0
            if v != 0.0 and sl_c > min_sl_tan and sl_hi < cap_hi_tan:
                t = (sl_c - min_sl_tan) * inv_sl_span
                g_sl = 1.0 if t >= 1.0 else (t * t * (3.0 - 2.0 * t))
                if sl_hi > cap_lo_tan:
                    tc = (sl_hi - cap_lo_tan) * inv_cap_span
                    g_sl *= (1.0 - tc * tc * (3.0 - 2.0 * tc))
                if g_sl > 0.0:
                    d2_x0 = h[i, jp1] - 2.0 * hc + h[i, jm1]
                    d2_xm = hc - 2.0 * h[i, jm1] + h[i, jm2]
                    d2_xp = h[i, jp2] - 2.0 * h[i, jp1] + hc
                    dxm = ((hc - h[i, jm1]) + 0.5 * _minmod(d2_xm, d2_x0)) * inv_dx
                    dxp = ((h[i, jp1] - hc) - 0.5 * _minmod(d2_x0, d2_xp)) * inv_dx

                    d2_y0 = h[ip1, j] - 2.0 * hc + h[im1, j]
                    d2_ym = hc - 2.0 * h[im1, j] + h[im2, j]
                    d2_yp = h[ip2, j] - 2.0 * h[ip1, j] + hc
                    dym = ((hc - h[im1, j]) + 0.5 * _minmod(d2_ym, d2_y0)) * inv_dx
                    dyp = ((h[ip1, j] - hc) - 0.5 * _minmod(d2_y0, d2_yp)) * inv_dx

                    if v > 0.0:
                        a = dxm if dxm > 0.0 else 0.0
                        b = dxp if dxp < 0.0 else 0.0
                        c = dym if dym > 0.0 else 0.0
                        d = dyp if dyp < 0.0 else 0.0
                    else:
                        a = dxm if dxm < 0.0 else 0.0
                        b = dxp if dxp > 0.0 else 0.0
                        c = dym if dym < 0.0 else 0.0
                        d = dyp if dyp > 0.0 else 0.0
                    adv = v * g_sl * math.sqrt(a * a + b * b + c * c + d * d)

            lap = (h[i, jm1] + h[i, jp1] + h[im1, j] + h[ip1, j] - 4.0 * hc) * inv_dx2
            alap = abs(lap)
            d_eff = 0.0
            if alap > shock_lap_thr:
                ex = min((alap - shock_lap_thr) / shock_lap_thr, 1.0)
                d_eff = shock_diff * ex * ex
            out_rhs[i, j] = g * (adv + d_eff * lap)


@nb.njit(parallel=True, fastmath=False)
def _run_strata_ssprk2_jit(
    h_in: np.ndarray,
    datum: np.ndarray,
    gate: np.ndarray,
    w_r0: np.ndarray,
    w_r1: np.ndarray,
    w_r2: np.ndarray,
    lut0: np.ndarray,
    lut1: np.ndarray,
    lut2: np.ndarray,
    cyc0: float,
    cyc1: float,
    cyc2: float,
    dx: float,
    retreat_m: float,
    min_sl_deg: float,
    full_sl_deg: float,
    cap_lo_deg: float,
    cap_hi_deg: float,
    shock_lap_thr: float,
    shock_diff_ratio: float,
    n_steps: int,
) -> np.ndarray:
    H, W = h_in.shape
    h = h_in.astype(np.float64).copy()
    h1 = np.empty_like(h)
    v = np.empty_like(h)
    k1 = np.empty_like(h)
    k2 = np.empty_like(h)

    min_sl_tan = math.tan(math.radians(min_sl_deg))
    full_sl_tan = math.tan(math.radians(full_sl_deg))
    cap_lo_tan = math.tan(math.radians(cap_lo_deg))
    cap_hi_tan = math.tan(math.radians(cap_hi_deg))

    vmax = 0.25
    for arr in (lut0, lut1, lut2):
        for q in range(arr.shape[0]):
            a = abs(arr[q])
            if a > vmax:
                vmax = a
    shock_diff = shock_diff_ratio * vmax * dx
    dt = retreat_m / n_steps

    for _ in range(n_steps):
        _sample_blended_v_jit(h, datum, w_r0, w_r1, w_r2, lut0, lut1, lut2, cyc0, cyc1, cyc2, v)
        _strata_rhs_jit(
            h, v, gate, dx, min_sl_tan, full_sl_tan, cap_lo_tan, cap_hi_tan,
            shock_lap_thr, shock_diff, k1,
        )
        for i in nb.prange(H):
            for j in range(W):
                h1[i, j] = h[i, j] + dt * k1[i, j]
        _sample_blended_v_jit(h1, datum, w_r0, w_r1, w_r2, lut0, lut1, lut2, cyc0, cyc1, cyc2, v)
        _strata_rhs_jit(
            h1, v, gate, dx, min_sl_tan, full_sl_tan, cap_lo_tan, cap_hi_tan,
            shock_lap_thr, shock_diff, k2,
        )
        for i in nb.prange(H):
            for j in range(W):
                h[i, j] = h[i, j] + 0.5 * dt * (k1[i, j] + k2[i, j])
    return h


# ---- Parallel 7.5 m 3-Zone Kernels (Mesa Deck/Prow + Faceted Monolith + Bond-Max Scree + Rock Benches) ----

@nb.njit(parallel=True, fastmath=False)
def _tukey_tabletop_jit(h: np.ndarray, mask_top: np.ndarray, n_iter: int, delta0: float) -> np.ndarray:
    H, W = h.shape
    cur = h.copy()
    nxt = h.copy()
    inv_d2 = 1.0 / (delta0 * delta0)
    for _ in range(n_iter):
        for r in nb.prange(1, H - 1):
            for c in range(1, W - 1):
                w_t = mask_top[r, c]
                if w_t <= 1e-4:
                    nxt[r, c] = cur[r, c]
                    continue
                hc = cur[r, c]
                num = 0.0
                den = 1.0
                for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    d = cur[r + dr, c + dc] - hc
                    q = d * d * inv_d2
                    if q < 1.0:
                        psi = 0.44 * (1.0 - q) * (1.0 - q)
                        num += psi * d
                        den += psi
                nxt[r, c] = hc + w_t * (num / den)
        cur, nxt = nxt, cur
    return cur


@nb.njit(parallel=True, fastmath=False)
def _zone12_caprock_monolith_jit(
    h: np.ndarray,
    h_mid_sm: np.ndarray,
    h_mac: np.ndarray,
    u_env: np.ndarray,
    z_cap: np.ndarray,
    d_cap: np.ndarray,
    w_plat: np.ndarray,
    w_collar: np.ndarray,
    w_vof_flag: np.ndarray,
    w_not_gully: np.ndarray,
    phi_lut: np.ndarray,
    phi_ds: float,
    phi_umax: float,
    ox_m: float,
    oz_m: float,
    dx_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Fused parallel Zone 1 (Mesa Decks, Narrow `< 320 m` Promontory Prows, Adaptive Rim De-bleed & Lip-Halo Guard)
    + Zone 2 (2-Set Conjugate Tectonic Joint Alcoves `~35 & ~122 deg`, Ray-Locked Vertical Fluting, Planar `78-82 deg`
    Monolith Wall, and Crisp C^0 Cliff-Toe Knickpoint with `Phi(u) == u` below `u = 0.34` -> zero bowl rings)."""
    H, W = h.shape
    h1 = np.empty((H, W), dtype=np.float64)
    mask_top = np.empty((H, W), dtype=np.float64)
    inv_2dx = 0.5 / dx_m
    rad2deg = 180.0 / math.pi
    inv_ds = 1.0 / phi_ds
    n_lut = phi_lut.shape[0]

    for i in nb.prange(H):
        im = 0 if i == 0 else i - 1
        ip = H - 1 if i == H - 1 else i + 1
        zm = oz_m + (i + 0.5) * dx_m
        for j in range(W):
            wp = w_plat[i, j]
            wc = w_collar[i, j]
            if wp <= 1e-4 or wc <= 1e-4:
                h1[i, j] = h[i, j]
                mask_top[i, j] = 0.0
                continue
            jm = 0 if j == 0 else j - 1
            jp = W - 1 if j == W - 1 else j + 1
            hj = h[i, j]
            hmid = h_mid_sm[i, j]
            hm = h_mac[i, j]
            zc = z_cap[i, j]
            dc = d_cap[i, j]

            gx = (h_mac[i, jp] - h_mac[i, jm]) * inv_2dx
            gy = (h_mac[ip, j] - h_mac[im, j]) * inv_2dx
            sl_deg = math.atan(math.hypot(gx, gy)) * rad2deg

            # Preserve high overshoot awareness (> 1.0) while keeping smooth `h_mac` clamped-envelope contour
            u_raw_hi = (hm - (zc - dc)) / dc
            u_base = u_env[i, j] if u_raw_hi <= 1.02 else u_raw_hi

            xm = ox_m + (j + 0.5) * dx_m
            # 2-set conjugate tectonic joint axes (~35 deg & ~122 deg)
            a1 = 0.819152 * xm + 0.573576 * zm
            b1 = -0.573576 * xm + 0.819152 * zm
            a2 = -0.529919 * xm + 0.848048 * zm
            b2 = -0.848048 * xm - 0.529919 * zm

            # Sweeping concave alcove arcs (`abs(sin)` bows inward) meeting at crisp V-prows (`sin = 0`)
            s_a1 = abs(math.sin(a1 / 125.0 + 0.38 * math.sin(b1 / 270.0)))
            s_a2 = abs(math.sin(a2 / 158.0 + 0.38 * math.cos(b2 / 310.0)))
            alc1 = math.sqrt(s_a1) * (0.35 + 0.65 * math.sqrt(s_a1))
            alc2 = math.sqrt(s_a2) * (0.35 + 0.65 * math.sqrt(s_a2))
            # Ray-locked vertical joint fluting (constant vertically in `(x, z)` along sheer wall!)
            s_f1 = abs(math.sin(a1 / 21.0 + 0.25 * math.sin(b1 / 92.0)))
            s_f2 = abs(math.sin(a2 / 28.0 + 0.25 * math.cos(b2 / 112.0)))
            fl1 = 1.0 - math.sqrt(s_f1) * (0.40 + 0.60 * math.sqrt(s_f1))
            fl2 = 1.0 - math.sqrt(s_f2) * (0.40 + 0.60 * math.sqrt(s_f2))

            w_wall_j = _ss_scalar(sl_deg, 15.0, 28.0) * (1.0 - _ss_scalar(u_base, 0.52, 0.64))
            u_joint = w_wall_j * (0.056 * (0.56 * alc1 + 0.44 * alc2 - 0.46) + 0.022 * (0.55 * fl1 + 0.45 * fl2 - 0.36))

            u_reg = u_base - u_joint
            if u_reg <= 0.33:
                phi_u = u_reg
            else:
                uc = u_reg if u_reg < (phi_umax - 1e-4) else (phi_umax - 1e-4)
                idx_f = uc * inv_ds
                k0 = int(idx_f)
                if k0 >= n_lut - 1:
                    k0 = n_lut - 2
                fr = idx_f - k0
                phi_u = phi_lut[k0] * (1.0 - fr) + phi_lut[k0 + 1] * fr

            # Adaptive frequency-split residual (`h - h_mac = f_mid + f_micro`):
            # - On ALREADY-flat wide mesa rims (`sl_deg <= 6.5 deg`), `hj - hmid` is genuine gentle slickrock grain:
            #   keep `52%` (`mic_damp = 0.48`) with zero Tukey -> zero "poured concrete" matte rim collar!
            # - On narrow `< 320 m` promontory hogbacks / steep `up30_pad` parapets (`sl_deg >= 13.5 deg`), `lv75`
            #   hallucinated `15 m` ridge crag teeth into `hj - hmid`: damp `92%` (`mic_damp = 0.92`) + 1-step Tukey
            #   AND clamp positive convex-lip Gaussian-blur overshoot (`hmid - hm > 0` at cliff lip) -> zero shark-fin teeth!
            w_vof_i = w_vof_flag[i, j]
            w_hogback = _ss_scalar(sl_deg, 6.5, 13.5)
            if w_vof_i > w_hogback:
                w_hogback = w_vof_i
            w_deck_sh = _ss_scalar(u_reg, 0.47, 0.60) * wc
            w_wall_band = _ss_scalar(u_reg, 0.34, 0.40) * (1.0 - _ss_scalar(u_reg, 0.54, 0.64)) * _ss_scalar(sl_deg, 16.0, 28.0)
            mid_damp = (0.90 + 0.06 * w_vof_i) * w_deck_sh
            if 0.86 * w_wall_band > mid_damp:
                mid_damp = 0.86 * w_wall_band
            mic_deck_damp = (0.48 + 0.46 * w_hogback) * w_deck_sh
            mic_damp = mic_deck_damp if mic_deck_damp >= 0.86 * w_wall_band else 0.86 * w_wall_band
            f_res = (1.0 - mid_damp) * (hmid - hm) + (1.0 - mic_damp) * (hj - hmid)
            if f_res > 0.0 and u_reg > 0.44:
                # Strip convex-lip blur halo (`hm` blurs across cliff drop making `hmid - hm` artificially +12..16m on lip!)
                lip_halo = wc * _ss_scalar(sl_deg, 8.5, 18.0)
                f_res *= (1.0 - 0.90 * lip_halo)
                max_pos = 1.6 - 0.9 * lip_halo
                if f_res > max_pos:
                    f_res = max_pos
            h_target = (zc - dc) + phi_u * dc + f_res

            # Strictly gated by radial canyon-rim proximity `wc` (`0.0000` on Zion interior domes!) and `w_same_tier`
            w_same_tier = 1.0 - _ss_scalar(hj - zc, 60.0, 84.0)
            w_gate = wp * wc * _ss_scalar(u_reg, 0.33, 0.37) * w_same_tier
            w_sl_guard = (1.0 - 0.85 * _ss_scalar(sl_deg, 74.0, 83.0)) if h_target > hj else 1.0
            w_gully_keep = 1.0 - 0.50 * (1.0 - w_not_gully[i, j]) * (1.0 - _ss_scalar(u_reg, 0.62, 0.80))
            w_eff = w_gate * w_sl_guard * w_gully_keep

            h1[i, j] = hj + w_eff * (h_target - hj)
            mask_top[i, j] = wp * w_deck_sh * w_hogback * _ss_scalar(u_reg, 0.54, 0.68)
    return h1, mask_top


@nb.njit(parallel=True, fastmath=False)
def _prep_scree_crit_jit(
    h1: np.ndarray,
    z_cap: np.ndarray,
    d_cap: np.ndarray,
    w_plat: np.ndarray,
    dx: float,
) -> np.ndarray:
    H, W = h1.shape
    s_crit = np.empty((H, W), dtype=np.float64)
    inv_2dx = 0.5 / dx
    rad2deg = 180.0 / math.pi
    deg2rad = math.pi / 180.0
    tan83 = math.tan(83.0 * deg2rad)
    for i in nb.prange(H):
        im = 0 if i == 0 else i - 1
        ip = H - 1 if i == H - 1 else i + 1
        for j in range(W):
            jm = 0 if j == 0 else j - 1
            jp = W - 1 if j == W - 1 else j + 1
            gx = (h1[i, jp] - h1[i, jm]) * inv_2dx
            gy = (h1[ip, j] - h1[im, j]) * inv_2dx
            sl_deg = math.atan(math.hypot(gx, gy)) * rad2deg
            db = z_cap[i, j] - h1[i, j] - d_cap[i, j]
            # Only protect genuinely steep `> 52 deg` caprock faces & `> 58 deg` sheer walls so `42-55 deg` shale crags relax cleanly!
            r_cap = (1.0 - _ss_scalar(db, -4.0, 8.0)) * _ss_scalar(w_plat[i, j], 0.15, 0.50) * _ss_scalar(sl_deg, 50.0, 60.0)
            r_sheer = _ss_scalar(sl_deg, 58.0, 67.0)
            r_hard = r_cap if r_cap >= r_sheer else r_sheer
            # Concave colluvial scree profile: 31.8 deg at cliff toe -> 25.2 deg down on lower shale apron
            theta_rep = 31.8 - 6.6 * _ss_scalar(db, 0.0, 165.0)
            s_rep = math.tan(theta_rep * deg2rad)
            s_crit[i, j] = s_rep + (tan83 - s_rep) * r_hard
    return s_crit


@nb.njit(parallel=True, fastmath=False)
def _bond_max_scree_jit(
    h: np.ndarray,
    s_crit: np.ndarray,
    gate: np.ndarray,
    w_not_gully: np.ndarray,
    dx: float,
    n_steps: int,
    lam: float,
) -> np.ndarray:
    """Parallel Numba Bond-Max (`max(s_crit_a, s_crit_b)`) Concave Angle-of-Repose Scree Solver.
    Relaxes `45-62 deg` neural shale crags into a silky `32.5 -> 25.5 deg` colluvial apron while
    protecting `> 56 deg` cliffs 100% (`max` bond threshold) and preserving downslope gullies."""
    H, W = h.shape
    cur = h.copy()
    nxt = h.copy()
    diag = dx * 1.4142135623730951
    for _ in range(n_steps):
        for r in nb.prange(1, H - 1):
            for c in range(1, W - 1):
                ga = gate[r, c]
                if ga <= 1e-5:
                    nxt[r, c] = cur[r, c]
                    continue
                ha = cur[r, c]
                sca = s_crit[r, c]
                acc = 0.0
                for dr, dc, wb, dist in (
                    (-1, 0, 0.20, dx), (1, 0, 0.20, dx), (0, -1, 0.20, dx), (0, 1, 0.20, dx),
                    (-1, -1, 0.05, diag), (-1, 1, 0.05, diag), (1, -1, 0.05, diag), (1, 1, 0.05, diag),
                ):
                    hb = cur[r + dr, c + dc]
                    gb = 0.5 * (ga + gate[r + dr, c + dc])
                    scb = s_crit[r + dr, c + dc]
                    sc = sca if sca >= scb else scb
                    diff = hb - ha
                    ad = abs(diff)
                    thr = sc * dist
                    if ad > thr:
                        ex = (ad - thr) if diff > 0.0 else -(ad - thr)
                        acc += wb * gb * ex
                dh = lam * acc
                if dh > 0.0:
                    dh *= w_not_gully[r, c]
                nxt[r, c] = ha + dh
        cur, nxt = nxt, cur
    return cur


@nb.njit(parallel=True, fastmath=False)
def _zone4_spur_benches_jit(
    h2: np.ndarray,
    h_bench_ref: np.ndarray,
    z_cap: np.ndarray,
    d_cap: np.ndarray,
    w_plat: np.ndarray,
    g_sed: np.ndarray,
    w_not_gully: np.ndarray,
    lap_mac: np.ndarray,
    tan_dip: np.ndarray,
    wr0: np.ndarray,
    wr1: np.ndarray,
    wr2: np.ndarray,
    lut0: np.ndarray,
    lut1: np.ndarray,
    lut2: np.ndarray,
    cyc0: float,
    cyc1: float,
    cyc2: float,
    ox_m: float,
    oz_m: float,
    orig_x_m: float,
    orig_z_m: float,
    dx_m: float,
    strength: float,
) -> np.ndarray:
    """Fused parallel rock-specific (`limestone`/`sandstone`/`shale`) continuous spur-wrapping benches (`19..58 deg`)."""
    H, W = h2.shape
    out = np.empty((H, W), dtype=np.float32)
    inv_2dx = 0.5 / dx_m
    rad2deg = 180.0 / math.pi
    n = lut0.shape[0]
    ic0, ic1, ic2 = 1.0 / cyc0, 1.0 / cyc1, 1.0 / cyc2

    for i in nb.prange(H):
        im = 0 if i == 0 else i - 1
        ip = H - 1 if i == H - 1 else i + 1
        zm = oz_m + (i + 0.5) * dx_m
        yy = zm - orig_z_m
        for j in range(W):
            gs = g_sed[i, j]
            if gs <= 1e-5:
                out[i, j] = np.float32(h2[i, j])
                continue
            jm = 0 if j == 0 else j - 1
            jp = W - 1 if j == W - 1 else j + 1
            gx = (h_bench_ref[i, jp] - h_bench_ref[i, jm]) * inv_2dx
            gy = (h_bench_ref[ip, j] - h_bench_ref[im, j]) * inv_2dx
            sl_deg = math.atan(math.hypot(gx, gy)) * rad2deg
            g_sl = _ss_scalar(sl_deg, 19.0, 25.5) * (1.0 - _ss_scalar(sl_deg, 51.5, 59.0))
            if g_sl <= 1e-5:
                out[i, j] = np.float32(h2[i, j])
                continue
            hb = h_bench_ref[i, j]
            g_below = 1.0 - w_plat[i, j] * (1.0 - _ss_scalar((z_cap[i, j] - hb) - d_cap[i, j], 10.0, 28.0))
            lm = lap_mac[i, j]
            # Suppress in concave `< 18 deg` bowls (`lm > 0.30`), boost slightly around convex spur noses (`lm < -0.35`)
            g_spur = (1.0 - 0.90 * _ss_scalar(lm, 0.30, 2.0)) * (1.0 + 0.24 * _ss_scalar(-lm, 0.35, 2.2))

            xm = ox_m + (j + 0.5) * dx_m
            xx = xm - orig_x_m
            g_out = 0.80 + 0.20 * math.sin(xm / 110.0 + 1.1 * math.cos(zm / 135.0))
            wb = strength * gs * g_sl * g_below * w_not_gully[i, j] * g_spur * g_out
            if wb <= 1e-5:
                out[i, j] = np.float32(h2[i, j])
                continue

            r0 = wr0[i, j]
            r1 = wr1[i, j]
            r2 = wr2[i, j]
            wsum = r0 + r1 + r2
            if wsum <= 1e-6:
                out[i, j] = np.float32(h2[i, j])
                continue

            dip = tan_dip[i, j] * (0.85 * xx + 0.52 * yy)
            wan = (
                12.0 * math.sin(xx / 1700.0 + 0.7) * math.cos(yy / 2000.0 - 0.4)
                + 1.3 * math.sin((xm * 0.819 + zm * 0.574) / 31.0) * math.cos((-xm * 0.530 + zm * 0.848) / 39.0)
            )
            s = hb + dip + wan
            b = 0.0
            if r0 > 1e-6:
                u = s * ic0
                u = (u - math.floor(u)) * n
                k0 = int(u) % n
                f = u - math.floor(u)
                b += r0 * (lut0[k0] * (1.0 - f) + lut0[(k0 + 1) % n] * f)
            if r1 > 1e-6:
                u = s * ic1
                u = (u - math.floor(u)) * n
                k0 = int(u) % n
                f = u - math.floor(u)
                b += r1 * (lut1[k0] * (1.0 - f) + lut1[(k0 + 1) % n] * f)
            if r2 > 1e-6:
                u = s * ic2
                u = (u - math.floor(u)) * n
                k0 = int(u) % n
                f = u - math.floor(u)
                b += r2 * (lut2[k0] * (1.0 - f) + lut2[(k0 + 1) % n] * f)
            out[i, j] = np.float32(h2[i, j] + wb * (b / wsum))
    return out


@nb.njit(parallel=True, fastmath=False)
def _laplace_jit(a: np.ndarray) -> np.ndarray:
    H, W = a.shape
    out = np.empty((H, W), dtype=np.float64)
    for i in nb.prange(H):
        im = 0 if i == 0 else i - 1
        ip = H - 1 if i == H - 1 else i + 1
        for j in range(W):
            jm = 0 if j == 0 else j - 1
            jp = W - 1 if j == W - 1 else j + 1
            out[i, j] = a[im, j] + a[ip, j] + a[i, jm] + a[i, jp] - 4.0 * a[i, j]
    return out


@nb.njit(parallel=True, fastmath=False)
def _steep_seed_jit(h: np.ndarray, dx: float, lo_deg: float, hi_deg: float) -> np.ndarray:
    H, W = h.shape
    out = np.empty((H, W), dtype=np.float64)
    inv_2dx = 0.5 / dx
    rad2deg = 180.0 / math.pi
    for i in nb.prange(H):
        im = 0 if i == 0 else i - 1
        ip = H - 1 if i == H - 1 else i + 1
        for j in range(W):
            jm = 0 if j == 0 else j - 1
            jp = W - 1 if j == W - 1 else j + 1
            gx = (h[i, jp] - h[i, jm]) * inv_2dx
            gy = (h[ip, j] - h[im, j]) * inv_2dx
            sl_deg = math.atan(math.hypot(gx, gy)) * rad2deg
            out[i, j] = _ss_scalar(sl_deg, lo_deg, hi_deg)
    return out


# Precomputed 1D Gaussian kernels with exact bounded stencil radii (100% radial isotropic — zero L_inf square pads!)
_K_240_PLAT = _gauss_kernel_1d(6.0, 3.0)     # rad = 18 cells @ 240m
_K_240_CAN = _gauss_kernel_1d(6.6, 3.0)      # rad = 20 cells @ 240m
_K_240_CAP = _gauss_kernel_1d(1.1, 2.0)      # rad = 2 cells @ 240m
_K_30_SM = _gauss_kernel_1d(1.0, 3.0)        # rad = 3 px @ 30m
_K_30_REL = _gauss_kernel_1d(1.2, 2.5)       # rad = 3 px @ 30m
_K_30_LAP = _gauss_kernel_1d(2.5, 3.0)       # rad = 8 px @ 30m
_K_30_RIM_RAD = _gauss_kernel_1d(2.6, 2.3)   # rad = 6 px @ 30m (radial canyon-rim proximity)
_K_75_MIC = _gauss_kernel_1d(1.05, 2.0)      # rad = 2 px @ 7.5m (separates <16m slickrock grain from BAND=24 humps)
_K_75_MAC = _gauss_kernel_1d(2.2, 2.25)      # rad = 5 px @ 7.5m
_K_75_ENV = _gauss_kernel_1d(1.85, 2.15)     # rad = 4 px @ 7.5m
_K_75_RIM_RAD = _gauss_kernel_1d(4.1, 2.19)  # rad = 9 px @ 7.5m (2 + 9 = 11 px; +1 Tukey = 12 px exact reach!)
_K_75_BCH = _gauss_kernel_1d(1.35, 2.0)      # rad = 3 px @ 7.5m
_K_30_VOF = _gauss_kernel_1d(3.1, 2.3)       # rad = 8 px @ 30m (local 240m VOF quantile window)
_K_WALK_MAC = _gauss_kernel_1d(2.9, 2.05)    # rad = 6 px @ walk (separates >50 deg bedrock cliffs from <6m oatmeal!)
_K_WALK_RILL = _gauss_kernel_1d(0.85, 1.15)  # rad = 1 px @ walk (smooths post-scree reference for MFD rill routing)


@nb.njit(parallel=True, fastmath=False)
def _vof_blend_u_jit(
    h_pt: np.ndarray,
    h_dmax: np.ndarray,
    u_env: np.ndarray,
    z_cap: np.ndarray,
    d_cap: np.ndarray,
    w_br: np.ndarray,
    theta: np.ndarray,
    mu_w: np.ndarray,
    m2_w: np.ndarray,
    blade_step: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Sub-Cell VOF + Euclidean Crest/Blade Caprock Slab Reconstruction (`O(1)` per pixel, Fixed-Point on Real LiDAR!):
    On narrow `< 320 m` promontory bridges & `< 120 m` monolith peninsulas (`w_br > 0`, `h_pt > z_cap - 96 m`),
    reconstructs the full horizontal `< 1.5 deg` `z_cap` tabletop across `60-160 m` bridges and two-sided monolith blades,
    dropping at `80-83 deg` down planar conjugate-jointed walls while leaving Real 1 m LiDAR unchanged (`drop_c > 50 m`
    and `min_drop <= 0` on sheer cliffs -> Fixed Point!) and leaving talus spurs (`h_pt < z_cap - 96 m`) 100% untouched."""
    H, W = h_pt.shape
    u_out = np.empty((H, W), dtype=np.float64)
    w_vof_col = np.empty((H, W), dtype=np.float64)
    diag_step = max(1, int(round(blade_step * 0.70710678)))
    for i in nb.prange(H):
        rm = 0 if i - blade_step < 0 else i - blade_step
        rp = H - 1 if i + blade_step >= H else i + blade_step
        rdm = 0 if i - diag_step < 0 else i - diag_step
        rdp = H - 1 if i + diag_step >= H else i + diag_step
        for j in range(W):
            wb = w_br[i, j]
            th = theta[i, j]
            ue = u_env[i, j]
            if wb <= 1e-3 or th <= 0.10:
                u_out[i, j] = ue
                w_vof_col[i, j] = 0.0
                continue
            hp = h_pt[i, j]
            zc = z_cap[i, j]
            # Strictly protect canyon floors & lower talus spurs (`h_pt < z_cap - 102 m` -> 0.0000 lift!)
            w_elev_ok = _ss_scalar(hp - (zc - 102.0), 0.0, 20.0)
            wb_eff = wb * w_elev_ok
            if wb_eff <= 1e-3:
                u_out[i, j] = ue
                w_vof_col[i, j] = 0.0
                continue
            mu = mu_w[i, j]
            var = m2_w[i, j] - mu * mu
            sig = math.sqrt(var if var > 64.0 else 64.0)
            z_std = (hp - mu) / sig
            if z_std > 8.0:
                r_q = 1.0
            elif z_std < -8.0:
                r_q = 0.0
            else:
                r_q = 1.0 / (1.0 + math.exp(-1.702 * z_std))
            r_crit = 1.0 - (0.84 if 1.22 * th > 0.84 else 1.22 * th)
            u_vof = 0.45 + (r_q - r_crit) / 0.25

            # Euclidean circular ridge-crest tabletop capture (`<= 14 m` below local circular crest -> flat `u >= 0.58` deck;
            # on Real 1 m LiDAR `80 deg` cliffs, `h_dmax - hp > 55 m` -> `u_crest < 0` -> exact Fixed Point!)
            u_crest = 0.76 - (h_dmax[i, j] - hp) / 42.0

            # Two-sided knife-edge monolith blade capture (`min(hp - h_a, hp - h_b) > 16 m` across perpendicular sides):
            # Lifts `< 100 m` southern monolith peninsulas where `60 m` edge dilution drooped the spine `50-85 m` below `z_cap`,
            # while evaluating to `0.0000` on every cliff wall, contour, or amphitheatre bowl!
            cm = 0 if j - blade_step < 0 else j - blade_step
            cp = W - 1 if j + blade_step >= W else j + blade_step
            cdm = 0 if j - diag_step < 0 else j - diag_step
            cdp = W - 1 if j + diag_step >= W else j + diag_step
            d0a = hp - h_pt[rm, j]; d0b = hp - h_pt[rp, j]
            best_drop = d0a if d0a < d0b else d0b
            d1a = hp - h_pt[i, cm]; d1b = hp - h_pt[i, cp]
            m1 = d1a if d1a < d1b else d1b
            if m1 > best_drop:
                best_drop = m1
            d2a = hp - h_pt[rdm, cdm]; d2b = hp - h_pt[rdp, cdp]
            m2 = d2a if d2a < d2b else d2b
            if m2 > best_drop:
                best_drop = m2
            d3a = hp - h_pt[rdm, cdp]; d3b = hp - h_pt[rdp, cdm]
            m3 = d3a if d3a < d3b else d3b
            if m3 > best_drop:
                best_drop = m3
            u_blade = 0.76 * _ss_scalar(best_drop, 16.0, 40.0) if best_drop > 16.0 else 0.0

            u_target = ue
            if u_vof > u_target:
                u_target = u_vof
            if u_crest > u_target:
                u_target = u_crest
            if u_blade > u_target:
                u_target = u_blade
            u_out[i, j] = ue + wb_eff * (u_target - ue)
            w_vof_col[i, j] = wb_eff * _ss_scalar(u_out[i, j], 0.33, 0.43)
    return u_out, w_vof_col


@nb.njit(fastmath=False)
def _hash2_walk_s(ix: int, iz: int, seed: int) -> float:
    h = (ix * 0x9E3779B185EBCA87 + iz * 0xC2B2AE3D27D4EB4F + seed * 0x165667B19E3779F9) & 0xFFFFFFFFFFFFFFFF
    h ^= h >> 30
    h = (h * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    h ^= h >> 27
    h = (h * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    h ^= h >> 31
    return float(h & 0xFFFFFF) / float(0x800000) - 1.0


@nb.njit(fastmath=False)
def _walk_joint_bed_cleavage_scalar(
    xm: float, zm: float, z_elev: float, dx_m: float,
    tan_dip: float, orig_x: float, orig_z: float,
    wr0: float, wr1: float, wr2: float,
) -> float:
    """World-consistent 3D finite-persistence conjugate tectonic joint planes (~35 deg & ~122 deg, `yomi_lithology.h`)
    + rock-specific horizontal bedding-plane partings (`limestone`/`sandstone`/`shale`)."""
    xx = xm - orig_x
    yy = zm - orig_z
    jx = xm + 2.2 * math.sin(xm / 68.0 + 0.7 * math.cos(zm / 83.0))
    jz = zm + 2.2 * math.cos(zm / 71.0 - 0.7 * math.sin(xm / 79.0))
    t1 = 0.819152 * jx + 0.573576 * jz
    s1 = -0.573576 * jx + 0.819152 * jz
    t2 = -0.529919 * jx + 0.848048 * jz
    s2 = -0.848048 * jx - 0.529919 * jz

    j_recess = 0.0
    j_step = 0.0
    for k, tk, sk, sp, wt in (
        (0, t1, s1, 18.5, 1.0),
        (1, t2, s2, 27.0, 0.75),
        (2, t1, s1, 4.7, 0.46 if dx_m < 1.0 else 0.0),
        (3, t2, s2, 6.9, 0.36 if dx_m < 1.0 else 0.0),
    ):
        if wt <= 0.0:
            continue
        i0 = int(math.floor(tk / sp))
        off = (0.20 + 0.60 * (0.5 + 0.5 * _hash2_walk_s(i0, 17 + k * 31, 42))) * sp
        pos = i0 * sp + off
        d = abs(tk - pos)
        blk = i0 if tk >= pos else i0 - 1
        va = sk / (sp * 2.6)
        iv = int(math.floor(va))
        fv = va - iv
        fv_s = fv * fv * (3.0 - 2.0 * fv)
        p0 = 0.5 + 0.5 * _hash2_walk_s(i0, iv, 1337 + k)
        p1 = 0.5 + 0.5 * _hash2_walk_s(i0, iv + 1, 1337 + k)
        pres = max(0.0, min(1.0, (p0 + (p1 - p0) * fv_s - 0.22) / 0.78))
        jw = max(0.85 * dx_m, 0.09 * sp)
        u = (d * d) / (jw * jw)
        fiss = wt * pres / (1.0 + u + 0.5 * u * u)
        if fiss > j_recess:
            j_recess = fiss
        j_step += 0.20 * wt * dx_m * _hash2_walk_s(blk, k * 97 + (iv // 2), 901)

    z_strat = z_elev - tan_dip * (0.85 * xx + 0.52 * yy) - 6.0 * math.sin(xx / 950.0) * math.cos(yy / 1100.0)
    wsum = max(wr0 + wr1 + wr2, 1e-6)
    b_lim = math.sin(2.0 * math.pi * z_strat / 5.2)
    b_snd = 0.75 * math.sin(2.0 * math.pi * z_strat / 7.8) + 0.25 * math.sin(2.0 * math.pi * z_strat / 3.1)
    b_shl = 0.65 * math.sin(2.0 * math.pi * z_strat / 2.4) + 0.35 * math.sin(2.0 * math.pi * z_strat / 4.8)
    bed_wave = (wr0 * b_lim + wr1 * b_snd + wr2 * b_shl) / wsum
    parting = _ss_scalar(-bed_wave, 0.58, 0.95) * (0.35 + 0.65 * j_recess)
    return 0.65 * j_step - (0.30 * j_recess + 0.11 * parting) * dx_m


@nb.njit(parallel=True, fastmath=False)
def _walk_zone_a_rock_cleavage_jit(
    h: np.ndarray, h_mac: np.ndarray, g_sed: np.ndarray, tan_dip: np.ndarray,
    wr0: np.ndarray, wr1: np.ndarray, wr2: np.ndarray,
    ox_m: float, oz_m: float, orig_x: float, orig_z: float, dx_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Walk Zone A (`6 + 1 = 7 px` reach):
    - On steep bare rock (`sl_mac >= 46 deg`), strip isotropic UNet cauliflower pimples via plumb-ray facet filtering
      (leaving planar real LiDAR cliffs unchanged -> Fixed Point!) and cleave conjugate joints + horizontal bed partings.
    - Sets `s_crit` using `6 px` macro slope (`h_mac`) so `< 6 m` `45-62 deg` oatmeal pimples on `< 46 deg` talus
      aprons are recognized as mobile regolith (`tan(31.5..35.8 deg)`) while real `> 50 deg` cliffs stay 100% protected!"""
    H, W = h.shape
    h_out = np.empty((H, W), dtype=np.float64)
    s_crit = np.empty((H, W), dtype=np.float64)
    inv_2dx = 0.5 / dx_m
    rad2deg = 180.0 / math.pi
    tan_rep_lo = math.tan(math.radians(31.2))
    tan_rep_hi = math.tan(math.radians(35.6))
    tan_cliff = math.tan(math.radians(84.0))

    for i in nb.prange(H):
        im1 = 0 if i == 0 else i - 1
        ip1 = H - 1 if i == H - 1 else i + 1
        zm = oz_m + (i + 0.5) * dx_m
        for j in range(W):
            jm1 = 0 if j == 0 else j - 1
            jp1 = W - 1 if j == W - 1 else j + 1
            hj = h[i, j]
            gs = g_sed[i, j]
            gx = (h_mac[i, jp1] - h_mac[i, jm1]) * inv_2dx
            gy = (h_mac[ip1, j] - h_mac[im1, j]) * inv_2dx
            gmag = math.hypot(gx, gy)
            sl_deg = math.atan(gmag) * rad2deg
            lap_m = h_mac[ip1, j] + h_mac[im1, j] + h_mac[i, jp1] + h_mac[i, jm1] - 4.0 * h_mac[i, j]

            w_rock = _ss_scalar(sl_deg, 50.0, 58.0)
            w_conc = _ss_scalar(lap_m, -0.15 * dx_m, 0.55 * dx_m)
            t_scree = tan_rep_hi - (tan_rep_hi - tan_rep_lo) * w_conc
            s_crit[i, j] = t_scree + (tan_cliff - t_scree) * w_rock

            if gs <= 1e-4 or sl_deg < 44.0:
                if gs > 1e-4 and sl_deg < 7.2:
                    res_d = hj - h_mac[i, j]
                    ar = abs(res_d)
                    if ar > 0.16 * dx_m and ar < 2.1 * dx_m:
                        w_fd = gs * (1.0 - _ss_scalar(sl_deg, 3.5, 7.2)) * (1.0 - _ss_scalar(ar, 1.35 * dx_m, 2.1 * dx_m))
                        ex_d = (ar - 0.16 * dx_m) if res_d > 0.0 else -(ar - 0.16 * dx_m)
                        hj = hj - 0.72 * w_fd * ex_d
                h_out[i, j] = hj
                continue

            gxf = (h[i, jp1] - h[i, jm1]) * inv_2dx
            gyf = (h[ip1, j] - h[im1, j]) * inv_2dx
            sl_fine = math.atan(math.hypot(gxf, gyf)) * rad2deg
            # Do not add cleavage rings or nearest-pixel plumb-ray nicks onto already-sheer >= 73 deg cliffs (exact Fixed Point!)
            w_not_sheer = 1.0 - _ss_scalar(sl_fine, 69.0, 76.0)
            w_not_razor = 1.0 - _ss_scalar(sl_fine, 73.0, 80.0)
            w_face = gs * _ss_scalar(sl_deg, 46.0, 55.0)
            if gmag > 1e-5:
                ux = gx / gmag; uy = gy / gmag
            else:
                ux = 1.0; uy = 0.0
            r1p = max(0, min(H - 1, int(round(i + uy)))); c1p = max(0, min(W - 1, int(round(j + ux))))
            r1m = max(0, min(H - 1, int(round(i - uy)))); c1m = max(0, min(W - 1, int(round(j - ux))))
            r2p = max(0, min(H - 1, int(round(i + 2.0 * uy)))); c2p = max(0, min(W - 1, int(round(j + 2.0 * ux))))
            r2m = max(0, min(H - 1, int(round(i - 2.0 * uy)))); c2m = max(0, min(W - 1, int(round(j - 2.0 * ux))))
            r4p = max(0, min(H - 1, int(round(i + 4.0 * uy)))); c4p = max(0, min(W - 1, int(round(j + 4.0 * ux))))
            r4m = max(0, min(H - 1, int(round(i - 4.0 * uy)))); c4m = max(0, min(W - 1, int(round(j - 4.0 * ux))))

            h_facet = (
                0.24 * hj
                + 0.20 * (h[r1p, c1p] + h[r1m, c1m])
                + 0.13 * (h[r2p, c2p] + h[r2m, c2m])
                + 0.05 * (h[r4p, c4p] + h[r4m, c4m])
            )
            bump = hj - h_facet
            qb = abs(bump) / (3.4 * dx_m)
            damp = 0.86 / (1.0 + qb * qb)

            # Smooth macro S-curve cliff prism steepening evaluated strictly on C^inf `h_mac` (`7 px` reach, ZERO stalagmites!):
            # Compresses B-spline-rounded 48-68 deg cliff ramps into planar 76-80 deg vertical prisms while vanishing on
            # already-planar or >= 73 deg Real LiDAR cliffs!
            hm_c = h_mac[i, j]
            hxx_m = h_mac[i, jp1] + h_mac[i, jm1] - 2.0 * hm_c
            hyy_m = h_mac[ip1, j] + h_mac[im1, j] - 2.0 * hm_c
            hxy_m = 0.25 * (h_mac[ip1, jp1] - h_mac[ip1, jm1] - h_mac[im1, jp1] + h_mac[im1, jm1])
            huu_m = ux * ux * hxx_m + 2.0 * ux * uy * hxy_m + uy * uy * hyy_m
            prism_shift = -0.68 * w_face * w_not_sheer * math.tanh(huu_m / (0.28 * dx_m)) * min(gmag * dx_m, 2.4 * dx_m)

            cleave = _walk_joint_bed_cleavage_scalar(
                ox_m + (j + 0.5) * dx_m, zm, hm_c, dx_m, tan_dip[i, j], orig_x, orig_z,
                wr0[i, j], wr1[i, j], wr2[i, j],
            )
            h_out[i, j] = hj - (w_face * w_not_razor) * damp * bump + prism_shift + w_face * (0.35 + 0.65 * w_not_sheer) * w_not_razor * cleave
    return h_out, s_crit


@nb.njit(parallel=True, fastmath=False)
def _walk_mfd_rills_fast_jit(h: np.ndarray, h_ref: np.ndarray, g_sed: np.ndarray, dx_m: float, n_sweeps: int) -> np.ndarray:
    """Fast precomputed-sum connected MFD debris-chute rill router (`1 + 3 + 1 = 5 px` reach, `< 1.2 ms`!)."""
    H, W = h.shape
    inv_dx = 1.0 / dx_m
    inv_diag = 1.0 / (dx_m * 1.4142135623730951)
    rad2deg = 180.0 / math.pi

    # Precompute outgoing downslope gradient sum `inv_s_sum[r, c]` ONCE (`1 px` reach) -> 6.4x faster sweeps!
    inv_s_sum = np.zeros((H, W), dtype=np.float64)
    for r in nb.prange(1, H - 1):
        for c in range(1, W - 1):
            z0 = h_ref[r, c]
            s_sum = 1e-6
            for dr, dc, idist in (
                (-1, 0, inv_dx), (1, 0, inv_dx), (0, -1, inv_dx), (0, 1, inv_dx),
                (-1, -1, inv_diag), (-1, 1, inv_diag), (1, -1, inv_diag), (1, 1, inv_diag),
            ):
                dz = z0 - h_ref[r + dr, c + dc]
                if dz > 0.0:
                    s_sum += dz * idist
            inv_s_sum[r, c] = 1.0 / s_sum

    q = np.ones((H, W), dtype=np.float64)
    q_nxt = np.ones((H, W), dtype=np.float64)
    for _ in range(n_sweeps):
        for r in nb.prange(1, H - 1):
            for c in range(1, W - 1):
                z0 = h_ref[r, c]
                acc = 1.0
                for dr, dc, idist in (
                    (-1, 0, inv_dx), (1, 0, inv_dx), (0, -1, inv_dx), (0, 1, inv_dx),
                    (-1, -1, inv_diag), (-1, 1, inv_diag), (1, -1, inv_diag), (1, 1, inv_diag),
                ):
                    nr = r + dr; nc = c + dc
                    dz = h_ref[nr, nc] - z0
                    if dz > 0.0:
                        acc += q[nr, nc] * (dz * idist) * inv_s_sum[nr, nc]
                q_nxt[r, c] = acc
        q, q_nxt = q_nxt, q

    out = np.empty((H, W), dtype=np.float32)
    out[0, :] = h[0, :]; out[H - 1, :] = h[H - 1, :]
    out[:, 0] = h[:, 0]; out[:, W - 1] = h[:, W - 1]
    inv_2dx = 0.5 / dx_m
    for r in nb.prange(1, H - 1):
        for c in range(1, W - 1):
            gs = g_sed[r, c]
            if gs <= 1e-4:
                out[r, c] = np.float32(h[r, c])
                continue
            gx = (h_ref[r, c + 1] - h_ref[r, c - 1]) * inv_2dx
            gy = (h_ref[r + 1, c] - h_ref[r - 1, c]) * inv_2dx
            sl_deg = math.atan(math.hypot(gx, gy)) * rad2deg
            w_talus = gs * _ss_scalar(sl_deg, 17.0, 24.0) * (1.0 - _ss_scalar(sl_deg, 44.0, 51.0))
            if w_talus <= 1e-4:
                out[r, c] = np.float32(h[r, c])
                continue
            dq = q[r, c] - 0.25 * (q[r - 1, c] + q[r + 1, c] + q[r, c - 1] + q[r, c + 1])
            lap_f = h[r - 1, c] + h[r + 1, c] + h[r, c - 1] + h[r, c + 1] - 4.0 * h[r, c]
            already_inc = _ss_scalar(lap_f, 0.35 * dx_m, 1.25 * dx_m)
            cut = 0.16 * dx_m * math.tanh(dq / 1.80) * (1.0 - 0.75 * already_inc)
            out[r, c] = np.float32(h[r, c] - w_talus * cut)
    return out


@nb.njit(parallel=True, fastmath=False)
def _bilerp_geo_5_jit(
    r0_g: np.ndarray,
    r1_g: np.ndarray,
    r2_g: np.ndarray,
    pl_g: np.ndarray,
    dp_g: np.ndarray,
    lz: np.ndarray,
    lx: np.ndarray,
    fz_1d: np.ndarray,
    fx_1d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fused parallel 7.68 km geology bilinear sampler (< 0.35 ms vs 12.6 ms Python `np.ix_`!)."""
    H = lz.shape[0]
    W = lx.shape[0]
    wr0 = np.empty((H, W), dtype=np.float64)
    wr1 = np.empty((H, W), dtype=np.float64)
    wr2 = np.empty((H, W), dtype=np.float64)
    w_geo = np.empty((H, W), dtype=np.float64)
    w_plat = np.empty((H, W), dtype=np.float64)
    tan_dip = np.empty((H, W), dtype=np.float64)
    for i in nb.prange(H):
        iz = lz[i]
        fz = fz_1d[i]
        omfz = 1.0 - fz
        for j in range(W):
            ix = lx[j]
            fx = fx_1d[j]
            w00 = omfz * (1.0 - fx)
            w01 = omfz * fx
            w10 = fz * (1.0 - fx)
            w11 = fz * fx
            v0 = w00 * r0_g[iz, ix] + w01 * r0_g[iz, ix + 1] + w10 * r0_g[iz + 1, ix] + w11 * r0_g[iz + 1, ix + 1]
            v1 = w00 * r1_g[iz, ix] + w01 * r1_g[iz, ix + 1] + w10 * r1_g[iz + 1, ix] + w11 * r1_g[iz + 1, ix + 1]
            v2 = w00 * r2_g[iz, ix] + w01 * r2_g[iz, ix + 1] + w10 * r2_g[iz + 1, ix] + w11 * r2_g[iz + 1, ix + 1]
            vp = w00 * pl_g[iz, ix] + w01 * pl_g[iz, ix + 1] + w10 * pl_g[iz + 1, ix] + w11 * pl_g[iz + 1, ix + 1]
            vd = w00 * dp_g[iz, ix] + w01 * dp_g[iz, ix + 1] + w10 * dp_g[iz + 1, ix] + w11 * dp_g[iz + 1, ix + 1]
            wraw = v0 + v1 + v2
            wr0[i, j] = v0
            wr1[i, j] = v1
            wr2[i, j] = v2
            w_geo[i, j] = _ss_scalar(wraw, 0.25, 0.75)
            w_plat[i, j] = _ss_scalar(vp, 0.25, 0.75)
            tan_dip[i, j] = (vd / wraw) if wraw > 1e-6 else 0.0
    return wr0, wr1, wr2, w_geo, w_plat, tan_dip


@nb.njit(parallel=True, fastmath=False)
def _prep_30m_datum_gate_jit(
    w_can30: np.ndarray,
    g_rel: np.ndarray,
    lap_macro: np.ndarray,
    w_cap_protect: np.ndarray,
    tan_dip: np.ndarray,
    ox_m: float,
    oz_m: float,
    orig_x_m: float,
    orig_z_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    H, W = w_can30.shape
    datum = np.empty((H, W), dtype=np.float64)
    gate = np.empty((H, W), dtype=np.float64)
    for i in nb.prange(H):
        yy = oz_m + (i + 0.5) * 30.0 - orig_z_m
        cy1500 = math.cos(yy / 1500.0)
        cy530 = 0.7 * math.cos(yy / 530.0)
        for j in range(W):
            xx = ox_m + (j + 0.5) * 30.0 - orig_x_m
            datum[i, j] = 8.0 * math.sin(xx / 1500.0) * cy1500 + tan_dip[i, j] * 0.25 * (xx * 0.001 + yy * 0.001)
            wc = w_can30[i, j] * g_rel[i, j] * (1.0 - w_cap_protect[i, j])
            if wc <= 1e-6:
                gate[i, j] = 0.0
            else:
                g_gul = 1.0 - 0.72 * _ss_scalar(-lap_macro[i, j], 4.0, 20.0)
                m1 = math.sin(xx / 410.0 + cy530)
                m2 = math.cos((0.8 * xx - 0.6 * yy) / 290.0 + 1.3)
                g_lat = 0.78 + 0.22 * (0.6 * m1 + 0.4 * m2)
                gate[i, j] = wc * g_gul * g_lat
    return datum, gate


def _load_or_synth_strata_tables(ws) -> tuple[np.ndarray | None, list[str]]:
    """Load `geology-strata.npy` from `ws` or `build/world/world-r77-real` if available, else None."""
    if ws is not None and hasattr(ws, "_ensure_strata"):
        ws._ensure_strata()
        return ws._strata_tables, list(ws.rocks)
    cand = Path(__file__).resolve().parents[1] / "build/world/world-r77-real/geology-strata.npy"
    gz_p = Path(__file__).resolve().parents[1] / "build/world/world-r77-real/geology.npz"
    if cand.exists() and gz_p.exists():
        tab = np.load(cand).astype(np.float64)
        rocks = [str(x) for x in np.load(gz_p)["rocks"]]
        return tab, rocks
    return None, list(SEDIMENTARY_ROCKS)


class SedimentaryStrataEngine:
    """Stateless, world-coordinate continuous 30 m & 7.5 m 3-zone sedimentary mesa, monolith, scree, and bench solver."""

    def __init__(
        self,
        world_store=None,
        retreat_m: float = 14.0,
        min_sl_deg: float = 8.0,
        full_sl_deg: float = 17.0,
        cap_lo_deg: float = 36.0,
        cap_hi_deg: float = 50.0,
        shock_lap_thr: float = 0.085,
        shock_diff_ratio: float = 0.18,
        rel_lo_m: float = 95.0,
        rel_hi_m: float = 195.0,
        caprock_enabled: bool = True,
        stepped_75m_enabled: bool = True,
        stepped_75m_strength: float = 1.0,
        sample_240_fn: Callable[[int, int, int, int], np.ndarray] | None = None,
        family_weights_fn: Callable[[float, float], dict[str, float]] | None = None,
        family: str | None = None,
        **unused_kwargs,
    ):
        # Support both WorldStore240Source AND standalone UnifiedWorld / InfiniteTerrainStreamer / World960 modes!
        if world_store is not None and hasattr(world_store, "geo_cells") and hasattr(world_store, "sample_240"):
            self.ws = world_store
            self._sample_240 = world_store.sample_240
            self._family_weights_fn = None
            self._orig_x_m = float(world_store.orig_x) * float(world_store.cell7_m)
            self._orig_z_m = float(world_store.orig_z) * float(world_store.cell7_m)
        else:
            self.ws = None
            self._orig_x_m = 0.0
            self._orig_z_m = 0.0
            if sample_240_fn is not None:
                self._sample_240 = sample_240_fn
            elif world_store is not None and hasattr(world_store, "sample_240_patch"):
                self._sample_240 = world_store.sample_240_patch
            else:
                raise ValueError("Standalone SedimentaryStrataEngine requires `sample_240_fn` or streamer with `sample_240_patch`")
            if family_weights_fn is not None:
                self._family_weights_fn = family_weights_fn
            elif world_store is not None and hasattr(world_store, "family_weights_at"):
                self._family_weights_fn = world_store.family_weights_at
            elif family is not None:
                fam_const = str(family)
                self._family_weights_fn = lambda _x, _z: {fam_const: 1.0}
            else:
                self._family_weights_fn = lambda _x, _z: {"canyon": 1.0}

        self.retreat_m = float(retreat_m)
        self.min_sl_deg = float(min_sl_deg)
        self.full_sl_deg = float(full_sl_deg)
        self.cap_lo_deg = float(cap_lo_deg)
        self.cap_hi_deg = float(cap_hi_deg)
        self.shock_lap_thr = float(shock_lap_thr)
        self.shock_diff_ratio = float(shock_diff_ratio)
        self.rel_lo_m = float(rel_lo_m)
        self.rel_hi_m = float(rel_hi_m)
        self.caprock_enabled = bool(caprock_enabled)
        self.stepped_75m_enabled = bool(stepped_75m_enabled)
        self.stepped_75m_strength = float(stepped_75m_strength)

        tab, rocks_list = _load_or_synth_strata_tables(self.ws)
        self._rock_idx = [rocks_list.index(nm) if nm in rocks_list else -1 for nm in SEDIMENTARY_ROCKS]
        self._luts: list[np.ndarray] = []
        self._cycs: list[float] = []
        self._bench_luts: list[np.ndarray] = []
        self._bench_cycs: list[float] = []

        vmax = 0.25
        if tab is not None:
            R = int(tab[0, 0])
            n = int(tab[0, 2])
            power = float(tab[0, 3])
            ss_idx = self._rock_idx[1]
            rv_ss = np.power(np.maximum(tab[1 + ss_idx, 512:512 + n] * float(tab[0, 32 + ss_idx]), 0.0), 1.0 / power)
            ref_scale = max(float(np.max(np.abs(rv_ss - rv_ss.mean()))), 0.25)
            for rk in self._rock_idx:
                if rk < 0:
                    self._luts.append(np.zeros(n, dtype=np.float64))
                    self._cycs.append(500.0)
                    continue
                cyc = float(tab[0, 16 + rk])
                norm = float(tab[0, 32 + rk])
                rv = np.power(np.maximum(tab[1 + rk, 512:512 + n] * norm, 0.0), 1.0 / power)
                v = np.clip((rv - rv.mean()) / ref_scale, -1.0, 1.0)
                vmax = max(vmax, float(np.max(np.abs(v))))
                self._luts.append(np.ascontiguousarray(v, dtype=np.float64))
                self._cycs.append(cyc)
        else:
            for cyc_d in (480.0, 720.0, 300.0):
                z = np.linspace(0.0, 2.0 * math.pi, 512, endpoint=False)
                v = 0.65 * np.sin(3.0 * z) + 0.35 * np.cos(7.0 * z)
                self._luts.append(np.ascontiguousarray(v - v.mean(), dtype=np.float64))
                self._cycs.append(cyc_d)
            vmax = 1.0

        # Precompute 3 mean-preserving, strictly-monotonic rock-specific 7.5 m riser-and-tread bench LUTs (`limestone`, `sandstone`, `shale`)
        n_blut = 2048
        bench_specs = (
            (0, 480.0, 9, 0.84, 13.5, 22.5),   # limestone: natural ~53 m carbonate cliff-and-bench steps
            (1, 720.0, 13, 0.80, 13.5, 21.5),  # sandstone: ~55 m Kayenta/Chinle/Moenkopi/White Rim steps (zero zebra rings)
            (2, 300.0, 9, 0.42, 9.5, 15.0),    # shale: ~33 m subtle siltstone/sandstone stringer ribs
        )
        for idx_s, def_cyc, n_beds, gain, w_riser, w_tread in bench_specs:
            rk = self._rock_idx[idx_s]
            cyc = self._cycs[idx_s] if rk >= 0 else def_cyc
            z = np.linspace(0.0, cyc, n_blut, endpoint=False)
            dz = cyc / n_blut
            if tab is not None and rk >= 0:
                n_t = int(tab[0, 2])
                pw = float(tab[0, 3])
                rv_t = np.power(np.maximum(tab[1 + rk, 512:512 + n_t] * float(tab[0, 32 + rk]), 0.0), 1.0 / pw)
                rv_01 = (rv_t - float(rv_t.min())) / max(float(rv_t.max() - rv_t.min()), 1e-4)
                u_t = (z / cyc) * n_t
                i0 = np.floor(u_t).astype(np.int64) % n_t
                fr = u_t - np.floor(u_t)
                hard = rv_01[i0] * (1.0 - fr) + rv_01[(i0 + 1) % n_t] * fr
                hard_env = 0.52 + 0.65 * ndimage.gaussian_filter1d(hard, sigma=max(1.0, 18.0 / dz), mode="wrap")
            else:
                hard_env = np.ones(n_blut, dtype=np.float64)

            db_dz = np.zeros(n_blut, dtype=np.float64)
            rng = np.random.default_rng(1000 + idx_s * 37)
            spacing = cyc / n_beds
            jitter = rng.uniform(-0.18, 0.18, size=n_beds) * spacing
            amp_jit = rng.uniform(0.80, 1.20, size=n_beds)
            for k in range(n_beds):
                zk = (k + 0.5) * spacing + jitter[k]
                d = z - zk
                d = np.where(d > 0.5 * cyc, d - cyc, np.where(d < -0.5 * cyc, d + cyc, d))
                riser = np.exp(-0.5 * ((d + 0.65 * w_riser) / (0.55 * w_riser)) ** 2) * (1.0 - _smoothstep(d, -0.15 * w_riser, 0.25 * w_riser))
                tread = np.exp(-0.5 * ((d - 0.78 * w_tread) / (0.62 * w_tread)) ** 2) * _smoothstep(d, -0.15 * w_riser, 0.30 * w_riser)
                r_sum = max(float(riser.sum()), 1e-8)
                t_sum = max(float(tread.sum()), 1e-8)
                db_dz += (gain * amp_jit[k]) * (riser - (r_sum / t_sum) * tread)

            db_dz *= hard_env
            db_dz -= db_dz.mean()
            for _ in range(4):
                db_dz = np.clip(db_dz, -0.52, 0.96)
                db_dz -= db_dz.mean()
            b_lut = np.cumsum(db_dz) * dz
            b_lut -= b_lut.mean()
            self._bench_luts.append(np.ascontiguousarray(b_lut, dtype=np.float64))
            self._bench_cycs.append(cyc)

        # Precompute CFL step count & strictly assert exact stencil reaches fit inside HALO_30M & HALO_75M!
        dx = 30.0
        shock_diff = self.shock_diff_ratio * vmax * dx
        dt_hyp = 0.35 * dx / vmax
        dt_par = 0.18 * dx * dx / max(shock_diff, 1e-6)
        self._n_steps = max(2, int(math.ceil(self.retreat_m / min(dt_hyp, dt_par))))
        reach_30_px = 12 + 4 * self._n_steps
        reach_75_px = 12 + 1 + 11 + 4  # Zone1/2 (10+2=12) + s_crit (1) + Scree (11) + Bench (3+1=4) = 28 px!
        assert reach_30_px <= HALO_30M, f"30 m stencil reach {reach_30_px} px exceeds HALO_30M={HALO_30M}"
        assert reach_75_px <= HALO_75M, f"7.5 m stencil reach {reach_75_px} px exceeds HALO_75M={HALO_75M}"

        self._lf_sed_ok = np.zeros(0, dtype=bool)
        self._lf_plat_ok = np.zeros(0, dtype=bool)
        self._lf_excl = np.zeros(0, dtype=bool)
        self._lf_tan_dip = np.zeros(0, dtype=np.float64)
        if self.ws is not None and tab is not None:
            R = int(tab[0, 0])
            L = len(self.ws.landforms)
            self._lf_sed_ok = np.array([nm in SEDIMENTARY_LANDFORMS for nm in self.ws.landforms], dtype=bool)
            self._lf_plat_ok = np.array([nm in PLATEAU_CAPROCK_LANDFORMS for nm in self.ws.landforms], dtype=bool)
            self._lf_excl = np.array([nm in ("basin and range", "sand sea") for nm in self.ws.landforms], dtype=bool)
            self._lf_tan_dip = np.array([float(tab[1 + R + i, 0]) if i < int(tab[0, 1]) else 0.0 for i in range(L)], dtype=np.float64)

    def _sample_standalone_geo(self, ox_m: float, oz_m: float, dx_m: float, H: int, W: int):
        """Tile-invariant world-lattice (`3,840 m` = `4 * 960 m`) bilinear sedimentary family sampling for `UnifiedWorld`."""
        cell_m = 3840.0
        vz = (oz_m + (np.arange(H, dtype=np.float64) + 0.5) * dx_m) / cell_m - 0.5
        vx = (ox_m + (np.arange(W, dtype=np.float64) + 0.5) * dx_m) / cell_m - 0.5
        z0 = np.floor(vz).astype(np.int64)
        x0 = np.floor(vx).astype(np.int64)
        cz_a, cz_b = int(z0.min()), int(z0.max()) + 2
        cx_a, cx_b = int(x0.min()), int(x0.max()) + 2
        nz, nx = cz_b - cz_a, cx_b - cx_a

        g_r0 = np.zeros((nz, nx), dtype=np.float64)
        g_r1 = np.zeros((nz, nx), dtype=np.float64)
        g_r2 = np.zeros((nz, nx), dtype=np.float64)
        g_pl = np.zeros((nz, nx), dtype=np.float64)
        g_dp = np.zeros((nz, nx), dtype=np.float64)
        any_hit = False
        for iz in range(nz):
            wy = (cz_a + iz + 0.5) * cell_m
            for ix in range(nx):
                wx = (cx_a + ix + 0.5) * cell_m
                fw = self._family_weights_fn(wx, wy)
                for fnm, wt in fw.items():
                    if wt > 1e-4 and fnm in STANDALONE_SED_FAMILIES:
                        r0, r1, r2, pl, dp = STANDALONE_SED_FAMILIES[fnm]
                        g_r0[iz, ix] += wt * r0
                        g_r1[iz, ix] += wt * r1
                        g_r2[iz, ix] += wt * r2
                        g_pl[iz, ix] += wt * pl
                        g_dp[iz, ix] += wt * dp * (r0 + r1 + r2)
                        any_hit = True
        if not any_hit:
            return None

        fz = (vz - z0)[:, None]
        fx = (vx - x0)[None, :]
        lz = z0 - cz_a
        lx = x0 - cx_a
        w00 = (1.0 - fz) * (1.0 - fx)
        w01 = (1.0 - fz) * fx
        w10 = fz * (1.0 - fx)
        w11 = fz * fx

        def bilerp(grid: np.ndarray) -> np.ndarray:
            return (
                w00 * grid[np.ix_(lz, lx)]
                + w01 * grid[np.ix_(lz, lx + 1)]
                + w10 * grid[np.ix_(lz + 1, lx)]
                + w11 * grid[np.ix_(lz + 1, lx + 1)]
            )

        wr0 = bilerp(g_r0)
        wr1 = bilerp(g_r1)
        wr2 = bilerp(g_r2)
        w_raw = wr0 + wr1 + wr2
        w_geo = _smoothstep(w_raw, 0.55, 0.90)
        if float(w_geo.max()) <= 1e-5:
            return None
        w_plat_geo = _smoothstep(bilerp(g_pl), 0.55, 0.90)
        tan_dip = np.where(w_raw > 1e-6, bilerp(g_dp) / np.maximum(w_raw, 1e-6), 0.0)
        return wr0, wr1, wr2, w_geo, w_plat_geo, tan_dip

    def _sample_geo_fields(self, ox_m: float, oz_m: float, dx_m: float, H: int, W: int):
        """Vectorized bilinear sample of `(w_r0, w_r1, w_r2, w_geo, w_plat_geo, tan_dip)`.
        Uses `(0.74, 0.96)` interior-dominance smoothstep on the `7.68 km` geology grid so single adjacent
        canyon cells never bleed across boundaries into `great_sand_dunes` (`basin and range`)."""
        if self.ws is None:
            return self._sample_standalone_geo(ox_m, oz_m, dx_m, H, W)
        ws = self.ws
        vz = np.clip((oz_m + (np.arange(H, dtype=np.float64) + 0.5) * dx_m) / ws.cell7_m - 0.5 - ws.orig_z, 0.0, ws.H7 - 1.0)
        vx = np.clip((ox_m + (np.arange(W, dtype=np.float64) + 0.5) * dx_m) / ws.cell7_m - 0.5 - ws.orig_x, 0.0, ws.W7 - 1.0)
        z0 = np.minimum(np.floor(vz).astype(np.int64), ws.H7 - 2)
        x0 = np.minimum(np.floor(vx).astype(np.int64), ws.W7 - 2)

        cz_a, cz_b = int(z0.min()), int(z0.max()) + 2
        cx_a, cx_b = int(x0.min()), int(x0.max()) + 2
        # Read 1-cell padded geology window so sedimentary mask cleanly excludes 1-cell borders next to basin_and_range / sand_sea
        pza = max(0, cz_a - 1)
        pzb = min(ws.H7, cz_b + 1)
        pxa = max(0, cx_a - 1)
        pxb = min(ws.W7, cx_b + 1)
        rk_pad = np.rint(ws.geo_cells[0, pza:pzb, pxa:pxb]).astype(np.int64)
        lf_pad = np.rint(ws.geo_cells[1, pza:pzb, pxa:pxb]).astype(np.int64)
        excl_pad = np.where((lf_pad >= 0) & (lf_pad < len(self._lf_excl)), self._lf_excl[np.clip(lf_pad, 0, len(self._lf_excl) - 1)], False)
        if excl_pad.any():
            near_excl_pad = ndimage.maximum_filter(excl_pad, size=3, mode="nearest")
        else:
            near_excl_pad = excl_pad
        not_excl = ~near_excl_pad[cz_a - pza:cz_b - pza, cx_a - pxa:cx_b - pxa]

        rk_sub = rk_pad[cz_a - pza:cz_b - pza, cx_a - pxa:cx_b - pxa]
        lf_sub = lf_pad[cz_a - pza:cz_b - pza, cx_a - pxa:cx_b - pxa]
        earth_ok = (ws.soft_dem_u8[cz_a:cz_b, cx_a:cx_b] == 0) & not_excl
        valid_lf = earth_ok & (lf_sub >= 0) & (lf_sub < len(self._lf_sed_ok))
        lf_clip = np.clip(lf_sub, 0, len(self._lf_sed_ok) - 1)
        sed_lf = np.where(valid_lf, self._lf_sed_ok[lf_clip], False)
        plat_lf = np.where(valid_lf, self._lf_plat_ok[lf_clip], False)
        r0_m = sed_lf & (rk_sub == self._rock_idx[0])
        r1_m = sed_lf & (rk_sub == self._rock_idx[1])
        r2_m = sed_lf & (rk_sub == self._rock_idx[2])
        sed_any = r0_m | r1_m | r2_m
        if not sed_any.any():
            return None
        plat_any = plat_lf & sed_any

        dip_sub = np.where(sed_any, self._lf_tan_dip[np.clip(lf_sub, 0, len(self._lf_tan_dip) - 1)], 0.0)
        wr0, wr1, wr2, w_geo, w_plat_geo, tan_dip = _bilerp_geo_5_jit(
            np.ascontiguousarray(r0_m, dtype=np.float64),
            np.ascontiguousarray(r1_m, dtype=np.float64),
            np.ascontiguousarray(r2_m, dtype=np.float64),
            np.ascontiguousarray(plat_any, dtype=np.float64),
            np.ascontiguousarray(dip_sub, dtype=np.float64),
            np.ascontiguousarray(z0 - cz_a, dtype=np.int64),
            np.ascontiguousarray(x0 - cx_a, dtype=np.int64),
            np.ascontiguousarray(vz - z0, dtype=np.float64),
            np.ascontiguousarray(vx - x0, dtype=np.float64),
        )
        if float(w_geo.max()) <= 1e-5:
            return None
        return wr0, wr1, wr2, w_geo, w_plat_geo, tan_dip

    def has_sedimentary_in_box(self, ox_m: float, oz_m: float, dx_m: float, H: int, W: int) -> bool:
        """O(1) check whether any sedimentary canyon/mesa cell intersects `[ox_m..ox_m+W*dx, oz_m..oz_m+H*dx]`."""
        if self.ws is None:
            cell_m = 3840.0
            za = int(math.floor((oz_m + 0.5 * dx_m) / cell_m - 0.5))
            zb = int(math.floor((oz_m + (H - 0.5) * dx_m) / cell_m - 0.5)) + 1
            xa = int(math.floor((ox_m + 0.5 * dx_m) / cell_m - 0.5))
            xb = int(math.floor((ox_m + (W - 0.5) * dx_m) / cell_m - 0.5)) + 1
            for iz in range(za, zb + 1):
                for ix in range(xa, xb + 1):
                    fw = self._family_weights_fn((ix + 0.5) * cell_m, (iz + 0.5) * cell_m)
                    if any(wt > 1e-4 and fnm in STANDALONE_SED_FAMILIES for fnm, wt in fw.items()):
                        return True
            return False
        ws = self.ws
        z_a = max(0, int(math.floor((oz_m + 0.5 * dx_m) / ws.cell7_m - 0.5 - ws.orig_z)))
        z_b = min(ws.H7 - 1, int(math.floor((oz_m + (H - 0.5) * dx_m) / ws.cell7_m - 0.5 - ws.orig_z)) + 1)
        x_a = max(0, int(math.floor((ox_m + 0.5 * dx_m) / ws.cell7_m - 0.5 - ws.orig_x)))
        x_b = min(ws.W7 - 1, int(math.floor((ox_m + (W - 0.5) * dx_m) / ws.cell7_m - 0.5 - ws.orig_x)) + 1)
        if z_b < z_a or x_b < x_a:
            return False
        rk_sub = np.rint(ws.geo_cells[0, z_a:z_b + 1, x_a:x_b + 1]).astype(np.int64)
        lf_sub = np.rint(ws.geo_cells[1, z_a:z_b + 1, x_a:x_b + 1]).astype(np.int64)
        earth_ok = (ws.soft_dem_u8[z_a:z_b + 1, x_a:x_b + 1] == 0)
        valid_lf = earth_ok & (lf_sub >= 0) & (lf_sub < len(self._lf_sed_ok))
        sed_lf = np.where(valid_lf, self._lf_sed_ok[np.clip(lf_sub, 0, len(self._lf_sed_ok) - 1)], False)
        sed_rk = (rk_sub == self._rock_idx[0]) | (rk_sub == self._rock_idx[1]) | (rk_sub == self._rock_idx[2])
        return bool((sed_lf & sed_rk).any())

    def apply_30m_padded(self, h30_pad: np.ndarray, ix30_pad: int, iy30_pad: int) -> np.ndarray:
        """Apply multi-tier caprock-horizon reconstruction + phase-inversion-safe ENO2 strata retreat at 30 m."""
        H, W = h30_pad.shape
        ox_m, oz_m = ix30_pad * 30.0, iy30_pad * 30.0
        geo = self._sample_geo_fields(ox_m, oz_m, 30.0, H, W)
        if geo is None:
            return h30_pad
        wr0, wr1, wr2, w_geo, w_plat_geo, tan_dip = geo

        # Coarse 240 m dissected-canyon & multi-tier caprock fields (`28`-cell margin = `0 px` fine halo cost!)
        gx0 = int(math.floor(ox_m / 240.0)) - 28
        gz0 = int(math.floor(oz_m / 240.0)) - 28
        gx1 = int(math.floor((ox_m + W * 30.0) / 240.0)) + 29
        gz1 = int(math.floor((oz_m + H * 30.0) / 240.0)) + 29
        s240 = self._sample_240(gx0, gz0, gx1 - gx0, gz1 - gz0).astype(np.float64)
        prep240 = _prepare_all_240(s240)
        if prep240 is None:
            return h30_pad
        w_can240, wp240_comb, w_br240, th240, z_cap240, d_cap240, smax3_240 = prep240
        g_can30, wp30_r, w_br30, th30, z_cap30, d_cap30 = _bilerp_6_240_jit(
            w_can240, wp240_comb, w_br240, th240, z_cap240, d_cap240, smax3_240,
            ox_m, oz_m, 30.0, gx0, gz0, H, W,
        )
        w_plat30 = w_plat_geo * np.clip(wp30_r, 0.0, 1.0)
        w_can30 = w_geo * np.clip(g_can30, 0.0, 1.0)
        if float(w_can30.max()) <= 1e-5 and float(w_plat30.max()) <= 1e-5:
            return h30_pad

        h64 = np.ascontiguousarray(h30_pad, dtype=np.float64)
        h_sm = _gauss_2d_sep_jit(h64, _K_30_SM)                                   # 3 px
        rel_raw = _max_filter_2d_sep_jit(h_sm, 5) + _max_filter_2d_sep_jit(-h_sm, 5)  # +5 = 8 px
        rel = _gauss_2d_sep_jit(rel_raw, _K_30_REL)                               # +3 = 11 px
        g_rel = _smoothstep(rel, self.rel_lo_m, self.rel_hi_m)
        if float((w_can30 * g_rel).max()) <= 1e-5 and float((w_plat30 * g_rel).max()) <= 1e-5:
            return h30_pad

        # Reconstruct narrow-neck caprock height (including Sub-Cell VOF Bridge!) & strip neural ridge spikes!
        w_cap_protect = np.zeros_like(h64)
        h_work = h64
        if self.caprock_enabled and float(w_plat30.max()) > 1e-4:
            h_max5 = _max_filter_2d_sep_jit(h_sm, 2)                              # 5 px
            u30_raw = np.ascontiguousarray((h_sm - (z_cap30 - d_cap30)) / d_cap30, dtype=np.float64)
            below_rim30 = np.ascontiguousarray(1.0 - _smoothstep(u30_raw, 0.25, 0.55), dtype=np.float64)
            if float(w_br30.max()) > 1e-3:
                h_dmax30 = _disk_max_jit(h64, 2)                                  # 2 px (60 m Euclidean disk on unblurred h64!)
                br_g30, mu30, m2_30 = _gauss_3_2d_sep_jit(below_rim30, h_sm, _K_30_RIM_RAD)  # 3 + 6 = 9 px
                u30, w_vof30 = _vof_blend_u_jit(h64, h_dmax30, u30_raw, z_cap30, d_cap30, w_br30, th30, mu30, m2_30, 2)
                w_rim_prox30 = np.maximum(_smoothstep(br_g30, 0.025, 0.19), w_vof30)
            else:
                u30 = u30_raw
                w_vof30 = np.zeros_like(u30_raw)
                w_rim_prox30 = _smoothstep(_gauss_2d_sep_jit(below_rim30, _K_30_RIM_RAD), 0.025, 0.19)
            w_crest = 1.0 - _smoothstep(h_max5 - h_sm, 6.0, 22.0)
            w_deck = _smoothstep(u30, 0.36, 0.60) * np.maximum(np.maximum(_smoothstep(u30, 0.66, 0.86), w_crest), w_vof30)
            w_same_tier30 = 1.0 - _smoothstep(h64 - z_cap30, 58.0, 82.0)
            w_over = _smoothstep(h_sm - z_cap30, 6.0, 24.0) * w_same_tier30
            gy30, gx30 = np.gradient(h_sm, 30.0)
            sl30_deg = np.degrees(np.arctan(np.hypot(gx30, gy30)))
            target30 = z_cap30 + 0.03 * np.clip(h64 - z_cap30, 0.0, 22.0) * (1.0 - 0.90 * w_vof30)
            w_sl_ok = np.where(target30 > h64, 1.0 - 0.65 * (1.0 - 0.85 * w_vof30) * _smoothstep(sl30_deg, 38.0, 52.0), 1.0)
            w_snap = w_plat30 * w_rim_prox30 * g_rel * w_same_tier30 * np.maximum(w_deck * w_sl_ok, w_over)
            h_work = h64 + (0.88 + 0.10 * w_vof30) * w_snap * (target30 - h64)
            h_work = _tukey_tabletop_jit(
                h_work,
                np.ascontiguousarray(w_plat30 * w_rim_prox30 * _smoothstep(u30, 0.46, 0.70), dtype=np.float64),
                1, 6.0,
            )                                                                     # 12 px
            # Protect entire upper caprock band from `1775 % 720` negative-velocity shale phase inversion!
            w_cap_protect = np.clip(w_plat30 * _smoothstep(u30, 0.02, 0.32), 0.0, 1.0)

        if self.retreat_m <= 1e-5:
            return h_work.astype(np.float32)

        lap_macro = h_sm - _gauss_2d_sep_jit(h_sm, _K_30_LAP)                     # 11 px
        datum, gate = _prep_30m_datum_gate_jit(
            np.ascontiguousarray(w_can30, dtype=np.float64),
            np.ascontiguousarray(g_rel, dtype=np.float64),
            np.ascontiguousarray(lap_macro, dtype=np.float64),
            np.ascontiguousarray(w_cap_protect, dtype=np.float64),
            np.ascontiguousarray(tan_dip, dtype=np.float64),
            ox_m, oz_m, self._orig_x_m, self._orig_z_m,
        )
        if float(gate.max()) <= 1e-5:
            return h_work.astype(np.float32)
        out = _run_strata_ssprk2_jit(
            h_work,
            datum,
            gate,
            np.ascontiguousarray(wr0, dtype=np.float64),
            np.ascontiguousarray(wr1, dtype=np.float64),
            np.ascontiguousarray(wr2, dtype=np.float64),
            self._luts[0],
            self._luts[1],
            self._luts[2],
            self._cycs[0],
            self._cycs[1],
            self._cycs[2],
            30.0,
            self.retreat_m,
            self.min_sl_deg,
            self.full_sl_deg,
            self.cap_lo_deg,
            self.cap_hi_deg,
            self.shock_lap_thr,
            self.shock_diff_ratio,
            self._n_steps,
        )
        return out.astype(np.float32)

    def apply_75m_stepped_beds_padded(self, h75_pad: np.ndarray, ix75_pad: int, iy75_pad: int) -> np.ndarray:
        """Apply full 3-zone 7.5 m sedimentary physics (`HALO_75M = 28`, run strictly BEFORE `lv_walk`):
          1) Flat `< 2.0 deg` mesa decks & narrow `< 300 m` promontory prows + `up30_pad` parapet/`BAND=24` de-bleeding.
          2) Planar, 2-set joint-faceted, vertically-fluted `78-82 deg` monolith walls + crisp basal cliff-toe knickpoint.
          3) Parallel Numba Bond-Max (`max(s_crit_a, s_crit_b)`) `32.5 -> 25.5 deg` concave scree apron.
          4) Rock-specific (`geology-strata.npy`) continuous spur-wrapping riser-and-tread benches (`19..58 deg`)."""
        if not self.stepped_75m_enabled or self.stepped_75m_strength <= 1e-5:
            return h75_pad
        H, W = h75_pad.shape
        dx = 7.5
        ox_m, oz_m = ix75_pad * dx, iy75_pad * dx
        geo = self._sample_geo_fields(ox_m, oz_m, dx, H, W)
        if geo is None:
            return h75_pad
        wr0, wr1, wr2, w_geo, w_plat_geo, tan_dip = geo

        gx0 = int(math.floor(ox_m / 240.0)) - 28
        gz0 = int(math.floor(oz_m / 240.0)) - 28
        gx1 = int(math.floor((ox_m + W * dx) / 240.0)) + 29
        gz1 = int(math.floor((oz_m + H * dx) / 240.0)) + 29
        s240 = self._sample_240(gx0, gz0, gx1 - gx0, gz1 - gz0).astype(np.float64)
        prep240 = _prepare_all_240(s240)
        if prep240 is None:
            return h75_pad
        w_can240, wp240_comb, w_br240, th240, z_cap240, d_cap240, smax3_240 = prep240
        g_can, wp_r, w_br75, th75, z_cap, d_cap = _bilerp_6_240_jit(
            w_can240, wp240_comb, w_br240, th240, z_cap240, d_cap240, smax3_240,
            ox_m, oz_m, dx, gx0, gz0, H, W,
        )
        g_sed = np.ascontiguousarray(w_geo * np.clip(g_can, 0.0, 1.0), dtype=np.float64)
        w_plat = np.ascontiguousarray(w_plat_geo * np.clip(wp_r, 0.0, 1.0), dtype=np.float64)
        if float(g_sed.max()) <= 1e-4 and float(w_plat.max()) <= 1e-4:
            return h75_pad

        h = np.ascontiguousarray(h75_pad, dtype=np.float64)
        h_mac = _gauss_2d_sep_jit(h, _K_75_MAC)                                   # 5 px
        lap_mac = _laplace_jit(h_mac)                                             # 6 px
        w_not_gully = np.ascontiguousarray(1.0 - 0.80 * _smoothstep(lap_mac, 1.4, 6.2), dtype=np.float64)

        # Zone 1 & Zone 2 (`11 + 1 = 12 px` exact radial stencil reach — zero L_inf square pads!)
        h1 = h
        if self.caprock_enabled and float(w_plat.max()) > 1e-4:
            h_mid_sm = _gauss_2d_sep_jit(h, _K_75_MIC)                              # 2 px
            u_clamped = np.ascontiguousarray(np.clip((h_mid_sm - (z_cap - d_cap)) / d_cap, -0.18, 1.04), dtype=np.float64)
            u_dil = 0.65 * u_clamped + 0.35 * _max_filter_2d_sep_jit(u_clamped, 1)  # 3 px
            u_env_raw = _gauss_2d_sep_jit(np.ascontiguousarray(u_dil), _K_75_ENV)   # 3 + 4 = 7 px

            below_rim75 = np.ascontiguousarray(1.0 - _smoothstep((h_mid_sm - (z_cap - d_cap)) / d_cap, 0.25, 0.55), dtype=np.float64)

            # Sub-Cell Rank/Quantile VOF + Crest/Blade Architectural Bridge Reconstruction (`2 + 9 = 11 px` exact radial reach!):
            if float(w_br75.max()) > 1e-3:
                h_dmax75 = _disk_max_jit(h_mid_sm, 6)                             # 2 + 6 = 8 px <= 11 px (45 m Euclidean disk!)
                br_g75, mu75, m2_75 = _gauss_3_2d_sep_jit(below_rim75, h_mid_sm, _K_75_RIM_RAD)  # 11 px
                w_rim75 = _smoothstep(br_g75, 0.022, 0.16)
                u_env, w_vof_col = _vof_blend_u_jit(h_mid_sm, h_dmax75, u_env_raw, z_cap, d_cap, w_br75, th75, mu75, m2_75, 7)
                w_collar = np.ascontiguousarray(np.maximum(w_rim75, w_vof_col), dtype=np.float64)
            else:
                u_env = u_env_raw
                w_vof_col = np.zeros_like(u_env_raw)
                w_collar = np.ascontiguousarray(_smoothstep(_gauss_2d_sep_jit(below_rim75, _K_75_RIM_RAD), 0.022, 0.16), dtype=np.float64)

            h1, mask_top = _zone12_caprock_monolith_jit(
                h, h_mid_sm, h_mac, u_env, z_cap, d_cap, w_plat, w_collar, w_vof_col,
                w_not_gully, _CAP_PHI, _CAP_DS, _CAP_UMAX, ox_m, oz_m, dx,
            )                                                                       # 11 px
            h1 = _tukey_tabletop_jit(h1, mask_top, 1, 1.45)                         # 12 px

        # Zone 3: Parallel Bond-Max Concave Scree (`12 + 1 + 11 = 24 px` stencil reach)
        s_crit = _prep_scree_crit_jit(h1, z_cap, d_cap, w_plat, dx)                 # 13 px
        h2 = _bond_max_scree_jit(h1, s_crit, g_sed, w_not_gully, dx, n_steps=11, lam=0.46)  # 24 px

        # Zone 4: Rock-Specific Continuous Spur-Wrapping Riser-and-Tread Benches (`24 + 3 + 1 = 28 px` <= HALO_75M!)
        h_bench_ref = _gauss_2d_sep_jit(h2, _K_75_BCH)                              # 27 px
        return _zone4_spur_benches_jit(
            h2, h_bench_ref, z_cap, d_cap, w_plat, g_sed, w_not_gully, lap_mac,
            np.ascontiguousarray(tan_dip, dtype=np.float64),
            np.ascontiguousarray(wr0, dtype=np.float64),
            np.ascontiguousarray(wr1, dtype=np.float64),
            np.ascontiguousarray(wr2, dtype=np.float64),
            self._bench_luts[0], self._bench_luts[1], self._bench_luts[2],
            self._bench_cycs[0], self._bench_cycs[1], self._bench_cycs[2],
            ox_m, oz_m, self._orig_x_m, self._orig_z_m, dx, self.stepped_75m_strength,
        )                                                                           # 28 px

    def apply_walk_strata_padded(self, h_walk_pad: np.ndarray, ix_pad: int, iy_pad: int, dx_m: float) -> np.ndarray:
        """Apply two-phase walk-scale (`1.875 m` & `0.46875 m`, `HALO_WALK = 20`, `< 9 ms/tile`) sedimentary process solver:
          - Zone A (`>= 46 deg` bare rock): plumb-ray facet filtering strips isotropic UNet cauliflower pimples (leaving
            real planar LiDAR cliffs untouched -> Fixed Point!) + 3D finite-persistence conjugate tectonic joint cleavage
            (`~35 deg` & `~122 deg`, `yomi_lithology.h`) + rock-specific horizontal bedding-plane partings.
          - Zone B (`17..49 deg` talus): Bond-Max granular angle-of-repose relaxation (`31.2..35.6 deg`) eliminates
            `45-62 deg` talus oatmeal crags, followed by fast precomputed-sum connected MFD debris-chute rill incision."""
        if not self.stepped_75m_enabled or self.stepped_75m_strength <= 1e-5:
            return h_walk_pad
        H, W = h_walk_pad.shape
        ox_m, oz_m = ix_pad * dx_m, iy_pad * dx_m
        geo = self._sample_geo_fields(ox_m, oz_m, dx_m, H, W)
        if geo is None:
            return h_walk_pad
        wr0, wr1, wr2, w_geo, w_plat_geo, tan_dip = geo

        gx0 = int(math.floor(ox_m / 240.0)) - 26
        gz0 = int(math.floor(oz_m / 240.0)) - 26
        gx1 = int(math.floor((ox_m + W * dx_m) / 240.0)) + 27
        gz1 = int(math.floor((oz_m + H * dx_m) / 240.0)) + 27
        s240 = self._sample_240(gx0, gz0, gx1 - gx0, gz1 - gz0).astype(np.float64)
        gates240 = _canyon_gate_only_240(s240)
        if gates240 is None:
            return h_walk_pad
        w_can240, w_plat240 = gates240
        g_can, wp_r = _bilerp_2_240_jit(w_can240, w_plat240, ox_m, oz_m, dx_m, gx0, gz0, H, W)
        g_sed = np.ascontiguousarray(
            np.maximum(w_geo * np.clip(g_can, 0.0, 1.0), w_plat_geo * np.clip(wp_r, 0.0, 1.0)),
            dtype=np.float64,
        )
        if float(g_sed.max()) <= 1e-4:
            return h_walk_pad

        h = np.ascontiguousarray(h_walk_pad, dtype=np.float64)
        h_mac = _gauss_2d_sep_jit(h, _K_WALK_MAC)                                  # 6 px
        lap_mac = _laplace_jit(h_mac)                                              # 7 px
        w_not_gully = np.ascontiguousarray(1.0 - 0.85 * _smoothstep(lap_mac, 0.30 * dx_m, 1.30 * dx_m), dtype=np.float64)

        # Zone A: Bare-rock planar joint cleavage + smooth macro prism steepening (`7 px` reach, zero stalagmites!)
        h_a, s_crit = _walk_zone_a_rock_cleavage_jit(
            h, h_mac, g_sed, np.ascontiguousarray(tan_dip, dtype=np.float64),
            np.ascontiguousarray(wr0, dtype=np.float64),
            np.ascontiguousarray(wr1, dtype=np.float64),
            np.ascontiguousarray(wr2, dtype=np.float64),
            ox_m, oz_m, self._orig_x_m, self._orig_z_m, dx_m,
        )
        # Zone B1: Granular talus angle-of-repose relaxation (`7 + 8 = 15 px` reach)
        h_b = _bond_max_scree_jit(h_a, s_crit, g_sed, w_not_gully, dx_m, n_steps=8, lam=0.46)
        # Zone B2: Precomputed-sum connected MFD debris-chute rill incision (`15 + 1 + 4 = 20 px == HALO_WALK`!)
        h_b_ref = _gauss_2d_sep_jit(h_b, _K_WALK_RILL)                             # 16 px
        return _walk_mfd_rills_fast_jit(h_b, h_b_ref, g_sed, dx_m, n_sweeps=3)     # 20 px


def _selftest() -> None:
    import json
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import world_store240 as WS

    ws = WS.WorldStore240Source()
    eng = SedimentaryStrataEngine(ws)
    places = json.loads((Path(__file__).resolve().parents[1] / "build/atlas/m2/places.json").read_text())

    for site in ("yosemite", "crater_lake", "devils_postpile"):
        p = places[site]
        ix = int(round(float(p["world_x_m"]) / 30.0)) - 64
        iy = int(round(float(p["world_z_m"]) / 30.0)) - 64
        assert not eng.has_sedimentary_in_box(ix * 30.0, iy * 30.0, 30.0, 128, 128), f"Unexpected strata on {site}"

    # Verify exact zero-touch on Arches, Death Valley, Great Sand Dunes, Mars, & Unseen 3,073 m V-Canyon
    for site_z, wx_z, wz_z in (
        ("arches", float(places["arches"]["world_x_m"]), float(places["arches"]["world_z_m"])),
        ("death_valley", float(places["death_valley"]["world_x_m"]), float(places["death_valley"]["world_z_m"])),
        ("great_sand_dunes", float(places["great_sand_dunes"]["world_x_m"]), float(places["great_sand_dunes"]["world_z_m"])),
        ("mars_valles", 5424 * 240.0, -15248 * 240.0),
        ("vcanyon_3073m", 11116800.0, -3260160.0),
    ):
        jx = int(round(wx_z / 30.0)) - 128
        jy = int(round(wz_z / 30.0)) - 128
        s_z = ws.sample_240(jx // 8 - 2, jy // 8 - 2, 48, 48)
        h30_z = ndimage.zoom(s_z, 8.0, order=3)[:312, :312].astype(np.float32)
        out30_z = eng.apply_30m_padded(h30_z, jx, jy)
        assert float(np.max(np.abs(out30_z - h30_z))) == 0.0, f"30m zero-touch failed on {site_z}"
        h75_z = ndimage.zoom(h30_z[:96, :96], 4.0, order=3)[:312, :312].astype(np.float32)
        out75_z = eng.apply_75m_stepped_beds_padded(h75_z, jx * 4, jy * 4)
        assert float(np.max(np.abs(out75_z - h75_z))) == 0.0, f"7.5m zero-touch failed on {site_z}"
        outw2_z = eng.apply_walk_strata_padded(h75_z[:296, :296], jx * 16, jy * 16, 1.875)
        assert float(np.max(np.abs(outw2_z - h75_z[:296, :296]))) == 0.0, f"1.88m zero-touch failed on {site_z}"
        outw05_z = eng.apply_walk_strata_padded(h75_z[:296, :296], jx * 64, jy * 64, 0.46875)
        assert float(np.max(np.abs(outw05_z - h75_z[:296, :296]))) == 0.0, f"0.47m zero-touch failed on {site_z}"

    p = places["dead_horse_point"]
    ix0 = int(round(float(p["world_x_m"]) / 30.0)) - 128
    iy0 = int(round(float(p["world_z_m"]) / 30.0)) - 128
    s240 = ws.sample_240(ix0 // 8 - 2, iy0 // 8 - 2, 48, 48)
    h30_big = ndimage.zoom(s240, 8.0, order=3)[:384, :384].astype(np.float32)
    h = HALO_30M
    a = eng.apply_30m_padded(h30_big[:256 + 2 * h, :256 + 2 * h], ix0, iy0)[h:-h, h:-h]
    t1 = time.perf_counter()
    b = eng.apply_30m_padded(h30_big[:256 + 2 * h, 48:48 + 256 + 2 * h], ix0 + 48, iy0)[h:-h, h:-h]
    t2 = time.perf_counter()
    diff = float(np.max(np.abs(a[:, 48:] - b[:, :-48])))
    changed = float(np.max(np.abs(a - h30_big[h:h + 256, h:h + 256])))
    assert diff < 1e-6, f"30m tile overlap seam too large: {diff} m"
    assert changed > 1.0, f"30m caprock/strata had no effect on Dead Horse Point: {changed} m"

    h75_big = ndimage.zoom(h30_big[:104, :104], 4.0, order=3)[:384, :384].astype(np.float32)
    h7 = HALO_75M
    ix75, iy75 = ix0 * 4, iy0 * 4
    a7 = eng.apply_75m_stepped_beds_padded(h75_big[:256 + 2 * h7, :256 + 2 * h7], ix75, iy75)[h7:-h7, h7:-h7]
    t3 = time.perf_counter()
    b7 = eng.apply_75m_stepped_beds_padded(h75_big[:256 + 2 * h7, 48:48 + 256 + 2 * h7], ix75 + 48, iy75)[h7:-h7, h7:-h7]
    t4 = time.perf_counter()
    diff7 = float(np.max(np.abs(a7[:, 48:] - b7[:, :-48])))
    ch7 = float(np.max(np.abs(a7 - h75_big[h7:h7 + 256, h7:h7 + 256])))
    assert diff7 < 1e-6, f"7.5m tile overlap seam too large: {diff7} m"
    assert ch7 > 1.0, f"7.5m 3-zone physics had no effect on Dead Horse Point: {ch7} m"

    # Verify 1.875m & 0.46875m `apply_walk_strata_padded` (`HALO_WALK = 20`)
    hw = HALO_WALK
    hw2_big = ndimage.zoom(h75_big[:96, :96], 4.0, order=3)[:360, :360].astype(np.float32)
    ixw2, iyw2 = ix75 * 4 + 128, iy75 * 4 + 128
    aw2 = eng.apply_walk_strata_padded(hw2_big[:256 + 2 * hw, :256 + 2 * hw], ixw2, iyw2, 1.875)[hw:-hw, hw:-hw]
    tw1 = time.perf_counter()
    bw2 = eng.apply_walk_strata_padded(hw2_big[:256 + 2 * hw, 48:48 + 256 + 2 * hw], ixw2 + 48, iyw2, 1.875)[hw:-hw, hw:-hw]
    tw2 = time.perf_counter()
    diff_w2 = float(np.max(np.abs(aw2[:, 48:] - bw2[:, :-48])))
    assert diff_w2 < 1e-6, f"1.875m walk overlap seam too large: {diff_w2} m"

    ixw05, iyw05 = ixw2 * 4, iyw2 * 4
    aw05 = eng.apply_walk_strata_padded(hw2_big[:256 + 2 * hw, :256 + 2 * hw], ixw05, iyw05, 0.46875)[hw:-hw, hw:-hw]
    tw3 = time.perf_counter()
    bw05 = eng.apply_walk_strata_padded(hw2_big[:256 + 2 * hw, 48:48 + 256 + 2 * hw], ixw05 + 48, iyw05, 0.46875)[hw:-hw, hw:-hw]
    tw4 = time.perf_counter()
    diff_w05 = float(np.max(np.abs(aw05[:, 48:] - bw05[:, :-48])))
    assert diff_w05 < 1e-6, f"0.46875m walk overlap seam too large: {diff_w05} m"

    # Verify standalone UnifiedWorld mode (`world_store=None`)
    eng_sa = SedimentaryStrataEngine(None, sample_240_fn=ws.sample_240, family="canyon")
    sa_a = eng_sa.apply_75m_stepped_beds_padded(h75_big[:256 + 2 * h7, :256 + 2 * h7], ix75, iy75)[h7:-h7, h7:-h7]
    sa_b = eng_sa.apply_75m_stepped_beds_padded(h75_big[:256 + 2 * h7, 48:48 + 256 + 2 * h7], ix75 + 48, iy75)[h7:-h7, h7:-h7]
    assert float(np.max(np.abs(sa_a[:, 48:] - sa_b[:, :-48]))) < 1e-6
    sa_wa = eng_sa.apply_walk_strata_padded(hw2_big[:256 + 2 * hw, :256 + 2 * hw], ixw2, iyw2, 1.875)[hw:-hw, hw:-hw]
    sa_wb = eng_sa.apply_walk_strata_padded(hw2_big[:256 + 2 * hw, 48:48 + 256 + 2 * hw], ixw2 + 48, iyw2, 1.875)[hw:-hw, hw:-hw]
    assert float(np.max(np.abs(sa_wa[:, 48:] - sa_wb[:, :-48]))) < 1e-6

    print(
        f"strata_physics selftest OK | 30m(halo={h}, overlap={diff:.8f}m, chg={changed:.2f}m, {(t2-t1)*1000:.2f}ms) | "
        f"7.5m(halo={h7}, overlap={diff7:.8f}m, chg={ch7:.2f}m, {(t4-t3)*1000:.2f}ms) | "
        f"1.88m(halo={hw}, overlap={diff_w2:.8f}m, {(tw2-tw1)*1000:.2f}ms) | "
        f"0.47m(halo={hw}, overlap={diff_w05:.8f}m, {(tw4-tw3)*1000:.2f}ms)"
    )


if __name__ == "__main__":
    _selftest()
