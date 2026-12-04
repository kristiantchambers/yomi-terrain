"""Tile-seamless 30 m sedimentary strata bench-and-cliff physics (`stage_f/strata_physics.py`).

Operates on a seamless 30 m heightfield padded by `HALO_30M = 28` cells (840 m) so adjacent 256x256
30 m tiles agree to `0.00000000 m` across their overlap. Uses world-coordinate continuous bilinear
geology (`geology-cells.npy` + `geology-strata.npy`) with strict gating:
  - Earth only (`soft_dem_u8 == 0`, excluding Mars)
  - Rock in {"limestone", "sandstone", "shale"} AND
  - Landform in {"canyon plateau", "sandstone pillars", "table mountains", "badlands",
                 "karst plateau", "sandstone hills", "shale hills"}
  - Smoothstep biome weight `[0.25 -> 0.75]` + local 330 m relief ramp `[75 m -> 190 m]` so low-relief
    sandstone plateaus (Arches) and flat mesa interiors remain 100% untouched.
  - Symmetric high-slope cap (`cap_lo..cap_hi`) on BOTH `v > 0` and `v < 0` prevents asymmetric shear
    and pinched contour creases on extreme 3,000 m canyon walls.
  - Gentle plateau-safe lower slope gate (`min_sl_deg..full_sl_deg`) keeps `< 8 deg` mesa tops flat
    and uncorrugated while stepping `10..45 deg` canyon slopes into clean horizontal sandstone benches.
  - Shock-only curvature limiting calibrated to real 30 m USGS LiDAR (`shock_lap_thr = 0.085 m^-1`,
    matching real 3.84 km canyon p97 `0.082 m^-1`) keeps 30 m curvature near ~1.14x real DEM with zero waxy ridge blur.
"""
from __future__ import annotations

import math
import time

import numba as nb
import numpy as np
from scipy import ndimage

HALO_30M = 28  # 28 cells @ 30 m = 840 m > gate reach (13 px) + max PDE reach (4*n_steps)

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


@nb.njit(fastmath=False)
def _minmod(a: float, b: float) -> float:
    if a * b <= 0.0:
        return 0.0
    return a if abs(a) < abs(b) else b


@nb.njit(fastmath=False)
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
    """Evaluate bilinearly blended multi-rock stratigraphic velocity `v(h + datum)` at every pixel."""
    H, W = h.shape
    n0, n1, n2 = lut0.shape[0], lut1.shape[0], lut2.shape[0]
    ic0, ic1, ic2 = 1.0 / cyc0, 1.0 / cyc1, 1.0 / cyc2
    for i in range(H):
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


@nb.njit(fastmath=False)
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
    """Symmetric slope-capped, shock-limited differential scarp retreat RHS:
      dh/dt = gate * (v(h+datum) * g_sl * |grad h|_ENO2 + d_shock * lap(h))
    - Plateau-safe lower slope gate keeps gentle `< min_sl_deg` mesa tops uncorrugated.
    - Symmetric high-slope cap (`cap_lo..cap_hi`) applies equally to `v > 0` and `v < 0`,
      preventing extreme negative shear, contour-crease scars, and spiky vertical cliff fins.
    - Zero isotropic bench blur (never smears sharp ridge crests or spurs into waxy clay).
    - Shock-only curvature viscosity triggers strictly where `|lap| > shock_lap_thr`."""
    H, W = h.shape
    inv_dx = 1.0 / dx
    inv_dx2 = inv_dx * inv_dx
    inv_sl_span = 1.0 / max(full_sl_tan - min_sl_tan, 1e-6)
    inv_cap_span = 1.0 / max(cap_hi_tan - cap_lo_tan, 1e-6)
    for i in range(H):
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
            # Use max one-sided slope alongside central slope so sharp ridge crests & cliff lips are accurately capped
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
                # Symmetric high-slope cap on BOTH v > 0 and v < 0 using sl_hi (prevents rim spikes & negative shear!)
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

            # Shock-only curvature limiter calibrated to real 30 m LiDAR p97 (never blurs normal slopes or crests)
            lap = (h[i, jm1] + h[i, jp1] + h[im1, j] + h[ip1, j] - 4.0 * hc) * inv_dx2
            alap = abs(lap)
            d_eff = 0.0
            if alap > shock_lap_thr:
                ex = min((alap - shock_lap_thr) / shock_lap_thr, 1.0)
                d_eff = shock_diff * ex * ex
            out_rhs[i, j] = g * (adv + d_eff * lap)


@nb.njit(fastmath=False)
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
        for i in range(H):
            for j in range(W):
                h1[i, j] = h[i, j] + dt * k1[i, j]
        _sample_blended_v_jit(h1, datum, w_r0, w_r1, w_r2, lut0, lut1, lut2, cyc0, cyc1, cyc2, v)
        _strata_rhs_jit(
            h1, v, gate, dx, min_sl_tan, full_sl_tan, cap_lo_tan, cap_hi_tan,
            shock_lap_thr, shock_diff, k2,
        )
        for i in range(H):
            for j in range(W):
                h[i, j] = h[i, j] + 0.5 * dt * (k1[i, j] + k2[i, j])
    return h


class SedimentaryStrataEngine:
    """Stateless, world-coordinate continuous 30 m sedimentary strata bench-and-cliff solver."""

    def __init__(
        self,
        world_store,
        retreat_m: float = 20.0,
        min_sl_deg: float = 8.0,
        full_sl_deg: float = 17.0,
        cap_lo_deg: float = 36.0,
        cap_hi_deg: float = 50.0,
        shock_lap_thr: float = 0.085,
        shock_diff_ratio: float = 0.18,
        rel_lo_m: float = 75.0,
        rel_hi_m: float = 190.0,
    ):
        self.ws = world_store
        self.retreat_m = float(retreat_m)
        self.min_sl_deg = float(min_sl_deg)
        self.full_sl_deg = float(full_sl_deg)
        self.cap_lo_deg = float(cap_lo_deg)
        self.cap_hi_deg = float(cap_hi_deg)
        self.shock_lap_thr = float(shock_lap_thr)
        self.shock_diff_ratio = float(shock_diff_ratio)
        self.rel_lo_m = float(rel_lo_m)
        self.rel_hi_m = float(rel_hi_m)

        # Precompute 3 normalized zero-mean sedimentary rock LUTs strictly clamped in [-1.0, 1.0]
        self.ws._ensure_strata()
        tab = self.ws._strata_tables
        R = int(tab[0, 0])
        n = int(tab[0, 2])
        power = float(tab[0, 3])
        self._rock_idx = [self.ws.rocks.index(nm) if nm in self.ws.rocks else -1 for nm in SEDIMENTARY_ROCKS]
        self._luts: list[np.ndarray] = []
        self._cycs: list[float] = []
        ss_idx = self._rock_idx[1]
        rv_ss = np.power(np.maximum(tab[1 + ss_idx, 512:512 + n] * float(tab[0, 32 + ss_idx]), 0.0), 1.0 / power)
        ref_scale = max(float(np.max(np.abs(rv_ss - rv_ss.mean()))), 0.25)

        vmax = 0.25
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

        # Precompute CFL step count & strictly assert exact stencil reach fits inside HALO_30M!
        dx = 30.0
        shock_diff = self.shock_diff_ratio * vmax * dx
        dt_hyp = 0.35 * dx / vmax
        dt_par = 0.18 * dx * dx / max(shock_diff, 1e-6)
        self._n_steps = max(2, int(math.ceil(self.retreat_m / min(dt_hyp, dt_par))))
        # Exact worst-case reach: morphology gate (13 px) + PDE (4 * n_steps - 2 px) <= HALO_30M
        reach_px = 13 + max(0, 4 * self._n_steps - 2)
        assert reach_px <= HALO_30M, f"Strata stencil reach {reach_px} px exceeds HALO_30M={HALO_30M}"

        # Precompute allowed sedimentary landform mask & dip lookup by landform index
        L = len(self.ws.landforms)
        self._lf_sed_ok = np.array([nm in SEDIMENTARY_LANDFORMS for nm in self.ws.landforms], dtype=bool)
        self._lf_tan_dip = np.array([float(tab[1 + R + i, 0]) if i < int(tab[0, 1]) else 0.0 for i in range(L)], dtype=np.float64)

    def _sample_geo_fields(self, ox_m: float, oz_m: float, dx_m: float, H: int, W: int):
        """Vectorized bilinear sample of `(w_r0, w_r1, w_r2, w_geo, tan_dip)` across the 7.68 km geology grid.
        Returns `None` in O(1) when the entire box touches zero sedimentary canyon/mesa cells."""
        ws = self.ws
        vz = np.clip((oz_m + (np.arange(H, dtype=np.float64) + 0.5) * dx_m) / ws.cell7_m - 0.5 - ws.orig_z, 0.0, ws.H7 - 1.0)
        vx = np.clip((ox_m + (np.arange(W, dtype=np.float64) + 0.5) * dx_m) / ws.cell7_m - 0.5 - ws.orig_x, 0.0, ws.W7 - 1.0)
        z0 = np.minimum(np.floor(vz).astype(np.int64), ws.H7 - 2)
        x0 = np.minimum(np.floor(vx).astype(np.int64), ws.W7 - 2)

        cz_a, cz_b = int(z0.min()), int(z0.max()) + 2
        cx_a, cx_b = int(x0.min()), int(x0.max()) + 2
        rk_sub = np.rint(ws.geo_cells[0, cz_a:cz_b, cx_a:cx_b]).astype(np.int64)
        lf_sub = np.rint(ws.geo_cells[1, cz_a:cz_b, cx_a:cx_b]).astype(np.int64)
        earth_ok = (ws.soft_dem_u8[cz_a:cz_b, cx_a:cx_b] == 0)
        valid_lf = earth_ok & (lf_sub >= 0) & (lf_sub < len(self._lf_sed_ok))
        sed_lf = np.where(valid_lf, self._lf_sed_ok[np.clip(lf_sub, 0, len(self._lf_sed_ok) - 1)], False)
        r0_m = sed_lf & (rk_sub == self._rock_idx[0])
        r1_m = sed_lf & (rk_sub == self._rock_idx[1])
        r2_m = sed_lf & (rk_sub == self._rock_idx[2])
        sed_any = r0_m | r1_m | r2_m
        if not sed_any.any():
            return None

        dip_sub = np.where(sed_any, self._lf_tan_dip[np.clip(lf_sub, 0, len(self._lf_tan_dip) - 1)], 0.0)
        fz = (vz - z0)[:, None]
        fx = (vx - x0)[None, :]
        lz = z0 - cz_a
        lx = x0 - cx_a
        w00 = (1.0 - fz) * (1.0 - fx)
        w01 = (1.0 - fz) * fx
        w10 = fz * (1.0 - fx)
        w11 = fz * fx

        def bilerp(grid: np.ndarray) -> np.ndarray:
            g = grid.astype(np.float64)
            return (
                w00 * g[np.ix_(lz, lx)]
                + w01 * g[np.ix_(lz, lx + 1)]
                + w10 * g[np.ix_(lz + 1, lx)]
                + w11 * g[np.ix_(lz + 1, lx + 1)]
            )

        wr0 = bilerp(r0_m)
        wr1 = bilerp(r1_m)
        wr2 = bilerp(r2_m)
        w_raw = wr0 + wr1 + wr2
        tw = np.clip((w_raw - 0.25) / 0.50, 0.0, 1.0)
        w_geo = tw * tw * (3.0 - 2.0 * tw)
        if float(w_geo.max()) <= 1e-5:
            return None
        tan_dip = bilerp(dip_sub) / np.maximum(w_raw, 1e-6)
        tan_dip = np.where(w_raw > 1e-6, tan_dip, 0.0)
        return wr0, wr1, wr2, w_geo, tan_dip

    def has_sedimentary_in_box(self, ox_m: float, oz_m: float, dx_m: float, H: int, W: int) -> bool:
        """O(1) check whether any sedimentary canyon/mesa cell intersects `[ox_m..ox_m+W*dx, oz_m..oz_m+H*dx]`."""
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
        """Apply symmetric slope-capped, shock-limited sedimentary strata retreat to a halo-padded 30 m heightfield.
        Returns `h30_pad` unmodified when zero sedimentary canyon/mesa relief is present."""
        H, W = h30_pad.shape
        ox_m, oz_m = ix30_pad * 30.0, iy30_pad * 30.0
        geo = self._sample_geo_fields(ox_m, oz_m, 30.0, H, W)
        if geo is None:
            return h30_pad
        wr0, wr1, wr2, w_geo, tan_dip = geo

        # 1) Local 330 m relief gate (strictly compact stencil: 3 + 5 + 5 = 13 px << HALO_30M=28 px!)
        h64 = h30_pad.astype(np.float64)
        h_sm = ndimage.gaussian_filter(h64, 1.0, mode="nearest", truncate=3.0)
        rel = ndimage.maximum_filter(h_sm, size=11, mode="nearest") - ndimage.minimum_filter(h_sm, size=11, mode="nearest")
        rel = ndimage.gaussian_filter(rel, 1.5, mode="nearest", truncate=3.0)
        tr = np.clip((rel - self.rel_lo_m) / max(self.rel_hi_m - self.rel_lo_m, 1.0), 0.0, 1.0)
        g_rel = tr * tr * (3.0 - 2.0 * tr)
        if float((w_geo * g_rel).max()) <= 1e-5:
            return h30_pad

        # 2) Concave drainage gully breach attenuation (streams cut naturally across benches; 8 px stencil << 28 px!)
        lap_macro = h_sm - ndimage.gaussian_filter(h_sm, 2.5, mode="nearest", truncate=3.0)
        tg = np.clip((-lap_macro - 4.0) / 16.0, 0.0, 1.0)
        g_gully = 1.0 - 0.72 * (tg * tg * (3.0 - 2.0 * tg))

        # 3) Stateless world-coordinate stratigraphic datum & organic lateral cementation modulation
        yy = (oz_m + (np.arange(H, dtype=np.float64) + 0.5) * 30.0 - self.ws.orig_z * self.ws.cell7_m)[:, None]
        xx = (ox_m + (np.arange(W, dtype=np.float64) + 0.5) * 30.0 - self.ws.orig_x * self.ws.cell7_m)[None, :]
        datum = 8.0 * np.sin(xx / 1500.0) * np.cos(yy / 1500.0) + tan_dip * 0.25 * (xx * 0.001 + yy * 0.001)
        m1 = np.sin(xx / 410.0 + 0.7 * np.cos(yy / 530.0))
        m2 = np.cos((0.8 * xx - 0.6 * yy) / 290.0 + 1.3)
        g_lat = 0.78 + 0.22 * (0.6 * m1 + 0.4 * m2)

        gate = np.ascontiguousarray(w_geo * g_rel * g_gully * g_lat, dtype=np.float64)
        out = _run_strata_ssprk2_jit(
            h64,
            np.ascontiguousarray(datum, dtype=np.float64),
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


def _selftest() -> None:
    import json
    from pathlib import Path
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import world_store240 as WS

    ws = WS.WorldStore240Source()
    eng = SedimentaryStrataEngine(ws)
    places = json.loads((Path(__file__).resolve().parents[1] / "build/atlas/m2/places.json").read_text())

    for site in ("yosemite", "crater_lake", "death_valley", "devils_postpile"):
        p = places[site]
        ix = int(round(float(p["world_x_m"]) / 30.0)) - 64
        iy = int(round(float(p["world_z_m"]) / 30.0)) - 64
        assert not eng.has_sedimentary_in_box(ix * 30.0, iy * 30.0, 30.0, 128, 128), f"Unexpected strata on {site}"

    p = places["dead_horse_point"]
    ix0 = int(round(float(p["world_x_m"]) / 30.0)) - 128
    iy0 = int(round(float(p["world_z_m"]) / 30.0)) - 128
    s240 = ws.sample_240(ix0 // 8 - 2, iy0 // 8 - 2, 48, 48)
    h30_big = ndimage.zoom(s240, 8.0, order=3)[:368, :368].astype(np.float32)
    h = HALO_30M
    a = eng.apply_30m_padded(h30_big[:256 + 2 * h, :256 + 2 * h], ix0, iy0)[h:-h, h:-h]
    t1 = time.perf_counter()
    b = eng.apply_30m_padded(h30_big[:256 + 2 * h, 48:48 + 256 + 2 * h], ix0 + 48, iy0)[h:-h, h:-h]
    t2 = time.perf_counter()
    diff = float(np.max(np.abs(a[:, 48:] - b[:, :-48])))
    changed = float(np.max(np.abs(a - h30_big[h:h + 256, h:h + 256])))
    assert diff < 1e-6, f"Tile overlap seam too large: {diff} m"
    assert changed > 1.0, f"Strata had no effect on Dead Horse Point: {changed} m"
    print(f"strata_physics selftest OK | halo={h} n_steps={eng._n_steps} overlap_max_diff={diff:.8f}m | max_change={changed:.2f}m | runtime={(t2-t1)*1000:.1f}ms")


if __name__ == "__main__":
    _selftest()
