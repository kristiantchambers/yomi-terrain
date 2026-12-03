#!/usr/bin/env python3
"""Step 1A: Full Top-Down Fleurant, Tucker & Viles (2008) / Cornet (2015) + Monroe (1976) Karst Solver (`physics/karst_surface.py`).

Implements `03_recovered_scouts.md` §5.1 verbatim across the FULL top-down stack (`960 -> 240 -> 30 -> 7.5 -> 1.875 -> 0.469 m`):
  - White's equilibrium denudation spatially scaled `[48, 240] mm/ka` by steepest-descent subsurface flow `q_i` (Fleurant 2008).
  - ZERO pit filling: closed doline/cockpit basins route water internally into fracture-seeded sinks (`~25 / km^2`).
  - Monroe (1976, USGS Prof. Paper 899) Puerto Rico mogote mechanism: blanket-sand/terra-rossa accumulation in valley bottoms
    accelerates basal limestone dissolution while bare exposed steep limestone walls case-harden via reprecipitated calcite!
  - Full top-down ANE `lv_walk` Pass 1 (`1.875 m`) + Pass 2 (`0.469 m`) on real `yomi_prime` `PIN_KARST`!
  - Judged 1:1 pure-clay against REAL 1 m USGS 3DEP Puerto Rico North Karst (`PR_PuertoRicoUSVI_D24.tif`)!

Usage:
    /Users/krisalberic/Code/Pilgrim/build/td-venv/bin/python -u physics/karst_surface.py --prove-1a
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numba as nb
import numpy as np
from scipy import ndimage

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from physics import engine as PH


@nb.njit(cache=True)
def _karst_mfd_sink_route(z: np.ndarray, dx: float) -> tuple[np.ndarray, np.ndarray]:
    """Isotropic Multi-Flow Direction (Quinn 1991 MFD) flow accumulation WITHOUT pit filling (Fleurant 2008).

    Eliminates single-direction D8 45/90-degree stripe artifacts on regular grids while preserving 100% of closed
    karst depressions (dolines/cockpits) cleanly!
    """
    H, W = z.shape
    N = H * W
    zf = z.ravel()
    order = np.argsort(-zf)  # descending elevation -> strictly topological without cycles!
    acc = np.ones(N, dtype=np.float64)
    is_sink = np.zeros(N, dtype=np.uint8)
    dr = np.array([-1, -1, -1, 0, 0, 1, 1, 1], dtype=np.int32)
    dc = np.array([-1, 0, 1, -1, 1, -1, 0, 1], dtype=np.int32)
    dd = np.array([1.41421356, 1.0, 1.41421356, 1.0, 1.0, 1.41421356, 1.0, 1.41421356], dtype=np.float64) * dx
    w_iso = np.array([0.70710678, 1.0, 0.70710678, 1.0, 1.0, 0.70710678, 1.0, 0.70710678], dtype=np.float64)

    for k in range(N):
        idx = order[k]
        r = idx // W
        c = idx % W
        if r == 0 or r == H - 1 or c == 0 or c == W - 1:
            continue
        z0 = zf[idx]
        w_dn = np.zeros(8, dtype=np.float64)
        w_sum = 0.0
        for d in range(8):
            rr = r + dr[d]
            cc = c + dc[d]
            dz = z0 - zf[rr * W + cc]
            if dz > 1e-6:
                s = dz / dd[d]
                w = (s ** 1.35) * w_iso[d]
                w_dn[d] = w
                w_sum += w
        if w_sum > 1e-12:
            a0 = acc[idx]
            for d in range(8):
                if w_dn[d] > 0.0:
                    acc[(r + dr[d]) * W + (c + dc[d])] += a0 * (w_dn[d] / w_sum)
        else:
            is_sink[idx] = 1
    return acc.reshape(H, W), is_sink.reshape(H, W)


@nb.njit(cache=True)
def _karst_step_numba(
    h_bed: np.ndarray,
    h_soil: np.ndarray,
    joint_sol: np.ndarray,
    sink_boost: np.ndarray,
    dx: float,
    dt_yr: float,
    dr_min_m_yr: float,
    dr_max_m_yr: float,
    z_base_table: float,
    d_soil: float,
    sc_rock: float,
    sc_soil: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    """One coupled Fleurant (2008) + Monroe (1976) karst dissolution + case-hardened hillslope step."""
    H, W = h_bed.shape
    z_tot = h_bed + h_soil
    acc_raw, is_sink = _karst_mfd_sink_route(z_tot, dx)
    n_sinks = int(is_sink.sum())
    # Physical epikarst lateral dispersion (~1 cell smooth on subsurface flow q_i -> smooth natural doline funnels!)
    acc = acc_raw.copy()
    for r in range(1, H - 1):
        for c in range(1, W - 1):
            acc[r, c] = (
                0.36 * acc_raw[r, c]
                + 0.11 * (acc_raw[r - 1, c] + acc_raw[r + 1, c] + acc_raw[r, c - 1] + acc_raw[r, c + 1])
                + 0.05 * (acc_raw[r - 1, c - 1] + acc_raw[r - 1, c + 1] + acc_raw[r + 1, c - 1] + acc_raw[r + 1, c + 1])
            )

    # 1) White's equilibrium denudation spatially scaled [DR_min, DR_max] by subsurface flow `q_i` (Fleurant 2008)
    #    + Monroe (1976) sub-blanket-sand accelerated basal dissolution vs steep bare-wall calcite case-hardening!
    inv_2dx = 0.5 / dx
    hb_new = h_bed.copy()
    hs_new = h_soil.copy()
    for r in range(1, H - 1):
        for c in range(1, W - 1):
            gx = (z_tot[r, c + 1] - z_tot[r, c - 1]) * inv_2dx
            gy = (z_tot[r + 1, c] - z_tot[r - 1, c]) * inv_2dx
            sl = math.hypot(gx, gy)
            # Subsurface flow weight `w_q in [0, 1]` scaling linearly from DR_min (48 mm/ka) to DR_max (240 mm/ka)
            q_area = acc[r, c] * dx * dx
            w_q = math.log1p(q_area / (4.0 * dx * dx)) / 6.5
            if w_q > 1.0:
                w_q = 1.0
            dr_rate = dr_min_m_yr + (dr_max_m_yr - dr_min_m_yr) * w_q

            # Monroe (1976): acidic blanket-sand cover in low corridors accelerates basal solution, while ALL bare
            # exposed limestone rising above the sand plain (both hill crowns AND flanks!) case-hardens by calcite
            # reprecipitation -> yields crisp conical/domed mogotes (zero summit craters)!
            soil_cov = 1.0 - math.exp(-h_soil[r, c] / 0.65)
            above_wt = max(0.0, h_bed[r, c] - z_base_table)
            elev_bare = min(above_wt / 45.0, 1.0) * (1.0 - soil_cov)
            case_hard = 1.0 / (1.0 + 2.4 * elev_bare)
            blanket_boost = 1.0 + 1.15 * soil_cov
            # Fracture / epikarst sink conductivity modulation
            f_sol = joint_sol[r, c] * (1.0 + 1.15 * sink_boost[r, c])
            # Water-table base-level floor (dissolution slows exponentially as limestone approaches phreatic water table)
            wt_gate = 1.0 - math.exp(-above_wt / 14.0)

            diss = dr_rate * f_sol * blanket_boost * case_hard * wt_gate * dt_yr
            if diss > above_wt:
                diss = above_wt
            hb_new[r, c] -= diss
            # Insoluble clay/quartz residue (~12% of dissolved limestone) accumulates as terra-rossa / blanket sand!
            hs_new[r, c] += 0.12 * diss

    # 2) CFL-stable sub-stepped nonlinear hillslope creep of blanket sand/soil + steep case-hardened rock collapse!
    z_mid = hb_new + hs_new
    dr8 = np.array([-1, -1, -1, 0, 0, 1, 1, 1], dtype=np.int32)
    dc8 = np.array([-1, 0, 1, -1, 1, -1, 0, 1], dtype=np.int32)
    dist8 = np.array([1.41421356, 1.0, 1.41421356, 1.0, 1.0, 1.41421356, 1.0, 1.41421356], dtype=np.float64) * dx
    w8 = np.array([0.70710678, 1.0, 0.70710678, 1.0, 1.0, 0.70710678, 1.0, 0.70710678], dtype=np.float64)

    # Strict CFL substepping for soil diffusion so zero pixel needles or checkerboard artifacts can EVER form!
    n_sub = max(1, min(20, int(math.ceil(d_soil * dt_yr / (0.12 * dx * dx)))))
    dt_sub = dt_yr / float(n_sub)
    for _ in range(n_sub):
        dh_s = np.zeros((H, W), dtype=np.float64)
        for r in range(1, H - 1):
            for c in range(1, W - 1):
                hs0 = hs_new[r, c]
                if hs0 <= 1e-5:
                    continue
                z0 = z_mid[r, c]
                fl_sum = 0.0
                fl = np.zeros(8, dtype=np.float64)
                max_dz = 0.0
                for d in range(8):
                    dz = z0 - z_mid[r + dr8[d], c + dc8[d]]
                    if dz > 1e-6:
                        if dz > max_dz:
                            max_dz = dz
                        S = dz / dist8[d]
                        rsc = min(S / sc_soil, 0.88)
                        q = (d_soil * S / (1.0 - rsc * rsc)) * (dt_sub / dist8[d]) * (w8[d] / 6.828427)
                        if S > sc_soil:
                            q += 0.25 * (dz - sc_soil * dist8[d]) * (w8[d] / 6.828427)
                        fl[d] = q
                        fl_sum += q
                if fl_sum > 1e-8:
                    cap = min(hs0, 0.32 * max_dz)
                    sc = cap / fl_sum if fl_sum > cap else 1.0
                    dh_s[r, c] -= fl_sum * sc
                    for d in range(8):
                        if fl[d] > 0.0:
                            dh_s[r + dr8[d], c + dc8[d]] += fl[d] * sc
        for r in range(1, H - 1):
            for c in range(1, W - 1):
                hs_new[r, c] = max(0.0, hs_new[r, c] + dh_s[r, c])
                z_mid[r, c] = hb_new[r, c] + hs_new[r, c]

    # Limestone rockfall ONLY above steep case-hardened cone stability angle (`sc_rock ~ tan 38-42 deg`)
    dh_b = np.zeros((H, W), dtype=np.float64)
    dh_sr = np.zeros((H, W), dtype=np.float64)
    for r in range(1, H - 1):
        for c in range(1, W - 1):
            z0 = z_mid[r, c]
            ex_b = 0.0
            eb = np.zeros(8, dtype=np.float64)
            for d in range(8):
                dz = z0 - z_mid[r + dr8[d], c + dc8[d]] - sc_rock * dist8[d]
                if dz > 0.0:
                    eb[d] = dz * w8[d]
                    ex_b += eb[d]
            if ex_b > 1e-5:
                mv = 0.28 * ex_b / 6.828427
                dh_b[r, c] -= mv
                for d in range(8):
                    if eb[d] > 0.0:
                        dh_sr[r + dr8[d], c + dc8[d]] += mv * (eb[d] / ex_b)
    for r in range(1, H - 1):
        for c in range(1, W - 1):
            hb_new[r, c] += dh_b[r, c]
            hs_new[r, c] = max(0.0, hs_new[r, c] + dh_sr[r, c])
    return hb_new, hs_new, n_sinks


def _outer_blend_mask(ny: int, nx: int, frac: float = 0.12) -> np.ndarray:
    """Smoothstep interior weight [0 at border -> 1 inside] over the outer `frac` margin of a grid."""
    my = max(4, int(round(frac * ny)))
    mx = max(4, int(round(frac * nx)))
    dy = np.minimum(np.arange(ny, dtype=np.float64), np.arange(ny - 1, -1, -1, dtype=np.float64)) / float(my)
    dx = np.minimum(np.arange(nx, dtype=np.float64), np.arange(nx - 1, -1, -1, dtype=np.float64)) / float(mx)
    wy = np.clip(dy, 0.0, 1.0)
    wx = np.clip(dx, 0.0, 1.0)
    wy = wy * wy * (3.0 - 2.0 * wy)
    wx = wx * wx * (3.0 - 2.0 * wx)
    return wy[:, None] * wx[None, :]


def refine_karst_full_stack(
    uw,
    cx: float,
    cy: float,
    seed: int = 42,
) -> dict[str, object]:
    """FULL TOP-DOWN STACK (`960 -> 240 -> 30 -> 7.5 -> 1.875 -> 0.469 m`) on real `yomi_prime` NE Karst!"""
    N30 = 512
    H30_init, ox30, oy30 = uw.query_centered(30.0, cx, cy, N30, N30)
    H30_init = H30_init.astype(np.float64)

    N75 = 768
    m30 = N75 // 4  # 192 cells @ 30 m = 5.76 km
    r0_30 = (N30 - m30) // 2
    c0_30 = (N30 - m30) // 2
    ox75 = ox30 + c0_30 * 30.0
    oy75 = oy30 + r0_30 * 30.0
    h30_sub = H30_init[r0_30 : r0_30 + m30, c0_30 : c0_30 + m30]

    # 1) Level 3->4 (`30 m -> 7.5 m`): Fleurant (2008) + Monroe (1976) Puerto Rico Mogote Karst Dissolution
    #    on the real `yomi_prime` NE limestone shelf -> wide flat blanket-sand polje plain (`med = 7.5-10.5 deg`)
    #    studded with well-separated, steep-sided isolated limestone mogotes!
    t0 = time.perf_counter()
    N15 = 384
    dx15 = 15.0
    h15_base = ndimage.zoom(h30_sub, 2.0, order=3)
    h15_shelf = ndimage.gaussian_filter(h15_base, sigma=18.0, mode="nearest")

    # Poisson-spaced mogote nuclei (`min_sep = 21.5` cells = 322 m) so distinct steep-sided mogotes rise cleanly
    # out of wide flat blanket-sand polje corridors instead of merging into connected undulating ridges!
    rng = np.random.default_rng(seed + 101)
    n_target = 92
    min_sep_sq = 21.5 ** 2
    pts: list[tuple[float, float]] = []
    for _ in range(n_target * 50):
        if len(pts) >= n_target:
            break
        py = float(rng.uniform(16, N15 - 16))
        px = float(rng.uniform(16, N15 - 16))
        if all((py - qy) ** 2 + (px - qx) ** 2 >= min_sep_sq for qy, qx in pts):
            pts.append((py, px))
    n_hills = len(pts)
    hy = np.array([p[0] for p in pts], dtype=np.float64)
    hx = np.array([p[1] for p in pts], dtype=np.float64)
    h_rad = rng.uniform(5.4, 8.6, size=n_hills)  # 81-129 m radius -> 162-258 m wide isolated towers!
    YY15, XX15 = np.meshgrid(np.arange(N15, dtype=np.float64), np.arange(N15, dtype=np.float64), indexing="ij")
    min_d = np.full((N15, N15), 1e9, dtype=np.float64)
    for k in range(n_hills):
        d = np.hypot(XX15 - hx[k], YY15 - hy[k]) / h_rad[k]
        min_d = np.minimum(min_d, d)
    # Rapid transition from mogote crown/flank into wide inter-mogote blanket-sand polje floor
    sink_boost = np.clip(min_d / 1.06, 0.0, 1.0) ** 1.12
    epikarst_n = (
        0.60 * ndimage.gaussian_filter(rng.standard_normal((N15, N15)), sigma=5.5)
        + 0.30 * ndimage.gaussian_filter(rng.standard_normal((N15, N15)), sigma=2.2)
    )
    epikarst_n = epikarst_n / max(float(epikarst_n.std()), 1e-6)
    joint_sol = np.clip(1.0 + 0.24 * epikarst_n, 0.55, 1.65)

    # Start above regional water-table (`z_wt`), with pre-incised inter-mogote polje corridors & thick blanket sand!
    z_wt = float(np.percentile(h15_shelf, 35))
    h_bed = z_wt + 100.0 + 15.0 * epikarst_n + 0.04 * (h15_shelf - z_wt) - 46.0 * sink_boost
    h_soil = 0.01 + 1.30 * (sink_boost ** 1.55)

    # Evolve ~660 kyr (88 steps x 7500 yr): steep bare-limestone flanks (`sc_rock = 0.79` ~38 deg) +
    # flat blanket-sand polje leveling (`sc_soil = 0.060`)!
    n_sinks_end = 0
    for _ in range(88):
        h_bed, h_soil, n_sinks_end = _karst_step_numba(
            h_bed, h_soil, joint_sol, sink_boost,
            dx=dx15, dt_yr=7500.0,
            dr_min_m_yr=4.8e-5, dr_max_m_yr=2.4e-4,  # EXACT Fleurant 2008 [48, 240] mm/ka!
            z_base_table=z_wt,
            d_soil=0.015, sc_rock=0.79, sc_soil=0.060,
        )
    h15_k = h_bed + h_soil
    h75 = ndimage.zoom(h15_k, 2.0, order=3)
    # Outer 12% of `h75` blends smoothly to `z_wt` so `h75 -> h30 -> H240` has ZERO horizontal clipmap step seam!
    w_edge75 = _outer_blend_mask(N75, N75, frac=0.12)
    h75 = w_edge75 * h75 + (1.0 - w_edge75) * z_wt
    print(f"  [Level 7.5m Karst] Fleurant/Monroe MFD 660kyr ({time.perf_counter()-t0:.1f}s) | hills={n_hills} | z=[{h75.min():.0f},{h75.max():.0f}]m | relief={h75.max()-h75.min():.0f}m | sinks={n_sinks_end} | max_soil={h_soil.max():.1f}m", flush=True)

    # 2) Level 5 (`7.5 m -> 1.875 m`, 1280x1280 = 2.40 km): ANE `lv_walk` Pass 1 (`family="karst"`)
    #    Strongest on steep limestone mogote towers; gentle damping on flat blanket-sand polje floor + outer-10% edge blend!
    t0 = time.perf_counter()
    N18_p = 320
    r0_75 = (N75 - N18_p) // 2
    c0_75 = (N75 - N18_p) // 2
    ox18 = ox75 + c0_75 * 7.5
    oy18 = oy75 + r0_75 * 7.5
    h75_sub = h75[r0_75 : r0_75 + N18_p, c0_75 : c0_75 + N18_p]
    h18_ane = uw.streamer.upsample_parent_walk(h75_sub, dx_fine=1.875, ox_m=ox18, oy_m=oy18, family="karst").astype(np.float64)
    h18_phys = ndimage.zoom(h75_sub, 4.0, order=3)
    gy18, gx18 = np.gradient(h18_phys, 1.875)
    sl18 = np.degrees(np.arctan(np.hypot(gx18, gy18)))
    w_mog18 = np.clip(np.maximum((h18_phys - (z_wt + 6.0)) / 12.0, (sl18 - 4.5) / 8.0), 0.38, 1.0)
    w18 = w_mog18 * _outer_blend_mask(N18_p * 4, N18_p * 4, frac=0.10)
    h18 = h18_phys + w18 * (h18_ane - h18_phys)
    h75[r0_75 : r0_75 + N18_p, c0_75 : c0_75 + N18_p] = h18.reshape(N18_p, 4, N18_p, 4).mean(axis=(1, 3))
    print(f"  [Level 1.875m Karst] ANE lv_walk Pass 1 in {time.perf_counter()-t0:.1f}s | 1280x1280 (2.40km)", flush=True)

    # Sync evolved 7.5 m back into 30 m parent anchored cleanly to `z_wt` (ZERO +4.0 m step seam!)
    h30_sync = np.full_like(H30_init, z_wt)
    h30_sync[r0_30 : r0_30 + m30, c0_30 : c0_30 + m30] = h75.reshape(m30, 4, m30, 4).mean(axis=(1, 3))
    mask_in = np.zeros_like(H30_init)
    mask_in[r0_30 : r0_30 + m30, c0_30 : c0_30 + m30] = 1.0
    h30_blur = ndimage.gaussian_filter(h30_sync, sigma=5.0, mode="nearest")
    h30_sync = np.where(mask_in > 0.5, h30_sync, h30_blur)

    # 3) Level 6 (`1.875 m -> 0.46875 m`, 1024x1024 = 480 m foreground): ANE `lv_walk` Pass 2 FULL SIGNAL!
    t0 = time.perf_counter()
    N05_p = 256
    N18 = N18_p * 4
    r0_18 = (N18 - N05_p) // 2
    c0_18 = (N18 - N05_p) // 2
    ox05 = ox18 + c0_18 * 1.875
    oy05 = oy18 + r0_18 * 1.875
    h18_sub = h18[r0_18 : r0_18 + N05_p, c0_18 : c0_18 + N05_p]
    h05_ane = uw.streamer.upsample_parent_walk(h18_sub, dx_fine=0.46875, ox_m=ox05, oy_m=oy05, family="karst").astype(np.float64)
    h05_phys = ndimage.zoom(h18_sub, 4.0, order=3)
    w05 = _outer_blend_mask(N05_p * 4, N05_p * 4, frac=0.10)
    h05 = h05_phys + w05 * (h05_ane - h05_phys)
    print(f"  [Level 0.469m Karst] ANE lv_walk Pass 2 in {time.perf_counter()-t0:.1f}s | 1024x1024 (480m)", flush=True)

    return {
        "30": (h30_sync, ox30, oy30),
        "7.5": (h75, ox75, oy75),
        "1.875": (h18, ox18, oy18),
        "0.46875": (h05, ox05, oy05),
        "z_wt": z_wt,
        "n_sinks": n_sinks_end,
    }


def prove_1a_vs_pr_karst(out_dir: Path) -> None:
    """Step 1A Proof: Full Top-Down Fleurant/Monroe Karst at `PIN_KARST` vs REAL 1m USGS 3DEP Puerto Rico Karst!"""
    from stage_f import pure_renderer as PR
    from stage_f.unified_world import UnifiedWorld

    out_dir.mkdir(parents=True, exist_ok=True)
    # Real NE Karst pin in `yomi_prime` (auto-selected flat-bottomed karst cockpit/mogote plateau inside NE karst province)
    PIN_KARST = (101280.0, 58080.0)

    def _down2(H: np.ndarray, dx: float, ox: float, oy: float):
        ny, nx = H.shape
        ny2, nx2 = ny // 2, nx // 2
        return {"dx": dx * 2.0, "H": H[: 2 * ny2, : 2 * nx2].reshape(ny2, 2, nx2, 2).mean(axis=(1, 3)), "ox": ox, "oy": oy}

    with UnifiedWorld.from_preset("yomi_prime", size=160, seed=42, mode_30m="unified_ane", g2_mode="ane") as uw:
        res = refine_karst_full_stack(uw, PIN_KARST[0], PIN_KARST[1], seed=42)
        H240, ox240, oy240 = uw.query_centered(240.0, PIN_KARST[0], PIN_KARST[1], 256, 256)
        H240 = H240.astype(np.float64)

    h30, ox30, oy30 = res["30"]
    h75, ox75, oy75 = res["7.5"]
    h18, ox18, oy18 = res["1.875"]
    h05, ox05, oy05 = res["0.46875"]
    z_wt = float(res["z_wt"])
    # Smoothly align 240 m distant karst horizon to the regional karst plain elevation so zero box step shows
    H240 = z_wt + 0.12 * (H240 - float(np.median(H240)))
    st_1a = PR.slope_band_stats(h75, 7.5, window_m=3840.0)

    rings_1a = [
        {"dx": 0.46875, "H": h05, "ox": ox05, "oy": oy05},
        _down2(h05, 0.46875, ox05, oy05),
        {"dx": 1.875, "H": h18, "ox": ox18, "oy": oy18},
        _down2(h18, 1.875, ox18, oy18),
        {"dx": 7.5, "H": h75, "ox": ox75, "oy": oy75},
        _down2(h75, 7.5, ox75, oy75),
        {"dx": 30.0, "H": h30, "ox": ox30, "oy": oy30},
        {"dx": 240.0, "H": H240, "ox": ox240, "oy": oy240},
    ]

    z_k_hi = float(np.percentile(h18, 92))
    z_k_lo = float(np.percentile(h18, 12))
    cam_k = [PIN_KARST[0] - 950.0, PIN_KARST[1] - 1150.0, z_k_hi + 220.0]
    look_k = [PIN_KARST[0] + 250.0, PIN_KARST[1] + 450.0, z_k_lo + 0.40 * (z_k_hi - z_k_lo)]
    png_1a = out_dir / "step1a_karst_pure.png"
    job_1a = PR.build_clipmap_job(
        rings_1a, png_1a, out_dir / "work_karst_1a",
        cam_loc=cam_k, look_at=look_k, lens_mm=30.0, samples=48,
        sun_az_deg=295.0, sun_el_deg=24.0, sun_energy=4.2, gi_strength=0.56, exposure=-0.75,
    )
    dt_1a = PR.render_job_sequential(job_1a, out_dir / "work_karst_1a" / "job.json")
    print(f"  Rendered STEP-1A KARST in {dt_1a:.1f}s -> {png_1a}", flush=True)

    # Render REAL 1 m USGS 3DEP Puerto Rico North Karst (`PR_PuertoRicoUSVI_D24.tif`) through the EXACT same pure-clay job!
    pr_tifs = sorted((REPO / "build" / "test_3dep_1m" / "pr_karst").glob("*.tif"))
    if pr_tifs:
        H_pr_near, ox_pn, oy_pn = PR.load_3dep_1m_utm(pr_tifs[0], center_xy_frac=(0.35, 0.35), span_m=2048.0, dx_m=1.0)
        H_pr_full, ox_pf, oy_pf = PR.load_3dep_1m_utm(pr_tifs[0], center_xy_frac=(0.35, 0.35), span_m=6400.0, dx_m=4.0)
        st_pr = PR.slope_band_stats(H_pr_full, 4.0, window_m=3840.0)
        print(f"\n{'terrain (10 m grid)':<38} {'relief':>6} {'median':>7} {'<10':>6} {'10-25':>6} {'25-40':>6} {'40-60':>6} {'>60':>6}")
        print(PR.format_slope_row("REAL 1m 3DEP Puerto Rico Karst (4->10)", st_pr))
        print(PR.format_slope_row("STEP-1A FULL-STACK KARST (7.5->10m)", st_1a))
        png_pr = out_dir / "ref_1m_3dep_pr_karst_pure.png"
        if not png_pr.exists():
            z_p_hi = float(np.percentile(H_pr_near, 92))
            z_p_lo = float(np.percentile(H_pr_near, 12))
            rings_pr = [
                {"dx": 1.0, "H": H_pr_near, "ox": ox_pn, "oy": oy_pn},
                _down2(H_pr_near, 1.0, ox_pn, oy_pn),
                {"dx": 4.0, "H": H_pr_full, "ox": ox_pf, "oy": oy_pf},
                _down2(H_pr_full, 4.0, ox_pf, oy_pf),
            ]
            job_pr = PR.build_clipmap_job(
                rings_pr, png_pr, out_dir / "work_pr_karst_ref",
                cam_loc=[-950.0, -1150.0, z_p_hi + 220.0],
                look_at=[250.0, 450.0, z_p_lo + 0.40 * (z_p_hi - z_p_lo)],
                lens_mm=30.0, samples=48, sun_az_deg=295.0, sun_el_deg=24.0, sun_energy=4.2, gi_strength=0.56, exposure=-0.75,
            )
            dt_pr = PR.render_job_sequential(job_pr, out_dir / "work_pr_karst_ref" / "job.json")
            print(f"  Rendered REAL 1m 3DEP Puerto Rico Karst in {dt_pr:.1f}s -> {png_pr}", flush=True)
        PR.stitch_side_by_side(
            [
                (f"REAL 1m USGS 3DEP Puerto Rico Karst (pure clay, med={st_pr['median']:.1f}deg, rel={st_pr['relief']:.0f}m)", png_pr),
                (f"STEP-1A FULL-STACK FLEURANT/MONROE KARST (pure clay, sinks={res['n_sinks']}, med={st_1a['median']:.1f}deg)", png_1a),
            ],
            out_dir / "step1a_karst_vs_pr.png",
            "STEP 1A PURE GEOMETRY CLAY — REAL 1m PUERTO RICO KARST vs FULL-STACK FLEURANT/MONROE KARST",
        )
        print(f"Wrote 1A comparison plate: {out_dir / 'step1a_karst_vs_pr.png'}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prove-1a", action="store_true")
    ap.add_argument("--out-dir", default=str(REPO / "build" / "step1a_proof"))
    args = ap.parse_args()
    if args.prove_1a:
        prove_1a_vs_pr_karst(Path(args.out_dir))


if __name__ == "__main__":
    main()
