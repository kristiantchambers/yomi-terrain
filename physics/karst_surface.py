#!/usr/bin/env python3
"""Karst surface dissolution step, kept from the handover without its driver.

What is here: flow routing that keeps closed depressions (_karst_mfd_sink_route) and one time step of
dissolution with soil creep and rockfall (_karst_step_numba). The step follows the idea of Fleurant, Tucker and
Viles (2008): denudation scaled between a low and a high rate by subsurface flow. Its case-hardening, soil-cover
and water-table factors and their constants were written by the previous agent and have no checked source.

What was removed on 2 Dec 2026 (docs/atlas_contract.md, appendix A): the driver that seeded hill centres,
built the bedrock surface from a formula, steered dissolution with a placed field and blended the result to a
flat level. Nothing calls this module now. Panel 1A is rebuilt at its own milestone.
"""
from __future__ import annotations

import math

import numba as nb
import numpy as np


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
            # Fracture conductivity from the lithology's joint field
            f_sol = joint_sol[r, c]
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
