#!/usr/bin/env python3
"""World-Coordinate Seamless Hybrid Hydrology & Physics Prior Module (`stage_f/hybrid_hydro.py`).

Bridges 240 m -> 30 m for Yomi-Terrain's Hybrid Physics x Neural Architecture:
  - Channel 8 (`phys_prior`): Fast world-coordinate multi-scale geomorphological prior
    (Schott et al. SIGGRAPH 2024 Multi-Scale Erosion + Braun-Willett Priority-Flood +
    McDonald & Cordonnier SIGGRAPH 2026 Stochastic Geomorphological Transport) computed
    strictly from coarse `s240` (zero oracle leakage, ~55-75 ms/tile in Numba-JIT).
  - Channel 9 (`river_sdf`): Smooth [0, 1] river-corridor distance mask `exp(-(d/w)^2)`:
      * Training: extracted automatically from bare-earth 30 m LiDAR D8 flow accumulation
        (1D channel skeleton only, randomized threshold/width for vector-spline invariance).
      * Inference (Real Earth): rasterized from commercial-clean vector rivers (HydroRIVERS / OSM)
        OR auto-derived from `h_phys` drainage.
      * Inference (Fictional Worlds): rasterized directly from World Builder / artist river splines!
  - Channel 10 (`hydro_told`): Explicit {0.0, 1.0} conditioning flag so the UNet operates both
    with explicit river corridors and unconditionally.

All noise, Rho8 routing jitter, and SGT droplet spawns hash strictly from physical world
coordinates `(world_x_m, world_y_m)` so overlapping streamed tiles agree seamlessly across halos.

    ~/Code/Pilgrim/build/td-venv/bin/python stage_f/hybrid_hydro.py --selftest
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numba
import numpy as np
from scipy import ndimage


@dataclass(frozen=True)
class PriorParams:
    """2026 SOTA Native-30m Stratigraphic Scarp-Retreat, Cockpit Karst, Arête & Hydrology Prior."""
    sp_k: tuple[float, float, float]       # stream-power K at (120m, 60m, 30m)
    sp_steps: tuple[int, int, int]         # fast implicit Braun-Willett steps at (120m, 60m, 30m)
    sp_m: float = 0.47
    sgt_particles: tuple[int, int, int] = (8192, 16384, 24576)
    sgt_steps: tuple[int, int, int] = (28, 36, 40)
    sgt_inertia: float = 0.36
    sgt_erode: float = 0.28
    sgt_deposit: float = 0.58
    sgt_capacity: float = 4.4
    strata_amp: float = 0.25               # 3D stratigraphic resistance amplitude (0..1)
    strata_period_m: float = 68.0          # nominal geological formation thickness (m)
    dip_tan: float = 0.0                   # regional dipping strata slope tan(dip) for hogbacks/cuestas
    fold_amp_m: float = 28.0               # 4 km anticline/syncline bedding fold undulation (m)
    scarp_rate: float = 0.0                # native-30m Godunov upwind Eikonal stratigraphic scarp-retreat speed
    scarp_steps: int = 0                   # number of upwind Eikonal cliff-and-bench PDE iterations at 30 m
    deconv_steps: int = 0                  # exact 8x8 box-average-constrained directional-shock plateau deconvolution
    arete_sharp: float = 0.0               # native-30m Godunov upwind cirque & knife-edge arête sharpening
    joint_amp: float = 0.0                 # aperiodic intersecting tectonic fracture sets (Moab fins / box canyons)
    joint_spacing_m: float = 300.0
    karst_amp: float = 0.0                 # multi-scale Worley cockpit karst & mogote cones
    karst_cell_m: float = 360.0
    alluvial_w: float = 0.0                # low-slope alluvial floodplain leveling
    caprock_sharp: float = 0.0             # extra Osher-Rudin cliff-rim polish
    valley_profile: str = "v"              # river-spline valley shape: "v", "u", or "flat"
    seed_rel: float = 0.16
    talus_slope: float = 0.52
    creep_alpha: float = 0.014
    flat_deg: float = 1.4
    relief_gain: float = 1.00


_DEFAULT_PRIOR = PriorParams(
    sp_k=(0.060, 0.082, 0.135), sp_steps=(4, 4, 5), sgt_steps=(16, 20, 20),
    strata_amp=0.0, scarp_rate=0.0, scarp_steps=0, deconv_steps=0,
)

FAMILY_PRIOR: dict[str, PriorParams] = {
    "plains": PriorParams(
        sp_k=(0.058, 0.095, 0.250), sp_steps=(4, 4, 5), sp_m=0.48,
        sgt_steps=(16, 20, 20), sgt_inertia=0.34, sgt_erode=0.36, sgt_deposit=0.42, sgt_capacity=4.8,
        strata_amp=0.0, strata_period_m=180.0, fold_amp_m=12.0, alluvial_w=0.06, valley_profile="flat",
        seed_rel=0.32, talus_slope=0.28, flat_deg=0.32, relief_gain=1.04,
    ),
    "badlands": PriorParams(
        sp_k=(0.078, 0.130, 0.310), sp_steps=(4, 4, 6), sp_m=0.47,
        sgt_steps=(16, 20, 20), sgt_inertia=0.18, sgt_erode=0.48, sgt_deposit=0.34, sgt_capacity=6.0,
        strata_amp=0.16, strata_period_m=160.0, dip_tan=0.015, fold_amp_m=18.0,
        scarp_rate=0.0, scarp_steps=0, deconv_steps=0, arete_sharp=0.0, joint_amp=0.0,
        valley_profile="v", seed_rel=0.38, talus_slope=0.58, flat_deg=0.32, relief_gain=1.24,
    ),
    "sandstone_pillars": PriorParams(
        sp_k=(0.068, 0.114, 0.230), sp_steps=(4, 4, 5), sp_m=0.47,
        sgt_steps=(16, 20, 20), sgt_inertia=0.24, sgt_erode=0.38, sgt_deposit=0.38, sgt_capacity=5.2,
        strata_amp=0.72, strata_period_m=310.0, dip_tan=0.006, fold_amp_m=14.0,
        scarp_rate=0.15, scarp_steps=4, deconv_steps=5, arete_sharp=0.0, joint_amp=0.44, joint_spacing_m=340.0,
        caprock_sharp=0.0, valley_profile="v", seed_rel=0.28, talus_slope=0.60, flat_deg=1.3, relief_gain=1.44,
    ),
    "canyon": PriorParams(
        sp_k=(0.068, 0.105, 0.215), sp_steps=(4, 4, 5), sp_m=0.49,
        sgt_steps=(16, 20, 20), sgt_inertia=0.26, sgt_erode=0.36, sgt_deposit=0.40, sgt_capacity=5.0,
        strata_amp=0.72, strata_period_m=330.0, dip_tan=0.006, fold_amp_m=12.0,
        scarp_rate=0.14, scarp_steps=3, deconv_steps=5, arete_sharp=0.0, joint_amp=0.28, joint_spacing_m=380.0,
        caprock_sharp=0.0, valley_profile="v", seed_rel=0.24, talus_slope=0.62, flat_deg=1.3, relief_gain=1.24,
    ),
    "table_mountains": PriorParams(
        sp_k=(0.058, 0.088, 0.155), sp_steps=(4, 4, 4), sp_m=0.47,
        sgt_steps=(16, 20, 20), sgt_inertia=0.26, sgt_erode=0.32, sgt_deposit=0.44, sgt_capacity=4.6,
        strata_amp=0.68, strata_period_m=340.0, dip_tan=0.005, fold_amp_m=10.0,
        scarp_rate=0.09, scarp_steps=2, deconv_steps=3, arete_sharp=0.0, joint_amp=0.0,
        caprock_sharp=0.0, valley_profile="v", seed_rel=0.20, talus_slope=0.62, flat_deg=1.5, relief_gain=1.12,
    ),
    "glacial": PriorParams(
        sp_k=(0.054, 0.082, 0.115), sp_steps=(4, 4, 3), sp_m=0.46,
        sgt_steps=(16, 20, 14), sgt_inertia=0.44, sgt_erode=0.16, sgt_deposit=0.52, sgt_capacity=4.0,
        strata_amp=0.0, strata_period_m=240.0, dip_tan=0.0, fold_amp_m=0.0,
        scarp_rate=0.0, scarp_steps=0, deconv_steps=0, arete_sharp=0.26, joint_amp=0.26, joint_spacing_m=380.0,
        valley_profile="u", seed_rel=0.20, talus_slope=0.64, flat_deg=3.4, relief_gain=1.16,
    ),
    "karst": PriorParams(
        sp_k=(0.064, 0.106, 0.205), sp_steps=(4, 4, 5), sp_m=0.46,
        sgt_steps=(16, 20, 20), sgt_inertia=0.26, sgt_erode=0.36, sgt_deposit=0.44, sgt_capacity=5.0,
        strata_amp=0.10, strata_period_m=220.0, fold_amp_m=24.0,
        scarp_rate=0.0, scarp_steps=0, deconv_steps=0, karst_amp=1.38, karst_cell_m=300.0,
        valley_profile="v", seed_rel=0.28, talus_slope=0.68, flat_deg=1.4, relief_gain=1.56,
    ),
    "karst_plateau": PriorParams(
        sp_k=(0.064, 0.104, 0.190), sp_steps=(4, 4, 5), sp_m=0.46,
        sgt_steps=(16, 20, 20), sgt_inertia=0.26, sgt_erode=0.34, sgt_deposit=0.46, sgt_capacity=4.8,
        strata_amp=0.12, strata_period_m=240.0, fold_amp_m=20.0,
        scarp_rate=0.0, scarp_steps=0, deconv_steps=0, karst_amp=1.08, karst_cell_m=340.0,
        valley_profile="v", seed_rel=0.24, talus_slope=0.64, flat_deg=1.4, relief_gain=1.38,
    ),
    "sand_sea": PriorParams(
        sp_k=(0.010, 0.010, 0.012), sp_steps=(2, 2, 0), sp_m=0.42,
        sgt_steps=(12, 16, 16), sgt_inertia=0.50, sgt_erode=0.06, sgt_deposit=0.75, sgt_capacity=2.0,
        strata_amp=0.0, strata_period_m=180.0, fold_amp_m=0.0, valley_profile="flat",
        seed_rel=0.10, talus_slope=0.35, flat_deg=1.5, relief_gain=0.72,
    ),
}
FAMILY_PRIOR["granite_domes"] = FAMILY_PRIOR["glacial"]
FAMILY_PRIOR["fjords"] = PriorParams(
    sp_k=(0.050, 0.070, 0.095), sp_steps=(4, 4, 3), sp_m=0.46,
    sgt_steps=(16, 20, 12), sgt_inertia=0.46, sgt_erode=0.14, sgt_deposit=0.52, sgt_capacity=3.8,
    strata_amp=0.0, strata_period_m=240.0, dip_tan=0.0, fold_amp_m=0.0,
    scarp_rate=0.0, scarp_steps=0, deconv_steps=0, arete_sharp=0.22, joint_amp=0.24, joint_spacing_m=380.0,
    valley_profile="u", seed_rel=0.17, talus_slope=0.64, flat_deg=3.2, relief_gain=0.92,
)
FAMILY_PRIOR["volcanic_islands"] = PriorParams(
    sp_k=(0.058, 0.088, 0.175), sp_steps=(4, 4, 4), sp_m=0.47,
    sgt_steps=(16, 20, 18), sgt_inertia=0.32, sgt_erode=0.28, sgt_deposit=0.46, sgt_capacity=4.6,
    strata_amp=0.10, strata_period_m=220.0, fold_amp_m=30.0,
    scarp_rate=0.0, scarp_steps=0, deconv_steps=0, arete_sharp=0.22,
    valley_profile="v", seed_rel=0.21, talus_slope=0.64, flat_deg=2.0, relief_gain=1.06,
)
FAMILY_PRIOR["volcanic_highlands"] = PriorParams(
    sp_k=(0.062, 0.095, 0.240), sp_steps=(4, 4, 5), sp_m=0.47,
    sgt_steps=(16, 20, 20), sgt_inertia=0.26, sgt_erode=0.38, sgt_deposit=0.40, sgt_capacity=5.0,
    strata_amp=0.08, strata_period_m=220.0, fold_amp_m=24.0,
    scarp_rate=0.0, scarp_steps=0, deconv_steps=0, arete_sharp=0.0,
    valley_profile="v", seed_rel=0.28, talus_slope=0.56, flat_deg=0.45, relief_gain=1.06,
)
FAMILY_PRIOR["shale_hills"] = PriorParams(
    sp_k=(0.072, 0.125, 0.275), sp_steps=(4, 4, 5), sp_m=0.48,
    sgt_steps=(16, 20, 20), sgt_inertia=0.26, sgt_erode=0.42, sgt_deposit=0.38, sgt_capacity=5.4,
    strata_amp=0.12, strata_period_m=220.0, dip_tan=0.020, fold_amp_m=24.0, alluvial_w=0.04, valley_profile="flat",
    seed_rel=0.38, talus_slope=0.46, flat_deg=0.45, relief_gain=1.74,
)
FAMILY_PRIOR["sandstone_hills"] = PriorParams(
    sp_k=(0.070, 0.118, 0.275), sp_steps=(4, 4, 5), sp_m=0.47,
    sgt_steps=(16, 20, 20), sgt_inertia=0.24, sgt_erode=0.42, sgt_deposit=0.38, sgt_capacity=5.4,
    strata_amp=0.30, strata_period_m=280.0, dip_tan=0.012, fold_amp_m=18.0,
    scarp_rate=0.0, scarp_steps=0, deconv_steps=0, valley_profile="v",
    seed_rel=0.34, talus_slope=0.54, flat_deg=0.60, relief_gain=1.48,
)
FAMILY_PRIOR["basin_and_range"] = PriorParams(
    sp_k=(0.062, 0.094, 0.200), sp_steps=(4, 4, 5), sp_m=0.47,
    sgt_steps=(16, 20, 20), sgt_inertia=0.26, sgt_erode=0.36, sgt_deposit=0.42, sgt_capacity=5.0,
    strata_amp=0.10, strata_period_m=240.0, dip_tan=0.018, fold_amp_m=22.0,
    scarp_rate=0.0, scarp_steps=0, deconv_steps=0, arete_sharp=0.14, valley_profile="v",
    seed_rel=0.24, talus_slope=0.56, flat_deg=2.0, relief_gain=1.14,
)
FAMILY_PRIOR["start_valley"] = PriorParams(
    sp_k=(0.056, 0.080, 0.145), sp_steps=(4, 4, 4), sp_m=0.47,
    sgt_steps=(16, 20, 20), sgt_inertia=0.30, sgt_erode=0.30, sgt_deposit=0.46, sgt_capacity=4.4,
    strata_amp=0.08, strata_period_m=220.0, dip_tan=0.016, fold_amp_m=20.0, alluvial_w=0.10, valley_profile="flat",
    seed_rel=0.18, talus_slope=0.46, flat_deg=1.4, relief_gain=0.98,
)


# ---- Pure World-Coordinate Value Noise (100% Seamless Across Infinite Streamed Tiles!) ----

@numba.njit(cache=True)
def _hash2_u64(ix: np.int64, iy: np.int64, seed: np.uint64) -> float:
    h = np.uint64(ix) * np.uint64(0x9E3779B97F4A7C15) ^ np.uint64(iy) * np.uint64(0xBF58476D1CE4E5B9) ^ seed
    h ^= h >> np.uint64(30)
    h *= np.uint64(0xBF58476D1CE4E5B9)
    h ^= h >> np.uint64(27)
    h *= np.uint64(0x94D049BB133111EB)
    h ^= h >> np.uint64(31)
    # Map cleanly to [-1, 1]
    return (float(h >> np.uint64(40)) * (1.0 / 8388608.0)) - 1.0


@numba.njit(cache=True)
def _world_fbm_jit(H: int, W: int, ox_m: float, oy_m: float, dx_m: float,
                   period_m: float, octaves: int, seed: np.uint64) -> np.ndarray:
    """C^2 quintic-interpolated world-coordinate fBm: bit-identical across adjacent shifted tiles!"""
    out = np.zeros((H, W), dtype=np.float64)
    amp = 1.0
    norm = 0.0
    per = period_m
    for oc in range(octaves):
        inv_p = 1.0 / max(per, dx_m * 2.0)
        oc_seed = seed ^ (np.uint64(oc + 1) * np.uint64(0x517CC1B727220A95))
        for i in range(H):
            wy = (oy_m + i * dx_m) * inv_p
            iy = int(math.floor(wy))
            fy = wy - iy
            sy = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0)
            for j in range(W):
                wx = (ox_m + j * dx_m) * inv_p
                ix = int(math.floor(wx))
                fx = wx - ix
                sx = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0)
                v00 = _hash2_u64(ix, iy, oc_seed)
                v10 = _hash2_u64(ix + 1, iy, oc_seed)
                v01 = _hash2_u64(ix, iy + 1, oc_seed)
                v11 = _hash2_u64(ix + 1, iy + 1, oc_seed)
                v0 = v00 + (v10 - v00) * sx
                v1 = v01 + (v11 - v01) * sx
                out[i, j] += amp * (v0 + (v1 - v0) * sy)
        norm += amp
        amp *= 0.52
        per *= 0.53
    # Scale to ~unit std (quintic uniform [-1,1] value noise has std ~ 0.42)
    inv_s = 1.0 / max(norm * 0.42, 1e-6)
    for i in range(H):
        for j in range(W):
            out[i, j] *= inv_s
    return out


@numba.njit(cache=True)
def _world_joint_network_jit(H: int, W: int, ox_m: float, oy_m: float, dx_m: float,
                             spacing_m: float, warp_u: np.ndarray, warp_v: np.ndarray,
                             seed: np.uint64) -> np.ndarray:
    """World-coordinate domain-warped intersecting aperiodic tectonic joint sets (Moab sandstone fins / box canyons).
    Zero periodic zebra stripes: every 1D fracture cell picks a hashed aperiodic crack offset and checks +-1 neighbors
    so joints are 100% continuous across infinite streamed tile borders!"""
    out = np.zeros((H, W), dtype=np.float64)
    # Deterministic regional stress orientation (primary set + ~78 deg conjugate set)
    th1 = 0.5 * math.pi * (0.5 + 0.5 * _hash2_u64(np.int64(17), np.int64(31), seed))
    th2 = th1 + 1.36 + 0.22 * _hash2_u64(np.int64(53), np.int64(71), seed)
    c1, s1 = math.cos(th1), math.sin(th1)
    c2, s2 = math.cos(th2), math.sin(th2)
    inv_sp1 = 1.0 / max(spacing_m, dx_m * 3.0)
    inv_sp2 = 1.0 / max(spacing_m * 1.45, dx_m * 3.5)
    crack_w1 = max(dx_m * 0.75, spacing_m * 0.14)
    crack_w2 = max(dx_m * 0.85, spacing_m * 0.16)
    inv_w1_2 = 1.0 / (crack_w1 * crack_w1)
    inv_w2_2 = 1.0 / (crack_w2 * crack_w2)
    seed1 = seed ^ np.uint64(0x632BE59BD9B4E019)
    seed2 = seed ^ np.uint64(0x9E3779B97F4A7C15)

    for i in range(H):
        wy0 = oy_m + i * dx_m
        for j in range(W):
            wx0 = ox_m + j * dx_m
            wx = wx0 + warp_u[i, j]
            wy = wy0 + warp_v[i, j]
            # Primary joint set (smooth finite fracture presence along strike -> zero infinite stripes!)
            u1 = (wx * c1 + wy * s1) * inv_sp1
            v1 = (-wx * s1 + wy * c1) * (inv_sp1 * 0.35)
            iv1 = int(math.floor(v1))
            fv1 = v1 - iv1
            sv1 = fv1 * fv1 * (3.0 - 2.0 * fv1)
            iu1 = int(math.floor(u1))
            j1 = 0.0
            for du in (-1, 0, 1):
                cid = iu1 + du
                off = 0.16 + 0.68 * (0.5 + 0.5 * _hash2_u64(np.int64(cid), np.int64(7), seed1))
                d_m = abs(u1 - (cid + off)) * spacing_m
                w0 = 0.5 + 0.5 * _hash2_u64(np.int64(cid), np.int64(iv1), seed1 ^ np.uint64(131))
                w1 = 0.5 + 0.5 * _hash2_u64(np.int64(cid), np.int64(iv1 + 1), seed1 ^ np.uint64(131))
                pres = w0 + (w1 - w0) * sv1
                pres = max(0.0, (pres - 0.32) / 0.68)
                val = pres * math.exp(-(d_m * d_m) * inv_w1_2)
                if val > j1:
                    j1 = val

            # Subordinate cross-joint set (much sparser/shorter -> natural broken sandstone fins, zero cross-hatch!)
            u2 = (wx * c2 + wy * s2) * inv_sp2
            v2 = (-wx * s2 + wy * c2) * (inv_sp2 * 0.45)
            iv2 = int(math.floor(v2))
            fv2 = v2 - iv2
            sv2 = fv2 * fv2 * (3.0 - 2.0 * fv2)
            iu2 = int(math.floor(u2))
            j2 = 0.0
            for du in (-1, 0, 1):
                cid = iu2 + du
                off = 0.18 + 0.64 * (0.5 + 0.5 * _hash2_u64(np.int64(cid), np.int64(13), seed2))
                d_m = abs(u2 - (cid + off)) * (spacing_m * 1.45)
                w0 = 0.5 + 0.5 * _hash2_u64(np.int64(cid), np.int64(iv2), seed2 ^ np.uint64(257))
                w1 = 0.5 + 0.5 * _hash2_u64(np.int64(cid), np.int64(iv2 + 1), seed2 ^ np.uint64(257))
                pres = max(0.0, ((w0 + (w1 - w0) * sv2) - 0.48) / 0.52)
                val = 0.45 * pres * math.exp(-(d_m * d_m) * inv_w2_2)
                if val > j2:
                    j2 = val
            out[i, j] = j1 if j1 > j2 else j2
    return out


@numba.njit(cache=True)
def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = (x - edge0) / max(edge1 - edge0, 1e-6)
    if t < 0.0:
        t = 0.0
    elif t > 1.0:
        t = 1.0
    return t * t * (3.0 - 2.0 * t)


@numba.njit(cache=True)
def _crust_resistance_z(z_strat: float, bed_thick_m: float, seed_u64: np.uint64) -> float:
    """Aperiodic 1D geological stratigraphic column R(z_strat) in [0, 1].
    Clean bold caprock sandstone/limestone formations (R ~ 0.80-0.98) separated by thick
    shale/siltstone slopes (R ~ 0.06-0.18), with ZERO thin pinstripe mid-benches."""
    t_m = bed_thick_m if bed_thick_m > 40.0 else 40.0
    u = z_strat / t_m
    bid = int(math.floor(u))
    f = u - bid  # [0, 1) inside current formation
    s_bed = seed_u64 ^ np.uint64(0x7F4A7C159E3779B9)
    h_lo = 0.62 + 0.12 * (0.5 + 0.5 * _hash2_u64(np.int64(bid), np.int64(11), s_bed))
    cap_w = 0.16 + 0.10 * (0.5 + 0.5 * _hash2_u64(np.int64(bid), np.int64(29), s_bed))
    h_hi = h_lo + cap_w
    if h_hi > 0.94:
        h_hi = 0.94
    r_cap = 0.80 + 0.18 * (0.5 + 0.5 * _hash2_u64(np.int64(bid), np.int64(53), s_bed))
    r_sh = 0.06 + 0.12 * (0.5 + 0.5 * _hash2_u64(np.int64(bid), np.int64(89), s_bed))
    tr = 0.12
    w_up = _smoothstep(h_lo - tr, h_lo + tr, f)
    w_dn = 1.0 - _smoothstep(h_hi - tr, h_hi + tr, f)
    cap_mask = w_up * w_dn
    return r_sh + (r_cap - r_sh) * cap_mask


@numba.njit(cache=True)
def _crust_resistance_3d_jit(
    h: np.ndarray, ox_m: float, oy_m: float, dx_m: float,
    bed_thick_m: float, dip_x: float, dip_y: float,
    fold_field: np.ndarray, strata_amp: float, seed_u64: np.uint64,
) -> np.ndarray:
    """Evaluate Unified 3D Subsurface Geological Crust R(x, y, z) in [0, 1] at heightfield `h`."""
    H, W = h.shape
    out = np.empty((H, W), dtype=np.float64)
    for i in range(H):
        wy = oy_m + i * dx_m
        for j in range(W):
            wx = ox_m + j * dx_m
            zs = h[i, j] + dip_x * wx + dip_y * wy + fold_field[i, j]
            r = _crust_resistance_z(zs, bed_thick_m, seed_u64)
            out[i, j] = strata_amp * r
    return out


def sample_crust_beds(
    h_m: np.ndarray,
    ox_m: float,
    oy_m: float,
    dx_m: float,
    family: str = "sandstone_pillars",
    seed: int = 42,
) -> np.ndarray:
    """Public cross-scale 3D stratigraphic rock-resistance field `beds` in [0, 1].
    100% world-coordinate stateless: identical rock beds align across 960m -> 240m -> 30m -> 7.5m -> 1.875m -> 0.469m!
    Directly drives both native-30m Eikonal scarp retreat AND channels 6-7 (`beds`, `beds_told`) of ANE lv75 & lv_walk!"""
    p = FAMILY_PRIOR.get(str(family).strip().lower(), _DEFAULT_PRIOR)
    h64 = np.ascontiguousarray(h_m, dtype=np.float64)
    H, W = h64.shape
    if p.strata_amp <= 0.05:
        return np.zeros((H, W), dtype=np.float32)
    s_u64 = np.uint64((int(seed) * 0x9E3779B97F4A7C15 + 1337) & 0xFFFFFFFFFFFFFFFF)
    dip_ang = math.pi * _hash2_u64(np.int64(97), np.int64(41), s_u64)
    dip_x = p.dip_tan * math.cos(dip_ang)
    dip_y = p.dip_tan * math.sin(dip_ang)
    fold = p.fold_amp_m * _world_fbm_jit(H, W, float(ox_m), float(oy_m), float(dx_m), 4200.0, 2, s_u64 ^ np.uint64(0x3C6EF372FE94F82B))
    beds = _crust_resistance_3d_jit(
        h64, float(ox_m), float(oy_m), float(dx_m),
        float(p.strata_period_m), float(dip_x), float(dip_y),
        fold, float(p.strata_amp), s_u64,
    )
    return np.clip(beds, 0.0, 1.0).astype(np.float32)


@numba.njit(cache=True)
def _cliff_rim_sharpen_30_jit(
    h_in: np.ndarray, dx_m: float, n_iter: int,
    exclude_mask: np.ndarray,
    shock_w: float = 0.16, tan_w: float = 0.10, slope_min_deg: float = 10.0,
) -> np.ndarray:
    """Strictly Local Flux-Limited TVD Cliff-Rim Sharpener (3x3 stencil, <= 4 px reach << 64 px halo!).
    Sharpens rounded 240 m canyon rims ONLY on steep cliffs (sl > slope_min_deg) outside river valleys,
    strictly clamped to local 3x3 neighbor [min, max] so it NEVER creates Gibbs double-rim halos, pits,
    or positive-lift river walls, and preserves gentle 1-5 deg dendritic drainage valleys completely!"""
    H, W = h_in.shape
    h = h_in.copy()
    h_nxt = h.copy()
    inv_sqrt2 = 0.7071067811865475
    has_ex = exclude_mask.shape[0] == H

    for _ in range(n_iter):
        for i in range(1, H - 1):
            for j in range(1, W - 1):
                hc = h[i, j]
                if hc <= 0.5:
                    h_nxt[i, j] = hc
                    continue
                ex_w = (1.0 - exclude_mask[i, j]) if has_ex else 1.0
                if ex_w < 0.05:
                    h_nxt[i, j] = hc
                    continue
                hL, hR = h[i, j - 1], h[i, j + 1]
                hU, hD = h[i - 1, j], h[i + 1, j]
                hUL, hUR = h[i - 1, j - 1], h[i - 1, j + 1]
                hDL, hDR = h[i + 1, j - 1], h[i + 1, j + 1]

                hx = 0.5 * (hR - hL)
                hy = 0.5 * (hD - hU)
                g2 = hx * hx + hy * hy
                g_m = math.sqrt(g2)
                sl_deg = math.degrees(math.atan(g_m / dx_m))
                if sl_deg < slope_min_deg * 0.6:
                    h_nxt[i, j] = hc
                    continue

                hxx = hR - 2.0 * hc + hL
                hyy = hD - 2.0 * hc + hU
                hxy = 0.25 * (hDR - hDL - hUR + hUL)
                denom = g2 + 1e-4
                h_nn = (hx * hx * hxx + 2.0 * hx * hy * hxy + hy * hy * hyy) / denom
                h_tt = (hy * hy * hxx - 2.0 * hx * hy * hxy + hx * hx * hyy) / denom

                sh_gate = _smoothstep(slope_min_deg * 0.7, slope_min_deg * 1.6, sl_deg) * ex_w
                s_nn = math.tanh(h_nn / max(0.32 * g_m, 1.2))
                v = shock_w * sh_gate * s_nn
                if v > 0.20:
                    v = 0.20
                elif v < -0.20:
                    v = -0.20

                dh = 0.0
                if v > 0.0:
                    dx1 = hc - hL if hc > hL else 0.0
                    dx2 = hc - hR if hc > hR else 0.0
                    dy1 = hc - hU if hc > hU else 0.0
                    dy2 = hc - hD if hc > hD else 0.0
                    dxm = dx1 if dx1 > dx2 else dx2
                    dym = dy1 if dy1 > dy2 else dy2
                    g_o = math.sqrt(dxm * dxm + dym * dym)
                    d1a = hc - hUL if hc > hUL else 0.0
                    d1b = hc - hDR if hc > hDR else 0.0
                    d2a = hc - hUR if hc > hUR else 0.0
                    d2b = hc - hDL if hc > hDL else 0.0
                    d1m = d1a if d1a > d1b else d1b
                    d2m = d2a if d2a > d2b else d2b
                    g_d = math.sqrt(d1m * d1m + d2m * d2m) * inv_sqrt2
                    dh -= v * (0.72 * g_o + 0.28 * g_d)
                else:
                    dx1 = hL - hc if hL > hc else 0.0
                    dx2 = hR - hc if hR > hc else 0.0
                    dy1 = hU - hc if hU > hc else 0.0
                    dy2 = hD - hc if hD > hc else 0.0
                    dxm = dx1 if dx1 > dx2 else dx2
                    dym = dy1 if dy1 > dy2 else dy2
                    g_o = math.sqrt(dxm * dxm + dym * dym)
                    d1a = hUL - hc if hUL > hc else 0.0
                    d1b = hDR - hc if hDR > hc else 0.0
                    d2a = hUR - hc if hUR > hc else 0.0
                    d2b = hDL - hc if hDL > hc else 0.0
                    d1m = d1a if d1a > d1b else d1b
                    d2m = d2a if d2a > d2b else d2b
                    g_d = math.sqrt(d1m * d1m + d2m * d2m) * inv_sqrt2
                    dh += (-v) * (0.72 * g_o + 0.28 * g_d)

                # Mild tangential straightening strictly along steep canyon walls
                if sl_deg > 16.0:
                    t_step = tan_w * sh_gate * h_tt
                    if t_step > 3.0:
                        t_step = 3.0
                    elif t_step < -3.0:
                        t_step = -3.0
                    dh += t_step

                # Strict TVD neighbor bounds -> ZERO overshoot halos, ZERO synthetic pits!
                h_lo = min(min(min(hL, hR), min(hU, hD)), min(min(hUL, hUR), min(hDL, hDR)))
                h_hi = max(max(max(hL, hR), max(hU, hD)), max(max(hUL, hUR), max(hDL, hDR)))
                nh = hc + dh
                if nh < h_lo:
                    nh = h_lo
                elif nh > h_hi:
                    nh = h_hi
                h_nxt[i, j] = nh

        for i in range(1, H - 1):
            for j in range(1, W - 1):
                h[i, j] = h_nxt[i, j]
    return h


@numba.njit(cache=True)
def _eikonal_strata_scarp_30_jit(
    h_in: np.ndarray, ox_m: float, oy_m: float, dx_m: float,
    bed_thick_m: float, dip_x: float, dip_y: float, fold_field: np.ndarray,
    joint_field: np.ndarray, joint_w: float,
    strata_amp: float, scarp_rate: float, n_iter: int, flat_deg: float, talus_shale: float,
    exclude_mask: np.ndarray, seed_u64: np.uint64,
) -> np.ndarray:
    """Native-30m TVD Godunov Upwind Stratigraphic Scarp-Retreat PDE (strictly scaled by `strata_amp`!).
    Gates caprock rim dilation strictly to steep canyon walls (`sl > 12 deg`) outside river channels so
    horizontal wedding-cake contour rings NEVER appear on gentle hills or crystalline alpine slopes."""
    H, W = h_in.shape
    h = h_in.copy()
    if strata_amp <= 0.05 or n_iter <= 0 or scarp_rate <= 0.0:
        return h
    h_nxt = h.copy()
    inv_2dx = 1.0 / (2.0 * dx_m)
    inv_sqrt2 = 0.7071067811865475
    has_j = joint_w > 0.0 and joint_field.shape[0] == H
    has_ex = exclude_mask.shape[0] == H

    for _ in range(n_iter):
        for i in range(1, H - 1):
            wy = oy_m + i * dx_m
            for j in range(1, W - 1):
                hc = h[i, j]
                if hc <= 0.5:
                    h_nxt[i, j] = hc
                    continue
                ex_w = (1.0 - exclude_mask[i, j]) if has_ex else 1.0
                if ex_w < 0.05:
                    h_nxt[i, j] = hc
                    continue
                gx_c = (h[i, j + 1] - h[i, j - 1]) * inv_2dx
                gy_c = (h[i + 1, j] - h[i - 1, j]) * inv_2dx
                g_c = math.sqrt(gx_c * gx_c + gy_c * gy_c)
                sl_deg = math.degrees(math.atan(g_c))
                # Strict steep-slope gate: only sculpt cliffs steeper than ~10-12 deg!
                steep_gate = _smoothstep(max(flat_deg * 3.0, 8.0), max(flat_deg * 5.0, 18.0), sl_deg) * ex_w
                if steep_gate < 0.02:
                    h_nxt[i, j] = hc
                    continue

                wx = ox_m + j * dx_m
                zs = hc + dip_x * wx + dip_y * wy + fold_field[i, j]
                r_rock = _crust_resistance_z(zs, bed_thick_m, seed_u64)

                # Scale strictly by `strata_amp`! Only dilate hard caprock on truly steep canyon walls (> 13 deg)
                if r_rock >= 0.45:
                    cap_gate = _smoothstep(12.0, 22.0, sl_deg)
                    raw_v = strata_amp * (0.45 - r_rock) * cap_gate
                else:
                    shale_gate = _smoothstep(14.0, 26.0, sl_deg)
                    raw_v = strata_amp * (0.45 - r_rock) * shale_gate
                j_boost = (0.28 * joint_w * joint_field[i, j]) if has_j else 0.0
                v = scarp_rate * steep_gate * (raw_v + j_boost)
                if v > 0.22:
                    v = 0.22
                elif v < -0.22:
                    v = -0.22

                hL, hR = h[i, j - 1], h[i, j + 1]
                hU, hD = h[i - 1, j], h[i + 1, j]
                hUL, hUR = h[i - 1, j - 1], h[i - 1, j + 1]
                hDL, hDR = h[i + 1, j - 1], h[i + 1, j + 1]

                if v > 0.0:
                    dx1 = hc - hL if hc > hL else 0.0
                    dx2 = hc - hR if hc > hR else 0.0
                    dy1 = hc - hU if hc > hU else 0.0
                    dy2 = hc - hD if hc > hD else 0.0
                    dxm = dx1 if dx1 > dx2 else dx2
                    dym = dy1 if dy1 > dy2 else dy2
                    g_o = math.sqrt(dxm * dxm + dym * dym)
                    d1a = hc - hUL if hc > hUL else 0.0
                    d1b = hc - hDR if hc > hDR else 0.0
                    d2a = hc - hUR if hc > hUR else 0.0
                    d2b = hc - hDL if hc > hDL else 0.0
                    d1m = d1a if d1a > d1b else d1b
                    d2m = d2a if d2a > d2b else d2b
                    g_d = math.sqrt(d1m * d1m + d2m * d2m) * inv_sqrt2
                    dh = -v * (0.72 * g_o + 0.28 * g_d)
                else:
                    dx1 = hL - hc if hL > hc else 0.0
                    dx2 = hR - hc if hR > hc else 0.0
                    dy1 = hU - hc if hU > hc else 0.0
                    dy2 = hD - hc if hD > hc else 0.0
                    dxm = dx1 if dx1 > dx2 else dx2
                    dym = dy1 if dy1 > dy2 else dy2
                    g_o = math.sqrt(dxm * dxm + dym * dym)
                    d1a = hUL - hc if hUL > hc else 0.0
                    d1b = hDR - hc if hDR > hc else 0.0
                    d2a = hUR - hc if hUR > hc else 0.0
                    d2b = hDL - hc if hDL > hc else 0.0
                    d1m = d1a if d1a > d1b else d1b
                    d2m = d2a if d2a > d2b else d2b
                    g_d = math.sqrt(d1m * d1m + d2m * d2m) * inv_sqrt2
                    dh = (-v) * (0.72 * g_o + 0.28 * g_d)

                # Concave talus relaxation on soft shale aprons
                shale_w = 1.0 - r_rock
                lap = (0.20 * (hL + hR + hU + hD) + 0.05 * (hUL + hUR + hDL + hDR)) - hc
                if shale_w > 0.35 and g_c > talus_shale * 0.72:
                    ex = (g_c - talus_shale * 0.72) / max(talus_shale * 0.72, 0.2)
                    if ex > 1.8:
                        ex = 1.8
                    dh += 0.055 * shale_w * ex * lap
                elif g_c > 0.30:
                    dh += 0.018 * lap

                h_nxt[i, j] = hc + dh
        for i in range(1, H - 1):
            for j in range(1, W - 1):
                h[i, j] = h_nxt[i, j]
    return h


@numba.njit(cache=True)
def _cockpit_karst_30_jit(
    h_in: np.ndarray, loc_rms: np.ndarray, karst_mask: np.ndarray,
    ox_m: float, oy_m: float, dx_m: float,
    karst_amp: float, seed_u64: np.uint64,
) -> np.ndarray:
    """Native-30m Carbonate-Gated Cockpit Karst Solver (Puerto Rico / Guilin):
    Strictly gated by `karst_mask` (zero Worley stipple on flat polje plains!) and uses rotationally
    invariant 8-way upwind doline deepening (zero 4-neighbor pinhole grain!)."""
    H, W = h_in.shape
    h = h_in.copy()
    inv_sqrt2 = 0.7071067811865475
    wu1 = 48.0 * _world_fbm_jit(H, W, ox_m, oy_m, dx_m, 480.0, 2, seed_u64 ^ np.uint64(1103))
    wv1 = 48.0 * _world_fbm_jit(H, W, ox_m, oy_m, dx_m, 480.0, 2, seed_u64 ^ np.uint64(2207))
    pits1, ridges1 = _world_karst_doline_jit(H, W, ox_m, oy_m, dx_m, 230.0, wu1, wv1, seed_u64 ^ np.uint64(3301))
    pits2, ridges2 = _world_karst_doline_jit(H, W, ox_m, oy_m, dx_m, 128.0, wu1 * 0.5, wv1 * 0.5, seed_u64 ^ np.uint64(4409))

    for i in range(H):
        for j in range(W):
            km = karst_mask[i, j]
            if km < 0.01 or h[i, j] <= 2.0:
                continue
            amp = karst_amp * km * loc_rms[i, j]
            delta = amp * (0.28 * ridges1[i, j] - 0.36 * pits1[i, j] + 0.14 * ridges2[i, j] - 0.16 * pits2[i, j])
            h[i, j] += delta

    # 4 iterations of strictly masked, rotationally invariant 8-way concave doline deepening
    h_nxt = h.copy()
    for _ in range(4):
        for i in range(1, H - 1):
            for j in range(1, W - 1):
                km = karst_mask[i, j]
                hc = h[i, j]
                if km < 0.02 or hc <= 2.0:
                    h_nxt[i, j] = hc
                    continue
                hL, hR = h[i, j - 1], h[i, j + 1]
                hU, hD = h[i - 1, j], h[i + 1, j]
                hUL, hUR = h[i - 1, j - 1], h[i - 1, j + 1]
                hDL, hDR = h[i + 1, j - 1], h[i + 1, j + 1]
                lap = (0.20 * (hL + hR + hU + hD) + 0.05 * (hUL + hUR + hDL + hDR)) - hc
                if lap > 0.25:
                    dx1 = hc - hL if hc > hL else 0.0
                    dx2 = hc - hR if hc > hR else 0.0
                    dy1 = hc - hU if hc > hU else 0.0
                    dy2 = hc - hD if hc > hD else 0.0
                    dxm = dx1 if dx1 > dx2 else dx2
                    dym = dy1 if dy1 > dy2 else dy2
                    g_o = math.sqrt(dxm * dxm + dym * dym)
                    d1a = hc - hUL if hc > hUL else 0.0
                    d1b = hc - hDR if hc > hDR else 0.0
                    d2a = hc - hUR if hc > hUR else 0.0
                    d2b = hc - hDL if hc > hDL else 0.0
                    d1m = d1a if d1a > d1b else d1b
                    d2m = d2a if d2a > d2b else d2b
                    g_d = math.sqrt(d1m * d1m + d2m * d2m) * inv_sqrt2
                    w_bowl = _smoothstep(0.25, 3.0, lap)
                    h_nxt[i, j] = hc - (0.16 * karst_amp * km * w_bowl) * (0.72 * g_o + 0.28 * g_d)
                else:
                    h_nxt[i, j] = hc
        for i in range(1, H - 1):
            for j in range(1, W - 1):
                h[i, j] = h_nxt[i, j]
    return h


@numba.njit(cache=True)
def _arete_cirque_30_jit(h_in: np.ndarray, land_mask: np.ndarray, dx_m: float, sharp_amp: float, n_iter: int) -> np.ndarray:
    """Native-30m Rotationally Invariant 8-Way Cirque & Knife-Edge Arête Sharpener (Glacial / Dolomites):
    Strictly gated to steep land slopes (> 11 deg) and genuinely concave bowls (lap > 0.35 m) so flat
    valley floors, fjord water, and gentle planar ramps stay 100% untouched."""
    H, W = h_in.shape
    h = h_in.copy()
    h_nxt = h.copy()
    inv_2dx = 1.0 / (2.0 * dx_m)
    inv_sqrt2 = 0.7071067811865475
    for _ in range(n_iter):
        for i in range(1, H - 1):
            for j in range(1, W - 1):
                lm = land_mask[i, j]
                hc = h[i, j]
                if lm < 0.05 or hc <= 0.5:
                    h_nxt[i, j] = hc
                    continue
                hL, hR = h[i, j - 1], h[i, j + 1]
                hU, hD = h[i - 1, j], h[i + 1, j]
                gx = (hR - hL) * inv_2dx
                gy = (hD - hU) * inv_2dx
                sl_deg = math.degrees(math.atan(math.sqrt(gx * gx + gy * gy)))
                if sl_deg < 8.0:
                    h_nxt[i, j] = hc
                    continue
                hUL, hUR = h[i - 1, j - 1], h[i - 1, j + 1]
                hDL, hDR = h[i + 1, j - 1], h[i + 1, j + 1]
                lap = (0.20 * (hL + hR + hU + hD) + 0.05 * (hUL + hUR + hDL + hDR)) - hc
                if lap <= 0.30:
                    h_nxt[i, j] = hc
                    continue
                sl_gate = _smoothstep(9.0, 20.0, sl_deg) * lm
                w_conc = _smoothstep(0.30, 3.5, lap)
                dx1 = hc - hL if hc > hL else 0.0
                dx2 = hc - hR if hc > hR else 0.0
                dy1 = hc - hU if hc > hU else 0.0
                dy2 = hc - hD if hc > hD else 0.0
                dxm = dx1 if dx1 > dx2 else dx2
                dym = dy1 if dy1 > dy2 else dy2
                g_o = math.sqrt(dxm * dxm + dym * dym)
                d1a = hc - hUL if hc > hUL else 0.0
                d1b = hc - hDR if hc > hDR else 0.0
                d2a = hc - hUR if hc > hUR else 0.0
                d2b = hc - hDL if hc > hDL else 0.0
                d1m = d1a if d1a > d1b else d1b
                d2m = d2a if d2a > d2b else d2b
                g_d = math.sqrt(d1m * d1m + d2m * d2m) * inv_sqrt2
                h_nxt[i, j] = hc - (sharp_amp * 0.24 * sl_gate * w_conc) * (0.72 * g_o + 0.28 * g_d)
        for i in range(1, H - 1):
            for j in range(1, W - 1):
                h[i, j] = h_nxt[i, j]
    return h


@numba.njit(cache=True)
def _caprock_shock_30_jit(h_in: np.ndarray, caprock_sharp: float, n_iter: int) -> np.ndarray:
    """Fast Numba-JIT Osher-Rudin PDE cliff-rim shock filter on 30 m heightfield (~2 ms on 288x288!).
    Lifts convex upper caprock rims and tightens concave cliff bases strictly on slopes > ~6.5 deg
    while leaving flat mesa tops dead quiet."""
    H, W = h_in.shape
    h = h_in.copy()
    sm = np.empty((H, W), dtype=np.float64)
    dh = np.empty((H, W), dtype=np.float64)
    gain = 0.34 * caprock_sharp
    for _ in range(n_iter):
        # 3x3 Gaussian-like smoothing (sigma ~ 0.75 px)
        for i in range(H):
            im1 = i - 1 if i > 0 else 0
            ip1 = i + 1 if i < H - 1 else H - 1
            for j in range(W):
                jm1 = j - 1 if j > 0 else 0
                jp1 = j + 1 if j < W - 1 else W - 1
                sm[i, j] = (
                    0.25 * h[i, j]
                    + 0.125 * (h[im1, j] + h[ip1, j] + h[i, jm1] + h[i, jp1])
                    + 0.0625 * (h[im1, jm1] + h[im1, jp1] + h[ip1, jm1] + h[ip1, jp1])
                )
        for i in range(1, H - 1):
            for j in range(1, W - 1):
                gx = (sm[i, j + 1] - sm[i, j - 1]) * (1.0 / 60.0)
                gy = (sm[i + 1, j] - sm[i - 1, j]) * (1.0 / 60.0)
                gmag = math.sqrt(gx * gx + gy * gy)
                sl_deg = math.degrees(math.atan(gmag))
                gate = 1.0 / (1.0 + math.exp(-(sl_deg - 6.5) / 2.2))
                ortho = sm[i - 1, j] + sm[i + 1, j] + sm[i, j - 1] + sm[i, j + 1]
                diag = sm[i - 1, j - 1] + sm[i - 1, j + 1] + sm[i + 1, j - 1] + sm[i + 1, j + 1]
                lap = (0.20 * ortho + 0.05 * diag) - sm[i, j]
                g30 = gmag * 30.0
                denom = 0.28 * g30 if 0.28 * g30 > 0.8 else 0.8
                val = -gain * gate * math.tanh(lap / denom) * g30
                if val > 18.0:
                    val = 18.0
                elif val < -18.0:
                    val = -18.0
                dh[i, j] = val
        for i in range(1, H - 1):
            for j in range(1, W - 1):
                h[i, j] += dh[i, j]
    return h


@numba.njit(cache=True)
def _world_karst_doline_jit(H: int, W: int, ox_m: float, oy_m: float, dx_m: float,
                            cell_m: float, warp_u: np.ndarray, warp_v: np.ndarray,
                            seed: np.uint64) -> tuple[np.ndarray, np.ndarray]:
    """World-coordinate Worley cellular karst dissolution field: returns (doline_pits, mogote_cones) in [0, 1].
    100% seamless across shifted tiles via world-coordinate cell hashing!"""
    pits = np.zeros((H, W), dtype=np.float64)
    cones = np.zeros((H, W), dtype=np.float64)
    inv_c = 1.0 / max(cell_m, dx_m * 3.0)
    sx = seed ^ np.uint64(0xA0761D6478BD642F)
    sy = seed ^ np.uint64(0xE7037ED1A0B428DB)
    sw = seed ^ np.uint64(0x8EBC6AF09C88C6E3)

    for i in range(H):
        wy0 = oy_m + i * dx_m
        for j in range(W):
            wx = (ox_m + j * dx_m + warp_u[i, j]) * inv_c
            wy = (wy0 + warp_v[i, j]) * inv_c
            ix = int(math.floor(wx))
            iy = int(math.floor(wy))
            f1 = 1e9
            f2 = 1e9
            best_w = 1.0
            for dy in (-1, 0, 1):
                cy = iy + dy
                for dx in (-1, 0, 1):
                    cx = ix + dx
                    px = cx + 0.14 + 0.72 * (0.5 + 0.5 * _hash2_u64(np.int64(cx), np.int64(cy), sx))
                    py = cy + 0.14 + 0.72 * (0.5 + 0.5 * _hash2_u64(np.int64(cx), np.int64(cy), sy))
                    ddx = wx - px
                    ddy = wy - py
                    d = math.sqrt(ddx * ddx + ddy * ddy)
                    if d < f1:
                        f2 = f1
                        f1 = d
                        best_w = 0.55 + 0.45 * (0.5 + 0.5 * _hash2_u64(np.int64(cx), np.int64(cy), sw))
                    elif d < f2:
                        f2 = d
            # Doline sinkhole near cell centers; steep residual limestone mogote/tower ridges along F2-F1 boundaries
            pits[i, j] = best_w * math.exp(-((f1 / 0.34) ** 2))
            edge = f2 - f1
            cones[i, j] = math.exp(-((edge / 0.24) ** 2))
    return pits, cones


@numba.njit(cache=True)
def _rasterize_world_rivers_jit(H: int, W: int, ox_m: float, oy_m: float, dx_m: float,
                                segs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize packed `(M, 5)` `[ax_m, ay_m, bx_m, by_m, width_m]` world-coordinate river segments into
    `(core_sdf, valley_sdf)` in [0, 1] at arbitrary tile origin/spacing (`< 1 ms`, 100% seamless!)."""
    core = np.zeros((H, W), dtype=np.float64)
    valley = np.zeros((H, W), dtype=np.float64)
    M = segs.shape[0]
    for s in range(M):
        ax, ay, bx, by, wm = segs[s, 0], segs[s, 1], segs[s, 2], segs[s, 3], segs[s, 4]
        w_core = wm if wm > dx_m * 0.9 else dx_m * 0.9
        w_val = max(w_core * 3.2, dx_m * 2.8)
        pad = w_val * 2.6
        min_x = (ax if ax < bx else bx) - pad
        max_x = (ax if ax > bx else bx) + pad
        min_y = (ay if ay < by else by) - pad
        max_y = (ay if ay > by else by) + pad
        j0 = int(math.floor((min_x - ox_m) / dx_m))
        j1 = int(math.ceil((max_x - ox_m) / dx_m))
        i0 = int(math.floor((min_y - oy_m) / dx_m))
        i1 = int(math.ceil((max_y - oy_m) / dx_m))
        if j1 < 0 or j0 >= W or i1 < 0 or i0 >= H:
            continue
        if j0 < 0:
            j0 = 0
        if j1 >= W:
            j1 = W - 1
        if i0 < 0:
            i0 = 0
        if i1 >= H:
            i1 = H - 1
        abx = bx - ax
        aby = by - ay
        ab2 = abx * abx + aby * aby
        if ab2 < 1e-6:
            ab2 = 1e-6
        inv_c2 = 1.0 / (w_core * w_core)
        inv_v2 = 1.0 / (w_val * w_val)
        for i in range(i0, i1 + 1):
            wy = oy_m + i * dx_m
            for j in range(j0, j1 + 1):
                wx = ox_m + j * dx_m
                t = ((wx - ax) * abx + (wy - ay) * aby) / ab2
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                px = ax + t * abx
                py = ay + t * aby
                d2 = (wx - px) * (wx - px) + (wy - py) * (wy - py)
                vc = math.exp(-d2 * inv_c2)
                if vc > core[i, j]:
                    core[i, j] = vc
                vv = math.exp(-d2 * inv_v2)
                if vv > valley[i, j]:
                    valley[i, j] = vv
    return core, valley


def pack_world_rivers(world_rivers: list[dict] | np.ndarray | None) -> np.ndarray:
    """Pack list of `{"points_world_m": (K, 2), "width_m": float}` dicts into contiguous `(M, 5)` float64 segments."""
    if world_rivers is None:
        return np.zeros((0, 5), dtype=np.float64)
    if isinstance(world_rivers, np.ndarray):
        return np.ascontiguousarray(world_rivers, dtype=np.float64).reshape(-1, 5)
    rows = []
    for rv in world_rivers:
        pts = np.asarray(rv["points_world_m"], dtype=np.float64)
        if len(pts) < 2:
            continue
        w = float(rv.get("width_m", 90.0))
        ws = rv.get("widths_m")
        for k in range(len(pts) - 1):
            wk = float(ws[k]) if ws is not None else w
            rows.append((pts[k, 0], pts[k, 1], pts[k + 1, 0], pts[k + 1, 1], wk))
    if not rows:
        return np.zeros((0, 5), dtype=np.float64)
    return np.ascontiguousarray(rows, dtype=np.float64)


def rasterize_world_rivers_for_tile(
    ox_m: float,
    oy_m: float,
    dx_m: float,
    shape: tuple[int, int],
    world_rivers: list[dict] | np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterize world-coordinate rivers into `(core_sdf, valley_sdf)` for any tile `(ox_m, oy_m, dx_m, shape)`."""
    segs = pack_world_rivers(world_rivers)
    if len(segs) == 0:
        z = np.zeros(shape, dtype=np.float32)
        return z, z
    c, v = _rasterize_world_rivers_jit(int(shape[0]), int(shape[1]), float(ox_m), float(oy_m), float(dx_m), segs)
    return c.astype(np.float32), v.astype(np.float32)


# ---- Numba-JIT Priority-Flood + World-Hashed Rho8 Braun-Willett + SGT ----

@numba.njit(cache=True)
def _heap_push(hz, hi, hj, size, z, i, j):
    idx = size
    hz[idx], hi[idx], hj[idx] = z, i, j
    size += 1
    while idx > 0:
        p = (idx - 1) >> 1
        if hz[idx] < hz[p]:
            tz, ti, tj = hz[p], hi[p], hj[p]
            hz[p], hi[p], hj[p] = hz[idx], hi[idx], hj[idx]
            hz[idx], hi[idx], hj[idx] = tz, ti, tj
            idx = p
        else:
            break
    return size


@numba.njit(cache=True)
def _heap_pop(hz, hi, hj, size):
    z, i, j = hz[0], hi[0], hj[0]
    size -= 1
    if size > 0:
        hz[0], hi[0], hj[0] = hz[size], hi[size], hj[size]
        idx = 0
        while True:
            l = (idx << 1) + 1
            r = l + 1
            s = idx
            if l < size and hz[l] < hz[s]:
                s = l
            if r < size and hz[r] < hz[s]:
                s = r
            if s != idx:
                tz, ti, tj = hz[s], hi[s], hj[s]
                hz[s], hi[s], hj[s] = hz[idx], hi[idx], hj[idx]
                hz[idx], hi[idx], hj[idx] = tz, ti, tj
                idx = s
            else:
                break
    return z, i, j, size


@numba.njit(cache=True)
def pf_d8_acc_jit(h):
    """Exact Priority-Flood depression filling + deterministic D8 flow accumulation (cells). ~6 ms on 256x256!"""
    H, W = h.shape
    N = H * W
    filled = h.copy()
    seen = np.zeros((H, W), dtype=np.uint8)
    hz = np.empty(N, dtype=np.float64)
    hi = np.empty(N, dtype=np.int32)
    hj = np.empty(N, dtype=np.int32)
    hsize = 0
    for i in range(H):
        seen[i, 0] = 1
        hsize = _heap_push(hz, hi, hj, hsize, filled[i, 0], i, 0)
        seen[i, W - 1] = 1
        hsize = _heap_push(hz, hi, hj, hsize, filled[i, W - 1], i, W - 1)
    for j in range(1, W - 1):
        seen[0, j] = 1
        hsize = _heap_push(hz, hi, hj, hsize, filled[0, j], 0, j)
        seen[H - 1, j] = 1
        hsize = _heap_push(hz, hi, hj, hsize, filled[H - 1, j], H - 1, j)

    di_arr = np.array([-1, -1, -1, 0, 0, 1, 1, 1], dtype=np.int32)
    dj_arr = np.array([-1, 0, 1, -1, 1, -1, 0, 1], dtype=np.int32)
    dc_arr = np.array([1.41421356, 1.0, 1.41421356, 1.0, 1.0, 1.41421356, 1.0, 1.41421356], dtype=np.float64)

    order = np.empty(N, dtype=np.int32)
    o_idx = 0
    eps = 1e-4
    while hsize > 0:
        z, i, j, hsize = _heap_pop(hz, hi, hj, hsize)
        order[o_idx] = i * W + j
        o_idx += 1
        for d in range(8):
            ni = i + di_arr[d]
            nj = j + dj_arr[d]
            if 0 <= ni < H and 0 <= nj < W and seen[ni, nj] == 0:
                seen[ni, nj] = 1
                nz = filled[ni, nj]
                if nz <= z:
                    nz = z + eps
                    filled[ni, nj] = nz
                hsize = _heap_push(hz, hi, hj, hsize, nz, ni, nj)

    recv = np.full(N, -1, dtype=np.int32)
    for i in range(1, H - 1):
        for j in range(1, W - 1):
            zi = filled[i, j]
            best = 0.0
            best_r = -1
            for d in range(8):
                ni = i + di_arr[d]
                nj = j + dj_arr[d]
                dz = zi - filled[ni, nj]
                if dz > 0.0:
                    sl = dz / dc_arr[d]
                    if sl > best:
                        best = sl
                        best_r = ni * W + nj
            recv[i * W + j] = best_r

    acc = np.ones(N, dtype=np.float64)
    for t in range(N - 1, -1, -1):
        k = order[t]
        rk = recv[k]
        if rk >= 0:
            acc[rk] += acc[k]
    return filled, acc.reshape(H, W)


@numba.njit(cache=True)
def _pf_bw_world_step_jit(h, k_field, act, k_base, sp_m, riv_thresh, ox_cells, oy_cells, step_seed,
                          acc_cap: float = 0.0):
    """World-hashed Rho8 Priority-Flood + implicit Braun-Willett step (identical routing across tile overlaps!).
    When `acc_cap > 0`, softly saturates local tile catchment `acc_cap * tanh(acc / acc_cap)` so shifted
    overlapping tiles never diverge at tile borders while preserving crisp dendritic rills."""
    H, W = h.shape
    N = H * W
    filled = h.copy()
    seen = np.zeros((H, W), dtype=np.uint8)
    hz = np.empty(N, dtype=np.float64)
    hi = np.empty(N, dtype=np.int32)
    hj = np.empty(N, dtype=np.int32)
    hsize = 0
    for i in range(H):
        seen[i, 0] = 1
        hsize = _heap_push(hz, hi, hj, hsize, filled[i, 0], i, 0)
        seen[i, W - 1] = 1
        hsize = _heap_push(hz, hi, hj, hsize, filled[i, W - 1], i, W - 1)
    for j in range(1, W - 1):
        seen[0, j] = 1
        hsize = _heap_push(hz, hi, hj, hsize, filled[0, j], 0, j)
        seen[H - 1, j] = 1
        hsize = _heap_push(hz, hi, hj, hsize, filled[H - 1, j], H - 1, j)

    di_arr = np.array([-1, -1, -1, 0, 0, 1, 1, 1], dtype=np.int32)
    dj_arr = np.array([-1, 0, 1, -1, 1, -1, 0, 1], dtype=np.int32)
    dc_arr = np.array([1.41421356, 1.0, 1.41421356, 1.0, 1.0, 1.41421356, 1.0, 1.41421356], dtype=np.float64)

    order = np.empty(N, dtype=np.int32)
    o_idx = 0
    eps = 1e-4
    while hsize > 0:
        z, i, j, hsize = _heap_pop(hz, hi, hj, hsize)
        order[o_idx] = i * W + j
        o_idx += 1
        for d in range(8):
            ni = i + di_arr[d]
            nj = j + dj_arr[d]
            if 0 <= ni < H and 0 <= nj < W and seen[ni, nj] == 0:
                seen[ni, nj] = 1
                nz = filled[ni, nj]
                if nz <= z:
                    nz = z + eps
                    filled[ni, nj] = nz
                hsize = _heap_push(hz, hi, hj, hsize, nz, ni, nj)

    recv = np.full(N, -1, dtype=np.int32)
    dist = np.ones(N, dtype=np.float64)
    s_u64 = np.uint64(step_seed)
    for i in range(1, H - 1):
        wy = np.int64(oy_cells + i)
        for j in range(1, W - 1):
            wx = np.int64(ox_cells + j)
            zi = filled[i, j]
            best = 0.0
            best_r = -1
            best_d = 1.0
            for d in range(8):
                ni = i + di_arr[d]
                nj = j + dj_arr[d]
                dz = zi - filled[ni, nj]
                if dz > 0.0:
                    # Pure world-coordinate deterministic Rho8 jitter in [0.76, 1.24]
                    u = 0.5 + 0.5 * _hash2_u64(wx, wy, s_u64 ^ np.uint64(d * 2654435761))
                    sl = (dz / dc_arr[d]) * (0.76 + 0.48 * u)
                    if sl > best:
                        best = sl
                        best_r = ni * W + nj
                        best_d = dc_arr[d]
            idx = i * W + j
            recv[idx] = best_r
            dist[idx] = best_d

    acc = np.ones(N, dtype=np.float64)
    for t in range(N - 1, -1, -1):
        k = order[t]
        rk = recv[k]
        if rk >= 0:
            acc[rk] += acc[k]

    acc_sm = np.empty(N, dtype=np.float64)
    for i in range(H):
        im1 = i - 1 if i > 0 else 0
        ip1 = i + 1 if i < H - 1 else H - 1
        for j in range(W):
            jm1 = j - 1 if j > 0 else 0
            jp1 = j + 1 if j < W - 1 else W - 1
            c = acc[i * W + j]
            nb = (acc[im1 * W + j] + acc[ip1 * W + j] + acc[i * W + jm1] + acc[i * W + jp1]) * 0.14
            dg = (acc[im1 * W + jm1] + acc[im1 * W + jp1] + acc[ip1 * W + jm1] + acc[ip1 * W + jp1]) * 0.06
            acc_sm[i * W + j] = 0.45 * c + 0.55 * (0.20 * c + nb + dg)

    h_out = h.copy().ravel()
    k_flat = k_field.ravel()
    act_flat = act.ravel()
    for t in range(N):
        k = order[t]
        rk = recv[k]
        if rk < 0:
            continue
        a_cell = acc_sm[k]
        if acc_cap > 0.0:
            a_cell = acc_cap * math.tanh(a_cell / acc_cap)
            if a_cell < 1.0:
                a_cell = 1.0
            is_riv = (math.log10(a_cell) - riv_thresh) / 0.95
            riv_scale = 0.55
            a_max = 0.48
        else:
            is_riv = (math.log10(a_cell) - riv_thresh) / 1.1
            riv_scale = 0.40
            a_max = 0.45
        if is_riv < 0.0:
            is_riv = 0.0
        elif is_riv > 1.0:
            is_riv = 1.0
        m_w = act_flat[k]
        riv_w = riv_scale * is_riv
        if riv_w > m_w:
            m_w = riv_w
        a = k_base * k_flat[k] * m_w * (a_cell ** sp_m) / dist[k]
        if a > a_max:
            a = a_max
        if a > 0.0:
            hr = h_out[rk]
            if h_out[k] > hr:
                h_out[k] = (h_out[k] + a * hr) / (1.0 + a)

    return h_out.reshape(H, W), acc.reshape(H, W)


@numba.njit(cache=True)
def _bounded_bw_world_steps_jit(
    h_in: np.ndarray,
    k_field: np.ndarray,
    act: np.ndarray,
    land_m: np.ndarray,
    dx_m: float,
    k_base: float,
    sp_m: float,
    riv_thresh: float,
    n_steps: int,
    n_hops: int,
    acc_cap: float,
    creep_alpha: float,
    talus_slope: float,
    ox_cells: int,
    oy_cells: int,
    seed_base: int,
    seed_stride: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Strictly finite-horizon world-hashed Rho8 stream-power erosion (`radius <= n_steps * (n_hops + 3)`).
    Eliminates non-local Priority-Flood border backwater and single-tile basin truncation so overlapping
    shifted tiles achieve near-zero seam error while carving crisp dendritic 60 m / 30 m rills."""
    H, W = h_in.shape
    h = h_in.copy()
    h_out = h.copy()
    hf = h.copy()
    recv_i = np.empty((H, W), dtype=np.int32)
    recv_j = np.empty((H, W), dtype=np.int32)
    rdist = np.empty((H, W), dtype=np.float64)
    wave = np.empty((H, W), dtype=np.float64)
    acc = np.ones((H, W), dtype=np.float64)
    nxt = np.empty((H, W), dtype=np.float64)

    di = np.array([-1, -1, -1, 0, 0, 1, 1, 1], dtype=np.int32)
    dj = np.array([-1, 0, 1, -1, 1, -1, 0, 1], dtype=np.int32)
    dc = np.array([1.41421356, 1.0, 1.41421356, 1.0, 1.0, 1.41421356, 1.0, 1.41421356], dtype=np.float64)
    inv_2dx = 1.0 / (2.0 * dx_m)

    for st in range(n_steps):
        s_u64 = np.uint64(seed_base + st * seed_stride)
        # 1) Local 1-px pit relief ONLY for flow routing (never modifies elevation `h` upward!)
        for i in range(H):
            hf[i, 0] = h[i, 0]
            hf[i, W - 1] = h[i, W - 1]
        for j in range(W):
            hf[0, j] = h[0, j]
            hf[H - 1, j] = h[H - 1, j]
        for i in range(1, H - 1):
            for j in range(1, W - 1):
                zc = h[i, j]
                m_nb = h[i - 1, j]
                if h[i + 1, j] < m_nb:
                    m_nb = h[i + 1, j]
                if h[i, j - 1] < m_nb:
                    m_nb = h[i, j - 1]
                if h[i, j + 1] < m_nb:
                    m_nb = h[i, j + 1]
                if h[i - 1, j - 1] < m_nb:
                    m_nb = h[i - 1, j - 1]
                if h[i - 1, j + 1] < m_nb:
                    m_nb = h[i - 1, j + 1]
                if h[i + 1, j - 1] < m_nb:
                    m_nb = h[i + 1, j - 1]
                if h[i + 1, j + 1] < m_nb:
                    m_nb = h[i + 1, j + 1]
                hf[i, j] = (m_nb + 1e-4) if zc <= m_nb else zc

        # 2) Pure world-coordinate deterministic Rho8 steepest downhill receiver
        for i in range(H):
            recv_i[i, 0] = -1
            recv_i[i, W - 1] = -1
            rdist[i, 0] = 1.0
            rdist[i, W - 1] = 1.0
        for j in range(W):
            recv_i[0, j] = -1
            recv_i[H - 1, j] = -1
            rdist[0, j] = 1.0
            rdist[H - 1, j] = 1.0
        for i in range(1, H - 1):
            wy = np.int64(oy_cells + i)
            for j in range(1, W - 1):
                wx = np.int64(ox_cells + j)
                zi = hf[i, j]
                best = 0.0
                bi, bj, bd = -1, -1, 1.0
                for d in range(8):
                    ni = i + di[d]
                    nj = j + dj[d]
                    dz = zi - hf[ni, nj]
                    if dz > 0.0:
                        u = 0.5 + 0.5 * _hash2_u64(wx, wy, s_u64 ^ np.uint64(d * 2654435761))
                        sl = (dz / dc[d]) * (0.78 + 0.44 * u)
                        if sl > best:
                            best = sl
                            bi, bj, bd = ni, nj, dc[d]
                recv_i[i, j] = bi
                recv_j[i, j] = bj
                rdist[i, j] = bd

        # 3) Exact finite-horizon flow accumulation (`n_hops` waves -> strict spatial radius = n_hops!)
        for i in range(H):
            for j in range(W):
                wave[i, j] = 1.0
                acc[i, j] = 1.0
        for _ in range(n_hops):
            for i in range(H):
                for j in range(W):
                    nxt[i, j] = 0.0
            for i in range(1, H - 1):
                for j in range(1, W - 1):
                    w = wave[i, j]
                    if w > 0.0:
                        bi = recv_i[i, j]
                        if bi >= 0:
                            nxt[bi, recv_j[i, j]] += w
            for i in range(H):
                for j in range(W):
                    w = nxt[i, j]
                    wave[i, j] = w
                    acc[i, j] += w

        # 4) Strictly local semi-implicit stream-power incision (reads `h`, writes `h_out` -> 1-px radius!)
        for i in range(H):
            h_out[i, 0] = h[i, 0]
            h_out[i, W - 1] = h[i, W - 1]
        for j in range(W):
            h_out[0, j] = h[0, j]
            h_out[H - 1, j] = h[H - 1, j]
        for i in range(1, H - 1):
            for j in range(1, W - 1):
                hc = h[i, j]
                bi = recv_i[i, j]
                if bi < 0:
                    h_out[i, j] = hc
                    continue
                bj = recv_j[i, j]
                c = acc[i, j]
                nb = (acc[i - 1, j] + acc[i + 1, j] + acc[i, j - 1] + acc[i, j + 1]) * 0.14
                dg = (acc[i - 1, j - 1] + acc[i - 1, j + 1] + acc[i + 1, j - 1] + acc[i + 1, j + 1]) * 0.06
                a_cell = 0.45 * c + 0.55 * (0.20 * c + nb + dg)
                if acc_cap > 0.0:
                    a_cell = acc_cap * math.tanh(a_cell / acc_cap)
                    if a_cell < 1.0:
                        a_cell = 1.0
                is_riv = (math.log10(a_cell) - riv_thresh) / 0.95
                if is_riv < 0.0:
                    is_riv = 0.0
                elif is_riv > 1.0:
                    is_riv = 1.0
                m_w = act[i, j]
                riv_w = 0.55 * is_riv
                if riv_w > m_w:
                    m_w = riv_w
                a = k_base * k_field[i, j] * m_w * (a_cell ** sp_m) / rdist[i, j]
                if a > 0.64:
                    a = 0.64
                if a > 0.0:
                    hr = h[bi, bj]
                    if hc > hr:
                        h_out[i, j] = (hc + a * hr) / (1.0 + a)
                    else:
                        h_out[i, j] = hc
                else:
                    h_out[i, j] = hc

        # 5) Optional local 9-point soil creep & talus relaxation (radius = 1 px)
        if creep_alpha > 0.0:
            inv_tal = 1.0 / (talus_slope if talus_slope > 0.1 else 0.1)
            for i in range(1, H - 1):
                for j in range(1, W - 1):
                    hc = h_out[i, j]
                    hL, hR = h_out[i, j - 1], h_out[i, j + 1]
                    hU, hD = h_out[i - 1, j], h_out[i + 1, j]
                    hUL, hUR = h_out[i - 1, j - 1], h_out[i - 1, j + 1]
                    hDL, hDR = h_out[i + 1, j - 1], h_out[i + 1, j + 1]
                    lap = (0.20 * (hL + hR + hU + hD) + 0.05 * (hUL + hUR + hDL + hDR)) - hc
                    gx = (hR - hL) * inv_2dx
                    gy = (hD - hU) * inv_2dx
                    ex = (math.sqrt(gx * gx + gy * gy) - talus_slope) * inv_tal
                    if ex < 0.0:
                        ex = 0.0
                    elif ex > 2.0:
                        ex = 2.0
                    h[i, j] = hc + creep_alpha * land_m[i, j] * (0.08 * act[i, j] + 2.2 * ex) * lap
        else:
            for i in range(1, H - 1):
                for j in range(1, W - 1):
                    h[i, j] = h_out[i, j]

    return h, acc


@numba.njit(cache=True)
def _sgt_world_jit(h_in, k_erode, act, dx_m, n_steps, inertia, erode_rate, dep_rate, cap_mult,
                   ox_cells, oy_cells, stride_spawn, seed_u64, jacobi: bool = True):
    """World-coordinate deterministic SGT momentum particle transport (SIGGRAPH 2026).
    Uses double-buffered Jacobi accumulation (`jacobi=True`) and exact world-lattice alignment so adjacent
    shifted tiles execute bit-identical order-independent droplet updates across overlap zones!"""
    H, W = h_in.shape
    h = h_in.copy()
    dh_acc = np.zeros((H, W), dtype=np.float64)
    n_approx = float((H // stride_spawn) * (W // stride_spawn))
    density_scale = float(H * W) / max(n_approx, 1.0)
    step_gain = min(0.24, 0.045 * density_scale) * ((dx_m / 30.0) ** 0.30)
    max_dh = dx_m * 0.05
    max_tot = dx_m * 0.45

    # Exact shift-invariant world-lattice start (NEVER shift by +stride_spawn depending on tile edge!)
    i_start = (stride_spawn - (oy_cells % stride_spawn)) % stride_spawn
    j_start = (stride_spawn - (ox_cells % stride_spawn)) % stride_spawn

    for gi in range(i_start, H - 2, stride_spawn):
        if gi < 2:
            continue
        wy = np.int64(oy_cells + gi)
        for gj in range(j_start, W - 2, stride_spawn):
            if gj < 2:
                continue
            wx = np.int64(ox_cells + gj)
            jx = 0.5 * stride_spawn * _hash2_u64(wx, wy, seed_u64)
            jy = 0.5 * stride_spawn * _hash2_u64(wx, wy, seed_u64 ^ np.uint64(0x2545F4914F6CDD1D))
            px = float(gj) + jx
            py = float(gi) + jy
            if px < 1.5 or px >= W - 2.5 or py < 1.5 or py >= H - 2.5:
                continue
            vx, vy, speed, water, sed = 0.0, 0.0, 1.0, 1.0, 0.0
            for _ in range(n_steps):
                ix, iy = int(px), int(py)
                if ix < 1 or ix >= W - 2 or iy < 1 or iy >= H - 2:
                    break
                fx, fy = px - ix, py - iy
                src = h_in if jacobi else h
                h00, h10, h01, h11 = src[iy, ix], src[iy, ix + 1], src[iy + 1, ix], src[iy + 1, ix + 1]
                h_old = (h00 * (1.0 - fx) + h10 * fx) * (1.0 - fy) + (h01 * (1.0 - fx) + h11 * fx) * fy
                gx = (h10 - h00) * (1.0 - fy) + (h11 - h01) * fy
                gy = (h01 - h00) * (1.0 - fx) + (h11 - h10) * fx
                vx_n = vx * inertia - gx * (1.0 - inertia)
                vy_n = vy * inertia - gy * (1.0 - inertia)
                vn = math.sqrt(vx_n * vx_n + vy_n * vy_n + 1e-12)
                vx, vy = vx_n / vn, vy_n / vn
                nx, ny = px + vx, py + vy
                nix, niy = int(nx), int(ny)
                if nix < 1 or nix >= W - 2 or niy < 1 or niy >= H - 2:
                    break
                nfx, nfy = nx - nix, ny - niy
                h_new = ((src[niy, nix] * (1.0 - nfx) + src[niy, nix + 1] * nfx) * (1.0 - nfy)
                         + (src[niy + 1, nix] * (1.0 - nfx) + src[niy + 1, nix + 1] * nfx) * nfy)
                dh = h_new - h_old
                sl_down = (-dh) / dx_m
                sl_eff = sl_down if sl_down > 0.004 else 0.004
                cap = sl_eff * speed * water * cap_mult * (dx_m * 0.06)
                deposit, erode = 0.0, 0.0
                if dh > 0.0:
                    deposit = dh if dh < sed else sed
                elif sed > cap:
                    deposit = (sed - cap) * dep_rate
                else:
                    er_raw = (cap - sed) * erode_rate * k_erode[iy, ix] * (0.15 + 0.85 * act[iy, ix])
                    er_cap = (-dh) * 0.70
                    erode = er_raw if er_raw < er_cap else er_cap
                delta_h = (deposit - erode) * step_gain
                if delta_h > max_dh:
                    delta_h = max_dh
                elif delta_h < -max_dh:
                    delta_h = -max_dh
                if jacobi:
                    w00 = (1.0 - fx) * (1.0 - fy)
                    w10 = fx * (1.0 - fy)
                    w01 = (1.0 - fx) * fy
                    w11 = fx * fy
                    dh_acc[iy, ix] += delta_h * w00
                    dh_acc[iy, ix + 1] += delta_h * w10
                    dh_acc[iy + 1, ix] += delta_h * w01
                    dh_acc[iy + 1, ix + 1] += delta_h * w11
                else:
                    h[iy, ix] += delta_h * (1.0 - fx) * (1.0 - fy)
                    h[iy, ix + 1] += delta_h * fx * (1.0 - fy)
                    h[iy + 1, ix] += delta_h * (1.0 - fx) * fy
                    h[iy + 1, ix + 1] += delta_h * fx * fy
                sed = sed - deposit + erode
                if sed < 0.0:
                    sed = 0.0
                sp2 = speed * speed + 3.5 * (-dh / dx_m) - 0.02
                speed = math.sqrt(0.15 if sp2 < 0.15 else (14.0 if sp2 > 14.0 else sp2))
                water *= 0.985
                px, py = nx, ny
    if jacobi:
        for i in range(H):
            for j in range(W):
                v = dh_acc[i, j]
                if v > max_tot:
                    v = max_tot
                elif v < -max_tot:
                    v = -max_tot
                h[i, j] = h_in[i, j] + v
    return h


def _upsample_2x_cubic(h: np.ndarray) -> np.ndarray:
    a = np.asarray(h, dtype=np.float64)
    m = a.shape[0]
    n = m * 2
    coef = ndimage.spline_filter(a, order=3, mode="grid-mirror")
    u = (np.arange(n) + 0.5) * 0.5 - 0.5
    i0 = np.floor(u).astype(int)
    f = u - i0
    w = np.stack([
        (1.0 - f) ** 3 / 6.0,
        (3.0 * f ** 3 - 6.0 * f ** 2 + 4.0) / 6.0,
        (-3.0 * f ** 3 + 3.0 * f ** 2 + 3.0 * f + 1.0) / 6.0,
        f ** 3 / 6.0,
    ])
    raw = i0[None, :] + np.arange(-1, 3)[:, None]
    idx = np.where(raw < 0, -1 - raw, np.where(raw >= m, 2 * m - 1 - raw, raw))
    rows = w[0, :, None] * coef[idx[0]] + w[1, :, None] * coef[idx[1]] + w[2, :, None] * coef[idx[2]] + w[3, :, None] * coef[idx[3]]
    return w[0, None, :] * rows[:, idx[0]] + w[1, None, :] * rows[:, idx[1]] + w[2, None, :] * rows[:, idx[2]] + w[3, None, :] * rows[:, idx[3]]


def _lap9(h: np.ndarray) -> np.ndarray:
    p = np.pad(h, 1, mode="edge")
    ortho = p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]
    diag = p[:-2, :-2] + p[:-2, 2:] + p[2:, :-2] + p[2:, 2:]
    lap = (0.20 * ortho + 0.05 * diag) - h
    lap[0, :] = lap[-1, :] = lap[:, 0] = lap[:, -1] = 0.0
    return lap


# ---- Exact v1 (240 m -> 60 m) Fast Hydrology Prior (`c66d75f` — matches `lv30_hybrid_cache_existing.tar` bit-for-bit!) ----

_DEFAULT_PRIOR_V1 = PriorParams(sp_k=(0.060, 0.075, 0.085), sp_steps=(4, 4, 1), strata_period_m=55.0)
_FAMILY_PRIOR_V1: dict[str, PriorParams] = {
    "plains": PriorParams(
        sp_k=(0.055, 0.070, 0.080), sp_steps=(4, 4, 1), sp_m=0.49,
        sgt_inertia=0.45, sgt_erode=0.22, sgt_deposit=0.68, sgt_capacity=3.6,
        strata_amp=0.08, strata_period_m=45.0, seed_rel=0.14, talus_slope=0.26, flat_deg=0.5, relief_gain=0.98,
    ),
    "badlands": PriorParams(
        sp_k=(0.065, 0.085, 0.095), sp_steps=(4, 4, 1), sp_m=0.46,
        sgt_inertia=0.24, sgt_erode=0.34, sgt_deposit=0.56, sgt_capacity=4.8,
        strata_amp=0.52, strata_period_m=28.0, seed_rel=0.18, talus_slope=0.50, flat_deg=1.0, relief_gain=1.02,
    ),
    "sandstone_pillars": PriorParams(
        sp_k=(0.065, 0.085, 0.095), sp_steps=(4, 4, 1), sp_m=0.47,
        sgt_inertia=0.24, sgt_erode=0.36, sgt_deposit=0.50, sgt_capacity=5.0,
        strata_amp=0.65, strata_period_m=44.0, seed_rel=0.18, talus_slope=0.72, flat_deg=1.2, relief_gain=1.08,
    ),
    "canyon": PriorParams(
        sp_k=(0.065, 0.080, 0.090), sp_steps=(4, 4, 1), sp_m=0.49,
        sgt_inertia=0.30, sgt_erode=0.32, sgt_deposit=0.54, sgt_capacity=4.6,
        strata_amp=0.70, strata_period_m=54.0, seed_rel=0.14, talus_slope=0.78, flat_deg=2.0, relief_gain=1.02,
    ),
    "table_mountains": PriorParams(
        sp_k=(0.045, 0.058, 0.065), sp_steps=(4, 4, 1), sp_m=0.46,
        sgt_inertia=0.28, sgt_erode=0.24, sgt_deposit=0.60, sgt_capacity=4.0,
        strata_amp=0.75, strata_period_m=64.0, seed_rel=0.12, talus_slope=0.80, flat_deg=2.8, relief_gain=0.98,
    ),
    "glacial": PriorParams(
        sp_k=(0.050, 0.048, 0.050), sp_steps=(4, 4, 1), sp_m=0.45,
        sgt_inertia=0.32, sgt_erode=0.22, sgt_deposit=0.56, sgt_capacity=4.2,
        strata_amp=0.30, strata_period_m=80.0, seed_rel=0.20, talus_slope=0.62, flat_deg=2.2, relief_gain=1.00,
    ),
    "karst": PriorParams(
        sp_k=(0.055, 0.068, 0.075), sp_steps=(4, 4, 1), sp_m=0.45,
        sgt_inertia=0.28, sgt_erode=0.28, sgt_deposit=0.56, sgt_capacity=4.2,
        strata_amp=0.24, strata_period_m=55.0, seed_rel=0.18, talus_slope=0.66, flat_deg=1.6, relief_gain=1.00,
    ),
    "sand_sea": PriorParams(
        sp_k=(0.010, 0.010, 0.010), sp_steps=(2, 2, 1), sp_m=0.42,
        sgt_inertia=0.50, sgt_erode=0.06, sgt_deposit=0.75, sgt_capacity=2.0,
        strata_amp=0.0, strata_period_m=60.0, seed_rel=0.08, talus_slope=0.35, flat_deg=1.5, relief_gain=0.65,
    ),
}
_FAMILY_PRIOR_V1["karst_plateau"] = _FAMILY_PRIOR_V1["karst"]
_FAMILY_PRIOR_V1["granite_domes"] = _FAMILY_PRIOR_V1["glacial"]
_FAMILY_PRIOR_V1["fjords"] = _FAMILY_PRIOR_V1["glacial"]


def _compute_physics_prior_res_30_v1(
    s240: np.ndarray,
    family: str = "",
    world_origin_240: tuple[int, int] = (0, 0),
    seed: int = 42,
    return_full: bool = True,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray | None]:
    """Fast Nyquist-safe 240 m -> 120 m -> 60 m Priority-Flood Braun-Willett + SGT prior (~18 ms/tile)."""
    p = _FAMILY_PRIOR_V1.get(str(family).strip().lower(), _DEFAULT_PRIOR_V1)
    s240_64 = np.asarray(s240, dtype=np.float64)
    ox240, oy240 = int(world_origin_240[0]), int(world_origin_240[1])
    ox_m, oy_m = float(ox240) * 240.0, float(oy240) * 240.0
    s_u64 = np.uint64((int(seed) * 0x9E3779B97F4A7C15 + 1337) & 0xFFFFFFFFFFFFFFFF)

    h_ref120 = _upsample_2x_cubic(s240_64)
    h_ref60 = _upsample_2x_cubic(h_ref120)
    refs = (h_ref120, h_ref60)

    h = s240_64.copy()
    acc_60 = None
    sgt_strides = (2, 2)

    for dx_m, oi, mult in ((120.0, 0, 2), (60.0, 1, 4)):
        h_up = _upsample_2x_cubic(h)
        H, W = h_up.shape
        sig_240 = 240.0 / dx_m
        ox_c, oy_c = ox240 * mult, oy240 * mult

        h_mac = ndimage.gaussian_filter(refs[oi], sigma=max(1.2, sig_240 * 0.45), mode="nearest")
        gy, gx = np.gradient(h_mac, dx_m)
        sl_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
        act = 1.0 / (1.0 + np.exp(-(sl_deg - p.flat_deg) / max(0.38 * p.flat_deg, 0.35)))

        loc_hp = refs[oi] - ndimage.gaussian_filter(refs[oi], sigma=sig_240 * 1.15, mode="nearest")
        loc_rms = np.sqrt(ndimage.gaussian_filter(loc_hp * loc_hp, sigma=sig_240 * 1.15, mode="nearest") + 0.04)

        n_seed = _world_fbm_jit(H, W, ox_m, oy_m, dx_m, 5.2 * dx_m, 2, s_u64 ^ np.uint64(oi * 101 + 7))
        h = h_up + (p.seed_rel * 0.44 * (0.76 ** oi)) * loc_rms * act * n_seed

        k_het = 1.0 + 0.28 * _world_fbm_jit(H, W, ox_m, oy_m, dx_m, 520.0, 2, s_u64 ^ np.uint64(oi * 211 + 19))
        k_field = np.clip(k_het, 0.55, 1.55)
        if p.strata_amp > 0.0:
            z_eff = ndimage.gaussian_filter(h, sigma=0.8, mode="nearest")
            eff_period = max(p.strata_period_m, dx_m * 1.8)
            ph = 2.0 * math.pi * z_eff / eff_period
            hard = np.clip(0.5 + 0.5 * np.cos(ph), 0.0, 1.0) ** 1.4
            k_field = np.clip(k_field * (1.0 - 0.55 * p.strata_amp * hard), 0.35, 2.0)

        riv_thresh = 1.85 + 0.35 * oi
        for step in range(p.sp_steps[oi]):
            h, acc_60 = _pf_bw_world_step_jit(
                h, k_field, act, float(p.sp_k[oi]), float(p.sp_m), float(riv_thresh),
                ox_c, oy_c, int(seed * 97 + oi * 1009 + step * 31),
            )
            if p.creep_alpha > 0.0:
                lap = _lap9(h)
                gy_s, gx_s = np.gradient(h, dx_m)
                excess = np.clip((np.hypot(gx_s, gy_s) - p.talus_slope) / max(p.talus_slope, 0.1), 0.0, 2.0)
                h += p.creep_alpha * (0.08 * act + 2.2 * excess) * lap

        h = _sgt_world_jit(
            h, k_field, act, float(dx_m), int(p.sgt_steps[oi]),
            float(p.sgt_inertia), float(p.sgt_erode), float(p.sgt_deposit), float(p.sgt_capacity),
            ox_c, oy_c, int(sgt_strides[oi]), s_u64 ^ np.uint64(oi * 997 + 41), False,
        )
        drift = h - refs[oi]
        h = h - ndimage.gaussian_filter(drift, sigma=sig_240 * 1.05, mode="nearest")

    res_60 = h - h_ref60
    hp60 = h_ref60 - ndimage.gaussian_filter(h_ref60, sigma=5.0, mode="nearest")
    s_loc60 = np.sqrt(ndimage.gaussian_filter(hp60 * hp60, sigma=5.0, mode="nearest") + 0.04)
    s_target60 = 0.92 * (s_loc60 ** 0.78) * p.relief_gain
    cur_rms60 = np.sqrt(ndimage.gaussian_filter(res_60 * res_60, sigma=4.0, mode="nearest") + 1e-4)
    gain60 = np.clip(s_target60 / np.maximum(cur_rms60, 0.08), 0.30, 2.20)
    res_60_cal = res_60 * ndimage.gaussian_filter(gain60, sigma=1.8, mode="nearest")
    res_60_cal = ndimage.gaussian_filter(res_60_cal, sigma=0.55, mode="nearest")

    sl = slice(128, 384)
    phys_res30 = _upsample_2x_cubic(res_60_cal)[sl, sl].astype(np.float32)
    if not return_full:
        return None, phys_res30, None
    h_ref30 = _upsample_2x_cubic(h_ref60)[sl, sl].astype(np.float32)
    h_cal30 = (h_ref30 + phys_res30).astype(np.float32)
    acc30 = np.repeat(np.repeat(acc_60 * 4.0, 2, axis=0), 2, axis=1)[sl, sl].astype(np.float32)
    return h_cal30, phys_res30, acc30


# ---- Public API: Fast Seamless Physics Prior + River SDF Extractors ----

def _smoothstep_np(edge0: float, edge1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - float(edge0)) / max(float(edge1) - float(edge0), 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _compute_river_valley_profile(
    rcore: np.ndarray,
    rval: np.ndarray,
    loc_rms: np.ndarray,
    land_m: np.ndarray,
    valley_profile: str,
    river_depth_mult: float,
) -> np.ndarray:
    """Strictly non-negative graded valley incision depth (meters) locked to world river splines."""
    if valley_profile == "u":
        prof = np.clip(1.22 * (rval ** 0.85), 0.0, 1.0) ** 1.30
    elif valley_profile == "flat":
        prof = 0.58 * (rcore ** 0.85) + 0.42 * (rval ** 1.25)
    else:
        prof = np.clip(0.78 * (rcore ** 0.72) + 0.38 * (rval ** 1.32), 0.0, 1.0)
    v_depth = float(river_depth_mult) * np.clip(0.52 * loc_rms + 7.5, 6.0, 52.0)
    if valley_profile == "flat":
        v_depth = v_depth * 0.42
    return np.maximum(land_m * v_depth * prof, 0.0)


def _norm_conv_gauss(field: np.ndarray, weight: np.ndarray, sigma: float) -> np.ndarray:
    """Normalized-convolution Gaussian smoothing `G(w * f) / max(G(w), eps)`.
    Estimates broadband background drift strictly outside masked river valleys so carved
    troughs never lift flanking riverbanks into artificial positive levees."""
    num = ndimage.gaussian_filter(weight * field, sigma=sigma, mode="nearest")
    den = ndimage.gaussian_filter(weight, sigma=sigma, mode="nearest")
    return num / np.maximum(den, 1e-3)


def compute_physics_prior_res_30(
    s240: np.ndarray,
    family: str = "",
    world_origin_240: tuple[int, int] = (0, 0),
    seed: int = 42,
    return_full: bool = True,
    world_rivers: list[dict] | np.ndarray | None = None,
    river_depth_mult: float = 1.0,
    prior_mode: str = "v1",
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray | None]:
    """Compute world-coordinate seamless 240 m -> 30 m geomorphological prior.

    `prior_mode="v1"` (default for Hybrid Neural training/inference, ~18 ms/tile): exact Nyquist-safe
    `240 m -> 120 m -> 60 m` Priority-Flood Braun-Willett + SIGGRAPH 2026 SGT prior matching
    `lv30_hybrid_cache_existing.tar` and `docs/training_recipe.md` Sec 4.3b.
    `prior_mode="v4"` / `"v5"` (or whenever `world_rivers` is supplied): full v5 native-30 m solver
    with 64-px seamless halo, water-surface protection, carbonate-gated cockpit karst, adaptive
    slope-scaled dendritic rilling, local TVD cliff-rim sharpening, Jacobi SGT, and strictly
    downward monotonic river-spline valley carving.
    """
    if prior_mode == "v1" and world_rivers is None:
        return _compute_physics_prior_res_30_v1(
            s240, family=family, world_origin_240=world_origin_240, seed=seed, return_full=return_full,
        )
    fam_key = str(family).strip().lower()
    p = FAMILY_PRIOR.get(fam_key, _DEFAULT_PRIOR)
    s240_64 = np.asarray(s240, dtype=np.float64)
    ox240, oy240 = int(world_origin_240[0]), int(world_origin_240[1])
    ox_m, oy_m = float(ox240) * 240.0, float(oy240) * 240.0
    s_u64 = np.uint64((int(seed) * 0x9E3779B97F4A7C15 + 1337) & 0xFFFFFFFFFFFFFFFF)
    segs = pack_world_rivers(world_rivers)
    has_rivers = len(segs) > 0

    h_ref120 = _upsample_2x_cubic(s240_64)
    h_ref60 = _upsample_2x_cubic(h_ref120)
    refs = (h_ref120, h_ref60)

    h = s240_64.copy()
    acc_60 = None
    sgt_strides = (2, 2)
    acc_caps = (80.0, 140.0, 220.0)
    land_60 = None
    act_60 = None

    # Deterministic regional strata dip direction (seamless across all tiles sharing `seed`)
    dip_ang = math.pi * _hash2_u64(np.int64(97), np.int64(41), s_u64)
    dip_x = p.dip_tan * math.cos(dip_ang)
    dip_y = p.dip_tan * math.sin(dip_ang)

    for dx_m, oi, mult in ((120.0, 0, 2), (60.0, 1, 4)):
        h_up = _upsample_2x_cubic(h)
        H, W = h_up.shape
        sig_240 = 240.0 / dx_m
        ox_c, oy_c = ox240 * mult, oy240 * mult
        land_m = _smoothstep_np(0.2, 2.5, refs[oi])
        if oi == 1:
            land_60 = land_m

        h_mac = ndimage.gaussian_filter(refs[oi], sigma=max(1.2, sig_240 * 0.45), mode="nearest")
        gy, gx = np.gradient(h_mac, dx_m)
        gmag = np.hypot(gx, gy)
        sl_deg = np.degrees(np.arctan(gmag))
        act = land_m / (1.0 + np.exp(-(sl_deg - p.flat_deg) / max(0.38 * p.flat_deg, 0.35)))
        if oi == 1:
            act_60 = act

        loc_hp = refs[oi] - ndimage.gaussian_filter(refs[oi], sigma=sig_240 * 1.15, mode="nearest")
        loc_rms = np.sqrt(ndimage.gaussian_filter(loc_hp * loc_hp, sigma=sig_240 * 1.15, mode="nearest") + 0.04)
        gmag_cap = 0.14 * np.tanh(gmag / 0.14)
        s_eff = np.maximum(loc_rms, 0.42 * gmag_cap * 240.0)
        # Sublinear Earth relief power-law boost on gentle/moderate slopes (matches LiDAR beta ~ 0.78!)
        sub_boost = np.clip((14.0 / np.maximum(s_eff, 1.2)) ** 0.22, 0.74, 1.55)

        n_seed = _world_fbm_jit(H, W, ox_m, oy_m, dx_m, 5.2 * dx_m, 2, s_u64 ^ np.uint64(oi * 101 + 7))
        h = h_up + (p.seed_rel * 0.48 * (0.80 ** oi)) * s_eff * sub_boost * act * n_seed

        k_het = 1.0 + 0.28 * _world_fbm_jit(H, W, ox_m, oy_m, dx_m, 520.0, 2, s_u64 ^ np.uint64(oi * 211 + 19))
        k_field = np.clip(k_het * sub_boost, 0.45, 2.20) * land_m

        # 1) Unified 3D Subsurface Crust Rock Resistance (clean bold caprock only on stratified biomes)
        if p.strata_amp > 0.0:
            fold_m = p.fold_amp_m * _world_fbm_jit(H, W, ox_m, oy_m, dx_m, 4200.0, 2, s_u64 ^ np.uint64(0x3C6EF372FE94F82B))
            z_sm = ndimage.gaussian_filter(h, sigma=0.65, mode="nearest")
            hard = _crust_resistance_3d_jit(
                z_sm, ox_m, oy_m, dx_m, float(p.strata_period_m), float(dip_x), float(dip_y),
                fold_m, float(p.strata_amp), s_u64,
            )
            k_field = np.clip(k_field * (1.0 - 0.60 * hard), 0.22, 2.4) * land_m

        # 2) Domain-warped intersecting tectonic joint sets (erodibility modulation only)
        if p.joint_amp > 0.0:
            wu = 260.0 * _world_fbm_jit(H, W, ox_m, oy_m, dx_m, 1400.0, 2, s_u64 ^ np.uint64(307))
            wv = 260.0 * _world_fbm_jit(H, W, ox_m, oy_m, dx_m, 1400.0, 2, s_u64 ^ np.uint64(613))
            joints = _world_joint_network_jit(H, W, ox_m, oy_m, dx_m, p.joint_spacing_m, wu, wv, s_u64)
            k_field = np.clip(k_field * (1.0 + p.joint_amp * 1.35 * joints), 0.0, 2.8)

        # 3) Carbonate-upland gated karst doline dissolution & residual mogote cones (zero flat polje stipple!)
        if p.karst_amp > 0.0:
            wu = 120.0 * _world_fbm_jit(H, W, ox_m, oy_m, dx_m, 1200.0, 2, s_u64 ^ np.uint64(419))
            wv = 120.0 * _world_fbm_jit(H, W, ox_m, oy_m, dx_m, 1200.0, 2, s_u64 ^ np.uint64(821))
            pits, cones = _world_karst_doline_jit(H, W, ox_m, oy_m, dx_m, p.karst_cell_m, wu, wv, s_u64)
            karst_mask = (
                land_m
                * _smoothstep_np(1.2, 4.0, sl_deg)
                * _smoothstep_np(1.4, 6.5, loc_rms)
            )
            k_field = np.clip(
                k_field * (1.0 + (0.85 * p.karst_amp * pits - 0.42 * p.karst_amp * cones) * karst_mask),
                0.0, 2.8,
            )
            h = h + karst_mask * (p.karst_amp * 0.34 * (0.84 ** oi)) * loc_rms * (0.45 * cones - 0.85 * pits)

        riv_thresh = 1.55 if oi == 0 else 1.25
        if oi == 0:
            for step in range(p.sp_steps[oi]):
                h, acc_60 = _pf_bw_world_step_jit(
                    h, k_field, act, float(p.sp_k[oi]), float(p.sp_m), float(riv_thresh),
                    ox_c, oy_c, int(seed * 97 + oi * 1009 + step * 31), float(acc_caps[oi]),
                )
                if p.creep_alpha > 0.0:
                    lap = _lap9(h)
                    gy_s, gx_s = np.gradient(h, dx_m)
                    excess = np.clip((np.hypot(gx_s, gy_s) - p.talus_slope) / max(p.talus_slope, 0.1), 0.0, 2.0)
                    h += p.creep_alpha * land_m * (0.08 * act + 2.2 * excess) * lap
        else:
            h, acc_60 = _bounded_bw_world_steps_jit(
                h, k_field, act, land_m, float(dx_m),
                float(p.sp_k[oi]), float(p.sp_m), float(riv_thresh),
                int(p.sp_steps[oi]), 11, float(acc_caps[oi]),
                float(p.creep_alpha), float(p.talus_slope),
                ox_c, oy_c, int(seed * 97 + oi * 1009), 31,
            )

        # Order-independent Jacobi SGT transport (bounded steps -> seamless across tile halos!)
        h = _sgt_world_jit(
            h, k_field, act, float(dx_m), int(p.sgt_steps[oi]),
            float(p.sgt_inertia), float(p.sgt_erode), float(p.sgt_deposit), float(p.sgt_capacity),
            ox_c, oy_c, int(sgt_strides[oi]), s_u64 ^ np.uint64(oi * 997 + 41), True,
        )

        # 5) Alluvial floodplain leveling on low-slope valley floors (plains / shale_hills)
        if p.alluvial_w > 0.0 and acc_60 is not None:
            gy_a, gx_a = np.gradient(h, dx_m)
            sl_a = np.degrees(np.arctan(np.hypot(gx_a, gy_a)))
            valley_floor = (
                land_m
                * (1.0 / (1.0 + np.exp((sl_a - 2.4) / 0.8)))
                * np.clip((np.log10(acc_60) - 1.2) / 1.4, 0.0, 1.0)
            )
            w_alluv = p.alluvial_w * valley_floor
            h = (1.0 - w_alluv) * h + w_alluv * ndimage.gaussian_filter(h, sigma=1.3, mode="nearest")

        # Broadband drift lock against coarse s240 + strict water-surface protection
        h = h - ndimage.gaussian_filter(h - refs[oi], sigma=sig_240 * 1.05, mode="nearest")
        h = refs[oi] + land_m * (h - refs[oi])

    # Calibrate 60 m macro-drainage skeleton cleanly & upsample 60 m -> 30 m
    # Local slope-ratio anti-bleed guard stops steep cliffs from inflating adjacent <5 deg meadows/bajadas/mesa roofs!
    res_60 = h - h_ref60
    h_mac60 = ndimage.gaussian_filter(h_ref60, sigma=1.4, mode="nearest")
    gy60, gx60 = np.gradient(h_mac60, 60.0)
    gmag60 = np.hypot(gx60, gy60)
    sl60_deg = np.degrees(np.arctan(gmag60))
    gmag60_cap = 0.14 * np.tanh(gmag60 / 0.14)
    hp60 = h_ref60 - ndimage.gaussian_filter(h_ref60, sigma=5.0, mode="nearest")
    s_loc60 = np.sqrt(ndimage.gaussian_filter(hp60 * hp60, sigma=4.5, mode="nearest") + 0.04)
    s_loc60_guarded = np.minimum(s_loc60, np.maximum(3.0, 0.90 * gmag60 * 240.0))
    s_eff60 = np.maximum(s_loc60_guarded, 0.36 * gmag60_cap * 240.0)
    s_target60 = 1.12 * (s_eff60 ** 0.78) * p.relief_gain
    cur_rms60 = np.sqrt(ndimage.gaussian_filter(res_60 * res_60, sigma=3.5, mode="nearest") + 1e-4)
    gain60_max = 0.72 + 1.90 * act_60
    gain60 = np.clip(s_target60 / np.maximum(cur_rms60, 0.08), 0.25, gain60_max)
    res_60_cal = land_60 * res_60 * ndimage.gaussian_filter(gain60, sigma=1.4, mode="nearest")
    # Protect smooth alpine meadows / glacial U-floors / basin bajadas (<5.5 deg) sitting next to towering cliffs
    if fam_key in ("glacial", "fjords", "granite_domes", "basin_and_range"):
        cliff_bleed60 = _smoothstep_np(14.0, 32.0, s_loc60)
        meadow_damp60 = 1.0 - cliff_bleed60 * (1.0 - _smoothstep_np(2.8, 7.2, sl60_deg)) * 0.58
        res_60_cal = res_60_cal * meadow_damp60

    # ---- NATIVE-30m GEOMORPHOLOGY STAGE on 384x384 interior crop (64 px = 1.92 km seamless halo!) ----
    # Exact 2x cubic B-spline 256x256 @ 60m -> 512x512 @ 30m, then slice [64:448] (384x384)!
    h_ref30_full = _upsample_2x_cubic(h_ref60)
    phys_res30_full = _upsample_2x_cubic(res_60_cal)
    sl_h = slice(64, 448)  # 384x384 @ 30m -> center 256x256 is [64:320, 64:320]!
    ox30_c = ox240 * 8 + 64
    oy30_c = oy240 * 8 + 64
    ox30_m = float(ox30_c) * 30.0
    oy30_m = float(oy30_c) * 30.0
    H3, W3 = 384, 384

    h_ref3 = h_ref30_full[sl_h, sl_h]
    land3 = _smoothstep_np(0.2, 2.5, h_ref3)
    h3 = h_ref3 + land3 * phys_res30_full[sl_h, sl_h]

    # Local slope activity & adaptive sublinear slope-scaled relief at native 30 m
    h_mac3 = ndimage.gaussian_filter(h_ref3, sigma=3.5, mode="nearest")
    gy3, gx3 = np.gradient(h_mac3, 30.0)
    gmag3 = np.hypot(gx3, gy3)
    sl3_deg = np.degrees(np.arctan(gmag3))
    act3 = land3 / (1.0 + np.exp(-(sl3_deg - p.flat_deg) / max(0.36 * p.flat_deg, 0.35)))
    hp3 = h_ref3 - ndimage.gaussian_filter(h_ref3, sigma=8.5, mode="nearest")
    loc_rms3 = np.sqrt(ndimage.gaussian_filter(hp3 * hp3, sigma=8.5, mode="nearest") + 0.04)
    gmag3_cap = 0.14 * np.tanh(gmag3 / 0.14)
    slope_c = 0.58 if fam_key in ("badlands", "plains", "shale_hills", "sandstone_hills", "basin_and_range") else 0.38
    s_eff3 = np.maximum(loc_rms3, slope_c * gmag3_cap * 240.0)
    # Sublinear LiDAR scaling: boosts 30 m rill vigor on gentle plains/badlands/highlands, tempers towering peaks!
    sub_boost3 = np.clip((15.0 / np.maximum(s_eff3, 1.2)) ** 0.24, 0.72, 1.75)

    # World-coordinate folding & joint fracture network at native 30 m
    fold3 = (
        p.fold_amp_m * _world_fbm_jit(H3, W3, ox30_m, oy30_m, 30.0, 4200.0, 2, s_u64 ^ np.uint64(0x3C6EF372FE94F82B))
        if p.strata_amp > 0.0 else np.zeros((H3, W3), dtype=np.float64)
    )
    if p.joint_amp > 0.0:
        wu3 = 260.0 * _world_fbm_jit(H3, W3, ox30_m, oy30_m, 30.0, 1400.0, 2, s_u64 ^ np.uint64(307))
        wv3 = 260.0 * _world_fbm_jit(H3, W3, ox30_m, oy30_m, 30.0, 1400.0, 2, s_u64 ^ np.uint64(613))
        joints3 = _world_joint_network_jit(H3, W3, ox30_m, oy30_m, 30.0, p.joint_spacing_m, wu3, wv3, s_u64)
    else:
        joints3 = np.zeros((0, 0), dtype=np.float64)

    empty_ex = np.zeros((0, 0), dtype=np.float64)

    # (B) Pass 1: Native-30m TVD Godunov Upwind Stratigraphic Scarp-Retreat PDE (strictly scaled by strata_amp!)
    if p.scarp_steps > 0 and p.scarp_rate > 0.0 and p.strata_amp > 0.05:
        n1 = max(1, (int(p.scarp_steps) + 1) // 2)
        h3 = _eikonal_strata_scarp_30_jit(
            h3, ox30_m, oy30_m, 30.0, float(p.strata_period_m), float(dip_x), float(dip_y),
            fold3, joints3, float(p.joint_amp), float(p.strata_amp), float(p.scarp_rate), n1,
            float(p.flat_deg), float(min(p.talus_slope, 0.64)), empty_ex, s_u64,
        )

    # (C) Native-30m Finite-Horizon Bounded BW + Jacobi SGT Dendritic Stream Incision
    acc_30_crop = None
    k3_base = np.clip(1.0 + 0.36 * _world_fbm_jit(H3, W3, ox30_m, oy30_m, 30.0, 220.0, 2, s_u64 ^ np.uint64(523)), 0.50, 1.65) * land3
    hard3 = None
    if p.strata_amp > 0.0:
        hard3 = _crust_resistance_3d_jit(
            h3, ox30_m, oy30_m, 30.0, float(p.strata_period_m), float(dip_x), float(dip_y),
            fold3, float(p.strata_amp), s_u64,
        )
    if p.sp_steps[2] > 0:
        if p.deconv_steps > 0:
            gy_w, gx_w = np.gradient(h3, 30.0)
            sl_w = np.degrees(np.arctan(np.hypot(gx_w, gy_w)))
            sheer_wall = 1.0 / (1.0 + np.exp(-(sl_w - 34.0) / 4.5))
            j_open = joints3 if (p.joint_amp > 0.0 and joints3.shape[0] == H3) else 0.0
            wall_prot = np.clip(1.0 - 0.72 * sheer_wall * (1.0 - 0.85 * j_open), 0.28, 1.0)
        else:
            wall_prot = 1.0
        # High-frequency native-30m multi-octave micro-seed: crystalline faceted rock ridges on alpine/fjord walls
        # (prevents parallel combed rills!), tighter 96m dendritic rills on plains/badlands!
        if fam_key in ("glacial", "fjords", "granite_domes", "volcanic_islands"):
            n_seed3 = _world_fbm_jit(H3, W3, ox30_m, oy30_m, 30.0, 175.0, 3, s_u64 ^ np.uint64(773))
            # Add sharp crystalline ridge/crag facets strictly on steep alpine rock walls (> 12 deg)
            rock_gate = _smoothstep_np(9.0, 20.0, sl3_deg) * land3
            crag = 1.0 - np.abs(_world_fbm_jit(H3, W3, ox30_m, oy30_m, 30.0, 190.0, 3, s_u64 ^ np.uint64(941)))
            crag = crag - ndimage.gaussian_filter(crag, sigma=4.0, mode="nearest")
            h3 = h3 + (0.28 * rock_gate * s_eff3 * sub_boost3) * crag
        else:
            n_seed3 = _world_fbm_jit(H3, W3, ox30_m, oy30_m, 30.0, 96.0, 2, s_u64 ^ np.uint64(773))
        h3 = h3 + (p.seed_rel * 0.54) * s_eff3 * sub_boost3 * act3 * wall_prot * n_seed3
        k3 = k3_base * wall_prot * sub_boost3
        if hard3 is not None:
            k3 = np.clip(k3 * (1.0 - 0.62 * hard3), 0.0, 2.8)
        if p.joint_amp > 0.0 and joints3.shape[0] == H3:
            k3 = np.clip(k3 * (1.0 + p.joint_amp * 1.55 * joints3), 0.0, 3.4)

        riv_thresh3 = (
            0.55 if fam_key in ("badlands", "plains", "shale_hills", "sandstone_hills", "basin_and_range", "volcanic_highlands")
            else 0.78
        )
        n_hops3 = 8 if int(p.sp_steps[2]) >= 6 else 9
        h3, acc_30_crop = _bounded_bw_world_steps_jit(
            h3, k3, act3, land3, 30.0,
            float(p.sp_k[2]), float(p.sp_m), float(riv_thresh3),
            int(p.sp_steps[2]), n_hops3, float(acc_caps[2]),
            0.0, float(p.talus_slope),
            ox30_c, oy30_c, int(seed * 97 + 3003), 37,
        )
        # Order-independent Jacobi momentum SGT transport (stride=3, bounded 20 steps << 64-px halo!)
        h3 = _sgt_world_jit(
            h3, k3, act3, 30.0, int(p.sgt_steps[2]),
            float(p.sgt_inertia), float(p.sgt_erode), float(p.sgt_deposit), float(p.sgt_capacity),
            ox30_c, oy30_c, 3, s_u64 ^ np.uint64(3097), True,
        )
    else:
        k3 = k3_base

    # (D) Native-30m Carbonate-Gated Cockpit Karst OR Glacial Arête-Cirque Sharpening
    if p.karst_amp > 0.0:
        karst_mask3 = (
            land3
            * _smoothstep_np(1.2, 4.0, sl3_deg)
            * _smoothstep_np(1.4, 6.5, loc_rms3)
        )
        h3 = _cockpit_karst_30_jit(h3, loc_rms3, karst_mask3, ox30_m, oy30_m, 30.0, float(p.karst_amp), s_u64)
    if p.arete_sharp > 0.0:
        h3 = _arete_cirque_30_jit(h3, land3, 30.0, float(p.arete_sharp), 5 if p.arete_sharp > 0.22 else 4)

    # (E) Pass 2: Local TVD Cliff-Rim & Caprock Polish (ZERO Gibbs halos!)
    if p.scarp_steps > 0 and p.scarp_rate > 0.0 and p.strata_amp > 0.05:
        n1 = max(1, (int(p.scarp_steps) + 1) // 2)
        n2 = int(p.scarp_steps) - n1
        if n2 > 0:
            h3 = _eikonal_strata_scarp_30_jit(
                h3, ox30_m, oy30_m, 30.0, float(p.strata_period_m), float(dip_x), float(dip_y),
                fold3, joints3, float(p.joint_amp), float(p.strata_amp), float(p.scarp_rate * 0.80), n2,
                float(p.flat_deg), float(min(p.talus_slope, 0.62)), empty_ex, s_u64,
            )
    if p.deconv_steps > 0:
        sh_w = 0.17 if fam_key in ("sandstone_pillars", "canyon") else 0.13
        tn_w = 0.12 if fam_key in ("sandstone_pillars", "canyon") else 0.09
        h3 = _cliff_rim_sharpen_30_jit(
            h3, 30.0, int(p.deconv_steps), empty_ex, shock_w=sh_w, tan_w=tn_w, slope_min_deg=10.5,
        )
    if p.caprock_sharp > 0.0:
        h3 = _caprock_shock_30_jit(h3, float(p.caprock_sharp), 2)

    # High-frequency 30-120 m geomorphological detail calibration with slope-ratio anti-bleed guard!
    res_bg = h3 - h_ref3
    res_bg = res_bg - ndimage.gaussian_filter(res_bg, sigma=10.0, mode="nearest")
    if p.sp_steps[2] > 0:
        res_lp = ndimage.gaussian_filter(res_bg, sigma=2.2, mode="nearest")
        res_hp = res_bg - res_lp
        cur_hp3 = np.sqrt(ndimage.gaussian_filter(res_hp * res_hp, sigma=4.5, mode="nearest") + 1e-4)
        s_loc3_guarded = np.minimum(loc_rms3, np.maximum(3.0, 0.90 * gmag3 * 240.0))
        s_eff3_cal = np.maximum(s_loc3_guarded, slope_c * gmag3_cap * 240.0)
        hp_coef = 0.48 if fam_key in ("glacial", "fjords", "granite_domes") else 0.56
        s_tgt_hp3 = hp_coef * (s_eff3_cal ** 0.78) * p.relief_gain
        # Strict flat-ground ceiling: flats (< flat_deg) NEVER get boosted > 0.75x!
        g3_max = 0.70 + 1.90 * act3
        g3 = np.clip(s_tgt_hp3 / np.maximum(cur_hp3, 0.06), 0.48, g3_max)
        res_bg = res_lp + res_hp * ndimage.gaussian_filter(g3, sigma=1.6, mode="nearest")
        if fam_key in ("glacial", "fjords", "granite_domes", "basin_and_range"):
            cliff_bleed3 = _smoothstep_np(14.0, 32.0, loc_rms3)
            meadow_damp3 = 1.0 - cliff_bleed3 * (1.0 - _smoothstep_np(2.8, 7.2, sl3_deg)) * 0.58
            res_bg = res_bg * meadow_damp3
    res_bg = land3 * res_bg

    # (F) Strictly Downward Monotonic River-Spline Valley & Tributary Carving (ZERO +lift walls/levees!)
    if has_rivers:
        h3_bg = h_ref3 + res_bg
        rcore3, rval3 = _rasterize_world_rivers_jit(H3, W3, ox30_m, oy30_m, 30.0, segs)
        riv_carve3 = _compute_river_valley_profile(
            rcore3, rval3, loc_rms3, land3, p.valley_profile, river_depth_mult,
        )
        # Modulate incision depth subtly by geological crust resistance & world fBm so gorge walls feel organic
        r_het = 0.14 * _world_fbm_jit(H3, W3, ox30_m, oy30_m, 30.0, 280.0, 2, s_u64 ^ np.uint64(4099))
        r_mod = np.clip(1.0 + r_het - (0.24 * hard3 if hard3 is not None else 0.0), 0.68, 1.24)
        riv_carve3 = riv_carve3 * r_mod
        # Smooth graded downward incision + final river-core ceiling lock
        h3_riv = h3_bg - riv_carve3
        h3_ceil = h_ref3 - 0.85 * riv_carve3
        h3_riv = np.minimum(h3_riv, (1.0 - rval3) * h3_riv + rval3 * h3_ceil)
        # Run 3 strictly downward local bounded-BW steps inside the valley/tributary corridor
        # to carve organic side gullies & rocky banks draining into the spline (creep=0 -> strictly <= h3_bg!)
        valley_zone = _smoothstep_np(0.002, 0.14, rval3) * land3
        k_riv = np.clip(k3 * valley_zone * (1.0 + 1.45 * rcore3), 0.0, 3.6)
        act_riv = np.maximum(act3 * valley_zone, 0.85 * land3 * rval3)
        k_riv_base = max(float(p.sp_k[2]), 0.14) * (0.55 if p.valley_profile == "flat" else 0.85)
        h3_riv, acc_riv = _bounded_bw_world_steps_jit(
            h3_riv, k_riv, act_riv, land3, 30.0,
            k_riv_base, float(p.sp_m), 0.70,
            3, 9, float(acc_caps[2]),
            0.0, float(p.talus_slope),
            ox30_c, oy30_c, int(seed * 97 + 6011), 41,
        )
        # Mild bank smoothness strictly clamped <= h3_bg so max(h_with_riv - h_no_riv) <= 0.00 m ALWAYS!
        if p.valley_profile == "flat":
            w_fl = 0.25 * rval3 * land3
            h3_riv = (1.0 - w_fl) * h3_riv + w_fl * ndimage.gaussian_filter(h3_riv, sigma=1.0, mode="nearest")
        h3_riv = np.minimum(h3_riv, h3_bg)
        # Do NOT re-multiply by `land3` (`res_bg` already includes `land3`; re-multiplying lifted coastal negatives!)
        res_c = np.minimum(h3_riv - h_ref3, res_bg)
        if acc_30_crop is not None:
            acc_30_crop = np.maximum(acc_30_crop, acc_riv)
    else:
        res_c = res_bg

    phys_res30 = res_c[64:320, 64:320].astype(np.float32)
    if not return_full:
        return None, phys_res30, None
    h_cal30 = (h_ref3[64:320, 64:320] + phys_res30).astype(np.float32)
    if acc_30_crop is not None:
        acc30 = acc_30_crop[64:320, 64:320].astype(np.float32)
    else:
        acc30 = np.repeat(np.repeat(acc_60 * 4.0, 2, axis=0), 2, axis=1)[128:384, 128:384].astype(np.float32)
    return h_cal30, phys_res30, acc30


def compute_physics_prior_30(
    s240: np.ndarray,
    family: str = "",
    world_origin_240: tuple[int, int] = (0, 0),
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Backwards-compatible 2-tuple wrapper returning `(h_phys30, acc30)`."""
    h_cal30, _, acc30 = compute_physics_prior_res_30(s240, family=family, world_origin_240=world_origin_240, seed=seed)
    return h_cal30, acc30


def extract_river_sdf_from_dem(
    h30: np.ndarray,
    acc_thresh: float = 75.0,
    width_px: float = 1.8,
) -> np.ndarray:
    """Extract a clean 1D river-corridor distance mask `exp(-(d/w)^2)` in [0, 1] from a 30 m heightfield.

    Used during training on bare-earth LiDAR (zero micro-height leak: strictly 1D channel distance!)
    and at inference when auto-extracting rivers from `h_phys30` without external vector maps.
    Masks out ocean (<= 0.5 m) and flat reservoirs/lakes (3x3 spread <= 0.05 m) so artificial
    straight lines never appear on flat water.
    """
    h64 = np.ascontiguousarray(h30, dtype=np.float64)
    _, acc = pf_d8_acc_jit(h64)
    loc_max = ndimage.maximum_filter(h64, size=3)
    loc_min = ndimage.minimum_filter(h64, size=3)
    ch = (acc >= float(acc_thresh)) & (h64 > 0.5) & ((loc_max - loc_min) > 0.05)
    if not ch.any():
        return np.zeros(h30.shape, dtype=np.float32)
    dist = ndimage.distance_transform_edt(~ch)
    w = max(float(width_px), 0.8)
    sdf = np.exp(-((dist / w) ** 2))
    return sdf.astype(np.float32)


def extract_river_dist_2ch(
    h30: np.ndarray,
    thresh_dense: float = 80.0,
    thresh_main: float = 180.0,
) -> np.ndarray:
    """Compute quantized 2-channel river distance fields `(2, H, W)` uint8 (`round(dist * 4).clip(0, 255)`)
    from ONE `pf_d8_acc_jit` call: ch 0 = dense drainage network (`acc >= 80`), ch 1 = main river trunks (`acc >= 180`).
    Sentinel `255` denotes no channel / far away -> `river_sdf = 0.0` on GPU (`0.02 ms/batch`!)."""
    h64 = np.ascontiguousarray(h30, dtype=np.float64)
    _, acc = pf_d8_acc_jit(h64)
    loc_max = ndimage.maximum_filter(h64, size=3)
    loc_min = ndimage.minimum_filter(h64, size=3)
    land_ok = (h64 > 0.5) & ((loc_max - loc_min) > 0.05)
    out = np.full((2, h64.shape[0], h64.shape[1]), 255, dtype=np.uint8)
    for ci, th in enumerate((float(thresh_dense), float(thresh_main))):
        ch = (acc >= th) & land_ok
        if ch.any():
            d = ndimage.distance_transform_edt(~ch)
            out[ci] = np.clip(np.rint(d * 4.0), 0.0, 255.0).astype(np.uint8)
    return out


def _prune_short_river_runs(mask: np.ndarray, min_run_px: int) -> np.ndarray:
    """Drop tiny disconnected channel fragments shorter than `min_run_px` pixels (8-connected)."""
    if min_run_px <= 1 or not mask.any():
        return mask
    lbl, n = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.int32))
    if n == 0:
        return mask
    counts = np.bincount(lbl.ravel())
    counts[0] = 0
    keep = counts >= int(min_run_px)
    return keep[lbl]


def extract_major_river_dist_2ch(
    h30: np.ndarray,
    thresh_dense: float = 1800.0,
    thresh_main: float = 3200.0,
    tpi_min: float = 1.2,
    min_run_px: int = 24,
) -> np.ndarray:
    """Compute sparse major-river-only quantized 2-channel distance fields `(2, H, W)` uint8
    (`round(dist * 4).clip(0, 255)`, sentinel `255` = none) matching artist/HydroRIVERS trunk density.
    Filters strictly to incised valleys (`valley_tpi >= tpi_min`), dry land (`h > 0.5`, non-flat),
    and continuous trunks (`>= min_run_px` pixels)."""
    h64 = np.ascontiguousarray(h30, dtype=np.float64)
    _, acc = pf_d8_acc_jit(h64)
    loc_max = ndimage.maximum_filter(h64, size=3)
    loc_min = ndimage.minimum_filter(h64, size=3)
    land_ok = (h64 > 0.5) & ((loc_max - loc_min) > 0.05)
    tpi = ndimage.gaussian_filter(h64, sigma=6.0, mode="nearest") - h64
    valley_ok = land_ok & (tpi >= float(tpi_min))
    out = np.full((2, h64.shape[0], h64.shape[1]), 255, dtype=np.uint8)
    for ci, th in enumerate((float(thresh_dense), float(thresh_main))):
        ch = _prune_short_river_runs((acc >= th) & valley_ok, int(min_run_px))
        if ch.any():
            d = ndimage.distance_transform_edt(~ch)
            out[ci] = np.clip(np.rint(d * 4.0), 0.0, 255.0).astype(np.uint8)
    return out


def extract_major_river_sdfs_from_s240(
    s240: np.ndarray,
    acc_thresh: float = 2500.0,
    core_w_px: float = 2.2,
    valley_w_px: float = 8.0,
    tpi_min: float = 0.8,
    min_run_px: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
    """Auto-extract sparse major-river `(core_sdf, valley_sdf)` in `[0, 1]` directly from coarse
    64x64 `s240` (upsampled to 512x512 @ 30 m and cropped to center 256x256, zero oracle leakage)."""
    s64 = np.asarray(s240, dtype=np.float64)
    h30_up = _upsample_2x_cubic(_upsample_2x_cubic(_upsample_2x_cubic(s64)))
    H, W = h30_up.shape
    sl_h = slice(H // 4, H - H // 4)
    sl_w = slice(W // 4, W - W // 4)
    _, acc = pf_d8_acc_jit(h30_up)
    loc_max = ndimage.maximum_filter(h30_up, size=3)
    loc_min = ndimage.minimum_filter(h30_up, size=3)
    land_ok = (h30_up > 0.5) & ((loc_max - loc_min) > 0.05)
    tpi = ndimage.gaussian_filter(h30_up, sigma=8.0, mode="nearest") - h30_up
    ch = _prune_short_river_runs((acc >= float(acc_thresh)) & land_ok & (tpi >= float(tpi_min)), int(min_run_px))
    out_shape = (sl_h.stop - sl_h.start, sl_w.stop - sl_w.start)
    if not ch.any():
        z = np.zeros(out_shape, dtype=np.float32)
        return z, z
    dist = ndimage.distance_transform_edt(~ch)[sl_h, sl_w]
    wc = max(float(core_w_px), 0.8)
    wv = max(float(valley_w_px), wc * 1.5)
    core_sdf = np.exp(-((dist / wc) ** 2)).astype(np.float32)
    valley_sdf = np.exp(-((dist / wv) ** 2)).astype(np.float32)
    return core_sdf, valley_sdf


def degrade_s240_np(s240: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Exact CPU mirror of `lv30_train.py`'s two-sided G2->30m coarse degradation (85% soft/attenuated, 15% mild chatter)
    in true elevation meters, so degraded rows compute `phys_res` strictly from `s240_b` (zero blur-oracle leak!)."""
    s = np.asarray(s240, dtype=np.float64)
    sm = float(s.mean())
    sc = s - sm
    if float(rng.random()) < 0.85:
        if float(rng.random()) < 0.55:
            sig = (0.26, 0.32, 0.38)[int(rng.integers(0, 3))]
            out = ndimage.gaussian_filter(sc, sigma=sig, mode="reflect")
        else:
            s_low = ndimage.gaussian_filter(sc, sigma=1.2, mode="reflect")
            g = 0.80 + 0.15 * float(rng.random())
            out = s_low + g * (sc - s_low)
    else:
        hp_s = sc - ndimage.gaussian_filter(sc, sigma=0.8, mode="reflect")
        rms_s = math.sqrt(max(float(np.mean(hp_s * hp_s)), 0.04))
        alpha = 0.03 + 0.06 * float(rng.random())
        eps = 0.01 + 0.02 * float(rng.random())
        out = sc + alpha * hp_s + eps * rms_s * rng.standard_normal(sc.shape)
    return (out + sm).astype(np.float32)


def warmup_jit(prior_mode: str = "v1") -> None:
    """Compile Numba JIT kernels once in the parent process BEFORE forking DataLoader workers!"""
    dummy_s240 = np.linspace(100.0, 400.0, 64, dtype=np.float32)[:, None] + np.linspace(0.0, 50.0, 64, dtype=np.float32)[None, :]
    if prior_mode == "v1":
        _, _, _ = compute_physics_prior_res_30(
            dummy_s240, family="canyon", world_origin_240=(0, 0), seed=1, return_full=False, prior_mode="v1",
        )
    else:
        dummy_riv = [{"points_world_m": np.array([[1000.0, 1000.0], [12000.0, 12000.0]]), "width_m": 120.0}]
        for fam in ("sandstone_pillars", "karst", "glacial", "badlands", "plains"):
            _, _, _ = compute_physics_prior_res_30(
                dummy_s240, family=fam, world_origin_240=(0, 0), seed=1, return_full=False,
                world_rivers=(dummy_riv if fam == "sandstone_pillars" else None), prior_mode="v4",
            )
        dummy_h30 = np.linspace(100.0, 400.0, 256, dtype=np.float32)[:, None] + np.linspace(0.0, 50.0, 256, dtype=np.float32)[None, :]
        _ = sample_crust_beds(dummy_h30, 0.0, 0.0, 30.0, family="sandstone_pillars", seed=1)
    dummy_h30 = np.linspace(100.0, 400.0, 256, dtype=np.float32)[:, None] + np.linspace(0.0, 50.0, 256, dtype=np.float32)[None, :]
    _ = extract_river_dist_2ch(dummy_h30)


def rasterize_river_splines(
    shape: tuple[int, int],
    polylines_px: list[np.ndarray],
    widths_px: list[float] | float = 2.0,
) -> np.ndarray:
    """Rasterize vector river splines (from World Builder, artist editor, or HydroRIVERS/OSM)
    into the exact same [0, 1] `river_sdf` conditioning channel expected by Hybrid `LevelUNet`!"""
    H, W = int(shape[0]), int(shape[1])
    if not polylines_px:
        return np.zeros((H, W), dtype=np.float32)
    sdf = np.zeros((H, W), dtype=np.float32)
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float32), np.arange(W, dtype=np.float32), indexing="ij")
    if isinstance(widths_px, (int, float)):
        w_list = [float(widths_px)] * len(polylines_px)
    else:
        w_list = [float(w) for w in widths_px]

    for pts, w_px in zip(polylines_px, w_list):
        pts = np.asarray(pts, dtype=np.float32)
        if len(pts) < 2:
            continue
        w_eff = max(float(w_px), 0.8)
        d2_min = np.full((H, W), 1e12, dtype=np.float32)
        for k in range(len(pts) - 1):
            ax, ay = float(pts[k, 0]), float(pts[k, 1])
            bx, by = float(pts[k + 1, 0]), float(pts[k + 1, 1])
            abx, aby = bx - ax, by - ay
            ab2 = max(abx * abx + aby * aby, 1e-6)
            t = np.clip(((xx - ax) * abx + (yy - ay) * aby) / ab2, 0.0, 1.0)
            dx = xx - (ax + t * abx)
            dy = yy - (ay + t * aby)
            d2_min = np.minimum(d2_min, dx * dx + dy * dy)
        sdf = np.maximum(sdf, np.exp(-d2_min / (w_eff * w_eff)))
    return sdf.astype(np.float32)


def selftest():
    import sys
    from pathlib import Path
    repo = Path(__file__).resolve().parents[1]
    fx = np.load(repo / "build/stage_f_fixtures/exam30_windows.npz", allow_pickle=True)
    # 1) Warm-up all Numba JIT kernels & benchmark warm steady-state speed
    warmup_jit()
    t0 = time.perf_counter()
    h_p, acc_p = compute_physics_prior_30(fx["s240_9"], family="plains", world_origin_240=(100, 200), seed=42)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    rsdf = extract_river_sdf_from_dem(fx["g30_9"], acc_thresh=75.0, width_px=1.8)
    dt_sdf = (time.perf_counter() - t1) * 1000.0
    assert h_p.shape == (256, 256) and np.isfinite(h_p).all()
    assert rsdf.shape == (256, 256) and 0.0 <= float(rsdf.min()) and float(rsdf.max()) <= 1.0
    print(f"OK speed: physics_prior={dt_ms:.1f} ms | river_sdf={dt_sdf:.1f} ms | river_cov={100*(rsdf>0.3).mean():.1f}%")

    # 2) Verify vector spline rasterizer + sparse major-river extractors
    spl = [np.array([[10.0, 20.0], [128.0, 140.0], [240.0, 210.0]], dtype=np.float32)]
    rspl = rasterize_river_splines((256, 256), spl, widths_px=2.2)
    assert rspl.shape == (256, 256) and float(rspl.max()) > 0.98
    mr_dist = extract_major_river_dist_2ch(fx["g30_14"])
    mr_core, mr_val = extract_major_river_sdfs_from_s240(fx["s240_14"])
    assert mr_dist.shape == (2, 256, 256) and mr_dist.dtype == np.uint8
    assert mr_core.shape == (256, 256) and mr_val.shape == (256, 256)
    print(
        f"OK rasterize_river_splines: max={rspl.max():.3f}, cov={100*(rspl>0.3).mean():.1f}% | "
        f"major_river_s240 cov={100*(mr_core>0.3).mean():.1f}%"
    )

    # 3) Infinite streaming tile-seam parity on overlapping 88x88 seam_s240 WITH a world river crossing the seam!
    seam = fx["seam_s240"]  # 88x88 -> two 64x64 tiles shifted by 24 coarse cells (64-px overlap at 30m!)
    cross_riv = [{"points_world_m": np.array([[4000.0, 6200.0], [10500.0, 8200.0], [17000.0, 9400.0]]), "width_m": 110.0}]
    tile_L, _, _ = compute_physics_prior_res_30(seam[:64, :64], family="canyon", world_origin_240=(0, 0), seed=42, world_rivers=cross_riv)
    tile_R, _, _ = compute_physics_prior_res_30(seam[:64, 24:88], family="canyon", world_origin_240=(24, 0), seed=42, world_rivers=cross_riv)
    # Overlap region is cols [192:256] of tile_L vs cols [0:64] of tile_R!
    ov_diff = np.abs(tile_L[:, 192:256] - tile_R[:, 0:64])
    # Tent-blended seam step across column 224 (center of overlap!)
    w_r = (np.arange(64, dtype=np.float64) + 0.5) / 64.0
    stitched = np.concatenate([
        tile_L[:, :192],
        tile_L[:, 192:256] * (1.0 - w_r[None, :]) + tile_R[:, 0:64] * w_r[None, :],
        tile_R[:, 64:],
    ], axis=1)
    seam_step = float(np.abs(stitched[:, 224] - stitched[:, 223]).mean())
    inner_step = float(np.abs(tile_L[:, 128] - tile_L[:, 127]).mean())
    assert ov_diff.mean() < 0.75, f"Cross-seam overlap MAE too high: {ov_diff.mean():.3f} m"
    print(
        f"OK infinite-tile overlap (with cross-seam river + caprock shock): raw_overlap_mae={ov_diff.mean():.2f} m | "
        f"tent_seam_step={seam_step:.2f} m vs interior_1px_step={inner_step:.2f} m (ratio={seam_step/max(inner_step,1e-4):.2f}x)"
    )

    # 4) Verify all 2026 geology families + strict downward river-carving monotonicity (max_lift <= 0.0 m even at coasts!)
    for fam in ("sandstone_pillars", "table_mountains", "karst", "glacial", "plains"):
        t_f = time.perf_counter()
        hf_no, _, _ = compute_physics_prior_res_30(fx["s240_0"], family=fam, world_origin_240=(10, 20), seed=7, prior_mode="v4")
        hf, rf, _ = compute_physics_prior_res_30(fx["s240_0"], family=fam, world_origin_240=(10, 20), seed=7, world_rivers=cross_riv, prior_mode="v4")
        dt_f = (time.perf_counter() - t_f) * 1000.0
        max_lift = float(np.max(hf - hf_no))
        assert hf.shape == (256, 256) and np.isfinite(hf).all() and np.isfinite(rf).all()
        assert max_lift <= 1e-6, f"River carving caused positive bank lift on {fam}: {max_lift:.6f} m"
        print(f"OK 2026 geology [{fam:18s}]: {dt_f:5.1f} ms | res_std={rf.std():.2f} m | max_lift={max_lift:.6f} m")

    # Coastal estuary check (0 < land3 < 1 transition around z ~ 0..3 m): verify exact max_lift <= 0.0 m!
    s240_coast = np.linspace(-4.0, 12.0, 64, dtype=np.float32)[None, :] + 1.5 * np.sin(np.linspace(0, 6.0, 64, dtype=np.float32))[:, None]
    coast_riv = [{"points_world_m": np.array([[0.0, 7680.0], [15360.0, 7680.0]]), "width_m": 120.0}]
    hc_no, _, _ = compute_physics_prior_res_30(s240_coast, family="plains", world_origin_240=(0, 0), seed=11, prior_mode="v4")
    hc_rv, _, _ = compute_physics_prior_res_30(s240_coast, family="plains", world_origin_240=(0, 0), seed=11, world_rivers=coast_riv, prior_mode="v4")
    coast_lift = float(np.max(hc_rv - hc_no))
    assert coast_lift <= 1e-6, f"Coastal estuary river carving lifted banks: {coast_lift:.6f} m"
    print(f"OK coastal estuary monotonicity: max_lift={coast_lift:.8f} m | max_carve={float(np.min(hc_rv - hc_no)):.2f} m")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
