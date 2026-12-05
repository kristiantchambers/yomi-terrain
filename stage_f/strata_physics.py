"""Tile-seamless 30 m, 7.5 m, 1.88 m & 0.47 m sedimentary mesa, monolith cliff, scree, and bench physics (`stage_f/strata_physics.py`).

Backed by the standalone multithreaded C++17 gameplay runtime (`runtime/native/yomi_rt_strata.h` ->
`build/runtime/libyomi_runtime.dylib`), with zero Numba JIT warmup (`0.00 s` cold startup) and exact
`0.00000000 m` tile-overlap seam parity across all 4 tiers (`HALO_30M = 28`, `HALO_75M = 28`, `HALO_WALK = 20`).
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Callable

_REPO = str(Path(__file__).resolve().parents[1])
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import numpy as np
from scipy import ndimage

from runtime.engine import load_runtime_lib, ptr_f32, ptr_f64, ptr_i64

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


def _gauss_kernel_1d(sigma: float, truncate: float = 3.0) -> np.ndarray:
    rad = max(1, int(math.floor(sigma * truncate + 0.5)))
    x = np.arange(-rad, rad + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / sigma) ** 2)
    k /= k.sum()
    return np.ascontiguousarray(k, dtype=np.float64)


_K_240_PLAT = _gauss_kernel_1d(6.0, 3.0)     # rad = 18 cells @ 240m
_K_240_CAN = _gauss_kernel_1d(6.6, 3.0)      # rad = 20 cells @ 240m
_K_240_CAP = _gauss_kernel_1d(1.1, 2.0)      # rad = 2 cells @ 240m
_K_30_SM = _gauss_kernel_1d(1.0, 3.0)        # rad = 3 px @ 30m
_K_30_REL = _gauss_kernel_1d(1.2, 2.5)       # rad = 3 px @ 30m
_K_30_LAP = _gauss_kernel_1d(2.5, 3.0)       # rad = 8 px @ 30m
_K_30_RIM_RAD = _gauss_kernel_1d(2.6, 2.3)   # rad = 6 px @ 30m


# ---- Thin C++17 Filter & Upsampling Wrappers ----

def _gauss_2d_cpp(a: np.ndarray, k: np.ndarray) -> np.ndarray:
    a_c = np.ascontiguousarray(a, dtype=np.float64)
    H, W = a_c.shape
    out = np.empty((H, W), dtype=np.float64)
    load_runtime_lib().yomi_rt_strata_gauss_2d(ptr_f64(a_c), ptr_f64(k), len(k), int(H), int(W), ptr_f64(out))
    return out


def _gauss_3_2d_cpp(a0: np.ndarray, a1: np.ndarray, k: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a0_c = np.ascontiguousarray(a0, dtype=np.float64)
    a1_c = np.ascontiguousarray(a1, dtype=np.float64)
    H, W = a0_c.shape
    o0 = np.empty((H, W), dtype=np.float64)
    o1 = np.empty((H, W), dtype=np.float64)
    o2 = np.empty((H, W), dtype=np.float64)
    load_runtime_lib().yomi_rt_strata_gauss_3_2d(
        ptr_f64(a0_c), ptr_f64(a1_c), ptr_f64(k), len(k), int(H), int(W),
        ptr_f64(o0), ptr_f64(o1), ptr_f64(o2),
    )
    return o0, o1, o2


def _max_filter_2d_cpp(a: np.ndarray, rad: int) -> np.ndarray:
    a_c = np.ascontiguousarray(a, dtype=np.float64)
    H, W = a_c.shape
    out = np.empty((H, W), dtype=np.float64)
    load_runtime_lib().yomi_rt_strata_max_filter_2d(ptr_f64(a_c), int(rad), int(H), int(W), ptr_f64(out))
    return out


def _disk_max_cpp(a: np.ndarray, rad: int) -> np.ndarray:
    a_c = np.ascontiguousarray(a, dtype=np.float64)
    H, W = a_c.shape
    out = np.empty((H, W), dtype=np.float64)
    load_runtime_lib().yomi_rt_strata_disk_max_2d(ptr_f64(a_c), int(rad), int(H), int(W), ptr_f64(out))
    return out


def _bilerp_2_240_cpp(
    f0: np.ndarray, f1: np.ndarray, ox_m: float, oz_m: float, dx_m: float, gx0: int, gz0: int, H: int, W: int,
) -> tuple[np.ndarray, np.ndarray]:
    f0_c = np.ascontiguousarray(f0, dtype=np.float64)
    f1_c = np.ascontiguousarray(f1, dtype=np.float64)
    H2, W2 = f0_c.shape
    o0 = np.empty((H, W), dtype=np.float64)
    o1 = np.empty((H, W), dtype=np.float64)
    load_runtime_lib().yomi_rt_strata_bilerp_2_240(
        ptr_f64(f0_c), ptr_f64(f1_c), int(H2), int(W2),
        float(ox_m), float(oz_m), float(dx_m), int(gx0), int(gz0), int(H), int(W),
        ptr_f64(o0), ptr_f64(o1),
    )
    return o0, o1


def _bilerp_6_240_cpp(
    f0: np.ndarray, f1: np.ndarray, f_wbr: np.ndarray, f_th: np.ndarray,
    f_zcap: np.ndarray, f_dcap: np.ndarray, f_ref: np.ndarray,
    ox_m: float, oz_m: float, dx_m: float, gx0: int, gz0: int, H: int, W: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    f0_c = np.ascontiguousarray(f0, dtype=np.float64)
    f1_c = np.ascontiguousarray(f1, dtype=np.float64)
    fw_c = np.ascontiguousarray(f_wbr, dtype=np.float64)
    ft_c = np.ascontiguousarray(f_th, dtype=np.float64)
    fz_c = np.ascontiguousarray(f_zcap, dtype=np.float64)
    fd_c = np.ascontiguousarray(f_dcap, dtype=np.float64)
    fr_c = np.ascontiguousarray(f_ref, dtype=np.float64)
    H2, W2 = f0_c.shape
    o0 = np.empty((H, W), dtype=np.float64)
    o1 = np.empty((H, W), dtype=np.float64)
    owb = np.empty((H, W), dtype=np.float64)
    oth = np.empty((H, W), dtype=np.float64)
    ozc = np.empty((H, W), dtype=np.float64)
    odc = np.empty((H, W), dtype=np.float64)
    load_runtime_lib().yomi_rt_strata_bilerp_6_240(
        ptr_f64(f0_c), ptr_f64(f1_c), ptr_f64(fw_c), ptr_f64(ft_c),
        ptr_f64(fz_c), ptr_f64(fd_c), ptr_f64(fr_c),
        int(H2), int(W2), float(ox_m), float(oz_m), float(dx_m), int(gx0), int(gz0), int(H), int(W),
        ptr_f64(o0), ptr_f64(o1), ptr_f64(owb), ptr_f64(oth), ptr_f64(ozc), ptr_f64(odc),
    )
    return o0, o1, owb, oth, ozc, odc


def _promontory_seed_240_cpp(s: np.ndarray, smin9: np.ndarray, rel9: np.ndarray) -> np.ndarray:
    H, W = s.shape
    w_seed = np.empty((H, W), dtype=np.float64)
    load_runtime_lib().yomi_rt_strata_promontory_seed_240(
        ptr_f64(s), ptr_f64(smin9), ptr_f64(rel9), int(H), int(W), ptr_f64(w_seed),
    )
    return w_seed


def plateau_weight_240(s240: np.ndarray, rel_lo_m: float = 185.0, rel_hi_m: float = 275.0) -> np.ndarray:
    """Regional 240 m dissected-plateau indicator in [0, 1]."""
    s = np.ascontiguousarray(s240, dtype=np.float64)
    gy, gx = np.gradient(s, 240.0)
    sl_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    smax9 = _max_filter_2d_cpp(s, 4)
    smin9 = np.ascontiguousarray(-_max_filter_2d_cpp(-s, 4), dtype=np.float64)
    rel9 = np.ascontiguousarray(np.maximum(smax9 - smin9, 1.0), dtype=np.float64)
    smax11 = _max_filter_2d_cpp(s, 5)
    smin11 = -_max_filter_2d_cpp(-s, 5)
    relief = smax11 - smin11
    not_alpine_gorge = (1.0 - _smoothstep(relief, 1950.0, 2450.0)) * (1.0 - _smoothstep(smax11, 2980.0, 3220.0))
    w_flat = 1.0 - _smoothstep(sl_deg, 4.2, 9.8)
    w_incised = _smoothstep(relief, rel_lo_m, rel_hi_m) * not_alpine_gorge
    rel_pos = (s - smin11) / np.maximum(relief, 1.0)
    w_upper = _smoothstep(rel_pos, 0.38, 0.68)
    w_prom = _promontory_seed_240_cpp(s, smin9, rel9)
    seed_w = np.maximum(w_flat * w_upper, 0.90 * w_prom) * w_incised
    den = _gauss_2d_cpp(seed_w, _K_240_PLAT)
    rel7 = _max_filter_2d_cpp(s, 3) + _max_filter_2d_cpp(-s, 3)
    return (_smoothstep(den, 0.012, 0.055) * w_incised * _smoothstep(rel7, 185.0, 265.0)).astype(np.float64)


def bilateral_caprock_240(s240: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(z_cap240, d_cap240, w_tier240)` on `s240`."""
    lib = load_runtime_lib()
    s_c = np.ascontiguousarray(s240, dtype=np.float64)
    H, W = s_c.shape
    smax3 = _max_filter_2d_cpp(s_c, 1)
    smax5 = _max_filter_2d_cpp(s_c, 2)
    smax9 = _max_filter_2d_cpp(s_c, 4)
    smin9 = np.ascontiguousarray(-_max_filter_2d_cpp(-s_c, 4), dtype=np.float64)
    rel9 = np.ascontiguousarray(np.maximum(smax9 - smin9, 1.0), dtype=np.float64)
    gy, gx = np.gradient(s_c, 240.0)
    slp_deg = np.degrees(np.arctan(np.hypot(gx, gy)))

    w_seed = _promontory_seed_240_cpp(s_c, smin9, rel9)
    w_rim = _smoothstep(slp_deg, 4.8, 15.0)
    s_ref = np.ascontiguousarray((1.0 - 0.92 * w_rim) * s_c + (0.92 * w_rim) * smax3, dtype=np.float64)

    z_cap = np.empty((H, W), dtype=np.float64)
    den = np.empty((H, W), dtype=np.float64)
    lib.yomi_rt_strata_bilateral_caprock_240(
        ptr_f64(s_c), ptr_f64(w_seed), ptr_f64(s_ref), ptr_f64(smax3), ptr_f64(smax5),
        ptr_f64(smin9), ptr_f64(rel9), int(H), int(W), ptr_f64(z_cap), ptr_f64(den),
    )
    lib.yomi_rt_strata_tukey_240(ptr_f64(z_cap), int(H), int(W), 6, 48.0)
    z_sm = _gauss_2d_cpp(z_cap, _K_240_CAP)
    gyz, gxz = np.gradient(z_cap, 240.0)
    sl_z = np.degrees(np.arctan(np.hypot(gxz, gyz)))
    z_cap = np.ascontiguousarray(z_cap + (1.0 - _smoothstep(sl_z, 7.0, 15.0)) * (z_sm - z_cap), dtype=np.float64)

    w_tier_ok = _gauss_2d_cpp(np.ascontiguousarray(_smoothstep(den, 0.055, 0.26), dtype=np.float64), _K_240_CAP)
    d_cap = np.ascontiguousarray(np.clip(0.30 * _gauss_2d_cpp(rel9, _K_240_CAP), 58.0, 84.0), dtype=np.float64)
    return z_cap, d_cap, w_tier_ok


def _canyon_gate_only_240(s240: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Fast `240 m` sedimentary canyon/plateau gate for `1.875 m` & `0.47 m` walk tiles."""
    s = np.ascontiguousarray(s240, dtype=np.float64)
    gy, gx = np.gradient(s, 240.0)
    sl_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    smax9 = _max_filter_2d_cpp(s, 4)
    smin9 = np.ascontiguousarray(-_max_filter_2d_cpp(-s, 4), dtype=np.float64)
    rel9 = np.ascontiguousarray(np.maximum(smax9 - smin9, 1.0), dtype=np.float64)
    smax11 = _max_filter_2d_cpp(s, 5)
    smin11 = -_max_filter_2d_cpp(-s, 5)
    relief = smax11 - smin11

    not_alpine_gorge = (1.0 - _smoothstep(relief, 1950.0, 2450.0)) * (1.0 - _smoothstep(smax11, 2980.0, 3220.0))
    smax5 = _max_filter_2d_cpp(s, 2)
    rel5 = smax5 + _max_filter_2d_cpp(-s, 2)
    rel7 = _max_filter_2d_cpp(s, 3) + _max_filter_2d_cpp(-s, 3)

    rel_pos = (s - smin11) / np.maximum(relief, 1.0)
    w_flat_plat = 1.0 - _smoothstep(sl_deg, 3.0, 6.5)
    w_upper_plat = _smoothstep(rel_pos, 0.45, 0.72)
    inc_plat = _smoothstep(relief, 165.0, 250.0) * not_alpine_gorge
    den_plat = _gauss_2d_cpp(np.ascontiguousarray(w_flat_plat * inc_plat * w_upper_plat, dtype=np.float64), _K_240_PLAT)
    w_plat240 = _smoothstep(den_plat, 0.015, 0.065) * inc_plat * _smoothstep(rel7, 185.0, 265.0)

    w_seed = _promontory_seed_240_cpp(s, smin9, rel9)
    w_flat_can = 1.0 - _smoothstep(sl_deg, 5.0, 11.5)
    w_upper_can = _smoothstep(rel_pos, 0.36, 0.66)
    seed_can_base = np.maximum(w_flat_can * w_upper_can, 0.85 * w_seed)
    inc_can = _smoothstep(relief, 185.0, 275.0) * not_alpine_gorge
    den_can = _gauss_2d_cpp(np.ascontiguousarray(seed_can_base * inc_can, dtype=np.float64), _K_240_CAN)
    w_can240 = _smoothstep(den_can, 0.008, 0.040) * _smoothstep(rel5, 190.0, 275.0) * not_alpine_gorge

    if float(w_can240[22:-22, 22:-22].max()) <= 1e-5 and float(w_plat240[22:-22, 22:-22].max()) <= 1e-5:
        return None
    return np.ascontiguousarray(w_can240), np.ascontiguousarray(w_plat240)


def _prepare_all_240(
    s240: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Single-pass fused `240 m` gate + multi-tier caprock + VOF promontory bridge solver."""
    lib = load_runtime_lib()
    s = np.ascontiguousarray(s240, dtype=np.float64)
    H, W = s.shape
    gy, gx = np.gradient(s, 240.0)
    sl_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    smax3 = _max_filter_2d_cpp(s, 1)
    smax9 = _max_filter_2d_cpp(s, 4)
    smin9 = np.ascontiguousarray(-_max_filter_2d_cpp(-s, 4), dtype=np.float64)
    rel9 = np.ascontiguousarray(np.maximum(smax9 - smin9, 1.0), dtype=np.float64)
    smax11 = _max_filter_2d_cpp(s, 5)
    smin11 = -_max_filter_2d_cpp(-s, 5)
    relief = smax11 - smin11

    not_alpine_gorge = (1.0 - _smoothstep(relief, 1950.0, 2450.0)) * (1.0 - _smoothstep(smax11, 2980.0, 3220.0))
    smax5 = _max_filter_2d_cpp(s, 2)
    rel5 = smax5 + _max_filter_2d_cpp(-s, 2)
    rel7 = _max_filter_2d_cpp(s, 3) + _max_filter_2d_cpp(-s, 3)

    rel_pos = (s - smin11) / np.maximum(relief, 1.0)
    w_flat_plat = 1.0 - _smoothstep(sl_deg, 3.0, 6.5)
    w_upper_plat = _smoothstep(rel_pos, 0.45, 0.72)
    inc_plat = _smoothstep(relief, 165.0, 250.0) * not_alpine_gorge
    den_plat = _gauss_2d_cpp(np.ascontiguousarray(w_flat_plat * inc_plat * w_upper_plat, dtype=np.float64), _K_240_PLAT)
    w_plat240 = _smoothstep(den_plat, 0.015, 0.065) * inc_plat * _smoothstep(rel7, 185.0, 265.0)

    w_seed = _promontory_seed_240_cpp(s, smin9, rel9)
    w_flat_can = 1.0 - _smoothstep(sl_deg, 5.0, 11.5)
    w_upper_can = _smoothstep(rel_pos, 0.36, 0.66)
    seed_can_base = np.maximum(w_flat_can * w_upper_can, 0.85 * w_seed)
    inc_can = _smoothstep(relief, 185.0, 275.0) * not_alpine_gorge
    den_can = _gauss_2d_cpp(np.ascontiguousarray(seed_can_base * inc_can, dtype=np.float64), _K_240_CAN)
    w_can240 = _smoothstep(den_can, 0.008, 0.040) * _smoothstep(rel5, 190.0, 275.0) * not_alpine_gorge

    if float(w_can240[24:-24, 24:-24].max()) <= 1e-5 and float(w_plat240[24:-24, 24:-24].max()) <= 1e-5:
        return None

    w_rim = _smoothstep(sl_deg, 4.8, 15.0)
    s_ref = np.ascontiguousarray((1.0 - 0.92 * w_rim) * s + (0.92 * w_rim) * smax3, dtype=np.float64)
    z_cap = np.empty((H, W), dtype=np.float64)
    den = np.empty((H, W), dtype=np.float64)
    lib.yomi_rt_strata_bilateral_caprock_240(
        ptr_f64(s), ptr_f64(w_seed), ptr_f64(s_ref), ptr_f64(smax3), ptr_f64(smax5),
        ptr_f64(smin9), ptr_f64(rel9), int(H), int(W), ptr_f64(z_cap), ptr_f64(den),
    )
    lib.yomi_rt_strata_tukey_240(ptr_f64(z_cap), int(H), int(W), 6, 48.0)
    z_sm = _gauss_2d_cpp(z_cap, _K_240_CAP)
    gyz, gxz = np.gradient(z_cap, 240.0)
    sl_z = np.degrees(np.arctan(np.hypot(gxz, gyz)))
    z_cap = np.ascontiguousarray(z_cap + (1.0 - _smoothstep(sl_z, 7.0, 15.0)) * (z_sm - z_cap), dtype=np.float64)

    w_tier_ok = _gauss_2d_cpp(np.ascontiguousarray(_smoothstep(den, 0.055, 0.26), dtype=np.float64), _K_240_CAP)
    d_cap = np.ascontiguousarray(np.clip(0.30 * _gauss_2d_cpp(rel9, _K_240_CAP), 58.0, 84.0), dtype=np.float64)
    wp240_comb = np.ascontiguousarray(w_plat240 * np.clip(w_tier_ok, 0.0, 1.0), dtype=np.float64)

    w_br_raw = np.empty((H, W), dtype=np.float64)
    th_raw = np.empty((H, W), dtype=np.float64)
    lib.yomi_rt_strata_vof_bridge_240(
        ptr_f64(s), ptr_f64(z_cap), ptr_f64(smin9), ptr_f64(den), ptr_f64(smax5),
        int(H), int(W), ptr_f64(w_br_raw), ptr_f64(th_raw),
    )
    w_br240 = np.ascontiguousarray(_gauss_2d_cpp(np.ascontiguousarray(w_br_raw * not_alpine_gorge), _K_240_CAP), dtype=np.float64)
    th240 = np.ascontiguousarray(_gauss_2d_cpp(th_raw, _K_240_CAP), dtype=np.float64)
    w_dil240 = (s - smin9) / rel9 < 0.56
    f_ref240 = np.ascontiguousarray(np.where((w_br_raw > 0.05) & w_dil240, smax5, smax3), dtype=np.float64)
    return np.ascontiguousarray(w_can240), wp240_comb, w_br240, th240, z_cap, d_cap, f_ref240


def _build_caprock_monolith_lut(n_lut: int = 4096, u_max: float = 2.5) -> tuple[np.ndarray, float, float]:
    """Precompute strictly monotonic 1D Caprock S-curve `Phi(u)` on `[0, u_max]`."""
    s = np.linspace(0.0, u_max, n_lut)
    ds = float(s[1] - s[0])
    w_base = 1.0 / (1.0 + np.exp((s - 0.415) / 0.015))
    w_over = 1.0 / (1.0 + np.exp(-(s - 1.05) / 0.04))
    base_d = 1.0 * w_base + (0.030 * (1.0 - w_over) + 0.048 * w_over) * (1.0 - w_base)
    bell = np.exp(-0.5 * ((s - 0.435) / 0.034) ** 2) * _smoothstep(s, 0.33, 0.365)

    base_int = np.cumsum(base_d) * ds
    base_int -= base_int[0]
    bell_int = np.cumsum(bell) * ds
    bell_int -= bell_int[0]
    idx1 = int(round(0.98 / ds))
    k_bell = (0.985 - base_int[idx1]) / max(bell_int[idx1], 1e-8)
    phi = base_int + k_bell * bell_int
    mask_lo = s <= 0.33
    if mask_lo.any():
        last_lo = int(np.nonzero(mask_lo)[0][-1])
        shift = phi[last_lo] - s[last_lo]
        phi = np.where(mask_lo, s, phi - shift)
    return np.ascontiguousarray(phi, dtype=np.float64), ds, u_max


_CAP_PHI, _CAP_DS, _CAP_UMAX = _build_caprock_monolith_lut()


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
    """Stateless, world-coordinate continuous 30 m, 7.5 m, 1.88 m & 0.47 m sedimentary mesa, monolith, scree, and bench solver."""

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

        n_blut = 2048
        bench_specs = (
            (0, 480.0, 9, 0.84, 13.5, 22.5),
            (1, 720.0, 13, 0.80, 13.5, 21.5),
            (2, 300.0, 9, 0.42, 9.5, 15.0),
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

        dx = 30.0
        shock_diff = self.shock_diff_ratio * vmax * dx
        dt_hyp = 0.35 * dx / vmax
        dt_par = 0.18 * dx * dx / max(shock_diff, 1e-6)
        self._n_steps = max(2, int(math.ceil(self.retreat_m / min(dt_hyp, dt_par))))
        reach_30_px = 12 + 4 * self._n_steps
        reach_75_px = 12 + 1 + 11 + 4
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
        omz = 1.0 - fz
        omx = 1.0 - fx

        def bilerp(grid: np.ndarray) -> np.ndarray:
            r0_g = grid[lz]
            r1_g = grid[lz + 1]
            return np.ascontiguousarray(omz * (omx * r0_g[:, lx] + fx * r0_g[:, lx + 1]) + fz * (omx * r1_g[:, lx] + fx * r1_g[:, lx + 1]))

        wr0 = bilerp(g_r0)
        wr1 = bilerp(g_r1)
        wr2 = bilerp(g_r2)
        w_raw = wr0 + wr1 + wr2
        w_geo = _smoothstep(w_raw, 0.55, 0.90)
        if float(w_geo.max()) <= 1e-5:
            return None
        w_plat_geo = _smoothstep(bilerp(g_pl), 0.55, 0.90)
        tan_dip = np.ascontiguousarray(np.where(w_raw > 1e-6, bilerp(g_dp) / np.maximum(w_raw, 1e-6), 0.0))
        return wr0, wr1, wr2, np.ascontiguousarray(w_geo), np.ascontiguousarray(w_plat_geo), tan_dip

    def _sample_geo_fields(self, ox_m: float, oz_m: float, dx_m: float, H: int, W: int):
        if self.ws is None:
            return self._sample_standalone_geo(ox_m, oz_m, dx_m, H, W)
        ws = self.ws
        vz = np.clip((oz_m + (np.arange(H, dtype=np.float64) + 0.5) * dx_m) / ws.cell7_m - 0.5 - ws.orig_z, 0.0, ws.H7 - 1.0)
        vx = np.clip((ox_m + (np.arange(W, dtype=np.float64) + 0.5) * dx_m) / ws.cell7_m - 0.5 - ws.orig_x, 0.0, ws.W7 - 1.0)
        z0 = np.minimum(np.floor(vz).astype(np.int64), ws.H7 - 2)
        x0 = np.minimum(np.floor(vx).astype(np.int64), ws.W7 - 2)

        cz_a, cz_b = int(z0.min()), int(z0.max()) + 2
        cx_a, cx_b = int(x0.min()), int(x0.max()) + 2
        pza = max(0, cz_a - 1)
        pzb = min(ws.H7, cz_b + 1)
        pxa = max(0, cx_a - 1)
        pxb = min(ws.W7, cx_b + 1)
        rk_pad = np.rint(ws.geo_cells[0, pza:pzb, pxa:pxb]).astype(np.int64)
        lf_pad = np.rint(ws.geo_cells[1, pza:pzb, pxa:pxb]).astype(np.int64)
        excl_pad = np.where((lf_pad >= 0) & (lf_pad < len(self._lf_excl)), self._lf_excl[np.clip(lf_pad, 0, len(self._lf_excl) - 1)], False)
        near_excl_pad = ndimage.maximum_filter(excl_pad, size=3, mode="nearest") if excl_pad.any() else excl_pad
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

        r0_c = np.ascontiguousarray(r0_m, dtype=np.float64)
        r1_c = np.ascontiguousarray(r1_m, dtype=np.float64)
        r2_c = np.ascontiguousarray(r2_m, dtype=np.float64)
        pl_c = np.ascontiguousarray(plat_any, dtype=np.float64)
        dp_c = np.ascontiguousarray(dip_sub, dtype=np.float64)
        lz_c = np.ascontiguousarray(z0 - cz_a, dtype=np.int64)
        lx_c = np.ascontiguousarray(x0 - cx_a, dtype=np.int64)
        fz_c = np.ascontiguousarray(vz - z0, dtype=np.float64)
        fx_c = np.ascontiguousarray(vx - x0, dtype=np.float64)

        wr0 = np.empty((H, W), dtype=np.float64)
        wr1 = np.empty((H, W), dtype=np.float64)
        wr2 = np.empty((H, W), dtype=np.float64)
        w_geo = np.empty((H, W), dtype=np.float64)
        w_plat_geo = np.empty((H, W), dtype=np.float64)
        tan_dip = np.empty((H, W), dtype=np.float64)
        load_runtime_lib().yomi_rt_strata_bilerp_geo_5(
            ptr_f64(r0_c), ptr_f64(r1_c), ptr_f64(r2_c), ptr_f64(pl_c), ptr_f64(dp_c),
            int(r0_c.shape[1]), ptr_i64(lz_c), ptr_i64(lx_c), ptr_f64(fz_c), ptr_f64(fx_c),
            int(H), int(W),
            ptr_f64(wr0), ptr_f64(wr1), ptr_f64(wr2), ptr_f64(w_geo), ptr_f64(w_plat_geo), ptr_f64(tan_dip),
        )
        if float(w_geo.max()) <= 1e-5:
            return None
        return wr0, wr1, wr2, w_geo, w_plat_geo, tan_dip

    def has_sedimentary_in_box(self, ox_m: float, oz_m: float, dx_m: float, H: int, W: int) -> bool:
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
        """Apply multi-tier caprock-horizon reconstruction + phase-inversion-safe ENO2 strata retreat at 30 m via C++17."""
        H, W = h30_pad.shape
        ox_m, oz_m = ix30_pad * 30.0, iy30_pad * 30.0
        geo = self._sample_geo_fields(ox_m, oz_m, 30.0, H, W)
        if geo is None:
            return h30_pad
        wr0, wr1, wr2, w_geo, w_plat_geo, tan_dip = geo

        gx0 = int(math.floor(ox_m / 240.0)) - 28
        gz0 = int(math.floor(oz_m / 240.0)) - 28
        gx1 = int(math.floor((ox_m + W * 30.0) / 240.0)) + 29
        gz1 = int(math.floor((oz_m + H * 30.0) / 240.0)) + 29
        s240 = self._sample_240(gx0, gz0, gx1 - gx0, gz1 - gz0).astype(np.float64)
        prep240 = _prepare_all_240(s240)
        if prep240 is None:
            return h30_pad
        w_can240, wp240_comb, w_br240, th240, z_cap240, d_cap240, smax3_240 = prep240
        g_can30, wp30_r, w_br30, th30, z_cap30, d_cap30 = _bilerp_6_240_cpp(
            w_can240, wp240_comb, w_br240, th240, z_cap240, d_cap240, smax3_240,
            ox_m, oz_m, 30.0, gx0, gz0, H, W,
        )
        w_plat30 = w_plat_geo * np.clip(wp30_r, 0.0, 1.0)
        w_can30 = np.ascontiguousarray(w_geo * np.clip(g_can30, 0.0, 1.0), dtype=np.float64)
        if float(w_can30.max()) <= 1e-5 and float(w_plat30.max()) <= 1e-5:
            return h30_pad

        lib = load_runtime_lib()
        h64 = np.ascontiguousarray(h30_pad, dtype=np.float64)
        h_sm = _gauss_2d_cpp(h64, _K_30_SM)
        rel_raw = _max_filter_2d_cpp(h_sm, 5) + _max_filter_2d_cpp(-h_sm, 5)
        rel = _gauss_2d_cpp(rel_raw, _K_30_REL)
        g_rel = np.ascontiguousarray(_smoothstep(rel, self.rel_lo_m, self.rel_hi_m), dtype=np.float64)
        if float((w_can30 * g_rel).max()) <= 1e-5 and float((w_plat30 * g_rel).max()) <= 1e-5:
            return h30_pad

        w_cap_protect = np.zeros_like(h64)
        h_work = h64.copy()
        if self.caprock_enabled and float(w_plat30.max()) > 1e-4:
            h_max5 = _max_filter_2d_cpp(h_sm, 2)
            u30_raw = np.ascontiguousarray((h_sm - (z_cap30 - d_cap30)) / d_cap30, dtype=np.float64)
            below_rim30 = np.ascontiguousarray(1.0 - _smoothstep(u30_raw, 0.25, 0.55), dtype=np.float64)
            if float(w_br30.max()) > 1e-3:
                h_dmax30 = _disk_max_cpp(h64, 2)
                br_g30, mu30, m2_30 = _gauss_3_2d_cpp(below_rim30, h_sm, _K_30_RIM_RAD)
                u30 = np.empty_like(u30_raw)
                w_vof30 = np.empty_like(u30_raw)
                lib.yomi_rt_strata_vof_blend_u(
                    ptr_f64(h64), ptr_f64(h_dmax30), ptr_f64(u30_raw), ptr_f64(z_cap30),
                    ptr_f64(w_br30), ptr_f64(th30), ptr_f64(mu30), ptr_f64(m2_30),
                    int(H), int(W), 2, ptr_f64(u30), ptr_f64(w_vof30),
                )
                w_rim_prox30 = np.maximum(_smoothstep(br_g30, 0.025, 0.19), w_vof30)
            else:
                u30 = u30_raw
                w_vof30 = np.zeros_like(u30_raw)
                w_rim_prox30 = _smoothstep(_gauss_2d_cpp(below_rim30, _K_30_RIM_RAD), 0.025, 0.19)
            w_crest = 1.0 - _smoothstep(h_max5 - h_sm, 6.0, 22.0)
            w_deck = _smoothstep(u30, 0.36, 0.60) * np.maximum(np.maximum(_smoothstep(u30, 0.66, 0.86), w_crest), w_vof30)
            w_same_tier30 = 1.0 - _smoothstep(h64 - z_cap30, 58.0, 82.0)
            w_over = _smoothstep(h_sm - z_cap30, 6.0, 24.0) * w_same_tier30
            gy30, gx30 = np.gradient(h_sm, 30.0)
            sl30_deg = np.degrees(np.arctan(np.hypot(gx30, gy30)))
            target30 = z_cap30 + 0.03 * np.clip(h64 - z_cap30, 0.0, 22.0) * (1.0 - 0.90 * w_vof30)
            w_sl_ok = np.where(target30 > h64, 1.0 - 0.65 * (1.0 - 0.85 * w_vof30) * _smoothstep(sl30_deg, 38.0, 52.0), 1.0)
            w_snap = w_plat30 * w_rim_prox30 * g_rel * w_same_tier30 * np.maximum(w_deck * w_sl_ok, w_over)
            h_work = np.ascontiguousarray(h64 + (0.88 + 0.10 * w_vof30) * w_snap * (target30 - h64), dtype=np.float64)
            mask_top30 = np.ascontiguousarray(w_plat30 * w_rim_prox30 * _smoothstep(u30, 0.46, 0.70), dtype=np.float64)
            lib.yomi_rt_strata_tukey_tabletop(ptr_f64(h_work), ptr_f64(mask_top30), int(H), int(W), 1, 6.0)
            w_cap_protect = np.ascontiguousarray(np.clip(w_plat30 * _smoothstep(u30, 0.02, 0.32), 0.0, 1.0), dtype=np.float64)

        if self.retreat_m <= 1e-5:
            return h_work.astype(np.float32)

        lap_macro = np.ascontiguousarray(h_sm - _gauss_2d_cpp(h_sm, _K_30_LAP), dtype=np.float64)
        lib.yomi_rt_strata_30m_ssprk2(
            ptr_f64(h_work),
            ptr_f64(w_can30), ptr_f64(g_rel), ptr_f64(lap_macro), ptr_f64(w_cap_protect), ptr_f64(tan_dip),
            ptr_f64(wr0), ptr_f64(wr1), ptr_f64(wr2),
            ptr_f64(self._luts[0]), ptr_f64(self._luts[1]), ptr_f64(self._luts[2]), len(self._luts[0]),
            float(self._cycs[0]), float(self._cycs[1]), float(self._cycs[2]),
            int(H), int(W), float(ox_m), float(oz_m), float(self._orig_x_m), float(self._orig_z_m),
            float(self.retreat_m), float(self.min_sl_deg), float(self.full_sl_deg),
            float(self.cap_lo_deg), float(self.cap_hi_deg),
            float(self.shock_lap_thr), float(self.shock_diff_ratio), int(self._n_steps),
        )
        return h_work.astype(np.float32)

    def apply_75m_stepped_beds_padded(self, h75_pad: np.ndarray, ix75_pad: int, iy75_pad: int) -> np.ndarray:
        """Apply full 3-zone 7.5 m sedimentary physics (`HALO_75M = 28`) via multithreaded C++17."""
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
        g_can, wp_r, w_br75, th75, z_cap, d_cap = _bilerp_6_240_cpp(
            w_can240, wp240_comb, w_br240, th240, z_cap240, d_cap240, smax3_240,
            ox_m, oz_m, dx, gx0, gz0, H, W,
        )
        g_sed = np.ascontiguousarray(w_geo * np.clip(g_can, 0.0, 1.0), dtype=np.float64)
        w_plat = np.ascontiguousarray(w_plat_geo * np.clip(wp_r, 0.0, 1.0), dtype=np.float64)
        if float(g_sed.max()) <= 1e-4 and float(w_plat.max()) <= 1e-4:
            return h75_pad

        h_in = np.ascontiguousarray(h75_pad, dtype=np.float64)
        out_f32 = np.empty((H, W), dtype=np.float32)
        load_runtime_lib().yomi_rt_strata_75m(
            ptr_f64(h_in),
            ptr_f64(g_sed), ptr_f64(w_plat), ptr_f64(w_br75), ptr_f64(th75),
            ptr_f64(z_cap), ptr_f64(d_cap), ptr_f64(tan_dip),
            ptr_f64(wr0), ptr_f64(wr1), ptr_f64(wr2),
            ptr_f64(_CAP_PHI), len(_CAP_PHI), float(_CAP_DS), float(_CAP_UMAX),
            ptr_f64(self._bench_luts[0]), ptr_f64(self._bench_luts[1]), ptr_f64(self._bench_luts[2]), len(self._bench_luts[0]),
            float(self._bench_cycs[0]), float(self._bench_cycs[1]), float(self._bench_cycs[2]),
            int(H), int(W), float(ox_m), float(oz_m), float(self._orig_x_m), float(self._orig_z_m),
            1 if self.caprock_enabled else 0, float(self.stepped_75m_strength),
            ptr_f32(out_f32),
        )
        return out_f32

    def apply_walk_strata_padded(self, h_walk_pad: np.ndarray, ix_pad: int, iy_pad: int, dx_m: float) -> np.ndarray:
        """Apply two-phase walk-scale (`1.875 m` & `0.46875 m`, `HALO_WALK = 20`) sedimentary process solver via C++17."""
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
        g_can, wp_r = _bilerp_2_240_cpp(w_can240, w_plat240, ox_m, oz_m, dx_m, gx0, gz0, H, W)
        g_sed = np.ascontiguousarray(
            np.maximum(w_geo * np.clip(g_can, 0.0, 1.0), w_plat_geo * np.clip(wp_r, 0.0, 1.0)),
            dtype=np.float64,
        )
        if float(g_sed.max()) <= 1e-4:
            return h_walk_pad

        h_in = np.ascontiguousarray(h_walk_pad, dtype=np.float64)
        out_f32 = np.empty((H, W), dtype=np.float32)
        load_runtime_lib().yomi_rt_strata_walk(
            ptr_f64(h_in),
            ptr_f64(g_sed), ptr_f64(tan_dip),
            ptr_f64(wr0), ptr_f64(wr1), ptr_f64(wr2),
            int(H), int(W), float(ox_m), float(oz_m), float(self._orig_x_m), float(self._orig_z_m), float(dx_m),
            ptr_f32(out_f32),
        )
        return out_f32


def _selftest() -> None:
    import json
    import stage_f.world_store240 as WS

    ws = WS.WorldStore240Source()
    eng = SedimentaryStrataEngine(ws)
    places = json.loads((Path(__file__).resolve().parents[1] / "build/atlas/m2/places.json").read_text())

    for site in ("yosemite", "crater_lake", "devils_postpile"):
        p = places[site]
        ix = int(round(float(p["world_x_m"]) / 30.0)) - 64
        iy = int(round(float(p["world_z_m"]) / 30.0)) - 64
        assert not eng.has_sedimentary_in_box(ix * 30.0, iy * 30.0, 30.0, 128, 128), f"Unexpected strata on {site}"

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
