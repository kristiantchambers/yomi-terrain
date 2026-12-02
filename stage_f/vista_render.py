#!/usr/bin/env python3
"""Photorealistic 3D Multi-LOD Terrain Vista Renderer (`stage_f/vista_render.py`).

Preserves 100% of Yomi-Terrain's razor-sharp neural geology (`1.875 m` ANE = 2.1M triangles nested inside
`7.5 m` ANE horizon panoramas) and drives Blender Cycles Metal GPU with physics-derived geological PBR maps:
  - Priority-Flood D8 hydrological flow accumulation (active gullies, rainwater cliff streaks, wet valley washes)
  - Multi-scale ridge convexity & valley concavity (sun-bleached crests vs dark shadowed chutes & debris fans)
  - Physical slope & angle-of-repose talus deposition (sheer exposed bedrock vs scree aprons vs valley silt)
  - Unified dipping 3D geological strata formations (`stage_f/hybrid_hydro.py` crust beds + multi-formation lithology)
  - Physical concave-bowl + wind-sheltered alpine snow accumulation (sliding cleanly off steep vertical cliffs)
  - True atmospheric aerial perspective (`ShaderNodeVolumePrincipled`) + golden low-angle raking Nishita sun.

Usage:
    /Users/krisalberic/Code/Pilgrim/build/td-venv/bin/python -u stage_f/vista_render.py --suite
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

REPO = Path(__file__).resolve().parents[1]
for _p in (str(REPO), str(REPO / "stage_f"), str(REPO / "stage_g")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import stage_f.hybrid_hydro as HH  # noqa: E402
from stage_f.unified_world import (  # noqa: E402
    BRAIN_ART_DIR,
    DEFAULT_HERO_DIR,
    UnifiedWorld,
    run_cycles_metered,
)


def _fbm2(ny: int, nx: int, seed: int, sigmas: tuple[float, ...], weights: tuple[float, ...]) -> np.ndarray:
    """Fast multi-octave tile-consistent 2D noise in [0, 1] for breaking up geological transition edges."""
    rng = np.random.default_rng(int(seed))
    acc = np.zeros((ny, nx), dtype=np.float64)
    wsum = 0.0
    for sig, w in zip(sigmas, weights):
        # Generate at coarse resolution proportional to sigma for O(1) speed even at 1024x1024
        step = max(1, int(sig // 2))
        sy, sx = max(4, ny // step + 2), max(4, nx // step + 2)
        base = rng.standard_normal((sy, sx))
        sm = ndimage.gaussian_filter(base, sigma=max(0.8, sig / step), mode="reflect")
        if step > 1:
            sm = ndimage.zoom(sm, (ny / sy, nx / sx), order=1)
        std = float(sm.std())
        if std > 1e-6:
            sm = sm / std
        acc += float(w) * sm[:ny, :nx]
        wsum += float(w)
    out = acc / max(wsum, 1e-6)
    return np.clip(0.5 + 0.22 * out, 0.0, 1.0)


def bake_geological_pbr(
    H: np.ndarray,
    dx_m: float,
    x0_m: float,
    z0_m: float,
    biome: str,  # "moab_canyon" | "nordic_fjord" | "karst_gorge"
    out_dir: Path,
    stem: str,
    seed: int = 42,
) -> tuple[Path, Path]:
    """Compute physics-derived geological Albedo (sRGB PNG) and Roughness (L PNG) aligned 1:1 to `H`."""
    H64 = np.asarray(H, dtype=np.float64)
    ny, nx = H64.shape

    # 1) Exact slope & aspect
    dz_h, dx_h = np.gradient(H64, float(dx_m))
    grad = np.hypot(dx_h, dz_h)
    slope_deg = np.degrees(np.arctan(grad))

    # 2) Multi-scale curvature (convex ridges > 0, concave gullies & cirque bowls < 0)
    h_s1 = ndimage.gaussian_filter(H64, sigma=2.2, mode="nearest")
    h_s2 = ndimage.gaussian_filter(H64, sigma=8.0, mode="nearest")
    h_s3 = ndimage.gaussian_filter(H64, sigma=22.0, mode="nearest")
    curv_fine = (H64 - h_s1) / max(dx_m, 1.0)
    curv_med = (H64 - h_s2) / max(3.5 * dx_m, 1.0)
    curv_broad = (H64 - h_s3) / max(9.0 * dx_m, 1.0)
    convex = np.clip(0.5 + 1.4 * curv_fine + 0.9 * curv_med, 0.0, 1.0)
    concave = np.clip(-1.6 * curv_med - 1.0 * curv_broad, 0.0, 1.0)

    # 3) Multi-scale cavity ambient occlusion (darkens deep gullies, overhangs, scree chutes)
    cav = np.clip(
        1.0 - 0.34 * np.maximum(h_s1 - H64, 0.0) / max(0.8 * dx_m, 1.0)
            - 0.24 * np.maximum(h_s2 - H64, 0.0) / max(2.4 * dx_m, 1.0),
        0.38, 1.0,
    )

    # 4) Real Priority-Flood D8 hydrological flow accumulation (runs on <= 512 grid in ~60 ms, upsampled crisply)
    ds = max(1, max(ny, nx) // 512)
    H_flow = H64[::ds, ::ds] if ds > 1 else H64
    _, acc_f = HH.pf_d8_acc_jit(np.ascontiguousarray(H_flow, dtype=np.float64))
    log_acc = np.log10(np.maximum(acc_f, 1.0))
    if ds > 1:
        log_acc = ndimage.zoom(log_acc, (ny / H_flow.shape[0], nx / H_flow.shape[1]), order=1)[:ny, :nx]
    flow_norm = np.clip((log_acc - 0.85) / 2.6, 0.0, 1.0)
    flow_streaks = np.clip((log_acc - 0.35) / 1.4, 0.0, 1.0)

    # 5) Multi-scale 2D geological noise for natural weathering breakup
    n_macro = _fbm2(ny, nx, seed + 11, (48.0, 18.0, 6.0), (1.0, 0.55, 0.30))
    n_detail = _fbm2(ny, nx, seed + 37, (10.0, 3.5, 1.4), (1.0, 0.65, 0.45))

    # 6) Dipping 3D sedimentary geological strata coordinate (locked to world X, Z, and elevation!)
    xs = x0_m + np.arange(nx, dtype=np.float64) * float(dx_m)
    zs = z0_m + np.arange(ny, dtype=np.float64) * float(dx_m)
    XX, ZZ = np.meshgrid(xs, zs, indexing="xy")
    # Gentle realistic 2.2 deg geological dip + mild folding
    z_dip = H64 + 0.032 * XX - 0.024 * ZZ + 14.0 * np.sin(XX / 750.0 + ZZ / 920.0) + 7.0 * (n_macro - 0.5)
    fam_beds = "canyon" if biome == "moab_canyon" else ("fjords" if biome == "nordic_fjord" else "karst")
    crust_beds = HH.sample_crust_beds(H64, x0_m, z0_m, dx_m, family=fam_beds, seed=seed)

    # ---- Biome-Specific Physically Grounded Geological Palettes (Muted Photorealistic Earth Tones!) ----
    if biome == "moab_canyon":
        # Colorado Plateau Wingate / Navajo / Kayenta / Chinle stratified formations!
        z_lo = float(np.percentile(H64, 5))
        z_hi = float(np.percentile(H64, 98))
        zt = np.clip((z_dip - z_lo) / max(z_hi - z_lo, 40.0), 0.0, 1.0)
        # Multi-frequency geological strata beds (thick Wingate cliff bands + thin Chinle shale beds)
        bed_phase = (
            0.50 * np.sin(z_dip * 0.16)
            + 0.30 * np.sin(z_dip * 0.47 + 1.2)
            + 0.20 * np.sin(z_dip * 1.15 + 2.4)
        )
        bed_t = np.clip(0.5 + 0.42 * bed_phase + 0.18 * (crust_beds - 0.5), 0.0, 1.0)

        # Rich realistic Colorado Plateau linear-ish sRGB tones (deep iron-oxide maroon, Wingate burnt sienna,
        # Navajo salmon-buff, Kayenta pale sandstone, bleached caprock cream)
        c_deep = np.array([0.38, 0.17, 0.11])
        c_rust = np.array([0.59, 0.27, 0.15])
        c_ochre = np.array([0.70, 0.42, 0.24])
        c_buff = np.array([0.76, 0.56, 0.39])
        c_shale = np.array([0.46, 0.32, 0.25])

        # Vertical formation stratigraphy + fine bed alternation
        col_cliff = (
            (1.0 - bed_t)[..., None] * (0.55 * c_deep + 0.45 * c_rust)
            + bed_t[..., None] * (0.55 * c_ochre + 0.45 * c_buff)
        )
        # Upper caprock benches trend slightly warmer buff-salmon; lower Chinle slopes trend purple-shale maroon
        cap_w = np.clip((zt - 0.68) / 0.26, 0.0, 1.0)[..., None]
        low_w = np.clip((0.28 - zt) / 0.24, 0.0, 1.0)[..., None]
        col_cliff = col_cliff * (1.0 - 0.35 * cap_w) + c_buff * (0.35 * cap_w)
        col_cliff = col_cliff * (1.0 - 0.42 * low_w) + c_shale * (0.42 * low_w)

        # Desert varnish (dark manganese-iron streaks pouring down steep cliff faces along real micro-flow paths!)
        cliff_m = np.clip((slope_deg - 28.0) / 18.0, 0.0, 1.0)
        varnish = cliff_m * np.clip(0.55 * flow_streaks + 0.45 * n_detail, 0.0, 1.0) * 0.48
        col_cliff = col_cliff * (1.0 - varnish[..., None]) + np.array([0.14, 0.09, 0.08]) * varnish[..., None]

        # Talus / scree aprons (angle of repose 14..32 deg, dusty warm tan-terracotta)
        talus_m = np.clip((34.0 - slope_deg) / 12.0, 0.0, 1.0) * np.clip((slope_deg - 7.0) / 10.0, 0.0, 1.0)
        c_talus = np.array([0.58, 0.38, 0.25]) * (0.86 + 0.28 * n_detail[..., None])

        # Mesa flats & valley floor sandy desert soil + sparse muted sagebrush-olive scrub in drainage hollows!
        flat_m = np.clip((15.0 - slope_deg) / 10.0, 0.0, 1.0)
        c_sand = np.array([0.66, 0.49, 0.35]) * (0.88 + 0.24 * n_macro[..., None])
        scrub_m = flat_m * np.clip(0.55 * flow_norm + 0.45 * n_detail - 0.38, 0.0, 1.0) * 1.35
        c_scrub = np.array([0.27, 0.28, 0.17])
        c_flat = c_sand * (1.0 - np.clip(scrub_m, 0.0, 0.65)[..., None]) + c_scrub * np.clip(scrub_m, 0.0, 0.65)[..., None]

        col = col_cliff
        col = col * (1.0 - talus_m[..., None]) + c_talus * talus_m[..., None]
        col = col * (1.0 - flat_m[..., None]) + c_flat * flat_m[..., None]

        # Sun-bleached sharp canyon rims & dark wet river wash bottoms
        rim_hi = np.clip((convex - 0.60) / 0.35, 0.0, 1.0) * 0.18
        col = col * (1.0 + rim_hi[..., None])
        wash_m = np.clip((flow_norm - 0.45) / 0.45, 0.0, 1.0) * np.clip((20.0 - slope_deg) / 15.0, 0.0, 1.0)
        col = col * (1.0 - 0.40 * wash_m[..., None]) + np.array([0.28, 0.22, 0.17]) * (0.40 * wash_m[..., None])

        rough = np.clip(0.86 - 0.14 * cliff_m - 0.28 * wash_m + 0.08 * (n_detail - 0.5), 0.35, 0.96)

    elif biome == "nordic_fjord":
        # Authentic Norwegian / Icelandic Lofoten glaciated granite/gneiss, moraine scree, muted subarctic heather & wind-drifted snow!
        z_hi = max(float(np.percentile(H64, 99)), 200.0)
        # Dark slate-granite bedrock with metamorphic banding + lighter pale granite fracture faces
        gn_band = np.clip(0.5 + 0.35 * np.sin(z_dip * 0.11 + 1.6 * n_macro) + 0.25 * (crust_beds - 0.5), 0.0, 1.0)
        c_rock_dk = np.array([0.14, 0.15, 0.17])
        c_rock_md = np.array([0.24, 0.25, 0.27])
        c_rock_lt = np.array([0.36, 0.37, 0.38])
        col_rock = (
            (1.0 - gn_band)[..., None] * c_rock_dk
            + gn_band[..., None] * c_rock_md
        )
        # Exposed sharp granite ridges weather slightly paler grey
        crest_w = np.clip((convex - 0.56) / 0.35, 0.0, 1.0)[..., None] * 0.45
        col_rock = col_rock * (1.0 - crest_w) + c_rock_lt * crest_w

        # Wet dark flow chutes pouring down glacial cliffs
        wet_chute = np.clip(flow_streaks * 0.75 + concave * 0.45, 0.0, 1.0) * 0.45
        col_rock = col_rock * (1.0 - wet_chute[..., None]) + np.array([0.07, 0.08, 0.09]) * wet_chute[..., None]

        # Grey-brown rocky moraine scree aprons (20..36 deg)
        scree_m = np.clip((37.0 - slope_deg) / 11.0, 0.0, 1.0) * np.clip((slope_deg - 12.0) / 12.0, 0.0, 1.0)
        c_scree = np.array([0.28, 0.27, 0.25]) * (0.82 + 0.36 * n_detail[..., None])

        # Low-elevation muted Nordic tundra: dark olive-brown peat, lichen, heather (ZERO cartoon neon green!)
        low_elev = np.clip((260.0 - H64 + 75.0 * (n_macro - 0.5)) / 140.0, 0.0, 1.0)
        gentle = np.clip((30.0 - slope_deg) / 14.0, 0.0, 1.0)
        tundra_m = low_elev * gentle * np.clip((H64 - 4.0) / 8.0, 0.0, 1.0)
        c_heather = np.array([0.21, 0.22, 0.14])
        c_moss = np.array([0.14, 0.19, 0.11])
        c_peat = np.array([0.24, 0.19, 0.13])
        t_mix = np.clip(n_detail, 0.0, 1.0)[..., None]
        c_tundra = c_moss * (1.0 - t_mix) + (0.6 * c_heather + 0.4 * c_peat) * t_mix

        col = col_rock
        col = col * (1.0 - 0.72 * scree_m[..., None]) + c_scree * (0.72 * scree_m[..., None])
        col = col * (1.0 - 0.85 * tundra_m[..., None]) + c_tundra * (0.85 * tundra_m[..., None])

        # PHYSICAL WIND-DRIFTED ALPINE SNOW: accumulates in high-elevation concave couloirs & gentler upper ridges,
        # slides cleanly off vertical black rock faces (> 44 deg) — creates hyper-photorealistic alpine streaks!
        snow_alt = np.clip((H64 - (0.36 * z_hi) + 120.0 * concave + 65.0 * (n_macro - 0.5)) / 110.0, 0.0, 1.0)
        snow_hold = np.clip((45.0 - slope_deg + 14.0 * concave) / 16.0, 0.0, 1.0)
        snow_m = np.clip(snow_alt * snow_hold, 0.0, 1.0) ** 1.15
        c_snow = np.array([0.84, 0.87, 0.92]) * (0.94 + 0.08 * n_detail[..., None])
        col = col * (1.0 - snow_m[..., None]) + c_snow * snow_m[..., None]

        # Dark wet intertidal splash zone right at sea level (z <= 5 m)
        shore_m = np.clip((5.5 - H64) / 5.5, 0.0, 1.0)
        col = col * (1.0 - 0.65 * shore_m[..., None]) + np.array([0.07, 0.075, 0.08]) * (0.65 * shore_m[..., None])

        rough = np.clip(0.84 - 0.36 * snow_m - 0.48 * shore_m - 0.20 * wet_chute + 0.08 * (n_detail - 0.5), 0.22, 0.95)

    else:
        # Guilin / Ha Long / Dolomite Limestone Karst Gorge: pale weathered limestone needles + deep dark forest canopy!
        k_band = np.clip(0.5 + 0.35 * np.sin(z_dip * 0.14) + 0.25 * (crust_beds - 0.5), 0.0, 1.0)
        c_lime_lt = np.array([0.55, 0.53, 0.48])
        c_lime_dk = np.array([0.33, 0.32, 0.29])
        col_rock = (1.0 - k_band)[..., None] * c_lime_dk + k_band[..., None] * c_lime_lt
        # Dark vertical rainwater dissolution streaks (karst karren/rillenkarren) down sheer limestone faces
        flute = np.clip(flow_streaks * 0.85 + 0.30 * n_detail, 0.0, 1.0) * np.clip((slope_deg - 32.0) / 22.0, 0.0, 1.0)
        col_rock = col_rock * (1.0 - 0.52 * flute[..., None]) + np.array([0.13, 0.14, 0.13]) * (0.52 * flute[..., None])

        # Deep, rich, dark subtropical/montane canopy tone on gentler slopes & concave hollows (dappled multi-scale, NOT flat green!)
        veg_slope = np.clip((48.0 - slope_deg + 14.0 * concave + 10.0 * (n_macro - 0.5)) / 18.0, 0.0, 1.0)
        # Fine canopy dappling at pixel scale mimics thousands of dense tree crowns from aerial distance
        rng_can = np.random.default_rng(seed + 909)
        can_dapple = ndimage.gaussian_filter(rng_can.standard_normal((ny, nx)), sigma=0.75)
        can_dapple = np.clip(0.5 + 0.32 * (can_dapple / max(float(can_dapple.std()), 1e-6)), 0.0, 1.0)
        c_can_dk = np.array([0.07, 0.13, 0.06])
        c_can_md = np.array([0.13, 0.22, 0.09])
        c_can_hi = np.array([0.21, 0.27, 0.12])
        c_can = (
            c_can_dk * (1.0 - can_dapple)[..., None]
            + (0.65 * c_can_md + 0.35 * c_can_hi) * can_dapple[..., None]
        )
        col = col_rock * (1.0 - veg_slope[..., None]) + c_can * veg_slope[..., None]

        # Pale limestone gravel bars & wet gorge stream bottoms
        stream_m = np.clip((flow_norm - 0.50) / 0.40, 0.0, 1.0) * np.clip((22.0 - slope_deg) / 14.0, 0.0, 1.0)
        col = col * (1.0 - 0.55 * stream_m[..., None]) + np.array([0.24, 0.26, 0.24]) * (0.55 * stream_m[..., None])

        rough = np.clip(0.88 - 0.14 * flute - 0.35 * stream_m + 0.08 * (can_dapple - 0.5), 0.30, 0.96)

    # Apply multi-scale terrain cavity AO darkening uniformly so every ravine & crease pops cleanly
    col = np.clip(col * cav[..., None], 0.0, 1.0)

    out_dir.mkdir(parents=True, exist_ok=True)
    # IMPORTANT: Flip rows `[::-1]` because Blender UV V=0 is image bottom while PIL row 0 is image top!
    p_alb = out_dir / f"{stem}_albedo.png"
    p_rgh = out_dir / f"{stem}_roughness.png"
    Image.fromarray(np.clip(np.rint(col[::-1] * 255.0), 0, 255).astype(np.uint8), mode="RGB").save(p_alb)
    Image.fromarray(np.clip(np.rint(rough[::-1] * 255.0), 0, 255).astype(np.uint8), mode="L").save(p_rgh)
    return p_alb, p_rgh


def _sample_scatter_points(
    weight_map: np.ndarray,
    H: np.ndarray,
    dx_m: float,
    ox_loc: float,
    oy_loc: float,
    cam_loc: np.ndarray,
    count: int,
    scale_range: tuple[float, float],
    seed: int,
    min_cam_dist: float = 28.0,
    sink_m: float = 0.25,
    tilt_rad: float = 0.08,
    out_npz: Path | None = None,
) -> int:
    """Physics-weighted 2D importance sampling of 3D instances with sub-pixel jitter and bilinear elevation snap."""
    rng = np.random.default_rng(int(seed))
    ny, nx = H.shape
    w = np.clip(np.asarray(weight_map, dtype=np.float64), 0.0, None)
    # Keep scatter safely inside inner tile margin so no tree floats at tile seam
    w[:6, :] = 0.0; w[-6:, :] = 0.0; w[:, :6] = 0.0; w[:, -6:] = 0.0
    tot = float(w.sum())
    if tot <= 1e-9 or count <= 0:
        if out_npz is not None:
            np.savez_compressed(
                out_npz,
                positions=np.zeros((0, 3), dtype=np.float32),
                scales=np.zeros((0,), dtype=np.float32),
                rot_z=np.zeros((0,), dtype=np.float32),
                tilt=np.zeros((0, 2), dtype=np.float32),
            )
        return 0
    probs = (w / tot).ravel()
    n_draw = min(int(count * 1.15), int((probs > 0).sum() * 4))
    idx = rng.choice(probs.size, size=max(n_draw, 1), replace=True, p=probs)
    ri = (idx // nx).astype(np.float64) + rng.uniform(-0.45, 0.45, size=idx.size)
    ci = (idx % nx).astype(np.float64) + rng.uniform(-0.45, 0.45, size=idx.size)
    ri = np.clip(ri, 1.0, ny - 2.0)
    ci = np.clip(ci, 1.0, nx - 2.0)
    lx = ox_loc + (ci + 0.5) * dx_m
    ly = oy_loc + (ri + 0.5) * dx_m
    # Keep clear of camera lens
    d2 = (lx - float(cam_loc[0])) ** 2 + (ly - float(cam_loc[1])) ** 2
    keep = d2 >= (min_cam_dist * min_cam_dist)
    lx, ly, ri, ci = lx[keep], ly[keep], ri[keep], ci[keep]
    if len(lx) > count:
        lx, ly, ri, ci = lx[:count], ly[:count], ri[:count], ci[:count]
    lz = ndimage.map_coordinates(H.astype(np.float64), [ri, ci], order=1, mode="nearest") - float(sink_m)
    pos = np.stack([lx, ly, lz], axis=1).astype(np.float32)
    # Power-law natural size distribution (more medium trees/boulders, occasional hero giants)
    u = rng.random(len(pos)) ** 1.35
    scl = (scale_range[0] + u * (scale_range[1] - scale_range[0])).astype(np.float32)
    rot_z = rng.uniform(0.0, 2.0 * math.pi, size=len(pos)).astype(np.float32)
    tilt = rng.uniform(-tilt_rad, tilt_rad, size=(len(pos), 2)).astype(np.float32)
    if out_npz is not None:
        np.savez_compressed(out_npz, positions=pos, scales=scl, rot_z=rot_z, tilt=tilt)
    return int(len(pos))


def generate_vista_scatters(
    H_in: np.ndarray,
    dx_m: float,
    in_ox: float,
    in_oy: float,
    cam_loc: np.ndarray,
    biome: str,
    out_dir: Path,
    tag: str,
    seed: int = 42,
    sea_level: float | None = None,
    z_river: float | None = None,
) -> list[dict]:
    """Compute physics-driven 3D vegetation & angular cleaved boulder scatter placements for Blender Cycles."""
    H64 = np.asarray(H_in, dtype=np.float64)
    ny, nx = H64.shape
    gy, gx = np.gradient(H64, float(dx_m))
    slope_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    h_s2 = ndimage.gaussian_filter(H64, sigma=8.0, mode="nearest")
    concave = np.clip((h_s2 - H64) / max(3.0 * dx_m, 1.0), 0.0, 1.0)
    ds = max(1, max(ny, nx) // 256)
    _, acc_f = HH.pf_d8_acc_jit(np.ascontiguousarray(H64[::ds, ::ds], dtype=np.float64))
    log_acc = np.log10(np.maximum(acc_f, 1.0))
    if ds > 1:
        log_acc = ndimage.zoom(log_acc, (ny / acc_f.shape[0], nx / acc_f.shape[1]), order=1)[:ny, :nx]
    flow_norm = np.clip((log_acc - 0.70) / 2.2, 0.0, 1.0)
    clump = _fbm2(ny, nx, seed + 511, (26.0, 9.0, 3.0), (1.0, 0.65, 0.35))
    clump_hi = np.clip((clump - 0.36) / 0.45, 0.0, 1.0) ** 1.4

    scatters: list[dict] = []
    if biome == "moab_canyon":
        z_floor = float(z_river) if z_river is not None else float(np.percentile(H64, 2.5))
        dry_ok = (H64 > z_floor + 2.8).astype(np.float64)
        # 1) Sparse, realistically clumped desert sage & pinyon-juniper strictly in drainage washes & terraces
        w_jun = dry_ok * np.clip((17.0 - slope_deg) / 9.0, 0.0, 1.0) * (0.08 + 1.45 * (flow_norm ** 1.6) + 0.55 * (clump_hi ** 2.2))
        p_jun = out_dir / f"{tag}_sc_juniper.npz"
        n_jun = _sample_scatter_points(
            w_jun, H64, dx_m, in_ox, in_oy, cam_loc, count=2200, scale_range=(1.4, 3.8),
            seed=seed + 11, sink_m=0.18, tilt_rad=0.10, out_npz=p_jun,
        )
        if n_jun > 0:
            scatters.append({
                "kind": "juniper", "npz": str(p_jun), "seed": seed + 11, "variants": 4,
                "color_a": [0.12, 0.14, 0.08], "color_b": [0.21, 0.22, 0.13],
                "bark_color": [0.22, 0.16, 0.12], "roughness": 0.86, "sss": 0.03, "z_stretch": 0.88,
            })
        # 2) Angular Cleaved Redstone Talus Boulders along cliff bases & concave scree fans
        w_bld = dry_ok * np.clip((slope_deg - 12.0) / 8.0, 0.0, 1.0) * np.clip((36.0 - slope_deg) / 10.0, 0.0, 1.0) * (0.35 + 1.2 * concave) * clump_hi
        p_bld = out_dir / f"{tag}_sc_boulder.npz"
        n_bld = _sample_scatter_points(
            w_bld, H64, dx_m, in_ox, in_oy, cam_loc, count=1800, scale_range=(1.0, 3.8),
            seed=seed + 23, sink_m=0.25, tilt_rad=0.45, out_npz=p_bld,
        )
        if n_bld > 0:
            scatters.append({
                "kind": "boulder", "npz": str(p_bld), "seed": seed + 23, "variants": 4,
                "color_a": [0.42, 0.20, 0.12], "color_b": [0.64, 0.37, 0.22], "roughness": 0.86,
            })

    elif biome == "nordic_fjord":
        z_sea = 0.0 if sea_level is None else float(sea_level)
        z_hi = max(float(np.percentile(H64, 99)), 200.0)
        # 1) Dense Dark Norwegian Spruce / Conifer Forest below treeline (5 m .. 210 m, gentle-moderate slopes, zero snow!)
        treeline = min(215.0, 0.34 * z_hi)
        w_pine = (
            np.clip((H64 - (z_sea + 5.0)) / 8.0, 0.0, 1.0)
            * np.clip((treeline - H64 + 45.0 * (clump - 0.5)) / 55.0, 0.0, 1.0)
            * np.clip((31.0 - slope_deg) / 12.0, 0.0, 1.0)
            * (0.20 + 1.2 * clump_hi)
        )
        p_pine = out_dir / f"{tag}_sc_pine.npz"
        n_pine = _sample_scatter_points(
            w_pine, H64, dx_m, in_ox, in_oy, cam_loc, count=4800, scale_range=(6.5, 16.5),
            seed=seed + 31, sink_m=0.45, tilt_rad=0.06, out_npz=p_pine,
        )
        if n_pine > 0:
            scatters.append({
                "kind": "pine", "npz": str(p_pine), "seed": seed + 31, "variants": 4,
                "color_a": [0.032, 0.070, 0.038], "color_b": [0.078, 0.125, 0.060],
                "bark_color": [0.11, 0.08, 0.06], "roughness": 0.78, "sss": 0.05, "z_stretch": 1.30,
            })
        # 2) Clumped Dark Wet Shoreline & Glacial Moraine Granite Boulders (subtle realistic scale, no pearl necklace!)
        w_shore = np.clip((12.0 - H64) / 9.0, 0.0, 1.0) * (H64 > z_sea - 0.2).astype(np.float64) * np.clip((34.0 - slope_deg) / 14.0, 0.0, 1.0)
        w_scree = (H64 > z_sea + 12.0).astype(np.float64) * np.clip((slope_deg - 18.0) / 8.0, 0.0, 1.0) * np.clip((36.0 - slope_deg) / 10.0, 0.0, 1.0) * (0.3 + concave)
        w_bld = (0.75 * w_shore + 0.65 * w_scree) * (clump_hi ** 2.0)
        p_bld = out_dir / f"{tag}_sc_boulder.npz"
        n_bld = _sample_scatter_points(
            w_bld, H64, dx_m, in_ox, in_oy, cam_loc, count=850, scale_range=(0.8, 2.8),
            seed=seed + 41, sink_m=0.22, tilt_rad=0.45, out_npz=p_bld,
        )
        if n_bld > 0:
            scatters.append({
                "kind": "boulder", "npz": str(p_bld), "seed": seed + 41, "variants": 4,
                "color_a": [0.11, 0.12, 0.14], "color_b": [0.22, 0.23, 0.25], "roughness": 0.72,
            })

    else:
        # Solaris Karst Gorge: Dense mixed Guilin/Ha Long montane pine + craggy broadleaf rainforest carpet!
        w_veg = np.clip((45.0 - slope_deg + 8.0 * concave) / 15.0, 0.0, 1.0) * (0.35 + 0.95 * clump)
        p_can = out_dir / f"{tag}_sc_canopy.npz"
        n_can = _sample_scatter_points(
            w_veg, H64, dx_m, in_ox, in_oy, cam_loc, count=9500, scale_range=(4.5, 11.5),
            seed=seed + 51, sink_m=0.45, tilt_rad=0.08, out_npz=p_can,
        )
        if n_can > 0:
            scatters.append({
                "kind": "canopy_tree", "npz": str(p_can), "seed": seed + 51, "variants": 4,
                "color_a": [0.032, 0.075, 0.030], "color_b": [0.105, 0.165, 0.062],
                "bark_color": [0.14, 0.11, 0.08], "roughness": 0.80, "sss": 0.08, "z_stretch": 1.10,
            })
        p_kpine = out_dir / f"{tag}_sc_kpine.npz"
        n_kp = _sample_scatter_points(
            w_veg * (0.25 + clump_hi), H64, dx_m, in_ox, in_oy, cam_loc, count=4500, scale_range=(5.5, 13.5),
            seed=seed + 57, sink_m=0.45, tilt_rad=0.06, out_npz=p_kpine,
        )
        if n_kp > 0:
            scatters.append({
                "kind": "pine", "npz": str(p_kpine), "seed": seed + 57, "variants": 4,
                "color_a": [0.025, 0.062, 0.032], "color_b": [0.072, 0.118, 0.052],
                "bark_color": [0.13, 0.10, 0.08], "roughness": 0.80, "sss": 0.05, "z_stretch": 1.25,
            })
        w_bld = np.clip((slope_deg - 16.0) / 10.0, 0.0, 1.0) * np.clip((44.0 - slope_deg) / 12.0, 0.0, 1.0) * (0.35 + 1.2 * flow_norm + 0.8 * concave)
        p_bld = out_dir / f"{tag}_sc_boulder.npz"
        n_bld = _sample_scatter_points(
            w_bld, H64, dx_m, in_ox, in_oy, cam_loc, count=1100, scale_range=(0.9, 3.2),
            seed=seed + 61, sink_m=0.25, tilt_rad=0.45, out_npz=p_bld,
        )
        if n_bld > 0:
            scatters.append({
                "kind": "boulder", "npz": str(p_bld), "seed": seed + 61, "variants": 4,
                "color_a": [0.32, 0.31, 0.28], "color_b": [0.50, 0.48, 0.44], "roughness": 0.84,
            })
    return scatters


def render_vista_3d(
    uw: UnifiedWorld,
    cx_m: float,
    cy_m: float,
    biome: str,
    out_dir: Path,
    tag: str,
    seed: int = 42,
    sea_level: float | None = None,
    inner_px: int = 1024,
    outer_px: int = 768,
    far_px: int = 640,
    copy_to_brain: bool = True,
) -> dict:
    """Render a sweeping 3-ring 20 km infinite-horizon 3D Cycles vista (`1.875 m` + `7.5 m` + `30 m` ANE = 4.1M tris)
    with zero flat-slope oatmeal bump and thousands of hardware-instanced 3D trees & angular cleaved boulders."""
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1) Stream 3 nested ANE LOD rings:
    #    - Ring 1 (Inner): 1024x1024 @ 1.875 m ANE (1.92 km x 1.92 km = 2.1M tris)
    #    - Ring 2 (Mid):   768x768   @ 7.5 m   ANE (5.76 km x 5.76 km = 1.2M tris)
    #    - Ring 3 (Far):   640x640   @ 30.0 m  ANE (19.2 km x 19.2 km = 0.8M tris -> ZERO horizon edge cut-offs!)
    t_q = time.perf_counter()
    H_in, ix0, iy0 = uw.query_centered(1.875, cx_m, cy_m, inner_px, inner_px)
    H_out, ox0, oy0 = uw.query_centered(7.5, cx_m, cy_m, outer_px, outer_px)
    H_far, fx0, fy0 = uw.query_centered(30.0, cx_m, cy_m, far_px, far_px)
    dt_q = time.perf_counter() - t_q

    span_in = inner_px * 1.875    # 1920 m
    span_out = outer_px * 7.5     # 5760 m
    span_far = far_px * 30.0      # 19200 m
    cx_loc = ix0 + 0.5 * span_in
    cy_loc = iy0 + 0.5 * span_in

    # 2) Bake high-res physics-driven geological Albedo & Roughness PBR maps for ALL 3 tiers!
    t_b = time.perf_counter()
    alb_in, rgh_in = bake_geological_pbr(H_in, 1.875, ix0, iy0, biome, out_dir, f"{tag}_in", seed=seed)
    alb_out, rgh_out = bake_geological_pbr(H_out, 7.5, ox0, oy0, biome, out_dir, f"{tag}_out", seed=seed + 100)
    alb_far, rgh_far = bake_geological_pbr(H_far, 30.0, fx0, fy0, biome, out_dir, f"{tag}_far", seed=seed + 200)
    dt_b = time.perf_counter() - t_b

    npz_in = out_dir / f"{tag}_h1875.npz"
    npz_out = out_dir / f"{tag}_h75.npz"
    npz_far = out_dir / f"{tag}_h30.npz"
    np.savez_compressed(npz_in, H=H_in.astype(np.float32))
    np.savez_compressed(npz_out, H=H_out.astype(np.float32))
    np.savez_compressed(npz_far, H=H_far.astype(np.float32))

    # 3) Smart dramatic camera placement on a natural high overlook looking across the deepest relief / gorge / fjord!
    def _h_at_loc(lx: float, ly: float) -> float:
        fj = np.clip((lx - (ix0 - cx_loc)) / 1.875 - 0.5, 0, inner_px - 1)
        fi = np.clip((ly - (iy0 - cy_loc)) / 1.875 - 0.5, 0, inner_px - 1)
        return float(ndimage.map_coordinates(H_in, [[fi], [fj]], order=1, mode="nearest")[0])

    best_cam = None
    best_sc = -1e18
    for ang_deg in range(0, 360, 22):
        ar = math.radians(ang_deg)
        r_cam = 480.0 if biome == "nordic_fjord" else 640.0
        px, py = r_cam * math.cos(ar), r_cam * math.sin(ar)
        tx, ty = (-140.0 if biome == "nordic_fjord" else -260.0) * math.cos(ar), (-140.0 if biome == "nordic_fjord" else -260.0) * math.sin(ar)
        h_cam_g = _h_at_loc(px, py)
        if biome == "nordic_fjord":
            if h_cam_g > 35.0:
                continue
            z_cam = max(h_cam_g + 34.0, 44.0)
        else:
            z_cam = h_cam_g + (125.0 if biome == "moab_canyon" else 155.0)

        ts = np.linspace(0.15, 1.35, 24)
        hs_line = np.array([_h_at_loc(px + t * (tx - px), py + t * (ty - py)) for t in ts])
        z_mid = float(np.percentile(hs_line[:12], 30))
        z_far_max = float(hs_line[10:].max())
        relief_vis = z_far_max - z_mid
        fg_block = max(0.0, float(hs_line[:4].max()) - (z_cam - 15.0))
        z_look = 0.58 * float(np.percentile(hs_line[6:18], 55)) + 0.42 * z_far_max - (25.0 if biome == "nordic_fjord" else 18.0)
        sc = relief_vis - 4.0 * fg_block
        if biome == "nordic_fjord":
            water_frac = float((hs_line[:8] <= 0.5).mean())
            sc += 260.0 * water_frac
        if sc > best_sc:
            best_sc = sc
            best_cam = (np.array([px, py, z_cam]), np.array([tx, ty, z_look]), ar)

    cam_loc, look_at, cam_ang = best_cam

    # Cross-lit dramatic golden-hour low sun (~80 deg perpendicular to camera sightline -> razor-crisp cliff shadows!)
    view_xy = look_at[:2] - cam_loc[:2]
    view_xy /= max(float(np.linalg.norm(view_xy)), 1e-6)
    side_xy = np.array([-view_xy[1], view_xy[0]], dtype=np.float64)
    sun_elev_deg = 14.0 if biome == "moab_canyon" else (11.5 if biome == "nordic_fjord" else 17.0)
    sun_el = math.radians(sun_elev_deg)
    sun_horiz = 0.86 * side_xy + 0.51 * view_xy
    sun_horiz /= np.linalg.norm(sun_horiz)
    sun_dir = np.array([sun_horiz[0] * math.cos(sun_el), sun_horiz[1] * math.cos(sun_el), math.sin(sun_el)])
    sun_rot = math.atan2(-float(sun_dir[0]), -float(sun_dir[1]))

    # Subtle 20 km volumetric aerial perspective haze (foreground crisp & dark, 10 km ridges gently hazy!)
    z_lo_all = float(min(H_in.min(), H_out.min(), H_far.min()))
    z_hi_all = float(max(H_in.max(), H_out.max(), H_far.max()))
    haze_cfg = {
        "box": [-10500.0, -10500.0, z_lo_all - 80.0, 10500.0, 10500.0, z_hi_all + 700.0],
        "density": (0.000055 if biome == "moab_canyon" else (0.000080 if biome == "nordic_fjord" else 0.000085)),
        "anisotropy": 0.65,
        "color": ([0.96, 0.89, 0.82] if biome == "moab_canyon" else ([0.82, 0.88, 0.96] if biome == "nordic_fjord" else [0.88, 0.92, 0.94])),
    }

    z_riv = None
    planes = []
    if sea_level is not None:
        planes.append({"rect": [-14000.0, -14000.0, 14000.0, 14000.0, float(sea_level)], "material": "water"})
    elif biome == "moab_canyon":
        z_riv = float(np.percentile(H_in, 2.5)) + 1.8
        planes.append({"rect": [-880.0, -880.0, 880.0, 880.0, z_riv], "material": "water"})

    in_ox, in_oy = float(ix0 - cx_loc), float(iy0 - cy_loc)
    out_ox, out_oy = float(ox0 - cx_loc), float(oy0 - cy_loc)
    far_ox, far_oy = float(fx0 - cx_loc), float(fy0 - cy_loc)

    # 4) Physics-driven 3D vegetation & angular cleaved boulder scatter on the inner 1.92 km hero zone!
    t_sc = time.perf_counter()
    scatters = generate_vista_scatters(
        H_in, 1.875, in_ox, in_oy, cam_loc, biome, out_dir, tag,
        seed=seed, sea_level=sea_level, z_river=z_riv,
    )
    dt_sc = time.perf_counter() - t_sc

    cycles_png = out_dir / f"{tag}_vista.png"

    job = {
        "resolution": [1440, 810],
        "samples": 96,
        "bounces": 6,
        "look": "AgX - Medium High Contrast",
        "exposure": -1.4,
        "out": str(cycles_png),
        "world": {
            "type": "sky",
            "strength": 0.16,
            "params": {
                "sun_elevation": sun_el,
                "sun_rotation": sun_rot,
                "air_density": 1.25,
                "dust_density": (1.45 if biome == "moab_canyon" else 1.05),
            },
        },
        "camera": {
            "type": "PERSP",
            "lens": (38.0 if biome == "nordic_fjord" else 34.0),
            "location": cam_loc.tolist(),
            "look_at": look_at.tolist(),
            "clip": [1.0, 48000.0],
        },
        "lights": [
            {
                "type": "SUN",
                "location": (look_at + sun_dir * 6000.0).tolist(),
                "look_at": look_at.tolist(),
                "energy": (8.4 if biome == "moab_canyon" else 7.6),
                "angle_deg": 0.53,
                "color": ([1.0, 0.86, 0.68] if biome == "moab_canyon" else ([1.0, 0.90, 0.76] if biome == "nordic_fjord" else [1.0, 0.93, 0.82])),
            },
        ],
        "heightfields": [
            # Ring 1: Inner 1.92 km x 1.92 km @ 1.875 m ANE (2.1M crisp triangles!)
            {
                "npz": str(npz_in),
                "key": "H",
                "dx": 1.875,
                "origin": [in_ox, in_oy],
                "region": [in_ox, in_oy, in_ox + span_in, in_oy + span_in],
                "material": "pbr_inner",
            },
            # Ring 2: Mid 5.76 km x 5.76 km @ 7.5 m ANE (1.2M triangles, hole around Ring 1)
            {
                "npz": str(npz_out),
                "key": "H",
                "dx": 7.5,
                "origin": [out_ox, out_oy],
                "region": [out_ox, out_oy, out_ox + span_out, out_oy + span_out],
                "hole": [in_ox + 22.0, in_oy + 22.0, in_ox + span_in - 22.0, in_oy + span_in - 22.0],
                "z_offset": -2.2,
                "material": "pbr_outer",
            },
            # Ring 3: Far 19.2 km x 19.2 km @ 30.0 m ANE horizon ring (0.8M triangles -> ZERO edge cut-offs!)
            {
                "npz": str(npz_far),
                "key": "H",
                "dx": 30.0,
                "origin": [far_ox, far_oy],
                "region": [far_ox, far_oy, far_ox + span_far, far_oy + span_far],
                "hole": [out_ox + 90.0, out_oy + 90.0, out_ox + span_out - 90.0, out_oy + span_out - 90.0],
                "z_offset": -8.0,
                "material": "pbr_far",
            },
        ],
        "scatters": scatters,
        "planes": planes,
        "haze": haze_cfg,
        "material_params": {
            "pbr_inner": {
                "base": "terrain_pbr",
                "albedo_path": str(alb_in),
                "roughness_path": str(rgh_in),
                "grain_scale": 0.65,
                "grain_albedo": 0.36,
                "steep_from_min": 0.78,
                "steep_from_max": 0.46,
                "bump_scale": 1.05,
                "bump_rock": 0.68,
                "bump_flat": 0.0,
                "bump_dist": 0.42,
                "fine_bump_scale": 3.6,
                "fine_bump_str": 0.34,
                "fine_bump_flat": 0.0,
                "fine_bump_dist": 0.14,
            },
            "pbr_outer": {
                "base": "terrain_pbr",
                "albedo_path": str(alb_out),
                "roughness_path": str(rgh_out),
                "grain_scale": 0.16,
                "grain_albedo": 0.28,
                "steep_from_min": 0.78,
                "steep_from_max": 0.46,
                "bump_scale": 0.28,
                "bump_rock": 0.56,
                "bump_flat": 0.0,
                "bump_dist": 1.05,
                "fine_bump_scale": 1.1,
                "fine_bump_str": 0.24,
                "fine_bump_flat": 0.0,
                "fine_bump_dist": 0.28,
            },
            "pbr_far": {
                "base": "terrain_pbr",
                "albedo_path": str(alb_far),
                "roughness_path": str(rgh_far),
                "grain_scale": 0.06,
                "grain_albedo": 0.20,
                "steep_from_min": 0.78,
                "steep_from_max": 0.46,
                "bump_scale": 0.10,
                "bump_rock": 0.40,
                "bump_flat": 0.0,
                "bump_dist": 2.2,
                "fine_bump_scale": 0.4,
                "fine_bump_str": 0.0,
                "fine_bump_flat": 0.0,
                "fine_bump_dist": 0.2,
            },
            "water": {
                "color": ([0.025, 0.065, 0.060] if biome == "moab_canyon" else [0.008, 0.024, 0.042]),
                "roughness": 0.036,
                "wave_strength": 0.24,
                "wave_scale": 0.14,
            },
        },
    }

    _, dt_c = run_cycles_metered(job, out_dir / f"{tag}_vista.json", meter_target=0.36, probe=True)
    brain_copy = None
    if copy_to_brain and BRAIN_ART_DIR.is_dir():
        dst = BRAIN_ART_DIR / cycles_png.name
        shutil.copy2(cycles_png, dst)
        brain_copy = str(dst)

    print(
        f"  [{tag}] 3-ring 19.2km (4.1M tris) + {len(scatters)} 3D scatter layers | "
        f"ANE={dt_q:.2f}s | PBR={dt_b:.2f}s | scatter={dt_sc:.2f}s | Cycles 1440x810={dt_c:.1f}s -> {brain_copy or cycles_png}",
        flush=True,
    )
    return {
        "tag": tag,
        "biome": biome,
        "query_s": round(dt_q, 2),
        "bake_s": round(dt_b, 2),
        "scatter_s": round(dt_sc, 2),
        "cycles_s": round(dt_c, 1),
        "total_s": round(time.perf_counter() - t0, 1),
        "out_png": str(cycles_png),
        "brain_copy": brain_copy,
        "streamer_ms": uw.timing_summary(),
    }


def run_vista_suite(out_dir: Path = DEFAULT_HERO_DIR / "vistas", seed: int = 42) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {}

    # 1) Real Moab 3DEP Redstone Canyon Panorama (2.1M 1.875m ANE tris + dipping Wingate/Navajo strata!)
    moab_tif = REPO / "build/test_3dep/USGS_13_n39w110.tif"
    with UnifiedWorld.from_geotiff(moab_tif, family="canyon", seed=seed) as uw_m:
        cx, cy = uw_m.find_hero_river_canyon()
        res["moab"] = render_vista_3d(uw_m, cx, cy, "moab_canyon", out_dir / "moab", "vista_1_moab_canyon", seed=seed)

    # 2) Nordic Fjord Coastal Mountain & Sea Panorama (2.1M 1.875m ANE tris + wind-drifted snow + fjord sea!)
    with UnifiedWorld.from_preset("fjords_coast", size=128, seed=seed) as uw_f:
        res["fjord"] = render_vista_3d(uw_f, 46560.0, 108000.0, "nordic_fjord", out_dir / "fjord", "vista_2_nordic_fjord", seed=seed, sea_level=0.0)

    # 3) Solaris Karst Knife-Edge Gorge Panorama (2.1M 1.875m ANE tris + p99=70 deg limestone ridges!)
    with UnifiedWorld.from_preset("solaris_archipelago", size=128, seed=seed) as uw_k:
        res["karst"] = render_vista_3d(uw_k, 70560.0, 79200.0, "karst_gorge", out_dir / "karst", "vista_3_karst_gorge", seed=seed)

    (out_dir / "vista_suite_report.json").write_text(json.dumps(res, indent=2) + "\n")
    print(f"VISTA SUITE COMPLETE -> {out_dir}", flush=True)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--suite", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    if a.suite:
        run_vista_suite(seed=a.seed)


if __name__ == "__main__":
    main()
