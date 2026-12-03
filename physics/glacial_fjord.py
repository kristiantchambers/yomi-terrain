#!/usr/bin/env python3
"""Step 4A: Full Top-Down Higher-Order Lateral-Drag Glacial Fjord Solver (`physics/glacial_fjord.py`).

Implements `02_replacements.md` §1 + `03_recovered_scouts.md` §4 verbatim across the FULL top-down stack:
  `960 m -> 240 m -> 30 m (Higher-Order Membrane-Stress Ice Flow + Herman Abrasion + Egholm Quarrying + Frost-Cracking)
   -> 7.5 m (ANE lv75 on walls/peaks + glacial basin polish) -> 1.875 m (ANE lv_walk Pass 1) -> 0.469 m (ANE lv_walk Pass 2)`

Usage:
    /Users/krisalberic/Code/Pilgrim/build/td-venv/bin/python -u physics/glacial_fjord.py --prove-4a
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from physics import engine as PH


def fit_valley_u_exponent(h: np.ndarray, dx_m: float, sea_level: float = 0.0) -> tuple[float, float]:
    """Fit Graf (1970) / Pattyn & Van Huele (1998) cross-valley power law `z - z0 = a |x - x0|^b`
    across the deepest glacial trough transects. V-valleys have `b ~ 1.0`, U-shaped glacial troughs `b ~ 1.5-2.0`."""
    H, W = h.shape
    bs = []
    # Probe horizontal & vertical transects through low trough cells (submerged or flat-floored valley bottom)
    z_p15 = float(np.percentile(h, 15))
    z_p75 = float(np.percentile(h, 75))
    if z_p75 - z_p15 < 80.0:
        return 1.0, 0.0
    for axis in (0, 1):
        arr = h if axis == 0 else h.T
        ny, nx = arr.shape
        for r in range(ny // 6, 5 * ny // 6, max(1, ny // 24)):
            prof = arr[r]
            i_min = int(np.argmin(prof))
            if i_min < 12 or i_min > nx - 13:
                continue
            z0 = float(prof[i_min])
            if z0 > z_p15 + 0.25 * (z_p75 - z_p15):
                continue
            for sign in (-1, 1):
                xs, zs = [], []
                z_prev = z0
                for step in range(1, min(42, nx // 3)):
                    j = i_min + sign * step
                    if j < 0 or j >= nx:
                        break
                    zj = float(prof[j])
                    if zj < z_prev - 25.0 and len(zs) > 4:
                        break
                    dz = zj - z0
                    if dz > 12.0:
                        xs.append(step * dx_m)
                        zs.append(dz)
                    z_prev = max(z_prev, zj)
                if len(xs) >= 6 and max(zs) > 120.0:
                    lx = np.log(np.array(xs, dtype=np.float64))
                    lz = np.log(np.array(zs, dtype=np.float64))
                    slope, _ = np.polyfit(lx, lz, 1)
                    if 0.6 <= slope <= 3.5:
                        bs.append(float(slope))
    if not bs:
        return 1.0, 0.0
    return float(np.median(bs)), float(np.percentile(bs, 75))


def _outer_blend_mask(ny: int, nx: int, frac: float = 0.10) -> np.ndarray:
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


def refine_fjord_full_stack(
    uw,
    cx: float,
    cy: float,
    sea_level: float = 0.0,
    seed: int = 42,
    cam_near_xy: tuple[float, float] | None = None,
) -> dict[str, object]:
    """FULL TOP-DOWN STACK (`960 -> 240 -> 30 -> 7.5 -> 1.875 -> 0.469 m`) on real `yomi_prime` PIN_FJORD!"""
    # 1) Query Level 3 (`30 m`, 512x512 = 15.36 km) straight from `960m -> G2 240m -> lv30`
    N30 = 512
    H30_init, ox30, oy30 = uw.query_centered(30.0, cx, cy, N30, N30)
    H30_init = H30_init.astype(np.float64)

    # Evaluate the continent's single `LithologyVolume` at `30 m`
    litho30 = PH.eval_lithology_surface(H30_init, ox30, oy30, 30.0, uw.world.lithology_cfg)
    hard30 = litho30["hardness"].astype(np.float64)

    # 2) Higher-Order Lateral-Drag Glacial Evolution on `30 m` (Cordonnier 2023 / Seddik 2009 / Herman 2015 / Egholm 2012)
    #    Adaptive ELA from local hypsometry (`[550, 950]` m) keeps alpine peaks & arêtes ice-free for Hales & Roering
    #    frost-cracking while valley-confined glacier ice (`350-950 m`, never hitting 1800 m clamp) carves parabolic U-troughs!
    t0 = time.perf_counter()
    ela_max = float(np.clip(np.percentile(H30_init, 48), 550.0, 950.0))
    hb = H30_init.copy()
    hm = np.zeros_like(H30_init)
    hi = np.zeros_like(H30_init)
    h30_ice_max = np.zeros_like(H30_init)
    for _ in range(8):
        gl_seg = PH.run_glacial_dynamics(
            hb, h_moraine=hm, h_ice=hi, dx_m=30.0,
            cfg=PH.GlacialConfig(
                steps=18, dt_yr=10.0, ela_m=ela_max, accum_max=0.68, ablation_grad=0.0028,
                glen_A=2.0e-4, slide_B=0.10, k_quarry=0.032, k_frost=0.020,
                moraine_ratio=0.22, sea_level=sea_level, calving_rate=0.06, sun_south_bias=0.25,
            ),
            hardness=hard30,
        )
        hb, hm, hi = gl_seg["h_bed"], gl_seg["h_moraine"], gl_seg["h_ice"]
        # Mass-conserving serac/crevasse dispersal prevents single-cell closed-pit advection spikes (> 950 m)
        hi_sm = ndimage.gaussian_filter(hi, sigma=1.3, mode="nearest")
        w_serac = np.clip((hi - 480.0) / 150.0, 0.0, 1.0)
        hi = (1.0 - w_serac) * hi + w_serac * hi_sm
        h30_ice_max = np.maximum(h30_ice_max, hi)

    #    Phase 2: Deglaciation / Retreat (`ELA >= 1200 m`, 36 steps) -> ice retreats into high cirques,
    #    exposing the drowned U-fjord & depositing marginal wall-toe talus & floor outwash!
    gl_ret = PH.run_glacial_dynamics(
        hb, h_moraine=hm, h_ice=hi, dx_m=30.0,
        cfg=PH.GlacialConfig(
            steps=36, dt_yr=350.0, ela_m=max(1200.0, ela_max + 450.0), accum_max=1.5, ablation_grad=0.009,
            glen_A=1.3e-4, slide_B=0.055, k_quarry=0.0020, k_frost=0.0045,
            moraine_ratio=0.28, sea_level=sea_level, calving_rate=0.45, sun_south_bias=0.25,
        ),
        hardness=hard30,
    )
    h30_bed = gl_ret["h_bed"]
    h30_mor = gl_ret["h_moraine"]
    h30_tot = h30_bed + h30_mor
    b_med, b_p75 = fit_valley_u_exponent(h30_tot, 30.0, sea_level=sea_level)
    print(f"  [Level 30m Glacial] 512x512 (ELA={ela_max:.0f}m) in {time.perf_counter()-t0:.1f}s | z=[{h30_tot.min():.0f},{h30_tot.max():.0f}]m | max_ice={h30_ice_max.max():.0f}m | cut_max={(H30_init - h30_bed).max():.0f}m | U-exp med={b_med:.2f} p75={b_p75:.2f}", flush=True)

    # 3) Level 4 (`30 m -> 7.5 m`, 768x768 = 5.76 km):
    #    ANE `lv75` FULL SIGNAL on steep granite walls/arêtes while preserving crisp glaciated cliff steepness (>35 deg),
    #    physics-only preservation of glacially-scoured U-trough floor, and smooth outer-10% blend to `h30`!
    N75 = 768
    m30 = N75 // 4  # 192 cells @ 30 m
    r0_30 = (N30 - m30) // 2
    c0_30 = (N30 - m30) // 2
    ox75 = ox30 + c0_30 * 30.0
    oy75 = oy30 + r0_30 * 30.0
    h30_sub = h30_tot[r0_30 : r0_30 + m30, c0_30 : c0_30 + m30]
    ice30_sub = h30_ice_max[r0_30 : r0_30 + m30, c0_30 : c0_30 + m30]

    t0 = time.perf_counter()
    h75_ane = uw.streamer.upsample_parent_75(h30_sub, ox75, oy75, family="fjords").astype(np.float64)
    h75_phys = ndimage.zoom(h30_sub, 4.0, order=3)
    ice75 = ndimage.zoom(ice30_sub, 4.0, order=1)
    # Preserve macro steepness of >35 deg glacially-sheared granite walls while adding high-frequency ANE crag detail!
    gy75, gx75 = np.gradient(h75_phys, 7.5)
    sl75 = np.degrees(np.arctan(np.hypot(gx75, gy75)))
    h75_ane_hf = h75_ane - ndimage.gaussian_filter(h75_ane, sigma=1.6, mode="nearest")
    w_steep = np.clip((sl75 - 32.0) / 14.0, 0.0, 1.0)
    h75_crisp = (1.0 - w_steep) * h75_ane + w_steep * (h75_phys + 0.85 * h75_ane_hf)
    wall_or_peak = np.clip((h75_phys - sea_level) / 28.0, 0.0, 1.0) * np.clip(
        np.maximum((sl75 - 12.0) / 16.0, 1.0 - ice75 / 120.0), 0.0, 1.0
    )
    h75 = (1.0 - wall_or_peak) * h75_phys + wall_or_peak * h75_crisp
    h75 = np.where(h75_phys <= sea_level - 1.0, np.minimum(h75, sea_level - 0.5), h75)
    # Outer 10% of `h75` blends smoothly to `h75_phys` (`h30`) so ZERO horizontal clipmap step seam appears!
    w_edge75 = _outer_blend_mask(N75, N75, frac=0.10)
    h75 = w_edge75 * h75 + (1.0 - w_edge75) * h75_phys
    print(f"  [Level 7.5m Fjord] ANE lv75 + Basin-Lock in {time.perf_counter()-t0:.1f}s | z=[{h75.min():.0f},{h75.max():.0f}]m", flush=True)

    # 4) Level 5 (`7.5 m -> 1.875 m`, 1280x1280 = 2.40 km): ANE `lv_walk` Pass 1 FULL SIGNAL on walls/peaks!
    t0 = time.perf_counter()
    N18_p = 320
    r0_75 = (N75 - N18_p) // 2
    c0_75 = (N75 - N18_p) // 2
    ox18 = ox75 + c0_75 * 7.5
    oy18 = oy75 + r0_75 * 7.5
    h75_sub = h75[r0_75 : r0_75 + N18_p, c0_75 : c0_75 + N18_p]
    h18_ane = uw.streamer.upsample_parent_walk(h75_sub, dx_fine=1.875, ox_m=ox18, oy_m=oy18, family="fjords").astype(np.float64)
    h18_phys = ndimage.zoom(h75_sub, 4.0, order=3)
    w18 = np.clip((h18_phys - sea_level) / 14.0, 0.0, 1.0) * _outer_blend_mask(N18_p * 4, N18_p * 4, frac=0.10)
    h18 = (1.0 - w18) * h18_phys + w18 * h18_ane
    h75[r0_75 : r0_75 + N18_p, c0_75 : c0_75 + N18_p] = h18.reshape(N18_p, 4, N18_p, 4).mean(axis=(1, 3))
    print(f"  [Level 1.875m Fjord] ANE lv_walk Pass 1 in {time.perf_counter()-t0:.1f}s | 1280x1280 (2.40km)", flush=True)

    # Sync evolved 7.5 m back into 30 m parent AFTER 1.875 m sync (outer 10% already matches h30_tot)
    h30_sync = h30_tot.copy()
    h30_sync[r0_30 : r0_30 + m30, c0_30 : c0_30 + m30] = h75.reshape(m30, 4, m30, 4).mean(axis=(1, 3))

    # 5) Level 6 (`1.875 m -> 0.46875 m`, 1024x1024 = 480 m foreground): ANE `lv_walk` Pass 2 FULL SIGNAL!
    t0 = time.perf_counter()
    N05_p = 256
    N18 = N18_p * 4
    if cam_near_xy is not None:
        c0_18 = int(np.clip(round((cam_near_xy[0] - ox18) / 1.875) - N05_p // 2, 0, N18 - N05_p))
        r0_18 = int(np.clip(round((cam_near_xy[1] - oy18) / 1.875) - N05_p // 2, 0, N18 - N05_p))
    else:
        r0_18 = (N18 - N05_p) // 2
        c0_18 = (N18 - N05_p) // 2
    ox05 = ox18 + c0_18 * 1.875
    oy05 = oy18 + r0_18 * 1.875
    h18_sub = h18[r0_18 : r0_18 + N05_p, c0_18 : c0_18 + N05_p]
    h05_ane = uw.streamer.upsample_parent_walk(h18_sub, dx_fine=0.46875, ox_m=ox05, oy_m=oy05, family="fjords").astype(np.float64)
    h05_phys = ndimage.zoom(h18_sub, 4.0, order=3)
    w05 = np.clip((h05_phys - sea_level) / 8.0, 0.0, 1.0) * _outer_blend_mask(N05_p * 4, N05_p * 4, frac=0.10)
    h05 = (1.0 - w05) * h05_phys + w05 * h05_ane
    print(f"  [Level 0.469m Fjord] ANE lv_walk Pass 2 in {time.perf_counter()-t0:.1f}s | 1024x1024 (480m)", flush=True)

    return {
        "30": (h30_sync, ox30, oy30),
        "7.5": (h75, ox75, oy75),
        "1.875": (h18, ox18, oy18),
        "0.46875": (h05, ox05, oy05),
        "u_exp_med": b_med,
        "u_exp_p75": b_p75,
        "ice_max_m": float(h30_ice_max.max()),
    }


def prove_4a_vs_yosemite(out_dir: Path) -> None:
    """Step 4A Proof: Full Top-Down Higher-Order Glacial Fjord at `PIN_FJORD` vs REAL 1m USGS 3DEP Yosemite Valley!"""
    from stage_f import pure_renderer as PR
    from stage_f.unified_world import UnifiedWorld

    out_dir.mkdir(parents=True, exist_ok=True)
    # Auto-locate a soaring 1000+ m NW glacial fjord valley inside `yomi_prime`'s `fjords` province!
    # Look for a steep alpine valley where a narrow trough sits right between 800-1300m peaks (within 2-3 km!),
    # NOT a 5 km wide low coastal bay!
    with UnifiedWorld.from_preset("yomi_prime", size=160, seed=42, mode_30m="unified_ane", g2_mode="ane") as uw:
        h960 = uw.world.h960
        best_score = -1e9
        best_rc = (30, 48)
        for r in range(12, 68):
            for c in range(20, 74):
                # Must be in a trough/fjord floor (low relative to immediate 3x3..5x5 walls!)
                patch3 = h960[r - 2 : r + 3, c - 2 : c + 3]
                z_lo = float(h960[r, c])
                z_hi = float(np.percentile(patch3, 95))
                if z_lo > 260.0 or z_hi < 750.0:
                    continue
                # Require steep walls on BOTH sides of the trough (north/south or east/west)
                n_w = float(h960[r - 3 : r, c - 2 : c + 3].max())
                s_w = float(h960[r + 1 : r + 4, c - 2 : c + 3].max())
                e_w = float(h960[r - 2 : r + 3, c + 1 : c + 4].max())
                w_w = float(h960[r - 2 : r + 3, c - 3 : c].max())
                pair_wall = max(min(n_w, s_w), min(e_w, w_w))
                sc = pair_wall + 0.4 * (z_hi - z_lo) - 0.8 * max(z_lo, 0.0)
                if sc > best_score:
                    best_score = sc
                    best_rc = (r, c)
        PIN_FJORD = ((best_rc[1] + 0.5) * 960.0, (best_rc[0] + 0.5) * 960.0)
        print(f"  [Auto PIN_FJORD] ({PIN_FJORD[0]/1000:.2f} km, {PIN_FJORD[1]/1000:.2f} km) | z960={h960[best_rc]:.0f}m | score={best_score:.0f}", flush=True)
        res = refine_fjord_full_stack(uw, PIN_FJORD[0], PIN_FJORD[1], sea_level=0.0, seed=42)
        H240, ox240, oy240 = uw.query_centered(240.0, PIN_FJORD[0], PIN_FJORD[1], 256, 256)
        H240 = H240.astype(np.float64)

    def _down2(H: np.ndarray, dx: float, ox: float, oy: float):
        ny, nx = H.shape
        ny2, nx2 = ny // 2, nx // 2
        return {"dx": dx * 2.0, "H": H[: 2 * ny2, : 2 * nx2].reshape(ny2, 2, nx2, 2).mean(axis=(1, 3)), "ox": ox, "oy": oy}

    h30, ox30, oy30 = res["30"]
    h75, ox75, oy75 = res["7.5"]
    h18, ox18, oy18 = res["1.875"]
    h05, ox05, oy05 = res["0.46875"]
    st_4a = PR.slope_band_stats(np.maximum(h75, 0.0), 7.5)

    rings_4a = [
        {"dx": 0.46875, "H": h05, "ox": ox05, "oy": oy05},
        _down2(h05, 0.46875, ox05, oy05),
        {"dx": 1.875, "H": h18, "ox": ox18, "oy": oy18},
        _down2(h18, 1.875, ox18, oy18),
        {"dx": 7.5, "H": h75, "ox": ox75, "oy": oy75},
        _down2(h75, 7.5, ox75, oy75),
        {"dx": 30.0, "H": h30, "ox": ox30, "oy": oy30},
        {"dx": 240.0, "H": H240, "ox": ox240, "oy": oy240},
    ]

    # Auto-align camera along the deepest glacial U-trough axis (so BOTH sheer 800-1100m granite walls frame the fjord!)
    xs75 = ox75 + (np.arange(h75.shape[1]) + 0.5) * 7.5
    ys75 = oy75 + (np.arange(h75.shape[0]) + 0.5) * 7.5
    XX, YY = np.meshgrid(xs75, ys75)
    # Find deepest trough cells in western/southern third vs eastern/northern third to align sightline straight UP the fjord!
    z_p12 = float(np.percentile(h75, 12))
    low_m = h75 <= max(z_p12, 15.0)
    # Determine principal axis of the low trough via covariance eigenvectors
    if low_m.sum() > 200:
        pts_xy = np.stack([XX[low_m] - PIN_FJORD[0], YY[low_m] - PIN_FJORD[1]], axis=1)
        cov = np.cov(pts_xy.T)
        evals, evecs = np.linalg.eigh(cov)
        axis_v = evecs[:, 1]  # major valley axis unit vector
        if axis_v[0] < 0:
            axis_v = -axis_v
        proj = pts_xy @ axis_v
        lo_idx = int(np.argmin(np.abs(proj - np.percentile(proj, 15))))
        hi_idx = int(np.argmin(np.abs(proj - np.percentile(proj, 85))))
        cam_x = float(pts_xy[lo_idx, 0] + PIN_FJORD[0])
        cam_y = float(pts_xy[lo_idx, 1] + PIN_FJORD[1])
        lk_x = float(pts_xy[hi_idx, 0] + PIN_FJORD[0])
        lk_y = float(pts_xy[hi_idx, 1] + PIN_FJORD[1])
    else:
        cam_x, cam_y = PIN_FJORD[0] - 1800.0, PIN_FJORD[1]
        lk_x, lk_y = PIN_FJORD[0] + 1600.0, PIN_FJORD[1]
    z_fl_f = max(0.0, float(np.percentile(h75, 8)))
    z_pk = float(np.percentile(h75, 95))
    # Set fjord water level slightly above deepest glacially-overdeepened trough floor (or sea_level=0 if submerged!)
    z_fjord_water = 0.0 if float(np.percentile(h75, 5)) < -2.0 else (z_fl_f + 18.0)
    cam_f = [cam_x, cam_y, z_fjord_water + max(240.0, 0.34 * (z_pk - z_fjord_water))]
    look_f = [lk_x, lk_y, z_fjord_water + max(140.0, 0.24 * (z_pk - z_fjord_water))]

    png_4a = out_dir / "step4a_fjord_pure.png"
    job_4a = PR.build_clipmap_job(
        rings_4a, png_4a, out_dir / "work_fjord_4a",
        cam_loc=cam_f, look_at=look_f, lens_mm=26.0, samples=48,
        sun_az_deg=235.0, sun_el_deg=24.0, sun_energy=4.2, gi_strength=0.56, exposure=-0.75,
        water_z=z_fjord_water,
    )
    dt_4a = PR.render_job_sequential(job_4a, out_dir / "work_fjord_4a" / "job.json")
    print(f"  Rendered STEP-4A FJORD in {dt_4a:.1f}s -> {png_4a}", flush=True)

    # Render REAL 1 m USGS 3DEP Yosemite Valley (`CA_YosemiteNP_2019_D19.tif`) through the EXACT same pure-clay job!
    yos_tifs = sorted((REPO / "build" / "test_3dep_1m" / "yosemite").glob("*.tif"))
    if yos_tifs:
        H_y_near, ox_yn, oy_yn = PR.load_3dep_1m_utm(yos_tifs[0], center_xy_frac=(0.48, 0.48), span_m=2048.0, dx_m=1.0)
        H_y_full, ox_yf, oy_yf = PR.load_3dep_1m_utm(yos_tifs[0], center_xy_frac=(0.50, 0.50), span_m=9200.0, dx_m=4.0)
        st_y = PR.slope_band_stats(H_y_full, 4.0)
        print(f"\n{'terrain (10 m grid)':<38} {'relief':>6} {'median':>7} {'<10':>6} {'10-25':>6} {'25-40':>6} {'40-60':>6} {'>60':>6}")
        print(PR.format_slope_row("REAL 1m 3DEP Yosemite Valley (4->10m)", st_y))
        print(PR.format_slope_row("STEP-4A HIGHER-ORDER FJORD (7.5->10m)", st_4a))
        png_y = out_dir / "ref_1m_3dep_yosemite_pure.png"
        # Auto-find the flat Yosemite Valley floor centerline at west end & east end so camera flies cleanly DOWN the U-valley!
        xs_y = ox_yf + (np.arange(H_y_full.shape[1]) + 0.5) * 4.0
        ys_y = oy_yf + (np.arange(H_y_full.shape[0]) + 0.5) * 4.0
        col_w = int(0.36 * H_y_full.shape[1])
        col_e = int(0.76 * H_y_full.shape[1])
        row_w = int(np.argmin(H_y_full[:, col_w]))
        row_e = int(np.argmin(H_y_full[:, col_e]))
        z_fl_w = float(H_y_full[row_w, col_w])
        z_fl_e = float(H_y_full[row_e, col_e])
        rings_y = [
            {"dx": 1.0, "H": H_y_near, "ox": ox_yn, "oy": oy_yn},
            _down2(H_y_near, 1.0, ox_yn, oy_yn),
            {"dx": 4.0, "H": H_y_full, "ox": ox_yf, "oy": oy_yf},
            _down2(H_y_full, 4.0, ox_yf, oy_yf),
        ]
        job_y = PR.build_clipmap_job(
            rings_y, png_y, out_dir / "work_yosemite_ref",
            cam_loc=[float(xs_y[col_w]), float(ys_y[row_w]), z_fl_w + 260.0],
            look_at=[float(xs_y[col_e]), float(ys_y[row_e]), z_fl_e + 180.0],
            lens_mm=26.0, samples=48, sun_az_deg=235.0, sun_el_deg=24.0, sun_energy=4.2, gi_strength=0.56, exposure=-0.75,
        )
        dt_y = PR.render_job_sequential(job_y, out_dir / "work_yosemite_ref" / "job.json")
        print(f"  Rendered REAL 1m 3DEP Yosemite Valley in {dt_y:.1f}s -> {png_y}", flush=True)
        PR.stitch_side_by_side(
            [
                (f"REAL 1m USGS 3DEP Yosemite Valley (pure clay, 0 effects, med={st_y['median']:.1f}deg, >60={st_y['gt60']:.1f}%)", png_y),
                (f"STEP-4A FULL-STACK HIGHER-ORDER FJORD (pure clay, U-exp={res['u_exp_med']:.2f}, med={st_4a['median']:.1f}deg, >60={st_4a['gt60']:.1f}%)", png_4a),
            ],
            out_dir / "step4a_fjord_vs_yosemite.png",
            "STEP 4A PURE GEOMETRY CLAY — REAL 1m YOSEMITE VALLEY vs FULL-STACK HIGHER-ORDER GLACIAL FJORD",
        )
        print(f"Wrote 4A comparison plate: {out_dir / 'step4a_fjord_vs_yosemite.png'}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prove-4a", action="store_true")
    ap.add_argument("--out-dir", default=str(REPO / "build" / "step4a_proof"))
    args = ap.parse_args()
    if args.prove_4a:
        prove_4a_vs_yosemite(Path(args.out_dir))


if __name__ == "__main__":
    main()
