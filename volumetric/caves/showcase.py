#!/usr/bin/env python3
"""Render 4 showcase-grade Blender Cycles Metal GPU views + watertight `.glb`/`.obj` exports from `volumetric/caves`.

Scenes:
  1) Real USGS 3DEP Canyonlands Karst X-Ray Cutaway (`01_karst_xray_3dep.png` + `.glb`)
  2) Real-Earth Karst Gallery / Stoping Chamber Interior w/ 1-px Adaptive Rock Strata (`02_karst_interior_strata.png` + `.glb/.obj`)
  3) Perforated Coastal Sea-Cave & Natural Rock Arch Looking Out to Sunlit Ocean (`03_sea_arch_daylight.png` + `.glb`)
  4) Volcanic Basalt Lava Tube with Sunlit Roof-Collapse Skylight & God-Ray Shaft (`04_lava_tube_skylight.png` + `.glb`)

Run:
  /Users/krisalberic/Code/Pilgrim/build/td-venv/bin/python -u volumetric/caves/showcase.py
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from volumetric.caves.engine import (  # noqa: E402
    ROCK_LIMESTONE,
    ROCK_VOLCANIC,
    CaveTile,
    generate_breakdown_boulders_ply,
)

BLENDER = Path("/opt/homebrew/bin/blender")
RENDER_SCRIPT = REPO / "volumetric/caves/render_blender.py"
OUT_DIR = REPO / "build/volumetric/showcase"
EXP_DIR = REPO / "build/exports/volumetric_caves"
ART_DIR = Path("/Users/krisalberic/.gemini/antigravity/brain/5320d3f7-d558-46db-8c6b-f5b04007b8b5")
TIF_3DEP = REPO / "build/test_3dep/USGS_13_n38w110.tif"


def load_3dep_window(size_px: int = 512, dx_m: float = 7.5, best_of: int = 5) -> np.ndarray:
    """Load a dramatic high-relief bare-earth USGS 3DEP canyon window in meters."""
    import rasterio
    from rasterio.crs import CRS
    from rasterio.transform import from_origin
    from rasterio.warp import Resampling, reproject

    half_m = 0.5 * size_px * dx_m
    cands = [(0.36, 0.55), (0.50, 0.50), (0.62, 0.42), (0.44, 0.35), (0.58, 0.65)][:best_of]
    best_h, best_score = None, -1.0
    with rasterio.open(TIF_3DEP) as ds:
        b = ds.bounds
        sc = float(ds.scales[0]) if (ds.scales and ds.scales[0]) else 1.0
        of = float(ds.offsets[0]) if ds.offsets else 0.0
        for fx, fy in cands:
            lat_c = b.bottom + fy * (b.top - b.bottom)
            lon_c = b.left + fx * (b.right - b.left)
            crs_laea = CRS.from_proj4(f"+proj=laea +lat_0={lat_c:.6f} +lon_0={lon_c:.6f} +datum=WGS84 +units=m +no_defs")
            dst = np.full((size_px, size_px), np.nan, dtype=np.float32)
            reproject(
                source=rasterio.band(ds, 1),
                destination=dst,
                src_transform=ds.transform,
                src_crs=ds.crs,
                src_nodata=ds.nodata,
                dst_transform=from_origin(-half_m, half_m, dx_m, dx_m),
                dst_crs=crs_laea,
                resampling=Resampling.bilinear,
            )
            dst = dst * sc + of
            if np.isnan(dst).any():
                med = float(np.nanmedian(dst))
                dst = np.where(np.isnan(dst), med, dst)
            gy, gx = np.gradient(dst.astype(np.float64), dx_m)
            sl = np.degrees(np.arctan(np.hypot(gx, gy)))
            score = float((dst.max() - dst.min()) * np.percentile(sl, 92))
            if score > best_score:
                best_score, best_h = score, dst.astype(np.float64)
    assert best_h is not None
    # Shift base above 0 so canyon elevation & cave depth stay well above sea/negative noise
    best_h = best_h - float(best_h.min()) + 120.0
    print(f"3DEP 7.5m canyon patch ({size_px}x{size_px}): relief={best_h.max() - best_h.min():.1f}m [{best_h.min():.1f}..{best_h.max():.1f}m]", flush=True)
    return best_h


def _run_blender(job: dict, json_path: Path, retries: int = 2) -> None:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(job, indent=2) + "\n")
    for attempt in range(retries):
        t0 = time.time()
        r = subprocess.run([str(BLENDER), "-b", "-P", str(RENDER_SCRIPT), "--", str(json_path)],
                           capture_output=True, text=True)
        if r.returncode == 0:
            print(f"  rendered {Path(job['out']).name} in {time.time() - t0:.1f}s", flush=True)
            return
        if attempt + 1 < retries and r.returncode == -6:
            print(f"  retrying {json_path.name} after transient Blender Metal rc=-6...", flush=True)
            continue
        print(r.stdout[-1500:], flush=True)
        print(r.stderr[-1500:], flush=True)
        raise RuntimeError(f"Blender failed (rc={r.returncode}) on {json_path.name}")


def run_cycles_metered(
    job: dict,
    json_path: Path,
    meter_target: float = 0.34,
    probe: bool = True,
) -> Path:
    """Auto-meter Cycles AgX exposure via a fast 320x200 16-sample probe, then render final frame."""
    if probe:
        pjob = json.loads(json.dumps(job))
        pjob["resolution"] = [320, 200]
        pjob["samples"] = 16
        pjob["dicing_rate"] = 3.5
        pjob["max_subdivisions"] = 5
        probe_png = json_path.with_suffix(".probe.png")
        pjob["out"] = str(probe_png)
        _run_blender(pjob, json_path.with_suffix(".probe.json"))
        arr = np.asarray(Image.open(probe_png).convert("RGB"), dtype=np.float32) / 255.0
        lum = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
        valid = lum[lum > 0.015]
        if len(valid) < 50:
            valid = lum.ravel()
        p75 = float(np.percentile(valid, 75))
        exp_old = float(job.get("exposure", 0.0))
        exp_new = float(np.clip(exp_old + math.log2(max(meter_target, 0.03) / max(p75, 0.008)), -3.5, 5.5))
        job["exposure"] = exp_new
        print(f"  metered {json_path.stem}: p75={p75:.3f} -> exposure {exp_old:+.2f} -> {exp_new:+.2f}", flush=True)
    _run_blender(job, json_path)
    return Path(job["out"])


def _air_margin(tile: CaveTile, px: float, py_north: float, pz_up: float) -> float:
    """Signed air clearance at Blender Z-up point (m, > 0 means open air either in cave or above ground)."""
    g = tile.ground_at(px, py_north)
    air_above = pz_up - g
    v = float(tile.void_field(px, pz_up, py_north, 1, 1, 1, 1.0)[0, 0, 0])
    return max(air_above, -v)


def clear_sightline(tile: CaveTile, cam_zup: np.ndarray, look_zup: np.ndarray, min_clear: float = 0.45, n_pts: int = 24) -> tuple[bool, float]:
    """Verify camera + ray path stays strictly inside open air (cave void or above ground)."""
    worst = 1e9
    for t in np.linspace(0.0, 0.90, n_pts):
        p = (1.0 - t) * cam_zup + t * look_zup
        m = _air_margin(tile, float(p[0]), float(p[1]), float(p[2]))
        worst = min(worst, m)
        if m < min_clear:
            return False, worst
    return True, worst


def render_scene_1_and_2_real_karst() -> tuple[Path, Path]:
    """Scene 1 (USGS 3DEP Karst X-Ray) + Scene 2 (Real-Earth Karst Passage/Hall with 1-px Rock Displacement)."""
    print("\n=== Scene 1 & 2: Real USGS 3DEP Canyonlands Karst ===", flush=True)
    H = load_3dep_window(size_px=512, dx_m=7.5)
    n, margin, dx = 256, 128, 7.5
    tile = None
    for tx, ty in ((0, 1), (1, 2), (2, 3), (3, 1)):
        cand = CaveTile.grow_from_heightfield(H, n=n, margin=margin, dx=dx, rock=ROCK_LIMESTONE, tx=tx, ty=ty)
        if tile is None or (cand.stats.halls > tile.stats.halls) or (cand.stats.halls == tile.stats.halls and cand.stats.passages_km > tile.stats.passages_km):
            tile = cand
    assert tile is not None
    st = tile.stats
    segs = tile.segments(world_frame=True)
    halls = tile.halls(world_frame=True)
    print(
        f"  grown tile: {st.passages_km:.1f}km | {len(segs)} segs | {len(halls)} halls "
        f"(tallest={st.tallest_hall_m:.1f}m) | {st.mouths} mouths | {st.seconds:.2f}s",
        flush=True,
    )

    # --- Scene 1: Karst X-Ray Cutaway ---
    s1_dir = OUT_DIR / "scene1"
    s1_dir.mkdir(parents=True, exist_ok=True)
    # Pick the densest 840 x 840 m window in the tile (multi-level karst trunk + tributaries) at crisp 2.2 m resolution
    best_cnt, best_xy = -1, (960.0, 960.0)
    for gx in (540.0, 780.0, 960.0, 1140.0, 1380.0):
        for gz in (540.0, 780.0, 960.0, 1140.0, 1380.0):
            cnt = int(((np.abs(segs[:, 0] - gx) < 420.0) & (np.abs(segs[:, 1] - gz) < 420.0)).sum())
            if cnt > best_cnt:
                best_cnt, best_xy = cnt, (gx, gz)
    cx_b, cz_b = best_xy
    rx0, rx1 = cx_b - 420.0, cx_b + 420.0
    rz0, rz1 = cz_b - 420.0, cz_b + 420.0
    in_r = (segs[:, 0] >= rx0) & (segs[:, 0] <= rx1) & (segs[:, 1] >= rz0) & (segs[:, 1] <= rz1)
    y_lo = max(float(segs[in_r, 2].min()) - 12.0 if in_r.any() else -20.0, -25.0)
    y_hi = min(float(H.max()) + 10.0, float(segs[in_r, 2].max()) + 35.0) if in_r.any() else float(H.max()) + 10.0

    caves_ply = s1_dir / "karst_network.ply"
    glb_1 = EXP_DIR / "karst_3dep_network.glb"
    m1 = tile.extract_mesh(
        (rx0, y_lo, rz0, rx1, y_hi, rz1),
        step_m=2.2,
        mode="void",
        export_ply=caves_ply,
        export_glb=glb_1,
        ply_elevation_color=True,
        taubin_iters=2,
    )
    print(f"  Scene 1 void mesh ({best_cnt} segs in box): {m1['faces']} tris -> {glb_1.name}", flush=True)

    terrain_npz = s1_dir / "terrain.npz"
    np.savez_compressed(terrain_npz, H=H.astype(np.float32))
    # Height over sub-region so camera frames both canyon terrain and deep subterranean network cleanly
    cx_m, cy_m = 0.5 * (rx0 + rx1), 0.5 * (rz0 + rz1)
    hm = float(tile.ground_at(cx_m, cy_m))
    span = rx1 - rx0
    cam1 = [cx_m - 0.85 * span, cy_m - 0.85 * span, hm + 0.42 * span]
    tgt1 = [cx_m, cy_m, 0.38 * y_lo + 0.62 * hm]
    out1 = OUT_DIR / "01_karst_xray_3dep.png"
    job1 = {
        "resolution": [1280, 800],
        "samples": 64,
        "bounces": 4,
        "out": str(out1),
        "world": {"type": "color", "color": [0.04, 0.055, 0.075], "strength": 1.0},
        "camera": {"type": "PERSP", "lens": 28.0, "location": cam1, "look_at": tgt1, "clip": [1.0, 20000.0]},
        "lights": [
            {"type": "SUN", "rotation_deg": [42.0, 0.0, -35.0], "energy": 3.8, "angle_deg": 2.0, "color": [1.0, 0.96, 0.88]},
            {"type": "SUN", "rotation_deg": [68.0, 0.0, 145.0], "energy": 1.2, "angle_deg": 8.0, "color": [0.68, 0.82, 1.0]},
        ],
        "material_params": {
            "glow": {"emission": 1.35},
            "ghost": {"alpha": 0.19, "rock": [0.58, 0.36, 0.25], "grass": [0.34, 0.34, 0.20]},
        },
        "meshes": [{"path": str(caves_ply), "material": "glow", "smooth": True}],
        "heightfield": {
            "npz": str(terrain_npz),
            "key": "H",
            "dx": dx,
            "origin": [tile.x0 - margin * dx, tile.z0 - margin * dx],
            "region": [rx0, rz0, rx1, rz1],
            "material": "ghost",
        },
    }
    run_cycles_metered(job1, s1_dir / "job.json", meter_target=0.35, probe=True)

    # --- Scene 2: Inside Karst Canyon / Breakdown Hall with 1-px Adaptive Rock Strata ---
    s2_dir = OUT_DIR / "scene2"
    s2_dir.mkdir(parents=True, exist_ok=True)
    # Search wide galleries (`W >= 6m, H >= 5m`) with long unobstructed diagonal sightlines (>= 32m)
    cand_idx = np.argsort(-(segs[:, 6] * segs[:, 7]))
    chosen = None
    for idx in cand_idx[:900]:
        s = segs[idx]
        if s[6] < 6.0 or s[7] < 5.0:
            continue
        p0 = s[0:3].copy()
        p1 = s[3:6].copy()
        if not (140.0 < p0[0] < 1780.0 and 140.0 < p0[1] < 1780.0):
            continue
        ok_col, fl_z, rf_z = tile.column(float(p0[0]), float(p0[2]) + 1.0, float(p0[1]), reach=40.0)
        if not ok_col or fl_z < -1e6:
            continue
        dir_v = p1 - p0
        dir_xy = np.array([dir_v[0], dir_v[1], 0.0])
        nl = float(np.linalg.norm(dir_xy))
        if nl < 0.2:
            continue
        dir_u = dir_xy / nl
        for sign in (1.0, -1.0):
            cam_c = np.array([p0[0], p0[1], fl_z + 1.85])
            look_c = cam_c + sign * dir_u * 34.0 + np.array([0.0, 0.0, 2.0])
            if cam_c[2] > tile.ground_at(cam_c[0], cam_c[1]) - 4.0:
                continue
            ok, worst = clear_sightline(tile, cam_c, look_c, min_clear=1.2, n_pts=24)
            if ok:
                chosen = (int(idx), cam_c, look_c, dir_u * sign, s[6], s[7], worst)
                break
        if chosen is not None:
            break

    assert chosen is not None, "Could not find clear interior karst camera"
    c_idx, cam2, look2, fwd2, w2, h2, clear2 = chosen
    print(f"  Scene 2 camera @ seg#{c_idx}: W={w2:.1f}m H={h2:.1f}m clear={clear2:.2f}m", flush=True)

    far2 = cam2 + fwd2 * 48.0
    pts2 = np.stack([cam2, far2])
    b_lo = pts2.min(axis=0) - np.array([36.0, 36.0, 18.0])
    b_hi = pts2.max(axis=0) + np.array([36.0, 36.0, 28.0])
    box2_world = (float(b_lo[0]), float(b_lo[2]), float(b_lo[1]), float(b_hi[0]), float(b_hi[2]), float(b_hi[1]))

    rock2_ply = s2_dir / "karst_walls.ply"
    glb_2 = EXP_DIR / "karst_passage.glb"
    obj_2 = EXP_DIR / "karst_passage.obj"
    m2 = tile.extract_mesh(
        box2_world,
        step_m=0.35,
        mode="carved",
        export_ply=rock2_ply,
        export_glb=glb_2,
        export_obj=obj_2,
        taubin_iters=6,
        surface_attrs=True,
    )
    rock2_npz = tile.export_rock_structure(box2_world, s2_dir / "rock.npz", h_und=0.5)
    print(f"  Scene 2 carved gallery: {m2['faces']} tris | {glb_2.name} + {obj_2.name}", flush=True)

    # Strictly ground breakdown boulders onto exact carved passage floors via `tile.column(...)`!
    in_b = (
        (segs[:, 0] >= b_lo[0] + 6) & (segs[:, 0] <= b_hi[0] - 6) &
        (segs[:, 1] >= b_lo[1] + 6) & (segs[:, 1] <= b_hi[1] - 6) &
        (segs[:, 2] >= b_lo[2] + 2) & (segs[:, 2] <= b_hi[2] - 2)
    )
    sub_segs = segs[in_b][::3]
    grounded_c, grounded_w = [], []
    for sb in sub_segs:
        ok_b, fl_b, _ = tile.column(float(sb[0]), float(sb[2]) + 1.0, float(sb[1]), reach=35.0)
        if ok_b and fl_b > -1e6:
            grounded_c.append([float(sb[0]), float(sb[1]), fl_b])
            grounded_w.append(float(sb[6]))
    boulders_ply = None
    if grounded_c:
        boulders_ply = generate_breakdown_boulders_ply(
            np.asarray(grounded_c), np.asarray(grounded_w), s2_dir / "boulders.ply", seed=c_idx + 17, avoid_xyz=cam2, clear=10.0,
        )

    # Side-angled explorer spot (casts crisp grazing shadows across strata ledges!) + deep distance lights
    side2 = np.array([-fwd2[1], fwd2[0], 0.0])
    lamp_pos = cam2 + fwd2 * 2.5 + side2 * 2.6 + np.array([0.0, 0.0, 1.4])
    if _air_margin(tile, float(lamp_pos[0]), float(lamp_pos[1]), float(lamp_pos[2])) < 0.4:
        lamp_pos = cam2 + fwd2 * 1.5 + np.array([0.0, 0.0, 0.8])
    lights2 = [
        {"type": "SPOT", "location": lamp_pos.tolist(), "look_at": (cam2 + fwd2 * 24.0 + np.array([0.0, 0.0, 0.8])).tolist(),
         "energy": 2400.0, "size": 0.35, "spot_deg": 98.0, "blend": 0.75, "color": [1.0, 0.90, 0.74]},
    ]
    for dist_d, off_s, en_d, col_d in (
        (14.0, -2.0, 550.0, [1.0, 0.92, 0.78]),
        (26.0, 2.2, 950.0, [0.94, 0.90, 0.84]),
        (40.0, 0.0, 1400.0, [0.76, 0.86, 1.0]),
    ):
        lp = cam2 + fwd2 * dist_d + side2 * off_s + np.array([0.0, 0.0, 1.6])
        if _air_margin(tile, float(lp[0]), float(lp[1]), float(lp[2])) > 0.3:
            lights2.append({"type": "POINT", "location": lp.tolist(), "energy": en_d, "size": 0.9, "color": col_d, "hidden": True})

    out2 = OUT_DIR / "02_karst_interior_strata.png"
    meshes2 = [{"path": str(rock2_ply), "displace": True, "pixel": 1.4, "smooth_angle": 54.0}]
    if boulders_ply is not None:
        meshes2.append({"path": str(boulders_ply), "material": "limestone", "smooth_angle": 42.0})
    job2 = {
        "resolution": [1280, 800],
        "samples": 80,
        "bounces": 6,
        "dicing_rate": 2.0,
        "max_subdivisions": 8,
        "out": str(out2),
        "rock": str(rock2_npz),
        "world": {"type": "color", "color": [0.015, 0.017, 0.020], "strength": 1.0},
        "camera": {"type": "PERSP", "lens": 20.0, "location": cam2.tolist(), "look_at": look2.tolist(), "clip": [0.1, 1000.0]},
        "lights": lights2,
        "material_params": {
            "limestone": {"fracture": 0.42, "partings": 0.14, "streaks": 0.42, "patina": 0.40,
                          "grain_bump": 0.36, "sediment": [0.27, 0.23, 0.19]},
        },
        "meshes": meshes2,
    }
    run_cycles_metered(job2, s2_dir / "job.json", meter_target=0.28, probe=True)
    return out1, out2


def render_scene_3_sea_arch() -> Path:
    """Scene 3: Perforated Coastal Sea-Cave Natural Rock Arch Looking Out to Sunlit Ocean & Sky."""
    print("\n=== Scene 3: Coastal Sea-Cave Natural Arch ===", flush=True)
    s3_dir = OUT_DIR / "scene3"
    s3_dir.mkdir(parents=True, exist_ok=True)

    # Borrow real 3DEP rocky relief so the coastal headland has natural craggy bluffs & spurs (not a flat box wall!)
    h_ref = load_3dep_window(size_px=512, dx_m=7.5, best_of=2)
    h_detail = h_ref - ndimage.gaussian_filter(h_ref, 5.0)
    h_detail = np.clip(h_detail / max(float(h_detail.std()), 1.0), -2.2, 2.2) * 5.5

    n, margin, dx = 256, 128, 7.5
    side = n + 2 * margin
    xs = (np.arange(side) - margin + 0.5) * dx
    zs = (np.arange(side) - margin + 0.5) * dx
    zz, xx = np.meshgrid(zs, xs, indexing="ij")

    # Natural meandering coastal headland promontories (~38-48 m craggy crest, ~46-58 m width) so sky + cliff top frame the arch!
    wob1 = 16.0 * np.sin(xx / 95.0) + 7.0 * np.cos(xx / 37.0)
    wob2 = 14.0 * np.cos(xx / 88.0) + 6.0 * np.sin(xx / 41.0)
    hw1 = 24.0 + 4.5 * np.sin(xx / 45.0)
    hw2 = 25.0 + 4.5 * np.cos(xx / 50.0)
    d1 = np.abs(zz - (740.0 + wob1))
    d2 = np.abs(zz - (1080.0 + wob2))
    taper_x = np.clip((xx - 640.0) / 80.0, 0.0, 1.0) * np.clip((1290.0 - xx) / 40.0, 0.0, 1.0)
    # Steep rocky bluff profile (flat-ish rugged plateau top ~42m sloping steeply into ocean over ~18m)
    fin1 = -10.0 + 54.0 * np.clip((hw1 + 8.0 - d1) / 14.0, 0.0, 1.0) * taper_x
    fin2 = -10.0 + 56.0 * np.clip((hw2 + 8.0 - d2) / 14.0, 0.0, 1.0) * taper_x
    mainland = -10.0 + 60.0 * np.clip((xx - 1220.0 + 25.0 * np.sin(zz / 140.0)) / 32.0, 0.0, 1.0)
    H_coast = np.maximum.reduce([mainland, fin1, fin2])
    rock_mask = np.clip((H_coast + 2.0) / 16.0, 0.0, 1.0)
    H_coast = (H_coast + rock_mask * h_detail).astype(np.float64)

    # Search across deterministic seeds for the widest, tallest coastal sea-arch (`W * H` maximal)
    best_tile_arch = None
    for tx, ty in ((1, 1), (0, 0), (3, 2), (4, 1), (2, 4), (5, 3)):
        cand = CaveTile.grow_from_heightfield(H_coast, n=n, margin=margin, dx=dx, rock=-1, coast_rock=ROCK_LIMESTONE, sea=0.0, tx=tx, ty=ty)
        if cand.stats.arches < 1:
            continue
        segs_c = cand.segments(world_frame=True)
        for br in np.unique(segs_c[:, 13]).astype(int):
            bsegs = segs_c[segs_c[:, 13] == br]
            if len(bsegs) < 3:
                continue
            pts = np.vstack([bsegs[:, 0:3], bsegs[-1:, 3:6]])
            g0 = cand.ground_at(float(pts[0, 0]), float(pts[0, 1]))
            g1 = cand.ground_at(float(pts[-1, 0]), float(pts[-1, 1]))
            gmid = cand.ground_at(float(pts[len(pts) // 2, 0]), float(pts[len(pts) // 2, 1]))
            span_len = float(np.linalg.norm(pts[-1, :2] - pts[0, :2]))
            if g0 < 3.0 and g1 < 3.0 and gmid > 16.0 and 18.0 <= span_len <= 78.0:
                score = float(bsegs[:, 6].mean() * bsegs[:, 7].mean())
                if best_tile_arch is None or score > best_tile_arch[0]:
                    best_tile_arch = (score, tx, ty, cand, br, pts, bsegs)
    assert best_tile_arch is not None, "Could not identify wide coastal sea arch"
    _, tx_a, ty_a, tile, arch_br, arch_pts, arch_segs = best_tile_arch
    print(f"  widest sea arch at (tx={tx_a}, ty={ty_a}) arch#{arch_br}: W={arch_segs[:,6].mean():.1f}m H={arch_segs[:,7].mean():.1f}m", flush=True)
    p_start = arch_pts[0]
    p_end = arch_pts[-1]
    axis_xy = (p_end[:2] - p_start[:2])
    axis_u = axis_xy / max(float(np.linalg.norm(axis_xy)), 1e-9)
    side_u = np.array([-axis_u[1], axis_u[0]])

    # Stand just over the ocean (`-36m` back, slight `2.5m` offset) looking straight THROUGH the arch to sunlit ocean & sky while framing cliff top!
    cam3 = np.array([p_start[0] - axis_u[0] * 36.0 + side_u[0] * 2.5, p_start[1] - axis_u[1] * 36.0 + side_u[1] * 2.5, 4.8], dtype=np.float64)
    look3 = np.array([p_end[0] + axis_u[0] * 14.0, p_end[1] + axis_u[1] * 14.0, 9.5], dtype=np.float64)
    if not clear_sightline(tile, cam3, look3, min_clear=0.2)[0]:
        cam3 = np.array([p_end[0] + axis_u[0] * 36.0 - side_u[0] * 2.5, p_end[1] + axis_u[1] * 36.0 - side_u[1] * 2.5, 4.8], dtype=np.float64)
        look3 = np.array([p_start[0] - axis_u[0] * 14.0, p_start[1] - axis_u[1] * 14.0, 9.5], dtype=np.float64)
        axis_u = -axis_u

    ok3, clr3 = clear_sightline(tile, cam3, look3, min_clear=0.2)
    print(f"  Scene 3 arch#{arch_br}: span={np.linalg.norm(p_end[:2]-p_start[:2]):.1f}m | W={arch_segs[:,6].mean():.1f}m H={arch_segs[:,7].mean():.1f}m | ok={ok3} clr={clr3:.2f}m", flush=True)

    mid_arch = 0.5 * (p_start + p_end)
    box3_world = (
        float(mid_arch[0] - 110.0), -6.0, float(mid_arch[1] - 110.0),
        float(mid_arch[0] + 110.0), float(H_coast.max()) + 6.0, float(mid_arch[1] + 110.0),
    )
    arch_ply = s3_dir / "sea_arch_rock.ply"
    arch_top_ply = s3_dir / "sea_arch_top.ply"
    glb_3 = EXP_DIR / "sea_cave_arch.glb"
    m3 = tile.extract_mesh(
        box3_world,
        step_m=0.50,
        mode="carved",
        export_ply=arch_ply,
        split_surface_ply=arch_top_ply,
        export_glb=glb_3,
        taubin_iters=5,
        surface_attrs=True,
    )
    rock3_npz = tile.export_rock_structure(box3_world, s3_dir / "rock.npz", h_und=0.5)
    print(f"  Scene 3 mesh: {m3['faces']} tris -> {glb_3.name}", flush=True)

    az_look = math.degrees(math.atan2(axis_u[1], axis_u[0]))
    out3 = OUT_DIR / "03_sea_arch_daylight.png"
    meshes3 = [{"path": str(arch_ply), "displace": True, "pixel": 1.5, "smooth_angle": 50.0}]
    if arch_top_ply.exists():
        meshes3.append({"path": str(arch_top_ply), "material": "terrain", "smooth": True})
    job3 = {
        "resolution": [1280, 800],
        "samples": 80,
        "bounces": 6,
        "dicing_rate": 2.0,
        "max_subdivisions": 8,
        "exposure": -1.8,
        "out": str(out3),
        "rock": str(rock3_npz),
        "world": {
            "type": "sky",
            "strength": 0.14,
            "params": {"sun_elevation": math.radians(24.0), "sun_rotation": math.radians(az_look + 48.0)},
        },
        "camera": {"type": "PERSP", "lens": 22.0, "location": cam3.tolist(), "look_at": look3.tolist(), "clip": [0.2, 10000.0]},
        "lights": [
            {"type": "SUN", "rotation_deg": [64.0, 0.0, az_look + 52.0], "energy": 3.0, "angle_deg": 0.8, "color": [1.0, 0.92, 0.78]},
        ],
        "material_params": {
            "terrain": {"rock": [0.34, 0.29, 0.23], "grass": [0.16, 0.23, 0.10]},
            "limestone": {"fracture": 0.45, "partings": 0.20, "patina": 0.42, "streaks": 0.35,
                          "bed_tones": [[0.38, 0.32, 0.25], [0.33, 0.28, 0.22], [0.28, 0.24, 0.19], [0.23, 0.20, 0.16]]},
            "water": {"color": [0.015, 0.055, 0.085]},
        },
        "meshes": meshes3,
        "planes": [{"rect": [mid_arch[0] - 900.0, mid_arch[1] - 900.0, mid_arch[0] + 900.0, mid_arch[1] + 900.0, 0.0], "material": "water"}],
    }
    run_cycles_metered(job3, s3_dir / "job.json", meter_target=0.34, probe=True)
    return out3


def render_scene_4_lava_tube() -> Path:
    """Scene 4: Volcanic Basalt Lava Tube with Sunlit Roof-Collapse Skylight & Volumetric Shaft."""
    print("\n=== Scene 4: Volcanic Basalt Lava Tube w/ Skylight ===", flush=True)
    s4_dir = OUT_DIR / "scene4"
    s4_dir.mkdir(parents=True, exist_ok=True)

    h_ref = load_3dep_window(size_px=512, dx_m=7.5, best_of=3)
    h_detail = h_ref - ndimage.gaussian_filter(h_ref, 6.0)
    h_detail = np.clip(h_detail / max(float(h_detail.std()), 1.0), -2.2, 2.2) * 4.0

    n, margin, dx = 256, 128, 7.5
    side = n + 2 * margin
    xs = (np.arange(side) - margin + 0.5) * dx
    zs = (np.arange(side) - margin + 0.5) * dx
    zz, xx = np.meshgrid(zs, xs, indexing="ij")
    H_volc = (320.0 - 0.13 * xx - 0.07 * np.abs(zz - 960.0) + h_detail).astype(np.float64)

    tile = CaveTile.grow_from_heightfield(H_volc, n=n, margin=margin, dx=dx, rock=ROCK_VOLCANIC, tx=3, ty=1)
    segs = tile.segments(world_frame=True)
    print(f"  lava tile: lava_tubes={tile.stats.lava_tubes}, mouths={tile.stats.mouths}, segs={len(segs)}", flush=True)
    assert tile.stats.lava_tubes >= 1 and len(segs) > 10

    # Find an isolated skylight collapse (`open > 0.5`) viewed from strictly UNDER a solid basalt roof (`open < 0.5` & roof < ground - 1.5m)!
    opns_idx = np.where((segs[:, 11] > 0.5) & (segs[:, 0] > 240.0) & (segs[:, 0] < 1680.0) & (segs[:, 1] > 240.0) & (segs[:, 1] < 1680.0))[0]
    best_sky = None
    for idx in opns_idx:
        s = segs[idx]
        br = s[13]
        bsegs = segs[segs[:, 13] == br]
        loc = int(np.argmin(np.linalg.norm(bsegs[:, 0:2] - s[0:2], axis=1)))
        for delta in (-4, 4, -5, 5, -3, 3, -6, 6):
            j = loc + delta
            if 0 <= j < len(bsegs) and bsegs[j, 11] < 0.5:
                cx_p, cy_p, cz_p = float(bsegs[j, 0]), float(bsegs[j, 1]), float(bsegs[j, 2])
                ok_c, fl_c, rf_c = tile.column(cx_p, cz_p + 1.5, cy_p, reach=25.0)
                g_cam = tile.ground_at(cx_p, cy_p)
                if not ok_c or fl_c < -1e6 or rf_c > g_cam - 1.5 or rf_c > 1e6:
                    continue
                cam_p = np.array([cx_p, cy_p, fl_c + 1.75])
                sky_p = s[0:3].copy() + np.array([0.0, 0.0, 2.2])
                dist = float(np.linalg.norm(sky_p - cam_p))
                if 14.0 <= dist <= 38.0:
                    ok, clr = clear_sightline(tile, cam_p, sky_p, min_clear=0.4, n_pts=20)
                    if ok:
                        # Prefer cameras solidly enclosed by dark roof (`g_cam - rf_c` large) + wide skylight!
                        score = float(s[6]) * clr * min(g_cam - rf_c, 6.0)
                        if best_sky is None or score > best_sky[0]:
                            best_sky = (score, cam_p, sky_p, s, g_cam - rf_c)
    assert best_sky is not None, "Could not place roofed lava tube camera with clear skylight sightline"
    _, cam4, look4, s_sky, roof_thick = best_sky
    print(f"  Scene 4 roofed skylight cam: W={s_sky[6]:.1f}m H={s_sky[7]:.1f}m roof={roof_thick:.1f}m dist={np.linalg.norm(look4-cam4):.1f}m", flush=True)

    mid4 = 0.5 * (cam4 + look4)
    g_sky = tile.ground_at(float(look4[0]), float(look4[1]))
    box4_world = (
        float(mid4[0] - 54.0), float(mid4[2] - 18.0), float(mid4[1] - 54.0),
        float(mid4[0] + 54.0), float(g_sky + 10.0), float(mid4[1] + 54.0),
    )
    tube_ply = s4_dir / "lava_tube.ply"
    tube_top_ply = s4_dir / "lava_top.ply"
    glb_4 = EXP_DIR / "lava_tube_skylight.glb"
    m4 = tile.extract_mesh(
        box4_world,
        step_m=0.35,
        mode="carved",
        export_ply=tube_ply,
        split_surface_ply=tube_top_ply,
        export_glb=glb_4,
        taubin_iters=5,
        surface_attrs=True,
    )
    print(f"  Scene 4 carved basalt tube: {m4['faces']} tris -> {glb_4.name}", flush=True)

    # Ground collapsed basalt boulders directly beneath the skylight using `tile.column(...)`
    ok_sf, fl_sf, _ = tile.column(float(s_sky[0]), float(s_sky[2]) + 1.0, float(s_sky[1]), reach=20.0)
    z_fl = fl_sf if (ok_sf and fl_sf > -1e6) else float(s_sky[2]) - 0.25
    b_centers = np.array([
        [float(s_sky[0]), float(s_sky[1]), z_fl],
        [float(s_sky[0]) + 2.2, float(s_sky[1]) - 1.6, z_fl],
        [float(s_sky[0]) - 2.0, float(s_sky[1]) + 1.8, z_fl],
    ])
    boulders4 = generate_breakdown_boulders_ply(
        b_centers, np.array([float(s_sky[6])] * 3), s4_dir / "basalt_rubble.ply", seed=404, avoid_xyz=cam4, clear=8.0,
    )

    out4 = OUT_DIR / "04_lava_tube_skylight.png"
    meshes4 = [{"path": str(tube_ply), "material": "limestone", "smooth_angle": 44.0}]
    if tube_top_ply.exists():
        meshes4.append({"path": str(tube_top_ply), "material": "terrain", "smooth": True})
    if boulders4 is not None:
        meshes4.append({"path": str(boulders4), "material": "limestone", "smooth_angle": 36.0})

    # Aim angled sunbeam through the skylight opening into the dark volcanic tunnel with volumetric haze!
    dir_sun_xy = look4[:2] - cam4[:2]
    sun_az = math.degrees(math.atan2(dir_sun_xy[1], dir_sun_xy[0]))
    job4 = {
        "resolution": [1280, 800],
        "samples": 96,
        "bounces": 6,
        "exposure": -1.2,
        "out": str(out4),
        "world": {"type": "sky", "strength": 0.08, "params": {"sun_elevation": math.radians(56.0), "sun_rotation": math.radians(sun_az)}},
        "camera": {"type": "PERSP", "lens": 19.0, "location": cam4.tolist(), "look_at": (look4 + np.array([0.0, 0.0, 0.8])).tolist(), "clip": [0.1, 2000.0]},
        "lights": [
            {"type": "SUN", "rotation_deg": [26.0, 8.0, sun_az], "energy": 5.5, "angle_deg": 0.9, "color": [1.0, 0.92, 0.78]},
            {"type": "POINT", "location": (cam4 + np.array([0.0, 0.0, 0.6])).tolist(), "energy": 180.0, "size": 0.4, "color": [1.0, 0.76, 0.52], "hidden": True},
        ],
        "haze": {
            "box": [box4_world[0] + 6, box4_world[2] + 6, box4_world[1] + 1, box4_world[3] - 6, box4_world[5] - 6, box4_world[4] - 1],
            "density": 0.022,
            "anisotropy": 0.76,
            "color": [0.98, 0.94, 0.86],
        },
        "material_params": {
            "terrain": {"rock": [0.14, 0.13, 0.12], "grass": [0.18, 0.22, 0.11]},
            "limestone": {
                "fracture": 0.70,
                "bump": 0.65,
                "patina": 0.30,
                "streaks": 0.25,
                "sediment": [0.10, 0.09, 0.085],
                "tones": [[0.075, 0.072, 0.074], [0.105, 0.10, 0.098], [0.06, 0.06, 0.064], [0.09, 0.085, 0.082], [0.12, 0.11, 0.105]],
            },
        },
        "meshes": meshes4,
    }
    run_cycles_metered(job4, s4_dir / "job.json", meter_target=0.22, probe=True)
    return out4


def make_2x2_sheet(panels: list[tuple[str, Path]], out_jpg: Path) -> Path:
    W, H = 1280, 800
    sheet = Image.new("RGB", (W * 2, H * 2), (18, 20, 24))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 26)
    except Exception:
        font = ImageFont.load_default()
    coords = [(0, 0), (W, 0), (0, H), (W, H)]
    for (title, p), (x0, y0) in zip(panels, coords):
        im = Image.open(p).convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
        sheet.paste(im, (x0, y0))
        draw.rectangle([x0, y0, x0 + W, y0 + 38], fill=(14, 16, 20))
        draw.text((x0 + 16, y0 + 7), title, fill=(240, 240, 245), font=font)
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_jpg, quality=92)
    return out_jpg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="1,2,3,4", help="Comma-separated scene numbers to render (e.g. 1,2,3,4)")
    a = ap.parse_args()
    which = {int(x.strip()) for x in a.only.split(",") if x.strip()}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    p1, p2 = OUT_DIR / "01_karst_xray_3dep.png", OUT_DIR / "02_karst_interior_strata.png"
    p3, p4 = OUT_DIR / "03_sea_arch_daylight.png", OUT_DIR / "04_lava_tube_skylight.png"
    if 1 in which or 2 in which:
        p1, p2 = render_scene_1_and_2_real_karst()
    if 3 in which:
        p3 = render_scene_3_sea_arch()
    if 4 in which:
        p4 = render_scene_4_lava_tube()

    sheet = make_2x2_sheet([
        ("1. Real USGS 3DEP Canyonlands Karst Network + Stoping Halls (X-Ray)", p1),
        ("2. Real-Earth Karst Gallery w/ 1px Adaptive Rock-Strata Displacement", p2),
        ("3. Perforated Coastal Sea-Cave Natural Rock Arch (Daylight Ocean)", p3),
        ("4. Volcanic Basalt Lava Tube Skylight w/ Volumetric Sun Shaft", p4),
    ], OUT_DIR / "volumetric_caves_showcase_2x2.jpg")

    for src in (p1, p2, p3, p4, sheet):
        if ART_DIR.is_dir() and src.exists():
            shutil.copy2(src, ART_DIR / src.name)
    print(f"\nSHOWCASE COMPLETE -> {OUT_DIR} & {EXP_DIR}", flush=True)


if __name__ == "__main__":
    main()
