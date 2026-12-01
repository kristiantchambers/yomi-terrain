#!/usr/bin/env python3
"""Render 5 showcase-grade Blender Cycles Metal GPU views + watertight `.glb`/`.obj` exports from `volumetric/caves`.

Scenes:
  1) Real USGS 3DEP Canyon Karst Network + Stoping Breakdown Halls (3D X-Ray Cutaway Block + `.glb`)
  2) Real-Earth Karst Gallery / Stoping Chamber Interior w/ 1-px Adaptive Rock Strata (`02_karst_interior_strata.png` + `.glb/.obj`)
  3) Perforated Coastal Sea-Cave & Natural Rock Arch Looking Out to Sunlit Rippled Ocean (`03_sea_arch_daylight.png` + `.glb`)
  4) Volcanic Basalt Lava Tube with Sunlit Roof-Collapse Skylight & God-Ray Shaft (`04_lava_tube_skylight.png` + `.glb`)
  5) Real Streamed Moab Terrain + Deep Zion-Style Undercut Sandstone Cliff Alcove & Cavern Mouth (`05_moab_cliff_alcove.png` + `.glb`)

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
    CliffAlcove,
    generate_breakdown_boulders_ply,
)

BLENDER = Path("/opt/homebrew/bin/blender")
RENDER_SCRIPT = REPO / "volumetric/caves/render_blender.py"
OUT_DIR = REPO / "build/volumetric/showcase"
EXP_DIR = REPO / "build/exports/volumetric_caves"
ART_DIR = Path("/Users/krisalberic/.gemini/antigravity/brain/5320d3f7-d558-46db-8c6b-f5b04007b8b5")
TIF_3DEP_N38 = REPO / "build/test_3dep/USGS_13_n38w110.tif"
TIF_3DEP_N39 = REPO / "build/test_3dep/USGS_13_n39w110.tif"


def load_3dep_crop(
    tif_path: Path,
    fx: float,
    fy: float,
    size_px: int = 512,
    dx_m: float = 7.5,
    base_shift: float = 120.0,
) -> np.ndarray:
    """Load an exact metric bare-earth USGS 3DEP canyon window centered at `(fx, fy)` in meters."""
    import rasterio
    from rasterio.crs import CRS
    from rasterio.transform import from_origin
    from rasterio.warp import Resampling, reproject

    half_m = 0.5 * size_px * dx_m
    with rasterio.open(tif_path) as ds:
        b = ds.bounds
        sc = float(ds.scales[0]) if (ds.scales and ds.scales[0]) else 1.0
        of = float(ds.offsets[0]) if ds.offsets else 0.0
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
    h = dst.astype(np.float64)
    h = h - float(h.min()) + float(base_shift)
    print(f"3DEP 7.5m {tif_path.name} ({fx:.2f},{fy:.2f}): relief={h.max() - h.min():.1f}m [{h.min():.1f}..{h.max():.1f}m]", flush=True)
    return h


def load_3dep_window(size_px: int = 512, dx_m: float = 7.5, best_of: int = 2) -> np.ndarray:
    """Load a high-relief bare-earth USGS 3DEP canyon patch for realistic rocky relief synthesis."""
    # High-relief Book Cliffs / Moab Canyon escarpment (`USGS_13_n39w110.tif` @ 0.35, 0.35 -> 576m relief, 2 stoping halls!)
    if best_of == 1:
        return load_3dep_crop(TIF_3DEP_N39, 0.35, 0.35, size_px=size_px, dx_m=dx_m)
    return load_3dep_crop(TIF_3DEP_N38, 0.25, 0.75, size_px=size_px, dx_m=dx_m)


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
    meter_min_lum: float = 0.015,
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
        valid = lum[lum > float(meter_min_lum)]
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


def render_scene_1_and_2_real_karst(do_scene1: bool = True, do_scene2: bool = True) -> tuple[Path, Path]:
    """Scene 1 (USGS 3DEP Karst X-Ray Cutaway Block w/ Halls) + Scene 2 (Karst Gallery w/ 1-px Rock Displacement)."""
    print("\n=== Scene 1 & 2: Real USGS 3DEP Canyon Karst (Multi-Tier + Stoping Halls) ===", flush=True)
    # Book Cliffs / Moab Canyon escarpment: 576m sheer canyon relief, 23km multi-tier karst, 2 giant stoping halls (92m & 82m tall!), 8 mouths
    H = load_3dep_crop(TIF_3DEP_N39, 0.35, 0.35, size_px=512, dx_m=7.5, base_shift=120.0)
    n, margin, dx = 256, 128, 7.5
    tile = CaveTile.grow_from_heightfield(H, n=n, margin=margin, dx=dx, rock=ROCK_LIMESTONE, tx=0, ty=1)
    st = tile.stats
    segs = tile.segments(world_frame=True)
    halls = tile.halls(world_frame=True)
    print(
        f"  grown tile: {st.passages_km:.1f}km | {len(segs)} segs | {len(halls)} halls "
        f"(tallest={st.tallest_hall_m:.1f}m, vol={st.hall_void_m3:.0f}m3) | {st.mouths} mouths | {st.stages} stages | {st.seconds:.2f}s",
        flush=True,
    )
    assert st.halls >= 1, f"Expected stoping breakdown hall on high-relief 3DEP canyon, got {st}"

    out1 = OUT_DIR / "01_karst_xray_3dep.png"
    out2 = OUT_DIR / "02_karst_interior_strata.png"

    # --- Scene 1: High-Contrast Multi-Tier Karst X-Ray Cutaway Block ---
    if do_scene1:
        s1_dir = OUT_DIR / "scene1"
        s1_dir.mkdir(parents=True, exist_ok=True)
        # Frame the full 1880 x 1880 m geological cutaway block so BOTH giant stoping halls stay 100% inside the block!
        rx0, rx1 = 20.0, 1900.0
        rz0, rz1 = 20.0, 1900.0
        in_r = (segs[:, 0] >= rx0) & (segs[:, 0] <= rx1) & (segs[:, 1] >= rz0) & (segs[:, 1] <= rz1)
        y_lo = float(segs[in_r, 2].min()) - 20.0 if in_r.any() else 100.0
        for hl in halls:
            y_lo = min(y_lo, float(hl["box"][1]) - 14.0)
        y_hi = float(segs[in_r, 2].max()) + 30.0 if in_r.any() else float(H.max()) + 10.0
        for hl in halls:
            y_hi = max(y_hi, float(hl["box"][4]) + 16.0)
        y_hi = min(y_hi, float(H[margin:margin + n, margin:margin + n].max()) + 10.0)

        caves_ply = s1_dir / "karst_network.ply"
        glb_1 = EXP_DIR / "karst_3dep_network.glb"
        m1 = tile.extract_mesh(
            (rx0, y_lo, rz0, rx1, y_hi, rz1),
            step_m=2.8,
            mode="void",
            export_ply=caves_ply,
            export_glb=glb_1,
            ply_elevation_color=True,
            taubin_iters=2,
        )
        print(f"  Scene 1 void mesh ({int(in_r.sum())} segs, {len(halls)} halls): {m1['faces']} tris (wt={m1['watertight']}) -> {glb_1.name}", flush=True)

        terrain_npz = s1_dir / "terrain.npz"
        np.savez_compressed(terrain_npz, H=H.astype(np.float32))
        cx_m, cy_m = 0.5 * (rx0 + rx1), 0.5 * (rz0 + rz1)
        span = rx1 - rx0
        # Pick the lowest-elevation valley corner so the foreground gorge looks straight UP into the towering escarpment & 3 stacked karst tiers!
        corners = [
            (-1.0, -1.0, tile.ground_at(rx0 + 180.0, rz0 + 180.0)),
            (1.0, -1.0, tile.ground_at(rx1 - 180.0, rz0 + 180.0)),
            (1.0, 1.0, tile.ground_at(rx1 - 180.0, rz1 - 180.0)),
            (-1.0, 1.0, tile.ground_at(rx0 + 180.0, rz1 - 180.0)),
        ]
        sx_c, sy_c, _ = min(corners, key=lambda c: c[2])
        h_mid = 0.5 * (y_lo + y_hi)
        cam1 = [cx_m + sx_c * 0.87 * span, cy_m + sy_c * 0.87 * span, y_hi + 0.32 * span]
        tgt1 = [cx_m, cy_m, h_mid - 30.0]
        # Raking key light from side-front to sculpt crisp canyon walls & escarpment shadow relief
        sun_key = [cx_m - sy_c * 1400.0 + sx_c * 600.0, cy_m + sx_c * 1400.0 + sy_c * 600.0, y_hi + 1150.0]
        sun_rim = [cx_m - sx_c * 1400.0, cy_m - sy_c * 1400.0, y_hi + 900.0]

        job1 = {
            "resolution": [1280, 800],
            "samples": 72,
            "bounces": 5,
            "exposure": 0.15,
            "out": str(out1),
            "world": {"type": "color", "color": [0.011, 0.015, 0.022], "strength": 0.85},
            "camera": {"type": "PERSP", "lens": 32.0, "location": cam1, "look_at": tgt1, "clip": [2.0, 25000.0]},
            "lights": [
                {"type": "SUN", "location": sun_key, "look_at": tgt1, "energy": 4.5, "angle_deg": 1.6, "color": [1.0, 0.94, 0.84]},
                {"type": "SUN", "location": sun_rim, "look_at": tgt1, "energy": 1.6, "angle_deg": 6.0, "color": [0.58, 0.78, 1.0]},
            ],
            "material_params": {
                "glow": {"emission": 0.85},
                "ghost": {
                    "alpha": 0.30,
                    "rock": [0.44, 0.31, 0.23],
                    "grass": [0.22, 0.27, 0.18],
                    "mottle": 0.18,
                    "bump": 0.0,
                    "contour_step": 45.0,
                    "contour_strength": 0.34,
                    "contour_color": [0.78, 0.86, 0.94],
                },
                "skirt": {"base": "ghost", "alpha": 0.15, "rock": [0.10, 0.14, 0.20], "grass": [0.10, 0.14, 0.20], "mottle": 0.0, "bump": 0.0},
            },
            "meshes": [{"path": str(caves_ply), "material": "glow", "smooth": True}],
            "heightfield": {
                "npz": str(terrain_npz),
                "key": "H",
                "dx": dx,
                "origin": [tile.x0 - margin * dx, tile.z0 - margin * dx],
                "region": [rx0, rz0, rx1, rz1],
                "material": "ghost",
                "skirt_z": y_lo - 18.0,
                "skirt_material": "skirt",
            },
        }
        run_cycles_metered(job1, s1_dir / "job.json", meter_target=0.38, probe=True, meter_min_lum=0.06)

    # --- Scene 2: Inside Karst Canyon / Breakdown Hall with 1-px Adaptive Rock Strata ---
    if not do_scene2:
        tile.close()
        return out1, out2
    s2_dir = OUT_DIR / "scene2"
    s2_dir.mkdir(parents=True, exist_ok=True)
    # Search true enclosed stratified karst galleries (`7..15m` wide, `5.5..12m` tall, outside giant 600m stoping halls!) with long diagonal sightlines
    cand_idx = np.argsort(-(segs[:, 6] * segs[:, 7]))
    chosen = None
    for idx in cand_idx[:2500]:
        s = segs[idx]
        if not (6.5 <= s[6] <= 15.5 and 5.0 <= s[7] <= 13.0):
            continue
        p0 = s[0:3].copy()
        p1 = s[3:6].copy()
        if not (140.0 < p0[0] < 1780.0 and 140.0 < p0[1] < 1780.0):
            continue
        # Skip segments inside giant 600m stoping halls so `box2_world` (`±36m`) 100% encloses all rock walls & ceiling!
        in_hall = False
        for hl in halls:
            hb = hl["box"]
            if (hb[0] - 25.0 <= p0[0] <= hb[3] + 25.0) and (hb[2] - 25.0 <= p0[1] <= hb[5] + 25.0):
                in_hall = True
                break
        if in_hall:
            continue
        ok_col, fl_z, rf_z = tile.column(float(p0[0]), float(p0[2]) + 1.0, float(p0[1]), reach=40.0)
        if not ok_col or fl_z < -1e6 or rf_z > 1e6 or (rf_z - fl_z) > 15.0 or (rf_z - fl_z) < 4.5:
            continue
        dir_v = p1 - p0
        dir_xy = np.array([dir_v[0], dir_v[1], 0.0])
        nl = float(np.linalg.norm(dir_xy))
        if nl < 0.2:
            continue
        dir_u = dir_xy / nl
        side_u = np.array([-dir_u[1], dir_u[0], 0.0])
        for sign in (1.0, -1.0):
            cam_c = np.array([p0[0], p0[1], fl_z + 1.85])
            look_c = cam_c + sign * dir_u * 34.0 + np.array([0.0, 0.0, 1.5])
            if cam_c[2] > tile.ground_at(cam_c[0], cam_c[1]) - 8.0:
                continue
            # Verify solid limestone walls exist on BOTH left & right sides (within 14m) and solid ceiling overhead at mid-sightline!
            mid_s = cam_c + sign * dir_u * 14.0
            if _air_margin(tile, float(mid_s[0] + side_u[0] * 14.0), float(mid_s[1] + side_u[1] * 14.0), float(mid_s[2])) >= 0.0:
                continue
            if _air_margin(tile, float(mid_s[0] - side_u[0] * 14.0), float(mid_s[1] - side_u[1] * 14.0), float(mid_s[2])) >= 0.0:
                continue
            if _air_margin(tile, float(mid_s[0]), float(mid_s[1]), float(mid_s[2] + 15.0)) >= 0.0:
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
    tile.close()
    return out1, out2


def render_scene_3_sea_arch() -> Path:
    """Scene 3: Perforated Coastal Sea-Cave Natural Rock Arch Looking Out to Sunlit Rippled Ocean & Sky."""
    print("\n=== Scene 3: Coastal Sea-Cave Natural Arch ===", flush=True)
    s3_dir = OUT_DIR / "scene3"
    s3_dir.mkdir(parents=True, exist_ok=True)

    # Borrow real 3DEP rocky relief so the coastal headland has natural craggy bluffs & spurs (not a flat box wall!)
    h_ref = load_3dep_window(size_px=512, dx_m=7.5, best_of=2)
    h_detail = h_ref - ndimage.gaussian_filter(h_ref, 5.0)
    h_detail = np.clip(h_detail / max(float(h_detail.std()), 1.0), -2.2, 2.2) * 4.2

    n, margin, dx = 256, 128, 7.5
    side = n + 2 * margin
    xs = (np.arange(side) - margin + 0.5) * dx
    zs = (np.arange(side) - margin + 0.5) * dx
    zz, xx = np.meshgrid(zs, xs, indexing="ij")

    # Iconic Durdle-Door / Etretat proportioned coastal headland (~22-28 m craggy crest, ~36-46 m narrow spur) so sky + clifftop + arch + sunlit ocean all frame dramatically!
    wob1 = 18.0 * np.sin(xx / 92.0) + 7.5 * np.cos(xx / 35.0)
    wob2 = 15.0 * np.cos(xx / 85.0) + 6.5 * np.sin(xx / 39.0)
    hw1 = 19.5 + 4.0 * np.sin(xx / 42.0)
    hw2 = 20.5 + 4.0 * np.cos(xx / 48.0)
    d1 = np.abs(zz - (740.0 + wob1))
    d2 = np.abs(zz - (1080.0 + wob2))
    # Gentle downward taper toward the seaward tip so the headland silhouette slopes dramatically into the sea!
    taper_x = np.clip((xx - 650.0) / 110.0, 0.0, 1.0) * np.clip((1290.0 - xx) / 40.0, 0.0, 1.0)
    crest_var1 = 23.0 + 4.5 * np.sin(xx / 62.0) + 3.0 * np.cos(xx / 27.0)
    crest_var2 = 24.5 + 4.5 * np.cos(xx / 58.0) + 3.0 * np.sin(xx / 29.0)
    fin1 = -10.0 + (10.0 + crest_var1) * np.clip((hw1 + 6.0 - d1) / 11.0, 0.0, 1.0) * taper_x
    fin2 = -10.0 + (10.0 + crest_var2) * np.clip((hw2 + 6.0 - d2) / 11.0, 0.0, 1.0) * taper_x
    mainland = -10.0 + 42.0 * np.clip((xx - 1220.0 + 25.0 * np.sin(zz / 140.0)) / 32.0, 0.0, 1.0)
    H_coast = np.maximum.reduce([mainland, fin1, fin2])
    rock_mask = np.clip((H_coast + 2.0) / 14.0, 0.0, 1.0)
    H_coast = (H_coast + rock_mask * h_detail).astype(np.float64)

    # Search across deterministic seeds for the widest, tallest coastal sea-arch with dramatic headland proportions
    best_tile_arch = None
    for tx, ty in ((1, 1), (0, 0), (3, 2), (4, 1), (2, 4), (5, 3), (6, 2), (2, 7)):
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
            if g0 < 3.0 and g1 < 3.0 and 14.0 < gmid < 34.0 and 16.0 <= span_len <= 64.0:
                # Favor wide tall arches cleanly framing ocean through a moderate-thickness headland
                score = float(bsegs[:, 6].mean() * bsegs[:, 7].mean()) / max(span_len / 32.0, 0.85)
                if best_tile_arch is None or score > best_tile_arch[0]:
                    best_tile_arch = (score, tx, ty, cand, br, pts, bsegs, gmid)
    assert best_tile_arch is not None, "Could not identify wide coastal sea arch"
    _, tx_a, ty_a, tile, arch_br, arch_pts, arch_segs, gmid_arch = best_tile_arch
    print(f"  widest sea arch at (tx={tx_a}, ty={ty_a}) arch#{arch_br}: W={arch_segs[:,6].mean():.1f}m H={arch_segs[:,7].mean():.1f}m crest={gmid_arch:.1f}m", flush=True)
    p_start = arch_pts[0]
    p_end = arch_pts[-1]
    axis_xy = (p_end[:2] - p_start[:2])
    axis_u = axis_xy / max(float(np.linalg.norm(axis_xy)), 1e-9)
    side_u = np.array([-axis_u[1], axis_u[0]])

    # Frame from low sea-level boat angle (-31m back, oblique offset) looking straight THROUGH the arch to sunlit ocean & bright sky above the craggy clifftop!
    cam3 = None
    look3 = None
    for sgn_dir in (1.0, -1.0):
        a_u = axis_u * sgn_dir
        s_u = np.array([-a_u[1], a_u[0]])
        p0_a = p_start if sgn_dir > 0 else p_end
        p1_a = p_end if sgn_dir > 0 else p_start
        for lat_off in (5.0, -5.0, 2.5, -2.5, 0.0):
            c_try = np.array([p0_a[0] - a_u[0] * 31.0 + s_u[0] * lat_off, p0_a[1] - a_u[1] * 31.0 + s_u[1] * lat_off, 3.8], dtype=np.float64)
            # Verify camera itself sits over open water (`ground < -1.0`) and sightline pierces cleanly through arch!
            if tile.ground_at(float(c_try[0]), float(c_try[1])) > -0.5:
                continue
            l_thru = np.array([p1_a[0] + a_u[0] * 18.0, p1_a[1] + a_u[1] * 18.0, 4.0], dtype=np.float64)
            if clear_sightline(tile, c_try, l_thru, min_clear=0.25)[0]:
                cam3 = c_try
                # Aim toward arch + craggy headland so ~25% blue sky + grassy clifftop + sparkling turquoise ocean + bold arch all balance cleanly!
                look3 = np.array([p1_a[0] + a_u[0] * 12.0, p1_a[1] + a_u[1] * 12.0, 0.44 * gmid_arch + 0.5], dtype=np.float64)
                axis_u = a_u
                side_u = s_u
                break
        if cam3 is not None:
            break
    assert cam3 is not None and look3 is not None, "Could not place clear coastal sea-arch camera"

    ok3, clr3 = clear_sightline(tile, cam3, np.array([look3[0], look3[1], 4.0]), min_clear=0.2)
    print(f"  Scene 3 arch#{arch_br}: span={np.linalg.norm(p_end[:2]-p_start[:2]):.1f}m | W={arch_segs[:,6].mean():.1f}m H={arch_segs[:,7].mean():.1f}m | ok={ok3} clr={clr3:.2f}m", flush=True)

    mid_arch = 0.5 * (p_start + p_end)
    box3_world = (
        float(mid_arch[0] - 115.0), -6.0, float(mid_arch[1] - 115.0),
        float(mid_arch[0] + 115.0), float(H_coast.max()) + 6.0, float(mid_arch[1] + 115.0),
    )

    # Synthesize a crisp 1.5 m fine coastal cliff heightfield adding natural rocky fracture crags ONLY on steep cliff faces (keeping natural flat-ish clifftop bluff skyline, ZERO sine humps!)
    dx_c = 1.5
    qx0_c = mid_arch[0] - 126.0
    qz0_c = mid_arch[1] - 126.0
    nc = int(math.ceil(252.0 / dx_c)) + 1
    xs_c = qx0_c + (np.arange(nc) + 0.5) * dx_c
    zs_c = qz0_c + (np.arange(nc) + 0.5) * dx_c
    zz_c, xx_c = np.meshgrid(zs_c, xs_c, indexing="ij")
    fi_c = (zz_c - tile.z0) / tile.dx + tile.margin - 0.5
    fj_c = (xx_c - tile.x0) / tile.dx + tile.margin - 0.5
    H_c_fine = ndimage.map_coordinates(tile.H, np.stack([fi_c.ravel(), fj_c.ravel()], axis=0), order=3, mode="nearest").reshape((nc, nc))
    gy_c, gx_c = np.gradient(H_c_fine, dx_c)
    steep_w = np.clip((np.hypot(gx_c, gy_c) - 0.35) / 0.85, 0.0, 1.0)
    dist_arch = np.hypot(xx_c - mid_arch[0], zz_c - mid_arch[1])
    crag_mask = np.clip((H_c_fine - 1.5) / 6.0, 0.0, 1.0) * steep_w * np.clip((dist_arch - 7.0) / 14.0, 0.2, 1.0)
    # High-frequency asymmetric multi-scale cliff crag spurs (applied to steep cliff walls only, preserving rugged real-3DEP clifftop silhouette!)
    crag = (
        1.4 * np.sin(xx_c * 0.21 + 0.9 * np.cos(zz_c * 0.17)) * np.cos(zz_c * 0.19 - 0.7 * np.sin(xx_c * 0.15))
        + 0.85 * np.sin(xx_c * 0.43 - zz_c * 0.37 + 1.4)
        + 0.45 * np.cos(xx_c * 0.78 + zz_c * 0.69)
    )
    H_c_fine = H_c_fine + crag_mask * crag

    arch_ply = s3_dir / "sea_arch_rock.ply"
    arch_top_ply = s3_dir / "sea_arch_top.ply"
    glb_3 = EXP_DIR / "sea_cave_arch.glb"
    m3 = tile.extract_mesh(
        box3_world,
        step_m=0.45,
        mode="carved",
        fine_heightfield=(H_c_fine, dx_c, qx0_c, qz0_c),
        export_ply=arch_ply,
        split_surface_ply=arch_top_ply,
        surface_normal_min=0.72,
        export_glb=glb_3,
        taubin_iters=5,
        surface_attrs=True,
        watertight_export=True,
    )
    rock3_npz = tile.export_rock_structure(box3_world, s3_dir / "rock.npz", h_und=0.5)
    print(f"  Scene 3 mesh: {m3['faces']} tris (wt={m3['watertight']}) -> {glb_3.name}", flush=True)

    # Warm golden afternoon sun raking cleanly across the front-side cliff face so limestone blazes sunlit & arch interior contrasts deeply!
    sun_dir3 = np.array([
        -axis_u[0] * 0.64 + side_u[0] * 0.62,
        -axis_u[1] * 0.64 + side_u[1] * 0.62,
        0.45,
    ], dtype=np.float64)
    sun_dir3 /= np.linalg.norm(sun_dir3)
    sun_el3 = math.asin(float(sun_dir3[2]))
    sun_rot3 = math.atan2(-float(sun_dir3[0]), -float(sun_dir3[1]))
    sun_pos3 = (np.array([mid_arch[0], mid_arch[1], 8.0]) + sun_dir3 * 600.0).tolist()

    out3 = OUT_DIR / "03_sea_arch_daylight.png"
    meshes3 = [{"path": str(arch_ply), "displace": True, "pixel": 1.35, "smooth_angle": 46.0}]
    if arch_top_ply.exists():
        meshes3.append({"path": str(arch_top_ply), "material": "terrain", "smooth": True})
    job3 = {
        "resolution": [1280, 800],
        "samples": 88,
        "bounces": 6,
        "dicing_rate": 1.8,
        "max_subdivisions": 8,
        "exposure": -1.4,
        "out": str(out3),
        "rock": str(rock3_npz),
        "world": {
            "type": "sky",
            "strength": 0.16,
            "params": {"sun_elevation": sun_el3, "sun_rotation": sun_rot3},
        },
        "camera": {"type": "PERSP", "lens": 20.0, "location": cam3.tolist(), "look_at": look3.tolist(), "clip": [0.2, 10000.0]},
        "lights": [
            {"type": "SUN", "location": sun_pos3, "look_at": [float(mid_arch[0]), float(mid_arch[1]), 8.0],
             "energy": 7.8, "angle_deg": 0.75, "color": [1.0, 0.93, 0.80]},
        ],
        "material_params": {
            "terrain": {"rock": [0.38, 0.33, 0.26], "grass": [0.15, 0.26, 0.09], "mottle": 0.30, "bump": 0.25},
            "limestone": {
                # Cohesive Jurassic coastal limestone tones (zero painted horizontal zebra stripes — beds read via 3D ledges + joints + raking sun!)
                "fracture": 0.34,
                "partings": 0.20,
                "patina": 0.44,
                "streaks": 0.36,
                "mottle": 0.24,
                "grain_bump": 0.48,
                "dry_dust": 0.08,
                "roughness": 0.82,
                "bed_tones": [[0.53, 0.48, 0.40], [0.50, 0.45, 0.37], [0.47, 0.42, 0.35], [0.44, 0.39, 0.32]],
            },
            "water": {
                "color": [0.012, 0.088, 0.125],
                "roughness": 0.045,
                "wave_strength": 0.25,
                "wave_scale": 0.42,
                "wave_distance": 0.11,
            },
        },
        "meshes": meshes3,
        "planes": [{"rect": [mid_arch[0] - 1400.0, mid_arch[1] - 1400.0, mid_arch[0] + 1400.0, mid_arch[1] + 1400.0, 0.0], "material": "water"}],
    }
    run_cycles_metered(job3, s3_dir / "job.json", meter_target=0.40, probe=True, meter_min_lum=0.02)
    return out3


def render_scene_4_lava_tube() -> Path:
    """Scene 4: Volcanic Basalt Lava Tube with Sunlit Roof-Collapse Skylight & Volumetric Shaft."""
    print("\n=== Scene 4: Volcanic Basalt Lava Tube w/ Skylight ===", flush=True)
    s4_dir = OUT_DIR / "scene4"
    s4_dir.mkdir(parents=True, exist_ok=True)

    h_ref = load_3dep_crop(TIF_3DEP_N38, 0.36, 0.55, size_px=512, dx_m=7.5)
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


def render_scene_5_moab_alcove() -> Path:
    """Scene 5: Real Streamed Moab Terrain (`InfiniteTerrainStreamer`) + Deep Zion-Style Undercut Sandstone Cliff Alcove."""
    print("\n=== Scene 5: Streamed Moab Sandstone Cliff Alcove (Zion / Mesa Verde Style) ===", flush=True)
    from stage_f.infinite_streamer import EarthGeoTIFFSource, InfiniteTerrainStreamer

    s5_dir = OUT_DIR / "scene5"
    s5_dir.mkdir(parents=True, exist_ok=True)

    # 1) Stream real bare-earth Moab terrain via read-only `InfiniteTerrainStreamer` (30m hybrid + 3D crust beds + 7.5m & 1.875m ANE!)
    earth = EarthGeoTIFFSource(TIF_3DEP_N39, family="sandstone_pillars", crop_center_frac=(0.22, 0.48), span_km=23.04)
    streamer = InfiniteTerrainStreamer(earth_source=earth, seed=42, mode_30m="sota_physics", use_crust_beds=True)
    tile = CaveTile.grow_from_streamer(
        streamer, tx=0, ty=0, rock=ROCK_LIMESTONE, origin_world_xy=(9600.0, 9600.0),
    )
    st = tile.stats
    print(
        f"  streamed Moab CaveTile: {st.passages_km:.1f}km | {st.segments} segs | "
        f"{st.halls} halls (tall={st.tallest_hall_m:.0f}m) | {st.mouths} mouths | {st.seconds:.2f}s",
        flush=True,
    )

    # 2) Auto-detect sheer streamed Moab cliff walls and pick the grandest canyon-front alcove site
    alcoves = tile.detect_cliff_alcoves(
        min_slope_deg=55.0,
        min_drop_m=80.0,
        max_alcoves=6,
        depth_range=(25.0, 30.0),
        width_range=(56.0, 66.0),
        height_range=(24.0, 29.0),
        seed=505,
    )
    assert len(alcoves) >= 1, "Failed to detect steep Moab sandstone cliffs for alcove carving"

    best_alc = None
    for cand in alcoves:
        cx, cy, cz = cand.center_world
        ix, iz = cand.inward_xz
        # Score by open sunlit canyon apron in front (`-24..-44m` well below alcove lip) + tall sheer caprock above (`+25..+45m`)
        h_front = float(np.mean([tile.ground_at(cx - d * ix, cz - d * iz) for d in (24.0, 32.0, 42.0)]))
        h_top = float(np.max([tile.ground_at(cx + d * ix, cz + d * iz) for d in (18.0, 30.0, 45.0)]))
        caprock = h_top - (cy + cand.height_m)
        openness = (cy + 4.0) - h_front
        if caprock >= 18.0:
            sc = caprock + 1.8 * openness + cand.depth_m
            if best_alc is None or sc > best_alc[0]:
                best_alc = (sc, cand, h_front, h_top)
    assert best_alc is not None, "No Moab cliff alcove had sufficient caprock overhang"
    _, alc, h_front_est, h_top_est = best_alc
    cx, cy, cz = alc.center_world
    ix, iz = alc.inward_xz
    tx_v, tz_v = -iz, ix
    print(
        f"  selected Moab alcove @ ({cx:.1f}, {cy:.1f}, {cz:.1f}) inward=({ix:.2f},{iz:.2f}) | "
        f"depth={alc.depth_m:.1f}m width={alc.width_m:.1f}m height={alc.height_m:.1f}m | "
        f"apron={h_front_est:.1f}m rim={h_top_est:.1f}m",
        flush=True,
    )

    # 3) Stream native 1.875 m walkable ANE heightfield right around the alcove for sub-2m Moab cliff crags!
    dx_fine = 1.875
    fine_half = 175.0
    qx0_f = math.floor((cx - fine_half) / dx_fine) * dx_fine
    qz0_f = math.floor((cz - fine_half) / dx_fine) * dx_fine
    n_f = int(math.ceil((2.0 * fine_half) / dx_fine)) + 2
    H_fine = streamer.query_region(dx_fine, qx0_f, qz0_f, n_f, n_f).astype(np.float64)

    # Extract high-resolution carved sandstone cliff + deep undercut alcove (`step_m=0.50m`) + watertight `.glb`!
    # Wide strike span (`±118m` along cliff, `±80m` across cliff) guarantees 100% seamless continuous rock across entire camera frustum (ZERO left-edge box seam!)
    half_x = 82.0 + 38.0 * abs(tx_v)
    half_z = 82.0 + 38.0 * abs(tz_v)
    bx0, bx1 = cx - half_x, cx + half_x
    bz0, bz1 = cz - half_z, cz + half_z
    by0 = min(cy - 18.0, h_front_est - 12.0)
    by1 = min(h_top_est + 10.0, cy + alc.height_m + 72.0)
    box5_world = (float(bx0), float(by0), float(bz0), float(bx1), float(by1), float(bz1))

    alc_ply = s5_dir / "moab_alcove_rock.ply"
    glb_5 = EXP_DIR / "moab_cliff_alcove.glb"
    m5 = tile.extract_mesh(
        box5_world,
        step_m=0.50,
        mode="carved",
        alcoves=[alc],
        fine_heightfield=(H_fine, dx_fine, qx0_f, qz0_f),
        export_ply=alc_ply,
        split_surface_ply=None,  # Keep 100% seamless stratified sandstone + sandy floor sediment across cliff & foreground apron!
        export_glb=glb_5,
        taubin_iters=4,
        surface_attrs=True,
        watertight_export=True,
        return_sdf=True,
    )
    assert not m5["empty"] and m5["watertight"], f"Expected watertight Moab alcove GLB, got {m5}"
    rock5_npz = tile.export_rock_structure(box5_world, s5_dir / "rock.npz", h_und=0.5)
    print(f"  Scene 5 carved Moab alcove: {m5['faces']} tris (watertight={m5['watertight']}) -> {glb_5.name}", flush=True)

    # 4) Exact SDF-based air-clearance, floor-grounding & local-slope queries on the exact carved mesh!
    sdf_xzy = m5["sdf_xzy"]
    ox_s, oy_s, oz_s = m5["origin_xzy"]
    step_s = m5["step_m"]
    nx_s, ny_s, nz_s = sdf_xzy.shape

    def sdf_val(px: float, py_north: float, pz_up: float) -> float:
        fx = (px - ox_s) / step_s
        fy = (py_north - oy_s) / step_s
        fz = (pz_up - oz_s) / step_s
        if not (0.0 <= fx <= nx_s - 1 and 0.0 <= fy <= ny_s - 1 and 0.0 <= fz <= nz_s - 1):
            return pz_up - tile.ground_at(px, py_north)
        return float(ndimage.map_coordinates(sdf_xzy, [[fx], [fy], [fz]], order=1, mode="nearest")[0])

    def sdf_floor(px: float, py_north: float, z_start: float | None = None) -> float | None:
        fx = (px - ox_s) / step_s
        fy = (py_north - oy_s) / step_s
        if not (1.0 <= fx <= nx_s - 2 and 1.0 <= fy <= ny_s - 2):
            return None
        z_hi = z_start if z_start is not None else (cy + alc.height_m * 0.55)
        k_hi = min(nz_s - 2, max(1, int((z_hi - oz_s) / step_s)))
        ks = np.arange(k_hi, 0, -1, dtype=np.float64)
        col = ndimage.map_coordinates(
            sdf_xzy,
            np.stack([np.full_like(ks, fx), np.full_like(ks, fy), ks], axis=0),
            order=1, mode="nearest",
        )
        in_air = float(col[0]) > 0.05
        prev_v = float(col[0])
        prev_k = float(ks[0])
        for idx_k in range(1, len(ks)):
            v_cur = float(col[idx_k])
            k_cur = float(ks[idx_k])
            if not in_air:
                if v_cur > 0.05:
                    in_air = True
            else:
                if v_cur <= 0.0:
                    frac = prev_v / max(prev_v - v_cur, 1e-6)
                    k_zero = prev_k - frac * (prev_k - k_cur)
                    return float(oz_s + k_zero * step_s)
            prev_v, prev_k = v_cur, k_cur
        return None

    def sdf_floor_slope_deg(px: float, py_north: float, z_start: float | None = None) -> tuple[float | None, float]:
        z0 = sdf_floor(px, py_north, z_start=z_start)
        if z0 is None:
            return None, 90.0
        d = 1.4
        zx1 = sdf_floor(px + d, py_north, z_start=z0 + 4.0)
        zx0 = sdf_floor(px - d, py_north, z_start=z0 + 4.0)
        zy1 = sdf_floor(px, py_north + d, z_start=z0 + 4.0)
        zy0 = sdf_floor(px, py_north - d, z_start=z0 + 4.0)
        if None in (zx1, zx0, zy1, zy0):
            return z0, 90.0
        sl = math.degrees(math.atan(math.hypot((zx1 - zx0) / (2.0 * d), (zy1 - zy0) / (2.0 * d))))
        return z0, sl

    def sdf_clear(p0: np.ndarray, p1: np.ndarray, min_clear: float = 0.6) -> tuple[bool, float]:
        worst = 1e9
        for t in np.linspace(0.0, 0.92, 32):
            p = (1.0 - t) * p0 + t * p1
            v = sdf_val(float(p[0]), float(p[1]), float(p[2]))
            worst = min(worst, v)
            if v < min_clear:
                return False, worst
        return True, worst

    # 5) Place dramatic eye-level hero close-up camera right at the alcove skirt/drip-line looking UP & diagonally UNDER the massive sandstone overhang!
    cam5 = None
    look5 = None
    for dist_out in (22.0, 26.0, 18.0, 30.0):
        for lat_off in (-10.0, 10.0, -14.0, 14.0, -6.0, 6.0):
            px_c = cx - dist_out * ix + lat_off * tx_v
            py_c = cz - dist_out * iz + lat_off * tz_v
            fl_c, sl_c = sdf_floor_slope_deg(px_c, py_c, z_start=cy + 0.55 * alc.height_m)
            if fl_c is None or fl_c > cy + 6.0 or sl_c > 42.0:
                continue
            # True human eye level (~2.1 m above walkable talus skirt), looking slightly upward under the cantilevered caprock brow into the shadowed vault + cavern mouth!
            c_try = np.array([px_c, py_c, fl_c + 2.1], dtype=np.float64)
            l_try = np.array([
                cx + 0.52 * alc.depth_m * ix - 0.14 * lat_off * tx_v,
                cz + 0.52 * alc.depth_m * iz - 0.14 * lat_off * tz_v,
                cy + 0.56 * alc.height_m,
            ], dtype=np.float64)
            ok_c, clr_c = sdf_clear(c_try, l_try, min_clear=0.8)
            if ok_c and sdf_val(float(c_try[0]), float(c_try[1]), float(c_try[2])) > 1.2:
                cam5, look5 = c_try, l_try
                print(f"  Scene 5 eye-level cam: dist={dist_out:.0f}m lat={lat_off:+.0f}m z={c_try[2]:.1f}m (floor={fl_c:.1f}m, slope={sl_c:.1f}deg) clr={clr_c:.2f}m", flush=True)
                break
        if cam5 is not None:
            break
    assert cam5 is not None and look5 is not None, "Could not place clear eye-level camera in front of Moab cliff alcove"

    # 6) Scatter strictly grounded angular fallen sandstone talus boulders ONLY on gentle walkable alcove floor & skirt (`slope < 26 deg` — ZERO cliff-clinging boulders!)
    rng5 = np.random.default_rng(509)
    b_centers, b_widths = [], []
    for u_b in np.linspace(-22.0, 18.0, 11):
        for w_b in np.linspace(-26.0, 26.0, 9):
            uj = float(u_b + rng5.uniform(-1.8, 1.8))
            wj = float(w_b + rng5.uniform(-2.4, 2.4))
            bx = cx + uj * ix + wj * tx_v
            by = cz + uj * iz + wj * tz_v
            zf, sl_b = sdf_floor_slope_deg(bx, by, z_start=cy + 0.50 * alc.height_m)
            if zf is None or sl_b > 26.0:
                continue
            # Keep boulder strictly inside alcove floor / lower talus skirt (never perched high on the cliff!)
            if zf > cy + 9.0:
                continue
            if math.hypot(bx - float(cam5[0]), by - float(cam5[1])) < 9.5:
                continue
            b_centers.append([bx, by, zf])
            b_widths.append(float(rng5.uniform(6.5, 12.5)))

    boulders5 = None
    if b_centers:
        def _safe_talus_floor(bx: float, by: float) -> float | None:
            zf, sl_f = sdf_floor_slope_deg(bx, by, z_start=cy + 0.50 * alc.height_m)
            if zf is None or sl_f > 30.0 or zf > cy + 9.5:
                return None
            return zf

        boulders5 = generate_breakdown_boulders_ply(
            np.asarray(b_centers),
            np.asarray(b_widths),
            s5_dir / "moab_talus_boulders.ply",
            seed=555,
            avoid_xyz=cam5,
            clear=9.0,
            rough=0.075,
            floor_fn=_safe_talus_floor,
            aspect_tall=1.15,
            embed_frac=0.22,
        )

    # 7) Blazing golden afternoon Utah sun (`42 deg` high, front-side oblique angle)
    #    -> exterior red sandstone strata & brow blaze sunlit, casting a razor-crisp dark overhang shadow across the deep alcove interior & boulders!
    out_u = np.array([-ix, -iz], dtype=np.float64)
    side_s = np.array([tx_v, tz_v], dtype=np.float64)
    sun_side = 1.0 if (np.dot(cam5[:2] - np.array([cx, cz]), side_s) <= 0.0) else -1.0
    sun_dir5 = np.array([
        out_u[0] * 0.62 + sun_side * side_s[0] * 0.44,
        out_u[1] * 0.62 + sun_side * side_s[1] * 0.44,
        0.65,
    ], dtype=np.float64)
    sun_dir5 /= np.linalg.norm(sun_dir5)
    sun_el5 = math.asin(float(sun_dir5[2]))
    sun_rot5 = math.atan2(-float(sun_dir5[0]), -float(sun_dir5[1]))
    sun_pos5 = (np.array([cx, cz, cy + 12.0]) + sun_dir5 * 800.0).tolist()

    out5 = OUT_DIR / "05_moab_cliff_alcove.png"
    meshes5 = [{"path": str(alc_ply), "displace": True, "pixel": 1.35, "smooth_angle": 46.0}]
    if boulders5 is not None:
        meshes5.append({"path": str(boulders5), "material": "limestone", "smooth_angle": 38.0})

    job5 = {
        "resolution": [1280, 800],
        "samples": 96,
        "bounces": 8,
        "dicing_rate": 1.8,
        "max_subdivisions": 8,
        "exposure": -1.3,
        "out": str(out5),
        "rock": str(rock5_npz),
        "world": {
            "type": "sky",
            "strength": 0.14,
            "params": {"sun_elevation": sun_el5, "sun_rotation": sun_rot5},
        },
        "camera": {"type": "PERSP", "lens": 21.0, "location": cam5.tolist(), "look_at": look5.tolist(), "clip": [0.2, 12000.0]},
        "lights": [
            {"type": "SUN", "location": sun_pos5, "look_at": [cx, cz, cy + 10.0],
             "energy": 7.8, "angle_deg": 0.65, "color": [1.0, 0.90, 0.74]},
        ],
        "material_params": {
            "terrain": {"rock": [0.46, 0.21, 0.11], "grass": [0.36, 0.25, 0.15], "mottle": 0.34, "bump": 0.30},
            "limestone": {
                # Cohesive Navajo / Wingate Colorado Plateau sandstone (ZERO painted horizontal zebra stripes — beds show via real 3D ledges, cracks & raking light!)
                "fracture": 0.34,
                "partings": 0.22,
                "patina": 0.42,
                "mottle": 0.26,
                "streaks": 0.50,
                "streak_color": [0.05, 0.035, 0.03],
                "dry_dust": 0.0,
                "roughness": 0.88,
                "grain_bump": 0.48,
                "sediment": [0.44, 0.26, 0.15],
                "sediment_strength": 0.68,
                "bed_tones": [
                    [0.54, 0.24, 0.12],
                    [0.50, 0.22, 0.11],
                    [0.46, 0.20, 0.10],
                    [0.42, 0.18, 0.09],
                ],
                "tones": [
                    [0.52, 0.23, 0.12],
                    [0.48, 0.21, 0.11],
                    [0.44, 0.19, 0.10],
                    [0.47, 0.20, 0.10],
                    [0.41, 0.18, 0.09],
                ],
            },
        },
        "meshes": meshes5,
    }
    run_cycles_metered(job5, s5_dir / "job.json", meter_target=0.35, probe=True, meter_min_lum=0.02)
    tile.close()
    return out5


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
        if not p.exists():
            continue
        im = Image.open(p).convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
        sheet.paste(im, (x0, y0))
        draw.rectangle([x0, y0, x0 + W, y0 + 38], fill=(14, 16, 20))
        draw.text((x0 + 16, y0 + 7), title, fill=(240, 240, 245), font=font)
    out_jpg.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_jpg, quality=92)
    return out_jpg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="1,2,3,4,5", help="Comma-separated scene numbers to render (e.g. 1,3,5)")
    a = ap.parse_args()
    which = {int(x.strip()) for x in a.only.split(",") if x.strip()}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    p1 = OUT_DIR / "01_karst_xray_3dep.png"
    p2 = OUT_DIR / "02_karst_interior_strata.png"
    p3 = OUT_DIR / "03_sea_arch_daylight.png"
    p4 = OUT_DIR / "04_lava_tube_skylight.png"
    p5 = OUT_DIR / "05_moab_cliff_alcove.png"

    if 1 in which or 2 in which:
        p1, p2 = render_scene_1_and_2_real_karst(do_scene1=(1 in which), do_scene2=(2 in which))
    if 3 in which:
        p3 = render_scene_3_sea_arch()
    if 4 in which:
        p4 = render_scene_4_lava_tube()
    if 5 in which:
        p5 = render_scene_5_moab_alcove()

    sheet = make_2x2_sheet([
        ("1. Real USGS 3DEP Canyon Karst + Stoping Halls (X-Ray Cutaway)", p1),
        ("3. Perforated Coastal Sea-Cave Natural Rock Arch (Sunlit Ocean)", p3),
        ("4. Volcanic Basalt Lava Tube Skylight w/ Volumetric Sun Shaft", p4),
        ("5. Streamed Moab Sandstone Cliff Alcove & Cavern Overhang (Zion Style)", p5),
    ], OUT_DIR / "volumetric_caves_showcase_2x2.jpg")

    for src in (p1, p2, p3, p4, p5, sheet):
        if ART_DIR.is_dir() and src.exists():
            shutil.copy2(src, ART_DIR / src.name)
    print(f"\nSHOWCASE COMPLETE -> {OUT_DIR} & {EXP_DIR}", flush=True)


if __name__ == "__main__":
    main()
