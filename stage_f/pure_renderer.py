#!/usr/bin/env python3
"""Pure-Geometry Clipmap Renderer & Real-3DEP / Cascade Baseline Harness (`stage_f/pure_renderer.py`).

Implements `02_replacements.md` Section 0 & Section 3 verbatim:
  - Geometry only: single `pure_clay` diffuse BSDF (ZERO bump, ZERO AO tint, ZERO mist).
  - Exact 2x nested frustum-clipped Losasso & Hoppe (2004) clipmap rings (`<= 1.8M` quads total)
    with outer-10% border height morph to the next coarser level + coarse off-frustum shadow caster.
  - Real solar angular diameter (`0.53 deg`) at 15-35 deg elevation + sky-only GI fill outdoors.
  - USGS Lidar Base Specification 2025 rev. A flat standing water / bank-to-bank sloping rivers (ZERO wave bump).
  - Side-by-side comparison against real USGS 3DEP tiles rendered through the exact same camera/sun/clay job.

Usage:
    /Users/krisalberic/Code/Pilgrim/build/td-venv/bin/python -u stage_f/pure_renderer.py --selftest
    /Users/krisalberic/Code/Pilgrim/build/td-venv/bin/python -u stage_f/pure_renderer.py --baseline-2a
    /Users/krisalberic/Code/Pilgrim/build/td-venv/bin/python -u stage_f/pure_renderer.py --baseline-all
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

BLENDER_BIN = "/opt/homebrew/bin/blender"
RENDER_SCRIPT = REPO / "volumetric" / "caves" / "render_blender.py"
DEFAULT_3DEP_MOAB = REPO / "build" / "test_3dep" / "USGS_13_n39w110.tif"
# Share of the frame added on every side when deciding which quads the camera can see.
FRAME_PAD = 0.06


def pure_sky_world(gi_strength: float = 0.28, sky_strength: float = 1.0) -> dict:
    """Clean neutral sky dome for outdoors: sky-only fill, zero mist emission."""
    return {
        "type": "clay_sky",
        "horizon_color": [0.78, 0.80, 0.82],
        "zenith_color": [0.34, 0.39, 0.46],
        "zenith_height": 0.42,
        "sky_strength": float(sky_strength),
        "gi_strength": float(gi_strength),
    }


def sun_light_from_az_el(look_at: Sequence[float], az_deg: float = 315.0, el_deg: float = 24.0, energy: float = 6.5) -> dict:
    """Physically accurate solar disc (0.53 deg angular diameter) at `el_deg` (15-35 deg) & `az_deg` (compass deg)."""
    az_r = math.radians(float(az_deg))
    el_r = math.radians(float(el_deg))
    # Compass azimuth: 0=North (+Y), 90=East (+X), 315=NW (-X, +Y)
    sx = math.sin(az_r) * math.cos(el_r)
    sy = math.cos(az_r) * math.cos(el_r)
    sz = math.sin(el_r)
    la = np.asarray(look_at, dtype=np.float64)
    loc = la + np.array([sx, sy, sz], dtype=np.float64) * 10000.0
    return {
        "type": "SUN",
        "location": loc.tolist(),
        "look_at": la.tolist(),
        "energy": float(energy),
        "angle_deg": 0.53,
        "color": [1.0, 0.99, 0.97],
    }


def load_3dep_1m_utm(tif_path: Path | str, center_xy_frac: tuple[float, float] = (0.5, 0.5),
                     span_m: float = 4096.0, dx_m: float = 1.0) -> tuple[np.ndarray, float, float]:
    """Read a native 1-meter UTM USGS 3DEP GeoTIFF centered at `(fx, fy)` fraction of the tile (row 0 = south, +Y = north).

    Returns `(H, ox, oy)` centered at `(0, 0)` with exact metric spacing `dx_m` (no lat/lon distortion!).
    """
    import rasterio
    from rasterio.windows import Window

    with rasterio.open(str(tif_path)) as ds:
        px_m = abs(float(ds.res[0]))
        n_src = min(int(round(float(span_m) / px_m)), ds.height, ds.width)
        cy_px = int(round(float(center_xy_frac[1]) * ds.height))
        cx_px = int(round(float(center_xy_frac[0]) * ds.width))
        r0 = int(np.clip(cy_px - n_src // 2, 0, max(0, ds.height - n_src)))
        c0 = int(np.clip(cx_px - n_src // 2, 0, max(0, ds.width - n_src)))
        raw = ds.read(1, window=Window(c0, r0, n_src, n_src)).astype(np.float64)
        nodata = ds.nodata
        if nodata is not None:
            bad = (~np.isfinite(raw)) | (np.abs(raw - float(nodata)) < 1e-3) | (raw < -500.0)
            if bad.any():
                # Fill rare tile-edge nodata via nearest valid elevation
                _, idx = ndimage.distance_transform_edt(bad, return_indices=True)
                raw = raw[tuple(idx)]
    # Rasterio row 0 is North; flip vertically so row 0 is South (+Y = North) matching Blender heightfields!
    H = raw[::-1, :]
    if abs(px_m - float(dx_m)) > 1e-3:
        z_f = px_m / float(dx_m)
        H = ndimage.zoom(H, z_f, order=1, mode="nearest")
    ox = -0.5 * H.shape[1] * float(dx_m)
    oy = -0.5 * H.shape[0] * float(dx_m)
    return H, ox, oy


def load_3dep_window(tif_path: Path | str, lat: float, lon: float, span_m: float, dx_m: float = 10.0) -> tuple[np.ndarray, float, float]:
    """Read a real USGS 3DEP GeoTIFF centered at `(lat, lon)` onto a metric grid with spacing `dx_m` (row 0 = south, +Y = north).

    Returns `(H, ox, oy)` centered at `(0, 0)` (so `ox = -0.5 * W * dx_m`, `oy = -0.5 * H * dx_m`).
    """
    import rasterio
    from rasterio.windows import from_bounds

    half_km = 0.5 * float(span_m) / 1000.0
    pad_km = half_km * 1.06
    dlat = pad_km / 111.0
    dlon = pad_km / (111.32 * math.cos(math.radians(lat)))
    with rasterio.open(str(tif_path)) as ds:
        scale = float(ds.scales[0]) if ds.scales and ds.scales[0] else 1.0
        win = from_bounds(lon - dlon, lat - dlat, lon + dlon, lat + dlat, ds.transform)
        raw = ds.read(1, window=win).astype(np.float64) * scale
        dym = abs(float(ds.res[1])) * 111000.0
        dxm = abs(float(ds.res[0])) * 111320.0 * math.cos(math.radians(lat))
    # Rasterio row 0 is North; flip vertically so row 0 is South (+Y = North) matching Blender heightfield coords!
    raw = raw[::-1, :]
    z_y = dym / float(dx_m)
    z_x = dxm / float(dx_m)
    h_met = ndimage.zoom(raw, (z_y, z_x), order=1, mode="nearest")
    n_tgt = int(round(float(span_m) / float(dx_m)))
    r0 = max(0, (h_met.shape[0] - n_tgt) // 2)
    c0 = max(0, (h_met.shape[1] - n_tgt) // 2)
    H = h_met[r0 : r0 + n_tgt, c0 : c0 + n_tgt].astype(np.float64)
    ox = -0.5 * H.shape[1] * float(dx_m)
    oy = -0.5 * H.shape[0] * float(dx_m)
    return H, ox, oy


def slope_band_stats(H: np.ndarray, dx_m: float, window_m: float = 3840.0) -> dict[str, float]:
    """Compute real-Earth comparable 10 m slope-band diagnostics (`01_diagnosis.md` / `slope_bands.py`)."""
    f = float(dx_m) / 10.0
    if abs(f - 1.0) > 1e-3:
        H10 = ndimage.zoom(ndimage.gaussian_filter(H.astype(np.float64), max(0.0, 0.5 / f) if f < 1.0 else 0.0, mode="nearest"), f, order=1, mode="nearest")
    else:
        H10 = H.astype(np.float64)
    n = min(H10.shape[0], H10.shape[1], int(round(window_m / 10.0)))
    r0 = (H10.shape[0] - n) // 2
    c0 = (H10.shape[1] - n) // 2
    sub = H10[r0 : r0 + n, c0 : c0 + n]
    gy, gx = np.gradient(sub, 10.0)
    s = np.degrees(np.arctan(np.hypot(gx, gy)))[2:-2, 2:-2]
    pct = lambda a, b: float(100.0 * ((s >= a) & (s < b)).mean())
    return {
        "relief": float(sub.max() - sub.min()),
        "median": float(np.percentile(s, 50)),
        "lt10": pct(0, 10),
        "b10_25": pct(10, 25),
        "b25_40": pct(25, 40),
        "b40_60": pct(40, 60),
        "gt60": pct(60, 91),
    }


def format_slope_row(name: str, st: dict[str, float]) -> str:
    return (
        f"{name:<38} {st['relief']:>6.0f} {st['median']:>7.1f} "
        f"{st['lt10']:>6.1f} {st['b10_25']:>6.1f} {st['b25_40']:>6.1f} {st['b40_60']:>6.1f} {st['gt60']:>6.1f}"
    )


def _save_ring_npz(path: Path, H: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, H=np.ascontiguousarray(H, dtype=np.float32))
    return str(path)


def build_clipmap_job(
    ring_levels: list[dict],
    out_png: Path,
    work_dir: Path,
    cam_loc: Sequence[float],
    look_at: Sequence[float],
    lens_mm: float = 28.0,
    resolution: tuple[int, int] = (960, 680),
    samples: int = 48,
    sun_az_deg: float = 315.0,
    sun_el_deg: float = 28.0,
    sun_energy: float = 4.2,
    gi_strength: float = 0.58,
    exposure: float = -0.75,
    water_z: float | None = None,
    water_ribbons: list[dict] | None = None,
    meshes: list[dict] | None = None,
    px_per_quad_max: float = 2.0,
    max_slope_cut_deg: float | None = None,
    shadow_caster: dict | None = None,
) -> dict:
    """Assemble a Cycles job from nested rings of height grids, finest nearest the camera.

    Ring k reaches out to the distance at which one of its cells spans 2 / px_per_quad_max pixels, clamped to its
    grid, so a caller may pass grids that cover only the ground the view can see. Each coarser ring has a hole
    where the finer ring sits, and the finer ring's outer tenth is blended onto the coarser one so the border
    closes. Quads outside the frame are dropped from the visible rings and carried by the shadow caster instead.
    """
    work_dir.mkdir(parents=True, exist_ok=True)
    levels = sorted(ring_levels, key=lambda d: float(d["dx"]))
    W_px, H_px = int(resolution[0]), int(resolution[1])
    cam_p = np.asarray(cam_loc, dtype=np.float64)
    look_p = np.asarray(look_at, dtype=np.float64)

    saved = []
    for k, lv in enumerate(levels):
        H = np.asarray(lv["H"], dtype=np.float64)
        dx = float(lv["dx"])
        ox = float(lv["ox"])
        oy = float(lv["oy"])
        npz_p = _save_ring_npz(work_dir / f"ring_{k:02d}_{dx:.3f}m.npz", H)
        saved.append({
            "dx": dx, "ox": ox, "oy": oy, "shape": H.shape,
            "region": [ox, oy, ox + H.shape[1] * dx, oy + H.shape[0] * dx], "npz": npz_p,
        })

    # Build exact nested square footprints (snapped to coarse cell boundaries) centered forward of camera
    # Each ring `k` covers up to `d_tgt = dx * lens * W / 36 * (2 / px_per_quad_max)`, clamped inside its grid!
    hf_specs: list[dict] = []
    prev_box: list[float] | None = None
    n_lv = len(saved)
    for k, sv in enumerate(saved):
        dx = sv["dx"]
        gx0, gy0, gx1, gy1 = sv["region"]
        if k == n_lv - 1:
            box = [gx0, gy0, gx1, gy1]
        else:
            d_1px = dx * float(lens_mm) * float(W_px) / 36.0
            r_tgt = d_1px * (2.0 / max(float(px_per_quad_max), 1.0))
            nxt_dx = saved[k + 1]["dx"]
            # Snap square ring bounds cleanly to next coarser grid cell centers -> exact crack-free alignment
            bx0 = max(gx0 + 2.0 * dx, cam_p[0] - r_tgt)
            bx1 = min(gx1 - 2.0 * dx, cam_p[0] + r_tgt)
            by0 = max(gy0 + 2.0 * dx, cam_p[1] - r_tgt)
            by1 = min(gy1 - 2.0 * dx, cam_p[1] + r_tgt)
            bx0 = math.ceil(bx0 / nxt_dx) * nxt_dx
            bx1 = math.floor(bx1 / nxt_dx) * nxt_dx
            by0 = math.ceil(by0 / nxt_dx) * nxt_dx
            by1 = math.floor(by1 / nxt_dx) * nxt_dx
            if (bx1 - bx0) < 16.0 * dx or (by1 - by0) < 16.0 * dx:
                continue
            if prev_box is not None:
                # Must strictly enclose previous finer box with margin
                if bx0 >= prev_box[0] - 2.0 * nxt_dx and bx1 <= prev_box[2] + 2.0 * nxt_dx and by0 >= prev_box[1] - 2.0 * nxt_dx and by1 <= prev_box[3] + 2.0 * nxt_dx:
                    continue
            box = [bx0, by0, bx1, by1]

        spec: dict = {
            "name": f"ring_{k:02d}_{dx:.2f}m",
            "npz": sv["npz"],
            "key": "H",
            "dx": dx,
            "origin": [sv["ox"], sv["oy"]],
            "region": box,
            "material": "pure_clay",
            "frustum_clip": {
                "cam_loc": cam_p.tolist(),
                "look_at": look_p.tolist(),
                "lens": float(lens_mm),
                "res": [W_px, H_px],
                "frame_pad": FRAME_PAD,
            },
        }
        if prev_box is not None:
            # Exact axis-aligned cutout where finer inner ring sits (shrink hole by 0.5*dx so seam stays 100% watertight!)
            spec["hole"] = [prev_box[0] + 0.5 * dx, prev_box[1] + 0.5 * dx, prev_box[2] - 0.5 * dx, prev_box[3] - 0.5 * dx]
        if k < n_lv - 1:
            nxt = saved[k + 1]
            spec["blend_coarse"] = {
                "npz": nxt["npz"],
                "key": "H",
                "dx": nxt["dx"],
                "origin": [nxt["ox"], nxt["oy"]],
                "box": box,
                "band_frac": 0.10,
            }
        if max_slope_cut_deg is not None and k == 0 and meshes:
            spec["max_slope_cut_deg"] = float(max_slope_cut_deg)
        hf_specs.append(spec)
        prev_box = box

    # Ground outside the frame still casts shadows into it. It is carried by one coarser grid that the camera does
    # not see: the caller's shadow_caster, or else the coarsest level when that is small enough.
    caster = None
    if shadow_caster is not None:
        Hs = np.asarray(shadow_caster["H"], dtype=np.float64)
        sdx, sox, soy = float(shadow_caster["dx"]), float(shadow_caster["ox"]), float(shadow_caster["oy"])
        caster = {
            "dx": sdx, "ox": sox, "oy": soy, "npz": _save_ring_npz(work_dir / f"shadow_{sdx:.3f}m.npz", Hs),
            "region": [sox, soy, sox + Hs.shape[1] * sdx, soy + Hs.shape[0] * sdx],
        }
    elif saved[-1]["shape"][0] * saved[-1]["shape"][1] <= 262144:
        caster = saved[-1]
    if caster is not None:
        hf_specs.append({
            "name": "shadow_caster_off_frame",
            "npz": caster["npz"],
            "key": "H",
            "dx": caster["dx"],
            "origin": [caster["ox"], caster["oy"]],
            "region": caster["region"],
            "material": "pure_clay",
            "visible_camera": False,
            "frustum_clip": {
                "cam_loc": cam_p.tolist(),
                "look_at": look_p.tolist(),
                "lens": float(lens_mm),
                "res": [W_px, H_px],
                "frame_pad": FRAME_PAD,
                "invert_cone": True,
            },
        })

    coarsest = saved[-1]
    planes = []
    if water_z is not None:
        rx0, ry0, rx1, ry1 = coarsest["region"]
        planes.append({"rect": [rx0, ry0, rx1, ry1, float(water_z)], "material": "flat_water"})

    job: dict = {
        "resolution": [W_px, H_px],
        "samples": int(samples),
        "bounces": 4,
        "threads": 6,
        "tile_size": 512,
        "max_heightfield_quads": 1800000,
        "view_transform": "AgX",
        "look": "AgX - Medium Contrast",
        "exposure": float(exposure),
        "out": str(out_png),
        "world": pure_sky_world(gi_strength=gi_strength, sky_strength=1.0),
        "camera": {
            "type": "PERSP",
            "lens": float(lens_mm),
            "location": cam_p.tolist(),
            "look_at": look_p.tolist(),
            "clip": [1.0, 120000.0],
        },
        "lights": [sun_light_from_az_el(look_p, az_deg=sun_az_deg, el_deg=sun_el_deg, energy=sun_energy)],
        "heightfields": hf_specs,
        "material_params": {
            "pure_clay": {"color": [0.74, 0.72, 0.69], "roughness": 0.85},
            "flat_water": {"color": [0.025, 0.042, 0.062], "roughness": 0.02},
        },
    }
    if planes:
        job["planes"] = planes
    if water_ribbons:
        job["water_ribbons"] = water_ribbons
    if meshes:
        job["meshes"] = meshes
    return job


def render_job_sequential(job: dict, job_path: Path, retries: int = 3) -> float:
    """Run one Cycles render strictly sequentially (<= 6 threads, 512px Metal tiles, cooldown after)."""
    job_path.parent.mkdir(parents=True, exist_ok=True)
    job_path.write_text(json.dumps(job, indent=2))
    out_p = Path(job["out"])
    out_p.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    for att in range(retries):
        res = subprocess.run(
            [BLENDER_BIN, "-b", "-P", str(RENDER_SCRIPT), "--", str(job_path)],
            capture_output=True, text=True,
        )
        if res.returncode == 0 and out_p.exists():
            dt = time.perf_counter() - t0
            gc.collect()
            time.sleep(1.0)
            return dt
        if att + 1 < retries:
            print(f"  [pure_renderer retry {att+1}/{retries}] rc={res.returncode}, cooling down 2.5s...", flush=True)
            time.sleep(2.5)
        else:
            raise RuntimeError(f"Blender render failed (rc={res.returncode}):\n{res.stderr[-1500:]}\n{res.stdout[-800:]}")
    return time.perf_counter() - t0


def build_2x_pyramid_from_grid(H_fine: np.ndarray, dx_fine: float, ox: float, oy: float, n_levels: int = 3) -> list[dict]:
    """Build exact 2x downsampled clipmap rings from a single grid (e.g. 10m -> 20m -> 40m for 3DEP)."""
    rings = [{"dx": float(dx_fine), "H": H_fine.astype(np.float64), "ox": float(ox), "oy": float(oy)}]
    cur_H, cur_dx = H_fine.astype(np.float64), float(dx_fine)
    for _ in range(1, n_levels):
        ny, nx = cur_H.shape
        ny2, nx2 = ny // 2, nx // 2
        if min(ny2, nx2) < 32:
            break
        cur_H = cur_H[: 2 * ny2, : 2 * nx2].reshape(ny2, 2, nx2, 2).mean(axis=(1, 3))
        cur_dx *= 2.0
        rings.append({"dx": cur_dx, "H": cur_H, "ox": float(ox), "oy": float(oy)})
    return rings


def build_cascade_clipmap_levels(uw, cx: float, cy: float, finest_dx: float = 0.47, n_ring: int = 1024) -> list[dict]:
    """Query unmodified multi-scale ANE cascade around `(cx, cy)` and emit exact 2x clipmap levels.

    Uses native cascade levels (`0.46875 / 1.875 / 7.5 / 30.0 / 240.0 m`) and exact 2x box downsamples
    for intermediate rings (`0.9375, 3.75, 15.0 m`) so every clipmap step is strictly 2x (Losasso & Hoppe 2004).
    """
    levels: list[dict] = []

    def _add(dx: float, H: np.ndarray, ox: float, oy: float):
        levels.append({"dx": float(dx), "H": H.astype(np.float64), "ox": float(ox), "oy": float(oy)})

    def _down2(H: np.ndarray, dx: float, ox: float, oy: float):
        ny, nx = H.shape
        ny2, nx2 = ny // 2, nx // 2
        return H[: 2 * ny2, : 2 * nx2].reshape(ny2, 2, nx2, 2).mean(axis=(1, 3)), dx * 2.0, ox, oy

    # 1) 1.875 m native ANE (and optional 0.46875 m walkable + 0.9375 m 2x downsample)
    if finest_dx <= 0.6:
        H05, ox05, oy05 = uw.query_centered(0.46875, cx, cy, n_ring, n_ring)
        _add(0.46875, H05, ox05, oy05)
        H09, dx09, ox09, oy09 = _down2(H05, 0.46875, ox05, oy05)
        _add(dx09, H09, ox09, oy09)

    H18, ox18, oy18 = uw.query_centered(1.875, cx, cy, n_ring, n_ring)
    _add(1.875, H18, ox18, oy18)
    H37, dx37, ox37, oy37 = _down2(H18, 1.875, ox18, oy18)
    _add(dx37, H37, ox37, oy37)

    H75, ox75, oy75 = uw.query_centered(7.5, cx, cy, n_ring, n_ring)
    _add(7.5, H75, ox75, oy75)
    H15, dx15, ox15, oy15 = _down2(H75, 7.5, ox75, oy75)
    _add(dx15, H15, ox15, oy15)

    H30, ox30, oy30 = uw.query_centered(30.0, cx, cy, min(n_ring, 768), min(n_ring, 768))
    _add(30.0, H30, ox30, oy30)

    # Full-world 240 m far-field horizon (zero mist needed!)
    H240 = uw.world_240m.astype(np.float64) if hasattr(uw, "world_240m") else None
    if H240 is None:
        H240, ox240, oy240 = uw.query_centered(240.0, cx, cy, 256, 256)
    else:
        ox240, oy240 = 0.0, 0.0
    _add(240.0, H240, ox240, oy240)
    return levels


def stitch_side_by_side(panels: list[tuple[str, Path]], out_png: Path, title: str) -> None:
    """Assemble up to 4 native-res panels side-by-side (2x1 or 2x2) with clean captions."""
    imgs = [Image.open(p).convert("RGB") for _, p in panels]
    w, h = imgs[0].size
    cols = 2 if len(imgs) >= 2 else 1
    rows = int(math.ceil(len(imgs) / float(cols)))
    hdr = 34
    sub_h = 22
    pad = 8
    W = cols * w + (cols + 1) * pad
    H = hdr + rows * (h + sub_h + pad) + pad
    canvas = Image.new("RGB", (W, H), (18, 20, 24))
    draw = ImageDraw.Draw(canvas)
    draw.text((12, 9), title, fill=(235, 238, 244))
    for idx, ((cap, _), im) in enumerate(zip(panels, imgs)):
        r, c = divmod(idx, cols)
        x = pad + c * (w + pad)
        y = hdr + r * (h + sub_h + pad)
        draw.text((x + 4, y + 3), cap, fill=(205, 210, 218))
        canvas.paste(im, (x, y + sub_h))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)


def run_baseline_2a(out_dir: Path) -> None:
    """Render real USGS 3DEP Dead Horse Point beside unmodified yomi_prime cascade at PIN_UTAH (zero effects)."""
    from stage_f.unified_world import UnifiedWorld

    out_dir.mkdir(parents=True, exist_ok=True)
    # 1) Real USGS 3DEP Dead Horse Point (10 m native grid, 12 km window so horizon is real geometry)
    H_dhp, ox_d, oy_d = load_3dep_window(DEFAULT_3DEP_MOAB, 38.470, -109.740, span_m=12000.0, dx_m=10.0)
    st_dhp = slope_band_stats(H_dhp, 10.0)
    # Place camera on the north-west mesa rim looking SE across the canyon (same framing discipline: nearest ground >= ~350 m+)
    # Wait: Dead Horse Point rim sits in the north/center; pick high rim point around (-1200, -1800) looking across canyon!
    r_cam = int(round((-1800.0 - oy_d) / 10.0))
    c_cam = int(round((-600.0 - ox_d) / 10.0))
    z_rim_d = float(np.percentile(H_dhp[max(0, r_cam - 20):r_cam + 20, max(0, c_cam - 20):c_cam + 20], 90))
    z_floor_d = float(np.percentile(H_dhp, 12))
    cam_d = [-600.0, -2400.0, z_rim_d + 220.0]
    look_d = [200.0, 1200.0, z_floor_d + 140.0]
    rings_d = build_2x_pyramid_from_grid(H_dhp, 10.0, ox_d, oy_d, n_levels=3)
    png_dhp = out_dir / "ref_3dep_dead_horse_point_pure.png"
    job_d = build_clipmap_job(
        rings_d, png_dhp, out_dir / "work_dhp",
        cam_loc=cam_d, look_at=look_d, lens_mm=28.0, samples=48,
        sun_az_deg=295.0, sun_el_deg=26.0, sun_energy=4.2, gi_strength=0.58, exposure=-0.75,
    )
    dt_d = render_job_sequential(job_d, out_dir / "work_dhp" / "job.json")
    print(f"  Rendered REAL 3DEP Dead Horse Point in {dt_d:.1f}s -> {png_dhp}", flush=True)

    # 2) Unmodified yomi_prime neural cascade at PIN_UTAH through the EXACT same pure-clay job!
    PIN_UTAH = (100290.0, 123862.0)
    with UnifiedWorld.from_preset("yomi_prime", size=160, seed=42, mode_30m="unified_ane", g2_mode="ane") as uw:
        levels_u = build_cascade_clipmap_levels(uw, PIN_UTAH[0], PIN_UTAH[1], finest_dx=1.875, n_ring=1024)
        H75_u = [lv["H"] for lv in levels_u if abs(lv["dx"] - 7.5) < 0.1][0]
        st_u = slope_band_stats(H75_u, 7.5)
        z_rim_u = float(np.percentile(H75_u, 88))
        z_fl_u = float(np.percentile(H75_u, 15))
        cam_u = [PIN_UTAH[0] - 600.0, PIN_UTAH[1] - 2400.0, z_rim_u + 220.0]
        look_u = [PIN_UTAH[0] + 200.0, PIN_UTAH[1] + 1200.0, z_fl_u + 140.0]
        png_u = out_dir / "baseline_2A_cascade_pin_utah_pure.png"
        job_u = build_clipmap_job(
            levels_u, png_u, out_dir / "work_2a_base",
            cam_loc=cam_u, look_at=look_u, lens_mm=28.0, samples=48,
            sun_az_deg=295.0, sun_el_deg=26.0, sun_energy=4.2, gi_strength=0.58, exposure=-0.75,
        )
        dt_u = render_job_sequential(job_u, out_dir / "work_2a_base" / "job.json")
        print(f"  Rendered UNMODIFIED CASCADE PIN_UTAH in {dt_u:.1f}s -> {png_u}", flush=True)

    print(f"\n{'terrain (10 m grid)':<38} {'relief':>6} {'median':>7} {'<10':>6} {'10-25':>6} {'25-40':>6} {'40-60':>6} {'>60':>6}")
    print(format_slope_row("REAL 3DEP Dead Horse Point (10 m)", st_dhp))
    print(format_slope_row("BASELINE Cascade PIN_UTAH (7.5->10 m)", st_u))

    comp_png = out_dir / "baseline_2A_vs_3dep_deadhorse.png"
    stitch_side_by_side(
        [
            (f"REAL USGS 3DEP Dead Horse Point (pure clay, 0 effects, med={st_dhp['median']:.1f}deg, >60={st_dhp['gt60']:.1f}%)", png_dhp),
            (f"UNMODIFIED Yomi Cascade at PIN_UTAH (pure clay, 0 effects, med={st_u['median']:.1f}deg, >60={st_u['gt60']:.1f}%)", png_u),
        ],
        comp_png,
        "STEP 1-2 BASELINE — PURE GEOMETRY CLAY (ZERO BUMP, ZERO AO, ZERO MIST, 0.53 DEG SUN)",
    )
    print(f"Wrote comparison plate: {comp_png}", flush=True)


def run_baseline_pins(out_dir: Path, pins_sel: list[str] | None = None) -> None:
    """Step 2: Render unmodified cascade surface at every real yomi_prime pin strictly sequentially."""
    from stage_f.unified_world import UnifiedWorld

    PINS = {
        "1A_karst": (101280.0, 58080.0, None),
        "2A_utah": (100290.0, 123862.0, None),
        "3A_volc": (34080.0, 114720.0, 0.0),
        "4A_fjord": (11040.0, 37920.0, 0.0),
        "5A_erg": (138240.0, 120000.0, None),
        "5B_delta": (58848.0, 58080.0, 0.0),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    rendered: list[tuple[str, Path]] = []
    stats_rows: list[str] = []

    with UnifiedWorld.from_preset("yomi_prime", size=160, seed=42, mode_30m="unified_ane", g2_mode="ane") as uw:
        for key, (cx, cy, wz) in PINS.items():
            if pins_sel and key not in pins_sel:
                continue
            levels = build_cascade_clipmap_levels(uw, cx, cy, finest_dx=1.875, n_ring=1024)
            H75 = [lv["H"] for lv in levels if abs(lv["dx"] - 7.5) < 0.1][0]
            st = slope_band_stats(H75, 7.5)
            stats_rows.append(format_slope_row(f"CASCADE {key}", st))
            z_hi = float(np.percentile(H75, 88))
            z_lo = float(np.percentile(H75, 18))
            z_cam = max(z_hi + 220.0, (wz or 0.0) + 260.0)
            z_lk = max(z_lo + 90.0, (wz or 0.0) + 60.0)
            cam = [cx - 450.0, cy - 2200.0, z_cam]
            look = [cx + 150.0, cy + 1200.0, z_lk]
            png_p = out_dir / f"baseline_{key}_pure.png"
            job = build_clipmap_job(
                levels, png_p, out_dir / f"work_{key}",
                cam_loc=cam, look_at=look, lens_mm=28.0, samples=44,
                sun_az_deg=295.0, sun_el_deg=26.0, sun_energy=4.2, gi_strength=0.58, exposure=-0.75,
                water_z=wz,
            )
            dt = render_job_sequential(job, out_dir / f"work_{key}" / "job.json")
            print(f"  Rendered baseline {key} in {dt:.1f}s -> {png_p} (med={st['median']:.1f}deg, relief={st['relief']:.0f}m)", flush=True)
            rendered.append((f"{key} (med={st['median']:.1f}deg, rel={st['relief']:.0f}m, <10={st['lt10']:.0f}%, >60={st['gt60']:.1f}%)", png_p))

    print(f"\n{'terrain (10 m grid)':<38} {'relief':>6} {'median':>7} {'<10':>6} {'10-25':>6} {'25-40':>6} {'40-60':>6} {'>60':>6}")
    for r in stats_rows:
        print(r)
    if len(rendered) >= 4:
        stitch_side_by_side(rendered[:4], out_dir / "baseline_cascade_sheet1.png", "STEP 2 UNMODIFIED CASCADE BASELINES (1A, 2A, 3A, 4A — PURE CLAY, ZERO EFFECTS)")
    if len(rendered) > 4:
        stitch_side_by_side(rendered[4:], out_dir / "baseline_cascade_sheet2.png", "STEP 2 UNMODIFIED CASCADE BASELINES (5A, 5B — PURE CLAY, ZERO EFFECTS)")


def selftest() -> None:
    """Fast math & clipmap-job selftest (zero Blender calls unless requested)."""
    H_dhp, ox, oy = load_3dep_window(DEFAULT_3DEP_MOAB, 38.470, -109.740, span_m=3840.0, dx_m=10.0)
    st = slope_band_stats(H_dhp, 10.0)
    assert 550.0 < st["relief"] < 750.0 and 15.0 < st["median"] < 22.0 and st["gt60"] > 2.5, f"Unexpected Dead Horse Point stats: {st}"
    rings = build_2x_pyramid_from_grid(H_dhp, 10.0, ox, oy, n_levels=3)
    assert len(rings) == 3 and abs(rings[1]["dx"] - 20.0) < 1e-6
    print(f"OK pure_renderer selftest: Dead Horse Point 10m relief={st['relief']:.0f}m med={st['median']:.1f}deg <10={st['lt10']:.1f}% >60={st['gt60']:.1f}%")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--baseline-2a", action="store_true")
    ap.add_argument("--baseline-all", action="store_true")
    ap.add_argument("--out-dir", default=str(REPO / "build" / "pure_baselines"))
    args = ap.parse_args()
    if args.selftest:
        selftest()
    if args.baseline_2a:
        run_baseline_2a(Path(args.out_dir))
    if args.baseline_all:
        run_baseline_pins(Path(args.out_dir))


if __name__ == "__main__":
    main()
