#!/usr/bin/env python3
"""Plain-clay renderer for height grids (`stage_f/pure_renderer.py`).

Builds a Cycles job from nested rings of height grids and runs it in Blender, one job at a time, on 6 threads.
The job holds ground in one diffuse clay material, one sun of 0.53 degrees and a sky. Views and rings for atlas
panels come from stage_f/atlas_frame.py and stage_f/atlas_sheet.py. The helpers that load 3DEP windows and
compute slope bands are still used by the proof drivers of other panels.
"""
from __future__ import annotations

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
FRAME_PAD = 0.03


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
        (job_path.parent / "blender.log").write_text(res.stdout[-20000:] + "\n--- stderr ---\n" + res.stderr[-5000:])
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
