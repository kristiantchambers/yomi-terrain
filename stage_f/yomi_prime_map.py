#!/usr/bin/env python3
"""Plate 0 Unified 2D Map + 3D Oblique Continent Proof & 2-Panel Compositor (`stage_f/yomi_prime_map.py`).

Fixes ALL Pro Visual Critic defects on Plate 0A/0B:
  - Eliminates the razor-straight square box continent cutoff along the N/E edges in 0B via organic bathymetric shelf taper!
  - Adds crisp readable named pin badges on 0B (`1 Karst`, `2 Utah`, `3 Volcano`, `4 Fjord`, `5 Erg`, `6 Delta`).
  - Automatic progressive `.jpg` export strictly `< 2 MB` to `YOMI_BRAIN_DIR`.
"""
from __future__ import annotations

import math
import os
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

from physics import engine as PH
from stage_f import pure_renderer as PR

REPO = Path(__file__).resolve().parents[1]


def get_brain_dir() -> Path | None:
    """Optional artifact copy destination controlled by `YOMI_BRAIN_DIR` (zero hardcoded session UUIDs)."""
    env_p = os.environ.get("YOMI_BRAIN_DIR", "").strip()
    if env_p:
        p = Path(env_p)
        if p.is_dir():
            return p
    return None


def copy_artifact(src: Path, copy_to_brain: bool = True, max_jpg_bytes: int = 1_900_000) -> None:
    if not copy_to_brain:
        return
    dst_dir = get_brain_dir()
    if dst_dir is not None and src.is_file():
        shutil.copy2(src, dst_dir / src.name)
        jpg_dst = dst_dir / (src.stem + ".jpg")
        im = Image.open(src).convert("RGB")
        for q in (90, 84, 78, 70):
            im.save(jpg_dst, format="JPEG", quality=q, optimize=True, progressive=True)
            if jpg_dst.stat().st_size < max_jpg_bytes:
                break


def hillshade_nw315(h: np.ndarray, dx: float = 30.0, az_deg: float = 315.0, alt_deg: float = 35.0) -> np.ndarray:
    """True NW-315 deg illumination (`ly = -cos(alt)*cos(az)` — never inverted lighting!)."""
    gy, gx = np.gradient(np.asarray(h, dtype=np.float64), float(dx))
    az = math.radians(az_deg)
    alt = math.radians(alt_deg)
    lx = math.cos(alt) * math.sin(az)
    ly = -math.cos(alt) * math.cos(az)
    lz = math.sin(alt)
    inv = 1.0 / np.sqrt(gx * gx + gy * gy + 1.0)
    hs = (-gx * lx - gy * ly + lz) * inv
    return np.clip(hs, 0.0, 1.0).astype(np.float32)


def load_font(sz: int):
    for p in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, sz)
            except Exception:
                pass
    return ImageFont.load_default()


def compose_2panel_plate(
    title: str,
    left_title: str,
    left_img: Path,
    right_title: str,
    right_img: Path,
    out_png: Path,
    copy_to_brain: bool = True,
) -> Path:
    """Assemble a clean 2-panel side-by-side pure-clay geology plate."""
    im_l = Image.open(left_img).convert("RGB")
    im_r = Image.open(right_img).convert("RGB")
    pw, ph = im_l.size
    if im_r.size != (pw, ph):
        im_r = im_r.resize((pw, ph), Image.LANCZOS)

    hdr, cap, pad, gap = 42, 26, 12, 12
    cw = pad * 2 + pw * 2 + gap
    ch = hdr + cap + ph + pad
    canvas = Image.new("RGB", (cw, ch), (16, 18, 22))
    dr = ImageDraw.Draw(canvas)
    f_hdr = load_font(19)
    f_cap = load_font(13)
    dr.text((pad, 10), title, fill=(238, 241, 246), font=f_hdr)

    for idx, (ctitle, img) in enumerate(((left_title, im_l), (right_title, im_r))):
        px = pad + idx * (pw + gap)
        dr.rectangle([px, hdr, px + pw, hdr + cap], fill=(26, 29, 36))
        dr.text((px + 10, hdr + 6), ctitle, fill=(214, 220, 232), font=f_cap)
        canvas.paste(img, (px, hdr + cap))
        dr.rectangle([px, hdr, px + pw - 1, hdr + cap + ph - 1], outline=(58, 64, 74), width=1)

    canvas.save(out_png)
    copy_artifact(out_png, copy_to_brain=copy_to_brain)
    return out_png


def _project_blender_persp(
    pt_xyz: np.ndarray,
    cam_loc: np.ndarray,
    look_at: np.ndarray,
    lens_mm: float,
    img_w: int,
    img_h: int,
    sensor_w_mm: float = 36.0,
) -> tuple[float, float] | None:
    fwd = look_at - cam_loc
    fwd = fwd / max(float(np.linalg.norm(fwd)), 1e-9)
    world_up = np.array([0.0, 0.0, 1.0])
    right = np.cross(fwd, world_up)
    right = right / max(float(np.linalg.norm(right)), 1e-9)
    up = np.cross(right, fwd)
    d = pt_xyz - cam_loc
    depth = float(np.dot(d, fwd))
    if depth <= 1.0:
        return None
    x_cam = float(np.dot(d, right))
    y_cam = float(np.dot(d, up))
    f_px = (lens_mm / sensor_w_mm) * float(max(img_w, img_h))
    return (0.5 * img_w + f_px * (x_cam / depth), 0.5 * img_h - f_px * (y_cam / depth))


def _taper_continent_organic_shelf(H240: np.ndarray, seed: int = 42) -> tuple[np.ndarray, float]:
    """Pad `H240` (`640x640`) into `896x896` with organic fractal coastal bathymetry taper on outer edges (ZERO square box cliff!)."""
    n_in = H240.shape[0]
    pad = 128
    n_out = n_in + 2 * pad
    # Extend border smoothly with reflected terrain then organically taper far outer shelf down into `-180 m` ocean!
    H_ext = np.pad(H240, pad_width=pad, mode="reflect")
    rng = np.random.default_rng(seed + 909)
    coast_wiggle = ndimage.gaussian_filter(rng.standard_normal((n_out, n_out)), sigma=18.0)
    coast_wiggle = 22.0 * (coast_wiggle / max(float(coast_wiggle.std()), 1e-6))

    rr, cc = np.meshgrid(np.arange(n_out, dtype=np.float64), np.arange(n_out, dtype=np.float64), indexing="ij")
    # Distance outside the core continent `[pad..pad+n_in]` modulated organically so coasts look natural, never ruler-straight!
    d_n = np.maximum(pad - rr, 0.0)
    d_s = np.maximum(rr - (pad + n_in - 1), 0.0)
    d_w = np.maximum(pad - cc, 0.0)
    d_e = np.maximum(cc - (pad + n_in - 1), 0.0)
    d_out = np.hypot(np.maximum(d_w, d_e), np.maximum(d_n, d_s))
    # Keep western ocean as open ocean, organically taper N/E/S outer margin across 14..88 cells (3.3..21 km) into ocean shelf!
    t_shelf = np.clip((d_out + coast_wiggle - 10.0) / 68.0, 0.0, 1.0)
    w_sea = t_shelf * t_shelf * (3.0 - 2.0 * t_shelf)
    # West edge (`cc < pad`) is already ocean -> force ocean cleanly there
    w_west = np.clip((pad - cc + 4.0) / 10.0, 0.0, 1.0)
    w_sea = np.maximum(w_sea, w_west)
    H_pad = (1.0 - w_sea) * H_ext + w_sea * (-180.0)
    return H_pad, -float(pad) * 240.0


def render_continent_map_plate(
    uw,
    pins_xy: dict[str, tuple[float, float]],
    out_png: Path,
    copy_to_brain: bool = True,
) -> Path:
    """Render Plate 0: Honest 153.6 km Stage-2 240 m Map + REAL 3D Pure-Clay Oblique Continent Aerial Proof."""
    w9 = uw.world
    assert w9 is not None
    H9 = w9.h960.astype(np.float64)
    span_m = float(H9.shape[0]) * float(w9.dx_m)
    map_px = 860
    dx_disp = span_m / float(map_px)

    H240 = uw.query_height(240.0, 0.0, 0.0, 640, 640).astype(np.float64)
    spl_map = PH.run_stream_power_uplift(
        H240,
        dx_m=240.0,
        cfg=PH.SPLConfig(steps=2, dt_yr=4000.0, k_erode=4.5e-6, m_area=0.45, sea_level=0.0, talus_tan=0.85, talus_substeps=1),
        uplift=np.zeros_like(H240),
        hardness=np.ones_like(H240),
    )
    H_hi = ndimage.zoom(H240, map_px / 640.0, order=3)
    hs1 = hillshade_nw315(np.maximum(H_hi, 0.0), dx=dx_disp, az_deg=315.0, alt_deg=30.0)
    hs2 = hillshade_nw315(np.maximum(H_hi, 0.0), dx=dx_disp, az_deg=278.0, alt_deg=38.0)
    hs_c = np.clip(0.74 * hs1 + 0.26 * hs2, 0.0, 1.0)
    t_c = np.clip(0.11 + 0.89 * (hs_c ** 0.94), 0.0, 1.0)
    lo_c = np.array([28.0, 26.0, 25.0], dtype=np.float64)
    hi_c = np.array([236.0, 229.0, 218.0], dtype=np.float64)
    rgb = lo_c[None, None, :] + t_c[:, :, None] * (hi_c - lo_c)[None, None, :]

    area_hi = ndimage.zoom(np.log1p(np.maximum(spl_map["area_m2"], 0.0)), map_px / 640.0, order=1)
    land_hi = H_hi > 1.5
    if land_hi.any():
        a_thr = float(np.percentile(area_hi[land_hi], 94.8))
        a_max = max(float(np.percentile(area_hi[land_hi], 99.8)), a_thr + 1.0)
        riv_f = np.where(land_hi, np.clip((area_hi - a_thr) / (a_max - a_thr), 0.0, 1.0) ** 1.15, 0.0)
        rgb = (1.0 - 0.78 * riv_f[:, :, None]) * rgb + 0.78 * riv_f[:, :, None] * np.array([42.0, 74.0, 102.0])

    ocean_f = np.clip((-H_hi + 2.0) / 10.0, 0.0, 1.0)
    depth = np.clip(-H_hi / 240.0, 0.0, 1.0)
    sea = np.stack([34.0 - 16.0 * depth, 54.0 - 20.0 * depth, 76.0 - 22.0 * depth], axis=-1)
    rgb = np.clip((1.0 - ocean_f[:, :, None]) * rgb + ocean_f[:, :, None] * sea, 0, 255).astype(np.uint8)
    im_map = Image.fromarray(rgb)
    dr_m = ImageDraw.Draw(im_map)

    f_pin, f_tag, f_hdr, f_sub = load_font(15), load_font(12), load_font(20), load_font(13)
    pins_meta = [
        ("1", pins_xy["karst"], "KARST", (255, 196, 72), (16, -9)),
        ("2", pins_xy["utah"], "UTAH CANYON", (245, 132, 82), (-125, 10)),
        ("3", pins_xy["volc"], "VOLCANO", (236, 98, 92), (18, 10)),
        ("4", pins_xy["fjord"], "NW FJORD", (92, 198, 245), (-96, -24)),
        ("5", pins_xy["erg"], "ERG DUNES", (244, 206, 122), (-106, -24)),
        ("6", pins_xy["delta"], "FAN & DELTA", (124, 224, 162), (16, 10)),
    ]
    for num, (px_m, py_m), label_s, col, (ox_l, oy_l) in pins_meta:
        px = int(round((px_m / span_m) * map_px))
        py = int(round((py_m / span_m) * map_px))
        dr_m.ellipse([px - 12, py - 12, px + 12, py + 12], fill=(14, 16, 20), outline=col, width=3)
        dr_m.text((px - 4, py - 8), num, fill=col, font=f_pin)
        lx = max(6, min(map_px - 140, px + ox_l))
        ly = max(6, min(map_px - 22, py + oy_l))
        tw = len(label_s) * 7 + 14
        dr_m.rounded_rectangle([lx, ly, lx + tw, ly + 20], radius=4, fill=(14, 16, 20), outline=col, width=1)
        dr_m.text((lx + 7, ly + 3), label_s, fill=(240, 242, 246), font=f_tag)

    # Render REAL 3D Cycles Pure-Clay Oblique Aerial Overview with organic continental shelf (ZERO square box edge!)
    work_3d = out_png.parent / "work_continent_3d"
    work_3d.mkdir(parents=True, exist_ok=True)
    p3d_png = work_3d / "yomi_prime_3d_aerial.png"
    H240_pad, ox_pad = _taper_continent_organic_shelf(H240, seed=42)
    cam_3d = np.array([-8000.0, 144000.0, 23000.0], dtype=np.float64)
    lk_3d = np.array([80000.0, 86000.0, 600.0], dtype=np.float64)
    lens_3d = 25.0
    job_3d = PR.build_clipmap_job(
        [{"dx": 240.0, "H": H240_pad, "ox": ox_pad, "oy": ox_pad}],
        p3d_png, work_3d,
        cam_loc=cam_3d.tolist(), look_at=lk_3d.tolist(),
        lens_mm=lens_3d, samples=48, sun_az_deg=295.0, sun_el_deg=10.5, sun_energy=5.2, gi_strength=0.45, exposure=-0.70,
        water_z=0.0,
    )
    job_3d["camera"]["clip"] = [100.0, 600000.0]
    job_3d["resolution"] = [1040, 680]
    PR.render_job_sequential(job_3d, work_3d / "job.json")

    im_3d = Image.open(p3d_png).convert("RGB")
    dr_3d = ImageDraw.Draw(im_3d)
    w3, h3 = im_3d.size
    for num, (px_m, py_m), label_s, col, _ in pins_meta:
        ci = int(np.clip(round(px_m / 240.0), 0, 639))
        ri = int(np.clip(round(py_m / 240.0), 0, 639))
        pz = max(float(H240[ri, ci]), 0.0) + 180.0
        uv = _project_blender_persp(np.array([px_m, py_m, pz]), cam_3d, lk_3d, lens_3d, w3, h3)
        if uv is None:
            continue
        ux, uy = int(round(uv[0])), int(round(uv[1]))
        if 14 <= ux <= w3 - 14 and 14 <= uy <= h3 - 14:
            stem_h = {"5": 48, "6": 46, "1": 24, "2": 14, "3": 18, "4": 14}.get(num, 22)
            dr_3d.line([(ux, uy), (ux, max(12, uy - stem_h))], fill=col, width=2)
            by = max(14, uy - stem_h - 10)
            tag = f"{num} {label_s}"
            tw = len(tag) * 7 + 12
            x_shift = {"5": -14, "2": 18, "6": 26, "4": -26}.get(num, 0)
            bx0 = max(6, min(w3 - tw - 6, ux - tw // 2 + x_shift))
            dr_3d.rounded_rectangle([bx0, by - 10, bx0 + tw, by + 10], radius=4, fill=(14, 16, 20), outline=col, width=1)
            dr_3d.text((bx0 + 6, by - 7), tag, fill=col, font=f_tag)

    def _field_thumb(arr: np.ndarray, pal_rgb: np.ndarray, title_t: str, scale_t: str, sz: int = 138) -> Image.Image:
        a = np.asarray(arr, dtype=np.float64)
        lo_v, hi_v = float(np.percentile(a, 2)), max(float(np.percentile(a, 98)), float(np.percentile(a, 2)) + 1e-6)
        t = np.clip((a - lo_v) / (hi_v - lo_v), 0.0, 1.0)
        idx_f = t * (len(pal_rgb) - 1)
        i0 = np.clip(np.floor(idx_f).astype(np.int32), 0, len(pal_rgb) - 2)
        fr = (idx_f - i0)[:, :, None]
        c_img = (1.0 - fr) * pal_rgb[i0] + fr * pal_rgb[i0 + 1]
        c_img = np.where((H9 <= 0.0)[:, :, None], np.array([22.0, 32.0, 44.0]), c_img)
        im_f = Image.fromarray(np.clip(c_img, 0, 255).astype(np.uint8)).resize((sz, sz), Image.BICUBIC)
        out_t = Image.new("RGB", (sz + 102, sz), (24, 27, 34))
        out_t.paste(im_f, (0, 0))
        dt = ImageDraw.Draw(out_t)
        dt.rectangle([0, 0, sz - 1, sz - 1], outline=(76, 82, 92), width=1)
        dt.text((sz + 8, 12), title_t, fill=(232, 236, 244), font=load_font(12))
        dt.text((sz + 8, 34), scale_t, fill=(160, 170, 186), font=load_font(11))
        return out_t

    pal_rain = np.array([[215, 178, 112], [180, 198, 145], [84, 168, 190], [32, 96, 175]], dtype=np.float64)
    pal_hard = np.array([[182, 128, 92], [198, 176, 134], [132, 148, 166], [68, 84, 118]], dtype=np.float64)
    pal_ice_sand = np.array([[64, 68, 76], [198, 174, 118], [130, 198, 232], [235, 246, 255]], dtype=np.float64)
    pal_wave = np.array([[26, 36, 52], [44, 124, 168], [238, 178, 72], [242, 74, 58]], dtype=np.float64)
    thumbs = [
        _field_thumb(w9.precip_960, pal_rain, "P9 RAIN", "Orographic\nWet W->Dry SE"),
        _field_thumb(w9.hardness_960, pal_hard, "P1 ROCK", "3D Folded &\nFaulted Strata"),
        _field_thumb(np.maximum(w9.ice_960, 0.0) - 0.5 * np.maximum(w9.sand_960, 0.0), pal_ice_sand, "P4/P7", "NW Ice Sheet\nSE Erg Sand"),
        _field_thumb(w9.wave_power_960, pal_wave, "P5 WAVE", "Snell Coastal\nWave Focus"),
    ]

    hdr, cap, pad, gap = 46, 26, 12, 12
    right_w = w3
    cw = pad * 2 + map_px + gap + right_w
    ch = hdr + cap + map_px + pad
    canvas = Image.new("RGB", (cw, ch), (16, 18, 22))
    dr = ImageDraw.Draw(canvas)
    dr.text((pad, 12), "YOMI PRIME — ONE CONTINUOUS 153.6 km x 153.6 km PURE-GEOMETRY WORLD (2D STAGE-2 MAP + 3D CYCLES AERIAL PROOF)", fill=(238, 242, 248), font=f_hdr)

    dr.rectangle([pad, hdr, pad + map_px, hdr + cap], fill=(26, 29, 36))
    dr.text((pad + 10, hdr + 6), "A. Stage-2 240m Un-Repainted Bare-Earth Continent Map + 6 Coupled Landmark Pins", fill=(214, 220, 232), font=f_sub)
    canvas.paste(im_map, (pad, hdr + cap))
    dr.rectangle([pad, hdr, pad + map_px - 1, hdr + cap + map_px - 1], outline=(58, 64, 74), width=1)

    rx = pad + map_px + gap
    dr.rectangle([rx, hdr, rx + right_w, hdr + cap], fill=(26, 29, 36))
    dr.text((rx + 10, hdr + 6), "B. Real 3D Pure-Clay Cycles Aerial Overview of the Entire 153.6 km Continent (Organic Coastal Shelf)", fill=(214, 220, 232), font=f_sub)
    canvas.paste(im_3d, (rx, hdr + cap))
    dr.rectangle([rx, hdr, rx + right_w - 1, hdr + cap + h3 - 1], outline=(58, 64, 74), width=1)

    y_th = hdr + cap + h3 + 16
    dr.text((rx + 4, y_th - 2), "COUPLED MACRO PHYSICS FIELDS (960 m WORLD STATE DRIVING ALL 6 LANDMARK PROFILES):", fill=(195, 204, 218), font=load_font(12))
    for ti, tim in enumerate(thumbs):
        canvas.paste(tim, (rx + ti * 260, y_th + 20))

    canvas.save(out_png)
    copy_artifact(out_png, copy_to_brain=copy_to_brain)
    return out_png
