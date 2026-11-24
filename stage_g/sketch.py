#!/usr/bin/env python3
"""On-the-fly sketch degradation suite paired with explicit fidelity/strength s in [0, 1].

Transforms clean 1.92 km `plan_mean` (36x36 cells) into sketch-like inputs while leaving
`plan_spread` untouched, forcing G2 to rely on spread for relief amplitude and follow
explicit strength `s` (0 = honor plan closely, 1 = heavily abstracted sketch).

    ~/Code/Pilgrim/build/td-venv/bin/python stage_g/sketch.py --selftest
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import geometry as G  # noqa: E402


def _blur(pm: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    sig = float(rng.uniform(0.5, 3.5))
    out = ndimage.gaussian_filter(pm, sig, mode="nearest")
    s_op = np.clip((sig - 0.3) / 3.2, 0.15, 0.85)
    return out, float(s_op)


def _quantise(pm: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    step = float(rng.uniform(50.0, 400.0))
    soft = float(rng.uniform(0.05, 0.35))
    u = pm / step
    fl = np.floor(u)
    fr = np.clip((u - fl - (1.0 - soft)) / max(soft, 1e-3), 0.0, 1.0)
    out = step * (fl + fr * fr * (3.0 - 2.0 * fr))
    s_op = np.clip(0.25 + 0.50 * (step - 50.0) / 350.0, 0.25, 0.75)
    return out, float(s_op)


def _elastic_warp(pm: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    H, W = pm.shape
    amp_cells = float(rng.uniform(1.0, 3.2))   # 1.92 km .. 6.14 km
    sig = float(rng.uniform(3.0, 7.0))
    dy = ndimage.gaussian_filter(rng.standard_normal((H, W)), sig, mode="mirror")
    dx = ndimage.gaussian_filter(rng.standard_normal((H, W)), sig, mode="mirror")
    dy = dy / max(float(dy.std()), 1e-6) * amp_cells
    dx = dx / max(float(dx.std()), 1e-6) * amp_cells
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    out = ndimage.map_coordinates(pm, [yy + dy, xx + dx], order=1, mode="nearest")
    s_op = np.clip(0.35 + 0.55 * (amp_cells - 1.0) / 2.2, 0.35, 0.90)
    return out, float(s_op)


def _voronoi_morph(pm: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    H, W = pm.shape
    k_pts = int(rng.integers(12, 49))
    py = rng.uniform(0, H, size=k_pts)
    px = rng.uniform(0, W, size=k_pts)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    d2 = (yy[:, :, None] - py[None, None, :]) ** 2 + (xx[:, :, None] - px[None, None, :]) ** 2
    lbl = np.argmin(d2, axis=2)
    sums = np.bincount(lbl.ravel(), weights=pm.ravel(), minlength=k_pts)
    cnts = np.maximum(np.bincount(lbl.ravel(), minlength=k_pts), 1)
    out = (sums / cnts)[lbl]

    morph_choice = int(rng.integers(0, 3))
    msz = int(rng.choice([3, 5]))
    if morph_choice == 1:
        out = ndimage.grey_opening(out, size=(msz, msz))
    elif morph_choice == 2:
        out = ndimage.grey_closing(out, size=(msz, msz))
    if rng.random() < 0.6:
        out = ndimage.gaussian_filter(out, float(rng.uniform(0.4, 1.0)), mode="nearest")
    s_op = np.clip(0.45 + 0.50 * (49 - k_pts) / 37.0, 0.45, 0.95)
    return out, float(s_op)


def _contrast_flatten(pm: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    mu = float(pm.mean())
    alpha = float(rng.uniform(0.20, 0.65))
    # Monotonic relief flattening + mild soft-knee compression independent of spread
    delta = pm - mu
    scale = max(float(delta.std()), 50.0)
    out = mu + alpha * scale * np.tanh(delta / scale) + (1.0 - alpha) * 0.25 * delta
    s_op = np.clip(0.30 + 0.65 * (1.0 - alpha) / 0.80, 0.30, 0.95)
    return out, float(s_op)


def degrade_plan(plan_mean: np.ndarray, plan_spread: np.ndarray, sea_mask: np.ndarray,
                 rng: np.random.Generator) -> tuple[np.ndarray, float, str]:
    """Degrade 1.92 km `plan_mean` independently of `plan_spread`, returning (degraded_mean, s, kind)."""
    pm = np.asarray(plan_mean, dtype=np.float64)
    p = float(rng.random())

    if p < 0.16:
        return pm.astype(np.float32), 0.0, "clean"
    if p < 0.25:
        sig = float(rng.uniform(0.25, 0.55))
        out = ndimage.gaussian_filter(pm, sig, mode="nearest")
        return out.astype(np.float32), round(float(rng.uniform(0.02, 0.08)), 4), "clean_soft"

    if p < 0.40:
        out, s_op = _blur(pm, rng)
        kind = "blur"
    elif p < 0.52:
        out, s_op = _quantise(pm, rng)
        kind = "quantise"
    elif p < 0.68:
        out, s_op = _elastic_warp(pm, rng)
        kind = "elastic_warp"
    elif p < 0.86:
        out, s_op = _voronoi_morph(pm, rng)
        kind = "voronoi_morph"
    else:
        out, s_op = _contrast_flatten(pm, rng)
        kind = "contrast_flatten"

    # Optional second light operator so network cannot invert one fixed filter
    if rng.random() < 0.35:
        if kind != "blur":
            out, s2 = _blur(out, rng)
            s_op = max(s_op, 0.8 * s_op + 0.2 * s2)
        else:
            out, s2 = _quantise(out, rng)
            s_op = max(s_op, 0.8 * s_op + 0.2 * s2)

    # Keep clear deep-ocean pixels at or below sea level
    sea = np.asarray(sea_mask) > 0.7
    if sea.any():
        out = np.where(sea, np.minimum(out, 0.0), out)

    # Calibrate strength s from operator severity and normalized asinh deviation
    du = float(np.sqrt(np.mean((np.arcsinh(out / G.H0) - np.arcsinh(pm / G.H0)) ** 2)))
    rel_dev = float(np.clip(du / 0.8, 0.0, 1.0))
    s = float(np.clip(0.65 * s_op + 0.35 * rel_dev, 0.05, 1.0))
    return out.astype(np.float32), round(s, 4), kind


def selftest():
    rng = np.random.default_rng(123)
    yy, xx = np.mgrid[0:36, 0:36].astype(np.float64)
    pm = 400.0 + 900.0 * np.exp(-((yy - 18) ** 2 + (xx - 14) ** 2) / 90.0) + 180.0 * np.sin(xx * 0.35)
    ps = np.full((36, 36), 60.0)
    sea = np.zeros((36, 36), dtype=np.float32)

    kinds = {}
    s_vals = []
    for _ in range(200):
        deg, s, kind = degrade_plan(pm, ps, sea, rng)
        assert deg.shape == pm.shape and np.isfinite(deg).all()
        assert 0.0 <= s <= 1.0
        kinds[kind] = kinds.get(kind, 0) + 1
        s_vals.append(s)
    print(f"sketch selftest OK | kinds={kinds} | s min/med/max={min(s_vals):.2f}/{np.median(s_vals):.2f}/{max(s_vals):.2f}")


def render_samples(out_path: Path | None = None):
    """Render real 240 m targets beside degraded 1.92 km plans, detrended spread, and strength s."""
    import rasterio
    from PIL import Image, ImageDraw

    if out_path is None:
        out_path = HERE.parent / "docs/evidence/2026-11-23-stage-g-checks/packer_sketch_samples.jpg"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sites = [("Alps", 46.55, 7.85), ("Canyon", 36.15, -112.15), ("Karst", 24.92, 110.48)]
    ops = [
        ("clean", lambda pm, ps, oc, r: (pm, 0.0)),
        ("blur", lambda pm, ps, oc, r: _blur(pm, r)),
        ("quantise", lambda pm, ps, oc, r: _quantise(pm, r)),
        ("elastic_warp", lambda pm, ps, oc, r: _elastic_warp(pm, r)),
        ("voronoi_morph", lambda pm, ps, oc, r: _voronoi_morph(pm, r)),
        ("contrast_flatten", lambda pm, ps, oc, r: _contrast_flatten(pm, r)),
    ]

    def _shade_panel(h: np.ndarray, dx: float, label: str, px: int = 200) -> Image.Image:
        gy, gx = np.gradient(h.astype(np.float64), dx)
        n = np.stack([-gx, -gy, np.ones_like(gx)]) / np.sqrt(gx ** 2 + gy ** 2 + 1.0)
        c = np.cos(np.radians(40.0)) / np.sqrt(2.0)
        sh = np.clip(n[0] * -c + n[1] * -c + n[2] * np.sin(np.radians(40.0)), 0.0, 1.0)
        im = Image.fromarray((36 + 219 * sh).astype(np.uint8)).convert("RGB").resize((px, px), Image.LANCZOS)
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 8 + 6 * len(label), 16], fill=(0, 0, 0))
        d.text((4, 2), label, fill=(255, 255, 255))
        return im

    def _spread_panel(ps: np.ndarray, label: str, px: int = 200) -> Image.Image:
        t = np.clip(np.log1p(ps) / np.log1p(180.0), 0.0, 1.0)
        rgb = np.stack([240 * t, 140 * (1.0 - np.abs(t - 0.5) * 1.5), 220 * (1.0 - t)], axis=-1).astype(np.uint8)
        im = Image.fromarray(rgb).resize((px, px), Image.NEAREST)
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 8 + 6 * len(label), 16], fill=(0, 0, 0))
        d.text((4, 2), label, fill=(255, 255, 255))
        return im

    rng = np.random.default_rng(7)
    px = 200
    rows = []
    with rasterio.open(G.COP240_DEFAULT) as cds, rasterio.open(G.ETOPO60_DEFAULT) as eds:
        for sname, la, lo in sites:
            res = G.sample_laea_240(cds, eds, la, lo, n=G.PAD_WIN)
            assert res is not None
            h288, sea288, _, _ = res
            pm36, ps36 = G.detrended_spread_240_to_1920(h288)
            cells = [
                _shade_panel(h288[16:-16, 16:-16], G.DX, f"{sname}: 240m target", px),
                _spread_panel(ps36[2:-2, 2:-2], f"spread S_m (med={np.median(ps36):.0f}m)", px),
            ]
            for op_name, fn in ops:
                deg, s_op = fn(pm36, ps36, sea288, rng)
                du = float(np.sqrt(np.mean((np.arcsinh(deg / G.H0) - np.arcsinh(pm36 / G.H0)) ** 2)))
                s_val = 0.0 if op_name == "clean" else float(np.clip(0.65 * s_op + 0.35 * min(du / 0.8, 1.0), 0.05, 1.0))
                up = G.up1920_np(deg)[16:-16, 16:-16]
                cells.append(_shade_panel(up, G.DX, f"{op_name} s={s_val:.2f}", px))
            row = Image.new("RGB", (px * len(cells), px), (20, 20, 20))
            for k, im in enumerate(cells):
                row.paste(im, (k * px, 0))
            rows.append(row)

    sheet = Image.new("RGB", (rows[0].width, px * len(rows)), (20, 20, 20))
    for i, r in enumerate(rows):
        sheet.paste(r, (0, i * px))
    sheet.save(out_path, quality=90)
    print(f"Saved sketch samples: {out_path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--render-samples", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    if a.render_samples:
        render_samples()
