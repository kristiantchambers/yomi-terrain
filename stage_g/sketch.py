#!/usr/bin/env python3
"""On-the-fly sketch degradation suite paired with explicit fidelity/strength s in [0, 1].

Transforms clean 960 m `plan_mean` (80x80 padded coarse cells) into sketch-like buyer inputs
while leaving `plan_spread` untouched (and signalling `force_drop_spread=True` on warped/heavy
sketches so G2 cannot cheat by reading original ridge locations off un-warped `plan_spread`).

    ~/Code/Pilgrim/build/td-venv/bin/python stage_g/sketch.py --selftest --render-samples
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
    sc = pm.shape[0] / 40.0
    sig = float(rng.uniform(0.5, 3.5))
    out = ndimage.gaussian_filter(pm, sig * sc, mode="nearest")
    s_op = np.clip((sig - 0.3) / 3.2, 0.15, 0.85)
    return out, float(s_op)


def _quantise(pm: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    # Relief-relative step so flat plains (<100 m relief) are not wiped to a single constant value
    relief = max(float(np.percentile(pm, 95) - np.percentile(pm, 5)), 30.0)
    n_steps = float(rng.uniform(3.0, 12.0))
    step = float(np.clip(relief / n_steps, 15.0, 400.0))
    soft = float(rng.uniform(0.05, 0.35))
    u = pm / step
    fl = np.floor(u)
    fr = np.clip((u - fl - (1.0 - soft)) / max(soft, 1e-3), 0.0, 1.0)
    out = step * (fl + fr * fr * (3.0 - 2.0 * fr))
    s_op = np.clip(0.25 + 0.50 * (12.0 - n_steps) / 9.0, 0.25, 0.78)
    return out, float(s_op)


def _elastic_warp(pm: np.ndarray, rng: np.random.Generator, amp_lo: float = 1.0, amp_hi: float = 3.2) -> tuple[np.ndarray, float]:
    H, W = pm.shape
    sc = H / 40.0
    amp_cells = float(rng.uniform(amp_lo, amp_hi))
    sig = float(rng.uniform(3.0, 7.0)) * sc
    dy = ndimage.gaussian_filter(rng.standard_normal((H, W)), sig, mode="mirror")
    dx = ndimage.gaussian_filter(rng.standard_normal((H, W)), sig, mode="mirror")
    dy = dy / max(float(dy.std()), 1e-6) * (amp_cells * sc)
    dx = dx / max(float(dx.std()), 1e-6) * (amp_cells * sc)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    out = ndimage.map_coordinates(pm, [yy + dy, xx + dx], order=1, mode="nearest")
    s_op = np.clip(0.35 + 0.55 * (amp_cells - 1.0) / 2.2, 0.35, 0.92)
    return out, float(s_op)


def _voronoi_morph(pm: np.ndarray, rng: np.random.Generator, k_lo: int = 12, k_hi: int = 49) -> tuple[np.ndarray, float]:
    H, W = pm.shape
    sc = H / 40.0
    k_pts = int(rng.integers(k_lo, k_hi))
    py = rng.uniform(0, H, size=k_pts)
    px = rng.uniform(0, W, size=k_pts)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    d2 = (yy[:, :, None] - py[None, None, :]) ** 2 + (xx[:, :, None] - px[None, None, :]) ** 2
    lbl = np.argmin(d2, axis=2)
    sums = np.bincount(lbl.ravel(), weights=pm.ravel(), minlength=k_pts)
    cnts = np.maximum(np.bincount(lbl.ravel(), minlength=k_pts), 1)
    out = (sums / cnts)[lbl]

    morph_choice = int(rng.integers(0, 3))
    msz = max(3, int(round(int(rng.choice([3, 5])) * sc)) | 1)
    if morph_choice == 1:
        out = ndimage.grey_opening(out, size=(msz, msz))
    elif morph_choice == 2:
        out = ndimage.grey_closing(out, size=(msz, msz))
    if rng.random() < 0.65:
        out = ndimage.gaussian_filter(out, float(rng.uniform(0.4, 1.1)) * sc, mode="nearest")
    s_op = np.clip(0.45 + 0.50 * (k_hi - k_pts) / max(k_hi - k_lo, 1), 0.45, 0.95)
    return out, float(s_op)


def _contrast_flatten(pm: np.ndarray, sea_mask: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    # Anchor at sea level (0.0 m) on coastal windows so near-coast land does not jump across 0 m
    is_coastal = bool((np.asarray(sea_mask) > 0.3).any())
    mu = 0.0 if is_coastal else float(pm.mean())
    alpha = float(rng.uniform(0.20, 0.65))
    delta = pm - mu
    scale = max(float(delta.std()), 50.0)
    out = mu + alpha * scale * np.tanh(delta / scale) + (1.0 - alpha) * 0.25 * delta
    s_op = np.clip(0.30 + 0.65 * (1.0 - alpha) / 0.80, 0.30, 0.95)
    return out, float(s_op)


def _procedural_noise(pm: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """Corrupt coarse plan with multi-octave fBm + ridged procedural noise (simulates `buyer_noise`)."""
    H, W = pm.shape
    sc = H / 40.0
    z = np.zeros((H, W), dtype=np.float64)
    for k, sig in enumerate((5.5, 2.8, 1.4)):
        f = ndimage.gaussian_filter(rng.standard_normal((H, W)), sig * sc, mode="mirror")
        f /= max(float(f.std()), 1e-6)
        if k < 2 and rng.random() < 0.6:
            f = 0.65 * f + 0.35 * (1.0 - np.abs(f))
        z += f * (0.55 ** k)
    z = (z - z.mean()) / max(float(z.std()), 1e-6)
    pm_s = ndimage.gaussian_filter(pm, float(rng.uniform(1.0, 2.5)) * sc, mode="nearest")
    amp = max(float(pm.std()), 60.0) * float(rng.uniform(0.30, 0.75))
    w = float(rng.uniform(0.35, 0.85))
    out = (1.0 - w) * pm + w * (pm_s + amp * z)
    s_op = np.clip(0.40 + 0.50 * w, 0.40, 0.90)
    return out, float(s_op)


def _heavy_sketch(pm: np.ndarray, sea_mask: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, float]:
    """High-abstraction s in [0.80, 1.0] Azgaar / coarse blockout sketch."""
    sc = pm.shape[0] / 40.0
    if rng.random() < 0.55:
        out, s1 = _voronoi_morph(pm, rng, k_lo=8, k_hi=22)
        out = ndimage.gaussian_filter(out, float(rng.uniform(0.9, 2.2)) * sc, mode="nearest")
        s_op = max(s1, float(rng.uniform(0.82, 0.96)))
    else:
        out, s1 = _contrast_flatten(pm, sea_mask, rng)
        out, s2 = _elastic_warp(out, rng, amp_lo=2.0, amp_hi=4.0)
        out = ndimage.gaussian_filter(out, float(rng.uniform(0.8, 1.8)) * sc, mode="nearest")
        s_op = max(0.84, 0.5 * (s1 + s2))
    return out, float(np.clip(s_op, 0.82, 0.98))


def degrade_plan(plan_mean: np.ndarray, plan_spread: np.ndarray, sea_mask: np.ndarray,
                 rng: np.random.Generator, clean_share: float = 0.75) -> tuple[np.ndarray, np.ndarray, float, str, bool]:
    """Degrade 1.92 km `plan_mean` independently of `plan_spread`.

    Returns `(degraded_mean, degraded_sea_mask, s, kind, force_drop_spread)`.
    Default `clean_share=0.75` keeps 75% pure clean `s=0`, ~8% `clean_soft`, and ~17% across all 7 sketch kinds.
    """
    pm = np.asarray(plan_mean, dtype=np.float64)
    sea_in = np.clip(np.asarray(sea_mask, dtype=np.float64), 0.0, 1.0)
    p = float(rng.random())
    c_sh = float(np.clip(clean_share, 0.0, 1.0))

    if p < c_sh:
        return pm.astype(np.float32), sea_in.astype(np.float32), 0.0, "clean", False
    rem = max(1.0 - c_sh, 1e-6)
    q = (p - c_sh) / rem   # uniform in [0, 1) over non-clean share

    if q < 0.30:
        sig = float(rng.uniform(0.25, 0.55))
        out = ndimage.gaussian_filter(pm, sig, mode="nearest")
        return out.astype(np.float32), sea_in.astype(np.float32), round(float(rng.uniform(0.02, 0.08)), 4), "clean_soft", False

    u = (q - 0.30) / 0.70  # uniform in [0, 1) over 7 sketch kinds
    if u < 1.0 / 7.0:
        out, s_op = _blur(pm, rng)
        kind = "blur"
    elif u < 2.0 / 7.0:
        out, s_op = _quantise(pm, rng)
        kind = "quantise"
    elif u < 3.0 / 7.0:
        out, s_op = _elastic_warp(pm, rng)
        kind = "elastic_warp"
    elif u < 4.0 / 7.0:
        out, s_op = _voronoi_morph(pm, rng)
        kind = "voronoi_morph"
    elif u < 5.0 / 7.0:
        out, s_op = _contrast_flatten(pm, sea_in, rng)
        kind = "contrast_flatten"
    elif u < 6.0 / 7.0:
        out, s_op = _procedural_noise(pm, rng)
        kind = "procedural_noise"
    else:
        out, s_op = _heavy_sketch(pm, sea_in, rng)
        kind = "heavy_sketch"

    # Optional second light operator so the network cannot invert one fixed filter
    if kind != "heavy_sketch" and rng.random() < 0.30:
        if kind != "blur":
            out, s2 = _blur(out, rng)
        else:
            out, s2 = _quantise(out, rng)
        s_op = max(s_op, 0.8 * s_op + 0.2 * s2)

    # Keep clear deep-ocean cells at or below sea level
    deep_sea = sea_in > 0.7
    if deep_sea.any():
        out = np.where(deep_sea, np.minimum(out, 0.0), out)

    du = float(np.sqrt(np.mean((np.arcsinh(out / G.H0) - np.arcsinh(pm / G.H0)) ** 2)))
    rel_dev = float(np.clip(du / 0.8, 0.0, 1.0))
    if kind == "heavy_sketch":
        s = float(np.clip(max(0.80, 0.70 * s_op + 0.30 * rel_dev), 0.80, 1.0))
    else:
        s = float(np.clip(0.65 * s_op + 0.35 * rel_dev, 0.05, 1.0))

    # Keep degraded ocean mask consistent with shifted coastlines on moderate/heavy sketches
    if s > 0.25 and (sea_in > 0.1).any():
        deg_sea_est = ndimage.gaussian_filter((out <= 0.0).astype(np.float64), 0.5, mode="nearest")
        blend = float(np.clip((s - 0.25) / 0.55, 0.0, 0.85))
        deg_sea = np.clip((1.0 - blend) * sea_in + blend * deg_sea_est, 0.0, 1.0)
    else:
        deg_sea = sea_in

    # Kill un-warped spread geometry leakage cleanly via conditional spread dropout
    force_drop_spread = bool(
        kind == "elastic_warp"
        or (kind in ("voronoi_morph", "procedural_noise", "heavy_sketch") and s > 0.50 and rng.random() < 0.80)
    )
    return out.astype(np.float32), deg_sea.astype(np.float32), round(s, 4), kind, force_drop_spread


def selftest():
    rng = np.random.default_rng(123)
    c_sz = G.PAD_WIN // G.COARSE_FACTOR
    yy, xx = np.mgrid[0:c_sz, 0:c_sz].astype(np.float64)
    pm = 400.0 + 900.0 * np.exp(-((yy - 20) ** 2 + (xx - 16) ** 2) / 90.0) + 180.0 * np.sin(xx * 0.35)
    ps = np.full((c_sz, c_sz), 60.0)
    sea = (pm < 260.0).astype(np.float32)

    kinds, s_vals, drop_warp, n_warp, n_hi = {}, [], 0, 0, 0
    for _ in range(800):
        deg, dsea, s, kind, drop_sp = degrade_plan(pm, ps, sea, rng, clean_share=0.75)
        assert deg.shape == pm.shape and dsea.shape == sea.shape
        assert np.isfinite(deg).all() and np.isfinite(dsea).all()
        assert 0.0 <= s <= 1.0
        kinds[kind] = kinds.get(kind, 0) + 1
        s_vals.append(s)
        if kind == "elastic_warp":
            n_warp += 1
            drop_warp += int(drop_sp)
        if s >= 0.80:
            n_hi += 1
    assert n_warp > 0 and drop_warp == n_warp, "elastic_warp must always force_drop_spread"
    assert len(kinds) == 9, f"Expected all 9 sketch kinds, got {kinds}"
    assert 0.68 <= kinds.get("clean", 0) / 800.0 <= 0.82, f"Expected ~75% clean, got {kinds.get('clean', 0)}/800"
    assert n_hi >= 10, f"Expected >=1.2% heavy s>=0.80 sketches, got {n_hi}/800"
    print(f"sketch selftest OK | kinds={kinds} | s min/med/max={min(s_vals):.2f}/{np.median(s_vals):.2f}/{max(s_vals):.2f} | "
          f"hi_s_pct={100*n_hi/800:.1f}%")


def render_samples(out_path: Path | None = None):
    """Render real 240 m targets beside degraded 960 m plans, detrended spread, and strength s."""
    import rasterio
    from PIL import Image, ImageDraw

    if out_path is None:
        out_path = HERE.parent / "docs/evidence/2026-11-23-stage-g-checks/packer_sketch_samples.jpg"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    sites = [("Alps", 46.55, 7.85), ("Canyon", 36.15, -112.15), ("AndesCoast", -20.50, -70.05)]
    ops = [
        ("clean", lambda pm, ps, oc, r: (pm, 0.0)),
        ("blur", lambda pm, ps, oc, r: _blur(pm, r)),
        ("quantise", lambda pm, ps, oc, r: _quantise(pm, r)),
        ("elastic_warp", lambda pm, ps, oc, r: _elastic_warp(pm, r)),
        ("voronoi_morph", lambda pm, ps, oc, r: _voronoi_morph(pm, r)),
        ("contrast_flat", lambda pm, ps, oc, r: _contrast_flatten(pm, oc, r)),
        ("proc_noise", lambda pm, ps, oc, r: _procedural_noise(pm, r)),
        ("heavy_sketch", lambda pm, ps, oc, r: _heavy_sketch(pm, oc, r)),
    ]

    def _shade_panel(h: np.ndarray, dx: float, label: str, px: int = 180) -> Image.Image:
        gy, gx = np.gradient(h.astype(np.float64), dx)
        n = np.stack([-gx, -gy, np.ones_like(gx)]) / np.sqrt(gx ** 2 + gy ** 2 + 1.0)
        c = np.cos(np.radians(40.0)) / np.sqrt(2.0)
        sh = np.clip(n[0] * -c + n[1] * -c + n[2] * np.sin(np.radians(40.0)), 0.0, 1.0)
        im = Image.fromarray((36 + 219 * sh).astype(np.uint8)).convert("RGB").resize((px, px), Image.LANCZOS)
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 8 + 6 * len(label), 16], fill=(0, 0, 0))
        d.text((4, 2), label, fill=(255, 255, 255))
        return im

    def _spread_panel(ps: np.ndarray, label: str, px: int = 180) -> Image.Image:
        t = np.clip(np.log1p(ps) / np.log1p(180.0), 0.0, 1.0)
        rgb = np.stack([240 * t, 140 * (1.0 - np.abs(t - 0.5) * 1.5), 220 * (1.0 - t)], axis=-1).astype(np.uint8)
        im = Image.fromarray(rgb).resize((px, px), Image.NEAREST)
        d = ImageDraw.Draw(im)
        d.rectangle([0, 0, 8 + 6 * len(label), 16], fill=(0, 0, 0))
        d.text((4, 2), label, fill=(255, 255, 255))
        return im

    rng = np.random.default_rng(7)
    px = 180
    rows = []
    c_sz = G.PAD_WIN // G.COARSE_FACTOR
    m_off = (G.PAD_WIN - G.WIN) // 2   # 32 px margin
    c_off = m_off // G.COARSE_FACTOR
    with rasterio.open(G.COP240_DEFAULT) as cds, rasterio.open(G.ETOPO60_DEFAULT) as eds:
        for sname, la, lo in sites:
            res = G.sample_laea_240(cds, eds, la, lo, n=G.PAD_WIN)
            assert res is not None
            h_pad, sea_pad, _, _ = res
            pm_c, ps_c = G.detrended_spread_240_to_plan(h_pad)
            sea_c = sea_pad.reshape(c_sz, G.COARSE_FACTOR, c_sz, G.COARSE_FACTOR).mean(axis=(1, 3))
            cells = [
                _shade_panel(h_pad[m_off:m_off + G.WIN, m_off:m_off + G.WIN], G.DX, f"{sname}: 240m target", px),
                _spread_panel(ps_c[c_off:c_sz - c_off, c_off:c_sz - c_off], f"spread S_m (med={np.median(ps_c):.0f}m)", px),
            ]
            for op_name, fn in ops:
                deg, s_op = fn(pm_c, ps_c, sea_c, rng)
                du = float(np.sqrt(np.mean((np.arcsinh(deg / G.H0) - np.arcsinh(pm_c / G.H0)) ** 2)))
                if op_name == "clean":
                    s_val = 0.0
                elif op_name == "heavy_sketch":
                    s_val = float(np.clip(max(0.80, 0.70 * s_op + 0.30 * min(du / 0.8, 1.0)), 0.80, 1.0))
                else:
                    s_val = float(np.clip(0.65 * s_op + 0.35 * min(du / 0.8, 1.0), 0.05, 1.0))
                up = G.up_plan_np(deg)[m_off:m_off + G.WIN, m_off:m_off + G.WIN]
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
