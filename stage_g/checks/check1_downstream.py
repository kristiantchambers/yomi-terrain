#!/usr/bin/env python3
"""Check 1 ("Before any GPU"): downstream lv30-v2 + lv75-v2 spectral sensitivity.

Feeds bare-earth 240 m ground from cop240_global.tif (plain, +/-15%, +/-30% 240 m high-pass,
and sigma=0.6 Gaussian blur) through Pilgrim's shipped lv30-v2-karst and lv75-v2-karst on MPS.
Measures 30 m and 7.5 m relief amplification, 5-band spectral ratios, steep slopes, and Patch KID.

    ~/Code/Pilgrim/build/td-venv/bin/python stage_g/checks/check1_downstream.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
import torch
from PIL import Image, ImageDraw
from scipy import ndimage

HERE = Path(__file__).resolve().parent
STAGE_G = HERE.parent
REPO = STAGE_G.parent
PILGRIM = Path("/Users/krisalberic/Code/Pilgrim")

sys.path.insert(0, str(STAGE_G))
sys.path.insert(0, str(PILGRIM / "runtime/tdrt/tools/train"))
sys.path.insert(0, str(PILGRIM / "build/onnx-probe"))

import geometry as G  # noqa: E402
import exam30 as E30  # noqa: E402
import level_train as LT  # noqa: E402
import lv30_inputs as I30  # noqa: E402
import probe  # noqa: E402

OUT_DIR = REPO / "docs/evidence/2026-11-23-stage-g-checks"
SITES = [
    ("grand_canyon", 36.10, -112.10),
    ("alps",         46.50,    7.75),
    ("guilin",       24.92,  110.52),
    ("cascades",     48.50, -121.20),
    ("sahara",       24.50,    9.50),
    ("plains",       40.00, -104.00),
]
PERTURBS = [
    ("hp_m30", -0.30, 0.0),
    ("hp_m15", -0.15, 0.0),
    ("plain",   0.00, 0.0),
    ("hp_p15", +0.15, 0.0),
    ("hp_p30", +0.30, 0.0),
    ("blur06",  0.00, 0.6),
]


def shade(h: np.ndarray, dx: float, alt: float = 40.0) -> np.ndarray:
    gy, gx = np.gradient(h.astype(np.float64), dx)
    n = np.stack([-gx, -gy, np.ones_like(gx)]) / np.sqrt(gx ** 2 + gy ** 2 + 1.0)
    c = np.cos(np.radians(alt)) / np.sqrt(2.0)
    s = np.clip(n[0] * -c + n[1] * -c + n[2] * np.sin(np.radians(alt)), 0.0, 1.0)
    return (36 + 219 * s).astype(np.uint8)


def panel(h: np.ndarray, dx: float, label: str, px: int = 320) -> Image.Image:
    im = Image.fromarray(shade(h, dx)).convert("RGB").resize((px, px), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 8 + 6 * len(label), 16], fill=(0, 0, 0))
    d.text((4, 2), label, fill=(255, 255, 255))
    return im


def apply_perturb(s240: np.ndarray, alpha: float, blur_sig: float) -> np.ndarray:
    a = s240.astype(np.float64)
    if blur_sig > 0.0:
        return ndimage.gaussian_filter(a, blur_sig, mode="mirror").astype(np.float32)
    if abs(alpha) < 1e-9:
        return a.astype(np.float32)
    lp = ndimage.gaussian_filter(a, 2.0, mode="mirror")
    return (lp + (1.0 + alpha) * (a - lp)).astype(np.float32)


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    n30, m30, l30 = probe.load("lv30")
    n75, m75, l75 = probe.load("lv75")
    n30, n75 = n30.to(dev).eval(), n75.to(dev).eval()
    m30 = {**m30, **{k: v for k, v in l30.items() if k not in m30}}
    m75 = {**m75, **{k: v for k, v in l75.items() if k not in m75}}

    # Load 64x64 @ 240 m bare-earth LAEA boxes from cop240_global.tif
    boxes = {}
    with rasterio.open(G.COP240_DEFAULT) as cds, rasterio.open(G.ETOPO60_DEFAULT) as eds:
        for name, lat, lon in SITES:
            res = G.sample_laea_240(cds, eds, lat, lon, n=64)
            assert res is not None, f"Failed to read {name}"
            boxes[name] = res[0]

    by_site = {}
    plain_feats = []
    feats_by_tag = {tag: [] for tag, _, _ in PERTURBS}
    visual_rows = []
    vis_sites = {"grand_canyon", "alps", "guilin"}

    with torch.no_grad():
        for name, lat, lon in SITES:
            s240_base = boxes[name]
            by_site[name] = {}
            plain_stats = None
            vis_panels = {}

            for tag, alpha, blur_sig in PERTURBS:
                s240 = apply_perturb(s240_base, alpha, blur_sig)
                area240 = np.log10(I30.area240_m2(s240)).astype(np.float32)
                g30 = E30.draw_window(n30, m30, s240, area240, None, None, 1, dev, seed=11, blur_s=0.0, is_lidar=1.0)
                n7 = 4 * g30.shape[0] - 128
                g75 = LT.draw(n75, m75, g30, None, None, n7, 1, dev, seed=11, i0=64, tile=int(m75["crop"]))[64:64 + n7, 64:64 + n7]

                # 240 m HP stats (interior [8:-8, 8:-8])
                hp240_in = (s240 - ndimage.gaussian_filter(s240.astype(np.float64), 2.0, mode="mirror"))[8:-8, 8:-8]
                s240_hp_std = float(hp240_in.std())

                # 30 m stats (interior [16:-16, 16:-16])
                hp30_std = float(E30.hp240(g30)[16:-16, 16:-16].std())
                sl30 = E30.slope_deg(g30)[16:-16, 16:-16]
                b30 = E30.band_rms(g30)
                feats_by_tag[tag].append(E30.patch_feats(g30))

                # 7.5 m stats (interior [32:-32, 32:-32])
                g75_i = g75[32:-32, 32:-32]
                hp75_30 = float((g75 - ndimage.gaussian_filter(g75, 4.0, mode="mirror"))[32:-32, 32:-32].std())
                hp75_120 = float((g75 - ndimage.gaussian_filter(g75, 16.0, mode="mirror"))[32:-32, 32:-32].std())
                gy7, gx7 = np.gradient(g75_i, 7.5)
                sl75 = np.degrees(np.arctan(np.hypot(gx7, gy7)))

                rec = {
                    "s240_hp_std_m": round(s240_hp_std, 3),
                    "lv30_hp240_std_m": round(hp30_std, 3),
                    "lv30_bands_m": [round(v, 3) for v in b30],
                    "lv30_over35_pct": round(float((sl30 > 35.0).mean() * 100.0), 2),
                    "lv75_fine30_std_m": round(hp75_30, 3),
                    "lv75_hp120_std_m": round(hp75_120, 3),
                    "lv75_over35_pct": round(float((sl75 > 35.0).mean() * 100.0), 2),
                }
                by_site[name][tag] = rec
                if tag == "plain":
                    plain_stats = rec
                if name in vis_sites and tag in ("hp_m15", "plain", "hp_p15"):
                    vis_panels[tag] = (s240[16:-16, 16:-16], g30[64:192, 64:192], g75[256:640, 256:640])

            # Compute ratios vs plain for each site
            for tag, _, _ in PERTURBS:
                r = by_site[name][tag]
                r["in240_hp_ratio"] = round(r["s240_hp_std_m"] / max(plain_stats["s240_hp_std_m"], 1e-6), 4)
                r["lv30_hp_ratio"] = round(r["lv30_hp240_std_m"] / max(plain_stats["lv30_hp240_std_m"], 1e-6), 4)
                r["lv30_band_ratios"] = [round(a / max(b, 1e-6), 4) for a, b in zip(r["lv30_bands_m"], plain_stats["lv30_bands_m"])]
                r["lv75_fine_ratio"] = round(r["lv75_fine30_std_m"] / max(plain_stats["lv75_fine30_std_m"], 1e-6), 4)

            if name in vis_sites:
                px = 280
                row = Image.new("RGB", (px * 9, px), (20, 20, 20))
                col = 0
                for lvl_idx, (lvl_name, dx_lvl) in enumerate([("240m", 240.0), ("30m", 30.0), ("7.5m", 7.5)]):
                    for tag_v, lbl in [("hp_m15", "-15%"), ("plain", "plain"), ("hp_p15", "+15%")]:
                        im = panel(vis_panels[tag_v][lvl_idx], dx_lvl, f"{name} {lvl_name} ({lbl})", px=px)
                        row.paste(im, (col * px, 0))
                        col += 1
                visual_rows.append(row)

    # Aggregate across all 6 sites per perturbation
    plain_f = np.vstack(feats_by_tag["plain"])
    summary = {}
    xs_log, ys30_log, ys75_log = [], [], []
    for tag, alpha, blur_sig in PERTURBS:
        vals = [by_site[s][tag] for s, _, _ in SITES]
        kid = round(E30.kid_poly(np.vstack(feats_by_tag[tag]), plain_f), 5) if tag != "plain" else 0.0
        in_r = float(np.median([v["in240_hp_ratio"] for v in vals]))
        r30 = float(np.median([v["lv30_hp_ratio"] for v in vals]))
        r75 = float(np.median([v["lv75_fine_ratio"] for v in vals]))
        band_med = [round(float(np.median([v["lv30_band_ratios"][b] for v in vals])), 4) for b in range(5)]
        summary[tag] = {
            "in240_hp_ratio_med": round(in_r, 4),
            "lv30_hp_ratio_med": round(r30, 4),
            "lv30_band_ratios_med": band_med,
            "lv30_over35_pct_med": round(float(np.median([v["lv30_over35_pct"] for v in vals])), 2),
            "lv30_kid_vs_plain": kid,
            "lv75_fine_ratio_med": round(r75, 4),
            "lv75_over35_pct_med": round(float(np.median([v["lv75_over35_pct"] for v in vals])), 2),
        }
        if blur_sig == 0.0:
            for v in vals:
                xs_log.append(np.log(max(v["in240_hp_ratio"], 1e-4)))
                ys30_log.append(np.log(max(v["lv30_hp_ratio"], 1e-4)))
                ys75_log.append(np.log(max(v["lv75_fine_ratio"], 1e-4)))

    gamma_30 = float(np.polyfit(xs_log, ys30_log, 1)[0])
    gamma_75 = float(np.polyfit(xs_log, ys75_log, 1)[0])

    sheet = Image.new("RGB", (visual_rows[0].width, visual_rows[0].height * len(visual_rows)), (20, 20, 20))
    for i, r in enumerate(visual_rows):
        sheet.paste(r, (0, i * r.height))
    sheet.save(OUT_DIR / "check1_downstream.jpg", quality=90)

    out = {
        "device": str(dev),
        "elapsed_s": round(time.time() - t0, 1),
        "fitted_exponent_lv30": round(gamma_30, 3),
        "fitted_exponent_lv75": round(gamma_75, 3),
        "summary": summary,
        "by_site": by_site,
    }
    (OUT_DIR / "check1_downstream.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"check1_downstream done in {out['elapsed_s']}s | exp_lv30={gamma_30:.3f} exp_lv75={gamma_75:.3f}")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
