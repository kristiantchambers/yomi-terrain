#!/usr/bin/env python3
"""Check 3 ("Before any GPU"): mosaic/ETOPO coast join audit & <60 deg vs >60 deg relief-vs-spread.

1. Audits 1,000 random coastal windows globally for the -42 m cop240 ocean artifact and shoreline
   jump before vs after `sample_laea_240`, plus checks 4 inland depressions (Dead Sea, Death Valley,
   Qattara, Turpan) are not misclassified as sea.
2. Samples 1,500 valid land/coast 256x256 LAEA windows (<=60 deg) and 500 (>60 deg) to quantify
   elevation vs detrended spread, asinh two-band scaling (y_base, y_res std), high-elevation flat
   ice-sheet prevalence, and tilted-ramp inflation of `mean - P5` vs detrended spread.

    ~/Code/Pilgrim/build/td-venv/bin/python stage_g/checks/check3_coast_lat60.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw
from rasterio.enums import Resampling
from scipy import ndimage

HERE = Path(__file__).resolve().parent
STAGE_G = HERE.parent
REPO = STAGE_G.parent
sys.path.insert(0, str(STAGE_G))
import geometry as G  # noqa: E402

OUT_DIR = REPO / "docs/evidence/2026-11-23-stage-g-checks"


def _colorize_elev(h: np.ndarray, vmin: float = -500.0, vmax: float = 2000.0, highlight_m42: bool = False) -> Image.Image:
    a = np.asarray(h, dtype=np.float64)
    finite = np.isfinite(a)
    land = finite & (a >= 0.0)
    sea = finite & (a < 0.0)
    t_land = np.clip(np.where(land, a, 0.0) / max(vmax, 1.0), 0.0, 1.0)
    t_sea = np.clip(np.where(sea, -a, 0.0) / max(-vmin, 1.0), 0.0, 1.0)
    rgb = np.zeros((*a.shape, 3), dtype=np.uint8)
    # Land: green-tan-brown-white
    rgb[land, 0] = np.clip(60 + 185 * (t_land[land] ** 0.7), 0, 255).astype(np.uint8)
    rgb[land, 1] = np.clip(115 + 120 * (t_land[land] ** 0.9), 0, 255).astype(np.uint8)
    rgb[land, 2] = np.clip(65 + 175 * (t_land[land] ** 1.3), 0, 255).astype(np.uint8)
    # Sea: cyan-blue-navy
    rgb[sea, 0] = np.clip(70 * (1.0 - t_sea[sea]), 0, 255).astype(np.uint8)
    rgb[sea, 1] = np.clip(145 * (1.0 - 0.65 * t_sea[sea]), 0, 255).astype(np.uint8)
    rgb[sea, 2] = np.clip(215 * (1.0 - 0.45 * t_sea[sea]), 0, 255).astype(np.uint8)
    if highlight_m42:
        m42 = finite & (np.abs(a + 42.0) <= 2.5)
        rgb[m42] = [210, 50, 180]
    rgb[~finite] = [40, 40, 48]
    return Image.fromarray(rgb)


def _label_img(im: Image.Image, text: str) -> Image.Image:
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 8 + 6 * len(text), 16], fill=(0, 0, 0))
    d.text((4, 2), text, fill=(255, 255, 255))
    return im


def audit_coasts(cds, eds, rng: np.random.Generator) -> dict:
    # Fast 0.25 deg global scan to locate coastal cells where cop240 covers land
    H_c, W_c = 145 * 4, 360 * 4   # 85N to 60S at 0.25 deg
    cop_g = cds.read(1, out_shape=(H_c, W_c), resampling=Resampling.nearest)
    cop_v = (cop_g != cds.nodata)
    # Corresponding region [85N..-60S] in ETOPO (90N..-90S at 60s -> 10800x21600)
    et_g = eds.read(1, window=rasterio.windows.Window(0, 5 * 60, 360 * 60, 145 * 60),
                    out_shape=(H_c, W_c), resampling=Resampling.average)
    has_sea = ndimage.minimum_filter(et_g, size=3) < -2.0
    has_land = ndimage.maximum_filter(et_g, size=3) > 5.0
    coast_idx = np.argwhere(cop_v & has_sea & has_land)
    rng.shuffle(coast_idx)

    raw_steps, clean_steps = [], []
    m42_windows, tested = 0, 0
    for r, c in coast_idx:
        if tested >= 1000:
            break
        lat = 85.0 - (r + rng.uniform(0.1, 0.9)) * 0.25
        lon = -180.0 + (c + rng.uniform(0.1, 0.9)) * 0.25
        if lat < -58.0 or lat > 82.0:
            continue
        res = G.sample_laea_240(cds, eds, lat, lon, n=128)
        if res is None:
            continue
        h_clean, sea, raw_cop, et240 = res
        sea_b = sea > 0.5
        land_b = ~sea_b
        if sea_b.sum() < 50 or land_b.sum() < 50:
            continue
        tested += 1

        # Raw composite (cop filled by etopo where nodata, no -42 fix or coast smooth)
        raw_comp = np.where(np.isfinite(raw_cop), raw_cop, et240)
        if ((np.abs(raw_cop + 42.0) <= 2.5) & (et240 > -30.0)).sum() >= 20:
            m42_windows += 1

        # Measure step directly across the 1-px shoreline boundary (land edge minus adjacent sea edge)
        shore_sea = sea_b & ndimage.binary_dilation(land_b, iterations=1)
        shore_land = land_b & ndimage.binary_dilation(sea_b, iterations=1)
        if shore_sea.any() and shore_land.any():
            # Compare local max-diff across 3x3 along shore_sea
            raw_nb = np.abs(raw_comp - ndimage.median_filter(np.where(land_b, raw_comp, np.nan), size=3))
            # Cleaner edge step: mean |land_edge - nearest sea_edge| via shifting 4-neighbors
            diffs_raw, diffs_clean = [], []
            for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
                s_adj = np.roll(sea_b, (dy, dx), axis=(0, 1))
                mask = land_b & s_adj
                mask[[0, -1], :] = False
                mask[:, [0, -1]] = False
                if mask.any():
                    r_sea = np.roll(raw_comp, (dy, dx), axis=(0, 1))
                    c_sea = np.roll(h_clean, (dy, dx), axis=(0, 1))
                    diffs_raw.append(np.abs(raw_comp[mask] - r_sea[mask]))
                    diffs_clean.append(np.abs(h_clean[mask] - c_sea[mask]))
            if diffs_raw:
                raw_steps.append(float(np.median(np.concatenate(diffs_raw))))
                clean_steps.append(float(np.median(np.concatenate(diffs_clean))))

    # Verify inland depressions are NOT flagged as sea
    depressions = {}
    for name, la, lo in [("dead_sea", 31.5, 35.5), ("death_valley", 36.25, -116.82),
                         ("qattara", 29.8, 27.3), ("turpan", 42.7, 89.3)]:
        res = G.sample_laea_240(cds, eds, la, lo, n=256)
        if res is not None:
            depressions[name] = {
                "sea_frac": round(float(res[1].mean()), 6),
                "min_m": round(float(res[0].min()), 1),
            }

    # Build visual coast audit sheet for 4 coastal sites
    vis_sites = [
        ("Andes coast (-20.5, -70.5)", -20.5, -70.5),
        ("Sweden coast (62.5, 18.5)",   62.5,  18.5),
        ("Norway fjord (61.5, 5.5)",    61.5,   5.5),
        ("Alaska coast (60.5, -148.0)", 60.5, -148.0),
    ]
    px = 256
    rows = []
    for title, la, lo in vis_sites:
        h_clean, sea, raw_cop, et240 = G.sample_laea_240(cds, eds, la, lo, n=256)
        p1 = _label_img(_colorize_elev(raw_cop, highlight_m42=True).resize((px, px)), f"{title} | raw cop240 (pink=-42m)")
        p2 = _label_img(_colorize_elev(et240).resize((px, px)), "ETOPO 2022 60s")
        p3 = _label_img(_colorize_elev(h_clean).resize((px, px)), "clean joined h240")
        p4 = _label_img(_colorize_elev(np.where(sea > 0.5, -100.0, 200.0), -200, 300).resize((px, px)),
                        f"sea mask ({100*sea.mean():.0f}% sea)")
        row = Image.new("RGB", (px * 4, px), (20, 20, 20))
        for k, im in enumerate((p1, p2, p3, p4)):
            row.paste(im, (k * px, 0))
        rows.append(row)
    sheet = Image.new("RGB", (px * 4, px * len(rows)), (20, 20, 20))
    for i, r in enumerate(rows):
        sheet.paste(r, (0, i * px))
    sheet.save(OUT_DIR / "check3_coast_join.jpg", quality=90)

    return {
        "coastal_windows_tested": tested,
        "m42_artifact_windows": m42_windows,
        "m42_artifact_pct": round(100.0 * m42_windows / max(tested, 1), 1),
        "raw_shore_step_p50_m": round(float(np.median(raw_steps)), 2),
        "raw_shore_step_p90_m": round(float(np.percentile(raw_steps, 90)), 2),
        "clean_shore_step_p50_m": round(float(np.median(clean_steps)), 2),
        "clean_shore_step_p90_m": round(float(np.percentile(clean_steps, 90)), 2),
        "inland_depressions": depressions,
    }


def _collect_lat_group(cds, eds, rng: np.random.Generator, lat_range: tuple[float, float], target_n: int) -> dict:
    # Scan valid 1-deg cells in cop240
    a1 = cds.read(1, out_shape=(145, 360), resampling=Resampling.nearest)
    valid = (a1 != cds.nodata)
    lats = np.arange(84.5, -60.5, -1.0)
    lons = np.arange(-179.5, 180.0, 1.0)
    pts = []
    for r in range(145):
        if lat_range[0] <= lats[r] <= lat_range[1]:
            for c in range(360):
                if valid[r, c]:
                    pts.append((float(lats[r]), float(lons[c])))
    pts = np.array(pts)

    records = []
    attempts = 0
    while len(records) < target_n and attempts < target_n * 6:
        attempts += 1
        la0, lo0 = pts[rng.integers(0, len(pts))]
        lat = la0 + rng.uniform(-0.4, 0.4)
        lon = lo0 + rng.uniform(-0.4, 0.4)
        res = G.sample_laea_240(cds, eds, lat, lon, n=256)
        if res is None:
            continue
        h, sea, _, _ = res
        land = sea < 0.5
        if land.mean() < 0.15:
            continue

        pm_c, ps_c = G.detrended_spread_240_to_plan(h)
        pm_240 = G.up_plan_np(pm_c)
        sm_240 = G.upsample_spread_np(ps_c)
        y = G.encode_targets_np(h, pm_240, sm_240)
        y_base, y_res = y[0], y[1]

        # Compare mean - P5 (TD's proxy) vs detrended spread on land 8x8 blocks
        blocks = h.astype(np.float64).reshape(32, 8, 32, 8).transpose(0, 2, 1, 3)
        sea_b = (sea >= 0.5).reshape(32, 8, 32, 8).transpose(0, 2, 1, 3).mean(axis=(-2, -1))
        land_b = sea_b < 0.1
        if land_b.sum() < 16:
            continue
        m_p5 = blocks.mean(axis=(-2, -1)) - np.percentile(blocks, 5, axis=(-2, -1))
        sm_land = float(ps_c[land_b].mean())
        mp5_land = float(m_p5[land_b].mean())

        gy, gx = np.gradient(h.astype(np.float64), G.DX)
        sl = np.degrees(np.arctan(np.hypot(gx, gy)))
        sl_land = sl[land]
        h_land = h[land]

        elev_mean = float(h_land.mean())
        records.append({
            "lat": lat,
            "elev_mean": elev_mean,
            "spread_mean": sm_land,
            "spread_p50": float(np.median(ps_c[land_b])),
            "mean_minus_p5": mp5_land,
            "y_base_std": float(y_base[land].std()),
            "y_res_std": float(y_res[land].std()),
            "slope_p50": float(np.median(sl_land)),
            "slope_p90": float(np.percentile(sl_land, 90)),
            "ice_like": bool(elev_mean > 1000.0 and sm_land < 10.0),
        })

    arr = {k: np.array([r[k] for r in records]) for k in records[0]}
    # Elevation-binned y_res_std to verify scale invariance
    bins = [("lt200m", (-1000, 200)), ("200_1000m", (200, 1000)), ("1000_2500m", (1000, 2500)), ("gt2500m", (2500, 9000))]
    by_elev = {}
    for bname, (lo, hi) in bins:
        m = (arr["elev_mean"] >= lo) & (arr["elev_mean"] < hi)
        if m.sum() >= 5:
            by_elev[bname] = {
                "n": int(m.sum()),
                "spread_med": round(float(np.median(arr["spread_mean"][m])), 2),
                "y_res_std_med": round(float(np.median(arr["y_res_std"][m])), 3),
                "y_base_std_med": round(float(np.median(arr["y_base_std"][m])), 3),
            }

    return {
        "n_windows": len(records),
        "elev_p50_m": round(float(np.median(arr["elev_mean"])), 1),
        "elev_p90_m": round(float(np.percentile(arr["elev_mean"], 90)), 1),
        "spread_p50_m": round(float(np.median(arr["spread_mean"])), 2),
        "spread_p90_m": round(float(np.percentile(arr["spread_mean"], 90)), 2),
        "mean_minus_p5_over_spread_p50": round(float(np.median(arr["mean_minus_p5"] / np.maximum(arr["spread_mean"], 0.5))), 2),
        "y_base_std_med": round(float(np.median(arr["y_base_std"])), 3),
        "y_res_std_med": round(float(np.median(arr["y_res_std"])), 3),
        "slope_p50_deg": round(float(np.median(arr["slope_p50"])), 2),
        "slope_p90_deg": round(float(np.median(arr["slope_p90"])), 2),
        "high_flat_ice_pct": round(float(arr["ice_like"].mean() * 100.0), 2),
        "by_elev_bin": by_elev,
        "_raw": arr,
    }


def _plot_spread_summary(le60: dict, gt60: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), dpi=140)
    a1, a2 = le60["_raw"], gt60["_raw"]

    # 1. Elevation vs detrended spread
    ax = axes[0]
    ax.scatter(a1["elev_mean"], a1["spread_mean"], s=6, alpha=0.35, label=f"<=60 deg (n={len(a1['elev_mean'])})")
    ax.scatter(a2["elev_mean"], a2["spread_mean"], s=8, alpha=0.45, label=f">60 deg (n={len(a2['elev_mean'])})")
    ax.axhline(10.0, color="gray", ls="--", lw=0.8)
    ax.axvline(1000.0, color="gray", ls="--", lw=0.8)
    ax.set_xlabel("Window mean land elevation (m)")
    ax.set_ylabel("Mean detrended spread S_m (m)")
    ax.set_title("Elevation vs detrended spread")
    ax.set_ylim(0, 220)
    ax.legend(fontsize=8)

    # 2. y_res_std invariance vs elevation
    ax = axes[1]
    ax.scatter(a1["elev_mean"], a1["y_res_std"], s=6, alpha=0.35, label="<=60 deg")
    ax.scatter(a2["elev_mean"], a2["y_res_std"], s=8, alpha=0.45, label=">60 deg")
    ax.axhline(np.median(a1["y_res_std"]), color="C0", ls="--", lw=1.2, label=f"med y_res std={np.median(a1['y_res_std']):.2f}")
    ax.set_xlabel("Window mean land elevation (m)")
    ax.set_ylabel("std(u_hp / S_u)")
    ax.set_title("asinh normalized residual std across elevation")
    ax.set_ylim(0, 2.5)
    ax.legend(fontsize=8)

    # 3. Spread distribution <60 vs >60
    ax = axes[2]
    bins = np.linspace(0, 180, 36)
    ax.hist(np.clip(a1["spread_mean"], 0, 180), bins=bins, density=True, alpha=0.5, label="<=60 deg")
    ax.hist(np.clip(a2["spread_mean"], 0, 180), bins=bins, density=True, alpha=0.5, label=">60 deg")
    ax.set_xlabel("Detrended spread S_m (m)")
    ax.set_ylabel("Density")
    ax.set_title("Spread distribution: <=60 vs >60 deg")
    ax.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(OUT_DIR / "check3_lat60_spread.jpg", dpi=140)
    plt.close(fig)


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2026)

    with rasterio.open(G.COP240_DEFAULT) as cds, rasterio.open(G.ETOPO60_DEFAULT) as eds:
        coast_res = audit_coasts(cds, eds, rng)
        print("Coast audit:", json.dumps(coast_res), flush=True)

        le60 = _collect_lat_group(cds, eds, rng, (-58.0, 60.0), target_n=1500)
        gt60 = _collect_lat_group(cds, eds, rng, (60.0, 84.0), target_n=500)

    _plot_spread_summary(le60, gt60)
    le60.pop("_raw")
    gt60.pop("_raw")

    out = {
        "elapsed_s": round(time.time() - t0, 1),
        "coast": coast_res,
        "le_60": le60,
        "gt_60": gt60,
    }
    (OUT_DIR / "check3_coast_lat60.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"check3_coast_lat60 done in {out['elapsed_s']}s")
    print("<=60:", json.dumps(le60))
    print(">60: ", json.dumps(gt60))


if __name__ == "__main__":
    main()
