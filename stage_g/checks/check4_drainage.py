#!/usr/bin/env python3
"""Check 4 ("Before any GPU"): D8 drainage on 10 blockouts + 10 Azgaar-style maps vs 10 real 1.92 km plans.

Clean-room Priority-Flood + D8 flow accumulation at 1.92 km grid spacing (dx=1920 m, 64x64 cells = 122.9 km).
Quantifies:
  - Straight-run channel fraction (stream cells continuing >= 4 steps in identical D8 direction — the
    parallel-channel artifact on smooth blockouts & Azgaar maps).
  - Drainage density & pit-fill fraction.
  - On real 1.92 km plans from cop240_global.tif: correlation between D8 area statistics and true
    240 m detrended spread (demonstrating roughness leakage when drainage is fed directly).

    ~/Code/Pilgrim/build/td-venv/bin/python stage_g/checks/check4_drainage.py
"""
from __future__ import annotations

import heapq
import json
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image, ImageDraw
from scipy import ndimage, stats

HERE = Path(__file__).resolve().parent
STAGE_G = HERE.parent
REPO = STAGE_G.parent
sys.path.insert(0, str(STAGE_G))
import geometry as G  # noqa: E402

OUT_DIR = REPO / "docs/evidence/2026-11-23-stage-g-checks"
N_GRID = 64
DX_M = G.PLAN_DX  # 1920 m
CELL_KM2 = (DX_M / 1000.0) ** 2  # 3.6864 km^2
STREAM_KM2 = 25.0


def priority_flood_d8(h: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Clean-room Priority-Flood pit fill + D8 receiver & upstream accumulation (km^2)."""
    a = np.asarray(h, dtype=np.float64)
    H, W = a.shape
    filled = a.copy()
    seen = np.zeros((H, W), dtype=bool)
    heap: list[tuple[float, int, int]] = []
    for i in range(H):
        for j in range(W):
            if i == 0 or j == 0 or i == H - 1 or j == W - 1:
                seen[i, j] = True
                heapq.heappush(heap, (float(filled[i, j]), i, j))
    nbrs = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    while heap:
        z, i, j = heapq.heappop(heap)
        for di, dj in nbrs:
            ni, nj = i + di, j + dj
            if 0 <= ni < H and 0 <= nj < W and not seen[ni, nj]:
                seen[ni, nj] = True
                if filled[ni, nj] <= z:
                    filled[ni, nj] = z + 1e-3
                heapq.heappush(heap, (float(filled[ni, nj]), ni, nj))

    recv = np.full((H, W), -1, dtype=np.int64)
    recv_dir = np.full((H, W), -1, dtype=np.int8)
    for i in range(H):
        for j in range(W):
            best, bk, bd = 0.0, -1, -1
            for d_idx, (di, dj) in enumerate(nbrs):
                ni, nj = i + di, j + dj
                if 0 <= ni < H and 0 <= nj < W:
                    dist = 1.41421356 if (di != 0 and dj != 0) else 1.0
                    sl = (filled[i, j] - filled[ni, nj]) / dist
                    if sl > best:
                        best = sl
                        bk = ni * W + nj
                        bd = d_idx
            recv[i, j] = bk
            recv_dir[i, j] = bd

    order = np.argsort(-filled.ravel(), kind="stable")
    acc = np.ones(H * W, dtype=np.float64)
    recv_flat = recv.ravel()
    for k in order:
        rk = recv_flat[k]
        if rk >= 0:
            acc[rk] += acc[k]
    area_km2 = acc.reshape(H, W) * CELL_KM2
    return filled, area_km2, recv, recv_dir


def drainage_metrics(h: np.ndarray, area_km2: np.ndarray, filled: np.ndarray, recv: np.ndarray, recv_dir: np.ndarray) -> dict:
    H, W = h.shape
    sl = slice(4, -4)
    stream = area_km2[sl, sl] >= STREAM_KM2
    # Check straight-run channels: stream cells whose downstream path holds identical D8 dir for >= 4 consecutive steps
    r_flat = recv.ravel()
    d_flat = recv_dir.ravel()
    straight_cells = 0
    stream_cells = 0
    for i in range(4, H - 4):
        for j in range(4, W - 4):
            if area_km2[i, j] < STREAM_KM2:
                continue
            stream_cells += 1
            k = i * W + j
            d0 = d_flat[k]
            if d0 < 0:
                continue
            run = 1
            cur = r_flat[k]
            while cur >= 0 and run < 4 and d_flat[cur] == d0:
                run += 1
                cur = r_flat[cur]
            if run >= 4:
                straight_cells += 1

    pit_frac = float(((filled - h) > 0.5)[sl, sl].mean())
    density = float(stream.mean() / (DX_M / 1000.0))  # km stream per km^2
    return {
        "straight_run4_pct": round(100.0 * straight_cells / max(stream_cells, 1), 1),
        "drain_density_km_per_km2": round(density, 4),
        "pit_fill_pct": round(100.0 * pit_frac, 2),
        "log10_area_p90": round(float(np.percentile(np.log10(area_km2[sl, sl]), 90)), 3),
        "log10_area_mean": round(float(np.mean(np.log10(area_km2[sl, sl]))), 3),
    }


def make_blockouts(rng: np.random.Generator, n: int = 10) -> list[tuple[str, np.ndarray]]:
    yy, xx = np.mgrid[0:N_GRID, 0:N_GRID] * (DX_M / 1000.0)
    L = N_GRID * (DX_M / 1000.0)
    out = []
    for k in range(n):
        kind = k % 5
        if kind == 0:  # Smooth tilted ramp + ridge
            tx, ty = rng.uniform(-8.0, 8.0), rng.uniform(-8.0, 8.0)
            h = 300.0 + tx * xx + ty * yy + 600.0 * np.exp(-((xx - 0.5 * L) ** 2) / (2 * 18.0 ** 2))
        elif kind == 1:  # Gaussian hills + single central valley
            h = np.full((N_GRID, N_GRID), 200.0)
            for _ in range(7):
                cx, cy, s, a = rng.uniform(10, L - 10), rng.uniform(10, L - 10), rng.uniform(8, 22), rng.uniform(150, 700)
                h += a * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s))
            h -= 350.0 * np.exp(-((xx - 0.5 * L - 0.2 * (yy - 0.5 * L)) ** 2) / (2 * 8.0 ** 2))
        elif kind == 2:  # Flat-topped stepped mesas / terraces
            f = ndimage.gaussian_filter(rng.standard_normal((N_GRID, N_GRID)), 6.0, mode="wrap")
            u = (f - f.min()) / max(f.max() - f.min(), 1e-6) * 5.0
            h = 150.0 + 180.0 * np.floor(u) + 180.0 * np.clip((u - np.floor(u) - 0.8) / 0.2, 0.0, 1.0)
        elif kind == 3:  # Conical volcanic island / bay
            cx, cy = rng.uniform(0.35 * L, 0.65 * L), rng.uniform(0.35 * L, 0.65 * L)
            r = np.hypot(xx - cx, yy - cy)
            h = np.maximum(1800.0 * np.exp(-r / 20.0) - 250.0, -200.0)
        else:  # Smooth cosine mountain range + foreland plain
            angle = rng.uniform(0, np.pi)
            d = (xx - 0.5 * L) * np.cos(angle) + (yy - 0.5 * L) * np.sin(angle)
            h = 120.0 + 1600.0 * np.exp(-(d ** 2) / (2 * 14.0 ** 2)) + 3.0 * d
        out.append((f"blockout_{k}", h.astype(np.float64)))
    return out


def make_azgaar_style(rng: np.random.Generator, n: int = 10) -> list[tuple[str, np.ndarray]]:
    """Clean-room Voronoi polygon heightmaps resembling Azgaar's quantized cell elevations & coastal curves."""
    yy, xx = np.mgrid[0:N_GRID, 0:N_GRID].astype(np.float64)
    out = []
    for k in range(n):
        n_cells = int(rng.integers(45, 95))
        pts_y = rng.uniform(0, N_GRID, size=n_cells)
        pts_x = rng.uniform(0, N_GRID, size=n_cells)
        # Assign coarse continent + mountain band height per Voronoi cell
        cy, cx = rng.uniform(16, 48), rng.uniform(16, 48)
        dist = np.hypot(pts_y - cy, pts_x - cx) / (0.65 * N_GRID)
        raw_h = np.clip(1.0 - dist + rng.uniform(-0.25, 0.35, size=n_cells), 0.0, 1.4)
        # Power elevation curve mimicking Azgaar's (h - sea)^exp over land & flat coastal shelf
        cell_elev = np.where(raw_h > 0.35, 2500.0 * (np.maximum(raw_h - 0.35, 0.0) ** 1.6), -300.0 * (0.35 - raw_h))
        # Optional ridge spine
        ridge_a = rng.uniform(0, np.pi)
        rd = np.abs((pts_x - cx) * np.cos(ridge_a) + (pts_y - cy) * np.sin(ridge_a))
        cell_elev += np.where((rd < 6.0) & (raw_h > 0.3), rng.uniform(400, 1200, size=n_cells), 0.0)
        # Nearest-Voronoi rasterization + light 1-cell smooth (or unsmoothed blobs)
        d2 = (yy[:, :, None] - pts_y[None, None, :]) ** 2 + (xx[:, :, None] - pts_x[None, None, :]) ** 2
        idx = np.argmin(d2, axis=2)
        h = cell_elev[idx]
        if k % 2 == 1:
            h = ndimage.gaussian_filter(h, 0.7, mode="nearest")
        out.append((f"azgaar_{k}", h.astype(np.float64)))
    return out


def fetch_real_plans(n: int = 10) -> list[tuple[str, np.ndarray, float]]:
    locs = [
        ("colorado", 36.8, -111.5),
        ("alps", 46.5, 9.0),
        ("himalaya", 28.8, 86.0),
        ("guilin", 24.8, 110.2),
        ("andes", -20.5, -68.5),
        ("cascades", 48.2, -121.2),
        ("zagros", 32.0, 50.0),
        ("norway", 61.8, 7.5),
        ("sahara", 24.5, 9.5),
        ("high_plains", 40.0, -104.2),
    ]
    out = []
    with rasterio.open(G.COP240_DEFAULT) as cds, rasterio.open(G.ETOPO60_DEFAULT) as eds:
        for name, la, lo in locs[:n]:
            res = G.sample_laea_240(cds, eds, la, lo, n=N_GRID * 8)
            assert res is not None, f"Missing real plan at {name}"
            h240 = res[0]
            pm, ps = G.detrended_spread_240_to_plan(h240)
            out.append((name, pm, float(np.mean(ps[4:-4, 4:-4]))))
    return out


def _render_panel(h: np.ndarray, area: np.ndarray, title: str, px: int = 240) -> Image.Image:
    gy, gx = np.gradient(h, DX_M)
    n = np.stack([-gx, -gy, np.ones_like(gx)]) / np.sqrt(gx ** 2 + gy ** 2 + 1.0)
    c = np.cos(np.radians(40.0)) / np.sqrt(2.0)
    sh = np.clip(n[0] * -c + n[1] * -c + n[2] * np.sin(np.radians(40.0)), 0.0, 1.0)
    base = (45 + 195 * sh).astype(np.uint8)
    rgb = np.stack([base, base, base], axis=-1)
    st = area >= STREAM_KM2
    rgb[st] = [30, 175, 255]
    im = Image.fromarray(rgb).resize((px, px), Image.NEAREST)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 8 + 6 * len(title), 16], fill=(0, 0, 0))
    d.text((4, 2), title, fill=(255, 255, 255))
    return im


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(77)

    groups = {
        "real_1920m": [(name, pm, sp) for name, pm, sp in fetch_real_plans(10)],
        "blockouts": [(name, h, None) for name, h in make_blockouts(rng, 10)],
        "azgaar_style": [(name, h, None) for name, h in make_azgaar_style(rng, 10)],
    }

    results = {}
    vis_rows = []
    for gname, items in groups.items():
        recs = []
        row_panels = []
        for idx, (name, h, true_spread) in enumerate(items):
            filled, area, recv, recv_dir = priority_flood_d8(h)
            m = drainage_metrics(h, area, filled, recv, recv_dir)
            m["name"] = name
            if true_spread is not None:
                m["true_spread_m"] = round(true_spread, 2)
            recs.append(m)
            if idx < 4:
                row_panels.append(_render_panel(h, area, f"{gname[:5]}:{name} (str={m['straight_run4_pct']:.0f}%)"))
        px = row_panels[0].width
        row_im = Image.new("RGB", (px * 4, px), (20, 20, 20))
        for k, im in enumerate(row_panels):
            row_im.paste(im, (k * px, 0))
        vis_rows.append(row_im)

        results[gname] = {
            "straight_run4_pct_med": round(float(np.median([r["straight_run4_pct"] for r in recs])), 1),
            "straight_run4_pct_max": round(float(np.max([r["straight_run4_pct"] for r in recs])), 1),
            "drain_density_med": round(float(np.median([r["drain_density_km_per_km2"] for r in recs])), 4),
            "pit_fill_pct_med": round(float(np.median([r["pit_fill_pct"] for r in recs])), 2),
            "items": recs,
        }

    # Check roughness leakage on real 1.92 km plans: correlation between D8 area metrics and true spread
    real_recs = results["real_1920m"]["items"]
    sp_arr = np.array([r["true_spread_m"] for r in real_recs])
    dd_arr = np.array([r["drain_density_km_per_km2"] for r in real_recs])
    la_arr = np.array([r["log10_area_p90"] for r in real_recs])
    leakage = {
        "spearman_density_vs_spread": round(float(stats.spearmanr(dd_arr, sp_arr).statistic), 3),
        "spearman_logarea_p90_vs_spread": round(float(stats.spearmanr(la_arr, sp_arr).statistic), 3),
    }

    sheet = Image.new("RGB", (vis_rows[0].width, vis_rows[0].height * len(vis_rows)), (20, 20, 20))
    for i, r in enumerate(vis_rows):
        sheet.paste(r, (0, i * r.height))
    sheet.save(OUT_DIR / "check4_drainage.jpg", quality=90)

    out = {"elapsed_s": round(time.time() - t0, 1), "groups": results, "roughness_leakage": leakage}
    (OUT_DIR / "check4_drainage.json").write_text(json.dumps(out, indent=1) + "\n")
    print(f"check4_drainage done in {out['elapsed_s']}s")
    for k, v in results.items():
        print(f"  {k:14s}: straight_run4_med={v['straight_run4_pct_med']}% max={v['straight_run4_pct_max']}% "
              f"density={v['drain_density_med']} pit_fill={v['pit_fill_pct_med']}%")
    print("  roughness_leakage:", json.dumps(leakage))


if __name__ == "__main__":
    main()
