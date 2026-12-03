#!/usr/bin/env python3
"""Slope-band table: real USGS 3DEP windows vs the atlas landscape heightfields, all at 10 m.

Read-only. Run from the repo root:  OMP_NUM_THREADS=4 python3 build/review_2026-12-02/slope_bands.py
Every row is a 3.84 km square window resampled to a 10 m grid (the dune panel is 2.56 km).
A landform is not right until its row looks like the real rows of the same kind.
"""
import json
import math
import os
import time

import numpy as np
import rasterio
from rasterio.windows import from_bounds
from scipy import ndimage

ATLAS = "build/exports/unified_hero/yomi_prime_atlas/"
REAL_TIF = "build/test_3dep/USGS_13_n39w110.tif"  # 1/3 arc-second 3DEP, int16 with scale 0.25
REAL_SITES = {
    "REAL Dead Horse Point (Wingate rim)": (38.470, -109.740),
    "REAL Island in the Sky (Shafer)": (38.455, -109.800),
    "REAL Castle Valley": (38.650, -109.370),
    "REAL Fisher Towers": (38.725, -109.300),
    "REAL Professor Valley mesas": (38.700, -109.420),
    "REAL La Sal Mts (glaciated peaks)": (38.440, -109.230),
}
PANELS = {
    "1A karst": "pin1_chinese_karst/p1_karst_ext.json",
    "2A canyon": "pin2_utah_sandstone/p2_utah_pano.json",
    "3A caldera": "pin3_volcanism/p3_volc_caldera_shiprock.json",
    "4A fjord": "pin4_fjord_seacave/p4_fjord_pano.json",
    "5A erg": "pin5_6_erg_delta/p5_erg_dunes.json",
    "5B fan/delta": "pin5_6_erg_delta/p5_sgt_delta.json",
}
N = 384  # 3.84 km at 10 m


def row(name, h):
    gy, gx = np.gradient(h, 10.0)
    s = np.degrees(np.arctan(np.hypot(gx, gy)))[2:-2, 2:-2]
    f = lambda a, b: 100.0 * ((s >= a) & (s < b)).mean()
    print(f"{name:<40} {h.max() - h.min():>6.0f} {np.percentile(s, 50):>7.1f} "
          f"{f(0, 10):>6.1f} {f(10, 25):>6.1f} {f(25, 40):>6.1f} {f(40, 60):>6.1f} {f(60, 91):>6.1f}")


print(f"{'terrain (10 m grid)':<40} {'relief':>6} {'median':>7} {'<10':>6} {'10-25':>6} {'25-40':>6} {'40-60':>6} {'>60':>6}")
with rasterio.open(REAL_TIF) as ds:
    scale = ds.scales[0]
    for name, (lat, lon) in REAL_SITES.items():
        dlat = 1.92 / 111.0
        dlon = 1.92 / (111.32 * math.cos(math.radians(lat)))
        w = from_bounds(lon - dlon, lat - dlat, lon + dlon, lat + dlat, ds.transform)
        h = ds.read(1, window=w).astype(np.float64) * scale
        dym = ds.res[1] * 111000.0
        dxm = ds.res[0] * 111320.0 * math.cos(math.radians(lat))
        h10 = ndimage.zoom(h, (dym / 10.0, dxm / 10.0), order=1, mode="nearest")
        n = min(h10.shape[0], h10.shape[1], N)
        row(name, h10[:n, :n])

for name, rel in PANELS.items():
    job = json.load(open(ATLAS + rel))
    hf = (job.get("heightfields") or [job["heightfield"]])[0]
    H = np.nan_to_num(np.load(hf["npz"])[hf["key"]].astype(np.float64))
    f = float(hf["dx"]) / 10.0
    h10 = ndimage.zoom(ndimage.gaussian_filter(H, 0.5 / f, mode="nearest"), f, order=1, mode="nearest")
    n = min(h10.shape[0], h10.shape[1], N)
    c0, c1 = (h10.shape[0] - n) // 2, (h10.shape[1] - n) // 2
    built = time.strftime("%H:%M", time.localtime(os.path.getmtime(hf["npz"])))
    row(f"{name} (built {built}, {n / 100:.2f} km)", h10[c0:c0 + n, c1:c1 + n])
