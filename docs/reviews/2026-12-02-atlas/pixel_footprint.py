#!/usr/bin/env python3
"""Read-only diagnostics of the six failing 2.5D panel heightfields (no renders, <=4 threads)."""
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

ATLAS = Path("/Users/krisalberic/Code/yomi-terrain/build/exports/unified_hero/yomi_prime_atlas")
OUT = Path(sys.argv[1])
OUT.mkdir(parents=True, exist_ok=True)

PANELS = {
    "1A_karst": "pin1_chinese_karst/p1_karst_ext.json",
    "2A_utah": "pin2_utah_sandstone/p2_utah_pano.json",
    "3A_caldera": "pin3_volcanism/p3_volc_caldera_shiprock.json",
    "4A_fjord": "pin4_fjord_seacave/p4_fjord_pano.json",
    "5A_erg": "pin5_6_erg_delta/p5_erg_dunes.json",
    "5B_delta": "pin5_6_erg_delta/p5_sgt_delta.json",
}


def hillshade(h, dx, az=315.0, alt=35.0):
    gy, gx = np.gradient(h, dx)
    azr, altr = math.radians(az), math.radians(alt)
    # north is -row (row 0 at top) for a map; heightfields here are y-up arrays, flip later for display
    nx, ny, nz = -gx, -gy, np.ones_like(h)
    n = np.sqrt(nx * nx + ny * ny + nz * nz)
    lx, ly, lz = math.sin(azr) * math.cos(altr), math.cos(azr) * math.cos(altr), math.sin(altr)
    return np.clip((nx * lx + ny * ly + nz * lz) / n, 0.0, 1.0)


def save_hs(h, dx, path, crop=None):
    hs = hillshade(h, dx)
    if crop is not None:
        n = h.shape[0]
        c0 = max((n - crop) // 2, 0)
        hs = hs[c0:c0 + crop, c0:c0 + crop]
    img = (40 + 200 * hs[::-1]).clip(0, 255).astype(np.uint8)  # flip so +y is up
    Image.fromarray(img).save(path)


def bilinear(h, fi, fj):
    n0, n1 = h.shape
    fi = np.clip(fi, 0, n0 - 1.001)
    fj = np.clip(fj, 0, n1 - 1.001)
    i0 = np.floor(fi).astype(int)
    j0 = np.floor(fj).astype(int)
    a = fi - i0
    b = fj - j0
    return (h[i0, j0] * (1 - a) * (1 - b) + h[i0 + 1, j0] * a * (1 - b) + h[i0, j0 + 1] * (1 - a) * b + h[i0 + 1, j0 + 1] * a * b)


for name, rel in PANELS.items():
    job = json.loads((ATLAS / rel).read_text())
    hf = (job.get("heightfields") or [job["heightfield"]])[0]
    h = np.load(hf["npz"])[hf["key"]].astype(np.float64)
    dx = float(hf["dx"])
    ox, oy = hf["origin"]
    nan = int(np.isnan(h).sum())
    print(f"\n=== {name}: {h.shape} @ {dx} m  span={h.shape[0]*dx/1000:.2f} km  NaN={nan}")
    if nan:
        h = np.nan_to_num(h)
    gy, gx = np.gradient(h, dx)
    s = np.hypot(gx, gy)
    deg = np.degrees(np.arctan(s))
    print(f"  elev min/p5/p50/p95/max = {h.min():.1f} / {np.percentile(h,5):.1f} / {np.percentile(h,50):.1f} / {np.percentile(h,95):.1f} / {h.max():.1f} m  (relief {h.max()-h.min():.0f} m)")
    print(f"  slope p50/p90/p99/max = {np.percentile(deg,50):.1f} / {np.percentile(deg,90):.1f} / {np.percentile(deg,99):.1f} / {deg.max():.1f} deg")
    print(f"  area >35deg {100*(deg>35).mean():.1f}%  >60deg {100*(deg>60).mean():.2f}%  >75deg {100*(deg>75).mean():.3f}%")
    # 3D length of a quad edge on the steepest 1% of cells (stretched-triangle measure)
    st = np.sqrt(1 + s * s)
    print(f"  quad stretch (3D edge / dx) p90/p99/max = {np.percentile(st,90):.2f} / {np.percentile(st,99):.2f} / {st.max():.2f}")
    # spectral slope (radially averaged PSD exponent) over 2..32 cell wavelengths
    hh = h - ndimage.gaussian_filter(h, 64)
    n = min(h.shape)
    w = np.hanning(n)
    F = np.abs(np.fft.rfft2(hh[:n, :n] * w[:, None] * w[None, :])) ** 2
    ky = np.fft.fftfreq(n)[:, None]
    kx = np.fft.rfftfreq(n)[None, :]
    kr = np.hypot(kx, ky)
    for lo, hi, lab in [(1 / 64, 1 / 16, "16-64 cells"), (1 / 16, 1 / 4, "4-16 cells"), (1 / 4, 1 / 2, "2-4 cells")]:
        m = (kr >= lo) & (kr < hi)
        kk, pp = np.log(kr[m]), np.log(F[m] + 1e-30)
        beta = -np.polyfit(kk, pp, 1)[0]
        print(f"  PSD exponent beta ({lab}; {dx*1/hi:.0f}-{dx*1/lo:.0f} m) = {beta:.2f}")

    # camera footprint analysis
    cam = job["camera"]
    C = np.array(cam["location"], float)
    L = np.array(cam["look_at"], float)
    f = float(cam["lens"])
    W, H = job["resolution"]
    fwd = (L - C) / np.linalg.norm(L - C)
    right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    sw = 36.0
    tan_h = (sw / 2) / f
    us = np.linspace(-1, 1, 96)
    vs = np.linspace(-1, 1, 68) * (H / W)
    UU, VV = np.meshgrid(us, vs)
    D = fwd[None, :] + right[None, :] * (UU.ravel()[:, None] * tan_h) + up[None, :] * (VV.ravel()[:, None] * tan_h)
    D /= np.linalg.norm(D, axis=1, keepdims=True)
    planes = job.get("planes") or []
    zw = planes[0]["rect"][4] if planes else None
    nr = len(D)
    T = np.full(nr, 1.0)
    state = np.zeros(nr, dtype=int)  # 0 marching, 1 land, 2 water, 3 miss
    HI = np.zeros(nr, dtype=int); HJ = np.zeros(nr, dtype=int)
    for _ in range(6000):
        act = state == 0
        if not act.any():
            break
        P = C[None, :] + D[act] * T[act, None]
        fi = (P[:, 1] - oy) / dx - 0.5
        fj = (P[:, 0] - ox) / dx - 0.5
        inside = (fi >= 0) & (fi < h.shape[0] - 1) & (fj >= 0) & (fj < h.shape[1] - 1)
        zt = bilinear(h, fi, fj)
        idx = np.where(act)[0]
        hit_l = inside & (P[:, 2] <= zt)
        hit_w = inside & (~hit_l) & ((P[:, 2] <= zw) if zw is not None else False)
        miss = (T[act] > 30000.0) | (P[:, 2] < h.min() - 50)
        state[idx[hit_l]] = 1; state[idx[hit_w]] = 2
        HI[idx[hit_l | hit_w]] = fi[hit_l | hit_w].astype(int); HJ[idx[hit_l | hit_w]] = fj[hit_l | hit_w].astype(int)
        state[idx[miss & ~hit_l & ~hit_w]] = 3
        step = np.where(inside, np.maximum(0.35 * (P[:, 2] - zt), 0.5 * dx), 4 * dx)
        go = ~(hit_l | hit_w | miss)
        T[idx[go]] += step[go]
    hits = [None] * nr
    for k in range(nr):
        if state[k] == 1: hits[k] = (T[k], HI[k], HJ[k], "land")
        elif state[k] == 2: hits[k] = (T[k], HI[k], HJ[k], "water")
    land = [x for x in hits if x and x[3] == "land"]
    water = [x for x in hits if x and x[3] == "water"]
    tot = len(hits)
    print(f"  view: land {100*len(land)/tot:.0f}%  water {100*len(water)/tot:.0f}%  sky/miss {100*(tot-len(land)-len(water))/tot:.0f}%")
    if land:
        t = np.array([x[0] for x in land])
        foot = t * sw / (f * W)  # metres per pixel at hit distance
        stl = np.array([st[x[1], x[2]] for x in land])
        px_per_quad = dx / foot
        px_per_quad_3d = dx * stl / foot
        dgl = np.array([deg[x[1], x[2]] for x in land])
        print(f"  hit distance p10/p50/p90 = {np.percentile(t,10):.0f} / {np.percentile(t,50):.0f} / {np.percentile(t,90):.0f} m")
        print(f"  pixel footprint p10/p50/p90 = {np.percentile(foot,10):.2f} / {np.percentile(foot,50):.2f} / {np.percentile(foot,90):.2f} m/px   (mesh dx = {dx} m)")
        print(f"  screen px per mesh quad (plan) p10/p50/p90 = {np.percentile(px_per_quad,10):.1f} / {np.percentile(px_per_quad,50):.1f} / {np.percentile(px_per_quad,90):.1f}")
        print(f"  screen px per mesh quad (3D edge on slope) p50/p90/max = {np.percentile(px_per_quad_3d,50):.1f} / {np.percentile(px_per_quad_3d,90):.1f} / {px_per_quad_3d.max():.1f}")
        print(f"  visible-pixel slope p50/p90 = {np.percentile(dgl,50):.0f} / {np.percentile(dgl,90):.0f} deg;  visible px on >45deg faces: {100*(dgl>45).mean():.0f}%")
        print(f"  => geometry needed for 1 quad/px over visible land: dx <= {np.percentile(foot,10):.2f} m (near) .. {np.percentile(foot,90):.2f} m (far)")

    save_hs(h, dx, OUT / f"{name}_topdown_native_center1024.png", crop=1024)
    # 30 m benchmark format: downsample to 30 m, 2x NN -> same presentation as the USGS truth sheets
    z = dx / 30.0
    h30 = ndimage.zoom(ndimage.gaussian_filter(h, 0.5 / z), z, order=1)
    hs30 = hillshade(h30, 30.0)
    img = (40 + 200 * hs30[::-1]).clip(0, 255).astype(np.uint8)
    Image.fromarray(img).resize((img.shape[1] * 2, img.shape[0] * 2), Image.NEAREST).save(OUT / f"{name}_topdown_30m_2xNN.png")
    # full-extent overview at <=1024 px
    k = max(1, int(math.ceil(h.shape[0] / 1024)))
    save_hs(h[::k, ::k], dx * k, OUT / f"{name}_topdown_full.png")
print("\nwrote", OUT)
