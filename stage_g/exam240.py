#!/usr/bin/env python3
"""Stage G Exam (`exam240.py`): held-out 240 m evaluation suite (written before any model).

Fixture (`build/exam240_fixture.npz`):
  - 24 contiguous-block held-out windows (256x256 @ 240 m = 61.44 km, with 448x448 padded context):
      * 18 <= 60 deg across 6 macro-blocks (Colorado Plateau, Alps/Dolomites, Himalaya/Tibet,
        Guilin karst, Sahara Tassili, Andes coast)
      * 6  > 60 deg across 2 macro-blocks (Norway fjords, Alaska Brooks/Range)
      * 4 Colorado Plateau windows also carry bare-earth USGS 3DEP 1/3" (~10 m) lidar brought
        to the exact same 240 m LAEA grid (`truth_lidar240`).
  - Alps 384x384 seam & draw-order region (`STRIDE=128` 2x2 overlap tiling).
  - Smooth blockout dial probe (`S_in` in {5, 20, 60, 150, 300, 600} m).
  - 4 buyer-style test maps (blockout, raw fBm noise, Azgaar-style Voronoi, painted terraces).

Usage:
  ~/Code/Pilgrim/build/td-venv/bin/python stage_g/exam240.py --build-fixture
  ~/Code/Pilgrim/build/td-venv/bin/python stage_g/exam240.py --run baseline_cubic|baseline_fbm|ref_fork240
"""
from __future__ import annotations

import argparse
import heapq
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage, stats

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
PILGRIM = Path("/Users/krisalberic/Code/Pilgrim")
sys.path.insert(0, str(HERE))
import geometry as G  # noqa: E402

FIX_PATH = REPO / "build/exam240_fixture.npz"
OUT_EVIDENCE = REPO / "docs/evidence/2026-11-23-exam240-baseline"
USGS10_DIR = PILGRIM / "build/sources-1920/earth10"

# 24 held-out windows strictly inside stage_g.geometry.HELD_BLOCKS
# (name, block, lat, lon, family, gt60, has_lidar, is_coastal)
HELD_WINDOWS = [
    ("co_grand_canyon",   "colorado_plateau",   36.15, -112.15, "canyon",             False, True,  False),
    ("co_zion",           "colorado_plateau",   37.25, -113.00, "canyon",             False, True,  False),
    ("co_marble_canyon",  "colorado_plateau",   36.85, -111.75, "sandstone_hills",    False, True,  False),
    ("co_san_francisco",  "colorado_plateau",   35.55, -112.00, "volcanic_highlands", False, True,  False),
    ("alps_bernese",      "alps_dolomites",     46.55,    7.85, "glacial",            False, False, False),
    ("alps_dolomites",    "alps_dolomites",     46.60,   11.73, "glacial",            False, False, False),
    ("alps_mont_blanc",   "alps_dolomites",     45.85,    6.85, "glacial",            False, False, False),
    ("him_everest",       "himalaya_tibet",     27.95,   86.85, "glacial",            False, False, False),
    ("him_annapurna",     "himalaya_tibet",     28.55,   84.55, "glacial",            False, False, False),
    ("him_tibet",         "himalaya_tibet",     29.80,   88.20, "basin_and_range",    False, False, False),
    ("karst_guilin",      "guilin_karst",       24.92,  110.48, "karst",              False, False, False),
    ("karst_guangxi",     "guilin_karst",       23.90,  108.20, "karst",              False, False, False),
    ("karst_guizhou",     "guilin_karst",       25.70,  109.20, "karst_plateau",      False, False, False),
    ("sahara_tassili",    "sahara_tassili",     24.50,    9.50, "sand_sea",           False, False, False),
    ("sahara_djado",      "sahara_tassili",     23.10,   11.20, "table_mountains",    False, False, False),
    ("andes_iquique",     "andes_coast",       -20.50,  -70.05, "canyon",             False, False, True),
    ("andes_licancabur",  "andes_coast",       -22.20,  -68.00, "volcanic_highlands", False, False, False),
    ("andes_cordillera",  "andes_coast",       -19.50,  -69.50, "canyon",             False, False, False),
    ("norway_sognefjord", "norway_fjords_gt60", 61.15,    6.50, "fjords",             True,  False, True),
    ("norway_geiranger",  "norway_fjords_gt60", 62.10,    7.10, "fjords",             True,  False, True),
    ("norway_namdalen",   "norway_fjords_gt60", 64.20,   11.50, "fjords",             True,  False, True),
    ("alaska_denali",     "alaska_brooks_gt60", 63.10, -151.00, "glacial",            True,  False, False),
    ("alaska_yukon",      "alaska_brooks_gt60", 65.80, -147.50, "shale_hills",        True,  False, False),
    ("alaska_tanana",     "alaska_brooks_gt60", 64.80, -145.50, "plains",             True,  False, False),
]

DIAL_SPREADS = (5.0, 20.0, 60.0, 150.0, 300.0, 600.0)
LV30_PICK = {"co_grand_canyon", "alps_bernese", "him_everest", "karst_guilin", "sahara_tassili", "andes_cordillera"}


# ---- Clean-room metrics at 240 m ----

def _slope_deg(h: np.ndarray, dx: float = G.DX) -> np.ndarray:
    gy, gx = np.gradient(np.asarray(h, dtype=np.float64), dx)
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def _band_rms_6(h: np.ndarray) -> list[float]:
    """RMS amplitude in 6 wavelength bands: ~0.48-1, 1-2, 2-4, 4-8, 8-16, 16-32 km."""
    a = np.asarray(h, dtype=np.float64)
    sigmas = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
    gs = [a] + [ndimage.gaussian_filter(a, s, mode="mirror") for s in sigmas]
    sl = slice(24, -24)
    return [float(np.std((gs[i] - gs[i + 1])[sl, sl])) for i in range(6)]


def _psd_slope(h: np.ndarray, dx_km: float = 0.24) -> float:
    """Radially-averaged 2D PSD log-log slope over wavelengths 0.5 to 30 km (k in [1/30, 1/0.5] cyc/km)."""
    a = np.asarray(h, dtype=np.float64)[16:-16, 16:-16]
    a = a - a.mean()
    n = a.shape[0]
    w1 = np.hanning(n)
    win = w1[:, None] * w1[None, :]
    win /= np.sqrt(np.mean(win ** 2))
    F = np.fft.rfft2(a * win)
    P = (F.real ** 2 + F.imag ** 2) / (n * n)
    ky = np.fft.fftfreq(n, d=dx_km)
    kx = np.fft.rfftfreq(n, d=dx_km)
    k = np.hypot(ky[:, None], kx[None, :])
    k_lo, k_hi = 1.0 / 30.0, 1.0 / 0.50
    edges = np.geomspace(k_lo, k_hi, 16)
    ks, ps = [], []
    for i in range(len(edges) - 1):
        m = (k >= edges[i]) & (k < edges[i + 1])
        if m.sum() >= 4:
            ks.append(float(np.mean(k[m])))
            ps.append(float(np.mean(P[m])))
    if len(ks) < 4:
        return 0.0
    slope, _ = np.polyfit(np.log10(ks), np.log10(np.maximum(ps, 1e-18)), 1)
    return float(slope)


def _priority_flood_d8(h: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Clean-room Priority-Flood + D8 accumulation (km^2) on 240 m grid."""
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

    recv = np.full(H * W, -1, dtype=np.int64)
    for i in range(H):
        for j in range(W):
            best, bk = 0.0, -1
            for di, dj in nbrs:
                ni, nj = i + di, j + dj
                if 0 <= ni < H and 0 <= nj < W:
                    dist = 1.41421356 if (di != 0 and dj != 0) else 1.0
                    sl = (filled[i, j] - filled[ni, nj]) / dist
                    if sl > best:
                        best = sl
                        bk = ni * W + nj
            recv[i * W + j] = bk

    order = np.argsort(-filled.ravel(), kind="stable")
    acc = np.ones(H * W, dtype=np.float64)
    for k in order:
        rk = recv[k]
        if rk >= 0:
            acc[rk] += acc[k]
    return filled, acc.reshape(H, W) * ((G.DX / 1000.0) ** 2)


def _hydro_and_pits(h: np.ndarray, sea_mask: np.ndarray) -> dict:
    a = np.asarray(h, dtype=np.float64)
    land = np.asarray(sea_mask) < 0.5
    sl = slice(16, -16)
    land_i = land[sl, sl]
    if land_i.sum() < 200:
        return {
            "strict_sink_pct": 0.0,
            "flood_pit_gt1m_pct": 0.0,
            "flood_pit_gt10m_pct": 0.0,
            "mean_fill_m": 0.0,
            "drain_density_km_per_km2": 0.0,
        }

    # Strict 8-neighbor sinks on interior land
    strict_sink = np.ones_like(a, dtype=bool)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == 0 and dj == 0:
                continue
            nb = np.roll(a, (-di, -dj), axis=(0, 1))
            strict_sink &= (a < nb)
    strict_pct = float(strict_sink[sl, sl][land_i].mean() * 100.0)

    filled, area_km2 = _priority_flood_d8(a)
    fill_depth = np.maximum(filled - a, 0.0)[sl, sl][land_i]
    flood_gt1 = float((fill_depth > 1.0).mean() * 100.0)
    flood_gt10 = float((fill_depth > 10.0).mean() * 100.0)
    mean_fill = float(fill_depth.mean())
    streams = (area_km2[sl, sl] >= 10.0) & land_i
    drain_dens = float(streams.sum() / max(int(land_i.sum()), 1) / (G.DX / 1000.0))
    return {
        "strict_sink_pct": round(strict_pct, 3),
        "flood_pit_gt1m_pct": round(flood_gt1, 2),
        "flood_pit_gt10m_pct": round(flood_gt10, 2),
        "mean_fill_m": round(mean_fill, 3),
        "drain_density_km_per_km2": round(drain_dens, 4),
    }


def _soft_sink_m(h: np.ndarray, sea_mask: np.ndarray) -> float:
    """Mean differentiable 8-neighbor soft-sink depth (metres) on interior land."""
    a = np.asarray(h, dtype=np.float64)
    land = np.asarray(sea_mask) < 0.5
    sl = slice(16, -16)
    land_i = land[sl, sl]
    if land_i.sum() < 200:
        return 0.0
    nb_min = np.full_like(a, np.inf)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            if di == 0 and dj == 0:
                continue
            nb_min = np.minimum(nb_min, np.roll(a, (-di, -dj), axis=(0, 1)))
    depth = np.maximum(nb_min - a, 0.0)
    return round(float(depth[sl, sl][land_i].mean()), 5)


def _coherence_map(h: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    """Structure-tensor directional coherence in [0, 1] measuring ridge/valley lineation."""
    gy, gx = np.gradient(np.asarray(h, dtype=np.float64), G.DX)
    jxx = ndimage.gaussian_filter(gx * gx, sigma, mode="mirror")
    jyy = ndimage.gaussian_filter(gy * gy, sigma, mode="mirror")
    jxy = ndimage.gaussian_filter(gx * gy, sigma, mode="mirror")
    tr = jxx + jyy
    disc = np.sqrt(np.maximum((jxx - jyy) ** 2 + 4.0 * jxy * jxy, 0.0))
    return disc / np.maximum(tr, 1e-10)


def _radial_psd_and_fft_corr(drawn: np.ndarray, truth: np.ndarray, dx_km: float = 0.24) -> dict:
    """Fine-band radial PSD amplitude ratios (0.48-0.70 & 0.70-1.00 km) and 1.5-3.5 km FFT phase correlation."""
    ad = np.asarray(drawn, dtype=np.float64)[16:-16, 16:-16]
    at = np.asarray(truth, dtype=np.float64)[16:-16, 16:-16]
    ad = ad - ad.mean()
    at = at - at.mean()
    n = ad.shape[0]
    w1 = np.hanning(n)
    win = w1[:, None] * w1[None, :]
    win /= np.sqrt(np.mean(win ** 2))
    Fd = np.fft.rfft2(ad * win)
    Ft = np.fft.rfft2(at * win)
    Pd = Fd.real ** 2 + Fd.imag ** 2
    Pt = Ft.real ** 2 + Ft.imag ** 2
    ky = np.fft.fftfreq(n, d=dx_km)
    kx = np.fft.rfftfreq(n, d=dx_km)
    k = np.hypot(ky[:, None], kx[None, :])

    def _amp_ratio(lam_lo: float, lam_hi: float) -> float:
        m = (k > 1.0 / lam_hi) & (k <= 1.0 / lam_lo)
        if m.sum() < 4:
            return 1.0
        return float(math.sqrt(max(float(Pd[m].mean()), 0.0) / max(float(Pt[m].mean()), 1e-12)))

    def _fft_corr(lam_lo: float, lam_hi: float) -> float:
        m = (k > 1.0 / lam_hi) & (k <= 1.0 / lam_lo)
        if m.sum() < 4:
            return 0.0
        num = float(np.real(np.sum(Fd[m] * np.conj(Ft[m]))))
        den = math.sqrt(max(float(np.sum(Pd[m])) * float(np.sum(Pt[m])), 1e-18))
        return float(num / den)

    return {
        "psd_048_070_ratio": round(_amp_ratio(0.48, 0.70), 4),
        "psd_070_100_ratio": round(_amp_ratio(0.70, 1.00), 4),
        "fft_corr_15_22": round(_fft_corr(1.50, 2.20), 4),
        "fft_corr_22_35": round(_fft_corr(2.20, 3.50), 4),
    }


def _plan_mean_drift_m(drawn: np.ndarray, truth: np.ndarray, sea_mask: np.ndarray) -> float:
    """RMS drift (metres) of coarse plan-cell (G.PLAN_DX) block means on interior land."""
    sl = slice(16, -16)
    d = np.asarray(drawn, dtype=np.float64)[sl, sl]
    t = np.asarray(truth, dtype=np.float64)[sl, sl]
    s = np.asarray(sea_mask, dtype=np.float64)[sl, sl]
    c = G.COARSE_FACTOR
    mh, mw = d.shape[0] // c, d.shape[1] // c
    d_b = d[:mh * c, :mw * c].reshape(mh, c, mw, c).mean(axis=(1, 3))
    t_b = t[:mh * c, :mw * c].reshape(mh, c, mw, c).mean(axis=(1, 3))
    s_b = s[:mh * c, :mw * c].reshape(mh, c, mw, c).mean(axis=(1, 3))
    land = s_b < 0.25
    if land.sum() < 4:
        return 0.0
    return round(float(np.sqrt(np.mean((d_b[land] - t_b[land]) ** 2))), 2)


def _hillshade_corr(drawn: np.ndarray, truth: np.ndarray, sea_mask: np.ndarray,
                    crop: slice = slice(16, -16)) -> float:
    """Pearson correlation of 240 m hillshades on interior land (measures faithful landform placement)."""
    sd = _shade_f(drawn)[crop, crop]
    st = _shade_f(truth)[crop, crop]
    land = np.asarray(sea_mask)[crop, crop] < 0.5
    if int(land.sum()) < 64:
        return 0.0
    xd = sd[land]
    xt = st[land]
    if xd.std() < 1e-6 or xt.std() < 1e-6:
        return 0.0
    return round(float(np.corrcoef(xd, xt)[0, 1]), 4)


def _ridge_continuity_ge4km_pct(h: np.ndarray, sea_mask: np.ndarray) -> float:
    """Percentage of interior ridge pixels (top-25% positive 2-cell TPI) in connected chains >= 4 km."""
    a = np.asarray(h, dtype=np.float64)
    sl = slice(16, -16)
    land = (np.asarray(sea_mask)[sl, sl] < 0.5)
    if land.sum() < 200:
        return 0.0
    tpi = (a - ndimage.gaussian_filter(a, 2.0, mode="mirror"))[sl, sl]
    pos = tpi[land]
    thr = max(float(np.percentile(pos, 75)), 0.5)
    mask = land & (tpi > thr)
    tot = int(mask.sum())
    if tot < 10:
        return 0.0
    lbl, n_cc = ndimage.label(mask, structure=np.ones((3, 3), dtype=np.int32))
    slices = ndimage.find_objects(lbl)
    long_px = 0
    for cid, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        dy = (slc[0].stop - slc[0].start) * (G.DX / 1000.0)
        dx = (slc[1].stop - slc[1].start) * (G.DX / 1000.0)
        if math.hypot(dy, dx) >= 4.0:
            long_px += int((lbl[slc] == cid).sum())
    return round(100.0 * long_px / tot, 1)


def _hessian_p95(h: np.ndarray, sea_mask: np.ndarray) -> float:
    """95th percentile 1-px Hessian Frobenius norm on interior land (measures sharp crest/valley creases)."""
    a = np.asarray(h, dtype=np.float64)
    hyy = ndimage.gaussian_filter(a, 0.8, order=(2, 0), mode="mirror")
    hxx = ndimage.gaussian_filter(a, 0.8, order=(0, 2), mode="mirror")
    hxy = ndimage.gaussian_filter(a, 0.8, order=(1, 1), mode="mirror")
    frob = np.sqrt(hxx * hxx + hyy * hyy + 2.0 * hxy * hxy)
    sl = slice(16, -16)
    land = (np.asarray(sea_mask)[sl, sl] < 0.5)
    if land.sum() < 200:
        return 0.0
    return float(np.percentile(frob[sl, sl][land], 95))


def _struct_feats_240(h: np.ndarray, sea_mask: np.ndarray) -> np.ndarray:
    """10-dim structural landform feature vector per 32x32 land patch (coherence, TPI, curvature, slope moments)."""
    a = np.asarray(h, dtype=np.float64)
    coh = _coherence_map(a)
    tpi2 = a - ndimage.gaussian_filter(a, 2.0, mode="mirror")
    tpi4 = a - ndimage.gaussian_filter(a, 4.0, mode="mirror")
    sl = _slope_deg(a)
    lap = ndimage.laplace(a)
    # Second directional derivatives for anisotropic ridge/valley curvature
    hyy = ndimage.gaussian_filter(a, 1.5, order=(2, 0), mode="mirror")
    hxx = ndimage.gaussian_filter(a, 1.5, order=(0, 2), mode="mirror")
    hxy = ndimage.gaussian_filter(a, 1.5, order=(1, 1), mode="mirror")
    k_aniso = np.sqrt(np.maximum((hxx - hyy) ** 2 + 4.0 * hxy * hxy, 0.0))

    feats = []
    P = 32
    for i in range(16, a.shape[0] - 16 - P + 1, P):
        for j in range(16, a.shape[1] - 16 - P + 1, P):
            if np.mean(sea_mask[i:i + P, j:j + P] >= 0.5) > 0.25:
                continue
            c_p = coh[i:i + P, j:j + P]
            t2 = tpi2[i:i + P, j:j + P]
            t4 = tpi4[i:i + P, j:j + P]
            s_p = sl[i:i + P, j:j + P]
            lp = lap[i:i + P, j:j + P]
            ka = k_aniso[i:i + P, j:j + P]
            sk2 = float(stats.skew(t2.ravel())) if t2.std() > 1e-3 else 0.0
            sk4 = float(stats.skew(t4.ravel())) if t4.std() > 1e-3 else 0.0
            kt4 = float(stats.kurtosis(t4.ravel())) if t4.std() > 1e-3 else 0.0
            sks = float(stats.skew(s_p.ravel())) if s_p.std() > 1e-3 else 0.0
            skl = float(stats.skew(lp.ravel())) if lp.std() > 1e-3 else 0.0
            feats.append([
                float(np.mean(c_p)),
                float(np.percentile(c_p, 90)),
                float(np.clip(sk2, -3.0, 3.0)),
                float(np.clip(sk4, -3.0, 3.0)),
                float(np.clip(kt4, -3.0, 10.0)) / 5.0,
                float(np.clip(sks, -3.0, 5.0)) / 2.0,
                float(np.clip(skl, -3.0, 3.0)),
                float(np.percentile(s_p, 90) / max(float(np.percentile(s_p, 50)), 0.5)) / 4.0,
                float(np.mean(ka) / max(float(np.std(t2)), 0.5)),
                float(np.percentile(np.abs(lp), 95) / max(float(np.std(t4)), 0.5)) / 4.0,
            ])
    return np.asarray(feats, dtype=np.float64) if feats else np.zeros((0, 10), dtype=np.float64)


def _patch_feats_240(h: np.ndarray, sea_mask: np.ndarray) -> np.ndarray:
    """10-dim multi-scale landform feature vector per 32x32 (7.68 km) land patch for unbiased KID."""
    a = np.asarray(h, dtype=np.float64)
    g1 = ndimage.gaussian_filter(a, 1.0, mode="mirror")
    g2 = ndimage.gaussian_filter(a, 2.0, mode="mirror")
    g4 = ndimage.gaussian_filter(a, 4.0, mode="mirror")
    g8 = ndimage.gaussian_filter(a, 8.0, mode="mirror")
    g16 = ndimage.gaussian_filter(a, 16.0, mode="mirror")
    bs = [a - g1, g1 - g2, g2 - g4, g4 - g8, g8 - g16]
    sl = _slope_deg(a)
    lap = ndimage.laplace(a)
    hp = a - g4
    feats = []
    P = 32
    for i in range(16, a.shape[0] - 16 - P + 1, P):
        for j in range(16, a.shape[1] - 16 - P + 1, P):
            if np.mean(sea_mask[i:i + P, j:j + P] >= 0.5) > 0.25:
                continue
            s = sl[i:i + P, j:j + P]
            lp = lap[i:i + P, j:j + P]
            hpi = hp[i:i + P, j:j + P]
            sk = float(stats.skew(hpi.ravel())) if hpi.std() > 1e-3 else 0.0
            feats.append([
                math.log(max(float(np.std(b[i:i + P, j:j + P])), 0.1)) for b in bs
            ] + [
                float(np.percentile(s, 50)) / 15.0,
                float(np.percentile(s, 90)) / 30.0,
                float((s > 15.0).mean()) * 5.0,
                math.log(max(float(np.percentile(np.abs(lp), 95)), 0.5)),
                float(np.clip(sk, -3.0, 3.0)),
            ])
    return np.asarray(feats, dtype=np.float64) if feats else np.zeros((0, 10), dtype=np.float64)


def _kid_poly(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 4 or len(y) < 4:
        return 0.0
    mu, sd = y.mean(0), np.maximum(y.std(0), 1e-6)
    xn, yn = (x - mu) / sd, (y - mu) / sd
    d = xn.shape[1]
    kxx = (xn @ xn.T / d + 1.0) ** 3
    kyy = (yn @ yn.T / d + 1.0) ** 3
    kxy = (xn @ yn.T / d + 1.0) ** 3
    m, n = len(xn), len(yn)
    return float((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) +
                 (kyy.sum() - np.trace(kyy)) / (n * (n - 1)) - 2.0 * kxy.mean())


def _block_rms_ratios(drawn: np.ndarray, truth: np.ndarray, sea_mask: np.ndarray, sz: int) -> list[float]:
    sl = slice(16, -16)
    d, t, s = drawn[sl, sl], truth[sl, sl], sea_mask[sl, sl]
    ratios = []
    for i in range(0, d.shape[0] - sz + 1, sz):
        for j in range(0, d.shape[1] - sz + 1, sz):
            if np.mean(s[i:i + sz, j:j + sz] >= 0.5) > 0.25:
                continue
            td = float(np.std(t[i:i + sz, j:j + sz]))
            dd = float(np.std(d[i:i + sz, j:j + sz]))
            if td > 1.0:
                ratios.append(dd / td)
    return ratios


def score_window(drawn: np.ndarray, truth: np.ndarray, sea_mask: np.ndarray,
                 lake_mask: np.ndarray | None = None) -> dict:
    """Compute all per-window 240 m terrain quality measures."""
    d = np.asarray(drawn, dtype=np.float64)
    t = np.asarray(truth, dtype=np.float64)
    sl = slice(16, -16)
    land = (sea_mask[sl, sl] < 0.5)
    d_l = d[sl, sl][land]
    t_l = t[sl, sl][land]

    qs = np.linspace(1, 99, 99)
    hyp_w1 = float(np.mean(np.abs(np.percentile(d_l, qs) - np.percentile(t_l, qs)))) if land.sum() >= 100 else 0.0

    # High-pass under 1.92 km (sigma=4 cells = 960 m)
    hpd = (d - ndimage.gaussian_filter(d, 4.0, mode="mirror"))[sl, sl][land]
    hpt = (t - ndimage.gaussian_filter(t, 4.0, mode="mirror"))[sl, sl][land]
    hp_ratio = float(hpd.std() / max(hpt.std(), 0.2)) if land.sum() >= 100 else 1.0
    skew_d = float(stats.skew(hpd)) if (land.sum() >= 100 and hpd.std() > 1e-3) else 0.0
    skew_t = float(stats.skew(hpt)) if (land.sum() >= 100 and hpt.std() > 1e-3) else 0.0

    sld = _slope_deg(d)[sl, sl][land]
    slt = _slope_deg(t)[sl, sl][land]

    b_d = _band_rms_6(d)
    b_t = _band_rms_6(t)
    b_ratios = [round(a / max(b, 0.1), 4) for a, b in zip(b_d, b_t)]
    # Land-only finest band (sigma=1) so smooth ETOPO ocean never distorts coastal sharpness!
    b0_d_l = (d - ndimage.gaussian_filter(d, 1.0, mode="mirror"))[sl, sl][land]
    b0_t_l = (t - ndimage.gaussian_filter(t, 1.0, mode="mirror"))[sl, sl][land]
    land_b0_ratio = round(float(b0_d_l.std() / max(b0_t_l.std(), 0.1)), 4) if land.sum() >= 100 else b_ratios[0]

    beta_d = _psd_slope(d)
    beta_t = _psd_slope(t)
    psd_fft = _radial_psd_and_fft_corr(d, t)
    drift_m = _plan_mean_drift_m(d, t, sea_mask)
    hydro_d = _hydro_and_pits(d, sea_mask)
    hydro_t = _hydro_and_pits(t, sea_mask)
    coh_d = float(np.mean(_coherence_map(d, 2.0)[sl, sl][land])) if land.sum() >= 100 else 0.0
    coh_t = float(np.mean(_coherence_map(t, 2.0)[sl, sl][land])) if land.sum() >= 100 else 0.0
    coh_s4_d = float(np.mean(_coherence_map(d, 4.0)[sl, sl][land])) if land.sum() >= 100 else 0.0
    coh_s4_t = float(np.mean(_coherence_map(t, 4.0)[sl, sl][land])) if land.sum() >= 100 else 0.0
    coh_s8_d = float(np.mean(_coherence_map(d, 8.0)[sl, sl][land])) if land.sum() >= 100 else 0.0
    coh_s8_t = float(np.mean(_coherence_map(t, 8.0)[sl, sl][land])) if land.sum() >= 100 else 0.0
    rdg_d = _ridge_continuity_ge4km_pct(d, sea_mask)
    rdg_t = _ridge_continuity_ge4km_pct(t, sea_mask)
    hess_d = _hessian_p95(d, sea_mask)
    hess_t = _hessian_p95(t, sea_mask)
    hess_ratio = round(hess_d / max(hess_t, 1e-3), 4) if hess_t > 1e-3 else 1.0
    ss_d = _soft_sink_m(d, sea_mask)
    ss_t = _soft_sink_m(t, sea_mask)
    hs_full = _hillshade_corr(d, t, sea_mask, slice(16, -16))
    hs_7km = _hillshade_corr(d, t, sea_mask, slice(112, 144))

    # Flat-floor diagnostics:
    # 1) Legacy paired ratio on Truth's flat mask (biased upward by ~2.3x on any calibrated stochastic sampler)
    # 2) Unpaired flat-area fraction + own-flat |Laplacian| (dry-land excluding dead-flat lakes) — unbiased!
    sl_t_full = _slope_deg(t)[sl, sl]
    sl_d_full = _slope_deg(d)[sl, sl]
    lp_t_full = np.abs(ndimage.laplace(t))[sl, sl]
    lp_d_full = np.abs(ndimage.laplace(d))[sl, sl]
    flat_t_raw = land & (sl_t_full < 2.0) & (lp_t_full < 5.0)
    flat_d_raw = land & (sl_d_full < 2.0) & (lp_d_full < 5.0)
    n_land = max(int(land.sum()), 1)
    flat_frac_t = float(flat_t_raw.sum() / n_land)
    flat_frac_d = float(flat_d_raw.sum() / n_land)
    flat_frac_ratio = round(flat_frac_d / flat_frac_t, 4) if flat_frac_t >= 0.005 else 1.0

    # Dry-land own-flat: SYMMETRIC water/lake exclusion on BOTH drawn and truth!
    # (Prevents penalizing flat lakes when drawn matches truth; verified drawn==truth -> 1.0000 on all windows.)
    lake_std_m = None
    if lake_mask is not None:
        lk_full = np.asarray(lake_mask, dtype=np.float64)
        lk_in = lk_full[sl, sl]
        lk_excl = lk_in > 0.10
        lake_t = land & (lk_excl | ((lp_t_full < 0.05) & (sl_t_full < 0.1)))
        lake_d = land & (lk_excl | ((lp_d_full < 0.05) & (sl_d_full < 0.1)))
        # Measure interior lake surface std on 1-px-eroded pure lake pixels (lake_mask > 0.90)
        eroded_lk = ndimage.binary_erosion(lk_full > 0.90, structure=np.ones((3, 3)))[sl, sl] & land
        if int(eroded_lk.sum()) >= 20:
            # Connected-component std so multiple lakes at different elevations are measured individually
            lbl_lk, n_lk = ndimage.label(eroded_lk)
            stds = [float(d[sl, sl][lbl_lk == cid].std()) for cid in range(1, n_lk + 1) if int((lbl_lk == cid).sum()) >= 12]
            if stds:
                lake_std_m = round(float(np.median(stds)), 3)
    else:
        lake_t = land & (lp_t_full < 0.05) & (sl_t_full < 0.1)
        lake_d = land & (lp_d_full < 0.05) & (sl_d_full < 0.1)

    flat_t_nowat = flat_t_raw & (~lake_t)
    flat_d_nowat = flat_d_raw & (~lake_d)
    if flat_t_raw.sum() >= 20 and flat_d_raw.sum() >= 20:
        ownflat_lap_t = float(lp_t_full[flat_t_raw].mean())
        ownflat_lap_d = float(lp_d_full[flat_d_raw].mean())
        ownflat_lap_ratio = round(ownflat_lap_d / max(ownflat_lap_t, 0.25), 4)
    else:
        ownflat_lap_t, ownflat_lap_d, ownflat_lap_ratio = 0.0, 0.0, 1.0
    if flat_t_nowat.sum() >= 20 and flat_d_nowat.sum() >= 20:
        ownflat_lap_t_nw = float(lp_t_full[flat_t_nowat].mean())
        ownflat_lap_d_nw = float(lp_d_full[flat_d_nowat].mean())
        ownflat_lap_nowat_ratio = round(ownflat_lap_d_nw / max(ownflat_lap_t_nw, 0.25), 4)
    else:
        ownflat_lap_nowat_ratio = ownflat_lap_ratio

    flat_m = flat_t_raw
    if flat_m.sum() < 50 and land.sum() >= 100:
        flat_m = land & (sl_t_full <= np.percentile(sl_t_full[land], 20))
    if flat_m.sum() >= 20:
        flat_lap_t = float(lp_t_full[flat_m].mean())
        flat_lap_d = float(lp_d_full[flat_m].mean())
        flat_lap_ratio = round(flat_lap_d / max(flat_lap_t, 0.25), 4)
    else:
        flat_lap_ratio = 1.0

    return {
        "hypsometry_w1_m": round(hyp_w1, 2),
        "plan_mean_drift_m": drift_m,
        "hs_corr": hs_full,
        "hs_corr_7km": hs_7km,
        "flat_lap_ratio": flat_lap_ratio,
        "flat_frac_drawn": round(flat_frac_d, 4),
        "flat_frac_truth": round(flat_frac_t, 4),
        "flat_frac_ratio": flat_frac_ratio,
        "ownflat_lap_ratio": ownflat_lap_ratio,
        "ownflat_lap_nowat_ratio": ownflat_lap_nowat_ratio,
        "lake_std_m": lake_std_m,
        "hp_ratio": round(hp_ratio, 4),
        "band0_ratio": b_ratios[0],
        "land_b0_ratio": land_b0_ratio,
        **psd_fft,
        "hess_p95_ratio": hess_ratio,
        "relief_1920m_ratios": _block_rms_ratios(d, t, sea_mask, 8),
        "relief_7680m_ratios": _block_rms_ratios(d, t, sea_mask, 32),
        "relief_30720m_ratios": _block_rms_ratios(d, t, sea_mask, 128),
        "slope_p50_drawn": round(float(np.percentile(sld, 50)), 2),
        "slope_p50_truth": round(float(np.percentile(slt, 50)), 2),
        "slope_p90_drawn": round(float(np.percentile(sld, 90)), 2),
        "slope_p90_truth": round(float(np.percentile(slt, 90)), 2),
        "under5_drawn_pct": round(float((sld < 5.0).mean() * 100.0), 2),
        "under5_truth_pct": round(float((slt < 5.0).mean() * 100.0), 2),
        "over15_drawn_pct": round(float((sld > 15.0).mean() * 100.0), 2),
        "over15_truth_pct": round(float((slt > 15.0).mean() * 100.0), 2),
        "over30_drawn_pct": round(float((sld > 30.0).mean() * 100.0), 2),
        "over30_truth_pct": round(float((slt > 30.0).mean() * 100.0), 2),
        "over35_drawn_pct": round(float((sld > 35.0).mean() * 100.0), 2),
        "over35_truth_pct": round(float((slt > 35.0).mean() * 100.0), 2),
        "band_ratios": b_ratios,
        "psd_beta_drawn": round(beta_d, 3),
        "psd_beta_truth": round(beta_t, 3),
        "ridge_valley_skew_drawn": round(skew_d, 3),
        "ridge_valley_skew_truth": round(skew_t, 3),
        "coherence_drawn": round(coh_d, 4),
        "coherence_truth": round(coh_t, 4),
        "coh_s4_drawn": round(coh_s4_d, 4),
        "coh_s4_truth": round(coh_s4_t, 4),
        "coh_s8_drawn": round(coh_s8_d, 4),
        "coh_s8_truth": round(coh_s8_t, 4),
        "rdg_ge4km_drawn_pct": rdg_d,
        "rdg_ge4km_truth_pct": rdg_t,
        "soft_sink_m_drawn": ss_d,
        "soft_sink_m_truth": ss_t,
        "hydro_drawn": hydro_d,
        "hydro_truth": hydro_t,
    }


def _aggregate_group(scores: list[dict], drawn_feats: list[np.ndarray], truth_feats: list[np.ndarray],
                     drawn_sfeats: list[np.ndarray] | None = None,
                     truth_sfeats: list[np.ndarray] | None = None) -> dict:
    if not scores:
        return {}
    r1920 = [v for s in scores for v in s["relief_1920m_ratios"]]
    r7680 = [v for s in scores for v in s["relief_7680m_ratios"]]
    r30720 = [v for s in scores for v in s["relief_30720m_ratios"]]
    hps = [s["hp_ratio"] for s in scores]
    b0s = [s["band0_ratio"] for s in scores]
    p48 = [s["psd_048_070_ratio"] for s in scores]
    p70 = [s["psd_070_100_ratio"] for s in scores]
    kid = round(_kid_poly(np.vstack(drawn_feats), np.vstack(truth_feats)), 5) if drawn_feats else None
    skid = round(_kid_poly(np.vstack(drawn_sfeats), np.vstack(truth_sfeats)), 5) if (drawn_sfeats and truth_sfeats) else None
    return {
        "n_windows": len(scores),
        "hypsometry_w1_med_m": round(float(np.median([s["hypsometry_w1_m"] for s in scores])), 2),
        "plan_mean_drift_med_m": round(float(np.median([s["plan_mean_drift_m"] for s in scores])), 2),
        "hs_corr_med": round(float(np.median([s["hs_corr"] for s in scores])), 4),
        "hs_corr_7km_med": round(float(np.median([s["hs_corr_7km"] for s in scores])), 4),
        "flat_lap_ratio_med": round(float(np.median([s["flat_lap_ratio"] for s in scores])), 4),
        "flat_frac_ratio_med": round(float(np.median([s["flat_frac_ratio"] for s in scores])), 4),
        "ownflat_lap_ratio_med": round(float(np.median([s["ownflat_lap_ratio"] for s in scores])), 4),
        "ownflat_lap_nowat_ratio_med": round(float(np.median([s["ownflat_lap_nowat_ratio"] for s in scores])), 4),
        "lake_std_med_m": (round(float(np.median([s["lake_std_m"] for s in scores if s.get("lake_std_m") is not None])), 3)
                           if any(s.get("lake_std_m") is not None for s in scores) else None),
        "hp_ratio_med": round(float(np.median(hps)), 4),
        "hp_within_20": f"{sum(0.8 <= v <= 1.2 for v in hps)}/{len(hps)}",
        "band0_ratio_med": round(float(np.median(b0s)), 4),
        "band0_within_10": f"{sum(0.9 <= v <= 1.1 for v in b0s)}/{len(b0s)}",
        "psd_048_070_med": round(float(np.median(p48)), 4),
        "psd_048_070_within_10": f"{sum(0.9 <= v <= 1.1 for v in p48)}/{len(p48)}",
        "psd_070_100_med": round(float(np.median(p70)), 4),
        "fft_corr_15_22_med": round(float(np.median([s["fft_corr_15_22"] for s in scores])), 4),
        "fft_corr_22_35_med": round(float(np.median([s["fft_corr_22_35"] for s in scores])), 4),
        "hess_p95_ratio_med": round(float(np.median([s["hess_p95_ratio"] for s in scores])), 4),
        "relief_1920m_med": round(float(np.median(r1920)), 4) if r1920 else None,
        "relief_1920m_within_20_pct": round(100.0 * sum(0.8 <= v <= 1.2 for v in r1920) / max(len(r1920), 1), 1),
        "relief_7680m_med": round(float(np.median(r7680)), 4) if r7680 else None,
        "relief_30720m_med": round(float(np.median(r30720)), 4) if r30720 else None,
        "slope_p50_drawn_vs_truth": [
            round(float(np.median([s["slope_p50_drawn"] for s in scores])), 2),
            round(float(np.median([s["slope_p50_truth"] for s in scores])), 2),
        ],
        "slope_p90_drawn_vs_truth": [
            round(float(np.median([s["slope_p90_drawn"] for s in scores])), 2),
            round(float(np.median([s["slope_p90_truth"] for s in scores])), 2),
        ],
        "under5_drawn_vs_truth_pct": [
            round(float(np.median([s["under5_drawn_pct"] for s in scores])), 2),
            round(float(np.median([s["under5_truth_pct"] for s in scores])), 2),
        ],
        "over15_drawn_vs_truth_pct": [
            round(float(np.median([s["over15_drawn_pct"] for s in scores])), 2),
            round(float(np.median([s["over15_truth_pct"] for s in scores])), 2),
        ],
        "over30_drawn_vs_truth_pct": [
            round(float(np.median([s["over30_drawn_pct"] for s in scores])), 2),
            round(float(np.median([s["over30_truth_pct"] for s in scores])), 2),
        ],
        "over35_drawn_vs_truth_pct": [
            round(float(np.median([s["over35_drawn_pct"] for s in scores])), 2),
            round(float(np.median([s["over35_truth_pct"] for s in scores])), 2),
        ],
        "band_ratios_med": [round(float(np.median([s["band_ratios"][b] for s in scores])), 4) for b in range(6)],
        "psd_beta_drawn_vs_truth": [
            round(float(np.median([s["psd_beta_drawn"] for s in scores])), 3),
            round(float(np.median([s["psd_beta_truth"] for s in scores])), 3),
        ],
        "ridge_valley_skew_drawn_vs_truth": [
            round(float(np.median([s["ridge_valley_skew_drawn"] for s in scores])), 3),
            round(float(np.median([s["ridge_valley_skew_truth"] for s in scores])), 3),
        ],
        "coherence_drawn_vs_truth": [
            round(float(np.median([s["coherence_drawn"] for s in scores])), 4),
            round(float(np.median([s["coherence_truth"] for s in scores])), 4),
        ],
        "coh_s4_drawn_vs_truth": [
            round(float(np.median([s["coh_s4_drawn"] for s in scores])), 4),
            round(float(np.median([s["coh_s4_truth"] for s in scores])), 4),
        ],
        "coh_s8_drawn_vs_truth": [
            round(float(np.median([s["coh_s8_drawn"] for s in scores])), 4),
            round(float(np.median([s["coh_s8_truth"] for s in scores])), 4),
        ],
        "rdg_ge4km_drawn_vs_truth_pct": [
            round(float(np.median([s["rdg_ge4km_drawn_pct"] for s in scores])), 1),
            round(float(np.median([s["rdg_ge4km_truth_pct"] for s in scores])), 1),
        ],
        "soft_sink_m_drawn_vs_truth": [
            round(float(np.median([s["soft_sink_m_drawn"] for s in scores])), 5),
            round(float(np.median([s["soft_sink_m_truth"] for s in scores])), 5),
        ],
        "strict_sink_pct_drawn_vs_truth": [
            round(float(np.median([s["hydro_drawn"]["strict_sink_pct"] for s in scores])), 3),
            round(float(np.median([s["hydro_truth"]["strict_sink_pct"] for s in scores])), 3),
        ],
        "flood_pit_gt1m_pct_drawn_vs_truth": [
            round(float(np.median([s["hydro_drawn"]["flood_pit_gt1m_pct"] for s in scores])), 2),
            round(float(np.median([s["hydro_truth"]["flood_pit_gt1m_pct"] for s in scores])), 2),
        ],
        "flood_pit_gt10m_pct_drawn_vs_truth": [
            round(float(np.median([s["hydro_drawn"]["flood_pit_gt10m_pct"] for s in scores])), 2),
            round(float(np.median([s["hydro_truth"]["flood_pit_gt10m_pct"] for s in scores])), 2),
        ],
        "mean_fill_m_drawn_vs_truth": [
            round(float(np.median([s["hydro_drawn"]["mean_fill_m"] for s in scores])), 3),
            round(float(np.median([s["hydro_truth"]["mean_fill_m"] for s in scores])), 3),
        ],
        "drain_density_drawn_vs_truth": [
            round(float(np.median([s["hydro_drawn"]["drain_density_km_per_km2"] for s in scores])), 4),
            round(float(np.median([s["hydro_truth"]["drain_density_km_per_km2"] for s in scores])), 4),
        ],
        "patch_kid": kid,
        "struct_kid": skid,
    }


# ---- Fixture builder ----

def _sample_usgs_lidar_240(lat: float, lon: float, n: int = 256) -> np.ndarray | None:
    """Reproject intersecting USGS 3DEP 1/3" (~10 m) tiles onto the exact local LAEA 240 m grid."""
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.merge import merge as rio_merge
    from rasterio.transform import from_origin
    from rasterio.warp import reproject, transform_bounds
    dst_crs = f"+proj=laea +lat_0={float(lat)} +lon_0={float(lon)} +datum=WGS84 +units=m +no_defs"
    half = 0.5 * n * G.DX
    dst_transform = from_origin(-half, half, G.DX, G.DX)
    west, south, east, north = transform_bounds(dst_crs, "EPSG:4326", -half, -half, half, half, densify_pts=16)

    # Locate intersecting USGS_13_nXXwYYY.tif tiles (nXX = top integer lat, wYYY = left integer -lon)
    srcs = []
    for t_top in range(int(math.floor(south)) + 1, int(math.floor(north)) + 2):
        for t_west_neg in range(int(math.floor(west)), int(math.floor(east)) + 1):
            t_west = -t_west_neg
            p = USGS10_DIR / f"USGS_13_n{t_top:02d}w{t_west:03d}.tif"
            if p.exists():
                srcs.append(rasterio.open(p))
    if not srcs:
        return None
    try:
        scales = {float(s.scales[0]) for s in srcs}
        offsets = {float(s.offsets[0]) for s in srcs}
        assert len(scales) == 1 and len(offsets) == 1, f"Mixed USGS scales/offsets: {scales}, {offsets}"
        scale, offset = next(iter(scales)), next(iter(offsets))
        nodata = srcs[0].nodata
        mosaic, m_tr = rio_merge(srcs, bounds=(west - 0.02, south - 0.02, east + 0.02, north + 0.02))
        raw = mosaic[0]
        src_f = raw.astype(np.float32) * scale + offset
        if nodata is not None:
            src_f = np.where(raw == nodata, np.nan, src_f)
        dst = np.full((n, n), np.nan, dtype=np.float32)
        reproject(
            source=src_f,
            destination=dst,
            src_transform=m_tr,
            src_crs=srcs[0].crs,
            src_nodata=np.nan,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            dst_nodata=np.nan,
            resampling=Resampling.average,
        )
    finally:
        for s in srcs:
            s.close()
    if not np.isfinite(dst).all():
        return None
    return dst


def _make_buyer_maps() -> dict[str, np.ndarray]:
    """4 buyer-style 448x448 @ 240 m maps (center 256x256 is target area): blockout, noise, azgaar, sketch."""
    N = 448
    rng = np.random.default_rng(2026)
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float64) * (G.DX / 1000.0)
    L = N * G.DX / 1000.0

    # 1. Blockout: broad Gaussian hills + central valley (~800 m relief)
    blk = np.full((N, N), 250.0)
    for _ in range(11):
        cx, cy = rng.uniform(15, L - 15), rng.uniform(15, L - 15)
        sig, amp = rng.uniform(8.0, 20.0), rng.uniform(250.0, 850.0)
        blk += amp * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sig * sig))
    blk -= 450.0 * np.exp(-((xx - 0.5 * L - 0.25 * (yy - 0.5 * L)) ** 2) / (2.0 * 7.5 ** 2))

    # 2. Raw fBm + ridged procedural noise
    noise = np.zeros((N, N))
    for k, s in enumerate((24.0, 12.0, 6.0, 3.0, 1.5)):
        f = ndimage.gaussian_filter(rng.standard_normal((N, N)), s * 1000.0 / G.DX, mode="wrap")
        f /= max(float(f.std()), 1e-6)
        if k < 3:
            f = 0.65 * f + 0.35 * (1.0 - np.abs(f))
        noise += f * (0.55 ** k)
    noise = 150.0 + 1800.0 * ((noise - noise.min()) / max(noise.max() - noise.min(), 1e-6)) ** 1.25

    # 3. Azgaar-style Voronoi continent/range
    pts = rng.uniform(0, N, size=(120, 2))
    cy, cx = 0.5 * N, 0.5 * N
    dist = np.hypot(pts[:, 0] - cy, pts[:, 1] - cx) / (0.55 * N)
    raw = np.clip(1.0 - dist + rng.uniform(-0.22, 0.32, size=len(pts)), 0.0, 1.4)
    elev = np.where(raw > 0.32, 2400.0 * (np.maximum(raw - 0.32, 0.0) ** 1.55), -250.0 * (0.32 - raw))
    rd = np.abs((pts[:, 1] - cx) * 0.7 + (pts[:, 0] - cy) * 0.7)
    elev += np.where((rd < 45.0) & (raw > 0.32), rng.uniform(400.0, 1100.0, size=len(pts)), 0.0)
    iy, ix = np.mgrid[0:N, 0:N].astype(np.float64)
    d2 = (iy[:, :, None] - pts[None, None, :, 0]) ** 2 + (ix[:, :, None] - pts[None, None, :, 1]) ** 2
    az = ndimage.gaussian_filter(elev[np.argmin(d2, axis=2)], 2.5, mode="nearest")

    # 4. Painted stepped sketch
    f2 = ndimage.gaussian_filter(rng.standard_normal((N, N)), 14.0 * 1000.0 / G.DX, mode="wrap")
    u = (f2 - f2.min()) / max(f2.max() - f2.min(), 1e-6) * 6.0
    sk = 100.0 + 250.0 * np.floor(u) + 250.0 * np.clip((u - np.floor(u) - 0.78) / 0.22, 0.0, 1.0)
    sk = ndimage.gaussian_filter(sk, 2.5, mode="nearest")

    return {
        "buyer_blockout": blk.astype(np.float32),
        "buyer_noise": noise.astype(np.float32),
        "buyer_azgaar": az.astype(np.float32),
        "buyer_sketch": sk.astype(np.float32),
    }


def build_fixture():
    import rasterio
    t0 = time.time()
    FIX_PATH.parent.mkdir(parents=True, exist_ok=True)
    arrays, metas = {}, []

    with rasterio.open(G.COP240_DEFAULT) as cds, rasterio.open(G.ETOPO60_DEFAULT) as eds:
        for idx, (name, block, lat, lon, fam, gt60, has_lid, is_coast) in enumerate(HELD_WINDOWS):
            assert G.excluded_from_training(lat, lon, buffer_km=0.0), f"{name} not inside HELD_BLOCKS"
            res = G.sample_laea_240(cds, eds, lat, lon, n=448)
            assert res is not None, f"Missing mosaic data at held window {name} ({lat}, {lon})"
            h448, sea448, _, _ = res
            c = G.COARSE_FACTOR
            pm_c, ps_c = G.detrended_spread_240_to_plan(h448)
            sm_c = sea448.reshape(448 // c, c, 448 // c, c).mean(axis=(1, 3))

            arrays[f"h448_{idx}"] = h448.astype(np.float32)
            arrays[f"truth240_{idx}"] = h448[96:352, 96:352].astype(np.float32)
            arrays[f"sea240_{idx}"] = sea448[96:352, 96:352].astype(np.float32)
            arrays[f"plan_mean56_{idx}"] = pm_c.astype(np.float32)
            arrays[f"plan_spread56_{idx}"] = ps_c.astype(np.float32)
            arrays[f"sea56_{idx}"] = sm_c.astype(np.float32)

            if has_lid:
                lid = _sample_usgs_lidar_240(lat, lon, n=256)
                assert lid is not None, f"Missing USGS 10m lidar for {name} ({lat}, {lon})"
                arrays[f"lidar240_{idx}"] = lid.astype(np.float32)
                print(f"  [{idx:02d}] {name:18s} lidar OK diff_rms={np.sqrt(np.mean((lid - arrays[f'truth240_{idx}'])**2)):.1f}m", flush=True)
            else:
                print(f"  [{idx:02d}] {name:18s} cop OK   elev={arrays[f'truth240_{idx}'].min():.0f}..{arrays[f'truth240_{idx}'].max():.0f}m", flush=True)

            metas.append({
                "idx": idx, "name": name, "block": block, "lat": lat, "lon": lon,
                "family": fam, "gt60": gt60, "has_lidar": has_lid, "is_coastal": is_coast,
            })

        # Alps seam & order-invariance region (384x384 @ 240 m)
        seam_res = G.sample_laea_240(cds, eds, 46.55, 8.80, n=384)
        assert seam_res is not None
        sh384, ssea384, _, _ = seam_res
        c = G.COARSE_FACTOR
        spm_c, sps_c = G.detrended_spread_240_to_plan(sh384)
        arrays["seam_truth384"] = sh384.astype(np.float32)
        arrays["seam_plan_mean48"] = spm_c.astype(np.float32)
        arrays["seam_plan_spread48"] = sps_c.astype(np.float32)
        arrays["seam_sea48"] = ssea384.reshape(384 // c, c, 384 // c, c).mean(axis=(1, 3)).astype(np.float32)

    # Dial blockout (384x384 @ 240 m; smooth broad hills, ~900 m relief)
    yy, xx = np.mgrid[0:384, 0:384].astype(np.float64) * (G.DX / 1000.0)
    dial_h = 300.0 + 700.0 * np.exp(-((xx - 46.0) ** 2 + (yy - 46.0) ** 2) / (2.0 * 18.0 ** 2)) + 200.0 * np.sin(xx * 0.08) * np.cos(yy * 0.08)
    dial_pm, _ = G.detrended_spread_240_to_plan(dial_h)
    arrays["dial_plan_mean48"] = dial_pm.astype(np.float32)

    for bname, barr in _make_buyer_maps().items():
        pm, ps = G.detrended_spread_240_to_plan(barr)
        arrays[f"{bname}_h448"] = barr
        arrays[f"{bname}_pm56"] = pm.astype(np.float32)
        arrays[f"{bname}_ps56"] = ps.astype(np.float32)

    arrays["meta"] = np.array(json.dumps(metas))
    np.savez_compressed(FIX_PATH, **arrays)
    mb = FIX_PATH.stat().st_size / (1024 * 1024)
    print(f"Built {FIX_PATH} ({mb:.1f} MB) in {time.time() - t0:.1f}s: {len(metas)} held windows.", flush=True)


# ---- Downstream lv30-v2-karst check ----

def _downstream_lv30_score(drawn_crops_64: list[np.ndarray], truth_crops_64: list[np.ndarray],
                           crop_names: list[str] | None = None,
                           crop_fams: list[str | None] | None = None) -> dict:
    sys.path.insert(0, str(PILGRIM / "runtime/tdrt/tools/train"))
    sys.path.insert(0, str(PILGRIM / "build/onnx-probe"))
    import exam30 as E30
    import lv30_inputs as I30
    import probe

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    n30, m30, l30 = probe.load("lv30")
    n30 = n30.to(dev).eval()
    m30 = {**m30, **{k: v for k, v in l30.items() if k not in m30}}

    names = crop_names or [f"crop_{i}" for i in range(len(drawn_crops_64))]
    fams = crop_fams or [None] * len(drawn_crops_64)

    def _cliff_stats_30(h30: np.ndarray) -> dict:
        sl = _slope_deg(h30, dx=30.0)[16:-16, 16:-16]
        area_km2 = (sl.shape[0] * sl.shape[1]) * (0.03 ** 2)
        _, n_cc = ndimage.label(sl > 35.0, structure=np.ones((3, 3), dtype=np.int32))
        return {
            "under5_pct": round(float((sl < 5.0).mean() * 100.0), 2),
            "over35_pct": round(float((sl > 35.0).mean() * 100.0), 2),
            "cliff_pcs_per_km2": round(float(n_cc / max(area_km2, 1e-6)), 2),
        }

    hp_ratios, f_drawn, f_truth, per_crop = [], [], [], {}
    with torch.no_grad():
        for name, fam, gd, gt in zip(names, fams, drawn_crops_64, truth_crops_64):
            ad = np.log10(I30.area240_m2(gd)).astype(np.float32)
            at = np.log10(I30.area240_m2(gt)).astype(np.float32)
            o_d = E30.draw_window(n30, m30, gd, ad, fam, None, 1, dev, seed=11, blur_s=0.0, is_lidar=1.0)
            o_t = E30.draw_window(n30, m30, gt, at, fam, None, 1, dev, seed=11, blur_s=0.0, is_lidar=1.0)
            r = float(E30.hp240(o_d)[16:-16, 16:-16].std() / max(E30.hp240(o_t)[16:-16, 16:-16].std(), 0.05))
            hp_ratios.append(r)
            f_drawn.append(E30.patch_feats(o_d))
            f_truth.append(E30.patch_feats(o_t))
            per_crop[name] = {
                "hp_ratio": round(r, 4),
                "drawn": _cliff_stats_30(o_d),
                "truth": _cliff_stats_30(o_t),
            }
    return {
        "n_crops": len(drawn_crops_64),
        "lv30_hp_ratio_med": round(float(np.median(hp_ratios)), 4),
        "lv30_patch_kid_vs_truth": round(E30.kid_poly(np.vstack(f_drawn), np.vstack(f_truth)), 5),
        "per_crop": per_crop,
    }


# ---- Drawers for baselines & reference ----

def _plan_from_h(h240: np.ndarray, sea_coarse: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Derive plan_mean, plan_spread, and sea mask at G.PLAN_DX on-the-fly from a 240 m fixture window."""
    pm, ps = G.detrended_spread_240_to_plan(h240)
    sea = (pm <= 0.0).astype(np.float32) if sea_coarse is None else G.reconstruct_sea_plan_np(h240, sea_coarse)
    return pm.astype(np.float32), ps.astype(np.float32), sea.astype(np.float32)


def draw_cubic(pm_c: np.ndarray, ps_c: np.ndarray, sea_c: np.ndarray, out_n: int = 256,
               crop_c0: int | None = None, **kwargs) -> np.ndarray:
    """Cubic B-spline upsample of G.PLAN_DX `plan_mean` (zero added 240 m detail)."""
    up = G.up_plan_np(pm_c)
    c0 = (96 // G.COARSE_FACTOR) if crop_c0 is None else crop_c0
    i0 = c0 * G.COARSE_FACTOR
    return up[i0:i0 + out_n, i0:i0 + out_n].astype(np.float32)


def draw_fbm(pm_c: np.ndarray, ps_c: np.ndarray, sea_c: np.ndarray, out_n: int = 256,
             crop_c0: int | None = None, seed: int = 11, **kwargs) -> np.ndarray:
    """Cubic B-spline + spread-scaled 1/f^beta multi-octave Gaussian fBm calibrated to match detrended spread."""
    up = G.up_plan_np(pm_c)
    sp = np.maximum(ndimage.gaussian_filter(G.upsample_bilinear_np(ps_c), 1.0, mode="mirror"), 1.0)
    oc = G.upsample_mask_np(sea_c)
    H = up.shape[0]
    rng = np.random.default_rng(seed)
    octaves = ((1.5, 0.70), (0.8, 0.45), (0.45, 0.25)) if G.COARSE_FACTOR == 4 else ((2.5, 0.70), (1.2, 0.45), (0.6, 0.25))
    hp_sig = 2.0 if G.COARSE_FACTOR == 4 else 4.0
    z = np.zeros((H, H), dtype=np.float64)
    for sig, w in octaves:
        f = ndimage.gaussian_filter(rng.standard_normal((H, H)), sig, mode="mirror")
        f -= ndimage.gaussian_filter(f, hp_sig, mode="mirror")
        f /= max(float(f.std()), 1e-6)
        z += w * f
    _, z_sp = G.detrended_spread_240_to_plan(z)
    z_norm = z / max(float(np.median(z_sp)), 1e-6)
    out = up + z_norm * sp * (1.0 - oc)
    c0 = (96 // G.COARSE_FACTOR) if crop_c0 is None else crop_c0
    i0 = c0 * G.COARSE_FACTOR
    return out[i0:i0 + out_n, i0:i0 + out_n].astype(np.float32)


def _score_buyer_single(drawn: np.ndarray) -> dict:
    d = np.asarray(drawn, dtype=np.float64)
    oc = np.zeros_like(d)
    sl = slice(16, -16)
    sld = _slope_deg(d)[sl, sl]
    hp = (d - ndimage.gaussian_filter(d, 4.0, mode="mirror"))[sl, sl]
    hydro = _hydro_and_pits(d, oc)
    return {
        "hp_std_m": round(float(hp.std()), 2),
        "slope_p50": round(float(np.percentile(sld, 50)), 2),
        "slope_p90": round(float(np.percentile(sld, 90)), 2),
        "psd_beta": round(_psd_slope(d), 3),
        "coherence": round(float(np.mean(_coherence_map(d)[sl, sl])), 4),
        "soft_sink_m": _soft_sink_m(d, oc),
        "strict_sink_pct": hydro["strict_sink_pct"],
    }


def _make_g2_drawer(net, dev: torch.device, scale_meta: dict | None = None, steps: int = 1,
                    guide: float = 1.0, guide_net=None, apg_eta: float = 1.0, amp: bool = False,
                    sigma_mid: float | None = None):
    import g2_net as N
    sm = {**G.DEFAULT_SCALE_META, **(scale_meta or {})}
    s_mid = N.SIGMA_MID_2STEP if sigma_mid is None else float(sigma_mid)

    def draw_padded(pm_c: np.ndarray, sea_c: np.ndarray, out_n: int = 256,
                    crop_c0: int | None = None, seed: int = 11, fam_idx: int = -1,
                    amount: float = 0.0, amount_keep: bool = False,
                    blur_s: float = 0.0, drain_keep: bool = True, apply_blur: bool = False,
                    lake_448: np.ndarray | None = None, lake_keep: bool = False,
                    source_is_lidar: float | None = None, source_told: bool | None = None) -> np.ndarray:
        """Match training 80x80 coarse box (PAD_MARGIN=32 px) bit-for-bit before cropping out_n x out_n."""
        c0 = (96 // G.COARSE_FACTOR) if crop_c0 is None else crop_c0
        c_out = out_n // G.COARSE_FACTOR
        c_pad = G.PAD_MARGIN // G.COARSE_FACTOR  # 8 coarse cells = 32 px
        mh, mw = pm_c.shape
        if c0 >= c_pad and (c0 + c_out + c_pad) <= mh and (c0 + c_out + c_pad) <= mw:
            b0 = c0 - c_pad
            b1 = c0 + c_out + c_pad
            pm_box = pm_c[b0:b1, b0:b1]
            sea_box = sea_c[b0:b1, b0:b1]
            p0, p1 = b0 * G.COARSE_FACTOR, b1 * G.COARSE_FACTOR
            lake_box = lake_448[p0:p1, p0:p1] if lake_448 is not None else None
            local_i0 = G.PAD_MARGIN
        else:
            pm_box = pm_c
            sea_box = sea_c
            lake_box = lake_448
            local_i0 = c0 * G.COARSE_FACTOR

        sk_f, sc_f, csp_f = N.prepare_canvas_cond(
            pm_box, sea_box, sm, blur_s=blur_s, drain_keep=drain_keep, apply_blur=apply_blur,
            lake_240=lake_box, lake_keep=lake_keep,
        )
        i0_world = c0 * G.COARSE_FACTOR
        csp = torch.from_numpy(csp_f[:, local_i0:local_i0 + out_n, local_i0:local_i0 + out_n])[None].to(dev)
        cv = torch.from_numpy(G.build_cond_vec_np(
            fam_idx, fam_idx >= 0, amount, amount_keep,
            source_is_lidar=source_is_lidar, source_told=source_told,
        ))[None].to(dev)
        z = torch.from_numpy(G.world_noise(seed, i0_world, i0_world, out_n, out_n, G.OUT_CH))[None].to(dev)
        z2 = torch.from_numpy(G.world_noise(seed + 1000003, i0_world, i0_world, out_n, out_n, G.OUT_CH))[None].to(dev)
        y = N.sample_g2(net, csp, cv, steps=steps, noise=z, noise_mid=z2, seed=seed, guide=guide, guide_net=guide_net,
                        apg_eta=apg_eta, sigma_mid=s_mid, amp=amp)[0].cpu().numpy()
        return G.decode_target_np(
            y,
            sk_f[local_i0:local_i0 + out_n, local_i0:local_i0 + out_n],
            sc_f[local_i0:local_i0 + out_n, local_i0:local_i0 + out_n],
            scale_meta=sm,
        ).astype(np.float32)

    def draw_tile_fn(sk_t, sc_t, csp_t, z_t, fam_idx=-1, amount=0.0, amount_keep=False,
                     source_is_lidar=None, source_told=None, z_mid_t=None, seed: int = 77):
        csp = torch.from_numpy(csp_t)[None].to(dev)
        cv = torch.from_numpy(G.build_cond_vec_np(
            fam_idx, fam_idx >= 0, amount, amount_keep,
            source_is_lidar=source_is_lidar, source_told=source_told,
        ))[None].to(dev)
        zm = torch.from_numpy(z_mid_t)[None].to(dev) if z_mid_t is not None else None
        y = N.sample_g2(net, csp, cv, steps=steps, noise=torch.from_numpy(z_t)[None].to(dev), noise_mid=zm,
                        seed=seed, guide=guide, guide_net=guide_net, apg_eta=apg_eta, sigma_mid=s_mid, amp=amp)[0].cpu().numpy()
        return G.decode_target_np(y, sk_t, sc_t, scale_meta=sm)

    return draw_padded, draw_tile_fn


# ---- Evaluation runner ----

def evaluate_model(mode: str, g2_net=None, g2_dev: torch.device | None = None,
                   g2_scale_meta: dict | None = None, g2_steps: int = 1,
                   g2_guide: float = 1.0, g2_guide_net=None, g2_apg_eta: float = 1.0, amp: bool = False,
                   fixture_path: Path | str = FIX_PATH, skip_lv30: bool = False,
                   return_buyer_vis: bool = False, split: str = "all",
                   g2_sigma_mid: float | None = None):
    z = np.load(fixture_path, allow_pickle=True)
    all_metas = json.loads(str(z["meta"].item()))
    has_splits = any("split" in m for m in all_metas)
    metas = [m for m in all_metas if (split == "all" or not has_splits or m.get("split") == split)]
    is_v2_g2 = bool(mode == "g2" and g2_net is not None and int(getattr(g2_net, "cin", 8)) >= 10)

    fork_ref = None
    g2_draw_pad, g2_draw_tile = None, None
    if mode == "ref_fork240":
        import fork240_ref as FR
        fork_ref = FR.Fork240Reference()
    elif mode == "g2":
        assert g2_net is not None, "g2_net required for mode='g2'"
        g2_dev = g2_dev or next(g2_net.parameters()).device
        g2_draw_pad, g2_draw_tile = _make_g2_drawer(
            g2_net, g2_dev, scale_meta=g2_scale_meta, steps=g2_steps,
            guide=g2_guide, guide_net=g2_guide_net, apg_eta=g2_apg_eta, amp=amp,
            sigma_mid=g2_sigma_mid,
        )

    scores_le60, scores_le60_nk, scores_gt60, scores_lid, scores_coast = [], [], [], [], []
    fd_le60, ft_le60, fd_gt60, ft_gt60, fd_lid, ft_lid, fd_c, ft_c = [], [], [], [], [], [], [], []
    sfd_le60, sft_le60, sfd_gt60, sft_gt60, sfd_lid, sft_lid, sfd_c, sft_c = [], [], [], [], [], [], [], []
    drawn_crops_64, truth_crops_64, crop_names, crop_fams = [], [], [], []
    drawn_vis = {}
    per_window = {}

    for m in metas:
        idx = m["idx"]
        if mode == "ref_fork240" and m["gt60"]:
            continue

        truth = z[f"truth240_{idx}"].astype(np.float64)
        sea = z[f"sea240_{idx}"].astype(np.float64)
        lake448 = None
        if f"lake448_{idx}" in z.files:
            raw_lk = z[f"lake448_{idx}"]
            lake448 = (raw_lk.astype(np.float32) / 255.0) if (raw_lk.dtype == np.uint8 or float(raw_lk.max()) > 1.5) else np.clip(raw_lk.astype(np.float32), 0.0, 1.0)
        if f"lake240_{idx}" in z.files:
            raw_lk2 = z[f"lake240_{idx}"]
            lake240 = (raw_lk2.astype(np.float64) / 255.0) if (raw_lk2.dtype == np.uint8 or float(raw_lk2.max()) > 1.5) else np.clip(raw_lk2.astype(np.float64), 0.0, 1.0)
        elif lake448 is not None:
            lake240 = lake448[96:352, 96:352].astype(np.float64)
        else:
            lake240 = None
        pm_c, ps_c, s_c = _plan_from_h(z[f"h448_{idx}"], z[f"sea56_{idx}"])
        c0_448 = 96 // G.COARSE_FACTOR
        fam = G.norm_family(m["family"])
        fi = G.FAMILIES.index(fam) if fam else -1

        if mode == "baseline_cubic":
            drawn = draw_cubic(pm_c, ps_c, s_c, out_n=256, crop_c0=c0_448)
        elif mode == "baseline_fbm":
            drawn = draw_fbm(pm_c, ps_c, s_c, out_n=256, crop_c0=c0_448, seed=100 + idx)
        elif mode == "ref_fork240":
            drawn = fork_ref.draw_256(z[f"h448_{idx}"], m["lat"], m["lon"], family=m["family"], seed=11)
        elif mode == "g2":
            drawn = g2_draw_pad(
                pm_c, s_c, out_n=256, crop_c0=c0_448, seed=100 + idx, fam_idx=fi,
                lake_448=lake448, lake_keep=(lake448 is not None),
                source_is_lidar=(0.0 if is_v2_g2 else None), source_told=(True if is_v2_g2 else None),
            )
        else:
            raise ValueError(f"Unknown mode: {mode}")

        drawn_vis[m["name"]] = drawn.astype(np.float32)
        sc = score_window(drawn, truth, sea, lake_mask=lake240)
        per_window[m["name"]] = sc
        df, tf = _patch_feats_240(drawn, sea), _patch_feats_240(truth, sea)
        sdf, stf = _struct_feats_240(drawn, sea), _struct_feats_240(truth, sea)

        if m["gt60"]:
            scores_gt60.append(sc)
            if len(df):
                fd_gt60.append(df); ft_gt60.append(tf)
            if len(sdf):
                sfd_gt60.append(sdf); sft_gt60.append(stf)
        else:
            scores_le60.append(sc)
            if "karst" not in m["block"]:
                scores_le60_nk.append(sc)
            if len(df):
                fd_le60.append(df); ft_le60.append(tf)
            if len(sdf):
                sfd_le60.append(sdf); sft_le60.append(stf)
            if m["name"] in LV30_PICK:
                drawn_crops_64.append(drawn[96:160, 96:160].astype(np.float32))
                truth_crops_64.append(truth[96:160, 96:160].astype(np.float32))
                crop_names.append(m["name"])
                crop_fams.append(fam or None)

        if m["is_coastal"]:
            scores_coast.append(sc)
            if len(df):
                fd_c.append(df); ft_c.append(tf)
            if len(sdf):
                sfd_c.append(sdf); sft_c.append(stf)

        if m["has_lidar"]:
            lid = z[f"lidar240_{idx}"].astype(np.float64)
            if is_v2_g2:
                # Independent coarse plan from LiDAR h448 when stored (cancels vertical datum offset!)
                if f"lidar_h448_{idx}" in z.files:
                    pm_l, _, s_l = _plan_from_h(z[f"lidar_h448_{idx}"], z[f"sea56_{idx}"])
                else:
                    pm_l, s_l = pm_c, s_c
                drawn_lid = g2_draw_pad(
                    pm_l, s_l, out_n=256, crop_c0=c0_448, seed=100 + idx, fam_idx=fi,
                    lake_448=lake448, lake_keep=(lake448 is not None),
                    source_is_lidar=1.0, source_told=True,
                )
                df_l, sdf_l = _patch_feats_240(drawn_lid, sea), _struct_feats_240(drawn_lid, sea)
            else:
                drawn_lid, df_l, sdf_l = drawn, df, sdf
            sc_l = score_window(drawn_lid, lid, sea, lake_mask=lake240)
            scores_lid.append(sc_l)
            tfl = _patch_feats_240(lid, sea)
            stfl = _struct_feats_240(lid, sea)
            if len(df_l) and len(tfl):
                fd_lid.append(df_l); ft_lid.append(tfl)
            if len(sdf_l) and len(stfl):
                sfd_lid.append(sdf_l); sft_lid.append(stfl)

    # Seam & order probe on Alps 384x384 (272x272 valid interior)
    c0_448 = 96 // G.COARSE_FACTOR
    c0_seam = G.HALO // G.COARSE_FACTOR
    sp_pad = max(2, 16 // G.COARSE_FACTOR)
    seam_res = {}
    if mode in ("baseline_cubic", "baseline_fbm", "g2"):
        spm, sps, ss = _plan_from_h(z["seam_truth384"], z["seam_sea48"])
        if mode == "g2":
            import g2_net as N
            slk384 = None
            if "seam_lake384" in z.files:
                raw_slk = z["seam_lake384"]
                slk384 = (raw_slk.astype(np.float32) / 255.0) if (raw_slk.dtype == np.uint8 or float(raw_slk.max()) > 1.5) else np.clip(raw_slk.astype(np.float32), 0.0, 1.0)
            sk384, sc384, csp384 = N.prepare_canvas_cond(
                spm, ss, g2_scale_meta, blur_s=0.0, drain_keep=True,
                lake_240=slk384, lake_keep=(1.0 if slk384 is not None else 0.0),
            )
            fi_alps = G.FAMILIES.index("glacial")
            s_mid = N.SIGMA_MID_2STEP if g2_sigma_mid is None else float(g2_sigma_mid)
            if g2_steps == 2 and g2_guide == 1.0 and g2_guide_net is None:
                fwd_f = N.tile_stitch_g2_2step(g2_net, g2_dev, sk384, sc384, csp384, g2_scale_meta, seed=77, fam_idx=fi_alps, sigma_mid=s_mid, reverse_order=False, amp=amp)
                rev_f = N.tile_stitch_g2_2step(g2_net, g2_dev, sk384, sc384, csp384, g2_scale_meta, seed=77, fam_idx=fi_alps, sigma_mid=s_mid, reverse_order=True, amp=amp)
            else:
                fwd_f = N.tile_stitch_g2(g2_draw_tile, sk384, sc384, csp384, seed=77, fam_idx=fi_alps, reverse_order=False)
                rev_f = N.tile_stitch_g2(g2_draw_tile, sk384, sc384, csp384, seed=77, fam_idx=fi_alps, reverse_order=True)
            fwd = fwd_f[G.HALO:384 - G.HALO, G.HALO:384 - G.HALO]
            rev = rev_f[G.HALO:384 - G.HALO, G.HALO:384 - G.HALO]
        else:
            fn = draw_cubic if mode == "baseline_cubic" else draw_fbm
            fwd = fn(spm, sps, ss, out_n=272, crop_c0=c0_seam, seed=77)
            rev = fn(spm, sps, ss, out_n=272, crop_c0=c0_seam, seed=77)
        dy, dx = np.abs(np.diff(fwd, axis=0)), np.abs(np.diff(fwd, axis=1))
        seam_idx = [127, 128, 143, 144]
        s_step = float(np.mean([dy[r, 24:-24].mean() for r in seam_idx] + [dx[24:-24, c].mean() for c in seam_idx]))
        i_step = float(0.5 * (dy[48:96, 48:96].mean() + dx[48:96, 48:96].mean()))
        hp = fwd - ndimage.gaussian_filter(fwd, 4.0, mode="mirror")
        var_seam = float(np.var(hp[24:-24, 128:144]))
        var_int = float(np.var(hp[24:-24, 48:112]))
        seam_res = {
            "seam_ratio": round(s_step / max(i_step, 1e-6), 4),
            "seam_var_ratio": round(var_seam / max(var_int, 1e-6), 4),
            "order_error_max_m": float(np.abs(fwd - rev).max()),
        }
        if mode == "g2":
            # Self-normalising shifted-lattice probe (neutral = 1.000) + blend-strip overlap correlation rho
            def _z2(r0, c0):
                return G.world_noise(77 + 1000003, r0, c0, G.WIN, G.WIN, G.OUT_CH) if g2_steps == 2 else None
            z_b = G.world_noise(77, 64, 64, G.WIN, G.WIN, G.OUT_CH)
            tile_b = np.asarray(
                g2_draw_tile(sk384[64:320, 64:320], sc384[64:320, 64:320], csp384[:, 64:320, 64:320], z_b,
                             fam_idx=fi_alps, z_mid_t=_z2(64, 64)),
                dtype=np.float64,
            )
            # Compare identical canvas region [120:264, 120:264] (= fwd[64:208, 64:208] = tile_b[56:200, 56:200])
            a_sub = fwd[64:208, 64:208]
            b_sub = tile_b[56:200, 56:200]
            # Blend strips sit at sub-indices 64..79 (rows/cols 184..199 on canvas)
            dy_a, dx_a = np.abs(np.diff(a_sub, axis=0)), np.abs(np.diff(a_sub, axis=1))
            dy_b, dx_b = np.abs(np.diff(b_sub, axis=0)), np.abs(np.diff(b_sub, axis=1))
            step_a = float(0.5 * (dy_a[63:80, 16:-16].mean() + dx_a[16:-16, 63:80].mean()))
            step_b = float(0.5 * (dy_b[63:80, 16:-16].mean() + dx_b[16:-16, 63:80].mean()))
            seam_res["seam_shifted_ratio"] = round(step_a / max(step_b, 1e-6), 4)
            # Overlap correlation rho (sigma=2.5 high-pass) in 16-px feather strip
            def _hp25(arr):
                return arr - ndimage.gaussian_filter(arr, 2.5, mode="mirror")
            def _corr2(u, v):
                u = u - u.mean(); v = v - v.mean()
                return float((u * v).sum() / math.sqrt(max(float((u * u).sum() * (v * v).sum()), 1e-18)))
            t00 = np.asarray(g2_draw_tile(sk384[0:256, 0:256], sc384[0:256, 0:256], csp384[:, 0:256, 0:256],
                                          G.world_noise(77, 0, 0, G.WIN, G.WIN, G.OUT_CH), fam_idx=fi_alps, z_mid_t=_z2(0, 0)), dtype=np.float64)
            t10 = np.asarray(g2_draw_tile(sk384[128:384, 0:256], sc384[128:384, 0:256], csp384[:, 128:384, 0:256],
                                          G.world_noise(77, 128, 0, G.WIN, G.WIN, G.OUT_CH), fam_idx=fi_alps, z_mid_t=_z2(128, 0)), dtype=np.float64)
            t01 = np.asarray(g2_draw_tile(sk384[0:256, 128:384], sc384[0:256, 128:384], csp384[:, 0:256, 128:384],
                                          G.world_noise(77, 0, 128, G.WIN, G.WIN, G.OUT_CH), fam_idx=fi_alps, z_mid_t=_z2(0, 128)), dtype=np.float64)
            h00, h10, h01 = _hp25(t00), _hp25(t10), _hp25(t01)
            rho_v = _corr2(h00[184:200, 56:200], h10[56:72, 56:200])
            rho_h = _corr2(h00[56:200, 184:200], h01[56:200, 56:72])
            seam_res["rho_feather_s25"] = round(0.5 * (rho_v + rho_h), 4)

    # Causal probes: `source_lidar_preserve` (v2) / `dial_probe` (legacy), `blur_s`, `drain_drop`, `family_swap`
    dial_res, blur_res, drain_drop_res, family_swap_res, src_pres_res, sw_outs = {}, {}, {}, {}, {}, {}
    if mode == "g2":
        by_name = {m["name"]: m for m in all_metas}
        probe_names = [n for n in ("co_grand_canyon", "alps_bernese", "karst_guilin", "andes_cordillera") if n in by_name]
        if not probe_names:
            probe_names = [m["name"] for m in metas[:4]]

        if is_v2_g2:
            # Non-LiDAR biome preservation probe (source_is_lidar: 0 -> 1 on Everest, Guilin, Sahara, Andes, Amazon)
            pres_names = [n for n in ("him_everest", "karst_guilin", "sahara_tassili", "andes_iquique", "amz_manaus_w") if n in by_name]
            if not pres_names:
                pres_names = [m["name"] for m in metas if not m.get("has_lidar")][:4]
            d_hp, d_p48, d_flat = [], [], []
            for pname in pres_names:
                m = by_name[pname]; idx = m["idx"]
                pm_c, _, s_c = _plan_from_h(z[f"h448_{idx}"], z[f"sea56_{idx}"])
                truth = z[f"truth240_{idx}"].astype(np.float64)
                sea = z[f"sea240_{idx}"].astype(np.float64)
                lake448 = None
                if f"lake448_{idx}" in z.files:
                    raw_lk = z[f"lake448_{idx}"]
                    lake448 = (raw_lk.astype(np.float32) / 255.0) if (raw_lk.dtype == np.uint8 or float(raw_lk.max()) > 1.5) else np.clip(raw_lk.astype(np.float32), 0.0, 1.0)
                lake240 = lake448[96:352, 96:352].astype(np.float64) if lake448 is not None else None
                fi = G.FAMILIES.index(G.norm_family(m["family"])) if G.norm_family(m["family"]) else -1
                o0 = g2_draw_pad(pm_c, s_c, out_n=256, crop_c0=c0_448, seed=210 + idx, fam_idx=fi,
                                 lake_448=lake448, lake_keep=(lake448 is not None), source_is_lidar=0.0, source_told=True)
                o1 = g2_draw_pad(pm_c, s_c, out_n=256, crop_c0=c0_448, seed=210 + idx, fam_idx=fi,
                                 lake_448=lake448, lake_keep=(lake448 is not None), source_is_lidar=1.0, source_told=True)
                s0 = score_window(o0, truth, sea, lake_mask=lake240)
                s1 = score_window(o1, truth, sea, lake_mask=lake240)
                d_hp.append(s1["hp_ratio"] / max(s0["hp_ratio"], 1e-4))
                d_p48.append(s1["psd_048_070_ratio"] / max(s0["psd_048_070_ratio"], 1e-4))
                d_flat.append(s1["ownflat_lap_nowat_ratio"] / max(s0["ownflat_lap_nowat_ratio"], 1e-4))
            src_pres_res = {
                "n_sites": len(pres_names),
                "hp_1_over_0_med": round(float(np.median(d_hp)), 4) if d_hp else 1.0,
                "psd48_1_over_0_med": round(float(np.median(d_p48)), 4) if d_p48 else 1.0,
                "ownflat_1_over_0_med": round(float(np.median(d_flat)), 4) if d_flat else 1.0,
            }
        else:
            # Legacy relief dial probe (`amount` sweep)
            am_vals = (-0.75, -0.35, 0.0, 0.35, 0.75)
            hp_by_am = {av: [] for av in am_vals}
            for pname in probe_names:
                m = by_name[pname]; idx = m["idx"]
                pm_c, _, s_c = _plan_from_h(z[f"h448_{idx}"], z[f"sea56_{idx}"])
                truth = z[f"truth240_{idx}"].astype(np.float64)
                sea = z[f"sea240_{idx}"].astype(np.float64)
                fi = G.FAMILIES.index(G.norm_family(m["family"]))
                for av in am_vals:
                    out = g2_draw_pad(pm_c, s_c, out_n=256, crop_c0=c0_448, seed=200 + idx, fam_idx=fi, amount=av, amount_keep=True)
                    hp_by_am[av].append(score_window(out, truth, sea)["hp_ratio"])
            hp_meds = [round(float(np.median(hp_by_am[av])), 4) for av in am_vals]
            dial_res = {
                "amount_vals": list(am_vals),
                "hp_ratio_med": hp_meds,
                "monotonic": all(hp_meds[i + 1] > hp_meds[i] for i in range(len(hp_meds) - 1)),
            }

        # 2) Blur-compensation probe (blur_s = 0.65 on blurred 960 m inputs, matching G1 / soft blockout handoff)
        bl_hp, bl_b0, bl_flat = [], [], []
        for pname in probe_names:
            m = by_name[pname]; idx = m["idx"]
            pm_c, _, s_c = _plan_from_h(z[f"h448_{idx}"], z[f"sea56_{idx}"])
            truth = z[f"truth240_{idx}"].astype(np.float64)
            sea = z[f"sea240_{idx}"].astype(np.float64)
            fi = G.FAMILIES.index(G.norm_family(m["family"])) if G.norm_family(m["family"]) else -1
            out = g2_draw_pad(pm_c, s_c, out_n=256, crop_c0=c0_448, seed=250 + idx, fam_idx=fi, blur_s=0.65, apply_blur=True,
                              source_is_lidar=(0.0 if is_v2_g2 else None), source_told=(True if is_v2_g2 else None))
            sc_b = score_window(out, truth, sea)
            bl_hp.append(sc_b["hp_ratio"])
            bl_b0.append(sc_b["band0_ratio"])
            bl_flat.append(sc_b["ownflat_lap_nowat_ratio"])
        blur_res = {
            "blur_s": 0.65,
            "hp_ratio_med": round(float(np.median(bl_hp)), 4),
            "band0_ratio_med": round(float(np.median(bl_b0)), 4),
            "ownflat_lap_nowat_med": round(float(np.median(bl_flat)), 4),
        }

        # 3) Drainage-dropped probe (drain_keep=False, verifying standalone / blockout inference stays crisp)
        dd_names = [n for n in sorted(LV30_PICK) if n in by_name] or probe_names
        dd_hp, dd_b0, dd_flat = [], [], []
        for pname in dd_names:
            m = by_name[pname]; idx = m["idx"]
            pm_c, _, s_c = _plan_from_h(z[f"h448_{idx}"], z[f"sea56_{idx}"])
            truth = z[f"truth240_{idx}"].astype(np.float64)
            sea = z[f"sea240_{idx}"].astype(np.float64)
            fi = G.FAMILIES.index(G.norm_family(m["family"])) if G.norm_family(m["family"]) else -1
            out = g2_draw_pad(pm_c, s_c, out_n=256, crop_c0=c0_448, seed=300 + idx, fam_idx=fi, drain_keep=False,
                              source_is_lidar=(0.0 if is_v2_g2 else None), source_told=(True if is_v2_g2 else None))
            sc_d = score_window(out, truth, sea)
            dd_hp.append(sc_d["hp_ratio"])
            dd_b0.append(sc_d["band0_ratio"])
            dd_flat.append(sc_d["ownflat_lap_nowat_ratio"])
        drain_drop_res = {
            "n_windows": len(dd_hp),
            "hp_ratio_med": round(float(np.median(dd_hp)), 4),
            "band0_ratio_med": round(float(np.median(dd_b0)), 4),
            "ownflat_lap_nowat_med": round(float(np.median(dd_flat)), 4),
        }

        # 4) Family-swap probe on Grand Canyon (or first available site) across 4 distinct landforms
        swap_fams = ("canyon", "glacial", "karst", "plains")
        sw_site = "co_grand_canyon" if "co_grand_canyon" in by_name else probe_names[0]
        m_sw = by_name[sw_site]; idx_sw = m_sw["idx"]
        pm_sw, _, s_sw = _plan_from_h(z[f"h448_{idx_sw}"], z[f"sea56_{idx_sw}"])
        sw_spreads = {}
        for fn in swap_fams:
            fi = G.FAMILIES.index(fn)
            sw_h = g2_draw_pad(pm_sw, s_sw, out_n=256, crop_c0=c0_448, seed=555, fam_idx=fi,
                               source_is_lidar=(1.0 if is_v2_g2 else None), source_told=(True if is_v2_g2 else None))
            sw_outs[fn] = sw_h.astype(np.float32)
            _, sp_sw = G.detrended_spread_240_to_plan(sw_h)
            sw_spreads[fn] = round(float(np.median(sp_sw[sp_pad:-sp_pad, sp_pad:-sp_pad])), 2)
        pair_rms = []
        for a_i in range(len(swap_fams)):
            for b_i in range(a_i + 1, len(swap_fams)):
                da = sw_outs[swap_fams[a_i]][16:-16, 16:-16]
                db = sw_outs[swap_fams[b_i]][16:-16, 16:-16]
                pair_rms.append(float(np.sqrt(np.mean((da - db) ** 2))))
        family_swap_res = {
            "site": sw_site,
            "families": list(swap_fams),
            "pairwise_rms_med_m": round(float(np.median(pair_rms)), 2),
            "spread_med_m": sw_spreads,
        }

    # Buyer-style map probe (blockout, noise, azgaar, sketch; rendered with blur_s=0.65, drain_keep=False)
    buyer_res, buyer_vis = {}, {}
    for bname in ("buyer_blockout", "buyer_noise", "buyer_azgaar", "buyer_sketch"):
        if f"{bname}_h448" not in z.files:
            continue
        bpm, bps_raw, bsea = _plan_from_h(z[f"{bname}_h448"])
        bps = np.maximum(bps_raw, 18.0).astype(np.float32)
        if mode == "baseline_cubic":
            bd = draw_cubic(bpm, bps, bsea, out_n=256, crop_c0=c0_448)
        elif mode == "baseline_fbm":
            bd = draw_fbm(bpm, bps, bsea, out_n=256, crop_c0=c0_448, seed=400)
        elif mode == "ref_fork240":
            bd = fork_ref.draw_256(z[f"{bname}_h448"], 45.0, 8.0, family="glacial", seed=11)
        elif mode == "g2":
            bd = g2_draw_pad(bpm, bsea, out_n=256, crop_c0=c0_448, seed=400, fam_idx=-1,
                             blur_s=0.65, drain_keep=False,
                             source_is_lidar=(1.0 if is_v2_g2 else None), source_told=(True if is_v2_g2 else None))
        buyer_res[bname] = _score_buyer_single(bd)
        buyer_vis[bname] = bd.astype(np.float32)
    for fn, arr in sw_outs.items():
        buyer_vis[f"swap_{fn}"] = arr

    can_lv30 = (not skip_lv30) and (PILGRIM / "build/onnx-probe").is_dir() and bool(drawn_crops_64)
    ds_lv30 = _downstream_lv30_score(drawn_crops_64, truth_crops_64, crop_names, crop_fams) if can_lv30 else {}

    nk_hydro = {}
    if scores_le60_nk:
        nk_hydro = {
            "n_windows": len(scores_le60_nk),
            "flood_pit_gt10m_pct_drawn_vs_truth": [
                round(float(np.median([s["hydro_drawn"]["flood_pit_gt10m_pct"] for s in scores_le60_nk])), 2),
                round(float(np.median([s["hydro_truth"]["flood_pit_gt10m_pct"] for s in scores_le60_nk])), 2),
            ],
            "mean_fill_m_drawn_vs_truth": [
                round(float(np.median([s["hydro_drawn"]["mean_fill_m"] for s in scores_le60_nk])), 3),
                round(float(np.median([s["hydro_truth"]["mean_fill_m"] for s in scores_le60_nk])), 3),
            ],
        }

    by_fam_sc: dict[str, list[dict]] = {}
    for m in metas:
        nm = m["name"]
        if nm in per_window:
            fam_k = G.norm_family(m.get("family", "")) or m.get("block", "other")
            by_fam_sc.setdefault(fam_k, []).append(per_window[nm])
    by_family = {
        fk: {
            "n": len(ss),
            "hp": round(float(np.median([s["hp_ratio"] for s in ss])), 4),
            "b0_land": round(float(np.median([s["land_b0_ratio"] for s in ss])), 4),
            "psd48": round(float(np.median([s["psd_048_070_ratio"] for s in ss])), 4),
            "ownflat_nw": round(float(np.median([s["ownflat_lap_nowat_ratio"] for s in ss])), 4),
            "pit10": [
                round(float(np.median([s["hydro_drawn"]["flood_pit_gt10m_pct"] for s in ss])), 2),
                round(float(np.median([s["hydro_truth"]["flood_pit_gt10m_pct"] for s in ss])), 2),
            ],
            "ssink": [
                round(float(np.median([s["soft_sink_m_drawn"] for s in ss])), 5),
                round(float(np.median([s["soft_sink_m_truth"] for s in ss])), 5),
            ],
        }
        for fk, ss in sorted(by_fam_sc.items())
    }
    worst_windows = {
        "psd48": [(k, v["psd_048_070_ratio"]) for k, v in sorted(per_window.items(), key=lambda kv: abs(kv[1]["psd_048_070_ratio"] - 1.0), reverse=True)[:4]],
        "ownflat_nw": [(k, v["ownflat_lap_nowat_ratio"]) for k, v in sorted(per_window.items(), key=lambda kv: abs(kv[1]["ownflat_lap_nowat_ratio"] - 1.0), reverse=True)[:4]],
        "b0_land": [(k, v["land_b0_ratio"]) for k, v in sorted(per_window.items(), key=lambda kv: abs(kv[1]["land_b0_ratio"] - 1.0), reverse=True)[:4]],
    }

    report = {
        "mode": mode,
        "split": split,
        "below_60": _aggregate_group(scores_le60, fd_le60, ft_le60, sfd_le60, sft_le60),
        "below_60_nonkarst_hydro": nk_hydro,
        "above_60": _aggregate_group(scores_gt60, fd_gt60, ft_gt60, sfd_gt60, sft_gt60),
        "lidar_240": _aggregate_group(scores_lid, fd_lid, ft_lid, sfd_lid, sft_lid),
        "coastal": _aggregate_group(scores_coast, fd_c, ft_c, sfd_c, sft_c),
        "by_family": by_family,
        "worst_windows": worst_windows,
        "seam": seam_res,
        "source_lidar_preserve": src_pres_res,
        "dial_probe": dial_res,
        "blur_probe": blur_res,
        "drain_drop_probe": drain_drop_res,
        "family_swap_probe": family_swap_res,
        "buyer_maps": buyer_res,
        "downstream_lv30": ds_lv30,
        "per_window": per_window,
    }
    if return_buyer_vis:
        return report, drawn_vis, buyer_vis
    return report, drawn_vis


def _shade_f(h: np.ndarray, dx: float = G.DX, alt: float = 40.0) -> np.ndarray:
    gy, gx = np.gradient(h.astype(np.float64), dx)
    n = np.stack([-gx, -gy, np.ones_like(gx)]) / np.sqrt(gx ** 2 + gy ** 2 + 1.0)
    c = np.cos(np.radians(alt)) / np.sqrt(2.0)
    return np.clip(n[0] * -c + n[1] * -c + n[2] * np.sin(np.radians(alt)), 0.0, 1.0)


def _shade(h: np.ndarray, dx: float = G.DX, alt: float = 40.0) -> np.ndarray:
    return (36 + 219 * _shade_f(h, dx=dx, alt=alt)).astype(np.uint8)


def _panel(h: np.ndarray, label: str, px: int = 280) -> Image.Image:
    im = Image.fromarray(_shade(h)).convert("RGB").resize((px, px), Image.LANCZOS)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 8 + 6 * len(label), 16], fill=(0, 0, 0))
    d.text((4, 2), label, fill=(255, 255, 255))
    return im


def run_all_baselines():
    OUT_EVIDENCE.mkdir(parents=True, exist_ok=True)
    all_vis = {}
    for mode in ("baseline_cubic", "baseline_fbm", "ref_fork240"):
        t0 = time.time()
        rep, vis = evaluate_model(mode)
        rep["elapsed_s"] = round(time.time() - t0, 1)
        (OUT_EVIDENCE / f"{mode}.json").write_text(json.dumps(rep, indent=1) + "\n")
        all_vis[mode] = vis
        print(f"=== {mode} ({rep['elapsed_s']}s) ===", flush=True)
        for grp in ("below_60", "above_60", "lidar_240", "coastal"):
            if rep[grp]:
                g = rep[grp]
                print(f"  {grp:10s}: hp={g['hp_ratio_med']} ({g['hp_within_20']}) b0={g['band0_ratio_med']} ({g['band0_within_10']}) "
                      f"amp_kid={g['patch_kid']} struct_kid={g['struct_kid']} coh={g['coherence_drawn_vs_truth']} "
                      f"ssink={g['soft_sink_m_drawn_vs_truth']}", flush=True)
        print("  downstream_lv30:", json.dumps(rep["downstream_lv30"]), flush=True)

    # Render side-by-side comparison sheet across 6 representative below-60 regions
    z = np.load(FIX_PATH, allow_pickle=True)
    metas = {m["name"]: m for m in json.loads(str(z["meta"].item()))}
    vis_names = ["co_grand_canyon", "alps_bernese", "him_everest", "karst_guilin", "sahara_tassili", "andes_iquique"]
    px = 260
    rows = []
    for name in vis_names:
        idx = metas[name]["idx"]
        truth = z[f"truth240_{idx}"]
        cells = [
            _panel(truth, f"{name}: truth 240m", px=px),
            _panel(all_vis["baseline_cubic"][name], "cubic plan", px=px),
            _panel(all_vis["baseline_fbm"][name], "fBm(spread)", px=px),
            _panel(all_vis["ref_fork240"][name], "fork240 + skel_head", px=px),
        ]
        row = Image.new("RGB", (px * 4, px), (20, 20, 20))
        for k, im in enumerate(cells):
            row.paste(im, (k * px, 0))
        rows.append(row)
    sheet = Image.new("RGB", (px * 4, px * len(rows)), (20, 20, 20))
    for i, r in enumerate(rows):
        sheet.paste(r, (0, i * px))
    sheet.save(OUT_EVIDENCE / "exam240_ref_sheet.jpg", quality=90)
    print(f"Saved visual comparison sheet: {OUT_EVIDENCE / 'exam240_ref_sheet.jpg'}")


def render_g2_sheet(fixture_path: Path | str, drawn_vis: dict[str, np.ndarray],
                    buyer_vis: dict[str, np.ndarray], out_jpg: Path | str, title: str = "G2"):
    """Render a 2-block inspection sheet: up to 8 held-out regions (truth vs G2) + 4 buyer maps (in vs G2)."""
    z = np.load(fixture_path, allow_pickle=True)
    metas = {m["name"]: m for m in json.loads(str(z["meta"].item()))}
    pref = [
        "co_grand_canyon", "alps_bernese", "him_everest", "karst_guilin",
        "sahara_tassili", "andes_iquique", "norway_sognefjord", "alaska_denali",
    ]
    vis_names = [n for n in pref if n in drawn_vis]
    for n in drawn_vis:
        if n not in vis_names and len(vis_names) < 8:
            vis_names.append(n)
    if len(vis_names) % 2 == 1:
        vis_names = vis_names[:-1]
    px = 256
    rows = []
    for i in range(0, len(vis_names), 2):
        row = Image.new("RGB", (px * 4, px), (20, 20, 20))
        for j in range(2):
            name = vis_names[i + j]
            idx = metas[name]["idx"]
            row.paste(_panel(z[f"truth240_{idx}"], f"{name}: truth", px=px), (j * 2 * px, 0))
            row.paste(_panel(drawn_vis[name], f"{name}: {title}", px=px), ((j * 2 + 1) * px, 0))
        rows.append(row)
    b_names = [bn for bn in ("buyer_blockout", "buyer_noise", "buyer_azgaar", "buyer_sketch") if bn in buyer_vis]
    for i in range(0, len(b_names) - (len(b_names) % 2), 2):
        row = Image.new("RGB", (px * 4, px), (20, 20, 20))
        for j in range(2):
            bn = b_names[i + j]
            inp = z[f"{bn}_h448"][96:352, 96:352]
            row.paste(_panel(inp, f"{bn}: input", px=px), (j * 2 * px, 0))
            row.paste(_panel(buyer_vis[bn], f"{bn}: {title}", px=px), ((j * 2 + 1) * px, 0))
        rows.append(row)
    swap_fams = ("canyon", "glacial", "karst", "plains")
    if all(f"swap_{fn}" in buyer_vis for fn in swap_fams):
        row = Image.new("RGB", (px * 4, px), (20, 20, 20))
        for k, fn in enumerate(swap_fams):
            row.paste(_panel(buyer_vis[f"swap_{fn}"], f"swap({fn}) untold", px=px), (k * px, 0))
        rows.append(row)
    if not rows:
        return
    sheet = Image.new("RGB", (px * 4, px * len(rows)), (20, 20, 20))
    for k, r in enumerate(rows):
        sheet.paste(r, (0, k * px))
    out_p = Path(out_jpg)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_p, quality=90)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build-fixture", action="store_true")
    ap.add_argument("--run", choices=("baseline_cubic", "baseline_fbm", "ref_fork240", "g2", "all"))
    ap.add_argument("--fixture", default=str(FIX_PATH))
    ap.add_argument("--split", choices=("all", "val", "test"), default="all")
    ap.add_argument("--g2-ckpt", default="")
    ap.add_argument("--g2-guide-ckpt", default="")
    ap.add_argument("--g2-steps", type=int, default=1)
    ap.add_argument("--g2-sigma-mid", type=float, default=None)
    ap.add_argument("--g2-guide", type=float, default=1.0)
    ap.add_argument("--g2-apg-eta", type=float, default=1.0)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--skip-lv30", action="store_true")
    ap.add_argument("--sheet", default="")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    if a.build_fixture:
        build_fixture()
    if a.run == "all":
        run_all_baselines()
    elif a.run == "g2":
        import g2_net as N
        assert a.g2_ckpt, "--g2-ckpt required for --run g2"
        dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
        net, info = N.load_g2_from_ckpt(a.g2_ckpt, dev)
        sm = N.extract_scale_meta(info["meta"])
        s_mid = a.g2_sigma_mid if a.g2_sigma_mid is not None else info["meta"].get("sigma_mid")
        gnet = N.load_g2_from_ckpt(a.g2_guide_ckpt, dev)[0] if a.g2_guide_ckpt else None
        rep, vis, bvis = evaluate_model(
            "g2", g2_net=net, g2_dev=dev, g2_scale_meta=sm, g2_steps=a.g2_steps,
            g2_guide=a.g2_guide, g2_guide_net=gnet, g2_apg_eta=a.g2_apg_eta,
            amp=a.amp, fixture_path=a.fixture, skip_lv30=a.skip_lv30,
            return_buyer_vis=True, split=a.split, g2_sigma_mid=s_mid,
        )
        if a.sheet:
            render_g2_sheet(a.fixture, vis, bvis, a.sheet, title=f"G2 s={a.g2_steps} ({a.split})")
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(rep, indent=2) + "\n")
        print(json.dumps({k: rep[k] for k in ("mode", "split", "below_60", "below_60_nonkarst_hydro", "above_60", "lidar_240", "coastal", "seam", "source_lidar_preserve", "dial_probe", "blur_probe", "drain_drop_probe", "family_swap_probe", "downstream_lv30") if k in rep}, indent=1))
    elif a.run:
        OUT_EVIDENCE.mkdir(parents=True, exist_ok=True)
        rep, _ = evaluate_model(a.run, fixture_path=a.fixture, skip_lv30=a.skip_lv30)
        (OUT_EVIDENCE / f"{a.run}.json").write_text(json.dumps(rep, indent=1) + "\n")
        print(json.dumps({k: rep[k] for k in ("mode", "below_60", "above_60", "lidar_240", "coastal", "seam", "dial_probe", "buyer_maps", "downstream_lv30")}, indent=1))


if __name__ == "__main__":
    main()
