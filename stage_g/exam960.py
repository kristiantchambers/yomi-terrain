#!/usr/bin/env python3
"""Stage G1 Exam (`exam960.py`): held-out 960 m macro evaluation suite (7.68 km / buyer maps -> 960 m).

Fixture (`build/exam960_fixture.npz`):
  - 24 contiguous-block held-out windows (256x256 @ 960 m = 245.76 km, with 320x320 padded context)
    matching `exam240.HELD_WINDOWS` (18 <= 60 deg + 6 > 60 deg).
  - Alps 384x384 seam & draw-order region (`STRIDE=128` 2x2 overlap tiling = 368.6 km).
  - 4 macro buyer test maps at 7.68 km -> 960 m (blockout, raw fBm noise, Azgaar Voronoi, painted sketch).
  - Probes: clean 7.68 km fidelity, flat-floor |Laplacian|, hydrology (soft_sink, flood_pit, fill_m),
    buyer-sketch robustness (blockout/voronoi/stepped at sketch_s=0.65), drain_drop robustness,
    spatially-varying amount_map response, global relief dial monotonicity, and family swap.
"""
from __future__ import annotations

import argparse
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
sys.path.insert(0, str(HERE))
import geometry as G  # noqa: E402
import g1_geometry as G1  # noqa: E402
import g1_net as N1  # noqa: E402
import exam240 as EX2  # noqa: E402

FIX_PATH = REPO / "build/exam960_fixture.npz"


def _make_macro_buyer_maps(c_sz: int = 40, seed: int = 960) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Build 4 macro 7.68 km buyer maps (40x40 = 307.2 km padded, 32x32 = 245.76 km interior)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:c_sz, 0:c_sz].astype(np.float64)
    ny = (yy - 0.5 * c_sz) / (0.5 * c_sz)
    nx = (xx - 0.5 * c_sz) / (0.5 * c_sz)
    r = np.hypot(nx, ny)
    out = {}

    # 1. Smooth artist continental blockout (mountain spine + coastal shelf)
    spine = 2600.0 * np.exp(-((nx + 0.15 * np.sin(2.5 * ny)) / 0.30) ** 2) * np.exp(-(ny / 0.85) ** 2)
    shelf = 450.0 * (1.0 - np.clip((r - 0.55) / 0.35, 0.0, 1.0)) - 900.0 * np.clip((r - 0.78) / 0.25, 0.0, 1.0)
    h_blk = ndimage.gaussian_filter(spine + shelf, 1.2, mode="mirror").astype(np.float32)
    out["buyer_blockout"] = (h_blk, (h_blk < -20.0).astype(np.float32))

    # 2. Raw multi-octave procedural noise island continent
    n1 = ndimage.gaussian_filter(rng.standard_normal((c_sz, c_sz)), 4.5, mode="mirror")
    n2 = ndimage.gaussian_filter(rng.standard_normal((c_sz, c_sz)), 2.0, mode="mirror")
    n3 = ndimage.gaussian_filter(rng.standard_normal((c_sz, c_sz)), 0.9, mode="mirror")
    fbm = 0.55 * n1 / max(n1.std(), 1e-4) + 0.30 * n2 / max(n2.std(), 1e-4) + 0.15 * n3 / max(n3.std(), 1e-4)
    h_noi = (950.0 * fbm + 850.0 * (1.0 - 1.15 * r ** 2)).astype(np.float32)
    out["buyer_noise"] = (h_noi, (h_noi < -20.0).astype(np.float32))

    # 3. Azgaar-style Voronoi tectonic province map
    k = 34
    sy, sx = rng.uniform(0, c_sz, size=k), rng.uniform(0, c_sz, size=k)
    d2 = (yy[:, :, None] - sy[None, None, :]) ** 2 + (xx[:, :, None] - sx[None, None, :]) ** 2
    cid = np.argmin(d2, axis=2)
    vals = np.where(np.hypot((sy - 0.5 * c_sz) / (0.5 * c_sz), (sx - 0.5 * c_sz) / (0.5 * c_sz)) < 0.72,
                    rng.uniform(120.0, 2900.0, size=k), rng.uniform(-1800.0, -80.0, size=k))
    h_azg = vals[cid].astype(np.float32)
    out["buyer_azgaar"] = (h_azg, (h_azg < -10.0).astype(np.float32))

    # 4. Painted stepped terrace sketch (plateau + valley + coast)
    raw = 2200.0 * np.exp(-((nx - 0.20) ** 2 / 0.22 + (ny + 0.10) ** 2 / 0.35))
    raw += 1200.0 * np.exp(-((nx + 0.35) ** 2 / 0.18 + (ny - 0.25) ** 2 / 0.25))
    raw -= 700.0 * np.exp(-((nx + 0.05 * ny) ** 2 / 0.05))
    raw = np.where(r > 0.84, -450.0, raw)
    h_sk = (np.round(raw / 250.0) * 250.0).astype(np.float32)
    out["buyer_sketch"] = (h_sk, (h_sk < -10.0).astype(np.float32))
    return out


def build_fixture(
    out_path: Path = FIX_PATH,
    cop_path: Path = G1.COP960_DEFAULT,
    etopo_path: Path = G1.ETOPO60_DEFAULT,
) -> Path:
    import rasterio
    t0 = time.time()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    meta_list = []

    with rasterio.open(cop_path) as cds, rasterio.open(etopo_path) as eds:
        for name, blk, lat, lon, fam, gt60, _, coastal in EX2.HELD_WINDOWS:
            res = G1.sample_laea_960(cds, eds, lat, lon, n=G1.PAD_WIN, azimuth_deg=0.0)
            assert res is not None, f"Failed to sample G1 fixture window {name} ({lat},{lon})"
            h_pad, sea_pad, _, _ = res
            c7 = G1.coarse_mean_7680(h_pad)
            c_sz = G1.PAD_WIN // G1.COARSE_FACTOR
            sea_c = sea_pad.reshape(c_sz, G1.COARSE_FACTOR, c_sz, G1.COARSE_FACTOR).mean(axis=(1, 3)).astype(np.float32)
            sl = slice(G1.PAD_MARGIN, G1.PAD_MARGIN + G1.WIN)
            arrays[f"w_{name}_h"] = h_pad[sl, sl].astype(np.float32)
            arrays[f"w_{name}_sea"] = sea_pad[sl, sl].astype(np.float32)
            arrays[f"w_{name}_c7680"] = c7.astype(np.float32)
            arrays[f"w_{name}_sea_c"] = sea_c.astype(np.float32)
            meta_list.append({
                "name": name, "block": blk, "lat": lat, "lon": lon,
                "family": fam, "gt60": gt60, "coastal": coastal,
            })

        # Alps 384x384 seam test (448x448 padded -> 56x56 coarse)
        seam_pad = 384 + 2 * G1.PAD_MARGIN  # 448
        sres = G1.sample_laea_960(cds, eds, 46.55, 8.80, n=seam_pad, azimuth_deg=0.0)
        assert sres is not None, "Failed to sample Alps G1 seam window"
        sh, ssea, _, _ = sres
        sc7 = G1.coarse_mean_7680(sh)
        sc_sz = seam_pad // G1.COARSE_FACTOR
        ssea_c = ssea.reshape(sc_sz, G1.COARSE_FACTOR, sc_sz, G1.COARSE_FACTOR).mean(axis=(1, 3)).astype(np.float32)
        sl_s = slice(G1.PAD_MARGIN, G1.PAD_MARGIN + 384)
        arrays["seam_h"] = sh[sl_s, sl_s].astype(np.float32)
        arrays["seam_c7680"] = sc7.astype(np.float32)
        arrays["seam_sea_c"] = ssea_c.astype(np.float32)

    buyers = _make_macro_buyer_maps(c_sz=G1.PAD_WIN // G1.COARSE_FACTOR)
    for bname, (bc7, bsea) in buyers.items():
        arrays[f"{bname}_c7680"] = bc7
        arrays[f"{bname}_sea_c"] = bsea

    arrays["meta_json"] = np.array(json.dumps({"windows": meta_list, "buyers": list(buyers.keys())}))
    np.savez_compressed(out_path, **arrays)
    print(f"Built {out_path} ({out_path.stat().st_size / 1e6:.2f} MB, {len(meta_list)} windows) in {time.time() - t0:.1f}s", flush=True)
    return out_path


def _hillshade_960(h: np.ndarray, dx: float = G1.DX, az_deg: float = 315.0, alt_deg: float = 35.0) -> np.ndarray:
    gy, gx = np.gradient(np.asarray(h, dtype=np.float64), dx)
    az = math.radians(az_deg)
    alt = math.radians(alt_deg)
    lx = math.cos(alt) * math.sin(az)
    ly = math.cos(alt) * math.cos(az)
    lz = math.sin(alt)
    inv = 1.0 / np.sqrt(gx * gx + gy * gy + 1.0)
    hs = (-gx * lx - gy * ly + lz) * inv
    return np.clip(hs, 0.0, 1.0).astype(np.float32)


def _hp_rms_960(h: np.ndarray, sl: slice = slice(16, -16)) -> float:
    a = np.asarray(h, dtype=np.float64)
    hp = a - ndimage.gaussian_filter(a, G1.HP_CELLS, mode="mirror")
    return float(np.std(hp[sl, sl]))


def _flat_stats_960(drawn: np.ndarray, truth: np.ndarray, sea: np.ndarray) -> tuple[float, float, float]:
    """Return (paired_legacy, ownflat_lap_ratio, flat_frac_ratio) on 960 m land."""
    t = np.asarray(truth, dtype=np.float64)
    d = np.asarray(drawn, dtype=np.float64)
    gyt, gxt = np.gradient(t, G1.DX)
    gyd, gxd = np.gradient(d, G1.DX)
    sl_t = np.degrees(np.arctan(np.hypot(gxt, gyt)))
    sl_d = np.degrees(np.arctan(np.hypot(gxd, gyd)))
    land = (sea < 0.25)
    land[:16, :] = False; land[-16:, :] = False; land[:, :16] = False; land[:, -16:] = False
    flat_t = land & (sl_t < 2.0)
    flat_d = land & (sl_d < 2.0)
    n_land = max(int(land.sum()), 1)
    ff_t = float(flat_t.sum() / n_land)
    ff_d = float(flat_d.sum() / n_land)
    ff_ratio = (ff_d / ff_t) if ff_t >= 0.005 else 1.0
    lap_t_all = np.abs(ndimage.laplace(t))
    lap_d_all = np.abs(ndimage.laplace(d))
    paired = float(np.median(lap_d_all[flat_t]) / max(float(np.median(lap_t_all[flat_t])), 0.25)) if flat_t.sum() >= 40 else 1.0
    ownflat = float(np.median(lap_d_all[flat_d]) / max(float(np.median(lap_t_all[flat_t])), 0.25)) if (flat_t.sum() >= 40 and flat_d.sum() >= 40) else 1.0
    return paired, ownflat, ff_ratio


def _window_metrics(drawn: np.ndarray, truth: np.ndarray, c7680: np.ndarray, sea: np.ndarray) -> dict:
    d = np.asarray(drawn, dtype=np.float64)
    t = np.asarray(truth, dtype=np.float64)
    sl = slice(16, -16)

    hp_d = _hp_rms_960(d, sl)
    hp_t = max(_hp_rms_960(t, sl), 1e-4)
    hp_ratio = hp_d / hp_t

    # Finest Nyquist band (1.92-3.84 km @ 960 m)
    b0_d = float(np.std((d - ndimage.gaussian_filter(d, 1.0, mode="mirror"))[sl, sl]))
    b0_t = max(float(np.std((t - ndimage.gaussian_filter(t, 1.0, mode="mirror"))[sl, sl])), 1e-4)
    b0_ratio = b0_d / b0_t

    # Radial FFT finest-band amplitude ratio (2.0-2.9 px, scale-equivalent to G2 psd_048_070)
    a_d = d[sl, sl] - float(d[sl, sl].mean())
    a_t = t[sl, sl] - float(t[sl, sl].mean())
    n_i = a_d.shape[0]
    w1 = np.hanning(n_i)
    win = np.outer(w1, w1)
    Pd = np.abs(np.fft.rfft2(a_d * win)) ** 2
    Pt = np.abs(np.fft.rfft2(a_t * win)) ** 2
    ky = np.fft.fftfreq(n_i, d=1.0)
    kx = np.fft.rfftfreq(n_i, d=1.0)
    k = np.hypot(ky[:, None], kx[None, :])
    m_nyq = (k > 1.0 / 2.92) & (k <= 1.0 / 2.0)
    psd_nyq = float(math.sqrt(max(float(Pd[m_nyq].mean()), 0.0) / max(float(Pt[m_nyq].mean()), 1e-12))) if m_nyq.sum() >= 4 else 1.0

    # Coarse plan mean drift on interior 7.68 km cells
    c_d = G1.coarse_mean_7680(d)
    c_t = c7680[G1.PAD_MARGIN // G1.COARSE_FACTOR: -(G1.PAD_MARGIN // G1.COARSE_FACTOR),
                G1.PAD_MARGIN // G1.COARSE_FACTOR: -(G1.PAD_MARGIN // G1.COARSE_FACTOR)]
    drift_m = float(np.sqrt(np.mean((c_d[2:-2, 2:-2] - c_t[2:-2, 2:-2]) ** 2)))

    # Hillshade correlation
    hs_d = _hillshade_960(d, dx=G1.DX)[sl, sl]
    hs_t = _hillshade_960(t, dx=G1.DX)[sl, sl]
    hs_corr = float(np.corrcoef(hs_d.ravel(), hs_t.ravel())[0, 1]) if hs_t.std() > 1e-6 else 1.0

    # Structure-tensor coherence (anisotropic continuous ridges vs isotropic crumbs) & Hessian crease sharpness
    land_in = (sea[sl, sl] < 0.25)
    if land_in.sum() >= 100:
        coh_d = float(np.mean(EX2._coherence_map(d)[sl, sl][land_in]))
        coh_t = float(np.mean(EX2._coherence_map(t)[sl, sl][land_in]))
        hess_d = EX2._hessian_p95(d, sea)
        hess_t = max(EX2._hessian_p95(t, sea), 1e-4)
        hess_ratio = float(hess_d / hess_t)
    else:
        coh_d, coh_t, hess_ratio = 0.5, 0.5, 1.0

    # Connected ridge continuity (>= 16 px = 15.4 km @ 960 m)
    rdg_d = EX2._ridge_continuity_ge4km_pct(d, sea)
    rdg_t = EX2._ridge_continuity_ge4km_pct(t, sea)

    # Soft sink hydrology on 960 m grid
    fp = np.ones((3, 3), dtype=bool); fp[1, 1] = False
    nb8_d = ndimage.minimum_filter(d, footprint=fp, mode="nearest")
    nb8_t = ndimage.minimum_filter(t, footprint=fp, mode="nearest")
    land = (sea < 0.25)
    land[:12, :] = False; land[-12:, :] = False; land[:, :12] = False; land[:, -12:] = False
    if land.any():
        ss_d = float(np.mean(np.maximum(nb8_d - d, 0.0)[land]))
        ss_t = float(np.mean(np.maximum(nb8_t - t, 0.0)[land]))
    else:
        ss_d, ss_t = 0.0, 0.0

    flat_lap, ownflat_lap, flat_frac_r = _flat_stats_960(d, t, sea)
    return {
        "hp_ratio": round(hp_ratio, 4),
        "b0_ratio": round(b0_ratio, 4),
        "psd_nyq": round(psd_nyq, 4),
        "hess_p95_ratio": round(hess_ratio, 4),
        "coh_d": round(coh_d, 4),
        "coh_t": round(coh_t, 4),
        "rdg_d": round(rdg_d, 1),
        "rdg_t": round(rdg_t, 1),
        "drift_m": round(drift_m, 2),
        "hs_corr": round(hs_corr, 4),
        "flat_lap": round(flat_lap, 4),
        "ownflat_lap_ratio": round(ownflat_lap, 4),
        "flat_frac_ratio": round(flat_frac_r, 4),
        "ssink_d": round(ss_d, 4),
        "ssink_t": round(ss_t, 4),
    }


def _agg_group(recs: list[dict]) -> dict:
    if not recs:
        return {}
    hps = [r["hp_ratio"] for r in recs]
    b0s = [r["b0_ratio"] for r in recs]
    return {
        "hp_ratio_med": round(float(np.median(hps)), 4),
        "hp_within_20": f"{sum(0.8 <= x <= 1.2 for x in hps)}/{len(hps)}",
        "b0_ratio_med": round(float(np.median(b0s)), 4),
        "psd_nyq_med": round(float(np.median([r["psd_nyq"] for r in recs])), 4),
        "hess_p95_med": round(float(np.median([r["hess_p95_ratio"] for r in recs])), 4),
        "coherence_med": [round(float(np.median([r["coh_d"] for r in recs])), 4),
                          round(float(np.median([r["coh_t"] for r in recs])), 4)],
        "rdg_cont_pct": [round(float(np.median([r["rdg_d"] for r in recs])), 1),
                         round(float(np.median([r["rdg_t"] for r in recs])), 1)],
        "drift_m_med": round(float(np.median([r["drift_m"] for r in recs])), 2),
        "hs_corr_med": round(float(np.median([r["hs_corr"] for r in recs])), 4),
        "flat_lap_med": round(float(np.median([r["flat_lap"] for r in recs])), 4),
        "ownflat_lap_ratio_med": round(float(np.median([r["ownflat_lap_ratio"] for r in recs])), 4),
        "flat_frac_ratio_med": round(float(np.median([r["flat_frac_ratio"] for r in recs])), 4),
        "ssink_med": [round(float(np.median([r["ssink_d"] for r in recs])), 4),
                      round(float(np.median([r["ssink_t"] for r in recs])), 4)],
    }


def g1_composite_score(rep: dict) -> float:
    """Ruthless lower-is-better composite score for G1 AG sweep & 1-step distillation selection."""
    b = rep.get("below_60") or {}
    a = rep.get("above_60") or {}
    sk = rep.get("sketch_probe") or {}
    seam = rep.get("seam") or {}
    hp_err = abs(float(b.get("hp_ratio_med", 0.5)) - 1.0)
    b0_err = abs(float(b.get("b0_ratio_med", 0.5)) - 1.0)
    psd_err = abs(float(b.get("psd_nyq_med", 0.5)) - 1.0)
    hess_err = abs(float(b.get("hess_p95_med", 0.5)) - 1.0)
    coh = b.get("coherence_med", [0.4, 0.55])
    coh_err = abs(float(coh[0]) - float(coh[1])) * 4.0
    hp60_err = abs(float(a.get("hp_ratio_med", 0.5)) - 1.0)
    ownflat_r = float(b.get("ownflat_lap_ratio_med", 1.0))
    ffrac_r = float(b.get("flat_frac_ratio_med", 1.0))
    flat_err = abs(ownflat_r - 1.0) + 0.5 * abs(ffrac_r - 1.0)
    drift_pen = max(0.0, float(b.get("drift_m_med", 50.0)) - 35.0) / 50.0
    ss = b.get("ssink_med", [2.0, 0.5])
    ss_pen = max(0.0, float(ss[0]) - max(float(ss[1]) * 1.25, 0.12)) / 0.25
    sk_err = abs(float(sk.get("hp_ratio_med", 0.5)) - 1.0) if sk else 0.0
    seam_val = float(seam.get("seam_shifted_ratio", seam.get("seam_ratio", 1.0))) if seam else 1.0
    rho_f = float(seam.get("rho_feather_s25", 1.0)) if seam else 1.0
    seam_pen = abs(seam_val - 1.0) + max(0.0, 0.985 - rho_f) * 10.0
    return round(
        3.0 * hp_err + 2.5 * b0_err + 2.5 * psd_err + 2.0 * hess_err + 1.5 * coh_err
        + 1.5 * hp60_err + 1.2 * flat_err + 1.0 * drift_pen + 1.5 * ss_pen + 1.5 * sk_err + 1.5 * seam_pen,
        5,
    )


@torch.no_grad()
def evaluate_g1(
    net: torch.nn.Module,
    dev: torch.device,
    fixture_path: Path = FIX_PATH,
    scale_meta: dict | None = None,
    *,
    steps: int = 20,
    guide: float = 1.0,
    guide_net: torch.nn.Module | None = None,
    apg_eta: float = 1.0,
    amp: bool = True,
    sheet_path: Path | None = None,
) -> tuple[dict, dict[str, np.ndarray], dict[str, np.ndarray]]:
    t0 = time.time()
    fx = np.load(fixture_path, allow_pickle=False)
    meta = json.loads(str(fx["meta_json"]))
    windows = meta["windows"]

    vis: dict[str, np.ndarray] = {}
    bvis: dict[str, np.ndarray] = {}
    b60, a60, coast = [], [], []

    for wi, w in enumerate(windows):
        name = w["name"]
        h_true = fx[f"w_{name}_h"]
        sea = fx[f"w_{name}_sea"]
        c7 = fx[f"w_{name}_c7680"]
        sea_c = fx[f"w_{name}_sea_c"]
        drawn = N1.synthesize_g1_tiled(
            net, c7, dev, sea_pad=sea_c, scale_meta=scale_meta,
            family=w["family"], family_keep=True, seed=2000 + wi,
            steps=steps, guide=guide, guide_net=guide_net, apg_eta=apg_eta, amp=amp,
        )
        vis[name] = drawn
        m = _window_metrics(drawn, h_true, c7, sea)
        if w["gt60"]:
            a60.append(m)
        else:
            b60.append(m)
        if w["coastal"]:
            coast.append(m)

    # Seam & order invariance on 384x384 Alps
    sc7, ssea_c = fx["seam_c7680"], fx["seam_sea_c"]
    s_fwd = N1.synthesize_g1_tiled(
        net, sc7, dev, sea_pad=ssea_c, scale_meta=scale_meta, family="glacial",
        seed=5001, steps=steps, guide=guide, guide_net=guide_net, apg_eta=apg_eta, amp=amp,
    )
    coords_rev = [(128, 128), (128, 0), (0, 128), (0, 0)]
    s_rev = N1.synthesize_g1_tiled(
        net, sc7, dev, sea_pad=ssea_c, scale_meta=scale_meta, family="glacial",
        seed=5001, steps=steps, guide=guide, guide_net=guide_net, apg_eta=apg_eta, amp=amp,
        tile_order=coords_rev,
    )
    order_err = float(np.abs(s_fwd - s_rev).max())
    dy_s = np.abs(np.diff(s_fwd, axis=0))
    seam_band = dy_s[120:136, :].mean()
    ref_band = 0.5 * (dy_s[80:110, :].mean() + dy_s[146:176, :].mean())
    seam_ratio = float(seam_band / max(ref_band, 1e-6))
    # Self-normalising shifted-lattice seam probe (neutral=1.000) + overlap correlation rho
    sk_sp, sc_sp, csp_sp = N1.prepare_canvas_cond_g1(sc7, sea_pad=ssea_c, scale_meta=scale_meta, sketch_s=0.0)
    fam_gl = G1.FAMILIES.index("glacial")
    cv_gl = torch.from_numpy(G.build_cond_vec_np(fam_idx=fam_gl, family_keep=True, amount=0.0, amount_keep=False))[None].to(dev)
    pm = G1.PAD_MARGIN
    def _draw_g1_tile(r0, c0):
        pr0, pc0 = r0 + pm, c0 + pm
        csp_t = torch.from_numpy(csp_sp[:, pr0:pr0 + G1.WIN, pc0:pc0 + G1.WIN])[None].to(dev)
        z_t = torch.from_numpy(G.world_noise(5001, r0, c0, G1.WIN, G1.WIN, G1.OUT_CH))[None].to(dev)
        y = N1.N.sample_g2(net, csp_t, cv_gl, steps=steps, noise=z_t, guide=guide, guide_net=guide_net, apg_eta=apg_eta, amp=amp)
        return G1.decode_target_np(y[0].cpu().numpy(), sk_sp[pr0:pr0 + G1.WIN, pc0:pc0 + G1.WIN], sc_sp[pr0:pr0 + G1.WIN, pc0:pc0 + G1.WIN], scale_meta)
    tb = _draw_g1_tile(64, 64)
    a_sub = np.asarray(s_fwd[120:264, 120:264], dtype=np.float64)
    b_sub = np.asarray(tb[56:200, 56:200], dtype=np.float64)
    dy_a, dx_a = np.abs(np.diff(a_sub, axis=0)), np.abs(np.diff(a_sub, axis=1))
    dy_b, dx_b = np.abs(np.diff(b_sub, axis=0)), np.abs(np.diff(b_sub, axis=1))
    seam_shifted_ratio = float((0.5 * (dy_a[63:80, 16:-16].mean() + dx_a[16:-16, 63:80].mean())) / max(0.5 * (dy_b[63:80, 16:-16].mean() + dx_b[16:-16, 63:80].mean()), 1e-6))
    t00, t10, t01 = _draw_g1_tile(0, 0), _draw_g1_tile(128, 0), _draw_g1_tile(0, 128)
    def _hp25(arr):
        return arr - ndimage.gaussian_filter(arr, 2.5, mode="mirror")
    def _corr2(u, v):
        u = u - u.mean(); v = v - v.mean()
        return float((u * v).sum() / math.sqrt(max(float((u * u).sum() * (v * v).sum()), 1e-18)))
    h00, h10, h01 = _hp25(t00), _hp25(t10), _hp25(t01)
    rho_feather = 0.5 * (_corr2(h00[184:200, 56:200], h10[56:72, 56:200]) + _corr2(h00[56:200, 184:200], h01[56:200, 56:72]))

    # Buyer-sketch robustness probe (6 diverse windows degraded with Azgaar Voronoi & blockout at sketch_s=0.65)
    rng_sk = np.random.default_rng(777)
    sk_recs = []
    probe_names = ["co_grand_canyon", "alps_bernese", "him_everest", "karst_guilin", "sahara_tassili", "norway_sognefjord"]
    for pi, pname in enumerate(probe_names):
        w = next(x for x in windows if x["name"] == pname)
        c_deg = G1.degrade_coarse_7680(fx[f"w_{pname}_c7680"], fx[f"w_{pname}_sea_c"], 0.65, rng_sk,
                                       mode=("voronoi" if pi % 2 == 0 else "blockout"))
        d_sk = N1.synthesize_g1_tiled(
            net, c_deg, dev, sea_pad=fx[f"w_{pname}_sea_c"], scale_meta=scale_meta,
            family=w["family"], sketch_s=0.65, keep_dr=0.0, seed=3000 + pi,
            steps=steps, guide=guide, guide_net=guide_net, apg_eta=apg_eta, amp=amp,
        )
        sk_recs.append(_window_metrics(d_sk, fx[f"w_{pname}_h"], fx[f"w_{pname}_c7680"], fx[f"w_{pname}_sea"]))

    # Spatially-varying amount_map probe (left half = -0.75, right half = +0.75 on co_grand_canyon)
    amap_lr = np.zeros((G1.PAD_WIN, G1.PAD_WIN), dtype=np.float32)
    amap_lr[:, :G1.PAD_WIN // 2] = -0.75
    amap_lr[:, G1.PAD_WIN // 2:] = +0.75
    amap_lr = ndimage.gaussian_filter(amap_lr, 8.0)
    d_amap = N1.synthesize_g1_tiled(
        net, fx["w_co_grand_canyon_c7680"], dev, sea_pad=fx["w_co_grand_canyon_sea_c"],
        scale_meta=scale_meta, family="canyon", amount_map_pad=amap_lr, keep_amap=1.0,
        seed=4001, steps=steps, guide=guide, guide_net=guide_net, apg_eta=apg_eta, amp=amp,
    )
    hp_l = _hp_rms_960(d_amap[:, :128], sl=slice(16, -16))
    hp_r = _hp_rms_960(d_amap[:, 128:], sl=slice(16, -16))

    # 4 macro buyer maps (sketch_s=0.75, drain dropped)
    for bi, bname in enumerate(meta["buyers"]):
        bc7, bsea = fx[f"{bname}_c7680"], fx[f"{bname}_sea_c"]
        bvis[bname] = N1.synthesize_g1_tiled(
            net, bc7, dev, sea_pad=bsea, scale_meta=scale_meta, family="glacial", family_keep=False,
            sketch_s=0.75, keep_dr=0.0, seed=6000 + bi,
            steps=steps, guide=guide, guide_net=guide_net, apg_eta=apg_eta, amp=amp,
        )

    rep = {
        "elapsed_s": round(time.time() - t0, 1),
        "below_60": _agg_group(b60),
        "above_60": _agg_group(a60),
        "coastal": _agg_group(coast),
        "sketch_probe": _agg_group(sk_recs),
        "amount_map_probe": {"hp_left_neg075": round(hp_l, 2), "hp_right_pos075": round(hp_r, 2), "ratio_r_over_l": round(hp_r / max(hp_l, 1e-4), 3)},
        "seam": {
            "seam_ratio": round(seam_ratio, 4),
            "seam_shifted_ratio": round(seam_shifted_ratio, 4),
            "rho_feather_s25": round(rho_feather, 4),
            "order_error_max_m": order_err,
        },
    }
    rep["score"] = g1_composite_score(rep)
    if sheet_path is not None:
        render_g1_sheet(fx, vis, bvis, sheet_path, title=f"G1 steps={steps} g={guide} score={rep['score']}")
    return rep, vis, bvis


def _render_hillshade_tile(h: np.ndarray, dx: float = G1.DX, size: int = 256) -> Image.Image:
    hs = _hillshade_960(h, dx=dx)
    # Subtle hypsometric tint (deep sea blue -> coastal -> tan -> alpine snow)
    a = np.asarray(h, dtype=np.float32)
    sea = a < 0.0
    rgb = np.zeros((*a.shape, 3), dtype=np.float32)
    # Land ramp
    t = np.clip(a / 3500.0, 0.0, 1.0)
    r = 0.42 + 0.46 * t
    g = 0.50 + 0.34 * t - 0.14 * np.clip((t - 0.5) * 2.0, 0.0, 1.0)
    b = 0.36 + 0.44 * np.clip((t - 0.4) * 1.6, 0.0, 1.0)
    rgb[..., 0] = np.where(sea, 0.16, r) * (0.30 + 0.70 * hs)
    rgb[..., 1] = np.where(sea, 0.30, g) * (0.30 + 0.70 * hs)
    rgb[..., 2] = np.where(sea, 0.48, b) * (0.30 + 0.70 * hs)
    u8 = np.clip(rgb * 255.0, 0, 255).astype(np.uint8)
    im = Image.fromarray(u8, mode="RGB")
    if im.size != (size, size):
        im = im.resize((size, size), Image.Resampling.BILINEAR)
    return im


def _render_gray_zoom(h: np.ndarray, dx: float = G1.DX, crop: int = 128, size: int = 224) -> Image.Image:
    """Unforgiving 1:1 raw grayscale hillshade center crop (zero tint, 2.5x vertical exag to expose fine defects)."""
    H, W = h.shape
    r0, c0 = (H - crop) // 2, (W - crop) // 2
    sub = np.asarray(h[r0:r0 + crop, c0:c0 + crop], dtype=np.float64)
    hs = _hillshade_960(sub * 2.5, dx=dx, az_deg=315.0, alt_deg=30.0)
    u8 = np.clip(hs * 255.0, 0, 255).astype(np.uint8)
    im = Image.fromarray(np.stack([u8, u8, u8], axis=-1), mode="RGB")
    return im.resize((size, size), Image.Resampling.NEAREST)


def render_g1_sheet(fx, vis: dict[str, np.ndarray], bvis: dict[str, np.ndarray], out_path: Path, title: str = ""):
    picks = ["co_grand_canyon", "alps_bernese", "him_everest", "karst_guilin", "sahara_tassili", "norway_sognefjord"]
    buyers = ["buyer_blockout", "buyer_noise", "buyer_azgaar", "buyer_sketch"]
    tile = 224
    pad = 10
    hdr = 34
    cols = max(len(picks), len(buyers))
    # Rows: 0=7.68km input, 1=G1 Drawn, 2=Truth 960m, 3=G1 2x Gray Zoom, 4=Truth 2x Gray Zoom, 5=Buyer In, 6=Buyer G1
    W = cols * (tile + pad) + pad
    H = hdr + 7 * (tile + pad + 18) + pad
    canvas = Image.new("RGB", (W, H), (22, 24, 28))
    dr = ImageDraw.Draw(canvas)
    dr.text((pad, 8), title, fill=(235, 240, 245))

    def _paste(row: int, col: int, h_arr: np.ndarray, label: str, gray_zoom: bool = False):
        x = pad + col * (tile + pad)
        y = hdr + row * (tile + pad + 18)
        im = _render_gray_zoom(h_arr, size=tile) if gray_zoom else _render_hillshade_tile(h_arr, size=tile)
        canvas.paste(im, (x, y + 16))
        dr.text((x + 2, y), label, fill=(210, 220, 230))

    sl = slice(G1.PAD_MARGIN, G1.PAD_MARGIN + G1.WIN)
    for ci, name in enumerate(picks):
        sk = G1.up_plan_np(fx[f"w_{name}_c7680"])[sl, sl]
        _paste(0, ci, sk, f"IN {name[:16]}")
        _paste(1, ci, vis[name], f"G1 {name[:16]}")
        _paste(2, ci, fx[f"w_{name}_h"], f"TRUTH {name[:13]}")
        _paste(3, ci, vis[name], f"ZOOM G1 {name[:12]}", gray_zoom=True)
        _paste(4, ci, fx[f"w_{name}_h"], f"ZOOM TRUTH {name[:10]}", gray_zoom=True)

    for ci, bname in enumerate(buyers):
        if bname in bvis:
            sk = G1.up_plan_np(fx[f"{bname}_c7680"])[sl, sl]
            _paste(5, ci, sk, f"IN {bname}")
            _paste(6, ci, bvis[bname], f"G1 {bname}")

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, quality=92)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build-fixture", action="store_true")
    ap.add_argument("--cop-path", default=str(G1.COP960_DEFAULT))
    ap.add_argument("--etopo-path", default=str(G1.ETOPO60_DEFAULT))
    ap.add_argument("--fixture", default=str(FIX_PATH))
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--steps", type=int, default=1)
    ap.add_argument("--sheet", default="")
    a = ap.parse_args()
    if a.build_fixture:
        build_fixture(Path(a.fixture), Path(a.cop_path), Path(a.etopo_path))
        return
    if a.ckpt:
        dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
        net, info = N1.load_g1_from_ckpt(a.ckpt, dev)
        sc = N1.extract_scale_meta(info["meta"])
        rep, _, _ = evaluate_g1(net, dev, Path(a.fixture), sc, steps=a.steps, sheet_path=(Path(a.sheet) if a.sheet else None))
        print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
