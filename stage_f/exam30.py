#!/usr/bin/env python3
"""Stage D Exam (`exam30.py`) for unified 240 m -> 30 m (`lv30-v2`) models.

Evaluates any 240 m -> 30 m model directly at 1-step (and multi-step teacher) on a strictly disjoint held-out fixture
(`exam30_windows.npz`):
  - Bare-earth 30 m lidar windows (held-trial/held >= 256x256 + held Odle-Seceda Dolomites massif)
  - Held-out global bare Copernicus windows (Grand Canyon, Zion, Yosemite, Cascades, Guilin, Ninh Binh,
    Sognefjord coast/fjord, Alps, Everest, Sahara)
  - 2x2 overlapping Grand Canyon region (448x448 @ 30 m, stride=192, tent(256)) for exact live runtime seam_probe!

Reports:
  - amount: median relief ratio under 240 m, windows_within_20%, patch log-slope (smoothest vs roughest quarter)
  - flats: <5 deg flat roughness ratio (target 0.95-1.05)
  - steep: >35 deg & >45 deg slope shares vs real bare-earth 30 m lidar
  - cliffs: pieces_per_km2, pct_in_runs_over_1km on held-out Grand Canyon / steep lidar
  - bands: radial power ratios across 60-120 m, 120-240 m, 240-480 m, 480-960 m
  - look: Patch KID against real bare-earth 30 m lidar
  - source_probe: is_lidar=0 vs is_lidar=1 on non-lidar sites (Guilin, Everest, Alps, Sahara)
  - dial_probe: amount_mask=0 vs dial in (-0.5, 0.0, +0.5, +1.0) on Canyons + Guilin tower karst
  - soft_skel_probe: blur_s=0.0 vs 0.45
  - seam_probe: exact live stride=192 + tent(256) boundary step ratio vs interior

    build/td-venv/bin/python runtime/tdrt/tools/train/exam30.py --build-fixture
    build/td-venv/bin/python runtime/tdrt/tools/train/exam30.py --baseline-land30
"""
import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

import hybrid_hydro as HH  # noqa: E402
import hygiene as HYG  # noqa: E402
import lv30_inputs as I  # noqa: E402
import lv30_data as LD  # noqa: E402
import lv30_mosaic as M  # noqa: E402
import level_net as LN  # noqa: E402

FIX = HYG.resolve_fixture("exam30_windows.npz", HERE)
HELD_PTS = HERE / "exam30_held_pts.json"
DX = I.DX


# ---- Terrain quality metrics at 30 m ----

def slope_deg(h):
    gy, gx = np.gradient(np.asarray(h, np.float64), DX)
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def hp240(h):
    """High-pass relief under ~240 m (sigma=4 cells = 120 m)."""
    a = np.asarray(h, np.float64)
    return a - ndimage.gaussian_filter(a, 4.0, mode="reflect")


def band_rms(h):
    """RMS elevation amplitude in four wavelength bands: 60-120, 120-240, 240-480, 480-960 m."""
    a = np.asarray(h, np.float64)
    g1 = ndimage.gaussian_filter(a, 1.0, mode="reflect")
    g2 = ndimage.gaussian_filter(a, 2.0, mode="reflect")
    g4 = ndimage.gaussian_filter(a, 4.0, mode="reflect")
    g8 = ndimage.gaussian_filter(a, 8.0, mode="reflect")
    g16 = ndimage.gaussian_filter(a, 16.0, mode="reflect")
    sl = slice(16, -16)
    return [
        float(np.std((a - g1)[sl, sl])),
        float(np.std((g1 - g2)[sl, sl])),
        float(np.std((g2 - g4)[sl, sl])),
        float(np.std((g4 - g8)[sl, sl])),
        float(np.std((g8 - g16)[sl, sl])),
    ]


def cliffs30(h):
    """Cliff continuity at 30 m (>35 deg faces in 8-connected pieces)."""
    s = slope_deg(h)
    cl, k = ndimage.label(s > 35.0, structure=np.ones((3, 3)))
    area_km2 = (h.shape[0] * DX / 1000.0) * (h.shape[1] * DX / 1000.0)
    flat = slope_deg(ndimage.gaussian_filter(h, 4.0, mode="reflect")) < 5.0
    fr = round(float(hp240(h)[flat].std()), 2) if flat.sum() > 200 else None
    if not k:
        return {"pieces_per_km2": 0.0, "pct_in_runs_over_1km": 0, "over35_pct": round(float((s > 35).mean() * 100), 2),
                "over45_pct": round(float((s > 45).mean() * 100), 2), "flat_roughness_m": fr}
    cnt = ndimage.sum(np.ones_like(h), cl, index=np.arange(1, k + 1))
    length = np.array([max(o[0].stop - o[0].start, o[1].stop - o[1].start) * DX for o in ndimage.find_objects(cl)])
    return {
        "pieces_per_km2": round(float(k / area_km2), 2),
        "pct_in_runs_over_1km": round(float(cnt[length >= 1000.0].sum() / max(cnt.sum(), 1.0) * 100.0), 1),
        "over35_pct": round(float((s > 35).mean() * 100), 2),
        "over45_pct": round(float((s > 45).mean() * 100), 2),
        "flat_roughness_m": fr,
    }


def patch_feats(h):
    """8-dim multi-scale landform feature vector per 32x32 (960 m) patch for unbiased KID."""
    a = np.asarray(h, np.float64)
    g1 = ndimage.gaussian_filter(a, 1.0, mode="reflect")
    g2 = ndimage.gaussian_filter(a, 2.0, mode="reflect")
    g4 = ndimage.gaussian_filter(a, 4.0, mode="reflect")
    g8 = ndimage.gaussian_filter(a, 8.0, mode="reflect")
    b1, b2, b3, b4 = a - g1, g1 - g2, g2 - g4, g4 - g8
    sl = slope_deg(a)
    lap = ndimage.laplace(a)
    feats = []
    P = 32
    for i in range(16, a.shape[0] - 16 - P + 1, P):
        for j in range(16, a.shape[1] - 16 - P + 1, P):
            s = sl[i:i + P, j:j + P]
            lp = lap[i:i + P, j:j + P]
            feats.append([
                math.log(max(float(np.std(b1[i:i + P, j:j + P])), 0.05)),
                math.log(max(float(np.std(b2[i:i + P, j:j + P])), 0.05)),
                math.log(max(float(np.std(b3[i:i + P, j:j + P])), 0.05)),
                math.log(max(float(np.std(b4[i:i + P, j:j + P])), 0.05)),
                float(np.percentile(s, 50)) / 30.0,
                float(np.percentile(s, 90)) / 45.0,
                float((s > 35.0).mean()) * 5.0,
                math.log(max(float(np.percentile(np.abs(lp), 95)), 0.1)),
            ])
    return np.asarray(feats, dtype=np.float64)


def kid_poly(x, y):
    """Unbiased polynomial-kernel MMD^2 (KID) on standardized patch features."""
    if len(x) < 4 or len(y) < 4:
        return 0.0
    mu, sd = y.mean(0), np.maximum(y.std(0), 1e-6)
    x, y = (x - mu) / sd, (y - mu) / sd
    d = x.shape[1]
    kxx = (x @ x.T / d + 1.0) ** 3
    kyy = (y @ y.T / d + 1.0) ** 3
    kxy = (x @ y.T / d + 1.0) ** 3
    m, n = len(x), len(y)
    return float((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (n * (n - 1)) - 2.0 * kxy.mean())


def window_scores(drawn, truth):
    hd, ht = hp240(drawn)[16:-16, 16:-16], hp240(truth)[16:-16, 16:-16]
    am = float(hd.std() / max(ht.std(), 0.05))
    ld = ndimage.laplace(np.asarray(drawn, np.float64))[16:-16, 16:-16]
    lt = ndimage.laplace(np.asarray(truth, np.float64))[16:-16, 16:-16]
    lap_1px = float(np.sqrt(np.mean(ld * ld)) / max(float(np.sqrt(np.mean(lt * lt))), 0.05))
    crest_p98 = float(np.percentile(np.abs(ld), 98) / max(float(np.percentile(np.abs(lt), 98)), 0.05))
    flat = slope_deg(ndimage.gaussian_filter(truth, 4.0, mode="reflect"))[16:-16, 16:-16] < 5.0
    out = {
        "amount": round(am, 3),
        "lap_1px": round(lap_1px, 3),
        "crest_p98": round(crest_p98, 3),
        "bands": [round(a / max(b, 0.05), 3) for a, b in zip(band_rms(drawn), band_rms(truth))],
        "over35_drawn": round(float((slope_deg(drawn)[16:-16, 16:-16] > 35).mean() * 100), 2),
        "over35_truth": round(float((slope_deg(truth)[16:-16, 16:-16] > 35).mean() * 100), 2),
        "over45_drawn": round(float((slope_deg(drawn)[16:-16, 16:-16] > 45).mean() * 100), 2),
        "over45_truth": round(float((slope_deg(truth)[16:-16, 16:-16] > 45).mean() * 100), 2),
    }
    if flat.sum() > 200:
        out["flats"] = round(float(hd[flat].std() / max(ht[flat].std(), 0.05)), 3)
    # 32x32 patch roughness ratios for smoothest vs roughest quarter
    pr = []
    for i in range(0, hd.shape[0] - 32 + 1, 32):
        for j in range(0, hd.shape[1] - 32 + 1, 32):
            td = float(ht[i:i + 32, j:j + 32].std())
            dd = float(hd[i:i + 32, j:j + 32].std())
            if td > 0.25:
                pr.append((td, dd))
    out["_patches"] = pr
    return out


# ---- Model drawer for exam30 (1-step or multi-step EDM/consistency) ----

def _tent_1d(n=I.WIN):
    mid = (n - 1) / 2.0
    k = 1.0 - 1e-3
    return np.array([1.0 - k * min(max(abs(i - mid) / mid, 0.0), 1.0) for i in range(n)], dtype=np.float32)


@torch.no_grad()
def draw_window(net, meta, s240, area240, fam, clim, steps, dev, seed=11,
                blur_s=0.0, is_lidar=1.0, amount_val=None, mid_sigma=1.8, guide=1.0, guide_net=None, amp=False,
                noise_override=None, river_sdf=None, hydro_mode="auto", world_origin_240=(0, 0), hydro_seed=42):
    """Draw one 256x256 @ 30 m window from 64x64 s240 + 64x64 area240 (log10 m^2).
    Supports both classic 8-ch and 11-ch Hybrid Physics-Prior + Vector River-SDF models!"""
    s240_t = torch.from_numpy(np.asarray(s240, np.float32))[None].to(dev)
    if blur_s > 0.0:
        s240_b = I.gauss_t(s240_t, blur_s)
    else:
        s240_b = s240_t
    s_mean = s240_b.mean((-2, -1), keepdim=True)
    skel512 = I.up240_t(s240_b - s_mean)
    hp512 = skel512 - I.gauss_t(skel512, meta["hp_cells"])
    sc512 = meta["a0"] * torch.sqrt(I.gauss_t(hp512 ** 2, meta["band_cells"]).clamp(min=meta["s_floor"] ** 2)) ** meta["beta"]

    sl = slice(I.I0, I.I0 + I.WIN)
    skel_w = skel512[:, sl, sl]
    hp_w = hp512[:, sl, sl]
    sc_w = sc512[:, sl, sl]

    # Full-grid 64x64 -> 512x512 bilinear drain cropped to [128:384] (B6 exact match to C++)
    ar_t = torch.from_numpy(np.asarray(area240, np.float32))[None, None].to(dev)
    dr512 = F.interpolate(ar_t, size=(I.PAD30, I.PAD30), mode="bilinear", align_corners=False)[:, 0] / 10.0
    dr_w = dr512[:, sl, sl]

    ones = torch.ones_like(skel_w)
    blur_map = torch.zeros_like(skel_w)  # zeroed (matches lv30_train.py; zero blur_s oracle leak!)
    wc_w = I.water_coast_mask_t(s240_b)

    skel_div = float(meta.get("skel_div", I.SKEL_DIV))
    hp_div = float(meta.get("hp_div", I.HP_DIV))
    skel0 = (skel_w - skel_w.mean((-2, -1), keepdim=True)) / skel_div
    hp_norm = (hp_w[0] / hp_div).clamp(-30.0, 30.0)
    lsc_norm = (torch.log(sc_w[0].clamp(min=1e-6)) / 3.0).clamp(-4.0, 4.0)

    sp_list = [skel0[0], hp_norm, lsc_norm, dr_w[0], ones[0], blur_map[0], wc_w[0]]
    if meta.get("mesa_env", False) or (int(meta.get("spatial_in", 8)) == 10 and not meta.get("hybrid_hydro", False)):
        cap_d, flr_d = I.morph_envelope_t(s240_b - s_mean, skel_w, hp_div=hp_div)
        sp_list.extend([cap_d[0], flr_d[0]])
    elif meta.get("hybrid_hydro", False) or int(meta.get("spatial_in", 8)) >= 11:
        s240_b_np = s240_b[0].detach().cpu().numpy()
        h_phys, phys_res, _ = HH.compute_physics_prior_res_30(
            s240_b_np, family=fam, world_origin_240=world_origin_240, seed=hydro_seed,
            prior_mode="v1",
        )
        phys_res_t = torch.from_numpy(phys_res).to(dev)
        phys_norm = (phys_res_t / (sc_w[0] * float(meta["y_scale"]))).clamp(-6.0, 6.0)
        if river_sdf is not None:
            rsdf_t = torch.from_numpy(np.asarray(river_sdf, np.float32)).to(dev).clamp(0.0, 1.0)
            htold_t = ones[0]
        elif hydro_mode == "auto":
            rsdf_np = HH.extract_river_sdf_from_dem(h_phys, acc_thresh=110.0, width_px=2.0)
            rsdf_t = torch.from_numpy(rsdf_np).to(dev)
            htold_t = ones[0]
        else:
            rsdf_t = torch.zeros_like(skel_w[0])
            htold_t = torch.zeros_like(skel_w[0])
        sp_list.extend([phys_norm, rsdf_t, htold_t])

    cond_sp = torch.stack(sp_list, 0)[None]
    fam_idx = I.FAMILIES.index(fam) if fam in I.FAMILIES else -1
    cv = torch.from_numpy(I.build_cond_vec_np(
        amount=(amount_val or 0.0), amount_told=(amount_val is not None),
        clim_row=clim, climate_keep=True,
        fam_idx=fam_idx, family_keep=(fam_idx >= 0),
        is_lidar=float(is_lidar), lidar_keep=True,
    ))[None].to(dev)

    if noise_override is not None:
        z = torch.from_numpy(np.asarray(noise_override, np.float32))[None, None].to(dev)
    else:
        z = torch.randn((1, 1, I.WIN, I.WIN), generator=torch.Generator().manual_seed(seed)).to(dev)

    if steps == 1:
        smax = torch.full((1,), LN.SMAX, device=dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type in ("cuda", "cpu")):
            y = LN.denoise(net, z * LN.SMAX, smax, cond_sp, cv).float()[:, 0]
    elif steps == 2 and meta.get("distilled"):
        ms = float(mid_sigma)
        smax = torch.full((1,), LN.SMAX, device=dev)
        smid = torch.full((1,), ms, device=dev)
        z2 = torch.randn((1, 1, I.WIN, I.WIN), generator=torch.Generator().manual_seed(seed + 100003)).to(dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type in ("cuda", "cpu")):
            x0 = LN.denoise(net, z * LN.SMAX, smax, cond_sp, cv).float()
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type in ("cuda", "cpu") and ms >= 0.25):
            y = LN.denoise(net, x0 + z2 * ms, smid, cond_sp, cv).float()[:, 0]
    else:
        y = LN.sample(net, cond_sp, cv, steps, seed, noise=z, guide=guide, guide_net=guide_net, amp=amp)[:, 0]

    ground = (skel_w[0] + s_mean[0, 0, 0] + y[0] * sc_w[0] * meta["y_scale"]).cpu().double().numpy()
    return ground


def run_seam_probe(net, meta, seam_s240, seam_fam, seam_clim, steps, dev, seed=11, guide=1.0, guide_net=None, amp=False, mid_sigma=1.8, hydro_mode="auto"):
    """H5 Fix: Exact live runtime seam test: 2x2 windows on stride=192 (448x448 @ 30 m) blended with tent(256),
    each window running its OWN tile_mean and independent 64x64 D8 drainage, sharing one global noise field."""
    # seam_s240 is 88x88 @ 240 m (covers 448/8 + 2*16 = 56 + 32 = 88 coarse cells!)
    S = 192
    OUT_N = I.WIN + S  # 448
    t1 = _tent_1d(I.WIN)
    t2 = t1[:, None] * t1[None, :]
    g_noise = np.random.default_rng(seed).standard_normal((OUT_N, OUT_N)).astype(np.float32)
    acc = np.zeros((OUT_N, OUT_N), dtype=np.float64)
    wsum = np.zeros((OUT_N, OUT_N), dtype=np.float64)
    for wi in (0, 1):
        for wj in (0, 1):
            c0_i, c0_j = wi * (S // I.C), wj * (S // I.C)   # 0 or 24 coarse cells
            sub_s240 = seam_s240[c0_i:c0_i + I.BOX240, c0_j:c0_j + I.BOX240]
            sub_area = np.log10(I.area240_m2(sub_s240)).astype(np.float16)
            sub_z = g_noise[wi * S:wi * S + I.WIN, wj * S:wj * S + I.WIN]
            g = draw_window(net, meta, sub_s240, sub_area, seam_fam, seam_clim, steps, dev,
                            seed=seed, is_lidar=1.0, mid_sigma=mid_sigma, guide=guide, guide_net=guide_net, amp=amp,
                            noise_override=sub_z, hydro_mode=hydro_mode, world_origin_240=(c0_j, c0_i), hydro_seed=seed)
            acc[wi * S:wi * S + I.WIN, wj * S:wj * S + I.WIN] += g * t2
            wsum[wi * S:wi * S + I.WIN, wj * S:wj * S + I.WIN] += t2
    blended = acc / np.maximum(wsum, 1e-12)
    # Measure RMS first-difference right at the tent seam edges (rows/cols 192 and 256) vs interior
    dy = np.abs(np.diff(blended, axis=0))
    dx = np.abs(np.diff(blended, axis=1))
    seam_idx = [191, 192, 255, 256]
    seam_step = float(np.mean([dy[r, 32:-32].mean() for r in seam_idx] + [dx[32:-32, c].mean() for c in seam_idx]))
    int_step = float(0.5 * (dy[64:-64, 64:-64].mean() + dx[64:-64, 64:-64].mean()))
    return {"seam_step_m": round(seam_step, 3), "interior_step_m": round(int_step, 3),
            "seam_ratio": round(seam_step / max(int_step, 1e-6), 3)}


def evaluate(net, meta, dev, steps=1, quick=False, guide=1.0, guide_net=None, amp=False, mid_sigma=None, hydro_mode="auto"):
    """Run full exam30 evaluation + source_probe + dial_probe + soft_skel_probe + seam_probe."""
    ms = float(meta.get("mid_sigma", 1.8) if mid_sigma is None else mid_sigma)
    z = np.load(FIX, allow_pickle=True)
    items = json.loads(str(z["meta"].item()))
    sel_lid = [it for it in items if it["is_lidar"] == 1]
    sel_cop = [it for it in items if it["is_lidar"] == 0]
    if quick:
        sel_lid = sel_lid[:6]
        sel_cop = sel_cop[:4]

    lid_scores, drawn_feats, truth_feats, all_patches = [], [], [], []
    drawn_map = {}
    for it in sel_lid:
        k = it["idx"]
        s240, ar, truth = z[f"s240_{k}"], z[f"area_{k}"], z[f"g30_{k}"].astype(np.float64)
        g = draw_window(net, meta, s240, ar, it["family"], it["climate"], steps, dev, is_lidar=1.0,
                        mid_sigma=ms, guide=guide, guide_net=guide_net, amp=amp, hydro_mode=hydro_mode)
        drawn_map[it["name"]] = g.astype(np.float32)
        ws = window_scores(g, truth)
        all_patches.extend(ws.pop("_patches"))
        lid_scores.append(dict(name=it["name"], family=it["family"], **ws))
        drawn_feats.append(patch_feats(g))
        truth_feats.append(patch_feats(truth))

    ams = [w["amount"] for w in lid_scores]
    fls = [w["flats"] for w in lid_scores if "flats" in w]
    bands_med = [round(float(np.median([w["bands"][b] for w in lid_scores])), 3) for b in range(5)]
    kid = round(kid_poly(np.vstack(drawn_feats), np.vstack(truth_feats)), 5) if drawn_feats else 0.0

    # Smoothest vs roughest quarter across patches
    all_patches.sort(key=lambda p: p[0])
    q = max(1, len(all_patches) // 4)
    smooth_q = round(float(np.median([d / t for t, d in all_patches[:q]])), 3) if all_patches else 0.0
    rough_q = round(float(np.median([d / t for t, d in all_patches[-q:]])), 3) if all_patches else 0.0
    if len(all_patches) > 8:
        lt = np.log([p[0] for p in all_patches])
        ld = np.log([max(p[1], 1e-3) for p in all_patches])
        p_slope = round(float(np.polyfit(lt, ld, 1)[0]), 3)
    else:
        p_slope = 0.0

    rec = {
        "steps": steps,
        "hydro_mode": hydro_mode,
        "lidar_windows": len(lid_scores),
        "amount_median": round(float(np.median(ams)), 3),
        "lap_1px_median": round(float(np.median([w["lap_1px"] for w in lid_scores])), 3) if lid_scores else None,
        "crest_p98_median": round(float(np.median([w["crest_p98"] for w in lid_scores])), 3) if lid_scores else None,
        "within_20": sum(0.8 <= a <= 1.2 for a in ams),
        "patch_slope": p_slope,
        "smoothest_q": smooth_q,
        "roughest_q": rough_q,
        "flats_median": round(float(np.median(fls)), 3) if fls else None,
        "over35_drawn": round(float(np.median([w["over35_drawn"] for w in lid_scores])), 2),
        "over35_truth": round(float(np.median([w["over35_truth"] for w in lid_scores])), 2),
        "over45_drawn": round(float(np.median([w["over45_drawn"] for w in lid_scores])), 2),
        "over45_truth": round(float(np.median([w["over45_truth"] for w in lid_scores])), 2),
        "bands_median": bands_med,
        "kid": kid,
        "windows": lid_scores,
    }

    # Source probe (H1 kill gate!): is_lidar=0 vs is_lidar=1 on held-out non-lidar global sites (Guilin, Everest, Alps, Sahara)
    src_probe = {}
    for it in sel_cop:
        k = it["idx"]
        s240, ar, truth = z[f"s240_{k}"], z[f"area_{k}"], z[f"g30_{k}"].astype(np.float64)
        g0 = draw_window(net, meta, s240, ar, it["family"], it["climate"], steps, dev, is_lidar=0.0, mid_sigma=ms, guide=guide, guide_net=guide_net, amp=amp, hydro_mode=hydro_mode)
        g1 = draw_window(net, meta, s240, ar, it["family"], it["climate"], steps, dev, is_lidar=1.0, mid_sigma=ms, guide=guide, guide_net=guide_net, amp=amp, hydro_mode=hydro_mode)
        drawn_map[it["name"] + "_lid0"] = g0.astype(np.float32)
        drawn_map[it["name"] + "_lid1"] = g1.astype(np.float32)
        src_probe[it["tag"]] = {
            "cop_over35": round(float((slope_deg(truth)[16:-16, 16:-16] > 35).mean() * 100), 2),
            "lid0_over35": round(float((slope_deg(g0)[16:-16, 16:-16] > 35).mean() * 100), 2),
            "lid1_over35": round(float((slope_deg(g1)[16:-16, 16:-16] > 35).mean() * 100), 2),
            "diff_rms_m": round(float(np.sqrt(np.mean((g1 - g0) ** 2))), 2),
            "lid1_hp_ratio": round(float(hp240(g1)[16:-16, 16:-16].std() / max(hp240(truth)[16:-16, 16:-16].std(), 0.05)), 3),
        }
    rec["source_probe"] = src_probe

    if not quick:
        # Dial probe on first 3 steep windows + Guilin
        dial = {}
        probe_items = sel_lid[:3] + [it for it in sel_cop if "guilin" in it["tag"]][:1]
        for av in (None, -0.5, 0.0, 0.5, 1.0):
            tag = "uncond" if av is None else f"{av:+.1f}"
            ams_d, o35_d = [], []
            for it in probe_items:
                k = it["idx"]
                g = draw_window(net, meta, z[f"s240_{k}"], z[f"area_{k}"], it["family"], it["climate"], steps, dev,
                                is_lidar=1.0, amount_val=av, mid_sigma=ms, guide=guide, guide_net=guide_net, amp=amp, hydro_mode=hydro_mode)
                truth = z[f"g30_{k}"].astype(np.float64)
                ams_d.append(float(hp240(g)[16:-16, 16:-16].std() / max(hp240(truth)[16:-16, 16:-16].std(), 0.05)))
                o35_d.append(float((slope_deg(g)[16:-16, 16:-16] > 35).mean() * 100))
            dial[tag] = {"amount": round(float(np.median(ams_d)), 3), "over35": round(float(np.median(o35_d)), 2)}
        rec["dial_probe"] = dial

        # Soft-skeleton probe (blur_s=0.45 matching fork240)
        soft_ams = []
        for it in sel_lid[:4]:
            k = it["idx"]
            g = draw_window(net, meta, z[f"s240_{k}"], z[f"area_{k}"], it["family"], it["climate"], steps, dev,
                            blur_s=0.45, is_lidar=1.0, mid_sigma=ms, guide=guide, guide_net=guide_net, amp=amp, hydro_mode=hydro_mode)
            truth = z[f"g30_{k}"].astype(np.float64)
            soft_ams.append(float(hp240(g)[16:-16, 16:-16].std() / max(hp240(truth)[16:-16, 16:-16].std(), 0.05)))
        rec["soft_skel_045_amount"] = round(float(np.median(soft_ams)), 3)

        # Exact live runtime seam probe (stride=192 + tent(256) + independent 64x64 D8)
        if "seam_s240" in z.files:
            rec["seam_probe"] = run_seam_probe(net, meta, z["seam_s240"], "canyon", [11.8, 8.1, 311.0],
                                               steps, dev, guide=guide, guide_net=guide_net, amp=amp, mid_sigma=ms, hydro_mode=hydro_mode)

        # Artist river-spline obedience probe for Hybrid Physics x Neural models
        if (meta.get("hybrid_hydro", False) or int(meta.get("spatial_in", 8)) >= 11) and sel_lid:
            it_sp = sel_lid[0]
            k_sp = it_sp["idx"]
            xs_sp = np.linspace(20.0, 236.0, 24, dtype=np.float32)
            ys_sp = (128.0 + 38.0 * np.sin(np.linspace(0.0, 2.0 * math.pi, 24))).astype(np.float32)
            spl_pts = np.stack([xs_sp, ys_sp], axis=1)
            spl_sdf = HH.rasterize_river_splines((I.WIN, I.WIN), [spl_pts], widths_px=2.2)
            g_none = draw_window(net, meta, z[f"s240_{k_sp}"], z[f"area_{k_sp}"], it_sp["family"], it_sp["climate"],
                                 steps, dev, seed=19, is_lidar=1.0, mid_sigma=ms, guide=guide, guide_net=guide_net,
                                 amp=amp, hydro_mode="none")
            g_spl = draw_window(net, meta, z[f"s240_{k_sp}"], z[f"area_{k_sp}"], it_sp["family"], it_sp["climate"],
                                steps, dev, seed=19, is_lidar=1.0, mid_sigma=ms, guide=guide, guide_net=guide_net,
                                amp=amp, river_sdf=spl_sdf)
            diff_sp = g_spl - g_none
            on_m = spl_sdf > 0.70
            off_m = spl_sdf < 0.05
            rec["spline_probe"] = {
                "window": it_sp["name"],
                "on_spline_mean_dh_m": round(float(diff_sp[on_m].mean()), 2),
                "off_spline_rms_dh_m": round(float(np.sqrt(np.mean(diff_sp[off_m] ** 2))), 2),
                "carve_contrast_m": round(float(diff_sp[off_m].mean() - diff_sp[on_m].mean()), 2),
            }
            drawn_map["spline_probe_none"] = g_none.astype(np.float32)
            drawn_map["spline_probe_with"] = g_spl.astype(np.float32)

    return rec, drawn_map


# ---- Fixture builder (strictly disjoint held-out lidar + global Copernicus + 2x2 Grand Canyon seam tile) ----

def build_fixture():
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from rasterio.warp import reproject, transform_bounds

    arrays, metas, held_pts = {}, [], []
    idx = 0

    # 1) Held-out bare-earth 30 m lidar tiles (build/td-train/held-trial/held + Dolomites Odle-Seceda)
    lid_paths = sorted((REPO / "build/td-train/held-trial/held").glob("*.npz"))
    odle = REPO / "build/td-train/pillar-lidar/a7-karst-it-odle-seceda.npz"
    if odle.exists():
        lid_paths.append(odle)
    with rasterio.open(LD.MOSAIC_DEFAULT) as mds:
        for p in lid_paths:
            items, why = LD.pack_lidar_tile(p, mds, allow_held=True, max_grain=0.05)
            if not items:
                continue
            it = items[0]
            m = it["meta"]
            if "-it-" in m["name"]:
                m["family"] = "glacial"  # H6: Dolomites alpine peaks, not tower karst
            s240 = it["s240"].astype(np.float64)
            g30 = I.up240_np(s240)[I.I0:I.I0 + I.WIN, I.I0:I.I0 + I.WIN] + it["res0"].astype(np.float64)
            arrays[f"s240_{idx}"] = s240.astype(np.float32)
            arrays[f"area_{idx}"] = it["area240"].astype(np.float16)
            arrays[f"g30_{idx}"] = g30.astype(np.float32)
            metas.append({"idx": idx, "tag": m["name"], **m})
            held_pts.append({"name": m["name"], "lon": m["lonlat"][0], "lat": m["lonlat"][1]})
            idx += 1

    # 2) Held-out global bare Copernicus tiles (for source_probe, dial_probe, coasts, non-lidar biomes)
    GLOBAL_HELD = [
        ("grandcanyon", "N36_00_W113", "canyon"),
        ("zion",        "N37_00_W114", "canyon"),
        ("yosemite",    "N37_00_W120", "granite_domes"),
        ("cascades",    "N48_00_W122", "glacial"),
        ("guilin",      "N24_00_E110", "karst"),
        ("ninhbinh",    "N20_00_E105", "karst"),
        ("sognefjord",  "N61_00_E006", "fjords"),
        ("alps",        "N45_00_E007", "glacial"),
        ("everest",     "N27_00_E086", "glacial"),
        ("sahara",      "N24_00_E009", "sand_sea"),
    ]
    drain_dir = LD.EARTH30 / "drain"
    for tag, key, fam in GLOBAL_HELD:
        p = LD.EARTH30 / f"Copernicus_DSM_COG_10_{key}_00_DEM.tif"
        if not p.exists():
            print(f"  WARN missing held cop tile: {p.name}")
            continue
        dr = drain_dir / p.name
        items, why = LD.pack_cop_tile((str(p), str(dr) if dr.exists() else "", 3, True))
        if not items:
            print(f"  WARN no window for {tag}: {why}")
            continue
        # Pick the steepest window (or coastal for sognefjord)
        it = max(items, key=lambda x: x["meta"]["stats"]["p90_slope"])
        m = it["meta"]
        m["family"] = fam
        s240 = it["s240"].astype(np.float64)
        g30 = I.up240_np(s240)[I.I0:I.I0 + I.WIN, I.I0:I.I0 + I.WIN] + it["res0"].astype(np.float64)
        arrays[f"s240_{idx}"] = s240.astype(np.float32)
        arrays[f"area_{idx}"] = it["area240"].astype(np.float16)
        arrays[f"g30_{idx}"] = g30.astype(np.float32)
        metas.append({"idx": idx, "tag": tag, **m})
        held_pts.append({"name": tag, "lon": m["lonlat"][0], "lat": m["lonlat"][1]})
        idx += 1

    # 3) 88x88 @ 240 m Grand Canyon box for exact live runtime stride=192 seam_probe
    with rasterio.open(LD.MOSAIC_DEFAULT) as mds:
        from rasterio.warp import transform as rtx
        xs, ys = rtx("EPSG:4326", "EPSG:32612", [-112.10], [36.10])
        arrays["seam_s240"] = M.sample_box_240(mds, "EPSG:32612", xs[0] - 44 * 240.0, ys[0] + 44 * 240.0, 240.0, 88).astype(np.float32)

    HELD_PTS.write_text(json.dumps(held_pts, indent=1) + "\n")
    # Re-verify every single exam point is excluded by I.excluded_region()!
    I._HELD_POINTS = None
    for pt in held_pts:
        assert I.excluded_region(pt["lat"], pt["lon"]), f"Leak check failed for {pt}"

    arrays["meta"] = np.array(json.dumps(metas))
    np.savez_compressed(FIX, **arrays)
    n_lid = sum(m["is_lidar"] == 1 for m in metas)
    n_cop = sum(m["is_lidar"] == 0 for m in metas)
    print(f"Built {FIX} ({FIX.stat().st_size / 1e6:.1f} MB): lidar={n_lid}, global_cop={n_cop}, seam_s240=88x88 | all {len(held_pts)} held pts verified excluded!")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build-fixture", action="store_true")
    ap.add_argument("--eval", default="", help="Run dir containing meta.json & weights to evaluate")
    ap.add_argument("--weights", default="ema-0.1.pt")
    ap.add_argument("--guide", type=float, default=1.0)
    ap.add_argument("--guide-weights", default="")
    ap.add_argument("--hydro-mode", default="auto", choices=("auto", "none"))
    ap.add_argument("--steps", type=int, default=36)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out-json", default="")
    ap.add_argument("--out-grounds", default="")
    a = ap.parse_args()
    if a.build_fixture:
        build_fixture()
    elif a.eval:
        from train_util import device
        rdir = Path(a.eval)
        meta = json.loads((rdir / "meta.json").read_text())
        dev = device()
        sp_sl = tuple(meta["sp_slice"]) if meta.get("sp_slice") is not None else None
        al = tuple(meta["attn_levels"]) if meta.get("attn_levels") is not None else None
        net = LN.LevelUNet(cin=meta["spatial_in"], cond_dim=meta["cond_dim"], ch=tuple(meta["ch"]),
                           blocks=tuple(meta["blocks"]), td=int(meta["td"]), attn=bool(meta["attn"]),
                           attn_levels=al, sp_slice=sp_sl).to(dev).eval()
        sd = torch.load(rdir / a.weights, map_location="cpu", weights_only=False)
        if isinstance(sd, dict) and "net" in sd and "ema" in sd:
            sd = sd["ema"].get("0.1", sd["ema"].get("0.05", sd["net"])) if isinstance(sd["ema"], dict) else sd["ema"]
        sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
        net.load_state_dict(sd, strict=True)
        guide_net = None
        if a.guide_weights and a.guide != 1.0:
            guide_net = LN.LevelUNet(cin=meta["spatial_in"], cond_dim=meta["cond_dim"], ch=tuple(meta["ch"]),
                                     blocks=tuple(meta["blocks"]), td=int(meta["td"]), attn=bool(meta["attn"]),
                                     attn_levels=al, sp_slice=sp_sl).to(dev).eval()
            gp = Path(a.guide_weights) if Path(a.guide_weights).is_file() else (rdir / a.guide_weights)
            gsd = torch.load(gp, map_location="cpu", weights_only=False)
            if isinstance(gsd, dict) and "net" in gsd and "ema" in gsd:
                gsd = gsd["ema"].get("0.1", gsd["ema"].get("0.05", gsd["net"])) if isinstance(gsd["ema"], dict) else gsd["ema"]
            gsd = {k.replace("_orig_mod.", ""): v for k, v in gsd.items()}
            if gsd["inp.weight"].shape[1] < int(meta["spatial_in"]):
                gsd, _ = LN.expand_spatial_channels_zero_init(gsd, guide_net)
            guide_net.load_state_dict(gsd, strict=True)
        rec, grounds = evaluate(net, meta, dev, steps=a.steps, quick=a.quick,
                                guide=a.guide, guide_net=guide_net, hydro_mode=a.hydro_mode)
        if a.out_json:
            Path(a.out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out_json).write_text(json.dumps(rec, indent=1) + "\n")
        if a.out_grounds:
            Path(a.out_grounds).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(a.out_grounds, **grounds)
        print(json.dumps({k: v for k, v in rec.items() if k != "windows"}, indent=1))


if __name__ == "__main__":
    main()
