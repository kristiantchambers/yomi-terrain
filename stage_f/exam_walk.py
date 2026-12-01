#!/usr/bin/env python3
"""Stage E Held-Out Exam (`exam_walk.py`) for the unified scale-conditioned detail model (`lv-walk-v2`).

Tests BOTH scales + bridge scale + TRUE 2-pass recursive cascade on strictly held-out bare-earth float32 lidar
(>= 8 km clear of ALL training packs via `exam_walk_held_pts.json`):
  - 8 held-out 2.0 m windows (from HF `walk-held-shards`: canyon, glacial, karst_plateau, volcanic_islands,
    granite_domes, badlands, sand_sea, plains flat-control)
  - 4 held-out 1.0 m windows (from US `walk-held-shards` AWS S3 1m COGs: table_mountains, badlands, PR karst,
    sandstone_pillars)
  - 8 held-out 0.5 m windows (IGN France + IGN Reunion + swissALTI3D 0.5 m at `walk-held-shards` coordinates:
    Verdon canyon, Engadin glacial, Tsanfleuron karst, Piton de la Fournaise volcano, Digne badlands,
    Neouvielle granite, Vercors table mountain, Emmental gentle hills)
  - 4 TRUE 2-pass cascade tests (`8.0 m -> 2.0 m (Pass 1) -> 0.5 m (Pass 2)`): exact 16x downsampled 0.5 m truth
    fed through Pass 1 (dx=2.0), whose center 96x96 feeds Pass 2 (dx=0.5), scored directly against real 0.5 m lidar!
  - Plus 3 causal probes:
      * dial_probe:  amount = {-1.0, 0.0, +1.0} -> monotonic RMS response
      * beds_probe:  beds_told = 0 vs 1 on stratified cliff windows -> measurable cliff sharpening on beds
      * scale_probe: same 96x96 geometry run with dx_log=2.0 m vs dx_log=0.5 m -> scale-appropriate texture shift

Metrics reported separately for 2.0 m, 1.0 m, 0.5 m, and 2-pass cascade:
  - amount_median & windows_within_20pct (high-pass detail RMS ratio drawn/real; 1.0 = exact)
  - flats_median (roughness ratio on gentle <8 deg ground; 1.0 = no flat hallucination)
  - over45_ratio & over60_ratio (steep cliff share drawn/real on steep windows)
  - curvature_peak & breaks_in_lines (`edge_measures.measures` ratio)
  - spec_fine (2-4 cell band energy ratio) & spec_mid (4-12 cell band energy ratio)
  - kid (8-feature patch MMD^2; 0 = identical distribution)

Usage:
    build/td-venv/bin/python runtime/tdrt/tools/train/exam_walk.py --build-fixture
    build/td-venv/bin/python runtime/tdrt/tools/train/exam_walk.py --sheet-truth /tmp/exam_truth.jpg
"""
import argparse
import io
import json
import lzma
import math
import os
import sys
import tarfile
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

import edge_measures  # noqa: E402
import hygiene as HYG  # noqa: E402
import lv_walk_inputs as I  # noqa: E402

FIX = HYG.resolve_fixture("exam_walk_windows.npz", HERE)
HELD_PTS = HERE / "exam_walk_held_pts.json"


# ---- Scoring measures (numpy alone; safe to import inside Colab training/distillation) ----

def detail_hp(h):
    """Sub-coarse detail (residual above 4-cell Gaussian = 1 coarse cell)."""
    return h - nd.gaussian_filter(h, 2.0, mode="mirror")


def slope_deg(h, dx):
    gy, gx = np.gradient(np.asarray(h, np.float64), float(dx))
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def band_rms(h, sig_lo, sig_hi):
    lo = h if sig_lo <= 0.0 else nd.gaussian_filter(h, sig_lo, mode="mirror")
    hi = nd.gaussian_filter(h, sig_hi, mode="mirror")
    d = (lo - hi)[16:-16, 16:-16]
    return float(np.sqrt((d ** 2).mean()))


def patch_features(h, dx):
    """Eight scale-normalized features on a 64x64 patch (normalized by dx so comparable across 2 m / 1 m / 0.5 m)."""
    hn = np.asarray(h, np.float64) / float(dx)
    f = [
        math.log(band_rms(hn, 0.0, 1.5) + 1e-4),
        math.log(band_rms(hn, 1.5, 3.0) + 1e-4),
        math.log(band_rms(hn, 3.0, 6.0) + 1e-4),
        math.log(band_rms(hn, 6.0, 12.0) + 1e-4),
    ]
    s = slope_deg(h, dx)
    lap = np.abs(nd.laplace(hn))
    top5 = float(np.sort(lap.ravel())[::-1][:max(1, lap.size // 20)].sum() / max(lap.sum(), 1e-12))
    return f + [
        float(np.percentile(s, 50)),
        float(np.percentile(s, 90)),
        float(np.percentile(s, 99)),
        top5,
    ]


def kid(x, y):
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    if len(x) < 3 or len(y) < 3:
        return 0.0
    mu, sd = y.mean(0), y.std(0) + 1e-9
    x, y = (x - mu) / sd, (y - mu) / sd
    k = lambda a, b: (a @ b.T / a.shape[1] + 1.0) ** 3
    kxx, kyy, kxy = k(x, x), k(y, y), k(x, y)
    n, m = len(x), len(y)
    return float((kxx.sum() - np.trace(kxx)) / (n * (n - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1)) - 2 * kxy.mean())


def score_window(drawn, real, dx):
    d = np.asarray(drawn, np.float64)
    r = np.asarray(real, np.float64)
    hd, hr = detail_hp(d)[16:-16, 16:-16], detail_hp(r)[16:-16, 16:-16]
    rms_d = float(np.sqrt((hd ** 2).mean()))
    rms_r = max(float(np.sqrt((hr ** 2).mean())), 1e-5)
    out = {
        "dx": float(dx),
        "detail_m": [round(rms_d, 4), round(rms_r, 4)],
        "amount": round(rms_d / rms_r, 3),
        "spec_fine": round(band_rms(d, 0.0, 2.0) / max(band_rms(r, 0.0, 2.0), 1e-5), 3),
        "spec_mid": round(band_rms(d, 2.0, 6.0) / max(band_rms(r, 2.0, 6.0), 1e-5), 3),
    }
    # Flat-ground roughness ratio on real gentle slopes (< 8 deg at 4-cell smoothed scale)
    flat = slope_deg(nd.gaussian_filter(r, 4.0, mode="mirror"), dx)[16:-16, 16:-16] < 8.0
    if flat.mean() > 0.05:
        fd = float(np.sqrt((hd[flat] ** 2).mean()))
        fr = max(float(np.sqrt((hr[flat] ** 2).mean())), 1e-5)
        out["flats"] = round(fd / fr, 3)
    sd_, sr_ = slope_deg(d, dx)[12:-12, 12:-12], slope_deg(r, dx)[12:-12, 12:-12]
    out["over45_pct"] = [round(float((sd_ > 45.0).mean() * 100.0), 2), round(float((sr_ > 45.0).mean() * 100.0), 2)]
    out["over60_pct"] = [round(float((sd_ > 60.0).mean() * 100.0), 2), round(float((sr_ > 60.0).mean() * 100.0), 2)]
    ed, er = edge_measures.measures(d, dx), edge_measures.measures(r, dx)
    out["curvature_peak"] = round(ed[1] / max(er[1], 1e-6), 3)
    if er[2] > 1e-6:
        out["breaks_in_lines"] = round(ed[2] / er[2], 3)
    lp = nd.laplace(d)[4:-4, 4:-4]
    lt = nd.laplace(r)[4:-4, 4:-4]
    out["lap_1px"] = round(float(np.sqrt(np.mean(lp ** 2)) / max(np.sqrt(np.mean(lt ** 2)), 1e-9)), 3)
    out["crest_p98"] = round(float(np.percentile(np.abs(lp), 98) / max(np.percentile(np.abs(lt), 98), 1e-9)), 3)
    return out


def _agg_bucket(by_dict, grounds, reals_dxs):
    if not by_dict:
        return {}
    am = np.array([v["amount"] for v in by_dict.values()])
    fl = np.array([v["flats"] for v in by_dict.values() if "flats" in v])
    st45 = [v["over45_pct"][0] / v["over45_pct"][1] for v in by_dict.values() if v["over45_pct"][1] >= 2.0]
    st60 = [v["over60_pct"][0] / v["over60_pct"][1] for v in by_dict.values() if v["over60_pct"][1] >= 0.5]
    sf = np.array([v["spec_fine"] for v in by_dict.values()])
    sm = np.array([v["spec_mid"] for v in by_dict.values()])
    cp = np.array([v["curvature_peak"] for v in by_dict.values()])
    bl = np.array([v["breaks_in_lines"] for v in by_dict.values() if "breaks_in_lines" in v])
    fd, fr = [], []
    for k, (real, dx) in reals_dxs.items():
        if k not in grounds:
            continue
        d = np.asarray(grounds[k], np.float64)
        for i in (16, 96, 176):
            for j in (16, 96, 176):
                fd.append(patch_features(d[i:i + 64, j:j + 64], dx))
                fr.append(patch_features(real[i:i + 64, j:j + 64], dx))
    return {
        "n": len(by_dict),
        "amount_med": round(float(np.median(am)), 3),
        "amount_range": [round(float(am.min()), 3), round(float(am.max()), 3)],
        "within_20pct": int((np.abs(np.log(np.maximum(am, 1e-4))) < math.log(1.2)).sum()),
        "flats_med": round(float(np.median(fl)), 3) if fl.size else None,
        "over45_med": round(float(np.median(st45)), 3) if st45 else None,
        "over60_med": round(float(np.median(st60)), 3) if st60 else None,
        "spec_fine_med": round(float(np.median(sf)), 3),
        "spec_mid_med": round(float(np.median(sm)), 3),
        "curv_peak_med": round(float(np.median(cp)), 3),
        "breaks_lines_med": round(float(np.median(bl)), 3) if bl.size else None,
        "kid": round(kid(fd, fr), 4),
    }


def load_fixture(path=FIX):
    z = np.load(path)
    meta = json.loads(z["meta"].item())
    wins = []
    for i, m in enumerate(meta["windows"]):
        wins.append(dict(
            m,
            coarse=z[f"w_coarse_{i}"].astype(np.float32),
            area=z[f"w_area_{i}"].astype(np.float32),
            real=z[f"w_real_{i}"].astype(np.float32),
            beds=z[f"w_beds_{i}"].astype(np.float32),
        ))
    cascades = []
    for i, m in enumerate(meta["cascades"]):
        cascades.append(dict(
            m,
            c8=z[f"c_c8_{i}"].astype(np.float32),
            area8=z[f"c_area8_{i}"].astype(np.float32),
            real2=z[f"c_real2_{i}"].astype(np.float32),
            real05=z[f"c_real05_{i}"].astype(np.float32),
            beds2=z[f"c_beds2_{i}"].astype(np.float32),
            beds05=z[f"c_beds05_{i}"].astype(np.float32),
        ))
    return wins, cascades


# ---- Live PyTorch GPU evaluation for trainer / sweep / distiller ----

def _build_eval_tensors(coarse, area, beds, dx, fam, clim, meta, dev, amount=0.0, amount_told=False,
                        beds_told=True, drain_told=True):
    import torch
    import torch.nn.functional as F
    c_t = torch.from_numpy(np.asarray(coarse, np.float32))[None].to(dev)
    c_mean = c_t.mean((-2, -1), keepdim=True)
    c_c = c_t - c_mean
    up4 = I.up4_t(c_c)
    hp_c = float(meta.get("hp_cells", I.HP_CELLS))
    band_c = float(meta.get("band_cells", I.BAND_CELLS))
    sf_sl = float(meta.get("s_floor_slope", I.S_FLOOR_SLOPE))
    hp_pad = up4 - I.gauss_t(up4, hp_c)
    dx_b = torch.tensor([[[float(dx)]]], device=dev, dtype=torch.float32)
    sc_rel = I.scale_rel_t(hp_pad, dx_b, meta["a0"], meta["beta"], meta.get("alpha_dx", 0.0),
                           band_cells=band_c, s_floor_slope=sf_sl)
    sc_m = sc_rel * float(dx)
    sl = slice(I.I0, I.I0 + I.WIN)
    up4_c = up4[:, sl, sl]
    # Exact match to lv_walk_train.py: subtract interior 256x256 mean before dividing by SKEL_MULT*dx (zero DC offset!)
    cop0 = ((up4_c - up4_c.mean((-2, -1), keepdim=True)) / (I.SKEL_MULT * float(dx))).clamp(-15.0, 15.0)
    cop_hp = (hp_pad[:, sl, sl] / (I.HP_MULT * float(dx))).clamp(-20.0, 20.0)
    log_sc = (torch.log(sc_rel.clamp(min=1e-5)) / 3.0).clamp(-4.0, 4.0)

    a_t = torch.from_numpy(np.asarray(area, np.float32))[None, None, I.MARGIN:I.MARGIN + I.WIN // I.C, I.MARGIN:I.MARGIN + I.WIN // I.C].to(dev)
    drain = (F.interpolate(a_t, size=(I.WIN, I.WIN), mode="bilinear", align_corners=False)[:, 0] / I.DRAIN_DIV).clamp(0.0, 1.5)
    dt = torch.ones_like(drain) if drain_told else torch.zeros_like(drain)
    if not drain_told:
        drain = torch.zeros_like(drain)

    b_t = torch.from_numpy(np.asarray(beds, np.float32))[None].to(dev) if beds_told else torch.zeros_like(cop0)
    bt = torch.ones_like(b_t) if beds_told else torch.zeros_like(b_t)

    cond_sp = torch.stack([cop0, cop_hp, log_sc, drain, dt, b_t, bt], dim=1)
    fi = I.FAMILIES.index(fam) if fam in I.FAMILIES else -1
    cv = I.build_cond_vec_np(dx, amount=amount, amount_told=amount_told, clim_row=clim, climate_keep=(clim is not None),
                             fam_idx=fi, family_keep=(fi >= 0))
    cond_vec = torch.from_numpy(cv)[None].to(dev)
    up4_abs = up4_c[0].cpu().numpy() + float(c_mean[0, 0, 0].cpu())
    return cond_sp, cond_vec, sc_m[0].cpu().numpy(), up4_abs


def _sample_walk(net, csp, cv, meta, steps, seed, guide=1.0, guide_net=None, amp=False, mid_sigma=None):
    """Sample Walkable Detail with exact 1-step / 2-step distilled consistency OR multi-step Karras Heun."""
    import torch
    import level_net as LN
    dev = csp.device
    ms = float(meta.get("mid_sigma", 1.8) if mid_sigma is None else mid_sigma)
    if steps == 1:
        z = torch.randn((1, 1, I.WIN, I.WIN), generator=torch.Generator().manual_seed(seed)).to(dev)
        smax = torch.full((1,), LN.SMAX, device=dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type in ("cuda", "cpu")):
            return LN.denoise(net, z * LN.SMAX, smax, csp, cv).float()
    if steps == 2 and meta.get("distilled"):
        z = torch.randn((1, 1, I.WIN, I.WIN), generator=torch.Generator().manual_seed(seed)).to(dev)
        z2 = torch.randn((1, 1, I.WIN, I.WIN), generator=torch.Generator().manual_seed(seed + 100003)).to(dev)
        smax = torch.full((1,), LN.SMAX, device=dev)
        smid = torch.full((1,), ms, device=dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type in ("cuda", "cpu")):
            x0 = LN.denoise(net, z * LN.SMAX, smax, csp, cv).float()
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type in ("cuda", "cpu") and ms >= 0.25):
            return LN.denoise(net, x0 + z2 * ms, smid, csp, cv).float()
    return LN.sample(net, csp, cv, steps=steps, seed=seed, guide=guide, guide_net=guide_net, amp=amp)


def evaluate_model(net, meta, dev, steps=1, guide=1.0, guide_net=None, amp=True, seed=101,
                   quick=False, run_probes=True, return_grounds=False, mid_sigma=None):
    """Evaluate a PyTorch LevelUNet (1-step/2-step distilled student or multi-step teacher) on exam_walk_windows.npz."""
    import torch

    wins, cascades = load_fixture()
    if quick:
        # Take 4x 2.0m + 2x 1.0m + 4x 0.5m + 2 cascades for fast mid-training check
        w2 = [w for w in wins if w["dx"] >= 1.5][:4]
        w1 = [w for w in wins if 0.75 <= w["dx"] < 1.5][:2]
        w05 = [w for w in wins if w["dx"] < 0.75][:4]
        wins = w2 + w1 + w05
        cascades = cascades[:2]

    y_scale = float(meta["y_scale"])
    grounds = {}
    by_win = {}
    reals_by_scale = {"2m": {}, "1m": {}, "05m": {}, "all": {}}
    by_scale = {"2m": {}, "1m": {}, "05m": {}, "all": {}}

    was_train = net.training
    net.eval()
    with torch.no_grad():
        for idx, w in enumerate(wins):
            csp, cv, sc_m, up4_abs = _build_eval_tensors(
                w["coarse"], w["area"], w["beds"], w["dx"], w["family"], w.get("climate"), meta, dev,
                amount=0.0, amount_told=False, beds_told=True, drain_told=True,
            )
            pred_y = _sample_walk(net, csp, cv, meta, steps=steps, seed=seed + idx, guide=guide, guide_net=guide_net, amp=amp, mid_sigma=mid_sigma)
            res = pred_y[0, 0].float().cpu().numpy() * sc_m * y_scale
            drawn = (up4_abs + res).astype(np.float32)
            grounds[w["key"]] = drawn
            sc_dict = score_window(drawn, w["real"], w["dx"])
            sc_dict["family"] = w["family"]
            by_win[w["key"]] = sc_dict
            btag = "2m" if w["dx"] >= 1.5 else ("1m" if w["dx"] >= 0.75 else "05m")
            by_scale[btag][w["key"]] = sc_dict
            by_scale["all"][w["key"]] = sc_dict
            reals_by_scale[btag][w["key"]] = (w["real"], w["dx"])
            reals_by_scale["all"][w["key"]] = (w["real"], w["dx"])

        # TRUE 2-pass recursive cascade: 8.0 m -> 2.0 m (Pass 1) -> 0.5 m (Pass 2)
        casc_by = {}
        casc_reals = {}
        for idx, c in enumerate(cascades):
            # Pass 1: 8.0 m -> 2.0 m
            csp1, cv1, sc1, up1 = _build_eval_tensors(
                c["c8"], c["area8"], c["beds2"], 2.0, c["family"], c.get("climate"), meta, dev,
                beds_told=True, drain_told=True,
            )
            py1 = _sample_walk(net, csp1, cv1, meta, steps=steps, seed=seed + 500 + idx, guide=guide, guide_net=guide_net, amp=amp, mid_sigma=mid_sigma)
            pred2 = (up1 + py1[0, 0].float().cpu().numpy() * sc1 * y_scale).astype(np.float32)
            # Feed Pass 1's center 96x96 [80:176, 80:176] directly into Pass 2 (dx = 0.5 m)!
            c2_in = pred2[80:176, 80:176]
            area2_in = I.drain_log10_cells(c2_in)
            p2_am = meta.get("cascade_pass2_amount")
            csp2, cv2, sc2, up2 = _build_eval_tensors(
                c2_in, area2_in, c["beds05"], 0.5, c["family"], c.get("climate"), meta, dev,
                amount=(float(p2_am) if p2_am is not None else 0.0),
                amount_told=(p2_am is not None),
                beds_told=True, drain_told=True,
            )
            py2 = _sample_walk(net, csp2, cv2, meta, steps=steps, seed=seed + 600 + idx, guide=guide, guide_net=guide_net, amp=amp, mid_sigma=mid_sigma)
            pred05 = (up2 + py2[0, 0].float().cpu().numpy() * sc2 * y_scale).astype(np.float32)
            ckey = f"casc_{c['key']}"
            grounds[ckey] = pred05
            grounds[f"casc2m_{c['key']}"] = pred2
            casc_by[ckey] = score_window(pred05, c["real05"], 0.5)
            casc_by[ckey]["pass1_amount"] = score_window(pred2, c["real2"], 2.0)["amount"]
            casc_reals[ckey] = (c["real05"], 0.5)

        probes = {}
        if run_probes and wins:
            # 1) Dial probe on 2 windows (one 2m, one 0.5m)
            dial_vals = {}
            probe_ws = [w for w in wins if w["dx"] >= 1.5][:1] + [w for w in wins if w["dx"] < 0.75][:1]
            for am in (-1.0, 0.0, 1.0):
                rmss = []
                for pi, w in enumerate(probe_ws):
                    csp, cv, sc_m, _ = _build_eval_tensors(
                        w["coarse"], w["area"], w["beds"], w["dx"], w["family"], w.get("climate"), meta, dev,
                        amount=am, amount_told=True, beds_told=True, drain_told=True,
                    )
                    py = _sample_walk(net, csp, cv, meta, steps=steps, seed=seed + 800 + pi, guide=guide, guide_net=guide_net, amp=amp, mid_sigma=mid_sigma)
                    r_pred = py[0, 0].float().cpu().numpy() * sc_m * y_scale
                    rmss.append(float(np.sqrt((r_pred ** 2).mean())) / float(w["dx"]))
                dial_vals[str(am)] = round(float(np.mean(rmss)), 4)
            probes["dial_rms_over_dx"] = dial_vals
            probes["dial_monotonic"] = bool(dial_vals["-1.0"] < dial_vals["0.0"] < dial_vals["1.0"])

            # 2) Beds probe on the steepest 0.5m or 2.0m cliff window (beds_told=0 vs beds_told=1)
            steep_w = max(wins, key=lambda w: float(w["beds"].mean()))
            csp0, cv0, sc0, _ = _build_eval_tensors(steep_w["coarse"], steep_w["area"], steep_w["beds"], steep_w["dx"],
                                                    steep_w["family"], steep_w.get("climate"), meta, dev, beds_told=False)
            csp1, cv1, sc1, _ = _build_eval_tensors(steep_w["coarse"], steep_w["area"], steep_w["beds"], steep_w["dx"],
                                                    steep_w["family"], steep_w.get("climate"), meta, dev, beds_told=True)
            py0 = _sample_walk(net, csp0, cv0, meta, steps=steps, seed=seed + 900, guide=guide, guide_net=guide_net, amp=amp, mid_sigma=mid_sigma)
            py1 = _sample_walk(net, csp1, cv1, meta, steps=steps, seed=seed + 900, guide=guide, guide_net=guide_net, amp=amp, mid_sigma=mid_sigma)
            r0 = py0[0, 0].float().cpu().numpy() * sc0 * y_scale
            r1 = py1[0, 0].float().cpu().numpy() * sc1 * y_scale
            probes["beds_diff_rms_m"] = round(float(np.sqrt(((r1 - r0) ** 2).mean())), 4)

            # 3) Scale conditioning probe: same 96x96 coarse input fed with dx_log for 2.0 m vs 0.5 m
            w05_ref = [w for w in wins if w["dx"] < 0.75][0]
            csp_a, cv_a, _, _ = _build_eval_tensors(w05_ref["coarse"], w05_ref["area"], w05_ref["beds"], 0.5,
                                                    w05_ref["family"], w05_ref.get("climate"), meta, dev)
            cv_b = cv_a.clone()
            cv_b[:, 26] = float(I.dx_to_log(2.0))
            py_a = _sample_walk(net, csp_a, cv_a, meta, steps=steps, seed=seed + 950, guide=guide, guide_net=guide_net, amp=amp, mid_sigma=mid_sigma)
            py_b = _sample_walk(net, csp_a, cv_b, meta, steps=steps, seed=seed + 950, guide=guide, guide_net=guide_net, amp=amp, mid_sigma=mid_sigma)
            probes["scale_cond_diff_y_rms"] = round(float((py_a - py_b).float().pow(2).mean().sqrt()), 4)

    if was_train:
        net.train()

    summary = {
        "steps": steps, "guide": guide,
        "all": _agg_bucket(by_scale["all"], grounds, reals_by_scale["all"]),
        "dx_2m": _agg_bucket(by_scale["2m"], grounds, reals_by_scale["2m"]),
        "dx_1m": _agg_bucket(by_scale["1m"], grounds, reals_by_scale["1m"]),
        "dx_05m": _agg_bucket(by_scale["05m"], grounds, reals_by_scale["05m"]),
        "cascade_2pass": _agg_bucket(casc_by, grounds, casc_reals),
        "probes": probes,
    }
    res = {"summary": summary, "by_window": by_win, "by_cascade": casc_by}
    return (res, grounds) if return_grounds else res


# ---- Fixture builder (runs once on Mac, populates exam_walk_held_pts.json + exam_walk_windows.npz) ----

def _pick_best_crop(h, bad, size):
    """Pick the highest-relief void-free & clean (<2% bad) square crop of side `size` inside `h`."""
    H, W = h.shape
    ok = np.isfinite(h)
    best = None
    step = max(32, (min(H, W) - size) // 8)
    ys = sorted(set(list(range(0, H - size + 1, step)) + [H - size]))
    xs = sorted(set(list(range(0, W - size + 1, step)) + [W - size]))
    for y0 in ys:
        for x0 in xs:
            if not ok[y0:y0 + size, x0:x0 + size].all():
                continue
            if bad is not None and bad[y0:y0 + size, x0:x0 + size].mean() > 0.02:
                continue
            sub = h[y0:y0 + size, x0:x0 + size]
            score = float(sub.std())
            if best is None or score > best[0]:
                best = (score, y0, x0)
    if best is None:
        # Relax bad threshold to 10%
        for y0 in ys:
            for x0 in xs:
                if not ok[y0:y0 + size, x0:x0 + size].all():
                    continue
                sub = h[y0:y0 + size, x0:x0 + size]
                score = float(sub.std())
                if best is None or score > best[0]:
                    best = (score, y0, x0)
    if best is None:
        raise RuntimeError(f"no void-free {size}x{size} crop in shape {h.shape}")
    return best[1], best[2]


def build_fixture():
    from huggingface_hub import hf_hub_download, list_repo_files
    import fetch_fine_lidar as FF
    import lv_walk_data as LD

    tok_p = Path.home() / ".cache/huggingface/token"
    tok = tok_p.read_text().strip() if tok_p.exists() else os.environ.get("HF_TOKEN")
    files = list_repo_files("k-avery/pilgrim-terrain-train", repo_type="dataset", token=tok)
    held_tars = sorted(f for f in files if f.startswith("build/td-train/walk-held-shards/") and f.endswith(".tar"))

    # 1) Read ALL walk-held-shards metadata -> save EVERY held-out square to exam_walk_held_pts.json
    held_records = {}
    all_pts = []
    for tf_rel in held_tars:
        p = hf_hub_download("k-avery/pilgrim-terrain-train", tf_rel, repo_type="dataset", token=tok)
        with tarfile.open(p) as tf:
            for m in tf.getmembers():
                if m.name.endswith(".json") and not any(m.name.endswith(s) for s in (".mask.json", ".landcover.json")):
                    d = json.loads(tf.extractfile(m).read().decode())
                    site = d.get("site", Path(m.name).stem)
                    held_records[site] = (p, d)
                    if d.get("lat") is not None and d.get("lon") is not None:
                        all_pts.append({
                            "site": site, "lat": round(float(d["lat"]), 5), "lon": round(float(d["lon"]), 5),
                            "family": LD.primary_family(d), "margin_km": 8.0,
                        })
    HELD_PTS.write_text(json.dumps({"margin_km": 8.0, "points": all_pts}, indent=1) + "\n")
    I.reload_held_points()
    print(f"Wrote {len(all_pts)} held-out points to {HELD_PTS}", flush=True)

    arrays = {}
    win_metas = []
    casc_metas = []

    def add_window(key, h, bad, dx, fam, lat, lon, label):
        grain = I.flat_steps(h)
        y0, x0 = _pick_best_crop(h, bad, I.PAD)
        crop = h[y0:y0 + I.PAD, x0:x0 + I.PAD].astype(np.float64)
        coarse = crop.reshape(I.BOX, I.C, I.BOX, I.C).mean((1, 3))
        area = I.drain_log10_cells(coarse)
        prof = I.square_beds_profile(h, dx)
        up4_c = I.up4_np(coarse)[I.I0:I.I0 + I.WIN, I.I0:I.I0 + I.WIN]
        beds = I.sample_beds_from_profile(prof, up4_c, smooth_m=max(4.0, 3.0 * dx), z_jitter_m=0.0)
        real = crop[I.I0:I.I0 + I.WIN, I.I0:I.I0 + I.WIN].astype(np.float32)
        clim = None
        try:
            t, sd, pr = I.climate_at(lat, lon)
            if np.isfinite(t) and np.isfinite(sd) and np.isfinite(pr):
                clim = [round(t, 2), round(sd, 2), round(pr, 1)]
        except Exception:
            pass
        idx = len(win_metas)
        arrays[f"w_coarse_{idx}"] = coarse.astype(np.float32)
        arrays[f"w_area_{idx}"] = area.astype(np.float32)
        arrays[f"w_real_{idx}"] = real
        arrays[f"w_beds_{idx}"] = beds.astype(np.float32)
        s = slope_deg(real, dx)
        win_metas.append({
            "key": key, "dx": float(dx), "family": fam, "lat": round(float(lat), 5), "lon": round(float(lon), 5),
            "label": label, "climate": clim, "grain": round(grain, 4),
            "relief_m": round(float(real.max() - real.min()), 1),
            "over45_pct": round(float((s > 45.0).mean() * 100.0), 2),
        })
        print(f"  [win {idx:02d}] {key:26s} dx={dx}m fam={fam:17s} grain={grain:.4f} relief={win_metas[-1]['relief_m']:5.1f}m >45={win_metas[-1]['over45_pct']:5.1f}%", flush=True)

    def add_cascade(key, h05, bad05, fam, lat, lon, label):
        # 1536x1536 @ 0.5 m -> 384x384 @ 2.0 m -> 96x96 @ 8.0 m
        y0, x0 = _pick_best_crop(h05, bad05, 1536)
        c05 = h05[y0:y0 + 1536, x0:x0 + 1536].astype(np.float64)
        c2 = c05.reshape(384, 4, 384, 4).mean((1, 3))
        c8 = c2.reshape(96, 4, 96, 4).mean((1, 3))
        area8 = I.drain_log10_cells(c8)
        prof = I.square_beds_profile(h05, 0.5)
        up2 = I.up4_np(c8)[64:320, 64:320]
        beds2 = I.sample_beds_from_profile(prof, up2, smooth_m=6.0, z_jitter_m=0.0)
        real2 = c2[64:320, 64:320].astype(np.float32)
        real05 = c05[640:896, 640:896].astype(np.float32)
        up05_coarse = I.up4_np(c2[144:240, 144:240])[64:320, 64:320]
        beds05 = I.sample_beds_from_profile(prof, up05_coarse, smooth_m=4.0, z_jitter_m=0.0)
        clim = None
        try:
            t, sd, pr = I.climate_at(lat, lon)
            if np.isfinite(t) and np.isfinite(sd) and np.isfinite(pr):
                clim = [round(t, 2), round(sd, 2), round(pr, 1)]
        except Exception:
            pass
        idx = len(casc_metas)
        arrays[f"c_c8_{idx}"] = c8.astype(np.float32)
        arrays[f"c_area8_{idx}"] = area8.astype(np.float32)
        arrays[f"c_real2_{idx}"] = real2
        arrays[f"c_real05_{idx}"] = real05
        arrays[f"c_beds2_{idx}"] = beds2.astype(np.float32)
        arrays[f"c_beds05_{idx}"] = beds05.astype(np.float32)
        casc_metas.append({
            "key": key, "family": fam, "lat": round(float(lat), 5), "lon": round(float(lon), 5),
            "label": label, "climate": clim,
            "relief2_m": round(float(real2.max() - real2.min()), 1),
            "relief05_m": round(float(real05.max() - real05.min()), 1),
        })
        print(f"  [casc {idx}] {key:26s} fam={fam:17s} relief2m={casc_metas[-1]['relief2_m']:5.1f}m relief05m={casc_metas[-1]['relief05_m']:5.1f}m", flush=True)

    # A) 8 held-out 2.0 m windows straight from walk-held-shards
    W2_SITES = [
        ("fjords-no2-h0", "Naeroyfjord walls (NO 2m)"),
        ("glacial-h001", "Sierra Nevada glacial (US 2m)"),
        ("karst-nz3-h0", "Waitomo karst (NZ 2m)"),
        ("volcanicislands-u3h000", "Kauai volcanic walls (US 2m)"),
        ("granitedomes-h001", "Desert granite domes (US 2m)"),
        ("badlands-h000", "ND badlands (US 2m)"),
        ("sandsea-h000", "Utah dunes (US 2m)"),
        ("plains-h000", "Montana plains flat-ctrl (US 2m)"),
    ]
    print("\n--- Extracting 8 held-out 2.0 m windows ---", flush=True)
    for site, lbl in W2_SITES:
        tpath, d = held_records[site]
        with tarfile.open(tpath) as tf:
            qf = next(m for m in tf.getmembers() if m.name.startswith(site) and m.name.endswith(".q.npz.xz"))
            raw = lzma.decompress(tf.extractfile(qf).read())
            z = np.load(io.BytesIO(raw))
            sh = tuple(int(v) for v in z["shape"])
            q = np.concatenate([z["first"].astype(np.int64)[:, None], z["dq"].astype(np.int64)], axis=1).cumsum(axis=1)
            void = np.unpackbits(z["void_bits"])[:int(np.prod(sh))].reshape(sh).astype(bool)
            h = np.where(void, np.nan, q * float(z["step"]) + float(z["base"])).astype(np.float32)
            bad = np.zeros(sh, dtype=bool)
            for kind in ("mask", "landcover"):
                if f"{kind}_bits" in z.files:
                    ms = tuple(int(v) for v in z[f"{kind}_shape"])
                    m = np.unpackbits(z[f"{kind}_bits"])[:int(np.prod(ms))].reshape(ms).astype(bool)
                    if ms == sh:
                        bad |= m
        add_window(f"w2_{site}", h, bad, 2.0, LD.primary_family(d), d["lat"], d["lon"], lbl)

    # B) 4 held-out 1.0 m windows directly from AWS S3 USGS 3DEP 1m COGs at walk-held-shards coords
    W1_SITES = [
        ("tablemountains-h000", "NM mesa/canyon (US 1m S3)"),
        ("badlands-u3h000", "SoCal badlands (US 1m S3)"),
        ("karst-u3h000", "Puerto Rico mogotes (US 1m S3)"),
        ("sandstonepillars-u3h000", "Pinnacles spires (US 1m S3)"),
    ]
    print("\n--- Fetching 4 held-out 1.0 m windows (AWS S3 USGS 3DEP 1m) ---", flush=True)
    for site, lbl in W1_SITES:
        _, d = held_records[site]
        h, bad, m = FF.fetch_usgs_1m_cog(d["url"], d["lon"], d["lat"], side_m=2000, dx=1.0,
                                         centre_m=d.get("centre_m"), crs=d.get("crs"), with_wc=True)
        add_window(f"w1_{site}", h, bad, 1.0, LD.primary_family(d), m["lat"], m["lon"], lbl)

    # C) 8 held-out razor-sharp 0.5 m windows (all verified hf >= 0.20, tin3 < 0.01!) + 4 two-pass cascades!
    W05_SITES = [
        ("canyon-fr-h0", "ign05", "Verdon Gorge (FR 0.5m)", True),
        ("glacial-fr-h0", "ign05", "Vanoise Alpine Wall (FR 0.5m)", True),
        ("karstplateau-fr-h0", "ign05", "Larzac Karst (FR 0.5m)", True),
        ("volcanichighlands-fr-h0", "ign05", "Cantal Volcano (FR 0.5m)", True),
        ("badlands-fr-h0", "ign05", "Digne Black Marls (FR 0.5m)", False),
        ("granitedomes-fr-h0", "ign05", "Neouvielle Granite (FR 0.5m)", False),
        ("tablemountains-fr4-h0", "ign05", "Vercors Cliff Rim (FR 0.5m)", False),
        ("sandstonepillars-fr-h0", "ign05", "Vosges Sandstone Crags (FR 0.5m)", False),
    ]
    print("\n--- Fetching 8 held-out 0.5 m windows + 4 two-pass cascades ---", flush=True)
    for site, src, lbl, do_casc in W05_SITES:
        _, d = held_records[site]
        if src == "ign05":
            h, bad, m = FF.fetch_ign_05(d["lon"], d["lat"], reunion=False, side_m=1000, dx=0.5, with_wc=True)
        elif src == "reunion05":
            h, bad, m = FF.fetch_ign_05(d["lon"], d["lat"], reunion=True, side_m=1000, dx=0.5, with_wc=True)
        else:
            h, bad, m = FF.fetch_swiss_05(d["lon"], d["lat"], side_m=1000, dx=0.5, with_wc=True)
        fam = LD.primary_family(d)
        add_window(f"w05_{site}", h, bad, 0.5, fam, m["lat"], m["lon"], lbl)
        if do_casc:
            add_cascade(site, h, bad, fam, m["lat"], m["lon"], lbl)

    meta = {"windows": win_metas, "cascades": casc_metas}
    arrays["meta"] = np.array(json.dumps(meta))
    np.savez_compressed(FIX, **arrays)
    mb = FIX.stat().st_size / 1e6
    print(f"\nSaved {FIX} ({mb:.1f} MB): {len(win_metas)} windows + {len(casc_metas)} cascades", flush=True)


def render_sheet(out_jpg, grounds=None, title="exam_walk held-out ground truth"):
    """Save a crisp < 450 KB JPEG hillshade sheet of held-out windows (truth alone, or truth vs drawn)."""
    from PIL import Image, ImageDraw
    wins, cascades = load_fixture()
    pick = [w for w in wins if w["dx"] >= 1.5][:4] + [w for w in wins if 0.75 <= w["dx"] < 1.5][:2] + [w for w in wins if w["dx"] < 0.75][:6]

    def hs(z, dx):
        gy, gx = np.gradient(np.asarray(z, np.float64), float(dx))
        lit = np.clip((gx * 0.55 + gy * 0.55 + 0.62) / np.sqrt(gx * gx + gy * gy + 1.0), 0.0, 1.0)
        return (lit * 255.0).astype(np.uint8)

    P = 220
    if grounds is None:
        cols = 4
        rows = math.ceil(len(pick) / cols)
        W = cols * (P + 8) + 8
        H = rows * (P + 26) + 34
        im = Image.new("RGB", (W, H), (18, 18, 22))
        dr = ImageDraw.Draw(im)
        dr.text((8, 8), title, fill=(240, 240, 240))
        for k, w in enumerate(pick):
            r, c = divmod(k, cols)
            x, y = 8 + c * (P + 8), 32 + r * (P + 26)
            tile = Image.fromarray(hs(w["real"], w["dx"])).resize((P, P), Image.NEAREST).convert("RGB")
            im.paste(tile, (x, y + 18))
            dr.text((x, y), f"{w['dx']}m {w['family'][:14]} ({w['relief_m']:.0f}m)", fill=(215, 225, 235))
    else:
        # 2 columns per item: Real | Drawn (and Cascade 0.5m at bottom)
        items = [(w["key"], w["real"], grounds[w["key"]], w["dx"], f"{w['dx']}m {w['family']}") for w in pick if w["key"] in grounds]
        for c in cascades:
            ck = f"casc_{c['key']}"
            if ck in grounds:
                items.append((ck, c["real05"], grounds[ck], 0.5, f"2-PASS 0.5m {c['family']}"))
        cols = 2
        rows = math.ceil(len(items) / cols)
        W = cols * (2 * P + 14) + 8
        H = rows * (P + 26) + 34
        im = Image.new("RGB", (W, H), (18, 18, 22))
        dr = ImageDraw.Draw(im)
        dr.text((8, 8), f"{title}  |  Left: Real Lidar, Right: Drawn", fill=(240, 240, 240))
        for k, (key, real, drw, dx, lbl) in enumerate(items):
            r, c = divmod(k, cols)
            x, y = 8 + c * (2 * P + 14), 32 + r * (P + 26)
            t1 = Image.fromarray(hs(real, dx)).resize((P, P), Image.NEAREST).convert("RGB")
            t2 = Image.fromarray(hs(drw, dx)).resize((P, P), Image.NEAREST).convert("RGB")
            im.paste(t1, (x, y + 18))
            im.paste(t2, (x + P + 4, y + 18))
            sc = score_window(drw, real, dx)
            dr.text((x, y), f"{lbl[:22]}  amt={sc['amount']:.2f} >45={sc['over45_pct'][0]:.0f}/{sc['over45_pct'][1]:.0f}%", fill=(220, 235, 220))

    if im.width > 1600:
        im = im.resize((1600, int(round(im.height * 1600 / im.width))), Image.LANCZOS)
    im.save(out_jpg, quality=84, optimize=True)
    print(f"Saved sheet {out_jpg} ({Path(out_jpg).stat().st_size / 1024:.0f} KB)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build-fixture", action="store_true")
    ap.add_argument("--sheet-truth", default="")
    a = ap.parse_args()
    if a.build_fixture:
        build_fixture()
    if a.sheet_truth:
        render_sheet(a.sheet_truth)
