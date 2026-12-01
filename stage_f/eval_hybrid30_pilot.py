#!/usr/bin/env python3
"""1-Command Honest Post-Pilot Evaluator for Hybrid Physics x Neural 30 m (`lv30-hybrid`, 11-ch).

Pulls `ema-step{step}-0.1.pt` + `meta.json` from Google Drive (`gdrive:yomi-terrain/tier_b/lv30_hybrid_pilot/teacher/`,
or loads local `--ckpt` / `--meta`), and evaluates head-to-head against the locked 8-ch baseline
(`build/lv30_teacher16/teacher-175k-ema0.1.pt`) and real Earth bare-earth LiDAR on:

  1. Held-out `exam30.py` benchmark (`build/stage_f_fixtures/exam30_windows.npz`):
       - Baseline 8-ch `teacher-175k`
       - `lv30-hybrid` Auto River (`hydro_mode="auto"`, `hydro_told=1`)
       - `lv30-hybrid` Unconditional (`hydro_mode="none"`, `hydro_told=0`)
       - Includes per-window `amount`, `lap_1px`, `crest_p98`, `flats`, `over35`, `over45`, `bands`, `kid`,
         `source_probe`, `dial_probe`, `soft_skel_045`, `seam_probe`, and `spline_probe`.
  2. Real Moab 3DEP bare-earth LiDAR (`build/test_3dep/USGS_13_n39w110.tif`, honest 8x8-averaged 240 m input):
       - Real Moab 3DEP Truth vs Baseline 8-ch vs `lv30-hybrid` Auto vs `lv30-hybrid` Unconditional
       - Explicit Artist River Spline obedience test (identical noise seed, signed elevation delta map + metrics)
  3. Large 1:1 native-resolution close-up sheets (exact 2x nearest-neighbor 512x512 panels, true NW-315 deg
     clay hillshades, strictly <= 4 terrains per sheet — NEVER downscaled postage stamps!) plus a blind A/B
     sheet with key written strictly to a separate `*_key.txt` for independent Google Gemini Pro Critic review.

Examples:
    python3 stage_f/eval_hybrid30_pilot.py --step 5000
    python3 stage_f/eval_hybrid30_pilot.py --step 10000 --steps 36
    python3 stage_f/eval_hybrid30_pilot.py --ckpt build/test_hybrid30_smoke/ckpt_11ch/ema-0.1.pt --steps 2 --quick
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
for p in (str(REPO), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import exam30 as E30  # noqa: E402
import hybrid_hydro as HH  # noqa: E402
import infinite_streamer as IS  # noqa: E402
import level_net as LN  # noqa: E402
import lv30_inputs as I30  # noqa: E402
from train_util import device as resolve_device  # noqa: E402

DEFAULT_REMOTE = "gdrive:yomi-terrain/tier_b/lv30_hybrid_pilot/teacher"
DEFAULT_BASE_CKPT = REPO / "build/lv30_teacher16/teacher-175k-ema0.1.pt"
DEFAULT_BASE_META = REPO / "build/lv30_teacher16/meta.json"
DEFAULT_MOAB_TIF = REPO / "build/test_3dep/USGS_13_n39w110.tif"


# ---- Model Loading & Drive Pull Helpers ----

def _unwrap_sd(ck) -> dict:
    sd = ck
    if isinstance(ck, dict):
        if "ema" in ck and isinstance(ck["ema"], dict):
            em = ck["ema"]
            if "0.1" in em and isinstance(em["0.1"], dict):
                sd = em["0.1"]
            elif "0.05" in em and isinstance(em["0.05"], dict):
                sd = em["0.05"]
            else:
                sd = em
        elif "net" in ck and isinstance(ck["net"], dict):
            sd = ck["net"]
        elif "model" in ck and isinstance(ck["model"], dict):
            sd = ck["model"]
    return {k.replace("_orig_mod.", ""): v for k, v in sd.items()}


def load_lv30_model(ckpt_path: Path, meta_path: Path, dev: torch.device) -> tuple[LN.LevelUNet, dict]:
    meta = json.loads(meta_path.read_text())
    sp_sl = tuple(meta["sp_slice"]) if meta.get("sp_slice") is not None else None
    al = tuple(meta["attn_levels"]) if meta.get("attn_levels") is not None else None
    net = LN.LevelUNet(
        cin=int(meta["spatial_in"]),
        cond_dim=int(meta["cond_dim"]),
        ch=tuple(meta["ch"]),
        blocks=tuple(meta["blocks"]),
        td=int(meta["td"]),
        attn=bool(meta.get("attn", True)),
        attn_levels=al,
        sp_slice=sp_sl,
    ).to(dev).eval()
    sd = _unwrap_sd(torch.load(ckpt_path, map_location="cpu", weights_only=False))
    net.load_state_dict(sd, strict=True)
    return net, meta


def pull_from_gdrive(remote_dir: str, filenames: list[str], dst_dir: Path, force: bool = False) -> dict[str, Path]:
    """Pull files from rclone remote into dst_dir cleanly."""
    rclone_bin = shutil.which("rclone")
    if not rclone_bin:
        raise SystemExit("rclone not found on PATH; install rclone or pass local --ckpt / --meta")
    dst_dir.mkdir(parents=True, exist_ok=True)
    remote = remote_dir.rstrip("/")
    out: dict[str, Path] = {}
    for fn in filenames:
        dst = dst_dir / fn
        if dst.is_file() and not force:
            print(f"Using cached {dst}", flush=True)
            out[fn] = dst
            continue
        src = f"{remote}/{fn}"
        print(f"Pulling {src} -> {dst} ...", flush=True)
        cmd = [rclone_bin, "copyto", "--progress", src, str(dst)]
        res = subprocess.run(cmd)
        if res.returncode != 0 or not dst.is_file():
            raise SystemExit(f"Failed to pull {src} via rclone (exit={res.returncode})")
        out[fn] = dst
    return out


# ---- Strict NW-315 deg Clay Hillshade & Exact-Pixel 1:1 Panel Rendering (Recipe Sec 6.3) ----

def hillshade_nw315(h: np.ndarray, dx: float = 30.0, az_deg: float = 315.0, alt_deg: float = 35.0) -> np.ndarray:
    """True NW-315 deg illumination (`ly = -cos(alt)*cos(az)` — never inverted lighting!)."""
    gy, gx = np.gradient(np.asarray(h, dtype=np.float64), float(dx))
    az = math.radians(az_deg)
    alt = math.radians(alt_deg)
    lx = math.cos(alt) * math.sin(az)
    ly = -math.cos(alt) * math.cos(az)
    lz = math.sin(alt)
    inv = 1.0 / np.sqrt(gx * gx + gy * gy + 1.0)
    hs = (-gx * lx - gy * ly + lz) * inv
    return np.clip(hs, 0.0, 1.0).astype(np.float32)


def clay_rgb(h: np.ndarray, dx: float = 30.0, az_deg: float = 315.0, alt_deg: float = 35.0) -> np.ndarray:
    """Neutral warm-clay shaded RGB uint8 image matching LiDAR inspection standard."""
    hs = hillshade_nw315(h, dx=dx, az_deg=az_deg, alt_deg=alt_deg)
    # Gentle tonal curve keeping both bright mesa rims and shaded gullies crisp
    t = np.clip(0.10 + 0.90 * (hs ** 0.92), 0.0, 1.0)
    lo = np.array([28.0, 26.0, 25.0], dtype=np.float32)
    hi = np.array([236.0, 229.0, 218.0], dtype=np.float32)
    rgb = lo[None, None, :] + t[:, :, None] * (hi - lo)[None, None, :]
    return np.clip(np.rint(rgb), 0.0, 255.0).astype(np.uint8)


def delta_rgb(dh: np.ndarray, vmax_m: float = 25.0) -> np.ndarray:
    """Diverging blue (carve < 0) / neutral gray (0) / red (lift > 0) elevation difference map."""
    v = np.clip(np.asarray(dh, dtype=np.float32) / max(float(vmax_m), 1e-3), -1.0, 1.0)
    r = np.where(v >= 0.0, 228.0 + 27.0 * v, 228.0 * (1.0 + v) + 28.0 * (-v))
    g = np.where(v >= 0.0, 228.0 * (1.0 - 0.78 * v), 228.0 * (1.0 + 0.58 * v))
    b = np.where(v >= 0.0, 228.0 * (1.0 - 0.80 * v), 228.0 + 27.0 * (-v))
    return np.clip(np.rint(np.stack([r, g, b], axis=-1)), 0.0, 255.0).astype(np.uint8)


def _zoom_nn(rgb: np.ndarray, scale: int = 2) -> Image.Image:
    """Exact nearest-neighbor zoom (NEVER bilinear-blur crops before visual sharpness audit!)."""
    im = Image.fromarray(rgb, mode="RGB")
    if scale > 1:
        im = im.resize((im.width * scale, im.height * scale), Image.NEAREST)
    return im


def _compose_grid(
    panels: list[tuple[Image.Image, str, str]],
    ncols: int,
    title: str,
    out_path: Path,
) -> Path:
    """Compose large crisp 1:1 panels into a dark-framed comparison PNG (max <= 4 terrains per sheet!)."""
    n = len(panels)
    nrows = math.ceil(n / ncols)
    pw, ph = panels[0][0].size
    pad = 14
    hdr_h = 38
    cap_h = 34
    W = ncols * pw + (ncols + 1) * pad
    H = hdr_h + nrows * (ph + cap_h + pad) + pad
    canvas = Image.new("RGB", (W, H), (16, 18, 22))
    dr = ImageDraw.Draw(canvas)
    dr.text((pad, 12), title, fill=(242, 244, 248))
    for idx, (im, line1, line2) in enumerate(panels):
        r, c = divmod(idx, ncols)
        x0 = pad + c * (pw + pad)
        y0 = hdr_h + r * (ph + cap_h + pad)
        dr.text((x0 + 2, y0 + 2), line1, fill=(235, 240, 248))
        if line2:
            dr.text((x0 + 2, y0 + 17), line2, fill=(175, 195, 215))
        canvas.paste(im, (x0, y0 + cap_h))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path


def _fmt_scores(ws: dict) -> str:
    fl = f"fl={ws['flats']:.2f}" if "flats" in ws else "fl=n/a"
    return (
        f"am={ws['amount']:.2f} | lap1={ws['lap_1px']:.2f} | cr98={ws['crest_p98']:.2f} | "
        f"{fl} | >35={ws['over35_drawn']:.1f}% ({ws['over35_truth']:.1f}%)"
    )


# ---- Held-Out Unconditional (`hydro_told=0`) Exam Helper ----

def evaluate_lidar_uncond(
    net: LN.LevelUNet,
    meta: dict,
    dev: torch.device,
    steps: int,
    quick: bool = False,
    guide: float = 1.0,
    guide_net: LN.LevelUNet | None = None,
    mid_sigma: float | None = None,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Evaluate `lv30-hybrid` with `hydro_mode='none'` (`hydro_told=0`) on all held-out LiDAR windows + seam probe."""
    ms = float(meta.get("mid_sigma", 1.8) if mid_sigma is None else mid_sigma)
    z = np.load(E30.FIX, allow_pickle=True)
    items = json.loads(str(z["meta"].item()))
    sel_lid = [it for it in items if it["is_lidar"] == 1]
    if quick:
        sel_lid = sel_lid[:6]

    lid_scores, drawn_feats, truth_feats, all_patches = [], [], [], []
    drawn_map: dict[str, np.ndarray] = {}
    for it in sel_lid:
        k = it["idx"]
        s240, ar, truth = z[f"s240_{k}"], z[f"area_{k}"], z[f"g30_{k}"].astype(np.float64)
        g = E30.draw_window(
            net, meta, s240, ar, it["family"], it["climate"], steps, dev,
            is_lidar=1.0, mid_sigma=ms, guide=guide, guide_net=guide_net, amp=False, hydro_mode="none",
        )
        drawn_map[it["name"]] = g.astype(np.float32)
        ws = E30.window_scores(g, truth)
        all_patches.extend(ws.pop("_patches"))
        lid_scores.append(dict(name=it["name"], family=it["family"], **ws))
        drawn_feats.append(E30.patch_feats(g))
        truth_feats.append(E30.patch_feats(truth))

    ams = [w["amount"] for w in lid_scores]
    fls = [w["flats"] for w in lid_scores if "flats" in w]
    bands_med = [round(float(np.median([w["bands"][b] for w in lid_scores])), 3) for b in range(5)]
    kid = round(E30.kid_poly(np.vstack(drawn_feats), np.vstack(truth_feats)), 5) if drawn_feats else 0.0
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
        "hydro_mode": "none",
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
    if not quick and "seam_s240" in z.files:
        rec["seam_probe"] = E30.run_seam_probe(
            net, meta, z["seam_s240"], "canyon", [11.8, 8.1, 311.0],
            steps, dev, guide=guide, guide_net=guide_net, amp=False, mid_sigma=ms, hydro_mode="none",
        )
    return rec, drawn_map


# ---- Real Moab 3DEP LiDAR Benchmark + Explicit Artist River Spline Test ----

def evaluate_moab_3dep(
    moab_tif: Path,
    base_net: LN.LevelUNet,
    base_meta: dict,
    hyb_net: LN.LevelUNet,
    hyb_meta: dict,
    dev: torch.device,
    steps: int,
    seed: int = 19,
    base_guide: float = 1.0,
    base_guide_net: LN.LevelUNet | None = None,
    hyb_guide: float = 1.0,
    hyb_guide_net: LN.LevelUNet | None = None,
) -> tuple[dict, dict[str, np.ndarray]]:
    """Run honest real-Earth Moab 3DEP 1:1 comparison: Truth vs 8-ch Baseline vs 11-ch Hybrid (auto / uncond / artist spline)."""
    earth = IS.EarthGeoTIFFSource(moab_tif, family="sandstone_pillars", crop_center_frac=(0.22, 0.48), span_km=23.04)
    # Extract exact centered 64x64 @ 240 m box (15.36 km) and its exact center 256x256 @ 30 m LiDAR ground truth!
    H2, W2 = earth.h240.shape
    c0_r = (H2 - I30.BOX240) // 2
    c0_c = (W2 - I30.BOX240) // 2
    s240 = earth.h240[c0_r:c0_r + I30.BOX240, c0_c:c0_c + I30.BOX240].astype(np.float32)
    r30_0 = c0_r * I30.C + I30.I0
    c30_0 = c0_c * I30.C + I30.I0
    truth30 = earth.h30_gt[r30_0:r30_0 + I30.WIN, c30_0:c30_0 + I30.WIN].astype(np.float64)
    area240 = np.log10(I30.area240_m2(s240)).astype(np.float32)

    # Identical noise realization across all 4 model draws for clean apples-to-apples visual comparison
    z_fixed = np.random.default_rng(seed).standard_normal((I30.WIN, I30.WIN)).astype(np.float32)
    fam = "sandstone_pillars"

    g_base = E30.draw_window(
        base_net, base_meta, s240, area240, fam, None, steps, dev,
        seed=seed, is_lidar=1.0, guide=base_guide, guide_net=base_guide_net, amp=False, noise_override=z_fixed,
    )
    g_hyb_auto = E30.draw_window(
        hyb_net, hyb_meta, s240, area240, fam, None, steps, dev,
        seed=seed, is_lidar=1.0, guide=hyb_guide, guide_net=hyb_guide_net, amp=False,
        noise_override=z_fixed, hydro_mode="auto", world_origin_240=(c0_c, c0_r), hydro_seed=seed,
    )
    g_hyb_none = E30.draw_window(
        hyb_net, hyb_meta, s240, area240, fam, None, steps, dev,
        seed=seed, is_lidar=1.0, guide=hyb_guide, guide_net=hyb_guide_net, amp=False,
        noise_override=z_fixed, hydro_mode="none", world_origin_240=(c0_c, c0_r), hydro_seed=seed,
    )

    # Explicit artist river spline curving S-shaped across the Moab sandstone plateau & canyon
    xs = np.linspace(18.0, 238.0, 32, dtype=np.float32)
    ys = (128.0 + 44.0 * np.sin(np.linspace(0.0, 2.0 * math.pi, 32))).astype(np.float32)
    spline_pts = np.stack([xs, ys], axis=1)
    spline_sdf = HH.rasterize_river_splines((I30.WIN, I30.WIN), [spline_pts], widths_px=2.2)

    g_hyb_spline = E30.draw_window(
        hyb_net, hyb_meta, s240, area240, fam, None, steps, dev,
        seed=seed, is_lidar=1.0, guide=hyb_guide, guide_net=hyb_guide_net, amp=False,
        noise_override=z_fixed, river_sdf=spline_sdf, world_origin_240=(c0_c, c0_r), hydro_seed=seed,
    )

    def _clean_ws(g):
        ws = E30.window_scores(g, truth30)
        ws.pop("_patches", None)
        return ws

    dh = g_hyb_spline - g_hyb_none
    on_m = spline_sdf > 0.70
    off_m = spline_sdf < 0.05
    spline_metrics = {
        "on_spline_mean_dh_m": round(float(dh[on_m].mean()), 3),
        "on_spline_min_dh_m": round(float(dh[on_m].min()), 3),
        "off_spline_mean_dh_m": round(float(dh[off_m].mean()), 3),
        "off_spline_rms_dh_m": round(float(np.sqrt(np.mean(dh[off_m] ** 2))), 3),
        "carve_contrast_m": round(float(dh[off_m].mean() - dh[on_m].mean()), 3),
        "max_abs_dh_m": round(float(np.abs(dh).max()), 3),
    }

    report = {
        "tif": str(moab_tif),
        "family": fam,
        "truth_elev_range_m": [round(float(truth30.min()), 1), round(float(truth30.max()), 1)],
        "baseline_8ch": _clean_ws(g_base),
        "hybrid_auto": _clean_ws(g_hyb_auto),
        "hybrid_uncond": _clean_ws(g_hyb_none),
        "hybrid_artist_spline": _clean_ws(g_hyb_spline),
        "artist_spline_probe": spline_metrics,
    }
    arrays = {
        "truth30": truth30.astype(np.float32),
        "s240": s240.astype(np.float32),
        "baseline_8ch": g_base.astype(np.float32),
        "hybrid_auto": g_hyb_auto.astype(np.float32),
        "hybrid_uncond": g_hyb_none.astype(np.float32),
        "hybrid_artist_spline": g_hyb_spline.astype(np.float32),
        "artist_spline_sdf": spline_sdf.astype(np.float32),
    }
    return report, arrays


# ---- Large 1:1 Close-Up Sheet Builders (Strictly <= 4 Terrains Per Sheet, Exact 2x NN!) ----

def render_moab_sheets(
    moab_rep: dict,
    moab_arr: dict[str, np.ndarray],
    panels_dir: Path,
    cand_label: str,
    seed: int = 19,
) -> list[str]:
    saved: list[str] = []
    t_rgb = clay_rgb(moab_arr["truth30"], dx=30.0)
    b_rgb = clay_rgb(moab_arr["baseline_8ch"], dx=30.0)
    ha_rgb = clay_rgb(moab_arr["hybrid_auto"], dx=30.0)
    hu_rgb = clay_rgb(moab_arr["hybrid_uncond"], dx=30.0)
    hs_rgb = clay_rgb(moab_arr["hybrid_artist_spline"], dx=30.0)

    # Sheet 1: 2x2 Main Moab 3DEP Comparison (4 panels, exact 2x NN = 512x512 each!)
    p1 = [
        (_zoom_nn(t_rgb, 2), "A. Real Moab 3DEP Bare-Earth LiDAR Truth (30 m)",
         f"elev=[{moab_rep['truth_elev_range_m'][0]:.0f}, {moab_rep['truth_elev_range_m'][1]:.0f}] m | 7.68 km | NW-315 clay (2x NN)"),
        (_zoom_nn(b_rgb, 2), "B. Baseline 8-ch teacher-175k",
         _fmt_scores(moab_rep["baseline_8ch"])),
        (_zoom_nn(ha_rgb, 2), f"C. {cand_label} (auto river, hydro_told=1)",
         _fmt_scores(moab_rep["hybrid_auto"])),
        (_zoom_nn(hu_rgb, 2), f"D. {cand_label} (unconditional, hydro_told=0)",
         _fmt_scores(moab_rep["hybrid_uncond"])),
    ]
    out1 = _compose_grid(
        p1, ncols=2,
        title=f"Moab 3DEP 1:1 Native-Resolution Audit (2x NN, NW-315) | {cand_label} vs Baseline 8-ch vs LiDAR Truth",
        out_path=panels_dir / "moab_3dep_1to1_main.png",
    )
    saved.append(str(out1))

    # Sheet 2: 2x2 Artist River Spline Obedience Test on Real Moab 3DEP!
    sdf = moab_arr["artist_spline_sdf"]
    overlay = t_rgb.copy()
    mask_line = sdf > 0.55
    overlay[mask_line] = np.array([32, 225, 255], dtype=np.uint8)
    dh = moab_arr["hybrid_artist_spline"].astype(np.float64) - moab_arr["hybrid_uncond"].astype(np.float64)
    sp_m = moab_rep["artist_spline_probe"]
    p2 = [
        (_zoom_nn(overlay, 2), "A. Real Moab 3DEP Truth + Painted Artist River Spline (cyan)",
         "Target river_sdf centerline (width=2.2 px = 66 m) across plateau"),
        (_zoom_nn(hu_rgb, 2), f"B. {cand_label} Unconditional (hydro_told=0)",
         "Same exact noise seed z; zero spline conditioning"),
        (_zoom_nn(hs_rgb, 2), f"C. {cand_label} With Artist River Spline (hydro_told=1)",
         f"on_dh={sp_m['on_spline_mean_dh_m']:+.2f}m | min_dh={sp_m['on_spline_min_dh_m']:+.2f}m | carve={sp_m['carve_contrast_m']:+.2f}m"),
        (_zoom_nn(delta_rgb(dh, vmax_m=25.0), 2), "D. Elevation Delta (With Spline - Uncond, [-25m, +25m])",
         f"blue=carve, red=lift | off_rms={sp_m['off_spline_rms_dh_m']:.2f}m | max|dh|={sp_m['max_abs_dh_m']:.2f}m"),
    ]
    out2 = _compose_grid(
        p2, ncols=2,
        title=f"Moab 3DEP Artist River-Spline Obedience Test (2x NN, NW-315) | {cand_label}",
        out_path=panels_dir / "moab_3dep_river_spline_test.png",
    )
    saved.append(str(out2))

    # Sheet 3: Blind A/B/C Sheet for independent Gemini Pro Critic (key strictly in separate *_key.txt!)
    perm_rng = np.random.default_rng(seed + 7919)
    entries = [
        ("Real Moab 3DEP LiDAR Truth", t_rgb),
        ("Baseline 8-ch teacher-175k", b_rgb),
        (f"{cand_label} (auto river)", ha_rgb),
    ]
    order = perm_rng.permutation(len(entries)).tolist()
    labels = ["A", "B", "C"]
    p_blind = [
        (_zoom_nn(entries[idx][1], 2), f"Terrain [{lbl}]", "Moab 30 m (7.68 km, 2x exact NN, NW-315 clay)")
        for lbl, idx in zip(labels, order)
    ]
    out_blind = _compose_grid(
        p_blind, ncols=3,
        title="Blind 1:1 30 m Bare-Earth Terrain Audit (2x Exact NN, NW-315 Clay Hillshade)",
        out_path=panels_dir / "blind_ab_moab.png",
    )
    key_lines = [f"[{lbl}] = {entries[idx][0]}" for lbl, idx in zip(labels, order)]
    key_path = panels_dir / "blind_ab_moab_key.txt"
    key_path.write_text("\n".join(key_lines) + "\n")
    saved.append(str(out_blind))
    saved.append(str(key_path))
    return saved


def render_heldout_lidar_sheets(
    base_rec: dict,
    base_grounds: dict[str, np.ndarray],
    hyb_rec: dict,
    hyb_grounds: dict[str, np.ndarray],
    panels_dir: Path,
    cand_label: str,
    max_sheets: int = 2,
) -> list[str]:
    """Render held-out exam30 LiDAR close-up sheets with strictly <= 3 terrains per sheet (exact 2x NN 512x512!)."""
    z = np.load(E30.FIX, allow_pickle=True)
    items = [it for it in json.loads(str(z["meta"].item())) if it["is_lidar"] == 1]
    item_by_name = {it["name"]: it for it in items}
    base_by_name = {w["name"]: w for w in base_rec.get("windows", [])}
    hyb_by_name = {w["name"]: w for w in hyb_rec.get("windows", [])}

    avail = [w["name"] for w in hyb_rec.get("windows", []) if w["name"] in base_grounds and w["name"] in hyb_grounds]
    if not avail:
        return []

    # Sort by steepest truth relief so we pick diverse steep/moderate/flat terrains without duplicating families first
    ranked = sorted(avail, key=lambda nm: (-float(hyb_by_name[nm]["over35_truth"]), nm))
    chosen: list[str] = []
    seen_fams: set[str] = set()
    for nm in ranked:
        fam = hyb_by_name[nm]["family"]
        if fam not in seen_fams:
            chosen.append(nm)
            seen_fams.add(fam)
    for nm in ranked:
        if nm not in chosen:
            chosen.append(nm)
    chosen = chosen[: min(len(chosen), 3 * max_sheets)]

    saved: list[str] = []
    for s_idx in range(0, len(chosen), 3):
        chunk = chosen[s_idx:s_idx + 3]  # strictly <= 3 terrains per sheet (never > 4!)
        panels = []
        for nm in chunk:
            it = item_by_name[nm]
            truth = z[f"g30_{it['idx']}"].astype(np.float64)
            gb = base_grounds[nm].astype(np.float64)
            gh = hyb_grounds[nm].astype(np.float64)
            wb = base_by_name[nm]
            wh = hyb_by_name[nm]
            panels.append((
                _zoom_nn(clay_rgb(truth, dx=30.0), 2),
                f"{nm} ({it['family']}) | Real 30 m LiDAR Truth",
                f"elev=[{truth.min():.0f}, {truth.max():.0f}] m | >35={wh['over35_truth']:.1f}% | >45={wh['over45_truth']:.1f}%",
            ))
            panels.append((
                _zoom_nn(clay_rgb(gb, dx=30.0), 2),
                f"{nm} | Baseline 8-ch teacher-175k",
                _fmt_scores(wb),
            ))
            panels.append((
                _zoom_nn(clay_rgb(gh, dx=30.0), 2),
                f"{nm} | {cand_label} (auto river)",
                _fmt_scores(wh),
            ))
        sheet_no = s_idx // 3 + 1
        out_p = _compose_grid(
            panels, ncols=3,
            title=f"Held-Out Bare-Earth 30 m LiDAR 1:1 Close-Ups (Sheet {sheet_no}, {len(chunk)} terrains, 2x Exact NN, NW-315)",
            out_path=panels_dir / f"heldout_lidar_1to1_sheet{sheet_no}.png",
        )
        saved.append(str(out_p))
    return saved


# ---- Head-to-Head Summary & CLI ----

def _summary_row(rec: dict) -> dict:
    return {
        "lidar_windows": rec.get("lidar_windows"),
        "within_20": rec.get("within_20"),
        "amount_median": rec.get("amount_median"),
        "lap_1px_median": rec.get("lap_1px_median"),
        "crest_p98_median": rec.get("crest_p98_median"),
        "flats_median": rec.get("flats_median"),
        "smoothest_q": rec.get("smoothest_q"),
        "roughest_q": rec.get("roughest_q"),
        "over35_drawn": rec.get("over35_drawn"),
        "over35_truth": rec.get("over35_truth"),
        "over45_drawn": rec.get("over45_drawn"),
        "over45_truth": rec.get("over45_truth"),
        "bands_median": rec.get("bands_median"),
        "kid": rec.get("kid"),
        "soft_skel_045_amount": rec.get("soft_skel_045_amount"),
        "seam_ratio": (rec.get("seam_probe") or {}).get("seam_ratio"),
        "spline_probe": rec.get("spline_probe"),
    }


def _delta_dict(cand: dict, ref: dict) -> dict:
    out = {}
    for k in ("amount_median", "lap_1px_median", "crest_p98_median", "flats_median",
              "smoothest_q", "roughest_q", "over35_drawn", "over45_drawn", "kid",
              "soft_skel_045_amount", "seam_ratio"):
        vc, vr = cand.get(k), ref.get(k)
        if vc is not None and vr is not None:
            out[k] = round(float(vc) - float(vr), 5)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--step", type=int, default=0, help="Pilot checkpoint step to pull from Drive (e.g. 5000 or 10000)")
    ap.add_argument("--ema", default="0.1", help="EMA suffix for Drive pull (default 0.1 -> ema-step{step}-0.1.pt)")
    ap.add_argument("--remote", default=DEFAULT_REMOTE, help="rclone remote folder for lv30_hybrid_pilot")
    ap.add_argument("--force-pull", action="store_true", help="Re-download checkpoint & meta even if cached locally")
    ap.add_argument("--ckpt", default="", help="Optional local 11-ch candidate .pt path (skips Drive pull)")
    ap.add_argument("--meta", default="", help="Optional local 11-ch candidate meta.json (default: <ckpt.parent>/meta.json)")
    ap.add_argument("--guide", type=float, default=1.0, help="Candidate autoguidance weight (default 1.0)")
    ap.add_argument("--guide-ckpt", default="", help="Optional candidate autoguidance checkpoint path")
    ap.add_argument("--baseline-ckpt", default=str(DEFAULT_BASE_CKPT))
    ap.add_argument("--baseline-meta", default=str(DEFAULT_BASE_META))
    ap.add_argument("--baseline-guide", type=float, default=1.0)
    ap.add_argument("--baseline-guide-ckpt", default="")
    ap.add_argument("--baseline-cache-dir", default="", help="Optional dir containing cached exam_baseline.json & grounds_baseline.npz")
    ap.add_argument("--moab-tif", default=str(DEFAULT_MOAB_TIF))
    ap.add_argument("--steps", type=int, default=36, help="Sampling steps (36 for teachers per Recipe Sec 4; 1 for 1-step students)")
    ap.add_argument("--quick", action="store_true", help="Quick 6-lidar/4-cop exam subset for local smoke verification")
    ap.add_argument("--seed", type=int, default=19)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", default="", help="Output dir (default: build/eval_hybrid30_pilot/step{step}|local)")
    a = ap.parse_args()

    if not a.ckpt and a.step <= 0:
        raise SystemExit("Provide either --step <5000|10000> (Drive pull) or --ckpt <local.pt>")

    tag = f"step{a.step}" if a.step > 0 and not a.ckpt else Path(a.ckpt).stem
    out_dir = Path(a.out) if a.out else (REPO / "build/eval_hybrid30_pilot" / tag)
    out_dir.mkdir(parents=True, exist_ok=True)
    panels_dir = out_dir / "panels"
    panels_dir.mkdir(parents=True, exist_ok=True)

    # 1) Resolve candidate checkpoint & meta.json
    if a.ckpt:
        cand_ckpt = Path(a.ckpt)
        cand_meta = Path(a.meta) if a.meta else (cand_ckpt.parent / "meta.json")
        cand_label = f"lv30-hybrid ({cand_ckpt.stem})"
    else:
        ckpt_fn = f"ema-step{a.step}-{a.ema}.pt"
        pulled = pull_from_gdrive(a.remote, [ckpt_fn, "meta.json"], out_dir / "pulled", force=a.force_pull)
        cand_ckpt = pulled[ckpt_fn]
        cand_meta = pulled["meta.json"]
        cand_label = f"lv30-hybrid step{a.step}"

    base_ckpt = Path(a.baseline_ckpt)
    base_meta = Path(a.baseline_meta)
    for p in (cand_ckpt, cand_meta, base_ckpt, base_meta, E30.FIX):
        if not Path(p).is_file():
            raise SystemExit(f"Missing required file: {p}")

    dev = resolve_device() if a.device == "auto" else torch.device(a.device)
    print(f"=== eval_hybrid30_pilot | {cand_label} vs Baseline 8-ch | steps={a.steps} | quick={a.quick} | dev={dev} ===", flush=True)
    HH.warmup_jit(prior_mode="v1")

    t0 = time.time()
    hyb_net, h_meta = load_lv30_model(cand_ckpt, cand_meta, dev)
    if not (h_meta.get("hybrid_hydro", False) or int(h_meta.get("spatial_in", 8)) >= 11):
        raise SystemExit(f"Candidate {cand_ckpt} is not an 11-ch hybrid_hydro checkpoint (spatial_in={h_meta.get('spatial_in')})")
    hyb_guide_net = load_lv30_model(Path(a.guide_ckpt), cand_meta, dev)[0] if (a.guide_ckpt and a.guide != 1.0) else None

    base_net, b_meta = load_lv30_model(base_ckpt, base_meta, dev)
    base_guide_net = load_lv30_model(Path(a.baseline_guide_ckpt), base_meta, dev)[0] if (a.baseline_guide_ckpt and a.baseline_guide != 1.0) else None

    # 2) Held-out exam30.py: Baseline 8-ch vs lv30-hybrid (auto) vs lv30-hybrid (uncond hydro_told=0)
    base_rec, base_grounds = None, None
    if a.baseline_cache_dir:
        cdir = Path(a.baseline_cache_dir)
        cj, cg = cdir / "exam_baseline.json", cdir / "grounds_baseline.npz"
        if cj.is_file() and cg.is_file():
            cached = json.loads(cj.read_text())
            if (int(cached.get("steps", -1)) == int(a.steps)
                    and abs(float(cached.get("_guide", 1.0)) - float(a.baseline_guide)) < 1e-6
                    and bool(cached.get("_quick", False)) == bool(a.quick)
                    and "windows" in cached):
                base_rec = cached
                with np.load(cg) as npz_b:
                    base_grounds = {k: npz_b[k] for k in npz_b.files}
                print(f"Reused exact cached baseline exam from {cdir}", flush=True)

    if base_rec is None:
        tb = time.time()
        print("Running held-out exam30 on Baseline 8-ch teacher-175k...", flush=True)
        base_rec, base_grounds = E30.evaluate(
            base_net, b_meta, dev, steps=a.steps, quick=a.quick,
            guide=a.baseline_guide, guide_net=base_guide_net, amp=False,
        )
        base_rec["_guide"] = float(a.baseline_guide)
        base_rec["_quick"] = bool(a.quick)
        print(f"  Baseline 8-ch done in {time.time() - tb:.1f}s | am={base_rec['amount_median']} lap1={base_rec['lap_1px_median']} cr98={base_rec['crest_p98_median']} fl={base_rec['flats_median']} kid={base_rec['kid']}", flush=True)
    (out_dir / "exam_baseline.json").write_text(json.dumps(base_rec, indent=1) + "\n")
    np.savez_compressed(out_dir / "grounds_baseline.npz", **base_grounds)

    th = time.time()
    print(f"Running held-out exam30 on {cand_label} (hydro_mode='auto')...", flush=True)
    hyb_auto_rec, hyb_auto_grounds = E30.evaluate(
        hyb_net, h_meta, dev, steps=a.steps, quick=a.quick,
        guide=a.guide, guide_net=hyb_guide_net, amp=False, hydro_mode="auto",
    )
    print(f"  Hybrid auto done in {time.time() - th:.1f}s | am={hyb_auto_rec['amount_median']} lap1={hyb_auto_rec['lap_1px_median']} cr98={hyb_auto_rec['crest_p98_median']} fl={hyb_auto_rec['flats_median']} kid={hyb_auto_rec['kid']} spline={hyb_auto_rec.get('spline_probe')}", flush=True)
    (out_dir / "exam_hybrid_auto.json").write_text(json.dumps(hyb_auto_rec, indent=1) + "\n")
    np.savez_compressed(out_dir / "grounds_hybrid_auto.npz", **hyb_auto_grounds)

    tu = time.time()
    print(f"Running held-out LiDAR exam30 on {cand_label} (unconditional hydro_mode='none')...", flush=True)
    hyb_uncond_rec, hyb_uncond_grounds = evaluate_lidar_uncond(
        hyb_net, h_meta, dev, steps=a.steps, quick=a.quick,
        guide=a.guide, guide_net=hyb_guide_net,
    )
    print(f"  Hybrid uncond done in {time.time() - tu:.1f}s | am={hyb_uncond_rec['amount_median']} lap1={hyb_uncond_rec['lap_1px_median']} cr98={hyb_uncond_rec['crest_p98_median']} fl={hyb_uncond_rec['flats_median']} kid={hyb_uncond_rec['kid']}", flush=True)
    (out_dir / "exam_hybrid_uncond.json").write_text(json.dumps(hyb_uncond_rec, indent=1) + "\n")
    np.savez_compressed(out_dir / "grounds_hybrid_uncond.npz", **hyb_uncond_grounds)

    # 3) Real Moab 3DEP bare-earth LiDAR comparison + Explicit Artist River Spline obedience test
    moab_rep, panel_paths = None, []
    moab_tif = Path(a.moab_tif)
    if moab_tif.is_file():
        tm = time.time()
        print(f"Running Real Moab 3DEP 1:1 benchmark + Artist River Spline test ({moab_tif.name})...", flush=True)
        moab_rep, moab_arr = evaluate_moab_3dep(
            moab_tif, base_net, b_meta, hyb_net, h_meta, dev, steps=a.steps, seed=a.seed,
            base_guide=a.baseline_guide, base_guide_net=base_guide_net,
            hyb_guide=a.guide, hyb_guide_net=hyb_guide_net,
        )
        np.savez_compressed(out_dir / "moab_3dep_grounds.npz", **moab_arr)
        panel_paths.extend(render_moab_sheets(moab_rep, moab_arr, panels_dir, cand_label, seed=a.seed))
        print(f"  Moab 3DEP done in {time.time() - tm:.1f}s | artist_spline={json.dumps(moab_rep['artist_spline_probe'])}", flush=True)
    else:
        print(f"WARN: Moab 3DEP GeoTIFF not found at {moab_tif}; skipping Moab 3DEP panels.", flush=True)

    # 4) Held-out LiDAR 1:1 close-up sheets (<= 3 terrains per sheet, exact 2x NN 512x512!)
    panel_paths.extend(render_heldout_lidar_sheets(
        base_rec, base_grounds, hyb_auto_rec, hyb_auto_grounds,
        panels_dir, cand_label, max_sheets=(1 if a.quick else 2),
    ))

    # 5) Head-to-head comparison report JSON & console summary
    s_base = _summary_row(base_rec)
    s_auto = _summary_row(hyb_auto_rec)
    s_none = _summary_row(hyb_uncond_rec)
    comparison = {
        "candidate": cand_label,
        "candidate_ckpt": str(cand_ckpt),
        "candidate_meta": str(cand_meta),
        "baseline_ckpt": str(base_ckpt),
        "steps": int(a.steps),
        "quick": bool(a.quick),
        "elapsed_s": round(time.time() - t0, 1),
        "summary": {
            "baseline_8ch": s_base,
            "hybrid_auto": s_auto,
            "hybrid_uncond": s_none,
        },
        "deltas": {
            "hybrid_auto_minus_baseline_8ch": _delta_dict(s_auto, s_base),
            "hybrid_uncond_minus_baseline_8ch": _delta_dict(s_none, s_base),
            "hybrid_auto_minus_hybrid_uncond": _delta_dict(s_auto, s_none),
        },
        "moab_3dep": moab_rep,
        "panels": panel_paths,
    }
    comp_path = out_dir / "comparison.json"
    comp_path.write_text(json.dumps(comparison, indent=1) + "\n")

    print("\n=== HEAD-TO-HEAD SUMMARY (Held-Out exam30 LiDAR) ===")
    print(f"{'Model':<34s} | {'w20':>5s} | {'am':>5s} | {'lap1':>5s} | {'cr98':>5s} | {'flats':>5s} | {'o35':>5s} | {'kid':>9s} | {'seam':>5s}")
    print("-" * 99)
    for lbl, s in [("Baseline 8-ch", s_base), (f"{cand_label} (auto)", s_auto), (f"{cand_label} (uncond)", s_none)]:
        fl = f"{s['flats_median']:.3f}" if s["flats_median"] is not None else "  n/a"
        sm = f"{s['seam_ratio']:.3f}" if s["seam_ratio"] is not None else "  n/a"
        print(
            f"{lbl:<34s} | {s['within_20']:>2d}/{s['lidar_windows']:<2d} | "
            f"{s['amount_median']:>5.3f} | {s['lap_1px_median']:>5.3f} | {s['crest_p98_median']:>5.3f} | "
            f"{fl:>5s} | {s['over35_drawn']:>5.2f} | {s['kid']:>9.5f} | {sm:>5s}"
        )
    print(f"\nSaved comparison report -> {comp_path}")
    print(f"Saved {len(panel_paths)} visual audit files under {panels_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
