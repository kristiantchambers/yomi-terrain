#!/usr/bin/env python3
"""Stage E (`lv-walk-v2`) dataset packer: extracts clean, void-free, OSM/WorldCover-masked 384x384 -> 256x256
4x detail windows from bare-earth float32 lidar squares at dx in {2.0, 1.0, 0.5} m.

Shard layout (`lv_walk-<tag>-<k>/`):
  - res0.npy       [N, 256, 256] float16   exact residual (fine - up4(coarse)) in metres
  - coarse.npy     [N, 96, 96]   float32   mean-centered 4*dx block average (coarse - c_mean)
  - area.npy       [N, 96, 96]   float16   dimensionless D8 log10(acc_cells)
  - profiles.json  {sq_name: {z0, dz, prof}}  full-square 1D elevation-binned cliff share (>48 deg)
  - meta.json      list[dict]              per-window metadata (dx, lat, lon, family, climate, c_mean, stats)

Excludes ALL stereo DSMs (ArcticDEM, REMA) and ALL squares within 8 km of `exam_walk_held_pts.json`.
"""
import io
import json
import lzma
import math
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import lv_walk_inputs as I  # noqa: E402

DSM_MARKERS = ("arcticdem", "rema", "stereo", "surface_model", "arc7", "ant-")


def crop_quality(crop, dx):
    """Return (hf_ratio, tin3):
    - hf_ratio = rms(h - gauss(h,1)) / rms(gauss(h,1) - gauss(h,4)): true native lidar >= 0.175;
      bicubic-upsampled photogrammetry (e.g. Swiss >2000m) drops to 0.08-0.16.
    - tin3: fraction of steep (>12 deg) pixels whose 3x3 max |Laplacian| < 0.015*dx (catches TIN-filled gaps)."""
    h = np.asarray(crop, np.float64)
    hp1 = (h - nd.gaussian_filter(h, 1.0, mode="mirror"))[16:-16, 16:-16]
    hp4 = (nd.gaussian_filter(h, 1.0, mode="mirror") - nd.gaussian_filter(h, 4.0, mode="mirror"))[16:-16, 16:-16]
    hf = float(np.sqrt((hp1 ** 2).mean()) / max(np.sqrt((hp4 ** 2).mean()), 1e-6))
    gy, gx = np.gradient(h, float(dx))
    sl = np.degrees(np.arctan(np.hypot(gx, gy)))[16:-16, 16:-16]
    lap = np.abs(nd.laplace(h))[16:-16, 16:-16]
    steep = sl > 12.0
    if steep.mean() > 0.05:
        lap3 = nd.maximum_filter(lap, size=3)
        tin3 = float((lap3[steep] < 0.015 * float(dx)).mean())
    else:
        tin3 = 0.0
    return hf, tin3


def is_dsm_meta(meta, name=""):
    """True if this square comes from a stereo surface model (ArcticDEM / REMA) rather than bare-earth lidar."""
    if meta.get("surface_model") or meta.get("dsm"):
        return True
    blob = " ".join([
        str(name), str(meta.get("site", "")), str(meta.get("source", "")),
        str(meta.get("title", "")), str(meta.get("licence", "")),
    ]).lower()
    if any(k in blob for k in ("arcticdem", "rema", "stereo dsm", "polar geospatial")):
        return True
    low = str(name).lower()
    if "-arc-" in low or "-ant-" in low or low.startswith(("arc-", "ant-")):
        return True
    return False


def load_compact_square(q_path):
    """Unpack one `.q.npz.xz` or `.q.npz` square into (h float32, mask_bad bool, meta dict)."""
    p = Path(q_path)
    raw = lzma.decompress(p.read_bytes()) if p.suffix == ".xz" else p.read_bytes()
    z = np.load(io.BytesIO(raw))
    shape = tuple(int(v) for v in z["shape"])
    q = np.concatenate([z["first"].astype(np.int64)[:, None], z["dq"].astype(np.int64)], axis=1).cumsum(axis=1)
    void = np.unpackbits(z["void_bits"])[:int(np.prod(shape))].reshape(shape).astype(bool)
    h = np.where(void, np.nan, q * float(z["step"]) + float(z["base"])).astype(np.float32)

    bad = np.zeros(shape, dtype=bool)
    for kind in ("mask", "landcover"):
        if f"{kind}_bits" in z.files:
            ms = tuple(int(v) for v in z[f"{kind}_shape"])
            m = np.unpackbits(z[f"{kind}_bits"])[:int(np.prod(ms))].reshape(ms).astype(bool)
            if ms == shape:
                bad |= m
    stem = p.name[:-len(".q.npz.xz")] if p.name.endswith(".q.npz.xz") else p.name[:-len(".q.npz")]
    jp = p.with_name(f"{stem}.json")
    meta = json.loads(jp.read_text()) if jp.exists() else {"site": stem}
    return h, bad, meta, stem


def primary_family(meta):
    fams = meta.get("families") or ([meta["family"]] if meta.get("family") else [])
    for f in fams:
        nf = I.norm_family(f)
        if nf:
            return nf
    return ""


def pack_square_array(h, bad_mask, meta, sq_name, dx=None, allow_held=False, max_grain=0.05,
                      max_per_sq=12, rng=None):
    """Extract clean 4x detail windows from one lidar square array `h` [H, W] at spacing `dx`.
    Returns (windows_list, profile_dict, reason_str)."""
    if is_dsm_meta(meta, sq_name):
        return [], None, "dsm_excluded"

    lat = meta.get("lat")
    lon = meta.get("lon")
    if not allow_held and lat is not None and lon is not None and I.excluded_region(lat, lon):
        return [], None, "held_excluded"

    dx = float(dx if dx is not None else meta.get("dx_m", meta.get("dx", 2.0)))
    h = np.asarray(h, dtype=np.float32)
    if h.ndim != 2 or min(h.shape) < I.PAD:
        return [], None, "too_small"

    ok = np.isfinite(h)
    if ok.mean() < 0.55:
        return [], None, "too_void"

    grain = I.flat_steps(np.where(np.abs(h) > 0.05, h, np.nan))
    relief = float(np.nanmax(h) - np.nanmin(h))
    # Quantized 2 m .q.npz.xz flat plains (<60 m relief) naturally have 0.05-0.15 flat steps; keep them!
    eff_grain_lim = 0.16 if (dx >= 1.5 and relief < 60.0) else max_grain
    if grain >= eff_grain_lim:
        return [], None, "grain_fail"

    H, W = h.shape
    bad = np.zeros((H, W), dtype=bool) if bad_mask is None else np.asarray(bad_mask, dtype=bool)
    if bad.shape != (H, W):
        # Nearest-neighbor upsample if mask came from a coarser grid (e.g., 2m mask on 1m square)
        ry = max(1, H // bad.shape[0])
        rx = max(1, W // bad.shape[1])
        bad = np.repeat(np.repeat(bad, ry, axis=0), rx, axis=1)[:H, :W]

    # Compute full-square 1D elevation-binned cliff profile once
    prof = I.square_beds_profile(h, dx)

    # Climate lookup (optional if WorldClim present)
    clim = None
    if lat is not None and lon is not None and np.isfinite(lat) and np.isfinite(lon):
        try:
            t, sd, pr = I.climate_at(float(lat), float(lon))
            if np.isfinite(t) and np.isfinite(sd) and np.isfinite(pr):
                clim = [round(t, 2), round(sd, 2), round(pr, 1)]
        except Exception:
            clim = None
    fam = primary_family(meta)

    # Candidate grid of 384x384 crops covering the square cleanly
    stride = 320 if min(H, W) >= 1600 else 256
    ys = list(range(0, H - I.PAD + 1, stride))
    xs = list(range(0, W - I.PAD + 1, stride))
    if ys and ys[-1] != H - I.PAD:
        ys.append(H - I.PAD)
    if xs and xs[-1] != W - I.PAD:
        xs.append(W - I.PAD)

    cands = []
    for y0 in ys:
        for x0 in xs:
            sub_ok = ok[y0:y0 + I.PAD, x0:x0 + I.PAD]
            if not sub_ok.all():
                continue
            sub_bad = bad[y0:y0 + I.PAD, x0:x0 + I.PAD]
            core_bad = float(sub_bad[I.I0:I.I0 + I.WIN, I.I0:I.I0 + I.WIN].mean())
            if core_bad > 0.02 or float(sub_bad.mean()) > 0.05:
                continue
            crop = h[y0:y0 + I.PAD, x0:x0 + I.PAD].astype(np.float64)
            rel = float(crop.std())
            if rel < 0.01 * dx:
                continue
            # Reject bicubic-upsampled photogrammetry (hf < 0.175 on <=1m) & TIN-triangulated shadow gaps (tin3 >= 0.025)
            hf, tin3 = crop_quality(crop[I.I0:I.I0 + I.WIN, I.I0:I.I0 + I.WIN], dx)
            if dx <= 1.05 and hf < 0.175:
                continue
            if tin3 >= 0.025:
                continue
            cands.append((y0, x0, rel))

    if not cands:
        return [], None, "no_clean_crops"

    # Stratified subsample if more clean crops than max_per_sq: keep top-relief + diverse random
    if len(cands) > max_per_sq:
        if rng is None:
            rng = np.random.default_rng(abs(hash(sq_name)) % (2 ** 32))
        cands.sort(key=lambda t: t[2], reverse=True)
        n_top = max(2, max_per_sq // 2)
        chosen = list(cands[:n_top])
        rest = cands[n_top:]
        pick = rng.choice(len(rest), size=min(max_per_sq - len(chosen), len(rest)), replace=False)
        for idx in sorted(pick):
            chosen.append(rest[int(idx)])
        cands = chosen

    windows = []
    for k_idx, (y0, x0, _) in enumerate(cands):
        crop = h[y0:y0 + I.PAD, x0:x0 + I.PAD].astype(np.float64)
        coarse = crop.reshape(I.BOX, I.C, I.BOX, I.C).mean((1, 3))
        u4 = I.up4_np(coarse)
        res = (crop - u4)[I.I0:I.I0 + I.WIN, I.I0:I.I0 + I.WIN]
        if not np.isfinite(res).all():
            continue
        res_rms = float(np.sqrt((res ** 2).mean()))
        if res_rms > 60.0 * dx:   # reject lidar spike / cliff glitch >60 cells vertical jump
            continue
        c_mean = float(coarse.mean())
        coarse_c = (coarse - c_mean).astype(np.float32)
        area = I.drain_log10_cells(coarse).astype(np.float16)
        gy, gx = np.gradient(crop[I.I0:I.I0 + I.WIN, I.I0:I.I0 + I.WIN], dx)
        sl = np.degrees(np.arctan(np.hypot(gx, gy)))
        windows.append({
            "res0": res.astype(np.float16),
            "coarse": coarse_c,
            "area": area,
            "meta": {
                "name": f"{sq_name}_w{k_idx:02d}",
                "sq": sq_name,
                "dx": round(dx, 4),
                "lat": round(float(lat), 5) if lat is not None else None,
                "lon": round(float(lon), 5) if lon is not None else None,
                "family": fam,
                "climate": clim,
                "c_mean": round(c_mean, 3),
                "y0": int(y0),
                "x0": int(x0),
                "grain": round(grain, 4),
                "res_rms": round(res_rms, 4),
                "slope_p90": round(float(np.percentile(sl, 90)), 1),
                "over45": round(float((sl > 45.0).mean()), 4),
            },
        })
    if not windows:
        return [], None, "all_crops_rejected"
    return windows, prof, "ok"


def pack_compact_file(q_path, allow_held=False, max_grain=0.05, max_per_sq=10):
    try:
        h, bad, meta, stem = load_compact_square(q_path)
    except Exception as e:
        return [], None, f"load_err:{type(e).__name__}"
    return pack_square_array(h, bad, meta, stem, allow_held=allow_held, max_grain=max_grain, max_per_sq=max_per_sq)


def write_shard(out_dir, tag, idx, items, profiles):
    """Write memory-mappable shard directory `lv_walk-<tag>-<idx:03d>/`."""
    d = Path(out_dir) / f"lv_walk-{tag}-{idx:03d}"
    d.mkdir(parents=True, exist_ok=True)
    res0 = np.stack([it["res0"] for it in items]).astype(np.float16)
    coarse = np.stack([it["coarse"] for it in items]).astype(np.float32)
    area = np.stack([it["area"] for it in items]).astype(np.float16)
    meta = [it["meta"] for it in items]
    used_sqs = {m["sq"] for m in meta}
    profs = {k: v for k, v in profiles.items() if k in used_sqs}
    np.save(d / "res0.npy", res0)
    np.save(d / "coarse.npy", coarse)
    np.save(d / "area.npy", area)
    (d / "profiles.json").write_text(json.dumps(profs) + "\n")
    (d / "meta.json").write_text(json.dumps(meta) + "\n")
    return d
