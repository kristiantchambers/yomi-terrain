#!/usr/bin/env python3
"""Unified 240 m -> 30 m (`lv30-v2`) dataset packer for BOTH bare-earth lidar (`is_lidar=1`) and global bare-earth
Copernicus (`is_lidar=0`, including paired US/Europe footprints to eliminate H1 geography confounding).

Storage format per shard directory (`lv30-<tag>-<k>/`):
  res0.npy    (N, 256, 256) float16  ground30 - up240(s240)[I0:I0+256]  (<0.06 m precision even on Everest!)
  s240.npy    (N,  64,  64) float32  real unreflected 15.36 km @ 240 m skeleton (mean-centered per box? NO: true metres!)
  area240.npy (N,  64,  64) float16  log10(D8 upstream area in m^2, cell_m2=57600) on s240
  meta.json   list of dicts: {name, family, climate:[T,sd,P], lonlat:[lon,lat], is_lidar, paired_geo, kind, stats}

Key critic fixes built in:
  - B5/S1: 10 km lidar tiles get REAL unreflected 15.36 km outer rings warped from cop240_global.tif (rim mean-matched!).
  - B7:    Unified excluded_region(lat, lon) excludes ALL 12 HOLD 1-deg boxes + exam30 squares + 15 km buffer.
  - H1:    Paired US/Europe Copernicus windows tagged paired_geo=1 break the is_lidar geography confound.
  - H6:    Applies exact GDAL scales/offsets to earth30 + adds earth30/drain deltas; reads climate via lv30_inputs.climate_at.
  - B2/S2: Retains coastal/shoreline windows so water_coast_mask trains natural coasts without +5 m cliffs.

    build/td-venv/bin/python runtime/tdrt/tools/train/lv30_data.py --selftest
    build/td-venv/bin/python runtime/tdrt/tools/train/lv30_data.py --cop --out build/td-train/lv30-cop --workers 10
    build/td-venv/bin/python runtime/tdrt/tools/train/lv30_data.py --lidar build/td-train/pillar-lidar --out build/td-train/lv30-pillars
"""
import argparse
import hashlib
import json
import math
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject, transform as rio_transform, transform_bounds
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

import lv30_inputs as I  # noqa: E402
import lv30_mosaic as M  # noqa: E402

EARTH30 = REPO / "build/sources-1920/earth30"
MOSAIC_DEFAULT = REPO / "build/td-train/cop240_global.tif"
STEREO = re.compile(r"^a7-.+-(arcr|antr)\d*-\d+$")
TILE_RE = re.compile(r"_([NS])(\d\d)_00_([EW])(\d\d\d)_00_")

# Approximate US/Europe/NZ/JP lidar coverage boxes for tagging paired_geo=1 on Copernicus tiles (H1)
LIDAR_REGIONS = [
    (24.0, 50.0, -125.0, -66.0),  # CONUS
    (41.0, 71.0, -10.0, 26.0),    # Western/Central/Northern Europe
    (-47.0, -34.0, 166.0, 179.0), # New Zealand
    (30.0, 46.0, 129.0, 146.0),   # Japan
]


def in_lidar_region(lat, lon):
    return any(la0 <= lat <= la1 and lo0 <= lon <= lo1 for la0, la1, lo0, lo1 in LIDAR_REGIONS)


def clean_cop30(g):
    """Remove Copernicus lone radar spikes (>10 m above/below all 8 neighbors) and shallow pits (<10 m, <=100 cells)."""
    from skimage.morphology import reconstruction
    g = np.asarray(g, np.float32)
    p = np.pad(g, 1, mode="edge")
    nb = np.stack([p[1 + di:p.shape[0] - 1 + di, 1 + dj:p.shape[1] - 1 + dj]
                   for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj])
    hi, lo = nb.max(0), nb.min(0)
    g = np.where(g > hi + 10.0, hi, np.where(g < lo - 10.0, lo, g))
    # Only run morphological pit-fill if there are actual interior local minima (fast check!)
    interior_min = (g[1:-1, 1:-1] < lo[1:-1, 1:-1] - 0.05)
    if interior_min.any():
        seed = g.copy()
        seed[1:-1, 1:-1] = float(g.max())
        filled = reconstruction(seed, g, method="erosion").astype(np.float32)
        dep = filled - g
        lab, n = ndimage.label(dep > 0.05)
        if n:
            idx = np.arange(1, n + 1)
            shallow = (ndimage.maximum(dep, lab, idx) < 10.0) & (ndimage.sum(np.ones_like(dep, dtype=np.int32), lab, idx) <= 100)
            keep = np.concatenate([[False], shallow])[lab]
            g = np.where(keep, filled, g)
    return g.astype(np.float64)


def grain75(h75):
    """Check staircase grain at 7.5 m (same rule as level_data.py)."""
    shares = []
    for g in (h75, h75.T):
        step, wide = g[:, 2:-1] - g[:, 1:-2], (g[:, 3:] - g[:, :-3]) / (3 * 7.5)
        on = np.isfinite(step) & np.isfinite(wide) & (np.abs(wide) > 0.05)
        if on.sum() > 1000:
            shares.append(float((np.abs(step[on]) < 0.01).mean()))
    return max(shares) if shares else 0.0


def _window_stats(g30, res0):
    gy, gx = np.gradient(g30, I.DX)
    sl = np.degrees(np.arctan(np.hypot(gx, gy)))
    return {
        "res_rms": round(float(np.sqrt(np.mean(res0 ** 2))), 2),
        "p90_slope": round(float(np.percentile(sl, 90)), 2),
        "over35": round(float((sl > 35.0).mean()), 4),
        "over45": round(float((sl > 45.0).mean()), 4),
        "coast_frac": round(float((g30 <= 0.5).mean()), 4),
    }


def pack_lidar_tile(tile_path, mosaic_ds, allow_held=False, max_grain=0.05):
    """Pack 1 clean 256x256 @ 30 m window from a 7.5 m bare-earth lidar tile with real unreflected 15.36 km
    outer ring warped from cop240_global.tif (rim mean-matched!). Returns list of window dicts (0 or 1) and reason."""
    p = Path(tile_path)
    if STEREO.match(p.stem):
        return [], "stereo"
    try:
        z = np.load(p, allow_pickle=True)
        q = z["q"].astype(np.float64)
        h75 = np.where(q < 0, np.nan, q * float(z["step"]) + float(z["base"]))
        crs = str(z["crs"].item() if hasattr(z["crs"], "item") else z["crs"])
        bounds = np.asarray(z["bounds"], dtype=np.float64)  # (left, bottom, right, top)
        fam = I.norm_family(str(z["families"][0]) if "families" in z.files and len(z["families"]) else "")
    except Exception as e:
        return [], f"unread:{e}"

    # Tile center lon/lat for geo-exclusion & climate
    cx, cy = 0.5 * (bounds[0] + bounds[2]), 0.5 * (bounds[1] + bounds[3])
    try:
        lons, lats = rio_transform(crs, "EPSG:4326", [cx], [cy])
        lon, lat = float(lons[0]), float(lats[0])
    except Exception as e:
        return [], f"crs:{e}"

    if not allow_held and I.excluded_region(lat, lon):
        return [], "held_excluded"

    if grain75(h75) > max_grain:
        return [], "grainy"

    # Downsample 7.5 m -> 30 m by exact 4x4 area mean
    H30, W30 = h75.shape[0] // 4, h75.shape[1] // 4
    if H30 < I.WIN or W30 < I.WIN:
        return [], f"small:{H30}x{W30}"
    with np.errstate(all="ignore"):
        g30_full = np.nanmean(h75[:H30 * 4, :W30 * 4].reshape(H30, 4, W30, 4), axis=(1, 3))
    known = np.isfinite(g30_full)
    if known.mean() < 0.96:
        return [], "void"

    # Pick 1 deterministic offset (aligned to 8-cell 240 m grid if possible) inside the tile with minimal void
    rng_seed = int(hashlib.md5(p.stem.encode()).hexdigest()[:8], 16)
    max_i = H30 - I.WIN
    max_j = W30 - I.WIN
    best = None
    cands_ij = [(max_i // 2, max_j // 2), (0, 0), (max_i, max_j), (0, max_j), (max_i, 0)]
    if max_i > 8 and max_j > 8:
        cands_ij.insert(0, ((rng_seed % (max_i + 1)), ((rng_seed >> 10) % (max_j + 1))))
    for ii, jj in cands_ij:
        vfrac = float((~known[ii:ii + I.WIN, jj:jj + I.WIN]).mean())
        if vfrac <= 0.02:
            best = (ii, jj)
            break
    if best is None:
        return [], "void_crop"
    i0, j0 = best
    g30 = g30_full[i0:i0 + I.WIN, j0:j0 + I.WIN].copy()
    if not np.isfinite(g30).all():
        med = float(np.nanmedian(g30))
        g30 = np.where(np.isfinite(g30), g30, med)

    # Exact world bounds of the 256x256 (7.68 km) window and its 64x64 (15.36 km) 240 m box
    left_win = float(bounds[0]) + j0 * I.DX
    top_win = float(bounds[3]) - i0 * I.DX
    left_box = left_win - I.MARGIN * I.DX240
    top_box = top_win + I.MARGIN * I.DX240

    # 1) Warp real 64x64 @ 240 m outer ring from cop240_global.tif (unreflected, B5/S1 fix!)
    s240_ext = M.sample_box_240(mosaic_ds, crs, left_box, top_box, I.DX240, I.BOX240)

    # 2) Compute exact 240 m area means from the lidar tile wherever the lidar tile covers a 240 m cell
    s240_lid = np.full((I.BOX240, I.BOX240), np.nan, dtype=np.float64)
    # Center 32x32 (rows 16..48, cols 16..48) ALWAYS exact 8x8 mean of g30!
    s240_lid[I.MARGIN:I.MARGIN + 32, I.MARGIN:I.MARGIN + 32] = g30.reshape(32, 8, 32, 8).mean((1, 3))
    # Also fill any extra full 8x8 blocks available inside g30_full beyond the 256x256 crop
    for r in range(I.BOX240):
        ri = i0 + (r - I.MARGIN) * I.C
        if ri < 0 or ri + I.C > H30:
            continue
        for c in range(I.BOX240):
            if I.MARGIN <= r < I.MARGIN + 32 and I.MARGIN <= c < I.MARGIN + 32:
                continue
            cj = j0 + (c - I.MARGIN) * I.C
            if cj < 0 or cj + I.C > W30:
                continue
            blk = g30_full[ri:ri + I.C, cj:cj + I.C]
            if np.isfinite(blk).mean() > 0.75:
                s240_lid[r, c] = float(np.nanmean(blk))

    # Mean-match external Copernicus 240 m to lidar on the overlapping cells so there's zero datum step!
    has_lid = np.isfinite(s240_lid)
    ext_valid = (s240_ext != 0.0) | (np.nanmedian(s240_lid) < 5.0)
    ov = has_lid & ext_valid
    if ov.sum() >= 64:
        datum_shift = float(np.median(s240_lid[ov] - s240_ext[ov]))
        if abs(datum_shift) > 120.0:
            # Extreme ellipsoid/geoid mismatch or bad CRS -> skip safely
            return [], f"datum_misfit:{datum_shift:.1f}"
        s240 = np.where(has_lid, s240_lid, s240_ext + datum_shift)
    else:
        # Rare fallback (ocean island outside mosaic): edge-pad lidar cleanly
        s240 = s240_lid.copy()
        idx = ndimage.distance_transform_edt(~has_lid, return_distances=False, return_indices=True)
        s240 = s240[tuple(idx)]

    skel30 = I.up240_np(s240)[I.I0:I.I0 + I.WIN, I.I0:I.I0 + I.WIN]
    res0 = (g30 - skel30).astype(np.float32)
    if not np.isfinite(res0).all() or float(np.abs(res0).max()) > 1200.0:
        return [], "extreme_res"
    area240 = np.log10(I.area240_m2(s240)).astype(np.float16)
    clim = list(I.climate_at(lat, lon))
    st = _window_stats(g30, res0)
    kind = 1 if st["p90_slope"] >= 15.0 or st["over35"] >= 0.02 else 0
    return [{
        "res0": res0.astype(np.float16),
        "s240": s240.astype(np.float32),
        "area240": area240,
        "meta": {
            "name": p.stem,
            "family": fam,
            "climate": [round(v, 3) for v in clim],
            "lonlat": [round(lon, 4), round(lat, 4)],
            "is_lidar": 1,
            "paired_geo": 1,
            "kind": kind,
            "stats": st,
        },
    }], "ok"


def pack_cop_tile(args):
    """Pack uniform + rough + coastal 256x256 @ 30 m windows from one local bare-earth earth30 1-deg tile."""
    tif_path, drain_path, per_tile, allow_held = args
    p = Path(tif_path)
    mt = TILE_RE.search(p.name)
    if not mt:
        return [], "bad_name"
    key = f"{mt.group(1)}{mt.group(2)}_00_{mt.group(3)}{mt.group(4)}"
    lat0 = int(mt.group(2)) * (1 if mt.group(1) == "N" else -1)
    lon0 = int(mt.group(4)) * (1 if mt.group(3) == "E" else -1)
    lat_c, lon_c = lat0 + 0.5, lon0 + 0.5
    is_held = I.excluded_region(lat_c, lon_c)
    if not allow_held and is_held:
        return [], "held_excluded"
    if allow_held and not is_held:
        return [], "not_held"

    zone = int((lon_c + 180.0) // 6.0) + 1
    utm = f"EPSG:{32600 + zone if lat_c >= 0 else 32700 + zone}"
    try:
        with rasterio.open(p) as s:
            if not s.tags().get("BARE_EARTH"):
                return [], "not_bare"
            sc = float(s.scales[0]) if s.scales and s.scales[0] else 1.0
            of = float(s.offsets[0]) if s.offsets else 0.0
            src = s.read(1).astype(np.float32) * sc + of
            st, scrs, nod = s.transform, s.crs, s.nodata
        if nod is not None and np.isfinite(nod):
            src[src == nod * sc + of] = np.nan
        if drain_path and Path(drain_path).exists():
            with rasterio.open(drain_path) as ds:
                dsc = float(ds.scales[0]) if ds.scales and ds.scales[0] else 1.0
                dof = float(ds.offsets[0]) if ds.offsets else 0.0
                darr = ds.read(1).astype(np.float32) * dsc + dof
                if darr.shape == src.shape:
                    src = src + darr
    except Exception as e:
        return [], f"unread:{e}"

    src[(src < -1000.0) | (src > 10000.0)] = np.nan
    H_src, W_src = src.shape
    known_src = np.isfinite(src)
    if known_src.mean() < 0.25:
        return [], "little_data"

    # Fast 4x coarse candidate scan in native geographic grid -> reproject ONLY the 2..3 chosen 512x512 UTM boxes!
    # This is ~30x faster than reprojecting the full 3600x3600 1-deg GeoTIFF!
    src4 = np.where(known_src[::4, ::4], src[::4, ::4], 0.0).astype(np.float32)
    kn4 = known_src[::4, ::4]
    dy_m = abs(st.e) * 4.0 * 111320.0
    dx_m = abs(st.a) * 4.0 * 111320.0 * max(math.cos(math.radians(lat_c)), 0.15)
    gy4, gx4 = np.gradient(src4, dy_m, dx_m)
    sl4 = np.degrees(np.arctan(np.hypot(gx4, gy4)))

    # Box half-size in native 4x pixels (8.2 km margin guarantees full 15.36 km rotated UTM 512x512 box inside tile)
    pad_y4 = int(math.ceil(8400.0 / max(dy_m, 1.0)))
    pad_x4 = int(math.ceil(8400.0 / max(dx_m, 1.0)))
    win_y4 = max(16, int(round(7680.0 / max(dy_m, 1.0))))
    win_x4 = max(16, int(round(7680.0 / max(dx_m, 1.0))))
    h4, w4 = src4.shape
    if h4 < 2 * pad_y4 + 8 or w4 < 2 * pad_x4 + 8:
        return [], "small"

    cands = []
    for cy4 in range(pad_y4, h4 - pad_y4, win_y4):
        for cx4 in range(pad_x4, w4 - pad_x4, win_x4):
            y0, y1 = cy4 - pad_y4, cy4 + pad_y4
            x0, x1 = cx4 - pad_x4, cx4 + pad_x4
            if kn4[y0:y1, x0:x1].mean() < 0.96:
                continue
            hy, hx = win_y4 // 2, win_x4 // 2
            gw = src4[cy4 - hy:cy4 + hy, cx4 - hx:cx4 + hx]
            sea_frac = float((gw <= 0.5).mean())
            if sea_frac > 0.85:
                continue  # skip open ocean
            is_coast = 0.08 <= sea_frac <= 0.80
            p90 = float(np.percentile(sl4[cy4 - hy:cy4 + hy, cx4 - hx:cx4 + hx], 90))
            wlon = float(st.c + (cx4 * 4.0) * st.a)
            wlat = float(st.f + (cy4 * 4.0) * st.e)
            cands.append((p90, is_coast, wlon, wlat, cy4, cx4))
    if not cands:
        return [], "no_win"

    seed = int(hashlib.md5(key.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    picked = []
    used = set()
    # 1) Uniform ("as the land is") sample
    u_idx = int(rng.integers(0, len(cands)))
    picked.append((0, cands[u_idx]))
    used.add(u_idx)
    # 2) Coastal window if available (1 in 2 coastal tiles)
    coasts = [idx for idx, c in enumerate(cands) if c[1] and idx not in used]
    if coasts and (seed % 2 == 0):
        ci = coasts[int(rng.integers(0, len(coasts)))]
        picked.append((2, cands[ci]))
        used.add(ci)
    # 3) Steepest rough windows up to per_tile
    rest = sorted([(cands[idx][0], idx) for idx in range(len(cands)) if idx not in used and cands[idx][0] >= 6.0], reverse=True)
    for _, idx in rest[:max(0, per_tile - len(picked))]:
        picked.append((1, cands[idx]))
        used.add(idx)

    paired = int(in_lidar_region(lat_c, lon_c))
    half_m = 0.5 * I.PAD30 * I.DX  # 256 * 30 = 7680 m
    out = []
    for kind, (p90, is_coast, wlon, wlat, cy4, cx4) in picked:
        if not allow_held and I.excluded_region(wlat, wlon):
            continue
        xs, ys = rio_transform("EPSG:4326", utm, [wlon], [wlat])
        bx_left = float(xs[0]) - half_m
        bx_top = float(ys[0]) + half_m
        # Slice only the local ~650x650 neighborhood of src so GDAL doesn't copy 52 MB per window!
        r0 = max(0, (cy4 - pad_y4 - 4) * 4)
        r1 = min(H_src, (cy4 + pad_y4 + 4) * 4)
        c0 = max(0, (cx4 - pad_x4 - 4) * 4)
        c1 = min(W_src, (cx4 + pad_x4 + 4) * 4)
        sub = np.ascontiguousarray(src[r0:r1, c0:c1])
        sub_st = rasterio.Affine(st.a, st.b, st.c + c0 * st.a, st.d, st.e, st.f + r0 * st.e)
        box_f32 = np.full((I.PAD30, I.PAD30), np.nan, dtype=np.float32)
        reproject(sub, box_f32, src_transform=sub_st, src_crs=scrs,
                  dst_transform=from_origin(bx_left, bx_top, I.DX, I.DX), dst_crs=utm,
                  resampling=Resampling.average, src_nodata=np.nan, dst_nodata=np.nan)
        if np.isfinite(box_f32).mean() < 0.96:
            continue
        if not np.isfinite(box_f32).all():
            med = float(np.nanmedian(box_f32))
            box_f32 = np.where(np.isfinite(box_f32), box_f32, med)
        box = clean_cop30(box_f32)
        s240 = box.reshape(I.BOX240, I.C, I.BOX240, I.C).mean((1, 3))
        g30 = box[I.I0:I.I0 + I.WIN, I.I0:I.I0 + I.WIN]
        skel30 = I.up240_np(s240)[I.I0:I.I0 + I.WIN, I.I0:I.I0 + I.WIN]
        res0 = (g30 - skel30).astype(np.float32)
        if not np.isfinite(res0).all() or float(np.abs(res0).max()) > 1200.0:
            continue
        area240 = np.log10(I.area240_m2(s240)).astype(np.float16)
        clim = list(I.climate_at(wlat, wlon))
        out.append({
            "res0": res0.astype(np.float16),
            "s240": s240.astype(np.float32),
            "area240": area240,
            "meta": {
                "name": f"cop-{key}-{cy4}-{cx4}",
                "family": "",
                "climate": [round(v, 3) for v in clim],
                "lonlat": [round(wlon, 4), round(wlat, 4)],
                "is_lidar": 0,
                "paired_geo": paired,
                "kind": kind,
                "stats": _window_stats(g30, res0),
            },
        })
    return out, "ok"


def write_shard(out_dir, tag, idx, items):
    d = Path(out_dir) / f"lv30-{tag}-{idx:03d}"
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "res0.npy", np.stack([x["res0"] for x in items]))
    np.save(d / "s240.npy", np.stack([x["s240"] for x in items]))
    np.save(d / "area240.npy", np.stack([x["area240"] for x in items]))
    (d / "meta.json").write_text(json.dumps([x["meta"] for x in items], indent=1) + "\n")
    return d


def selftest():
    t0 = time.time()
    # 1) Test lidar tile packing with cop240_global.tif
    lid_candidates = sorted((REPO / "build/td-train/pillar-lidar").glob("*.npz")) + sorted((REPO / "build/td-train/held-trial/held").glob("*.npz"))
    lid_ok = 0
    with rasterio.open(MOSAIC_DEFAULT) as mds:
        for p in lid_candidates:
            items, why = pack_lidar_tile(p, mds, allow_held=True)
            if items:
                it = items[0]
                assert it["res0"].shape == (256, 256) and it["s240"].shape == (64, 64) and it["area240"].shape == (64, 64)
                assert np.isfinite(it["res0"]).all() and np.isfinite(it["s240"]).all()
                print(f"  lidar OK: {it['meta']['name']} fam={it['meta']['family']} clim={it['meta']['climate']} stats={it['meta']['stats']}")
                lid_ok += 1
                if lid_ok >= 2:
                    break
    assert lid_ok >= 1, "No lidar tile passed selftest"

    # 2) Test Copernicus tile packing (Grand Canyon N36_00_W113 with drain delta + scale=0.5)
    gc = EARTH30 / "Copernicus_DSM_COG_10_N36_00_W113_00_DEM.tif"
    gc_dr = EARTH30 / "drain" / gc.name
    items, why = pack_cop_tile((str(gc), str(gc_dr) if gc_dr.exists() else "", 3, True))
    assert items, f"GC cop failed: {why}"
    it = items[0]
    assert 800 < float(it["s240"].mean()) < 2200, f"GC elevation wrong (scale bug?): {it['s240'].mean()}"
    print(f"  cop OK:   {it['meta']['name']} s240_mean={it['s240'].mean():.1f}m clim={it['meta']['climate']} stats={it['meta']['stats']}")
    print(f"lv30_data selftest OK in {time.time() - t0:.1f}s!")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--cop", action="store_true", help="pack local earth30 global bare-earth Copernicus tiles")
    ap.add_argument("--lidar", default="", help="pack a local directory of 7.5 m lidar .npz tiles")
    ap.add_argument("--mosaic", default=str(MOSAIC_DEFAULT))
    ap.add_argument("--out", default=str(REPO / "build/td-train/lv30-cop"))
    ap.add_argument("--tag", default="cop")
    ap.add_argument("--per-tile", type=int, default=3)
    ap.add_argument("--shard", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--stride", type=int, default=1, help="take every N-th Copernicus tile (for fast global stratification)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--allow-held", action="store_true")
    a = ap.parse_args()

    if a.selftest:
        selftest()
        return

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    buf, shard_idx, total, reasons = [], 0, 0, {}

    def flush(force=False):
        nonlocal buf, shard_idx, total
        while len(buf) >= a.shard or (force and buf):
            take = buf[:a.shard]
            buf = buf[a.shard:]
            write_shard(out, a.tag, shard_idx, take)
            shard_idx += 1
            total += len(take)

    if a.cop:
        drain_dir = EARTH30 / "drain"
        tifs = sorted(EARTH30.glob("*.tif"))
        if a.stride > 1:
            tifs = tifs[::a.stride]
        if a.limit > 0:
            tifs = tifs[:a.limit]
        jobs = [(str(p), str(drain_dir / p.name) if (drain_dir / p.name).exists() else "", a.per_tile, a.allow_held) for p in tifs]
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            for k, (items, why) in enumerate(ex.map(pack_cop_tile, jobs, chunksize=8), 1):
                reasons[why] = reasons.get(why, 0) + 1
                buf.extend(items)
                flush(False)
                if k % 500 == 0:
                    print(f"cop: {k}/{len(jobs)} tiles -> {total + len(buf)} windows ({time.time() - t0:.1f}s)", flush=True)
        flush(True)
    elif a.lidar:
        tiles = sorted(Path(a.lidar).glob("*.npz"))
        if a.limit > 0:
            tiles = tiles[:a.limit]
        with rasterio.open(a.mosaic) as mds:
            for k, p in enumerate(tiles, 1):
                items, why = pack_lidar_tile(p, mds, allow_held=a.allow_held)
                reasons[why] = reasons.get(why, 0) + 1
                buf.extend(items)
                flush(False)
        flush(True)

    summary = {"tag": a.tag, "windows": total, "shards": shard_idx, "reasons": reasons, "seconds": round(time.time() - t0, 1)}
    (out / f"summary-{a.tag}.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("DONE:", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
