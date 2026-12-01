#!/usr/bin/env python3
"""Public-Domain (CC0) USGS 3DEP 1/3 arc-sec (~10 m) -> lv30 Bare-Earth LiDAR Packer (`stage_f/pack_3dep_lv30.py`).

Packs commercial-clean CONUS / Puerto Rico / Hawaii USGS 3DEP 10 m bare-earth GeoTIFFs
(ZERO Alaska IFSAR, ZERO WorldClim, ZERO non-commercial sources) into exact `lv30` shards:
  res0.npy    (N, 256, 256) float16   g30 - up240(s240)[128:384, 128:384]
  s240.npy    (N,  64,  64) float32   exact 15.36 km @ 240 m unreflected LiDAR skeleton
  area240.npy (N,  64,  64) float16   log10(D8 upstream area in m^2)
  meta.json   commercial-clean metadata (is_lidar=1, paired_geo=1, climate=[0,0,0])

Because each 1-deg x 1-deg USGS 3DEP tile spans ~111 km x 85-104 km at ~10 m, every
15.36 km x 15.36 km (512 x 512 @ 30 m) UTM box fits 100% inside the LiDAR tile itself
with exact area-mean anti-aliasing (`Resampling.average`), zero datum mismatch, and zero
outer-ring mosaic dependency!

    # Pack local tile(s):
    python stage_f/pack_3dep_lv30.py --input-dir build/test_3dep --out build/test_3dep_shards --tiles n38w110

    # Stream curated Moab/Karst/Badlands manifest directly from Drive (deletes each raw TIFF after packing):
    python stage_f/pack_3dep_lv30.py --rclone-src gdrive:pilgrim-terrain-train/sources/earth10 \\
        --out build/lv30_3dep_shards --manifest curated --workers 4
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject, transform as rio_transform
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import hybrid_hydro as HH  # noqa: E402
import hygiene as HYG  # noqa: E402
import lv30_inputs as I  # noqa: E402


# Curated 100% Public-Domain (CC0) USGS 3DEP 1/3 arc-sec tiles (CONUS + Puerto Rico + Hawaii ONLY; ZERO Alaska!)
# Note: USGS 3DEP tile key `nYYwXXX` denotes the NW corner -> covers [YY-1..YY deg N, -XXX..-(XXX-1) deg E].
# Every individual window is additionally checked against I.excluded_region(margin_km=15) & HYG.in_held_boxes!
CURATED_3DEP: list[dict] = [
    # ---- Moab / Arches / Canyonlands / San Rafael Swell / Capitol Reef / Escalante (sandstone_pillars) ----
    {"key": "n39w110", "family": "sandstone_pillars", "group": "pillars", "stride_km": 6.4, "min_p90": 8.0, "max_wins": 95,
     "region": "moab_ut_island_in_the_sky"},
    {"key": "n38w110", "family": "sandstone_pillars", "group": "pillars", "stride_km": 6.4, "min_p90": 8.0, "max_wins": 95,
     "region": "canyonlands_needles_comb_ridge"},
    {"key": "n39w111", "family": "sandstone_pillars", "group": "pillars", "stride_km": 6.4, "min_p90": 8.0, "max_wins": 95,
     "region": "san_rafael_swell_goblin_valley_maze"},
    {"key": "n38w111", "family": "sandstone_pillars", "group": "pillars", "stride_km": 6.4, "min_p90": 8.0, "max_wins": 95,
     "region": "capitol_reef_waterpocket_fold"},
    {"key": "n38w112", "family": "sandstone_pillars", "group": "pillars", "stride_km": 6.4, "min_p90": 8.0, "max_wins": 90,
     "region": "grand_staircase_escalante_bryce"},
    {"key": "n39w109", "family": "sandstone_pillars", "group": "pillars", "stride_km": 7.2, "min_p90": 8.0, "max_wins": 75,
     "region": "colorado_national_monument_dolores"},
    {"key": "n38w109", "family": "sandstone_pillars", "group": "pillars", "stride_km": 7.2, "min_p90": 8.0, "max_wins": 75,
     "region": "mesa_verde_mcElmo_canyons"},
    {"key": "n37w111", "family": "sandstone_pillars", "group": "pillars", "stride_km": 6.4, "min_p90": 8.0, "max_wins": 90,
     "region": "monument_valley_navajo_mtn_tsegi"},
    {"key": "n37w110", "family": "sandstone_pillars", "group": "pillars", "stride_km": 7.2, "min_p90": 7.5, "max_wins": 80,
     "region": "canyon_de_chelly_chinle_mesas"},
    # ---- Table Mountains / Colorado Plateau Mesas & Scarps (table_mountains) ----
    {"key": "n39w108", "family": "table_mountains", "group": "table", "stride_km": 7.2, "min_p90": 8.0, "max_wins": 75,
     "region": "grand_mesa_roan_plateau_co"},
    {"key": "n39w112", "family": "table_mountains", "group": "table", "stride_km": 7.2, "min_p90": 8.0, "max_wins": 70,
     "region": "fishlake_wasatch_plateau_scarps"},
    {"key": "n39w113", "family": "table_mountains", "group": "table", "stride_km": 7.2, "min_p90": 8.0, "max_wins": 65,
     "region": "tushar_markagunt_scarps"},
    {"key": "n40w110", "family": "table_mountains", "group": "table", "stride_km": 7.2, "min_p90": 8.0, "max_wins": 75,
     "region": "tavaputs_book_cliffs_desolation"},
    {"key": "n40w111", "family": "table_mountains", "group": "table", "stride_km": 7.2, "min_p90": 8.0, "max_wins": 70,
     "region": "price_river_book_cliffs"},
    {"key": "n37w109", "family": "table_mountains", "group": "table", "stride_km": 7.2, "min_p90": 7.5, "max_wins": 70,
     "region": "shiprock_chuska_carrizo_mesas"},
    # ---- Puerto Rico Mogote Tropical Tower Karst (karst) ----
    {"key": "n19w067", "family": "karst", "group": "karst", "stride_km": 4.2, "min_p90": 7.0, "max_wins": 140,
     "region": "puerto_rico_arecibo_mogote_karst"},
    {"key": "n19w066", "family": "karst", "group": "karst", "stride_km": 4.5, "min_p90": 7.0, "max_wins": 90,
     "region": "puerto_rico_east_karst_cordillera"},
    {"key": "n19w068", "family": "karst", "group": "karst", "stride_km": 4.5, "min_p90": 7.0, "max_wins": 80,
     "region": "puerto_rico_west_mogotes"},
    # ---- Kentucky / Mammoth Cave / Highland Rim Sinkhole Karst (karst_plateau) ----
    {"key": "n38w086", "family": "karst_plateau", "group": "karst_plateau", "stride_km": 7.2, "min_p90": 5.5, "max_wins": 65,
     "region": "kentucky_mammoth_cave_karst"},
    {"key": "n38w087", "family": "karst_plateau", "group": "karst_plateau", "stride_km": 7.2, "min_p90": 5.5, "max_wins": 65,
     "region": "kentucky_green_river_karst"},
    {"key": "n37w086", "family": "karst_plateau", "group": "karst_plateau", "stride_km": 7.2, "min_p90": 5.5, "max_wins": 65,
     "region": "tennessee_cumberland_karst"},
    {"key": "n37w087", "family": "karst_plateau", "group": "karst_plateau", "stride_km": 7.2, "min_p90": 5.5, "max_wins": 65,
     "region": "kentucky_bowling_green_sinkholes"},
    # ---- Badlands (South Dakota, Theodore Roosevelt ND, Painted Desert AZ, Bisti NM) ----
    {"key": "n44w102", "family": "badlands", "group": "badlands", "stride_km": 6.4, "min_p90": 5.5, "max_wins": 80,
     "region": "sd_badlands_east_white_river"},
    {"key": "n44w103", "family": "badlands", "group": "badlands", "stride_km": 6.4, "min_p90": 5.5, "max_wins": 85,
     "region": "sd_badlands_wall_sage_creek"},
    {"key": "n43w103", "family": "badlands", "group": "badlands", "stride_km": 7.2, "min_p90": 5.5, "max_wins": 70,
     "region": "sd_pine_ridge_badlands"},
    {"key": "n47w104", "family": "badlands", "group": "badlands", "stride_km": 6.4, "min_p90": 6.0, "max_wins": 80,
     "region": "nd_theodore_roosevelt_south_badlands"},
    {"key": "n48w104", "family": "badlands", "group": "badlands", "stride_km": 6.4, "min_p90": 6.0, "max_wins": 80,
     "region": "nd_theodore_roosevelt_north_badlands"},
    {"key": "n36w110", "family": "badlands", "group": "badlands", "stride_km": 7.2, "min_p90": 5.5, "max_wins": 70,
     "region": "az_painted_desert_hopi_buttes"},
    {"key": "n37w108", "family": "badlands", "group": "badlands", "stride_km": 7.2, "min_p90": 6.0, "max_wins": 70,
     "region": "nm_bisti_de_na_zin_san_juan"},
    # ---- Volcanic Islands & Knife-Edge Ridges (Hawaii: Kauai Na Pali, East Maui/Kohala, Haleakala/Mauna Kea) ----
    {"key": "n23w160", "family": "volcanic_islands", "group": "volcanic", "stride_km": 4.2, "min_p90": 9.0, "max_wins": 55,
     "region": "kauai_na_pali_waimea"},
    {"key": "n21w157", "family": "volcanic_islands", "group": "volcanic", "stride_km": 5.0, "min_p90": 9.0, "max_wins": 55,
     "region": "maui_haleakala_west_maui"},
    {"key": "n21w156", "family": "volcanic_islands", "group": "volcanic", "stride_km": 5.0, "min_p90": 9.0, "max_wins": 55,
     "region": "hawaii_kohala_east_maui"},
    {"key": "n20w156", "family": "volcanic_islands", "group": "volcanic", "stride_km": 6.4, "min_p90": 8.0, "max_wins": 55,
     "region": "hawaii_mauna_kea_waipio"},
]
CURATED_BY_KEY = {it["key"]: it for it in CURATED_3DEP}


def _window_stats(g30: np.ndarray, res0: np.ndarray) -> dict:
    gy, gx = np.gradient(g30, I.DX)
    sl = np.degrees(np.arctan(np.hypot(gx, gy)))
    return {
        "res_rms": round(float(np.sqrt(np.mean(res0 ** 2))), 2),
        "p90_slope": round(float(np.percentile(sl, 90)), 2),
        "over35": round(float((sl > 35.0).mean()), 4),
        "over45": round(float((sl > 45.0).mean()), 4),
        "coast_frac": round(float((g30 <= 0.5).mean()), 4),
    }


def _grain30(g30: np.ndarray) -> float:
    """Detect synthetic flat staircase artifacts (nodata terraces / bad interpolation)."""
    shares = []
    for g in (g30, g30.T):
        step = g[:, 2:-1] - g[:, 1:-2]
        wide = (g[:, 3:] - g[:, :-3]) / (3.0 * I.DX)
        on = np.isfinite(step) & np.isfinite(wide) & (np.abs(wide) > 0.05)
        if on.sum() > 500:
            shares.append(float((np.abs(step[on]) < 0.01).mean()))
    return max(shares) if shares else 0.0


def pack_3dep_tile(
    tif_path: Path,
    key: str,
    family: str,
    region: str = "",
    stride_km: float = 6.4,
    min_p90: float = 7.5,
    max_wins: int = 90,
) -> tuple[list[dict], dict]:
    """Pack clean 256x256 @ 30 m bare-earth LiDAR windows directly from one 1-deg USGS 3DEP 10 m GeoTIFF."""
    t0 = time.time()
    fam = I.norm_family(family)
    if not fam:
        raise ValueError(f"unknown family {family!r}")

    with rasterio.open(tif_path) as s:
        sc = float(s.scales[0]) if s.scales and s.scales[0] else 1.0
        of = float(s.offsets[0]) if s.offsets else 0.0
        nod = s.nodata
        scrs = s.crs
        st = s.transform
        bounds = s.bounds
        raw = s.read(1)
    assert (scrs is not None and scrs.is_geographic and st.b == 0.0 and st.d == 0.0
            and st.a > 0.0 and st.e < 0.0), f"unexpected non-geographic/rotated CRS in {tif_path}: crs={scrs} tr={st}"

    src = raw.astype(np.float32) * sc + of
    if nod is not None and np.isfinite(nod):
        src[raw == nod] = np.nan
    src[(src < -500.0) | (src > 7000.0)] = np.nan
    H_src, W_src = src.shape

    lon_min, lat_min, lon_max, lat_max = float(bounds.left), float(bounds.bottom), float(bounds.right), float(bounds.top)
    lat_c = 0.5 * (lat_min + lat_max)
    lon_c = 0.5 * (lon_min + lon_max)

    # Hard commercial-clean guard: reject Alaska / polar tiles immediately
    if lat_c >= 50.0 and lon_c <= -130.0:
        return [], {"key": key, "reason": "alaska_blocked", "kept": 0}

    cos_lat = max(math.cos(math.radians(lat_c)), 0.2)
    # 8.4 km interior margin guarantees the full rotated 15.36 km (512x512 @ 30 m) UTM box stays 100% inside the 1-deg tile!
    pad_lat = 8.4 / 111.0
    pad_lon = 8.4 / (111.0 * cos_lat)
    step_lat = float(stride_km) / 111.0
    step_lon = float(stride_km) / (111.0 * cos_lat)

    lats = np.arange(lat_min + pad_lat, lat_max - pad_lat + 1e-6, step_lat)
    lons = np.arange(lon_min + pad_lon, lon_max - pad_lon + 1e-6, step_lon)
    zone = int((lon_c + 180.0) // 6.0) + 1
    utm = f"EPSG:{32600 + zone if lat_c >= 0 else 32700 + zone}"
    half_m = 0.5 * I.PAD30 * I.DX  # 7680.0 m

    # Source pixel spacing for tight sub-window slicing before reproject (10x faster!)
    px_lon = abs(st.a)
    px_lat = abs(st.e)
    sub_pad_lon = 9.0 / (111.0 * cos_lat)
    sub_pad_lat = 9.0 / 111.0

    cands_dramatic, cands_gentle = [], []
    stats_ct = {"total_grid": 0, "held_skipped": 0, "void_skipped": 0, "flat_skipped": 0, "grain_skipped": 0}

    for gi, wlat in enumerate(lats):
        for gj, wlon in enumerate(lons):
            stats_ct["total_grid"] += 1
            win_name = f"3dep-{key}-{region or fam}-r{gi:02d}c{gj:02d}"
            if (I.excluded_region(float(wlat), float(wlon), margin_km=15.0)
                    or HYG.in_held_boxes(float(wlat), float(wlon), pad_km=8.5)
                    or not HYG.is_clean_name(win_name, lat=float(wlat), lon=float(wlon))):
                stats_ct["held_skipped"] += 1
                continue

            # Tight slice in native geographic raster covering the 15.36 km box (+margin)
            r0 = max(0, int(math.floor((st.f - (wlat + sub_pad_lat)) / px_lat)))
            r1 = min(H_src, int(math.ceil((st.f - (wlat - sub_pad_lat)) / px_lat)))
            c0 = max(0, int(math.floor(((wlon - sub_pad_lon) - st.c) / px_lon)))
            c1 = min(W_src, int(math.ceil(((wlon + sub_pad_lon) - st.c) / px_lon)))
            if r1 - r0 < 100 or c1 - c0 < 100:
                stats_ct["void_skipped"] += 1
                continue

            sub_src = src[r0:r1, c0:c1]
            # Fast coarse finite & sea pre-check before warping
            fin_approx = float(np.isfinite(sub_src[::8, ::8]).mean())
            if fin_approx < 0.96:
                stats_ct["void_skipped"] += 1
                continue
            sea_approx = float((sub_src[::8, ::8] <= 0.5).mean())
            if sea_approx > 0.72:
                stats_ct["flat_skipped"] += 1
                continue

            sub_tr = from_origin(st.c + c0 * st.a, st.f + r0 * st.e, px_lon, px_lat)
            xs, ys = rio_transform("EPSG:4326", utm, [float(wlon)], [float(wlat)])
            dst_tr = from_origin(float(xs[0]) - half_m, float(ys[0]) + half_m, I.DX, I.DX)
            box = np.full((I.PAD30, I.PAD30), np.nan, dtype=np.float32)
            reproject(
                source=sub_src,
                destination=box,
                src_transform=sub_tr,
                src_crs=scrs,
                dst_transform=dst_tr,
                dst_crs=utm,
                resampling=Resampling.average,
                src_nodata=np.nan,
                dst_nodata=np.nan,
            )
            fin = np.isfinite(box)
            if float(fin.mean()) < 0.995:
                stats_ct["void_skipped"] += 1
                continue
            if not fin.all():
                idx_nn = ndimage.distance_transform_edt(~fin, return_distances=False, return_indices=True)
                box = box[tuple(idx_nn)]

            box64 = box.astype(np.float64)
            s240 = box64.reshape(I.BOX240, I.C, I.BOX240, I.C).mean((1, 3))
            g30 = box64[I.I0:I.I0 + I.WIN, I.I0:I.I0 + I.WIN]
            if _grain30(g30) > 0.12:
                stats_ct["grain_skipped"] += 1
                continue

            skel30 = I.up240_np(s240)[I.I0:I.I0 + I.WIN, I.I0:I.I0 + I.WIN]
            res0 = (g30 - skel30).astype(np.float32)
            if not np.isfinite(res0).all() or float(np.abs(res0).max()) > 1200.0:
                stats_ct["void_skipped"] += 1
                continue

            wst = _window_stats(g30, res0)
            if wst["res_rms"] < 0.6 or wst["coast_frac"] > 0.72:
                stats_ct["flat_skipped"] += 1
                continue

            item = {
                "res0": res0.astype(np.float16),
                "s240": s240.astype(np.float32),
                "area240": np.log10(I.area240_m2(s240)).astype(np.float16),
                "meta": {
                    "name": win_name,
                    "family": fam,
                    "climate": [0.0, 0.0, 0.0],
                    "lonlat": [round(float(wlon), 4), round(float(wlat), 4)],
                    "is_lidar": 1,
                    "paired_geo": 1,
                    "kind": 1 if (wst["p90_slope"] >= 14.0 or wst["over35"] >= 0.015) else 0,
                    "source": "usgs_3dep_13_cc0",
                    "stats": wst,
                },
            }
            if wst["p90_slope"] >= float(min_p90):
                cands_dramatic.append((wst["p90_slope"] + 30.0 * wst["over35"], item))
            elif wst["p90_slope"] >= max(3.5, 0.45 * float(min_p90)):
                cands_gentle.append((wst["p90_slope"], item))
            else:
                stats_ct["flat_skipped"] += 1

    # Keep top dramatic geological windows + ~15% natural foothill/valley transitions so flats stay calm!
    cands_dramatic.sort(key=lambda x: x[0], reverse=True)
    n_gentle = min(len(cands_gentle), max(2, int(round(max_wins * 0.15))))
    n_dram = min(len(cands_dramatic), max(0, max_wins - n_gentle))
    seed = int(hashlib.md5(key.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    picked = [it for _, it in cands_dramatic[:n_dram]]
    if n_gentle > 0 and cands_gentle:
        g_idx = rng.choice(len(cands_gentle), size=n_gentle, replace=False)
        picked.extend([cands_gentle[int(i)][1] for i in g_idx])

    # Precompute sharp Hybrid Hydrology cache (`phys_res.npy` float16 + `riv_dist.npy` uint8) per kept window!
    for idx_k, it in enumerate(picked):
        s0 = it["s240"]
        g30 = I.up240_np(s0)[I.I0:I.I0 + I.WIN, I.I0:I.I0 + I.WIN] + it["res0"].astype(np.float64)
        _, pr30, _ = HH.compute_physics_prior_res_30(
            s0, family=fam, world_origin_240=(int(seed % 5000) + idx_k * 13, idx_k * 29), seed=42 + idx_k, return_full=False,
        )
        it["phys_res"] = pr30.astype(np.float16)
        it["riv_dist"] = HH.extract_river_dist_2ch(g30)

    info = {
        "key": key, "family": fam, "region": region,
        "dramatic_avail": len(cands_dramatic), "gentle_avail": len(cands_gentle),
        "kept": len(picked), "sec": round(time.time() - t0, 1), **stats_ct,
    }
    return picked, info


def save_shard(shard_dir: Path, items: list[dict]) -> None:
    shard_dir.mkdir(parents=True, exist_ok=True)
    np.save(shard_dir / "res0.npy", np.stack([it["res0"] for it in items]).astype(np.float16))
    np.save(shard_dir / "s240.npy", np.stack([it["s240"] for it in items]).astype(np.float32))
    np.save(shard_dir / "area240.npy", np.stack([it["area240"] for it in items]).astype(np.float16))
    if "phys_res" in items[0]:
        np.save(shard_dir / "phys_res.npy", np.stack([it["phys_res"] for it in items]).astype(np.float16))
    if "riv_dist" in items[0]:
        np.save(shard_dir / "riv_dist.npy", np.stack([it["riv_dist"] for it in items]).astype(np.uint8))
    (shard_dir / "meta.json").write_text(json.dumps([it["meta"] for it in items], indent=1) + "\n")


def _fetch_tile(key: str, input_dir: Path | None, rclone_src: str, usgs_s3: bool, tmp_dir: Path) -> tuple[Path | None, bool]:
    fname = f"USGS_13_{key}.tif"
    if input_dir is not None:
        local = input_dir / fname
        if local.exists():
            return local, False
    dst = tmp_dir / fname
    if rclone_src:
        r = subprocess.run(["rclone", "copyto", f"{rclone_src.rstrip('/')}/{fname}", str(dst)], capture_output=True)
        if r.returncode == 0 and dst.exists():
            return dst, True
    if usgs_s3:
        url = f"https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/13/TIFF/current/{key}/{fname}"
        r = subprocess.run(["curl", "-fsSL", "-o", str(dst), url], capture_output=True)
        if r.returncode == 0 and dst.exists():
            return dst, True
    return None, False


def _worker_pack(args):
    spec, input_dir, rclone_src, usgs_s3 = args
    key = spec["key"]
    with tempfile.TemporaryDirectory(prefix=f"3dep_{key}_") as td:
        p, is_tmp = _fetch_tile(key, Path(input_dir) if input_dir else None, rclone_src, usgs_s3, Path(td))
        if p is None:
            return [], {"key": key, "reason": "fetch_failed", "kept": 0}
        return pack_3dep_tile(
            p, key=key, family=spec["family"], region=spec.get("region", ""),
            stride_km=spec.get("stride_km", 6.4), min_p90=spec.get("min_p90", 7.5),
            max_wins=spec.get("max_wins", 90),
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input-dir", default="", help="Local directory with USGS_13_*.tif files")
    ap.add_argument("--rclone-src", default="", help="Optional rclone remote dir (e.g. gdrive:pilgrim-terrain-train/sources/earth10)")
    ap.add_argument("--usgs-s3", action="store_true", help="Fallback to public USGS 3DEP S3 URL if not local/Drive")
    ap.add_argument("--out", required=True, help="Output root directory for lv30-3dep-<group>-000 shards")
    ap.add_argument("--manifest", default="curated", choices=("curated",))
    ap.add_argument("--tiles", default="", help="Optional comma-separated subset of tile keys (e.g. n38w110,n39w110)")
    ap.add_argument("--shard-size", type=int, default=512, help="Windows per shard directory")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--push", default="", help="Optional rclone destination to sync packed shards")
    a = ap.parse_args()

    out_root = Path(a.out)
    out_root.mkdir(parents=True, exist_ok=True)

    specs = list(CURATED_3DEP)
    if a.tiles:
        want = [t.strip().lower() for t in a.tiles.split(",") if t.strip()]
        specs = []
        for k in want:
            if k in CURATED_BY_KEY:
                specs.append(CURATED_BY_KEY[k])
            else:
                specs.append({"key": k, "family": "sandstone_pillars", "group": "custom", "stride_km": 6.4, "min_p90": 7.5, "max_wins": 90})

    grouped: dict[str, list[dict]] = {}
    t0 = time.time()
    HH.warmup_jit()
    work_args = [(sp, a.input_dir, a.rclone_src, a.usgs_s3) for sp in specs]
    if a.workers <= 1 or len(specs) == 1:
        results = [_worker_pack(w) for w in work_args]
    else:
        with ProcessPoolExecutor(max_workers=int(a.workers)) as ex:
            results = list(ex.map(_worker_pack, work_args))

    total_kept = 0
    for sp, (items, info) in zip(specs, results):
        print("TILE " + json.dumps(info), flush=True)
        if items:
            grouped.setdefault(sp["group"], []).extend(items)
            total_kept += len(items)

    written = []
    for grp, items in sorted(grouped.items()):
        for si in range(0, len(items), int(a.shard_size)):
            chunk = items[si:si + int(a.shard_size)]
            sdir = out_root / f"lv30-3dep-{grp}-{si // int(a.shard_size):03d}"
            save_shard(sdir, chunk)
            written.append(str(sdir))
            print(f"SAVED {sdir} | windows={len(chunk)} | family={chunk[0]['meta']['family']}", flush=True)

    print(f"DONE pack_3dep_lv30 | tiles={len(specs)} | total_windows={total_kept} | shards={len(written)} | {time.time() - t0:.1f}s", flush=True)
    if a.push and written:
        subprocess.run(["rclone", "copy", str(out_root), a.push, "--transfers=8"], check=True)
        print(f"PUSHED {out_root} -> {a.push}", flush=True)


if __name__ == "__main__":
    main()
