#!/usr/bin/env python3
"""Sharded Stage G1 960 m data packer (v1 `cop960_global_v2.tif` OR v2 sharp `cop120_global_dm.tif` + `cop120_wbm.tif`
+ NOAA ETOPO 2022 60s) and GPU batch assembler supporting both 18M v1 (9-ch) and ~42M v2 (13-ch, breached 96x96 D8
+ 100 km regional context + WBM lake mask + target-only 0-leak footprint exclusion across all 11 HELD_BLOCKS)."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait as cf_wait
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import geometry as G  # noqa: E402
import g1_geometry as G1  # noqa: E402
import pack_data as P2  # noqa: E402

_WORKER_CDS = None
_WORKER_WDS = None
_WORKER_EDS = None
_WORKER_V2 = False


def _init_worker(cop_path: str, etopo_path: str, wbm_path: str = "", v2_sharp: bool = False):
    import rasterio
    global _WORKER_CDS, _WORKER_WDS, _WORKER_EDS, _WORKER_V2
    _WORKER_CDS = rasterio.open(cop_path)
    _WORKER_WDS = rasterio.open(wbm_path) if (wbm_path and Path(wbm_path).is_file()) else None
    _WORKER_EDS = rasterio.open(etopo_path)
    _WORKER_V2 = bool(v2_sharp)


def _sample_laea_cop120_v2(
    cop_ds, wbm_ds, etopo_ds, lat: float, lon: float, azimuth_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Sample sharp 4\" bare-earth `cop120_global_dm.tif` + `cop120_wbm.tif` + ETOPO into:
      - h960 (320x320 @ 960 m, Resampling.average on unscaled float32)
      - sea  (320x320 binary ocean mask from WBM==1 or missing Cop over deep ETOPO)
      - lake (320x320 binary lake fraction from WBM==2 on land, 0 on ocean)
      - c7680_ctx (96x96 @ 7.68 km regional context box with exact interior [28:68, 28:68] = coarse_mean_7680(h960))
    """
    from affine import Affine
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import from_origin
    from rasterio.warp import reproject, transform_bounds
    from rasterio.windows import Window

    dst_crs = f"+proj=laea +lat_0={float(lat)} +lon_0={float(lon)} +datum=WGS84 +units=m +no_defs"
    sc = float(cop_ds.scales[0]) if cop_ds.scales else 0.25
    of = float(cop_ds.offsets[0]) if cop_ds.offsets else -1000.0
    rot_aff = Affine.rotation(float(azimuth_deg)) if abs(float(azimuth_deg)) > 1e-4 else Affine.identity()

    def _warp_grid(n: int, dx: float, want_wbm: bool = False):
        half = 0.5 * n * dx
        dst_tf = rot_aff * from_origin(-half, half, dx, dx)
        west, south, east, north = transform_bounds(dst_crs, "EPSG:4326", -half, -half, half, half, densify_pts=16)

        cop = np.full((n, n), np.nan, dtype=np.float32)
        oc = np.full((n, n), np.nan, dtype=np.float32) if want_wbm else None
        lk = np.full((n, n), np.nan, dtype=np.float32) if want_wbm else None

        # Handle antimeridian & high-latitude longitude span safely without ever reading the full 360-deg strip
        max_lat = min(84.5, max(abs(south), abs(north), abs(float(lat))))
        dlon_est = min(45.0, (half / max(111320.0 * math.cos(math.radians(max_lat)), 10000.0)) * 1.45 + 0.5)
        if (east - west) > 180.0:
            lo_a, lo_b = float(lon) - dlon_est, float(lon) + dlon_est
            if lo_a < -180.0:
                lon_ranges = [(-180.0, min(180.0, lo_b)), (max(-180.0, lo_a + 360.0), 180.0)]
            elif lo_b > 180.0:
                lon_ranges = [(max(-180.0, lo_a), 180.0), (-180.0, min(180.0, lo_b - 360.0))]
            else:
                lon_ranges = [(max(-180.0, lo_a), min(180.0, lo_b))]
        else:
            lon_ranges = [(max(-180.0, west - 0.15), min(180.0, east + 0.15))]
        s_lat, n_lat = max(-60.0, south - 0.15), min(85.0, north + 0.15)
        if n_lat > s_lat:
            for lo0, lo1 in lon_ranges:
                col0, row0 = ~cop_ds.transform * (lo0, n_lat)
                col1, row1 = ~cop_ds.transform * (lo1, s_lat)
                c0, c1 = max(0, int(math.floor(min(col0, col1)))), min(cop_ds.width, int(math.ceil(max(col0, col1))))
                r0, r1 = max(0, int(math.floor(min(row0, row1)))), min(cop_ds.height, int(math.ceil(max(row0, row1))))
                if c1 <= c0 or r1 <= r0:
                    continue
                win = Window(c0, r0, c1 - c0, r1 - r0)
                w_h, w_w = r1 - r0, c1 - c0
                # Cap decoded window pixel count to keep RAM tiny even at 81N or 737km ctx
                max_px = 16_000_000 if want_wbm else 2_000_000
                if w_h * w_w > max_px:
                    scale_f = math.sqrt(max_px / float(w_h * w_w))
                    out_h = max(n, int(round(w_h * scale_f)))
                    out_w = max(n, int(round(w_w * scale_f)))
                    raw = cop_ds.read(1, window=win, out_shape=(out_h, out_w), resampling=Resampling.nearest)
                else:
                    raw = cop_ds.read(1, window=win)
                src_f = np.where(raw == 0, np.nan, raw.astype(np.float32) * sc + of)
                src_tf = cop_ds.window_transform(win) * Affine.scale(w_w / src_f.shape[1], w_h / src_f.shape[0])
                reproject(
                    source=src_f, destination=cop,
                    src_transform=src_tf, src_crs=cop_ds.crs, src_nodata=np.nan,
                    dst_transform=dst_tf, dst_crs=dst_crs, dst_nodata=np.nan,
                    resampling=Resampling.average,
                )
                if want_wbm and wbm_ds is not None:
                    if raw.shape != (w_h, w_w):
                        wraw = wbm_ds.read(1, window=win, out_shape=raw.shape, resampling=Resampling.nearest)
                    else:
                        wraw = wbm_ds.read(1, window=win)
                    oc_src = (wraw == 1).astype(np.float32)
                    lk_src = (wraw == 2).astype(np.float32)
                    if oc_src.any():
                        reproject(
                            source=oc_src, destination=oc,
                            src_transform=src_tf, src_crs=wbm_ds.crs, src_nodata=np.nan,
                            dst_transform=dst_tf, dst_crs=dst_crs, dst_nodata=np.nan,
                            resampling=Resampling.average,
                        )
                    if lk_src.any():
                        reproject(
                            source=lk_src, destination=lk,
                            src_transform=src_tf, src_crs=wbm_ds.crs, src_nodata=np.nan,
                            dst_transform=dst_tf, dst_crs=dst_crs, dst_nodata=np.nan,
                            resampling=Resampling.average,
                        )
        if want_wbm and wbm_ds is not None:
            # Only zero WBM ocean/lake where Copernicus DEM actually has coverage; leave open ocean as NaN
            # so `sea_f` cleanly falls back to `et64 <= 5.0` offshore (fixes coastal offshore sea_c=0 bug!).
            cop_has = np.isfinite(cop)
            oc = np.where(np.isfinite(oc), oc, np.where(cop_has, 0.0, np.nan))
            lk = np.where(np.isfinite(lk), lk, 0.0)

        etopo = np.full((n, n), np.nan, dtype=np.float32)
        reproject(
            source=rasterio.band(etopo_ds, 1), destination=etopo,
            src_transform=etopo_ds.transform, src_crs=etopo_ds.crs, src_nodata=etopo_ds.nodata,
            dst_transform=dst_tf, dst_crs=dst_crs, dst_nodata=np.nan,
            resampling=Resampling.bilinear,
        )
        et64 = np.where(np.isfinite(etopo), etopo, 0.0).astype(np.float64)
        return cop, oc, lk, et64

    cop, oc, lk, et64 = _warp_grid(G1.PAD_WIN, G1.DX, want_wbm=True)
    cop_v = np.isfinite(cop)
    if float(((~cop_v) & (et64 > 5.0)).mean()) > 0.015:
        return None

    if oc is not None:
        sea_f = np.where(np.isfinite(oc), oc, np.where(et64 <= 5.0, 1.0, 0.0))
        sea_b = sea_f >= 0.5
    else:
        sea_b = (~cop_v) & (et64 <= 5.0)
    cop_clean = np.where(cop_v, cop, et64)

    if sea_b.any():
        dist = ndimage.distance_transform_edt(sea_b)
        w = np.clip((dist - 1.0) / 3.0, 0.0, 1.0)
        sw = w * w * (3.0 - 2.0 * w)
        h_out = np.where(sea_b, np.minimum(et64, 0.0) * sw, cop_clean)
    else:
        h_out = cop_clean
    h_out = np.where((~cop_v) & (~sea_b), et64, h_out).astype(np.float32)
    lk_out = np.where(sea_b, 0.0, np.clip(np.nan_to_num(lk, nan=0.0), 0.0, 1.0)).astype(np.float32) if lk is not None else np.zeros_like(h_out)

    # 96x96 @ 7.68 km regional context box (737 km)
    ctx_cop, _, _, ctx_et = _warp_grid(G1.CTX_COARSE, G1.PLAN_DX, want_wbm=False)
    ctx_v = np.isfinite(ctx_cop)
    ctx_sea = (~ctx_v) & (ctx_et <= 5.0)
    c7680_ctx = np.where(ctx_sea, np.minimum(ctx_et, 0.0), np.where(ctx_v, ctx_cop, ctx_et)).astype(np.float32)
    # Lock exact interior 40x40 to coarse_mean_7680(h_out) so interior & context match to 0.000 m!
    p = G1.CTX_PAD
    c40 = G1.coarse_mean_7680(h_out)
    c7680_ctx[p:p + c40.shape[0], p:p + c40.shape[1]] = c40
    return h_out, sea_b.astype(np.float32), lk_out, c7680_ctx


def _extract_one(job: tuple) -> dict | None:
    lat, lon, fam, bucket, az_deg = job
    if _WORKER_V2:
        if G1.excluded_from_g1_v2_training(lat, lon, azimuth_deg=az_deg, margin_km=0.0):
            return None
        res = _sample_laea_cop120_v2(_WORKER_CDS, _WORKER_WDS, _WORKER_EDS, lat, lon, azimuth_deg=az_deg)
        if res is None:
            return None
        h960, sea, lake, c7680_ctx = res
    else:
        if G1.excluded_from_g1_training(lat, lon):
            return None
        res = G1.sample_laea_960(_WORKER_CDS, _WORKER_EDS, lat, lon, n=G1.PAD_WIN, azimuth_deg=az_deg)
        if res is None:
            return None
        h960, sea, _, _ = res
        lake = None
        c7680_ctx = None

    sea_frac = float((sea >= 0.5).mean())
    if bucket == "ocean":
        if sea_frac < 0.80 or float(h960.min()) > -20.0:
            return None
    else:
        if sea_frac >= 0.85:
            return None

    c_sz = G1.PAD_WIN // G1.COARSE_FACTOR  # 40
    c7680 = G1.coarse_mean_7680(h960)
    sea_c = sea.reshape(c_sz, G1.COARSE_FACTOR, c_sz, G1.COARSE_FACTOR).mean(axis=(1, 3)).astype(np.float16)

    land = sea < 0.5
    if land.any():
        elev_mean = float(h960[land].mean())
        spread_mean = float(np.std(h960[land] - G1.up_plan_np(c7680)[land]))
    else:
        elev_mean = float(h960.mean())
        spread_mean = float(np.std(h960 - G1.up_plan_np(c7680)))

    ice_like = bool(lat > 60.0 and elev_mean > 1000.0 and spread_mean < 12.0)

    h_min = float(h960.min())
    h_max = float(h960.max())
    step = max((h_max - h_min) / 65535.0, 1e-4)
    q = np.clip(np.rint((h960.astype(np.float64) - h_min) / step), 0, 65535).astype(np.uint16)
    deep_bits = np.packbits(((h960 < -50.0) & (sea >= 0.5)).ravel())

    item = {
        "q": q,
        "scale": np.array([h_min, step], dtype=np.float32),
        "c7680": c7680.astype(np.float32),
        "sea_c": sea_c,
        "deep_bits": deep_bits,
        "meta": {
            "lat": round(float(lat), 4),
            "lon": round(float(lon), 4),
            "azimuth_deg": round(float(az_deg), 2),
            "family": fam,
            "bucket": bucket,
            "gt60": bool(lat > 60.0),
            "sea_frac": round(sea_frac, 4),
            "lake_frac": round(float((lake >= 0.5).mean()), 4) if lake is not None else 0.0,
            "elev_mean_m": round(elev_mean, 1),
            "spread_mean_m": round(spread_mean, 2),
            "ice_like": ice_like,
            "v2_sharp": bool(_WORKER_V2),
        },
    }
    if lake is not None:
        item["lake_u8"] = np.clip(np.rint(lake * 255.0), 0, 255).astype(np.uint8)
    if c7680_ctx is not None:
        item["c7680_ctx"] = c7680_ctx.astype(np.float32)
    return item


def _build_candidate_jobs(
    n_target: int,
    seed: int = 2027,
    cop_path: Path | None = None,
    etopo_path: Path | None = None,
    anchors_json: Path | None = None,
    total_n_for_cap: int | None = None,
    v2_sharp: bool = False,
) -> tuple[dict[str, list[tuple]], dict[str, int]]:
    import rasterio
    from rasterio.enums import Resampling

    rng = np.random.default_rng(seed)

    def _is_excl(la: float, lo: float, az: float = 0.0) -> bool:
        if v2_sharp:
            return G1.excluded_from_g1_v2_training(la, lo, azimuth_deg=az, margin_km=0.0)
        return G1.excluded_from_g1_training(la, lo)

    raw_anchors = P2._load_named_family_anchors(anchors_json)
    anchors = {
        f: [(la, lo) for la, lo in pts if not _is_excl(la, lo, 0.0)]
        for f, pts in raw_anchors.items()
    }
    anchors = {f: pts for f, pts in anchors.items() if pts}

    cop_p = Path(cop_path) if cop_path else G1.COP960_DEFAULT
    etopo_p = Path(etopo_path) if etopo_path else G1.ETOPO60_DEFAULT

    with rasterio.open(cop_p) as cds, rasterio.open(etopo_p) as eds:
        a_cop = cds.read(1, out_shape=(145, 360), resampling=Resampling.nearest)
        cop_v = (a_cop != (cds.nodata if cds.nodata is not None else 0)) if v2_sharp else (a_cop != cds.nodata)
        et = eds.read(1, out_shape=(180, 360), resampling=Resampling.average)

    lats_c = np.arange(84.5, -60.5, -1.0)
    lons_c = np.arange(-179.5, 180.0, 1.0)
    et_cop = et[5:150, :]
    has_sea = ndimage.minimum_filter(et_cop, size=3) < -5.0
    has_land = ndimage.maximum_filter(et_cop, size=3) > 5.0

    land_le60, coast_le60, land_gt60 = [], [], []
    for r in range(145):
        la = float(lats_c[r])
        if la < -56.0 or la > 81.5:
            continue
        for c in range(360):
            if not cop_v[r, c]:
                continue
            lo = float(lons_c[c])
            if _is_excl(la, lo, 0.0):
                continue
            if la > 60.0:
                land_gt60.append((la, lo))
            elif has_sea[r, c] and has_land[r, c]:
                coast_le60.append((la, lo))
            else:
                land_le60.append((la, lo))

    ocean_pts = []
    lats_e = np.arange(89.5, -90.0, -1.0)
    for r in range(180):
        la = float(lats_e[r])
        if la < -56.0 or la > 72.0:
            continue
        for c in range(360):
            lo = float(lons_c[c])
            if -4500.0 <= float(et[r, c]) <= -60.0 and not _is_excl(la, lo, 0.0):
                ocean_pts.append((la, lo))

    total_anchors = sum(len(v) for v in anchors.values())
    max_per_anchor = 24
    cap_n = int(total_n_for_cap or n_target)
    fam_frac = min(0.45, (total_anchors * max_per_anchor) / max(float(cap_n), 1.0)) if cap_n >= 1000 else 0.45
    n_fam = int(round(n_target * fam_frac))
    n_gt60 = int(round(n_target * 0.15))
    n_ocean = int(round(n_target * 0.10))
    n_glob = n_target - n_fam - n_gt60 - n_ocean
    quotas = {"family": n_fam, "global_le60": n_glob, "gt60": n_gt60, "ocean": n_ocean}
    pools: dict[str, list[tuple]] = {b: [] for b in quotas}

    fam_names = list(sorted(anchors.keys()))
    rng.shuffle(fam_names)
    fam_w = np.array([math.sqrt(len(anchors[f])) for f in fam_names], dtype=np.float64)
    fam_w /= fam_w.sum()

    def _draw_fam(fam: str, jitter: float = 0.75):
        pts = anchors[fam]
        for _ in range(16):
            la0, lo0 = pts[int(rng.integers(0, len(pts)))]
            la = float(np.clip(la0 + rng.uniform(-jitter, jitter), -56.0, 81.5))
            lo = float(((lo0 + rng.uniform(-jitter, jitter) + 180.0) % 360.0) - 180.0)
            az = float(rng.uniform(0.0, 360.0))
            if not _is_excl(la, lo, az):
                return (la, lo, fam, "family", az)
        la0, lo0 = pts[int(rng.integers(0, len(pts)))]
        return (la0, lo0, fam, "family", float(rng.uniform(0.0, 360.0)))

    for _ in range(4):
        for fam in fam_names:
            pools["family"].append(_draw_fam(fam, jitter=0.30))
    rem_fam = max(0, n_fam * 4 - len(pools["family"]))
    for fam in rng.choice(fam_names, size=rem_fam, p=fam_w):
        pools["family"].append(_draw_fam(str(fam), jitter=0.75))

    w_coast = P2._cos_weights(coast_le60) if coast_le60 else None
    w_land = P2._cos_weights(land_le60)
    n_c_draw = (n_glob * 3) // 2
    n_l_draw = (n_glob * 3) - n_c_draw
    if coast_le60:
        for idx in rng.choice(len(coast_le60), size=n_c_draw, p=w_coast):
            la0, lo0 = coast_le60[int(idx)]
            pools["global_le60"].append((la0 + float(rng.uniform(-0.5, 0.5)), lo0 + float(rng.uniform(-0.5, 0.5)), "", "global_le60", float(rng.uniform(0.0, 360.0))))
    for idx in rng.choice(len(land_le60), size=n_l_draw, p=w_land):
        la0, lo0 = land_le60[int(idx)]
        pools["global_le60"].append((la0 + float(rng.uniform(-0.5, 0.5)), lo0 + float(rng.uniform(-0.5, 0.5)), "", "global_le60", float(rng.uniform(0.0, 360.0))))

    w_gt60 = P2._cos_weights(land_gt60)
    for idx in rng.choice(len(land_gt60), size=n_gt60 * 4, p=w_gt60):
        la0, lo0 = land_gt60[int(idx)]
        pools["gt60"].append((la0 + float(rng.uniform(-0.5, 0.5)), lo0 + float(rng.uniform(-0.5, 0.5)), "", "gt60", float(rng.uniform(0.0, 360.0))))

    w_oc = P2._cos_weights(ocean_pts)
    for idx in rng.choice(len(ocean_pts), size=n_ocean * 3, p=w_oc):
        la0, lo0 = ocean_pts[int(idx)]
        pools["ocean"].append((la0 + float(rng.uniform(-0.5, 0.5)), lo0 + float(rng.uniform(-0.5, 0.5)), "", "ocean", float(rng.uniform(0.0, 360.0))))

    for b in ("global_le60", "gt60", "ocean"):
        rng.shuffle(pools[b])
    return pools, quotas


def pack_shards(
    out_dir: Path,
    n_total: int = 30000,
    n_shards: int = 6,
    workers: int = 16,
    seed: int = 2027,
    cop_path: Path | None = None,
    wbm_path: Path | None = None,
    etopo_path: Path | None = None,
    anchors_json: Path | None = None,
    v2_sharp: bool = False,
) -> dict:
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cop_p = Path(cop_path) if cop_path else G1.COP960_DEFAULT
    wbm_p = str(wbm_path) if (wbm_path and Path(wbm_path).is_file()) else ""
    etopo_p = Path(etopo_path) if etopo_path else G1.ETOPO60_DEFAULT

    per_shard = [n_total // n_shards + (1 if i < (n_total % n_shards) else 0) for i in range(n_shards)]
    manifest_shards = []
    tot_written = 0
    leaks = 0
    for si, n_sh in enumerate(per_shard):
        sh_dir = out_dir / f"shard_{si:02d}"
        if (sh_dir / "meta.jsonl").is_file() and (sh_dir / "h_q.npy").is_file():
            existing_n = sum(1 for _ in open(sh_dir / "meta.jsonl"))
            if existing_n >= n_sh:
                print(f"[g1_pack] Reusing existing {sh_dir.name} ({existing_n} windows)", flush=True)
                manifest_shards.append({"path": sh_dir.name, "n": existing_n})
                tot_written += existing_n
                continue
        sh_dir.mkdir(parents=True, exist_ok=True)
        pools, quotas = _build_candidate_jobs(
            n_sh, seed=seed + 101 * si, cop_path=cop_p, etopo_path=etopo_p,
            anchors_json=anchors_json, total_n_for_cap=n_total, v2_sharp=v2_sharp,
        )
        ice_cap = max(1, int(math.floor(0.018 * n_sh)))
        picked = []
        counts = {b: 0 for b in quotas}
        cursors = {b: 0 for b in quotas}
        in_flight_by_b = {b: 0 for b in quotas}
        ice_count = 0
        max_in_flight = max(workers * 3, len(quotas) * 2)
        headroom = max(2, workers // 2)
        bucket_order = list(quotas.keys())
        rr = 0
        fut_bucket = {}

        with ProcessPoolExecutor(
            max_workers=workers, initializer=_init_worker,
            initargs=(str(cop_p), str(etopo_p), wbm_p, bool(v2_sharp)),
        ) as ex:
            try:
                while len(picked) < n_sh:
                    while len(fut_bucket) < max_in_flight:
                        submitted = False
                        for _ in range(len(bucket_order)):
                            b = bucket_order[rr % len(bucket_order)]
                            rr += 1
                            if (counts[b] < quotas[b] and cursors[b] < len(pools[b])
                                    and counts[b] + in_flight_by_b[b] < quotas[b] + headroom):
                                job = pools[b][cursors[b]]
                                cursors[b] += 1
                                fut = ex.submit(_extract_one, job)
                                fut_bucket[fut] = b
                                in_flight_by_b[b] += 1
                                submitted = True
                                break
                        if not submitted:
                            break
                    if not fut_bucket:
                        break
                    done, _ = cf_wait(fut_bucket.keys(), return_when=FIRST_COMPLETED)
                    for fut in done:
                        b = fut_bucket.pop(fut)
                        in_flight_by_b[b] -= 1
                        item = fut.result()
                        if item is None or counts[b] >= quotas[b]:
                            continue
                        if item["meta"]["ice_like"]:
                            if ice_count >= ice_cap:
                                continue
                            ice_count += 1
                        # Verify 0 target-footprint leaks on every written item
                        m_i = item["meta"]
                        if v2_sharp and G1.excluded_from_g1_v2_training(m_i["lat"], m_i["lon"], m_i["azimuth_deg"], margin_km=0.0):
                            leaks += 1
                            continue
                        picked.append(item)
                        counts[b] += 1
            finally:
                for f in fut_bucket:
                    f.cancel()

        N_cur = len(picked)
        np.save(sh_dir / "h_q.npy", np.stack([p["q"] for p in picked]))
        np.save(sh_dir / "h_scale.npy", np.stack([p["scale"] for p in picked]))
        np.save(sh_dir / "c7680.npy", np.stack([p["c7680"] for p in picked]))
        np.save(sh_dir / "sea_c.npy", np.stack([p["sea_c"] for p in picked]))
        np.save(sh_dir / "deep_bits.npy", np.stack([p["deep_bits"] for p in picked]))
        if v2_sharp and picked and "lake_u8" in picked[0]:
            np.save(sh_dir / "lake_u8.npy", np.stack([p["lake_u8"] for p in picked]))
        if v2_sharp and picked and "c7680_ctx" in picked[0]:
            np.save(sh_dir / "c7680_ctx.npy", np.stack([p["c7680_ctx"] for p in picked]))
        with open(sh_dir / "meta.jsonl", "w") as f:
            for p in picked:
                f.write(json.dumps(p["meta"]) + "\n")
        manifest_shards.append({"path": sh_dir.name, "n": N_cur})
        tot_written += N_cur
        print(json.dumps({
            "shard": sh_dir.name, "n": N_cur, "v2_sharp": v2_sharp, "leaks": leaks,
            "counts": counts, "ice_pct": round(100.0 * ice_count / max(N_cur, 1), 2),
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
        }), flush=True)

    assert leaks == 0, f"Detected {leaks} HELD_BLOCKS target-footprint leaks!"
    manifest = {
        "stage": "g1", "v2_sharp": bool(v2_sharp), "dx": G1.DX, "plan_dx": G1.PLAN_DX,
        "pad_win": G1.PAD_WIN, "coarse_factor": G1.COARSE_FACTOR,
        "ctx_coarse": G1.CTX_COARSE if v2_sharp else (G1.PAD_WIN // G1.COARSE_FACTOR),
        "n_total": tot_written, "leaks": leaks, "shards": manifest_shards,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def _d8_g1_worker(args_tuple: tuple) -> np.ndarray:
    c_chunk, breached, crop_sz = args_tuple
    out = np.empty((c_chunk.shape[0], crop_sz, crop_sz), dtype=np.float16)
    for k in range(c_chunk.shape[0]):
        if breached:
            out[k] = G1.log_area7680_breached(c_chunk[k], crop_sz=crop_sz).astype(np.float16)
        else:
            out[k] = G1.log_area7680(c_chunk[k]).astype(np.float16)
    return out


class G1ShardDataset:
    """Memory-mapped sharded G1 dataset supporting both v1 (9-ch) and v2 (13-ch, breached 96x96 D8 + 100 km ctx + lakes)."""

    def __init__(self, pack_dir: Path, v2_channels: bool = False):
        self.pack_dir = Path(pack_dir)
        self.v2_channels = bool(v2_channels)
        mf_path = self.pack_dir / "manifest.json"
        if mf_path.is_file():
            mf = json.loads(mf_path.read_text())
            self.shard_dirs = [self.pack_dir / s["path"] for s in mf["shards"]]
        else:
            self.shard_dirs = [self.pack_dir]

        self._shards = []
        self._offsets = [0]
        self.metas: list[dict] = []
        self.has_ctx = True
        self.has_lake = True
        for sd in self.shard_dirs:
            hq = np.load(sd / "h_q.npy", mmap_mode="r")
            hsc = np.load(sd / "h_scale.npy", mmap_mode="r")
            c7 = np.load(sd / "c7680.npy", mmap_mode="r")
            sea = np.load(sd / "sea_c.npy", mmap_mode="r")
            db = np.load(sd / "deep_bits.npy", mmap_mode="r")
            ctx = np.load(sd / "c7680_ctx.npy", mmap_mode="r") if (sd / "c7680_ctx.npy").is_file() else None
            lk = np.load(sd / "lake_u8.npy", mmap_mode="r") if (sd / "lake_u8.npy").is_file() else None
            if ctx is None:
                self.has_ctx = False
            if lk is None:
                self.has_lake = False
            self._shards.append((hq, hsc, c7, sea, db, ctx, lk))
            self._offsets.append(self._offsets[-1] + int(hq.shape[0]))
            with open(sd / "meta.jsonl") as f:
                for line in f:
                    if line.strip():
                        self.metas.append(json.loads(line))

        self.n = self._offsets[-1]
        self.pad_win = int(self._shards[0][0].shape[1])
        self.c_sz = self.pad_win // G1.COARSE_FACTOR
        self.fam_idx = np.array([
            G1.FAMILIES.index(m["family"]) if m.get("family") in G1.FAMILIES else -1
            for m in self.metas
        ], dtype=np.int64)
        self.has_fam = self.fam_idx >= 0
        self.gt60 = np.array([bool(m.get("gt60", False)) for m in self.metas], dtype=np.bool_)
        self._area_sharp: np.ndarray | None = None
        cache_name = "area7680_breached_sharp.npy" if (self.v2_channels and self.has_ctx) else "area7680_sharp.npy"
        cache_p = self.pack_dir / cache_name
        if cache_p.is_file():
            arr = np.load(cache_p, mmap_mode="r")
            if arr.shape == (self.n, self.c_sz, self.c_sz):
                self._area_sharp = arr

    def ensure_sharp_area_cache(self, workers: int = 16) -> Path:
        use_breached = bool(self.v2_channels and self.has_ctx)
        cache_p = self.pack_dir / ("area7680_breached_sharp.npy" if use_breached else "area7680_sharp.npy")
        if self._area_sharp is not None:
            return cache_p
        if cache_p.is_file():
            arr = np.load(cache_p, mmap_mode="r")
            if arr.shape == (self.n, self.c_sz, self.c_sz):
                self._area_sharp = arr
                return cache_p
        t0 = time.time()
        print(f"Precomputing {'96x96 breached ' if use_breached else ''}area7680 D8 cache for {self.n} windows ({workers} workers)...", flush=True)
        out = np.empty((self.n, self.c_sz, self.c_sz), dtype=np.float16)
        chunks = []
        for si, (_, _, c7, _, _, ctx, _) in enumerate(self._shards):
            off = self._offsets[si]
            src_arr = ctx if use_breached else c7
            n_sh = int(src_arr.shape[0])
            step = 1024
            for k0 in range(0, n_sh, step):
                k1 = min(k0 + step, n_sh)
                chunks.append((off + k0, off + k1, np.array(src_arr[k0:k1], dtype=np.float32)))
        if workers <= 1 or len(chunks) <= 1:
            for a, b, arr in chunks:
                out[a:b] = _d8_g1_worker((arr, use_breached, self.c_sz))
        else:
            with ProcessPoolExecutor(max_workers=min(workers, len(chunks))) as ex:
                futs = {ex.submit(_d8_g1_worker, (arr, use_breached, self.c_sz)): (a, b) for a, b, arr in chunks}
                for fut in futs:
                    a, b = futs[fut]
                    out[a:b] = fut.result()
        tmp_p = cache_p.with_suffix(".tmp.npy")
        np.save(tmp_p, out)
        os.replace(tmp_p, cache_p)
        self._area_sharp = np.load(cache_p, mmap_mode="r")
        print(f"Saved {cache_p.name} ({out.nbytes / 1e6:.1f} MB) in {time.time() - t0:.1f}s", flush=True)
        return cache_p

    def _locate(self, gi: int) -> tuple[int, int]:
        lo, hi = 0, len(self._offsets) - 2
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self._offsets[mid] <= gi:
                lo = mid
            else:
                hi = mid - 1
        return lo, gi - self._offsets[lo]

    def make_cpu_raw(self, indices: np.ndarray, rng: np.random.Generator,
                     sketch_prob: float = 0.50, clean_only: bool = False) -> dict[str, np.ndarray]:
        B = len(indices)
        P, C = self.pad_win, self.c_sz
        h_pad = np.empty((B, P, P), dtype=np.float32)
        deep_pad = np.empty((B, P, P), dtype=np.float32)
        c7_deg = np.empty((B, C, C), dtype=np.float32)
        sea_c = np.empty((B, C, C), dtype=np.float32)
        dr_c = np.empty((B, C, C), dtype=np.float32)
        sketch_arr = np.zeros(B, dtype=np.float32)
        fam_arr = np.empty(B, dtype=np.int64)
        lake_pad = np.zeros((B, P, P), dtype=np.float32) if self.v2_channels else None
        has_lake_arr = np.zeros(B, dtype=np.float32) if self.v2_channels else None
        reg_elev_c = np.zeros((B, C, C), dtype=np.float32) if self.v2_channels else None
        reg_relf_c = np.zeros((B, C, C), dtype=np.float32) if self.v2_channels else None

        for b, gi in enumerate(indices):
            gi_int = int(gi)
            si, li = self._locate(gi_int)
            hq, hsc, c7, sea, db, ctx_arr, lk_arr = self._shards[si]
            h = hq[li].astype(np.float32) * float(hsc[li, 1]) + float(hsc[li, 0])
            deep = np.unpackbits(db[li])[: P * P].reshape(P, P).astype(np.float32)
            c0 = np.array(c7[li], dtype=np.float32)
            sc0 = np.array(sea[li], dtype=np.float32)
            # Repair legacy g1_pack_v2 shards where offshore open ocean (>1 deg from coast) or shallow >55N shelf had sea_c=0:
            # flood-fill c0 < -0.5 m from existing WBM coastal ocean (sc0 > 0.25), abyssal cells (< -450 m), or >55N shelf (< -50 m).
            lat_i = float(self.metas[gi_int].get("lat", 0.0))
            if float(c0.min()) < -1.0 and (float(sc0.max()) > 0.25 or float(c0.min()) < -450.0 or (lat_i > 55.0 and float(c0.min()) < -50.0)):
                below = c0 < -0.5
                seed = (sc0 > 0.25) | (c0 < -450.0)
                if lat_i > 55.0:
                    seed = seed | (c0 < -50.0)
                if seed.any() and below.any():
                    offshore = ndimage.binary_propagation(seed, mask=below)
                    if offshore.any():
                        sc0 = np.where(offshore, 1.0, sc0).astype(np.float32)
                        sea_hi = np.repeat(np.repeat(sc0 >= 0.5, G1.COARSE_FACTOR, axis=0), G1.COARSE_FACTOR, axis=1)
                        deep = np.where((h < -50.0) & sea_hi, 1.0, deep).astype(np.float32)
            ctx0 = np.array(ctx_arr[li], dtype=np.float32) if (self.v2_channels and ctx_arr is not None) else None
            lk0 = (lk_arr[li].astype(np.float32) / 255.0) if (self.v2_channels and lk_arr is not None) else None

            k_rot = 0
            flip = False
            if not clean_only:
                k_rot = int(rng.integers(0, 4))
                flip = bool(rng.integers(0, 2))
                if k_rot:
                    h = np.rot90(h, k_rot)
                    deep = np.rot90(deep, k_rot)
                    c0 = np.rot90(c0, k_rot)
                    sc0 = np.rot90(sc0, k_rot)
                    if ctx0 is not None:
                        ctx0 = np.rot90(ctx0, k_rot)
                    if lk0 is not None:
                        lk0 = np.rot90(lk0, k_rot)
                if flip:
                    h = h[:, ::-1]
                    deep = deep[:, ::-1]
                    c0 = c0[:, ::-1]
                    sc0 = sc0[:, ::-1]
                    if ctx0 is not None:
                        ctx0 = ctx0[:, ::-1]
                    if lk0 is not None:
                        lk0 = lk0[:, ::-1]

            if (not clean_only) and (sketch_prob > 0.0) and (rng.random() < sketch_prob):
                sk_s = float(G1.SKETCH_BUCKETS[int(rng.integers(0, len(G1.SKETCH_BUCKETS)))])
                c_in = G1.degrade_coarse_7680(c0, sc0, sk_s, rng)
                if self.v2_channels:
                    ctx_in = ctx0.copy() if ctx0 is not None else np.pad(c_in, ((G1.CTX_PAD, G1.CTX_PAD), (G1.CTX_PAD, G1.CTX_PAD)), mode="reflect")
                    if ctx0 is not None:
                        p = G1.CTX_PAD
                        ctx_in[p:p + C, p:p + C] = c_in
                    dr = G1.log_area7680_breached(ctx_in, crop_sz=C)
                else:
                    ctx_in = None
                    dr = G1.log_area7680(c_in)
            else:
                sk_s = 0.0
                c_in = c0
                ctx_in = ctx0 if ctx0 is not None else (np.pad(c0, ((G1.CTX_PAD, G1.CTX_PAD), (G1.CTX_PAD, G1.CTX_PAD)), mode="reflect") if self.v2_channels else None)
                if self._area_sharp is not None:
                    dr = self._area_sharp[gi_int].astype(np.float32)
                    if k_rot:
                        dr = np.rot90(dr, k_rot)
                    if flip:
                        dr = dr[:, ::-1]
                elif self.v2_channels and ctx_in is not None:
                    dr = G1.log_area7680_breached(ctx_in, crop_sz=C)
                else:
                    dr = G1.log_area7680(c0)

            h_pad[b] = h
            deep_pad[b] = deep
            c7_deg[b] = c_in
            sea_c[b] = sc0
            dr_c[b] = dr
            sketch_arr[b] = sk_s
            fam_arr[b] = int(self.fam_idx[gi_int])
            if self.v2_channels:
                if lk0 is not None:
                    lake_pad[b] = lk0
                    has_lake_arr[b] = 1.0
                re_c, rr_c = G1.compute_regional_context_100km_np(ctx_in, crop_sz=C)
                reg_elev_c[b] = re_c
                reg_relf_c[b] = rr_c

        out = {
            "h_pad": h_pad, "deep_pad": deep_pad, "c7_deg": c7_deg,
            "sea_c": sea_c, "dr_c": dr_c, "sketch_s": sketch_arr, "fam_idx": fam_arr,
        }
        if self.v2_channels:
            out["lake_pad"] = lake_pad
            out["has_lake"] = has_lake_arr
            out["reg_elev_c"] = reg_elev_c
            out["reg_relf_c"] = reg_relf_c
        return out


DEFAULT_G1_DROP: dict[str, float] = {
    "all": 0.10,
    "plan_hp": 0.20,
    "drain": 0.50,
    "lake": 0.50,
    "amount_map": 0.75,
    "amount": 0.75,
    "family": 0.15,
}


@torch.no_grad()
def fit_scale_g1(ds: G1ShardDataset, train_idx: np.ndarray, dev: torch.device,
                 n_samples: int = 1024, seed: int = 17) -> dict[str, float]:
    """Empirically fit (a0, beta, y_scale, sketch_c1, sketch_c2, amount_mean) on G1 shards."""
    rng = np.random.default_rng(seed)
    land_idx = np.array([int(i) for i in train_idx if float(ds.metas[int(i)].get("sea_frac", 0.0)) < 0.70], dtype=np.int64)
    pool = land_idx if len(land_idx) >= 32 else np.asarray(train_idx, dtype=np.int64)
    n_take = min(int(n_samples), len(pool))
    sel = rng.choice(pool, size=n_take, replace=False)

    P, C = ds.pad_win, ds.c_sz
    h_all = np.empty((n_take, P, P), dtype=np.float32)
    c_all = np.empty((n_take, C, C), dtype=np.float32)
    sea_all = np.empty((n_take, C, C), dtype=np.float32)
    for b, gi in enumerate(sel):
        si, li = ds._locate(int(gi))
        hq, hsc, c7, sea, _, _, _ = ds._shards[si]
        h_all[b] = hq[li].astype(np.float32) * float(hsc[li, 1]) + float(hsc[li, 0])
        c0 = np.array(c7[li], dtype=np.float32)
        sc0 = np.array(sea[li], dtype=np.float32)
        lat_i = float(ds.metas[int(gi)].get("lat", 0.0))
        if float(c0.min()) < -1.0 and (float(sc0.max()) > 0.25 or float(c0.min()) < -450.0 or (lat_i > 55.0 and float(c0.min()) < -50.0)):
            below = c0 < -0.5
            seed_oc = (sc0 > 0.25) | (c0 < -450.0) | ((lat_i > 55.0) & (c0 < -50.0))
            if seed_oc.any() and below.any():
                offshore = ndimage.binary_propagation(seed_oc, mask=below)
                if offshore.any():
                    sc0 = np.where(offshore, 1.0, sc0).astype(np.float32)
        c_all[b] = c0
        sea_all[b] = sc0

    sl = slice(G1.PAD_MARGIN, G1.PAD_MARGIN + G1.WIN)
    bs = 64
    log_h, log_r = [], []
    for k0 in range(0, n_take, bs):
        h_t = torch.from_numpy(h_all[k0:k0 + bs]).to(dev)
        c_t = torch.from_numpy(c_all[k0:k0 + bs]).to(dev)
        s_c = torch.from_numpy(sea_all[k0:k0 + bs]).to(dev)
        oc_t = G.gauss_t(
            F.interpolate(s_c[:, None], scale_factor=G1.COARSE_FACTOR, mode="bilinear", align_corners=False), 2.0
        )[:, 0].clamp(0.0, 1.0)
        sk = G1.up_plan_t(c_t)
        h_rms = G1.compute_scale_t(
            sk, {"a0": 1.0, "beta": 1.0, "sketch_c1": 0.0, "sketch_c2": 0.0},
            sketch_s=0.0, c7680=c_t, sea_c=s_c, ocean_mask=oc_t,
        )[0][:, sl, sl]
        tgt = (h_t - sk)[:, sl, sl]
        r_rms = torch.sqrt(G.gauss_t(tgt * tgt, G1.BAND_CELLS).clamp(min=G1.S_FLOOR ** 2))
        land = (oc_t[:, sl, sl] < 0.25)
        hs = h_rms[:, 8:-8:8, 8:-8:8].reshape(-1).cpu().numpy()
        rr = r_rms[:, 8:-8:8, 8:-8:8].reshape(-1).cpu().numpy()
        lm = land[:, 8:-8:8, 8:-8:8].reshape(-1).cpu().numpy()
        ok = lm & (hs > 0.5) & (rr > 0.45)
        if ok.any():
            log_h.append(np.log(hs[ok]))
            log_r.append(np.log(rr[ok]))
    lh, lr = np.concatenate(log_h), np.concatenate(log_r)
    beta, log_a0 = np.polyfit(lh, lr, 1)
    beta = float(np.clip(beta, 0.5, 1.3))
    a0 = float(math.exp(log_a0))

    test_sketches = (0.0, 0.35, 0.65, 1.0)
    sk_stds: dict[float, float] = {}
    am_vals: list[float] = []
    n_p2 = min(n_take, 512)
    for sv in test_sketches:
        sq_sum, cnt = 0.0, 0
        c_deg_all = c_all[:n_p2] if sv <= 0.0 else np.stack(
            [G1.degrade_coarse_7680(c_all[i], sea_all[i], sv, rng) for i in range(n_p2)]
        )
        for k0 in range(0, n_p2, bs):
            h_t = torch.from_numpy(h_all[k0:k0 + bs]).to(dev)
            c_t = torch.from_numpy(c_deg_all[k0:k0 + bs]).to(dev)
            s_c = torch.from_numpy(sea_all[k0:k0 + bs]).to(dev)
            oc_t = G.gauss_t(
                F.interpolate(s_c[:, None], scale_factor=G1.COARSE_FACTOR, mode="bilinear", align_corners=False), 2.0
            )[:, 0].clamp(0.0, 1.0)
            sk = G1.up_plan_t(c_t)
            sc_raw, _ = G1.compute_scale_t(
                sk, {"a0": a0, "beta": beta, "sketch_c1": 0.0, "sketch_c2": 0.0},
                sketch_s=sv, c7680=c_t, sea_c=s_c, ocean_mask=oc_t,
            )
            sc_w = sc_raw[:, sl, sl]
            tgt = (h_t - sk)[:, sl, sl]
            land = (oc_t[:, sl, sl] < 0.25)
            yn = (tgt / sc_w.clamp(min=1e-4)).clamp(-12.0, 12.0)
            if land.any():
                sq_sum += float((yn[land] ** 2).sum())
                cnt += int(land.sum())
            if sv == 0.0:
                land_f = land.float()
                denom = land_f.sum(dim=(1, 2)).clamp(min=16.0)
                r_tile = torch.sqrt((((tgt ** 2) * land_f).sum(dim=(1, 2)) / denom).clamp(min=G1.S_FLOOR ** 2))
                s_tile = torch.sqrt((((sc_w ** 2) * land_f).sum(dim=(1, 2)) / denom).clamp(min=G1.S_FLOOR ** 2))
                am_vals.extend(torch.log(r_tile / s_tile).cpu().numpy().tolist())
        sk_stds[sv] = math.sqrt(sq_sum / max(cnt, 1))

    y_scale = float(sk_stds[0.0])
    ratios = np.array([sk_stds[s] / max(y_scale, 1e-6) for s in test_sketches])
    b1 = np.array(test_sketches[1:], dtype=np.float64)
    b2 = b1 ** 2
    rhs = ratios[1:] - 1.0
    c1, c2 = np.linalg.lstsq(np.stack([b1, b2], axis=1), rhs, rcond=None)[0]
    if c1 < 0.0:
        c1 = 0.0
        c2 = max(float(np.dot(b2, rhs) / max(float(np.dot(b2, b2)), 1e-12)), 0.0)
    elif c2 < 0.0:
        c2 = 0.0
        c1 = max(float(np.dot(b1, rhs) / max(float(np.dot(b1, b1)), 1e-12)), 0.0)
    am_mu = float(np.median(am_vals)) if am_vals else 0.0
    return {
        "a0": round(a0, 5), "beta": round(beta, 5), "y_scale": round(y_scale, 5),
        "sketch_c1": round(float(c1), 4), "sketch_c2": round(float(c2), 4), "amount_mean": round(am_mu, 4),
    }


@torch.no_grad()
def assemble_g1_batch(
    raw: dict[str, np.ndarray | torch.Tensor],
    dev: torch.device,
    scale_meta: dict | None = None,
    drop: dict[str, float] | None = None,
    amount_noise: float = 0.12,
    gen: torch.Generator | None = None,
    crop_sz: int = G1.WIN,
    v2_channels: bool | None = None,
) -> dict[str, torch.Tensor]:
    """Pad-first GPU assembly for Stage G1 (supports both 9-ch v1 and 13-ch v2 with regional 100 km ctx + lakes)."""
    sm = {**G1.DEFAULT_SCALE_META, **(scale_meta or {})}
    dp_cfg = DEFAULT_G1_DROP if drop is None else drop
    use_v2 = ("reg_elev_c" in raw) if v2_channels is None else bool(v2_channels)

    def _td(x):
        return (x if torch.is_tensor(x) else torch.from_numpy(x)).to(dev, non_blocking=True)

    h_pad = _td(raw["h_pad"]).float()
    deep_pad = _td(raw["deep_pad"]).float()
    c7_deg = _td(raw["c7_deg"]).float()
    sea_c = _td(raw["sea_c"]).float()
    dr_c = _td(raw["dr_c"]).float()
    sketch_s = _td(raw["sketch_s"]).float()
    fam_idx = _td(raw["fam_idx"]).long()
    B = int(h_pad.shape[0])

    sk_pad = G1.up_plan_t(c7_deg)
    dr_pad = F.interpolate(dr_c[:, None], scale_factor=G1.COARSE_FACTOR, mode="bilinear", align_corners=False)[:, 0]
    oc_pad = G.gauss_t(
        F.interpolate(sea_c[:, None], scale_factor=G1.COARSE_FACTOR, mode="bilinear", align_corners=False), 2.0
    )[:, 0].clamp(0.0, 1.0)
    sc_pad, hp_pad = G1.compute_scale_t(sk_pad, sm, sketch_s=sketch_s, c7680=c7_deg, sea_c=sea_c, ocean_mask=oc_pad)
    y_pad = G1.encode_target_t(h_pad, sk_pad, sc_pad, sm)

    def _rand(shape):
        if gen is None:
            return torch.rand(shape, device=dev)
        t = torch.rand(shape, device=gen.device, generator=gen)
        if t.device == dev or (t.device.type == dev.type and dev.index is None):
            return t
        return t.to(dev, non_blocking=(gen.device.type == "cpu"))

    def _randn(shape):
        if gen is None:
            return torch.randn(shape, device=dev)
        t = torch.randn(shape, device=gen.device, generator=gen)
        if t.device == dev or (t.device.type == dev.type and dev.index is None):
            return t
        return t.to(dev, non_blocking=(gen.device.type == "cpu"))

    tgt_pad = h_pad - sk_pad
    r_loc = torch.sqrt(G.gauss_t(tgt_pad * tgt_pad, G1.AMOUNT_MAP_SIGMA).clamp(min=G1.S_FLOOR ** 2))
    s_loc = torch.sqrt(G.gauss_t(sc_pad * sc_pad, G1.AMOUNT_MAP_SIGMA).clamp(min=G1.S_FLOOR ** 2))
    amap_pad = (torch.log(r_loc / s_loc) - float(sm.get("amount_mean", 0.0)))
    if amount_noise > 0.0:
        n_c = _randn((B, 10, 10)) * float(amount_noise)
        amap_pad = amap_pad + F.interpolate(n_c[:, None], size=amap_pad.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    amap_pad = amap_pad.clamp(-2.5, 2.5) * (1.0 - oc_pad)

    P = int(h_pad.shape[-1])
    margin = (P - crop_sz) // 2
    sl = slice(margin, margin + crop_sz)
    y = y_pad[:, :, sl, sl].contiguous()
    h_c = h_pad[:, sl, sl].contiguous()
    sk_c = sk_pad[:, sl, sl].contiguous()
    sc_c = sc_pad[:, sl, sl].contiguous()
    oc_c = oc_pad[:, sl, sl].contiguous()
    deep_c = deep_pad[:, sl, sl].contiguous()

    tgt_c = h_c - sk_c
    land_w = (oc_c < 0.5).float()
    has_land = land_w.sum(dim=(1, 2)) >= 16.0
    w_use = torch.where(has_land.view(B, 1, 1), land_w, torch.ones_like(land_w))
    denom = w_use.sum(dim=(1, 2)).clamp(min=16.0)
    r_tile = torch.sqrt((((tgt_c ** 2) * w_use).sum(dim=(1, 2)) / denom).clamp(min=G1.S_FLOOR ** 2))
    s_tile = torch.sqrt((((sc_c ** 2) * w_use).sum(dim=(1, 2)) / denom).clamp(min=G1.S_FLOOR ** 2))
    am_raw = torch.log(r_tile / s_tile) - float(sm.get("amount_mean", 0.0))

    def _keep(p: float) -> torch.Tensor:
        if p <= 0.0:
            return torch.ones(B, device=dev, dtype=torch.float32)
        if p >= 1.0:
            return torch.zeros(B, device=dev, dtype=torch.float32)
        return (_rand(B) >= float(p)).float()

    keep_all = _keep(dp_cfg.get("all", 0.0))
    keep_hp = _keep(dp_cfg.get("plan_hp", 0.0))
    # Drop plan_hp 100% on rough buyer sketches (sketch_s >= 0.45) so hard Voronoi/contour edges NEVER copy through!
    if float(dp_cfg.get("plan_hp", 0.0)) > 0.0:
        keep_hp = torch.where(sketch_s >= 0.45, torch.zeros_like(keep_hp), keep_hp)
    keep_dr = _keep(dp_cfg.get("drain", 0.0))
    keep_amap = _keep(dp_cfg.get("amount_map", 0.0))
    keep_am = _keep(dp_cfg.get("amount", 0.0))
    keep_fm = _keep(dp_cfg.get("family", 0.0))

    lake_pad_t, keep_lake_t, re_pad_t, rr_pad_t = None, 0.0, None, None
    lake_c = torch.zeros_like(oc_c)
    lake_told_c = torch.zeros(B, device=dev, dtype=torch.float32)
    if use_v2:
        lake_pad_t = _td(raw["lake_pad"]).float() if "lake_pad" in raw else torch.zeros_like(h_pad)
        has_lk = _td(raw["has_lake"]).float() if "has_lake" in raw else torch.zeros(B, device=dev)
        keep_lake_t = _keep(dp_cfg.get("lake", 0.50)) * has_lk
        lake_c = lake_pad_t[:, sl, sl].contiguous()
        lake_told_c = keep_lake_t
        if "reg_elev_c" in raw and "reg_relf_c" in raw:
            re_c_t = _td(raw["reg_elev_c"]).float()
            rr_c_t = _td(raw["reg_relf_c"]).float()
        else:
            re_c_t, rr_c_t = G1.compute_regional_context_100km_t(c7_deg, crop_sz=c7_deg.shape[-1])
        re_pad_t = F.interpolate(re_c_t[:, None], scale_factor=G1.COARSE_FACTOR, mode="bilinear", align_corners=False)[:, 0]
        rr_pad_t = F.interpolate(rr_c_t[:, None], scale_factor=G1.COARSE_FACTOR, mode="bilinear", align_corners=False)[:, 0]

    csp_pad = G1.build_cond_sp_t(
        sk_pad, hp_pad, sc_pad, dr_pad, oc_pad,
        sketch_s=sketch_s, amount_map=amap_pad,
        keep_hp=keep_hp, keep_dr=keep_dr, keep_amap=keep_amap, keep_all=keep_all,
        lake_mask=lake_pad_t, keep_lake=keep_lake_t, reg_elev=re_pad_t, reg_relf=rr_pad_t,
        v2_channels=use_v2,
    )
    csp = csp_pad[:, :, sl, sl].contiguous()

    if amount_noise > 0.0:
        am_n = _randn(B) * float(amount_noise)
    else:
        am_n = 0.0
    cv = torch.zeros((B, G1.COND_DIM), device=dev, dtype=torch.float32)
    cv[:, 0] = (am_raw + am_n).clamp(-2.5, 2.5) * keep_am
    cv[:, 1] = keep_am
    valid_fm = (fam_idx >= 0) & (fam_idx < len(G1.FAMILIES))
    fm_active = valid_fm.float() * keep_fm
    safe_idx = (2 + fam_idx.clamp(0, len(G1.FAMILIES) - 1)).unsqueeze(1)
    cv.scatter_(1, safe_idx, fm_active.unsqueeze(1))
    cv[:, 2 + len(G1.FAMILIES)] = fm_active
    cv = cv * keep_all[:, None]

    is_karst = ((fam_idx == G1.FAMILIES.index("karst")) | (fam_idx == G1.FAMILIES.index("karst_plateau"))).float()
    # Full 1.0 weight everywhere including ocean (prevents 25-32m ocean ripples on Andes/Norway trenches!)
    mask = torch.ones_like(y)
    return {
        "y": y, "cond_sp": csp, "cond_vec": cv, "mask": mask,
        "h": h_c, "sk": sk_c, "sc": sc_c, "sea": oc_c, "lake": lake_c, "lake_told": lake_told_c,
        "is_karst": is_karst, "deep": deep_c, "sketch_s": sketch_s,
        "sk_pad": sk_pad, "sc_pad": sc_pad, "csp_pad": csp_pad, "oc_pad": oc_pad,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=30000)
    ap.add_argument("--shards", type=int, default=6)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--cop-path", default=str(G1.COP960_DEFAULT))
    ap.add_argument("--wbm-path", default="")
    ap.add_argument("--etopo-path", default=str(G1.ETOPO60_DEFAULT))
    ap.add_argument("--anchors-json", default="")
    ap.add_argument("--v2-sharp", action="store_true", help="Pack sharp 4\" cop120_global_dm + WBM + 96x96 ctx + target-only 0-leak exclusion")
    ap.add_argument("--precompute-d8", action="store_true")
    a = ap.parse_args()
    mf = pack_shards(
        Path(a.out), n_total=a.n, n_shards=a.shards, workers=a.workers, seed=a.seed,
        cop_path=Path(a.cop_path), wbm_path=(Path(a.wbm_path) if a.wbm_path else None),
        etopo_path=Path(a.etopo_path),
        anchors_json=(Path(a.anchors_json) if a.anchors_json else None),
        v2_sharp=a.v2_sharp,
    )
    if a.precompute_d8:
        ds = G1ShardDataset(Path(a.out), v2_channels=a.v2_sharp)
        ds.ensure_sharp_area_cache(workers=a.workers)
    print("DONE g1_pack:", json.dumps(mf), flush=True)


if __name__ == "__main__":
    main()
