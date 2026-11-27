#!/usr/bin/env python3
"""S1 Global 240 m Bare-Earth Copernicus Mosaic builder & fast UTM 64x64 box reader.

Downsamples all local bare-earth Copernicus GLO-30 tiles (build/sources-1920/earth30, preferring
earth30/drain/ where drained) into a single compact tiled ZSTD GeoTIFF (~300-450 MB, int16 at 0.5 m
resolution, 8 arcsec = 450 px/deg, covering lat [-60, +85], lon [-180, +180]).

Used for:
  1. Supplying real, unreflected 15.36 km (64x64 @ 240 m) outer margins around every 10 km lidar tile
     on Colab packing VMs without uploading 60 GB of raw earth30 (kills B5 & H1 margin/drainage shift).
  2. Fast, exact Earth 240 m skeleton baking into world-r77-real/skeleton240 (kills B3).

    build/td-venv/bin/python runtime/tdrt/tools/train/lv30_mosaic.py --build
    build/td-venv/bin/python runtime/tdrt/tools/train/lv30_mosaic.py --selftest
"""
import argparse
import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject
from rasterio.windows import Window

REPO = Path(__file__).resolve().parents[1]
EARTH30 = REPO / "build/sources-1920/earth30"
OUT_DEFAULT = REPO / "build/td-train/cop240_global.tif"

PPD = 450               # 450 px/deg = 8 arcsec (~247 m equator, ~195 m @ 36N, ~120 m @ 61N)
LAT_MIN, LAT_MAX = -60, 85
LON_MIN, LON_MAX = -180, 180
SCALE_M = 1.0           # int16 stored in whole metres (1 m resolution, ~750 MB global ZSTD)
NODATA = -32768
TILE_RE = re.compile(r"_([NS])(\d\d)_00_([EW])(\d\d\d)_00_")


def _read_one(args):
    tif_path, drain_path = args
    p = Path(tif_path)
    mt = TILE_RE.search(p.name)
    if not mt:
        return None
    lat = int(mt.group(2)) * (1 if mt.group(1) == "N" else -1)
    lon = int(mt.group(4)) * (1 if mt.group(3) == "E" else -1)
    if lat < LAT_MIN or lat >= LAT_MAX or lon < LON_MIN or lon >= LON_MAX:
        return None
    try:
        with rasterio.open(p) as s:
            if not s.tags().get("BARE_EARTH"):
                return None
            sc = float(s.scales[0]) if s.scales and s.scales[0] else 1.0
            of = float(s.offsets[0]) if s.offsets else 0.0
            arr = s.read(1, out_shape=(PPD, PPD), resampling=Resampling.average).astype(np.float32) * sc + of
            nod = s.nodata
        if drain_path and Path(drain_path).exists():
            # earth30/drain/*.tif is a delta in scaled units added to earth30
            with rasterio.open(drain_path) as ds:
                dsc = float(ds.scales[0]) if ds.scales and ds.scales[0] else 1.0
                dof = float(ds.offsets[0]) if ds.offsets else 0.0
                arr = arr + ds.read(1, out_shape=(PPD, PPD), resampling=Resampling.average).astype(np.float32) * dsc + dof
        bad = ~np.isfinite(arr) | (arr < -1000.0) | (arr > 10000.0)
        if nod is not None and np.isfinite(nod):
            bad |= (arr == nod * sc + of)
        q = np.clip(np.round(np.where(bad, 0.0, arr) / SCALE_M), -32000, 32000).astype(np.int16)
        q[bad] = NODATA
        return lat, lon, q
    except Exception:
        return None


def build_mosaic(earth30_dir=EARTH30, out_path=OUT_DEFAULT, workers=10):
    t0 = time.time()
    earth30_dir, out_path = Path(earth30_dir), Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    drain_dir = earth30_dir / "drain"
    tifs = sorted(earth30_dir.glob("*.tif"))
    jobs = [(str(p), str(drain_dir / p.name) if (drain_dir / p.name).exists() else "") for p in tifs]
    H = (LAT_MAX - LAT_MIN) * PPD
    W = (LON_MAX - LON_MIN) * PPD
    transform = from_origin(LON_MIN, LAT_MAX, 1.0 / PPD, 1.0 / PPD)
    tmp_path = out_path.with_suffix(".tmp.tif")
    profile = {
        "driver": "GTiff",
        "height": H,
        "width": W,
        "count": 1,
        "dtype": "int16",
        "crs": "EPSG:4326",
        "transform": transform,
        "nodata": NODATA,
        "tiled": True,
        "blockxsize": 256,
        "blockysize": 256,
        "compress": "ZSTD",
        "zstd_level": 6,
        "predictor": 2,
        "BIGTIFF": "IF_SAFER",
        "SPARSE_OK": "TRUE",
    }
    written, skipped = 0, 0
    with rasterio.open(tmp_path, "w", **profile) as dst:
        dst.update_tags(SCALE_M=str(SCALE_M), SOURCE="earth30+drain", BARE_EARTH="meta-canopy-curve-v1")
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for res in ex.map(_read_one, jobs, chunksize=16):
                if res is None:
                    skipped += 1
                    continue
                lat, lon, q = res
                row0 = (LAT_MAX - (lat + 1)) * PPD
                col0 = (lon - LON_MIN) * PPD
                dst.write(q, 1, window=Window(col0, row0, PPD, PPD))
                written += 1
                if written % 1000 == 0:
                    print(f"mosaic: {written}/{len(jobs)} tiles ({time.time() - t0:.1f}s)", flush=True)
    tmp_path.replace(out_path)
    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"DONE mosaic: {out_path} ({mb:.1f} MB), written={written}, skipped={skipped} in {time.time() - t0:.1f}s", flush=True)


def sample_box_240(mosaic_ds, dst_crs, left, top, dx=240.0, n=64):
    """Warp an n x n (default 64x64 @ 240 m = 15.36 km) bare-earth 240 m elevation box in metres (float64)
    from an open cop240_global.tif dataset. Unpopulated ocean tiles read as 0.0 m (sea level)."""
    dst = np.full((n, n), np.nan, dtype=np.float32)
    dst_transform = from_origin(left, top, dx, dx)
    reproject(
        source=rasterio.band(mosaic_ds, 1),
        destination=dst,
        src_transform=mosaic_ds.transform,
        src_crs=mosaic_ds.crs,
        src_nodata=NODATA,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        dst_nodata=np.nan,
        resampling=Resampling.average,
    )
    out = dst.astype(np.float64) * SCALE_M
    return np.where(np.isfinite(out), out, 0.0)


def selftest(out_path=OUT_DEFAULT):
    with rasterio.open(out_path) as ds:
        # Grand Canyon (36.10N, -112.10W in UTM 12N EPSG:32612)
        from rasterio.warp import transform as rtx
        xs, ys = rtx("EPSG:4326", "EPSG:32612", [-112.10], [36.10])
        box = sample_box_240(ds, "EPSG:32612", xs[0] - 32 * 240.0, ys[0] + 32 * 240.0, 240.0, 64)
        print(f"Grand Canyon 64x64 @ 240m: min={box.min():.1f}m med={np.median(box):.1f}m max={box.max():.1f}m std={box.std():.1f}m")
        assert box.max() > 1800 and box.min() < 1200 and np.isfinite(box).all(), "Grand Canyon check failed"
        # Guilin / Xingping (24.92N, 110.52E in UTM 49N EPSG:32649)
        xs, ys = rtx("EPSG:4326", "EPSG:32649", [110.52], [24.92])
        box_g = sample_box_240(ds, "EPSG:32649", xs[0] - 32 * 240.0, ys[0] + 32 * 240.0, 240.0, 64)
        print(f"Guilin 64x64 @ 240m:       min={box_g.min():.1f}m med={np.median(box_g):.1f}m max={box_g.max():.1f}m std={box_g.std():.1f}m")
        assert box_g.max() > 300 and np.isfinite(box_g).all(), "Guilin check failed"
    print("lv30_mosaic selftest OK!")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--earth30", default=str(EARTH30))
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    if a.build:
        build_mosaic(a.earth30, a.out, a.workers)
    if a.selftest:
        selftest(a.out)


if __name__ == "__main__":
    main()
