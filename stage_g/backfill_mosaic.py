#!/usr/bin/env python3
"""Global bare-earth 240 m Copernicus GLO-30 + Meta CHM mosaic builder/backfiller (`cop240_global_v2.tif`).

Commercial-clean sources (see `docs/credits.md`):
  - Copernicus DEM GLO-30 (WorldDEM-30) on AWS Open Data (`copernicus-dem-30m`, COG overviews at 450x450 = 8 arcsec).
  - Meta / WRI High Resolution Canopy Height Maps 10-deg average tiles on AWS (`dataforgood-fb-data`, CC BY 4.0).
  - Empirical bare-earth canopy subtraction curve (`meta-canopy-curve-v1`, fitted against 3DEP lidar ground).
  - Coastal guard: canopy subtraction is applied ONLY where |cop_m| > 0.25 m (and land > 0.25 m is clamped >= 0.0 m),
    eliminating -42 m coastal ocean artifacts while preserving inland depressions (Dead Sea, Death Valley).

Grid matches `cop240_global.tif` exactly:
  EPSG:4326, [-180, +180] x [-60, +85], 450 px/deg (162000 x 65250), int16 (1.0 m), nodata=-32768, tiled 256x256 ZSTD.

Usage:
  # Self-test live AWS fetch on 2 missing regions (Uluru Australia + Iceland):
  ~/Code/Pilgrim/build/td-venv/bin/python stage_g/backfill_mosaic.py --selftest

  # Full global build (or backfill starting from an existing cop240_global.tif) on Colab high-RAM CPU VM:
  python3 -u stage_g/backfill_mosaic.py --out /content/cop240_global_v2.tif --cop-workers 20 --resume
  python3 -u stage_g/backfill_mosaic.py --base-mosaic /content/cop240_global.tif --out /content/cop240_global_v2.tif --cop-workers 20 --resume
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.warp import reproject
from rasterio.windows import Window

PPD = 450  # 450 px/deg = 8 arcsec (~247 m equator, ~195 m @ 36N)
LAT_MIN, LAT_MAX = -60, 85
LON_MIN, LON_MAX = -180, 180
NODATA = -32768

COP_LIST_URL = "https://copernicus-dem-30m.s3.amazonaws.com/tileList.txt"
COP_COG_URL = "/vsicurl/https://copernicus-dem-30m.s3.amazonaws.com/{n}/{n}.tif"
META_S3_PREFIX = "forests/v1/alsgedi_global_v6_float_epsg4326_v3_10deg/"
META_S3_LIST = "https://dataforgood-fb-data.s3.amazonaws.com/?list-type=2&prefix=" + META_S3_PREFIX
META_URL_BASE = "https://dataforgood-fb-data.s3.amazonaws.com/" + META_S3_PREFIX
ETOPO_URL = "https://www.ngdc.noaa.gov/mgg/global/relief/ETOPO2022/data/60s/60s_surface_elev_gtif/ETOPO_2022_v1_60s_N90W180_surface.tif"

# Bare-earth Meta CHM canopy-subtraction curve (`meta-canopy-curve-v1`, fitted against 3DEP lidar ground)
META_EDGES = np.array(
    [0.0, 1.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 18.0, 21.0, 25.0, 30.0, 35.0, 40.0, 50.0, 80.0],
    dtype=np.float32,
)
META_CTR = 0.5 * (META_EDGES[:-1] + META_EDGES[1:])
META_MED = np.array(
    [0.0, 1.76, 2.99, 4.87, 6.81, 8.75, 10.65, 13.43, 17.23, 21.06, 25.4, 32.27, 36.83, 41.45, 41.45, 41.45],
    dtype=np.float32,
)

TILE_RE = re.compile(r"Copernicus_DSM_COG_10_([NS])(\d\d)_00_([EW])(\d\d\d)_00_DEM")


def parse_cop_tile(name: str) -> tuple[int, int] | None:
    m = TILE_RE.search(name)
    if not m:
        return None
    lat = int(m.group(2)) * (1 if m.group(1) == "N" else -1)
    lon = int(m.group(4)) * (1 if m.group(3) == "E" else -1)
    return lat, lon


def list_cop_tiles() -> dict[tuple[int, int], str]:
    txt = urllib.request.urlopen(COP_LIST_URL, timeout=30).read().decode("utf-8")
    out = {}
    for line in txt.splitlines():
        n = line.strip()
        if not n:
            continue
        ll = parse_cop_tile(n)
        if ll is None:
            continue
        la, lo = ll
        if LAT_MIN <= la < LAT_MAX and LON_MIN <= lo < LON_MAX:
            out[(la, lo)] = n
    return out


def list_meta_chm_tiles() -> dict[tuple[int, int], tuple[str, int]]:
    """Return {(lat10_sw, lon10_sw): (filename, size_bytes)} by listing Meta's public AWS S3 bucket."""
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    token = None
    out: dict[tuple[int, int], tuple[str, int]] = {}
    while True:
        url = META_S3_LIST + ("&continuation-token=" + urllib.parse.quote(token, safe="") if token else "")
        xml = urllib.request.urlopen(url, timeout=30).read()
        root = ET.fromstring(xml)
        for item in root.findall(".//s3:Contents", ns):
            key = item.find("s3:Key", ns).text
            if not key.endswith("_avg.tif"):
                continue
            fname = key.split("/")[-1]
            sz = int(item.find("s3:Size", ns).text)
            # meta_chm_lat=50.0_lon=-130.0_avg.tif (NW corner -> SW corner is lat_top - 10)
            parts = fname.split("lat=")[1].split("_lon=")
            lat_top = int(round(float(parts[0])))
            lon_left = int(round(float(parts[1].split("_")[0])))
            out[(lat_top - 10, lon_left)] = (fname, sz)
        trunc = root.find(".//s3:IsTruncated", ns)
        if trunc is None or trunc.text != "true":
            break
        token = root.find(".//s3:NextContinuationToken", ns).text
    return out


def _download_file(url: str, dest: Path, connections: int = 8) -> bool:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("aria2c"):
        n = str(max(1, connections))
        run = subprocess.run(
            [
                "aria2c", "-c", "-x", n, "-s", n, "--file-allocation=none",
                "--console-log-level=error", "--timeout=60", "--max-tries=4",
                "--retry-wait=3", "--summary-interval=0",
                "-d", str(dest.parent), "-o", dest.name, url,
            ],
            capture_output=True, text=True,
        )
        if run.returncode == 0 and dest.is_file() and not (dest.parent / (dest.name + ".aria2")).exists():
            return True
    # Parallel ranged HTTP fallback (zero external dependencies)
    try:
        req = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=30) as resp:
            total = int(resp.headers.get("Content-Length", "0"))
    except Exception:
        total = 0

    tmp = dest.with_suffix(dest.suffix + ".part")
    if total > 16 * 1024 * 1024 and connections > 1:
        n_parts = min(connections, 8)
        chunk = (total + n_parts - 1) // n_parts
        with open(tmp, "wb") as f:
            f.truncate(total)

        def _fetch_range(i: int):
            lo = i * chunk
            hi = min(total - 1, lo + chunk - 1)
            if lo > hi:
                return
            for attempt in range(4):
                try:
                    r = urllib.request.Request(url, headers={"Range": f"bytes={lo}-{hi}"})
                    with urllib.request.urlopen(r, timeout=120) as resp:
                        pos = lo
                        with open(tmp, "r+b") as wf:
                            wf.seek(pos)
                            while True:
                                buf = resp.read(1024 * 1024)
                                if not buf:
                                    break
                                wf.write(buf)
                                pos += len(buf)
                    return
                except Exception:
                    if attempt == 3:
                        raise
                    time.sleep(2 * (attempt + 1))

        try:
            with ThreadPoolExecutor(max_workers=n_parts) as ex:
                list(ex.map(_fetch_range, range(n_parts)))
            tmp.replace(dest)
            return True
        except Exception:
            tmp.unlink(missing_ok=True)
            return False

    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp, open(tmp, "wb") as wf:
                shutil.copyfileobj(resp, wf, length=2 * 1024 * 1024)
            tmp.replace(dest)
            return True
        except Exception:
            if attempt == 3:
                tmp.unlink(missing_ok=True)
                return False
            time.sleep(2 * (attempt + 1))
    return False


def _load_meta_block(chm_path: Path, lat10: int, lon10: int, ppd: int = PPD) -> np.ndarray:
    """Downsample a 10x10 deg Meta CHM tile (40000x40000 uint16 cm) to (10*ppd)x(10*ppd) float32 metres."""
    with rasterio.Env(GDAL_NUM_THREADS="ALL_CPUS"):
        with rasterio.open(chm_path) as src:
            b = src.bounds
            exact_box = (
                abs(b.left - lon10) < 1e-3
                and abs(b.right - (lon10 + 10)) < 1e-3
                and abs(b.bottom - lat10) < 1e-3
                and abs(b.top - (lat10 + 10)) < 1e-3
            )
            if exact_box:
                arr = src.read(1, out_shape=(10 * ppd, 10 * ppd), resampling=Resampling.average).astype(np.float32)
                arr *= 0.01
                return arr
            dst = np.full((10 * ppd, 10 * ppd), np.nan, dtype=np.float32)
            dst_tf = from_origin(float(lon10), float(lat10 + 10), 1.0 / ppd, 1.0 / ppd)
            reproject(
                source=rasterio.band(src, 1),
                destination=dst,
                src_transform=src.transform,
                src_crs=src.crs,
                src_nodata=None,
                dst_transform=dst_tf,
                dst_crs="EPSG:4326",
                dst_nodata=np.nan,
                resampling=Resampling.average,
                num_threads=os.cpu_count() or 4,
            )
            dst *= 0.01
            return dst


def _fetch_cop(tile_name: str, ppd: int = PPD, retries: int = 4) -> np.ndarray | None:
    url = COP_COG_URL.format(n=tile_name)
    for attempt in range(retries):
        try:
            with rasterio.open(url) as src:
                arr = src.read(1, out_shape=(ppd, ppd), resampling=Resampling.average).astype(np.float32)
                nod = src.nodata
                if nod is not None and np.isfinite(nod):
                    arr = np.where(arr == nod, np.nan, arr)
                return arr
        except Exception:
            if attempt + 1 < retries:
                time.sleep(1.5 * (attempt + 1))
    return None


def _existing_tiles_mask(mosaic_path: Path) -> set[tuple[int, int]]:
    """Fast scan (~1-2 s) detecting which 1x1 deg tiles already hold valid pixels in the mosaic."""
    present: set[tuple[int, int]] = set()
    n_lat = LAT_MAX - LAT_MIN  # 145
    n_lon = LON_MAX - LON_MIN  # 360
    sub = 4
    with rasterio.open(mosaic_path) as ds:
        coarse = ds.read(1, out_shape=(n_lat * sub, n_lon * sub), resampling=Resampling.nearest)
    blocks = coarse.reshape(n_lat, sub, n_lon, sub)
    valid = (blocks != NODATA).any(axis=(1, 3))
    for r, c in np.argwhere(valid):
        la = LAT_MAX - 1 - int(r)
        lo = LON_MIN + int(c)
        present.add((la, lo))
    return present


def _create_empty_mosaic(path: Path, ppd: int = PPD):
    H = (LAT_MAX - LAT_MIN) * ppd
    W = (LON_MAX - LON_MIN) * ppd
    profile = {
        "driver": "GTiff",
        "height": H,
        "width": W,
        "count": 1,
        "dtype": "int16",
        "crs": "EPSG:4326",
        "transform": from_origin(LON_MIN, LAT_MAX, 1.0 / ppd, 1.0 / ppd),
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
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", **profile) as dst:
        dst.update_tags(
            SCALE_M="1.0",
            PPD=str(ppd),
            SOURCE="copernicus-glo30-aws+meta-chm",
            BARE_EARTH="meta-canopy-curve-v1-coastal-guarded",
        )


def _apply_canopy_and_quantize(cop: np.ndarray, chm_1deg: np.ndarray | None) -> np.ndarray:
    bad = ~np.isfinite(cop) | (cop < -1000.0) | (cop > 10000.0)
    h = np.where(bad, 0.0, cop).astype(np.float32)
    if chm_1deg is not None:
        valid_chm = np.isfinite(chm_1deg) & (chm_1deg > 0.0)
        corr = np.where(valid_chm, np.interp(np.nan_to_num(chm_1deg), META_CTR, META_MED), 0.0).astype(np.float32)
        # Coastal guard: never subtract canopy on open-sea 0 m pixels; land >0.25 m clamped >= 0 m
        h = np.where(h > 0.25, np.maximum(h - corr, 0.0), h)
    q = np.clip(np.rint(h), -32000, 32000).astype(np.int16)
    q[bad] = NODATA
    return q


def build_or_backfill(
    out_path: Path,
    base_mosaic: Path | None = None,
    ppd: int = PPD,
    cop_workers: int = 16,
    resume: bool = True,
    limit_blocks: int = 0,
    only_tiles: set[tuple[int, int]] | None = None,
    tmp_dir: Path | None = None,
) -> dict:
    # Configure GDAL once at process level (VSI_CACHE=FALSE avoids O(N^2) RAM/lookup bloat across 19k COGs)
    os.environ["VSI_CACHE"] = "FALSE"
    os.environ["GDAL_CACHEMAX"] = "128"
    os.environ["GDAL_DISABLE_READDIR_ON_OPEN"] = "EMPTY_DIR"
    os.environ["CPL_VSIL_CURL_ALLOWED_EXTENSIONS"] = ".tif"
    os.environ["GDAL_HTTP_MAX_RETRY"] = "4"
    os.environ["GDAL_HTTP_RETRY_DELAY"] = "2"
    os.environ["GDAL_HTTP_TIMEOUT"] = "45"

    t0 = time.time()
    out_path = Path(out_path)
    if not out_path.exists():
        if base_mosaic is not None and Path(base_mosaic).is_file():
            with rasterio.open(base_mosaic) as bsrc:
                same_grid = (bsrc.height == (LAT_MAX - LAT_MIN) * ppd and bsrc.width == (LON_MAX - LON_MIN) * ppd)
            if same_grid:
                print(f"Copying base mosaic {base_mosaic} -> {out_path}...", flush=True)
                out_path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(base_mosaic, out_path)
            else:
                print(f"Resampling base mosaic {base_mosaic} -> {out_path} at ppd={ppd}...", flush=True)
                _create_empty_mosaic(out_path, ppd=ppd)
                with rasterio.open(base_mosaic) as bsrc, rasterio.open(out_path, "r+") as dst:
                    # Resample in 10-deg latitude bands so RAM stays small and coastal nodata stays exact
                    for lat_hi in range(LAT_MAX, LAT_MIN, -10):
                        lat_lo = max(LAT_MIN, lat_hi - 10)
                        h_band = (lat_hi - lat_lo) * ppd
                        w_band = (LON_MAX - LON_MIN) * ppd
                        r0 = (LAT_MAX - lat_hi) * ppd
                        dst_arr = np.full((h_band, w_band), np.nan, dtype=np.float32)
                        dst_tf = from_origin(float(LON_MIN), float(lat_hi), 1.0 / ppd, 1.0 / ppd)
                        reproject(
                            source=rasterio.band(bsrc, 1),
                            destination=dst_arr,
                            src_transform=bsrc.transform,
                            src_crs=bsrc.crs,
                            src_nodata=bsrc.nodata,
                            dst_transform=dst_tf,
                            dst_crs="EPSG:4326",
                            dst_nodata=np.nan,
                            resampling=Resampling.average,
                            num_threads=os.cpu_count() or 4,
                        )
                        bad = ~np.isfinite(dst_arr)
                        q = np.clip(np.rint(np.nan_to_num(dst_arr)), -32000, 32000).astype(np.int16)
                        q[bad] = NODATA
                        dst.write(q, 1, window=Window(0, r0, w_band, h_band))
        else:
            print(f"Creating fresh global sparse ZSTD mosaic at {out_path} (ppd={ppd})...", flush=True)
            _create_empty_mosaic(out_path, ppd=ppd)

    print("Listing Copernicus GLO-30 tiles and Meta CHM 10-deg tiles from AWS S3...", flush=True)
    cop_tiles = list_cop_tiles()
    meta_tiles = list_meta_chm_tiles()
    if only_tiles is not None:
        cop_tiles = {ll: n for ll, n in cop_tiles.items() if ll in only_tiles}

    present = _existing_tiles_mask(out_path) if resume else set()
    missing = {ll: n for ll, n in cop_tiles.items() if ll not in present}
    print(
        json.dumps({
            "ppd": ppd,
            "cop_total_in_bounds": len(cop_tiles),
            "already_present": len(present),
            "missing_to_fill": len(missing),
            "meta_chm_blocks_available": len(meta_tiles),
        }),
        flush=True,
    )
    if not missing:
        return {"written": 0, "failed": 0, "already_present": len(present), "elapsed_s": round(time.time() - t0, 1)}

    # Group missing 1-deg tiles by their 10-deg Meta CHM cell
    by_block: dict[tuple[int, int], list[tuple[int, int, str]]] = {}
    for (la, lo), name in sorted(missing.items()):
        blk = ((la // 10) * 10, (lo // 10) * 10)
        by_block.setdefault(blk, []).append((la, lo, name))

    blocks = sorted(by_block.keys())
    if limit_blocks > 0:
        blocks = blocks[:limit_blocks]

    work_dir = Path(tmp_dir) if tmp_dir else Path(tempfile.mkdtemp(prefix="g2_backfill_"))
    work_dir.mkdir(parents=True, exist_ok=True)

    def _dl_meta_for(blk_key: tuple[int, int]) -> Path | None:
        info = meta_tiles.get(blk_key)
        if info is None:
            return None
        m_name, m_sz = info
        chm_file = work_dir / m_name
        ok = _download_file(META_URL_BASE + m_name, chm_file, connections=8)
        if ok and chm_file.is_file():
            return chm_file
        print(f"  WARN: Meta CHM download failed for {m_name} ({m_sz / 1e6:.1f} MB)", flush=True)
        chm_file.unlink(missing_ok=True)
        return None

    written, failed, blocks_done = 0, 0, 0
    try:
        with ThreadPoolExecutor(max_workers=1) as dl_ex:
            next_fut = dl_ex.submit(_dl_meta_for, blocks[0]) if blocks else None
            # Flush & close mosaic every 10 blocks so TIFF IFD persists for --resume and GDAL cache stays flat
            for chunk_start in range(0, len(blocks), 10):
                chunk_end = min(chunk_start + 10, len(blocks))
                with rasterio.Env(GDAL_CACHEMAX=256 * 1024 * 1024, VSI_CACHE=False):
                    with rasterio.open(out_path, "r+") as dst:
                        for bi in range(chunk_start, chunk_end):
                            lat10, lon10 = blocks[bi]
                            t_b = time.time()
                            tile_jobs = by_block[(lat10, lon10)]

                            # Wait for prefetched Meta CHM and immediately start prefetching the next block's Meta CHM
                            chm_file = next_fut.result() if next_fut is not None else None
                            next_fut = dl_ex.submit(_dl_meta_for, blocks[bi + 1]) if (bi + 1 < len(blocks)) else None

                            chm_grid = None
                            if chm_file is not None:
                                try:
                                    chm_grid = _load_meta_block(chm_file, lat10, lon10, ppd=ppd)
                                except Exception as e:
                                    print(f"  WARN: Meta CHM read failed for {chm_file.name}: {e}", flush=True)
                                finally:
                                    chm_file.unlink(missing_ok=True)

                            # 2) Fetch all missing Copernicus 1-deg COG overviews in this 10-deg block in parallel
                            fetched: dict[tuple[int, int], np.ndarray | None] = {}
                            with ThreadPoolExecutor(max_workers=cop_workers) as ex:
                                futs = {ex.submit(_fetch_cop, name, ppd): (la, lo) for la, lo, name in tile_jobs}
                                for fut in as_completed(futs):
                                    fetched[futs[fut]] = fut.result()

                            # 3) Subtract canopy (coastal-guarded) and write 1-deg blocks into mosaic
                            blk_ok = 0
                            for la, lo, _ in tile_jobs:
                                cop = fetched.get((la, lo))
                                if cop is None:
                                    failed += 1
                                    continue
                                chm_sub = None
                                if chm_grid is not None:
                                    r0 = (lat10 + 10 - (la + 1)) * ppd
                                    c0 = (lo - lon10) * ppd
                                    chm_sub = chm_grid[r0:r0 + ppd, c0:c0 + ppd]
                                q = _apply_canopy_and_quantize(cop, chm_sub)
                                row0 = (LAT_MAX - (la + 1)) * ppd
                                col0 = (lo - LON_MIN) * ppd
                                dst.write(q, 1, window=Window(col0, row0, ppd, ppd))
                                written += 1
                                blk_ok += 1

                            blocks_done += 1
                            if (bi + 1) % 5 == 0 or bi == 0 or bi + 1 == len(blocks):
                                print(
                                    json.dumps({
                                        "block": f"{bi + 1}/{len(blocks)}",
                                        "cell": [lat10, lon10],
                                        "blk_tiles": f"{blk_ok}/{len(tile_jobs)}",
                                        "has_chm": chm_grid is not None,
                                        "written_total": written,
                                        "failed_total": failed,
                                        "blk_s": round(time.time() - t_b, 1),
                                        "elapsed_min": round((time.time() - t0) / 60.0, 2),
                                    }),
                                    flush=True,
                                )
    finally:
        if tmp_dir is None:
            shutil.rmtree(work_dir, ignore_errors=True)

    mb = out_path.stat().st_size / (1024 * 1024)
    summary = {
        "out": str(out_path),
        "size_mb": round(mb, 1),
        "blocks_done": blocks_done,
        "written": written,
        "failed": failed,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    print("DONE backfill_mosaic:", json.dumps(summary), flush=True)
    return summary


def download_etopo(dest: Path) -> Path:
    dest = Path(dest)
    if dest.is_file() and dest.stat().st_size > 300_000_000:
        print(f"ETOPO already present: {dest} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
        return dest
    # Configure GDAL once at process level (VSI_CACHE=FALSE avoids O(N^2) RAM/lookup bloat across 19k COGs)
    os.environ["VSI_CACHE"] = "FALSE"
    os.environ["GDAL_CACHEMAX"] = "128"
    os.environ["GDAL_DISABLE_READDIR_ON_OPEN"] = "EMPTY_DIR"
    os.environ["CPL_VSIL_CURL_ALLOWED_EXTENSIONS"] = ".tif"
    os.environ["GDAL_HTTP_MAX_RETRY"] = "4"
    os.environ["GDAL_HTTP_RETRY_DELAY"] = "2"
    os.environ["GDAL_HTTP_TIMEOUT"] = "45"

    t0 = time.time()
    print(f"Downloading NOAA ETOPO 2022 60s -> {dest}...", flush=True)
    ok = _download_file(ETOPO_URL, dest, connections=8)
    assert ok and dest.is_file() and dest.stat().st_size > 300_000_000, f"ETOPO download failed: {dest}"
    print(f"Downloaded ETOPO ({dest.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s", flush=True)
    return dest


def selftest():
    """Live 2-tile AWS check: Uluru (Australia, S25_E131) + Iceland (N64_W019, >60 deg)."""
    tmp_dir = Path(tempfile.mkdtemp(prefix="g2_backfill_test_"))
    try:
        out_tif = tmp_dir / "test_cop240.tif"
        # Use a fast 2-tile test WITHOUT downloading a 1 GB Meta CHM tile on Mac; verify CHM curve math separately
        _create_empty_mosaic(out_tif)
        targets = [
            (-25, 131, "Copernicus_DSM_COG_10_S25_00_E131_00_DEM"),  # Uluru, Australia
            (64, -19, "Copernicus_DSM_COG_10_N64_00_W019_00_DEM"),   # Central Iceland (>60 deg)
        ]
        with rasterio.open(out_tif, "r+") as dst:
            for la, lo, name in targets:
                cop = _fetch_cop(name, ppd=PPD)
                assert cop is not None and cop.shape == (PPD, PPD), f"Failed to fetch {name}"
                # Synthetic 20 m canopy over land & 20 m spurious canopy over sea=0 to test coastal guard
                syn_chm = np.full((PPD, PPD), 20.0, dtype=np.float32)
                q_raw = _apply_canopy_and_quantize(cop, None)
                q_bare = _apply_canopy_and_quantize(cop, syn_chm)
                sea_px = (np.abs(cop) <= 0.25) & np.isfinite(cop)
                if sea_px.any():
                    assert int(q_bare[sea_px].min()) >= 0, f"Coastal guard failed: {q_bare[sea_px].min()}"
                land_hi = cop > 50.0
                if land_hi.any():
                    cut = float(np.median(q_raw[land_hi] - q_bare[land_hi]))
                    assert 15.0 <= cut <= 23.0, f"Unexpected canopy cut for 20m CHM: {cut}"
                row0 = (LAT_MAX - (la + 1)) * PPD
                col0 = (lo - LON_MIN) * PPD
                dst.write(q_raw, 1, window=Window(col0, row0, PPD, PPD))
                print(f"  {name}: min={q_raw[q_raw != NODATA].min()}m max={q_raw[q_raw != NODATA].max()}m", flush=True)

        present = _existing_tiles_mask(out_tif)
        assert (-25, 131) in present and (64, -19) in present and len(present) == 2, f"Scan mismatch: {present}"
        meta_tiles = list_meta_chm_tiles()
        assert len(meta_tiles) > 300, f"Expected >300 Meta CHM tiles, got {len(meta_tiles)}"
        assert (-10, -100) in meta_tiles, "Expected Meta CHM -0.0 equator tile"
        print(f"backfill_mosaic selftest OK! (present={sorted(present)}, meta_chm_tiles={len(meta_tiles)})", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="")
    ap.add_argument("--base-mosaic", default="")
    ap.add_argument("--ppd", type=int, default=PPD, help="Pixels per degree (450=~240m, 120=~926m for G1)")
    ap.add_argument("--cop-workers", type=int, default=16)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit-blocks", type=int, default=0)
    ap.add_argument("--tmp-dir", default="")
    ap.add_argument("--download-etopo", default="", help="Download NOAA ETOPO 2022 60s GeoTIFF to this path")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    if a.download_etopo:
        download_etopo(Path(a.download_etopo))
    if a.out:
        build_or_backfill(
            out_path=Path(a.out),
            base_mosaic=Path(a.base_mosaic) if a.base_mosaic else None,
            ppd=a.ppd,
            cop_workers=a.cop_workers,
            resume=a.resume,
            limit_blocks=a.limit_blocks,
            tmp_dir=Path(a.tmp_dir) if a.tmp_dir else None,
        )


if __name__ == "__main__":
    main()
