"""This repository's copy of Pilgrim's world: its 240 m store read, and Earth's 240 m ground rebaked as exact means.

    python stage_f/world_store240.py bake [--workers 6] [--near PLACE ...] [--limit N]
    python stage_f/world_store240.py swap
    python stage_f/world_store240.py check [PLACE ...]

Why. The 30 m models were trained on 240 m ground that is the exact 8 x 8 mean of 30 m ground. Pilgrim's store holds
Earth as one bilinear reading a cell of a mosaic already averaged onto 8 arc-second pixels and rounded to whole metres,
which is softer; fed that, the 30 m models lose a fifth to nearly half of their fine relief (docs/evidence/
2026-12-03-atlas-m2). `bake` makes each Earth cell of 240 m the mean of the 8 x 8 points of 30 m under it, read
bilinearly from the bare-earth Copernicus tiles (with their drain corrections) at the places the world gives them.

The store (build/world/world-r77-real/skeleton240, format read from Pilgrim's bake_skeleton240.py): <layer>/b_<bz>_<bx>.bin
holds 16 x 16 tiles of 32 x 32 cells; a tile is one 7.68 km world cell, keyed by its world cell index (row along z, column
along x); a header, a byte a tile saying it is there, then a tile's float32 base and scale and 32 x 32 uint16
(value = base + scale * u). A point's place on Earth is the world's own table (real30.npy): the cell centre's latitude
and longitude and their change along the cell's rows and columns. Sea (a point that reads exactly 0) stays 0; land is
lifted by its piece's lift. Both as Pilgrim's Earth bake does.

`bake` writes a new layer beside the old one (real_exact/), only the tiles the old layer holds for Earth where bare-earth
30 m tiles exist; a tile whose new mean is more than 200 m from a valid old tile is another body's and is kept as it was.
Where the old tile read the mosaic's no-data value (stored near -32,768 m plus lift: both uncovered continents and open
sea beyond the 30 m tiles) and no 30 m tile covers it, the tile is omitted from the real layer so `swap` zeroes its
`weight.u8` (with 3 x 3 inner erosion, preserving Mars weights from `soft_dem.u8`) and the runtime falls back cleanly to
the model/plan layer instead of -33 km voids or drowned 0 m land. `swap` clones every block the bake did not touch,
rebuilds `weight.u8`, moves the old layer away and the new one into its place. `check` draws the 30 m level from the old
and the new layer at lidar places beside the lidar.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Callable

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WORLD = ROOT / "build" / "world" / "world-r77-real"
STORE = WORLD / "skeleton240"
EARTH30 = Path("/Users/krisalberic/Code/Pilgrim/build/sources-1920/earth30")     # read in place, never written
C, B, SUB = 32, 16, 8                          # cells a tile, tiles a block, points of 30 m a cell's side
MAGIC, VERSION = b"YSK240\0\0", 1
HEAD = struct.Struct("<8sIIIIII")
REC = 8 + 2 * C * C
OTHER_BODY_M = 200.0
NO_DATA_BELOW_M = -20000.0


def read_block(path: Path) -> dict:
    raw = path.read_bytes()
    magic, ver, cc, bb, *_ = HEAD.unpack_from(raw, 0)
    assert magic == MAGIC and ver == VERSION and cc == C and bb == B, path
    pres = np.frombuffer(raw, np.uint8, B * B, HEAD.size)
    out = {}
    for q in np.flatnonzero(pres):
        o = HEAD.size + B * B + int(q) * REC
        base, scale = struct.unpack_from("<ff", raw, o)
        out[(int(q) // B, int(q) % B)] = base + scale * np.frombuffer(raw, "<u2", C * C, o + 8).astype(np.float32).reshape(C, C)
    return out


def write_block(path: Path, tiles: dict) -> None:
    pres = np.zeros(B * B, np.uint8)
    recs = bytearray(B * B * REC)
    for (a, d), t in tiles.items():
        lo, hi = float(np.min(t)), float(np.max(t))
        scale = max((hi - lo) / 65535.0, 1e-4)
        u = np.clip(np.round((t - lo) / scale), 0, 65535).astype("<u2")
        q = a * B + d
        pres[q] = 1
        recs[q * REC:(q + 1) * REC] = struct.pack("<ff", lo, scale) + u.tobytes()
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as fh:
        fh.write(HEAD.pack(MAGIC, VERSION, C, B, 0, 0, 0)); fh.write(pres.tobytes()); fh.write(recs)
    os.replace(tmp, path)


def read_cells(layer: Path, gz0: int, gx0: int, nz: int, nx: int) -> np.ndarray:
    """Heights of the 240 m cells [gz0, gz0 + nz) x [gx0, gx0 + nx) (world cell indices at 240 m); NaN where no tile."""
    out = np.full((nz, nx), np.nan, np.float32)
    blocks: dict = {}
    for tz in range(gz0 // C, (gz0 + nz - 1) // C + 1):
        for tx in range(gx0 // C, (gx0 + nx - 1) // C + 1):
            key = (tz // B, tx // B)
            if key not in blocks:
                p = layer / f"b_{key[0]}_{key[1]}.bin"
                blocks[key] = read_block(p) if p.exists() else {}
            t = blocks[key].get((tz % B, tx % B))
            if t is None:
                continue
            z0, x0 = max(gz0, tz * C), max(gx0, tx * C)
            z1, x1 = min(gz0 + nz, (tz + 1) * C), min(gx0 + nx, (tx + 1) * C)
            out[z0 - gz0:z1 - gz0, x0 - gx0:x1 - gx0] = t[z0 - tz * C:z1 - tz * C, x0 - tx * C:x1 - tx * C]
    return out


# --- Native world-coordinate 240 m source for InfiniteTerrainStreamer ------------------------------------------------

GEO_LANDFORM_TO_FAMILY: dict[str, str] = {
    "tower karst": "karst",
    "canyon plateau": "canyon",
    "karst plateau": "karst_plateau",
    "sandstone pillars": "sandstone_pillars",
    "badlands": "badlands",
    "basin and range": "basin_and_range",
    "table mountains": "table_mountains",
    "granite domes": "granite_domes",
    "sand sea": "sand_sea",
    "fjords": "fjords",
    "volcanic highlands": "volcanic_highlands",
    "glacial ranges": "glacial",
    "granite ranges": "granite_domes",
    "folded ranges": "basin_and_range",
    "volcanic islands": "volcanic_islands",
    "limestone downs": "limestone_downs",
    "sandstone hills": "sandstone_hills",
    "shale hills": "shale_hills",
    "shield lake country": "shield_lake_country",
    "plains": "plains",
    "start valley": "start_valley",
}


class WorldStore240Source:
    """O(1) world-coordinate reader for `build/world/world-r77-real` (240 m skeleton store, land/sea mask,
    geology landforms, continent-scale trunk drainage, and 3D rock strata beds).

    Coordinates match the world lattice verbatim: 240 m cell `(gx, gz)` covers `[gx*240, (gx+1)*240) x [gz*240, (gz+1)*240)`
    world metres (signed integers allowed across the whole planet), and 7.68 km world cell `(cx, cz) = (gx // 32, gz // 32)`.
    """

    def __init__(
        self,
        world_dir: Path | str = WORLD,
        real_layer: str = "real",
        model_layer: str = "model",
        blend_model: bool = True,
        use_world_drainage: bool = True,
        sharpen_soft_dem: bool = True,
        flatten_inland_lakes: bool = True,
        family_override: str | Callable[[float, float], str | None] | None = None,
        block_cache_size: int = 96,
    ):
        self.world_dir = Path(world_dir)
        self.store_dir = self.world_dir / "skeleton240"
        self.real_dir = self.store_dir / real_layer
        self.model_dir = self.store_dir / model_layer
        self.blend_model = bool(blend_model)
        self.use_world_drainage = bool(use_world_drainage)
        self.sharpen_soft_dem = bool(sharpen_soft_dem)
        self.flatten_inland_lakes = bool(flatten_inland_lakes)
        self.family_override = family_override
        self.rivers_world_m: list[dict] = []

        cm = json.loads((self.world_dir / "coarse.json").read_text())
        self.orig_z, self.orig_x = int(cm["origin_cells"][0]), int(cm["origin_cells"][1])
        self.H7, self.W7 = int(cm["shape"][1]), int(cm["shape"][2])
        self.cell7_m = float(cm["cell_m"])

        self.land7 = np.load(self.world_dir / "land7.npy", mmap_mode="r")
        self.sea_level = np.load(self.world_dir / "sea-level.npy", mmap_mode="r")
        self.geo_cells = np.load(self.world_dir / "geology-cells.npy", mmap_mode="r")
        gz = np.load(self.world_dir / "geology.npz")
        self.landforms = [str(x) for x in gz["landforms"]]
        self.rocks = [str(x) for x in gz["rocks"]]
        self.weight_u8 = np.fromfile(self.real_dir / "weight.u8", dtype=np.uint8).reshape(self.H7, self.W7)
        soft_p = self.real_dir / "soft_dem.u8"
        self.soft_dem_u8 = np.fromfile(soft_p, dtype=np.uint8).reshape(self.H7, self.W7) if soft_p.exists() else np.zeros((self.H7, self.W7), np.uint8)

        self._block_cache_max = int(block_cache_size)
        self._block_cache: collections.OrderedDict[tuple[str, int, int], dict] = collections.OrderedDict()
        self._lake_tile_cache: collections.OrderedDict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = collections.OrderedDict()
        self._area_macro_cache: collections.OrderedDict[tuple[int, int, int, int], tuple[np.ndarray, np.ndarray, int, int]] = collections.OrderedDict()
        self._trunk_by_recv: dict[tuple[int, int], list[tuple[int, int, float]]] | None = None
        self._strata_tables: np.ndarray | None = None
        self._strata_means: np.ndarray | None = None

    def _get_block(self, layer_name: str, layer_dir: Path, bz: int, bx: int) -> dict:
        key = (layer_name, int(bz), int(bx))
        hit = self._block_cache.get(key)
        if hit is not None:
            self._block_cache.move_to_end(key)
            return hit
        p = layer_dir / f"b_{bz}_{bx}.bin"
        val = read_block(p) if p.exists() else {}
        self._block_cache[key] = val
        self._block_cache.move_to_end(key)
        while len(self._block_cache) > self._block_cache_max:
            self._block_cache.popitem(last=False)
        return val

    def _read_layer_cached(self, layer_name: str, layer_dir: Path, gz0: int, gx0: int, nz: int, nx: int) -> np.ndarray:
        out = np.full((nz, nx), np.nan, np.float32)
        for tz in range(gz0 // C, (gz0 + nz - 1) // C + 1):
            for tx in range(gx0 // C, (gx0 + nx - 1) // C + 1):
                blk = self._get_block(layer_name, layer_dir, tz // B, tx // B)
                t = blk.get((tz % B, tx % B))
                if t is None:
                    continue
                z0, x0 = max(gz0, tz * C), max(gx0, tx * C)
                z1, x1 = min(gz0 + nz, (tz + 1) * C), min(gx0 + nx, (tx + 1) * C)
                out[z0 - gz0:z1 - gz0, x0 - gx0:x1 - gx0] = t[z0 - tz * C:z1 - tz * C, x0 - tx * C:x1 - tx * C]
        return out

    def _bilinear_7km(self, arr: np.ndarray, gz0: int, gx0: int, nz: int, nx: int) -> np.ndarray:
        """Bilinear sample of a `(H7, W7)` 7.68 km world grid at 240 m cell centres."""
        vz = np.clip((np.arange(gz0, gz0 + nz, dtype=np.float64) + 0.5) / C - 0.5 - self.orig_z, 0.0, self.H7 - 1.0)
        vx = np.clip((np.arange(gx0, gx0 + nx, dtype=np.float64) + 0.5) / C - 0.5 - self.orig_x, 0.0, self.W7 - 1.0)
        z0 = np.minimum(np.floor(vz).astype(np.int64), self.H7 - 2)
        x0 = np.minimum(np.floor(vx).astype(np.int64), self.W7 - 2)
        fz = (vz - z0)[:, None]
        fx = (vx - x0)[None, :]
        v00 = arr[np.ix_(z0, x0)].astype(np.float64)
        v01 = arr[np.ix_(z0, x0 + 1)].astype(np.float64)
        v10 = arr[np.ix_(z0 + 1, x0)].astype(np.float64)
        v11 = arr[np.ix_(z0 + 1, x0 + 1)].astype(np.float64)
        return ((1.0 - fz) * ((1.0 - fx) * v00 + fx * v01) + fz * ((1.0 - fx) * v10 + fx * v11)).astype(np.float32)

    def _read_raw_240(self, ix0: int, iy0: int, w: int, h: int) -> np.ndarray:
        """Read unsharpened `(h, w)` 240 m elevations at signed world 240 m cell corner `(ix0, iy0)` (x, z)."""
        real = self._read_layer_cached("real", self.real_dir, iy0, ix0, h, w)
        if not self.blend_model:
            if np.isfinite(real).all():
                return real
            mod = self._read_layer_cached("model", self.model_dir, iy0, ix0, h, w)
            return np.nan_to_num(np.where(np.isfinite(real), real, mod), nan=0.0).astype(np.float32)

        wt = self._bilinear_7km(self.weight_u8, iy0, ix0, h, w) * (1.0 / 255.0)
        need_model = (wt < 0.999) | (~np.isfinite(real))
        if not need_model.any():
            return real
        mod = self._read_layer_cached("model", self.model_dir, iy0, ix0, h, w)
        has_r = np.isfinite(real)
        has_m = np.isfinite(mod)
        out = np.where(
            has_r & has_m,
            wt * real + (1.0 - wt) * mod,
            np.where(has_r, real, np.where(has_m, mod, 0.0)),
        )
        return out.astype(np.float32)

    def sample_240(self, ix0: int, iy0: int, w: int, h: int) -> np.ndarray:
        """Read `(h, w)` 240 m elevations at signed world 240 m cell corner `(ix0, iy0)` (x, z),
        applying 4-cell padded tile-invariant sharpening on soft_dem=1 cells (e.g. Mars HRSC-MOLA)."""
        if self.sharpen_soft_dem:
            pad = 4
            cz_p = np.clip((np.arange(iy0 - pad, iy0 + h + pad) // C) - self.orig_z, 0, self.H7 - 1)
            cx_p = np.clip((np.arange(ix0 - pad, ix0 + w + pad) // C) - self.orig_x, 0, self.W7 - 1)
            soft_p = (self.soft_dem_u8[np.ix_(cz_p, cx_p)] > 0)
            if soft_p.any():
                from scipy import ndimage
                arr_p = self._read_raw_240(ix0 - pad, iy0 - pad, w + 2 * pad, h + 2 * pad).astype(np.float64)
                hp = arr_p - ndimage.gaussian_filter(arr_p, 0.85, mode="mirror")
                cand = np.clip(
                    arr_p + 1.4 * hp,
                    ndimage.minimum_filter(arr_p, size=3, mode="nearest"),
                    ndimage.maximum_filter(arr_p, size=3, mode="nearest"),
                )
                sw = ndimage.gaussian_filter(soft_p.astype(np.float64), 1.0, mode="mirror")
                out_p = arr_p + sw * (cand - arr_p)
                return out_p[pad:-pad, pad:-pad].astype(np.float32)
        return self._read_raw_240(ix0, iy0, w, h)

    def _idx7(self, wx_m: float, wz_m: float) -> tuple[int, int]:
        iz = int(np.clip(int(np.floor(wz_m / self.cell7_m)) - self.orig_z, 0, self.H7 - 1))
        ix = int(np.clip(int(np.floor(wx_m / self.cell7_m)) - self.orig_x, 0, self.W7 - 1))
        return iz, ix

    def is_sea_at(self, wx_m: float, wz_m: float) -> bool:
        iz, ix = self._idx7(wx_m, wz_m)
        return not bool(self.land7[iz, ix])

    def sea_level_grid(self, ox_m: float, oz_m: float, dx_m: float, w: int, h: int) -> np.ndarray:
        """Per-pixel sea level (m) `[h, w]` from `sea-level.npy` (handles non-Earth bodies like Mars `-3500 m`)."""
        iz = np.clip(np.floor((oz_m + (np.arange(h, dtype=np.float64) + 0.5) * dx_m) / self.cell7_m).astype(np.int64) - self.orig_z, 0, self.H7 - 1)
        ix = np.clip(np.floor((ox_m + (np.arange(w, dtype=np.float64) + 0.5) * dx_m) / self.cell7_m).astype(np.int64) - self.orig_x, 0, self.W7 - 1)
        return np.asarray(self.sea_level[np.ix_(iz, ix)], dtype=np.float32)

    def is_sea_grid(self, ox_m: float, oz_m: float, dx_m: float, w: int, h: int, h_m: np.ndarray | None = None) -> np.ndarray:
        """Per-pixel boolean ocean mask `[h, w]` from `land7.npy` & `sea-level.npy` (never treats dry basins as sea)."""
        iz = np.clip(np.floor((oz_m + (np.arange(h, dtype=np.float64) + 0.5) * dx_m) / self.cell7_m).astype(np.int64) - self.orig_z, 0, self.H7 - 1)
        ix = np.clip(np.floor((ox_m + (np.arange(w, dtype=np.float64) + 0.5) * dx_m) / self.cell7_m).astype(np.int64) - self.orig_x, 0, self.W7 - 1)
        sea = ~np.asarray(self.land7[np.ix_(iz, ix)], dtype=bool)
        if h_m is not None:
            slvl = np.asarray(self.sea_level[np.ix_(iz, ix)], dtype=np.float32)
            sea = sea & (np.asarray(h_m, dtype=np.float32) <= slvl + 0.5)
        return sea

    def sea_mask_240(self, ix0: int, iy0: int, w: int, h: int, s240: np.ndarray) -> np.ndarray:
        """True ocean/sea indicator `[h, w]` in {0, 1}: never treats below-sea-level dry basins (Death Valley, Mars) as sea."""
        cz = np.clip((np.arange(iy0, iy0 + h) // C) - self.orig_z, 0, self.H7 - 1)
        cx = np.clip((np.arange(ix0, ix0 + w) // C) - self.orig_x, 0, self.W7 - 1)
        is_land = self.land7[np.ix_(cz, cx)]
        slvl = self.sea_level[np.ix_(cz, cx)]
        return ((~is_land) & (s240 <= slvl + 0.5)).astype(np.float64)

    def _inland_lake_cell7(self, tz: int, tx: int) -> tuple[np.ndarray, np.ndarray]:
        """Cached 32x32 (7.68 km) inland-lake classification evaluated with a full 32-cell (7.68 km) halo (96x96 = 23 km).
        Guarantees exact bit-for-bit tile invariance across any query window size and captures full lake basins."""
        key = (int(tz), int(tx))
        hit = self._lake_tile_cache.get(key)
        if hit is not None:
            self._lake_tile_cache.move_to_end(key)
            return hit
        from scipy import ndimage
        pad = C  # 32 cells = 7.68 km halo on every side (96x96 = 23 km window)
        ix0, iy0 = tx * C, tz * C
        s_pad = self.sample_240(ix0 - pad, iy0 - pad, C + 2 * pad, C + 2 * pad).astype(np.float64)
        rng3 = ndimage.maximum_filter(s_pad, size=3, mode="nearest") - ndimage.minimum_filter(s_pad, size=3, mode="nearest")
        sea_p = self.sea_mask_240(ix0 - pad, iy0 - pad, C + 2 * pad, C + 2 * pad, s_pad) > 0.5
        cand = (rng3 <= 0.02) & (~sea_p)
        lmask_core = np.zeros((C, C), dtype=np.float64)
        lz_core = np.full((C, C), np.nan, dtype=np.float64)
        if cand.any():
            lbl, n_cc = ndimage.label(cand)
            lmask = np.zeros_like(s_pad, dtype=np.float64)
            lz = np.full_like(s_pad, np.nan, dtype=np.float64)
            for cid in range(1, n_cc + 1):
                comp = (lbl == cid)
                if int(comp.sum()) < 4:
                    continue
                z_med = float(np.median(s_pad[comp]))
                # Propagate across flat water (<= 0.45 m absorbs quantized DEM shore ripples like Crater Lake 1881.4 m)
                body = ndimage.binary_propagation(comp, mask=(np.abs(s_pad - z_med) <= 0.45) & (~sea_p))
                if not body[pad:-pad, pad:-pad].any():
                    continue
                ring = ndimage.binary_dilation(body, iterations=1) & (~body)
                if ring.any():
                    rim_p75 = float(np.percentile(s_pad[ring], 75))
                    if rim_p75 <= z_med + 0.5:
                        continue
                lmask[body] = 1.0
                lz[body] = z_med
            lmask_core = lmask[pad:-pad, pad:-pad]
            lz_core = lz[pad:-pad, pad:-pad]
        val = (lmask_core, lz_core)
        self._lake_tile_cache[key] = val
        self._lake_tile_cache.move_to_end(key)
        while len(self._lake_tile_cache) > 128:
            self._lake_tile_cache.popitem(last=False)
        return val

    def inland_lake_240(self, ix0: int, iy0: int, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
        """Tile-invariant flat inland-lake detector on 240 m grid (stitched from cached 32x32 world-aligned tiles).
        Returns `(lake_mask [h,w] float64 in {0,1}, lake_z [h,w] float64)` where `lake_mask=1` strictly on
        dead-flat closed inland basins (`3x3 range <= 0.02 m` seeds, component `>= 4` cells, rim > lake + 0.5 m).
        Verified 0.00% false positives on Death Valley playa and all dry sites."""
        lmask = np.zeros((h, w), dtype=np.float64)
        lz = np.full((h, w), np.nan, dtype=np.float64)
        if not self.flatten_inland_lakes:
            return lmask, lz
        tz0, tz1 = iy0 // C, (iy0 + h - 1) // C
        tx0, tx1 = ix0 // C, (ix0 + w - 1) // C
        for tz in range(tz0, tz1 + 1):
            z0 = max(iy0, tz * C)
            z1 = min(iy0 + h, (tz + 1) * C)
            for tx in range(tx0, tx1 + 1):
                x0 = max(ix0, tx * C)
                x1 = min(ix0 + w, (tx + 1) * C)
                lm_c, lz_c = self._inland_lake_cell7(tz, tx)
                lmask[z0 - iy0:z1 - iy0, x0 - ix0:x1 - ix0] = lm_c[z0 - tz * C:z1 - tz * C, x0 - tx * C:x1 - tx * C]
                lz[z0 - iy0:z1 - iy0, x0 - ix0:x1 - ix0] = lz_c[z0 - tz * C:z1 - tz * C, x0 - tx * C:x1 - tx * C]
        return lmask, lz

    def lake_level_grid(self, ox_m: float, oz_m: float, dx_m: float, w: int, h: int) -> tuple[np.ndarray, np.ndarray] | None:
        """Sample tile-invariant inland-lake basin mask `[h,w]` in `[0,1]` and lake elevation `[h,w]` on any fine grid.
        The basin envelope is dilated 1 cell (240 m) around verified lakes so it equals `1.0` across all water AND
        the entire immediate shoreline, ensuring water leveling follows the exact fine elevation contour with zero
        240 m grid seams. Returns `None` immediately when no inland lake intersects the queried region."""
        if not self.flatten_inland_lakes:
            return None
        ix240_0 = int(math.floor(ox_m / 240.0)) - 4
        iy240_0 = int(math.floor(oz_m / 240.0)) - 4
        ix240_1 = int(math.floor((ox_m + w * dx_m) / 240.0)) + 5
        iy240_1 = int(math.floor((oz_m + h * dx_m) / 240.0)) + 5
        w240, h240 = ix240_1 - ix240_0, iy240_1 - iy240_0
        lmask, lz = self.inland_lake_240(ix240_0, iy240_0, w240, h240)
        if not (lmask > 0.5).any():
            return None
        from scipy import ndimage
        # Dilate by 1 cell (240 m) so basin_w == 1.0 everywhere across water and shoreline cliffs
        basin = ndimage.binary_dilation(lmask > 0.5, structure=np.ones((3, 3), dtype=bool), iterations=1).astype(np.float32)
        # Fill NaN lake_z via nearest lake cell so the shoreline collar carries exact z_lake
        bad = ~np.isfinite(lz)
        if bad.any():
            idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
            lz_fill = lz[tuple(idx)]
        else:
            lz_fill = lz
        # Sample at pixel centres in 240 m cell-centre coordinates
        gx = (ox_m + (np.arange(w, dtype=np.float64) + 0.5) * dx_m) / 240.0 - ix240_0 - 0.5
        gz = (oz_m + (np.arange(h, dtype=np.float64) + 0.5) * dx_m) / 240.0 - iy240_0 - 0.5
        ZZ, XX = np.meshgrid(gz, gx, indexing="ij")
        basin_w = ndimage.map_coordinates(basin, [ZZ, XX], order=1, mode="nearest")
        z_grid = ndimage.map_coordinates(lz_fill, [ZZ, XX], order=1, mode="nearest")
        return np.clip(basin_w, 0.0, 1.0).astype(np.float32), z_grid.astype(np.float32)

    def family_at(self, wx_m: float, wz_m: float) -> str:
        if self.family_override is not None:
            if callable(self.family_override):
                ov = self.family_override(wx_m, wz_m)
                if ov:
                    return str(ov)
            else:
                return str(self.family_override)
        iz, ix = self._idx7(wx_m, wz_m)
        lf_val = float(self.geo_cells[1, iz, ix])
        if np.isfinite(lf_val) and lf_val >= 0.0:
            idx = int(round(lf_val))
            if 0 <= idx < len(self.landforms):
                return GEO_LANDFORM_TO_FAMILY.get(self.landforms[idx], "plains")
        return "plains"

    def family_weights_at(self, wx_m: float, wz_m: float) -> dict[str, float]:
        """Smooth bilinear biome weights across the 4 nearest 7.68 km geology cells (eliminates hard snaps
        across biome boundaries while staying bit-identical `{fam: 1.0}` inside uniform regions)."""
        if self.family_override is not None:
            return {self.family_at(wx_m, wz_m): 1.0}
        vz = float(np.clip(wz_m / self.cell7_m - 0.5 - self.orig_z, 0.0, self.H7 - 1.0))
        vx = float(np.clip(wx_m / self.cell7_m - 0.5 - self.orig_x, 0.0, self.W7 - 1.0))
        z0 = min(int(math.floor(vz)), self.H7 - 2)
        x0 = min(int(math.floor(vx)), self.W7 - 2)
        fz, fx = vz - z0, vx - x0
        out: dict[str, float] = {}
        for dz, wz in ((0, 1.0 - fz), (1, fz)):
            for dx, wx in ((0, 1.0 - fx), (1, fx)):
                wt = wz * wx
                if wt <= 1e-6:
                    continue
                lf_val = float(self.geo_cells[1, z0 + dz, x0 + dx])
                fam = "plains"
                if np.isfinite(lf_val) and lf_val >= 0.0:
                    idx = int(round(lf_val))
                    if 0 <= idx < len(self.landforms):
                        fam = GEO_LANDFORM_TO_FAMILY.get(self.landforms[idx], "plains")
                out[fam] = out.get(fam, 0.0) + wt
        s = sum(out.values())
        return {k: v / s for k, v in out.items()} if s > 0.0 else {"plains": 1.0}

    def body_info_at(self, wx_m: float, wz_m: float) -> dict:
        iz, ix = self._idx7(wx_m, wz_m)
        lf_val = float(self.geo_cells[1, iz, ix])
        rk_val = float(self.geo_cells[0, iz, ix])
        return {
            "cell7": [iz + self.orig_z, ix + self.orig_x],
            "land7": bool(self.land7[iz, ix]),
            "sea_level_m": float(self.sea_level[iz, ix]),
            "real_weight": round(float(self.weight_u8[iz, ix]) / 255.0, 3),
            "soft_dem": bool(self.soft_dem_u8[iz, ix] > 0),
            "geo_landform": self.landforms[int(round(lf_val))] if np.isfinite(lf_val) and 0 <= int(round(lf_val)) < len(self.landforms) else None,
            "geo_rock": self.rocks[int(round(rk_val))] if np.isfinite(rk_val) and 0 <= int(round(rk_val)) < len(self.rocks) else None,
        }

    def _ensure_trunk_rivers(self) -> None:
        if self._trunk_by_recv is not None:
            return
        self._trunk_by_recv = {}
        p = self.world_dir / "rivers-trunk.bin"
        if not p.exists():
            return
        raw = p.read_bytes()
        if raw[:8] != b"YTRUNK2\0":
            return
        n = struct.unpack("<i", raw[8:12])[0]
        rec = np.frombuffer(raw[24:24 + 28 * n], dtype=[
            ("row", "<i4"), ("col", "<i4"), ("recv", "<i4"), ("dr", "i1"), ("dc", "i1"),
            ("pad", "<i2"), ("level", "<f4"), ("q", "<f4"), ("area", "<f4"),
        ])
        rows, cols, drs, dcs, areas = rec["row"], rec["col"], rec["dr"], rec["dc"], rec["area"]
        by_recv: dict[tuple[int, int], list[tuple[int, int, float]]] = {}
        for k in range(n):
            r, c = int(rows[k]), int(cols[k])
            rr, cc = r + int(drs[k]), c + int(dcs[k])
            if rr == r and cc == c:
                continue
            by_recv.setdefault((rr, cc), []).append((r, c, float(areas[k])))
        self._trunk_by_recv = by_recv

    def _area240_macro(self, tz_c0: int, tz_c1: int, tx_c0: int, tx_c1: int) -> tuple[np.ndarray, np.ndarray, int, int]:
        """World-aligned macro 240 m D8 accumulation & receiver grid for core 7.68 km cells `[tz_c0..tz_c1, tx_c0..tx_c1]`,
        buffered by 1 full 7.68 km DEM ring on all sides (`tz_lo=tz_c0-1 .. tz_hi=tz_c1+1`).
        Seeds entering continent-scale trunk rivers at the upstream shared-edge valley inlet into the core
        (32 cells = 7.68 km away from the macro outer rim) so major rivers route continuously and never drain off-map."""
        key = (int(tz_c0), int(tz_c1), int(tx_c0), int(tx_c1))
        hit = self._area_macro_cache.get(key)
        if hit is not None:
            self._area_macro_cache.move_to_end(key)
            return hit
        import stage_f.drainage as D
        tz_lo, tz_hi = int(tz_c0) - 1, int(tz_c1) + 1
        tx_lo, tx_hi = int(tx_c0) - 1, int(tx_c1) + 1
        ix0, iy0 = tx_lo * C, tz_lo * C
        H = (tz_hi - tz_lo + 1) * C
        W = (tx_hi - tx_lo + 1) * C
        a64 = self.sample_240(ix0, iy0, W, H).astype(np.float64)
        f = D._fill(a64)
        order = np.argsort(-f, axis=None, kind="stable")
        cell_m2 = 240.0 * 240.0
        w_init = np.full(H * W, cell_m2, dtype=np.float64)
        if self.use_world_drainage:
            self._ensure_trunk_rivers()
            for tz in range(tz_c0, tz_c1 + 1):
                r0 = (tz - tz_lo) * C
                for tx in range(tx_c0, tx_c1 + 1):
                    entries = self._trunk_by_recv.get((tz, tx))
                    if not entries:
                        continue
                    c0 = (tx - tx_lo) * C
                    for src_r, src_c, area_km2 in entries:
                        if tz_c0 <= src_r <= tz_c1 and tx_c0 <= src_c <= tx_c1:
                            continue
                        # Upstream entry strip inside core cell (tz, tx) facing (src_r, src_c) — safely 32 cells inside macro rim!
                        dr = tz - src_r
                        dc = tx - src_c
                        strip = 8 if (dr != 0 and dc != 0) else 4
                        if dr > 0:
                            ra, rb = r0, r0 + strip
                        elif dr < 0:
                            ra, rb = r0 + C - strip, r0 + C
                        else:
                            ra, rb = r0, r0 + C
                        if dc > 0:
                            ca, cb = c0, c0 + strip
                        elif dc < 0:
                            ca, cb = c0 + C - strip, c0 + C
                        else:
                            ca, cb = c0, c0 + C
                        sub = a64[ra:rb, ca:cb]
                        lr, lc = divmod(int(np.argmin(sub)), sub.shape[1])
                        w_init[(ra + lr) * W + (ca + lc)] += float(area_km2) * 1.0e6
        d_off = [(-1, -1, 1.41421356), (-1, 0, 1.0), (-1, 1, 1.41421356), (0, -1, 1.0),
                 (0, 1, 1.0), (1, -1, 1.41421356), (1, 0, 1.0), (1, 1, 1.41421356)]
        acc = w_init.copy()
        pad = np.pad(f, 1, mode="constant", constant_values=np.inf)
        best_sl = np.zeros((H, W), dtype=np.float64)
        best_idx = np.full((H, W), -1, dtype=np.int64)
        rr_g, cc_g = np.meshgrid(np.arange(H, dtype=np.int64), np.arange(W, dtype=np.int64), indexing="ij")
        for dr, dc, dist in d_off:
            nb = pad[1 + dr:1 + dr + H, 1 + dc:1 + dc + W]
            sl = (f - nb) / dist
            better = sl > best_sl
            best_sl = np.where(better, sl, best_sl)
            best_idx = np.where(better, (rr_g + dr) * W + (cc_g + dc), best_idx)
        recv = best_idx.ravel()
        for k in order:
            rc = recv[k]
            if rc >= 0:
                acc[rc] += acc[k]
        val = (acc.reshape(H, W), best_idx, tz_lo, tx_lo)
        self._area_macro_cache[key] = val
        self._area_macro_cache.move_to_end(key)
        while len(self._area_macro_cache) > 32:
            self._area_macro_cache.popitem(last=False)
        return val

    def area240_m2_patch(self, ix0: int, iy0: int, s240: np.ndarray) -> np.ndarray:
        """240 m D8 upstream area (m^2) on `s240` (`h x w`). When `use_world_drainage=True`, evaluates on a
        world-aligned padded macro grid of full 7.68 km cells (1 full 7.68 km halo on every side) seeded from
        `rivers-trunk.bin` at upstream valley inlets so continent-scale rivers are continuous and tile-consistent."""
        H, W = s240.shape
        if self.use_world_drainage:
            tz_c0 = iy0 // C
            tz_c1 = (iy0 + H - 1) // C
            tx_c0 = ix0 // C
            tx_c1 = (ix0 + W - 1) // C
            acc_mac, _, tz_lo, tx_lo = self._area240_macro(tz_c0, tz_c1, tx_c0, tx_c1)
            r0 = iy0 - tz_lo * C
            c0 = ix0 - tx_lo * C
            return acc_mac[r0:r0 + H, c0:c0 + W].copy()
        import stage_f.drainage as D
        a64 = np.asarray(s240, dtype=np.float64)
        f = D._fill(a64)
        order = np.argsort(-f, axis=None, kind="stable")
        acc = np.full(H * W, 240.0 * 240.0, dtype=np.float64)
        d_off = [(-1, -1, 1.41421356), (-1, 0, 1.0), (-1, 1, 1.41421356), (0, -1, 1.0),
                 (0, 1, 1.0), (1, -1, 1.41421356), (1, 0, 1.0), (1, 1, 1.41421356)]
        pad = np.pad(f, 1, mode="constant", constant_values=np.inf)
        best_sl = np.zeros((H, W), dtype=np.float64)
        best_idx = np.full((H, W), -1, dtype=np.int64)
        rr_g, cc_g = np.meshgrid(np.arange(H, dtype=np.int64), np.arange(W, dtype=np.int64), indexing="ij")
        for dr, dc, dist in d_off:
            nb = pad[1 + dr:1 + dr + H, 1 + dc:1 + dc + W]
            sl = (f - nb) / dist
            better = sl > best_sl
            best_sl = np.where(better, sl, best_sl)
            best_idx = np.where(better, (rr_g + dr) * W + (cc_g + dc), best_idx)
        recv = best_idx.ravel()
        for k in order:
            rc = recv[k]
            if rc >= 0:
                acc[rc] += acc[k]
        return acc.reshape(H, W)

    def _ensure_strata(self) -> None:
        if self._strata_tables is not None:
            return
        tab = np.load(self.world_dir / "geology-strata.npy").astype(np.float64)
        self._strata_tables = tab
        R = int(tab[0, 0])
        n = int(tab[0, 2])
        power = float(tab[0, 3])
        means = np.zeros(R, dtype=np.float64)
        for r in range(R):
            w_row = tab[1 + r, 512:512 + n]
            norm = float(tab[0, 32 + r])
            means[r] = float(np.mean(np.power(np.maximum(w_row * norm, 0.0), 1.0 / power)))
        self._strata_means = means

    def sample_strata_beds(
        self,
        cell_m: float,
        z_field: np.ndarray,
        ox_m: float,
        oz_m: float,
        rock_override: int | None = None,
        landform_override: int | None = None,
        bed_dz: float = 15.0,
        gain: float = 1.0,
    ) -> np.ndarray | None:
        """Evaluate Pilgrim's `geology-strata.npy` rock resistance profile (matching `runtime.cpp` lines 1778-1815)
        for the `beds` conditioning channel in [0, 1]. Returns None when landform bands <= 0.70 (unbedded rock)."""
        self._ensure_strata()
        tab = self._strata_tables
        R, L, n, power = int(tab[0, 0]), int(tab[0, 1]), int(tab[0, 2]), float(tab[0, 3])
        H, W = z_field.shape
        cx_m = ox_m + 0.5 * W * cell_m
        cz_m = oz_m + 0.5 * H * cell_m
        iz, ix = self._idx7(cx_m, cz_m)
        rk = int(rock_override) if rock_override is not None else int(round(float(self.geo_cells[0, iz, ix])))
        lf = int(landform_override) if landform_override is not None else int(round(float(self.geo_cells[1, iz, ix])))
        if not (0 <= rk < R and 0 <= lf < L):
            return None
        form = tab[1 + R + lf, :3]  # [tan_dip, fold_m, bands]
        bands = float(form[2])
        if bands <= 0.70:
            return None
        gt = float(np.clip((bands - 0.70) / 0.15, 0.0, 1.0))
        gate = gt * gt * (3.0 - 2.0 * gt)

        yy = (oz_m + (np.arange(H, dtype=np.float64) + 0.5) * cell_m - self.orig_z * self.cell7_m)[:, None]
        xx = (ox_m + (np.arange(W, dtype=np.float64) + 0.5) * cell_m - self.orig_x * self.cell7_m)[None, :]
        datum = 8.0 * np.sin(xx / 1500.0) * np.cos(yy / 1500.0) + float(form[0]) * 0.25 * (xx * 0.001 + yy * 0.001)
        s0 = np.asarray(z_field, dtype=np.float64) + datum

        cyc = float(tab[0, 16 + rk])
        norm = float(tab[0, 32 + rk])
        w_row = tab[1 + rk, 512:512 + n]
        ma = float(self._strata_means[rk])
        inv_pow = 1.0 / power

        def rock_r(s_m: np.ndarray) -> np.ndarray:
            u = ((s_m / cyc) % 1.0) * n
            i0 = np.floor(u).astype(np.int64) % n
            i1 = (i0 + 1) % n
            f = u - np.floor(u)
            wv = w_row[i0] * (1.0 - f) + w_row[i1] * f
            rv = np.power(np.maximum(wv * norm, 0.0), inv_pow)
            return ma + bands * (rv - ma)

        rv = 0.25 * rock_r(s0 - bed_dz) + 0.50 * rock_r(s0) + 0.25 * rock_r(s0 + bed_dz)
        rt = np.clip((rv - 0.45) / (0.85 - 0.45), 0.0, 1.0)
        bed = rt * rt * (3.0 - 2.0 * rt)
        return np.clip(bed * gain * gate, 0.0, 1.0).astype(np.float32)


# --- the 30 m tiles -------------------------------------------------------------------------------------------------

_TILES: dict = {}
_ORDER: list = []
KEEP = 10                                      # 30 m tiles a worker keeps in memory (about 50 MB each)


def tile30(a: int, b: int):
    """(heights in metres float32, columns a degree, rows a degree) of the bare-earth tile whose south-west corner is
    (a, b) degrees, with its drain correction; None where there is none (sea, or a tile not made bare)."""
    key = (a, b)
    if key in _TILES:
        return _TILES[key]
    import rasterio
    name = f"Copernicus_DSM_COG_10_{'N' if a >= 0 else 'S'}{abs(a):02d}_00_{'E' if b >= 0 else 'W'}{abs(b):03d}_00_DEM.tif"
    f = EARTH30 / name
    val = None
    if f.exists():
        with rasterio.open(f) as s:
            if s.tags().get("BARE_EARTH"):
                arr = s.read(1).astype(np.float32) * float(s.scales[0] or 1.0) + float(s.offsets[0] or 0.0)
                bad = ~np.isfinite(arr) | (arr < -1000.0) | (arr > 10000.0)
                if s.nodata is not None and np.isfinite(s.nodata):
                    bad |= arr == float(s.nodata) * float(s.scales[0] or 1.0) + float(s.offsets[0] or 0.0)
                g = EARTH30 / "drain" / name
                if g.exists():
                    with rasterio.open(g) as ds:
                        # drain_tiles.py / yomi_real_ground.h: positive = cut to subtract, negative = fill
                        arr = arr - (ds.read(1).astype(np.float32) * float(ds.scales[0] or 1.0) + float(ds.offsets[0] or 0.0))
                arr[bad] = 0.0
                # pixel (0, 0)'s centre is at (a + 1, b): rows run south, columns east
                assert abs(s.transform.f - (a + 1) - 0.5 * abs(s.transform.e)) < 1e-9 and abs(s.transform.c - b + 0.5 * s.transform.a) < 1e-9, name
                val = (arr, 1.0 / s.transform.a, 1.0 / abs(s.transform.e))
    _TILES[key] = val
    _ORDER.append(key)
    while len(_ORDER) > KEEP:
        _TILES.pop(_ORDER.pop(0), None)
    return val


def ground30(lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Bare-earth Copernicus heights (metres) and coverage mask at (lat, lon), bilinear inside each tile; 0/False where no tile."""
    out = np.zeros(lat.shape, np.float32)
    cov = np.zeros(lat.shape, bool)
    fa, fb = np.floor(lat).astype(np.int32), np.floor(lon).astype(np.int32)
    code = fa.astype(np.int64) * 1000 + fb
    for cd in np.unique(code):
        m = code == cd
        a, b = int(fa[m][0]), int(fb[m][0])
        tl = tile30(a, b)
        if tl is None:
            continue
        arr, cpd, rpd = tl
        r = np.clip(((a + 1) - lat[m]) * rpd, 0.0, arr.shape[0] - 1.0)
        c = np.clip((lon[m] - b) * cpd, 0.0, arr.shape[1] - 1.0)
        r0 = np.minimum(r.astype(np.int32), arr.shape[0] - 2); c0 = np.minimum(c.astype(np.int32), arr.shape[1] - 2)
        fr, fc = (r - r0).astype(np.float32), (c - c0).astype(np.float32)
        out[m] = ((1 - fr) * ((1 - fc) * arr[r0, c0] + fc * arr[r0, c0 + 1]) + fr * ((1 - fc) * arr[r0 + 1, c0] + fc * arr[r0 + 1, c0 + 1]))
        cov[m] = True
    return out, cov


def exact_tiles(ent: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(N, 32, 32) heights and (N,) earth30 coverage fractions of N world cells from their table rows (lat, lon,
    dlat/drow, dlon/drow, dlat/dcol, dlon/dcol, lift): each 240 m cell the mean of its 8 x 8 points of 30 m; sea 0, land lifted."""
    n = C * SUB
    s = (np.arange(n, dtype=np.float64) + 0.5) / n - 0.5
    fu, fv = s[None, :, None], s[None, None, :]
    e = ent[:, :, None, None]
    lat = e[:, 0] + fu * e[:, 2] + fv * e[:, 4]
    lon = (e[:, 1] + fu * e[:, 3] + fv * e[:, 5] + 180.0) % 360.0 - 180.0
    h, cov = ground30(lat, lon)
    h = np.where(h != 0.0, h + e[:, 6].astype(np.float32), 0.0)
    tiles = h.reshape(len(ent), C, SUB, C, SUB).mean(axis=(2, 4), dtype=np.float64).astype(np.float32)
    cov_frac = cov.reshape(len(ent), -1).mean(axis=1).astype(np.float32)
    return tiles, cov_frac


def _bake_block(job):
    bz, bx, keys, ent, c0_sub = job
    old = read_block(STORE / "real" / f"b_{bz}_{bx}.bin")
    tiles = dict(old)
    done = kept = dropped = 0
    for i0 in range(0, len(keys), 32):                     # 32 tiles at a time: 2.1 million points
        new, cov_frac = exact_tiles(ent[i0:i0 + 32])
        for k, t, cf, c0v in zip(keys[i0:i0 + 32], new, cov_frac, c0_sub[i0:i0 + 32]):
            k = (int(k[0]), int(k[1]))
            if k not in old:
                continue                                    # the old layer holds no tile here (off the tiles' cover)
            is_nodata = float(old[k].min()) < NO_DATA_BELOW_M
            covered = (float(cf) >= 0.90) or (float(cf) > 0.0 and float(c0v) <= 0.0)
            if covered:
                if (not is_nodata) and abs(float(t.mean()) - float(old[k].mean())) > OTHER_BODY_M:
                    kept += 1
                    continue
                tiles[k] = t
                done += 1
            elif is_nodata:
                tiles.pop(k, None)                          # missing earth30 (uncovered land or open sea): omit so weight.u8 -> 0
                dropped += 1
            else:
                kept += 1                                   # keep valid old tile (other body or non-bare-earth fallback)
    write_block(STORE / "real_exact" / f"b_{bz}_{bx}.bin", tiles)
    return bz, bx, done, kept, dropped


def earth_jobs(near: list | None = None) -> list:
    origin = json.loads((WORLD / "coarse.json").read_text())["origin_cells"]
    r0, c0 = int(origin[0]), int(origin[1])
    r30 = np.load(WORLD / "real30.npy", mmap_mode="r")
    coarse0 = np.load(WORLD / "coarse.npy", mmap_mode="r")[0]
    w = np.nan_to_num(np.asarray(r30[:, :, 7]))
    ok = (w > 0.0) & np.isfinite(np.asarray(r30[:, :, 0])) & np.isfinite(np.asarray(r30[:, :, 1]))
    rs, cs = np.nonzero(ok)
    tz, tx = rs + r0, cs + c0
    bz, bx = tz // B, tx // B
    if near:
        P = json.loads((ROOT / "build" / "atlas" / "m2" / "places.json").read_text())
        want = set()
        for name in near:
            z, x = int(np.floor(P[name]["world_z_m"] / 7680.0)), int(np.floor(P[name]["world_x_m"] / 7680.0))
            want |= {((z + dz) // B, (x + dx) // B) for dz in (-2, 0, 2) for dx in (-2, 0, 2)}
        m = np.array([(int(a), int(b)) in want for a, b in zip(bz, bx)])
        rs, cs, tz, tx, bz, bx = rs[m], cs[m], tz[m], tx[m], bz[m], bx[m]
    order = np.lexsort((bx, bz))
    rs, cs, tz, tx, bz, bx = rs[order], cs[order], tz[order], tx[order], bz[order], bx[order]
    cut = np.flatnonzero(np.r_[True, (bz[1:] != bz[:-1]) | (bx[1:] != bx[:-1]), True])
    jobs = []
    for s0, e0 in zip(cut[:-1], cut[1:]):
        if not (STORE / "real" / f"b_{int(bz[s0])}_{int(bx[s0])}.bin").exists():
            continue
        keys = np.stack([tz[s0:e0] % B, tx[s0:e0] % B], 1)
        c0_sub = np.ascontiguousarray(coarse0[rs[s0:e0], cs[s0:e0]], dtype=np.float32)
        jobs.append((int(bz[s0]), int(bx[s0]), keys, np.ascontiguousarray(r30[rs[s0:e0], cs[s0:e0], :7], dtype=np.float64), c0_sub))
    return jobs


def _one_thread():
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "GDAL_NUM_THREADS"):
        os.environ[k] = "1"


def bake(workers: int, near: list | None, limit: int) -> None:
    t0 = time.time()
    (STORE / "real_exact").mkdir(exist_ok=True)
    jobs = earth_jobs(near)
    have = {p.name for p in (STORE / "real_exact").glob("b_*.bin")}
    todo = [j for j in jobs if f"b_{j[0]}_{j[1]}.bin" not in have] if not near else jobs
    if limit:
        todo = todo[:limit]
    print(json.dumps({"earth_blocks": len(jobs), "to_bake": len(todo), "tiles": int(sum(len(j[2]) for j in todo))}), flush=True)
    done = kept = dropped = n = 0
    log = STORE / "real_exact" / "bake_log.jsonl"
    with ProcessPoolExecutor(workers, initializer=_one_thread) as ex, open(log, "a") as fh:
        for bz, bx, d, k, dr in ex.map(_bake_block, todo, chunksize=2):
            done += d; kept += k; dropped += dr; n += 1
            fh.write(json.dumps({"b": [bz, bx], "tiles": d, "kept_other_body": k, "dropped_nodata": dr}) + "\n")
            if n % 200 == 0 or n == len(todo):
                fh.flush()
                print(json.dumps({"blocks": n, "of": len(todo), "tiles": done, "kept_other_body": kept, "dropped_nodata": dropped,
                                  "minutes": round((time.time() - t0) / 60, 1)}), flush=True)


def swap() -> None:
    """The new layer into the old one's place. Clones untouched blocks, rebuilds weight.u8 for covered Earth tiles."""
    import subprocess
    from scipy import ndimage
    old, new = STORE / "real", STORE / "real_exact"
    jobs = earth_jobs()
    missing = [j for j in jobs if not (new / f"b_{j[0]}_{j[1]}.bin").exists()]
    assert not missing, f"{len(missing)} Earth blocks not baked yet"

    # Rebuild weight.u8 from actual tile presence in real_exact (preserving Mars soft_dem.u8 identically)
    cmeta = json.loads((WORLD / "coarse.json").read_text())
    r0, c0 = int(cmeta["origin_cells"][0]), int(cmeta["origin_cells"][1])
    H, Wn = int(cmeta["shape"][1]), int(cmeta["shape"][2])
    r30 = np.load(WORLD / "real30.npy", mmap_mode="r")
    w = np.nan_to_num(np.asarray(r30[:, :, 7]))
    mars_u8 = np.fromfile(old / "soft_dem.u8", np.uint8).reshape(H, Wn)
    earth_have = np.zeros((H, Wn), dtype=bool)
    present_tiles = 0
    for bz, bx, keys, _, _ in jobs:
        with open(new / f"b_{bz}_{bx}.bin", "rb") as fh:
            hdr = fh.read(HEAD.size + B * B)
        pres = np.frombuffer(hdr, np.uint8, B * B, HEAD.size)
        for a, d in keys:
            a, d = int(a), int(d)
            if pres[a * B + d]:
                rr, cc = bz * B + a - r0, bx * B + d - c0
                if 0 <= rr < H and 0 <= cc < Wn and mars_u8[rr, cc] == 0:
                    earth_have[rr, cc] = True
                    present_tiles += 1
    inner = ndimage.binary_erosion(earth_have, structure=np.ones((3, 3), dtype=bool), border_value=False)
    earth_wc = np.where(inner, w, 0.0)
    earth_u8 = np.round(np.clip(earth_wc, 0.0, 1.0) * 255.0).astype(np.uint8)
    merged_u8 = np.maximum(mars_u8, earth_u8)
    tmp_w = new / "weight.u8.tmp"
    merged_u8.tofile(tmp_w)
    os.replace(tmp_w, new / "weight.u8")

    lines = [json.loads(x) for x in (new / "bake_log.jsonl").read_text().splitlines()]
    last = {tuple(x["b"]): x for x in lines}
    n = 0
    for p in old.iterdir():
        if p.name == "weight.u8":
            continue
        if not (new / p.name).exists():
            subprocess.run(["cp", "-c", str(p), str(new / p.name)], check=True); n += 1
    idx = json.loads((STORE / "index.json").read_text())
    idx["layers"]["real"]["earth_exact"] = {
        "made_by": "yomi-terrain stage_f/world_store240.py bake", "points_a_cell": SUB * SUB,
        "source": "bare-earth Copernicus 30 m tiles minus drain cuts, bilinear, 8 x 8 means on the world's lattice",
        "earth_present_tiles": int(present_tiles),
        "earth_full_weight_tiles": int((earth_wc >= 0.999).sum()),
        "tiles": int(sum(x["tiles"] for x in last.values())),
        "kept_other_body": int(sum(x["kept_other_body"] for x in last.values())),
        "dropped_nodata_tiles": int(sum(x.get("dropped_nodata", x.get("old_no_data", 0)) for x in last.values())),
        "blocks": len(last), "files_cloned_from_old_layer": n}
    os.rename(old, STORE / "real_pilgrim")
    os.rename(new, old)
    (STORE / "index.json").write_text(json.dumps(idx, indent=1) + "\n")
    print(json.dumps(idx["layers"]["real"]["earth_exact"]))


def check(names: list, out_dir: Path) -> None:
    """The 30 m level drawn from the old and the new layer, beside lidar, on a 7.68 km tile of the store's own lattice
    inside the 30 m lidar square of `atlas_pilgrim.py level30`. The model is called as the streamer calls it."""
    from PIL import Image, ImageDraw
    from scipy import ndimage
    sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "stage_f"))
    import atlas_pilgrim as AP
    import stage_f.lv30_inputs as L30
    from stage_f import infinite_streamer as IS
    out_dir.mkdir(parents=True, exist_ok=True)
    export = ROOT / "build" / "exports" / "lv30_v2_karst_ane"
    net, m = IS.ANELevelModel(export), json.loads((export / "level.json").read_text())

    def lv30(s240: np.ndarray, fam: str, gz: int, gx: int) -> np.ndarray:
        s = s240.astype(np.float64); s_mean = float(s.mean())
        sk = L30.up240_np(s - s_mean)
        hp = sk - ndimage.gaussian_filter(sk, float(m["hp_cells"]), mode="mirror")
        sp = np.sqrt(np.maximum(ndimage.gaussian_filter(hp * hp, float(m["band_cells"]), mode="mirror"), float(m["s_floor"]) ** 2))
        sl = slice(128, 384)
        sc = float(m["a0"]) * sp[sl, sl] ** float(m["beta"])
        la = np.log10(np.maximum(L30.area240_m2(s), 1.0))
        w = ndimage.gaussian_filter((s <= 0.5).astype(np.float64), 1.0, mode="mirror")
        fams = m["families"]; fi = fams.index(fam) if fam in fams else -1
        cv = L30.build_cond_vec_np(fam_idx=fi, family_keep=fi >= 0, is_lidar=1.0, lidar_keep=True)
        z = IS._world_randn_jit(gx * 8, gz * 8, 256, 256, np.uint64(42 * 1000033 + 30))
        x = np.stack([z * net.sigma, np.clip((sk[sl, sl] - sk[sl, sl].mean()) / float(m["skel_div"]), -30, 30), np.clip(hp[sl, sl] / float(m["hp_div"]), -30, 30),
                      np.clip(np.log(np.maximum(sc, 1e-6)) / 3.0, -4, 4), np.clip(IS._interp64_to_256_center(la) / 10.0, 0, 2), np.ones((256, 256)),
                      np.zeros((256, 256)), np.clip(IS._interp64_to_256_center(w), 0, 1)], 0).astype(np.float32)[None]
        return sk[sl, sl] + s_mean + np.asarray(net.predict(x, cv[None])).reshape(256, 256) * sc * float(m["y_scale"])

    P = json.loads((ROOT / "build" / "atlas" / "m2" / "places.json").read_text())
    hpf = lambda a: (a - ndimage.gaussian_filter(a, 4.0))[8:-8, 8:-8]
    res = {}
    for name in names:
        p = P[name]
        lid = np.load(ROOT / "build" / "atlas" / "m2" / "level30" / name / "real30.npy").astype(np.float64)
        o = (320 - lid.shape[0]) // 2
        x0 = np.floor((p["world_x_m"] - 4800.0) / 30.0) * 30.0 + o * 30.0          # west edge of the lidar square
        z0 = np.floor((p["world_z_m"] - 4800.0) / 30.0) * 30.0 + o * 30.0
        gx, gz = int(np.ceil(x0 / 240.0)), int(np.ceil(z0 / 240.0))                 # the first whole 240 m cell inside it
        gx += (lid.shape[0] * 30 - 7680 - int(gx * 240 - x0)) // 480                # centred as far as the lattice allows
        gz += (lid.shape[0] * 30 - 7680 - int(gz * 240 - z0)) // 480
        i0, j0 = int(round((gz * 240.0 - z0) / 30.0)), int(round((gx * 240.0 - x0) / 30.0))
        truth = lid[i0:i0 + 256, j0:j0 + 256]
        assert truth.shape == (256, 256), (name, truth.shape)
        fam = AP.TRUE_FAMILY[name]
        r, drawn = {"tile_240m_cell": [gz, gx], "family": fam}, {}
        for tag, layer in (("old", STORE / "real_pilgrim" if (STORE / "real_pilgrim").exists() else STORE / "real"),
                           ("new", STORE / "real_exact" if (STORE / "real_exact").exists() else STORE / "real")):
            s240 = read_cells(layer, gz - 16, gx - 16, 64, 64)
            assert np.isfinite(s240).all(), (name, tag, "the store has no tile somewhere in the box")
            drawn[tag] = lv30(s240, fam, gz, gx)
            a = drawn[tag]
            r[tag] = {"relief_under_240m_against_lidar": round(float(hpf(a).std() / hpf(truth).std()), 3),
                      "corr_relief_under_240m": round(float(np.corrcoef(hpf(a).ravel(), hpf(truth).ravel())[0, 1]), 3),
                      "pct_over_30deg": round(float((np.degrees(np.arctan(np.hypot(*np.gradient(a, 30.0)))) > 30).mean() * 100), 1),
                      "mean_minus_lidar_m": round(float(a.mean() - truth.mean()), 1), "layer": layer.name}
        r["lidar_pct_over_30deg"] = round(float((np.degrees(np.arctan(np.hypot(*np.gradient(truth, 30.0)))) > 30).mean() * 100), 1)
        res[name] = r
        S = 256
        im = Image.new("RGB", (3 * S + 40, S + 50), (24, 24, 24)); dw = ImageDraw.Draw(im)
        for k, (lab, a) in enumerate((("REAL lidar", truth), ("30 m model from the store as Pilgrim baked it", drawn["old"]), ("30 m model from the store rebaked as exact means", drawn["new"]))):
            im.paste(Image.fromarray(AP.hillshade(a, 30.0)), (10 + k * (S + 10), 40)); dw.text((12 + k * (S + 10), 24), lab, fill=(235, 235, 235))
        dw.text((12, 6), f"{name} ({fam}), v2-karst 30 m model, 30 m, 7.68 km, 1 px = 1 cell", fill=(235, 235, 235))
        im.save(out_dir / f"store_{name}.jpg", quality=92)
        print(name, json.dumps(r), flush=True)
    (out_dir / "store_check.json").write_text(json.dumps(res, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["bake", "swap", "check"])
    ap.add_argument("names", nargs="*")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--near", nargs="*")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-dir", default=str(ROOT / "build" / "atlas" / "store240"))
    a = ap.parse_args()
    if a.what == "bake":
        bake(a.workers, a.near, a.limit)
    elif a.what == "swap":
        swap()
    else:
        check(a.names or ["dead_horse_point", "yosemite", "crater_lake", "devils_postpile"], Path(a.out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
