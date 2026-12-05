#!/usr/bin/env python3
"""Real-Time O(1) Infinite Multi-Scale Terrain Streamer (`stage_f/infinite_streamer.py`).

Wires Yomi-Terrain's entire commercial-clean 5-stage hierarchy with O(1) random-access LRU tile caching,
world-coordinate deterministic noise hashing, and seamless `stride=192 / 64-px tent` overlap stitching:

  - Stage 1 (960 m):  World Builder (`stage_g/world_builder.py` — 16 presets + 3 coupled multi-biome worlds
                      + artist ridges/rivers + Chaikin cross-scale river polylines) OR Real-Earth GeoTIFF!
  - Stage 2 (240 m):  Exported 2-step 100% Apple Neural Engine Core ML `G2 v2` (`build/exports/g2_v2/s2`, `~45 ms/tile`)
                      OR 16-step `G2 v3` (`build/g2_v3_weights/ema-0.10.pt`, MPS/CPU).
  - Stage 3 (30 m):   Unified Photorealistic Neural + Sedimentary Strata + Hydro Pipeline:
                        * `"unified_ane"` (default): Exported 1-step 100% ANE `lv30_v5_polish_g2500_ane` (`~19 ms/tile`),
                          halo-padded 30 m caprock mesa & strata physics (`stage_f/strata_physics.py`), and strictly
                          downward, zero-halo world river-spline valley carving!
                        * `"unified_neural"`: Locked 8-ch `lv30` neural teacher (`build/lv30_teacher16/teacher-175k-ema0.1.pt`).
                        * `"hybrid_neural"`: Fast physics-anchored SDEdit on 8-ch `lv30` + strictly downward river carving.
                        * `"hybrid_ane"` / `"hybrid_torch"`: Exported 11-ch Hybrid 30 m ANE `.mlmodelc` / PyTorch.
                        * `"sota_physics"`: Ultra-fast pure-physics `30 m` mode (`stage_f/hybrid_hydro.py`).
  - Stage 4 (7.5 m):  Exported 100% Apple Neural Engine Core ML (`build/exports/lv75_v5_onpolicy_s1_ane/level_ane_s1.mlmodelc`,
                      `~22 ms/tile`, exact `BAND=24, HP=8, s_floor=0.05`) + auto-wired smooth 3D `beds75` conditioning
                      + halo-padded sedimentary benches & eolian `32 deg` dune slipfaces.
  - Stage 5 (Walk):   Exported 100% Apple Neural Engine Core ML (`build/exports/lv_walk_v5_onpolicy_s1_ane/level_ane_s1.mlmodelc`,
                      `~20-28 ms/tile`, pure on-policy Pass 1 `1.875 m` -> Pass 2 `0.46875 m`, smooth per-biome calibration).

Supports O(1) random-access `query_region(scale, x0_m, y0_m, w_px, h_px)` at any world coordinate across
BOTH Real-Earth bare-earth GeoTIFFs and Fictional Multi-Biome Worlds with continuous river splines!

    ~/Code/Pilgrim/build/td-venv/bin/python stage_f/infinite_streamer.py --selftest
"""
from __future__ import annotations

import argparse
import collections
import importlib
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numba
import numpy as np
from scipy import ndimage

REPO = Path(__file__).resolve().parents[1]
for p in (str(REPO), str(REPO / "stage_f"), str(REPO / "stage_g")):
    if p not in sys.path:
        sys.path.insert(0, p)

import stage_f.hybrid_hydro as HH  # noqa: E402
import stage_f.level_inputs as LI  # noqa: E402
import stage_f.level_net as LN  # noqa: E402
import stage_f.lv30_inputs as L30  # noqa: E402
import stage_f.lv_walk_inputs as LWI  # noqa: E402
import stage_f.strata_physics as SP  # noqa: E402
import stage_g.g2_net as G2N  # noqa: E402
import stage_g.geometry as G2G  # noqa: E402
import stage_g.world_builder as WB  # noqa: E402

TILE = 256
STRIDE = 192
RAMP = TILE - STRIDE  # 64-px linear tent overlap!

# Empirically calibrated continuous per-biome roughness offsets (`0.0 ms` ANE cost via `cond_vec[0:2]`):
# Evaluated via smooth bilinear `family_weights_at(wx_m, wy_m)` so transitions across biome boundaries are C^0/C^1
# continuous, while uncalibrated biomes evaluate to `(0.0, 0.0)` (bit-identical to `amount=None`).
BIOME_LV30_AMOUNT: dict[str, float] = {
    "granite_domes": -0.50,
    "glacial": 0.35,
}
BIOME_LV75_AMOUNT: dict[str, float] = {
    "granite_domes": -1.10,
    "glacial": 0.25,
    "volcanic_highlands": 0.25,
}
BIOME_WALK2_AMOUNT: dict[str, float] = {
    "granite_domes": -0.65,
    "glacial": 0.45,
    "volcanic_highlands": 0.65,
}
BIOME_WALK05_AMOUNT: dict[str, float] = {
    "granite_domes": -0.35,
    "glacial": -0.55,
    "canyon": -0.35,
    "table_mountains": -0.35,
    "sandstone_pillars": -0.35,
    "karst_plateau": -0.35,
    "karst": -0.25,
    "volcanic_highlands": -0.15,
}

_PROC_FAMILY_TO_ROCK_LANDFORM: dict[str, tuple[str, str]] = {
    "canyon": ("sandstone", "canyon plateau"),
    "sandstone_pillars": ("sandstone", "sandstone pillars"),
    "table_mountains": ("sandstone", "table mountains"),
    "karst_plateau": ("limestone", "karst plateau"),
    "badlands": ("shale", "badlands"),
    "sandstone_hills": ("sandstone", "sandstone hills"),
    "shale_hills": ("shale", "shale hills"),
}


def _smoothstep_np(x: np.ndarray | float, a: float, b: float) -> np.ndarray:
    t = np.clip((np.asarray(x, dtype=np.float64) - a) / max(b - a, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


class _ProceduralStrataStoreAdapter:
    """Stateless `WorldStore240Source`-compatible geology & 240 m adapter for procedural `World960` worlds
    (`UnifiedWorld`, e.g. `yomi_prime` and `valdris_divide`). Enables `SedimentaryStrataEngine` (30 m caprock mesas,
    cliffs, scree & 7.5 m benches) plus smooth 4-cell `sample_strata_beds` with `0.00000000 m` order-invariance."""

    def __init__(self, streamer: "InfiniteTerrainStreamer", world: WB.World960):
        self._streamer = streamer
        self.world_dir = REPO / "build/world/world-r77-real"
        gz_p = self.world_dir / "geology.npz"
        if gz_p.exists():
            gz = np.load(gz_p)
            self.landforms = [str(x) for x in gz["landforms"]]
            self.rocks = [str(x) for x in gz["rocks"]]
        else:
            self.rocks = ["crystalline", "limestone", "sandstone", "shale", "volcanic", "sand"]
            self.landforms = [
                "plains", "canyon plateau", "sandstone pillars", "table mountains",
                "badlands", "karst plateau", "sandstone hills", "shale hills",
            ]
        self.H7, self.W7 = world.h960.shape
        self.orig_z = 0
        self.orig_x = 0
        self.cell7_m = float(world.dx_m)
        self.soft_dem_u8 = np.zeros((self.H7, self.W7), dtype=np.uint8)
        self.sea_level = np.zeros((self.H7, self.W7), dtype=np.float32)
        self.land7 = (world.sea_mask < 0.5).astype(bool)

        rk_default = self.rocks.index("crystalline") if "crystalline" in self.rocks else 0
        lf_default = self.landforms.index("plains") if "plains" in self.landforms else 0
        rk_grid = np.full((self.H7, self.W7), rk_default, dtype=np.float32)
        lf_grid = np.full((self.H7, self.W7), lf_default, dtype=np.float32)

        if world.family_map is not None:
            for fid, fname in enumerate(G2G.FAMILIES):
                pair = _PROC_FAMILY_TO_ROCK_LANDFORM.get(fname)
                if pair is not None and pair[0] in self.rocks and pair[1] in self.landforms:
                    mask = (world.family_map == fid) & self.land7
                    if mask.any():
                        rk_grid[mask] = float(self.rocks.index(pair[0]))
                        lf_grid[mask] = float(self.landforms.index(pair[1]))
        else:
            pair = _PROC_FAMILY_TO_ROCK_LANDFORM.get(G2G.norm_family(world.family))
            if pair is not None and pair[0] in self.rocks and pair[1] in self.landforms:
                rk_grid[self.land7] = float(self.rocks.index(pair[0]))
                lf_grid[self.land7] = float(self.landforms.index(pair[1]))

        self.geo_cells = np.stack([rk_grid, lf_grid], axis=0)
        self._strata_tables: np.ndarray | None = None
        self._strata_means: np.ndarray | None = None

    def _ensure_strata(self) -> None:
        if self._strata_tables is not None:
            return
        st_p = self.world_dir / "geology-strata.npy"
        if st_p.exists():
            tab = np.load(st_p).astype(np.float64)
        else:
            # Deterministic standalone fallback table if world-r77-real is absent
            R, L, n = len(self.rocks), len(self.landforms), 256
            tab = np.zeros((1 + R + L, 512 + n), dtype=np.float64)
            tab[0, 0], tab[0, 1], tab[0, 2], tab[0, 3] = R, L, n, 1.0
            u = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
            for r in range(R):
                tab[0, 16 + r] = 240.0
                tab[0, 32 + r] = 1.0
                tab[1 + r, 512:512 + n] = 0.5 + 0.38 * np.sin(3.0 * u) + 0.12 * np.cos(7.0 * u)
            for lf_i, lfn in enumerate(self.landforms):
                tab[1 + R + lf_i, 0] = 0.015
                tab[1 + R + lf_i, 1] = 18.0
                tab[1 + R + lf_i, 2] = 0.92 if lfn in SP.SEDIMENTARY_LANDFORMS else 0.0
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

    def sample_240(self, ix0: int, iy0: int, w: int, h: int) -> np.ndarray:
        return self._streamer.sample_240_patch(ix0, iy0, w, h)

    def sample_strata_beds(
        self,
        cell_m: float,
        z_field: np.ndarray,
        ox_m: float,
        oz_m: float,
        bed_dz: float = 15.0,
        gain: float = 1.0,
    ) -> np.ndarray | None:
        """Smooth 4-cell bilinear strata resistance profile for procedural sedimentary canyon/mesa provinces."""
        if gain <= 0.0:
            return None
        self._ensure_strata()
        tab = self._strata_tables
        R, L, n, power = int(tab[0, 0]), int(tab[0, 1]), int(tab[0, 2]), float(tab[0, 3])
        H, W = z_field.shape
        vz = np.clip((oz_m + (np.arange(H, dtype=np.float64) + 0.5) * cell_m) / self.cell7_m - 0.5, 0.0, self.H7 - 1.0)
        vx = np.clip((ox_m + (np.arange(W, dtype=np.float64) + 0.5) * cell_m) / self.cell7_m - 0.5, 0.0, self.W7 - 1.0)
        z0 = np.minimum(np.floor(vz).astype(np.int64), self.H7 - 2)
        x0 = np.minimum(np.floor(vx).astype(np.int64), self.W7 - 2)
        cz_a, cz_b = int(z0.min()), int(z0.max()) + 2
        cx_a, cx_b = int(x0.min()), int(x0.max()) + 2

        rk_sub = np.clip(np.rint(self.geo_cells[0, cz_a:cz_b, cx_a:cx_b]).astype(np.int64), 0, R - 1)
        lf_sub = np.clip(np.rint(self.geo_cells[1, cz_a:cz_b, cx_a:cx_b]).astype(np.int64), 0, L - 1)
        sed_rks = {self.rocks.index(nm) for nm in ("limestone", "sandstone", "shale") if nm in self.rocks}
        rk_ok = np.isin(rk_sub, list(sed_rks))
        bands_sub = np.where(rk_ok, tab[1 + R + lf_sub, 2], 0.0)
        if float(bands_sub.max()) <= 0.70:
            return None

        gx0 = int(math.floor(ox_m / 240.0)) - 6
        gz0 = int(math.floor(oz_m / 240.0)) - 6
        gx1 = int(math.floor((ox_m + W * cell_m) / 240.0)) + 7
        gz1 = int(math.floor((oz_m + H * cell_m) / 240.0)) + 7
        s240 = self.sample_240(gx0, gz0, gx1 - gx0, gz1 - gz0).astype(np.float64)
        rel240 = ndimage.maximum_filter(s240, size=5, mode="nearest") - ndimage.minimum_filter(s240, size=5, mode="nearest")
        w_rel240 = _smoothstep_np(rel240, 120.0, 200.0)
        if float(w_rel240[4:-4, 4:-4].max()) <= 1e-4:
            return None

        fz = (vz - z0)[:, None]
        fx = (vx - x0)[None, :]
        lz = z0 - cz_a
        lx = x0 - cx_a
        gt_sub = _smoothstep_np(bands_sub, 0.70, 0.85)
        dip_sub = np.where(rk_ok, tab[1 + R + lf_sub, 0], 0.0)
        gate_2d = (
            (1.0 - fz) * ((1.0 - fx) * gt_sub[np.ix_(lz, lx)] + fx * gt_sub[np.ix_(lz, lx + 1)])
            + fz * ((1.0 - fx) * gt_sub[np.ix_(lz + 1, lx)] + fx * gt_sub[np.ix_(lz + 1, lx + 1)])
        )
        if float(gate_2d.max()) <= 1e-4:
            return None
        dip_2d = (
            (1.0 - fz) * ((1.0 - fx) * dip_sub[np.ix_(lz, lx)] + fx * dip_sub[np.ix_(lz, lx + 1)])
            + fz * ((1.0 - fx) * dip_sub[np.ix_(lz + 1, lx)] + fx * dip_sub[np.ix_(lz + 1, lx + 1)])
        )
        ux = (ox_m + (np.arange(W, dtype=np.float64) + 0.5) * cell_m) / 240.0 - gx0 - 0.5
        uz = (oz_m + (np.arange(H, dtype=np.float64) + 0.5) * cell_m) / 240.0 - gz0 - 0.5
        zz_u, xx_u = np.meshgrid(uz, ux, indexing="ij")
        g_rel = ndimage.map_coordinates(w_rel240, [zz_u, xx_u], order=1, mode="nearest")

        yy = (oz_m + (np.arange(H, dtype=np.float64) + 0.5) * cell_m)[:, None]
        xx = (ox_m + (np.arange(W, dtype=np.float64) + 0.5) * cell_m)[None, :]
        datum = 8.0 * np.sin(xx / 1500.0) * np.cos(yy / 1500.0) + dip_2d * 0.25 * (xx * 0.001 + yy * 0.001)
        s0 = np.asarray(z_field, dtype=np.float64) + datum

        # Dominant sedimentary rock cycle (sandstone default on canyon/pillar/mesa provinces)
        rk_dom = int(np.bincount(rk_sub[rk_ok].ravel()).argmax())
        cyc = float(tab[0, 16 + rk_dom])
        norm = float(tab[0, 32 + rk_dom])
        w_row = tab[1 + rk_dom, 512:512 + n]
        ma = float(self._strata_means[rk_dom])
        inv_pow = 1.0 / power

        def rock_r(s_m: np.ndarray) -> np.ndarray:
            u = ((s_m / cyc) % 1.0) * n
            i0 = np.floor(u).astype(np.int64) % n
            i1 = (i0 + 1) % n
            f = u - np.floor(u)
            wv = w_row[i0] * (1.0 - f) + w_row[i1] * f
            rv_raw = np.power(np.maximum(wv * norm, 0.0), inv_pow)
            return ma + 0.92 * (rv_raw - ma)

        rv = 0.25 * rock_r(s0 - bed_dz) + 0.50 * rock_r(s0) + 0.25 * rock_r(s0 + bed_dz)
        bed = _smoothstep_np(rv, 0.45, 0.85)
        out = np.clip(bed * float(gain) * gate_2d * g_rel, 0.0, 1.0).astype(np.float32)
        return out if float(out.max()) > 1e-4 else None

_INTERP_U256 = (np.arange(128, 384, dtype=np.float64) + 0.5) / 8.0 - 0.5
_INTERP_YY256, _INTERP_XX256 = np.meshgrid(_INTERP_U256, _INTERP_U256, indexing="ij")


def _interp64_to_256_center(arr64: np.ndarray) -> np.ndarray:
    """Exact mirror of PyTorch F.interpolate(arr64, (512, 512), mode='bilinear', align_corners=False)[128:384, 128:384]."""
    return ndimage.map_coordinates(
        np.asarray(arr64, dtype=np.float64), [_INTERP_YY256, _INTERP_XX256], order=1, mode="nearest"
    ).astype(np.float32)


def _unwrap_torch_sd(ck) -> dict:
    """Unwrap EMA/net state dict and strip torch.compile `_orig_mod.` prefixes cleanly."""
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
        elif "model" in ck and isinstance(ck["model"], dict):
            sd = ck["model"]
        elif "net" in ck and isinstance(ck["net"], dict):
            sd = ck["net"]
    return {k.replace("_orig_mod.", ""): v for k, v in sd.items()}


# ---- World-Coordinate Deterministic Gaussian Noise (Bit-Identical Across Overlapping Streamed Tiles!) ----

@numba.njit(cache=True)
def _world_randn_jit(ox: int, oy: int, H: int, W: int, seed_u64: np.uint64) -> np.ndarray:
    """Box-Muller standard normal noise hashed strictly by integer world pixel `(ox + j, oy + i)`.
    Overlapping streamed tiles see identical noise values in their shared 64-px overlap bands!"""
    out = np.empty((H, W), dtype=np.float32)
    s1 = seed_u64 ^ np.uint64(0x9E3779B97F4A7C15)
    s2 = seed_u64 ^ np.uint64(0xBF58476D1CE4E5B9)
    two_pi = 2.0 * math.pi
    for i in range(H):
        wy = np.int64(oy + i)
        for j in range(W):
            wx = np.int64(ox + j)
            # SplitMix64 uniforms in (1e-7, 1.0]
            h1 = np.uint64(wx) * np.uint64(0x9E3779B97F4A7C15) ^ np.uint64(wy) * np.uint64(0xBF58476D1CE4E5B9) ^ s1
            h1 ^= h1 >> np.uint64(30)
            h1 *= np.uint64(0xBF58476D1CE4E5B9)
            h1 ^= h1 >> np.uint64(27)
            h1 *= np.uint64(0x94D049BB133111EB)
            h1 ^= h1 >> np.uint64(31)
            u1 = (float(h1 >> np.uint64(40)) + 0.5) * (1.0 / 16777216.0)

            h2 = np.uint64(wx) * np.uint64(0xD6E8FEB86659FD93) ^ np.uint64(wy) * np.uint64(0x9E3779B97F4A7C15) ^ s2
            h2 ^= h2 >> np.uint64(30)
            h2 *= np.uint64(0xBF58476D1CE4E5B9)
            h2 ^= h2 >> np.uint64(27)
            h2 *= np.uint64(0x94D049BB133111EB)
            h2 ^= h2 >> np.uint64(31)
            u2 = float(h2 >> np.uint64(40)) * (1.0 / 16777216.0)

            r = math.sqrt(-2.0 * math.log(u1))
            out[i, j] = np.float32(r * math.cos(two_pi * u2))
    return out


def _tent_weights_2d(tile: int = TILE, stride: int = STRIDE) -> np.ndarray:
    ramp = max(tile - stride, 1)
    w1 = np.ones(tile, dtype=np.float64)
    r = (np.arange(ramp, dtype=np.float64) + 0.5) / float(ramp)
    w1[:ramp] = r
    w1[-ramp:] = r[::-1]
    return w1[:, None] * w1[None, :]


def _bilinear_up2_centres(a: np.ndarray) -> np.ndarray:
    """Two-fold bilinear upsampling on cell centres with the edge value held (`align_corners=False`)."""
    n0, n1 = a.shape
    def axis(n):
        u = np.clip((np.arange(2 * n) + 0.5) / 2.0 - 0.5, 0.0, n - 1.0)
        lo = np.minimum(np.floor(u).astype(np.int64), n - 2)
        return lo, (u - lo)
    r, fr = axis(n0)
    c, fc = axis(n1)
    rows = a[r] * (1.0 - fr)[:, None] + a[r + 1] * fr[:, None]
    return rows[:, c] * (1.0 - fc)[None, :] + rows[:, c + 1] * fc[None, :]


def _bilinear_up4_centres(a: np.ndarray) -> np.ndarray:
    """Four-fold bilinear upsampling on cell centres with the edge value held, as torch's
    F.interpolate(mode="bilinear", align_corners=False) does it."""
    n0, n1 = a.shape
    def axis(n):
        # numeric: sample positions of the fine cell centres in coarse cell units
        u = np.clip((np.arange(4 * n) + 0.5) / 4.0 - 0.5, 0.0, n - 1.0)
        lo = np.minimum(np.floor(u).astype(np.int64), n - 2)
        return lo, (u - lo)
    r, fr = axis(n0)
    c, fc = axis(n1)
    rows = a[r] * (1.0 - fr)[:, None] + a[r + 1] * fr[:, None]
    return rows[:, c] * (1.0 - fc)[None, :] + rows[:, c + 1] * fc[None, :]


class _LRUCache:
    def __init__(self, maxsize: int = 128, linked_clear: "_LRUCache | None" = None):
        self.maxsize = int(maxsize)
        self._od: collections.OrderedDict = collections.OrderedDict()
        self._linked_clear = linked_clear

    def get(self, key):
        v = self._od.get(key)
        if v is not None:
            self._od.move_to_end(key)
        return v

    def put(self, key, val):
        self._od[key] = val
        self._od.move_to_end(key)
        while len(self._od) > self.maxsize:
            self._od.popitem(last=False)

    def clear(self):
        self._od.clear()
        if self._linked_clear is not None:
            self._linked_clear.clear()

    def __len__(self):
        return len(self._od)


# ---- Fast Core ML 100% Apple Neural Engine Runner ----

class ANELevelModel:
    """Loads an exported `level_ane_s1.mlmodelc` + `level.json` and runs 1-step FP16 inference on Apple Neural Engine."""

    def __init__(self, export_dir: Path | str):
        import coremltools as ct
        warnings.filterwarnings("ignore")
        self.dir = Path(export_dir)
        self.meta = json.loads((self.dir / "level.json").read_text())
        ane_info = self.meta["ane"]["step1"]
        self.stem = ane_info["stem"]
        self.out_name = ane_info["output"]
        self.sigma = float(ane_info.get("sigma", 80.0))
        self.families = list(self.meta.get("families", LWI.FAMILIES))
        model_path = self.dir / f"{self.stem}.mlmodelc"
        if not model_path.exists():
            raise FileNotFoundError(f"Missing compiled ANE model: {model_path}")
        self.ml = ct.models.CompiledMLModel(str(model_path), compute_units=ct.ComputeUnit.CPU_AND_NE)
        self.last_ms = 0.0
        self.times_ms: list[float] = []

    def predict(self, x_raw: np.ndarray, cond_vec: np.ndarray) -> np.ndarray:
        t0 = time.perf_counter()
        out = self.ml.predict({
            "x": np.ascontiguousarray(x_raw, dtype=np.float16),
            "cond_vec": np.ascontiguousarray(cond_vec, dtype=np.float16),
        })[self.out_name]
        dt = (time.perf_counter() - t0) * 1000.0
        self.last_ms = dt
        self.times_ms.append(dt)
        return np.asarray(out, dtype=np.float32)[0, 0]


class ANEG2Model:
    """Loads exported 2-step 100% Apple Neural Engine Core ML G2 (`240 m`) models (`~45 ms/tile`, 74x faster than MPS!)."""

    def __init__(self, export_dir: Path | str):
        import coremltools as ct
        warnings.filterwarnings("ignore")
        self.dir = Path(export_dir)
        rep_files = sorted(self.dir.glob("*_export_report.json"))
        if not rep_files:
            raise FileNotFoundError(f"Missing G2 export report JSON in {self.dir}")
        rep = json.loads(rep_files[0].read_text())
        self.meta = rep["ckpt_info"]["meta"]
        self.scale_meta = {
            **self.meta["scale"],
            "hp_cells": float(self.meta.get("hp_cells", G2G.HP_CELLS)),
            "band_cells": float(self.meta.get("band_cells", G2G.BAND_CELLS)),
        }
        self.sigma_mid = float(self.meta.get("sigma_mid", 1.5))
        s1_info = rep["ane_s1"]
        self.out1 = s1_info.get("output", "out")
        self.ml1 = ct.models.CompiledMLModel(
            str(self.dir / f"{s1_info['stem']}.mlmodelc"), compute_units=ct.ComputeUnit.CPU_AND_NE
        )
        s2_info = rep.get("ane_s2")
        self.out2 = s2_info.get("output", "out") if s2_info else None
        self.ml2 = (
            ct.models.CompiledMLModel(
                str(self.dir / f"{s2_info['stem']}.mlmodelc"), compute_units=ct.ComputeUnit.CPU_AND_NE
            )
            if s2_info else None
        )
        self.last_ms = 0.0

    def sample(self, csp: np.ndarray, cv: np.ndarray, z1: np.ndarray, z2: np.ndarray | None = None) -> np.ndarray:
        t0 = time.perf_counter()
        cv16 = np.ascontiguousarray(cv[None], dtype=np.float16)
        # Step 1: BakedG2Step(unit_noise_input=True) takes unit Gaussian z1 directly in ch 0!
        x1 = np.concatenate([z1[None], csp], axis=0)[None]
        y1 = np.asarray(
            self.ml1.predict({"x": np.ascontiguousarray(x1, dtype=np.float16), "cond_vec": cv16})[self.out1],
            dtype=np.float32,
        )[0, 0]
        if self.ml2 is not None and z2 is not None:
            x2 = np.concatenate([(y1 + self.sigma_mid * z2)[None], csp], axis=0)[None]
            y_out = np.asarray(
                self.ml2.predict({"x": np.ascontiguousarray(x2, dtype=np.float16), "cond_vec": cv16})[self.out2],
                dtype=np.float32,
            )[0, 0]
        else:
            y_out = y1
        self.last_ms = (time.perf_counter() - t0) * 1000.0
        return y_out


# ---- Real-Earth GeoTIFF Macro Source (Commercial-Clean USGS 3DEP / Copernicus) ----

class EarthGeoTIFFSource:
    """Resamples a real-Earth GeoTIFF (e.g. USGS 3DEP 10 m bare-earth LiDAR) into a local metric grid
    so the Infinite Streamer can run on real Earth landscapes AND compare 1:1 against real LiDAR truth!"""

    def __init__(self, tif_path: Path | str, family: str = "sandstone_pillars",
                 crop_center_frac: tuple[float, float] = (0.5, 0.5),
                 span_km: float = 24.0):
        import rasterio
        from rasterio.warp import reproject, Resampling
        from rasterio.transform import from_origin
        from rasterio.crs import CRS

        self.path = Path(tif_path)
        self.family = str(family)
        with rasterio.open(self.path) as ds:
            b = ds.bounds
            lat_c = b.bottom + crop_center_frac[1] * (b.top - b.bottom)
            lon_c = b.left + crop_center_frac[0] * (b.right - b.left)
            scale = float(ds.scales[0]) if (ds.scales and ds.scales[0]) else 1.0
            offset = float(ds.offsets[0]) if (ds.offsets and ds.offsets[0]) else 0.0
            # Local Lambert Azimuthal Equal-Area metric grid centered at (lat_c, lon_c)
            crs_laea = CRS.from_proj4(f"+proj=laea +lat_0={lat_c:.6f} +lon_0={lon_c:.6f} +datum=WGS84 +units=m +no_defs")
            half_m = float(span_km) * 500.0
            n30 = int(round((2.0 * half_m) / 30.0))
            n30 = (n30 // 8) * 8  # exact multiple of 8 for clean 240 m coarsening!
            half_m = n30 * 15.0
            tf30 = from_origin(-half_m, half_m, 30.0, 30.0)
            h30 = np.full((n30, n30), np.nan, dtype=np.float32)
            reproject(
                source=rasterio.band(ds, 1),
                destination=h30,
                src_transform=ds.transform,
                src_crs=ds.crs,
                src_nodata=ds.nodata,
                dst_transform=tf30,
                dst_crs=crs_laea,
                resampling=Resampling.average,
                dst_nodata=np.nan,
            )
            # Also sample native 7.5 m ground truth over the central 7.68 km for 1:1 visual comparison!
            n75 = 1024  # 7.68 km @ 7.5 m
            half_75 = n75 * 7.5 * 0.5
            tf75 = from_origin(-half_75, half_75, 7.5, 7.5)
            h75_gt = np.full((n75, n75), np.nan, dtype=np.float32)
            reproject(
                source=rasterio.band(ds, 1),
                destination=h75_gt,
                src_transform=ds.transform,
                src_crs=ds.crs,
                src_nodata=ds.nodata,
                dst_transform=tf75,
                dst_crs=crs_laea,
                resampling=Resampling.bilinear,
                dst_nodata=np.nan,
            )
            if scale != 1.0 or offset != 0.0:
                h30 = h30 * scale + offset
                h75_gt = h75_gt * scale + offset

        # Fill any tiny nodata holes cleanly
        for arr in (h30, h75_gt):
            bad = ~np.isfinite(arr)
            if bad.any():
                idx = ndimage.distance_transform_edt(bad, return_distances=False, return_indices=True)
                arr[bad] = arr[tuple(idx)][bad]

        self.h30_gt = h30
        self.h75_gt = h75_gt
        self.h75_gt_origin_m = (half_m - half_75, half_m - half_75)
        self.span_m = float(n30) * 30.0
        # Honest 240 m coarse input (8x8 exact area mean of 30 m bare-earth LiDAR)
        m240 = n30 // 8
        self.h240 = h30.reshape(m240, 8, m240, 8).mean(axis=(1, 3)).astype(np.float32)
        self.rivers_world_m: list[dict] = []


# ---- O(1) Infinite Multi-Scale Terrain Streamer ----

class InfiniteTerrainStreamer:
    """O(1) random-access seamless multi-scale terrain engine supporting BOTH Fictional Worlds & Real Earth."""

    def __init__(
        self,
        world: WB.World960 | None = None,
        earth_source: EarthGeoTIFFSource | None = None,
        world_store=None,
        world_rivers: list[dict] | None = None,
        seed: int = 42,
        mode_30m: str = "unified_ane",     # "unified_ane" (20ms 1-step ANE) | "unified_neural" (16-step teacher) | "hybrid_neural" | "sota_physics" | "hybrid_ane" | "hybrid_torch"
        g2_mode: str = "ane",              # "ane" (45ms 2-step ANE) | "torch" (16-step G2 v3)
        g2_dir: Path | str = REPO / "build/g2_v3_weights",
        g2_ane_dir: Path | str = REPO / "build/exports/g2_v2/s2",
        lv30_dir: Path | str = REPO / "build/lv30_teacher16",
        lv30_ane_dir: Path | str | None = None,
        lv30_amount: float | None = None,
        lv30_weights: Path | str | None = None,
        lv30_steps: int = 16,
        lv30_guide: float = 1.25,
        lv30_guide_weights: Path | str | None = None,
        hydro_mode_30m: str = "auto",      # "auto" | "none" (only affects 11-ch hybrid 30 m models)
        hybrid30_ane_dir: Path | str | None = None,
        lv75_ane_dir: Path | str | None = None,
        lv_walk_ane_dir: Path | str | None = None,
        device: str = "auto",
        g2_steps: int = 16,
        g2_guide: float = 1.25,
        sdedit_sigma: float = 0.85,
        sdedit_steps: int = 6,
        river_depth_mult: float = 1.0,
        use_crust_beds: bool = True,
        as_trained_inputs: bool = True,
        use_strata_physics: bool = True,
        use_biome_physics: bool = True,
        use_selective_60m: bool = True,
        use_biome_lv30_amount: bool = True,
        use_biome_fine_amount: bool = True,
    ):
        import torch
        if world is None and earth_source is None and world_store is None:
            raise ValueError("Provide `world` (World960), `earth_source` (EarthGeoTIFFSource), or `world_store` (WorldStore240Source)")
        self.world = world
        self.earth = earth_source
        self.world_store = world_store
        self.seed = int(seed)
        self._g2_dir = Path(g2_dir)
        self._g2_ane_dir = Path(g2_ane_dir)
        self._lv30_dir = Path(lv30_dir)
        if lv30_ane_dir is not None:
            self._lv30_ane_dir = Path(lv30_ane_dir)
        else:
            # Prefer strongest exported 1-step v5 ANE (polish g2500 -> clean_b g1800), falling back cleanly
            for cand_30 in (
                REPO / "build/exports/lv30_v5_polish_g2500_ane",
                REPO / "build/exports/lv30_v5_g1800_ane",
                REPO / "build/exports/lv30_v5_s1_ane",
                REPO / "build/exports/lv30_v2_karst_ane",
            ):
                if (cand_30 / "level_ane_s1.mlmodelc").exists():
                    self._lv30_ane_dir = cand_30
                    break
            else:
                self._lv30_ane_dir = REPO / "build/exports/lv30_v5_polish_g2500_ane"
        self.g2_mode = str(g2_mode)
        if self.g2_mode == "ane" and not (self._g2_ane_dir / "g2_v2_s2_s1_ane.mlmodelc").exists():
            self.g2_mode = "torch"
        self.mode_30m = str(mode_30m)
        if self.mode_30m == "unified_ane" and not (self._lv30_ane_dir / "level_ane_s1.mlmodelc").exists():
            fallback_ane = REPO / "build/exports/lv30_v5_s1_ane"
            if (fallback_ane / "level_ane_s1.mlmodelc").exists():
                self._lv30_ane_dir = fallback_ane
            else:
                self.mode_30m = "unified_neural"
        self.lv30_amount = lv30_amount
        self.lv30_steps = int(lv30_steps)
        self.lv30_guide = float(lv30_guide)
        self.hydro_mode_30m = str(hydro_mode_30m)
        self.g2_steps = int(g2_steps)
        self.g2_guide = float(g2_guide)
        self.sdedit_sigma = float(sdedit_sigma)
        self.sdedit_steps = int(sdedit_steps)
        self.river_depth_mult = float(river_depth_mult)
        self.use_crust_beds = bool(use_crust_beds)
        self.use_strata_physics = bool(use_strata_physics)
        self.use_biome_physics = bool(use_biome_physics)
        self.use_selective_60m = bool(use_selective_60m)
        self.use_biome_lv30_amount = bool(use_biome_lv30_amount)
        self.use_biome_fine_amount = bool(use_biome_fine_amount)
        # True: the nets below 30 m get their inputs as training built them (docs/atlas_contract.md, step 1.2):
        # the beds channel dropped, drainage upsampled on cell centres, the walk clamps of lv_walk_train.py, the
        # second walk pass told the fixed amount of its meta, and the 7.5 m net's drainage area taken from a
        # refined 30 m level when one is set. False: the calls as they were at the handover.
        self.as_trained_inputs = bool(as_trained_inputs)
        # The beds channel under as_trained_inputs: None (dropped, matching exam.py/exam_walk.py), or a function
        # (cell_m, parent_height_m, x0_m, y0_m) -> the trained empirical cliff-share statistic in [0, 1] for one tile.
        # Callers can wire `world_store.sample_strata_beds` explicitly via `set_beds_supply(...)` when needed.
        self.beds_supply = None
        # Refined levels (world state), by cell size: {"H", "ix0", "iy0", "log_area"}. See set_refined.
        self.refined: dict[float, dict] = {}

        if world_rivers is not None:
            self.rivers_world_m = list(world_rivers)
        elif world is not None and world.rivers_world_m:
            self.rivers_world_m = list(world.rivers_world_m)
        elif earth_source is not None and earth_source.rivers_world_m:
            self.rivers_world_m = list(earth_source.rivers_world_m)
        else:
            self.rivers_world_m = []
        self._packed_rivers = HH.pack_world_rivers(self.rivers_world_m)

        if device == "auto":
            self.dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        else:
            self.dev = torch.device(device)

        self._lv30_weights = Path(lv30_weights) if lv30_weights else None
        self._lv30_guide_weights = Path(lv30_guide_weights) if lv30_guide_weights else None
        self._hybrid30_ane_dir = Path(hybrid30_ane_dir) if hybrid30_ane_dir else None
        if lv75_ane_dir is not None:
            self._lv75_ane_dir = Path(lv75_ane_dir)
        else:
            for cand_75 in (
                REPO / "build/exports/lv75_v5_onpolicy_s1_ane",
                REPO / "build/exports/lv75_v5_pure_s1_dyn",
            ):
                if (cand_75 / "level_ane_s1.mlmodelc").exists():
                    self._lv75_ane_dir = cand_75
                    break
            else:
                self._lv75_ane_dir = REPO / "build/exports/lv75_v5_onpolicy_s1_ane"
        if lv_walk_ane_dir is not None:
            self._lv_walk_ane_dir = Path(lv_walk_ane_dir)
        else:
            for cand_w in (
                REPO / "build/exports/lv_walk_v5_onpolicy_s1_ane",
                REPO / "build/exports/lv_walk_v5_s1_dyn",
            ):
                if (cand_w / "level_ane_s1.mlmodelc").exists():
                    self._lv_walk_ane_dir = cand_w
                    break
            else:
                self._lv_walk_ane_dir = REPO / "build/exports/lv_walk_v5_onpolicy_s1_ane"

        # Lazy-loaded models
        self._g2_ane: ANEG2Model | None = None
        self._g2_net = None
        self._g2_meta = None
        self._lv30_ane: ANELevelModel | None = None
        self._lv30_net = None
        self._lv30_guide_net = None
        self._lv30_meta = None
        self._hybrid30_ane: ANELevelModel | None = None
        self._lv75_ane: ANELevelModel | None = None
        self._lv_walk_ane: ANELevelModel | None = None
        self._strata_eng: SP.SedimentaryStrataEngine | None = None
        self._biome_eng = None
        self._bp_mod = None
        self._biome_eng_checked = False
        self._proc_strata_store: _ProceduralStrataStoreAdapter | None = None
        self._ones_f32_cache: dict[tuple[int, int], np.ndarray] = {}

        # O(1) LRU tile caches per resolution tier (sized generously so halo/3x3 block queries never thrash)
        self.cache_240 = _LRUCache(maxsize=128)
        self.cache_30_raw = _LRUCache(maxsize=256)
        self.cache_30 = _LRUCache(maxsize=256, linked_clear=self.cache_30_raw)
        self.cache_75_raw = _LRUCache(maxsize=512)
        self.cache_75 = _LRUCache(maxsize=512, linked_clear=self.cache_75_raw)
        self.cache_walk2_raw = _LRUCache(maxsize=512)
        self.cache_walk2 = _LRUCache(maxsize=512, linked_clear=self.cache_walk2_raw)
        self.cache_walk05_raw = _LRUCache(maxsize=512)
        self.cache_walk05 = _LRUCache(maxsize=512, linked_clear=self.cache_walk05_raw)
        self._tent2d = _tent_weights_2d(TILE, STRIDE)

        # Telemetry
        self.stats = collections.defaultdict(list)
        if self.mode_30m in ("sota_physics", "physics_only"):
            HH.warmup_jit(prior_mode="v4")
        elif self.mode_30m in ("hybrid_ane", "hybrid_torch"):
            HH.warmup_jit(prior_mode="v1")

    # ---- Dynamic artist river editing (instant O(1) cache invalidation!) ----

    def set_world_rivers(self, rivers_world_m: list[dict], river_depth_mult: float | None = None):
        """Update artist/world river splines & optional depth multiplier, flushing only fine caches (keeps G2 cached!)."""
        self.rivers_world_m = list(rivers_world_m)
        if river_depth_mult is not None:
            self.river_depth_mult = float(river_depth_mult)
        self._packed_rivers = HH.pack_world_rivers(self.rivers_world_m)
        self.cache_30_raw.clear()
        self.cache_30.clear()
        self.cache_75_raw.clear()
        self.cache_75.clear()
        self.cache_walk2_raw.clear()
        self.cache_walk2.clear()
        self.cache_walk05_raw.clear()
        self.cache_walk05.clear()

    def family_at(self, wx_m: float, wy_m: float) -> str:
        if self.world_store is not None:
            return self.world_store.family_at(wx_m, wy_m)
        if self.world is not None:
            return self.world.family_at_world_m(wx_m, wy_m, radius_m=4000.0)
        return self.earth.family if self.earth is not None else "canyon"

    def family_weights_at(self, wx_m: float, wy_m: float) -> dict[str, float]:
        if self.world_store is not None:
            return self.world_store.family_weights_at(wx_m, wy_m)
        if self.world is not None and self.world.family_map is not None:
            fmap = self.world.family_map
            H9, W9 = fmap.shape
            dx9 = float(self.world.dx_m)
            fx = float(np.clip(wx_m / dx9 - 0.5, 0.0, W9 - 1.0))
            fy = float(np.clip(wy_m / dx9 - 0.5, 0.0, H9 - 1.0))
            cx, cy = int(round(fx)), int(round(fy))
            r = 5
            x0, x1 = max(0, cx - r), min(W9, cx + r + 1)
            y0, y1 = max(0, cy - r), min(H9, cy + r + 1)
            sub_f = fmap[y0:y1, x0:x1]
            sub_land = self.world.sea_mask[y0:y1, x0:x1] < 0.85
            yy = (np.arange(y0, y1, dtype=np.float64) - fy)[:, None]
            xx = (np.arange(x0, x1, dtype=np.float64) - fx)[None, :]
            gw = np.exp(-0.5 * (xx * xx + yy * yy) / (2.2 * 2.2))
            if sub_land.any():
                gw = gw * sub_land.astype(np.float64)
            valid = sub_f >= 0
            if valid.any() and float(gw[valid].sum()) > 1e-8:
                out_w: dict[str, float] = {}
                for fid in np.unique(sub_f[valid]):
                    fname = G2G.FAMILIES[int(fid)]
                    wt = float(gw[sub_f == fid].sum())
                    if wt > 1e-6:
                        out_w[fname] = out_w.get(fname, 0.0) + wt
                s = sum(out_w.values())
                if s > 0.0:
                    return {k: v / s for k, v in out_w.items()}
        return {self.family_at(wx_m, wy_m): 1.0}

    def _is_mars_box(self, ox_m: float, oz_m: float, span_x_m: float, span_z_m: float) -> bool:
        """Fast O(1) check returning True when the world box lies wholly inside planetary `soft_dem_u8 > 0` cells."""
        ws = self.world_store
        if ws is None or not hasattr(ws, "soft_dem_u8"):
            return False
        z0 = max(0, min(ws.H7 - 1, int(math.floor(oz_m / ws.cell7_m - 0.5 - ws.orig_z))))
        z1 = max(0, min(ws.H7 - 1, int(math.floor((oz_m + span_z_m) / ws.cell7_m - 0.5 - ws.orig_z)) + 1))
        x0 = max(0, min(ws.W7 - 1, int(math.floor(ox_m / ws.cell7_m - 0.5 - ws.orig_x))))
        x1 = max(0, min(ws.W7 - 1, int(math.floor((ox_m + span_x_m) / ws.cell7_m - 0.5 - ws.orig_x)) + 1))
        sub = ws.soft_dem_u8[z0 : z1 + 1, x0 : x1 + 1]
        return bool(sub.size > 0 and (sub > 0).all())

    def sample_family_weights_grid(self, ox_m: float, oz_m: float, dx_m: float, H: int, W: int) -> dict[str, np.ndarray]:
        """Sample `family_weights_at` on a tile-invariant 1,920 m world lattice and bilinearly interpolate to `[H, W]`.
        Guarantees exact `0.00000000` overlap parity across arbitrary tile boundaries in `< 0.1 ms`."""
        step_m = 1920.0
        vz = (oz_m + (np.arange(H, dtype=np.float64) + 0.5) * dx_m) / step_m - 0.5
        vx = (ox_m + (np.arange(W, dtype=np.float64) + 0.5) * dx_m) / step_m - 0.5
        z0 = np.floor(vz).astype(np.int64)
        x0 = np.floor(vx).astype(np.int64)
        cz_a, cz_b = int(z0.min()), int(z0.max()) + 2
        cx_a, cx_b = int(x0.min()), int(x0.max()) + 2
        nz, nx = cz_b - cz_a, cx_b - cx_a

        node_dicts: list[list[dict[str, float]]] = []
        fam_set: set[str] = set()
        uniform_fam: str | None = None
        is_uniform = True
        for iz in range(nz):
            wy = (cz_a + iz + 0.5) * step_m
            row_d: list[dict[str, float]] = []
            for ix in range(nx):
                wx = (cx_a + ix + 0.5) * step_m
                fw = self.family_weights_at(wx, wy)
                row_d.append(fw)
                for fnm, wt in fw.items():
                    if wt > 1e-5:
                        fam_set.add(fnm)
                if is_uniform:
                    if len(fw) == 1:
                        only_k = next(iter(fw))
                        if uniform_fam is None:
                            uniform_fam = only_k
                        elif uniform_fam != only_k:
                            is_uniform = False
                    else:
                        is_uniform = False
            node_dicts.append(row_d)

        if is_uniform and uniform_fam is not None:
            ones = self._ones_f32_cache.get((H, W))
            if ones is None:
                ones = np.ones((H, W), dtype=np.float32)
                self._ones_f32_cache[(H, W)] = ones
            return {uniform_fam: ones}

        fz = (vz - z0)[:, None]
        fx = (vx - x0)[None, :]
        lz = z0 - cz_a
        lx = x0 - cx_a
        w00 = (1.0 - fz) * (1.0 - fx)
        w01 = (1.0 - fz) * fx
        w10 = fz * (1.0 - fx)
        w11 = fz * fx
        out: dict[str, np.ndarray] = {}
        for fnm in sorted(fam_set):
            g = np.zeros((nz, nx), dtype=np.float64)
            for iz in range(nz):
                for ix in range(nx):
                    v = node_dicts[iz][ix].get(fnm, 0.0)
                    if v > 0.0:
                        g[iz, ix] = float(v)
            arr = (
                w00 * g[np.ix_(lz, lx)]
                + w01 * g[np.ix_(lz, lx + 1)]
                + w10 * g[np.ix_(lz + 1, lx)]
                + w11 * g[np.ix_(lz + 1, lx + 1)]
            )
            if float(arr.max()) > 1e-5:
                out[fnm] = np.ascontiguousarray(arr, dtype=np.float32)
        return out

    @staticmethod
    def _eval_biome_amount(fweights: dict[str, float], table: dict[str, float], weight_gate: float = 1.0) -> tuple[float, float]:
        if weight_gate <= 1e-6:
            return 0.0, 0.0
        a_told = min(1.0, weight_gate * sum(wt for f, wt in fweights.items() if f in table))
        if a_told <= 1e-6:
            return 0.0, 0.0
        a_val = weight_gate * sum(wt * table[f] for f, wt in fweights.items() if f in table)
        return float(np.clip(a_val, -2.5, 2.5)), float(a_told)

    def _earth_weight_at(self, wx_m: float, wy_m: float) -> float:
        """Continuous bilinear Earth indicator in [0, 1] (`soft_dem_u8 == 0` -> 1.0, Mars `soft_dem_u8 > 0` -> 0.0)."""
        ws = self.world_store
        if ws is None:
            return 1.0
        vz = float(np.clip(wy_m / ws.cell7_m - 0.5 - ws.orig_z, 0.0, ws.H7 - 1.0))
        vx = float(np.clip(wx_m / ws.cell7_m - 0.5 - ws.orig_x, 0.0, ws.W7 - 1.0))
        z0 = min(int(math.floor(vz)), ws.H7 - 2)
        x0 = min(int(math.floor(vx)), ws.W7 - 2)
        fz, fx = vz - z0, vx - x0
        e00 = 1.0 if (int(ws.soft_dem_u8[z0, x0]) == 0 and float(ws.sea_level[z0, x0]) == 0.0) else 0.0
        e01 = 1.0 if (int(ws.soft_dem_u8[z0, x0 + 1]) == 0 and float(ws.sea_level[z0, x0 + 1]) == 0.0) else 0.0
        e10 = 1.0 if (int(ws.soft_dem_u8[z0 + 1, x0]) == 0 and float(ws.sea_level[z0 + 1, x0]) == 0.0) else 0.0
        e11 = 1.0 if (int(ws.soft_dem_u8[z0 + 1, x0 + 1]) == 0 and float(ws.sea_level[z0 + 1, x0 + 1]) == 0.0) else 0.0
        return float((1.0 - fz) * ((1.0 - fx) * e00 + fx * e01) + fz * ((1.0 - fx) * e10 + fx * e11))

    @staticmethod
    def _fill_family_cv(cv: np.ndarray, fam_list: list[str], weights: dict[str, float]) -> None:
        """Populate conditioning vector family slots `cv[6:25]` smoothly from bilinear biome weights."""
        cv[6:25] = 0.0
        total = 0.0
        for fname, wt in weights.items():
            if fname in fam_list and wt > 0.0:
                idx = fam_list.index(fname)
                if 6 + idx < 25:
                    cv[6 + idx] += float(wt)
                    total += float(wt)
        if total > 0.0:
            cv[6:25] /= total
            cv[25] = 1.0
        else:
            cv[25] = 0.0

    def _apply_inland_lake_level(self, h: np.ndarray, ox_m: float, oz_m: float, dx_m: float) -> np.ndarray:
        """Level verified flat inland lakes (e.g. Crater Lake) to their exact 240 m water datum using a
        strictly monotonic, C^1 elevation-contour soft-floor water plane (`0 <= df/dd <= 1.06` everywhere)
        so open water is glassy flat right up to the shoreline with zero 240 m grid seams and zero scarp overshoot."""
        if self.world_store is None:
            return h
        res = self.world_store.lake_level_grid(ox_m, oz_m, dx_m, h.shape[1], h.shape[0])
        if res is None:
            return h
        basin_w, z_lake = res
        h64 = h.astype(np.float64)
        z64 = z_lake.astype(np.float64)
        bw = np.clip(basin_w.astype(np.float64), 0.0, 1.0)
        d = h64 - z64
        # Exact C^1 piecewise-quadratic soft-floor water plane with slope multiplier m(x) in [0, 1 + eps]:
        #   - d <= d0             : f = 0,          f' = 0.00 (mirror-flat water; d0 absorbs sub-meter ripples)
        #   - x in (0, w1]        : m ramps 0 -> 1+eps linearly
        #   - x in (w1, w1+w2]    : m = 1+eps (gentle 6% catchup -> 3.3 deg shore stays <= 3.5 deg, zero scarp!)
        #   - x in (w1+w2, x_end] : m ramps 1+eps -> 1.0 linearly, rejoining exact h (f == d, f' == 1.0)
        if dx_m >= 15.0:
            d0, w1, w3 = 0.65, 2.5, 4.0
        elif dx_m >= 3.0:
            d0, w1, w3 = 0.45, 2.0, 4.0
        else:
            d0, w1, w3 = 0.15, 0.45, 1.5
        eps = 0.06
        w2 = (d0 + 0.5 * w1 * (1.0 - eps) - 0.5 * eps * w3) / eps
        s_hi = 1.0 + eps
        x = d - d0
        f1 = 0.5 * (s_hi / w1) * (x * x)
        y1 = 0.5 * w1 * s_hi
        f2 = y1 + s_hi * (x - w1)
        y2 = y1 + s_hi * w2
        t3 = x - (w1 + w2)
        f3 = y2 + s_hi * t3 - 0.5 * (eps / w3) * (t3 * t3)
        x_end = w1 + w2 + w3
        f = np.where(
            x <= 0.0, 0.0,
            np.where(x <= w1, f1, np.where(x <= w1 + w2, f2, np.where(x <= x_end, f3, d))),
        )
        h_water = z64 + f
        return ((1.0 - bw) * h64 + bw * h_water).astype(np.float32)

    # ---- Lazy Model Loaders ----

    def _ensure_g2(self):
        if self.g2_mode == "ane":
            if self._g2_ane is None:
                self._g2_ane = ANEG2Model(self._g2_ane_dir)
        elif self._g2_net is None:
            import torch
            self._g2_meta = json.loads((self._g2_dir / "meta.json").read_text())
            net = G2N.build_g2_net(self._g2_meta)
            sd = torch.load(self._g2_dir / "ema-0.10.pt", map_location="cpu", weights_only=True)
            sd = sd.get("ema", sd.get("model", sd)) if isinstance(sd, dict) else sd
            net.load_state_dict(sd, strict=True)
            self._g2_net = net.to(self.dev).eval()

    def _ensure_lv30(self):
        if self.mode_30m == "unified_ane":
            if self._lv30_ane is None:
                self._lv30_ane = ANELevelModel(self._lv30_ane_dir)
        elif self.mode_30m == "hybrid_ane":
            if self._hybrid30_ane is None:
                if self._hybrid30_ane_dir is None:
                    raise ValueError("mode_30m='hybrid_ane' requires hybrid30_ane_dir")
                self._hybrid30_ane = ANELevelModel(self._hybrid30_ane_dir)
        elif self.mode_30m in ("unified_neural", "hybrid_neural", "hybrid_torch"):
            if self._lv30_net is None:
                import torch
                wpath = self._lv30_weights
                if wpath is not None and not wpath.is_file():
                    wpath = self._lv30_dir / wpath
                if wpath is None:
                    cands = (
                        ("teacher-175k-ema0.1.pt", "best.pt", "ema.pt", "ema-0.1.pt")
                        if self.mode_30m in ("unified_neural", "hybrid_neural")
                        else ("best.pt", "ema.pt", "ema-0.1.pt", "teacher-175k-ema0.1.pt")
                    )
                    for cand in cands:
                        if (self._lv30_dir / cand).is_file():
                            wpath = self._lv30_dir / cand
                            break
                if wpath is None or not wpath.is_file():
                    raise FileNotFoundError(f"Could not find lv30 weights in {self._lv30_dir} (lv30_weights={self._lv30_weights})")
                meta_p = self._lv30_dir / "meta.json"
                if not meta_p.is_file() and (wpath.parent / "meta.json").is_file():
                    meta_p = wpath.parent / "meta.json"
                self._lv30_meta = json.loads(meta_p.read_text())
                sd = _unwrap_torch_sd(torch.load(wpath, map_location="cpu", weights_only=False))
                sp_sl = tuple(self._lv30_meta["sp_slice"]) if self._lv30_meta.get("sp_slice") is not None else None
                al = tuple(self._lv30_meta["attn_levels"]) if self._lv30_meta.get("attn_levels") is not None else None
                net = LN.LevelUNet(
                    cin=int(self._lv30_meta.get("spatial_in", 8)),
                    ch=tuple(self._lv30_meta["ch"]),
                    td=int(self._lv30_meta["td"]),
                    blocks=tuple(self._lv30_meta["blocks"]),
                    cond_dim=int(self._lv30_meta["cond_dim"]),
                    attn=bool(self._lv30_meta.get("attn", True)),
                    attn_levels=al,
                    sp_slice=sp_sl,
                )
                net.load_state_dict(sd, strict=True)
                self._lv30_net = net.to(self.dev).eval()
                gpath = self._lv30_guide_weights
                if gpath is None and self.lv30_guide != 1.0:
                    auto_g = self._lv30_dir / "guide-20k-ema0.1.pt"
                    if auto_g.is_file():
                        gpath = auto_g
                if gpath is not None and self.lv30_guide != 1.0:
                    if not gpath.is_file():
                        gpath = self._lv30_dir / gpath
                    if gpath.is_file():
                        gsd = _unwrap_torch_sd(torch.load(gpath, map_location="cpu", weights_only=False))
                        gnet = LN.LevelUNet(
                            cin=int(self._lv30_meta.get("spatial_in", 8)),
                            ch=tuple(self._lv30_meta["ch"]),
                            td=int(self._lv30_meta["td"]),
                            blocks=tuple(self._lv30_meta["blocks"]),
                            cond_dim=int(self._lv30_meta["cond_dim"]),
                            attn=bool(self._lv30_meta.get("attn", True)),
                            attn_levels=al,
                            sp_slice=sp_sl,
                        )
                        if gsd["inp.weight"].shape[1] < int(self._lv30_meta.get("spatial_in", 8)):
                            gsd, _ = LN.expand_spatial_channels_zero_init(gsd, gnet)
                        gnet.load_state_dict(gsd, strict=True)
                        self._lv30_guide_net = gnet.to(self.dev).eval()

    def _ensure_lv75(self):
        if self._lv75_ane is None:
            self._lv75_ane = ANELevelModel(self._lv75_ane_dir)

    def _ensure_lv_walk(self):
        if self._lv_walk_ane is None:
            self._lv_walk_ane = ANELevelModel(self._lv_walk_ane_dir)

    # ---- Stage 2: 240 m Grid Sampler (World Builder -> G2 v3 OR Real-Earth 240 m) ----

    def _get_240_tile(self, tx: int, ty: int) -> np.ndarray:
        """Return a 256x256 @ 240 m tile rooted at `(tx * 128, ty * 128)` in 240 m pixel coordinates."""
        key = (int(tx), int(ty))
        hit = self.cache_240.get(key)
        if hit is not None:
            return hit

        import torch
        self._ensure_g2()
        # 240 m tile [r0..r0+256, c0..c0+256] corresponds to 960 m center (cy, cx)
        r0_240 = ty * G2G.STRIDE
        c0_240 = tx * G2G.STRIDE
        cy_960 = (r0_240 + G2G.WIN // 2) // G2G.COARSE_FACTOR
        cx_960 = (c0_240 + G2G.WIN // 2) // G2G.COARSE_FACTOR

        # Pad World960 cleanly with edge clamping if querying near continent border
        pad_c = G2G.PAD_WIN // G2G.COARSE_FACTOR  # 80
        half = pad_c // 2
        H9, W9 = self.world.h960.shape
        ys = np.clip(np.arange(cy_960 - half, cy_960 + half), 0, H9 - 1)
        xs = np.clip(np.arange(cx_960 - half, cx_960 + half), 0, W9 - 1)
        sub_world = WB.World960(
            h960=self.world.h960[np.ix_(ys, xs)],
            sea_mask=self.world.sea_mask[np.ix_(ys, xs)],
            lake_mask=self.world.lake_mask[np.ix_(ys, xs)],
            drain_log=self.world.drain_log[np.ix_(ys, xs)],
            family=self.world.family_at_cell(cy_960, cx_960, half_win=28),
        )
        # When coupled World960 supplies an unresolved 960 m rain-shadow erg sand sheet (`sand_960 > 8 m` in `sand_sea`),
        # lift G2's `sc_w` & `log_scale` channel to gentle 240 m draa swell (~0.42 * sand_m) while 30 m synthesizes full dune crests!
        erg_sc_240 = None
        if getattr(self.world, "sand_960", None) is not None and self.world.family_map is not None:
            sand_id = G2G.FAMILIES.index("sand_sea") if "sand_sea" in G2G.FAMILIES else -1
            sub_sand = self.world.sand_960[np.ix_(ys, xs)].astype(np.float64)
            sub_is_erg = ((self.world.family_map[np.ix_(ys, xs)] == sand_id) & (self.world.sea_mask[np.ix_(ys, xs)] < 0.15)).astype(np.float64)
            if float((sub_sand * sub_is_erg).max()) > 8.0:
                sand_240 = G2G.upsample_bilinear_np(sub_sand)[G2G.PAD_MARGIN:G2G.PAD_MARGIN + G2G.WIN, G2G.PAD_MARGIN:G2G.PAD_MARGIN + G2G.WIN]
                erg_w240 = G2G.upsample_mask_np(sub_is_erg, smooth_sigma=1.5)[G2G.PAD_MARGIN:G2G.PAD_MARGIN + G2G.WIN, G2G.PAD_MARGIN:G2G.PAD_MARGIN + G2G.WIN]
                w_erg = erg_w240 * _smoothstep_np(sand_240, 8.0, 20.0)
                if float(w_erg.max()) > 1e-4:
                    erg_sc_240 = (w_erg * (0.42 * sand_240)).astype(np.float32)

        t0 = time.perf_counter()
        z240 = _world_randn_jit(c0_240, r0_240, G2G.WIN, G2G.WIN, np.uint64(self.seed * 1000003 + 240))
        if self.g2_mode == "ane":
            csp, cv, sk_w, sc_w, _ = WB.build_g2_conditioning(
                sub_world, self._g2_ane.scale_meta, cy=half, cx=half, source_is_lidar=0.0,
            )
            if erg_sc_240 is not None:
                sc_w = np.maximum(sc_w, erg_sc_240)
                csp[2] = np.clip(np.log(np.maximum(sc_w, 1e-5)) / 3.0, -4.0, 4.0).astype(np.float32)
            # Continuous biome conditioning across World960 province boundaries (G2 v2 layout: [src, src_told, fam(19), fam_told])
            fweights_240 = self.family_weights_at((c0_240 + G2G.WIN * 0.5) * 240.0, (r0_240 + G2G.WIN * 0.5) * 240.0)
            n_gfam = len(G2G.FAMILIES)
            cv[2 : 2 + n_gfam] = 0.0
            tot_g2 = 0.0
            for fn, wt in fweights_240.items():
                if fn in G2G.FAMILIES and wt > 0.0:
                    cv[2 + G2G.FAMILIES.index(fn)] += float(wt)
                    tot_g2 += float(wt)
            if tot_g2 > 0.0:
                cv[2 : 2 + n_gfam] /= tot_g2
                cv[2 + n_gfam] = 1.0
            z240_2 = _world_randn_jit(c0_240, r0_240, G2G.WIN, G2G.WIN, np.uint64(self.seed * 1000003 + 2402))
            y_pred = self._g2_ane.sample(csp, cv, z240, z240_2)
            y_sc = float(self._g2_ane.scale_meta["y_scale"])
            h240 = sk_w + y_pred * (sc_w * y_sc)
            h240 = WB.clamp_g2_ocean(h240, csp)
            self.stats["ane_g2_240_ms"].append(self._g2_ane.last_ms)
        else:
            import torch
            csp, cv, sk_w, sc_w, _ = WB.build_g2_conditioning(
                sub_world, self._g2_meta["scale"], cy=half, cx=half, source_is_lidar=0.0,
            )
            if erg_sc_240 is not None:
                sc_w = np.maximum(sc_w, erg_sc_240)
                csp[2] = np.clip(np.log(np.maximum(sc_w, 1e-5)) / 3.0, -4.0, 4.0).astype(np.float32)
            csp_t = torch.from_numpy(csp)[None].to(self.dev)
            cv_t = torch.from_numpy(cv)[None].to(self.dev)
            z_t = torch.from_numpy(z240)[None, None].to(self.dev)
            y_pred = G2N.sample_g2(
                self._g2_net, csp_t, cv_t,
                steps=self.g2_steps, noise=z_t, guide=self.g2_guide,
            )[0, 0].cpu().numpy()
            y_sc = float(self._g2_meta["scale"]["y_scale"])
            h240 = sk_w + y_pred * (sc_w * y_sc)
            h240 = WB.clamp_g2_ocean(h240, csp)
            self.stats["g2_240_ms"].append((time.perf_counter() - t0) * 1000.0)
        self.cache_240.put(key, h240.astype(np.float32))
        return h240.astype(np.float32)

    def sample_240_patch(self, ix0: int, iy0: int, w: int, h: int) -> np.ndarray:
        """Query an arbitrary `(h, w)` grid of 240 m heights starting at integer 240 m pixel `(ix0, iy0)`."""
        if self.world_store is not None:
            return self.world_store.sample_240(ix0, iy0, w, h)
        if self.earth is not None:
            H2, W2 = self.earth.h240.shape
            ys = np.clip(np.arange(iy0, iy0 + h), 0, H2 - 1)
            xs = np.clip(np.arange(ix0, ix0 + w), 0, W2 - 1)
            return self.earth.h240[np.ix_(ys, xs)].copy()

        # Seamless overlap-feather stitch on G2's STRIDE=128, HALO=32, FEATHER=64 lattice
        S = G2G.STRIDE
        halo = G2G.HALO
        core = G2G.WIN - 2 * halo  # 192
        w2d = G2N._feather_weights_2d(core, G2G.FEATHER)

        # Tile (tx, ty) covers core pixels [tx*S + halo .. tx*S + halo + core]
        tx0 = int(math.floor((ix0 - halo - core + 1) / S))
        tx1 = int(math.floor((ix0 + w - 1 - halo) / S))
        ty0 = int(math.floor((iy0 - halo - core + 1) / S))
        ty1 = int(math.floor((iy0 + h - 1 - halo) / S))

        acc = np.zeros((h, w), dtype=np.float64)
        wsum = np.zeros((h, w), dtype=np.float64)
        for ty in range(ty0, ty1 + 1):
            for tx in range(tx0, tx1 + 1):
                tile = self._get_240_tile(tx, ty)
                tr0 = ty * S + halo
                tc0 = tx * S + halo
                # Intersection with requested box [iy0..iy0+h, ix0..ix0+w]
                y_a = max(iy0, tr0)
                y_b = min(iy0 + h, tr0 + core)
                x_a = max(ix0, tc0)
                x_b = min(ix0 + w, tc0 + core)
                if y_b <= y_a or x_b <= x_a:
                    continue
                dy0, dy1 = y_a - iy0, y_b - iy0
                dx0, dx1 = x_a - ix0, x_b - ix0
                sy0, sy1 = y_a - tr0, y_b - tr0
                sx0, sx1 = x_a - tc0, x_b - tc0
                sub = tile[halo + sy0:halo + sy1, halo + sx0:halo + sx1]
                ww = w2d[sy0:sy1, sx0:sx1]
                acc[dy0:dy1, dx0:dx1] += sub * ww
                wsum[dy0:dy1, dx0:dx1] += ww
        return (acc / np.maximum(wsum, 1e-8)).astype(np.float32)

    # ---- Stage 3: 30 m Unified Neural + Strictly-Downward River Carving (O(1) Cached, stride=192, 64-px Tent!) ----

    def _apply_downward_river_carve(
        self,
        h_in: np.ndarray,
        h_macro: np.ndarray,
        s_loc: np.ndarray,
        px0: int,
        py0: int,
    ) -> np.ndarray:
        """Strictly monotonic downward (`h_out <= h_in` everywhere, ZERO `+lift` bank halos!)
        world-coordinate river-spline valley preservation & carving.

        100% stateless in world meters (uses padded `h_macro`, padded `s_loc`, and `HH.rasterize_world_rivers_for_tile`)
        so overlapping 30 m tiles agree identically along shared corridors while leaving terrain outside rivers untouched.
        """
        if len(self._packed_rivers) == 0 or self.river_depth_mult <= 0.0:
            return h_in
        rcore, rval = HH.rasterize_world_rivers_for_tile(
            px0 * 30.0, py0 * 30.0, 30.0, h_in.shape, self._packed_rivers
        )
        if float(rval.max()) <= 1e-4:
            return h_in
        h64 = np.asarray(h_in, dtype=np.float64)
        hm = np.asarray(h_macro, dtype=np.float64)
        # Taper smoothly to 0 at sea level so rivers enter estuaries/fjords cleanly without subsea trenches
        land_w = np.clip((hm - 1.0) / 6.0, 0.0, 1.0)
        # Suppress any neural ridge/spur that bridged above the macro valley floor inside the river corridor
        bridge_cut = np.maximum(h64 - hm, 0.0) * np.clip(rval.astype(np.float64) * 1.15, 0.0, 1.0) * land_w
        # Relief-adaptive strictly downward valley + inner gorge incision (gentle in plains, deep in canyons!)
        relief_scale = np.clip(np.asarray(s_loc, dtype=np.float64) / 14.0, 0.35, 2.2)
        valley_cut = (12.0 * relief_scale) * (rval.astype(np.float64) ** 1.45)
        channel_cut = (18.0 * relief_scale) * (rcore.astype(np.float64) ** 1.20)
        total_cut = bridge_cut + float(self.river_depth_mult) * land_w * (valley_cut + channel_cut)
        h_out = h64 - np.maximum(total_cut, 0.0)
        floor_min = np.minimum(h64, 0.5)
        h_out = np.where(hm > 1.0, np.maximum(h_out, floor_min), h_out)
        return np.minimum(h_out, h64)

    def _ensure_strata_store(self):
        if self.world_store is not None:
            return self.world_store
        if self.world is not None:
            if self._proc_strata_store is None:
                self._proc_strata_store = _ProceduralStrataStoreAdapter(self, self.world)
            return self._proc_strata_store
        return None

    def _ensure_strata_eng(self) -> SP.SedimentaryStrataEngine | None:
        if not self.use_strata_physics:
            return None
        if self._strata_eng is not None:
            return self._strata_eng
        sp_mod = sys.modules.get("stage_f.strata_physics", SP)
        if self.world_store is not None:
            self._strata_eng = sp_mod.SedimentaryStrataEngine(self.world_store)
            return self._strata_eng
        if self.world is not None:
            if hasattr(sp_mod, "STANDALONE_SED_FAMILIES"):
                self._strata_eng = sp_mod.SedimentaryStrataEngine(self)
            else:
                self._strata_eng = sp_mod.SedimentaryStrataEngine(self._ensure_strata_store())
            return self._strata_eng
        return None

    def _ensure_biome_eng(self):
        if not self.use_biome_physics:
            return None
        if self._biome_eng_checked:
            return self._biome_eng
        self._biome_eng_checked = True
        bp_mod = sys.modules.get("stage_f.biome_physics")
        if bp_mod is None:
            try:
                bp_mod = importlib.import_module("stage_f.biome_physics")
            except ImportError:
                bp_mod = None
        if bp_mod is not None and hasattr(bp_mod, "BiomePhysicsEngine"):
            self._bp_mod = bp_mod
            self._biome_eng = bp_mod.BiomePhysicsEngine(self, seed=self.seed)
        return self._biome_eng

    def _fuse_selective_60m_30(
        self,
        h30_lv30: np.ndarray,
        h_macro: np.ndarray,
        sk_pad: np.ndarray,
        s_mean: float,
        px0: int,
        py0: int,
        wat_w: np.ndarray | None = None,
    ) -> np.ndarray:
        """Exact matched `2x2` B-spline frequency-split `60 m -> 30 m` fusion (`0.9 ms/tile`, zero `s60` blur, TVD Gibbs-free!):
        locks `>= 60 m` narrow mesa necks, caldera rims, and star-dune crests 100% un-diluted onto `sample_60_selective`
        while preserving `lv30`'s pure `30-60 m` Nyquist sub-band (fed exact trained `s240` inputs, `0.00000000 m` seam)."""
        ws = self.world_store
        if not self.use_selective_60m or ws is None or not hasattr(ws, "sample_60_selective"):
            return h30_lv30
        sel = ws.sample_60_selective((px0 // 2) - 16, (py0 // 2) - 16, 160, 160)
        if sel is None:
            return h30_lv30
        t_f = time.perf_counter()
        s60, w60 = sel
        w60_64 = np.asarray(w60, dtype=np.float64)
        if float(w60_64.max()) <= 1e-6:
            return h30_lv30
        w30_60 = 1.0 if float(w60_64.min()) >= 1.0 - 1e-6 else np.clip(_bilinear_up2_centres(w60_64)[32:-32, 32:-32], 0.0, 1.0)
        if wat_w is not None:
            w30_60 = w30_60 * (1.0 - _smoothstep_np(np.asarray(wat_w, dtype=np.float64), 0.30, 0.72))
        sk60 = sk_pad[96:416, 96:416].reshape(160, 2, 160, 2).mean(axis=(1, 3)) + s_mean
        res30 = np.asarray(h30_lv30, dtype=np.float64) - h_macro
        res60 = np.pad(res30, 32, mode="reflect").reshape(160, 2, 160, 2).mean(axis=(1, 3))
        d60 = np.asarray(s60, dtype=np.float64) - (sk60 + res60)
        dm = float(d60.mean())
        d30 = (L30.up240_np(d60 - dm, c=2) + dm)[32:-32, 32:-32]
        d_lo = np.repeat(np.repeat(ndimage.minimum_filter(d60, size=3, mode="nearest")[16:-16, 16:-16], 2, axis=0), 2, axis=1)
        d_hi = np.repeat(np.repeat(ndimage.maximum_filter(d60, size=3, mode="nearest")[16:-16, 16:-16], 2, axis=0), 2, axis=1)
        d30 = np.clip(d30, d_lo, d_hi)
        out = h30_lv30 + w30_60 * d30
        self.stats["fuse_60_ms"].append((time.perf_counter() - t_f) * 1000.0)
        return out

    def _get_30_raw_tile(self, tx: int, ty: int) -> np.ndarray:
        """Compute & cache a raw neural/physics 256x256 @ 30 m tile covering pixels `[tx*192 .. tx*192+256)`."""
        key = (int(tx), int(ty))
        hit = self.cache_30_raw.get(key)
        if hit is not None:
            return hit

        # 256x256 @ 30 m tile starts at pixel (px0, py0) = (tx*192, ty*192) -> 240 m cell (px0/8, py0/8) = (tx*24, ty*24)!
        # Exact 64x64 @ 240 m window has 16-cell (128-px @ 30 m) margin on all 4 sides!
        ox240 = tx * (STRIDE // 8) - 16
        oy240 = ty * (STRIDE // 8) - 16
        s240 = self.sample_240_patch(ox240, oy240, 64, 64)

        # Center coordinate in meters to look up local rock family
        cx_m = (tx * STRIDE + TILE * 0.5) * 30.0
        cy_m = (ty * STRIDE + TILE * 0.5) * 30.0
        fam = self.family_at(cx_m, cy_m)

        # 1) Ultra-fast pure-physics 30 m mode (`stage_f/hybrid_hydro.py` v4)
        if self.mode_30m in ("sota_physics", "physics_only"):
            t0 = time.perf_counter()
            h_phys, _, _ = HH.compute_physics_prior_res_30(
                s240, family=fam, world_origin_240=(ox240, oy240), seed=self.seed,
                return_full=True, world_rivers=(self._packed_rivers if len(self._packed_rivers) > 0 else None),
                river_depth_mult=self.river_depth_mult, prior_mode="v4",
            )
            self.stats["phys_30_ms"].append((time.perf_counter() - t0) * 1000.0)
            h30 = h_phys.astype(np.float32)
            # Keep strictly open ocean glassy flat
            h_ref_c = L30.up240_np(s240.astype(np.float64))[128:384, 128:384]
            h30 = np.where(h_ref_c <= -2.0, np.minimum(h30, -0.5), h30).astype(np.float32)
            self.cache_30_raw.put(key, h30)
            return h30

        # 2) Neural 30 m Synthesis (`unified_ane` 1-step 20ms ANE, `unified_neural` 16-step teacher, `hybrid_neural`, or 11-ch ANE/PyTorch)
        self._ensure_lv30()
        if self.mode_30m == "unified_ane":
            m = self._lv30_ane.meta
        elif self.mode_30m == "hybrid_ane":
            m = self._hybrid30_ane.meta
        else:
            m = self._lv30_meta
        is_hybrid_11ch = bool(m.get("hybrid_hydro", False) or int(m.get("spatial_in", 8)) >= 11)
        is_mesa_10ch = bool(m.get("mesa_env", False) or (int(m.get("spatial_in", 8)) == 10 and not is_hybrid_11ch))
        need_physics_prior = is_hybrid_11ch or (self.mode_30m == "hybrid_neural")

        h_phys = None
        phys_res = None
        if need_physics_prior:
            t0 = time.perf_counter()
            if is_hybrid_11ch:
                # 11-ch lv30-hybrid ALWAYS runs fast v1 prior (world_rivers=None -> ~18 ms/tile matching training!);
                # explicit world river splines feed strictly through Ch 9 (river_sdf) + Ch 10 (hydro_told=1)!
                need_full = (self.hydro_mode_30m == "auto") and (len(self._packed_rivers) == 0)
                h_phys, phys_res, _ = HH.compute_physics_prior_res_30(
                    s240, family=fam, world_origin_240=(ox240, oy240), seed=self.seed,
                    return_full=need_full, world_rivers=None, prior_mode="v1",
                )
            else:
                # Physics prior WITHOUT river-bank lift halos; world rivers are carved strictly downward post-SDEdit!
                h_phys, phys_res, _ = HH.compute_physics_prior_res_30(
                    s240, family=fam, world_origin_240=(ox240, oy240), seed=self.seed,
                    return_full=True, world_rivers=None, prior_mode="v4",
                )
            self.stats["phys_30_ms"].append((time.perf_counter() - t0) * 1000.0)

        px0 = tx * STRIDE
        py0 = ty * STRIDE
        cx_w_sand = float(self.family_weights_at(cx_m, cy_m).get("sand_sea", 0.0))
        s240_64 = s240.astype(np.float64)
        rel240_5 = ndimage.maximum_filter(s240_64, size=5, mode="nearest") - ndimage.minimum_filter(s240_64, size=5, mode="nearest")
        # De-staircase 240 m DEM cell quantization strictly on < 2.0..4.5 m flat dry playas (never on sand seas!)
        w_pan240 = (1.0 - _smoothstep_np(rel240_5, 1.8, 4.5)) * (1.0 - cx_w_sand)
        if float(w_pan240.max()) > 1e-4:
            s240_pan = s240_64 * (1.0 - 0.62 * w_pan240) + ndimage.gaussian_filter(s240_64, 1.35, mode="nearest", truncate=3.0) * (0.62 * w_pan240)
        else:
            s240_pan = s240_64
        s_mean = float(s240_pan.mean())
        sk_pad = L30.up240_np(s240_pan - s_mean)
        hp_c = float(m.get("hp_cells", 8.0))
        bd_c = float(m.get("band_cells", 20.0))
        sf = float(m.get("s_floor", 0.2))
        a0, beta, y_scale = float(m["a0"]), float(m["beta"]), float(m["y_scale"])
        skel_div = float(m.get("skel_div", 500.0))
        hp_div = float(m.get("hp_div", 50.0))

        hp_pad = sk_pad - ndimage.gaussian_filter(sk_pad, hp_c, mode="mirror")
        s_raw2_30 = ndimage.gaussian_filter(hp_pad * hp_pad, bd_c, mode="mirror")
        s_pad = np.sqrt(np.maximum(s_raw2_30, sf * sf))
        # On procedural World960 `sand_sea` ergs (`sand_960 > 8 m`), set as-trained `blur_plane` (`Ch 6 = blur_s`) + dune scale
        # so `lv30` synthesizes sweeping 22-30 deg barchanoid/star dune ridges across the entire erg basin!
        proc_erg_amt = 0.0
        proc_erg_blur30 = None
        w_erg30_2d = None
        if self.world is not None and getattr(self.world, "sand_960", None) is not None and self.world.family_map is not None:
            sand_id = G2G.FAMILIES.index("sand_sea") if "sand_sea" in G2G.FAMILIES else -1
            H9, W9 = self.world.h960.shape
            dx9 = float(self.world.dx_m)
            fx9 = np.clip((px0 + np.arange(TILE, dtype=np.float64) + 0.5) * 30.0 / dx9 - 0.5, 0.0, W9 - 1.0)
            fy9 = np.clip((py0 + np.arange(TILE, dtype=np.float64) + 0.5) * 30.0 / dx9 - 0.5, 0.0, H9 - 1.0)
            cx9 = int(round(float(fx9.mean())))
            cy9 = int(round(float(fy9.mean())))
            if float(self.world.sand_960[max(0, cy9 - 4):min(H9, cy9 + 5), max(0, cx9 - 4):min(W9, cx9 + 5)].max()) > 8.0:
                YY9, XX9 = np.meshgrid(fy9, fx9, indexing="ij")
                sand_30 = ndimage.map_coordinates(self.world.sand_960.astype(np.float64), [YY9, XX9], order=1, mode="nearest")
                erg_m9 = ((self.world.family_map == sand_id) & (self.world.sea_mask < 0.15)).astype(np.float64)
                erg_w30 = ndimage.map_coordinates(ndimage.gaussian_filter(erg_m9, 1.0, mode="nearest"), [YY9, XX9], order=1, mode="nearest")
                w_erg30 = erg_w30 * _smoothstep_np(sand_30, 8.0, 20.0)
                if float(w_erg30.max()) > 1e-4:
                    w_erg30_2d = w_erg30.astype(np.float32)
                    s_pad = s_pad.copy()
                    s_pad[128:384, 128:384] = np.maximum(s_pad[128:384, 128:384], w_erg30 * (0.72 * sand_30))
                    proc_erg_amt = float(w_erg30.mean()) * 0.95
                    proc_erg_blur30 = (w_erg30 * 2.25).astype(np.float32)
        sl = slice(128, 384)
        sk_w = sk_pad[sl, sl]
        h_macro = sk_w + s_mean
        hp_w = np.clip(hp_pad[sl, sl] / hp_div, -30.0, 30.0).astype(np.float32)
        sc_w = a0 * (s_pad[sl, sl] ** beta)
        # Relax numerical 0.20 m s_floor strictly on dead-flat (< 0.55 deg) dry playas (never on sand_sea ergs!)
        gy30_m, gx30_m = np.gradient(ndimage.gaussian_filter(sk_pad, 8.0, mode="mirror"), 30.0)
        sl30_m_deg = np.degrees(np.arctan(np.hypot(gx30_m, gy30_m)))[sl, sl]
        t_playa30 = _smoothstep_np(0.55 - sl30_m_deg, 0.0, 0.25) * (1.0 - cx_w_sand)
        if w_erg30_2d is not None:
            t_playa30 = t_playa30 * (1.0 - w_erg30_2d)
        sf_dec30 = sf * (1.0 - t_playa30) + 0.092 * t_playa30
        s_dec30 = np.sqrt(np.maximum(s_raw2_30[sl, sl] * ((1.0 - 0.35 * t_playa30) ** 2), sf_dec30 * sf_dec30))
        sc_dec30 = np.where(t_playa30 > 1e-4, a0 * (s_dec30 ** beta), sc_w)
        lsc_w = np.clip(np.log(np.maximum(sc_w, 1e-6)) / 3.0, -4.0, 4.0).astype(np.float32)
        sk0_w = np.clip((sk_w - sk_w.mean()) / skel_div, -30.0, 30.0).astype(np.float32)
        if w_erg30_2d is not None:
            sk0_w = sk0_w * (1.0 - w_erg30_2d)
            hp_w = hp_w * (1.0 - 0.85 * w_erg30_2d)

        # Full-grid 64x64 -> 512x512 align_corners=False bilinear drainage & water/coast mask cropped to [128:384]
        if self.world_store is not None and self.world_store.use_world_drainage:
            area240 = self.world_store.area240_m2_patch(ox240, oy240, s240_64)
        else:
            area240 = L30.area240_m2(s240_64)
        log_a = np.log10(np.maximum(area240, 1.0))
        # Suppress Priority-Flood straight-line tie-breaking channel scars across < 0.38 deg flat dry playas;
        # only exempt >= 5 km^2 trunk rivers when 1.2 km (5x5 @ 240 m) relief >= 3.5..7.5 m (never on < 2.5 m closed salt pans!)
        gy240, gx240 = np.gradient(ndimage.gaussian_filter(s240_64, 1.0, mode="mirror"), 240.0)
        sl240_deg = np.degrees(np.arctan(np.hypot(gx240, gy240)))
        trunk_incised = _smoothstep_np(log_a, 6.4, 7.0) * _smoothstep_np(rel240_5, 3.5, 7.5)
        t_flat240 = _smoothstep_np(0.38 - sl240_deg, 0.0, 0.22) * (1.0 - trunk_incised)
        if float(t_flat240.max()) > 1e-4:
            log_a = log_a * (1.0 - t_flat240) + math.log10(240.0 * 240.0) * t_flat240
        dr_w = np.clip(_interp64_to_256_center(log_a) / 10.0, 0.0, 2.0).astype(np.float32)
        if w_erg30_2d is not None:
            # Dry eolian sand seas infiltrate mountain runoff beneath thick sand sheets instead of flattening into floodplains!
            dr_min30 = float(math.log10(240.0 * 240.0) / 10.0)
            dr_w = (dr_w * (1.0 - w_erg30_2d) + dr_min30 * w_erg30_2d).astype(np.float32)

        # Water/coast mask matching lv30_inputs.water_coast_mask_t (Ch 6 = blur_plane = 0.0, Ch 7 = wat_w!).
        # On a world store with land7.npy, never treat below-sea-level dry basins (Death Valley, Mars) as ocean,
        # and include verified flat inland lakes (e.g. Crater Lake) so shore & water stay glassy flat.
        if self.world_store is not None:
            sea240 = self.world_store.sea_mask_240(ox240, oy240, 64, 64, s240_64)
            lake240, _ = self.world_store.inland_lake_240(ox240, oy240, 64, 64)
            water240 = np.maximum(sea240, lake240)
        else:
            water240 = (s240_64 <= 0.5).astype(np.float64)
        w240 = ndimage.gaussian_filter(water240, 1.0, mode="mirror")
        wat_w = np.clip(_interp64_to_256_center(w240), 0.0, 1.0).astype(np.float32)
        ones_w = np.ones((TILE, TILE), dtype=np.float32)
        zeros_w = np.zeros((TILE, TILE), dtype=np.float32)

        fam_list = m.get("families", L30.FAMILIES)
        fweights = self.family_weights_at(cx_m, cy_m)
        amt_v = self.lv30_amount
        if amt_v is not None:
            a_val, a_told = float(np.clip(amt_v, -2.5, 2.5)), 1.0
        elif proc_erg_amt > 0.02:
            a_val, a_told = float(np.clip(proc_erg_amt, -2.5, 2.5)), float(min(1.0, proc_erg_amt / 0.5))
        elif self.use_biome_lv30_amount:
            a_val, a_told = self._eval_biome_amount(fweights, BIOME_LV30_AMOUNT, self._earth_weight_at(cx_m, cy_m))
        else:
            a_val, a_told = 0.0, 0.0
        cv = L30.build_cond_vec_np(
            amount=0.0, amount_told=False,
            fam_idx=-1, family_keep=False,
            is_lidar=1.0, lidar_keep=True,
        )
        if a_told > 0.0:
            cv[0] = float(np.clip(a_val, -2.5, 2.5))
            cv[1] = float(a_told)
        self._fill_family_cv(cv, fam_list, fweights)
        z30 = _world_randn_jit(px0, py0, TILE, TILE, np.uint64(self.seed * 1000033 + 30))

        # Build exact 10-ch mesa-envelope planes (Ch 8 = cap_delta, Ch 9 = floor_delta, zero-oracle 3x3 s240 envelope)
        cap_w, flr_w = None, None
        if is_mesa_10ch:
            cap_w, flr_w = L30.morph_envelope_np(s240_64 - s_mean, sk_w, hp_div=hp_div)

        # Build exact 11-ch hybrid planes (Ch 8 = phys_norm clamped [-6,6], Ch 9 = river_sdf, Ch 10 = hydro_told)
        if is_hybrid_11ch:
            phys_norm = np.clip(phys_res / np.maximum(sc_w * y_scale, 1e-4), -6.0, 6.0).astype(np.float32)
            if self.hydro_mode_30m == "none":
                riv_sdf = zeros_w
                htold_w = zeros_w
            elif len(self._packed_rivers) > 0:
                riv_sdf, _ = HH.rasterize_world_rivers_for_tile(px0 * 30.0, py0 * 30.0, 30.0, (TILE, TILE), self._packed_rivers)
                htold_w = ones_w
            else:
                riv_sdf = HH.extract_river_sdf_from_dem(h_phys, acc_thresh=110.0, width_px=2.0)
                htold_w = ones_w

        blur30_w = proc_erg_blur30 if proc_erg_blur30 is not None else zeros_w
        t1 = time.perf_counter()
        if self.mode_30m == "unified_ane":
            # 1-step 100% Core ML ANE lv30 (8-ch or 10-ch mesa_env `~19-24 ms/tile`) + strictly downward zero-halo river carving!
            planes = [z30 * self._lv30_ane.sigma, sk0_w, hp_w, lsc_w, dr_w, ones_w, blur30_w, wat_w]
            if is_mesa_10ch:
                planes.extend([cap_w, flr_w])
            x_raw = np.stack(planes, axis=0)[None]
            y_pred = self._lv30_ane.predict(x_raw, cv[None])
            self.stats["ane_30_ms"].append(self._lv30_ane.last_ms)
            h30_raw = h_macro + y_pred * (sc_dec30 * y_scale)
            h30_raw = self._fuse_selective_60m_30(h30_raw, h_macro, sk_pad, s_mean, px0, py0, wat_w=wat_w)
            h30_raw = self._apply_downward_river_carve(h30_raw, h_macro, s_pad[sl, sl], px0, py0)
            h30 = h30_raw.astype(np.float32)
        elif self.mode_30m == "hybrid_ane":
            # Direct 1-step Core ML ANE execution (supports 11-ch lv30-hybrid, 10-ch lv30-mesa & 8-ch lv30 exports!)
            planes = [z30 * self._hybrid30_ane.sigma, sk0_w, hp_w, lsc_w, dr_w, ones_w, zeros_w, wat_w]
            if is_mesa_10ch:
                planes.extend([cap_w, flr_w])
            elif is_hybrid_11ch:
                planes.extend([phys_norm, riv_sdf, htold_w])
            x_raw = np.stack(planes, axis=0)[None]
            y_pred = self._hybrid30_ane.predict(x_raw, cv[None])
            self.stats["ane_30_ms"].append(self._hybrid30_ane.last_ms)
            h30_raw = h_macro + y_pred * (sc_w * y_scale)
            h30_raw = self._fuse_selective_60m_30(h30_raw, h_macro, sk_pad, s_mean, px0, py0, wat_w=wat_w)
            if not is_hybrid_11ch:
                h30_raw = self._apply_downward_river_carve(h30_raw, h_macro, s_pad[sl, sl], px0, py0)
            h30 = h30_raw.astype(np.float32)
        elif is_hybrid_11ch:
            # Direct PyTorch 11-ch lv30-hybrid execution (1-step distilled student OR multi-step Karras Heun teacher!)
            import torch
            csp = np.stack([
                sk0_w, hp_w, lsc_w, dr_w, ones_w, zeros_w, wat_w,
                phys_norm, riv_sdf, htold_w,
            ], axis=0).astype(np.float32)
            csp_t = torch.from_numpy(csp)[None].to(self.dev)
            cv_t = torch.from_numpy(cv)[None].to(self.dev)
            z_t = torch.from_numpy(z30)[None, None].to(self.dev)
            with torch.no_grad():
                if bool(m.get("distilled", False)) or self.lv30_steps <= 1:
                    smax = torch.full((1,), LN.SMAX, device=self.dev)
                    y_t = LN.denoise(self._lv30_net, z_t * LN.SMAX, smax, csp_t, cv_t).float()
                    if int(m.get("student_steps", 1)) >= 2 and self.lv30_steps >= 2:
                        ms = float(m.get("mid_sigma", 1.8))
                        z2 = _world_randn_jit(px0, py0, TILE, TILE, np.uint64(self.seed * 1000033 + 100033))
                        z2_t = torch.from_numpy(z2)[None, None].to(self.dev)
                        y_t = LN.denoise(self._lv30_net, y_t + z2_t * ms, torch.full((1,), ms, device=self.dev), csp_t, cv_t).float()
                    y_pred = y_t[0, 0].cpu().numpy()
                else:
                    y_pred = LN.sample(
                        self._lv30_net, csp_t, cv_t, steps=self.lv30_steps, seed=self.seed,
                        noise=z_t, guide=self.lv30_guide, guide_net=self._lv30_guide_net, amp=False,
                    )[0, 0].cpu().numpy()
            h30_raw = self._fuse_selective_60m_30(h_macro + y_pred * (sc_w * y_scale), h_macro, sk_pad, s_mean, px0, py0, wat_w=wat_w)
            h30 = h30_raw.astype(np.float32)
        elif self.mode_30m == "unified_neural" or is_mesa_10ch:
            # Direct PyTorch 8-ch or 10-ch lv30-mesa (Karras Heun teacher OR 1-step distilled student)
            # paired with strictly monotonic downward, zero-halo river-spline carving!
            import torch
            csp_list = [sk0_w, hp_w, lsc_w, dr_w, ones_w, zeros_w, wat_w]
            if is_mesa_10ch:
                csp_list.extend([cap_w, flr_w])
            csp = np.stack(csp_list, axis=0).astype(np.float32)
            csp_t = torch.from_numpy(csp)[None].to(self.dev)
            cv_t = torch.from_numpy(cv)[None].to(self.dev)
            z_t = torch.from_numpy(z30)[None, None].to(self.dev)
            with torch.no_grad():
                if bool(m.get("distilled", False)) or self.lv30_steps <= 1:
                    smax = torch.full((1,), LN.SMAX, device=self.dev)
                    y_pred = LN.denoise(self._lv30_net, z_t * LN.SMAX, smax, csp_t, cv_t).float()[0, 0].cpu().numpy()
                else:
                    eff_guide = self.lv30_guide if self._lv30_guide_net is not None else 1.0
                    y_pred = LN.sample(
                        self._lv30_net, csp_t, cv_t, steps=self.lv30_steps, seed=self.seed,
                        noise=z_t, guide=eff_guide, guide_net=self._lv30_guide_net, amp=False,
                    )[0, 0].cpu().numpy()
            h30_raw = h_macro + y_pred * (sc_w * y_scale)
            h30_raw = self._fuse_selective_60m_30(h30_raw, h_macro, sk_pad, s_mean, px0, py0, wat_w=wat_w)
            h30_raw = self._apply_downward_river_carve(h30_raw, h_macro, s_pad[sl, sl], px0, py0)
            h30 = h30_raw.astype(np.float32)
        else:
            # Fast Physics-Anchored SDEdit Diffusion on 8-ch lv30_teacher16 (MPS/CPU)
            # + strictly monotonic downward river-spline valley carving (zero +lift bank halos!)
            import torch
            csp = np.stack([sk0_w, hp_w, lsc_w, dr_w, ones_w, zeros_w, wat_w], axis=0).astype(np.float32)
            y_phys = np.clip(phys_res / np.maximum(sc_w * y_scale, 1e-4), -12.0, 12.0).astype(np.float32)
            csp_t = torch.from_numpy(csp)[None].to(self.dev)
            cv_t = torch.from_numpy(cv)[None].to(self.dev)
            z_t = torch.from_numpy(z30)[None, None].to(self.dev)
            yp_t = torch.from_numpy(y_phys)[None, None].to(self.dev)

            s_hi = float(self.sdedit_sigma)
            s_lo = 0.002
            n_st = int(self.sdedit_steps)
            ts = (s_hi ** (1.0 / 7.0) + torch.arange(n_st, dtype=torch.float32) / max(n_st - 1, 1) * (s_lo ** (1.0 / 7.0) - s_hi ** (1.0 / 7.0))) ** 7
            ts = torch.cat([ts, torch.zeros(1)]).to(self.dev)

            with torch.no_grad():
                x = yp_t + z_t * ts[0]
                for i in range(n_st):
                    t_cur, t_nxt = ts[i], ts[i + 1]
                    d1 = (x - LN.denoise(self._lv30_net, x, t_cur.expand(1), csp_t, cv_t)) / t_cur
                    xn = x + (t_nxt - t_cur) * d1
                    if t_nxt > 0:
                        d2 = (xn - LN.denoise(self._lv30_net, xn, t_nxt.expand(1), csp_t, cv_t)) / t_nxt
                        xn = x + (t_nxt - t_cur) * 0.5 * (d1 + d2)
                    x = xn
                y_pred = x[0, 0].cpu().numpy()

            h30_raw = h_macro + y_pred * (sc_w * y_scale)
            h30_raw = self._fuse_selective_60m_30(h30_raw, h_macro, sk_pad, s_mean, px0, py0, wat_w=wat_w)
            h30_raw = self._apply_downward_river_carve(h30_raw, h_macro, s_pad[sl, sl], px0, py0)
            h30 = h30_raw.astype(np.float32)

        # Keep strictly open ocean & flat inland lakes glassy flat (never clamp dry below-sea-level basins)
        if self.world_store is not None:
            slvl30 = self.world_store.sea_level_grid(px0 * 30.0, py0 * 30.0, 30.0, TILE, TILE)
            sea_g = self.world_store.is_sea_grid(px0 * 30.0, py0 * 30.0, 30.0, TILE, TILE, h_m=h_macro)
            if sea_g.any():
                h30 = np.where(sea_g & (h_macro <= slvl30 - 2.0), np.minimum(h30, slvl30 - 0.5), h30).astype(np.float32)
            h30 = self._apply_inland_lake_level(h30, px0 * 30.0, py0 * 30.0, 30.0)
        else:
            h30 = np.where(h_macro <= -2.0, np.minimum(h30, -0.5), h30).astype(np.float32)
        dt_nn = (time.perf_counter() - t1) * 1000.0
        self.stats["neural_30_ms"].append(dt_nn)
        self.cache_30_raw.put(key, h30)
        return h30

    def _get_30_tile(self, tx: int, ty: int) -> np.ndarray:
        """Compute & cache a seamless 256x256 @ 30 m tile covering pixels `[tx*192 .. tx*192+256)`.
        On sedimentary canyon/mesa landforms with local relief > 75 m, applies tile-seamless
        halo-padded (28 px = 840 m) strata bench-and-cliff physics (`stage_f/strata_physics.py`).
        Non-sedimentary biomes and low-relief plateaus bypass in O(1) directly to `_get_30_raw_tile`."""
        key = (int(tx), int(ty))
        hit = self.cache_30.get(key)
        if hit is not None:
            return hit
        eng = self._ensure_strata_eng()
        if eng is None:
            return self._get_30_raw_tile(tx, ty)
        px0, py0 = int(tx) * STRIDE, int(ty) * STRIDE
        sp_mod = sys.modules.get("stage_f.strata_physics", SP)
        halo = int(sp_mod.HALO_30M)
        if not eng.has_sedimentary_in_box((px0 - halo) * 30.0, (py0 - halo) * 30.0, 30.0, TILE + 2 * halo, TILE + 2 * halo):
            return self._get_30_raw_tile(tx, ty)
        raw_pad = self._stitch_tiles(self._get_30_raw_tile, px0 - halo, py0 - halo, TILE + 2 * halo, TILE + 2 * halo)
        t0 = time.perf_counter()
        out_pad = eng.apply_30m_padded(raw_pad, px0 - halo, py0 - halo)
        dt_s30 = (time.perf_counter() - t0) * 1000.0
        raw_tile = self._get_30_raw_tile(tx, ty)
        if out_pad is raw_pad:
            h30 = raw_tile
        else:
            # Add exact tile-invariant PDE delta `F(S) - S` onto raw_tile so tent-stitching gives exact `F(S)`
            # where active AND bit-identical `raw_tile` (`0.000000 m` diff, zero double-feathering) where inactive!
            delta = out_pad[halo:-halo, halo:-halo] - raw_pad[halo:-halo, halo:-halo]
            h30 = (raw_tile + delta).astype(np.float32)
            # Preserve strictly downward world/artist river gorges through caprock mesas (`max_lift <= 0.0 m`)!
            if len(self._packed_rivers) > 0 and self.river_depth_mult > 0.0:
                s240_r = self.sample_240_patch(tx * (STRIDE // 8) - 16, ty * (STRIDE // 8) - 16, 64, 64).astype(np.float64)
                s_mean_r = float(s240_r.mean())
                sk_pad_r = L30.up240_np(s240_r - s_mean_r)
                hp_pad_r = sk_pad_r - ndimage.gaussian_filter(sk_pad_r, 8.0, mode="mirror")
                s_loc_r = np.sqrt(np.maximum(ndimage.gaussian_filter(hp_pad_r * hp_pad_r, 20.0, mode="mirror"), 0.04))[128:384, 128:384]
                h_mac_r = sk_pad_r[128:384, 128:384] + s_mean_r
                h30 = self._apply_downward_river_carve(h30, h_mac_r, s_loc_r, px0, py0).astype(np.float32)
            if self.world_store is not None:
                slvl30 = self.world_store.sea_level_grid(px0 * 30.0, py0 * 30.0, 30.0, TILE, TILE)
                sea_g = self.world_store.is_sea_grid(px0 * 30.0, py0 * 30.0, 30.0, TILE, TILE, h_m=raw_tile)
                if sea_g.any():
                    h30 = np.where(sea_g & (raw_tile <= slvl30 - 2.0), np.minimum(h30, slvl30 - 0.5), h30).astype(np.float32)
                h30 = self._apply_inland_lake_level(h30, px0 * 30.0, py0 * 30.0, 30.0)
            else:
                h30 = np.where(raw_tile <= -1.5, np.minimum(h30, -0.5), h30).astype(np.float32)
        self.stats["strata_30_ms"].append(dt_s30)
        self.cache_30.put(key, h30)
        return h30

    def sample_30_patch(self, ix0: int, iy0: int, w: int, h: int) -> np.ndarray:
        return self._with_refined(30.0, self._get_30_tile, ix0, iy0, w, h)

    # ---- Refined levels: ground a process model has changed, kept by world position ----

    def set_refined(self, scale_m: float, H: np.ndarray, ox_m: float, oy_m: float,
                    log10_area_m2: np.ndarray | None = None) -> None:
        """Store a refined level. Every later read of that level returns it where it covers the request.

        (ox_m, oy_m) is the south-west corner and must lie on the level's lattice. `log10_area_m2` (30 m level only)
        is the upstream area of each cell with the area entering from outside the grid included.
        """
        key = min(self._REFINED_SCALES, key=lambda v: abs(v - float(scale_m)))
        ix0, iy0 = ox_m / key, oy_m / key
        if abs(ix0 - round(ix0)) > 1e-6 or abs(iy0 - round(iy0)) > 1e-6:
            raise ValueError(f"refined {key} m level is off its lattice at ({ox_m}, {oy_m})")
        self.refined[key] = {
            "H": np.ascontiguousarray(H, dtype=np.float32), "ix0": int(round(ix0)), "iy0": int(round(iy0)),
            "log_area": None if log10_area_m2 is None else np.ascontiguousarray(log10_area_m2, dtype=np.float32),
        }
        finer = {
            30.0: (self.cache_75_raw, self.cache_75, self.cache_walk2_raw, self.cache_walk2, self.cache_walk05_raw, self.cache_walk05),
            7.5: (self.cache_walk2_raw, self.cache_walk2, self.cache_walk05_raw, self.cache_walk05),
            1.875: (self.cache_walk05_raw, self.cache_walk05),
            0.46875: (),
        }[key]
        for cache in finer:
            cache.clear()

    _REFINED_SCALES = (30.0, 7.5, 1.875, 0.46875)

    def set_beds_supply(self, supply) -> None:
        """Set or clear the function that fills the beds channel under as_trained_inputs; finer tiles are redrawn."""
        self.beds_supply = supply
        for cache in (self.cache_75_raw, self.cache_75, self.cache_walk2_raw, self.cache_walk2, self.cache_walk05_raw, self.cache_walk05):
            cache.clear()

    def _refined_window(self, scale_m: float, field: str, ix0: int, iy0: int, w: int, h: int):
        """(values, row slice, column slice) of a refined level inside a requested box, or None."""
        r = self.refined.get(scale_m)
        if r is None or r[field] is None:
            return None
        a = r[field]
        x_a, x_b = max(ix0, r["ix0"]), min(ix0 + w, r["ix0"] + a.shape[1])
        y_a, y_b = max(iy0, r["iy0"]), min(iy0 + h, r["iy0"] + a.shape[0])
        if x_b <= x_a or y_b <= y_a:
            return None
        return (a[y_a - r["iy0"]:y_b - r["iy0"], x_a - r["ix0"]:x_b - r["ix0"]],
                slice(y_a - iy0, y_b - iy0), slice(x_a - ix0, x_b - ix0))

    def _with_refined(self, scale_m: float, get_tile_fn, ix0: int, iy0: int, w: int, h: int) -> np.ndarray:
        hit = self._refined_window(scale_m, "H", ix0, iy0, w, h)
        if hit is not None and hit[0].shape == (h, w):
            return hit[0].copy()
        out = self._stitch_tiles(get_tile_fn, ix0, iy0, w, h)
        if hit is not None:
            out[hit[1], hit[2]] = hit[0]
        return out

    # ---- Stage 4: 7.5 m 100% Apple Neural Engine Core ML Tile (~47 ms/tile!) ----

    def _get_75_raw_tile(self, tx: int, ty: int) -> np.ndarray:
        key = (int(tx), int(ty))
        hit = self.cache_75_raw.get(key)
        if hit is not None:
            return hit

        self._ensure_lv75()
        m = self._lv75_ane.meta
        # 256x256 @ 7.5 m tile starts at pixel (tx*192, ty*192) -> 30 m cell (tx*48, ty*48)!
        # 128x128 @ 30 m coarse patch has 32-cell (128-px @ 7.5 m) real padding on all 4 sides:
        # exceeds 4*BAND_CELLS=96 px (zero mirror-border bleed in `sc` across tile overlaps!) AND gives 3.84 km D8 area!
        pad30 = 32
        pad75 = pad30 * 4
        ox30 = tx * (STRIDE // 4) - pad30
        oy30 = ty * (STRIDE // 4) - pad30
        c30 = self.sample_30_patch(ox30, oy30, 64 + 2 * pad30, 64 + 2 * pad30).astype(np.float64)

        cx_m = (tx * STRIDE + TILE * 0.5) * 7.5
        cy_m = (ty * STRIDE + TILE * 0.5) * 7.5
        fam = self.family_at(cx_m, cy_m)

        c_mean = float(c30.mean())
        cop_pad = LI.up30_pad(c30 - c_mean)
        hp_c = float(m.get("hp_cells", 8.0))
        bd_c = float(m.get("band_cells", 24.0))
        sf = float(m.get("s_floor", 0.05))
        a0, beta, y_scale = float(m["a0"]), float(m["beta"]), float(m["y_scale"])
        skel_div = float(m.get("skel_div", 200.0))
        hp_div = float(m.get("hp_div", 20.0))

        hp_pad = cop_pad - ndimage.gaussian_filter(cop_pad, hp_c, mode="mirror")
        s_raw2_75 = ndimage.gaussian_filter(hp_pad * hp_pad, bd_c, mode="mirror")
        s_pad = np.sqrt(np.maximum(s_raw2_75, sf * sf))
        sl = slice(pad75, pad75 + TILE)
        cop7 = cop_pad[sl, sl]
        cop0 = np.clip((cop7 - cop7.mean()) / skel_div, -30.0, 30.0)
        cop_hp = np.clip(hp_pad[sl, sl] / hp_div, -30.0, 30.0)
        sc = a0 * (s_pad[sl, sl] ** beta)
        # Relax numerical 0.05 m s_floor & damp step-edge roughness on dead-flat (< 0.55 deg) dry evaporite playas,
        # plus polish < 23 deg wind-swept eolian sand flanks at 7.5 m while keeping >= 26 deg slipfaces 100% crisp!
        gy75_m, gx75_m = np.gradient(ndimage.gaussian_filter(cop_pad, 16.0, mode="mirror"), 7.5)
        sl75_m_deg = np.degrees(np.arctan(np.hypot(gx75_m, gy75_m)))[sl, sl]
        w_sand75_any = float(self.family_weights_at(cx_m, cy_m).get("sand_sea", 0.0))
        t_playa75 = _smoothstep_np(0.55 - sl75_m_deg, 0.0, 0.25) * (1.0 - w_sand75_any)
        sf_dec75 = sf * (1.0 - t_playa75) + 0.030 * t_playa75
        s_dec75 = np.sqrt(np.maximum(s_raw2_75[sl, sl] * ((1.0 - 0.40 * t_playa75) ** 2), sf_dec75 * sf_dec75))
        sc_dec75 = np.where(t_playa75 > 1e-4, a0 * (s_dec75 ** beta), sc)
        lsc = np.clip(np.log(np.maximum(sc, 1e-6)) / 3.0, -4.0, 4.0)

        # Fast Numba Priority-Flood D8 drainage on 128x128 @ 30m (area_m2 = acc * 900 m^2),
        # suppressing Priority-Flood straight-line tie-breaking scars across < 0.38 deg quantized flats BEFORE
        # fusing verified world-aligned macro 240 m trunk rivers onto valley thalwegs.
        area_hit = self._refined_window(30.0, "log_area", ox30, oy30, c30.shape[1], c30.shape[0]) if self.as_trained_inputs else None
        c30_c = np.ascontiguousarray(c30, dtype=np.float64)
        _, acc30 = HH.pf_d8_acc_jit(c30_c)
        log_a = np.log10(np.maximum(acc30 * 900.0, 900.0))
        gy_c30, gx_c30 = np.gradient(ndimage.gaussian_filter(c30_c, 6.0, mode="nearest", truncate=3.0), 30.0)
        sl_c30_deg = np.degrees(np.arctan(np.hypot(gx_c30, gy_c30)))
        t_flat30 = _smoothstep_np(0.55 - sl_c30_deg, 0.0, 0.25)
        if float(t_flat30.max()) > 1e-4:
            log_a = log_a * (1.0 - t_flat30) + math.log10(900.0) * t_flat30
        if area_hit is None and self.world_store is not None and self.world_store.use_world_drainage:
            H30, W30 = c30_c.shape
            bx0, bz0 = (ox30 // 8) - 2, (oy30 // 8) - 2
            nw = ((ox30 + W30 - 1) // 8) - bx0 + 3
            nh = ((oy30 + H30 - 1) // 8) - bz0 + 3
            s240_tr = self.world_store.sample_240(bx0, bz0, nw, nh)
            a240_tr = self.world_store.area240_m2_patch(bx0, bz0, s240_tr)
            if float(a240_tr.max()) > 5.0e6:
                s240_tr_64 = s240_tr.astype(np.float64)
                rel240_tr = ndimage.maximum_filter(s240_tr_64, size=5, mode="nearest") - ndimage.minimum_filter(s240_tr_64, size=5, mode="nearest")
                a_cor = ndimage.maximum_filter(a240_tr, size=3, mode="nearest")
                z_cor = ndimage.minimum_filter(s240_tr_64, size=3, mode="nearest")
                log_cor = np.log10(np.maximum(a_cor, 900.0))
                # Gate macro 240 m trunk drainage off < 3.5 m flat playas/lakebeds so closed salt pans never get L-shaped PF threads!
                tr_w240 = np.clip((log_cor - 6.7) / 0.7, 0.0, 1.0) * _smoothstep_np(rel240_tr, 3.5, 7.5)
                gx = (ox30 + np.arange(W30, dtype=np.float64) + 0.5) / 8.0 - bx0 - 0.5
                gz = (oy30 + np.arange(H30, dtype=np.float64) + 0.5) / 8.0 - bz0 - 0.5
                ZZ, XX = np.meshgrid(gz, gx, indexing="ij")
                log_tr = ndimage.map_coordinates(log_cor, [ZZ, XX], order=1, mode="nearest")
                tr_w = np.clip(ndimage.map_coordinates(tr_w240, [ZZ, XX], order=1, mode="nearest"), 0.0, 1.0)
                z_tr = ndimage.map_coordinates(z_cor, [ZZ, XX], order=1, mode="nearest")
                # Confine trunk area strictly to the 30 m valley thalweg AND near the 240 m river floor elevation
                h_min30 = ndimage.minimum_filter(c30_c, size=9, mode="nearest")
                w_val = np.exp(-np.maximum(c30_c - h_min30, 0.0) / 3.5)
                w_elev = np.exp(-np.maximum(c30_c - z_tr - 15.0, 0.0) / 10.0)
                eff = tr_w * w_val * w_elev
                log_a = log_a + eff * np.maximum(log_tr - log_a, 0.0)
        if self.as_trained_inputs:
            # Training took the area from the whole data tile, not from a truncated patch (level_data.py), and
            # upsampled it on cell centres (level_inputs.gpu_planes).
            if area_hit is not None:
                log_a[area_hit[1], area_hit[2]] = area_hit[0]
            dr = np.clip(_bilinear_up4_centres(log_a[pad30:pad30 + 64, pad30:pad30 + 64]) / 10.0, 0.0, 2.0)
        else:
            dr = np.clip(ndimage.zoom(log_a[pad30:pad30 + 64, pad30:pad30 + 64], 4.0, order=1) / 10.0, 0.0, 2.0)

        ones = np.ones((TILE, TILE), dtype=np.float32)
        px0, py0 = tx * STRIDE, ty * STRIDE
        z75 = _world_randn_jit(px0, py0, TILE, TILE, np.uint64(self.seed * 1000037 + 75))

        # Live Unified 3D Subsurface Crust `beds` channel (locks 7.5 m ANE cliffs to exact 3D rock beds!)
        supplied = self.beds_supply(7.5, cop7 + c_mean, px0 * 7.5, py0 * 7.5) if (
            self.as_trained_inputs and self.beds_supply is not None) else None
        if supplied is not None:
            beds75 = np.asarray(supplied, dtype=np.float32)
            beds_told = np.ones((TILE, TILE), dtype=np.float32)   # training told the net 1 whenever the channel was kept
        elif self.use_crust_beds and self.as_trained_inputs:
            beds75 = np.zeros((TILE, TILE), dtype=np.float32)
            beds_told = np.zeros((TILE, TILE), dtype=np.float32)
            store = self._ensure_strata_store()
            if store is not None and hasattr(store, "sample_strata_beds"):
                # World-coordinate continuous Earth x bedded-rock x 1.2 km s240 relief (> 120 m) envelope
                # guarantees 0.000000 m leak on low-relief Arches, crystalline/volcanic sites, and Mars even pre-merge!
                ox_w, oz_w = px0 * 7.5, py0 * 7.5
                vz_b = np.clip((oz_w + (np.arange(TILE, dtype=np.float64) + 0.5) * 7.5) / store.cell7_m - 0.5 - store.orig_z, 0.0, store.H7 - 1.0)
                vx_b = np.clip((ox_w + (np.arange(TILE, dtype=np.float64) + 0.5) * 7.5) / store.cell7_m - 0.5 - store.orig_x, 0.0, store.W7 - 1.0)
                z0_b = np.minimum(np.floor(vz_b).astype(np.int64), store.H7 - 2)
                x0_b = np.minimum(np.floor(vx_b).astype(np.int64), store.W7 - 2)
                cza, czb = int(z0_b.min()), int(z0_b.max()) + 2
                cxa, cxb = int(x0_b.min()), int(x0_b.max()) + 2
                rk_s = np.rint(store.geo_cells[0, cza:czb, cxa:cxb]).astype(np.int64)
                sed_ids = [store.rocks.index(nm) for nm in ("limestone", "sandstone", "shale") if nm in store.rocks]
                bed_ok = (store.soft_dem_u8[cza:czb, cxa:cxb] == 0) & np.isin(rk_s, sed_ids)
                if bed_ok.any():
                    gx0_b = int(math.floor(ox_w / 240.0)) - 6
                    gz0_b = int(math.floor(oz_w / 240.0)) - 6
                    gx1_b = int(math.floor((ox_w + TILE * 7.5) / 240.0)) + 7
                    gz1_b = int(math.floor((oz_w + TILE * 7.5) / 240.0)) + 7
                    s240_b = store.sample_240(gx0_b, gz0_b, gx1_b - gx0_b, gz1_b - gz0_b).astype(np.float64)
                    rel240_b = ndimage.maximum_filter(s240_b, size=5, mode="nearest") - ndimage.minimum_filter(s240_b, size=5, mode="nearest")
                    w_rel_b = _smoothstep_np(rel240_b, 120.0, 200.0)
                    if float(w_rel_b[4:-4, 4:-4].max()) > 1e-4:
                        raw_b = store.sample_strata_beds(7.5, cop7 + c_mean, ox_w, oz_w, bed_dz=15.0)
                        if raw_b is not None:
                            fz_b = (vz_b - z0_b)[:, None]
                            fx_b = (vx_b - x0_b)[None, :]
                            lz_b, lx_b = z0_b - cza, x0_b - cxa
                            bg = bed_ok.astype(np.float64)
                            w_geo_b = (
                                (1.0 - fz_b) * ((1.0 - fx_b) * bg[np.ix_(lz_b, lx_b)] + fx_b * bg[np.ix_(lz_b, lx_b + 1)])
                                + fz_b * ((1.0 - fx_b) * bg[np.ix_(lz_b + 1, lx_b)] + fx_b * bg[np.ix_(lz_b + 1, lx_b + 1)])
                            )
                            ux_b = (ox_w + (np.arange(TILE, dtype=np.float64) + 0.5) * 7.5) / 240.0 - gx0_b - 0.5
                            uz_b = (oz_w + (np.arange(TILE, dtype=np.float64) + 0.5) * 7.5) / 240.0 - gz0_b - 0.5
                            zz_b, xx_b = np.meshgrid(uz_b, ux_b, indexing="ij")
                            g_rel_b = ndimage.map_coordinates(w_rel_b, [zz_b, xx_b], order=1, mode="nearest")
                            env_b = _smoothstep_np(w_geo_b, 0.15, 0.75) * g_rel_b
                            b_eff = np.asarray(raw_b, dtype=np.float64) * env_b
                            b_max = float(b_eff.max())
                            if b_max > 0.08:
                                bt_ramp = float(_smoothstep_np(b_max, 0.08, 0.24))
                                beds75 = np.clip(b_eff * bt_ramp, 0.0, 1.0).astype(np.float32)
                                beds_told = np.clip(env_b * bt_ramp, 0.0, 1.0).astype(np.float32)
        elif self.use_crust_beds and not self.as_trained_inputs:
            beds75 = HH.sample_crust_beds(cop7 + c_mean, px0 * 7.5, py0 * 7.5, 7.5, family=fam, seed=self.seed)
            b_flag = 1.0 if float(beds75.max()) > 0.12 else 0.0
            beds_told = np.full((TILE, TILE), b_flag, dtype=np.float32)
            if b_flag == 0.0:
                beds75 = np.zeros((TILE, TILE), dtype=np.float32)
        else:
            beds75 = np.zeros((TILE, TILE), dtype=np.float32)
            beds_told = np.zeros((TILE, TILE), dtype=np.float32)

        x_raw = np.stack([
            z75 * self._lv75_ane.sigma,
            cop0, cop_hp, lsc, dr, ones, beds75, beds_told,
        ], axis=0)[None]

        fweights_75 = self.family_weights_at(cx_m, cy_m)
        cv = np.zeros(int(m["cond_dim"]), dtype=np.float32)
        if self.use_biome_fine_amount:
            a75_val, a75_told = self._eval_biome_amount(fweights_75, BIOME_LV75_AMOUNT, 1.0)
            if a75_told > 0.0:
                cv[0] = a75_val
                cv[1] = a75_told
        self._fill_family_cv(cv, self._lv75_ane.families, fweights_75)

        y_pred = self._lv75_ane.predict(x_raw, cv[None])
        self.stats["ane_75_ms"].append(self._lv75_ane.last_ms)
        h75 = (cop7 + c_mean + y_pred * (sc_dec75 * y_scale)).astype(np.float32)
        if self.world_store is None:
            h75 = np.where((cop7 + c_mean) <= -1.0, np.minimum(h75, -0.25), h75).astype(np.float32)
        else:
            base75 = cop7 + c_mean
            slvl75 = self.world_store.sea_level_grid(px0 * 7.5, py0 * 7.5, 7.5, TILE, TILE)
            sea_g = self.world_store.is_sea_grid(px0 * 7.5, py0 * 7.5, 7.5, TILE, TILE, h_m=base75)
            if sea_g.any():
                h75 = np.where(sea_g & (base75 <= slvl75 - 1.0), np.minimum(h75, slvl75 - 0.25), h75).astype(np.float32)
            h75 = self._apply_inland_lake_level(h75, px0 * 7.5, py0 * 7.5, 7.5)
        self.cache_75_raw.put(key, h75)
        return h75

    def _get_75_tile(self, tx: int, ty: int) -> np.ndarray:
        """Compute & cache a seamless 256x256 @ 7.5 m tile covering pixels `[tx*192 .. tx*192+256)`.
        Runs tile-seamless halo-padded 7.5 m sedimentary strata physics (`SP.HALO_75M`) and/or
        biome geomorphic process physics (`BP.HALO_75`) BEFORE `lv_walk`, bypassing in O(1) when inactive."""
        key = (int(tx), int(ty))
        hit = self.cache_75.get(key)
        if hit is not None:
            return hit
        px0, py0 = int(tx) * STRIDE, int(ty) * STRIDE
        sp_mod = sys.modules.get("stage_f.strata_physics", SP)
        eng = self._ensure_strata_eng()
        bp = self._ensure_biome_eng()
        if eng is None and bp is None:
            return self._get_75_raw_tile(tx, ty)

        halo_sp = int(getattr(sp_mod, "HALO_75M", 28)) if (eng is not None and getattr(eng, "stepped_75m_enabled", True)) else 0
        halo_bp = int(getattr(self._bp_mod, "HALO_75", 24)) if bp is not None else 0
        h_chk = max(halo_sp + halo_bp, 1)
        need_strata = (
            halo_sp > 0
            and eng.has_sedimentary_in_box((px0 - h_chk) * 7.5, (py0 - h_chk) * 7.5, 7.5, TILE + 2 * h_chk, TILE + 2 * h_chk)
        )
        need_biome = False
        fweights_grid = None
        halo = halo_sp
        if bp is not None and not self._is_mars_box((px0 - h_chk) * 7.5, (py0 - h_chk) * 7.5, (TILE + 2 * h_chk) * 7.5, (TILE + 2 * h_chk) * 7.5):
            halo_cand = (halo_sp + halo_bp) if need_strata else halo_bp
            W_cand = TILE + 2 * halo_cand
            fweights_cand = self.sample_family_weights_grid((px0 - halo_cand) * 7.5, (py0 - halo_cand) * 7.5, 7.5, W_cand, W_cand)
            need_biome = bp.has_active_in_box(fweights_cand) if hasattr(bp, "has_active_in_box") else (len(fweights_cand) > 0)
            if need_biome:
                halo = halo_cand
                fweights_grid = fweights_cand

        if not need_strata and not need_biome:
            return self._get_75_raw_tile(tx, ty)

        W_pad = TILE + 2 * halo
        raw_pad = self._stitch_tiles(self._get_75_raw_tile, px0 - halo, py0 - halo, W_pad, W_pad)
        cur_pad = raw_pad
        if need_strata:
            t_s = time.perf_counter()
            cur_pad = eng.apply_75m_stepped_beds_padded(cur_pad, px0 - halo, py0 - halo)
            self.stats["strata_75_ms"].append((time.perf_counter() - t_s) * 1000.0)
        if need_biome:
            t_b = time.perf_counter()
            cur_pad = bp.apply_75m_padded(cur_pad, px0 - halo, py0 - halo, fweights_grid)
            self.stats["biome_75_ms"].append((time.perf_counter() - t_b) * 1000.0)

        raw_tile = self._get_75_raw_tile(tx, ty)
        if cur_pad is raw_pad:
            h75 = raw_tile
        else:
            delta = cur_pad[halo:-halo, halo:-halo] - raw_pad[halo:-halo, halo:-halo]
            h75 = (raw_tile + delta).astype(np.float32)
            if self.world_store is not None:
                slvl75 = self.world_store.sea_level_grid(px0 * 7.5, py0 * 7.5, 7.5, TILE, TILE)
                sea_g = self.world_store.is_sea_grid(px0 * 7.5, py0 * 7.5, 7.5, TILE, TILE, h_m=raw_tile)
                if sea_g.any():
                    h75 = np.where(sea_g & (raw_tile <= slvl75 - 1.0), np.minimum(h75, slvl75 - 0.25), h75).astype(np.float32)
                h75 = self._apply_inland_lake_level(h75, px0 * 7.5, py0 * 7.5, 7.5)
            else:
                h75 = np.where(raw_tile <= -0.8, np.minimum(h75, -0.25), h75).astype(np.float32)
        self.cache_75.put(key, h75)
        return h75

    def sample_75_patch(self, ix0: int, iy0: int, w: int, h: int) -> np.ndarray:
        return self._with_refined(7.5, self._get_75_tile, ix0, iy0, w, h)

    # ---- Stage 5: Walkable 1.875 m & 0.46875 m 100% Apple Neural Engine Core ML (~51 ms/tile!) ----

    def _run_walk_tile(self, coarse_96: np.ndarray, tx: int, ty: int, dx_m: float,
                       amount: float | None, seed_salt: int,
                       biome_table: dict[str, float] | None = None) -> np.ndarray:
        self._ensure_lv_walk()
        m = self._lv_walk_ane.meta
        c64 = np.asarray(coarse_96, dtype=np.float64)
        c_mean = float(c64.mean())
        up4_pad = LWI.up4_np(c64 - c_mean)
        hp_c = float(m.get("hp_cells", 6.0))
        bd_c = float(m.get("band_cells", 5.0))
        sf_sl = float(m.get("s_floor_slope", 0.005))
        a0 = float(m["a0"])
        beta = float(m["beta"])
        alpha_dx = float(m.get("alpha_dx", 0.0))
        y_scale = float(m["y_scale"])
        skel_mult = float(m.get("skel_mult", 30.0))
        hp_mult = float(m.get("hp_mult", 3.0))
        drain_div = float(m.get("drain_div", 4.0))

        hp_pad = up4_pad - ndimage.gaussian_filter(up4_pad, hp_c, mode="mirror")
        s_norm = np.sqrt(np.maximum(ndimage.gaussian_filter((hp_pad / dx_m) ** 2, bd_c, mode="mirror"), sf_sl * sf_sl))
        dx_log = math.log2(dx_m / float(m.get("ref_dx", 1.875)))
        sc_rel_pad = a0 * (2.0 ** (alpha_dx * dx_log)) * (s_norm ** beta)

        sl = slice(64, 320)
        up4_w = up4_pad[sl, sl]
        # Exact lv_walk_inputs DC-centered coarse channel!
        lim1, lim2 = (15.0, 20.0) if self.as_trained_inputs else (30.0, 30.0)  # lv_walk_train.py clamps at 15 and 20
        ch1 = np.clip((up4_w - up4_w.mean()) / (skel_mult * dx_m), -lim1, lim1)
        ch2 = np.clip(hp_pad[sl, sl] / (hp_mult * dx_m), -lim2, lim2)
        sc_rel = sc_rel_pad[sl, sl]
        ch3 = np.clip(np.log(np.maximum(sc_rel, 1e-6)) / 3.0, -4.0, 4.0)

        _, acc = HH.pf_d8_acc_jit(np.ascontiguousarray(c64, dtype=np.float64))
        log_acc = np.log10(np.maximum(acc, 1.0))
        # Suppress Priority-Flood straight-line tie-breaking channel scars across < 0.62 deg macro flats (15 <= 16 margin!)
        gy_c, gx_c = np.gradient(ndimage.gaussian_filter(c64, 4.5, mode="nearest", truncate=3.0), 4.0 * dx_m)
        sl_c_deg = np.degrees(np.arctan(np.hypot(gx_c, gy_c)))
        t_flat_w = _smoothstep_np(0.62 - sl_c_deg, 0.0, 0.28)
        if float(t_flat_w.max()) > 1e-4:
            log_acc = log_acc * (1.0 - t_flat_w)
        if self.as_trained_inputs:
            ch4 = np.clip(_bilinear_up4_centres(log_acc[16:80, 16:80]) / drain_div, 0.0, 1.5)
        else:
            ch4 = np.clip(ndimage.zoom(log_acc[16:80, 16:80], 4.0, order=1) / drain_div, 0.0, 2.0)

        ones = np.ones((TILE, TILE), dtype=np.float32)
        px0, py0 = tx * STRIDE, ty * STRIDE
        zw = _world_randn_jit(px0, py0, TILE, TILE, np.uint64(self.seed * 1000039 + seed_salt))

        cx_m = (px0 + TILE * 0.5) * dx_m
        cy_m = (py0 + TILE * 0.5) * dx_m
        fam = self.family_at(cx_m, cy_m)
        fweights = self.family_weights_at(cx_m, cy_m)
        cv = LWI.build_cond_vec_np(
            dx=dx_m,
            amount=(0.0 if amount is None else float(amount)),
            amount_told=(amount is not None),
            fam_idx=-1,
            family_keep=False,
        )
        if amount is None and biome_table is not None and self.use_biome_fine_amount:
            aw_val, aw_told = self._eval_biome_amount(fweights, biome_table, 1.0)
            if aw_told > 0.0:
                cv[0] = aw_val
                cv[1] = aw_told
        self._fill_family_cv(cv, self._lv_walk_ane.families, fweights)

        # Keep as-trained `sc_rel` for full-signal rock/sand synthesis (handing crisp relief to Wave-3 local physics!),
        # relaxing only `< 0.60 deg` quantized flat evaporite playas so closed salt pans never spike on DEM cell edges.
        sc_dec = sc_rel
        w_sand = float(fweights.get("sand_sea", 0.0))
        gy_pl, gx_pl = np.gradient(ndimage.gaussian_filter(up4_pad, 12.0, mode="nearest", truncate=3.0), dx_m)
        sl_pl_deg = np.degrees(np.arctan(np.hypot(gx_pl, gy_pl)))[sl, sl]
        t_pan_w = _smoothstep_np(0.60 - sl_pl_deg, 0.0, 0.25) * (1.0 - w_sand)
        if float(t_pan_w.max()) > 1e-4:
            s_pan = np.minimum(s_norm[sl, sl], 0.038 if dx_m > 1.0 else 0.048)
            sc_pan = a0 * (2.0 ** (alpha_dx * dx_log)) * (np.maximum(s_pan, sf_sl) ** beta)
            sc_dec = sc_dec * (1.0 - t_pan_w) + sc_pan * t_pan_w

        # Live Unified 3D Subsurface Crust `beds` channel (locks 1.875m & 0.469m ANE micro-ledges to exact rock beds!)
        supplied = self.beds_supply(dx_m, up4_w + c_mean, px0 * dx_m, py0 * dx_m) if (
            self.as_trained_inputs and self.beds_supply is not None) else None
        if supplied is not None:
            beds_w = np.asarray(supplied, dtype=np.float32)
            beds_told = np.ones((TILE, TILE), dtype=np.float32)
        elif self.use_crust_beds and not self.as_trained_inputs:
            beds_w = HH.sample_crust_beds(up4_w + c_mean, px0 * dx_m, py0 * dx_m, dx_m, family=fam, seed=self.seed)
            b_flag = 1.0 if float(beds_w.max()) > 0.12 else 0.0
            beds_told = np.full((TILE, TILE), b_flag, dtype=np.float32)
            if b_flag == 0.0:
                beds_w = np.zeros((TILE, TILE), dtype=np.float32)
        else:
            beds_w = np.zeros((TILE, TILE), dtype=np.float32)
            beds_told = np.zeros((TILE, TILE), dtype=np.float32)

        x_raw = np.stack([
            zw * self._lv_walk_ane.sigma,
            ch1, ch2, ch3, ch4, ones, beds_w, beds_told,
        ], axis=0)[None]
        y_pred = self._lv_walk_ane.predict(x_raw, cv[None])
        h_fine = (up4_w + c_mean + y_pred * (dx_m * sc_dec * y_scale)).astype(np.float32)
        if self.world_store is None:
            h_fine = np.where((up4_w + c_mean) <= -0.5, np.minimum(h_fine, -0.1), h_fine).astype(np.float32)
        else:
            base_w = up4_w + c_mean
            slvl_w = self.world_store.sea_level_grid(px0 * dx_m, py0 * dx_m, dx_m, TILE, TILE)
            sea_g = self.world_store.is_sea_grid(px0 * dx_m, py0 * dx_m, dx_m, TILE, TILE, h_m=base_w)
            if sea_g.any():
                h_fine = np.where(sea_g & (base_w <= slvl_w - 0.5), np.minimum(h_fine, slvl_w - 0.1), h_fine).astype(np.float32)
            h_fine = self._apply_inland_lake_level(h_fine, px0 * dx_m, py0 * dx_m, dx_m)
        return h_fine

    def _apply_walk_physics_tile(
        self,
        tx: int,
        ty: int,
        dx_m: float,
        raw_tile_fn,
        stat_prefix: str,
    ) -> np.ndarray:
        """Apply halo-padded local walk-scale sedimentary strata physics (`SP.HALO_WALK`) and/or biome
        geomorphic process physics (`BP.HALO_WALK`) at `dx_m` in `{1.875, 0.46875}` with `0.00000000 m` seam."""
        px0, py0 = int(tx) * STRIDE, int(ty) * STRIDE
        sp_mod = sys.modules.get("stage_f.strata_physics", SP)
        eng = self._ensure_strata_eng()
        has_walk_strata = eng is not None and hasattr(eng, "apply_walk_strata_padded")
        bp = self._ensure_biome_eng()
        if not has_walk_strata and bp is None:
            return raw_tile_fn(tx, ty)

        halo_sp = int(getattr(sp_mod, "HALO_WALK", 20)) if has_walk_strata else 0
        halo_bp = int(getattr(self._bp_mod, "HALO_WALK", 20)) if bp is not None else 0
        h_chk = max(halo_sp + halo_bp, 1)
        need_strata = (
            halo_sp > 0
            and eng.has_sedimentary_in_box((px0 - h_chk) * dx_m, (py0 - h_chk) * dx_m, dx_m, TILE + 2 * h_chk, TILE + 2 * h_chk)
        )
        need_biome = False
        fweights_grid = None
        halo = halo_sp
        if bp is not None and not self._is_mars_box((px0 - h_chk) * dx_m, (py0 - h_chk) * dx_m, (TILE + 2 * h_chk) * dx_m, (TILE + 2 * h_chk) * dx_m):
            halo_cand = (halo_sp + halo_bp) if need_strata else halo_bp
            W_cand = TILE + 2 * halo_cand
            fweights_cand = self.sample_family_weights_grid((px0 - halo_cand) * dx_m, (py0 - halo_cand) * dx_m, dx_m, W_cand, W_cand)
            need_biome = bp.has_active_in_box(fweights_cand) if hasattr(bp, "has_active_in_box") else (len(fweights_cand) > 0)
            if need_biome:
                halo = halo_cand
                fweights_grid = fweights_cand

        if not need_strata and not need_biome:
            return raw_tile_fn(tx, ty)

        W_pad = TILE + 2 * halo
        raw_pad = self._stitch_tiles(raw_tile_fn, px0 - halo, py0 - halo, W_pad, W_pad)
        cur_pad = raw_pad
        if need_strata:
            t_s = time.perf_counter()
            cur_pad = eng.apply_walk_strata_padded(cur_pad, px0 - halo, py0 - halo, dx_m)
            self.stats[f"strata_{stat_prefix}_ms"].append((time.perf_counter() - t_s) * 1000.0)
        if need_biome:
            t_b = time.perf_counter()
            cur_pad = bp.apply_walk_padded(cur_pad, px0 - halo, py0 - halo, dx_m, fweights_grid)
            self.stats[f"biome_{stat_prefix}_ms"].append((time.perf_counter() - t_b) * 1000.0)

        raw_tile = raw_tile_fn(tx, ty)
        if cur_pad is raw_pad:
            return raw_tile

        delta = cur_pad[halo:-halo, halo:-halo] - raw_pad[halo:-halo, halo:-halo]
        h_out = (raw_tile + delta).astype(np.float32)
        if self.world_store is not None:
            slvl_w = self.world_store.sea_level_grid(px0 * dx_m, py0 * dx_m, dx_m, TILE, TILE)
            sea_g = self.world_store.is_sea_grid(px0 * dx_m, py0 * dx_m, dx_m, TILE, TILE, h_m=raw_tile)
            if sea_g.any():
                h_out = np.where(sea_g & (raw_tile <= slvl_w - 0.5), np.minimum(h_out, slvl_w - 0.1), h_out).astype(np.float32)
            h_out = self._apply_inland_lake_level(h_out, px0 * dx_m, py0 * dx_m, dx_m)
        else:
            h_out = np.where(raw_tile <= -0.5, np.minimum(h_out, -0.1), h_out).astype(np.float32)
        return h_out

    def _get_walk2_raw_tile(self, tx: int, ty: int) -> np.ndarray:
        key = (int(tx), int(ty))
        hit = self.cache_walk2_raw.get(key)
        if hit is not None:
            return hit
        ox75 = tx * (STRIDE // 4) - 16
        oy75 = ty * (STRIDE // 4) - 16
        c75 = self.sample_75_patch(ox75, oy75, 96, 96)
        from_refined = self._refined_window(7.5, "H", ox75, oy75, 96, 96) is not None
        h2_raw = self._run_walk_tile(
            c75, tx, ty, dx_m=1.875, amount=None, seed_salt=1875,
            biome_table=(None if from_refined else BIOME_WALK2_AMOUNT),
        )
        self.stats["ane_walk2_ms"].append(self._lv_walk_ane.last_ms)
        self.cache_walk2_raw.put(key, h2_raw)
        return h2_raw

    def _get_walk2_tile(self, tx: int, ty: int) -> np.ndarray:
        key = (int(tx), int(ty))
        hit = self.cache_walk2.get(key)
        if hit is not None:
            return hit
        h2 = self._apply_walk_physics_tile(tx, ty, dx_m=1.875, raw_tile_fn=self._get_walk2_raw_tile, stat_prefix="walk2")
        self.cache_walk2.put(key, h2)
        return h2

    def sample_walk2_patch(self, ix0: int, iy0: int, w: int, h: int) -> np.ndarray:
        return self._with_refined(1.875, self._get_walk2_tile, ix0, iy0, w, h)

    def _get_walk05_raw_tile(self, tx: int, ty: int) -> np.ndarray:
        key = (int(tx), int(ty))
        hit = self.cache_walk05_raw.get(key)
        if hit is not None:
            return hit
        self._ensure_lv_walk()
        p2_meta = self._lv_walk_ane.meta.get("cascade_pass2_amount", None)
        p2_amt_max = 0.5 if p2_meta is None else float(p2_meta)
        ox2 = tx * (STRIDE // 4) - 16
        oy2 = ty * (STRIDE // 4) - 16
        c2 = self.sample_walk2_patch(ox2, oy2, 96, 96)
        from_refined = self._refined_window(1.875, "H", ox2, oy2, 96, 96) is not None
        b_tab = None
        if from_refined:
            # Refined/real 1.875 m input was not softened by Pass 1; keep Pass 2 unboosted (amount_told=False).
            amt_arg = None
        elif self.as_trained_inputs:
            # Honor explicit model meta if set, otherwise apply smooth continuous per-biome 0.47 m cascade calibration!
            if p2_meta is not None:
                amt_arg = float(p2_meta)
            else:
                amt_arg = None
                b_tab = BIOME_WALK05_AMOUNT
        else:
            # Slope-gated walkable 0.469m roughness: keeps flat sandy mesa tops silky smooth while sharpening rock cliffs!
            gy2, gx2 = np.gradient(c2[16:80, 16:80].astype(np.float64), 1.875)
            p90_sl = float(np.percentile(np.degrees(np.arctan(np.hypot(gx2, gy2))), 90))
            amt_eff = p2_amt_max * float(np.clip((p90_sl - 10.0) / 22.0, 0.0, 1.0))
            amt_arg = amt_eff if amt_eff > 0.02 else None
        h05_raw = self._run_walk_tile(c2, tx, ty, dx_m=0.46875, amount=amt_arg, seed_salt=468, biome_table=b_tab)
        self.stats["ane_walk05_ms"].append(self._lv_walk_ane.last_ms)
        self.cache_walk05_raw.put(key, h05_raw)
        return h05_raw

    def _get_walk05_tile(self, tx: int, ty: int) -> np.ndarray:
        key = (int(tx), int(ty))
        hit = self.cache_walk05.get(key)
        if hit is not None:
            return hit
        h05 = self._apply_walk_physics_tile(tx, ty, dx_m=0.46875, raw_tile_fn=self._get_walk05_raw_tile, stat_prefix="walk05")
        self.cache_walk05.put(key, h05)
        return h05

    def sample_walk05_patch(self, ix0: int, iy0: int, w: int, h: int) -> np.ndarray:
        return self._with_refined(0.46875, self._get_walk05_tile, ix0, iy0, w, h)

    # ---- Generic O(1) Seamless Tent-Blended Tile Stitcher ----

    def _stitch_tiles(self, get_tile_fn, ix0: int, iy0: int, w: int, h: int) -> np.ndarray:
        """Stitch arbitrary `(h, w)` pixel box starting at `(ix0, iy0)` from `stride=192 / 64-px tent` tiles."""
        tx0 = int(math.floor((ix0 - TILE + 1) / STRIDE))
        tx1 = int(math.floor((ix0 + w - 1) / STRIDE))
        ty0 = int(math.floor((iy0 - TILE + 1) / STRIDE))
        ty1 = int(math.floor((iy0 + h - 1) / STRIDE))

        acc = np.zeros((h, w), dtype=np.float64)
        wsum = np.zeros((h, w), dtype=np.float64)
        w2d = self._tent2d
        for ty in range(ty0, ty1 + 1):
            tr0 = ty * STRIDE
            y_a = max(iy0, tr0)
            y_b = min(iy0 + h, tr0 + TILE)
            if y_b <= y_a:
                continue
            for tx in range(tx0, tx1 + 1):
                tc0 = tx * STRIDE
                x_a = max(ix0, tc0)
                x_b = min(ix0 + w, tc0 + TILE)
                if x_b <= x_a:
                    continue
                tile = get_tile_fn(tx, ty)
                dy0, dy1 = y_a - iy0, y_b - iy0
                dx0, dx1 = x_a - ix0, x_b - ix0
                sy0, sy1 = y_a - tr0, y_b - tr0
                sx0, sx1 = x_a - tc0, x_b - tc0
                ww = w2d[sy0:sy1, sx0:sx1]
                acc[dy0:dy1, dx0:dx1] += tile[sy0:sy1, sx0:sx1] * ww
                wsum[dy0:dy1, dx0:dx1] += ww
        return (acc / np.maximum(wsum, 1e-8)).astype(np.float32)

    # The two methods below tile from the corner of the array they are given and pad its edge by repetition, so
    # border tiles see no real halo and the result moves with the array's origin. They do not meet the recipe's
    # input contract (docs/atlas_contract.md, step 1.2). They stay only because physics/glacial_fjord.py (panel 4A,
    # not yet reached) calls them. The canyon panel uses set_refined and the ordinary tile path instead.
    # ---- Physics-Coupled Full-Signal Cascade Upsampling (`02_replacements.md` §1) ----

    def upsample_parent_75(
        self,
        h30: np.ndarray,
        ox_m: float,
        oy_m: float,
        family: str | None = None,
        beds_75_fn=None,
    ) -> np.ndarray:
        """Run unchanged ANE Core ML `lv75_v5_pure_s1_dyn` at FULL SIGNAL on ANY physically refined `30 m` parent grid.

        Returns `(4*H30, 4*W30)` float32 at `7.5 m` spacing aligned identically to `(ox_m, oy_m)`.
        """
        self._ensure_lv75()
        m = self._lv75_ane.meta
        hp = np.asarray(h30, dtype=np.float64)
        Hp, Wp = hp.shape
        Hf, Wf = Hp * 4, Wp * 4
        PAD_L, PAD_R = 160, 200
        p_pad = np.pad(hp, ((PAD_L, PAD_R), (PAD_L, PAD_R)), mode="edge")
        hp_c = float(m.get("hp_cells", 8.0))
        bd_c = float(m.get("band_cells", 24.0))
        sf = float(m.get("s_floor", 0.05))
        a0, beta, y_scale = float(m["a0"]), float(m["beta"]), float(m["y_scale"])
        skel_div = float(m.get("skel_div", 200.0))
        hp_div = float(m.get("hp_div", 20.0))
        ones = np.ones((TILE, TILE), dtype=np.float32)
        ix_base = int(round(ox_m / 7.5))
        iy_base = int(round(oy_m / 7.5))

        def _tile(tx: int, ty: int) -> np.ndarray:
            r0 = PAD_L + ty * (STRIDE // 4) - 16
            c0 = PAD_L + tx * (STRIDE // 4) - 16
            c30 = p_pad[r0 : r0 + 96, c0 : c0 + 96]
            c_mean = float(c30.mean())
            cop_pad = LI.up30_pad(c30 - c_mean)
            hp_pad = cop_pad - ndimage.gaussian_filter(cop_pad, hp_c, mode="mirror")
            s_pad = np.sqrt(np.maximum(ndimage.gaussian_filter(hp_pad * hp_pad, bd_c, mode="mirror"), sf * sf))
            sl = slice(64, 320)
            cop7 = cop_pad[sl, sl]
            cop0 = np.clip((cop7 - cop7.mean()) / skel_div, -30.0, 30.0)
            cop_hp = np.clip(hp_pad[sl, sl] / hp_div, -30.0, 30.0)
            sc = a0 * (s_pad[sl, sl] ** beta)
            lsc = np.clip(np.log(np.maximum(sc, 1e-6)) / 3.0, -4.0, 4.0)
            _, acc30 = HH.pf_d8_acc_jit(np.ascontiguousarray(c30, dtype=np.float64))
            log_a = np.log10(np.maximum(acc30 * 900.0, 900.0))
            dr = np.clip(ndimage.zoom(log_a[16:80, 16:80], 4.0, order=1) / 10.0, 0.0, 2.0)

            px0_w = ix_base + tx * STRIDE
            py0_w = iy_base + ty * STRIDE
            z75 = _world_randn_jit(px0_w, py0_w, TILE, TILE, np.uint64(self.seed * 1000037 + 75))
            tx_wx = ox_m + tx * STRIDE * 7.5
            ty_wy = oy_m + ty * STRIDE * 7.5
            fam = family if family is not None else self.family_at(tx_wx + TILE * 3.75, ty_wy + TILE * 3.75)

            if beds_75_fn is not None:
                beds75 = np.asarray(beds_75_fn(cop7 + c_mean, tx_wx, ty_wy, 7.5), dtype=np.float32)
                b_flag = 1.0 if float(beds75.max()) > 0.12 else 0.0
                beds_told = np.full((TILE, TILE), b_flag, dtype=np.float32)
                if b_flag == 0.0:
                    beds75 = np.zeros((TILE, TILE), dtype=np.float32)
            elif self.use_crust_beds:
                beds75 = HH.sample_crust_beds(cop7 + c_mean, tx_wx, ty_wy, 7.5, family=fam, seed=self.seed)
                b_flag = 1.0 if float(beds75.max()) > 0.12 else 0.0
                beds_told = np.full((TILE, TILE), b_flag, dtype=np.float32)
                if b_flag == 0.0:
                    beds75 = np.zeros((TILE, TILE), dtype=np.float32)
            else:
                beds75 = np.zeros((TILE, TILE), dtype=np.float32)
                beds_told = np.zeros((TILE, TILE), dtype=np.float32)

            x_raw = np.stack([
                z75 * self._lv75_ane.sigma, cop0, cop_hp, lsc, dr, ones, beds75, beds_told,
            ], axis=0)[None]
            cv = np.zeros(int(m["cond_dim"]), dtype=np.float32)
            fam_idx = self._lv75_ane.families.index(fam) if fam in self._lv75_ane.families else -1
            if fam_idx >= 0:
                cv[6 + fam_idx] = 1.0
                cv[25] = 1.0
            y_pred = self._lv75_ane.predict(x_raw, cv[None])
            self.stats["ane_75_ms"].append(self._lv75_ane.last_ms)
            h75 = (cop7 + c_mean + y_pred * (sc * y_scale)).astype(np.float32)
            return np.where((cop7 + c_mean) <= -1.0, np.minimum(h75, -0.25), h75).astype(np.float32)

        return self._stitch_tiles(_tile, 0, 0, Wf, Hf)

    def upsample_parent_walk(
        self,
        h_parent: np.ndarray,
        dx_fine: float,
        ox_m: float,
        oy_m: float,
        family: str | None = None,
        amount: float | None = None,
        beds_fine_fn=None,
    ) -> np.ndarray:
        """Run unchanged ANE Core ML `lv_walk_v5_s1_dyn` at FULL SIGNAL on ANY physically refined parent (`7.5->1.875m` or `1.875->0.469m`)."""
        self._ensure_lv_walk()
        m = self._lv_walk_ane.meta
        hp = np.asarray(h_parent, dtype=np.float64)
        Hp, Wp = hp.shape
        Hf, Wf = Hp * 4, Wp * 4
        PAD_L, PAD_R = 160, 200
        p_pad = np.pad(hp, ((PAD_L, PAD_R), (PAD_L, PAD_R)), mode="edge")

        hp_c = float(m.get("hp_cells", 6.0))
        bd_c = float(m.get("band_cells", 5.0))
        sf_sl = float(m.get("s_floor_slope", 0.005))
        a0, beta = float(m["a0"]), float(m["beta"])
        alpha_dx = float(m.get("alpha_dx", 0.0))
        y_scale = float(m["y_scale"])
        skel_mult = float(m.get("skel_mult", 30.0))
        hp_mult = float(m.get("hp_mult", 3.0))
        drain_div = float(m.get("drain_div", 4.0))
        dx_log = math.log2(dx_fine / float(m.get("ref_dx", 1.875)))
        ones = np.ones((TILE, TILE), dtype=np.float32)
        ix_base = int(round(ox_m / dx_fine))
        iy_base = int(round(oy_m / dx_fine))
        seed_salt = 1875 if dx_fine > 1.0 else 468
        p2_amt_max = float(m.get("cascade_pass2_amount", 0.5))

        def _tile(tx: int, ty: int) -> np.ndarray:
            r0 = PAD_L + ty * (STRIDE // 4) - 16
            c0 = PAD_L + tx * (STRIDE // 4) - 16
            c64 = p_pad[r0 : r0 + 96, c0 : c0 + 96]
            c_mean = float(c64.mean())
            up4_pad = LWI.up4_np(c64 - c_mean)
            hp_pad = up4_pad - ndimage.gaussian_filter(up4_pad, hp_c, mode="mirror")
            s_norm = np.sqrt(np.maximum(ndimage.gaussian_filter((hp_pad / dx_fine) ** 2, bd_c, mode="mirror"), sf_sl * sf_sl))
            sc_rel_pad = a0 * (2.0 ** (alpha_dx * dx_log)) * (s_norm ** beta)
            sl = slice(64, 320)
            up4_w = up4_pad[sl, sl]
            ch1 = np.clip((up4_w - up4_w.mean()) / (skel_mult * dx_fine), -30.0, 30.0)
            ch2 = np.clip(hp_pad[sl, sl] / (hp_mult * dx_fine), -30.0, 30.0)
            sc_rel = sc_rel_pad[sl, sl]
            ch3 = np.clip(np.log(np.maximum(sc_rel, 1e-6)) / 3.0, -4.0, 4.0)
            _, acc = HH.pf_d8_acc_jit(np.ascontiguousarray(c64, dtype=np.float64))
            log_acc = np.log10(np.maximum(acc, 1.0))
            ch4 = np.clip(ndimage.zoom(log_acc[16:80, 16:80], 4.0, order=1) / drain_div, 0.0, 2.0)

            px0_w = ix_base + tx * STRIDE
            py0_w = iy_base + ty * STRIDE
            zw = _world_randn_jit(px0_w, py0_w, TILE, TILE, np.uint64(self.seed * 1000039 + seed_salt))
            tx_wx = ox_m + tx * STRIDE * dx_fine
            ty_wy = oy_m + ty * STRIDE * dx_fine
            fam = family if family is not None else self.family_at(tx_wx + TILE * 0.5 * dx_fine, ty_wy + TILE * 0.5 * dx_fine)
            fam_idx = self._lv_walk_ane.families.index(fam) if fam in self._lv_walk_ane.families else -1

            amt_use = amount
            if amt_use is None and dx_fine < 1.0:
                gy2, gx2 = np.gradient(c64[16:80, 16:80], 4.0 * dx_fine)
                p90_sl = float(np.percentile(np.degrees(np.arctan(np.hypot(gx2, gy2))), 90))
                amt_eff = p2_amt_max * float(np.clip((p90_sl - 10.0) / 22.0, 0.0, 1.0))
                amt_use = amt_eff if amt_eff > 0.02 else None

            cv = LWI.build_cond_vec_np(
                dx=dx_fine,
                amount=(0.0 if amt_use is None else float(amt_use)),
                amount_told=(amt_use is not None),
                fam_idx=fam_idx,
                family_keep=(fam_idx >= 0),
            )
            if beds_fine_fn is not None:
                beds_w = np.asarray(beds_fine_fn(up4_w + c_mean, tx_wx, ty_wy, dx_fine), dtype=np.float32)
                b_flag = 1.0 if float(beds_w.max()) > 0.12 else 0.0
                beds_told = np.full((TILE, TILE), b_flag, dtype=np.float32)
                if b_flag == 0.0:
                    beds_w = np.zeros((TILE, TILE), dtype=np.float32)
            elif self.use_crust_beds:
                beds_w = HH.sample_crust_beds(up4_w + c_mean, tx_wx, ty_wy, dx_fine, family=fam, seed=self.seed)
                b_flag = 1.0 if float(beds_w.max()) > 0.12 else 0.0
                beds_told = np.full((TILE, TILE), b_flag, dtype=np.float32)
                if b_flag == 0.0:
                    beds_w = np.zeros((TILE, TILE), dtype=np.float32)
            else:
                beds_w = np.zeros((TILE, TILE), dtype=np.float32)
                beds_told = np.zeros((TILE, TILE), dtype=np.float32)

            x_raw = np.stack([
                zw * self._lv_walk_ane.sigma, ch1, ch2, ch3, ch4, ones, beds_w, beds_told,
            ], axis=0)[None]
            y_pred = self._lv_walk_ane.predict(x_raw, cv[None])
            stat_key = "ane_walk2_ms" if dx_fine > 1.0 else "ane_walk05_ms"
            self.stats[stat_key].append(self._lv_walk_ane.last_ms)
            h_fine = (up4_w + c_mean + y_pred * (dx_fine * sc_rel * y_scale)).astype(np.float32)
            return np.where((up4_w + c_mean) <= -0.5, np.minimum(h_fine, -0.1), h_fine).astype(np.float32)

        return self._stitch_tiles(_tile, 0, 0, Wf, Hf)

    # ---- Unified World-Meter Query API ----

    def query_region(self, scale_m: float, x0_m: float, y0_m: float, width_px: int, height_px: int) -> np.ndarray:
        """O(1) random-access heightfield query at `scale_m` in {240, 30, 7.5, 1.875, 0.46875}."""
        ix0 = int(round(x0_m / scale_m))
        iy0 = int(round(y0_m / scale_m))
        if abs(scale_m - 240.0) < 1.0:
            return self.sample_240_patch(ix0, iy0, width_px, height_px)
        if abs(scale_m - 30.0) < 1.0:
            return self.sample_30_patch(ix0, iy0, width_px, height_px)
        if abs(scale_m - 7.5) < 0.2:
            return self.sample_75_patch(ix0, iy0, width_px, height_px)
        if abs(scale_m - 1.875) < 0.1:
            return self.sample_walk2_patch(ix0, iy0, width_px, height_px)
        if abs(scale_m - 0.46875) < 0.05:
            return self.sample_walk05_patch(ix0, iy0, width_px, height_px)
        raise ValueError(f"Unsupported scale_m={scale_m}; choose 240, 30, 7.5, 1.875, or 0.46875")

    def timing_summary(self) -> dict:
        out = {}
        for k, vals in self.stats.items():
            if vals:
                out[k] = {"n": len(vals), "median_ms": round(float(np.median(vals)), 1), "min_ms": round(float(np.min(vals)), 1)}
        return out


# ---- Automated Verification & Seam Audit ----

def selftest():
    print("=== InfiniteTerrainStreamer Selftest (100% Real-Time ANE 240m/30m/7.5m/2m/0.5m + River Carving & Seam Audit) ===")
    moab_tif = REPO / "build/test_3dep/USGS_13_n39w110.tif"
    assert moab_tif.exists(), f"Missing {moab_tif}"
    earth = EarthGeoTIFFSource(moab_tif, family="canyon", crop_center_frac=(0.22, 0.48), span_km=23.04)
    st = InfiniteTerrainStreamer(earth_source=earth, seed=42, mode_30m="unified_ane", g2_mode="ane", use_crust_beds=True)

    # 1) Multi-tile 2x2 stitched seam audit at 30 m (locked teacher-175k), 7.5 m (ANE), and 1.875 m (ANE)!
    h30_st = st.sample_30_patch(192, 192, 448, 448)          # spans 2x2 tiles @ 30 m (13.44 km)
    h75_st = st.sample_75_patch(960, 960, 448, 448)          # spans 2x2 tiles @ 7.5 m (3.36 km, 100% ANE!)
    h2_st = st.sample_walk2_patch(4032, 4032, 448, 448)      # spans 2x2 tiles @ 1.875 m (840 m, 100% ANE!)
    h05_st = st.sample_walk05_patch(16320, 16320, 256, 256)  # foot-level 0.46875 m (120 m, 100% ANE!)

    checks = [
        ("30m_neural", h30_st, 30.0, st._get_30_tile, (1, 1), 5.00),
        ("7.5m_ANE", h75_st, 7.5, st._get_75_tile, (5, 5), 2.50),
        ("1.875m_ANE", h2_st, 1.875, st._get_walk2_tile, (21, 21), 0.65),
    ]
    for name, arr, dx, get_fn, (tx0, ty0), mae_lim in checks:
        assert np.isfinite(arr).all(), f"Non-finite in {name}"
        t00 = get_fn(tx0, ty0)
        t10 = get_fn(tx0 + 1, ty0)
        t01 = get_fn(tx0, ty0 + 1)
        ov_x = float(np.abs(t00[:, STRIDE:TILE] - t10[:, 0:RAMP]).mean())
        ov_y = float(np.abs(t00[STRIDE:TILE, :] - t01[0:RAMP, :]).mean())
        gx_st = float(np.abs(arr[:TILE, 224] - arr[:TILE, 223]).mean())
        gx_raw = float(np.abs(t00[:, 224] - t00[:, 223]).mean())
        gy_st = float(np.abs(arr[224, :TILE] - arr[223, :TILE]).mean())
        gy_raw = float(np.abs(t00[224, :] - t00[223, :]).mean())
        rx, ry = gx_st / max(gx_raw, 1e-5), gy_st / max(gy_raw, 1e-5)
        print(f"  OK {name:<12s} ({dx:5.3f} m): elev=[{arr.min():6.1f}, {arr.max():6.1f}] m | raw_ov_mae X={ov_x:.2f}m Y={ov_y:.2f}m | seam_vs_raw X={rx:.2f}x Y={ry:.2f}x")
        assert ov_x < mae_lim and ov_y < mae_lim, f"Raw overlap MAE too high on {name}: X={ov_x:.2f}m Y={ov_y:.2f}m"
        assert 0.80 < rx < 1.20 and 0.80 < ry < 1.20, f"Seam artifact on {name}: rx={rx:.2f}, ry={ry:.2f}"
    assert np.isfinite(h05_st).all()
    print(f"  OK {'0.469m_ANE':<12s} (0.469 m): elev=[{h05_st.min():6.1f}, {h05_st.max():6.1f}] m")

    # 2) Verify O(1) cache hit latency (< 25 ms)
    t_hit = time.perf_counter()
    _ = st.sample_75_patch(960, 960, 448, 448)
    dt_hit = (time.perf_counter() - t_hit) * 1000.0
    print(f"  OK O(1) LRU cache re-query (448x448 @ 7.5m): {dt_hit:.2f} ms")
    assert dt_hit < 25.0

    # 3) Verify strictly monotonic downward (ZERO +lift halo!) artist river carving on unified_neural 30 m
    h30_before = st._get_30_tile(1, 1).copy()
    test_river = [{
        "points_world_m": np.array([[6500.0, 9600.0], [9600.0, 9600.0], [12800.0, 10200.0]], dtype=np.float64),
        "width_m": 120.0,
    }]
    st.set_world_rivers(test_river, river_depth_mult=1.0)
    h30_after = st._get_30_tile(1, 1)
    dh_riv = h30_after - h30_before
    max_lift = float(dh_riv.max())
    max_carve = float(dh_riv.min())
    print(f"  OK river carve monotonicity: max_lift={max_lift:+.5f} m (must be <=0!) | max_carve={max_carve:.1f} m")
    assert max_lift <= 1e-4, f"River bank +lift halo detected: {max_lift:+.4f} m"
    assert max_carve <= -10.0, f"River spline failed to carve valley: {max_carve:.2f} m"

    # 4) Verify Fictional Multi-Biome World -> G2 ANE -> Unified ANE 30m + River Carving -> 7.5m/1.875m/0.469m ANE!
    w = WB.build_multi_biome_world("valdris_divide", size=128, seed=42)
    stw = InfiniteTerrainStreamer(world=w, seed=42, mode_30m="unified_ane", g2_mode="ane", use_crust_beds=True)
    h30_w = stw.query_region(30.0, 58000.0, 58000.0, 256, 256)
    h75_w = stw.query_region(7.5, 60000.0, 60000.0, 256, 256)
    h2_w = stw.query_region(1.875, 60500.0, 60500.0, 256, 256)
    h05_w = stw.query_region(0.46875, 60700.0, 60700.0, 256, 256)
    assert np.isfinite(h30_w).all() and np.isfinite(h75_w).all() and np.isfinite(h2_w).all() and np.isfinite(h05_w).all()
    print(f"  OK valdris_divide unified cascade: 30m=[{h30_w.min():.0f},{h30_w.max():.0f}]m -> 7.5m=[{h75_w.min():.0f},{h75_w.max():.0f}]m -> 1.875m=[{h2_w.min():.0f},{h2_w.max():.0f}]m -> 0.469m=[{h05_w.min():.0f},{h05_w.max():.0f}]m")
    print("  Timing summary (Real Earth):", json.dumps(st.timing_summary()))
    print("  Timing summary (Fictional World):", json.dumps(stw.timing_summary()))
    print("PASS: InfiniteTerrainStreamer selftest succeeded!")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        selftest()
