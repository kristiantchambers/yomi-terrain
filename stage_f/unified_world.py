#!/usr/bin/env python3
"""Unified Yomi-Terrain End-to-End Multi-Scale + Volumetric 3D Engine (`stage_f/unified_world.py`).

Unifies all 6 stages of Yomi-Terrain into ONE single world-meter coordinate system:
  - Stage 1 (960 m):     Multi-biome physically eroded `World960` (`stage_g/world_builder.py`) OR real-Earth USGS 3DEP GeoTIFF
                         + continuous world-coordinate river polylines (`world.rivers_world_m`) & artist overrides.
  - Stage 2 (240 m):     Locked `G2 v3` neural super-resolution (`build/g2_v3_weights`).
  - Stage 3 (30 m):      Locked photorealistic 8-ch neural `lv30` (`build/lv30_teacher16/teacher-175k-ema0.1.pt` +
                         `guide-20k` autoguidance) fused with strictly downward, zero-halo river-spline valley carving.
  - Stage 4 (7.5 m):     100% Apple Neural Engine Core ML (`build/exports/lv75_v5_pure_s1_dyn`) + unified 3D crust beds.
  - Stage 5 (1.875 m ->  100% Apple Neural Engine Core ML (`build/exports/lv_walk_v5_s1_dyn`) + unified 3D crust beds.
             0.469 m):
  - Stage 6 (3D Vol.):   Biome-aware C++17 `CaveTile` (`volumetric/caves/engine.py`: karst conduits, breakdown halls,
                         cave portals, volcanic lava tubes, coastal sea-cave arches, and Zion/Moab undercut sandstone
                         cliff alcoves) grown directly inside the exact streamed terrain chunk -> watertight `.glb` &
                         Blender Cycles Metal GPU hero rendering.

Usage:
    /Users/krisalberic/Code/Pilgrim/build/td-venv/bin/python -u stage_f/unified_world.py --selftest
    /Users/krisalberic/Code/Pilgrim/build/td-venv/bin/python -u stage_f/unified_world.py --hero-showcase
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage

REPO = Path(__file__).resolve().parents[1]
for _p in (str(REPO), str(REPO / "stage_f"), str(REPO / "stage_g")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import stage_f.hybrid_hydro as HH  # noqa: E402
import stage_g.world_builder as WB  # noqa: E402
from stage_f.infinite_streamer import (  # noqa: E402
    EarthGeoTIFFSource,
    InfiniteTerrainStreamer,
)
from volumetric.caves.engine import (  # noqa: E402
    ROCK_CRYSTALLINE,
    ROCK_LIMESTONE,
    ROCK_SAND,
    ROCK_VOLCANIC,
    CaveTile,
    CliffAlcove,
    alcove_void_field,
    generate_breakdown_boulders_ply,
)

BLENDER = Path("/opt/homebrew/bin/blender")
RENDER_SCRIPT = REPO / "volumetric/caves/render_blender.py"
DEFAULT_HERO_DIR = REPO / "build/exports/unified_hero"
BRAIN_ART_DIR = Path("/Users/krisalberic/.gemini/antigravity/brain/5320d3f7-d558-46db-8c6b-f5b04007b8b5")

_SANDSTONE_FAMILIES = frozenset({"sandstone_pillars", "canyon", "table_mountains", "sandstone_hills", "badlands"})
_KARST_FAMILIES = frozenset({"karst", "karst_plateau", "limestone_downs"})
_VOLCANIC_FAMILIES = frozenset({"volcanic_islands", "volcanic_highlands"})
_COASTAL_CLIFF_FAMILIES = frozenset({"fjords"})


# ---- NW-315 Clay & Hypsometric Relief Rendering Helpers ----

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
    """Neutral warm-clay shaded RGB uint8 image matching Yomi-Terrain LiDAR inspection standard."""
    hs = hillshade_nw315(h, dx=dx, az_deg=az_deg, alt_deg=alt_deg)
    t = np.clip(0.10 + 0.90 * (hs ** 0.92), 0.0, 1.0)
    lo = np.array([28.0, 26.0, 25.0], dtype=np.float32)
    hi = np.array([236.0, 229.0, 218.0], dtype=np.float32)
    rgb = lo[None, None, :] + t[:, :, None] * (hi - lo)[None, None, :]
    return np.clip(np.rint(rgb), 0.0, 255.0).astype(np.uint8)


def macro_continent_rgb(h: np.ndarray, dx: float = 960.0, sea_mask: np.ndarray | None = None) -> np.ndarray:
    """Crisp NW-315 hypsometric shaded continent map (deep slate ocean + coastal lowlands + redstone canyon + alpine peaks)."""
    h64 = np.asarray(h, dtype=np.float64)
    hs = hillshade_nw315(h64, dx=dx, az_deg=315.0, alt_deg=34.0)
    ocean = (sea_mask > 0.5) if sea_mask is not None else (h64 <= 0.0)
    land = ~ocean
    if land.any():
        lo_h = float(np.percentile(h64[land], 2))
        hi_h = float(np.percentile(h64[land], 99))
    else:
        lo_h, hi_h = 0.0, 1000.0
    t = np.clip((h64 - lo_h) / max(hi_h - lo_h, 1.0), 0.0, 1.0)
    stops = np.array([0.0, 0.22, 0.48, 0.74, 0.90, 1.0], dtype=np.float64)
    pal = np.array([
        [92.0, 122.0, 88.0],    # Lowland valley / fjord green-olive
        [152.0, 146.0, 108.0],  # Piedmont sage / steppe
        [188.0, 124.0, 82.0],   # Sandstone canyon plateau ochre-terracotta
        [162.0, 118.0, 96.0],   # High rocky escarpments
        [176.0, 174.0, 176.0],  # Sub-alpine granite ridges
        [244.0, 246.0, 250.0],  # Alpine snow crest
    ], dtype=np.float64)
    base = np.stack([np.interp(t, stops, pal[:, c]) for c in range(3)], axis=-1)
    shade = (0.36 + 0.82 * (hs.astype(np.float64) ** 0.85))[:, :, None]
    rgb = np.clip(base * shade, 0.0, 255.0)

    if ocean.any():
        depth = np.clip(-h64 / 220.0, 0.0, 1.0)
        sea_col = np.stack([
            44.0 - 24.0 * depth,
            78.0 - 34.0 * depth,
            116.0 - 36.0 * depth,
        ], axis=-1)
        rgb = np.where(ocean[:, :, None], sea_col, rgb)
    return np.clip(np.rint(rgb), 0.0, 255.0).astype(np.uint8)


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/SFNS.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


# ---- Blender Cycles Metal Runner (with 1-Retry Shader-Cache Guard & Fast Auto-Metering) ----

def _run_blender_guarded(job: dict, json_path: Path, retries: int = 2) -> float:
    """Invoke `volumetric/caves/render_blender.py` on Cycles Metal GPU with 1-retry guard for transient rc=-6."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(job, indent=2) + "\n")
    for attempt in range(retries):
        t0 = time.perf_counter()
        r = subprocess.run(
            [str(BLENDER), "-b", "-P", str(RENDER_SCRIPT), "--", str(json_path)],
            capture_output=True, text=True,
        )
        dt = time.perf_counter() - t0
        if r.returncode == 0:
            return dt
        if attempt + 1 < retries and r.returncode == -6:
            print(f"  [blender] transient Metal shader-cache rc=-6 on {json_path.name}; retrying (1/1)...", flush=True)
            continue
        print(r.stdout[-1500:], flush=True)
        print(r.stderr[-1500:], flush=True)
        raise RuntimeError(f"Blender Cycles failed (rc={r.returncode}) on {json_path.name}")
    raise RuntimeError(f"Blender Cycles exhausted retries on {json_path.name}")


def run_cycles_metered(
    job: dict,
    json_path: Path,
    meter_target: float = 0.35,
    meter_min_lum: float = 0.02,
    probe: bool = True,
) -> tuple[Path, float]:
    """Auto-meter Cycles AgX exposure with a fast 320x200 probe, then render final high-res frame."""
    if probe:
        pjob = json.loads(json.dumps(job))
        pjob["resolution"] = [320, 200]
        pjob["samples"] = 16
        pjob["dicing_rate"] = 3.5
        pjob["max_subdivisions"] = 5
        probe_png = json_path.with_suffix(".probe.png")
        pjob["out"] = str(probe_png)
        _run_blender_guarded(pjob, json_path.with_suffix(".probe.json"), retries=2)
        arr = np.asarray(Image.open(probe_png).convert("RGB"), dtype=np.float32) / 255.0
        lum = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
        valid = lum[lum > float(meter_min_lum)]
        if len(valid) < 50:
            valid = lum.ravel()
        p75 = float(np.percentile(valid, 75))
        exp_old = float(job.get("exposure", 0.0))
        exp_new = float(np.clip(exp_old + math.log2(max(meter_target, 0.03) / max(p75, 0.008)), -3.5, 5.5))
        job["exposure"] = exp_new
        print(f"  [cycles-meter] p75={p75:.3f} -> exposure {exp_old:+.2f} -> {exp_new:+.2f}", flush=True)
    dt = _run_blender_guarded(job, json_path, retries=2)
    return Path(job["out"]), dt


# ---- Unified Volumetric Attachment Handle ----

@dataclass
class VolumetricAttachment:
    """Live 3D volumetric features grown directly inside the exact streamed terrain coordinate system."""
    cx_m: float
    cy_m: float
    span_m: float
    family: str
    rock_id: int
    coast_rock_id: int
    sea_level: float
    cave_tile: CaveTile
    alcoves: list[CliffAlcove]
    openings_world: np.ndarray     # (M, 4) [x_east, y_up, z_north, width]
    halls_world: list[dict]
    segments_world: np.ndarray     # (M, 14) Blender Z-up segments
    hero_feature: str              # "alcove_karst" | "karst_portal" | "sea_arch" | "lava_tube" | "cliff_terrain"
    hero_anchor_world: tuple[float, float, float]
    hero_alcove: CliffAlcove | None
    _streamer: InfiniteTerrainStreamer

    def close(self) -> None:
        self.cave_tile.close()

    def __enter__(self) -> "VolumetricAttachment":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    def summary(self) -> dict:
        st = self.cave_tile.stats
        return {
            "center_m": [round(self.cx_m, 1), round(self.cy_m, 1)],
            "span_m": round(self.span_m, 1),
            "family": self.family,
            "rock_id": self.rock_id,
            "coast_rock_id": self.coast_rock_id,
            "hero_feature": self.hero_feature,
            "hero_anchor_world": [round(v, 1) for v in self.hero_anchor_world],
            "passages_km": round(st.passages_km, 2),
            "segments": int(len(self.segments_world)),
            "halls": int(len(self.halls_world)),
            "tallest_hall_m": round(st.tallest_hall_m, 1),
            "mouths": int(len(self.openings_world)),
            "lava_tubes": int(st.lava_tubes),
            "sea_caves": int(st.sea_caves),
            "arches": int(st.arches),
            "alcoves": int(len(self.alcoves)),
            "grow_s": round(st.seconds, 2),
        }

    def export_unified_chunk(
        self,
        box_world: tuple[float, float, float, float, float, float],
        out_glb: Path | str,
        fine_dx_m: float = 1.875,
        step_m: float = 0.50,
        export_ply: Path | str | None = None,
        split_surface_ply: Path | str | None = None,
        rock_npz: Path | str | None = None,
        taubin_iters: int = 4,
        surface_attrs: bool = True,
        include_alcoves: bool = True,
        alcoves_override: list[CliffAlcove] | None = None,
        return_sdf: bool = False,
    ) -> dict:
        """Stream fine `1.875 m` / `0.469 m` ANE terrain over `box_world`, fuse with live C++ caves & cliff alcoves,
        and export ONE single verified watertight `.glb` (+ optional Z-up `.ply` & rock structure `.npz`)."""
        import trimesh

        x0, y0, z0, x1, y1, z1 = [float(v) for v in box_world]
        pad_m = max(32.0, 12.0 * float(fine_dx_m))
        qx0 = math.floor((x0 - pad_m) / float(fine_dx_m)) * float(fine_dx_m)
        qz0 = math.floor((z0 - pad_m) / float(fine_dx_m)) * float(fine_dx_m)
        nx_f = int(math.ceil((x1 + pad_m - qx0) / float(fine_dx_m))) + 2
        nz_f = int(math.ceil((z1 + pad_m - qz0) / float(fine_dx_m))) + 2

        t_q = time.perf_counter()
        H_fine = self._streamer.query_region(float(fine_dx_m), qx0, qz0, nx_f, nz_f).astype(np.float64)
        # Nyquist sub-voxel anti-aliasing when terrain spacing <= voxel step (prevents Marching Cubes slivers)
        if float(fine_dx_m) < 1.25 * float(step_m):
            aa_sig = 0.80 * float(step_m) / max(float(fine_dx_m), 1e-3)
            H_fine = ndimage.gaussian_filter(H_fine, sigma=aa_sig, mode="nearest")
        dt_fine_s = time.perf_counter() - t_q

        alcs = alcoves_override if alcoves_override is not None else (self.alcoves if include_alcoves else None)
        out_glb_p = Path(out_glb)
        out_glb_p.parent.mkdir(parents=True, exist_ok=True)

        t_m = time.perf_counter()
        res = self.cave_tile.extract_mesh(
            box_world,
            step_m=float(step_m),
            mode="carved",
            alcoves=alcs,
            fine_heightfield=(H_fine, float(fine_dx_m), qx0, qz0),
            export_ply=export_ply,
            split_surface_ply=split_surface_ply,
            export_glb=out_glb_p,
            taubin_iters=int(taubin_iters),
            surface_attrs=bool(surface_attrs),
            watertight_export=True,
            return_sdf=bool(return_sdf),
        )
        dt_mesh_s = time.perf_counter() - t_m

        if rock_npz is not None:
            self.cave_tile.export_rock_structure(box_world, rock_npz, h_und=0.5)

        loaded = trimesh.load(str(out_glb_p), force="mesh")
        res["glb_path"] = str(out_glb_p)
        res["glb_watertight"] = bool(loaded.is_watertight)
        res["glb_vertices"] = int(len(loaded.vertices))
        res["glb_faces"] = int(len(loaded.faces))
        res["glb_bytes"] = int(out_glb_p.stat().st_size)
        res["fine_dx_m"] = float(fine_dx_m)
        res["fine_query_s"] = round(dt_fine_s, 3)
        res["mesh_extract_s"] = round(dt_mesh_s, 3)
        return res


# ---- Unified World API ----

class UnifiedWorld:
    """Single cohesive API wrapping Stage 1 (`World960` / GeoTIFF) -> Stage 2 (`G2 v3`) -> Stage 3 (`lv30` neural
    + zero-halo river carving) -> Stage 4 (`7.5 m` ANE) -> Stage 5 (`1.875 m`/`0.469 m` ANE + 3D crust beds) ->
    Stage 6 (biome-aware C++17 volumetric caves, arches, lava tubes & undercut sandstone cliff alcoves)."""

    def __init__(
        self,
        world: WB.World960 | None = None,
        earth_source: EarthGeoTIFFSource | None = None,
        world_rivers: list[dict] | None = None,
        seed: int = 42,
        mode_30m: str = "unified_neural",
        use_crust_beds: bool = True,
        name: str = "unified_world",
        **streamer_kwargs,
    ):
        self.name = str(name)
        self.world = world
        self.earth = earth_source
        self.seed = int(seed)
        self.streamer = InfiniteTerrainStreamer(
            world=world,
            earth_source=earth_source,
            world_rivers=world_rivers,
            seed=seed,
            mode_30m=mode_30m,
            use_crust_beds=use_crust_beds,
            **streamer_kwargs,
        )
        self._attachments: list[VolumetricAttachment] = []

    @classmethod
    def from_preset(
        cls,
        preset: str = "valdris_divide",
        size: int = 128,
        seed: int = 42,
        custom_ridges: list[dict] | None = None,
        custom_rivers: list[dict] | None = None,
        mode_30m: str = "unified_neural",
        use_crust_beds: bool = True,
        **streamer_kwargs,
    ) -> "UnifiedWorld":
        """Build a multi-biome or single-biome physically eroded world + unified neural/ANE/volumetric engine."""
        if preset in WB.MULTI_BIOME_PRESETS:
            w = WB.build_multi_biome_world(
                preset=preset, size=size, seed=seed,
                custom_ridges=custom_ridges, custom_rivers=custom_rivers,
            )
            world_rivers = None
        else:
            w = WB.build_world(preset=preset, size=size, seed=seed)
            world_rivers = None
            if custom_rivers:
                extra = []
                for rv in custom_rivers:
                    pts_norm = np.asarray(rv["points_norm"], dtype=np.float64)
                    pts_m = (0.5 * (pts_norm + 1.0)) * float(size - 1) * float(w.dx_m) + 0.5 * float(w.dx_m)
                    w_m = float(rv.get("width_m", 140.0))
                    extra.append({"points_world_m": pts_m, "width_m": w_m, "max_area_km2": 99999.0})
                world_rivers = extra + list(w.rivers_world_m or [])
        return cls(
            world=w, world_rivers=world_rivers, seed=seed, mode_30m=mode_30m,
            use_crust_beds=use_crust_beds, name=preset, **streamer_kwargs,
        )

    @classmethod
    def from_geotiff(
        cls,
        tif_path: Path | str,
        family: str = "sandstone_pillars",
        crop_center_frac: tuple[float, float] = (0.22, 0.48),
        span_km: float = 23.04,
        world_rivers: list[dict] | None = None,
        seed: int = 42,
        mode_30m: str = "unified_neural",
        use_crust_beds: bool = True,
        **streamer_kwargs,
    ) -> "UnifiedWorld":
        """Wrap a real-Earth bare-earth USGS 3DEP / Copernicus GeoTIFF into the unified neural/ANE/volumetric engine."""
        earth = EarthGeoTIFFSource(
            tif_path=tif_path, family=family,
            crop_center_frac=crop_center_frac, span_km=span_km,
        )
        return cls(
            earth_source=earth, world_rivers=world_rivers, seed=seed, mode_30m=mode_30m,
            use_crust_beds=use_crust_beds, name=Path(tif_path).stem, **streamer_kwargs,
        )

    def close(self) -> None:
        for att in self._attachments:
            att.close()
        self._attachments.clear()

    def __enter__(self) -> "UnifiedWorld":
        return self

    def __exit__(self, *_) -> None:
        self.close()

    @property
    def rivers_world_m(self) -> list[dict]:
        return self.streamer.rivers_world_m

    def set_world_rivers(self, rivers_world_m: list[dict], river_depth_mult: float | None = None) -> None:
        self.streamer.set_world_rivers(rivers_world_m, river_depth_mult=river_depth_mult)

    def family_at(self, wx_m: float, wy_m: float) -> str:
        return self.streamer.family_at(wx_m, wy_m)

    def query_height(self, scale_m: float, x0_m: float, y0_m: float, width_px: int, height_px: int) -> np.ndarray:
        """Query seamless heightfield in meters at `scale_m` in {240, 30, 7.5, 1.875, 0.46875}."""
        return self.streamer.query_region(scale_m, x0_m, y0_m, width_px, height_px)

    def query_centered(
        self,
        scale_m: float,
        cx_m: float,
        cy_m: float,
        width_px: int,
        height_px: int | None = None,
    ) -> tuple[np.ndarray, float, float]:
        """Query heightfield centered at `(cx_m, cy_m)`, returning `(H, x0_m, y0_m)` aligned to `scale_m`."""
        hp = int(width_px if height_px is None else height_px)
        wp = int(width_px)
        x0 = math.floor((float(cx_m) - 0.5 * wp * float(scale_m)) / float(scale_m)) * float(scale_m)
        y0 = math.floor((float(cy_m) - 0.5 * hp * float(scale_m)) / float(scale_m)) * float(scale_m)
        return self.query_height(float(scale_m), x0, y0, wp, hp), x0, y0

    def timing_summary(self) -> dict:
        return self.streamer.timing_summary()

    def find_hero_river_canyon(
        self,
        river_idx: int = 0,
        preferred_families: tuple[str, ...] = ("sandstone_pillars", "canyon", "table_mountains", "karst_plateau"),
    ) -> tuple[float, float]:
        """Locate the most dramatic high-relief canyon gorge along a continuous Stage-1 river (or Earth GeoTIFF center)."""
        if self.earth is not None:
            half = 0.5 * self.earth.span_m
            return (half, half)
        assert self.world is not None
        H9, W9 = self.world.h960.shape
        dx = float(self.world.dx_m)
        if not self.rivers_world_m:
            return (0.5 * W9 * dx, 0.5 * H9 * dx)

        rv = self.rivers_world_m[min(int(river_idx), len(self.rivers_world_m) - 1)]
        pts = np.asarray(rv["points_world_m"], dtype=np.float64)
        best = None
        step = max(1, len(pts) // 48)
        for k in range(max(4, len(pts) // 16), max(5, len(pts) - len(pts) // 16), step):
            px, py = float(pts[k, 0]), float(pts[k, 1])
            ci, ri = int(px / dx), int(py / dx)
            if not (14 <= ci < W9 - 14 and 14 <= ri < H9 - 14):
                continue
            elev = float(self.world.h960[ri, ci])
            if elev < 80.0:
                continue
            fam = self.family_at(px, py)
            fam_bonus = 2.0 if fam in preferred_families else 1.0
            sub = self.world.h960[ri - 3:ri + 4, ci - 3:ci + 4]
            relief = float(sub.max() - sub.min())
            score = relief * fam_bonus
            if best is None or score > best[0]:
                best = (score, px, py)
        if best is not None:
            return (best[1], best[2])
        return (0.5 * W9 * dx, 0.5 * H9 * dx)

    def _biome_rock_config(self, family: str, h_min: float, h_max: float) -> tuple[int, int, float, bool]:
        """Map local biome family + shoreline elevation range -> `(rock_id, coast_rock_id, sea_level, want_alcoves)`."""
        fam = str(family).strip().lower()
        has_coast = (h_min < -1.0) and (h_max > 8.0) and (fam != "sand_sea")
        if fam in _SANDSTONE_FAMILIES:
            return (ROCK_LIMESTONE, ROCK_LIMESTONE if has_coast else -1, 0.0 if has_coast else float("nan"), True)
        if fam in _KARST_FAMILIES:
            return (ROCK_LIMESTONE, ROCK_LIMESTONE if has_coast else -1, 0.0 if has_coast else float("nan"), True)
        if fam in _VOLCANIC_FAMILIES:
            return (ROCK_VOLCANIC, ROCK_VOLCANIC if has_coast else -1, 0.0 if has_coast else float("nan"), False)
        if fam in _COASTAL_CLIFF_FAMILIES:
            return (-1 if has_coast else ROCK_LIMESTONE, ROCK_CRYSTALLINE if has_coast else -1, 0.0 if has_coast else float("nan"), not has_coast)
        if fam == "sand_sea":
            return (ROCK_SAND, -1, float("nan"), False)
        return (ROCK_LIMESTONE, ROCK_CRYSTALLINE if has_coast else -1, 0.0 if has_coast else float("nan"), True)

    def attach_volumetric_features(
        self,
        cx_m: float,
        cy_m: float,
        span_m: float = 1920.0,
        dx_m: float = 7.5,
        max_alcoves: int = 6,
        seed: int | None = None,
    ) -> VolumetricAttachment:
        """Automatically detect biome rock type & coastal cliffs, grow live C++17 `CaveTile` + undercut sandstone
        cliff alcoves directly inside the exact streamed terrain coordinates, and pick the best hero feature."""
        fam = self.family_at(cx_m, cy_m)
        n_cells = max(64, int(round(float(span_m) / float(dx_m))))
        margin_cells = max(64, n_cells // 2)
        actual_span = float(n_cells) * float(dx_m)
        x0_w = math.floor((float(cx_m) - 0.5 * actual_span) / float(dx_m)) * float(dx_m)
        z0_w = math.floor((float(cy_m) - 0.5 * actual_span) / float(dx_m)) * float(dx_m)

        q_x0 = x0_w - float(margin_cells) * float(dx_m)
        q_z0 = z0_w - float(margin_cells) * float(dx_m)
        side = n_cells + 2 * margin_cells
        H_win = self.streamer.query_region(float(dx_m), q_x0, q_z0, side, side).astype(np.float64)

        H_core = H_win[margin_cells:margin_cells + n_cells, margin_cells:margin_cells + n_cells]
        rock_id, coast_rock_id, sea_level, want_alcoves = self._biome_rock_config(
            fam, float(H_core.min()), float(H_core.max()),
        )

        # Deterministic tile index derived from world coordinates so adjacent attachments never hash-collide
        tx_id = int(math.floor(x0_w / max(actual_span, 1.0)))
        ty_id = int(math.floor(z0_w / max(actual_span, 1.0)))
        tile = CaveTile.grow_from_heightfield(
            H_win, n=n_cells, margin=margin_cells, dx=float(dx_m),
            x0=x0_w, z0=z0_w, tx=tx_id, ty=ty_id,
            rock=rock_id, coast_rock=coast_rock_id, sea=sea_level,
        )

        alc_seed = int(self.seed * 17 + 505) if seed is None else int(seed)
        alcoves: list[CliffAlcove] = []
        if want_alcoves:
            for min_sl, min_dr in ((48.0, 60.0), (40.0, 42.0), (34.0, 32.0)):
                alcoves = tile.detect_cliff_alcoves(
                    min_slope_deg=min_sl,
                    min_drop_m=min_dr,
                    max_alcoves=int(max_alcoves),
                    depth_range=(24.0, 30.0),
                    width_range=(54.0, 66.0),
                    height_range=(23.0, 29.0),
                    seed=alc_seed,
                )
                if alcoves:
                    break

        opns = tile.openings(world_frame=True)
        halls = tile.halls(world_frame=True)
        segs = tile.segments(world_frame=True)

        # Rank & select the grandest biome-appropriate hero feature
        hero_alcove: CliffAlcove | None = None
        hero_feature = "cliff_terrain"
        hero_anchor = (float(cx_m), float(tile.ground_at(cx_m, cy_m)), float(cy_m))

        if alcoves:
            best_sc = -1e18
            for cand in alcoves:
                ax, ay, az = cand.center_world
                ix, iz = cand.inward_xz
                h_front = float(np.mean([tile.ground_at(ax - d * ix, az - d * iz) for d in (24.0, 32.0, 42.0)]))
                h_top = float(np.max([tile.ground_at(ax + d * ix, az + d * iz) for d in (18.0, 30.0, 45.0)]))
                caprock = h_top - (ay + cand.height_m)
                openness = (ay + 4.0) - h_front
                # Bonus when live C++ karst cave passages run right inside the same cliff massif!
                karst_bonus = 0.0
                if len(segs):
                    d_seg = float(np.min(np.hypot(segs[:, 0] - ax, segs[:, 1] - az)))
                    karst_bonus = 18.0 * math.exp(-d_seg / 140.0)
                if caprock >= 14.0:
                    sc = caprock + 1.8 * openness + cand.depth_m + karst_bonus
                    if sc > best_sc:
                        best_sc = sc
                        hero_alcove = cand
            if hero_alcove is None:
                hero_alcove = alcoves[0]
            hero_feature = "alcove_karst" if (tile.stats.passages_km > 0.5) else "cliff_alcove"
            hero_anchor = hero_alcove.center_world
        elif tile.stats.arches > 0 and len(segs):
            hero_feature = "sea_arch"
            mid = segs[len(segs) // 2]
            hero_anchor = (float(mid[0]), float(mid[2]), float(mid[1]))
        elif tile.stats.lava_tubes > 0 and len(segs):
            hero_feature = "lava_tube"
            op_idx = np.where(segs[:, 11] > 0.5)[0]
            s = segs[int(op_idx[0])] if len(op_idx) else segs[len(segs) // 2]
            hero_anchor = (float(s[0]), float(s[2]), float(s[1]))
        elif len(opns):
            hero_feature = "karst_portal"
            widest = opns[int(np.argmax(opns[:, 3]))]
            hero_anchor = (float(widest[0]), float(widest[1]), float(widest[2]))

        att = VolumetricAttachment(
            cx_m=x0_w + 0.5 * actual_span,
            cy_m=z0_w + 0.5 * actual_span,
            span_m=actual_span,
            family=fam,
            rock_id=rock_id,
            coast_rock_id=coast_rock_id,
            sea_level=sea_level,
            cave_tile=tile,
            alcoves=alcoves,
            openings_world=opns,
            halls_world=halls,
            segments_world=segs,
            hero_feature=hero_feature,
            hero_anchor_world=hero_anchor,
            hero_alcove=hero_alcove,
            _streamer=self.streamer,
        )
        self._attachments.append(att)
        return att


# ---- Hero Showcase: 4-Panel Multi-Scale Zoom-In + Unified Watertight GLB + Cycles Metal GPU Shot ----

def _world_to_panel(wx: float, wy: float, x0: float, y0: float, span_x: float, span_y: float, pw: int, ph: int) -> tuple[float, float]:
    return ((wx - x0) / span_x * pw, (wy - y0) / span_y * ph)


def _draw_label_pill(draw: ImageDraw.ImageDraw, x: float, y: float, text: str, fg: tuple, font) -> None:
    tb = draw.textbbox((x, y), text, font=font)
    draw.rectangle([tb[0] - 5, tb[1] - 3, tb[2] + 5, tb[3] + 3], fill=(12, 14, 18, 210))
    draw.text((x, y), text, fill=fg, font=font)


def _draw_scale_bar(draw: ImageDraw.ImageDraw, pw: int, ph: int, span_m: float, label: str, font) -> None:
    bar_m = span_m * 0.20
    # Snap bar length to clean metric round number
    for cand in (25000.0, 20000.0, 10000.0, 5000.0, 2000.0, 1000.0, 500.0, 250.0, 100.0, 50.0, 25.0):
        if cand <= span_m * 0.30:
            bar_m = cand
            break
    bar_px = int(round(bar_m / span_m * pw))
    bx1 = pw - 22
    bx0 = bx1 - bar_px
    by = ph - 22
    txt = f"{bar_m / 1000.0:.0f} km" if bar_m >= 1000.0 else f"{bar_m:.0f} m"
    draw.rectangle([bx0 - 8, by - 26, bx1 + 8, by + 10], fill=(14, 16, 20, 210))
    draw.line([(bx0, by), (bx1, by)], fill=(246, 248, 252), width=4)
    draw.line([(bx0, by - 5), (bx0, by + 5)], fill=(246, 248, 252), width=3)
    draw.line([(bx1, by - 5), (bx1, by + 5)], fill=(246, 248, 252), width=3)
    draw.text((bx0 + 2, by - 23), txt, fill=(246, 248, 252), font=font)


def _render_multiscale_sheet(
    uw: UnifiedWorld,
    att: VolumetricAttachment,
    hero_alc: CliffAlcove,
    cam_zup: np.ndarray,
    look_zup: np.ndarray,
    out_png: Path,
) -> Path:
    """Build crisp 4-panel Multi-Scale Zoom-In Sheet (all from ONE single coordinate system, 768x768 per panel)."""
    P = 768
    ax, ay, az = hero_alc.center_world
    font_title = _load_font(22)
    font_sub = _load_font(15)
    font_small = _load_font(13)

    # Panel 2 (30 m): 7.68 km (256x256 @ 30 m, exact 3x NN -> 768x768) centered on the canyon + river + alcove
    h30_c, x30_0, y30_0 = uw.query_centered(30.0, att.cx_m, att.cy_m, 256, 256)
    span30 = 256 * 30.0  # 7680 m

    # Panel 3 (7.5 m -> 1.875 m): 1.44 km TRUE 1:1 native 1.875 m ANE (768x768 @ 1.875 m) framing BOTH river & hero cliff!
    # Center midway between river canyon core and hero alcove so both sit generously inside 1.44 km
    p3_cx = 0.55 * ax + 0.45 * att.cx_m
    p3_cy = 0.55 * az + 0.45 * att.cy_m
    h2_p3, x2_0, y2_0 = uw.query_centered(1.875, p3_cx, p3_cy, P, P)
    span_p3 = P * 1.875  # 1440 m

    # Panel 4 (0.46875 m): 360 m TRUE 1:1 native 0.469 m walkable ANE (768x768 @ 0.46875 m) centered on hero alcove!
    h05_p4, x05_0, y05_0 = uw.query_centered(0.46875, ax, az, P, P)
    span_p4 = P * 0.46875  # 360 m

    # --- Panel 1: Stage 1 Macro World (960 m) + Continuous River Network + Highlighted Hero Box ---
    if uw.world is not None:
        w = uw.world
        H9, W9 = w.h960.shape
        span1_x = float(W9) * float(w.dx_m)
        span1_y = float(H9) * float(w.dx_m)
        x1_0, y1_0 = 0.0, 0.0
        # Smooth cubic display of 960 m continent for museum-grade macro readability (vector rivers drawn crisp on top)
        h1_disp = ndimage.zoom(w.h960.astype(np.float64), P / float(H9), order=3)
        sea_disp = ndimage.zoom(w.sea_mask.astype(np.float64), P / float(H9), order=1)
        rgb1 = macro_continent_rgb(h1_disp, dx=span1_x / float(P), sea_mask=sea_disp)
        im1 = Image.fromarray(rgb1, mode="RGB").convert("RGBA")
        ov1 = Image.new("RGBA", (P, P), (0, 0, 0, 0))
        d1 = ImageDraw.Draw(ov1)
        # Draw continuous Stage-1 river network
        for ri, rv in enumerate(uw.rivers_world_m[:16]):
            pts = np.asarray(rv["points_world_m"], dtype=np.float64)
            if len(pts) < 2:
                continue
            xy = [_world_to_panel(float(p[0]), float(p[1]), x1_0, y1_0, span1_x, span1_y, P, P) for p in pts[::2]]
            col = (56, 218, 255, 225) if ri == 0 else (72, 192, 248, 135)
            wd = 3 if ri == 0 else 2
            d1.line(xy, fill=col, width=wd)
        # Highlight Panel-2 7.68 km hero canyon box
        bx0, by0 = _world_to_panel(x30_0, y30_0, x1_0, y1_0, span1_x, span1_y, P, P)
        bx1, by1 = _world_to_panel(x30_0 + span30, y30_0 + span30, x1_0, y1_0, span1_x, span1_y, P, P)
        d1.rectangle([bx0 - 2, by0 - 2, bx1 + 2, by1 + 2], outline=(255, 204, 48, 255), width=3)
        _draw_label_pill(d1, min(P - 175, bx1 + 8), max(8, by0 - 2), "Hero Canyon (7.68 km)", (255, 224, 96, 255), font_small)
        _draw_scale_bar(d1, P, P, span1_x, "Macro", font_small)
        im1 = Image.alpha_composite(im1, ov1).convert("RGB")
        p1_title = f"1. Stage 1 Macro World ({uw.name}, {span1_x / 1000.0:.1f} km @ 960 m)"
        p1_sub = f"4-Biome Continent + {len(uw.rivers_world_m)} Continuous Rivers | Hero Box ({att.cx_m/1000:.1f}, {att.cy_m/1000:.1f}) km"
    else:
        assert uw.earth is not None
        span1_x = span1_y = uw.earth.span_m
        x1_0, y1_0 = 0.0, 0.0
        rgb1 = clay_rgb(uw.earth.h30_gt, dx=30.0)
        im1 = Image.fromarray(rgb1, mode="RGB").resize((P, P), Image.Resampling.LANCZOS).convert("RGBA")
        ov1 = Image.new("RGBA", (P, P), (0, 0, 0, 0))
        d1 = ImageDraw.Draw(ov1)
        bx0, by0 = _world_to_panel(x30_0, y30_0, x1_0, y1_0, span1_x, span1_y, P, P)
        bx1, by1 = _world_to_panel(x30_0 + span30, y30_0 + span30, x1_0, y1_0, span1_x, span1_y, P, P)
        d1.rectangle([bx0, by0, bx1, by1], outline=(255, 204, 48, 255), width=3)
        _draw_scale_bar(d1, P, P, span1_x, "Macro", font_small)
        im1 = Image.alpha_composite(im1, ov1).convert("RGB")
        p1_title = f"1. Macro Bare-Earth GeoTIFF ({uw.name}, {span1_x / 1000.0:.1f} km)"
        p1_sub = "Real USGS 3DEP Bare-Earth Input -> Highlighted 7.68 km Hero Box"

    # --- Panel 2: Stage 3 Regional 30 m Canyon (Locked 8-ch Neural teacher-175k + Zero-Halo River Carving) ---
    rgb2 = clay_rgb(h30_c, dx=30.0)
    im2 = Image.fromarray(rgb2, mode="RGB").resize((P, P), Image.Resampling.NEAREST).convert("RGBA")
    ov2 = Image.new("RGBA", (P, P), (0, 0, 0, 0))
    d2 = ImageDraw.Draw(ov2)
    # Subtle translucent continuous river centerline trace so continuity from Panel 1 -> Panel 2 is unmistakable
    for rv in uw.rivers_world_m[:6]:
        pts = np.asarray(rv["points_world_m"], dtype=np.float64)
        in_p2 = (pts[:, 0] >= x30_0 - 300) & (pts[:, 0] <= x30_0 + span30 + 300) & (pts[:, 1] >= y30_0 - 300) & (pts[:, 1] <= y30_0 + span30 + 300)
        if in_p2.sum() >= 2:
            seg_pts = [_world_to_panel(float(p[0]), float(p[1]), x30_0, y30_0, span30, span30, P, P) for p in pts[in_p2]]
            d2.line(seg_pts, fill=(46, 208, 255, 130), width=2)
    bx0, by0 = _world_to_panel(x2_0, y2_0, x30_0, y30_0, span30, span30, P, P)
    bx1, by1 = _world_to_panel(x2_0 + span_p3, y2_0 + span_p3, x30_0, y30_0, span30, span30, P, P)
    d2.rectangle([bx0, by0, bx1, by1], outline=(255, 204, 48, 255), width=3)
    _draw_label_pill(d2, max(10, min(P - 205, bx0)), max(10, by0 - 24), "Panel 3 (1.44 km @ 1.875 m)", (255, 224, 110, 255), font_small)
    _draw_scale_bar(d2, P, P, span30, "30m", font_small)
    im2 = Image.alpha_composite(im2, ov2).convert("RGB")
    p2_title = "2. Stage 3 Neural 30 m Canyon & River (7.68 km, 3x NN, NW-315)"
    p2_sub = f"Locked 8-ch teacher-175k (g=1.25) + Zero-Halo River Carving | elev=[{h30_c.min():.0f}, {h30_c.max():.0f}] m"

    # --- Panel 3: Stage 4 -> 5 Cliffs & River Gorge (TRUE 1:1 Native 1.875 m ANE + 3D Crust Beds!) ---
    rgb3 = clay_rgb(h2_p3, dx=1.875)
    im3 = Image.fromarray(rgb3, mode="RGB").convert("RGBA")
    ov3 = Image.new("RGBA", (P, P), (0, 0, 0, 0))
    d3 = ImageDraw.Draw(ov3)
    # Subtle river spine + karst portal markers + Panel-4 0.469 m box
    for rv in uw.rivers_world_m[:4]:
        pts = np.asarray(rv["points_world_m"], dtype=np.float64)
        in_p3 = (pts[:, 0] >= x2_0 - 150) & (pts[:, 0] <= x2_0 + span_p3 + 150) & (pts[:, 1] >= y2_0 - 150) & (pts[:, 1] <= y2_0 + span_p3 + 150)
        if in_p3.sum() >= 2:
            seg_pts = [_world_to_panel(float(p[0]), float(p[1]), x2_0, y2_0, span_p3, span_p3, P, P) for p in pts[in_p3]]
            d3.line(seg_pts, fill=(46, 212, 255, 145), width=2)
    for op in att.openings_world:
        ox_p, oy_p = _world_to_panel(float(op[0]), float(op[2]), x2_0, y2_0, span_p3, span_p3, P, P)
        if 8 <= ox_p <= P - 8 and 8 <= oy_p <= P - 8:
            d3.ellipse([ox_p - 6, oy_p - 6, ox_p + 6, oy_p + 6], outline=(255, 136, 40, 240), width=2)
    bx0, by0 = _world_to_panel(x05_0, y05_0, x2_0, y2_0, span_p3, span_p3, P, P)
    bx1, by1 = _world_to_panel(x05_0 + span_p4, y05_0 + span_p4, x2_0, y2_0, span_p3, span_p3, P, P)
    d3.rectangle([bx0, by0, bx1, by1], outline=(0, 242, 255, 255), width=3)
    _draw_label_pill(d3, max(10, min(P - 190, bx0)), max(10, by0 - 24), "Panel 4 (360 m @ 0.469 m)", (96, 248, 255, 255), font_small)
    _draw_scale_bar(d3, P, P, span_p3, "1.875m", font_small)
    im3 = Image.alpha_composite(im3, ov3).convert("RGB")
    p3_title = "3. Stage 4->5 Cliffs & River Gorge (1.44 km @ 1.875 m 1:1 ANE)"
    p3_sub = f"100% Core ML ANE + Unified 3D Crust Beds | elev=[{h2_p3.min():.0f}, {h2_p3.max():.0f}] m | {len(att.openings_world)} Karst Portals (orange)"

    # --- Panel 4: Stage 5 -> 6 Walkable 0.469 m Rim + Live Volumetric Alcove & Karst Passages Overlay ---
    rgb4 = clay_rgb(h05_p4, dx=0.46875)
    im4 = Image.fromarray(rgb4, mode="RGB").convert("RGBA")
    ov4 = Image.new("RGBA", (P, P), (0, 0, 0, 0))
    d4 = ImageDraw.Draw(ov4)

    # Project exact 3D undercut alcove cavity footprint from `alcove_void_field < 0` onto the 0.469 m pixel grid!
    a_step = 1.875
    n_af = P // 4  # 192 x 192 -> 4x exact alignment with 768x768 @ 0.46875m
    v_alc = alcove_void_field(
        [hero_alc],
        x05_0, ay + 1.0, y05_0,
        n_af, 12, n_af, a_step,
    )  # (nx, ny, nz)
    alc_mask_xz = (v_alc.min(axis=1) < 0.0).T  # (nz_row, nx_col)
    alc_full = np.repeat(np.repeat(alc_mask_xz, 4, axis=0), 4, axis=1)
    alc_edge = alc_full ^ ndimage.binary_erosion(alc_full, iterations=2)
    ov_arr = np.zeros((P, P, 4), dtype=np.uint8)
    ov_arr[alc_full] = (0, 232, 255, 58)
    ov_arr[alc_edge] = (0, 248, 255, 245)
    ov4 = Image.alpha_composite(ov4, Image.fromarray(ov_arr, mode="RGBA"))
    d4 = ImageDraw.Draw(ov4)

    # Overlay live C++ hydrogeological karst cave segments passing inside this 360 m cliff massif!
    segs = att.segments_world
    n_segs_p4 = 0
    if len(segs):
        in_p4 = (
            (segs[:, 0] >= x05_0 - 20) & (segs[:, 0] <= x05_0 + span_p4 + 20) &
            (segs[:, 1] >= y05_0 - 20) & (segs[:, 1] <= y05_0 + span_p4 + 20)
        )
        for s in segs[in_p4]:
            p_a = _world_to_panel(float(s[0]), float(s[1]), x05_0, y05_0, span_p4, span_p4, P, P)
            p_b = _world_to_panel(float(s[3]), float(s[4]), x05_0, y05_0, span_p4, span_p4, P, P)
            d4.line([p_a, p_b], fill=(255, 148, 36, 200), width=2)
            n_segs_p4 += 1

    # Subtle river centerline in Panel 4 when the continuous Stage-1 river passes within the 360 m walkable box!
    for rv in uw.rivers_world_m[:4]:
        pts = np.asarray(rv["points_world_m"], dtype=np.float64)
        in_p4_r = (pts[:, 0] >= x05_0 - 60) & (pts[:, 0] <= x05_0 + span_p4 + 60) & (pts[:, 1] >= y05_0 - 60) & (pts[:, 1] <= y05_0 + span_p4 + 60)
        if in_p4_r.sum() >= 2:
            seg_pts = [_world_to_panel(float(p[0]), float(p[1]), x05_0, y05_0, span_p4, span_p4, P, P) for p in pts[in_p4_r]]
            d4.line(seg_pts, fill=(46, 212, 255, 155), width=3)

    # Draw exact Blender Cycles 3D Hero Camera position + sightline wedge!
    cx_p, cy_p = _world_to_panel(float(cam_zup[0]), float(cam_zup[1]), x05_0, y05_0, span_p4, span_p4, P, P)
    lx_p, ly_p = _world_to_panel(float(look_zup[0]), float(look_zup[1]), x05_0, y05_0, span_p4, span_p4, P, P)
    vx, vy = lx_p - cx_p, ly_p - cy_p
    vn = max(math.hypot(vx, vy), 1e-6)
    ux, uy = vx / vn, vy / vn
    ray_len = 84.0
    for ang_deg in (-28.0, 28.0):
        ar = math.radians(ang_deg)
        rx = ux * math.cos(ar) - uy * math.sin(ar)
        ry = ux * math.sin(ar) + uy * math.cos(ar)
        d4.line([(cx_p, cy_p), (cx_p + rx * ray_len, cy_p + ry * ray_len)], fill=(255, 255, 255, 215), width=2)
    d4.line([(cx_p, cy_p), (lx_p, ly_p)], fill=(255, 240, 120, 235), width=2)
    d4.ellipse([cx_p - 6, cy_p - 6, cx_p + 6, cy_p + 6], fill=(255, 255, 255, 255), outline=(20, 24, 30, 255), width=2)
    _draw_label_pill(d4, min(P - 135, max(8, cx_p + 12)), max(8, cy_p - 10), "3D Cycles Cam", (255, 255, 255, 255), font_small)

    # Compact legend in top-left of Panel 4
    d4.rectangle([10, 10, 290, 74], fill=(14, 16, 20, 205))
    d4.rectangle([20, 20, 34, 32], fill=(0, 232, 255, 180), outline=(0, 248, 255, 255))
    d4.text((42, 18), f"Undercut Alcove ({hero_alc.depth_m:.0f}m deep)", fill=(232, 248, 255, 255), font=font_small)
    d4.line([(20, 44), (34, 44)], fill=(255, 148, 36, 230), width=3)
    d4.text((42, 36), f"C++ Karst Passages ({n_segs_p4} segs here)", fill=(255, 212, 160, 255), font=font_small)
    d4.ellipse([23, 55, 31, 63], fill=(255, 255, 255, 255))
    d4.text((42, 53), "Cycles Hero Camera & FOV", fill=(245, 245, 245, 255), font=font_small)
    _draw_scale_bar(d4, P, P, span_p4, "0.469m", font_small)
    im4 = Image.alpha_composite(im4, ov4).convert("RGB")
    p4_title = "4. Stage 5->6 Walkable 0.469 m Rim + 3D Volumetric Overlay (360 m 1:1)"
    p4_sub = f"ANE 0.469 m + Undercut Sandstone Alcove ({hero_alc.width_m:.0f}x{hero_alc.height_m:.0f}x{hero_alc.depth_m:.0f} m) + {att.cave_tile.stats.passages_km:.1f} km Karst"

    # Compose crisp 2x2 sheet
    pad = 16
    hdr_h = 54
    cap_h = 46
    W = 2 * P + 3 * pad
    H = hdr_h + 2 * (P + cap_h + pad) + pad
    canvas = Image.new("RGB", (W, H), (14, 16, 20))
    dc = ImageDraw.Draw(canvas)
    dc.text(
        (pad, 14),
        f"Yomi-Terrain Unified 6-Stage Multi-Scale Zoom-In ({uw.name} | 960 m -> 240 m -> 30 m Neural -> 7.5/1.875/0.469 m ANE -> 3D Volumetrics)",
        fill=(244, 246, 250),
        font=font_title,
    )

    panels = [
        (im1, p1_title, p1_sub),
        (im2, p2_title, p2_sub),
        (im3, p3_title, p3_sub),
        (im4, p4_title, p4_sub),
    ]
    for idx, (im, l1, l2) in enumerate(panels):
        r, c = divmod(idx, 2)
        x0 = pad + c * (P + pad)
        y0 = hdr_h + r * (P + cap_h + pad)
        canvas.paste(im, (x0, y0))
        dc.rectangle([x0, y0, x0 + P - 1, y0 + P - 1], outline=(56, 62, 74), width=1)
        dc.text((x0 + 4, y0 + P + 6), l1, fill=(238, 240, 245), font=font_sub)
        dc.text((x0 + 4, y0 + P + 26), l2, fill=(168, 176, 190), font=font_small)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    return out_png


def build_hero_showcase(
    preset: str = "valdris_divide",
    geotiff: Path | None = None,
    seed: int = 42,
    out_dir: Path = DEFAULT_HERO_DIR,
    copy_to_brain: bool = True,
) -> dict:
    """Run the full 6-stage unified pipeline on one dramatic hero location, producing:
      1. Verified watertight `.glb` (`unified_hero_chunk.glb`)
      2. 4-panel Multi-Scale Zoom-In Sheet (`unified_hero_multiscale.png`)
      3. 1280x800 Blender Cycles Metal GPU Hero Shot (`unified_hero_3d_cycles.png`)
    All from ONE single world-meter coordinate system!
    """
    t_total = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Yomi-Terrain Unified 6-Stage Hero Showcase (preset={preset}, geotiff={geotiff}, seed={seed}) ===", flush=True)
    if geotiff is not None:
        uw = UnifiedWorld.from_geotiff(geotiff, family="sandstone_pillars", seed=seed, mode_30m="unified_neural")
    else:
        uw = UnifiedWorld.from_preset(preset=preset, size=128, seed=seed, mode_30m="unified_neural")
    hero_cx, hero_cy = uw.find_hero_river_canyon()

    try:
        # 1) Biome-aware volumetric attachment inside the exact streamed 7.5 m terrain!
        t_att = time.perf_counter()
        att = uw.attach_volumetric_features(hero_cx, hero_cy, span_m=1920.0, dx_m=7.5, max_alcoves=6, seed=505)
        dt_att = time.perf_counter() - t_att
        print(f"  [stage 1-6 attach] {dt_att:.2f}s | {json.dumps(att.summary())}", flush=True)
        assert att.hero_alcove is not None, f"No steep cliff alcove detected at ({hero_cx:.0f}, {hero_cy:.0f})"
        alc = att.hero_alcove
        cx, cy, cz = alc.center_world
        ix, iz = alc.inward_xz
        tx_v, tz_v = -iz, ix

        h_front_est = float(np.mean([att.cave_tile.ground_at(cx - d * ix, cz - d * iz) for d in (18.0, 26.0, 34.0)]))
        h_top_est = float(np.max([att.cave_tile.ground_at(cx + d * ix, cz + d * iz) for d in (18.0, 30.0, 45.0)]))
        caprock_est = h_top_est - (cy + alc.height_m)
        print(
            f"  [hero alcove] ({cx:.1f}, {cy:.1f}, {cz:.1f}) inward=({ix:.2f},{iz:.2f}) | "
            f"depth={alc.depth_m:.1f}m width={alc.width_m:.1f}m height={alc.height_m:.1f}m | "
            f"apron={h_front_est:.1f}m rim={h_top_est:.1f}m caprock={caprock_est:.1f}m",
            flush=True,
        )

        # 2) Export ONE single unified watertight `.glb` + Z-up `.ply` + C++ rock strata `.npz` from NATIVE 0.46875 m walkable ANE!
        half_x = 90.0 + 44.0 * abs(tx_v)
        half_z = 90.0 + 44.0 * abs(tz_v)
        bx0, bx1 = cx - half_x, cx + half_x
        bz0, bz1 = cz - half_z, cz + half_z
        by0 = min(cy - 20.0, h_front_est - 12.0)
        by1 = min(h_top_est + 12.0, cy + alc.height_m + 78.0)
        box_world = (float(bx0), float(by0), float(bz0), float(bx1), float(by1), float(bz1))

        glb_path = out_dir / "unified_hero_chunk.glb"
        ply_path = out_dir / "unified_hero_rock.ply"
        rock_npz = out_dir / "unified_hero_rock.npz"
        chunk = att.export_unified_chunk(
            box_world,
            out_glb=glb_path,
            fine_dx_m=0.46875,
            step_m=0.48,
            export_ply=ply_path,
            split_surface_ply=None,
            rock_npz=rock_npz,
            taubin_iters=6,
            surface_attrs=True,
            alcoves_override=[alc],
            return_sdf=True,
        )
        assert not chunk["empty"] and chunk["glb_watertight"], f"GLB watertight verification failed: {chunk}"
        print(
            f"  [unified GLB] {glb_path.name}: watertight={chunk['glb_watertight']} | "
            f"verts={chunk['glb_vertices']:,} faces={chunk['glb_faces']:,} size={chunk['glb_bytes']/1e6:.2f} MB | "
            f"fine_0.469m={chunk['fine_query_s']}s extract={chunk['mesh_extract_s']}s",
            flush=True,
        )

        # 3) Exact SDF-based air-clearance, floor-grounding & local-slope queries on the exact exported mesh!
        sdf_xzy = chunk["sdf_xzy"]
        ox_s, oy_s, oz_s = chunk["origin_xzy"]
        step_s = chunk["step_m"]
        nx_s, ny_s, nz_s = sdf_xzy.shape

        def sdf_val(px: float, py_north: float, pz_up: float) -> float:
            fx = (px - ox_s) / step_s
            fy = (py_north - oy_s) / step_s
            fz = (pz_up - oz_s) / step_s
            if not (0.0 <= fx <= nx_s - 1 and 0.0 <= fy <= ny_s - 1 and 0.0 <= fz <= nz_s - 1):
                return pz_up - att.cave_tile.ground_at(px, py_north)
            return float(ndimage.map_coordinates(sdf_xzy, [[fx], [fy], [fz]], order=1, mode="nearest")[0])

        def sdf_floor(px: float, py_north: float, z_start: float | None = None) -> float | None:
            fx = (px - ox_s) / step_s
            fy = (py_north - oy_s) / step_s
            if not (1.0 <= fx <= nx_s - 2 and 1.0 <= fy <= ny_s - 2):
                return None
            z_hi = z_start if z_start is not None else (cy + alc.height_m * 0.55)
            k_hi = min(nz_s - 2, max(1, int((z_hi - oz_s) / step_s)))
            ks = np.arange(k_hi, 0, -1, dtype=np.float64)
            col = ndimage.map_coordinates(
                sdf_xzy,
                np.stack([np.full_like(ks, fx), np.full_like(ks, fy), ks], axis=0),
                order=1, mode="nearest",
            )
            in_air = float(col[0]) > 0.05
            prev_v, prev_k = float(col[0]), float(ks[0])
            for idx_k in range(1, len(ks)):
                v_cur, k_cur = float(col[idx_k]), float(ks[idx_k])
                if not in_air:
                    if v_cur > 0.05:
                        in_air = True
                else:
                    if v_cur <= 0.0:
                        frac = prev_v / max(prev_v - v_cur, 1e-6)
                        return float(oz_s + (prev_k - frac * (prev_k - k_cur)) * step_s)
                prev_v, prev_k = v_cur, k_cur
            return None

        def sdf_floor_slope_deg(px: float, py_north: float, z_start: float | None = None) -> tuple[float | None, float]:
            z0_f = sdf_floor(px, py_north, z_start=z_start)
            if z0_f is None:
                return None, 90.0
            d = 1.4
            zx1 = sdf_floor(px + d, py_north, z_start=z0_f + 4.0)
            zx0 = sdf_floor(px - d, py_north, z_start=z0_f + 4.0)
            zy1 = sdf_floor(px, py_north + d, z_start=z0_f + 4.0)
            zy0 = sdf_floor(px, py_north - d, z_start=z0_f + 4.0)
            if None in (zx1, zx0, zy1, zy0):
                return z0_f, 90.0
            sl = math.degrees(math.atan(math.hypot((zx1 - zx0) / (2.0 * d), (zy1 - zy0) / (2.0 * d))))
            return z0_f, sl

        def sdf_clear(p0: np.ndarray, p1: np.ndarray, min_clear: float = 0.7) -> tuple[bool, float]:
            worst = 1e9
            for t in np.linspace(0.0, 0.92, 32):
                p = (1.0 - t) * p0 + t * p1
                v = sdf_val(float(p[0]), float(p[1]), float(p[2]))
                worst = min(worst, v)
                if v < min_clear:
                    return False, worst
            return True, worst

        # 4) Place dramatic eye-level hero camera with 100% UNOBSTRUCTED sightline to BOTH the vaulted sandstone
        #    overhang brow AND the shadowed alcove floor + dark recessed inner seepage cavern mouth!
        t_side = 1.0 if (int(alc.seed) % 2 == 0) else -1.0
        mouth_w = t_side * 0.24 * (0.5 * alc.width_m)
        mouth_pt = np.array([
            cx + 0.62 * alc.depth_m * ix + mouth_w * tx_v,
            cz + 0.62 * alc.depth_m * iz + mouth_w * tz_v,
            cy + 4.2,
        ], dtype=np.float64)
        floor_mid_pt = np.array([
            cx + 0.22 * alc.depth_m * ix,
            cz + 0.22 * alc.depth_m * iz,
            cy + 2.8,
        ], dtype=np.float64)

        cam_zup = None
        look_zup = None
        # Try gentle walkable apron positions first (`slope <= 26 deg`, `fl_c >= cy - 6.0 m`), then relax cleanly
        for max_sl, min_fl_off in ((26.0, -5.5), (36.0, -9.0), (46.0, -14.0)):
            for dist_out in (18.0, 22.0, 15.0, 26.0, 30.0):
                for lat_off in (-9.0 * t_side, -13.0 * t_side, -5.0 * t_side, 6.0 * t_side, 11.0 * t_side, 0.0):
                    px_c = cx - dist_out * ix + lat_off * tx_v
                    py_c = cz - dist_out * iz + lat_off * tz_v
                    fl_c, sl_c = sdf_floor_slope_deg(px_c, py_c, z_start=cy + 0.58 * alc.height_m)
                    if fl_c is None or fl_c > cy + 5.0 or fl_c < cy + min_fl_off or sl_c > max_sl:
                        continue
                    c_try = np.array([px_c, py_c, fl_c + 2.15], dtype=np.float64)
                    # Frame the towering overhang vault + dark recessed cavern mouth + sunlit upper cliff wall cleanly
                    l_try = np.array([
                        cx + 0.48 * alc.depth_m * ix + 0.16 * mouth_w * tx_v,
                        cz + 0.48 * alc.depth_m * iz + 0.16 * mouth_w * tz_v,
                        cy + 0.46 * alc.height_m,
                    ], dtype=np.float64)
                    ok_v, clr_v = sdf_clear(c_try, l_try, min_clear=0.8)
                    ok_m, clr_m = sdf_clear(c_try, mouth_pt, min_clear=0.65)
                    ok_f, clr_f = sdf_clear(c_try, floor_mid_pt, min_clear=0.55)
                    if ok_v and ok_m and ok_f and sdf_val(float(c_try[0]), float(c_try[1]), float(c_try[2])) > 1.2:
                        cam_zup, look_zup = c_try, l_try
                        print(
                            f"  [hero cam] dist={dist_out:.0f}m lat={lat_off:+.1f}m z={c_try[2]:.1f}m "
                            f"(floor={fl_c:.1f}m, cy={cy:.1f}m, slope={sl_c:.1f}deg, clr_v={clr_v:.2f}m, clr_m={clr_m:.2f}m)",
                            flush=True,
                        )
                        break
                if cam_zup is not None:
                    break
            if cam_zup is not None:
                break
        assert cam_zup is not None and look_zup is not None, "Could not place clear eye-level hero camera"

        # 5) Scatter strictly floor-grounded weathered sandstone slabs along alcove flanks (leaving clean sandy floor to cavern mouth!)
        rng_b = np.random.default_rng(seed + 555)
        b_centers, b_widths = [], []
        for u_b in np.linspace(-18.0, 20.0, 11):
            for w_b in np.linspace(-26.0, 26.0, 10):
                uj = float(u_b + rng_b.uniform(-1.6, 1.6))
                wj = float(w_b + rng_b.uniform(-2.0, 2.0))
                # Keep a natural open sandy footpath leading straight toward the dark inner cavern mouth
                if abs(wj - mouth_w * 0.65) < 5.5 and -8.0 < uj < 16.0:
                    continue
                bx = cx + uj * ix + wj * tx_v
                by = cz + uj * iz + wj * tz_v
                zf, sl_b = sdf_floor_slope_deg(bx, by, z_start=cy + 0.50 * alc.height_m)
                if zf is None or sl_b > 22.0 or zf > cy + 7.5:
                    continue
                if math.hypot(bx - float(cam_zup[0]), by - float(cam_zup[1])) < 11.0:
                    continue
                b_centers.append([bx, by, zf])
                b_widths.append(float(rng_b.uniform(3.2, 7.0)))

        boulders_ply = None
        if b_centers:
            def _safe_talus_floor(bx: float, by: float) -> float | None:
                zf, sl_f = sdf_floor_slope_deg(bx, by, z_start=cy + 0.50 * alc.height_m)
                if zf is None or sl_f > 25.0 or zf > cy + 8.0:
                    return None
                return zf

            boulders_ply = generate_breakdown_boulders_ply(
                np.asarray(b_centers),
                np.asarray(b_widths),
                out_dir / "unified_hero_boulders.ply",
                seed=seed + 777,
                avoid_xyz=cam_zup,
                clear=10.5,
                rough=0.095,
                floor_fn=_safe_talus_floor,
                aspect_tall=0.88,
                embed_frac=0.28,
            )

        # 6) Recenter Cycles render inputs around `(cx, cz, 0.0)` so Metal GPU float32 ray/micropolygon precision
        #    is sub-millimeter (prevents 78 km world-coordinate float32 self-intersection pinholes while keeping `.glb` in world meters!)
        import trimesh

        shift_xy = np.array([cx, cz, 0.0], dtype=np.float64)

        def _recenter_ply(src: Path, dst: Path) -> Path:
            m = trimesh.load(str(src), force="mesh", process=False)
            m.vertices = (np.asarray(m.vertices, dtype=np.float64) - shift_xy).astype(np.float32)
            m.export(str(dst))
            return dst

        ply_local = _recenter_ply(ply_path, out_dir / "unified_hero_rock_local.ply")
        boulders_local = _recenter_ply(boulders_ply, out_dir / "unified_hero_boulders_local.ply") if boulders_ply is not None else None
        rz = dict(np.load(rock_npz))
        rz["origin"] = np.asarray(rz["origin"], dtype=np.float64) - shift_xy
        for k_j, az_j in enumerate(rz["joint_az"]):
            ar = math.radians(float(az_j))
            rz[f"joint{k_j}_pos"] = np.asarray(rz[f"joint{k_j}_pos"], dtype=np.float64) - (cx * math.cos(ar) - cz * math.sin(ar))
        rock_local = out_dir / "unified_hero_rock_local.npz"
        np.savez_compressed(rock_local, **rz)

        # Golden afternoon Colorado Plateau sun raking obliquely across the stratified sandstone brow & cliff!
        out_u = np.array([-ix, -iz], dtype=np.float64)
        side_s = np.array([tx_v, tz_v], dtype=np.float64)
        sun_side = 1.0 if (np.dot(cam_zup[:2] - np.array([cx, cz]), side_s) <= 0.0) else -1.0
        sun_dir = np.array([
            out_u[0] * 0.62 + sun_side * side_s[0] * 0.46,
            out_u[1] * 0.62 + sun_side * side_s[1] * 0.46,
            0.63,
        ], dtype=np.float64)
        sun_dir /= np.linalg.norm(sun_dir)
        sun_el = math.asin(float(sun_dir[2]))
        sun_rot = math.atan2(-float(sun_dir[0]), -float(sun_dir[1]))
        sun_pos_loc = (np.array([0.0, 0.0, cy + 12.0]) + sun_dir * 800.0).tolist()

        cycles_png = out_dir / "unified_hero_3d_cycles.png"
        meshes = [{"path": str(ply_local), "displace": True, "pixel": 1.45, "smooth": True}]
        if boulders_local is not None:
            meshes.append({"path": str(boulders_local), "material": "limestone", "smooth_angle": 56.0})

        job = {
            "resolution": [1280, 800],
            "samples": 96,
            "bounces": 8,
            "dicing_rate": 2.0,
            "max_subdivisions": 7,
            "exposure": -1.3,
            "out": str(cycles_png),
            "rock": str(rock_local),
            "world": {
                "type": "sky",
                "strength": 0.14,
                "params": {"sun_elevation": sun_el, "sun_rotation": sun_rot},
            },
            "camera": {
                "type": "PERSP",
                "lens": 20.0,
                "location": (cam_zup - shift_xy).tolist(),
                "look_at": (look_zup - shift_xy).tolist(),
                "clip": [0.2, 14000.0],
            },
            "lights": [
                {
                    "type": "SUN",
                    "location": sun_pos_loc,
                    "look_at": [0.0, 0.0, cy + 10.0],
                    "energy": 7.8,
                    "angle_deg": 0.65,
                    "color": [1.0, 0.90, 0.74],
                },
            ],
            "material_params": {
                "limestone": {
                    "fracture": 0.36,
                    "partings": 0.22,
                    "patina": 0.44,
                    "mottle": 0.28,
                    "streaks": 0.52,
                    "streak_color": [0.05, 0.035, 0.03],
                    "dry_dust": 0.0,
                    "roughness": 0.88,
                    "grain_bump": 0.30,
                    "sediment": [0.43, 0.25, 0.14],
                    "sediment_strength": 0.56,
                    "bed_tones": [
                        [0.54, 0.24, 0.12],
                        [0.50, 0.22, 0.11],
                        [0.46, 0.20, 0.10],
                        [0.42, 0.18, 0.09],
                    ],
                    "tones": [
                        [0.52, 0.23, 0.12],
                        [0.48, 0.21, 0.11],
                        [0.44, 0.19, 0.10],
                        [0.47, 0.20, 0.10],
                        [0.41, 0.18, 0.09],
                    ],
                },
            },
            "meshes": meshes,
        }
        _, dt_cycles = run_cycles_metered(job, out_dir / "unified_hero_cycles.json", meter_target=0.35, probe=True)
        print(f"  [cycles hero] rendered {cycles_png.name} (1280x800, 96 spp) in {dt_cycles:.1f}s", flush=True)

        # 7) Build 4-Panel Multi-Scale Zoom-In Sheet linking Macro -> 30 m -> 1.875 m -> 0.469 m + Alcove/Karst/Cam overlay!
        t_ms = time.perf_counter()
        multiscale_png = out_dir / "unified_hero_multiscale.png"
        _render_multiscale_sheet(uw, att, alc, cam_zup, look_zup, multiscale_png)
        dt_ms = time.perf_counter() - t_ms
        print(f"  [multiscale sheet] rendered {multiscale_png.name} in {dt_ms:.1f}s", flush=True)

        # Copy both hero PNGs into parent brain artifact directory
        copied = {}
        if copy_to_brain and BRAIN_ART_DIR.is_dir():
            for src in (multiscale_png, cycles_png):
                dst = BRAIN_ART_DIR / src.name
                shutil.copy2(src, dst)
                copied[src.name] = str(dst)

        report = {
            "preset": preset if geotiff is None else str(geotiff),
            "seed": seed,
            "hero_center_m": [round(hero_cx, 1), round(hero_cy, 1)],
            "volumetric": att.summary(),
            "hero_alcove": {
                "center_world": [round(v, 2) for v in alc.center_world],
                "inward_xz": [round(v, 3) for v in alc.inward_xz],
                "depth_m": round(alc.depth_m, 1),
                "width_m": round(alc.width_m, 1),
                "height_m": round(alc.height_m, 1),
                "caprock_m": round(caprock_est, 1),
            },
            "glb": {
                "path": str(glb_path),
                "watertight": bool(chunk["glb_watertight"]),
                "vertices": int(chunk["glb_vertices"]),
                "faces": int(chunk["glb_faces"]),
                "bytes": int(chunk["glb_bytes"]),
            },
            "outputs": {
                "multiscale_png": str(multiscale_png),
                "cycles_png": str(cycles_png),
                "brain_copies": copied,
            },
            "timings": {
                "total_s": round(time.perf_counter() - t_total, 2),
                "attach_s": round(dt_att, 2),
                "cycles_render_s": round(dt_cycles, 2),
                "multiscale_s": round(dt_ms, 2),
                "streamer": uw.timing_summary(),
            },
        }
        (out_dir / "unified_hero_report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(f"HERO SHOWCASE COMPLETE in {report['timings']['total_s']:.1f}s -> {out_dir}", flush=True)
        return report
    finally:
        uw.close()


def selftest() -> None:
    """Fast end-to-end verification of `UnifiedWorld` (fictional multi-biome + biome-aware volumetric attachment + watertight GLB)."""
    import tempfile

    print("=== UnifiedWorld Selftest (Stage 1..6 Unified Engine + Watertight GLB) ===", flush=True)
    with UnifiedWorld.from_preset("valdris_divide", size=128, seed=42, mode_30m="unified_neural") as uw:
        cx, cy = uw.find_hero_river_canyon()
        h30, _, _ = uw.query_centered(30.0, cx, cy, 256)
        h75, _, _ = uw.query_centered(7.5, cx, cy, 256)
        h2, _, _ = uw.query_centered(1.875, cx, cy, 256)
        h05, _, _ = uw.query_centered(0.46875, cx, cy, 256)
        assert all(np.isfinite(a).all() for a in (h30, h75, h2, h05))
        att = uw.attach_volumetric_features(cx, cy, span_m=1920.0, dx_m=7.5, max_alcoves=4, seed=505)
        assert att.cave_tile.stats.passages_km > 1.0, f"Expected karst caves, got {att.summary()}"
        assert att.hero_alcove is not None, f"Expected cliff alcove, got {att.summary()}"
        ax, ay, az = att.hero_alcove.center_world
        box = (ax - 48.0, ay - 14.0, az - 48.0, ax + 48.0, ay + att.hero_alcove.height_m + 26.0, az + 48.0)
        with tempfile.TemporaryDirectory() as td:
            res = att.export_unified_chunk(box, Path(td) / "test_unified.glb", fine_dx_m=1.875, step_m=1.25)
            assert res["glb_watertight"] and res["glb_faces"] > 500, f"Bad GLB: {res}"
        print(f"  OK UnifiedWorld valdris_divide: {json.dumps(att.summary())} | glb_wt={res['glb_watertight']} ({res['glb_faces']} tris)")
    print("PASS: UnifiedWorld selftest succeeded!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--hero-showcase", action="store_true")
    ap.add_argument("--preset", default="valdris_divide", help="World960 preset (default: valdris_divide)")
    ap.add_argument("--geotiff", type=Path, default=None, help="Optional real-Earth USGS 3DEP GeoTIFF path")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_HERO_DIR)
    a = ap.parse_args()

    if a.selftest:
        selftest()
    if a.hero_showcase:
        build_hero_showcase(preset=a.preset, geotiff=a.geotiff, seed=a.seed, out_dir=a.out_dir)


if __name__ == "__main__":
    main()
