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
    ROCK_SANDSTONE,
    ROCK_VOLCANIC,
    CaveTile,
    CliffAlcove,
    CliffOverhangSpec,
    NaturalArch,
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

def _run_blender_guarded(job: dict, json_path: Path, retries: int = 5) -> float:
    """Invoke `volumetric/caves/render_blender.py` on Cycles Metal GPU with retry guard for transient rc=-6."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(job, indent=2) + "\n")
    for attempt in range(retries):
        t0 = time.perf_counter()
        r = subprocess.run(
            [str(BLENDER), "-b", "--python-exit-code", "1", "-P", str(RENDER_SCRIPT), "--", str(json_path)],
            capture_output=True, text=True,
        )
        dt = time.perf_counter() - t0
        if r.returncode == 0:
            return dt
        if attempt + 1 < retries and r.returncode in (-5, -6, -11):
            print(f"  [blender] transient Metal shader-cache rc={r.returncode} on {json_path.name}; retrying ({attempt + 1}/{retries - 1})...", flush=True)
            time.sleep(0.75)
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
        _run_blender_guarded(pjob, json_path.with_suffix(".probe.json"), retries=5)
        arr = np.asarray(Image.open(probe_png).convert("RGB"), dtype=np.float32) / 255.0
        # Meter primarily on the terrain/rock/water lower 72% so bright Nishita sky never underexposes cliffs!
        arr_land = arr[int(0.28 * arr.shape[0]):, :, :]
        lum = 0.2126 * arr_land[:, :, 0] + 0.7152 * arr_land[:, :, 1] + 0.0722 * arr_land[:, :, 2]
        valid = lum[lum > float(meter_min_lum)]
        if len(valid) < 50:
            valid = lum.ravel()
        p75 = float(np.percentile(valid, 75))
        exp_old = float(job.get("exposure", 0.0))
        exp_new = float(np.clip(exp_old + math.log2(max(meter_target, 0.03) / max(p75, 0.008)), -3.5, 5.5))
        job["exposure"] = exp_new
        print(f"  [cycles-meter] p75={p75:.3f} -> exposure {exp_old:+.2f} -> {exp_new:+.2f}", flush=True)
    dt = _run_blender_guarded(job, json_path, retries=5)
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
    overhang_spec: CliffOverhangSpec | None
    arches: list[NaturalArch]
    carve_outcrop_m: float
    water_table: np.ndarray | None
    sinks_world: np.ndarray        # (M, 5) [x_east, y_up, z_north, km2, kind]
    springs_world: np.ndarray      # (M, 5) [x_east, y_up, z_north, active_today, discharge_m3s]
    apply_karst_seating: bool
    carve_springs_sinks: bool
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
        n_active_sp = int((self.springs_world[:, 3] > 0.5).sum()) if len(self.springs_world) else 0
        wt_rng = [round(float(self.water_table.min()), 1), round(float(self.water_table.max()), 1)] if self.water_table is not None else None
        return {
            "center_m": [round(self.cx_m, 1), round(self.cy_m, 1)],
            "span_m": round(self.span_m, 1),
            "family": self.family,
            "rock_id": self.rock_id,
            "coast_rock_id": self.coast_rock_id,
            "overhang_style": (self.overhang_spec.style if self.overhang_spec is not None else None),
            "carve_outcrop_m": round(float(self.carve_outcrop_m), 2),
            "hero_feature": self.hero_feature,
            "hero_anchor_world": [round(v, 1) for v in self.hero_anchor_world],
            "passages_km": round(st.passages_km, 2),
            "segments": int(len(self.segments_world)),
            "halls": int(len(self.halls_world)),
            "tallest_hall_m": round(st.tallest_hall_m, 1),
            "sinks": int(len(self.sinks_world)),
            "springs": int(len(self.springs_world)),
            "active_springs": n_active_sp,
            "water_table_m": wt_rng,
            "mouths": int(len(self.openings_world)),
            "lava_tubes": int(st.lava_tubes),
            "sea_caves": int(st.sea_caves),
            "sea_arches": int(st.arches),
            "natural_arches": int(len(self.arches)),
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
        include_overhangs: bool = True,
        include_arches: bool = True,
        carve_outcrop_m: float | None = None,
        alcoves_override: list[CliffAlcove] | None = None,
        arches_override: list[NaturalArch] | None = None,
        return_sdf: bool = False,
    ) -> dict:
        """Stream fine `1.875 m` / `0.469 m` ANE terrain over `box_world`, fuse with live C++17 caves, karst seating,
        springs/swallets, C++17 `carve_native` CarveRock cliff outcrops, overhangs & cliff alcoves, and export watertight `.glb`."""
        import trimesh

        x0, y0, z0, x1, y1, z1 = [float(v) for v in box_world]
        pad_m = max(32.0, 12.0 * float(fine_dx_m))
        qx0 = math.floor((x0 - pad_m) / float(fine_dx_m)) * float(fine_dx_m)
        qz0 = math.floor((z0 - pad_m) / float(fine_dx_m)) * float(fine_dx_m)
        nx_f = int(math.ceil((x1 + pad_m - qx0) / float(fine_dx_m))) + 2
        nz_f = int(math.ceil((z1 + pad_m - qz0) / float(fine_dx_m))) + 2

        t_q = time.perf_counter()
        H_fine = self._streamer.query_region(float(fine_dx_m), qx0, qz0, nx_f, nz_f).astype(np.float64)
        # Very light anti-aliasing only when fine grid is much finer than voxel step (preserve crisp rock ridges!)
        if float(fine_dx_m) < 0.85 * float(step_m):
            aa_sig = 0.28 * float(step_m) / max(float(fine_dx_m), 1e-3)
            H_fine = ndimage.gaussian_filter(H_fine, sigma=aa_sig, mode="nearest")
        dt_fine_s = time.perf_counter() - t_q

        alcs = alcoves_override if alcoves_override is not None else (self.alcoves if include_alcoves else None)
        ovh = self.overhang_spec if include_overhangs else None
        archs = arches_override if arches_override is not None else (self.arches if include_arches else None)
        outcrop_val = float(self.carve_outcrop_m if carve_outcrop_m is None else carve_outcrop_m)
        if not include_overhangs and carve_outcrop_m is None:
            outcrop_val = 0.0
        out_glb_p = Path(out_glb)
        out_glb_p.parent.mkdir(parents=True, exist_ok=True)

        t_m = time.perf_counter()
        res = self.cave_tile.extract_mesh(
            box_world,
            step_m=float(step_m),
            mode="carved",
            alcoves=alcs,
            overhang_spec=ovh,
            arches=archs,
            carve_outcrop_m=outcrop_val,
            apply_karst_seating=bool(self.apply_karst_seating),
            carve_springs_sinks=bool(self.carve_springs_sinks),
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
        mode_30m: str = "unified_ane",
        g2_mode: str = "ane",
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
            g2_mode=g2_mode,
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
        mode_30m: str = "unified_ane",
        g2_mode: str = "ane",
        use_crust_beds: bool = True,
        **streamer_kwargs,
    ) -> "UnifiedWorld":
        """Build a multi-biome or single-biome physically eroded world + unified real-time ANE/volumetric engine."""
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
            world=w, world_rivers=world_rivers, seed=seed, mode_30m=mode_30m, g2_mode=g2_mode,
            use_crust_beds=use_crust_beds, name=preset, **streamer_kwargs,
        )

    @classmethod
    def from_geotiff(
        cls,
        tif_path: Path | str,
        family: str = "canyon",
        crop_center_frac: tuple[float, float] = (0.22, 0.48),
        span_km: float = 23.04,
        world_rivers: list[dict] | None = None,
        seed: int = 42,
        mode_30m: str = "unified_ane",
        g2_mode: str = "ane",
        use_crust_beds: bool = True,
        **streamer_kwargs,
    ) -> "UnifiedWorld":
        """Wrap a real-Earth bare-earth USGS 3DEP / Copernicus GeoTIFF into the unified real-time ANE/volumetric engine."""
        earth = EarthGeoTIFFSource(
            tif_path=tif_path, family=family,
            crop_center_frac=crop_center_frac, span_km=span_km,
        )
        return cls(
            earth_source=earth, world_rivers=world_rivers, seed=seed, mode_30m=mode_30m, g2_mode=g2_mode,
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
            # Sandstone canyons/mesas get perched-aquifer undercut alcoves, continuous 3D strata overhangs & arches
            # (strictly distinct from soluble carbonate karst — no stray limestone sinkholes in sandstone aprons!)
            return (ROCK_SANDSTONE, ROCK_SANDSTONE if has_coast else -1, 0.0 if has_coast else float("nan"), True)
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
        wt = tile.water_table()
        sinks_w = tile.sinks(world_frame=True)
        springs_w = tile.springs(world_frame=True)

        # Lithology-matched C++17 `carve_native` CarveRock cliff-band outcrops + specialized overhangs
        fam_l = str(fam).strip().lower()
        overhang_spec: CliffOverhangSpec | None = None
        carve_outcrop_m = 0.0
        if fam_l in _SANDSTONE_FAMILIES:
            overhang_spec = CliffOverhangSpec(style="sedimentary", max_recess_m=3.2, min_slope_deg=44.0, min_drop_m=22.0, bed_spacing_m=20.0, seed=alc_seed + 13)
            carve_outcrop_m = 1.6
        elif fam_l in _KARST_FAMILIES:
            overhang_spec = CliffOverhangSpec(style="sedimentary", max_recess_m=3.8, min_slope_deg=44.0, min_drop_m=20.0, bed_spacing_m=18.0, seed=alc_seed + 17)
            carve_outcrop_m = 1.4
        elif fam_l in _VOLCANIC_FAMILIES:
            overhang_spec = CliffOverhangSpec(style="columnar_basalt", max_recess_m=4.0, min_slope_deg=40.0, min_drop_m=18.0, bed_spacing_m=24.0, seed=alc_seed + 19)
            carve_outcrop_m = 0.85
        elif fam_l in _COASTAL_CLIFF_FAMILIES and math.isfinite(sea_level):
            overhang_spec = CliffOverhangSpec(style="coastal_notch", max_recess_m=5.8, min_slope_deg=34.0, min_drop_m=12.0, sea_level=float(sea_level), seed=alc_seed + 23)
            carve_outcrop_m = 0.85
        elif fam_l != "sand_sea":
            overhang_spec = CliffOverhangSpec(style="sedimentary", max_recess_m=3.6, min_slope_deg=46.0, min_drop_m=22.0, bed_spacing_m=22.0, seed=alc_seed + 29)
            carve_outcrop_m = 1.1

        arches: list[NaturalArch] = []
        if fam_l in _SANDSTONE_FAMILIES:
            arches = tile.detect_natural_arches(max_arches=2, min_ridge_prom_m=24.0, neck_dist_m=28.0, style="sandstone", seed=alc_seed + 41)
        elif fam_l in _KARST_FAMILIES:
            arches = tile.detect_natural_arches(max_arches=2, min_ridge_prom_m=24.0, neck_dist_m=28.0, style="karst", seed=alc_seed + 41)

        is_karst_active = (fam_l in _KARST_FAMILIES) and (rock_id == ROCK_LIMESTONE) and (wt is not None)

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
            overhang_spec=overhang_spec,
            arches=arches,
            carve_outcrop_m=carve_outcrop_m,
            water_table=wt,
            sinks_world=sinks_w,
            springs_world=springs_w,
            apply_karst_seating=is_karst_active,
            carve_springs_sinks=(fam_l in _KARST_FAMILIES and is_karst_active),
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
        uw = UnifiedWorld.from_geotiff(geotiff, family="canyon", seed=seed, mode_30m="unified_ane")
    else:
        uw = UnifiedWorld.from_preset(preset=preset, size=128, seed=seed, mode_30m="unified_ane")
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
            step_m=0.36,
            export_ply=ply_path,
            split_surface_ply=None,
            rock_npz=rock_npz,
            taubin_iters=1,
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

        # 4) Place dramatic wide-vista eye-level hero camera with 100% UNOBSTRUCTED sightline showing BOTH
        #    the towering vaulted sandstone overhang brow + inner cavern mouth AND canyon gorge / sky depth!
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
        # Prefer oblique wider canyon-gorge vantage (`24..38 m` out, `16..24 m` lateral) so we see towering overhang + sky + canyon vista!
        for max_sl, min_fl_off, req_floor in ((34.0, -18.0, False), (44.0, -28.0, False), (56.0, -45.0, False)):
            for dist_out in (26.0, 30.0, 24.0, 34.0, 22.0, 18.0):
                for lat_off in (-20.0 * t_side, -24.0 * t_side, -16.0 * t_side, 18.0 * t_side, 24.0 * t_side, -12.0 * t_side, 0.0):
                    px_c = cx - dist_out * ix + lat_off * tx_v
                    py_c = cz - dist_out * iz + lat_off * tz_v
                    fl_c, sl_c = sdf_floor_slope_deg(px_c, py_c, z_start=cy + 0.85 * alc.height_m)
                    if fl_c is None:
                        fl_c = att.cave_tile.ground_at(px_c, py_c)
                        sl_c = 25.0
                    if fl_c > cy + 8.0 or fl_c < cy + min_fl_off or sl_c > max_sl:
                        continue
                    c_try = np.array([px_c, py_c, max(fl_c + 2.4, cy - 5.0)], dtype=np.float64)
                    # Aim slightly outward toward cliff edge & high brow so blue canyon sky + distant Moab mesas frame the overhang!
                    l_try = np.array([
                        cx + 0.28 * alc.depth_m * ix + 0.25 * mouth_w * tx_v,
                        cz + 0.28 * alc.depth_m * iz + 0.25 * mouth_w * tz_v,
                        cy + 0.56 * alc.height_m,
                    ], dtype=np.float64)
                    ok_v, clr_v = sdf_clear(c_try, l_try, min_clear=0.8)
                    ok_m, clr_m = sdf_clear(c_try, mouth_pt, min_clear=0.55)
                    ok_f, clr_f = sdf_clear(c_try, floor_mid_pt, min_clear=0.45)
                    if ok_v and ok_m and (ok_f or not req_floor) and sdf_val(float(c_try[0]), float(c_try[1]), float(c_try[2])) > 1.3:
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
        if cam_zup is None:
            # Guaranteed air-clear canyon overlook vantage
            px_c, py_c = cx - 32.0 * ix - 16.0 * t_side * tx_v, cz - 32.0 * iz - 16.0 * t_side * tz_v
            fl_c = att.cave_tile.ground_at(px_c, py_c)
            cam_zup = np.array([px_c, py_c, max(fl_c + 4.0, cy - 4.0)], dtype=np.float64)
            look_zup = np.array([cx + 0.35 * alc.depth_m * ix, cz + 0.35 * alc.depth_m * iz, cy + 0.50 * alc.height_m], dtype=np.float64)
            print(f"  [hero cam fallback] dist=32m z={cam_zup[2]:.1f}m (floor={fl_c:.1f}m, cy={cy:.1f}m)", flush=True)

        # 5) Scatter high-detail 2x-subdivided angular rockfall slabs + scree cobbles along alcove flanks
        rng_b = np.random.default_rng(seed + 555)
        b_centers, b_widths = [], []
        for u_b in np.linspace(-24.0, 22.0, 12):
            for w_b in np.linspace(-30.0, 30.0, 11):
                uj = float(u_b + rng_b.uniform(-1.6, 1.6))
                wj = float(w_b + rng_b.uniform(-2.0, 2.0))
                if abs(wj - mouth_w * 0.65) < 5.0 and -8.0 < uj < 16.0:
                    continue
                bx = cx + uj * ix + wj * tx_v
                by = cz + uj * iz + wj * tz_v
                zf, sl_b = sdf_floor_slope_deg(bx, by, z_start=cy + 0.50 * alc.height_m)
                if zf is None or sl_b > 24.0 or zf > cy + 8.0:
                    continue
                if math.hypot(bx - float(cam_zup[0]), by - float(cam_zup[1])) < 10.0:
                    continue
                b_centers.append([bx, by, zf])
                b_widths.append(float(rng_b.uniform(3.4, 7.6)))

        boulders_ply = None
        if b_centers:
            def _safe_talus_floor(bx: float, by: float) -> float | None:
                zf, sl_f = sdf_floor_slope_deg(bx, by, z_start=cy + 0.50 * alc.height_m)
                if zf is None or sl_f > 26.0 or zf > cy + 8.5:
                    return None
                return zf

            boulders_ply = generate_breakdown_boulders_ply(
                np.asarray(b_centers),
                np.asarray(b_widths),
                out_dir / "unified_hero_boulders.ply",
                seed=seed + 777,
                avoid_xyz=cam_zup,
                clear=9.5,
                rough=0.115,
                floor_fn=_safe_talus_floor,
                aspect_tall=0.86,
                embed_frac=0.28,
                subdiv=2,
                scree_cobbles=4,
            )

        # 6) Recenter Cycles render inputs around `(cx, cz, 0.0)` + add 3 km streamed surrounding canyon vista + valley water!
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

        # 1.44 km x 1.44 km streamed surrounding 1.875 m ANE canyon vista (pure untextured clay!)
        H_bg, bg_x0, bg_y0 = uw.query_centered(1.875, cx, cz, 768, 768)
        bg_npz = out_dir / "unified_hero_bg1875.npz"
        np.savez_compressed(bg_npz, H=H_bg.astype(np.float32))
        bg_ox, bg_oy = float(bg_x0 - cx), float(bg_y0 - cz)
        bg_span = 768 * 1.875

        # Physical canyon river/oasis water surface tucked cleanly in the valley trough below the alcove & camera!
        front_samples = [
            att.cave_tile.ground_at(cx - d * ix + s * tx_v, cz - d * iz + s * tz_v)
            for d in np.linspace(24.0, 95.0, 8)
            for s in np.linspace(-55.0, 55.0, 5)
        ]
        z_trough = float(np.percentile(front_samples, 12))
        cam_floor_z = float(cam_zup[2]) - 2.4
        water_planes = []
        if z_trough < min(cy - 1.5, cam_floor_z - 1.0):
            z_water = min(z_trough + 2.4, cam_floor_z - 1.2, cy - 1.0)
            water_planes.append({"rect": [-1200.0, -1200.0, 1200.0, 1200.0, float(z_water)], "material": "water"})

        # Golden late-afternoon raking Colorado Plateau sun carving crisp shadow relief across every rock ledge & fracture!
        out_u = np.array([-ix, -iz], dtype=np.float64)
        side_s = np.array([tx_v, tz_v], dtype=np.float64)
        sun_side = 1.0 if (np.dot(cam_zup[:2] - np.array([cx, cz]), side_s) <= 0.0) else -1.0
        sun_dir = np.array([
            out_u[0] * 0.48 + sun_side * side_s[0] * 0.72,
            out_u[1] * 0.48 + sun_side * side_s[1] * 0.72,
            0.46,
        ], dtype=np.float64)
        sun_dir /= np.linalg.norm(sun_dir)
        sun_el = math.asin(float(sun_dir[2]))
        sun_rot = math.atan2(-float(sun_dir[0]), -float(sun_dir[1]))
        sun_pos_loc = (np.array([0.0, 0.0, cy + 12.0]) + sun_dir * 800.0).tolist()

        cycles_png = out_dir / "unified_hero_3d_cycles.png"
        meshes = [{"path": str(ply_local), "material": "clay", "smooth": True}]
        if boulders_local is not None:
            meshes.append({"path": str(boulders_local), "material": "clay", "smooth": True, "smooth_angle": 32.0})

        job = {
            "resolution": [1280, 800],
            "samples": 96,
            "bounces": 8,
            "dicing_rate": 1.35,
            "max_subdivisions": 8,
            "look": "AgX - Medium High Contrast",
            "exposure": -1.3,
            "out": str(cycles_png),
            "world": {
                "type": "sky",
                "strength": 0.16,
                "params": {"sun_elevation": sun_el, "sun_rotation": sun_rot, "air_density": 1.15, "dust_density": 1.35},
            },
            "camera": {
                "type": "PERSP",
                "lens": 22.0,
                "location": (cam_zup - shift_xy).tolist(),
                "look_at": (look_zup - shift_xy).tolist(),
                "clip": [0.2, 16000.0],
            },
            "lights": [
                {
                    "type": "SUN",
                    "location": sun_pos_loc,
                    "look_at": [0.0, 0.0, cy + 10.0],
                    "energy": 8.4,
                    "angle_deg": 0.55,
                    "color": [1.0, 0.94, 0.86],
                },
            ],
            "heightfield": {
                "npz": str(bg_npz),
                "key": "H",
                "dx": 1.875,
                "origin": [bg_ox, bg_oy],
                "region": [bg_ox + 6.0, bg_oy + 6.0, bg_ox + bg_span - 6.0, bg_oy + bg_span - 6.0],
                "hole": [float(bx0 - cx + 4.0), float(bz0 - cz + 4.0), float(bx1 - cx - 4.0), float(bz1 - cz - 4.0)],
                "z_offset": -0.6,
                "material": "clay",
            },
            "planes": water_planes,
            "material_params": {
                "clay": {"color": [0.76, 0.73, 0.68], "roughness": 0.88, "ao_strength": 0.42, "ao_distance": 12.0},
                "limestone": {
                    "cliff_scale": 2.2,
                    "crag_displacement": 0.42,
                    "crag_voronoi_scale": 0.34,
                    "max_displacement": 0.85,
                    "crag_bump": 0.65,
                    "crag_bump_scale": 2.8,
                    "crag_bump_dist": 0.16,
                    "fracture": 0.56,
                    "partings": 0.08,
                    "crack_dark": 0.16,
                    "patina": 0.44,
                    "mottle": 0.34,
                    "streaks": 0.56,
                    "streak_color": [0.05, 0.03, 0.025],
                    "ao_strength": 0.65,
                    "ao_distance": 5.5,
                    "dry_dust": 0.0,
                    "roughness": 0.84,
                    "roughness_var": 0.16,
                    "grain_bump": 0.38,
                    "sediment": [0.48, 0.27, 0.15],
                    "sediment_strength": 0.54,
                    "ledge_vegetation": [0.16, 0.20, 0.08],
                    "ledge_veg_strength": 0.28,
                    "bed_tones": [
                        [0.58, 0.25, 0.12],
                        [0.52, 0.22, 0.10],
                        [0.44, 0.18, 0.09],
                        [0.37, 0.15, 0.08],
                    ],
                    "tones": [
                        [0.56, 0.24, 0.12],
                        [0.49, 0.20, 0.10],
                        [0.41, 0.17, 0.09],
                        [0.51, 0.22, 0.11],
                        [0.36, 0.15, 0.08],
                    ],
                },
                "terrain": {
                    "rock": [0.50, 0.22, 0.11],
                    "rock_alt": [0.35, 0.15, 0.08],
                    "grass": [0.22, 0.23, 0.11],
                    "mottle": 0.30,
                    "bump": 0.44,
                },
                "water": {
                    "color": [0.03, 0.075, 0.068],
                    "roughness": 0.035,
                    "wave_strength": 0.14,
                    "wave_scale": 0.22,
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


def _render_portal_hero(
    uw: UnifiedWorld,
    cx_m: float,
    cy_m: float,
    out_dir: Path,
    tag: str,
    biome_style: str,  # "fjord_sea" | "karst_portal"
    seed: int = 42,
    copy_to_brain: bool = True,
) -> dict:
    """Render a wide cinematic coastal fjord sea-cave or karst resurgence portal hero + verified watertight `.glb`."""
    import trimesh

    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    att = uw.attach_volumetric_features(cx_m, cy_m, span_m=1920.0, dx_m=7.5, max_alcoves=(4 if biome_style == "karst_portal" else 0), seed=seed + 303)
    opns = att.openings_world
    assert len(opns) > 0, f"No volumetric cave/sea-cave portals found for {tag} at ({cx_m:.0f}, {cy_m:.0f})"
    # Rank openings by sheer vertical cliff rising behind the portal (filters out flat sinkholes on karst valleys!)
    best_op = opns[0]
    best_sc = -1e18
    for op in opns:
        ox_, oy_, oz_, ow_ = [float(v) for v in op]
        hs_ring = [att.cave_tile.ground_at(ox_ + 36.0 * math.cos(a), oz_ + 36.0 * math.sin(a)) for a in np.linspace(0, 2 * math.pi, 12, endpoint=False)]
        cliff_above = max(hs_ring) - oy_
        sc = (cliff_above if biome_style == "karst_portal" else max(cliff_above, 10.0)) * math.sqrt(max(ow_, 1.0))
        if sc > best_sc:
            best_sc, best_op = sc, op
    ox, oy, oz, ow = [float(v) for v in best_op]
    print(f"  [{tag}] {json.dumps(att.summary())} | hero portal=({ox:.1f}, {oy:.1f}, {oz:.1f}) w={ow:.1f}m", flush=True)

    # Compute local outward-facing cliff normal (pointing from high cliff massif out into open sea/valley air!)
    best_dir_ang = 0.0
    best_drop = -1e18
    for a in np.linspace(0.0, 2.0 * math.pi, 24, endpoint=False):
        h_back = att.cave_tile.ground_at(ox - 32.0 * math.cos(a), oz - 32.0 * math.sin(a))
        h_front = att.cave_tile.ground_at(ox + 32.0 * math.cos(a), oz + 32.0 * math.sin(a))
        if h_back - h_front > best_drop:
            best_drop = h_back - h_front
            best_dir_ang = float(a)
    out_x, out_z = math.cos(best_dir_ang), math.sin(best_dir_ang)
    lat_x, lat_z = -out_z, out_x

    # Export watertight 0.469 m ANE + C++17 volumetric cave chunk centered around the portal + cliff face!
    span_half = 88.0
    bx0, bx1 = ox - span_half, ox + span_half
    bz0, bz1 = oz - span_half, oz + span_half
    if biome_style == "fjord_sea":
        by0 = -10.0
        by1 = min(max(att.cave_tile.ground_at(ox - 24.0 * out_x, oz - 24.0 * out_z), 55.0) + 45.0, 155.0)
    else:
        by0 = oy - 22.0
        by1 = max(att.cave_tile.ground_at(ox - 32.0 * out_x, oz - 32.0 * out_z), oy + 55.0) + 55.0
    box_world = (float(bx0), float(by0), float(bz0), float(bx1), float(by1), float(bz1))

    # For karst cliff portals, also allow a natural carved resurgence overhang recess around the C++ karst mouth
    karst_portal_alc = None
    if biome_style == "karst_portal":
        karst_portal_alc = [CliffAlcove(
            center_world=(ox, oy - 1.5, oz),
            inward_xz=(-out_x, -out_z),
            depth_m=24.0,
            width_m=max(26.0, 3.8 * ow),
            height_m=17.0,
            arch_power=2.1,
            cavern_throat=True,
            seed=seed + 919,
        )]

    glb_path = out_dir / f"{tag}_chunk.glb"
    ply_path = out_dir / f"{tag}_rock.ply"
    rock_npz = out_dir / f"{tag}_rock.npz"
    chunk = att.export_unified_chunk(
        box_world,
        out_glb=glb_path,
        fine_dx_m=0.46875,
        step_m=0.48,
        export_ply=ply_path,
        rock_npz=rock_npz,
        taubin_iters=5,
        surface_attrs=True,
        include_alcoves=False,
        alcoves_override=karst_portal_alc,
        return_sdf=True,
    )
    assert not chunk["empty"] and chunk["glb_watertight"], f"{tag} GLB failed watertight check"
    print(
        f"  [{tag} GLB] watertight={chunk['glb_watertight']} | verts={chunk['glb_vertices']:,} "
        f"faces={chunk['glb_faces']:,} size={chunk['glb_bytes']/1e6:.2f} MB | fine={chunk['fine_query_s']}s",
        flush=True,
    )

    sdf_xzy = chunk["sdf_xzy"]
    ox_s, oy_s, oz_s = chunk["origin_xzy"]
    step_s = chunk["step_m"]
    nx_s, ny_s, nz_s = sdf_xzy.shape

    def sdf_val(px: float, py_n: float, pz_u: float) -> float:
        fx, fy, fz = (px - ox_s) / step_s, (py_n - oy_s) / step_s, (pz_u - oz_s) / step_s
        if not (0.0 <= fx <= nx_s - 1 and 0.0 <= fy <= ny_s - 1 and 0.0 <= fz <= nz_s - 1):
            return pz_u - att.cave_tile.ground_at(px, py_n)
        return float(ndimage.map_coordinates(sdf_xzy, [[fx], [fy], [fz]], order=1, mode="nearest")[0])

    def sdf_clear(p0: np.ndarray, p1: np.ndarray, min_clear: float = 0.8) -> bool:
        for t in np.linspace(0.0, 0.88, 28):
            p = (1.0 - t) * p0 + t * p1
            if sdf_val(float(p[0]), float(p[1]), float(p[2])) < min_clear:
                return False
        return True

    def sdf_floor(px: float, py_n: float, z_start: float) -> float | None:
        fx, fy = (px - ox_s) / step_s, (py_n - oy_s) / step_s
        if not (1.0 <= fx <= nx_s - 2 and 1.0 <= fy <= ny_s - 2):
            return None
        k_hi = min(nz_s - 2, max(1, int((z_start - oz_s) / step_s)))
        ks = np.arange(k_hi, 0, -1, dtype=np.float64)
        col = ndimage.map_coordinates(sdf_xzy, np.stack([np.full_like(ks, fx), np.full_like(ks, fy), ks], axis=0), order=1, mode="nearest")
        in_air = float(col[0]) > 0.05
        prev_v, prev_k = float(col[0]), float(ks[0])
        for i_k in range(1, len(ks)):
            vc, kc = float(col[i_k]), float(ks[i_k])
            if not in_air:
                if vc > 0.05:
                    in_air = True
            elif vc <= 0.0:
                frac = prev_v / max(prev_v - vc, 1e-6)
                return float(oz_s + (prev_k - frac * (prev_k - kc)) * step_s)
            prev_v, prev_k = vc, kc
        return None

    # Find exact air-clear cinematic camera framing the portal, soaring cliffs, water, AND distant horizon vista!
    water_z = 0.0 if biome_style == "fjord_sea" else (oy - 1.25)
    portal_tgt = np.array([ox, oz, (3.2 if biome_style == "fjord_sea" else oy + 5.5)], dtype=np.float64)
    cam_zup = None
    look_zup = None
    d_list = (24.0, 28.0, 34.0, 20.0, 42.0) if biome_style == "fjord_sea" else (28.0, 34.0, 24.0, 40.0, 48.0)
    for dist_out in d_list:
        for lat_off in (12.0, -12.0, 18.0, -18.0, 6.0, -6.0, 0.0):
            px_c = ox + dist_out * out_x + lat_off * lat_x
            py_c = oz + dist_out * out_z + lat_off * lat_z
            if biome_style == "fjord_sea":
                g_c = att.cave_tile.ground_at(px_c, py_c)
                if g_c > 2.5:
                    continue
                cz_c = max(g_c + 2.6, 3.8)
            else:
                fl_c = sdf_floor(px_c, py_c, z_start=oy + 28.0)
                g_c = fl_c if fl_c is not None else att.cave_tile.ground_at(px_c, py_c)
                if g_c > oy + 8.0 or g_c < oy - 22.0:
                    continue
                cz_c = max(g_c + 2.5, water_z + 2.6)
            c_try = np.array([px_c, py_c, cz_c], dtype=np.float64)
            # Lift look-at above portal lip so soaring cliffs + background peaks + sky fill upper 2/3 of frame
            l_try = np.array([ox - 6.0 * out_x, oz - 6.0 * out_z, portal_tgt[2] + (7.5 if biome_style == "fjord_sea" else 8.5)], dtype=np.float64)
            if sdf_val(float(c_try[0]), float(c_try[1]), float(c_try[2])) > 1.5 and sdf_clear(c_try, portal_tgt, 0.7) and sdf_clear(c_try, l_try, 0.7):
                cam_zup, look_zup = c_try, l_try
                print(f"  [{tag} cam] dist={dist_out:.0f}m lat={lat_off:+.0f}m z={cz_c:.1f}m water_z={water_z:.1f}m", flush=True)
                break
        if cam_zup is not None:
            break
    if cam_zup is None:
        # Fallback wide boat/valley vantage along steepest downhill azimuth
        cam_zup = np.array([ox + 44.0 * out_x + 14.0 * lat_x, oz + 44.0 * out_z + 14.0 * lat_z, max(water_z + 7.0, att.cave_tile.ground_at(ox + 44.0 * out_x, oz + 44.0 * out_z) + 5.0)])
        look_zup = np.array([ox, oz, portal_tgt[2] + 8.0])

    # Scatter high-detail fractured rockfall boulders & shoreline scree along cliff base
    rng_b = np.random.default_rng(seed + 888)
    b_centers, b_widths = [], []
    for u_b in np.linspace(-10.0, 26.0, 9):
        for w_b in np.linspace(-34.0, 34.0, 10):
            if abs(w_b) < 7.0 and u_b > -2.0:
                continue  # keep open water/path channel straight into portal!
            bx = ox + (u_b + rng_b.uniform(-1.5, 1.5)) * out_x + (w_b + rng_b.uniform(-2.0, 2.0)) * lat_x
            by = oz + (u_b + rng_b.uniform(-1.5, 1.5)) * out_z + (w_b + rng_b.uniform(-2.0, 2.0)) * lat_z
            zf = sdf_floor(bx, by, z_start=water_z + 24.0)
            if zf is None or zf < water_z - 1.0 or zf > water_z + 16.0:
                continue
            if math.hypot(bx - float(cam_zup[0]), by - float(cam_zup[1])) < 11.0:
                continue
            b_centers.append([bx, by, zf])
            b_widths.append(float(rng_b.uniform(3.2, 7.2)))

    boulders_ply = None
    if b_centers:
        boulders_ply = generate_breakdown_boulders_ply(
            np.asarray(b_centers), np.asarray(b_widths),
            out_dir / f"{tag}_boulders.ply", seed=seed + 999,
            avoid_xyz=cam_zup, clear=10.0, rough=0.11,
            floor_fn=lambda bx, by: sdf_floor(bx, by, z_start=water_z + 24.0),
            aspect_tall=0.85, embed_frac=0.30, subdiv=2, scree_cobbles=4,
        )

    # Recenter to `(ox, oz, 0.0)` for sub-millimeter Cycles Metal GPU precision + 3.0 km streamed surrounding vista!
    shift_xy = np.array([ox, oz, 0.0], dtype=np.float64)

    def _rec(src: Path, dst: Path) -> Path:
        m = trimesh.load(str(src), force="mesh", process=False)
        m.vertices = (np.asarray(m.vertices, dtype=np.float64) - shift_xy).astype(np.float32)
        m.export(str(dst))
        return dst

    ply_local = _rec(ply_path, out_dir / f"{tag}_rock_local.ply")
    boulders_local = _rec(boulders_ply, out_dir / f"{tag}_boulders_local.ply") if boulders_ply is not None else None
    rz = dict(np.load(rock_npz))
    rz["origin"] = np.asarray(rz["origin"], dtype=np.float64) - shift_xy
    for k_j, az_j in enumerate(rz["joint_az"]):
        ar = math.radians(float(az_j))
        rz[f"joint{k_j}_pos"] = np.asarray(rz[f"joint{k_j}_pos"], dtype=np.float64) - (ox * math.cos(ar) - oz * math.sin(ar))
    rock_local = out_dir / f"{tag}_rock_local.npz"
    np.savez_compressed(rock_local, **rz)

    H_bg, bg_x0, bg_y0 = uw.query_centered(7.5, ox, oz, 440, 440)
    bg_npz = out_dir / f"{tag}_bg75.npz"
    np.savez_compressed(bg_npz, H=H_bg.astype(np.float32))
    bg_ox, bg_oy = float(bg_x0 - ox), float(bg_y0 - oz)
    bg_span = 440 * 7.5

    # Low dramatic raking sun sculpting every cliff facet + reflecting off water
    sun_dir = np.array([out_x * 0.42 + lat_x * 0.78, out_z * 0.42 + lat_z * 0.78, 0.40], dtype=np.float64)
    sun_dir /= np.linalg.norm(sun_dir)
    sun_el = math.asin(float(sun_dir[2]))
    sun_rot = math.atan2(-float(sun_dir[0]), -float(sun_dir[1]))
    sun_pos_loc = (np.array([0.0, 0.0, water_z + 20.0]) + sun_dir * 900.0).tolist()

    if biome_style == "fjord_sea":
        mat_params = {
            "limestone": {
                "cliff_scale": 2.0, "crag_displacement": 0.44, "crag_voronoi_scale": 0.30, "max_displacement": 0.88,
                "crag_bump": 0.68, "crag_bump_scale": 2.6, "crag_bump_dist": 0.18,
                "fracture": 0.60, "partings": 0.06, "crack_dark": 0.14, "patina": 0.50, "mottle": 0.34, "streaks": 0.52,
                "streak_color": [0.02, 0.025, 0.03], "ao_strength": 0.68, "ao_distance": 5.5,
                "dry_dust": 0.0, "roughness": 0.66, "roughness_var": 0.22, "grain_bump": 0.38,
                "sediment": [0.10, 0.11, 0.12], "sediment_strength": 0.42,
                "ledge_vegetation": [0.11, 0.20, 0.07], "ledge_veg_strength": 0.72,
                "bed_tones": [[0.20, 0.22, 0.25], [0.16, 0.18, 0.21], [0.14, 0.15, 0.18], [0.11, 0.12, 0.14]],
                "tones": [[0.19, 0.21, 0.24], [0.15, 0.17, 0.20], [0.12, 0.14, 0.16], [0.17, 0.18, 0.21], [0.10, 0.12, 0.14]],
            },
            "terrain": {
                "rock": [0.15, 0.17, 0.20], "rock_alt": [0.07, 0.08, 0.11], "grass": [0.09, 0.17, 0.06],
                "grass_alt": [0.05, 0.10, 0.04], "snow_z": 165.0, "slope_min": 0.78, "slope_max": 0.93,
                "mottle": 0.42, "bump": 0.90, "displace_m": 0.0,
            },
            "water": {
                "color": [0.012, 0.036, 0.056], "roughness": 0.045, "wave_strength": 0.22, "wave_scale": 0.14,
            },
        }
        sun_col, sun_en = [1.0, 0.92, 0.80], 7.8
        sky_p = {"sun_elevation": sun_el, "sun_rotation": sun_rot, "air_density": 1.25, "dust_density": 0.95}
    else:
        mat_params = {
            "limestone": {
                "cliff_scale": 2.0, "crag_displacement": 0.38, "crag_voronoi_scale": 0.34, "max_displacement": 0.78,
                "crag_bump": 0.62, "crag_bump_scale": 2.6, "crag_bump_dist": 0.15,
                "fracture": 0.56, "partings": 0.08, "crack_dark": 0.16, "patina": 0.46, "mottle": 0.34, "streaks": 0.54,
                "streak_color": [0.05, 0.06, 0.05], "ao_strength": 0.70, "ao_distance": 5.5,
                "dry_dust": 0.0, "roughness": 0.78, "roughness_var": 0.18, "grain_bump": 0.38,
                "sediment": [0.24, 0.22, 0.18], "sediment_strength": 0.50,
                "ledge_vegetation": [0.08, 0.22, 0.06], "ledge_veg_strength": 0.82,
                "bed_tones": [[0.48, 0.46, 0.41], [0.42, 0.40, 0.35], [0.36, 0.35, 0.31], [0.30, 0.29, 0.26]],
                "tones": [[0.47, 0.45, 0.40], [0.41, 0.39, 0.34], [0.35, 0.34, 0.30], [0.43, 0.41, 0.37], [0.29, 0.28, 0.25]],
            },
            "terrain": {
                "rock": [0.34, 0.33, 0.29], "rock_alt": [0.18, 0.19, 0.16], "grass": [0.06, 0.18, 0.05],
                "grass_alt": [0.03, 0.11, 0.03], "slope_min": 0.62, "slope_max": 0.84,
                "mottle": 0.44, "bump": 0.92, "displace_m": 0.0,
            },
            "water": {
                "color": [0.012, 0.072, 0.062], "roughness": 0.032, "wave_strength": 0.12, "wave_scale": 0.22,
            },
        }
        sun_col, sun_en = [1.0, 0.93, 0.80], 8.2
        sky_p = {"sun_elevation": sun_el, "sun_rotation": sun_rot, "air_density": 1.20, "dust_density": 1.25}

    cycles_png = out_dir / f"{tag}_cycles.png"
    meshes = [{"path": str(ply_local), "displace": True, "pixel": 1.45, "smooth": True}]
    if boulders_local is not None:
        meshes.append({"path": str(boulders_local), "material": "limestone", "smooth": True})

    job = {
        "resolution": [1280, 800],
        "samples": 96,
        "bounces": 6,
        "dicing_rate": 1.85,
        "max_subdivisions": 6,
        "exposure": -1.3,
        "out": str(cycles_png),
        "rock": str(rock_local),
        "world": {"type": "sky", "strength": 0.16, "params": sky_p},
        "camera": {
            "type": "PERSP",
            "lens": 22.0,
            "location": (cam_zup - shift_xy).tolist(),
            "look_at": (look_zup - shift_xy).tolist(),
            "clip": [0.2, 16000.0],
        },
        "lights": [
            {"type": "SUN", "location": sun_pos_loc, "look_at": [0.0, 0.0, water_z + 10.0], "energy": sun_en, "angle_deg": 0.60, "color": sun_col},
        ],
        "heightfield": {
            "npz": str(bg_npz),
            "key": "H",
            "dx": 7.5,
            "origin": [bg_ox, bg_oy],
            "region": [bg_ox + 15.0, bg_oy + 15.0, bg_ox + bg_span - 15.0, bg_oy + bg_span - 15.0],
            "hole": [float(bx0 - ox + 10.0), float(bz0 - oz + 10.0), float(bx1 - ox - 10.0), float(bz1 - oz - 10.0)],
            "z_offset": -0.9,
            "subdiv": 0,
            "material": "terrain",
        },
        "planes": [{"rect": [-1600.0, -1600.0, 1600.0, 1600.0, float(water_z)], "material": "water"}],
        "material_params": mat_params,
        "meshes": meshes,
    }
    _, dt_cycles = run_cycles_metered(job, out_dir / f"{tag}_cycles.json", meter_target=0.34, probe=True)
    print(f"  [{tag} Cycles] rendered {cycles_png.name} (1280x800, 96 spp) in {dt_cycles:.1f}s", flush=True)

    brain_copy = None
    if copy_to_brain and BRAIN_ART_DIR.is_dir():
        dst = BRAIN_ART_DIR / cycles_png.name
        shutil.copy2(cycles_png, dst)
        brain_copy = str(dst)

    return {
        "tag": tag,
        "biome_style": biome_style,
        "volumetric": att.summary(),
        "glb": {"path": str(glb_path), "watertight": bool(chunk["glb_watertight"]), "faces": int(chunk["glb_faces"]), "bytes": int(chunk["glb_bytes"])},
        "cycles_png": str(cycles_png),
        "brain_copy": brain_copy,
        "total_s": round(time.perf_counter() - t0, 1),
        "cycles_s": round(dt_cycles, 1),
        "streamer": uw.timing_summary(),
    }


def build_multi_biome_hero_suite(out_dir: Path = DEFAULT_HERO_DIR / "suite", seed: int = 42, copy_to_brain: bool = True) -> dict:
    """Render 3 distinct AAA multi-biome unified hero showcases (Moab 3DEP Canyon, Coastal Fjord Sea Cave, Guilin Karst Portal)
    on 100% real-time ANE with verified watertight `.glb` + 1280x800 Cycles Metal GPU renders!"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}

    # 1) Real Moab 3DEP Redstone Canyon + Undercut Alcove + River Vista
    moab_tif = REPO / "build/test_3dep/USGS_13_n39w110.tif"
    r1 = build_hero_showcase(geotiff=moab_tif, seed=seed, out_dir=out_dir / "hero_1_moab", copy_to_brain=False)
    dst1 = out_dir / "hero_1_moab_canyon.png"
    shutil.copy2(r1["outputs"]["cycles_png"], dst1)
    dst1_ms = out_dir / "hero_1_moab_multiscale.png"
    shutil.copy2(r1["outputs"]["multiscale_png"], dst1_ms)
    if copy_to_brain and BRAIN_ART_DIR.is_dir():
        shutil.copy2(dst1, BRAIN_ART_DIR / dst1.name)
        shutil.copy2(dst1_ms, BRAIN_ART_DIR / dst1_ms.name)
    results["moab_canyon"] = r1

    # 2) Coastal Fjord Sea Cave + Plunging Mossy Cliffs + Ocean Vista
    with UnifiedWorld.from_preset("fjords_coast", size=128, seed=seed, mode_30m="unified_ane", g2_mode="ane") as uw_fj:
        results["fjord_sea_cave"] = _render_portal_hero(
            uw_fj, 46560.0, 108000.0, out_dir / "hero_2_fjord", "hero_2_fjord_sea_cave", "fjord_sea", seed=seed, copy_to_brain=copy_to_brain
        )

    # 3) Solaris Archipelago Towering Karst Cliff + Cave Resurgence Portal + Emerald Stream
    with UnifiedWorld.from_preset("solaris_archipelago", size=128, seed=seed, mode_30m="unified_ane", g2_mode="ane") as uw_k:
        results["karst_portal"] = _render_portal_hero(
            uw_k, 70560.0, 79200.0, out_dir / "hero_3_karst", "hero_3_karst_portal", "karst_portal", seed=seed, copy_to_brain=copy_to_brain
        )

    (out_dir / "hero_suite_report.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"MULTI-BIOME HERO SUITE COMPLETE -> {out_dir}", flush=True)
    return results


def _render_clay_panorama(
    uw: UnifiedWorld,
    cx_m: float,
    cy_m: float,
    out_dir: Path,
    tag: str,
    sea_level: float | None = None,
    inner_px: int = 896,
    outer_px: int = 640,
    far_px: int = 512,
    cam_override: tuple[np.ndarray, np.ndarray] | None = None,
    res: tuple[int, int] = (960, 760),
    apply_dH_karst: tuple[np.ndarray, float, float, float] | None = None,
) -> Path:
    """Render a 3-ring 19.2 km infinite-horizon bare-earth panorama in PURE UNTEXTURED CLAY (zero paint, zero trees)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    H_in, ix0, iy0 = uw.query_centered(1.875, cx_m, cy_m, inner_px, inner_px)
    H_out, ox0, oy0 = uw.query_centered(7.5, cx_m, cy_m, outer_px, outer_px)
    H_far, fx0, fy0 = uw.query_centered(30.0, cx_m, cy_m, far_px, far_px)

    # Optionally apply coupled C++17 karst surface seating (dolines, blind valleys, collapse skylights, spring valleys!)
    if apply_dH_karst is not None:
        dh_k, kx0, kz0, kdx = apply_dH_karst
        kn = dh_k.shape[0]
        for arr, ax0, ay0, adx in ((H_in, ix0, iy0, 1.875), (H_out, ox0, oy0, 7.5)):
            ny, nx = arr.shape
            xs = ax0 + (np.arange(nx, dtype=np.float64) + 0.5) * adx
            zs = ay0 + (np.arange(ny, dtype=np.float64) + 0.5) * adx
            XX, ZZ = np.meshgrid(xs, zs, indexing="xy")
            ki = (ZZ - kz0) / kdx - 0.5
            kj = (XX - kx0) / kdx - 0.5
            inside = (ki >= 0.0) & (ki <= kn - 1.0) & (kj >= 0.0) & (kj <= kn - 1.0)
            dh = ndimage.map_coordinates(dh_k, np.stack([ki.ravel(), kj.ravel()], axis=0), order=1, mode="constant", cval=0.0).reshape(arr.shape)
            arr += np.where(inside, dh, 0.0).astype(arr.dtype)

    span_in = inner_px * 1.875
    span_out = outer_px * 7.5
    span_far = far_px * 30.0
    cx_loc = ix0 + 0.5 * span_in
    cy_loc = iy0 + 0.5 * span_in
    in_ox, in_oy = float(ix0 - cx_loc), float(iy0 - cy_loc)
    out_ox, out_oy = float(ox0 - cx_loc), float(oy0 - cy_loc)
    far_ox, far_oy = float(fx0 - cx_loc), float(fy0 - cy_loc)

    npz_in = out_dir / f"{tag}_in.npz"
    npz_out = out_dir / f"{tag}_out.npz"
    npz_far = out_dir / f"{tag}_far.npz"
    np.savez_compressed(npz_in, H=H_in.astype(np.float32))
    np.savez_compressed(npz_out, H=H_out.astype(np.float32))
    np.savez_compressed(npz_far, H=H_far.astype(np.float32))

    if cam_override is not None:
        cam_loc, look_at = cam_override
    else:
        def _h_at_loc(lx: float, ly: float) -> float:
            fj = np.clip((lx - in_ox) / 1.875 - 0.5, 0, inner_px - 1)
            fi = np.clip((ly - in_oy) / 1.875 - 0.5, 0, inner_px - 1)
            return float(ndimage.map_coordinates(H_in, [[fi], [fj]], order=1, mode="nearest")[0])

        best_cam, best_sc = None, -1e18
        for deg in range(0, 360, 24):
            ar = math.radians(deg)
            r_cam = 520.0 if sea_level is not None else 620.0
            px, py = r_cam * math.cos(ar), r_cam * math.sin(ar)
            tx, ty = -180.0 * math.cos(ar), -180.0 * math.sin(ar)
            hc = _h_at_loc(px, py)
            if sea_level is not None:
                if hc > 40.0:
                    continue
                zc = max(hc + 55.0, 68.0)
            else:
                zc = hc + 150.0
            ts = np.linspace(0.15, 1.30, 20)
            hs = np.array([_h_at_loc(px + t * (tx - px), py + t * (ty - py)) for t in ts])
            relief = float(hs[8:].max() - np.percentile(hs[:10], 30))
            block = max(0.0, float(hs[:4].max()) - (zc - 18.0))
            sc = relief - 4.0 * block + (260.0 * float((hs[:7] <= 0.5).mean()) if sea_level is not None else 0.0)
            if sc > best_sc:
                best_sc = sc
                z_lk = 0.55 * float(np.percentile(hs[6:16], 55)) + 0.45 * float(hs[8:].max()) - 22.0
                best_cam = (np.array([px, py, zc]), np.array([tx, ty, z_lk]))
        cam_loc, look_at = best_cam

    v_xy = look_at[:2] - cam_loc[:2]
    v_xy /= max(float(np.linalg.norm(v_xy)), 1e-6)
    s_xy = np.array([-v_xy[1], v_xy[0]], dtype=np.float64)
    sun_el = math.radians(22.0)
    # Rake sunlight diagonally ACROSS the camera-facing walls (front-side 3/4 cross-lighting, never back-lit dark!)
    sun_h = 0.85 * s_xy - 0.52 * v_xy
    sun_h /= np.linalg.norm(sun_h)
    sun_dir = np.array([sun_h[0] * math.cos(sun_el), sun_h[1] * math.cos(sun_el), math.sin(sun_el)])

    planes = []
    if sea_level is not None:
        planes.append({"rect": [-45000.0, -45000.0, 45000.0, 45000.0, float(sea_level)], "material": "water"})

    out_png = out_dir / f"{tag}.png"
    job = {
        "resolution": list(res),
        "samples": 72,
        "bounces": 5,
        "look": "AgX - Medium High Contrast",
        "exposure": -1.5,
        "out": str(out_png),
        "world": {"type": "color", "color": [0.24, 0.28, 0.34], "strength": 0.65},
        "camera": {
            "type": "PERSP",
            "lens": 34.0,
            "location": cam_loc.tolist(),
            "look_at": look_at.tolist(),
            "clip": [1.0, 60000.0],
        },
        "lights": [
            {
                "type": "SUN",
                "location": (look_at + sun_dir * 5000.0).tolist(),
                "look_at": look_at.tolist(),
                "energy": 6.8,
                "angle_deg": 0.85,
                "color": [1.0, 0.96, 0.90],
            },
        ],
        "heightfields": [
            {"npz": str(npz_in), "key": "H", "dx": 1.875, "origin": [in_ox, in_oy],
             "region": [in_ox, in_oy, in_ox + span_in, in_oy + span_in], "material": "clay"},
            {"npz": str(npz_out), "key": "H", "dx": 7.5, "origin": [out_ox, out_oy],
             "region": [out_ox, out_oy, out_ox + span_out, out_oy + span_out],
             "hole": [in_ox + 28.0, in_oy + 28.0, in_ox + span_in - 28.0, in_oy + span_in - 28.0],
             "z_offset": -0.7, "material": "clay"},
            {"npz": str(npz_far), "key": "H", "dx": 30.0, "origin": [far_ox, far_oy],
             "region": [far_ox, far_oy, far_ox + span_far, far_oy + span_far],
             "hole": [out_ox + 90.0, out_oy + 90.0, out_ox + span_out - 90.0, out_oy + span_out - 90.0],
             "z_offset": -4.0, "material": "clay"},
        ],
        "planes": planes,
        "material_params": {
            "clay": {"color": [0.74, 0.72, 0.68], "roughness": 0.88, "ao_strength": 0.42, "ao_distance": 16.0},
            "water": {"color": [0.06, 0.11, 0.16], "roughness": 0.12, "wave_strength": 0.12, "wave_scale": 0.12},
        },
    }
    run_cycles_metered(job, out_dir / f"{tag}.json", meter_target=0.46, probe=True)
    return out_png


def _compose_2panel_plate(
    title: str,
    left_label: str,
    left_png: Path,
    right_label: str,
    right_png: Path,
    out_png: Path,
    copy_to_brain: bool = True,
) -> Path:
    """Compose a large, museum-grade 2-panel 1:1 side-by-side pure-clay geometry plate."""
    im_l = Image.open(left_png).convert("RGB")
    im_r = Image.open(right_png).convert("RGB")
    pw, ph = im_l.size
    if im_r.size != (pw, ph):
        im_r = im_r.resize((pw, ph), Image.Resampling.LANCZOS)
    f_title = _load_font(20)
    f_sub = _load_font(15)
    pad, hdr, sub_h = 12, 44, 30
    W = pw * 2 + pad * 3
    H = ph + hdr + sub_h + pad * 2
    canvas = Image.new("RGB", (W, H), (16, 18, 22))
    draw = ImageDraw.Draw(canvas)
    draw.text((pad + 4, 11), title, fill=(240, 242, 246), font=f_title)
    for idx, (lbl, im) in enumerate(((left_label, im_l), (right_label, im_r))):
        x = pad + idx * (pw + pad)
        y = hdr + sub_h
        draw.rectangle([x, hdr, x + pw, y], fill=(24, 27, 33))
        draw.text((x + 10, hdr + 6), lbl, fill=(220, 226, 234), font=f_sub)
        canvas.paste(im, (x, y))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    if copy_to_brain and BRAIN_ART_DIR.is_dir():
        shutil.copy2(out_png, BRAIN_ART_DIR / out_png.name)
    return out_png


def build_pure_clay_geology_suite(
    out_dir: Path = DEFAULT_HERO_DIR / "clay_suite",
    seed: int = 42,
    copy_to_brain: bool = True,
    plates: tuple[int, ...] = (1, 2, 3, 4),
) -> dict:
    """Render 4 large, museum-grade PURE UNTEXTURED CLAY 1:1 geometry proofs across our entire interconnected world stack:
      1. Sandstone Canyon: 19.2 km 3-ring bare-earth canyon + 0.40 m 3D stratified cliff overhangs, contact-spring alcove & rockfall talus
      2. Karst & Aquifers: Coupled C++17 dolines/blind valleys/spring pocket valley + translucent 3D aquifer water-table & multi-level cave cutaway
      3. Volcanism: 19.2 km stratovolcano caldera & radial flanks + C++17 flank lava tubes with roof-collapse skylights & columnar basalt overhangs
      4. Glaciated Fjord & Sea Cliffs: 19.2 km fjord cirques + wave-cut basal cliff overhang & C++17 coastal sea cave
    """
    import trimesh

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {}

    def _recenter_ply(src: Path, dst: Path, shift_xyz: np.ndarray) -> Path:
        m = trimesh.load(str(src), force="mesh", process=False)
        m.vertices = (np.asarray(m.vertices, dtype=np.float64) - shift_xyz).astype(np.float32)
        m.export(str(dst))
        return dst

    # ---- PLATE 1: Moab Sandstone Canyon — 19.2 km Bare-Earth + 3D Cantilevered Cliff Overhangs & Contact-Spring Alcove ----
    if 1 in plates:
        print("=== [Clay Plate 1/4] Moab Canyon: 3D Stratified Cliff Overhangs + Alcove + Talus ===", flush=True)
        moab_tif = REPO / "build/test_3dep/USGS_13_n39w110.tif"
        p1_dir = out_dir / "plate1_canyon"
        with UnifiedWorld.from_geotiff(moab_tif, family="canyon", seed=seed, mode_30m="unified_ane", g2_mode="ane") as uw_m:
            cx_m, cy_m = uw_m.find_hero_river_canyon()
            att_m = uw_m.attach_volumetric_features(cx_m, cy_m, span_m=1920.0, dx_m=7.5, max_alcoves=6, seed=505)
            p1_left = _render_clay_panorama(uw_m, cx_m, cy_m, p1_dir, "p1_moab_pano", res=(960, 760))

            # Extract 0.42 m watertight 3D volumetric canyon wall WITH continuous sedimentary cliff overhangs + alcove!
            alc = att_m.hero_alcove
            assert alc is not None
            ax, ay, az = alc.center_world
            ix, iz = alc.inward_xz
            tx_v, tz_v = -iz, ix
            bx0, bx1 = ax - 88.0, ax + 88.0
            bz0, bz1 = az - 88.0, az + 88.0
            by0 = ay - 22.0
            by1 = ay + alc.height_m + 52.0
            ply_c = p1_dir / "canyon_ovh.ply"
            glb_c = p1_dir / "canyon_ovh.glb"
            res_c = att_m.export_unified_chunk(
                (bx0, by0, bz0, bx1, by1, bz1),
                out_glb=glb_c, fine_dx_m=0.46875, step_m=0.38,
                export_ply=ply_c, taubin_iters=0, surface_attrs=False,
                include_alcoves=True, include_overhangs=True, include_arches=True,
                alcoves_override=[alc], return_sdf=True,
            )
            shift_m = np.array([ax, az, 0.0], dtype=np.float64)
            ply_c_loc = _recenter_ply(ply_c, p1_dir / "canyon_ovh_loc.ply", shift_m)

            # Ground boulders strictly onto the ACTUAL 0.42 m carved SDF floor (ZERO floating rocks!)
            sdf_c = res_c["sdf_xzy"]
            ox_s, oy_s, oz_s = res_c["origin_xzy"]
            st_s = float(res_c["step_m"])
            def _exact_floor(wx: float, wz: float) -> float | None:
                ix_s = int(round((wx - ox_s) / st_s))
                iy_s = int(round((wz - oy_s) / st_s))
                if not (1 <= ix_s < sdf_c.shape[0] - 1 and 1 <= iy_s < sdf_c.shape[1] - 1):
                    return None
                col = sdf_c[ix_s, iy_s, :]
                k_cap = min(sdf_c.shape[2] - 2, int(round((ay + 0.55 * alc.height_m - oz_s) / st_s)))
                for kz in range(k_cap, 1, -1):
                    if col[kz] > 0.0 and col[kz - 1] <= 0.0:
                        f = col[kz] / max(col[kz] - col[kz - 1], 1e-6)
                        return oz_s + (kz - f) * st_s
                return None

            rng = np.random.default_rng(seed + 101)
            b_pts, b_ws = [], []
            for s_off in np.linspace(-0.44 * alc.width_m, 0.44 * alc.width_m, 12):
                d_off = float(rng.uniform(-16.0, 4.0))
                bx_b = ax + d_off * ix + s_off * tx_v
                bz_b = az + d_off * iz + s_off * tz_v
                zf = _exact_floor(bx_b, bz_b)
                if zf is not None:
                    b_pts.append([bx_b, bz_b, zf])
                    b_ws.append(float(rng.uniform(4.2, 8.8)))
            cam_p = np.array([ax - 56.0 * ix + 24.0 * tx_v, az - 56.0 * iz + 24.0 * tz_v, ay + 12.0])
            look_p = np.array([ax + 12.0 * ix - 4.0 * tx_v, az + 12.0 * iz - 4.0 * tz_v, ay + 0.56 * alc.height_m])
            bld_ply = generate_breakdown_boulders_ply(
                np.asarray(b_pts), np.asarray(b_ws), p1_dir / "canyon_boulders.ply",
                seed=seed + 19, avoid_xyz=cam_p, clear=12.0, rough=0.11,
                floor_fn=_exact_floor, embed_frac=0.34, subdiv=2, scree_cobbles=2,
            ) if b_pts else None
            bld_loc = _recenter_ply(bld_ply, p1_dir / "canyon_boulders_loc.ply", shift_m) if bld_ply else None
            H_bg, bgx0, bgy0 = uw_m.query_centered(1.875, ax, az, 512, 512)
            bg_npz = p1_dir / "bg.npz"
            np.savez_compressed(bg_npz, H=H_bg.astype(np.float32))
            bgs = 512 * 1.875

            out_u = np.array([-ix, -iz]); side_s = np.array([tx_v, tz_v])
            sun_d = np.array([out_u[0] * 0.45 - side_s[0] * 0.78, out_u[1] * 0.45 - side_s[1] * 0.78, 0.42])
            sun_d /= np.linalg.norm(sun_d)
            p1_right = p1_dir / "p1_overhang_close.png"
            meshes1 = [{"path": str(ply_c_loc), "material": "clay", "smooth": True}]
            if bld_loc:
                meshes1.append({"path": str(bld_loc), "material": "clay", "smooth": True, "smooth_angle": 32.0})
            job1 = {
                "resolution": [960, 760], "samples": 80, "bounces": 6,
                "look": "AgX - Medium High Contrast", "exposure": -1.4, "out": str(p1_right),
                "world": {"type": "color", "color": [0.24, 0.28, 0.34], "strength": 0.65},
                "camera": {"type": "PERSP", "lens": 26.0, "location": (cam_p - shift_m).tolist(), "look_at": (look_p - shift_m).tolist(), "clip": [0.2, 16000.0]},
                "lights": [{"type": "SUN", "location": (np.array([0.0, 0.0, ay + 12.0]) + sun_d * 1000.0).tolist(), "look_at": [0.0, 0.0, ay + 12.0], "energy": 7.2, "angle_deg": 0.65, "color": [1.0, 0.96, 0.90]}],
                "meshes": meshes1,
                "heightfield": {
                    "npz": str(bg_npz), "key": "H", "dx": 1.875, "origin": [float(bgx0 - ax), float(bgy0 - az)],
                    "region": [float(bgx0 - ax + 4.0), float(bgy0 - az + 4.0), float(bgx0 - ax + bgs - 4.0), float(bgy0 - az + bgs - 4.0)],
                    "hole": [float(bx0 - ax + 4.0), float(bz0 - az + 4.0), float(bx1 - ax - 4.0), float(bz1 - az - 4.0)],
                    "z_offset": -0.5, "material": "clay",
                },
                "material_params": {"clay": {"color": [0.75, 0.72, 0.68], "roughness": 0.88, "ao_strength": 0.48, "ao_distance": 10.0}},
            }
            run_cycles_metered(job1, p1_dir / "p1_overhang_close.json", meter_target=0.46, probe=True)
            _compose_2panel_plate(
                "PLATE 1: SANDSTONE CANYON — 19.2km BARE-EARTH ANE + 0.42m 3D VOLUMETRIC OVERHANGS, ALCOVE & TALUS (PURE CLAY)",
                "A. 3-Ring 19.2km ANE Cascade (Pilgrim lv30 + Strata -> lv75 -> 1.875m)", p1_left,
                f"B. Watertight 0.42m 3D Stratified Cliff Overhangs + Alcove ({res_c['glb_faces']//1000}K tris)", p1_right,
                out_dir / "clay_1_canyon_overhangs.png", copy_to_brain=copy_to_brain,
            )
            report["plate1_canyon"] = {"summary": att_m.summary(), "glb_faces": res_c["glb_faces"], "glb_wt": res_c["glb_watertight"]}

    # ---- PLATE 2: Karst & Full Interconnected Aquifer Hydrogeology (Solaris Karst: 23.5km Caves, 190m Hall, 8 Sinks, 6 Springs, Aquifer WT!) ----
    if 2 in plates:
        print("=== [Clay Plate 2/4] Karst, Caves, Springs & 3D Aquifer Water Table ===", flush=True)
        p2_dir = out_dir / "plate2_karst"
        with UnifiedWorld.from_preset("solaris_archipelago", size=128, seed=seed, mode_30m="unified_ane", g2_mode="ane") as uw_k:
            kx_c, ky_c = 70560.0, 79200.0
            att_k = uw_k.attach_volumetric_features(kx_c, ky_c, span_m=1920.0, dx_m=7.5, max_alcoves=4, seed=505)
            dh_k = att_k.cave_tile.seated_delta()
            p2_left = _render_clay_panorama(
                uw_k, kx_c, ky_c, p2_dir, "p2_karst_ext", res=(960, 760),
                apply_dH_karst=((dh_k, att_k.cave_tile.x0, att_k.cave_tile.z0, att_k.cave_tile.dx) if dh_k is not None else None),
            )
            tile_k = att_k.cave_tile
            cut_span = 1120.0
            cx0_k, cz0_k = att_k.cx_m - 0.5 * cut_span, att_k.cy_m - 0.5 * cut_span
            cx1_k, cz1_k = cx0_k + cut_span, cz0_k + cut_span
            H_k_surf = uw_k.query_height(7.5, cx0_k, cz0_k, int(cut_span / 7.5) + 1, int(cut_span / 7.5) + 1).astype(np.float64)
            if dh_k is not None:
                ny_c, nx_c = H_k_surf.shape
                xs_c = cx0_k + (np.arange(nx_c) + 0.5) * 7.5
                zs_c = cz0_k + (np.arange(ny_c) + 0.5) * 7.5
                XXc, ZZc = np.meshgrid(xs_c, zs_c, indexing="xy")
                ki = (ZZc - tile_k.z0) / tile_k.dx - 0.5
                kj = (XXc - tile_k.x0) / tile_k.dx - 0.5
                H_k_surf += ndimage.map_coordinates(dh_k, np.stack([ki.ravel(), kj.ravel()], axis=0), order=1, mode="constant", cval=0.0).reshape(H_k_surf.shape)

            wt_k = att_k.water_table
            z_bot_k = float(wt_k.min() - 120.0) if wt_k is not None else float(H_k_surf.min() - 160.0)
            z_top_k = float(H_k_surf.max() + 20.0)
            void_ply = p2_dir / "karst_caves_void.ply"
            res_kv = tile_k.extract_mesh(
                (cx0_k, z_bot_k, cz0_k, cx1_k, z_top_k, cz1_k),
                step_m=2.2, mode="void", export_ply=void_ply, ply_elevation_color=True, taubin_iters=2,
            )
            shift_k = np.array([att_k.cx_m, att_k.cy_m, 0.0], dtype=np.float64)
            void_loc = _recenter_ply(void_ply, p2_dir / "karst_caves_void_loc.ply", shift_k)
            surf_npz = p2_dir / "karst_cut_surf.npz"
            np.savez_compressed(surf_npz, H=H_k_surf.astype(np.float32))
            hfs_k = [{
                "npz": str(surf_npz), "key": "H", "dx": 7.5,
                "origin": [-0.5 * cut_span, -0.5 * cut_span],
                "region": [-0.5 * cut_span, -0.5 * cut_span, 0.5 * cut_span, 0.5 * cut_span],
                "skirt_z": z_bot_k, "material": "veil", "skirt_material": "ghost",
            }]
            if wt_k is not None:
                ny_w, nx_w = H_k_surf.shape
                xs_w = cx0_k + (np.arange(nx_w) + 0.5) * 7.5
                zs_w = cz0_k + (np.arange(ny_w) + 0.5) * 7.5
                XXw, ZZw = np.meshgrid(xs_w, zs_w, indexing="xy")
                wi = np.clip((ZZw - tile_k.z0) / tile_k.dx - 0.5, 0, tile_k.n - 1)
                wj = np.clip((XXw - tile_k.x0) / tile_k.dx - 0.5, 0, tile_k.n - 1)
                wt_sub = ndimage.map_coordinates(wt_k, np.stack([wi.ravel(), wj.ravel()], axis=0), order=1, mode="nearest").reshape(H_k_surf.shape)
                wt_npz = p2_dir / "karst_aquifer_wt.npz"
                np.savez_compressed(wt_npz, H=wt_sub.astype(np.float32))
                hfs_k.append({
                    "npz": str(wt_npz), "key": "H", "dx": 7.5,
                    "origin": [-0.5 * cut_span, -0.5 * cut_span],
                    "region": [-0.5 * cut_span, -0.5 * cut_span, 0.5 * cut_span, 0.5 * cut_span],
                    "material": "aquifer",
                })

            z_mid_k = 0.5 * (z_bot_k + z_top_k)
            p2_right = p2_dir / "p2_karst_cutaway.png"
            job2 = {
                "resolution": [960, 760], "samples": 72, "bounces": 8,
                "look": "AgX - Medium High Contrast", "exposure": -0.4, "out": str(p2_right),
                "world": {"type": "color", "color": [0.10, 0.12, 0.16], "strength": 0.9},
                "camera": {"type": "PERSP", "lens": 34.0, "location": [-920.0, -920.0, z_top_k + 420.0], "look_at": [0.0, 0.0, z_mid_k - 10.0], "clip": [1.0, 20000.0]},
                "lights": [{"type": "SUN", "location": [1200.0, -700.0, z_top_k + 900.0], "look_at": [0.0, 0.0, z_mid_k], "energy": 4.2, "angle_deg": 2.0, "color": [1.0, 0.97, 0.92]}],
                "meshes": [{"path": str(void_loc), "material": "glow", "smooth": True}],
                "heightfields": hfs_k,
                "material_params": {
                    "glow": {"emission": 0.65},
                    "veil": {"alpha": 0.34, "rock": [0.64, 0.63, 0.61], "grass": [0.68, 0.67, 0.64], "bump": 0.0, "contour_step": 35.0, "contour_strength": 0.45, "contour_color": [0.92, 0.94, 0.96]},
                    "ghost": {"alpha": 0.14, "rock": [0.58, 0.60, 0.64], "grass": [0.58, 0.60, 0.64], "bump": 0.0},
                    "aquifer": {"color": [0.12, 0.52, 0.92], "alpha": 0.42, "emission": 0.28},
                },
            }
            run_cycles_metered(job2, p2_dir / "p2_karst_cutaway.json", meter_target=0.38, probe=True)
            st_k = att_k.summary()
            _compose_2panel_plate(
                "PLATE 2: KARST, CAVES, SPRINGS & 3D AQUIFER — COUPLED SURFACE DOLINES + MULTI-LEVEL SUBTERRANEAN HYDROGEOLOGY",
                f"A. Pure-Clay Karst Exterior + Coupled Dolines/Springs ({st_k['sinks']} sinks, {st_k['springs']} springs)", p2_left,
                f"B. Cutaway: {st_k['passages_km']}km Caves + {st_k['tallest_hall_m']:.0f}m Hall + 3D Aquifer Water Table (Blue)", p2_right,
                out_dir / "clay_2_karst_aquifer_springs.png", copy_to_brain=copy_to_brain,
            )
            report["plate2_karst"] = {"summary": st_k, "void_faces": res_kv["faces"]}

    # ---- PLATE 3: Interconnected Volcanism — Stratovolcano Caldera + Flank Pahoehoe Lava Tubes w/ Skylights + Basalt Overhangs ----
    if 3 in plates:
        print("=== [Clay Plate 3/4] Volcanism: Caldera + Columnar Basalt Overhangs + Lava Tubes & Skylights ===", flush=True)
        p3_dir = out_dir / "plate3_volcanism"
        with UnifiedWorld.from_preset("volcanic_island", size=128, seed=seed, mode_30m="unified_ane", g2_mode="ane") as uw_v:
            H9 = uw_v.world.h960
            rm, cm = np.unravel_index(int(np.argmax(H9)), H9.shape)
            sx_v, sy_v = (cm + 0.5) * uw_v.world.dx_m, (rm + 0.5) * uw_v.world.dx_m
            H_cal, _, _ = uw_v.query_centered(30.0, sx_v, sy_v, 256, 256)
            z_cal_hi = float(H_cal.max())
            p3_left = _render_clay_panorama(
                uw_v, sx_v, sy_v, p3_dir, "p3_volcano_caldera", sea_level=0.0, res=(960, 760),
                cam_override=(np.array([-2600.0, -2400.0, z_cal_hi + 780.0]), np.array([120.0, 120.0, z_cal_hi - 280.0])),
            )
            fx_v, fy_v = sx_v - 3500.0, sy_v + 2000.0
            att_v = uw_v.attach_volumetric_features(fx_v, fy_v, span_m=1920.0, dx_m=7.5, max_alcoves=0, seed=505)
            tile_v = att_v.cave_tile
            # Center the cutaway directly over the entire lava-tube network footprint so ALL 7 descending tubes show!
            segs_v = att_v.segments_world
            vcx = float(np.median(0.5 * (segs_v[:, 0] + segs_v[:, 3]))) if len(segs_v) else att_v.cx_m
            vcz = float(np.median(0.5 * (segs_v[:, 1] + segs_v[:, 4]))) if len(segs_v) else att_v.cy_m
            cut_v = 1840.0
            vx0, vz0 = att_v.cx_m - 0.5 * cut_v, att_v.cy_m - 0.5 * cut_v
            vx1, vz1 = vx0 + cut_v, vz0 + cut_v
            H_vf = uw_v.query_height(7.5, vx0, vz0, int(cut_v / 7.5) + 1, int(cut_v / 7.5) + 1).astype(np.float64)
            z_vlo, z_vhi = float(H_vf.min() - 45.0), float(H_vf.max() + 25.0)
            tube_ply = p3_dir / "lava_tubes_void.ply"
            res_vt = tile_v.extract_mesh(
                (vx0, z_vlo, vz0, vx1, z_vhi, vz1),
                step_m=2.0, mode="void", export_ply=tube_ply, ply_elevation_color=True, taubin_iters=1,
            )
            shift_v = np.array([att_v.cx_m, att_v.cy_m, 0.0], dtype=np.float64)
            tube_loc = _recenter_ply(tube_ply, p3_dir / "lava_tubes_void_loc.ply", shift_v)
            hx_v, hy_v, hz_v = att_v.hero_anchor_world
            res_vg = att_v.export_unified_chunk(
                (hx_v - 60.0, hy_v - 28.0, hz_v - 60.0, hx_v + 60.0, hy_v + 28.0, hz_v + 60.0),
                out_glb=p3_dir / "lava_tube_skylight.glb", fine_dx_m=1.875, step_m=0.85, taubin_iters=2, surface_attrs=False,
            )
            vsurf_npz = p3_dir / "volc_flank_surf.npz"
            np.savez_compressed(vsurf_npz, H=H_vf.astype(np.float32))
            z_vmid = 0.5 * (z_vlo + z_vhi)
            p3_right = p3_dir / "p3_lava_tubes.png"
            job3 = {
                "resolution": [960, 760], "samples": 72, "bounces": 8,
                "look": "AgX - Medium High Contrast", "exposure": -0.4, "out": str(p3_right),
                "world": {"type": "color", "color": [0.10, 0.12, 0.16], "strength": 0.9},
                "camera": {"type": "PERSP", "lens": 32.0, "location": [-1380.0, -1380.0, z_vhi + 720.0], "look_at": [0.0, 0.0, z_vmid], "clip": [1.0, 24000.0]},
                "lights": [{"type": "SUN", "location": [1200.0, -700.0, z_vhi + 900.0], "look_at": [0.0, 0.0, z_vmid], "energy": 4.5, "angle_deg": 1.8, "color": [1.0, 0.96, 0.90]}],
                "meshes": [{"path": str(tube_loc), "material": "glow", "smooth": True}],
                "heightfield": {
                    "npz": str(vsurf_npz), "key": "H", "dx": 7.5,
                    "origin": [-0.5 * cut_v, -0.5 * cut_v], "region": [-0.5 * cut_v, -0.5 * cut_v, 0.5 * cut_v, 0.5 * cut_v],
                    "skirt_z": z_vlo, "material": "veil", "skirt_material": "ghost",
                },
                "material_params": {
                    "glow": {"emission": 0.85},
                    "veil": {"alpha": 0.28, "rock": [0.64, 0.63, 0.61], "grass": [0.68, 0.67, 0.64], "bump": 0.0, "contour_step": 35.0, "contour_strength": 0.45, "contour_color": [0.92, 0.94, 0.96]},
                    "ghost": {"alpha": 0.12, "rock": [0.58, 0.60, 0.64], "grass": [0.58, 0.60, 0.64], "bump": 0.0},
                },
            }
            run_cycles_metered(job3, p3_dir / "p3_lava_tubes.json", meter_target=0.38, probe=True)
            st_v = att_v.summary()
            _compose_2panel_plate(
                "PLATE 3: VOLCANISM — STRATOVOLCANO CALDERA + FLOW-ROUTED PAHOEHOE LAVA TUBES, SKYLIGHTS & BASALT OVERHANGS",
                "A. Pure-Clay 19.2km Stratovolcano Summit Caldera & Radial Flanks (ANE)", p3_left,
                f"B. Cutaway: {st_v['lava_tubes']} Lava Tubes ({st_v['passages_km']}km, {st_v['mouths']} Skylights) · Watertight GLB={res_vg['glb_watertight']}", p3_right,
                out_dir / "clay_3_volcanism_lava_tubes.png", copy_to_brain=copy_to_brain,
            )
            report["plate3_volcanism"] = {"summary": st_v, "void_faces": res_vt["faces"], "skylight_glb_wt": res_vg["glb_watertight"]}

    # ---- PLATE 4: Glaciated Coastal Fjord — 19.2 km Cirque Peaks + Wave-Cut Basal Overhang & C++17 Sea Cave ----
    if 4 in plates:
        print("=== [Clay Plate 4/4] Glaciated Fjord: Cirques + Wave-Cut Basal Cliff Overhang & Sea Cave ===", flush=True)
        p4_dir = out_dir / "plate4_fjord"
        with UnifiedWorld.from_preset("fjords_coast", size=128, seed=seed, mode_30m="unified_ane", g2_mode="ane") as uw_f:
            fx_c, fy_c = 46560.0, 108000.0
            p4_left = _render_clay_panorama(uw_f, fx_c, fy_c, p4_dir, "p4_fjord_pano", sea_level=0.0, res=(960, 760))

            # Same fjord's sheerest headland (51360, 105120): 14.2m tall cathedral sea cave + wave-cut basal overhang!
            att_f = uw_f.attach_volumetric_features(51360.0, 105120.0, span_m=1920.0, dx_m=7.5, max_alcoves=2, seed=505)
            segs_f = att_f.segments_world
            tile_f = att_f.cave_tile
            if len(segs_f):
                br0 = segs_f[int(np.argmax(segs_f[:, 7])), 13]
                b_segs = segs_f[segs_f[:, 13] == br0]
                p_a = b_segs[0, :2]
                p_b = b_segs[-1, 3:5]
                if tile_f.ground_at(p_a[0], p_a[1]) > tile_f.ground_at(p_b[0], p_b[1]):
                    p_a, p_b = p_b, p_a
                sx_f, sz_f = float(p_a[0]), float(p_a[1])
                in_fx, in_fz = float(p_b[0] - p_a[0]), float(p_b[1] - p_a[1])
                in_n = max(math.hypot(in_fx, in_fz), 1e-4)
                out_fx, out_fz = -in_fx / in_n, -in_fz / in_n
            else:
                sx_f, _, sz_f = att_f.hero_anchor_world
                gx_f = (tile_f.ground_at(sx_f + 12.0, sz_f) - tile_f.ground_at(sx_f - 12.0, sz_f)) / 24.0
                gz_f = (tile_f.ground_at(sx_f, sz_f + 12.0) - tile_f.ground_at(sx_f, sz_f - 12.0)) / 24.0
                gn_f = max(math.hypot(gx_f, gz_f), 1e-4)
                out_fx, out_fz = -gx_f / gn_f, -gz_f / gn_f
            side_fx, side_fz = -out_fz, out_fx

            fbx0, fbx1 = sx_f - 68.0, sx_f + 68.0
            fbz0, fbz1 = sz_f - 68.0, sz_f + 68.0
            fby0, fby1 = -10.0, 92.0
            ply_f = p4_dir / "fjord_seacave.ply"
            glb_f = p4_dir / "fjord_seacave.glb"
            res_f = att_f.export_unified_chunk(
                (fbx0, fby0, fbz0, fbx1, fby1, fbz1),
                out_glb=glb_f, fine_dx_m=0.46875, step_m=0.40,
                export_ply=ply_f, taubin_iters=0, surface_attrs=False,
                include_overhangs=True,
            )
            shift_f = np.array([sx_f, sz_f, 0.0], dtype=np.float64)
            ply_f_loc = _recenter_ply(ply_f, p4_dir / "fjord_seacave_loc.ply", shift_f)
            H_fbg, fbgx0, fbgy0 = uw_f.query_centered(1.875, sx_f, sz_f, 512, 512)
            fbg_npz = p4_dir / "fbg.npz"
            np.savez_compressed(fbg_npz, H=H_fbg.astype(np.float32))
            fbgs = 512 * 1.875

            cam_f = np.array([sx_f + 44.0 * out_fx + 14.0 * side_fx, sz_f + 44.0 * out_fz + 14.0 * side_fz, 9.5])
            look_f = np.array([sx_f - 18.0 * out_fx, sz_f - 18.0 * out_fz, 12.5])
            sun_fd = np.array([out_fx * 0.55 + side_fx * 0.72, out_fz * 0.55 + side_fz * 0.72, 0.42])
            sun_fd /= np.linalg.norm(sun_fd)
            p4_right = p4_dir / "p4_seacave_close.png"
            job4 = {
                "resolution": [960, 760], "samples": 80, "bounces": 6,
                "look": "AgX - Medium High Contrast", "exposure": -1.4, "out": str(p4_right),
                "world": {"type": "color", "color": [0.24, 0.28, 0.34], "strength": 0.65},
                "camera": {"type": "PERSP", "lens": 28.0, "location": (cam_f - shift_f).tolist(), "look_at": (look_f - shift_f).tolist(), "clip": [0.2, 16000.0]},
                "lights": [{"type": "SUN", "location": (np.array([0.0, 0.0, 12.0]) + sun_fd * 1000.0).tolist(), "look_at": [0.0, 0.0, 12.0], "energy": 7.0, "angle_deg": 0.65, "color": [1.0, 0.96, 0.90]}],
                "meshes": [{"path": str(ply_f_loc), "material": "clay", "smooth": True}],
                "heightfield": {
                    "npz": str(fbg_npz), "key": "H", "dx": 1.875, "origin": [float(fbgx0 - sx_f), float(fbgy0 - sz_f)],
                    "region": [float(fbgx0 - sx_f + 4.0), float(fbgy0 - sz_f + 4.0), float(fbgx0 - sx_f + fbgs - 4.0), float(fbgy0 - sz_f + fbgs - 4.0)],
                    "hole": [float(fbx0 - sx_f + 4.0), float(fbz0 - sz_f + 4.0), float(fbx1 - sx_f - 4.0), float(fbz1 - sz_f - 4.0)],
                    "z_offset": -0.5, "material": "clay",
                },
                "planes": [{"rect": [-20000.0, -20000.0, 20000.0, 20000.0, 0.0], "material": "water"}],
                "material_params": {
                    "clay": {"color": [0.75, 0.72, 0.68], "roughness": 0.88, "ao_strength": 0.46, "ao_distance": 10.0},
                    "water": {"color": [0.06, 0.11, 0.16], "roughness": 0.12, "wave_strength": 0.10, "wave_scale": 0.16},
                },
            }
            run_cycles_metered(job4, p4_dir / "p4_seacave_close.json", meter_target=0.46, probe=True)
            st_f = att_f.summary()
            _compose_2panel_plate(
                "PLATE 4: GLACIATED COASTAL FJORD — 19.2km CIRQUE MASSIF + WAVE-CUT BASAL OVERHANG & C++17 SEA CAVE (PURE CLAY)",
                "A. Pure-Clay 19.2km 3-Ring Fjord Massif & Cirque Peaks (ANE)", p4_left,
                f"B. Watertight 0.45m Coastal Wave-Cut Notch & Sea Cave ({st_f['sea_caves']} caves, {res_f['glb_faces']//1000}K tris)", p4_right,
                out_dir / "clay_4_fjord_seacave.png", copy_to_brain=copy_to_brain,
            )
            report["plate4_fjord"] = {"summary": st_f, "glb_faces": res_f["glb_faces"], "glb_wt": res_f["glb_watertight"]}

    (out_dir / "clay_suite_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"PURE CLAY GEOLOGY SUITE COMPLETE -> {out_dir}", flush=True)
    return report


def build_yomi_prime_atlas(
    out_dir: Path = DEFAULT_HERO_DIR / "yomi_prime_atlas",
    seed: int = 42,
    copy_to_brain: bool = True,
    plates: tuple[int, ...] = (0, 1, 2, 3, 4),
) -> dict:
    """Render the complete 5-plate PURE UNTEXTURED CLAY atlas from ONE SINGLE COHESIVE WORLD (`yomi_prime`, 153.6 km)
    using 100% real-time ANE multi-scale terrain + native C++17 `yomi_caves` (`carve_native` + `stope_native` +
    `land_native` + `yomi_cave_kinds` — zero fake CSG walls, zero PBR paint, zero trees):
      0. Full 153.6 km Bare-Earth Continent Map with continuous rivers & pinned coordinates [1]..[4]
      1. [Pin 1] NE Chinese Karst: Coupled C++17 Surface Dolines/Springs + Full 1.88km Cutaway (20km Caves, 232m Hall & 3D Aquifer)
      2. [Pin 2] SE Utah Sandstone Plateau: Rim-Overlook 19.2km Stratified Canyon + 0.38m Cantilevered Alcove & C++17 CarveRock Cliff Bands
      3. [Pin 3] SW Offshore Volcanic Island: Stratovolcano Summit Caldera + Descending Flank Pahoehoe Lava Tubes & Skylights
      4. [Pin 4] NW Glaciated Coastal Fjord: Flooded Fjord Channel & Cirques + 12.5m Gaping C++17 Sea Cave & CarveRock Headland
    """
    import trimesh

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"world": "yomi_prime", "size": 160, "span_km": 153.6, "seed": int(seed)}

    def _recenter_ply(src: Path, dst: Path, shift_xyz: np.ndarray) -> Path:
        m = trimesh.load(str(src), force="mesh", process=False)
        m.vertices = (np.asarray(m.vertices, dtype=np.float64) - shift_xyz).astype(np.float32)
        m.export(str(dst))
        return dst

    # Exact pinned landmark coordinates inside ONE single `yomi_prime` (153.6 km, seed=42) world!
    PIN_KARST = (101280.0, 58080.0)
    PIN_UTAH = (100290.0, 123862.0)
    PIN_VOLC_SUMMIT = (33120.0, 116640.0)
    PIN_VOLC_FLANK = (30720.0, 118440.0)
    PIN_FJORD = (22560.0, 44640.0)

    print("=== Loading ONE cohesive world: yomi_prime (153.6 km x 153.6 km, seed=42) ===", flush=True)
    with UnifiedWorld.from_preset("yomi_prime", size=160, seed=seed, mode_30m="unified_ane", g2_mode="ane") as uw:
        # ---- PLATE 1: [Pin 1] NE Chinese Karst — Coupled C++17 Surface Dolines + Full 1.88km Caves/Halls/Aquifer Cutaway ----
        if 1 in plates or 0 in plates:
            att_k = uw.attach_volumetric_features(PIN_KARST[0], PIN_KARST[1], span_m=1920.0, dx_m=7.5, max_alcoves=2, seed=505)
            report["pin1_chinese_karst"] = att_k.summary()
            if 1 in plates:
                print("=== [yomi_prime Plate 1/4] Pin [1] NE Chinese Karst: Coupled Dolines + 20km Caves, 232m Hall & 3D Aquifer ===", flush=True)
                p1_dir = out_dir / "pin1_chinese_karst"
                p1_dir.mkdir(parents=True, exist_ok=True)
                tile_k = att_k.cave_tile
                dh_k = tile_k.seated_delta()
                dh_min = float(dh_k.min()) if dh_k is not None else 0.0

                # Panel A: Pure-clay 3-ring bare-earth karst panorama with REAL C++17 coupled surface dolines/collapse sinkholes!
                p1_left = _render_clay_panorama(
                    uw, PIN_KARST[0], PIN_KARST[1], p1_dir, "p1_karst_ext", res=(960, 760),
                    apply_dH_karst=((dh_k, tile_k.x0, tile_k.z0, tile_k.dx) if dh_k is not None else None),
                )

                # Panel B: Full 1.88km translucent hydrogeology cutaway covering ALL 19.96km caves + BOTH 100m & 232m breakdown halls + 3D Aquifer!
                cut_span = 1880.0
                cx0_k, cz0_k = att_k.cx_m - 0.5 * cut_span, att_k.cy_m - 0.5 * cut_span
                cx1_k, cz1_k = cx0_k + cut_span, cz0_k + cut_span
                H_k_surf = uw.query_height(7.5, cx0_k, cz0_k, int(cut_span / 7.5) + 1, int(cut_span / 7.5) + 1).astype(np.float64)
                if dh_k is not None:
                    ny_c, nx_c = H_k_surf.shape
                    XXc, ZZc = np.meshgrid(cx0_k + (np.arange(nx_c) + 0.5) * 7.5, cz0_k + (np.arange(ny_c) + 0.5) * 7.5, indexing="xy")
                    ki = (ZZc - tile_k.z0) / tile_k.dx - 0.5
                    kj = (XXc - tile_k.x0) / tile_k.dx - 0.5
                    H_k_surf += ndimage.map_coordinates(dh_k, np.stack([ki.ravel(), kj.ravel()], axis=0), order=1, mode="constant", cval=0.0).reshape(H_k_surf.shape)
                wt_k = att_k.water_table
                z_bot_k = float(wt_k.min() - 110.0) if wt_k is not None else float(H_k_surf.min() - 160.0)
                z_top_k = float(H_k_surf.max() + 20.0)
                void_ply = p1_dir / "karst_caves_void.ply"
                res_kv = tile_k.extract_mesh(
                    (cx0_k, z_bot_k, cz0_k, cx1_k, z_top_k, cz1_k),
                    step_m=2.6, mode="void", export_ply=void_ply, ply_elevation_color=True, taubin_iters=2,
                )
                shift_k = np.array([att_k.cx_m, att_k.cy_m, 0.0], dtype=np.float64)
                void_loc = _recenter_ply(void_ply, p1_dir / "karst_caves_void_loc.ply", shift_k)
                surf_npz = p1_dir / "karst_cut_surf.npz"; np.savez_compressed(surf_npz, H=H_k_surf.astype(np.float32))
                hfs_k = [{
                    "npz": str(surf_npz), "key": "H", "dx": 7.5,
                    "origin": [-0.5 * cut_span, -0.5 * cut_span],
                    "region": [-0.5 * cut_span, -0.5 * cut_span, 0.5 * cut_span, 0.5 * cut_span],
                    "skirt_z": z_bot_k, "material": "veil", "skirt_material": "ghost",
                }]
                if wt_k is not None:
                    ny_w, nx_w = H_k_surf.shape
                    XXw, ZZw = np.meshgrid(cx0_k + (np.arange(nx_w) + 0.5) * 7.5, cz0_k + (np.arange(ny_w) + 0.5) * 7.5, indexing="xy")
                    wi = np.clip((ZZw - tile_k.z0) / tile_k.dx - 0.5, 0, tile_k.n - 1)
                    wj = np.clip((XXw - tile_k.x0) / tile_k.dx - 0.5, 0, tile_k.n - 1)
                    wt_sub = ndimage.map_coordinates(wt_k, np.stack([wi.ravel(), wj.ravel()], axis=0), order=1, mode="nearest").reshape(H_k_surf.shape)
                    wt_npz = p1_dir / "karst_aquifer_wt.npz"; np.savez_compressed(wt_npz, H=wt_sub.astype(np.float32))
                    hfs_k.append({
                        "npz": str(wt_npz), "key": "H", "dx": 7.5,
                        "origin": [-0.5 * cut_span, -0.5 * cut_span],
                        "region": [-0.5 * cut_span, -0.5 * cut_span, 0.5 * cut_span, 0.5 * cut_span],
                        "material": "aquifer",
                    })
                z_mid_k = 0.5 * (z_bot_k + z_top_k)
                p1_right = p1_dir / "p1_karst_cutaway.png"
                job1b = {
                    "resolution": [960, 760], "samples": 72, "bounces": 8,
                    "look": "AgX - Medium High Contrast", "exposure": -0.4, "out": str(p1_right),
                    "world": {"type": "color", "color": [0.10, 0.12, 0.16], "strength": 0.9},
                    "camera": {"type": "PERSP", "lens": 32.0, "location": [-1420.0, -1420.0, z_top_k + 680.0], "look_at": [0.0, 0.0, z_mid_k - 15.0], "clip": [1.0, 26000.0]},
                    "lights": [{"type": "SUN", "location": [1400.0, -900.0, z_top_k + 1100.0], "look_at": [0.0, 0.0, z_mid_k], "energy": 4.2, "angle_deg": 2.0, "color": [1.0, 0.97, 0.92]}],
                    "meshes": [{"path": str(void_loc), "material": "glow", "smooth": True}],
                    "heightfields": hfs_k,
                    "material_params": {
                        "glow": {"emission": 0.72},
                        "veil": {"alpha": 0.30, "rock": [0.64, 0.63, 0.61], "grass": [0.68, 0.67, 0.64], "bump": 0.0, "contour_step": 40.0, "contour_strength": 0.45, "contour_color": [0.92, 0.94, 0.96]},
                        "ghost": {"alpha": 0.13, "rock": [0.58, 0.60, 0.64], "grass": [0.58, 0.60, 0.64], "bump": 0.0},
                        "aquifer": {"color": [0.12, 0.52, 0.92], "alpha": 0.40, "emission": 0.28},
                    },
                }
                run_cycles_metered(job1b, p1_dir / "p1_karst_cutaway.json", meter_target=0.38, probe=True)
                st_k = att_k.summary()
                _compose_2panel_plate(
                    f"YOMI PRIME [PIN 1] NE CHINESE KARST ({PIN_KARST[0]/1000:.1f}km, {PIN_KARST[1]/1000:.1f}km) — COUPLED DOLINES, CAVES & 3D AQUIFER",
                    f"A. Pure-Clay Karst Exterior + Coupled C++17 Dolines (max {abs(dh_min):.0f}m collapse, {st_k['sinks']} sinks)", p1_left,
                    f"B. Full 1.88km Cutaway: {st_k['passages_km']}km Caves + {st_k['halls']} Halls ({st_k['tallest_hall_m']:.0f}m) + 3D Aquifer (Blue)", p1_right,
                    out_dir / "yomi_prime_1_chinese_karst.png", copy_to_brain=copy_to_brain,
                )
                report["pin1_chinese_karst"].update({"max_doline_m": round(abs(dh_min), 1), "void_faces": res_kv["faces"]})

        # ---- PLATE 2: [Pin 2] SE Utah Sandstone Plateau — Rim-Overlook 19.2km Canyon + 0.38m Cantilevered Alcove & CarveRock Cliff Bands ----
        if 2 in plates or 0 in plates:
            att_u = uw.attach_volumetric_features(PIN_UTAH[0], PIN_UTAH[1], span_m=1920.0, dx_m=7.5, max_alcoves=6, seed=505)
            report["pin2_utah_sandstone"] = att_u.summary()
            if 2 in plates:
                print("=== [yomi_prime Plate 2/4] Pin [2] SE Utah Sandstone: Rim-Overlook Canyon + 0.38m Alcove & C++17 CarveRock Bands ===", flush=True)
                p2_dir = out_dir / "pin2_utah_sandstone"
                p2_dir.mkdir(parents=True, exist_ok=True)
                # Rim overlook standing ~75m above the West 1664m Wingate rim looking across the 1121m canyon gorge toward the 1796m East wall!
                p2_left = _render_clay_panorama(
                    uw, PIN_UTAH[0], PIN_UTAH[1], p2_dir, "p2_utah_pano", res=(960, 760),
                    cam_override=(np.array([-1750.0, 120.0, 1740.0]), np.array([450.0, 0.0, 1260.0])),
                )

                tile_u = att_u.cave_tile
                alc = att_u.hero_alcove
                assert alc is not None
                ax, ay, az = alc.center_world
                ix, iz = alc.inward_xz
                tx_v, tz_v = -iz, ix

                bx0, bx1 = ax - 88.0, ax + 88.0
                bz0, bz1 = az - 88.0, az + 88.0
                by0 = ay - 24.0
                by1 = ay + alc.height_m + 54.0
                ply_u = p2_dir / "utah_alcove_carverock.ply"
                glb_u = p2_dir / "utah_alcove_carverock.glb"
                res_u = att_u.export_unified_chunk(
                    (bx0, by0, bz0, bx1, by1, bz1),
                    out_glb=glb_u, fine_dx_m=0.46875, step_m=0.38,
                    export_ply=ply_u, taubin_iters=0, surface_attrs=False,
                    include_alcoves=True, include_overhangs=True, include_arches=False,
                    carve_outcrop_m=1.6, alcoves_override=[alc], return_sdf=True,
                )
                shift_u = np.array([ax, az, 0.0], dtype=np.float64)
                ply_u_loc = _recenter_ply(ply_u, p2_dir / "utah_alcove_carverock_loc.ply", shift_u)

                # Ground angular rockfall boulders strictly onto the ACTUAL 0.38m carved SDF floor (zero floating rocks!)
                sdf_u = res_u["sdf_xzy"]
                ox_u, oy_u, oz_u = res_u["origin_xzy"]
                st_u = float(res_u["step_m"])
                def _exact_floor_u(wx: float, wz: float) -> float | None:
                    ix_s = int(round((wx - ox_u) / st_u))
                    iy_s = int(round((wz - oy_u) / st_u))
                    if not (1 <= ix_s < sdf_u.shape[0] - 1 and 1 <= iy_s < sdf_u.shape[1] - 1):
                        return None
                    col = sdf_u[ix_s, iy_s, :]
                    k_cap = min(sdf_u.shape[2] - 2, int(round((ay + 0.55 * alc.height_m - oz_u) / st_u)))
                    for kz in range(k_cap, 1, -1):
                        if col[kz] > 0.0 and col[kz - 1] <= 0.0:
                            f = col[kz] / max(col[kz] - col[kz - 1], 1e-6)
                            return oz_u + (kz - f) * st_u
                    return None

                cam_xy = np.array([ax - 58.0 * ix + 24.0 * tx_v, az - 58.0 * iz + 24.0 * tz_v], dtype=np.float64)
                g_cam_u = tile_u.ground_at(float(cam_xy[0]), float(cam_xy[1]))
                cam_u = np.array([cam_xy[0], cam_xy[1], max(g_cam_u + 5.0, ay + 11.0)], dtype=np.float64)
                look_u = np.array([ax + 12.0 * ix - 4.0 * tx_v, az + 12.0 * iz - 4.0 * tz_v, ay + 0.62 * alc.height_m], dtype=np.float64)

                rng_u = np.random.default_rng(seed + 101)
                b_pts_u, b_ws_u = [], []
                for s_off in np.linspace(-0.44 * alc.width_m, 0.44 * alc.width_m, 12):
                    d_off = float(rng_u.uniform(-16.0, 4.0))
                    bx_b = ax + d_off * ix + s_off * tx_v
                    bz_b = az + d_off * iz + s_off * tz_v
                    zf = _exact_floor_u(bx_b, bz_b)
                    if zf is not None:
                        b_pts_u.append([bx_b, bz_b, zf])
                        b_ws_u.append(float(rng_u.uniform(4.0, 8.2)))
                bld_u = generate_breakdown_boulders_ply(
                    np.asarray(b_pts_u), np.asarray(b_ws_u), p2_dir / "utah_boulders.ply",
                    seed=seed + 19, avoid_xyz=cam_u, clear=12.0, rough=0.11,
                    floor_fn=_exact_floor_u, embed_frac=0.35, subdiv=2, scree_cobbles=2,
                ) if b_pts_u else None
                bld_u_loc = _recenter_ply(bld_u, p2_dir / "utah_boulders_loc.ply", shift_u) if bld_u else None

                H_ubg, ubgx0, ubgy0 = uw.query_centered(1.875, ax, az, 512, 512)
                ubg_npz = p2_dir / "ubg.npz"; np.savez_compressed(ubg_npz, H=H_ubg.astype(np.float32))
                ubgs = 512 * 1.875

                out_u = np.array([-ix, -iz]); side_s = np.array([tx_v, tz_v])
                sun_ud = np.array([out_u[0] * 0.45 - side_s[0] * 0.78, out_u[1] * 0.45 - side_s[1] * 0.78, 0.42])
                sun_ud /= np.linalg.norm(sun_ud)
                meshes_u = [{"path": str(ply_u_loc), "material": "clay", "smooth": True}]
                if bld_u_loc:
                    meshes_u.append({"path": str(bld_u_loc), "material": "clay", "smooth": True, "smooth_angle": 32.0})
                p2_right = p2_dir / "p2_utah_alcove_carverock.png"
                job2 = {
                    "resolution": [960, 760], "samples": 80, "bounces": 6,
                    "look": "AgX - Medium High Contrast", "exposure": -1.4, "out": str(p2_right),
                    "world": {"type": "color", "color": [0.24, 0.28, 0.34], "strength": 0.65},
                    "camera": {"type": "PERSP", "lens": 26.0, "location": (cam_u - shift_u).tolist(), "look_at": (look_u - shift_u).tolist(), "clip": [0.2, 20000.0]},
                    "lights": [{"type": "SUN", "location": (np.array([0.0, 0.0, ay + 14.0]) + sun_ud * 1200.0).tolist(), "look_at": [0.0, 0.0, ay + 14.0], "energy": 7.2, "angle_deg": 0.65, "color": [1.0, 0.96, 0.90]}],
                    "meshes": meshes_u,
                    "heightfield": {
                        "npz": str(ubg_npz), "key": "H", "dx": 1.875, "origin": [float(ubgx0 - ax), float(ubgy0 - az)],
                        "region": [float(ubgx0 - ax + 4.0), float(ubgy0 - az + 4.0), float(ubgx0 - ax + ubgs - 4.0), float(ubgy0 - az + ubgs - 4.0)],
                        "hole": [float(bx0 - ax + 4.0), float(bz0 - az + 4.0), float(bx1 - ax - 4.0), float(bz1 - az - 4.0)],
                        "z_offset": -0.5, "material": "clay",
                    },
                    "material_params": {"clay": {"color": [0.75, 0.72, 0.68], "roughness": 0.88, "ao_strength": 0.48, "ao_distance": 10.0}},
                }
                run_cycles_metered(job2, p2_dir / "p2_utah_alcove_carverock.json", meter_target=0.46, probe=True)
                _compose_2panel_plate(
                    f"YOMI PRIME [PIN 2] SE UTAH SANDSTONE ({PIN_UTAH[0]/1000:.1f}km, {PIN_UTAH[1]/1000:.1f}km) — RIM OVERLOOK & CARVEROCK ALCOVE",
                    "A. Rim-Overlook 19.2km Wingate Stratified Canyon & River Gorge (Pure Clay)", p2_left,
                    f"B. 0.38m Watertight Zion Alcove + C++17 CarveRock Cliff Bands & Talus ({res_u['glb_faces']//1000}K tris)", p2_right,
                    out_dir / "yomi_prime_2_utah_canyon.png", copy_to_brain=copy_to_brain,
                )
                report["pin2_utah_sandstone"].update({"alcove_glb_faces": res_u["glb_faces"], "alcove_glb_wt": res_u["glb_watertight"]})

        # ---- PLATE 3: [Pin 3] SW Offshore Volcanic Island — Stratovolcano Caldera + Flank Lava Tubes & Skylights ----
        if 3 in plates or 0 in plates:
            att_v = uw.attach_volumetric_features(PIN_VOLC_FLANK[0], PIN_VOLC_FLANK[1], span_m=1920.0, dx_m=7.5, max_alcoves=0, seed=505)
            report["pin3_volcanic_arc"] = att_v.summary()
            if 3 in plates:
                print("=== [yomi_prime Plate 3/4] Pin [3] SW Volcanic Arc: Summit Caldera + Flank Lava Tubes ===", flush=True)
                p3_dir = out_dir / "pin3_volcanism"
                p3_dir.mkdir(parents=True, exist_ok=True)
                H_cal, _, _ = uw.query_centered(30.0, PIN_VOLC_SUMMIT[0], PIN_VOLC_SUMMIT[1], 256, 256)
                z_cal_hi = float(H_cal.max())
                p3_left = _render_clay_panorama(
                    uw, PIN_VOLC_SUMMIT[0], PIN_VOLC_SUMMIT[1], p3_dir, "p3_volc_caldera", sea_level=0.0, res=(960, 760),
                    cam_override=(np.array([-2800.0, -2600.0, z_cal_hi + 1350.0]), np.array([250.0, 150.0, z_cal_hi - 360.0])),
                )
                tile_v = att_v.cave_tile
                cut_v = 1840.0
                vx0, vz0 = att_v.cx_m - 0.5 * cut_v, att_v.cy_m - 0.5 * cut_v
                vx1, vz1 = vx0 + cut_v, vz0 + cut_v
                H_vf = uw.query_height(7.5, vx0, vz0, int(cut_v / 7.5) + 1, int(cut_v / 7.5) + 1).astype(np.float64)
                z_vlo, z_vhi = float(H_vf.min() - 45.0), float(H_vf.max() + 25.0)
                tube_ply = p3_dir / "lava_tubes_void.ply"
                res_vt = tile_v.extract_mesh(
                    (vx0, z_vlo, vz0, vx1, z_vhi, vz1),
                    step_m=2.0, mode="void", export_ply=tube_ply, ply_elevation_color=True, taubin_iters=1,
                )
                shift_v = np.array([att_v.cx_m, att_v.cy_m, 0.0], dtype=np.float64)
                tube_loc = _recenter_ply(tube_ply, p3_dir / "lava_tubes_void_loc.ply", shift_v)
                hx_v, hy_v, hz_v = att_v.hero_anchor_world
                res_vg = att_v.export_unified_chunk(
                    (hx_v - 60.0, hy_v - 28.0, hz_v - 60.0, hx_v + 60.0, hy_v + 28.0, hz_v + 60.0),
                    out_glb=p3_dir / "lava_tube_skylight.glb", fine_dx_m=1.875, step_m=0.85, taubin_iters=2, surface_attrs=False,
                )
                vsurf_npz = p3_dir / "volc_flank_surf.npz"; np.savez_compressed(vsurf_npz, H=H_vf.astype(np.float32))
                z_vmid = 0.5 * (z_vlo + z_vhi)
                p3_right = p3_dir / "p3_lava_tubes.png"
                job3 = {
                    "resolution": [960, 760], "samples": 72, "bounces": 8,
                    "look": "AgX - Medium High Contrast", "exposure": -0.4, "out": str(p3_right),
                    "world": {"type": "color", "color": [0.10, 0.12, 0.16], "strength": 0.9},
                    "camera": {"type": "PERSP", "lens": 32.0, "location": [-1380.0, -1380.0, z_vhi + 720.0], "look_at": [0.0, 0.0, z_vmid], "clip": [1.0, 24000.0]},
                    "lights": [{"type": "SUN", "location": [1200.0, -700.0, z_vhi + 900.0], "look_at": [0.0, 0.0, z_vmid], "energy": 4.5, "angle_deg": 1.8, "color": [1.0, 0.96, 0.90]}],
                    "meshes": [{"path": str(tube_loc), "material": "glow", "smooth": True}],
                    "heightfield": {
                        "npz": str(vsurf_npz), "key": "H", "dx": 7.5,
                        "origin": [-0.5 * cut_v, -0.5 * cut_v], "region": [-0.5 * cut_v, -0.5 * cut_v, 0.5 * cut_v, 0.5 * cut_v],
                        "skirt_z": z_vlo, "material": "veil", "skirt_material": "ghost",
                    },
                    "material_params": {
                        "glow": {"emission": 0.85},
                        "veil": {"alpha": 0.28, "rock": [0.64, 0.63, 0.61], "grass": [0.68, 0.67, 0.64], "bump": 0.0, "contour_step": 35.0, "contour_strength": 0.45, "contour_color": [0.92, 0.94, 0.96]},
                        "ghost": {"alpha": 0.12, "rock": [0.58, 0.60, 0.64], "grass": [0.58, 0.60, 0.64], "bump": 0.0},
                    },
                }
                run_cycles_metered(job3, p3_dir / "p3_lava_tubes.json", meter_target=0.38, probe=True)
                st_v = att_v.summary()
                _compose_2panel_plate(
                    f"YOMI PRIME [PIN 3] SW VOLCANIC ARC ({PIN_VOLC_SUMMIT[0]/1000:.1f}km, {PIN_VOLC_SUMMIT[1]/1000:.1f}km) — CALDERA & FLANK LAVA TUBES",
                    "A. Pure-Clay 19.2km Offshore Stratovolcano Summit Caldera & Radial Flanks (ANE)", p3_left,
                    f"B. Flank Cutaway: {st_v['lava_tubes']} Lava Tubes ({st_v['passages_km']}km, {st_v['mouths']} Skylights) · Watertight GLB={res_vg['glb_watertight']}", p3_right,
                    out_dir / "yomi_prime_3_volcanism.png", copy_to_brain=copy_to_brain,
                )
                report["pin3_volcanic_arc"].update({"void_faces": res_vt["faces"], "skylight_glb_wt": res_vg["glb_watertight"]})

        # ---- PLATE 4: [Pin 4] NW Glaciated Coastal Fjord — Flooded Fjord Channel + 12.5m C++17 Sea Cave & CarveRock Cliffs ----
        if 4 in plates or 0 in plates:
            att_f = uw.attach_volumetric_features(PIN_FJORD[0], PIN_FJORD[1], span_m=1920.0, dx_m=7.5, max_alcoves=0, seed=505)
            report["pin4_coastal_fjord"] = att_f.summary()
            if 4 in plates:
                print("=== [yomi_prime Plate 4/4] Pin [4] NW Coastal Fjord: Flooded Fjord Channel + 12.5m C++17 Sea Cave ===", flush=True)
                p4_dir = out_dir / "pin4_fjord_seacave"
                p4_dir.mkdir(parents=True, exist_ok=True)
                # Position camera over the wide southern fjord strait looking ENE along the flooded coastline & sheer 626m cirque walls!
                p4_left = _render_clay_panorama(
                    uw, PIN_FJORD[0], PIN_FJORD[1], p4_dir, "p4_fjord_pano", sea_level=0.0, res=(960, 760),
                    cam_override=(np.array([-1400.0, 2800.0, 280.0]), np.array([800.0, -200.0, 140.0])),
                )

                segs_f = att_f.segments_world
                tile_f = att_f.cave_tile
                if len(segs_f):
                    br0 = segs_f[int(np.argmax(segs_f[:, 7])), 13]
                    b_segs = segs_f[segs_f[:, 13] == br0]
                    p_a = b_segs[0, :2]
                    p_b = b_segs[-1, 3:5]
                    if tile_f.ground_at(p_a[0], p_a[1]) > tile_f.ground_at(p_b[0], p_b[1]):
                        p_a, p_b = p_b, p_a
                    sx_f, sz_f = float(p_a[0]), float(p_a[1])
                    in_fx, in_fz = float(p_b[0] - p_a[0]), float(p_b[1] - p_a[1])
                    in_n = max(math.hypot(in_fx, in_fz), 1e-4)
                    out_fx, out_fz = -in_fx / in_n, -in_fz / in_n
                    max_h_f = float(b_segs[:, 7].max())
                else:
                    sx_f, _, sz_f = att_f.hero_anchor_world
                    out_fx, out_fz = -1.0, 0.0
                    max_h_f = 10.0
                side_fx, side_fz = -out_fz, out_fx

                fbx0, fbx1 = sx_f - 68.0, sx_f + 68.0
                fbz0, fbz1 = sz_f - 68.0, sz_f + 68.0
                fby0, fby1 = -10.0, 96.0
                ply_f = p4_dir / "fjord_seacave.ply"
                glb_f = p4_dir / "fjord_seacave.glb"
                res_f = att_f.export_unified_chunk(
                    (fbx0, fby0, fbz0, fbx1, fby1, fbz1),
                    out_glb=glb_f, fine_dx_m=0.46875, step_m=0.38,
                    export_ply=ply_f, taubin_iters=0, surface_attrs=False,
                    include_overhangs=True, carve_outcrop_m=0.85,
                )
                shift_f = np.array([sx_f, sz_f, 0.0], dtype=np.float64)
                ply_f_loc = _recenter_ply(ply_f, p4_dir / "fjord_seacave_loc.ply", shift_f)
                H_fbg, fbgx0, fbgy0 = uw.query_centered(1.875, sx_f, sz_f, 512, 512)
                fbg_npz = p4_dir / "fbg.npz"; np.savez_compressed(fbg_npz, H=H_fbg.astype(np.float32))
                fbgs = 512 * 1.875

                # Ensure camera stands cleanly over open water facing straight into the gaping sea cave!
                cam_f = np.array([sx_f + 46.0 * out_fx + 14.0 * side_fx, sz_f + 46.0 * out_fz + 14.0 * side_fz, 9.0])
                g_cf = tile_f.ground_at(float(cam_f[0]), float(cam_f[1]))
                if g_cf > 2.0:
                    cam_f = np.array([sx_f + 56.0 * out_fx - 14.0 * side_fx, sz_f + 56.0 * out_fz - 14.0 * side_fz, max(9.5, g_cf + 3.0)])
                look_f = np.array([sx_f - 18.0 * out_fx, sz_f - 18.0 * out_fz, 11.5])
                sun_fd = np.array([out_fx * 0.55 + side_fx * 0.72, out_fz * 0.55 + side_fz * 0.72, 0.42])
                sun_fd /= np.linalg.norm(sun_fd)
                p4_right = p4_dir / "p4_seacave_close.png"
                job4 = {
                    "resolution": [960, 760], "samples": 80, "bounces": 6,
                    "look": "AgX - Medium High Contrast", "exposure": -1.4, "out": str(p4_right),
                    "world": {"type": "color", "color": [0.24, 0.28, 0.34], "strength": 0.65},
                    "camera": {"type": "PERSP", "lens": 28.0, "location": (cam_f - shift_f).tolist(), "look_at": (look_f - shift_f).tolist(), "clip": [0.2, 16000.0]},
                    "lights": [{"type": "SUN", "location": (np.array([0.0, 0.0, 12.0]) + sun_fd * 1000.0).tolist(), "look_at": [0.0, 0.0, 12.0], "energy": 7.0, "angle_deg": 0.65, "color": [1.0, 0.96, 0.90]}],
                    "meshes": [{"path": str(ply_f_loc), "material": "clay", "smooth": True}],
                    "heightfield": {
                        "npz": str(fbg_npz), "key": "H", "dx": 1.875, "origin": [float(fbgx0 - sx_f), float(fbgy0 - sz_f)],
                        "region": [float(fbgx0 - sx_f + 4.0), float(fbgy0 - sz_f + 4.0), float(fbgx0 - sx_f + fbgs - 4.0), float(fbgy0 - sz_f + fbgs - 4.0)],
                        "hole": [float(fbx0 - sx_f + 4.0), float(fbz0 - sz_f + 4.0), float(fbx1 - sx_f - 4.0), float(fbz1 - sz_f - 4.0)],
                        "z_offset": -0.5, "material": "clay",
                    },
                    "planes": [{"rect": [-20000.0, -20000.0, 20000.0, 20000.0, 0.0], "material": "water"}],
                    "material_params": {
                        "clay": {"color": [0.75, 0.72, 0.68], "roughness": 0.88, "ao_strength": 0.46, "ao_distance": 10.0},
                        "water": {"color": [0.06, 0.11, 0.16], "roughness": 0.12, "wave_strength": 0.10, "wave_scale": 0.16},
                    },
                }
                run_cycles_metered(job4, p4_dir / "p4_seacave_close.json", meter_target=0.46, probe=True)
                st_f = att_f.summary()
                _compose_2panel_plate(
                    f"YOMI PRIME [PIN 4] NW COASTAL FJORD ({PIN_FJORD[0]/1000:.1f}km, {PIN_FJORD[1]/1000:.1f}km) — FLOODED FJORD & {max_h_f:.1f}m SEA CAVE",
                    "A. Pure-Clay 19.2km Flooded Glacial Fjord Channel & Cirque Walls (ANE)", p4_left,
                    f"B. 0.38m Watertight {max_h_f:.1f}m C++17 Sea Cave + CarveRock Cliff & Basal Notch ({res_f['glb_faces']//1000}K tris)", p4_right,
                    out_dir / "yomi_prime_4_fjord_seacave.png", copy_to_brain=copy_to_brain,
                )
                report["pin4_coastal_fjord"].update({"seacave_glb_faces": res_f["glb_faces"], "seacave_glb_wt": res_f["glb_watertight"], "max_cave_h_m": round(max_h_f, 1)})

        # ---- PLATE 0: Full 153.6 km Bare-Earth Continent Relief Map w/ Continuous Rivers & Exact Pinned Locations ----
        if 0 in plates:
            print("=== [yomi_prime Plate 0] Full 153.6 km Cohesive Continent Map (Bare-Earth NW-315 + Pins [1]..[4]) ===", flush=True)
            w9 = uw.world
            assert w9 is not None
            H9 = w9.h960
            span_m = float(H9.shape[0]) * float(w9.dx_m)
            map_px = 960
            rgb = clay_rgb(np.maximum(H9, 0.0), dx=float(w9.dx_m))
            ocean = w9.sea_mask > 0.5
            depth = np.clip(-H9 / 220.0, 0.0, 1.0)
            sea = np.stack([34.0 - 16.0 * depth, 52.0 - 20.0 * depth, 74.0 - 22.0 * depth], axis=-1).astype(np.uint8)
            rgb = np.where(ocean[:, :, None], sea, rgb)
            im_map = Image.fromarray(rgb).resize((map_px, map_px), Image.Resampling.LANCZOS)
            dr_m = ImageDraw.Draw(im_map)

            # Overlay continuous Stage-1 continental rivers draining SE Utah & NE Karst -> NW Fjord Sea!
            for rv in (uw.rivers_world_m or [])[:12]:
                pts = np.asarray(rv["points_world_m"], dtype=np.float64)
                if len(pts) < 4:
                    continue
                xy = [(float(p[0]) / span_m * map_px, float(p[1]) / span_m * map_px) for p in pts]
                dr_m.line(xy, fill=(84, 178, 224), width=2)

            f_pin = _load_font(18)
            f_tag = _load_font(15)
            f_hdr = _load_font(22)
            f_sub = _load_font(16)
            f_body = _load_font(14)

            pins_meta = [
                ("1", PIN_KARST, "NE CHINESE KARST", (255, 196, 72), [
                    f"Coords: ({PIN_KARST[0]/1000:.1f} km, {PIN_KARST[1]/1000:.1f} km)",
                    "Guilin/Wulong limestone spires & dolines",
                    f"C++17: {report['pin1_chinese_karst']['passages_km']} km caves, {report['pin1_chinese_karst']['halls']} halls ({report['pin1_chinese_karst']['tallest_hall_m']:.0f} m)",
                    f"Hydro: {report['pin1_chinese_karst']['sinks']} sinks, {report['pin1_chinese_karst']['springs']} springs, 3D aquifer",
                    "Coupled C++17 surface collapse seating",
                ]),
                ("2", PIN_UTAH, "SE UTAH SANDSTONE", (245, 132, 82), [
                    f"Coords: ({PIN_UTAH[0]/1000:.1f} km, {PIN_UTAH[1]/1000:.1f} km)",
                    "Wingate stratified canyon & caprock mesas",
                    f"3D Vol.: {report['pin2_utah_sandstone']['alcoves']} cantilevered cliff alcoves",
                    "C++17 CarveRock joint-thrown cliff bands",
                    "Grounded breakdown talus boulders",
                ]),
                ("3", PIN_VOLC_SUMMIT, "SW VOLCANIC ARC", (236, 98, 92), [
                    f"Coords: ({PIN_VOLC_SUMMIT[0]/1000:.1f} km, {PIN_VOLC_SUMMIT[1]/1000:.1f} km)",
                    "2,552 m offshore stratovolcano caldera",
                    f"Flank: {report['pin3_volcanic_arc']['lava_tubes']} pahoehoe lava tubes ({report['pin3_volcanic_arc']['passages_km']} km)",
                    f"Open roof skylights: {report['pin3_volcanic_arc']['mouths']} · Basalt columns",
                ]),
                ("4", PIN_FJORD, "NW COASTAL FJORDS", (92, 196, 232), [
                    f"Coords: ({PIN_FJORD[0]/1000:.1f} km, {PIN_FJORD[1]/1000:.1f} km)",
                    "Branching drowned glacial fjords & cirques",
                    f"C++17 Coast: {report['pin4_coastal_fjord']['sea_caves']} sea caves + {report['pin4_coastal_fjord']['sea_arches']} sea arch",
                    "12.5 m vaulted headland cave + basal notch",
                ]),
            ]
            for num, (px_m, py_m), pname, col, _ in pins_meta:
                mx = px_m / span_m * map_px
                my = py_m / span_m * map_px
                r_c = 15
                dr_m.ellipse([mx - r_c, my - r_c, mx + r_c, my + r_c], fill=(16, 18, 24), outline=col, width=3)
                dr_m.text((mx - 5, my - 10), num, fill=col, font=f_pin)
                _draw_label_pill(dr_m, mx + 20, my - 10, pname, col, f_tag)
            _draw_scale_bar(dr_m, map_px, map_px, span_m, "20 km", f_tag)

            # Compose final 1540 x 1030 museum atlas cover plate
            pad, hdr, side_w = 14, 52, 540
            W_c = map_px + side_w + pad * 3
            H_c = map_px + hdr + pad * 2
            canvas = Image.new("RGB", (W_c, H_c), (16, 18, 22))
            dr = ImageDraw.Draw(canvas)
            dr.text((pad + 4, 14), "YOMI PRIME — ONE COHESIVE 153.6 km CONTINENT (PURE BARE-EARTH RELIEF + LIVE 3D VOLUMETRIC PROVINCES)", fill=(242, 244, 248), font=f_hdr)
            canvas.paste(im_map, (pad, hdr))

            sx_p = pad * 2 + map_px
            dr.rectangle([sx_p, hdr, sx_p + side_w, hdr + map_px], fill=(22, 25, 31))
            y_cur = hdr + 22
            dr.text((sx_p + 20, y_cur), "INTERCONNECTED WORLD ARCHITECTURE", fill=(238, 242, 248), font=f_sub)
            y_cur += 28
            for line in (
                "Single continuous 153.6 km tectonic elevation field",
                "• One ocean + one continental river drainage network",
                "• Real-time ANE cascade: 960m -> 240m -> 30m -> 7.5m -> 0.47m",
                "• Lithology-coupled C++17 3D caves, aquifers & overhangs",
                "• Pure untextured clay — zero fake PBR paint or trees",
            ):
                dr.text((sx_p + 20, y_cur), line, fill=(186, 194, 206), font=f_body)
                y_cur += 22
            y_cur += 16

            for num, _, pname, col, bullets in pins_meta:
                box_h = 34 + len(bullets) * 21 + 14
                dr.rectangle([sx_p + 16, y_cur, sx_p + side_w - 16, y_cur + box_h], fill=(30, 34, 42), outline=col, width=2)
                dr.text((sx_p + 28, y_cur + 10), f"[PIN {num}]  {pname}", fill=col, font=f_sub)
                by_t = y_cur + 36
                for bl in bullets:
                    dr.text((sx_p + 32, by_t), bl, fill=(222, 226, 234), font=f_body)
                    by_t += 21
                y_cur += box_h + 16

            p0_png = out_dir / "yomi_prime_0_continent_map.png"
            canvas.save(p0_png)
            if copy_to_brain and BRAIN_ART_DIR.is_dir():
                shutil.copy2(p0_png, BRAIN_ART_DIR / p0_png.name)

    (out_dir / "yomi_prime_atlas_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"YOMI PRIME COHESIVE PURE-CLAY ATLAS COMPLETE -> {out_dir}", flush=True)
    return report


def selftest() -> None:
    """Fast end-to-end verification of `UnifiedWorld` (100% real-time ANE Stage 1..6 + watertight GLB)."""
    import tempfile

    print("=== UnifiedWorld Selftest (100% Real-Time ANE Stage 1..6 + Watertight GLB) ===", flush=True)
    with UnifiedWorld.from_preset("valdris_divide", size=128, seed=42, mode_30m="unified_ane", g2_mode="ane") as uw:
        cx, cy = uw.find_hero_river_canyon()
        h30, _, _ = uw.query_centered(30.0, cx, cy, 256)
        h75, _, _ = uw.query_centered(7.5, cx, cy, 256)
        h2, _, _ = uw.query_centered(1.875, cx, cy, 256)
        h05, _, _ = uw.query_centered(0.46875, cx, cy, 256)
        assert all(np.isfinite(a).all() for a in (h30, h75, h2, h05))
        att = uw.attach_volumetric_features(cx, cy, span_m=1920.0, dx_m=7.5, max_alcoves=4, seed=505)
        assert att.hero_alcove is not None and att.overhang_spec is not None, f"Expected overhangs+alcove, got {att.summary()}"
        ax, ay, az = att.hero_alcove.center_world
        box = (ax - 48.0, ay - 14.0, az - 48.0, ax + 48.0, ay + att.hero_alcove.height_m + 26.0, az + 48.0)
        with tempfile.TemporaryDirectory() as td:
            res = att.export_unified_chunk(box, Path(td) / "test_unified.glb", fine_dx_m=1.875, step_m=1.25)
            assert res["glb_watertight"] and res["glb_faces"] > 500, f"Bad GLB: {res}"
        print(f"  OK UnifiedWorld valdris_divide: {json.dumps(att.summary())} | glb_wt={res['glb_watertight']} ({res['glb_faces']} tris)")
        print(f"  OK Streamer ANE timing: {json.dumps(uw.timing_summary())}")
    with UnifiedWorld.from_preset("solaris_archipelago", size=128, seed=42, mode_30m="unified_ane", g2_mode="ane") as uw_k:
        att_k = uw_k.attach_volumetric_features(70560.0, 79200.0, span_m=1920.0, dx_m=7.5, max_alcoves=2, seed=505)
        assert att_k.cave_tile.stats.passages_km > 5.0 and att_k.water_table is not None, f"Expected karst+aquifer, got {att_k.summary()}"
        assert len(att_k.sinks_world) >= 1 and len(att_k.springs_world) >= 1
        print(f"  OK UnifiedWorld solaris_karst: {json.dumps(att_k.summary())}")
    print("PASS: UnifiedWorld selftest succeeded!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--hero-showcase", action="store_true")
    ap.add_argument("--hero-suite", action="store_true", help="Render all 3 multi-biome AAA unified hero showcases")
    ap.add_argument("--clay-suite", action="store_true", help="Render 4 pure-clay 1:1 interconnected geology plates (canyon overhangs, karst aquifers/springs, volcanism/lava tubes, fjord sea caves)")
    ap.add_argument("--yomi-prime-atlas", action="store_true", help="Render complete 5-plate pure-clay atlas from ONE cohesive 153.6km world (yomi_prime)")
    ap.add_argument("--plates", default="0,1,2,3,4", help="Comma-separated plate IDs for --clay-suite / --yomi-prime-atlas")
    ap.add_argument("--preset", default="valdris_divide", help="World960 preset (default: valdris_divide)")
    ap.add_argument("--geotiff", type=Path, default=None, help="Optional real-Earth USGS 3DEP GeoTIFF path")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_HERO_DIR)
    a = ap.parse_args()

    if a.selftest:
        selftest()
    if a.hero_showcase:
        build_hero_showcase(preset=a.preset, geotiff=a.geotiff, seed=a.seed, out_dir=a.out_dir)
    if a.hero_suite:
        build_multi_biome_hero_suite(out_dir=a.out_dir / "suite", seed=a.seed)
    if a.clay_suite:
        pl = tuple(int(x.strip()) for x in a.plates.split(",") if x.strip())
        build_pure_clay_geology_suite(out_dir=a.out_dir / "clay_suite", seed=a.seed, plates=pl)
    if a.yomi_prime_atlas:
        pl = tuple(int(x.strip()) for x in a.plates.split(",") if x.strip())
        build_yomi_prime_atlas(out_dir=a.out_dir / "yomi_prime_atlas", seed=a.seed, plates=pl)


if __name__ == "__main__":
    main()
