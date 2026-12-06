#!/usr/bin/env python3
"""Unified Yomi-Terrain End-to-End Multi-Scale + Volumetric 3D Engine (`stage_f/unified_world.py`).

Unifies all 6 stages of Yomi-Terrain into ONE single world-meter coordinate system:
  - Stage 1 (960 m):     Multi-biome physically eroded `World960` (`stage_g/world_builder.py`) OR real-Earth USGS 3DEP GeoTIFF.
  - Stage 2 (240 m):     Locked 2-step ANE `G2` (`build/exports/g2_v2/s2`) or `G2 v3` (`build/g2_v3_weights`).
  - Stage 3 (30 m):      Exported 1-step 100% ANE `lv30_v5_polish_g2500_ane` + halo-padded caprock mesa/strata physics + river carving.
  - Stage 4 (7.5 m):     Apple Neural Engine Core ML (`lv75_v5_onpolicy_s1_ane`) + smooth 3D crust beds + halo-padded sedimentary & biome physics.
  - Stage 5 (1.875 m ->  Apple Neural Engine Core ML (`lv_walk_v5_onpolicy_s1_ane`) + halo-padded walk-scale strata & biome geomorphic physics.
             0.469 m):
  - Stage 6 (3D Vol.):   Biome-aware C++17 `CaveTile` (`volumetric/caves/engine.py`) + Hermite QEF Dual Contouring.

Usage:
    /Users/krisalberic/Code/Pilgrim/build/td-venv/bin/python -u stage_f/unified_world.py --selftest
    /Users/krisalberic/Code/Pilgrim/build/td-venv/bin/python -u stage_f/unified_world.py --yomi-prime-atlas
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage

REPO = Path(__file__).resolve().parents[1]
for _p in (str(REPO), str(REPO / "stage_f"), str(REPO / "stage_g")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import physics as PH  # noqa: E402
import stage_g.world_builder as WB  # noqa: E402
from stage_f.hydrology import (  # noqa: E402
    ROCK_HARDNESS,
    HydrologySolution,
    export_water_surface_ply,
    solve_coupled_hydrology,
)
from stage_f.infinite_streamer import (  # noqa: E402
    EarthGeoTIFFSource,
    InfiniteTerrainStreamer,
)
from stage_f.world_store240 import WorldStore240Source  # noqa: E402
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
)

DEFAULT_HERO_DIR = REPO / "build/exports/unified_hero"

_SANDSTONE_FAMILIES = frozenset({"sandstone_pillars", "canyon", "table_mountains", "sandstone_hills", "badlands"})
_KARST_FAMILIES = frozenset({"karst", "karst_plateau", "limestone_downs"})
_VOLCANIC_FAMILIES = frozenset({"volcanic_islands", "volcanic_highlands"})
_COASTAL_CLIFF_FAMILIES = frozenset({"fjords"})
_CRYSTALLINE_FAMILIES = frozenset({"granite_domes", "glacial", "shield_lake_country"})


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
        w9 = getattr(self._streamer, "world", None)
        phys_meta = {}
        if w9 is not None and getattr(w9, "precip_960", None) is not None:
            phys_meta = {
                "wave_power": round(w9.sample_field_world_m("wave_power_960", self.cx_m, self.cy_m), 2),
                "precip": round(w9.sample_field_world_m("precip_960", self.cx_m, self.cy_m), 2),
                "regolith_m": round(w9.sample_field_world_m("regolith_960", self.cx_m, self.cy_m), 1),
                "biomass": round(w9.sample_field_world_m("biomass_960", self.cx_m, self.cy_m), 2),
                "hardness": round(w9.sample_field_world_m("hardness_960", self.cx_m, self.cy_m, 0.5), 2),
            }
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
            **phys_meta,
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
        stress_weathering: PH.StressWeatheringConfig | None = None,
        lithology_cfg: PH.LithologyConfig | None = None,
        columnar_basalt_amp_m: float = 0.0,
        columnar_basalt_dia_m: float = 2.0,
        ply_stress_color: bool = False,
        include_water: bool = False,
        water_ply: Path | str | None = None,
        water_glb: Path | str | None = None,
    ) -> dict:
        """Stream fine `1.875 m` / `0.469 m` ANE terrain over `box_world`, couple surface+subsurface hydrology,
        fuse with live C++17 caves, karst seating, springs/swallets, C++17 `carve_native` CarveRock cliff outcrops,
        3D Hex columnar basalt, 3D Voxel-FEM stress-coupled weathering & Walk-on-Spheres PDE, overhangs & alcoves,
        and export watertight `.glb` (+ optional 3D river/spring/sea water mesh)."""
        import trimesh

        x0, y0, z0, x1, y1, z1 = [float(v) for v in box_world]
        pad_m = max(32.0, 12.0 * float(fine_dx_m))
        qx0 = math.floor((x0 - pad_m) / float(fine_dx_m)) * float(fine_dx_m)
        qz0 = math.floor((z0 - pad_m) / float(fine_dx_m)) * float(fine_dx_m)
        nx_f = int(math.ceil((x1 + pad_m - qx0) / float(fine_dx_m))) + 2
        nz_f = int(math.ceil((z1 + pad_m - qz0) / float(fine_dx_m))) + 2

        t_q = time.perf_counter()
        H_fine = self._streamer.query_region(float(fine_dx_m), qx0, qz0, nx_f, nz_f).astype(np.float64)
        hydro_info = None
        if include_water or water_ply is not None or water_glb is not None:
            sea_lvl = float(self.sea_level) if math.isfinite(float(self.sea_level)) else None
            rk_names = {ROCK_LIMESTONE: "limestone", ROCK_SANDSTONE: "sandstone", ROCK_VOLCANIC: "volcanic", ROCK_CRYSTALLINE: "crystalline", ROCK_SAND: "sand"}
            hd_val = ROCK_HARDNESS.get(rk_names.get(self.rock_id, "limestone"), 0.65)
            ws_ref = getattr(self._streamer, "world_store", None)
            area_up = None
            if ws_ref is not None and hasattr(ws_ref, "area240_m2_patch"):
                gx0 = int(math.floor(qx0 / 240.0)) - 2
                gz0 = int(math.floor(qz0 / 240.0)) - 2
                gx1 = int(math.floor((qx0 + nx_f * fine_dx_m) / 240.0)) + 3
                gz1 = int(math.floor((qz0 + nz_f * fine_dx_m) / 240.0)) + 3
                a240 = ws_ref.area240_m2_patch(gx0, gz0, gx1 - gx0, gz1 - gz0)
                ux = (qx0 + (np.arange(nx_f, dtype=np.float64) + 0.5) * fine_dx_m) / 240.0 - gx0 - 0.5
                uz = (qz0 + (np.arange(nz_f, dtype=np.float64) + 0.5) * fine_dx_m) / 240.0 - gz0 - 0.5
                zz_a, xx_a = np.meshgrid(uz, ux, indexing="ij")
                area_up = ndimage.map_coordinates(a240.astype(np.float64), [zz_a, xx_a], order=1, mode="nearest")
            sol_w = solve_coupled_hydrology(
                H_fine,
                dx_m=float(fine_dx_m),
                x0_m=qx0,
                z0_m=qz0,
                area_up_m2=area_up,
                hardness=hd_val,
                sea_level=sea_lvl,
                sinks_world=self.sinks_world,
                springs_world=self.springs_world,
                carve_channels=True,
                deposit_alluvium=True,
            )
            H_fine = sol_w.h_eroded.astype(np.float64)
            w_ply_out = water_ply if water_ply is not None else (Path(out_glb).with_name(Path(out_glb).stem + "_water.ply"))
            w_mesh = export_water_surface_ply(sol_w, w_ply_out, box_xy=(x0, z0, x1, z1), export_glb=water_glb)
            hydro_info = {**sol_w.summary(), "water_mesh": w_mesh}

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
        w9 = getattr(self._streamer, "world", None)
        lcfg_eff = lithology_cfg if lithology_cfg is not None else (getattr(w9, "lithology_cfg", None) if w9 is not None else None)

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
            stress_weathering=stress_weathering,
            lithology_cfg=lcfg_eff,
            columnar_basalt_amp_m=float(columnar_basalt_amp_m),
            columnar_basalt_dia_m=float(columnar_basalt_dia_m),
            ply_stress_color=bool(ply_stress_color),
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
        if hydro_info is not None:
            res["hydrology"] = hydro_info
        return res


# ---- Unified World API ----

class UnifiedWorld:
    """Single cohesive API wrapping Stage 1 (`World960` / GeoTIFF) -> Stage 2 (`G2 v3`) -> Stage 3 (`lv30` neural
    + caprock strata + zero-halo river carving) -> Stage 4 (`7.5 m` ANE + stepped beds & biome physics) ->
    Stage 5 (`1.875 m`/`0.469 m` ANE + 3D crust beds + walk-scale strata & biome physics) ->
    Stage 6 (biome-aware C++17 volumetric caves, arches, lava tubes & undercut sandstone cliff alcoves)."""

    def __init__(
        self,
        world: WB.World960 | None = None,
        earth_source: EarthGeoTIFFSource | None = None,
        world_store: WorldStore240Source | None = None,
        world_rivers: list[dict] | None = None,
        seed: int = 42,
        mode_30m: str = "unified_ane",
        g2_mode: str = "ane",
        use_crust_beds: bool = True,
        use_strata_physics: bool = True,
        use_biome_physics: bool = True,
        name: str = "unified_world",
        **streamer_kwargs,
    ):
        self.name = str(name)
        self.world = world
        self.earth = earth_source
        self.world_store = world_store
        self.seed = int(seed)
        self.streamer = InfiniteTerrainStreamer(
            world=world,
            earth_source=earth_source,
            world_store=world_store,
            world_rivers=world_rivers,
            seed=seed,
            mode_30m=mode_30m,
            g2_mode=g2_mode,
            use_crust_beds=use_crust_beds,
            use_strata_physics=use_strata_physics,
            use_biome_physics=use_biome_physics,
            **streamer_kwargs,
        )
        self._attachments: list[VolumetricAttachment] = []
        self._coarse_precip_mmap: np.ndarray | None = None
        if self.world_store is not None:
            cp = self.world_store.world_dir / "coarse.npy"
            if cp.exists():
                self._coarse_precip_mmap = np.load(cp, mmap_mode="r")[4]

    @classmethod
    def from_world_store(
        cls,
        world_dir: Path | str | None = None,
        seed: int = 42,
        mode_30m: str = "unified_ane",
        as_trained_inputs: bool = True,
        use_strata_physics: bool = True,
        use_biome_physics: bool = True,
        **streamer_kwargs,
    ) -> "UnifiedWorld":
        """Open Pilgrim's canonical planet (`world-r77-real`: Earth + South China Karst + Utah Canyons + Mars)
        as a full Stage 1..6 UnifiedWorld with coupled surface-subsurface hydrology and 3D volumetrics."""
        ws = WorldStore240Source(world_dir=world_dir) if world_dir is not None else WorldStore240Source()
        return cls(
            world_store=ws,
            seed=seed,
            mode_30m=mode_30m,
            as_trained_inputs=as_trained_inputs,
            use_strata_physics=use_strata_physics,
            use_biome_physics=use_biome_physics,
            name="world_r77_real",
            **streamer_kwargs,
        )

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
        use_strata_physics: bool = True,
        use_biome_physics: bool = True,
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
            use_crust_beds=use_crust_beds, use_strata_physics=use_strata_physics,
            use_biome_physics=use_biome_physics, name=preset, **streamer_kwargs,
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
        use_strata_physics: bool = True,
        use_biome_physics: bool = True,
        **streamer_kwargs,
    ) -> "UnifiedWorld":
        """Wrap a real-Earth bare-earth USGS 3DEP / Copernicus GeoTIFF into the unified real-time ANE/volumetric engine."""
        earth = EarthGeoTIFFSource(
            tif_path=tif_path, family=family,
            crop_center_frac=crop_center_frac, span_km=span_km,
        )
        return cls(
            earth_source=earth, world_rivers=world_rivers, seed=seed, mode_30m=mode_30m, g2_mode=g2_mode,
            use_crust_beds=use_crust_beds, use_strata_physics=use_strata_physics,
            use_biome_physics=use_biome_physics, name=Path(tif_path).stem, **streamer_kwargs,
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

    def family_weights_at(self, wx_m: float, wy_m: float) -> dict[str, float]:
        return self.streamer.family_weights_at(wx_m, wy_m)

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

    def query_hydrology(
        self,
        scale_m: float,
        x0_m: float,
        y0_m: float,
        width_px: int,
        height_px: int,
        attachment: VolumetricAttachment | None = None,
        carve_channels: bool = True,
        deposit_alluvium: bool = True,
        min_river_q_m3s: float = 0.45,
        halo_m: float = 0.0,
    ) -> HydrologySolution:
        """Query seamless terrain AND solve coupled surface + karst-subsurface hydrology, fluvial bed carving,
        knickpoint waterfalls, alluvial fan/bar deposition, and Manning water depth at `scale_m`."""
        dx = float(scale_m)
        pad_px = max(0, int(round(float(halo_m) / dx))) if float(halo_m) > 0.0 else 0
        W = int(width_px) + 2 * pad_px
        H = int(height_px) + 2 * pad_px
        ox = float(x0_m) - pad_px * dx
        oz = float(y0_m) - pad_px * dx
        h_terr = self.query_height(dx, ox, oz, W, H)

        cx = ox + 0.5 * W * dx
        cz = oz + 0.5 * H * dx
        fam = self.family_at(cx, cz)

        area_up = None
        precip_m_yr: float | np.ndarray = 0.95
        sea_lvl: float | None = None
        lake_mz = None
        strata = None
        hardness_val: float | np.ndarray = 0.65

        if self.world_store is not None:
            ws = self.world_store
            gx0 = int(math.floor(ox / 240.0)) - 2
            gz0 = int(math.floor(oz / 240.0)) - 2
            gx1 = int(math.floor((ox + W * dx) / 240.0)) + 3
            gz1 = int(math.floor((oz + H * dx) / 240.0)) + 3
            s240_sub = ws.sample_240(gx0, gz0, gx1 - gx0, gz1 - gz0)
            a240 = ws.area240_m2_patch(gx0, gz0, s240_sub)
            ux = (ox + (np.arange(W, dtype=np.float64) + 0.5) * dx) / 240.0 - gx0 - 0.5
            uz = (oz + (np.arange(H, dtype=np.float64) + 0.5) * dx) / 240.0 - gz0 - 0.5
            zz_a, xx_a = np.meshgrid(uz, ux, indexing="ij")
            area_up = ndimage.map_coordinates(a240.astype(np.float64), [zz_a, xx_a], order=1, mode="nearest")

            ic_z = int(np.clip(math.floor(cz / ws.cell7_m) - ws.orig_z, 0, ws.H7 - 1))
            ic_x = int(np.clip(math.floor(cx / ws.cell7_m) - ws.orig_x, 0, ws.W7 - 1))
            if self._coarse_precip_mmap is not None and int(ws.soft_dem_u8[ic_z, ic_x]) == 0:
                precip_m_yr = float(np.clip(float(self._coarse_precip_mmap[ic_z, ic_x]) / 1000.0, 0.08, 3.5))
            elif int(ws.soft_dem_u8[ic_z, ic_x]) > 0:
                precip_m_yr = 0.0  # Dry Mars today!
            rk_v = float(ws.geo_cells[0, ic_z, ic_x])
            if np.isfinite(rk_v) and 0 <= int(round(rk_v)) < len(ws.rocks):
                hardness_val = ROCK_HARDNESS.get(ws.rocks[int(round(rk_v))], 0.65)
            # Sea level active where non-land ocean cells exist OR coastal bays/archipelagos sit right at `ws.sea_level` (`abs(s240 - sl) < 0.25`, protecting -73m Death Valley!)
            sm240 = ws.sea_mask_240(gx0, gz0, gx1 - gx0, gz1 - gz0, s240_sub)
            sl_cell = float(ws.sea_level[ic_z, ic_x])
            is_sea_px = ws.is_sea_grid(ox, oz, dx, W, H, h_terr)
            coastal_bay = (float((np.abs(s240_sub - sl_cell) < 0.25).mean()) >= 0.05) and (float(s240_sub.min()) >= sl_cell - 1.5)
            if int(ws.soft_dem_u8[ic_z, ic_x]) == 0 and (float(sm240.max()) > 0.05 or bool(is_sea_px.any()) or coastal_bay):
                sea_lvl = sl_cell
            lake_mz = ws.lake_level_grid(ox, oz, dx, W, H)
            if dx <= 30.0:
                strata = ws.sample_strata_beds(dx, h_terr, ox, oz, bed_dz=15.0)
        elif self.world is not None:
            w9 = self.world
            if getattr(w9, "precip_960", None) is not None:
                precip_m_yr = float(np.clip(w9.sample_field_world_m("precip_960", cx, cz) * 1.2, 0.15, 3.0))
            if getattr(w9, "hardness_960", None) is not None:
                hardness_val = float(np.clip(w9.sample_field_world_m("hardness_960", cx, cz, 0.65), 0.20, 0.95))
            if float(h_terr.min()) <= 0.25:
                sea_lvl = 0.0
            # Automatically project planetary Stage-1 trunk river polylines (`self.rivers_world_m`) into `area_up`!
            if self.rivers_world_m:
                area_up = np.zeros((H, W), dtype=np.float64)
                pad_r = 260.0
                for rv in self.rivers_world_m:
                    pts = np.asarray(rv.get("points_world_m", []), dtype=np.float64)
                    if len(pts) < 2:
                        continue
                    in_b = (
                        (pts[:, 0] >= ox - pad_r) & (pts[:, 0] <= ox + W * dx + pad_r)
                        & (pts[:, 1] >= oz - pad_r) & (pts[:, 1] <= oz + H * dx + pad_r)
                    )
                    if not in_b.any():
                        continue
                    n_tot = max(len(pts) - 1, 1)
                    for idx_p in np.nonzero(in_b)[0]:
                        frac_d = float(idx_p) / float(n_tot)
                        a_est_m2 = (120.0 + 1850.0 * (frac_d ** 1.15)) * 1e6
                        ci_p = int(np.clip((pts[idx_p, 0] - ox) / dx, 0, W - 1))
                        ri_p = int(np.clip((pts[idx_p, 1] - oz) / dx, 0, H - 1))
                        r_rad = max(2, int(round(36.0 / dx)))
                        r_lo, r_hi = max(0, ri_p - r_rad), min(H, ri_p + r_rad + 1)
                        c_lo, c_hi = max(0, ci_p - r_rad), min(W, ci_p + r_rad + 1)
                        area_up[r_lo:r_hi, c_lo:c_hi] = np.maximum(area_up[r_lo:r_hi, c_lo:c_hi], a_est_m2)

        # Auto-match overlapping VolumetricAttachment if none explicitly passed
        att = attachment
        if att is None:
            for cand in self._attachments:
                if abs(cand.cx_m - cx) <= 0.75 * (cand.span_m + W * dx) and abs(cand.cy_m - cz) <= 0.75 * (cand.span_m + H * dx):
                    att = cand
                    break

        sol = solve_coupled_hydrology(
            h_terr,
            dx_m=dx,
            x0_m=ox,
            z0_m=oz,
            area_up_m2=area_up,
            precip_m_yr=precip_m_yr,
            hardness=hardness_val,
            strata_beds=strata,
            sea_level=sea_lvl,
            lake_mask_z=lake_mz,
            sinks_world=(att.sinks_world if att is not None else None),
            springs_world=(att.springs_world if att is not None else None),
            carve_channels=carve_channels,
            deposit_alluvium=deposit_alluvium,
            min_river_q_m3s=min_river_q_m3s,
        )
        return sol.crop(pad_px) if pad_px > 0 else sol

    def query_hydrology_centered(
        self,
        scale_m: float,
        cx_m: float,
        cy_m: float,
        width_px: int,
        height_px: int | None = None,
        attachment: VolumetricAttachment | None = None,
        **kwargs,
    ) -> HydrologySolution:
        hp = int(width_px if height_px is None else height_px)
        wp = int(width_px)
        x0 = math.floor((float(cx_m) - 0.5 * wp * float(scale_m)) / float(scale_m)) * float(scale_m)
        y0 = math.floor((float(cy_m) - 0.5 * hp * float(scale_m)) / float(scale_m)) * float(scale_m)
        return self.query_hydrology(float(scale_m), x0, y0, wp, hp, attachment=attachment, **kwargs)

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

    def _biome_rock_config(
        self,
        family: str,
        h_min: float,
        h_max: float,
        cx_m: float | None = None,
        cy_m: float | None = None,
    ) -> tuple[int, int, float, bool]:
        """Map local biome family + shoreline elevation range -> `(rock_id, coast_rock_id, sea_level, want_alcoves)`."""
        fam = str(family).strip().lower()
        sea_lvl = 0.0
        has_coast = (h_min < -1.0) and (h_max > 8.0) and (fam != "sand_sea")
        if self.world_store is not None and cx_m is not None and cy_m is not None:
            ws = self.world_store
            ic_z = int(np.clip(math.floor(cy_m / ws.cell7_m) - ws.orig_z, 0, ws.H7 - 1))
            ic_x = int(np.clip(math.floor(cx_m / ws.cell7_m) - ws.orig_x, 0, ws.W7 - 1))
            sea_lvl = float(ws.sea_level[ic_z, ic_x])
            if int(ws.soft_dem_u8[ic_z, ic_x]) > 0:
                has_coast = False  # Dry Mars!
            else:
                gx0, gz0 = int(math.floor(cx_m / 240.0)) - 8, int(math.floor(cy_m / 240.0)) - 8
                s240_c = ws.sample_240(gx0, gz0, 16, 16)
                sm_c = ws.sea_mask_240(gx0, gz0, 16, 16, s240_c)
                coastal_bay_c = (float((np.abs(s240_c - sea_lvl) < 0.25).mean()) >= 0.05) and (float(s240_c.min()) >= sea_lvl - 1.5)
                has_coast = (float(sm_c.max()) > 0.05 or coastal_bay_c) and (h_max > sea_lvl + 8.0) and (fam != "sand_sea")

        if fam in _SANDSTONE_FAMILIES:
            return (ROCK_SANDSTONE, ROCK_SANDSTONE if has_coast else -1, sea_lvl if has_coast else float("nan"), True)
        if fam in _KARST_FAMILIES:
            return (ROCK_LIMESTONE, ROCK_LIMESTONE if has_coast else -1, sea_lvl if has_coast else float("nan"), True)
        if fam in _VOLCANIC_FAMILIES:
            return (ROCK_VOLCANIC, ROCK_VOLCANIC if has_coast else -1, sea_lvl if has_coast else float("nan"), False)
        if fam in _COASTAL_CLIFF_FAMILIES:
            return (-1 if has_coast else ROCK_LIMESTONE, ROCK_CRYSTALLINE if has_coast else -1, sea_lvl if has_coast else float("nan"), not has_coast)
        if fam in _CRYSTALLINE_FAMILIES:
            return (ROCK_CRYSTALLINE, ROCK_CRYSTALLINE if has_coast else -1, sea_lvl if has_coast else float("nan"), False)
        if fam == "sand_sea":
            return (ROCK_SAND, -1, float("nan"), False)
        return (ROCK_LIMESTONE, ROCK_CRYSTALLINE if has_coast else -1, sea_lvl if has_coast else float("nan"), True)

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
            fam, float(H_core.min()), float(H_core.max()), cx_m=cx_m, cy_m=cy_m,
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
                    depth_range=(22.0, 29.0),
                    width_range=(68.0, 96.0),
                    height_range=(17.0, 24.0),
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
        master_beds_att = tuple(float(a.center_world[1] + 2.0) for a in alcoves[:2])
        overhang_spec: CliffOverhangSpec | None = None
        carve_outcrop_m = 0.0
        if fam_l in ("sandstone_hills", "sandstone_pillars"):
            overhang_spec = CliffOverhangSpec(style="aeolian_sandstone", max_recess_m=4.8, min_slope_deg=40.0, min_drop_m=18.0, bed_spacing_m=20.0, master_bed_elevs=master_beds_att, seed=alc_seed + 13)
            carve_outcrop_m = 1.2
        elif fam_l in _SANDSTONE_FAMILIES:
            overhang_spec = CliffOverhangSpec(style="sedimentary", max_recess_m=4.6, min_slope_deg=42.0, min_drop_m=20.0, bed_spacing_m=20.0, master_bed_elevs=master_beds_att, seed=alc_seed + 13)
            carve_outcrop_m = 1.4
        elif fam_l in _CRYSTALLINE_FAMILIES:
            overhang_spec = CliffOverhangSpec(style="granite_exfoliation", max_recess_m=5.6, min_slope_deg=40.0, min_drop_m=18.0, bed_spacing_m=28.0, seed=alc_seed + 31)
            carve_outcrop_m = 0.85
        elif fam_l in _KARST_FAMILIES:
            if math.isfinite(sea_level) and coast_rock_id >= 0:
                overhang_spec = CliffOverhangSpec(style="coastal_notch", max_recess_m=5.2, min_slope_deg=34.0, min_drop_m=14.0, sea_level=float(sea_level), seed=alc_seed + 17)
            else:
                overhang_spec = CliffOverhangSpec(style="karst_tower", max_recess_m=4.6, min_slope_deg=38.0, min_drop_m=18.0, bed_spacing_m=16.0, master_bed_elevs=master_beds_att, seed=alc_seed + 17)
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
            arches = tile.detect_natural_arches(max_arches=3, min_ridge_prom_m=18.0, neck_dist_m=24.0, style="karst", seed=alc_seed + 41)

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

    def build_unified_landscape(
        self,
        cx_m: float,
        cy_m: float,
        span_m: float = 1140.0,
        dx_m: float = 1.875,
        vol_span_m: float = 320.0,
        vol_step_m: float = 0.62,
        walkable_dx_m: float | None = 0.46875,
        ensure_valley_river_q: float = 0.0,
        out_dir: Path | str | None = None,
        local_origin: bool = True,
        seed: int = 505,
        full_landscape_volumetrics: bool = False,
        horizon_span_m: float = 0.0,
        vol_frustum_cam: tuple[list[float], list[float]] | None = None,
    ) -> dict:
        """One-call unified landscape builder across ANY biome on `world-r77-real`, `EarthGeoTIFFSource`, or `yomi_prime`:
          1) Streams seamless `dx_m` (`1.875 m` / `0.47 m`) terrain (`ANE + SedimentaryStrataEngine + BiomePhysicsEngine`).
          2) Grows deterministic C++17 `CaveTile` caves, stoping halls, sea-caves, lava tubes, sinks & springs.
          3) Solves coupled surface↔subsurface hydrology with Leopold-Wolman meandering, point-bars, cut-banks,
             canyon dam breaching, alluvial fans, lakes & ocean, exporting a sub-pixel smooth 3D water mesh (`.ply`/`.glb`).
          4) Automatically selects the most dramatic cliff/tower/island wall facing the river/coast and extracts a
             C^2 facet-free watertight 3D Dual-Contoured volumetric chunk (`.glb`/`.ply`) with horizontal bedding alcoves,
             cantilevered overhangs, basal karst/coastal notches, daylight-pierced stone arches & cave mouths!
        """
        from stage_f.hydrology import priority_flood_spill_and_parent

        dx = float(dx_m)
        N = max(64, int(round(float(span_m) / dx)))
        actual_span = N * dx
        x0_w = math.floor((float(cx_m) - 0.5 * actual_span) / dx) * dx
        z0_w = math.floor((float(cy_m) - 0.5 * actual_span) / dx) * dx
        off_x = x0_w if local_origin else 0.0
        off_z = z0_w if local_origin else 0.0

        fam = self.family_at(cx_m, cy_m)
        H_surf = self.query_height(dx, x0_w, z0_w, N, N).astype(np.float64)

        # Grow local-aligned C++17 CaveTile at 7.5 m over surrounding 1.92 km window
        n_c, marg_c, dx_c = 256, 64, 7.5
        side_c = n_c + 2 * marg_c
        qx_c_w = math.floor((x0_w + 0.5 * actual_span - 0.5 * n_c * dx_c - marg_c * dx_c) / dx_c) * dx_c
        qz_c_w = math.floor((z0_w + 0.5 * actual_span - 0.5 * n_c * dx_c - marg_c * dx_c) / dx_c) * dx_c
        tx0_loc = (qx_c_w + marg_c * dx_c) - off_x
        tz0_loc = (qz_c_w + marg_c * dx_c) - off_z

        H_75 = self.query_height(dx_c, qx_c_w, qz_c_w, side_c, side_c).astype(np.float64)
        H_75_core = H_75[marg_c:marg_c + n_c, marg_c:marg_c + n_c]
        rock_id, coast_rock_id, sea_lvl, want_alc = self._biome_rock_config(
            fam, float(H_75_core.min()), float(H_75_core.max()), cx_m=cx_m, cy_m=cy_m,
        )
        has_ocean = math.isfinite(sea_lvl) and (coast_rock_id >= 0)
        z_shift = 0.0 if has_ocean else max(0.0, 120.0 - float(H_75.min()))

        tx_id = int(math.floor((qx_c_w + marg_c * dx_c) / (n_c * dx_c)))
        ty_id = int(math.floor((qz_c_w + marg_c * dx_c) / (n_c * dx_c)))
        tile = CaveTile.grow_from_heightfield(
            H_75 + z_shift, n=n_c, margin=marg_c, dx=dx_c,
            x0=tx0_loc, z0=tz0_loc, tx=tx_id, ty=ty_id,
            rock=rock_id, coast_rock=coast_rock_id, sea=(sea_lvl + z_shift if has_ocean else float("nan")),
        )
        segs_f = tile.segments(world_frame=True).copy()
        if len(segs_f):
            segs_f[:, 2] -= z_shift; segs_f[:, 5] -= z_shift
        sinks_f = tile.sinks(world_frame=True).copy()
        if len(sinks_f):
            sinks_f[:, 1] -= z_shift
        springs_f = tile.springs(world_frame=True).copy()
        if len(springs_f):
            springs_f[:, 1] -= z_shift

        # Map CaveTile sinks/springs back to world coordinates for coupled `query_hydrology`
        sinks_w = sinks_f.copy()
        if len(sinks_w):
            sinks_w[:, 0] += off_x; sinks_w[:, 2] += off_z
        springs_w = springs_f.copy()
        if len(springs_w):
            springs_w[:, 0] += off_x; springs_w[:, 2] += off_z

        # Solve coupled hydrology via `self.query_hydrology` with a 90 m seamless outer collar!
        sol = self.query_hydrology(dx, x0_w, z0_w, N, N, attachment=None, min_river_q_m3s=0.75, halo_m=90.0)
        c_a, c_b = N // 4, (3 * N) // 4
        cen_wet_frac = float((sol.water_depth_m[c_a:c_b, c_a:c_b] > 0.20).mean())
        need_extra_sp = (ensure_valley_river_q > 0.0) and (not has_ocean) and (cen_wet_frac < 0.004)
        if len(sinks_w) > 0 or len(springs_w) > 0 or need_extra_sp:
            if need_extra_sp:
                _, par_v, ord_v = priority_flood_spill_and_parent(H_surf)
                z_val_lo = float(np.percentile(H_surf[c_a:c_b, c_a:c_b], 18))
                gy_h, gx_h = np.gradient(ndimage.gaussian_filter(H_surf, sigma=4.0, mode="nearest"), dx)
                sl_h = np.hypot(gx_h, gy_h)
                hits = np.zeros(N * N, dtype=np.uint8)
                for rr in range(c_a, c_b):
                    for cc in range(c_a, c_b):
                        if H_surf[rr, cc] <= z_val_lo + 10.0:
                            hits[rr * N + cc] = 1
                ust = np.zeros(N * N, dtype=np.int32)
                for idx_o in range(len(ord_v)):
                    kk = int(ord_v[idx_o])
                    pp = int(par_v[kk])
                    if pp >= 0 and hits[pp]:
                        hits[kk] = 1
                        ust[kk] = ust[pp] + 1
                # Strictly restrict headwater entry to genuine gentle valley floors (`H <= z_val_lo + 32 m` & `slope < 0.25`) — NEVER atop 300 m cliff rims!
                low_valley_ok = (hits.reshape(N, N) > 0) & (H_surf <= z_val_lo + 32.0) & (sl_h < 0.26)
                if not low_valley_ok.any():
                    low_valley_ok = (hits.reshape(N, N) > 0) & (H_surf <= z_val_lo + 65.0)
                cand_v = np.where(low_valley_ok, ust.reshape(N, N).astype(np.float64), -1e18)
                cand_v[:6, :] = -1e18; cand_v[-6:, :] = -1e18; cand_v[:, :6] = -1e18; cand_v[:, -6:] = -1e18
                rv_i, cv_i = divmod(int(np.argmax(cand_v)), N)
                extra_sp = np.array([[x0_w + (cv_i + 0.5) * dx, float(H_surf[rv_i, cv_i]), z0_w + (rv_i + 0.5) * dx, 1.0, float(ensure_valley_river_q)]])
                springs_w = np.vstack([springs_w, extra_sp]) if len(springs_w) else extra_sp

            # Preserve planetary `area_up` via a lightweight proxy attachment passed into `self.query_hydrology`!
            class _HydroAttProxy:
                pass
            proxy = _HydroAttProxy()
            proxy.sinks_world = (sinks_w if fam in _KARST_FAMILIES else None)
            proxy.springs_world = (springs_w if len(springs_w) else None)
            sol = self.query_hydrology(dx, x0_w, z0_w, N, N, attachment=proxy, min_river_q_m3s=0.75, halo_m=90.0)

        H_er = sol.h_eroded.astype(np.float64)
        gy, gx = np.gradient(H_er, dx)
        sl_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
        wet = sol.water_depth_m > 0.16
        dist_wet = ndimage.distance_transform_edt(~wet) * dx if wet.any() else np.full_like(H_er, 50.0)
        lo_w = ndimage.minimum_filter(H_er, size=int(round(90.0 / dx)) | 1)
        hi_w = ndimage.maximum_filter(H_er, size=int(round(120.0 / dx)) | 1)
        drop = hi_w - lo_w

        pad_px = max(12, int(round(0.55 * vol_span_m / dx)))
        sc_wall = np.where((dist_wet >= 8.0) & (dist_wet <= 165.0) & (drop >= 32.0), sl_deg * drop / (1.0 + 0.01 * dist_wet), -1.0)
        sc_wall[:pad_px, :] = -1.0; sc_wall[-pad_px:, :] = -1.0; sc_wall[:, :pad_px] = -1.0; sc_wall[:, -pad_px:] = -1.0
        if float(sc_wall.max()) <= 0.0:
            sc_wall = sl_deg * np.maximum(drop, 10.0)
            sc_wall[:pad_px, :] = -1.0; sc_wall[-pad_px:, :] = -1.0; sc_wall[:, :pad_px] = -1.0; sc_wall[:, -pad_px:] = -1.0

        r0, c0 = divmod(int(np.argmax(sc_wall)), N)
        cx_f = (x0_w - off_x) + (c0 + 0.5) * dx
        cz_f = (z0_w - off_z) + (r0 + 0.5) * dx
        gn = max(math.hypot(float(gx[r0, c0]), float(gy[r0, c0])), 1e-6)
        in_x, in_z = float(gx[r0, c0]) / gn, float(gy[r0, c0]) / gn
        tan_x, tan_z = -in_z, in_x

        half_v = 0.5 * float(vol_span_m)
        base_x = x0_w - off_x
        base_z = z0_w - off_z
        hx0 = max(base_x + 30.0, cx_f - half_v)
        hx1 = min(base_x + actual_span - 30.0, cx_f + half_v)
        hz0 = max(base_z + 30.0, cz_f - half_v)
        hz1 = min(base_z + actual_span - 30.0, cz_f + half_v)

        # Place stratigraphy-locked horizontal bedding-plane alcove(s) strictly on >= 44 deg cliff bands,
        # requiring >= 155 m lateral separation so twin "sunglasses" holes NEVER form!
        alcoves_f: list[CliffAlcove] = []
        if want_alc and (not has_ocean):
            if full_landscape_volumetrics:
                # Valley-wide alcove placement across all qualifying >= 45 deg escarpments in the full landscape!
                rng_a = np.random.default_rng(seed + 91)
                cand_pts = np.argwhere((sl_deg >= 45.0) & (drop >= 34.0))
                if len(cand_pts) > 0:
                    scores_c = sl_deg[cand_pts[:, 0], cand_pts[:, 1]] + 0.35 * np.minimum(drop[cand_pts[:, 0], cand_pts[:, 1]], 90.0)
                    order_c = np.argsort(-scores_c)
                    sizes_pool = [(84.0, 24.0, 18.5), (64.0, 19.0, 15.0), (74.0, 21.0, 16.5), (56.0, 17.0, 13.5), (68.0, 20.0, 15.5)]
                    for idx_c in order_c[::4]:
                        if len(alcoves_f) >= 5:
                            break
                        ri, ci = int(cand_pts[idx_c, 0]), int(cand_pts[idx_c, 1])
                        px = base_x + (ci + 0.5) * dx
                        pz = base_z + (ri + 0.5) * dx
                        if not (base_x + 95.0 <= px <= base_x + actual_span - 95.0 and base_z + 95.0 <= pz <= base_z + actual_span - 95.0):
                            continue
                        if any(math.hypot(px - a0.center_world[0], pz - a0.center_world[2]) < 210.0 for a0 in alcoves_f):
                            continue
                        gni = max(math.hypot(float(gx[ri, ci]), float(gy[ri, ci])), 1e-6)
                        nxi, nzi = float(gx[ri, ci]) / gni, float(gy[ri, ci]) / gni
                        zh = float(H_er[ri, ci])
                        cu = int(np.clip((px + nxi * 26.0 - base_x) / dx, 2, N - 3))
                        ru = int(np.clip((pz + nzi * 26.0 - base_z) / dx, 2, N - 3))
                        cd = int(np.clip((px - nxi * 24.0 - base_x) / dx, 2, N - 3))
                        rd = int(np.clip((pz - nzi * 24.0 - base_z) / dx, 2, N - 3))
                        if float(H_er[ru, cu]) - zh >= 15.0 and zh - float(H_er[rd, cd]) >= 9.0:
                            w_m, d_m, h_m = sizes_pool[len(alcoves_f) % len(sizes_pool)]
                            ay_cand = zh - 0.35 * h_m
                            alcoves_f.append(
                                CliffAlcove(
                                    center_world=(px, ay_cand + z_shift, pz),
                                    inward_xz=(nxi, nzi),
                                    width_m=w_m, depth_m=d_m, height_m=h_m,
                                    cavern_throat=bool(rng_a.random() > 0.45),
                                    speleothems=(fam in _KARST_FAMILIES),
                                    seed=seed + 101 * len(alcoves_f),
                                )
                            )
            else:
                for lat_t, w_m, d_m, h_m, sd_a in [(0.0, 88.0, 25.0, 19.5, seed), (125.0, 58.0, 18.0, 14.5, seed + 102)]:
                    best_a = None
                    for du in np.linspace(-42.0, 42.0, 15):
                        for dw in np.linspace(lat_t - 32.0, lat_t + 32.0, 13):
                            px = cx_f + in_x * du + tan_x * dw
                            pz = cz_f + in_z * du + tan_z * dw
                            if not (hx0 + 48.0 <= px <= hx1 - 48.0 and hz0 + 48.0 <= pz <= hz1 - 48.0):
                                continue
                            ci = int(np.clip((px - base_x) / dx, 6, N - 7))
                            ri = int(np.clip((pz - base_z) / dx, 6, N - 7))
                            sl_v = float(sl_deg[ri, ci])
                            if sl_v < 44.0:
                                continue
                            gni = max(math.hypot(float(gx[ri, ci]), float(gy[ri, ci])), 1e-6)
                            nxi, nzi = float(gx[ri, ci]) / gni, float(gy[ri, ci]) / gni
                            if nxi * in_x + nzi * in_z < 0.55:
                                continue
                            zh = float(H_er[ri, ci])
                            ay_cand = zh - 0.35 * h_m
                            if any(math.hypot(px - a0.center_world[0], pz - a0.center_world[2]) < 145.0 or abs((ay_cand + z_shift) - a0.center_world[1]) < 14.0 for a0 in alcoves_f):
                                continue
                            cu = int(np.clip((px + nxi * 26.0 - base_x) / dx, 2, N - 3))
                            ru = int(np.clip((pz + nzi * 26.0 - base_z) / dx, 2, N - 3))
                            cd = int(np.clip((px - nxi * 24.0 - base_x) / dx, 2, N - 3))
                            rd = int(np.clip((pz - nzi * 24.0 - base_z) / dx, 2, N - 3))
                            if float(H_er[ru, cu]) - zh >= 14.0 and zh - float(H_er[rd, cd]) >= 8.0:
                                sc_a = sl_v + 0.45 * min(float(H_er[ru, cu]) - zh, 45.0)
                                if best_a is None or sc_a > best_a[0]:
                                    best_a = (sc_a, px, ay_cand, pz, nxi, nzi)
                    if best_a is not None:
                        _, ax, ay, az, aix, aiz = best_a
                        alcoves_f.append(CliffAlcove(center_world=(ax, ay + z_shift, az), inward_xz=(aix, aiz), width_m=w_m, depth_m=d_m, height_m=h_m, speleothems=(fam in _KARST_FAMILIES), seed=sd_a))

        # Detect narrow ridge-fin / coastal-headland spot inside `[hx0..hx1, hz0..hz1]` where a `NaturalArch` pierces cleanly through to open air!
        # v0.2.0 geological integrity rules (Bruthans et al. 2014):
        #   1) Never overlap a CliffAlcove (>= 110 m separation — zero hollowed-out eggshells!).
        #   2) Require a true narrow fin/spur (width <= 54 m) AND at least 8.5 m of solid load-bearing caprock lintel above the arch crown!
        arches_f: list[NaturalArch] = []
        h_sm = ndimage.gaussian_filter(H_er, sigma=14.0 / dx, mode="nearest")
        prom = H_er - h_sm
        best_ar = None
        ar_x0 = (base_x + 75.0) if full_landscape_volumetrics else (hx0 + 42.0)
        ar_x1 = (base_x + actual_span - 75.0) if full_landscape_volumetrics else (hx1 - 42.0)
        ar_z0 = (base_z + 75.0) if full_landscape_volumetrics else (hz0 + 42.0)
        ar_z1 = (base_z + actual_span - 75.0) if full_landscape_volumetrics else (hz1 - 42.0)
        c_lo_a, c_hi_a = int((ar_x0 - base_x) / dx), int((ar_x1 - base_x) / dx)
        r_lo_a, r_hi_a = int((ar_z0 - base_z) / dx), int((ar_z1 - base_z) / dx)
        for ri in range(max(4, r_lo_a), min(N - 4, r_hi_a), 3):
            for ci in range(max(4, c_lo_a), min(N - 4, c_hi_a), 3):
                if float(prom[ri, ci]) < 8.5:
                    continue
                px, pz = base_x + (ci + 0.5) * dx, base_z + (ri + 0.5) * dx
                if any(math.hypot(px - a0.center_world[0], pz - a0.center_world[2]) < 110.0 for a0 in alcoves_f):
                    continue
                zt = float(H_er[ri, ci])
                for az_try in (0, 36, 72, 108, 144):
                    ar_r = math.radians(az_try)
                    ux_a, uz_a = math.cos(ar_r), math.sin(ar_r)
                    tx_a, tz_a = -uz_a, ux_a
                    # Check open low ground on BOTH portals (±26 m along ux_a) AND continuous ridge spine along ±18 m of tx_a!
                    cf = int(np.clip((px - ux_a * 26.0 - base_x) / dx, 2, N - 3))
                    rf = int(np.clip((pz - uz_a * 26.0 - base_z) / dx, 2, N - 3))
                    cb = int(np.clip((px + ux_a * 26.0 - base_x) / dx, 2, N - 3))
                    rb = int(np.clip((pz + uz_a * 26.0 - base_z) / dx, 2, N - 3))
                    cs1 = int(np.clip((px - tx_a * 16.0 - base_x) / dx, 2, N - 3))
                    rs1 = int(np.clip((pz - tz_a * 16.0 - base_z) / dx, 2, N - 3))
                    cs2 = int(np.clip((px + tx_a * 16.0 - base_x) / dx, 2, N - 3))
                    rs2 = int(np.clip((pz + tz_a * 16.0 - base_z) / dx, 2, N - 3))
                    z_spine_min = min(zt, float(H_er[rs1, cs1]), float(H_er[rs2, cs2]))
                    z_base_a = max(float(H_er[rf, cf]), float(H_er[rb, cb]), sea_lvl - 0.5 if has_ocean else -1e9)
                    fin_drop = z_spine_min - z_base_a
                    if fin_drop >= 20.0:
                        arch_h = min(16.5, max(8.5, 0.46 * fin_drop))
                        lintel_m = z_spine_min - (z_base_a + 1.2 + arch_h)
                        if lintel_m >= 8.0:
                            sc_ar = fin_drop + 0.65 * float(prom[ri, ci])
                            if best_ar is None or sc_ar > best_ar[0]:
                                best_ar = (sc_ar, px, z_base_a + 1.2, pz, arch_h, ux_a, uz_a)
        if best_ar is not None:
            _, ax, ay_b, az, arch_h, ux_a, uz_a = best_ar
            arches_f.append(
                NaturalArch(
                    center_world=(ax, ay_b + z_shift, az),
                    through_xz=(ux_a, uz_a),
                    span_m=min(24.0, max(14.0, 1.35 * arch_h)),
                    height_m=arch_h,
                    through_len_m=84.0,
                    style=("karst" if fam in _KARST_FAMILIES else "sandstone"),
                    seed=seed + 306,
                )
            )

        fam_l = str(fam).strip().lower()
        master_beds_f = tuple(float(a.center_world[1] + 2.0) for a in alcoves_f)
        cb_amp_m = 0.0
        cb_dia_m = 4.2
        if has_ocean:
            ovh_f = CliffOverhangSpec(style="coastal_notch", max_recess_m=6.0, min_slope_deg=38.0, min_drop_m=12.0, sea_level=float(sea_lvl + z_shift), seed=seed + 17)
            outcrop_m = 0.45
        elif fam_l in _KARST_FAMILIES:
            ovh_f = CliffOverhangSpec(style="karst_tower", max_recess_m=6.2, min_slope_deg=35.0, min_drop_m=14.0, bed_spacing_m=38.0, master_bed_elevs=(), seed=seed + 17)
            outcrop_m = 0.40
        elif fam_l in _VOLCANIC_FAMILIES:
            ovh_f = CliffOverhangSpec(style="columnar_basalt", max_recess_m=5.8, min_slope_deg=38.0, min_drop_m=15.0, bed_spacing_m=36.0, master_bed_elevs=(), seed=seed + 19)
            outcrop_m = 0.40
            cb_amp_m = 0.0
        elif fam_l in _CRYSTALLINE_FAMILIES:
            ovh_f = CliffOverhangSpec(style="granite_exfoliation", max_recess_m=6.6, min_slope_deg=38.0, min_drop_m=15.0, bed_spacing_m=36.0, master_bed_elevs=(), seed=seed + 31)
            outcrop_m = 0.35
        elif fam_l in ("sandstone_hills", "sandstone_pillars"):
            ovh_f = CliffOverhangSpec(style="aeolian_sandstone", max_recess_m=6.4, min_slope_deg=38.0, min_drop_m=14.0, bed_spacing_m=36.0, master_bed_elevs=master_beds_f, seed=seed + 13)
            outcrop_m = 0.40
        else:
            ovh_f = CliffOverhangSpec(style="sedimentary", max_recess_m=6.4, min_slope_deg=38.0, min_drop_m=14.0, bed_spacing_m=36.0, master_bed_elevs=master_beds_f, seed=seed + 13)
            outcrop_m = 0.45

        # ABI v3: Discover river-coupled 3D undercuts (corkscrew slot canyons, walk-behind waterfall grottos, river bridges)
        from runtime.engine import load_runtime_lib, ptr_f32, ptr_f64, ptr_i32
        rt_lib = load_runtime_lib()
        h_plan_grid = np.ascontiguousarray(H_er + z_shift, dtype=np.float64)
        q_plan_grid = np.ascontiguousarray(sol.discharge_m3s, dtype=np.float32) if sol is not None and sol.discharge_m3s is not None else None
        hyd_buf_12 = np.zeros((4, 12), dtype=np.float64)
        n_hyd_c = np.zeros(1, dtype=np.int32)
        hy_x0 = (base_x + 75.0) if full_landscape_volumetrics else hx0
        hy_x1 = (base_x + actual_span - 75.0) if full_landscape_volumetrics else hx1
        hy_z0 = (base_z + 75.0) if full_landscape_volumetrics else hz0
        hy_z1 = (base_z + actual_span - 75.0) if full_landscape_volumetrics else hz1
        rt_lib.yomi_rt_plan_hydro_features(
            ptr_f64(h_plan_grid), ptr_f32(q_plan_grid),
            int(H_er.shape[0]), int(H_er.shape[1]), float(dx),
            float(base_x), float(base_z),
            float(hy_x0), float(hy_z0), float(hy_x1), float(hy_z1),
            float(sea_lvl + z_shift) if has_ocean else float("nan"), int(seed + 77),
            ptr_f64(hyd_buf_12), 4, ptr_i32(n_hyd_c),
        )
        hydro_f = hyd_buf_12[:int(n_hyd_c[0])].copy() if int(n_hyd_c[0]) > 0 else None

        i_z0, i_z1 = int((hz0 - base_z) / dx), int((hz1 - base_z) / dx) + 1
        i_x0, i_x1 = int((hx0 - base_x) / dx), int((hx1 - base_x) / dx) + 1
        sub_h = H_er[max(0, i_z0):min(N, i_z1), max(0, i_x0):min(N, i_x1)]
        box_vol = (hx0, float(sub_h.min()) - 10.0 + z_shift, hz0, hx1, float(sub_h.max()) + 12.0 + z_shift, hz1)

        # Nested sub-meter walkable (`0.46875 m` / `47 cm`) hero heightfield inside `box_vol`, C^1-blended to `H_er`
        # on the outer 10 m border (`0.000 m` seam along `hole_trim_xz`) and attenuated in active wet riverbeds!
        fine_hf_tuple = (H_er + z_shift, dx, base_x, base_z)
        if walkable_dx_m is not None and float(walkable_dx_m) < dx - 1e-3:
            dx_f = float(walkable_dx_m)
            qx_f_w = math.floor((hx0 + off_x - 6.0) / dx_f) * dx_f
            qz_f_w = math.floor((hz0 + off_z - 6.0) / dx_f) * dx_f
            wf = max(32, int(math.ceil((hx1 - hx0 + 12.0) / dx_f)))
            hf = max(32, int(math.ceil((hz1 - hz0 + 12.0) / dx_f)))
            H_walk = self.query_height(dx_f, qx_f_w, qz_f_w, wf, hf).astype(np.float64)
            qx_f_loc = qx_f_w - off_x
            qz_f_loc = qz_f_w - off_z
            xs_f = qx_f_loc + (np.arange(wf, dtype=np.float64) + 0.5) * dx_f
            zs_f = qz_f_loc + (np.arange(hf, dtype=np.float64) + 0.5) * dx_f
            fj_e = (xs_f[None, :] - base_x) / dx - 0.5
            fi_e = (zs_f[:, None] - base_z) / dx - 0.5
            coords_e = np.broadcast_arrays(fi_e, fj_e)
            crd_flat = np.stack([coords_e[0].ravel(), coords_e[1].ravel()], axis=0)
            H_er_lin = ndimage.map_coordinates(H_er, crd_flat, order=1, mode="nearest").reshape((hf, wf))
            H_surf_cub = ndimage.map_coordinates(H_surf, crd_flat, order=3, mode="nearest").reshape((hf, wf))
            H_er_cub = ndimage.map_coordinates(H_er, crd_flat, order=3, mode="nearest").reshape((hf, wf))
            w_dep_f = ndimage.map_coordinates(sol.water_depth_m.astype(np.float64), crd_flat, order=1, mode="nearest").reshape((hf, wf))
            dry_gate = 1.0 - np.clip((w_dep_f - 0.02) / 0.18, 0.0, 1.0)
            ex_in = np.minimum(xs_f - hx0, hx1 - xs_f)
            ez_in = np.minimum(zs_f - hz0, hz1 - zs_f)
            w_in = np.clip((np.minimum(ex_in[None, :], ez_in[:, None]) - 4.5) / 9.5, 0.0, 1.0)
            w_in = w_in * w_in * (3.0 - 2.0 * w_in)
            d_walk = (H_walk - H_surf_cub) * dry_gate
            H_hero = (1.0 - w_in) * H_er_lin + w_in * (H_er_cub + d_walk)
            fine_hf_tuple = (H_hero + z_shift, dx_f, qx_f_loc, qz_f_loc)

        vol_ply = Path(out_dir) / "volumetric_cliff.ply" if out_dir is not None else None
        vol_glb = Path(out_dir) / "volumetric_cliff.glb" if out_dir is not None else None
        water_ply = Path(out_dir) / "water_surface.ply" if out_dir is not None else None
        water_glb = Path(out_dir) / "water_surface.glb" if out_dir is not None else None
        terr_npz = Path(out_dir) / "terrain_eroded.npz" if out_dir is not None else None
        hor_npz = Path(out_dir) / "terrain_horizon_7m5.npz" if (out_dir is not None and horizon_span_m > actual_span + 100.0) else None
        hor_origin_xy = None
        if out_dir is not None:
            Path(out_dir).mkdir(parents=True, exist_ok=True)
            np.savez_compressed(terr_npz, H=H_er.astype(np.float32))
            if hor_npz is not None:
                dx_h = 7.5
                nh_grid = max(128, int(round(float(horizon_span_m) / dx_h)))
                span_h = nh_grid * dx_h
                xh0_w = math.floor((float(cx_m) - 0.5 * span_h) / dx_h) * dx_h
                zh0_w = math.floor((float(cy_m) - 0.5 * span_h) / dx_h) * dx_h
                sol_h = self.query_hydrology(dx_h, xh0_w, zh0_w, nh_grid, nh_grid, attachment=None, min_river_q_m3s=2.0, halo_m=120.0)
                np.savez_compressed(hor_npz, H=sol_h.h_eroded.astype(np.float32))
                hor_origin_xy = (float(xh0_w - off_x), float(zh0_w - off_z), float(span_h), dx_h)

        holes_trim_xz: list[list[float]] = []
        if full_landscape_volumetrics:
            from volumetric.caves.engine import _export_ply_ascii_or_binary

            v_step = float(vol_step_m)
            # Snap brick size (`~240 m`) and origin to exact integer multiples of `v_step` so shared brick planes coincide bit-exactly!
            brick_cells = max(128, int(round(240.0 / v_step)))
            brick_m = brick_cells * v_step
            margin_in = math.ceil(36.0 / v_step) * v_step
            gx0 = base_x + margin_in
            gz0 = base_z + margin_in
            nc_b = max(1, int(math.floor((actual_span - 2.0 * margin_in) / brick_m)))
            nr_b = max(1, int(math.floor((actual_span - 2.0 * margin_in) / brick_m)))

            active_b = np.zeros((nr_b, nc_b), dtype=bool)
            sl_trig = 33.5 if fam_l in _KARST_FAMILIES else 36.0
            cam_xy = None
            fwd_xy = None
            if vol_frustum_cam is not None:
                c_loc, l_loc = vol_frustum_cam
                cam_xy = (float(c_loc[0]), float(c_loc[1]))
                fdx, fdy = float(l_loc[0] - c_loc[0]), float(l_loc[1] - c_loc[1])
                fnm = max(math.hypot(fdx, fdy), 1e-6)
                fwd_xy = (fdx / fnm, fdy / fnm)

            for br in range(nr_b):
                bz_a, bz_b = gz0 + br * brick_m, gz0 + (br + 1) * brick_m
                ir0, ir1 = max(0, int((bz_a - base_z) / dx)), min(N, int(math.ceil((bz_b - base_z) / dx)))
                for bc in range(nc_b):
                    bx_a, bx_b = gx0 + bc * brick_m, gx0 + (bc + 1) * brick_m
                    if cam_xy is not None and fwd_xy is not None:
                        # Cull bricks strictly behind the player camera frustum (just like Pilgrim's in-game chunk streamer!)
                        bcx, bcz = 0.5 * (bx_a + bx_b) - cam_xy[0], 0.5 * (bz_a + bz_b) - cam_xy[1]
                        bdist = math.hypot(bcx, bcz)
                        proj = bcx * fwd_xy[0] + bcz * fwd_xy[1]
                        lat = abs(-bcx * fwd_xy[1] + bcz * fwd_xy[0])
                        if bdist > brick_m * 0.85 and (proj < -brick_m * 0.55 or lat > 0.88 * max(proj, 0.0) + brick_m * 0.85):
                            continue
                    ic0, ic1 = max(0, int((bx_a - base_x) / dx)), min(N, int(math.ceil((bx_b - base_x) / dx)))
                    sub_sl = sl_deg[ir0:ir1, ic0:ic1]
                    sub_dr = drop[ir0:ir1, ic0:ic1]
                    has_feat = any((bx_a - 55.0 <= a.center_world[0] <= bx_b + 55.0) and (bz_a - 55.0 <= a.center_world[2] <= bz_b + 55.0) for a in alcoves_f)
                    has_feat = has_feat or any((bx_a - 55.0 <= a.center_world[0], bx_b + 55.0)[0] and (bx_a - 55.0 <= a.center_world[0] <= bx_b + 55.0) and (bz_a - 55.0 <= a.center_world[2] <= bz_b + 55.0) for a in arches_f)
                    if has_feat or (sub_sl.size > 0 and float(sub_sl.max()) >= sl_trig and float(sub_dr.max()) >= 16.0):
                        active_b[br, bc] = True
            if not active_b.any():
                active_b[nr_b // 2, nc_b // 2] = True

            # Full-span fine heightfield tuple for seamless brick sampling (`1.875 m` or optional `walkable_dx_m` if small)
            full_hf_tuple = (H_er + z_shift, dx, base_x, base_z)
            pad_sh = int(round(24.0 / v_step)) * v_step
            V_all, F_all, C_all = [], [], []
            v_off = 0
            for br in range(nr_b):
                for bc in range(nc_b):
                    if not active_b[br, bc]:
                        continue
                    bx_a, bx_b = gx0 + bc * brick_m, gx0 + (bc + 1) * brick_m
                    bz_a, bz_b = gz0 + br * brick_m, gz0 + (br + 1) * brick_m
                    open_n = bool(br + 1 < nr_b and active_b[br + 1, bc])
                    open_e = bool(bc + 1 < nc_b and active_b[br, bc + 1])
                    open_s = bool(br - 1 >= 0 and active_b[br - 1, bc])
                    open_w = bool(bc - 1 >= 0 and active_b[br, bc - 1])

                    ex0 = bx_a - (pad_sh if open_w else 0.0)
                    ex1 = bx_b + (pad_sh if open_e else 0.0)
                    ez0 = bz_a - (pad_sh if open_s else 0.0)
                    ez1 = bz_b + (pad_sh if open_n else 0.0)
                    ir0, ir1 = max(0, int((ez0 - base_z) / dx) - 2), min(N, int(math.ceil((ez1 - base_z) / dx)) + 2)
                    ic0, ic1 = max(0, int((ex0 - base_x) / dx) - 2), min(N, int(math.ceil((ex1 - base_x) / dx)) + 2)
                    sh_b = H_er[ir0:ir1, ic0:ic1]
                    box_b = (ex0, float(sh_b.min()) - 12.0 + z_shift, ez0, ex1, float(sh_b.max()) + 14.0 + z_shift, ez1)

                    # Extend crop_xz_box by +v_step on open (+X, +Z) interior brick seams so Dual Contouring cells bridge adjacent bricks with 0.000 m gap!
                    crop_box_b = (
                        bx_a,
                        bz_a,
                        bx_b + (v_step if open_e else 0.0),
                        bz_b + (v_step if open_n else 0.0),
                    )
                    mb = tile.extract_mesh(
                        box_b, step_m=v_step, mode="carved",
                        alcoves=alcoves_f, arches=arches_f, hydro_features_12=hydro_f, overhang_spec=ovh_f,
                        carve_outcrop_m=0.0, columnar_basalt_amp_m=cb_amp_m, columnar_basalt_dia_m=cb_dia_m,
                        fine_heightfield=full_hf_tuple, export_ply=None, export_glb=None,
                        taubin_iters=0, surface_attrs=False, watertight_export=False,
                        open_edges_nesw=(open_n, open_e, open_s, open_w),
                        crop_xz_box=crop_box_b,
                        lock_step_m=True, return_mesh=True,
                    )
                    if not mb["empty"] and mb["faces"] > 0:
                        vb = mb["verts_ply"].copy()
                        if z_shift != 0.0:
                            vb[:, 2] -= float(z_shift)
                        V_all.append(vb)
                        F_all.append(mb["faces_arr"] + v_off)
                        if mb["vcol"] is not None:
                            C_all.append(mb["vcol"])
                        v_off += len(vb)
                    holes_trim_xz.append([
                        float(bx_a + (0.0 if open_w else 3.5)),
                        float(bz_a + (0.0 if open_s else 3.5)),
                        float(bx_b - (0.0 if open_e else 3.5)),
                        float(bz_b - (0.0 if open_n else 3.5)),
                    ])

            if V_all:
                V_cat = np.concatenate(V_all, axis=0)
                F_cat = np.concatenate(F_all, axis=0)
                C_cat = np.concatenate(C_all, axis=0) if len(C_all) == len(V_all) and C_all else None
                if vol_ply is not None:
                    _export_ply_ascii_or_binary(V_cat, F_cat, C_cat, vol_ply)
                m_vol = {"faces": int(len(F_cat)), "watertight": False}
            else:
                m_vol = {"faces": 0, "watertight": False}
        else:
            m_vol = tile.extract_mesh(
                box_vol,
                step_m=float(vol_step_m),
                mode="carved",
                alcoves=alcoves_f,
                arches=arches_f,
                hydro_features_12=hydro_f,
                overhang_spec=ovh_f,
                carve_outcrop_m=outcrop_m,
                columnar_basalt_amp_m=cb_amp_m,
                columnar_basalt_dia_m=cb_dia_m,
                fine_heightfield=fine_hf_tuple,
                export_ply=vol_ply,
                split_surface_ply=None,
                export_glb=vol_glb,
                taubin_iters=0,
                surface_attrs=True,
                watertight_export=(vol_glb is not None),
            )
            holes_trim_xz = [[float(hx0 + 3.5), float(hz0 + 3.5), float(hx1 - 3.5), float(hz1 - 3.5)]]
        tile_stats = tile.stats
        tile.close()

        w_meta = {"vertices": 0, "faces": 0, "ply_path": None}
        if water_ply is not None:
            w_meta = export_water_surface_ply(sol, water_ply, min_depth_m=0.10, z_bias_m=0.12, offset_xy=(off_x, off_z), export_glb=water_glb)

        return {
            "family": fam,
            "world_center_m": (float(cx_m), float(cy_m)),
            "world_origin_m": (float(x0_w), float(z0_w)),
            "local_offset_xy": (float(off_x), float(off_z)),
            "z_shift": float(z_shift),
            "dx_m": dx,
            "span_m": actual_span,
            "h_eroded": H_er.astype(np.float32),
            "hydrology": sol,
            "has_ocean": has_ocean,
            "sea_level": (float(sea_lvl) if has_ocean else None),
            "cliff_focus_local": (float(cx_f), float(cz_f), float(in_x), float(in_z)),
            "volumetric_box_xz": (float(hx0), float(hz0), float(hx1), float(hz1)),
            "hole_trim_xz": holes_trim_xz[0] if holes_trim_xz else [float(hx0 + 3.5), float(hz0 + 3.5), float(hx1 - 3.5), float(hz1 - 3.5)],
            "holes_trim_xz": holes_trim_xz,
            "horizon_ring": hor_origin_xy,
            "alcoves": alcoves_f,
            "arches": arches_f,
            "segments_local": segs_f,
            "sinks_local": sinks_f,
            "springs_local": springs_f,
            "passages_km": round(float(tile_stats.passages_km), 2),
            "sea_caves": int(tile_stats.sea_caves),
            "volumetric_faces": int(m_vol["faces"]),
            "glb_watertight": bool(m_vol["watertight"]),
            "water_faces": int(w_meta["faces"]),
            "paths": {
                "terrain_npz": (str(terr_npz) if terr_npz else None),
                "horizon_npz": (str(hor_npz) if hor_npz else None),
                "volumetric_ply": (str(vol_ply) if vol_ply else None),
                "volumetric_glb": (str(vol_glb) if vol_glb else None),
                "water_ply": (str(water_ply) if water_ply else None),
                "water_glb": (str(water_glb) if water_glb else None),
            },
        }


def build_yomi_prime_atlas(
    out_dir: Path = DEFAULT_HERO_DIR / "yomi_prime_atlas",
    seed: int = 42,
    copy_to_brain: bool = True,
    plates: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6),
) -> dict:
    """Delegate to the pure-geometry full-stack `yomi_prime` atlas (`stage_f/yomi_prime_atlas.py`)."""
    from stage_f.yomi_prime_atlas import build_yomi_prime_atlas as _build_atlas

    return _build_atlas(out_dir=out_dir, seed=seed, copy_to_brain=copy_to_brain, plates=plates)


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
    with UnifiedWorld.from_world_store() as uw_real:
        # Guangxi Mingshi Chinese Fenglin Tower Karst (`world=(10671360, -2553600)`): live C++ caves + coupled hydrology + 3D notches!
        gx_w, gz_w = 10671360.0, -2553600.0
        att_cn = uw_real.attach_volumetric_features(gx_w, gz_w, span_m=1920.0, dx_m=7.5, max_alcoves=3, seed=505)
        sol_cn = uw_real.query_hydrology_centered(7.5, gx_w, gz_w, 256, attachment=att_cn)
        assert att_cn.cave_tile.stats.passages_km > 1.0 and sol_cn.max_discharge_m3s > 1.0
        print(f"  OK UnifiedWorld Guangxi Chinese Karst: {json.dumps(att_cn.summary())} | hydro={json.dumps(sol_cn.summary())}")
    print("PASS: UnifiedWorld selftest succeeded!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--yomi-prime-atlas", action="store_true", help="Render complete 7-plate 10-pillar pure-clay atlas from ONE cohesive 153.6km world (yomi_prime)")
    ap.add_argument("--plates", default="0,1,2,3,4,5,6", help="Comma-separated plate IDs for --yomi-prime-atlas")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_HERO_DIR)
    a = ap.parse_args()

    if a.selftest:
        selftest()
    if a.yomi_prime_atlas:
        pl = tuple(int(x.strip()) for x in a.plates.split(",") if x.strip())
        build_yomi_prime_atlas(out_dir=a.out_dir / "yomi_prime_atlas", seed=a.seed, plates=pl)


if __name__ == "__main__":
    main()
