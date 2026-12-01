#!/usr/bin/env python3
"""Real-Time Multi-LOD Streaming Engine Chunk Exporter (`stage_f/chunk_lod.py`).

Exports engine-ready, crack-free streaming terrain + volumetric packages from `UnifiedWorld`
for Pilgrim, Unreal Engine 5, Unity, Godot, and Blender:

  - Multi-LOD quadtree chunks (`LOD0 = 0.46875 m`, `LOD1 = 1.875 m`, `LOD2 = 7.5 m`, `LOD3 = 30.0 m`):
      * Shared `(N+1) x (N+1)` edge vertices -> exact `0.0000 m` cracks across same-LOD neighbors.
      * Downward perimeter skirts -> zero T-junction sky cracks across cross-LOD transitions.
      * Local chunk-origin coordinates (`[0..span]`) + `world_offset_m` in manifest -> zero float32 jitter at 100 km+.
      * Y-up glTF 2.0 binary `.glb` with analytical smooth vertex normals & UV0 `[0, 1]^2`.
  - Matching per-chunk PBR maps:
      * `height16.png`:  16-bit lossless heightfield (`[h_min, h_max]` in manifest).
      * `normal.png`:    8-bit tangent-space normal map.
      * `splat_rgba.png`: R=cliff rock, G=talus/concavity, B=3D geological crust strata beds, A=river/ocean water mask.
      * `cavity_ao.png`: Multi-scale ambient occlusion / valley cavity map.
  - Attached watertight Stage-6 volumetric `.glb` sub-chunks (caves, portals, sea caves, undercut cliff alcoves)
    recentered to chunk-local origin whenever a volumetric feature intersects the chunk!
  - Engine-ready `world_manifest.json`.

Usage:
    /Users/krisalberic/Code/Pilgrim/build/td-venv/bin/python -u stage_f/chunk_lod.py --selftest
    /Users/krisalberic/Code/Pilgrim/build/td-venv/bin/python -u stage_f/chunk_lod.py --preset valdris_divide --out build/exports/engine_pkg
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
from PIL import Image
from scipy import ndimage

REPO = Path(__file__).resolve().parents[1]
for _p in (str(REPO), str(REPO / "stage_f"), str(REPO / "stage_g")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import stage_f.hybrid_hydro as HH  # noqa: E402
from stage_f.unified_world import UnifiedWorld, VolumetricAttachment  # noqa: E402


@dataclass(frozen=True)
class LODSpec:
    lod: int
    dx_m: float
    cells: int           # quads per side; vertex grid is (cells + 1) x (cells + 1)
    skirt_depth_m: float

    @property
    def span_m(self) -> float:
        return float(self.cells) * float(self.dx_m)


DEFAULT_LODS: tuple[LODSpec, ...] = (
    LODSpec(lod=0, dx_m=0.46875, cells=128, skirt_depth_m=4.0),   # 60.0 m walkable foot-level chunk
    LODSpec(lod=1, dx_m=1.875,   cells=128, skirt_depth_m=8.0),   # 240.0 m mid-range cliff chunk
    LODSpec(lod=2, dx_m=7.5,     cells=128, skirt_depth_m=24.0),  # 960.0 m canyon/ridge chunk
    LODSpec(lod=3, dx_m=30.0,    cells=128, skirt_depth_m=75.0),  # 3840.0 m horizon vista chunk
)


def _build_skirted_grid_mesh(
    H: np.ndarray,
    dx_m: float,
    skirt_depth_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build Y-up glTF-ready local-origin chunk mesh `(verts, faces, normals, uvs)` with downward skirts.

    `H` has shape `(ny, nx)` where row `i` maps to `+Z` (north) and col `j` maps to `+X` (east).
    Vertex coordinates are local `[0..span_x, y_elev_m, 0..span_z]` so world position = `local + [x0_m, 0, z0_m]`.
    """
    H64 = np.asarray(H, dtype=np.float64)
    ny, nx = H64.shape
    span_x = float(nx - 1) * float(dx_m)
    span_z = float(ny - 1) * float(dx_m)

    xs = np.arange(nx, dtype=np.float64) * float(dx_m)
    zs = np.arange(ny, dtype=np.float64) * float(dx_m)
    XX, ZZ = np.meshgrid(xs, zs, indexing="xy")  # (ny, nx)

    # Analytical smooth normals (Y-up: n = normalize(-dh/dx, 1, -dh/dz))
    dz_h, dx_h = np.gradient(H64, float(dx_m))
    inv_l = 1.0 / np.sqrt(dx_h * dx_h + 1.0 + dz_h * dz_h)
    NX = (-dx_h * inv_l).ravel()
    NY = inv_l.ravel()
    NZ = (-dz_h * inv_l).ravel()

    U = (XX / max(span_x, 1e-6)).ravel()
    V = (ZZ / max(span_z, 1e-6)).ravel()

    verts_top = np.stack([XX.ravel(), H64.ravel(), ZZ.ravel()], axis=1)
    norms_top = np.stack([NX, NY, NZ], axis=1)
    uvs_top = np.stack([U, V], axis=1)

    # Counter-clockwise Y-up (+Y outward) top surface triangles:
    # For quad (a=top-left (i,j), b=top-right (i,j+1), c=bot-right (i+1,j+1), d=bot-left (i+1,j)):
    # (d - a) x (b - a) = (0,0,+dx) x (+dx,0,0) = (0, +dx^2, 0) -> CCW winding is (a, d, b) & (b, d, c)!
    r, c = np.meshgrid(np.arange(ny - 1), np.arange(nx - 1), indexing="ij")
    a = (r * nx + c).ravel()
    b = a + 1
    d = a + nx
    e = d + 1
    f_top = np.concatenate([
        np.stack([a, d, b], axis=1),
        np.stack([b, d, e], axis=1),
    ], axis=0)

    if skirt_depth_m <= 0.0:
        return (
            verts_top.astype(np.float32),
            f_top.astype(np.int32),
            norms_top.astype(np.float32),
            uvs_top.astype(np.float32),
        )

    # Build 4 outer perimeter skirts facing outward so cross-LOD seams NEVER crack!
    # Perimeter order going clockwise around the chunk when viewed from +Y:
    # North/top edge (i=0, j=0..nx-1), East edge (i=0..ny-1, j=nx-1),
    # South/bot edge (i=ny-1, j=nx-1..0), West edge (i=ny-1..0, j=0)
    edges = [
        (np.array([0 * nx + j for j in range(nx)], dtype=np.int32), np.array([0.0, 0.0, -1.0])),
        (np.array([i * nx + (nx - 1) for i in range(ny)], dtype=np.int32), np.array([1.0, 0.0, 0.0])),
        (np.array([(ny - 1) * nx + j for j in range(nx - 1, -1, -1)], dtype=np.int32), np.array([0.0, 0.0, 1.0])),
        (np.array([i * nx + 0 for i in range(ny - 1, -1, -1)], dtype=np.int32), np.array([-1.0, 0.0, 0.0])),
    ]
    v_parts = [verts_top]
    n_parts = [norms_top]
    uv_parts = [uvs_top]
    f_parts = [f_top]
    v_off = len(verts_top)

    for top_idx, out_n in edges:
        m = len(top_idx)
        vt = verts_top[top_idx].copy()
        vb = vt.copy()
        vb[:, 1] -= float(skirt_depth_m)
        uv_e = uvs_top[top_idx].copy()
        n_e = np.tile(out_n[None, :], (m, 1))
        # Append duplicate top-lip + bottom-skirt vertices with crisp outward normals
        v_parts.extend([vt, vb])
        n_parts.extend([n_e, n_e])
        uv_parts.extend([uv_e, uv_e])
        k = np.arange(m - 1, dtype=np.int32)
        t0 = v_off + k
        t1 = v_off + k + 1
        b0 = v_off + m + k
        b1 = v_off + m + k + 1
        # Outward CCW faces along clockwise top perimeter
        f_e = np.concatenate([
            np.stack([t0, t1, b0], axis=1),
            np.stack([t1, b1, b0], axis=1),
        ], axis=0)
        f_parts.append(f_e)
        v_off += 2 * m

    return (
        np.concatenate(v_parts, axis=0).astype(np.float32),
        np.concatenate(f_parts, axis=0).astype(np.int32),
        np.concatenate(n_parts, axis=0).astype(np.float32),
        np.concatenate(uv_parts, axis=0).astype(np.float32),
    )


def _bake_pbr_maps(
    H: np.ndarray,
    dx_m: float,
    x0_m: float,
    z0_m: float,
    family: str,
    packed_rivers,
    seed: int,
    out_prefix: Path,
) -> dict:
    """Bake 4 engine-ready PBR maps (`height16`, `normal`, `splat_rgba`, `cavity_ao`) aligned 1:1 to `H`."""
    H64 = np.asarray(H, dtype=np.float64)
    ny, nx = H64.shape
    h_min = float(H64.min())
    h_max = float(H64.max())
    h_span = max(h_max - h_min, 1e-3)

    # 1) 16-bit lossless PNG heightmap
    h16 = np.clip(np.rint((H64 - h_min) / h_span * 65535.0), 0, 65535).astype(np.uint16)
    p_h16 = out_prefix.parent / f"{out_prefix.name}_height16.png"
    Image.fromarray(h16, mode="I;16").save(p_h16)

    # 2) Tangent-space normal map (X right, Y down-in-image / +Z north, Z up -> standard OpenGL/glTF tangent space)
    dz_h, dx_h = np.gradient(H64, float(dx_m))
    inv_l = 1.0 / np.sqrt(dx_h * dx_h + dz_h * dz_h + 1.0)
    nx_m = -dx_h * inv_l
    ny_m = -dz_h * inv_l
    nz_m = inv_l
    n_rgb = np.stack([
        np.clip((nx_m * 0.5 + 0.5) * 255.0, 0, 255),
        np.clip((ny_m * 0.5 + 0.5) * 255.0, 0, 255),
        np.clip((nz_m * 0.5 + 0.5) * 255.0, 0, 255),
    ], axis=-1).astype(np.uint8)
    p_nrm = out_prefix.parent / f"{out_prefix.name}_normal.png"
    Image.fromarray(n_rgb, mode="RGB").save(p_nrm)

    # 3) Engine 4-channel PBR Splat Map:
    #    R = cliff rock exposure (slope 24..46 deg)
    #    G = concave talus / scree / valley floor sediment
    #    B = unified 3D geological crust hard-bed strata outcrop
    #    A = water mask (streamed rivers + sea level <= 0.5 m)
    slope_deg = np.degrees(np.arctan(np.hypot(dx_h, dz_h)))
    cliff_r = np.clip((slope_deg - 24.0) / 22.0, 0.0, 1.0)

    smooth_h = ndimage.gaussian_filter(H64, sigma=3.0, mode="nearest")
    concavity = np.clip((smooth_h - H64) / max(1.5 * dx_m, 1.0), 0.0, 1.0)
    talus_g = np.clip(0.55 * concavity + 0.45 * np.clip((slope_deg - 10.0) / 18.0, 0.0, 1.0) * (1.0 - cliff_r), 0.0, 1.0)

    beds_b = np.clip(HH.sample_crust_beds(H64, x0_m, z0_m, dx_m, family=family, seed=seed), 0.0, 1.0)

    water_a = (H64 <= 0.5).astype(np.float64)
    if packed_rivers is not None and len(packed_rivers) > 0:
        rcore, _ = HH.rasterize_world_rivers_for_tile(x0_m, z0_m, dx_m, (ny, nx), packed_rivers)
        water_a = np.maximum(water_a, np.clip(rcore, 0.0, 1.0))

    splat = np.stack([cliff_r, talus_g, beds_b, water_a], axis=-1)
    p_splat = out_prefix.parent / f"{out_prefix.name}_splat_rgba.png"
    Image.fromarray(np.clip(np.rint(splat * 255.0), 0, 255).astype(np.uint8), mode="RGBA").save(p_splat)

    # 4) Multi-scale terrain cavity / ambient occlusion map
    ao_lo = ndimage.gaussian_filter(H64, sigma=2.0, mode="nearest") - H64
    ao_hi = ndimage.gaussian_filter(H64, sigma=8.0, mode="nearest") - H64
    cav = np.clip(1.0 - (0.35 * np.maximum(ao_lo, 0.0) + 0.25 * np.maximum(ao_hi, 0.0)) / max(1.2 * dx_m, 1.0), 0.20, 1.0)
    p_ao = out_prefix.parent / f"{out_prefix.name}_cavity_ao.png"
    Image.fromarray(np.clip(np.rint(cav * 255.0), 0, 255).astype(np.uint8), mode="L").save(p_ao)

    return {
        "height_range_m": [round(h_min, 3), round(h_max, 3)],
        "resolution_px": [int(nx), int(ny)],
        "height16": p_h16.name,
        "normal": p_nrm.name,
        "splat_rgba": p_splat.name,
        "cavity_ao": p_ao.name,
    }


class ChunkLODExporter:
    """Exports crack-free multi-LOD glTF 2.0 `.glb` streaming chunks + PBR maps + attached watertight caves/alcoves."""

    def __init__(
        self,
        uw: UnifiedWorld,
        lods: tuple[LODSpec, ...] = DEFAULT_LODS,
    ):
        self.uw = uw
        self.lods = tuple(lods)
        self._lod_by_id = {s.lod: s for s in self.lods}

    def export_chunk(
        self,
        lod: int,
        cx_idx: int,
        cy_idx: int,
        out_dir: Path | str,
        attachment: VolumetricAttachment | None = None,
        vol_step_m: float = 0.75,
        bake_maps: bool = True,
    ) -> dict:
        """Export one crack-free skirted `.glb` terrain chunk + PBR maps + optional attached watertight volumetric `.glb`."""
        import trimesh

        t0 = time.perf_counter()
        spec = self._lod_by_id[int(lod)]
        out_dir = Path(out_dir)
        chunk_dir = out_dir / f"lod{spec.lod}"
        chunk_dir.mkdir(parents=True, exist_ok=True)

        x0_m = float(cx_idx) * spec.span_m
        z0_m = float(cy_idx) * spec.span_m
        x1_m = x0_m + spec.span_m
        z1_m = z0_m + spec.span_m
        n_v = spec.cells + 1

        # Exact shared-lattice query -> adjacent same-LOD chunks agree to 0.000000 m on shared borders!
        t_q = time.perf_counter()
        H = self.uw.query_height(spec.dx_m, x0_m, z0_m, n_v, n_v)
        dt_q_ms = (time.perf_counter() - t_q) * 1000.0

        verts, faces, norms, uvs = _build_skirted_grid_mesh(H, spec.dx_m, spec.skirt_depth_m)
        stem = f"chunk_lod{spec.lod}_{cx_idx}_{cy_idx}"
        glb_path = chunk_dir / f"{stem}.glb"

        mesh = trimesh.Trimesh(
            vertices=verts,
            faces=faces,
            vertex_normals=norms,
            visual=trimesh.visual.TextureVisuals(uv=uvs),
            process=False,
        )
        mesh.export(str(glb_path))

        fam = self.uw.family_at(0.5 * (x0_m + x1_m), 0.5 * (z0_m + z1_m))
        maps_info = None
        if bake_maps:
            maps_info = _bake_pbr_maps(
                H, spec.dx_m, x0_m, z0_m,
                family=fam,
                packed_rivers=self.uw.streamer._packed_rivers,
                seed=self.uw.seed,
                out_prefix=chunk_dir / stem,
            )

        # Attach watertight volumetric sub-chunk (caves / portals / sea caves / undercut alcoves) if intersecting LOD0/LOD1!
        vol_info = None
        if attachment is not None and spec.lod <= 1:
            y_lo = float(H.min()) - 45.0
            y_hi = float(H.max()) + 12.0
            has_cave = attachment.cave_tile.touches(x0_m, y_lo, z0_m, x1_m, y_hi, z1_m)
            hit_alcs = [
                a for a in attachment.alcoves
                if (x0_m - a.width_m <= a.center_world[0] <= x1_m + a.width_m)
                and (z0_m - a.width_m <= a.center_world[2] <= z1_m + a.width_m)
            ]
            if has_cave or hit_alcs:
                vol_glb_world = chunk_dir / f"{stem}_volumetric.glb"
                vres = attachment.export_unified_chunk(
                    (x0_m, y_lo, z0_m, x1_m, y_hi, z1_m),
                    out_glb=vol_glb_world,
                    fine_dx_m=max(spec.dx_m, 0.46875),
                    step_m=float(vol_step_m),
                    taubin_iters=3,
                    surface_attrs=False,
                    alcoves_override=(hit_alcs if hit_alcs else None),
                )
                if not vres.get("empty", False):
                    # Recenter volumetric GLB to exact chunk-local origin `(x0_m, 0, z0_m)` so engine attaches it at local (0,0,0)!
                    vm = trimesh.load(str(vol_glb_world), force="mesh", process=False)
                    vm.vertices = (
                        np.asarray(vm.vertices, dtype=np.float64) - np.array([x0_m, 0.0, z0_m], dtype=np.float64)
                    ).astype(np.float32)
                    vm.export(str(vol_glb_world))
                    vm_chk = trimesh.load(str(vol_glb_world), force="mesh")
                    vol_info = {
                        "glb": f"lod{spec.lod}/{vol_glb_world.name}",
                        "watertight": bool(vm_chk.is_watertight),
                        "vertices": int(len(vm_chk.vertices)),
                        "faces": int(len(vm_chk.faces)),
                        "bytes": int(vol_glb_world.stat().st_size),
                        "alcoves": int(len(hit_alcs)),
                        "has_caves": bool(has_cave),
                    }

        dt_tot_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "lod": int(spec.lod),
            "index": [int(cx_idx), int(cy_idx)],
            "dx_m": float(spec.dx_m),
            "span_m": float(spec.span_m),
            "world_offset_m": [round(x0_m, 3), 0.0, round(z0_m, 3)],
            "bounds_world_m": [
                round(x0_m, 3), round(float(H.min()), 3), round(z0_m, 3),
                round(x1_m, 3), round(float(H.max()), 3), round(z1_m, 3),
            ],
            "family": fam,
            "glb": f"lod{spec.lod}/{glb_path.name}",
            "vertices": int(len(verts)),
            "faces": int(len(faces)),
            "bytes": int(glb_path.stat().st_size),
            "maps": maps_info,
            "volumetric": vol_info,
            "query_ms": round(dt_q_ms, 1),
            "total_ms": round(dt_tot_ms, 1),
        }

    def export_streaming_package(
        self,
        center_world_m: tuple[float, float],
        out_dir: Path | str,
        rings_per_lod: dict[int, int] | None = None,
        attachment: VolumetricAttachment | None = None,
        vol_step_m: float = 0.75,
        bake_maps: bool = True,
    ) -> dict:
        """Export a complete nested multi-LOD quadtree package around `center_world_m` + `world_manifest.json`."""
        t0 = time.perf_counter()
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        cx_m, cz_m = float(center_world_m[0]), float(center_world_m[1])
        rings = rings_per_lod or {0: 1, 1: 1, 2: 0, 3: 0}  # 2x2 LOD0 + 2x2 LOD1 + 1x1 LOD2 + 1x1 LOD3

        chunks: list[dict] = []
        for spec in self.lods:
            r = rings.get(spec.lod, 0)
            if r < 0:
                continue
            c_ix = int(math.floor(cx_m / spec.span_m))
            c_iz = int(math.floor(cz_m / spec.span_m))
            if r == 0:
                ixs, izs = [c_ix], [c_iz]
            else:
                # 2x2 centered around the anchor when r == 1, or symmetric grid for r >= 2
                if r == 1:
                    ixs = [c_ix, c_ix + 1]
                    izs = [c_iz, c_iz + 1]
                else:
                    ixs = list(range(c_ix - r + 1, c_ix + r))
                    izs = list(range(c_iz - r + 1, c_iz + r))
            for iz in izs:
                for ix in ixs:
                    chunks.append(
                        self.export_chunk(
                            spec.lod, ix, iz, out_dir,
                            attachment=attachment, vol_step_m=vol_step_m, bake_maps=bake_maps,
                        )
                    )

        manifest = {
            "schema": "yomi.terrain.chunk_lod.v1",
            "coordinate_system": "gltf2_y_up_right_handed_meters",
            "world_name": self.uw.name,
            "seed": int(self.uw.seed),
            "anchor_world_m": [round(cx_m, 2), round(cz_m, 2)],
            "lods": [
                {"lod": s.lod, "dx_m": s.dx_m, "cells": s.cells, "span_m": s.span_m, "skirt_depth_m": s.skirt_depth_m}
                for s in self.lods
            ],
            "chunks": chunks,
            "volumetric_summary": attachment.summary() if attachment is not None else None,
            "streamer_timing_ms": self.uw.timing_summary(),
            "export_total_s": round(time.perf_counter() - t0, 2),
        }
        mpath = out_dir / "world_manifest.json"
        mpath.write_text(json.dumps(manifest, indent=2) + "\n")
        return manifest


def selftest() -> None:
    """Verify zero-crack adjacent LOD0 borders, glTF validity, PBR maps, watertight cave sub-chunks & manifest."""
    import tempfile
    import trimesh

    print("=== ChunkLODExporter Selftest (Crack-Free LOD0..LOD3 + PBR Maps + Watertight Volumetrics) ===", flush=True)
    with UnifiedWorld.from_preset("valdris_divide", size=128, seed=42, mode_30m="unified_ane", g2_mode="ane") as uw:
        cx, cy = uw.find_hero_river_canyon()
        att = uw.attach_volumetric_features(cx, cy, span_m=1920.0, dx_m=7.5, max_alcoves=4, seed=505)
        anchor = (att.hero_alcove.center_world[0], att.hero_alcove.center_world[2]) if att.hero_alcove else (cx, cy)

        exp = ChunkLODExporter(uw)
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "engine_pkg"
            manifest = exp.export_streaming_package(
                anchor, out_dir,
                rings_per_lod={0: 1, 1: 0, 2: 0, 3: 0},  # 2x2 LOD0 + 1x LOD1 + 1x LOD2 + 1x LOD3
                attachment=att,
                vol_step_m=1.10,
                bake_maps=True,
            )
            assert (out_dir / "world_manifest.json").exists()
            lod0_chunks = [c for c in manifest["chunks"] if c["lod"] == 0]
            assert len(lod0_chunks) == 4, f"Expected 4 LOD0 chunks, got {len(lod0_chunks)}"

            # 1) Verify every GLB loads with finite vertices/normals/UVs and all 4 PBR maps exist
            vol_wt_count = 0
            for ch in manifest["chunks"]:
                gp = out_dir / ch["glb"]
                assert gp.exists(), f"Missing {gp}"
                m = trimesh.load(str(gp), force="mesh")
                assert len(m.vertices) > 1000 and len(m.faces) > 1000 and np.isfinite(m.vertices).all()
                maps = ch["maps"]
                for k in ("height16", "normal", "splat_rgba", "cavity_ao"):
                    mp = out_dir / f"lod{ch['lod']}" / maps[k]
                    assert mp.exists() and mp.stat().st_size > 100, f"Missing map {mp}"
                if ch["volumetric"] is not None:
                    assert ch["volumetric"]["watertight"], f"Volumetric sub-chunk not watertight: {ch['volumetric']}"
                    vol_wt_count += 1

            # 2) Exact zero-crack border stitch check across adjacent LOD0 chunks (East-West & North-South!)
            by_idx = {tuple(c["index"]): c for c in lod0_chunks}
            (ix0, iz0) = min(by_idx.keys())
            spec0 = exp._lod_by_id[0]
            nv = spec0.cells + 1
            m00 = trimesh.load(str(out_dir / by_idx[(ix0, iz0)]["glb"]), force="mesh", process=False)
            m10 = trimesh.load(str(out_dir / by_idx[(ix0 + 1, iz0)]["glb"]), force="mesh", process=False)
            m01 = trimesh.load(str(out_dir / by_idx[(ix0, iz0 + 1)]["glb"]), force="mesh", process=False)
            # First nv*nv vertices are the exact top heightfield grid!
            y00 = m00.vertices[:nv * nv, 1].reshape(nv, nv)
            y10 = m10.vertices[:nv * nv, 1].reshape(nv, nv)
            y01 = m01.vertices[:nv * nv, 1].reshape(nv, nv)
            crack_x = float(np.abs(y00[:, -1] - y10[:, 0]).max())
            crack_z = float(np.abs(y00[-1, :] - y01[0, :]).max())
            print(
                f"  OK {len(manifest['chunks'])} chunks exported in {manifest['export_total_s']:.2f}s | "
                f"LOD0 border crack max X={crack_x:.6f}m Z={crack_z:.6f}m | watertight vol sub-chunks={vol_wt_count}",
                flush=True,
            )
            assert crack_x < 1e-4 and crack_z < 1e-4, f"Border crack detected: X={crack_x} Z={crack_z}"
            assert vol_wt_count >= 1, "Expected at least 1 watertight volumetric sub-chunk attached to LOD0/LOD1!"
            print(f"  OK Streamer ANE timing: {json.dumps(manifest['streamer_timing_ms'])}", flush=True)
    print("PASS: ChunkLODExporter selftest succeeded!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--preset", default="valdris_divide")
    ap.add_argument("--geotiff", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=REPO / "build/exports/engine_pkg")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    if a.selftest:
        selftest()
        return

    uw = (
        UnifiedWorld.from_geotiff(a.geotiff, family="sandstone_pillars", seed=a.seed)
        if a.geotiff is not None
        else UnifiedWorld.from_preset(a.preset, size=128, seed=a.seed)
    )
    try:
        cx, cy = uw.find_hero_river_canyon()
        att = uw.attach_volumetric_features(cx, cy, span_m=1920.0, dx_m=7.5, max_alcoves=4, seed=505)
        anchor = (att.hero_alcove.center_world[0], att.hero_alcove.center_world[2]) if att.hero_alcove else (cx, cy)
        exp = ChunkLODExporter(uw)
        manifest = exp.export_streaming_package(anchor, a.out, attachment=att)
        print(f"Exported {len(manifest['chunks'])} multi-LOD chunks -> {a.out / 'world_manifest.json'} ({manifest['export_total_s']:.2f}s)")
    finally:
        uw.close()


if __name__ == "__main__":
    main()
