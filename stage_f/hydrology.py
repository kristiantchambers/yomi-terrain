#!/usr/bin/env python3
"""Unified Coupled Surface-Subsurface Hydrology, Fluvial Erosion/Deposition & 3D Water Mesh Engine (`stage_f/hydrology.py`).

Implements `docs/terrain_stack.md` §5 ("Water and hollow ground, through every layer"):
  1. Continuous catchment inheritance from the 240 m world (`area240_m2` / `rivers-trunk.bin` / `World960` rivers)
     down to `30 m`, `7.5 m`, `1.875 m`, and `0.46875 m`, breached via Priority-Flood (Barnes et al. 2014) so
     rivers are NEVER dammed into disconnected puddles by fine neural detail.
  2. Lithology-aware channel bed incision, knickpoint waterfalls across resistant strata beds, outer-bank gorge
     carving, and transport-capacity-driven alluvial fan & point-bar deposition (`erosion_m`, `deposition_m`).
  3. Direct underground water exchange with C++17 `CaveTile` (`sinks_world` swallow-holes / ponors capture surface
     streams into blind valleys; `springs_world` cave resurgences erupt as live base-level rivers).
  4. Stationary Manning open-channel shallow-water solve (`water_depth_m`, `water_z`, `discharge_m3s`,
     `velocity_ms`, `stream_power`) + 3D triangulated `.ply` / `.glb` water-surface mesh export for Blender Cycles
     and game runtimes.

Usage:
    OMP_NUM_THREADS=4 /Users/krisalberic/Code/Pilgrim/build/td-venv/bin/python -u stage_f/hydrology.py --selftest
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

_REPO = str(Path(__file__).resolve().parents[1])
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import numpy as np

from runtime.engine import load_runtime_lib, ptr_f32, ptr_f64, ptr_i32, ptr_i64, ptr_u8

ROCK_HARDNESS = {
    "limestone": 0.68,
    "sandstone": 0.62,
    "shale": 0.28,
    "crystalline": 0.92,
    "shield": 0.94,
    "volcanic": 0.78,
    "sand": 0.20,
}


@dataclass
class HydrologySolution:
    """Complete coupled surface + subsurface hydrological & erosional state over a terrain window."""
    h_in: np.ndarray               # (ny, nx) original terrain height (m)
    h_eroded: np.ndarray           # (ny, nx) channel-carved & alluvial-deposited bedrock/sediment bed (m)
    water_depth_m: np.ndarray      # (ny, nx) physical free-surface water depth >= 0 (m)
    water_z: np.ndarray            # (ny, nx) water surface elevation `h_eroded + water_depth_m` (m)
    water_mask: np.ndarray         # (ny, nx) bool mask of active visible water (rivers, waterfalls, springs, lakes, sea)
    discharge_m3s: np.ndarray      # (ny, nx) volumetric water discharge Q (m^3/s)
    velocity_ms: np.ndarray        # (ny, nx) Manning flow speed v (m/s)
    stream_power: np.ndarray       # (ny, nx) unit stream power Omega = rho * g * Q * S / W (W/m^2)
    erosion_m: np.ndarray          # (ny, nx) cumulative fluvial / gully incision depth >= 0 (m)
    deposition_m: np.ndarray       # (ny, nx) alluvial fan & point-bar aggradation thickness >= 0 (m)
    sink_captured_m3s: float       # total surface discharge captured into karst swallow-holes / ponors (m^3/s)
    spring_added_m3s: float        # total subterranean cave spring discharge emerging onto surface (m^3/s)
    max_discharge_m3s: float
    wet_area_fraction: float
    dx_m: float
    x0_m: float
    z0_m: float
    solve_ms: float
    catchment_km2: np.ndarray | None = None
    sediment_load: np.ndarray | None = None

    def summary(self) -> dict:
        return {
            "dx_m": round(float(self.dx_m), 4),
            "shape": list(self.h_eroded.shape),
            "max_discharge_m3s": round(float(self.max_discharge_m3s), 2),
            "max_water_depth_m": round(float(self.water_depth_m.max()), 2),
            "max_velocity_ms": round(float(self.velocity_ms.max()), 2),
            "max_erosion_m": round(float(self.erosion_m.max()), 2),
            "max_deposition_m": round(float(self.deposition_m.max()), 2),
            "sink_captured_m3s": round(float(self.sink_captured_m3s), 2),
            "spring_added_m3s": round(float(self.spring_added_m3s), 2),
            "wet_area_pct": round(float(self.wet_area_fraction * 100.0), 2),
            "solve_ms": round(float(self.solve_ms), 2),
        }

    def crop(self, pad_px: int) -> "HydrologySolution":
        """Crop a solved halo collar of `pad_px` pixels from all 4 borders for seamless tile-boundary hydrology."""
        p = int(pad_px)
        if p <= 0:
            return self
        s = (slice(p, -p), slice(p, -p))
        wm = self.water_mask[s]
        qd = self.discharge_m3s[s]
        return HydrologySolution(
            h_in=np.ascontiguousarray(self.h_in[s]),
            h_eroded=np.ascontiguousarray(self.h_eroded[s]),
            water_depth_m=np.ascontiguousarray(self.water_depth_m[s]),
            water_z=np.ascontiguousarray(self.water_z[s]),
            water_mask=np.ascontiguousarray(wm),
            discharge_m3s=np.ascontiguousarray(qd),
            velocity_ms=np.ascontiguousarray(self.velocity_ms[s]),
            stream_power=np.ascontiguousarray(self.stream_power[s]),
            erosion_m=np.ascontiguousarray(self.erosion_m[s]),
            deposition_m=np.ascontiguousarray(self.deposition_m[s]),
            sink_captured_m3s=self.sink_captured_m3s,
            spring_added_m3s=self.spring_added_m3s,
            max_discharge_m3s=float(qd.max()) if qd.size else 0.0,
            wet_area_fraction=float(wm.mean()) if wm.size else 0.0,
            dx_m=self.dx_m,
            x0_m=float(self.x0_m + p * self.dx_m),
            z0_m=float(self.z0_m + p * self.dx_m),
            solve_ms=self.solve_ms,
            catchment_km2=(np.ascontiguousarray(self.catchment_km2[s]) if self.catchment_km2 is not None else None),
            sediment_load=(np.ascontiguousarray(self.sediment_load[s]) if self.sediment_load is not None else None),
        )


def priority_flood_spill_and_parent(
    h: np.ndarray,
    sea_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Barnes, Lehman & Mulla (2014) Priority-Flood returning `(h_spill, parent_idx, topo_order_low_to_high)` via C++17."""
    h64 = np.ascontiguousarray(h, dtype=np.float64)
    H, W = h64.shape
    N = H * W
    sm = np.ascontiguousarray(sea_mask, dtype=np.uint8) if sea_mask is not None else None
    spill = np.empty((H, W), dtype=np.float64)
    parent = np.empty(N, dtype=np.int64)
    order = np.empty(N, dtype=np.int64)
    load_runtime_lib().yomi_rt_priority_flood(
        ptr_f64(h64), ptr_u8(sm), int(H), int(W),
        ptr_f64(spill), ptr_i64(parent), ptr_i64(order),
    )
    return spill, parent, order


def _pack_points_5(pts: np.ndarray | None) -> tuple[np.ndarray | None, int]:
    if pts is None:
        return None, 0
    arr = np.asarray(pts, dtype=np.float64)
    if arr.size == 0:
        return None, 0
    if arr.ndim == 1:
        arr = arr[None, :]
    n = len(arr)
    out = np.zeros((n, 5), dtype=np.float64)
    cols = min(5, arr.shape[1])
    out[:, :cols] = arr[:, :cols]
    if cols <= 3:
        out[:, 3] = 1.0
    if cols <= 4:
        out[:, 4] = 2.8
    return np.ascontiguousarray(out), n


def solve_coupled_hydrology(
    h_in: np.ndarray,
    dx_m: float,
    x0_m: float = 0.0,
    z0_m: float = 0.0,
    area_up_m2: np.ndarray | None = None,
    precip_m_yr: float | np.ndarray = 0.95,
    hardness: float | np.ndarray = 0.65,
    strata_beds: np.ndarray | None = None,
    sea_level: float | None = None,
    lake_mask_z: tuple[np.ndarray, np.ndarray] | None = None,
    sinks_world: np.ndarray | None = None,
    springs_world: np.ndarray | None = None,
    carve_channels: bool = True,
    deposit_alluvium: bool = True,
    min_river_q_m3s: float = 0.45,
    rain_multiplier: float = 1.0,
) -> HydrologySolution:
    """Solve coupled surface + karst-subsurface hydrology, channel incision, alluvial deposition, and 3D water surface via C++17."""
    t0 = time.perf_counter()
    H_arr = np.ascontiguousarray(h_in, dtype=np.float64)
    ny, nx = H_arr.shape
    dx = float(dx_m)

    if np.ndim(hardness) == 0:
        hard_grid = np.full((ny, nx), float(hardness), dtype=np.float64)
    else:
        hard_grid = np.ascontiguousarray(np.broadcast_to(np.asarray(hardness, dtype=np.float64), (ny, nx)))

    if np.ndim(precip_m_yr) == 0:
        prec_grid = np.full((ny, nx), float(precip_m_yr), dtype=np.float64)
    else:
        prec_grid = np.ascontiguousarray(np.broadcast_to(np.asarray(precip_m_yr, dtype=np.float64), (ny, nx)))

    area_c = np.ascontiguousarray(area_up_m2, dtype=np.float64) if (area_up_m2 is not None and area_up_m2.shape == (ny, nx)) else None
    strata_c = np.ascontiguousarray(strata_beds, dtype=np.float64) if (strata_beds is not None and strata_beds.shape == (ny, nx)) else None

    has_sea = 1 if (sea_level is not None and math.isfinite(float(sea_level))) else 0
    sl_val = float(sea_level) if has_sea else 0.0

    lk_mask_c = None
    lk_z_c = None
    if lake_mask_z is not None:
        bw, zl = lake_mask_z
        lk_mask_c = np.ascontiguousarray((np.asarray(bw) > 0.5).astype(np.uint8))
        lk_z_c = np.ascontiguousarray(zl, dtype=np.float64)

    sinks_c, n_sinks = _pack_points_5(sinks_world)
    springs_c, n_springs = _pack_points_5(springs_world)

    h_eroded = np.empty((ny, nx), dtype=np.float32)
    water_depth = np.empty((ny, nx), dtype=np.float32)
    water_z = np.empty((ny, nx), dtype=np.float32)
    water_mask_u8 = np.empty((ny, nx), dtype=np.uint8)
    discharge = np.empty((ny, nx), dtype=np.float32)
    velocity = np.empty((ny, nx), dtype=np.float32)
    stream_power = np.empty((ny, nx), dtype=np.float32)
    erosion = np.empty((ny, nx), dtype=np.float32)
    deposition = np.empty((ny, nx), dtype=np.float32)
    catchment_km2 = np.empty((ny, nx), dtype=np.float32)
    sediment_load = np.empty((ny, nx), dtype=np.float32)
    stats_4 = np.zeros(4, dtype=np.float64)

    load_runtime_lib().yomi_rt_solve_hydrology_v2(
        ptr_f64(H_arr), int(ny), int(nx), dx, float(x0_m), float(z0_m),
        ptr_f64(area_c), ptr_f64(prec_grid), ptr_f64(hard_grid), ptr_f64(strata_c),
        sl_val, int(has_sea),
        ptr_u8(lk_mask_c), ptr_f64(lk_z_c),
        ptr_f64(sinks_c), int(n_sinks),
        ptr_f64(springs_c), int(n_springs),
        1 if carve_channels else 0,
        1 if deposit_alluvium else 0,
        float(min_river_q_m3s),
        float(rain_multiplier),
        ptr_f32(h_eroded), ptr_f32(water_depth), ptr_f32(water_z), ptr_u8(water_mask_u8),
        ptr_f32(discharge), ptr_f32(velocity), ptr_f32(stream_power),
        ptr_f32(erosion), ptr_f32(deposition),
        ptr_f32(catchment_km2), ptr_f32(sediment_load),
        ptr_f64(stats_4),
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0

    return HydrologySolution(
        h_in=H_arr.astype(np.float32),
        h_eroded=h_eroded,
        water_depth_m=water_depth,
        water_z=water_z,
        water_mask=water_mask_u8.astype(bool),
        discharge_m3s=discharge,
        velocity_ms=velocity,
        stream_power=stream_power,
        erosion_m=erosion,
        deposition_m=deposition,
        sink_captured_m3s=float(stats_4[0]),
        spring_added_m3s=float(stats_4[1]),
        max_discharge_m3s=float(stats_4[2]),
        wet_area_fraction=float(stats_4[3]),
        dx_m=dx,
        x0_m=float(x0_m),
        z0_m=float(z0_m),
        solve_ms=dt_ms,
        catchment_km2=catchment_km2,
        sediment_load=sediment_load,
    )


def eval_surface_materials(
    h_m: np.ndarray,
    dx_m: float,
    hardness: float | np.ndarray | None = None,
    precip_mm_yr: float | np.ndarray | None = None,
    sol: HydrologySolution | None = None,
    sea_level: float | None = None,
) -> dict[str, np.ndarray]:
    """Compute 5 aligned gameplay ground-shader splat channels (`bare_rock`, `talus_depth`, `soil_depth`, `alluvium`, `wetness`) via C++17."""
    hf = np.ascontiguousarray(h_m, dtype=np.float32)
    H, W = hf.shape
    hard_c = None
    if hardness is not None:
        hard_c = np.full((H, W), float(hardness), dtype=np.float32) if np.ndim(hardness) == 0 else np.ascontiguousarray(np.broadcast_to(hardness, (H, W)), dtype=np.float32)
    prec_c = None
    if precip_mm_yr is not None:
        prec_c = np.full((H, W), float(precip_mm_yr), dtype=np.float32) if np.ndim(precip_mm_yr) == 0 else np.ascontiguousarray(np.broadcast_to(precip_mm_yr, (H, W)), dtype=np.float32)
    wd_c = np.ascontiguousarray(sol.water_depth_m, dtype=np.float32) if sol is not None else None
    qd_c = np.ascontiguousarray(sol.discharge_m3s, dtype=np.float32) if sol is not None else None
    er_c = np.ascontiguousarray(sol.erosion_m, dtype=np.float32) if sol is not None else None
    dp_c = np.ascontiguousarray(sol.deposition_m, dtype=np.float32) if sol is not None else None
    has_sea = 1 if (sea_level is not None and math.isfinite(float(sea_level))) else 0
    sl_val = float(sea_level) if has_sea else 0.0

    bare = np.empty((H, W), dtype=np.float32)
    talus = np.empty((H, W), dtype=np.float32)
    soil = np.empty((H, W), dtype=np.float32)
    alluv = np.empty((H, W), dtype=np.float32)
    wet = np.empty((H, W), dtype=np.float32)
    load_runtime_lib().yomi_rt_surface_materials(
        ptr_f32(hf), int(H), int(W), float(dx_m),
        ptr_f32(hard_c), ptr_f32(prec_c), ptr_f32(wd_c), ptr_f32(qd_c), ptr_f32(er_c), ptr_f32(dp_c),
        sl_val, int(has_sea),
        ptr_f32(bare), ptr_f32(talus), ptr_f32(soil), ptr_f32(alluv), ptr_f32(wet),
    )
    return {
        "bare_rock": bare,
        "talus_depth": talus,
        "soil_depth": soil,
        "alluvium": alluv,
        "wetness": wet,
    }


def _write_ply_rgb(out_p: Path, V: np.ndarray, F: np.ndarray, C: np.ndarray) -> None:
    out_p.parent.mkdir(parents=True, exist_ok=True)
    hdr = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {len(V)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        f"element face {len(F)}\n"
        "property list uchar int vertex_indices\nend_header\n"
    ).encode("ascii")
    vdtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    vbuf = np.empty(len(V), dtype=vdtype)
    vbuf["x"], vbuf["y"], vbuf["z"] = V[:, 0], V[:, 1], V[:, 2]
    vbuf["r"], vbuf["g"], vbuf["b"] = C[:, 0], C[:, 1], C[:, 2]
    fdtype = np.dtype([("n", "u1"), ("i0", "<i4"), ("i1", "<i4"), ("i2", "<i4")])
    fbuf = np.empty(len(F), dtype=fdtype)
    fbuf["n"] = 3
    fbuf["i0"], fbuf["i1"], fbuf["i2"] = F[:, 0], F[:, 1], F[:, 2]
    with open(out_p, "wb") as fh:
        fh.write(hdr)
        fh.write(vbuf.tobytes())
        fh.write(fbuf.tobytes())


def export_water_surface_ply(
    sol: HydrologySolution,
    out_ply: Path | str,
    box_xy: tuple[float, float, float, float] | None = None,
    min_depth_m: float = 0.08,
    z_bias_m: float = 0.08,
    offset_xy: tuple[float, float] = (0.0, 0.0),
    export_glb: Path | str | None = None,
) -> dict:
    """Export a smooth 3D triangulated water-surface mesh (`.ply` + optional `.glb`, Blender Z-up `(x_east, y_north, z_up)`) via C++17."""
    h_er = np.ascontiguousarray(sol.h_eroded, dtype=np.float32)
    wd = np.ascontiguousarray(sol.water_depth_m, dtype=np.float32)
    wz = np.ascontiguousarray(sol.water_z, dtype=np.float32)
    vel = np.ascontiguousarray(sol.velocity_ms, dtype=np.float32)
    ny, nx = h_er.shape
    dx = float(sol.dx_m)

    if box_xy is not None:
        bx0, bz0, bx1, bz1 = [float(v) for v in box_xy]
        xs_w = sol.x0_m + (np.arange(nx, dtype=np.float64) + 0.5) * dx
        ys_w = sol.z0_m + (np.arange(ny, dtype=np.float64) + 0.5) * dx
        cx_ok = (xs_w >= bx0 - dx) & (xs_w <= bx1 + dx)
        cy_ok = (ys_w >= bz0 - dx) & (ys_w <= bz1 + dx)
        wd = np.where(cy_ok[:, None] & cx_ok[None, :], wd, np.float32(0.0))
        wd = np.ascontiguousarray(wd, dtype=np.float32)

    ox_loc = float(sol.x0_m) - float(offset_xy[0])
    oz_loc = float(sol.z0_m) - float(offset_xy[1])
    lib = load_runtime_lib()
    h = lib.yomi_rt_build_water_mesh(
        ptr_f32(h_er), ptr_f32(wd), ptr_f32(wz), ptr_f32(vel),
        int(ny), int(nx), dx, ox_loc, oz_loc,
        float(min_depth_m), float(z_bias_m),
    )
    if not h:
        return {"vertices": 0, "faces": 0, "ply_path": None}
    try:
        nv = int(lib.yomi_rt_mesh_num_verts(h))
        nf = int(lib.yomi_rt_mesh_num_faces(h))
        if nv == 0 or nf == 0:
            return {"vertices": 0, "faces": 0, "ply_path": None}
        V = np.empty((nv, 3), dtype=np.float32)
        F = np.empty((nf, 3), dtype=np.int32)
        C = np.empty((nv, 3), dtype=np.uint8)
        lib.yomi_rt_mesh_copy(h, ptr_f32(V), ptr_i32(F), ptr_u8(C))
    finally:
        lib.yomi_rt_mesh_free(h)

    out_p = Path(out_ply)
    _write_ply_rgb(out_p, V, F, C)

    if export_glb is not None:
        import trimesh
        tm = trimesh.Trimesh(vertices=V, faces=F, vertex_colors=C, process=False)
        glb_p = Path(export_glb)
        glb_p.parent.mkdir(parents=True, exist_ok=True)
        tm.export(str(glb_p))

    return {"vertices": int(len(V)), "faces": int(len(F)), "ply_path": str(out_p)}


def _selftest() -> None:
    print("[1/3] Warming up coupled hydrology & Priority-Flood JIT...", flush=True)
    yy, xx = np.mgrid[0:256, 0:256].astype(np.float64)
    # Synthetic canyon valley with an artificial 3.2 m UNet dam plug in the middle + resistant waterfall step + fan break
    valley = 240.0 - 0.14 * yy + 0.08 * np.abs(xx - 128.0) ** 1.45
    plug = 3.2 * np.exp(-(((yy - 140.0) / 5.0) ** 2))
    knick = 14.0 * 0.5 * (1.0 - np.tanh((yy - 90.0) / 3.0))
    h_test = (valley + plug + knick).astype(np.float32)
    strata = np.where((yy > 82) & (yy < 96), 1.0, -0.3).astype(np.float32)
    area_up = np.zeros((256, 256), dtype=np.float32)
    area_up[:4, 128] = 850.0 * 1e6  # 850 km^2 upstream catchment entering canyon head at x=128!

    # Warmup
    solve_coupled_hydrology(h_test, dx_m=7.5, area_up_m2=area_up, strata_beds=strata)

    # Benchmark with karst ponor sink + karst spring resurgence
    sinks = np.array([[128.0 * 7.5, 150.0, 180.0 * 7.5, 12.0, 1.0]])
    springs = np.array([[165.0 * 7.5, 140.0, 195.0 * 7.5, 1.0, 6.5]])
    t0 = time.perf_counter()
    sol = solve_coupled_hydrology(
        h_test, dx_m=7.5, x0_m=0.0, z0_m=0.0,
        area_up_m2=area_up, precip_m_yr=1.1, hardness=0.65, strata_beds=strata,
        sinks_world=sinks, springs_world=springs,
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    print(f"[2/3] Coupled 256x256 solve in {dt_ms:.2f} ms: {sol.summary()}", flush=True)
    assert sol.max_discharge_m3s > 20.0, "Upstream trunk catchment inflow missing!"
    assert sol.sink_captured_m3s > 1.0, "Karst ponor swallow-hole capture failed!"
    assert sol.spring_added_m3s >= 6.5, "Karst spring resurgence injection failed!"
    assert float(sol.erosion_m[136:144, 125:132].max()) > 2.2, "Artificial channel dam was not breached/carved!"
    assert float(sol.water_depth_m[92:104, 124:133].max()) > 3.0, "Waterfall knickpoint plunge-pool excavation failed!"
    sol_crop = sol.crop(16)
    assert sol_crop.h_eroded.shape == (224, 224) and abs(sol_crop.x0_m - 120.0) < 1e-5
    thalweg_min_row = np.min(sol.h_eroded[125:148, 125:132], axis=1)
    assert bool(np.all(np.diff(thalweg_min_row) < 1e-3)), f"River thalweg still has reverse-slope dam: {np.diff(thalweg_min_row).max()}"

    import tempfile
    with tempfile.TemporaryDirectory() as td:
        m = export_water_surface_ply(sol, Path(td) / "water.ply", export_glb=Path(td) / "water.glb")
        print(f"[3/3] 3D water surface mesh exported: {m}", flush=True)
        assert m["faces"] > 500
    # [4] Verify smooth Leopold-Wolman alluvial meandering on a flat karst floodplain (eliminating 45/90-deg D8 canals!)
    h_plain = (130.0 - 0.003 * yy + 0.0005 * (xx - 128.0) ** 2).astype(np.float32)
    sol_m = solve_coupled_hydrology(h_plain, dx_m=3.75, area_up_m2=area_up, precip_m_yr=1.5, hardness=0.55)
    wet_cols = [float(np.mean(np.nonzero(sol_m.water_depth_m[r] > 0.2)[0])) for r in range(32, 224) if (sol_m.water_depth_m[r] > 0.2).any()]
    meander_span_px = max(wet_cols) - min(wet_cols)
    print(f"[4/4] Alluvial floodplain meander lateral sweep: {meander_span_px * 3.75:.1f} m ({meander_span_px:.1f} px), max point-bar={sol_m.deposition_m.max():.2f} m", flush=True)
    assert meander_span_px > 6.0, f"Expected sinuous floodplain meander > 6 px, got {meander_span_px:.2f} px!"
    # [5] Verify v0.2.0 rock-dependent incision, storm rain stage, and 5-channel surface material masks!
    sol_soft = solve_coupled_hydrology(h_test, dx_m=7.5, area_up_m2=area_up, hardness=0.22)
    sol_hard = solve_coupled_hydrology(h_test, dx_m=7.5, area_up_m2=area_up, hardness=0.92)
    assert float(sol_soft.erosion_m.max()) > float(sol_hard.erosion_m.max()) * 1.35, "Expected deeper incision in soft shale vs hard granite!"
    sol_storm = solve_coupled_hydrology(h_test, dx_m=7.5, area_up_m2=area_up, hardness=0.65, rain_multiplier=2.5)
    assert sol_storm.max_discharge_m3s > sol.max_discharge_m3s * 1.10, "Expected storm rain_multiplier to raise discharge!"
    h_canyon = (sol.h_eroded + 85.0 * np.clip((np.abs(xx - 128.0) - 24.0) / 18.0, 0.0, 1.0) ** 1.8).astype(np.float32)
    mats = eval_surface_materials(h_canyon, dx_m=7.5, hardness=0.65, precip_mm_yr=950.0, sol=sol)
    assert 0.0 <= float(mats["bare_rock"].min()) and float(mats["bare_rock"].max()) <= 1.0 and float(mats["bare_rock"].max()) > 0.5
    assert float(mats["talus_depth"].max()) > 0.2 and float(mats["wetness"].max()) > 0.9
    print("stage_f/hydrology.py --selftest ALL PASSED!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    ap.parse_args()
    _selftest()
