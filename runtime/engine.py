#!/usr/bin/env python3
"""Auto-compiling ctypes loader & C ABI bindings for `build/runtime/libyomi_runtime.dylib` (`runtime/engine.py`).

Exposes the standalone C++17 gameplay runtime (`runtime/native/yomi_runtime.h`) used by `volumetric/caves/`,
`stage_f/hydrology.py`, `stage_f/biome_physics.py`, and `stage_f/strata_physics.py` — and ready to link
directly into Pilgrim (`tdrt`) and Godot/Unreal/Unity plugins with zero Python/Numba/SciPy dependencies.
"""
from __future__ import annotations

import ctypes
import subprocess
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO / "runtime" / "native"
BUILD_LIB = REPO / "build" / "runtime" / "libyomi_runtime.dylib"

_LIB: ctypes.CDLL | None = None

c_dp = ctypes.POINTER(ctypes.c_double)
c_fp = ctypes.POINTER(ctypes.c_float)
c_i32p = ctypes.POINTER(ctypes.c_int32)
c_i64p = ctypes.POINTER(ctypes.c_int64)
c_u8p = ctypes.POINTER(ctypes.c_uint8)


def ptr_f64(a: np.ndarray | None):
    return c_dp() if a is None else a.ctypes.data_as(c_dp)


def ptr_f32(a: np.ndarray | None):
    return c_fp() if a is None else a.ctypes.data_as(c_fp)


def ptr_i32(a: np.ndarray | None):
    return c_i32p() if a is None else a.ctypes.data_as(c_i32p)


def ptr_i64(a: np.ndarray | None):
    return c_i64p() if a is None else a.ctypes.data_as(c_i64p)


def ptr_u8(a: np.ndarray | None):
    return c_u8p() if a is None else a.ctypes.data_as(c_u8p)


def load_runtime_lib(force_rebuild: bool = False) -> ctypes.CDLL:
    """Compile (if missing or stale) and load `build/runtime/libyomi_runtime.dylib`."""
    global _LIB
    if _LIB is not None and not force_rebuild:
        return _LIB

    deps = list(NATIVE_DIR.glob("*.cpp")) + list(NATIVE_DIR.glob("*.h"))
    src = NATIVE_DIR / "yomi_runtime.cpp"
    need_build = force_rebuild or (not BUILD_LIB.exists()) or (
        BUILD_LIB.stat().st_mtime < max(d.stat().st_mtime for d in deps)
    )
    if need_build:
        BUILD_LIB.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "clang++", "-O3", "-mcpu=native", "-std=c++17", "-ffp-contract=off",
                "-Wall", "-Wextra", "-pthread", "-shared", "-fPIC",
                "-Wl,-install_name,@rpath/libyomi_runtime.dylib",
                "-current_version", "0.3.0", "-compatibility_version", "0.1.0",
                str(src), "-o", str(BUILD_LIB),
            ],
            check=True,
        )

    lib = ctypes.CDLL(str(BUILD_LIB))

    lib.yomi_rt_version.argtypes = []
    lib.yomi_rt_version.restype = ctypes.c_char_p
    lib.yomi_rt_abi_version.argtypes = []
    lib.yomi_rt_abi_version.restype = ctypes.c_int32

    lib.yomi_rt_mesh_num_verts.argtypes = [ctypes.c_void_p]
    lib.yomi_rt_mesh_num_verts.restype = ctypes.c_int32
    lib.yomi_rt_mesh_num_faces.argtypes = [ctypes.c_void_p]
    lib.yomi_rt_mesh_num_faces.restype = ctypes.c_int32
    lib.yomi_rt_mesh_has_colors.argtypes = [ctypes.c_void_p]
    lib.yomi_rt_mesh_has_colors.restype = ctypes.c_int32
    lib.yomi_rt_mesh_copy.argtypes = [ctypes.c_void_p, c_fp, c_i32p, c_u8p]
    lib.yomi_rt_mesh_copy.restype = None
    lib.yomi_rt_mesh_free.argtypes = [ctypes.c_void_p]
    lib.yomi_rt_mesh_free.restype = None

    lib.yomi_rt_redistance_sdf_3d.argtypes = [c_fp, c_fp, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_int32]
    lib.yomi_rt_redistance_sdf_3d.restype = None

    lib.yomi_rt_dual_contour.argtypes = [
        c_fp, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_float, ctypes.c_double, ctypes.c_int32,
    ]
    lib.yomi_rt_dual_contour.restype = ctypes.c_void_p

    lib.yomi_rt_eval_alcoves_3d.argtypes = [
        c_dp, ctypes.c_int32, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_double, c_dp,
    ]
    lib.yomi_rt_eval_alcoves_3d.restype = None

    lib.yomi_rt_eval_arches_3d.argtypes = [
        c_dp, ctypes.c_int32, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_double, c_dp,
    ]
    lib.yomi_rt_eval_arches_3d.restype = None

    lib.yomi_rt_add_overhang_recess_3d.argtypes = [
        ctypes.c_int32, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_int64, c_dp, ctypes.c_int32,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_double,
        c_dp, c_dp, c_dp, c_dp, c_dp,
    ]
    lib.yomi_rt_add_overhang_recess_3d.restype = None

    lib.yomi_rt_max_overhang_reach_m.argtypes = [ctypes.c_int32]
    lib.yomi_rt_max_overhang_reach_m.restype = ctypes.c_double

    lib.yomi_rt_plan_tile_features.argtypes = [
        c_dp, ctypes.c_int32, ctypes.c_int32, ctypes.c_double,
        ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_int64,
        c_dp, ctypes.c_int32, c_i32p,
        c_dp, ctypes.c_int32, c_i32p,
    ]
    lib.yomi_rt_plan_tile_features.restype = None

    lib.yomi_rt_carve_chunk_3d.argtypes = [
        ctypes.c_int32, ctypes.c_double, ctypes.c_double, ctypes.c_int64,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_double,
        c_dp, ctypes.c_int32,
        c_dp, ctypes.c_int32,
        c_dp, ctypes.c_int32,
        c_fp, c_fp,
    ]
    lib.yomi_rt_carve_chunk_3d.restype = None

    lib.yomi_rt_eval_hydro_undercuts_3d.argtypes = [
        c_dp, ctypes.c_int32,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_double,
        c_dp,
    ]
    lib.yomi_rt_eval_hydro_undercuts_3d.restype = None

    lib.yomi_rt_plan_hydro_features.argtypes = [
        c_dp, c_fp,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_double,
        ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_int64,
        c_dp, ctypes.c_int32, c_i32p,
    ]
    lib.yomi_rt_plan_hydro_features.restype = None

    lib.yomi_rt_carve_chunk_3d_v3.argtypes = [
        ctypes.c_int32, ctypes.c_double, ctypes.c_double, ctypes.c_int64,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_double,
        c_dp, ctypes.c_int32,
        c_dp, ctypes.c_int32,
        c_dp, ctypes.c_int32,
        c_dp, ctypes.c_int32,
        c_fp, c_fp, c_u8p,
    ]
    lib.yomi_rt_carve_chunk_3d_v3.restype = None

    lib.yomi_rt_priority_flood.argtypes = [c_dp, c_u8p, ctypes.c_int32, ctypes.c_int32, c_dp, c_i64p, c_i64p]
    lib.yomi_rt_priority_flood.restype = None

    lib.yomi_rt_solve_hydrology.argtypes = [
        c_dp, ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        c_dp, c_dp, c_dp, c_dp, ctypes.c_double, ctypes.c_int32,
        c_u8p, c_dp, c_dp, ctypes.c_int32, c_dp, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_double,
        c_fp, c_fp, c_fp, c_u8p, c_fp, c_fp, c_fp, c_fp, c_fp, c_dp,
    ]
    lib.yomi_rt_solve_hydrology.restype = None

    lib.yomi_rt_solve_hydrology_v2.argtypes = [
        c_dp, ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        c_dp, c_dp, c_dp, c_dp, ctypes.c_double, ctypes.c_int32,
        c_u8p, c_dp, c_dp, ctypes.c_int32, c_dp, ctypes.c_int32,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_double,
        c_fp, c_fp, c_fp, c_u8p, c_fp, c_fp, c_fp, c_fp, c_fp, c_fp, c_fp, c_dp,
    ]
    lib.yomi_rt_solve_hydrology_v2.restype = None

    lib.yomi_rt_build_water_mesh.argtypes = [
        c_fp, c_fp, c_fp, c_fp, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ]
    lib.yomi_rt_build_water_mesh.restype = ctypes.c_void_p

    lib.yomi_rt_biome_run.argtypes = [
        c_dp, ctypes.c_int32, ctypes.c_int32, ctypes.c_int64, ctypes.c_int64, ctypes.c_double, ctypes.c_int64,
        ctypes.c_int32, c_dp, c_dp,
        ctypes.c_int32, c_dp, c_dp, c_dp, c_dp,
        ctypes.c_int32, c_dp, c_dp,
    ]
    lib.yomi_rt_biome_run.restype = None

    lib.yomi_rt_strata_gauss_2d.argtypes = [c_dp, c_dp, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, c_dp]
    lib.yomi_rt_strata_gauss_2d.restype = None
    lib.yomi_rt_strata_gauss_3_2d.argtypes = [c_dp, c_dp, c_dp, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, c_dp, c_dp, c_dp]
    lib.yomi_rt_strata_gauss_3_2d.restype = None
    lib.yomi_rt_strata_max_filter_2d.argtypes = [c_dp, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, c_dp]
    lib.yomi_rt_strata_max_filter_2d.restype = None
    lib.yomi_rt_strata_disk_max_2d.argtypes = [c_dp, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, c_dp]
    lib.yomi_rt_strata_disk_max_2d.restype = None

    lib.yomi_rt_strata_bilerp_2_240.argtypes = [
        c_dp, c_dp, ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, c_dp, c_dp,
    ]
    lib.yomi_rt_strata_bilerp_2_240.restype = None

    lib.yomi_rt_strata_bilerp_6_240.argtypes = [
        c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
    ]
    lib.yomi_rt_strata_bilerp_6_240.restype = None

    lib.yomi_rt_strata_bilerp_geo_5.argtypes = [
        c_dp, c_dp, c_dp, c_dp, c_dp, ctypes.c_int32, c_i64p, c_i64p, c_dp, c_dp,
        ctypes.c_int32, ctypes.c_int32, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
    ]
    lib.yomi_rt_strata_bilerp_geo_5.restype = None

    lib.yomi_rt_strata_promontory_seed_240.argtypes = [c_dp, c_dp, c_dp, ctypes.c_int32, ctypes.c_int32, c_dp]
    lib.yomi_rt_strata_promontory_seed_240.restype = None
    lib.yomi_rt_strata_bilateral_caprock_240.argtypes = [c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, ctypes.c_int32, ctypes.c_int32, c_dp, c_dp]
    lib.yomi_rt_strata_bilateral_caprock_240.restype = None
    lib.yomi_rt_strata_tukey_240.argtypes = [c_dp, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_double]
    lib.yomi_rt_strata_tukey_240.restype = None
    lib.yomi_rt_strata_vof_bridge_240.argtypes = [c_dp, c_dp, c_dp, c_dp, c_dp, ctypes.c_int32, ctypes.c_int32, c_dp, c_dp]
    lib.yomi_rt_strata_vof_bridge_240.restype = None
    lib.yomi_rt_strata_vof_blend_u.argtypes = [c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, c_dp, c_dp]
    lib.yomi_rt_strata_vof_blend_u.restype = None
    lib.yomi_rt_strata_tukey_tabletop.argtypes = [c_dp, c_dp, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_double]
    lib.yomi_rt_strata_tukey_tabletop.restype = None

    lib.yomi_rt_strata_30m_ssprk2.argtypes = [
        c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
        c_dp, c_dp, c_dp, ctypes.c_int32, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_int32,
    ]
    lib.yomi_rt_strata_30m_ssprk2.restype = None

    lib.yomi_rt_strata_75m.argtypes = [
        c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
        c_dp, ctypes.c_int32, ctypes.c_double, ctypes.c_double,
        c_dp, c_dp, c_dp, ctypes.c_int32, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int32, ctypes.c_double, c_fp,
    ]
    lib.yomi_rt_strata_75m.restype = None

    lib.yomi_rt_strata_walk.argtypes = [
        c_dp, c_dp, c_dp, c_dp, c_dp, c_dp,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, c_fp,
    ]
    lib.yomi_rt_strata_walk.restype = None

    lib.yomi_rt_surface_materials.argtypes = [
        c_fp, ctypes.c_int32, ctypes.c_int32, ctypes.c_double,
        c_fp, c_fp, c_fp, c_fp, c_fp, c_fp,
        ctypes.c_double, ctypes.c_int32,
        c_fp, c_fp, c_fp, c_fp, c_fp,
    ]
    lib.yomi_rt_surface_materials.restype = None

    lib.yomi_rt_biome_extras_run.argtypes = [
        c_dp, ctypes.c_int32, ctypes.c_int32, ctypes.c_int64, ctypes.c_int64, ctypes.c_double, ctypes.c_int64,
        ctypes.c_int32, c_dp, ctypes.c_double,
        ctypes.c_int32, c_dp,
        ctypes.c_int32, c_dp,
    ]
    lib.yomi_rt_biome_extras_run.restype = None

    lib.yomi_rt_biome_v3_run.argtypes = [
        c_dp, ctypes.c_int32, ctypes.c_int32, ctypes.c_int64, ctypes.c_int64, ctypes.c_double, ctypes.c_int64,
        ctypes.c_int32, c_dp,
        ctypes.c_int32, c_dp,
        ctypes.c_int32, c_dp,
    ]
    lib.yomi_rt_biome_v3_run.restype = None

    _LIB = lib
    return lib


if __name__ == "__main__":
    t0 = time.perf_counter()
    lib = load_runtime_lib(force_rebuild=True)
    print(f"Compiled & loaded {BUILD_LIB} in {(time.perf_counter() - t0) * 1000:.1f} ms")
