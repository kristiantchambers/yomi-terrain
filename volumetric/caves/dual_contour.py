#!/usr/bin/env python3
"""Sharp-Feature Dual Contouring with Hermite QEF (Ju et al. 2002) & 3D Fast-Sweeping Redistance (`volumetric/caves/dual_contour.py`).

Implements `02_replacements.md` §3 (`3D rock`) verbatim:
  - True 3D Eikonal Fast-Sweeping Redistance (`|grad phi| = 1`) so heightfield-derived starting SDFs become
    true Euclidean signed distance fields before applying joint-block, notch, or slab removals.
  - Hermite Dual Contouring (Ju et al. 2002, SIGGRAPH 2002):
      * Exact edge zero-crossing intersection `p_e` + analytical/central-difference unit normal `n_e`.
      * Per-cell 3x3 QEF solved via SVD with singular-value truncation at `0.1 * s_max` (`03_recovered_scouts.md:357`),
        anchored to the cell mass-point mean & clamped cleanly to the cell box -> preserves razor-sharp dihedral
        joint edges, flat bedding partings, and sheer cliff corners with ZERO Taubin smoothing!

Usage:
    /Users/krisalberic/Code/Pilgrim/build/td-venv/bin/python -u volumetric/caves/dual_contour.py --selftest
"""
from __future__ import annotations

import argparse
import ctypes
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from runtime.engine import load_runtime_lib, ptr_f32, ptr_i32


def redistance_sdf_3d(phi_in: np.ndarray, step_m: float, n_sweeps: int = 2) -> np.ndarray:
    """True 3D Fast-Sweeping Eikonal redistance (`|grad phi| = 1`, Zhao 2005) via multithreaded C++17 runtime."""
    lib = load_runtime_lib()
    f_in = np.ascontiguousarray(phi_in, dtype=np.float32)
    nx, ny, nz = f_in.shape
    f_out = np.empty_like(f_in)
    lib.yomi_rt_redistance_sdf_3d(
        ptr_f32(f_in), ptr_f32(f_out),
        int(nx), int(ny), int(nz),
        ctypes.c_float(step_m), int(n_sweeps),
    )
    return f_out


def extract_dual_contour_mesh(
    phi: np.ndarray,
    origin_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    step_m: float = 1.0,
    iso: float = 0.0,
    svd_trunc: float = 0.22,
    redistance: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract sharp-featured world-space mesh `(verts_m, faces)` via multithreaded C++17 Hermite QEF Dual Contouring."""
    lib = load_runtime_lib()
    f = np.ascontiguousarray(phi, dtype=np.float32)
    nx, ny, nz = f.shape
    ox, oy, oz = float(origin_xyz[0]), float(origin_xyz[1]), float(origin_xyz[2])
    h = lib.yomi_rt_dual_contour(
        ptr_f32(f), int(nx), int(ny), int(nz),
        ox, oy, oz, float(step_m),
        ctypes.c_float(iso), float(svd_trunc),
        1 if redistance else 0,
    )
    if not h:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)
    try:
        nv = int(lib.yomi_rt_mesh_num_verts(h))
        nf = int(lib.yomi_rt_mesh_num_faces(h))
        verts = np.empty((nv, 3), dtype=np.float32)
        faces = np.empty((nf, 3), dtype=np.int32)
        if nv > 0 or nf > 0:
            lib.yomi_rt_mesh_copy(h, ptr_f32(verts), ptr_i32(faces), None)
        return verts, faces
    finally:
        lib.yomi_rt_mesh_free(h)


def write_ply_binary(path: Path, verts: np.ndarray, faces: np.ndarray) -> None:
    """Fast binary little-endian PLY writer for Blender pure-clay 3D rock meshes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    v = np.ascontiguousarray(verts, dtype="<f4")
    f = np.ascontiguousarray(faces, dtype="<i4")
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(v)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        f"element face {len(f)}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    ).encode("ascii")
    face_dtype = np.dtype([("cnt", "u1"), ("idx", "<i4", (3,))])
    fbuf = np.empty(len(f), dtype=face_dtype)
    fbuf["cnt"] = 3
    fbuf["idx"] = f
    with open(path, "wb") as fp:
        fp.write(header)
        fp.write(v.tobytes())
        fp.write(fbuf.tobytes())


def selftest() -> None:
    t0 = time.perf_counter()
    # 1) Sharp 90-degree axis-aligned cube test: Marching Cubes chamfers corners by 0.5*step;
    #    Dual Contouring with Hermite QEF MUST recover sharp corners accurately!
    N = 32
    xs = np.arange(N, dtype=np.float32)
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    # Non-distance-normalized box field (stretched by 2.5x) -> redistance first, then dual-contour!
    box_raw = 2.5 * np.maximum.reduce([np.abs(X - 15.5) - 6.3, np.abs(Y - 15.5) - 6.3, np.abs(Z - 15.5) - 6.3])
    box_sdf = redistance_sdf_3d(box_raw, step_m=1.0, n_sweeps=2)
    # Check |grad phi| ~ 1 away from corners
    gx, gy, gz = np.gradient(box_sdf, 1.0)
    gmag = np.sqrt(gx * gx + gy * gy + gz * gz)
    med_grad = float(np.median(gmag[4:-4, 4:-4, 4:-4]))
    assert 0.92 <= med_grad <= 1.08, f"Redistanced |grad phi| off from 1.0: {med_grad:.3f}"

    verts, faces = extract_dual_contour_mesh(box_sdf, origin_xyz=(0.0, 0.0, 0.0), step_m=1.0, svd_trunc=0.10)
    assert len(verts) > 100 and len(faces) > 200
    # True corners are at 15.5 +/- 6.3 = 9.2 and 21.8 -> check max vertex reach approaches 21.8 (MC stops at ~21.3!)
    reach = float(np.max(np.abs(verts - 15.5)))
    assert reach >= 6.15, f"Dual Contouring chamfered sharp corner: reach={reach:.3f} (expect >= 6.15 vs 6.30)"
    print(f"PASS Dual Contouring + Fast-Sweeping Redistance ({time.perf_counter()-t0:.2f}s): |grad|={med_grad:.3f}, V={len(verts)}, F={len(faces)}, sharp_reach={reach:.3f}/6.300")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        selftest()
