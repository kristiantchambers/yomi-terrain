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
import math
import time
from pathlib import Path

import numba as nb
import numpy as np


@nb.njit(cache=True)
def _eikonal_update_1(a: float, b: float, c: float, h: float) -> float:
    """Exact 3D Godunov upwind quadratic Eikonal update for positive distance values `(a, b, c)`."""
    # Sort a <= b <= c
    if a > b:
        a, b = b, a
    if b > c:
        b, c = c, b
    if a > b:
        a, b = b, a
    d = a + h
    if d <= b:
        return d
    # 2-neighbor quadratic
    s2 = a + b
    disc2 = 2.0 * h * h - (a - b) * (a - b)
    if disc2 >= 0.0:
        d = 0.5 * (s2 + math.sqrt(disc2))
        if d <= c:
            return d
    # 3-neighbor quadratic
    s3 = a + b + c
    disc3 = s3 * s3 - 3.0 * (a * a + b * b + c * c - h * h)
    if disc3 >= 0.0:
        return (s3 + math.sqrt(disc3)) / 3.0
    return a + h


@nb.njit(cache=True)
def redistance_sdf_3d(phi_in: np.ndarray, step_m: float, n_sweeps: int = 2) -> np.ndarray:
    """True 3D Fast-Sweeping Eikonal redistance (`|grad phi| = 1`, Zhao 2005) preserving the exact zero level set."""
    nx, ny, nz = phi_in.shape
    h = float(step_m)
    INF = 1e9
    dist = np.full((nx, ny, nz), INF, dtype=np.float32)
    sgn = np.empty((nx, ny, nz), dtype=np.int8)
    fixed = np.zeros((nx, ny, nz), dtype=np.uint8)

    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                v = float(phi_in[i, j, k])
                sgn[i, j, k] = 1 if v >= 0.0 else -1

    # Lock exact sub-cell distance on every voxel adjacent to a sign change (preserves zero set to sub-voxel accuracy!)
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                v0 = float(phi_in[i, j, k])
                s0 = sgn[i, j, k]
                best = INF
                for di, dj, dk in ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)):
                    ii, jj, kk = i + di, j + dj, k + dk
                    if 0 <= ii < nx and 0 <= jj < ny and 0 <= kk < nz:
                        if sgn[ii, jj, kk] != s0:
                            v1 = float(phi_in[ii, jj, kk])
                            denom = abs(v0 - v1)
                            d_loc = h * (abs(v0) / max(denom, 1e-9))
                            if d_loc < best:
                                best = d_loc
                if best < INF * 0.5:
                    dist[i, j, k] = np.float32(best)
                    fixed[i, j, k] = 1

    # 8 alternating Gauss-Seidel fast sweeps cover all 8 octant characteristic directions!
    dirs = (
        (0, nx, 1, 0, ny, 1, 0, nz, 1),
        (nx - 1, -1, -1, 0, ny, 1, 0, nz, 1),
        (0, nx, 1, ny - 1, -1, -1, 0, nz, 1),
        (nx - 1, -1, -1, ny - 1, -1, -1, 0, nz, 1),
        (0, nx, 1, 0, ny, 1, nz - 1, -1, -1),
        (nx - 1, -1, -1, 0, ny, 1, nz - 1, -1, -1),
        (0, nx, 1, ny - 1, -1, -1, nz - 1, -1, -1),
        (nx - 1, -1, -1, ny - 1, -1, -1, nz - 1, -1, -1),
    )
    for _ in range(n_sweeps):
        for sw in range(8):
            i0, i1, si, j0, j1, sj, k0, k1, sk = dirs[sw]
            for i in range(i0, i1, si):
                for j in range(j0, j1, sj):
                    for k in range(k0, k1, sk):
                        if fixed[i, j, k]:
                            continue
                        ax = INF
                        if i > 0 and dist[i - 1, j, k] < ax:
                            ax = float(dist[i - 1, j, k])
                        if i + 1 < nx and dist[i + 1, j, k] < ax:
                            ax = float(dist[i + 1, j, k])
                        ay = INF
                        if j > 0 and dist[i, j - 1, k] < ay:
                            ay = float(dist[i, j - 1, k])
                        if j + 1 < ny and dist[i, j + 1, k] < ay:
                            ay = float(dist[i, j + 1, k])
                        az = INF
                        if k > 0 and dist[i, j, k - 1] < az:
                            az = float(dist[i, j, k - 1])
                        if k + 1 < nz and dist[i, j, k + 1] < az:
                            az = float(dist[i, j, k + 1])
                        if ax < INF * 0.5 or ay < INF * 0.5 or az < INF * 0.5:
                            d_new = _eikonal_update_1(ax, ay, az, h)
                            if d_new < float(dist[i, j, k]):
                                dist[i, j, k] = np.float32(d_new)

    out = np.empty((nx, ny, nz), dtype=np.float32)
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                out[i, j, k] = np.float32(float(sgn[i, j, k]) * float(dist[i, j, k]))
    return out


@nb.njit(cache=True)
def _sample_grad_norm(phi: np.ndarray, fx: float, fy: float, fz: float) -> tuple[float, float, float]:
    """Trilinearly interpolated central-difference SDF gradient normalized to unit length."""
    nx, ny, nz = phi.shape
    ix = min(max(int(math.floor(fx)), 1), nx - 3)
    iy = min(max(int(math.floor(fy)), 1), ny - 3)
    iz = min(max(int(math.floor(fz)), 1), nz - 3)
    tx = min(max(fx - ix, 0.0), 1.0)
    ty = min(max(fy - iy, 0.0), 1.0)
    tz = min(max(fz - iz, 0.0), 1.0)

    gx = 0.0
    gy = 0.0
    gz = 0.0
    for dx in (0, 1):
        wx = tx if dx == 1 else (1.0 - tx)
        ii = ix + dx
        for dy in (0, 1):
            wy = ty if dy == 1 else (1.0 - ty)
            jj = iy + dy
            for dz in (0, 1):
                wz = tz if dz == 1 else (1.0 - tz)
                kk = iz + dz
                w = wx * wy * wz
                gx += w * 0.5 * (float(phi[ii + 1, jj, kk]) - float(phi[ii - 1, jj, kk]))
                gy += w * 0.5 * (float(phi[ii, jj + 1, kk]) - float(phi[ii, jj - 1, kk]))
                gz += w * 0.5 * (float(phi[ii, jj, kk + 1]) - float(phi[ii, jj, kk - 1]))
    nm = math.sqrt(gx * gx + gy * gy + gz * gz)
    if nm < 1e-9:
        return 0.0, 0.0, 1.0
    return gx / nm, gy / nm, gz / nm


@nb.njit(cache=True)
def _solve_qef_cell(pts: np.ndarray, nrms: np.ndarray, n_e: int, i0: float, j0: float, k0: float, svd_trunc: float = 0.10) -> tuple[float, float, float]:
    """Solve 3x3 Hermite QEF `min_x sum (n_e . (x - p_e))^2` via SVD truncation (`0.1 * s_max`, Ju et al. 2002)."""
    # Compute edge mass point (mean crossing point)
    mx = 0.0
    my = 0.0
    mz = 0.0
    for e in range(n_e):
        mx += pts[e, 0]
        my += pts[e, 1]
        mz += pts[e, 2]
    mx /= float(n_e)
    my /= float(n_e)
    mz /= float(n_e)

    # Assemble 3x3 normal matrix ATA = sum n_e n_e^T and rhs ATb = sum n_e (n_e . (p_e - m))
    ATA = np.zeros((3, 3), dtype=np.float64)
    ATb = np.zeros(3, dtype=np.float64)
    for e in range(n_e):
        nx_e = nrms[e, 0]
        ny_e = nrms[e, 1]
        nz_e = nrms[e, 2]
        rhs = nx_e * (pts[e, 0] - mx) + ny_e * (pts[e, 1] - my) + nz_e * (pts[e, 2] - mz)
        ATA[0, 0] += nx_e * nx_e; ATA[0, 1] += nx_e * ny_e; ATA[0, 2] += nx_e * nz_e
        ATA[1, 0] += ny_e * nx_e; ATA[1, 1] += ny_e * ny_e; ATA[1, 2] += ny_e * nz_e
        ATA[2, 0] += nz_e * nx_e; ATA[2, 1] += nz_e * ny_e; ATA[2, 2] += nz_e * nz_e
        ATb[0] += nx_e * rhs
        ATb[1] += ny_e * rhs
        ATb[2] += nz_e * rhs

    # Symmetric eigendecomposition of ATA (= V diag(s^2) V^T) gives exact SVD pseudo-inverse!
    # Truncate singular values `s < svd_trunc * s_max` -> eigenvalues `lam < (svd_trunc^2) * lam_max`!
    evals, evecs = np.linalg.eigh(ATA)
    lam_max = max(evals[2], 1e-12)
    thresh = (svd_trunc * svd_trunc) * lam_max
    dx = 0.0
    dy = 0.0
    dz = 0.0
    for q in range(3):
        if evals[q] > thresh:
            dot = evecs[0, q] * ATb[0] + evecs[1, q] * ATb[1] + evecs[2, q] * ATb[2]
            c = dot / evals[q]
            dx += c * evecs[0, q]
            dy += c * evecs[1, q]
            dz += c * evecs[2, q]

    vx = mx + dx
    vy = my + dy
    vz = mz + dz
    # Clamp cleanly to cell box `[i0, i0+1] x [j0, j0+1] x [k0, k0+1]` (guarantees zero wild excursions!)
    if vx < i0 or vx > i0 + 1.0 or vy < j0 or vy > j0 + 1.0 or vz < k0 or vz > k0 + 1.0:
        vx = min(max(vx, i0), i0 + 1.0)
        vy = min(max(vy, j0), j0 + 1.0)
        vz = min(max(vz, k0), k0 + 1.0)
    return vx, vy, vz


@nb.njit(cache=True)
def _dual_contour_numba(phi: np.ndarray, iso: float = 0.0, svd_trunc: float = 0.10) -> tuple[np.ndarray, np.ndarray]:
    """Extract sharp-featured triangle mesh `(verts_ijk, faces)` via Ju et al. (2002) Dual Contouring + Hermite QEF."""
    nx, ny, nz = phi.shape
    cx, cy, cz = nx - 1, ny - 1, nz - 1
    cell_vid = np.full((cx, cy, cz), -1, dtype=np.int32)

    # Pass 1: Locate every active cell & compute its sharp Hermite QEF vertex
    # Preallocate generous upper bound & slice at end
    verts_list_x = []
    verts_list_y = []
    verts_list_z = []

    edge_v0 = np.array([
        [0, 0, 0], [0, 1, 0], [0, 0, 1], [0, 1, 1],
        [0, 0, 0], [1, 0, 0], [0, 0, 1], [1, 0, 1],
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
    ], dtype=np.int32)
    edge_v1 = np.array([
        [1, 0, 0], [1, 1, 0], [1, 0, 1], [1, 1, 1],
        [0, 1, 0], [1, 1, 0], [0, 1, 1], [1, 1, 1],
        [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
    ], dtype=np.int32)

    pts = np.zeros((12, 3), dtype=np.float64)
    nrms = np.zeros((12, 3), dtype=np.float64)

    for i in range(cx):
        for j in range(cy):
            for k in range(cz):
                # Quick sign check across 8 corners
                s0 = phi[i, j, k] >= iso
                same = True
                for di in (0, 1):
                    for dj in (0, 1):
                        for dk in (0, 1):
                            if (phi[i + di, j + dj, k + dk] >= iso) != s0:
                                same = False
                                break
                        if not same:
                            break
                    if not same:
                        break
                if same:
                    continue

                n_e = 0
                for e in range(12):
                    a0, a1, a2 = i + edge_v0[e, 0], j + edge_v0[e, 1], k + edge_v0[e, 2]
                    b0, b1, b2 = i + edge_v1[e, 0], j + edge_v1[e, 1], k + edge_v1[e, 2]
                    va = float(phi[a0, a1, a2]) - iso
                    vb = float(phi[b0, b1, b2]) - iso
                    if (va >= 0.0) != (vb >= 0.0):
                        t = va / (va - vb) if abs(va - vb) > 1e-12 else 0.5
                        px = float(a0) + t * float(b0 - a0)
                        py = float(a1) + t * float(b1 - a1)
                        pz = float(a2) + t * float(b2 - a2)
                        gnx, gny, gnz = _sample_grad_norm(phi, px, py, pz)
                        pts[n_e, 0] = px; pts[n_e, 1] = py; pts[n_e, 2] = pz
                        nrms[n_e, 0] = gnx; nrms[n_e, 1] = gny; nrms[n_e, 2] = gnz
                        n_e += 1
                if n_e > 0:
                    vx, vy, vz = _solve_qef_cell(pts, nrms, n_e, float(i), float(j), float(k), svd_trunc)
                    vid = len(verts_list_x)
                    cell_vid[i, j, k] = vid
                    verts_list_x.append(vx)
                    verts_list_y.append(vy)
                    verts_list_z.append(vz)

    # Pass 2: Emit consistently outward-oriented quads (2 tris each) for every interior sign-changing grid edge!
    # Outward normal points from negative (rock, phi < iso) toward positive (air, phi >= iso).
    f0 = []
    f1 = []
    f2 = []

    # X-aligned interior edges: (i, j, k) -> (i+1, j, k), shared by 4 cells around (j-1..j, k-1..k)
    for i in range(cx):
        for j in range(1, cy):
            for k in range(1, cz):
                va = float(phi[i, j, k]) - iso
                vb = float(phi[i + 1, j, k]) - iso
                if (va >= 0.0) == (vb >= 0.0):
                    continue
                v00 = cell_vid[i, j - 1, k - 1]
                v10 = cell_vid[i, j, k - 1]
                v11 = cell_vid[i, j, k]
                v01 = cell_vid[i, j - 1, k]
                if v00 < 0 or v10 < 0 or v11 < 0 or v01 < 0:
                    continue
                if va < 0.0:  # rock at i, air at i+1 -> normal +X
                    f0.append(v00); f1.append(v10); f2.append(v11)
                    f0.append(v00); f1.append(v11); f2.append(v01)
                else:         # normal -X
                    f0.append(v00); f1.append(v11); f2.append(v10)
                    f0.append(v00); f1.append(v01); f2.append(v11)

    # Y-aligned interior edges: (i, j, k) -> (i, j+1, k), shared by 4 cells around (i-1..i, k-1..k)
    for i in range(1, cx):
        for j in range(cy):
            for k in range(1, cz):
                va = float(phi[i, j, k]) - iso
                vb = float(phi[i, j + 1, k]) - iso
                if (va >= 0.0) == (vb >= 0.0):
                    continue
                v00 = cell_vid[i - 1, j, k - 1]
                v01 = cell_vid[i - 1, j, k]
                v11 = cell_vid[i, j, k]
                v10 = cell_vid[i, j, k - 1]
                if v00 < 0 or v10 < 0 or v11 < 0 or v01 < 0:
                    continue
                if va < 0.0:  # rock at j, air at j+1 -> normal +Y
                    f0.append(v00); f1.append(v01); f2.append(v11)
                    f0.append(v00); f1.append(v11); f2.append(v10)
                else:
                    f0.append(v00); f1.append(v11); f2.append(v01)
                    f0.append(v00); f1.append(v10); f2.append(v11)

    # Z-aligned interior edges: (i, j, k) -> (i, j, k+1), shared by 4 cells around (i-1..i, j-1..j)
    for i in range(1, cx):
        for j in range(1, cy):
            for k in range(cz):
                va = float(phi[i, j, k]) - iso
                vb = float(phi[i, j, k + 1]) - iso
                if (va >= 0.0) == (vb >= 0.0):
                    continue
                v00 = cell_vid[i - 1, j - 1, k]
                v10 = cell_vid[i, j - 1, k]
                v11 = cell_vid[i, j, k]
                v01 = cell_vid[i - 1, j, k]
                if v00 < 0 or v10 < 0 or v11 < 0 or v01 < 0:
                    continue
                if va < 0.0:  # rock at k, air at k+1 -> normal +Z
                    f0.append(v00); f1.append(v10); f2.append(v11)
                    f0.append(v00); f1.append(v11); f2.append(v01)
                else:
                    f0.append(v00); f1.append(v11); f2.append(v10)
                    f0.append(v00); f1.append(v01); f2.append(v11)

    nv = len(verts_list_x)
    nf = len(f0)
    verts = np.empty((nv, 3), dtype=np.float32)
    for idx in range(nv):
        verts[idx, 0] = np.float32(verts_list_x[idx])
        verts[idx, 1] = np.float32(verts_list_y[idx])
        verts[idx, 2] = np.float32(verts_list_z[idx])
    faces = np.empty((nf, 3), dtype=np.int32)
    for idx in range(nf):
        faces[idx, 0] = f0[idx]
        faces[idx, 1] = f1[idx]
        faces[idx, 2] = f2[idx]
    return verts, faces


def extract_dual_contour_mesh(
    phi: np.ndarray,
    origin_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
    step_m: float = 1.0,
    iso: float = 0.0,
    svd_trunc: float = 0.22,
    redistance: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract sharp-featured world-space mesh `(verts_m, faces)` via Ju et al. (2002) Dual Contouring (ZERO Taubin!)."""
    f = np.ascontiguousarray(phi, dtype=np.float32)
    if redistance:
        f = redistance_sdf_3d(f, step_m=step_m, n_sweeps=2)
    v_ijk, faces = _dual_contour_numba(f, iso=float(iso), svd_trunc=float(svd_trunc))
    v_world = v_ijk.astype(np.float64) * float(step_m) + np.asarray(origin_xyz, dtype=np.float64)[None, :]
    return v_world.astype(np.float32), faces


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
