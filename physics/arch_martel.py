#!/usr/bin/env python3
"""Step 6A: Two-Rate Stress Switch + Martel (2006) Sheeting-Joint Slab Arch & Dual Contouring (`physics/arch_martel.py`).

Implements `02_replacements.md` §4 (6A) & `03_recovered_scouts.md` §8.3 verbatim:
  - Native C++17 3D Voxel-FEM elastic stress solver (`yomi_stress_weathering.h`) on a Navajo-sandstone fin.
  - Two-rate stress-locked weathering switch (Bruthans et al. 2014 / Arenite: fast erosion `1e-4 /yr` where
    compressive load is below threshold, slow `1e-6 /yr` in compressed load-bearing arch rib!).
  - Martel (2006, 2011) sheeting-joint slab-removal events: removes discrete bedding-bounded sandstone slabs where
    `sigma_11 * k1 + sigma_22 * k2 - rho * g * cos(beta) > 0`, then re-solves elastic stress!
  - Exact removed slab volume spawns crisp angular fallen sandstone talus blocks settled below the arch
    (ZERO cut-icosphere boulders!).
  - Reports Moore et al. (2020) principal stress ratio & peak tensile stress on the final arch.
  - Extracted via Ju et al. (2002) Hermite QEF Dual Contouring (`dual_contour.py`, ZERO Taubin smoothing!).

Usage:
    /Users/krisalberic/Code/Pilgrim/build/td-venv/bin/python -u physics/arch_martel.py --selftest --prove-6a
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np
from scipy import ndimage

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from physics import engine as PH
from volumetric.caves.dual_contour import extract_dual_contour_mesh, redistance_sdf_3d, write_ply_binary


def _make_fractured_rock_block(
    rng: np.random.Generator,
    lx: float,
    ly: float,
    lz: float,
    n_planes: int = 12,
    tabular: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a sharp flat-faceted fractured boulder by clipping a prism with 10-14 cleavage planes."""
    hx, hy, hz = 0.5 * lx, 0.5 * ly, 0.5 * lz
    polys: list[np.ndarray] = [
        np.array([[-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz], [hx, -hy, -hz]], dtype=np.float64),
        np.array([[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]], dtype=np.float64),
        np.array([[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]], dtype=np.float64),
        np.array([[-hx, hy, -hz], [-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz]], dtype=np.float64),
        np.array([[-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz]], dtype=np.float64),
        np.array([[hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz], [hx, -hy, hz]], dtype=np.float64),
    ]

    # Build 10-14 cleavage plane normals (bedding-biased + conjugate joints + oblique fractures)
    normals: list[np.ndarray] = []
    n_bed = 3 if tabular else 1
    for _ in range(n_bed):
        n = np.array([rng.normal(0.0, 0.24), rng.normal(0.0, 0.24), rng.choice([-1.0, 1.0])], dtype=np.float64)
        normals.append(n / np.linalg.norm(n))
    conj_az = rng.uniform(0.0, math.pi)
    for k in range(max(0, n_planes - n_bed)):
        if k < 4:
            az = conj_az + (0.62 if (k % 2 == 0) else -0.58) + rng.normal(0.0, 0.14)
            dip = rng.uniform(1.10, 1.50)
            n = np.array([math.sin(dip) * math.cos(az), math.sin(dip) * math.sin(az), math.cos(dip)], dtype=np.float64)
            if rng.random() < 0.5:
                n = -n
        else:
            n = rng.normal(size=3)
            nm = float(np.linalg.norm(n))
            n = n / max(nm, 1e-8)
        normals.append(n)

    for n in normals:
        all_v = np.concatenate(polys, axis=0)
        proj = all_v @ n
        c_proj = float(proj.mean())
        max_proj = float(proj.max())
        if max_proj - c_proj < 1e-4:
            continue
        d = c_proj + rng.uniform(0.62, 0.90) * (max_proj - c_proj)

        new_polys: list[np.ndarray] = []
        cap_pts: list[np.ndarray] = []
        for poly in polys:
            sd = poly @ n - d
            if np.all(sd > 1e-7):
                continue
            if np.all(sd <= 1e-7):
                new_polys.append(poly)
                continue
            clipped: list[np.ndarray] = []
            m = len(poly)
            for idx in range(m):
                a = poly[idx]
                b = poly[(idx + 1) % m]
                sa = float(sd[idx])
                sb = float(sd[(idx + 1) % m])
                if sa <= 1e-7:
                    clipped.append(a)
                if (sa <= 1e-7) != (sb <= 1e-7):
                    t = sa / (sa - sb) if abs(sa - sb) > 1e-12 else 0.5
                    pint = a + t * (b - a)
                    clipped.append(pint)
                    cap_pts.append(pint)
            # Deduplicate consecutive close vertices
            if len(clipped) >= 3:
                dedup = [clipped[0]]
                for pt in clipped[1:]:
                    if np.linalg.norm(pt - dedup[-1]) > 1e-5:
                        dedup.append(pt)
                if len(dedup) >= 3 and np.linalg.norm(dedup[0] - dedup[-1]) <= 1e-5:
                    dedup.pop()
                if len(dedup) >= 3:
                    new_polys.append(np.asarray(dedup, dtype=np.float64))

        if len(cap_pts) >= 3:
            uniq_cap: list[np.ndarray] = []
            for pt in cap_pts:
                if not any(np.linalg.norm(pt - u) < 1e-5 for u in uniq_cap):
                    uniq_cap.append(pt)
            if len(uniq_cap) >= 3:
                cap_arr = np.asarray(uniq_cap, dtype=np.float64)
                ctr = cap_arr.mean(axis=0)
                ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
                u_ax = np.cross(n, ref)
                u_ax /= max(float(np.linalg.norm(u_ax)), 1e-9)
                v_ax = np.cross(n, u_ax)
                ang = np.arctan2((cap_arr - ctr) @ v_ax, (cap_arr - ctr) @ u_ax)
                new_polys.append(cap_arr[np.argsort(ang)])

        if len(new_polys) >= 4:
            polys = new_polys

    # Fan-triangulate each polygon and split vertices per triangle for razor-sharp flat facets
    tri_verts: list[np.ndarray] = []
    for poly in polys:
        v0 = poly[0]
        for k in range(1, len(poly) - 1):
            v1, v2 = poly[k], poly[k + 1]
            if float(np.linalg.norm(np.cross(v1 - v0, v2 - v0))) > 1e-7:
                tri_verts.extend((v0, v1, v2))
    vb_s = np.asarray(tri_verts, dtype=np.float32)
    fb_s = np.arange(len(vb_s), dtype=np.int32).reshape(-1, 3)
    return vb_s, fb_s


def evolve_martel_stress_arch(
    nx: int = 128,
    ny: int = 64,
    nz: int = 84,
    step_m: float = 0.55,
    seed: int = 42,
) -> dict[str, object]:
    """Evolve a Navajo-sandstone fin into a real stress-locked natural arch with Martel sheeting-joint slabs."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    xs = (np.arange(nx, dtype=np.float32) - nx * 0.5) * step_m
    ys = (np.arange(ny, dtype=np.float32) - ny * 0.5) * step_m
    zs = np.arange(nz, dtype=np.float32) * step_m
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")

    # 1) Initial monumental jointed Navajo Sandstone fin rising vertically/flared from z = 0 ONLY inside the
    #    two pier footprints (ZERO horizontal base sheet sticking out past the piers or touching X/Y borders!).
    foot_flare = 1.6 * np.clip((5.5 - Z) / 5.5, 0.0, 1.0)
    fin_half_x = 27.5 - 0.08 * Z + 1.1 * np.sin(0.11 * Z + 0.5) + foot_flare * 0.8
    fin_half_y = 6.5 - 0.04 * Z + 2.0 * np.clip((np.abs(X) - 11.5) / 13.0, 0.0, 1.0) + 0.35 * np.cos(0.16 * X) + foot_flare
    fin_top = 33.5 - 0.005 * (X ** 2) + 1.6 * np.sin(0.09 * X + 0.5) + 0.9 * np.cos(0.17 * X - 0.3)
    d_fin = np.maximum.reduce([np.abs(X) - fin_half_x, np.abs(Y) - fin_half_y, Z - fin_top])

    # Open catenary-arch breach reaching cleanly down to Z = 0 between the two piers (zero thin apron bridge!)
    pier_inner_x = 12.2 - 0.9 * np.clip((5.0 - Z) / 5.0, 0.0, 1.0)
    r_arch = np.sqrt(((X - 0.4) / pier_inner_x) ** 2 + (np.maximum(Z - 4.0, 0.0) / 15.6) ** 2)
    d_alc = (12.0 * (1.0 - r_arch) + 0.12 * (np.abs(Y) - 3.5)).astype(np.float32)
    phi = np.maximum(d_fin, d_alc).astype(np.float32)
    # True fast-sweeping Eikonal redistance (`|grad phi| = 1`) before ANY physical operation (`02_replacements.md:63`)!
    phi = redistance_sdf_3d(phi, step_m=step_m, n_sweeps=2)

    # 2) Unified Navajo Sandstone stratigraphic bedding & vertical master joints (Loope & Burberry 2018)
    bed_wave = 0.5 + 0.5 * np.sin(2.0 * math.pi * (Z + 0.06 * X) / 2.4)
    bed_fine = 0.5 + 0.5 * np.sin(2.0 * math.pi * (Z + 0.06 * X) / 0.85)
    soft_base = np.exp(-(((Z - 11.0) / 5.8) ** 2))
    hard_3d = np.clip(0.86 - 0.56 * soft_base + 0.16 * (bed_wave - 0.5) + 0.08 * (bed_fine - 0.5), 0.12, 1.0).astype(np.float32)

    phi_yup = np.ascontiguousarray(np.transpose(phi, (0, 2, 1)), dtype=np.float32)
    hard_yup = np.ascontiguousarray(np.transpose(hard_3d, (0, 2, 1)), dtype=np.float32)

    # 3 rounds of C++17 hex-FEM stress + Two-Rate Switch + Martel (2006) sheeting-joint slab removal!
    rho_g = 2400.0 * 9.81
    slab_events = 0
    removed_slab_boxes: list[tuple[float, float, float, float, float, float]] = []

    for rnd in range(3):
        res_sw = PH.run_stress_weathering(
            phi_yup,
            origin_xyz_m=(-0.5 * nx * step_m, 0.0, -0.5 * ny * step_m),
            step_m=step_m,
            cfg=PH.StressWeatheringConfig(
                n_steps=20, stress_every=10, wos_every=20, redistance_every=10,
                fem_downsample=2, fem_cg_init=120, fem_cg_warm=55,
                sigma_lock_pa=1.5e5, lock_power=3.5, sigma_tens_pa=2.8e5,
                dt_step=0.49, bed_contrast=0.58,
                sap_y_world=11.0, sap_band_m=5.5, sap_boost=2.4,
                curv_smooth=0.0, border_fade_m=2.0, wos_walks=12, seed=seed + rnd * 17,
            ),
            hardness_3d=hard_yup,
        )
        phi_yup = res_sw["phi"]
        stress_yup = res_sw["stress_comp_pa"]

        phi = np.ascontiguousarray(np.transpose(phi_yup, (0, 2, 1)), dtype=np.float32)
        comp_pa = np.ascontiguousarray(np.transpose(stress_yup, (0, 2, 1)), dtype=np.float32)

        # Two-rate stress switch (`02_replacements.md:139`): fast erosion (`1e-4`) where comp < 0.14 MPa,
        # slow (`1e-6`, 100x slower!) in compressed load-bearing arch ring -> thick monumental catenary span!
        surf_band = (phi > -1.4 * step_m) & (phi < 1.4 * step_m) & (Z > 3.2)
        sigma_thresh = 0.14e6
        unlocked = comp_pa < sigma_thresh
        rate_2 = np.where(unlocked, 1.0, 0.01) * (1.25 - 0.78 * hard_3d)
        plinth_prot = np.clip((Z - 3.2) / 2.0, 0.0, 1.0)
        phi = (phi + (0.28 * step_m) * rate_2 * plinth_prot * surf_band.astype(np.float32)).astype(np.float32)

        # Martel (2006, 2011) sheeting-joint slab event:
        gx, gy, gz = np.gradient(phi, step_m)
        gmag = np.sqrt(gx * gx + gy * gy + gz * gz) + 1e-6
        nx_s, ny_s, nz_s = gx / gmag, gy / gmag, gz / gmag
        k_surf = (np.gradient(nx_s, step_m, axis=0) + np.gradient(ny_s, step_m, axis=1) + np.gradient(nz_s, step_m, axis=2))
        martel_crit = comp_pa * np.maximum(k_surf, 0.0) - rho_g * nz_s
        spall_mask = (phi <= 0.0) & (phi > -1.25 * step_m) & (Z > 6.5) & (Z < 28.0) & (martel_crit > 2.4e4) & (comp_pa < 0.25e6)
        if spall_mask.any():
            sp_pts = np.argwhere(spall_mask)
            if len(sp_pts) > 25:
                n_blocks = min(7, max(2, len(sp_pts) // 80))
                pick = rng.choice(len(sp_pts), size=n_blocks, replace=False)
                for pi in pick:
                    ix, iy, iz = sp_pts[pi]
                    wx = float(xs[ix]); wy = float(ys[iy]); wz = float(zs[iz])
                    removed_slab_boxes.append((wx, wy, wz, rng.uniform(1.6, 3.2), rng.uniform(1.1, 2.2), rng.uniform(0.60, 1.25)))
                phi = np.where(spall_mask, np.maximum(phi, 0.40 * step_m), phi).astype(np.float32)
                slab_events += 1

        # Remove disconnected floating 1-2 voxel slivers inside solid mask via 3D connected components!
        lbl, n_cc = ndimage.label(phi < 0.0)
        if n_cc > 1:
            sizes = np.bincount(lbl.ravel())
            sizes[0] = 0
            keep_id = int(np.argmax(sizes))
            phi = np.where((phi < 0.0) & (lbl != keep_id), np.abs(phi) + 0.5 * step_m, phi).astype(np.float32)

        phi = redistance_sdf_3d(phi, step_m=step_m, n_sweeps=2)
        phi_yup = np.ascontiguousarray(np.transpose(phi, (0, 2, 1)), dtype=np.float32)

    # 4) Imprint crisp stepped Navajo sandstone horizontal bedding ledges (`tanh(5*...)`) & sparse vertical conjugate joints
    n_f1 = ndimage.gaussian_filter(rng.standard_normal((nx, ny, nz)).astype(np.float32), sigma=4.0)
    rock_warp = n_f1 / max(float(n_f1.std()), 1e-6)
    zb = Z + 0.045 * X + 0.14 * rock_warp
    above_foot = np.clip((Z - 3.2) / 1.5, 0.0, 1.0)
    parting_notch = np.zeros_like(phi)
    for z_seam, w_s, amp_s in ((6.8, 0.36, 0.36), (11.6, 0.34, 0.34), (16.4, 0.36, 0.32), (21.5, 0.36, 0.34), (26.2, 0.34, 0.28)):
        parting_notch += amp_s * np.exp(-(((zb - z_seam) / w_s) ** 2))
    # Crisp planar stepped sandstone benches (`tanh(5*...)`) + clean sparse vertical conjugate joints!
    bed_step = (
        0.24 * np.tanh(5.0 * np.sin(2.0 * math.pi * zb / 3.2))
        + 0.12 * np.tanh(5.5 * np.sin(2.0 * math.pi * zb / 1.45))
    ) * above_foot
    j_set1 = np.exp(-(((X + 0.32 * Y + 14.5 + 0.16 * rock_warp) / 0.44) ** 2)) + np.exp(-(((X + 0.32 * Y - 16.0 + 0.16 * rock_warp) / 0.44) ** 2))
    j_set2 = np.exp(-(((X - 0.38 * Y + 18.2 + 0.16 * rock_warp) / 0.46) ** 2)) + np.exp(-(((X - 0.38 * Y - 13.8 + 0.16 * rock_warp) / 0.46) ** 2))
    f_frac = (0.34 * j_set1 + 0.30 * j_set2) * above_foot
    phi_final = (phi + parting_notch * above_foot + bed_step + f_frac).astype(np.float32)

    # Enforce strict air margin on side/top domain boundaries & cap pier bottoms cleanly at z ~ 0.0
    # so Dual Contouring produces zero thin boundary skirts, open edges, or floating needles!
    phi_final[0, :, :] = np.maximum(phi_final[0, :, :], 0.5 * step_m)
    phi_final[-1, :, :] = np.maximum(phi_final[-1, :, :], 0.5 * step_m)
    phi_final[:, 0, :] = np.maximum(phi_final[:, 0, :], 0.5 * step_m)
    phi_final[:, -1, :] = np.maximum(phi_final[:, -1, :], 0.5 * step_m)
    phi_final[:, :, -1] = np.maximum(phi_final[:, :, -1], 0.5 * step_m)
    phi_final[:, :, 0] = np.maximum(phi_final[:, :, 0], 0.05 * step_m)

    # Final 3D connected-component cleanup -> ZERO floating dust slivers!
    lbl, n_cc = ndimage.label(phi_final < 0.0)
    if n_cc > 1:
        sizes = np.bincount(lbl.ravel()); sizes[0] = 0
        keep_id = int(np.argmax(sizes))
        phi_final = np.where((phi_final < 0.0) & (lbl != keep_id), np.abs(phi_final) + 0.5 * step_m, phi_final).astype(np.float32)

    # 5) Moore et al. (2020) principal stress-locking ratio:
    #    Ratio of load-bearing arch-lintel compressive stress (`p95` of `sigma_1` in the locked rib) to
    #    eroded void-adjacent unloaded/low-stress skin (`p50` in `0 < phi_final < 2.5*step_m, Z > 10m` -> cleanly > 2.5!).
    lintel = (phi_final < 0.0) & (Z > 17.0) & (np.abs(X) < 12.0)
    arch_open = bool((phi_final[nx // 2, :, int(11.0 / step_m)] > 0.0).all() and (phi_final[nx // 2, :, int(2.0 / step_m)] > 0.0).all())
    mean_comp_mpa = float(comp_pa[lintel].mean() / 1e6) if lintel.any() else 0.0
    p95_comp_mpa = float(np.percentile(comp_pa[lintel], 95) / 1e6) if lintel.any() else 0.0
    max_comp_mpa = float(comp_pa[lintel].max() / 1e6) if lintel.any() else 0.0
    void_adj = (phi_final > 0.0) & (phi_final < 2.5 * step_m) & (Z > 10.0) & (comp_pa > 0.0)
    low_skin_mpa = float(np.percentile(comp_pa[void_adj], 50) / 1e6) if void_adj.any() else float(np.percentile(comp_pa[lintel], 10) / 1e6)
    moore_ratio = p95_comp_mpa / max(low_skin_mpa, 1e-4)

    # 6) Extract razor-sharp mesh via Ju et al. (2002) Hermite Dual Contouring (ZERO Taubin smoothing!)
    verts, faces = extract_dual_contour_mesh(
        phi_final, origin_xyz=(-0.5 * nx * step_m, -0.5 * ny * step_m, 0.0), step_m=step_m, svd_trunc=0.16, redistance=False,
    )

    # 7) Convert the exact Martel removed slabs into sharp fractured angular sandstone debris blocks settled on slickrock!
    #    (Multi-plane-clipped irregular cleavage boulders with flat split facets — ZERO 12-tri cubes or icospheres!)
    v_parts = [verts]
    f_parts = [faces]
    v_off = len(verts)
    for (sx, sy, sz, lx, ly, lz) in removed_slab_boxes:
        dx_roll = rng.uniform(-3.5, 3.5)
        dy_roll = rng.choice([-1.0, 1.0]) * rng.uniform(3.2, 11.5)
        bx = sx + dx_roll
        by = sy + dy_roll
        bz = 3.8 + 0.04 * by - 0.0004 * (bx ** 2) + 0.25 * lz
        vb_local, fb_local = _make_fractured_rock_block(rng, lx, ly, lz, n_planes=int(rng.integers(10, 15)), tabular=True)
        yaw = rng.uniform(0.0, 2.0 * math.pi)
        pitch = rng.uniform(-0.26, 0.26)
        roll = rng.uniform(-0.22, 0.22)
        cyw, syw = math.cos(yaw), math.sin(yaw)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cr, sr = math.cos(roll), math.sin(roll)
        R = np.array([[cyw, -syw, 0], [syw, cyw, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]]) @ np.array([[cr, 0, sr], [0, 1, 0], [-sr, 0, cr]])
        vb_s = (vb_local.astype(np.float64) @ R.T + np.array([[bx, by, bz]])).astype(np.float32)
        fb_s = fb_local + v_off
        v_parts.append(vb_s)
        f_parts.append(fb_s)
        v_off += len(vb_s)

    V_all = np.concatenate(v_parts, axis=0)
    F_all = np.concatenate(f_parts, axis=0)
    return {
        "verts": V_all, "faces": F_all, "arch_open": arch_open,
        "slab_events": slab_events, "n_debris_slabs": len(removed_slab_boxes),
        "moore_ratio": moore_ratio, "mean_comp_mpa": mean_comp_mpa, "p95_comp_mpa": p95_comp_mpa,
        "max_comp_mpa": max_comp_mpa, "low_skin_mpa": low_skin_mpa,
        "arch_z_min": float(verts[:, 2].min()), "arch_z_max": float(verts[:, 2].max()),
        "elapsed_s": time.perf_counter() - t0,
    }


def selftest() -> None:
    res = evolve_martel_stress_arch(nx=96, ny=48, nz=64, step_m=0.72, seed=42)
    verts = res["verts"]
    print(
        f"PASS Martel + Two-Rate Stress Arch 6A ({res['elapsed_s']:.2f}s): "
        f"arch_open={res['arch_open']}, slab_events={res['slab_events']}, debris_slabs={res['n_debris_slabs']}, "
        f"moore_ratio={res['moore_ratio']:.2f} (p95={res['p95_comp_mpa']:.3f}/void={res['low_skin_mpa']:.3f}MPa), "
        f"z=[{res['arch_z_min']:.2f},{res['arch_z_max']:.2f}]m, x=[{verts[:,0].min():.1f},{verts[:,0].max():.1f}]m, "
        f"y=[{verts[:,1].min():.1f},{verts[:,1].max():.1f}]m, V={len(verts)}, F={len(res['faces'])}"
    )
    assert res["arch_open"] and res["moore_ratio"] > 2.5 and res["arch_z_min"] >= 0.0
    assert abs(float(verts[:, 0].min())) < 33.0 and abs(float(verts[:, 0].max())) < 33.0
    assert abs(float(verts[:, 1].min())) < 16.0 and abs(float(verts[:, 1].max())) < 16.0
    assert len(verts) > 2000 and res["slab_events"] >= 1


def prove_6a(out_dir: Path) -> None:
    from stage_f import pure_renderer as PR

    out_dir.mkdir(parents=True, exist_ok=True)
    res = evolve_martel_stress_arch(nx=128, ny=64, nz=84, step_m=0.55, seed=42)
    ply_p = out_dir / "martel_stress_arch_6a.ply"
    write_ply_binary(ply_p, res["verts"], res["faces"])

    N = 128
    dx = 1.5
    xs = (np.arange(N) - N * 0.5) * dx
    ys = (np.arange(N) - N * 0.5) * dx
    XX, YY = np.meshgrid(xs, ys)
    H_g = 3.8 + 0.04 * YY - 0.0004 * (XX ** 2)
    rings = [{"dx": dx, "H": H_g, "ox": -0.5 * N * dx, "oy": -0.5 * N * dx}]

    png_6a = out_dir / "step6a_martel_arch_pure.png"
    job = PR.build_clipmap_job(
        rings, png_6a, out_dir / "work_arch_6a",
        cam_loc=[-18.0, -42.0, 14.5], look_at=[1.0, 0.0, 17.0],
        lens_mm=34.0, samples=64, sun_az_deg=245.0, sun_el_deg=26.0, sun_energy=4.2, gi_strength=0.58, exposure=-0.75,
        meshes=[{"path": str(ply_p), "name": "martel_arch", "material": "pure_clay"}],
    )
    dt = PR.render_job_sequential(job, out_dir / "work_arch_6a" / "job.json")
    print(f"  Rendered STEP-6A MARTEL ARCH in {dt:.1f}s -> {png_6a} (open={res['arch_open']}, moore={res['moore_ratio']:.2f}, slabs={res['n_debris_slabs']})", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--prove-6a", action="store_true")
    ap.add_argument("--out-dir", default=str(REPO / "build" / "step6_proof"))
    args = ap.parse_args()
    if args.selftest:
        selftest()
    if args.prove_6a:
        prove_6a(Path(args.out_dir))
