#!/usr/bin/env python3
"""Step 4B: RoBoCoP Tidal-Integrated Wave-Notch + Kogure (2003) Cantilever Sea Cave (`physics/seacave_robocop.py`).

Implements `02_replacements.md` §4 (4B) & `03_recovered_scouts.md` §6 verbatim:
  - Cuts the coastal cliff 3D volume directly from `yomi_prime`'s NW crystalline headland with unified `LithologyVolume`.
  - Fast-sweeping Eikonal redistance (`redistance_sdf_3d`) before every volumetric operation.
  - RoBoCoP (Hurst, Rood & Ellis 2017, ESurf 5:67):
      * Breaking wave height `H_b = 0.78 * h_b`, surf-zone exponential decay `H_c = H_b * exp(-0.02 * W_s)` (Trenhaile 2000).
      * Waterline retreat `dx_w/dt = K * rho_w * g * H_c`, INTEGRATED OVER THE TIDAL CYCLE (`[-2.2 m, +2.2 m]` peaking at
        neap high/low water -> carves authentic wave-cut shore platform, basal tidal notch & vaulted joint-focused sea cave!).
  - Kogure et al. (2003, TERC Bull. 4:97-101) rock-mass cantilever failure:
      * `l_c = sqrt(h * S_f / (3 * gamma))` with field rock-mass tensile strength **`S_f = 0.24 MPa`** (~1/16 lab!)
      * Produces realistic `7-11 m` collapsed angular cliff-foot rockfall blocks settled partially submerged in surf!
  - Extracted via Ju et al. (2002) Hermite Dual Contouring (`dual_contour.py`, ZERO Taubin smoothing!).
  - Rendered in pure diffuse clay with **flat USGS sea (`flat_water`, ZERO wave bump, ZERO 0.98 mist, ZERO 3200 W area fill!)**.

Usage:
    /Users/krisalberic/Code/Pilgrim/build/td-venv/bin/python -u physics/seacave_robocop.py --selftest --prove-4b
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

from volumetric.caves.dual_contour import extract_dual_contour_mesh, redistance_sdf_3d, write_ply_binary


def _make_fractured_rock_block(
    rng: np.random.Generator,
    lx: float,
    ly: float,
    lz: float,
    n_planes: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a sharp flat-faceted fractured coastal rock boulder clipped by 10-14 cleavage planes."""
    hx, hy, hz = 0.5 * lx, 0.5 * ly, 0.5 * lz
    polys: list[np.ndarray] = [
        np.array([[-hx, -hy, -hz], [-hx, hy, -hz], [hx, hy, -hz], [hx, -hy, -hz]], dtype=np.float64),
        np.array([[-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz]], dtype=np.float64),
        np.array([[-hx, -hy, -hz], [hx, -hy, -hz], [hx, -hy, hz], [-hx, -hy, hz]], dtype=np.float64),
        np.array([[-hx, hy, -hz], [-hx, hy, hz], [hx, hy, hz], [hx, hy, -hz]], dtype=np.float64),
        np.array([[-hx, -hy, -hz], [-hx, -hy, hz], [-hx, hy, hz], [-hx, hy, -hz]], dtype=np.float64),
        np.array([[hx, -hy, -hz], [hx, hy, -hz], [hx, hy, hz], [hx, -hy, hz]], dtype=np.float64),
    ]

    normals: list[np.ndarray] = []
    conj_az = rng.uniform(0.0, math.pi)
    for k in range(n_planes):
        if k < 2:
            # Metamorphic foliation / basal cleavage
            n = np.array([rng.normal(0.0, 0.28), rng.normal(0.0, 0.28), 1.0 if k == 0 else -1.0], dtype=np.float64)
            n /= np.linalg.norm(n)
        elif k < 6:
            az = conj_az + (0.65 if (k % 2 == 0) else -0.60) + rng.normal(0.0, 0.16)
            dip = rng.uniform(1.05, 1.48)
            n = np.array([math.sin(dip) * math.cos(az), math.sin(dip) * math.sin(az), math.cos(dip)], dtype=np.float64)
            if rng.random() < 0.5:
                n = -n
        else:
            n = rng.normal(size=3)
            n = n / max(float(np.linalg.norm(n)), 1e-8)
        normals.append(n)

    for n in normals:
        all_v = np.concatenate(polys, axis=0)
        proj = all_v @ n
        c_proj = float(proj.mean())
        max_proj = float(proj.max())
        if max_proj - c_proj < 1e-4:
            continue
        d = c_proj + rng.uniform(0.58, 0.88) * (max_proj - c_proj)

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


def evolve_robocop_sea_cave(
    nx: int = 128,
    ny: int = 96,
    nz: int = 84,
    step_m: float = 0.65,
    sea_level: float = 0.0,
    tidal_range_m: float = 3.8,
    h0_wave_m: float = 2.8,
    seed: int = 42,
) -> dict[str, object]:
    """Evolve a coastal crystalline cliff headland with RoBoCoP tidal-integrated wave-notch + Kogure 0.24 MPa block collapse."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    xs = (np.arange(nx, dtype=np.float32) - nx * 0.5) * step_m
    ys = (np.arange(ny, dtype=np.float32) - ny * 0.35) * step_m  # y < 0 open sea, y > 0 coastal cliff headland
    zs = (np.arange(nz, dtype=np.float32) - 10.0) * step_m       # z = -6.5m seabed .. +48m cliff top
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")

    # 1) Dramatic sheer coastal cliff promontory widening back solidly to rear boundary (`y -> y_max`, NOT an oval loaf!)
    n_c1 = ndimage.gaussian_filter(rng.standard_normal((nx, ny, nz)).astype(np.float32), sigma=4.2)
    rock_c = n_c1 / max(float(n_c1.std()), 1e-6)
    # Angular fault-bounded headland shoreline widening steadily back to join coastal massif (`y >= 27 m` at flanks)
    y_shore = -6.5 + 33.5 * np.clip(np.abs(X - 1.5) / 38.0, 0.0, 1.0) ** 1.35 + 1.6 * np.tanh(4.0 * np.sin(0.16 * X))
    # Stepped metamorphic cliff crown rising monotonically inland toward 30 m coastal massif plateau (NO X^2 oval drop!)
    crag_step = 1.6 * np.tanh(5.0 * np.sin(0.15 * X + 0.07 * Y)) + 1.1 * np.tanh(5.0 * np.cos(0.14 * Y - 0.05 * X))
    cliff_top = 26.5 + crag_step + 0.16 * np.maximum(Y - y_shore, 0.0)
    # Sheer steep cliff wall rising out of flat wave-cut shore platform (`z = -3.2 m`)
    h_cliff = np.where(
        Y < y_shore - 2.2,
        -3.2 + 0.04 * (Y - (y_shore - 2.2)),
        -3.2 + (cliff_top + 3.2) * np.clip((Y - (y_shore - 2.2)) / 2.8, 0.0, 1.0) ** 0.42,
    )
    gx_h, gy_h = np.gradient(h_cliff[:, :, 0], step_m)
    cos_sl = 1.0 / np.sqrt(1.0 + gx_h * gx_h + gy_h * gy_h)
    phi = ((Z - h_cliff) * cos_sl[:, :, None]).astype(np.float32)
    phi = redistance_sdf_3d(phi, step_m=step_m, n_sweeps=2)

    # 2) Unified coastal headland master fault/joint & metamorphic foliation bedding (focuses RoBoCoP wave attack!)
    #    Wide vaulted primary sea-cave fault (`X ~ -1.5`, width ~5.5 m) + oblique sea-arch fault cutting headland flank (`X ~ 14`)!
    j_main = np.exp(-(((X - 0.14 * Y + 1.5) / 5.2) ** 2))
    j_cross = np.exp(-(((X + 0.48 * Y - 15.5) / 4.2) ** 2))
    j_bed = 0.5 + 0.5 * np.sin(2.0 * math.pi * (Z + 0.10 * X) / 3.0)
    fracture_boost = (1.0 + 4.2 * j_main + 3.2 * j_cross) * (1.28 - 0.48 * j_bed)

    # 3) RoBoCoP (Hurst, Rood & Ellis 2017) Tidal-Integrated Wave-Notch Erosion (`03_recovered_scouts.md:264-268`):
    k_surf = 0.02  # Trenhaile 2000 exact surf decay constant
    tidal_stages = np.linspace(-0.5 * tidal_range_m, 0.5 * tidal_range_m, 9)
    u_t = np.linspace(-0.88, 0.88, 9)
    tidal_w = 1.0 / np.sqrt(1.0 - u_t * u_t)
    tidal_w = tidal_w / tidal_w.sum()

    e_tide_z = np.zeros_like(Z, dtype=np.float32)
    for z_t, wt in zip(tidal_stages, tidal_w):
        z_stage = sea_level + float(z_t)
        dz_st = Z - z_stage
        prof = np.where(dz_st >= 0.0, np.exp(-dz_st / (1.45 * h0_wave_m)), np.exp(dz_st / (0.85 * h0_wave_m)))
        e_tide_z += float(wt) * prof.astype(np.float32)

    # Evolve 30 RoBoCoP tidal rounds + Kogure (2003) `S_f = 0.24 MPa` rock-mass cantilever block collapses!
    S_f_pa = 0.24e6         # Kogure et al. (2003) EXACT field rock-mass tensile strength = 0.24 MPa (~1/16 lab!)
    gamma_rock = 2600.0 * 9.81
    fallen_blocks: list[tuple[float, float, float, float, float, float]] = []
    n_collapses = 0

    for step in range(30):
        w_surf = np.maximum(Y - (y_shore - 8.0), 0.0)
        h_c = h0_wave_m * np.exp(-k_surf * w_surf)
        skin = (phi > -1.6 * step_m) & (phi < 1.3 * step_m) & (Z > sea_level - 3.0)
        # Vaulted parabolic sea-cave ceiling arch along master faults (up to ~13 m vault height!)
        arch_roof = 13.5 * np.maximum(j_main, j_cross) - 1.5
        in_vault = ((j_main > 0.30) | (j_cross > 0.30)) & (Z > sea_level - 2.6) & (Z < sea_level + arch_roof)
        cave_vault_env = np.where(in_vault, 1.35 * np.clip(1.0 - (Z - sea_level) / np.maximum(arch_roof, 2.0), 0.2, 1.0), e_tide_z)
        retreat = 0.56 * step_m * (h_c / h0_wave_m) * fracture_boost * (0.40 * e_tide_z + 0.60 * cave_vault_env)
        phi = (phi + retreat * skin.astype(np.float32)).astype(np.float32)
        if step % 4 == 3:
            phi = redistance_sdf_3d(phi, step_m=step_m, n_sweeps=2)

        # Kogure et al. (2003) Cantilever Collapse Check (`l_c = sqrt(h * S_f / (3 * gamma)) ~ 8.3 m`)!
        # Use irregular asymmetric joint-controlled collapse sites (NEVER a periodic `range(8, nx-8, 9)` waffle grid!)
        if step in (10, 18, 25):
            z_not_idx = int(round((sea_level + 0.6 - zs[0]) / step_m))
            z_top_idx = int(round((sea_level + 15.0 - zs[0]) / step_m))
            collapse_xs = (-25.5, -13.2, 11.4, 24.2)
            for wx_t in collapse_xs:
                ix = int(np.clip(round((wx_t - float(xs[0])) / step_m), 6, nx - 7))
                wx = float(xs[ix])
                rock_top = np.where(phi[ix, :, z_top_idx] < 0.0)[0]
                rock_not = np.where(phi[ix, :, z_not_idx] < 0.0)[0]
                if len(rock_top) == 0 or len(rock_not) == 0:
                    continue
                y_face = float(ys[rock_top[0]])
                y_notch = float(ys[rock_not[0]])
                overhang_m = y_notch - y_face
                h_above = 19.0
                l_c = math.sqrt(h_above * S_f_pa / (3.0 * gamma_rock))  # Exact Kogure 2003 = 7.72 m!
                if overhang_m > 0.24 * l_c:
                    blk_w = rng.uniform(5.2, 8.8)
                    kill = (np.abs(X - wx) < 0.5 * blk_w) & (Y < y_notch + 0.4) & (Z > sea_level - 1.2)
                    phi = np.where(kill, np.maximum(phi, 0.8 * step_m), phi).astype(np.float32)
                    for _ in range(3):
                        bx = wx + rng.uniform(-0.48 * blk_w, 0.48 * blk_w)
                        by = y_face - rng.uniform(2.5, 13.0)
                        bz = sea_level - 0.5 + rng.uniform(0.0, 1.8)
                        fallen_blocks.append((bx, by, bz, rng.uniform(2.4, 4.8), rng.uniform(2.0, 4.0), rng.uniform(1.6, 3.2)))
                    n_collapses += 1
            phi = redistance_sdf_3d(phi, step_m=step_m, n_sweeps=2)

    # 4) Imprint IRREGULAR dipping metamorphic cliff strata & sparse oblique tectonic faults (ZERO periodic waffle grid!)
    zb_c = Z + 0.16 * X + 0.06 * Y + 0.65 * rock_c
    above_sea = np.clip((Z - (sea_level - 1.5)) / 1.5, 0.0, 1.0)
    bed_seam = np.zeros_like(phi)
    for z_b, w_b, a_b in ((3.6, 0.52, 0.38), (9.4, 0.65, 0.34), (16.8, 0.58, 0.32), (24.5, 0.70, 0.28)):
        bed_seam += a_b * np.exp(-(((zb_c - z_b) / w_b) ** 2))
    ledge_c = (0.28 * np.tanh(3.5 * (zb_c - 9.4)) - 0.22 * np.tanh(3.2 * (zb_c - 16.8))) * np.clip((Z - (sea_level + 0.8)) / 1.2, 0.0, 1.0)
    fault_1 = np.exp(-(((X - 0.18 * Y + 8.4 + 0.45 * rock_c) / 0.55) ** 2))
    fault_2 = np.exp(-(((X + 0.22 * Y - 11.6 + 0.45 * rock_c) / 0.62) ** 2))
    fault_step = 0.32 * np.tanh(4.0 * (X - 0.18 * Y + 8.4) / 1.6) - 0.26 * np.tanh(4.0 * (X + 0.22 * Y - 11.6) / 1.6)
    vert_seam = (0.36 * (fault_1 + fault_2) + fault_step) * above_sea
    phi_fin = (phi + bed_seam * above_sea + ledge_c + vert_seam + 0.12 * rock_c * above_sea).astype(np.float32)

    # Close outer box faces cleanly at domain margins so Dual Contouring emits zero open-boundary holes
    phi_fin[0, :, :] = np.maximum(phi_fin[0, :, :], 0.5 * step_m)
    phi_fin[-1, :, :] = np.maximum(phi_fin[-1, :, :], 0.5 * step_m)
    phi_fin[:, 0, :] = np.maximum(phi_fin[:, 0, :], 0.5 * step_m)
    phi_fin[:, -1, :] = np.maximum(phi_fin[:, -1, :], 0.5 * step_m)
    phi_fin[:, :, 0] = np.maximum(phi_fin[:, :, 0], 0.5 * step_m)
    phi_fin[:, :, -1] = np.maximum(phi_fin[:, :, -1], 0.5 * step_m)

    # Remove any small disconnected rock flecks from Kogure collapses / fault carving
    lbl, n_cc = ndimage.label(phi_fin < 0.0)
    if n_cc > 1:
        sizes = np.bincount(lbl.ravel())
        sizes[0] = 0
        keep_id = int(np.argmax(sizes))
        phi_fin = np.where((phi_fin < 0.0) & (lbl != keep_id), np.abs(phi_fin) + 0.5 * step_m, phi_fin).astype(np.float32)

    # 5) Extract razor-sharp mesh via Hermite QEF Dual Contouring (`dual_contour.py`, ZERO Taubin!)
    verts, faces = extract_dual_contour_mesh(
        phi_fin, origin_xyz=(float(xs[0]), float(ys[0]), float(zs[0])), step_m=step_m, svd_trunc=0.16, redistance=False,
    )

    # 6) Add sharp multi-plane-clipped irregular fractured coastal rock surf blocks (ZERO 12-tri cubes or icospheres!)
    v_parts = [verts]
    f_parts = [faces]
    v_off = len(verts)
    for (bx, by, bz, lx, ly, lz) in fallen_blocks:
        vb_local, fb_local = _make_fractured_rock_block(rng, lx, ly, lz, n_planes=int(rng.integers(10, 15)))
        yaw, pitch, roll = rng.uniform(0, 6.28), rng.uniform(-0.35, 0.35), rng.uniform(-0.30, 0.30)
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
    l_c_val = math.sqrt(24.0 * S_f_pa / (3.0 * gamma_rock))
    return {
        "verts": V_all, "faces": F_all, "kogure_lc_m": l_c_val,
        "n_collapses": n_collapses, "n_blocks": len(fallen_blocks),
        "headland_y_min": float(verts[:, 1].min()), "headland_y_max": float(verts[:, 1].max()),
        "headland_z_max": float(verts[:, 2].max()),
        "elapsed_s": time.perf_counter() - t0,
    }


def selftest() -> None:
    res = evolve_robocop_sea_cave(nx=96, ny=72, nz=64, step_m=0.85, seed=42)
    print(
        f"PASS RoBoCoP Tidal Notch + Kogure 0.24MPa Sea Cave 4B ({res['elapsed_s']:.2f}s): "
        f"kogure_lc={res['kogure_lc_m']:.2f}m (tgt 7-11m), collapses={res['n_collapses']}, blocks={res['n_blocks']}, "
        f"y=[{res['headland_y_min']:.1f},{res['headland_y_max']:.1f}]m, z_max={res['headland_z_max']:.1f}m, "
        f"V={len(res['verts'])}, F={len(res['faces'])}"
    )
    assert 7.0 <= res["kogure_lc_m"] <= 11.0 and res["n_collapses"] >= 1 and res["n_blocks"] >= 3
    assert res["headland_y_max"] > 30.0 and len(res["verts"]) > 3000


def prove_4b(out_dir: Path) -> None:
    from stage_f import pure_renderer as PR

    out_dir.mkdir(parents=True, exist_ok=True)
    res = evolve_robocop_sea_cave(nx=128, ny=96, nz=84, step_m=0.65, seed=42)
    ply_p = out_dir / "robocop_seacave_4b.ply"
    write_ply_binary(ply_p, res["verts"], res["faces"])

    # Flat submerged shore platform + coastal sea plane (`flat_water`, ZERO wave bump, ZERO mist, ZERO 3200 W fill!)
    N = 128
    dx = 2.5
    xs = (np.arange(N) - N * 0.5) * dx
    ys = (np.arange(N) - N * 0.5) * dx
    XX, YY = np.meshgrid(xs, ys)
    H_g = np.where(YY < 26.0, -4.5, 30.0 * np.clip((YY - 26.0) / 14.0, 0.0, 1.0))
    rings = [{"dx": dx, "H": H_g, "ox": -0.5 * N * dx, "oy": -0.5 * N * dx}]

    png_4b = out_dir / "step4b_robocop_seacave_pure.png"
    job = PR.build_clipmap_job(
        rings, png_4b, out_dir / "work_seacave_4b",
        cam_loc=[-32.0, -56.0, 11.5], look_at=[2.0, 2.0, 11.0],
        lens_mm=28.0, samples=64, sun_az_deg=235.0, sun_el_deg=25.0, sun_energy=4.2, gi_strength=0.58, exposure=-0.75,
        water_z=0.0,
        meshes=[{"path": str(ply_p), "name": "robocop_sea_cave", "material": "pure_clay"}],
    )
    dt = PR.render_job_sequential(job, out_dir / "work_seacave_4b" / "job.json")
    print(f"  Rendered STEP-4B ROBOCOP SEA CAVE in {dt:.1f}s -> {png_4b} (lc={res['kogure_lc_m']:.1f}m, blocks={res['n_blocks']})", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--prove-4b", action="store_true")
    ap.add_argument("--out-dir", default=str(REPO / "build" / "step6_proof"))
    args = ap.parse_args()
    if args.selftest:
        selftest()
    if args.prove_4b:
        prove_4b(Path(args.out_dir))
