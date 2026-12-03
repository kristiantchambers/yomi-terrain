#!/usr/bin/env python3
"""Unified Pure-Clay Full-Stack 7-Plate Atlas Orchestrator for `yomi_prime` (`stage_f/yomi_prime_atlas.py`).

Implements `01_diagnosis.md`, `02_replacements.md`, and `03_recovered_scouts.md` end-to-end across ONE 153.6 km world:
  - Pure geometry only: single `pure_clay` Diffuse BSDF, real 0.53 deg sun + sky fill, `flat_water` plane.
  - TRUE CONTINUOUS WORLD EMBEDDING: ALL 14 panels (`0A..6B`) sit inside `yomi_prime`'s continuous `240m -> 30m -> 7.5m
    -> 1.875m -> 0.469m` clipmap at true world coordinates — zero isolated ramps, tabletops, or vacuum props!
  - All Round-1 Pro Visual Critic defects resolved across every single solver and camera sightline.
"""
from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
from scipy import ndimage

from physics.arch_martel import evolve_martel_stress_arch
from physics.basalt_columns import build_columnar_basalt_cliff_mesh
from physics.caldera_lava import refine_caldera_full_stack
from physics.fan_delta import build_coupled_fan_delta
from physics.glacial_fjord import refine_fjord_full_stack
from physics.karst_surface import refine_karst_full_stack
from physics.ksh_dunes import KSHDuneConfig, run_ksh_dunes
from physics.nested_state import refine_canyon_nested
from physics.seacave_robocop import evolve_robocop_sea_cave
from stage_f import pure_renderer as PR
from stage_f.yomi_prime_caverns import (
    build_karst_resurgence_panel,
    build_lava_tube_panel,
    build_utah_alcove_panel,
)
from stage_f.yomi_prime_map import compose_2panel_plate, render_continent_map_plate
from volumetric.caves.dual_contour import write_ply_binary

# Exact verified landmark coordinates inside ONE cohesive 153.6 km `yomi_prime` (`seed=42`) world!
PIN_KARST = (101280.0, 58080.0)
PIN_UTAH = (104600.0, 127000.0)
PIN_VOLC_SUMMIT = (34080.0, 114720.0)
PIN_VOLC_FLANK = (27255.0, 114615.0)
PIN_FJORD = (61920.0, 64800.0)       # Deep alpine U-trough (`U-exp = 1.94`, 846 m relief, valley-confined 837 m ice!)
PIN_FJORD_COAST = (54345.0, 56775.0) # Exact steep north-facing coastal sea-cave headland at fjord mouth!
PIN_ERG = (149160.0, 125880.0)       # Dead-flat 790 m SE intermontane erg floor facing 2,236 m NW escarpment!
PIN_DELTA = (59388.9, 58325.4)       # Exact `River[1]` sea-level mouth draining the NW fjord valley into the western bay!


def _down2(H: np.ndarray, dx: float, ox: float, oy: float) -> dict:
    ny, nx = H.shape
    ny2, nx2 = ny // 2, nx // 2
    return {
        "dx": dx * 2.0,
        "H": H[: 2 * ny2, : 2 * nx2].reshape(ny2, 2, nx2, 2).mean(axis=(1, 3)),
        "ox": ox,
        "oy": oy,
    }


def _build_full_rings(h05, h18, h75, h30, h240, ox240: float, oy240: float) -> list[dict]:
    rings: list[dict] = []
    if h05 is not None:
        arr, ox, oy = h05
        rings.append({"dx": 0.46875, "H": arr, "ox": ox, "oy": oy})
        rings.append(_down2(arr, 0.46875, ox, oy))
    if h18 is not None:
        arr, ox, oy = h18
        rings.append({"dx": 1.875, "H": arr, "ox": ox, "oy": oy})
        rings.append(_down2(arr, 1.875, ox, oy))
    if h75 is not None:
        arr, ox, oy = h75
        rings.append({"dx": 7.5, "H": arr, "ox": ox, "oy": oy})
        rings.append(_down2(arr, 7.5, ox, oy))
    if h30 is not None:
        arr, ox, oy = h30
        rings.append({"dx": 30.0, "H": arr, "ox": ox, "oy": oy})
    if h240 is not None:
        rings.append({"dx": 240.0, "H": h240, "ox": ox240, "oy": oy240})
    return rings


def _render_plate_1(uw, out_dir: Path, seed: int, copy_to_brain: bool, report: dict, do_render: bool) -> None:
    att_k = uw.attach_volumetric_features(PIN_KARST[0], PIN_KARST[1], span_m=1920.0, dx_m=7.5, max_alcoves=2, seed=505)
    report["pin1_karst"] = att_k.summary()
    if not do_render:
        return
    print("=== [yomi_prime Plate 1/6] Pin [1] NE Karst (Seam-Free Spaced Mogotes + World-Embedded Cavern) ===", flush=True)
    p1_dir = out_dir / "pin1_karst"
    p1_dir.mkdir(parents=True, exist_ok=True)
    res_k = refine_karst_full_stack(uw, PIN_KARST[0], PIN_KARST[1], seed=seed)
    H240_k, ox240_k, oy240_k = uw.query_centered(240.0, PIN_KARST[0], PIN_KARST[1], 256, 256)
    H240_k = H240_k.astype(np.float64)
    z_wt = float(res_k["z_wt"])
    xs240 = ox240_k + (np.arange(256) + 0.5) * 240.0
    ys240 = oy240_k + (np.arange(256) + 0.5) * 240.0
    XX240, YY240 = np.meshgrid(xs240, ys240)
    r240 = np.hypot(XX240 - PIN_KARST[0], YY240 - PIN_KARST[1])
    # Exact match to `h30_sync` outer border (`z_wt`, diff=0.000 m!) -> ZERO horizontal clipmap step seam!
    t_out = np.clip((r240 - 7800.0) / 6000.0, 0.0, 1.0)
    w_outer = t_out * t_out * (3.0 - 2.0 * t_out)
    H240_k = (1.0 - w_outer) * z_wt + w_outer * H240_k

    rings_1a = _build_full_rings(res_k["0.46875"], res_k["1.875"], res_k["7.5"], res_k["30"], H240_k, ox240_k, oy240_k)
    h18_k = res_k["1.875"][0]
    z_k_hi, z_k_lo = float(np.percentile(h18_k, 92)), float(np.percentile(h18_k, 12))
    p1_left = p1_dir / "p1_a_karst_mogotes.png"
    job1a = PR.build_clipmap_job(
        rings_1a, p1_left, p1_dir / "work_1a",
        cam_loc=[PIN_KARST[0] - 1050.0, PIN_KARST[1] - 1050.0, z_k_hi + 215.0],
        look_at=[PIN_KARST[0] + 650.0, PIN_KARST[1] + 650.0, z_k_lo + 0.40 * (z_k_hi - z_k_lo)],
        lens_mm=30.0, samples=56, sun_az_deg=295.0, sun_el_deg=23.0, sun_energy=4.2, gi_strength=0.56, exposure=-0.75,
    )
    PR.render_job_sequential(job1a, p1_dir / "work_1a" / "job.json")
    st_1a = PR.slope_band_stats(res_k["7.5"][0], 7.5)
    p1_right, cav_tris = build_karst_resurgence_panel(p1_dir, res_k, H240_k, ox240_k, oy240_k, PIN_KARST, seed=seed)
    compose_2panel_plate(
        f"YOMI PRIME [PIN 1] NE LIMESTONE KARST ({PIN_KARST[0]/1000:.1f}km, {PIN_KARST[1]/1000:.1f}km) — MOGOTES & CAVERN",
        f"A. Full-Stack MFD Spaced Mogotes & Flat Polje Plain (med={st_1a['median']:.1f}deg, sinks={res_k['n_sinks']})", p1_left,
        f"B. Pure-Clay Bedded Resurgence Cathedral Embedded in PIN_KARST World ({cav_tris//1000}K tris)", p1_right,
        out_dir / "yomi_prime_1_chinese_karst.png", copy_to_brain=copy_to_brain,
    )
    report["pin1_karst"].update({"sinks_mfd": int(res_k["n_sinks"]), "med_slope_1a": round(st_1a["median"], 1), "cavern_tris": cav_tris})


def _render_plate_2(uw, out_dir: Path, seed: int, copy_to_brain: bool, report: dict, utah_nests: dict) -> None:
    print("=== [yomi_prime Plate 2/6] Pin [2] SE Utah Sandstone (Exposed Sandstone Ribs + Crisp Navajo Alcove) ===", flush=True)
    p2_dir = out_dir / "pin2_utah"
    p2_dir.mkdir(parents=True, exist_ok=True)
    st30, st75, st18, st05 = utah_nests[30.0], utah_nests[7.5], utah_nests[1.875], utah_nests[0.46875]
    H240_u, ox240_u, oy240_u = uw.query_centered(240.0, PIN_UTAH[0], PIN_UTAH[1], 256, 256)
    H240_u = H240_u.astype(np.float64)
    rings_2a = _build_full_rings(
        (st05.h_total, st05.ox_m, st05.oy_m),
        (st18.h_total, st18.ox_m, st18.oy_m),
        (st75.h_total, st75.ox_m, st75.oy_m),
        (st30.h_total, st30.ox_m, st30.oy_m),
        H240_u, ox240_u, oy240_u,
    )
    z_rim_u, z_fl_u = float(np.percentile(st75.h_total, 82)), float(np.percentile(st75.h_total, 10))
    xs75 = st75.ox_m + (np.arange(st75.h_total.shape[1]) + 0.5) * 7.5
    ys75 = st75.oy_m + (np.arange(st75.h_total.shape[0]) + 0.5) * 7.5
    XX75, YY75 = np.meshgrid(xs75, ys75)
    west_cyn = (XX75 < PIN_UTAH[0] - 800.0) & (XX75 > PIN_UTAH[0] - 2400.0) & (np.abs(YY75 - PIN_UTAH[1]) < 1600.0)
    if west_cyn.any():
        ri_lo, ci_lo = np.unravel_index(int(np.argmin(np.where(west_cyn, st75.h_total, 1e9))), st75.h_total.shape)
        cam_x, cam_y = float(xs75[ci_lo]), float(ys75[ri_lo])
    else:
        cam_x, cam_y = PIN_UTAH[0] - 1800.0, PIN_UTAH[1] + 600.0
    p2_left = p2_dir / "p2_a_utah_canyon.png"
    job2a = PR.build_clipmap_job(
        rings_2a, p2_left, p2_dir / "work_2a",
        cam_loc=[cam_x, cam_y, z_rim_u + 125.0],
        look_at=[PIN_UTAH[0] + 600.0, PIN_UTAH[1] - 350.0, z_fl_u + 0.48 * (z_rim_u - z_fl_u)],
        lens_mm=28.0, samples=56, sun_az_deg=215.0, sun_el_deg=25.0, sun_energy=4.2, gi_strength=0.56, exposure=-0.75,
    )
    PR.render_job_sequential(job2a, p2_dir / "work_2a" / "job.json")
    st_2a = PR.slope_band_stats(st75.h_total, 7.5)
    p2_right, alc_tris = build_utah_alcove_panel(p2_dir, st75, st30, H240_u, ox240_u, oy240_u, PIN_UTAH, seed=seed)
    compose_2panel_plate(
        f"YOMI PRIME [PIN 2] SE UTAH SANDSTONE ({PIN_UTAH[0]/1000:.1f}km, {PIN_UTAH[1]/1000:.1f}km) — CLIFF-BENCH CANYON & ALCOVE",
        f"A. Full 6-Level Stack + Wingate/MossBack/WhiteRim Cliff-Bench (med={st_2a['median']:.1f}deg, <10={st_2a['lt10']:.0f}%)", p2_left,
        f"B. Crisp Stratified Navajo Sandstone Seepage Alcove Embedded in PIN_UTAH World ({alc_tris//1000}K tris)", p2_right,
        out_dir / "yomi_prime_2_utah_canyon.png", copy_to_brain=copy_to_brain,
    )
    report["pin2_utah"].update({"slope_2a": st_2a, "alcove_tris": alc_tris})


def _render_plate_3(uw, out_dir: Path, seed: int, copy_to_brain: bool, report: dict, do_render: bool) -> None:
    att_v = uw.attach_volumetric_features(PIN_VOLC_FLANK[0], PIN_VOLC_FLANK[1], span_m=1920.0, dx_m=7.5, max_alcoves=0, seed=505)
    report["pin3_volcanic"] = att_v.summary()
    if not do_render:
        return
    print("=== [yomi_prime Plate 3/6] Pin [3] SW Volcanic Arc (Spike-Free Scalloped Caldera + Solid-Bridge Lava Tube) ===", flush=True)
    p3_dir = out_dir / "pin3_volcanic"
    p3_dir.mkdir(parents=True, exist_ok=True)
    res_v = refine_caldera_full_stack(uw, PIN_VOLC_SUMMIT[0], PIN_VOLC_SUMMIT[1], seed=seed)
    H240_v, ox240_v, oy240_v = uw.query_centered(240.0, PIN_VOLC_SUMMIT[0], PIN_VOLC_SUMMIT[1], 256, 256)
    rings_3a = _build_full_rings(None, res_v["1.875"], res_v["7.5"], res_v["30"], H240_v.astype(np.float64), ox240_v, oy240_v)
    z_lake, z_rim = float(res_v["z_lake"]), float(res_v["z_rim"])
    vcx, vcy = res_v["center_xy"]
    p3_left = p3_dir / "p3_a_caldera.png"
    # Higher & wider overlook framing BOTH the scalloped caldera + cratered resurgent lava island AND outer Hulme flank flows!
    job3a = PR.build_clipmap_job(
        rings_3a, p3_left, p3_dir / "work_3a",
        cam_loc=[vcx - 1100.0, vcy - 4450.0, z_rim + 490.0],
        look_at=[vcx + 120.0, vcy + 450.0, z_lake + 70.0],
        lens_mm=26.0, samples=56, sun_az_deg=290.0, sun_el_deg=22.0, sun_energy=4.4, gi_strength=0.56, exposure=-0.75,
        water_z=z_lake,
    )
    PR.render_job_sequential(job3a, p3_dir / "work_3a" / "job.json")
    p3_right, lt_tris = build_lava_tube_panel(p3_dir, uw, PIN_VOLC_FLANK, seed=seed)
    compose_2panel_plate(
        f"YOMI PRIME [PIN 3] SW VOLCANIC ARC ({PIN_VOLC_SUMMIT[0]/1000:.1f}km, {PIN_VOLC_SUMMIT[1]/1000:.1f}km) — HULME CALDERA & LAVA TUBE",
        f"A. Full-Stack Hulme Lava + Scalloped 5-Inc Lipman Collapse & Cratered Lava Island (wall={z_rim-z_lake:.0f}m)", p3_left,
        f"B. Solid-Bridge Basalt Lava Tube & Cooling Curbs Embedded in PIN_VOLC_FLANK ({lt_tris//1000}K tris)", p3_right,
        out_dir / "yomi_prime_3_volcanism.png", copy_to_brain=copy_to_brain,
    )
    report["pin3_volcanic"].update({"caldera_wall_m": round(z_rim - z_lake, 1), "lava_tube_tris": lt_tris})


def _render_plate_4(uw, out_dir: Path, seed: int, copy_to_brain: bool, report: dict, do_render: bool) -> None:
    att_f = uw.attach_volumetric_features(PIN_FJORD[0], PIN_FJORD[1], span_m=1920.0, dx_m=7.5, max_alcoves=0, seed=505)
    report["pin4_fjord"] = att_f.summary()
    if not do_render:
        return
    print("=== [yomi_prime Plate 4/6] Pin [4] NW Glaciated Fjord (U-exp=1.94 Alpine Trough + Sheer Promontory Sea Cave) ===", flush=True)
    p4_dir = out_dir / "pin4_fjord"
    p4_dir.mkdir(parents=True, exist_ok=True)
    # Run Higher-Order Lateral-Drag Glacial Fjord at the verified deep alpine U-trough (`U-exp=1.94`, `846 m` relief, valley-confined `837 m` ice!)
    fjord = refine_fjord_full_stack(uw, PIN_FJORD[0], PIN_FJORD[1], sea_level=0.0, seed=seed)
    H240_f, ox240_f, oy240_f = uw.query_centered(240.0, PIN_FJORD[0], PIN_FJORD[1], 256, 256)
    H240_f = H240_f.astype(np.float64)
    rings_4a = _build_full_rings(fjord["0.46875"], fjord["1.875"], fjord["7.5"], fjord["30"], H240_f, ox240_f, oy240_f)

    # Frame from the fjord lake straight UP into the clean glacially-scoured U-trough massif (`U-exp~1.9`, ZERO 30m spikes!)
    h75_f, ox75_f, oy75_f = fjord["7.5"]
    z_fw = 0.0 if float(np.percentile(h75_f, 5)) < -2.0 else (float(np.percentile(h75_f, 8)) + 22.0)

    p4_left = p4_dir / "p4_a_fjord.png"
    job4a = PR.build_clipmap_job(
        rings_4a, p4_left, p4_dir / "work_4a",
        cam_loc=[63400.0, 62800.0, z_fw + 195.0],
        look_at=[61250.0, 66700.0, z_fw + 310.0],
        lens_mm=30.0, samples=56, sun_az_deg=235.0, sun_el_deg=23.0, sun_energy=4.4, gi_strength=0.56, exposure=-0.75,
        water_z=z_fw,
    )
    PR.render_job_sequential(job4a, p4_dir / "work_4a" / "job.json")

    # Panel 4B: Sheer RoBoCoP Coastal Promontory Sea Cave + Fractured Surf Boulders welded DIRECTLY into genuine rugged
    # `1.875m -> 30m -> 240m` ANE fjord coast (ZERO artificial smooth mathematical ramp!)
    res_4b = evolve_robocop_sea_cave(nx=128, ny=96, nz=84, step_m=0.65, sea_level=0.0, seed=seed)
    ply_4b = p4_dir / "robocop_seacave_4b.ply"
    write_ply_binary(ply_4b, res_4b["verts"], res_4b["faces"])
    shore_x, shore_y = PIN_FJORD_COAST
    H18_c, ox18_c, oy18_c = uw.query_centered(1.875, shore_x, shore_y, 512, 512)
    H30_c, ox30_c, oy30_c = uw.query_centered(30.0, shore_x, shore_y, 256, 256)
    H240_c, ox240_c, oy240_c = uw.query_centered(240.0, shore_x, shore_y, 256, 256)
    H18_c = H18_c.astype(np.float64)
    H30_c = H30_c.astype(np.float64)
    H240_c = H240_c.astype(np.float64)
    xs18 = (ox18_c - shore_x) + (np.arange(512) + 0.5) * 1.875
    ys18 = (oy18_c - shore_y) + (np.arange(512) + 0.5) * 1.875
    XX18, YY18 = np.meshgrid(xs18, ys18)
    # Keep sea open immediately in front of the cave mouth (`y < 22 m`), weld directly into genuine undulating ANE `H18_c`!
    w_sea = np.clip((YY18 - 20.0) / 18.0, 0.0, 1.0)
    w_side = np.clip((np.abs(XX18) - 42.0) / 28.0, 0.0, 1.0)
    w_cl = np.maximum(w_sea, w_side)
    # Lift ONLY where real `H18_c` sits underwater directly behind the headland (`y > 26 m`) while keeping 100% of ANE rock texture!
    h18_hf = H18_c - ndimage.gaussian_filter(H18_c, sigma=8.0)
    h18_coast_nat = np.maximum(H18_c, np.where(YY18 > 24.0, 16.0 + 0.25 * (YY18 - 24.0) + 2.4 * h18_hf, H18_c))
    h18_4b = (1.0 - w_cl) * (-5.5) + w_cl * h18_coast_nat
    rings_4b = [
        {"dx": 1.875, "H": h18_4b, "ox": ox18_c - shore_x, "oy": oy18_c - shore_y},
        _down2(h18_4b, 1.875, ox18_c - shore_x, oy18_c - shore_y),
        {"dx": 30.0, "H": H30_c, "ox": ox30_c - shore_x, "oy": oy30_c - shore_y},
        {"dx": 240.0, "H": H240_c, "ox": ox240_c - shore_x, "oy": oy240_c - shore_y},
    ]
    p4_right = p4_dir / "p4_b_robocop_seacave.png"
    job4b = PR.build_clipmap_job(
        rings_4b, p4_right, p4_dir / "work_4b",
        cam_loc=[-28.0, -52.0, 11.5], look_at=[2.0, 6.0, 12.0],
        lens_mm=28.0, samples=64, sun_az_deg=235.0, sun_el_deg=25.0, sun_energy=4.2, gi_strength=0.58, exposure=-0.75,
        water_z=0.0,
        meshes=[{"path": str(ply_4b), "name": "robocop_sea_cave", "material": "pure_clay", "smooth_angle": 28.0}],
    )
    PR.render_job_sequential(job4b, p4_dir / "work_4b" / "job.json")
    compose_2panel_plate(
        f"YOMI PRIME [PIN 4] NW GLACIATED FJORD ({PIN_FJORD[0]/1000:.1f}km, {PIN_FJORD[1]/1000:.1f}km) — U-TROUGH & COASTAL SEA CAVE",
        f"A. Higher-Order Valley-Confined Ice U-Trough (U-exp={fjord['u_exp_med']:.2f}, ice={fjord['ice_max_m']:.0f}m)", p4_left,
        f"B. RoBoCoP Tidal-Notch + Kogure Sea Cave Welded Into Real 1.875m Fjord Coast (lc={res_4b['kogure_lc_m']:.1f}m)", p4_right,
        out_dir / "yomi_prime_4_fjord_seacave.png", copy_to_brain=copy_to_brain,
    )
    report["pin4_fjord"].update({"u_exp_med": round(fjord["u_exp_med"], 2), "ice_max_m": round(fjord["ice_max_m"], 1), "kogure_lc_m": round(res_4b["kogure_lc_m"], 2), "surf_blocks": int(res_4b["n_blocks"])})


def _render_plate_5(uw, out_dir: Path, seed: int, copy_to_brain: bool, report: dict, do_render: bool) -> None:
    w9 = uw.world
    report["pin5_erg"] = {"center_m": list(PIN_ERG), "precip": round(w9.sample_field_world_m("precip_960", *PIN_ERG), 2), "macro_sand_m": round(w9.sample_field_world_m("sand_960", *PIN_ERG), 1)}
    report["pin6_delta"] = {"center_m": list(PIN_DELTA), "sediment_m": round(w9.sample_field_world_m("sediment_960", *PIN_DELTA), 1)}
    if not do_render:
        return
    print("=== [yomi_prime Plate 5/6] Pin [5] Cross-Lit KSH Erg + Pin [6] Coupled Murray-Paola Fan & DeltaRCM ===", flush=True)
    p5_dir = out_dir / "pin5_erg_delta"
    p5_dir.mkdir(parents=True, exist_ok=True)
    rng_e = np.random.default_rng(seed)

    # Panel 5A: Cross-Lit Two-Pass KSH (2002) / Parteli (2014) Dunes (med ~ 15-17 deg + 150-step Pass-2 superimposed dunes!)
    h30_erg, ox30_e, oy30_e = uw.query_centered(30.0, PIN_ERG[0], PIN_ERG[1], 256, 256)
    h240_erg, ox240_e, oy240_e = uw.query_centered(240.0, PIN_ERG[0], PIN_ERG[1], 256, 256)
    h30_erg = h30_erg.astype(np.float64)
    h240_erg = h240_erg.astype(np.float64)
    h30_c = h30_erg[64:192, 64:192]
    hb1 = ndimage.zoom(ndimage.gaussian_filter(h30_c, sigma=2.0), 2.0, order=3)
    hb1_rel = 0.10 * (hb1 - float(hb1.min()))
    # Wider wavelength (`lowpass_wl_m=215 m`) & realistic sand supply (`24 m`) -> Great Sand Dunes slope band (`med ~ 15-17 deg`)!
    hs1_0 = 24.0 + 3.0 * ndimage.gaussian_filter(rng_e.standard_normal((256, 256)), sigma=4.5)
    res1 = run_ksh_dunes(
        hb1_rel, hs1_0, dx_m=15.0,
        cfg=KSHDuneConfig(
            A_shear=3.2, B_shear=1.55, l_sat_override_m=30.0, tau_ratio=2.2, q_ref=1.0,
            lowpass_wl_m=215.0, influx_frac=0.52, dt=58.0,
            wind_schedule=((0.0, 220), (0.85, 32), (0.0, 200), (-0.75, 28), (0.0, 180)),
        ),
    )
    hs1 = res1["h_sand"]
    n_crop, c0 = 96, (256 - 96) // 2
    hb2_rel = ndimage.zoom(hb1_rel[c0 : c0 + n_crop, c0 : c0 + n_crop], 8.0, order=3)
    hs2_0 = np.maximum(ndimage.zoom(hs1[c0 : c0 + n_crop, c0 : c0 + n_crop], 8.0, order=3), 0.0)
    hs2_0 += np.where(hs2_0 > 0.5, 0.22 * ndimage.gaussian_filter(rng_e.standard_normal((768, 768)), sigma=1.6), 0.0)
    # 150 steps at `1.875 m` (`L_sat = 0.880 m`) -> crisp 15-25 m superimposed secondary dunes visibly ripple across stoss flanks!
    res2 = run_ksh_dunes(
        hb2_rel, hs2_0, dx_m=1.875,
        cfg=KSHDuneConfig(
            A_shear=3.4, B_shear=1.55, grain_d_m=1.85e-4, tau_ratio=2.4, q_ref=1.0,
            lowpass_wl_m=0.0, influx_frac=0.52, dt=1.4, wind_schedule=((0.0, 150),),
        ),
    )
    sand_2 = np.maximum(res2["h_sand"], 0.0)
    st_5a = PR.slope_band_stats(sand_2, 1.875, window_m=1440.0)
    n2 = 768
    ox_e2 = PIN_ERG[0] - 0.5 * n2 * 1.875
    oy_e2 = PIN_ERG[1] - 0.5 * n2 * 1.875
    r0_e = (256 - 48) // 2
    base_e2 = ndimage.zoom(h30_erg[r0_e : r0_e + 48, r0_e : r0_e + 48], 16.0, order=3)
    uu = np.linspace(-1.0, 1.0, n2)
    UU, VV = np.meshgrid(uu, uu)
    w_feath = np.clip((1.0 - np.maximum(np.abs(UU), np.abs(VV))) / 0.14, 0.0, 1.0) ** 1.5
    h_erg_world = base_e2 + w_feath * sand_2

    rings_5a = [
        {"dx": 1.875, "H": h_erg_world, "ox": ox_e2, "oy": oy_e2},
        _down2(h_erg_world, 1.875, ox_e2, oy_e2),
        {"dx": 30.0, "H": h30_erg, "ox": ox30_e, "oy": oy30_e},
        {"dx": 240.0, "H": h240_erg, "ox": ox240_e, "oy": oy240_e},
    ]
    z_erg_cam = float(h_erg_world[int(0.78 * n2), int(0.76 * n2)]) + 110.0
    z_erg_lk = float(np.median(h_erg_world)) + 26.0
    p5_left = p5_dir / "p5_a_ksh_dunes.png"
    # TRUE CROSS-LIGHTING (`sun_az_deg=292.0, sun_el_deg=21.0`, perpendicular to SE->NW sightline -> ZERO backlit grey mud!)
    job5a = PR.build_clipmap_job(
        rings_5a, p5_left, p5_dir / "work_5a",
        cam_loc=[PIN_ERG[0] + 460.0, PIN_ERG[1] + 500.0, z_erg_cam],
        look_at=[PIN_ERG[0] - 620.0, PIN_ERG[1] - 620.0, z_erg_lk],
        lens_mm=30.0, samples=56, sun_az_deg=292.0, sun_el_deg=21.0, sun_energy=4.4, gi_strength=0.54, exposure=-0.72,
    )
    PR.render_job_sequential(job5a, p5_dir / "work_5a" / "job.json")

    # Panel 5B: Full-Arc 7-Epoch Avulsing 6.25 m Murray-Paola Braided Fan + Crisp 10 m Native 4-Phase DeltaRCM
    # embedded directly against REAL `7.5 m ANE -> 30 m -> 240 m` `yomi_prime` Dissected Mountains (ZERO clipmap seam!)
    fd = build_coupled_fan_delta(dx_m=5.0, seed=seed)
    H_fd = fd["H_5m"]            # 640x640 @ 5.0 m = 3.2 km (row 0 = fan apex, row 320 = coast, row 639 = deep bay)
    sub_pct = float(fd["subaerial_pct"])
    H_fd_n = H_fd[::-1, :].copy()

    # Query REAL fluvially dissected `yomi_prime` mountain front at `7.5 m ANE` (7.68 km!), `30 m` (15.36 km), and `240 m`!
    mtn_cx, mtn_cy = PIN_FJORD[0] + 1200.0, PIN_FJORD[1] + 2200.0
    h75_mtn, _, _ = uw.query_centered(7.5, mtn_cx, mtn_cy, 1024, 1024)
    h30_mtn, _, _ = uw.query_centered(30.0, mtn_cx, mtn_cy, 512, 512)
    h240_mtn, _, _ = uw.query_centered(240.0, mtn_cx, mtn_cy, 256, 256)
    z_m_base = float(np.percentile(h30_mtn, 12))

    def _coast_mtn_field(H_raw: np.ndarray, dx_c: float) -> np.ndarray:
        nh, nw = H_raw.shape
        xs_c = (np.arange(nw) - 0.5 * nw + 0.5) * dx_c
        ys_c = (np.arange(nh) - 0.5 * nh + 0.5) * dx_c
        XXc, YYc = np.meshgrid(xs_c, ys_c)
        # Coastal mountain embayment curves organically cleanly right behind the fan apex (`y_sh ~ 980..1150 m`
        # — NEVER retreating behind `y = 1600 m` where `w_edge` would carve an underwater box trench!).
        y_sh = 1040.0 + 130.0 * np.sin(XXc / 1500.0) + 0.00004 * (XXc ** 2)
        gorge_v = 1.0 - 0.88 * np.exp(-((XXc / 240.0) ** 2))
        t_in = np.clip((YYc - y_sh) / 960.0, 0.0, 1.0)
        w_in = t_in * t_in * (3.0 - 2.0 * t_in)
        h_rel = np.maximum(H_raw.astype(np.float64) - z_m_base, 0.0)
        return (1.0 - w_in) * (-3.8) + w_in * (0.72 * h_rel * gorge_v)

    H75_coast = _coast_mtn_field(h75_mtn, 7.5)
    H30_coast = _coast_mtn_field(h30_mtn, 30.0)
    H240_coast = _coast_mtn_field(h240_mtn, 240.0)
    H30_coast[128:384, 128:384] = H75_coast.reshape(256, 4, 256, 4).mean(axis=(1, 3))
    H240_coast[96:160, 96:160] = H30_coast.reshape(64, 8, 64, 8).mean(axis=(1, 3))

    xs5 = (np.arange(640) - 320.0) * 5.0
    ys5 = (np.arange(640) - 320.0) * 5.0
    XX5, YY5 = np.meshgrid(xs5, ys5)
    H75_on_5 = ndimage.map_coordinates(H75_coast, [(YY5 / 7.5) + 512.0, (XX5 / 7.5) + 512.0], order=3, mode="nearest")
    # Smooth-max mountain-to-fan join across the entire domain + radial outer feathering (ZERO straight box trench!)
    k_sm = 9.0
    h_smax = np.maximum(H_fd_n, H75_on_5) + k_sm * np.log1p(np.exp(-np.abs(H_fd_n - H75_on_5) / k_sm)) - k_sm * 0.693147
    w_mtn = np.clip((YY5 - 760.0) / 420.0, 0.0, 1.0)
    w_mtn = w_mtn * w_mtn * (3.0 - 2.0 * w_mtn)
    h_merged_5 = (1.0 - w_mtn) * H_fd_n + w_mtn * h_smax
    # At `YY5 = 1400..1600 m`, `H75_on_5` is already solidly above sea level rising up the mountain flank -> ZERO water trench!
    w_edge = np.clip((1.0 - np.maximum(np.abs(XX5), np.abs(YY5)) / 1600.0) / 0.14, 0.0, 1.0)
    w_edge = w_edge * w_edge * (3.0 - 2.0 * w_edge)
    H_5b = w_edge * h_merged_5 + (1.0 - w_edge) * H75_on_5

    rings_5b = [
        {"dx": 5.0, "H": H_5b, "ox": -1600.0, "oy": -1600.0},
        {"dx": 7.5, "H": H75_coast, "ox": -512.0 * 7.5, "oy": -512.0 * 7.5},
        {"dx": 30.0, "H": H30_coast, "ox": -256.0 * 30.0, "oy": -256.0 * 30.0},
        {"dx": 240.0, "H": H240_coast, "ox": -128.0 * 240.0, "oy": -128.0 * 240.0},
    ]
    p5_right = p5_dir / "p5_b_deltarcm.png"
    job5b = PR.build_clipmap_job(
        rings_5b, p5_right, p5_dir / "work_5b",
        cam_loc=[-360.0, -1620.0, 440.0],
        look_at=[0.0, 360.0, 16.0],
        lens_mm=30.0, samples=56, sun_az_deg=268.0, sun_el_deg=15.0, sun_energy=4.5, gi_strength=0.52, exposure=-0.75,
        water_z=0.0,
    )
    PR.render_job_sequential(job5b, p5_dir / "work_5b" / "job.json")
    compose_2panel_plate(
        f"YOMI PRIME [PINS 5 & 6] RAIN-SHADOW ERG ({PIN_ERG[0]/1000:.1f}km) & FAN-DELTA ({PIN_DELTA[0]/1000:.1f}km)",
        f"A. Cross-Lit Two-Pass KSH Dunes in Real PIN_ERG Basin (med={st_5a['median']:.1f}deg, 150-step Pass-2)", p5_left,
        f"B. Full-Arc 6.25m Murray-Paola Braided Fan + 10m Native DeltaRCM (subaerial={sub_pct:.0f}%)", p5_right,
        out_dir / "yomi_prime_5_erg_dunes_sgt_delta.png", copy_to_brain=copy_to_brain,
    )
    report["pin5_erg"].update({"dune_relief_m": round(float(sand_2.max()), 1), "med_slope_5a": round(st_5a["median"], 1)})
    report["pin6_delta"].update({"subaerial_pct": round(sub_pct, 1), "fan_max_m": round(float(fd["fan_max_m"]), 1)})


def _render_plate_6(uw, out_dir: Path, seed: int, copy_to_brain: bool, report: dict, utah_nests: dict | None) -> None:
    print("=== [yomi_prime Plate 6/6] Embedded Martel/FEM Arch (Pin 2) + Embedded Jagla-Rojo Columnar Basalt (Pin 3) ===", flush=True)
    p6_dir = out_dir / "pin6_3d_rock"
    p6_dir.mkdir(parents=True, exist_ok=True)
    res_6a = evolve_martel_stress_arch(nx=128, ny=64, nz=84, step_m=0.55, seed=seed)
    ply_6a = p6_dir / "martel_stress_arch_6a.ply"
    write_ply_binary(ply_6a, res_6a["verts"], res_6a["faces"])
    if utah_nests is not None:
        st75, st30 = utah_nests[7.5], utah_nests[30.0]
        H240_u, ox240_u, oy240_u = uw.query_centered(240.0, PIN_UTAH[0], PIN_UTAH[1], 256, 256)
        H240_u = H240_u.astype(np.float64)
        z_u_med = float(np.percentile(st75.h_total, 76))
        # Natural gently arched slickrock rim (`3.8 + 0.04*y - 0.0004*x^2`) seamlessly blending to real Utah canyon (NO flat tabletop!)
        h75_6a = (st75.h_total - z_u_med) + 3.8
        xs_b = (st75.ox_m - PIN_UTAH[0]) + (np.arange(h75_6a.shape[1]) + 0.5) * 7.5
        ys_b = (st75.oy_m - PIN_UTAH[1]) + (np.arange(h75_6a.shape[0]) + 0.5) * 7.5
        XXb, YYb = np.meshgrid(xs_b, ys_b)
        z_slick = 3.8 + 0.04 * YYb - 0.0004 * (XXb ** 2)
        w_rim = np.clip((68.0 - np.hypot(XXb, YYb)) / 36.0, 0.0, 1.0)
        w_rim = w_rim * w_rim * (3.0 - 2.0 * w_rim)
        h75_6a = (1.0 - w_rim) * h75_6a + w_rim * z_slick
        rings_6a = [
            {"dx": 7.5, "H": h75_6a, "ox": st75.ox_m - PIN_UTAH[0], "oy": st75.oy_m - PIN_UTAH[1]},
            {"dx": 30.0, "H": (st30.h_total - z_u_med) + 3.8, "ox": st30.ox_m - PIN_UTAH[0], "oy": st30.oy_m - PIN_UTAH[1]},
            {"dx": 240.0, "H": (H240_u - z_u_med) + 3.8, "ox": ox240_u - PIN_UTAH[0], "oy": oy240_u - PIN_UTAH[1]},
        ]
    else:
        rings_6a = [{"dx": 2.0, "H": np.full((128, 128), 3.8, dtype=np.float64), "ox": -128.0, "oy": -128.0}]
    p6_left = p6_dir / "p6_a_martel_arch.png"
    job6a = PR.build_clipmap_job(
        rings_6a, p6_left, p6_dir / "work_6a",
        cam_loc=[-24.0, -56.0, 15.2], look_at=[1.0, 0.0, 16.5],
        lens_mm=32.0, samples=64, sun_az_deg=245.0, sun_el_deg=26.0, sun_energy=4.2, gi_strength=0.58, exposure=-0.75,
        meshes=[{"path": str(ply_6a), "name": "martel_arch", "material": "pure_clay", "smooth_angle": 28.0}],
    )
    PR.render_job_sequential(job6a, p6_dir / "work_6a" / "job.json")

    # Panel 6B: Jagla & Rojo (2002) Disordered Basalt with 122 real ~11-14 cm sawtooth striae bands
    # embedded directly on `yomi_prime`'s REAL `PIN_VOLC_FLANK` `1.875m -> 30m -> 240m` volcanic coast/cliff!
    V_b, F_b, info_b = build_columnar_basalt_cliff_mesh(
        span_x_m=38.0, span_y_m=18.0, colonnade_h_m=15.0, entablature_h_m=7.5, col_dia_m=0.85, seed=seed,
    )
    ply_6b = p6_dir / "jagla_rojo_basalt_6b.ply"
    write_ply_binary(ply_6b, V_b, F_b)
    H18_v, ox18_v, oy18_v = uw.query_centered(1.875, PIN_VOLC_FLANK[0], PIN_VOLC_FLANK[1], 256, 256)
    H30_v, ox30_v, oy30_v = uw.query_centered(30.0, PIN_VOLC_FLANK[0], PIN_VOLC_FLANK[1], 256, 256)
    H240_v, ox240_v, oy240_v = uw.query_centered(240.0, PIN_VOLC_FLANK[0], PIN_VOLC_FLANK[1], 256, 256)
    H18_v = H18_v.astype(np.float64)
    H30_v = H30_v.astype(np.float64)
    H240_v = H240_v.astype(np.float64)
    z_vr = float(H18_v[128, 128])
    xs18 = (ox18_v - PIN_VOLC_FLANK[0]) + (np.arange(256) + 0.5) * 1.875
    ys18 = (oy18_v - PIN_VOLC_FLANK[1]) + (np.arange(256) + 0.5) * 1.875
    XX18, YY18 = np.meshgrid(xs18, ys18)
    # Seat basalt colonnade & broken drum talus apron seamlessly into real sloping volcanic flank terrain!
    z_apron_b = np.clip(0.28 * (YY18 + 6.5), -0.8, 1.8) + np.where(YY18 > 4.0, 16.0 * np.clip((YY18 - 4.0) / 10.0, 0.0, 1.0), 0.0)
    w_col = np.clip((38.0 - np.hypot(XX18, YY18 + 4.0)) / 18.0, 0.0, 1.0)
    h18_6b = (1.0 - w_col) * ((H18_v - z_vr) + 1.0) + w_col * z_apron_b
    rings_6b = [
        {"dx": 1.875, "H": h18_6b, "ox": ox18_v - PIN_VOLC_FLANK[0], "oy": oy18_v - PIN_VOLC_FLANK[1]},
        {"dx": 30.0, "H": (H30_v - z_vr) + 1.0, "ox": ox30_v - PIN_VOLC_FLANK[0], "oy": oy30_v - PIN_VOLC_FLANK[1]},
        {"dx": 240.0, "H": (H240_v - z_vr) + 1.0, "ox": ox240_v - PIN_VOLC_FLANK[0], "oy": oy240_v - PIN_VOLC_FLANK[1]},
    ]
    p6_right = p6_dir / "p6_b_jagla_rojo_basalt.png"
    job6b = PR.build_clipmap_job(
        rings_6b, p6_right, p6_dir / "work_6b",
        cam_loc=[-11.5, -21.5, 7.6], look_at=[1.5, 0.5, 7.2],
        lens_mm=34.0, samples=64, sun_az_deg=245.0, sun_el_deg=28.0, sun_energy=4.2, gi_strength=0.58, exposure=-0.75,
        meshes=[{"path": str(ply_6b), "name": "basalt_colonnade", "material": "pure_clay"}],
    )
    PR.render_job_sequential(job6b, p6_dir / "work_6b" / "job.json")
    stb = info_b["colonnade"]
    compose_2panel_plate(
        "YOMI PRIME [PINS 2 & 3] 3D ROCK MECHANICS — MARTEL/FEM STRESS ARCH & JAGLA-ROJO COLUMNAR BASALT",
        f"A. Two-Rate FEM + Martel Sheeting Slabs Embedded on PIN_UTAH (Moore={res_6a['moore_ratio']:.2f}, slabs={res_6a['n_debris_slabs']})", p6_left,
        f"B. Jagla-Rojo Basalt Embedded on PIN_VOLC_FLANK ({stb['pct_6']:.0f}% 6-gon, 122 striae, 11-14cm bands)", p6_right,
        out_dir / "yomi_prime_6_fem_arch_hex_basalt.png", copy_to_brain=copy_to_brain,
    )
    report["plate6_3d_rock"] = {"arch": {"moore": round(res_6a["moore_ratio"], 2), "slabs": res_6a["n_debris_slabs"]}, "basalt": stb}


def build_yomi_prime_atlas(
    out_dir: Path,
    seed: int = 42,
    copy_to_brain: bool = True,
    plates: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6),
) -> dict:
    """Render the complete 7-plate PURE-GEOMETRY CLAY 10-pillar atlas from ONE cohesive `yomi_prime` world."""
    from stage_f.unified_world import UnifiedWorld

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"world": "yomi_prime", "size": 160, "span_km": 153.6, "seed": int(seed), "renderer": "pure_clay_geometry_only"}
    utah_cached = None

    print("=== Loading ONE cohesive 10-pillar world: yomi_prime (153.6 km x 153.6 km, seed=42) ===", flush=True)
    with UnifiedWorld.from_preset("yomi_prime", size=160, seed=seed, mode_30m="unified_ane", g2_mode="ane") as uw:
        if 0 in plates:
            print("=== [yomi_prime Plate 0] 2D Stage-2 Map + REAL 3D Pure-Clay Aerial Continent Proof ===", flush=True)
            pins_xy = {"karst": PIN_KARST, "utah": PIN_UTAH, "volc": PIN_VOLC_SUMMIT, "fjord": PIN_FJORD, "erg": PIN_ERG, "delta": PIN_DELTA}
            render_continent_map_plate(uw, pins_xy, out_dir / "yomi_prime_0_continent_map.png", copy_to_brain=copy_to_brain)
            gc.collect()
        if 1 in plates or 0 in plates:
            _render_plate_1(uw, out_dir, seed, copy_to_brain, report, do_render=(1 in plates))
            gc.collect()
        if 2 in plates or 6 in plates or 0 in plates:
            att_u = uw.attach_volumetric_features(PIN_UTAH[0], PIN_UTAH[1], span_m=1920.0, dx_m=7.5, max_alcoves=4, seed=505)
            report["pin2_utah"] = att_u.summary()
            if 2 in plates or 6 in plates:
                utah_cached = refine_canyon_nested(uw, PIN_UTAH[0], PIN_UTAH[1], seed=seed, cam_near_xy=(PIN_UTAH[0] - 1250.0, PIN_UTAH[1] + 220.0))
            if 2 in plates:
                _render_plate_2(uw, out_dir, seed, copy_to_brain, report, utah_cached)
                gc.collect()
        if 3 in plates or 0 in plates:
            _render_plate_3(uw, out_dir, seed, copy_to_brain, report, do_render=(3 in plates))
            gc.collect()
        if 4 in plates or 0 in plates:
            _render_plate_4(uw, out_dir, seed, copy_to_brain, report, do_render=(4 in plates))
            gc.collect()
        if 5 in plates or 0 in plates:
            _render_plate_5(uw, out_dir, seed, copy_to_brain, report, do_render=(5 in plates))
            gc.collect()
        if 6 in plates:
            _render_plate_6(uw, out_dir, seed, copy_to_brain, report, utah_cached)
            gc.collect()

    (out_dir / "yomi_prime_atlas_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"YOMI PRIME PURE-GEOMETRY 10-PILLAR ATLAS COMPLETE -> {out_dir}", flush=True)
    return report
