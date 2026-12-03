#!/usr/bin/env python3
"""The yomi_prime atlas: seven plates of two panels from one 153.6 km world, in plain clay.

State on 2 Dec 2026, after the constructed landforms were deleted (docs/atlas_contract.md, step 0.6):

    1A karst, 3A caldera    the world as the cascade gives it, framed by stage_f/atlas_frame. No panel physics.
    1B, 2B, 3B, 4B, 6A      not built. Their builders made rock from formulas and are gone.
    2A canyon rim           the nested refinement found at the handover. Milestone M1 replaces it.
    4A, 5A, 5B, 6B          as found at the handover, apart from captions and the 4A water level. Each still
                            holds hand-placed cameras and constructed ground (5B coast and mountains, 6B apron).
                            They are listed debt until their milestones.

Captions name what a panel is. They carry no measurements and no claims.
"""
from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from physics.basalt_columns import build_columnar_basalt_cliff_mesh
from physics.fan_delta import build_coupled_fan_delta
from physics.glacial_fjord import refine_fjord_full_stack
from physics.ksh_dunes import KSHDuneConfig, run_ksh_dunes
from physics.nested_state import refine_canyon_nested
from stage_f import pure_renderer as PR
from stage_f.atlas_frame import PINS, RESOLUTION
from stage_f.atlas_sheet import render_world_views
from stage_f.yomi_prime_map import compose_2panel_plate, load_font, render_continent_map_plate
from volumetric.caves.dual_contour import write_ply_binary

SEA_LEVEL_M = 0.0

# Pins live in one table, stage_f/atlas_frame.py (docs/atlas_contract.md, rule R3).
PIN_KARST = PINS["1A"]
PIN_UTAH = PINS["2A"]
PIN_VOLC_SUMMIT = PINS["3A"]
PIN_VOLC_FLANK = PINS["3A_flank"]
PIN_FJORD = PINS["4A"]
PIN_FJORD_COAST = PINS["4B"]
PIN_ERG = PINS["5A"]
PIN_DELTA = PINS["5B"]


def _down2(H: np.ndarray, dx: float, ox: float, oy: float) -> dict:
    ny, nx = H.shape
    ny2, nx2 = ny // 2, nx // 2
    return {
        "dx": dx * 2.0,
        "H": H[: 2 * ny2, : 2 * nx2].reshape(ny2, 2, nx2, 2).mean(axis=(1, 3)),
        "ox": ox,
        "oy": oy,
    }


def _not_built_panel(path: Path) -> Path:
    """A blank panel that says so."""
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", RESOLUTION, (30, 32, 36))
    ImageDraw.Draw(im).text((RESOLUTION[0] // 2 - 70, RESOLUTION[1] // 2 - 14), "not built", fill=(150, 154, 162), font=load_font(30))
    im.save(path)
    return path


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
    print("=== [yomi_prime plate 1/6] karst pin: world as it is; cave not built ===", flush=True)
    p1_dir = out_dir / "pin1_karst"
    p1_dir.mkdir(parents=True, exist_ok=True)
    (_, p1_left), = render_world_views(uw, PIN_KARST, p1_dir, "p1_a_world")
    compose_2panel_plate(
        f"Yomi Prime pin 1, karst ({PIN_KARST[0]/1000:.1f} km, {PIN_KARST[1]/1000:.1f} km)",
        "A. World at the pin, no panel physics", p1_left,
        "B. Cave: not built", _not_built_panel(p1_dir / "p1_b_not_built.png"),
        out_dir / "yomi_prime_1_chinese_karst.png", copy_to_brain=copy_to_brain,
    )


def _render_plate_2(uw, out_dir: Path, seed: int, copy_to_brain: bool, report: dict, utah_nests: dict) -> None:
    print("=== [yomi_prime plate 2/6] canyon pin: handover nested refinement; alcove not built ===", flush=True)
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
    compose_2panel_plate(
        f"Yomi Prime pin 2, canyon rim ({PIN_UTAH[0]/1000:.1f} km, {PIN_UTAH[1]/1000:.1f} km)",
        "A. Canyon rim: nested refinement as found at the handover", p2_left,
        "B. Alcove: not built", _not_built_panel(p2_dir / "p2_b_not_built.png"),
        out_dir / "yomi_prime_2_utah_canyon.png", copy_to_brain=copy_to_brain,
    )


def _render_plate_3(uw, out_dir: Path, seed: int, copy_to_brain: bool, report: dict, do_render: bool) -> None:
    att_v = uw.attach_volumetric_features(PIN_VOLC_FLANK[0], PIN_VOLC_FLANK[1], span_m=1920.0, dx_m=7.5, max_alcoves=0, seed=505)
    report["pin3_volcanic"] = att_v.summary()
    if not do_render:
        return
    print("=== [yomi_prime plate 3/6] volcano pin: world as it is; lava tube not built ===", flush=True)
    p3_dir = out_dir / "pin3_volcanic"
    p3_dir.mkdir(parents=True, exist_ok=True)
    (_, p3_left), = render_world_views(uw, PIN_VOLC_SUMMIT, p3_dir, "p3_a_world")
    compose_2panel_plate(
        f"Yomi Prime pin 3, volcano ({PIN_VOLC_SUMMIT[0]/1000:.1f} km, {PIN_VOLC_SUMMIT[1]/1000:.1f} km)",
        "A. World at the pin, no panel physics", p3_left,
        "B. Lava tube: not built", _not_built_panel(p3_dir / "p3_b_not_built.png"),
        out_dir / "yomi_prime_3_volcanism.png", copy_to_brain=copy_to_brain,
    )


def _render_plate_4(uw, out_dir: Path, seed: int, copy_to_brain: bool, report: dict, do_render: bool) -> None:
    att_f = uw.attach_volumetric_features(PIN_FJORD[0], PIN_FJORD[1], span_m=1920.0, dx_m=7.5, max_alcoves=0, seed=505)
    report["pin4_fjord"] = att_f.summary()
    if not do_render:
        return
    print("=== [yomi_prime plate 4/6] fjord pin: handover glacial refinement; sea cave not built ===", flush=True)
    p4_dir = out_dir / "pin4_fjord"
    p4_dir.mkdir(parents=True, exist_ok=True)
    fjord = refine_fjord_full_stack(uw, PIN_FJORD[0], PIN_FJORD[1], sea_level=SEA_LEVEL_M, seed=seed)
    H240_f, ox240_f, oy240_f = uw.query_centered(240.0, PIN_FJORD[0], PIN_FJORD[1], 256, 256)
    H240_f = H240_f.astype(np.float64)
    rings_4a = _build_full_rings(fjord["0.46875"], fjord["1.875"], fjord["7.5"], fjord["30"], H240_f, ox240_f, oy240_f)

    p4_left = p4_dir / "p4_a_fjord.png"
    job4a = PR.build_clipmap_job(
        rings_4a, p4_left, p4_dir / "work_4a",
        cam_loc=[63400.0, 62800.0, SEA_LEVEL_M + 195.0],
        look_at=[61250.0, 66700.0, SEA_LEVEL_M + 310.0],
        lens_mm=30.0, samples=56, sun_az_deg=235.0, sun_el_deg=23.0, sun_energy=4.4, gi_strength=0.56, exposure=-0.75,
        water_z=SEA_LEVEL_M,
    )
    PR.render_job_sequential(job4a, p4_dir / "work_4a" / "job.json")
    compose_2panel_plate(
        f"Yomi Prime pin 4, fjord ({PIN_FJORD[0]/1000:.1f} km, {PIN_FJORD[1]/1000:.1f} km)",
        "A. Fjord: glacial refinement as found at the handover", p4_left,
        "B. Sea cave: not built", _not_built_panel(p4_dir / "p4_b_not_built.png"),
        out_dir / "yomi_prime_4_fjord_seacave.png", copy_to_brain=copy_to_brain,
    )
    report["pin4_fjord"].update({"u_exp_med": round(fjord["u_exp_med"], 2), "ice_max_m": round(fjord["ice_max_m"], 1)})


def _render_plate_5(uw, out_dir: Path, seed: int, copy_to_brain: bool, report: dict, do_render: bool) -> None:
    w9 = uw.world
    report["pin5_erg"] = {"center_m": list(PIN_ERG), "precip": round(w9.sample_field_world_m("precip_960", *PIN_ERG), 2), "macro_sand_m": round(w9.sample_field_world_m("sand_960", *PIN_ERG), 1)}
    report["pin6_delta"] = {"center_m": list(PIN_DELTA), "sediment_m": round(w9.sample_field_world_m("sediment_960", *PIN_DELTA), 1)}
    if not do_render:
        return
    print("=== [yomi_prime plate 5/6] dune and delta pins: as found at the handover ===", flush=True)
    p5_dir = out_dir / "pin5_erg_delta"
    p5_dir.mkdir(parents=True, exist_ok=True)
    rng_e = np.random.default_rng(seed)

    # Panel 5A: dune model in two passes, 15 m cells then 1.875 m cells (as found at the handover).
    h30_erg, ox30_e, oy30_e = uw.query_centered(30.0, PIN_ERG[0], PIN_ERG[1], 256, 256)
    h240_erg, ox240_e, oy240_e = uw.query_centered(240.0, PIN_ERG[0], PIN_ERG[1], 256, 256)
    h30_erg = h30_erg.astype(np.float64)
    h240_erg = h240_erg.astype(np.float64)
    h30_c = h30_erg[64:192, 64:192]
    hb1 = ndimage.zoom(ndimage.gaussian_filter(h30_c, sigma=2.0), 2.0, order=3)
    hb1_rel = 0.10 * (hb1 - float(hb1.min()))
    # Starting sand: 24 m plus smoothed noise (constructed; listed debt).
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
    # Second pass: 150 steps at 1.875 m cells.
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
    # Hand-placed camera and sun (listed debt).
    job5a = PR.build_clipmap_job(
        rings_5a, p5_left, p5_dir / "work_5a",
        cam_loc=[PIN_ERG[0] + 460.0, PIN_ERG[1] + 500.0, z_erg_cam],
        look_at=[PIN_ERG[0] - 620.0, PIN_ERG[1] - 620.0, z_erg_lk],
        lens_mm=30.0, samples=56, sun_az_deg=292.0, sun_el_deg=21.0, sun_energy=4.4, gi_strength=0.54, exposure=-0.72,
    )
    PR.render_job_sequential(job5a, p5_dir / "work_5a" / "job.json")

    # Panel 5B: fan and delta model at 5 m cells (as found at the handover),
    # set against mountains taken from near the fjord pin and reshaped by _coast_mtn_field (constructed; listed debt).
    fd = build_coupled_fan_delta(dx_m=5.0, seed=seed)
    H_fd = fd["H_5m"]            # 640x640 @ 5.0 m = 3.2 km (row 0 = fan apex, row 320 = coast, row 639 = deep bay)
    sub_pct = float(fd["subaerial_pct"])
    H_fd_n = H_fd[::-1, :].copy()

    # World ground near the fjord pin at 7.5, 30 and 240 m cells.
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
        # Shoreline from a sine and a parabola, gorge from a Gaussian (constructed; listed debt).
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
    # Smooth maximum of fan and mountains, blended by distance (constructed; listed debt).
    k_sm = 9.0
    h_smax = np.maximum(H_fd_n, H75_on_5) + k_sm * np.log1p(np.exp(-np.abs(H_fd_n - H75_on_5) / k_sm)) - k_sm * 0.693147
    w_mtn = np.clip((YY5 - 760.0) / 420.0, 0.0, 1.0)
    w_mtn = w_mtn * w_mtn * (3.0 - 2.0 * w_mtn)
    h_merged_5 = (1.0 - w_mtn) * H_fd_n + w_mtn * h_smax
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
f"Yomi Prime pins 5 and 6, dunes ({PIN_ERG[0]/1000:.1f} km) and fan delta ({PIN_DELTA[0]/1000:.1f} km)",
        "A. Dunes: dune model on a world basin, as found at the handover", p5_left,
        "B. Fan and delta: as found at the handover; the coast and mountains are constructed", p5_right,
        out_dir / "yomi_prime_5_erg_dunes_sgt_delta.png", copy_to_brain=copy_to_brain,
    )
    report["pin5_erg"].update({"dune_relief_m": round(float(sand_2.max()), 1), "med_slope_5a": round(st_5a["median"], 1)})
    report["pin6_delta"].update({"subaerial_pct": round(sub_pct, 1), "fan_max_m": round(float(fd["fan_max_m"]), 1)})


def _render_plate_6(uw, out_dir: Path, seed: int, copy_to_brain: bool, report: dict) -> None:
    print("=== [yomi_prime plate 6/6] arch not built; columnar basalt as found at the handover ===", flush=True)
    p6_dir = out_dir / "pin6_3d_rock"
    p6_dir.mkdir(parents=True, exist_ok=True)

    # Panel 6B: columnar basalt mesh (as found at the handover)
    # placed on world ground at the volcano flank pin.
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
    # Apron under the columns from a formula (constructed; listed debt).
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
        "Yomi Prime pins 2 and 3, rock volumes",
        "A. Arch: not built", _not_built_panel(p6_dir / "p6_a_not_built.png"),
        "B. Columnar basalt: mesh as found at the handover, on a constructed apron", p6_right,
        out_dir / "yomi_prime_6_fem_arch_hex_basalt.png", copy_to_brain=copy_to_brain,
    )
    report["plate6_3d_rock"] = {"basalt": stb}


def build_yomi_prime_atlas(
    out_dir: Path,
    seed: int = 42,
    copy_to_brain: bool = True,
    plates: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6),
) -> dict:
    """Render the chosen plates from the one yomi_prime world. The module docstring says what each panel is."""
    from stage_f.unified_world import UnifiedWorld

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict = {"world": "yomi_prime", "size": 160, "span_km": 153.6, "seed": int(seed), "renderer": "stage_f/pure_renderer.py"}

    print(f"=== loading the yomi_prime world (153.6 km, seed {seed}) ===", flush=True)
    with UnifiedWorld.from_preset("yomi_prime", size=160, seed=seed, mode_30m="unified_ane", g2_mode="ane") as uw:
        if 0 in plates:
            print("=== [yomi_prime plate 0] map and aerial view of the continent ===", flush=True)
            pins_xy = {"karst": PIN_KARST, "utah": PIN_UTAH, "volc": PIN_VOLC_SUMMIT, "fjord": PIN_FJORD, "erg": PIN_ERG, "delta": PIN_DELTA}
            render_continent_map_plate(uw, pins_xy, out_dir / "yomi_prime_0_continent_map.png", copy_to_brain=copy_to_brain)
            gc.collect()
        if 1 in plates or 0 in plates:
            _render_plate_1(uw, out_dir, seed, copy_to_brain, report, do_render=(1 in plates))
            gc.collect()
        if 2 in plates or 0 in plates:
            att_u = uw.attach_volumetric_features(PIN_UTAH[0], PIN_UTAH[1], span_m=1920.0, dx_m=7.5, max_alcoves=4, seed=505)
            report["pin2_utah"] = att_u.summary()
            if 2 in plates:
                utah_nests = refine_canyon_nested(uw, PIN_UTAH[0], PIN_UTAH[1], seed=seed, cam_near_xy=(PIN_UTAH[0] - 1250.0, PIN_UTAH[1] + 220.0))
                _render_plate_2(uw, out_dir, seed, copy_to_brain, report, utah_nests)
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
            _render_plate_6(uw, out_dir, seed, copy_to_brain, report)
            gc.collect()

    (out_dir / "yomi_prime_atlas_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"yomi_prime atlas plates written to {out_dir}", flush=True)
    return report
