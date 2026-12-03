#!/usr/bin/env python3
"""Refinement of the world's ground state around a pin, level by level, as found at the handover of 2 Dec 2026.

`refine_canyon_nested` takes the 30 m world, runs the trained nets down to 7.5, 1.875 and 0.47 m and runs the native
cliff solver after the first two. Its edges are held at the parent's heights and parent drainage area enters across
them. Its unit column was deleted at step 1.1 of docs/atlas_contract.md: the caller now passes the units. Its
solver constants, its own dip and fold (which are not the world's) and its `beds` callback are as found and untested;
steps 1.2 to 1.5 of the contract decide what stays.
"""
from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from physics import engine as PH


@dataclass
class NestedLevelState:
    dx_m: float
    ox_m: float
    oy_m: float
    h_bed: np.ndarray
    h_deb: np.ndarray
    h_blk: np.ndarray
    area_m2: np.ndarray
    unit_id: np.ndarray

    @property
    def h_total(self) -> np.ndarray:
        return self.h_bed + self.h_deb + self.h_blk


def _bilinear_resample(arr: np.ndarray, ox_src: float, oy_src: float, dx_src: float,
                       ox_dst: float, oy_dst: float, dx_dst: float, H_dst: int, W_dst: int) -> np.ndarray:
    """Exact cell-center bilinear interpolation from parent grid onto child grid."""
    xs = ox_dst + (np.arange(W_dst, dtype=np.float64) + 0.5) * dx_dst
    ys = oy_dst + (np.arange(H_dst, dtype=np.float64) + 0.5) * dx_dst
    fc = np.clip((xs - ox_src) / dx_src - 0.5, 0.0, arr.shape[1] - 1.0001)
    fr = np.clip((ys - oy_src) / dx_src - 0.5, 0.0, arr.shape[0] - 1.0001)
    RR, CC = np.meshgrid(fr, fc, indexing="ij")
    return ndimage.map_coordinates(arr.astype(np.float64), np.stack([RR.ravel(), CC.ravel()], axis=0), order=1, mode="nearest").reshape(H_dst, W_dst)


def _compute_border_inflow(parent: NestedLevelState, ox_c: float, oy_c: float, dx_c: float, H_c: int, W_c: int, z_child: np.ndarray) -> np.ndarray:
    """Inject upstream parent drainage area into child perimeter cells where parent rivers cross into the nest."""
    inflow = np.zeros((H_c, W_c), dtype=np.float64)
    a_p = _bilinear_resample(parent.area_m2, parent.ox_m, parent.oy_m, parent.dx_m, ox_c, oy_c, dx_c, H_c, W_c)
    # Conserve total discharge flux entering across each parent cell edge (divide by parent/child refinement ratio^2 for bilinear spread)
    ratio = max(1.0, parent.dx_m / dx_c)
    excess = np.maximum(a_p - 4.0 * parent.dx_m * parent.dx_m, 0.0) / (ratio * ratio)
    m_top = z_child[0, 1:-1] > z_child[1, 1:-1]
    inflow[1, 1:-1] += np.where(m_top, excess[0, 1:-1], 0.0)
    m_bot = z_child[-1, 1:-1] > z_child[-2, 1:-1]
    inflow[-2, 1:-1] += np.where(m_bot, excess[-1, 1:-1], 0.0)
    m_lft = z_child[1:-1, 0] > z_child[1:-1, 1]
    inflow[1:-1, 1] += np.where(m_lft, excess[1:-1, 0], 0.0)
    m_rgt = z_child[1:-1, -1] > z_child[1:-1, -2]
    inflow[1:-1, -2] += np.where(m_rgt, excess[1:-1, -1], 0.0)
    return inflow


def _outer_blend_mask(H: int, W: int, frac: float = 0.10, border_px: int = 0) -> np.ndarray:
    """Smooth C1 ramp from 0.0 on the outer border (and `border_px` collar) to 1.0 inward over `frac` of grid span."""
    margin_r = max(1.0, frac * float(H))
    margin_c = max(1.0, frac * float(W))
    rr = np.arange(H, dtype=np.float64)[:, None]
    cc = np.arange(W, dtype=np.float64)[None, :]
    dr = np.maximum(0.0, np.minimum(rr, (H - 1.0) - rr) - float(border_px))
    dc = np.maximum(0.0, np.minimum(cc, (W - 1.0) - cc) - float(border_px))
    tr = np.clip(dr / margin_r, 0.0, 1.0)
    tc = np.clip(dc / margin_c, 0.0, 1.0)
    t = np.minimum(tr, tc)
    return t * t * (3.0 - 2.0 * t)


def make_strat_beds_fn(
    units: list[PH.StratUnitSpec],
    dip_x: float = 0.004,
    dip_y: float = -0.003,
    fold_amp_m: float = 8.0,
    fold_wl_m: float = 6400.0,
    fold_az_rad: float = 0.38,
):
    """Return a `beds(h_tile, ox_m, oy_m, dx_m)` callback built from the cliff units of `units`.

    As found at the handover. It is not the statistic the nets were trained on (the share of ground steeper than
    50 degrees in each 15 m elevation bin). Step 1.2 of docs/atlas_contract.md checks it and decides.
    """
    ca, sa = math.cos(fold_az_rad), math.sin(fold_az_rad)
    k_fold = (2.0 * math.pi / max(fold_wl_m, 100.0)) if fold_amp_m != 0.0 else 0.0
    cliff_bands = [(u.z_bot_m, u.z_top_m) for u in units if u.is_cliff]

    def _beds(h_tile: np.ndarray, ox_m: float, oy_m: float, dx_m: float) -> np.ndarray:
        H, W = h_tile.shape
        xs = ox_m + (np.arange(W, dtype=np.float64) + 0.5) * dx_m
        ys = oy_m + (np.arange(H, dtype=np.float64) + 0.5) * dx_m
        XX, YY = np.meshgrid(xs, ys)
        z_s = h_tile.astype(np.float64) - (dip_x * XX + dip_y * YY)
        if k_fold > 0.0:
            z_s = z_s - fold_amp_m * np.sin(k_fold * (XX * ca + YY * sa))
        # Also include local steep slope fraction (>=48 deg, exact `lv_walk` training target `03_recovered_scouts.md:370`)
        gy, gx = np.gradient(h_tile.astype(np.float64), dx_m)
        sl_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
        out = np.zeros((H, W), dtype=np.float32)
        for zb, zt in cliff_bands:
            # Smooth 4 m vertical transition across stratigraphic cliff boundaries
            in_band = np.clip((z_s - (zb - 4.0)) / 8.0, 0.0, 1.0) * np.clip(((zt + 4.0) - z_s) / 8.0, 0.0, 1.0)
            out = np.maximum(out, (0.78 * in_band).astype(np.float32))
        # Weight cliff bands slightly stronger on slopes > 12 deg so flat mesa tops stay crisp & tabular!
        sl_gate = np.clip((sl_deg - 10.0) / 18.0, 0.15, 1.0).astype(np.float32)
        return np.clip(out * sl_gate, 0.0, 1.0)

    return _beds


def refine_canyon_nested(
    uw,
    cx: float,
    cy: float,
    units: list[PH.StratUnitSpec],
    seed: int = 42,
    cam_near_xy: tuple[float, float] | None = None,
) -> dict[float, NestedLevelState]:
    """Refine the ground around (cx, cy) from the 30 m world down to 7.5, 1.875 and 0.47 m.

    Each finer level comes from the trained net for that step, fed the level above. The native cliff solver runs
    after the 7.5 m and 1.875 m nets with `units` as its rock column. The comments below are the previous agent's
    and describe intent, not tested behaviour.
    """
    N30 = 512
    H30_init, ox30, oy30 = uw.query_centered(30.0, cx, cy, N30, N30)
    H30_init = H30_init.astype(np.float64)

    # Extract exact 192x192 @ 30 m subgrid covering the 768x768 @ 7.5 m (5.76 km) nest!
    N75 = 768
    sp75 = N75 * 7.5
    ox75 = cx - 0.5 * sp75
    oy75 = cy - 0.5 * sp75
    r0_30 = int(round((oy75 - oy30) / 30.0))
    c0_30 = int(round((ox75 - ox30) / 30.0))
    m_30 = N75 // 4  # 192 cells @ 30 m
    H30_sub = H30_init[r0_30 : r0_30 + m_30, c0_30 : c0_30 + m_30].copy()

    # Solver constants as found at the handover. None has been checked against a source.
    common_kw = dict(
        m_area=0.50,
        g_dep=0.82,
        k_sed_mult=4.4,
        h_star_m=0.65,
        w_boulder_rate=6.5e-4,
        d_creep=0.0024,
        sc_debris=0.560,
        sc_boulder=0.640,
        undercut_thresh_m=1.4,
        debris_buttress_m=6.6,
        cliff_retreat_k=0.0032,
        joint_erode_boost=2.4,
        dip_x=0.004,
        dip_y=-0.003,
        fold_amp_m=8.0,
        fold_wl_m=6400.0,
        fold_az_rad=0.38,
        joint_az_rad=0.45,
        creep_substeps=6,
        fix_border=True,
        seed=seed,
    )
    beds_fn = make_strat_beds_fn(units, dip_x=0.004, dip_y=-0.003, fold_amp_m=8.0, fold_wl_m=6400.0, fold_az_rad=0.38)

    # ---- Stage 4 (30 m -> 7.5 m): ANE `lv75` FULL SIGNAL -> Physical `yomi_cliff_bench` Evolution ----
    t0 = time.perf_counter()
    H75_ane = uw.streamer.upsample_parent_75(H30_sub, ox75, oy75, family="canyon", beds_75_fn=beds_fn).astype(np.float64)
    t_ane75 = time.perf_counter() - t0
    t0 = time.perf_counter()
    res75 = PH.run_cliff_bench(
        H75_ane, dx_m=7.5, units=units,
        cfg=PH.CliffBenchConfig(steps=150, dt_yr=1800.0, **common_kw),
        ox_m=ox75, oy_m=oy75,
    )
    st75 = NestedLevelState(
        dx_m=7.5, ox_m=ox75, oy_m=oy75,
        h_bed=res75["h_bed"], h_deb=res75["h_deb"], h_blk=res75["h_blk"],
        area_m2=res75["area_m2"], unit_id=res75["unit_id"],
    )
    print(f"  [Level 7.5m] ANE lv75 ({t_ane75:.1f}s) + Cliff-Bench ({time.perf_counter()-t0:.1f}s) | z=[{st75.h_total.min():.0f},{st75.h_total.max():.0f}]m | deb={st75.h_deb.max():.1f}m | blk={st75.h_blk.max():.1f}m", flush=True)

    # Sync evolved 7.5 m core cleanly back into `H30_init` (exact 4x average -> zero clipmap seam!)
    H30_sync = H30_init.copy()
    sub30 = st75.h_total.reshape(N75 // 4, 4, N75 // 4, 4).mean(axis=(1, 3))
    if 0 <= r0_30 and r0_30 + m_30 <= N30 and 0 <= c0_30 and c0_30 + m_30 <= N30:
        H30_sync[r0_30 : r0_30 + m_30, c0_30 : c0_30 + m_30] = sub30
    st30 = NestedLevelState(
        dx_m=30.0, ox_m=ox30, oy_m=oy30,
        h_bed=H30_sync, h_deb=np.zeros_like(H30_sync), h_blk=np.zeros_like(H30_sync),
        area_m2=np.full_like(H30_sync, 900.0), unit_id=np.zeros_like(H30_sync, dtype=np.int32),
    )

    # ---- Stage 5 (7.5 m -> 1.875 m): ANE `lv_walk` Pass 1 FULL SIGNAL -> Short Physical Restore Pass! ----
    # Covers a generous 3.84 km x 3.84 km (2048x2048? Keep 1536x1536 = 2.88 km -> 384x384 @ 7.5m -> fast 3.5s ANE!)
    t0 = time.perf_counter()
    N18_p = 320  # 320 * 7.5m = 2.40 km -> 1280x1280 @ 1.875 m!
    N18 = N18_p * 4
    r0_75 = (N75 - N18_p) // 2
    c0_75 = (N75 - N18_p) // 2
    ox18 = ox75 + c0_75 * 7.5
    oy18 = oy75 + r0_75 * 7.5
    H75_sub = st75.h_total[r0_75 : r0_75 + N18_p, c0_75 : c0_75 + N18_p]
    H18_ane = uw.streamer.upsample_parent_walk(
        H75_sub, dx_fine=1.875, ox_m=ox18, oy_m=oy18, family="canyon", amount=None, beds_fine_fn=beds_fn,
    ).astype(np.float64)
    t_ane18 = time.perf_counter() - t0

    # Split ANE surface back onto carried physical debris/boulder thicknesses so short restore pass preserves
    # all real 1 m LiDAR micro-rills & rock ribs while restoring exact cliff edges, debris repose & drainage!
    # Blend the outer 10% smoothly onto the 7.5 m parent before & after restore so there is ZERO border step seam!
    t0 = time.perf_counter()
    w18 = _outer_blend_mask(N18, N18, frac=0.10, border_px=4)
    hp18 = _bilinear_resample(st75.h_total, ox75, oy75, 7.5, ox18, oy18, 1.875, N18, N18)
    H18_ane = w18 * H18_ane + (1.0 - w18) * hp18
    hd18 = _bilinear_resample(st75.h_deb, ox75, oy75, 7.5, ox18, oy18, 1.875, N18, N18)
    hk18 = _bilinear_resample(st75.h_blk, ox75, oy75, 7.5, ox18, oy18, 1.875, N18, N18)
    hb18 = H18_ane - hd18 - hk18
    inf18 = _compute_border_inflow(st75, ox18, oy18, 1.875, N18, N18, H18_ane)
    res18 = PH.run_cliff_bench(
        hb18, dx_m=1.875, units=units,
        cfg=PH.CliffBenchConfig(steps=12, dt_yr=220.0, **common_kw),
        ox_m=ox18, oy_m=oy18, h_deb=hd18, h_blk=hk18, inflow_area=inf18,
    )
    hb18_p = _bilinear_resample(st75.h_bed, ox75, oy75, 7.5, ox18, oy18, 1.875, N18, N18)
    st18 = NestedLevelState(
        dx_m=1.875, ox_m=ox18, oy_m=oy18,
        h_bed=w18 * res18["h_bed"] + (1.0 - w18) * hb18_p,
        h_deb=w18 * res18["h_deb"] + (1.0 - w18) * hd18,
        h_blk=w18 * res18["h_blk"] + (1.0 - w18) * hk18,
        area_m2=res18["area_m2"], unit_id=res18["unit_id"],
    )
    print(f"  [Level 1.875m] ANE lv_walk ({t_ane18:.1f}s) + Restore ({time.perf_counter()-t0:.1f}s) | 1280x1280 (2.40km) | z=[{st18.h_total.min():.0f},{st18.h_total.max():.0f}]m", flush=True)

    # Sync evolved 1.875 m back into 7.5 m parent so ring boundaries match seamlessly!
    st75.h_bed[r0_75 : r0_75 + N18_p, c0_75 : c0_75 + N18_p] = st18.h_bed.reshape(N18_p, 4, N18_p, 4).mean(axis=(1, 3))
    st75.h_deb[r0_75 : r0_75 + N18_p, c0_75 : c0_75 + N18_p] = st18.h_deb.reshape(N18_p, 4, N18_p, 4).mean(axis=(1, 3))
    st75.h_blk[r0_75 : r0_75 + N18_p, c0_75 : c0_75 + N18_p] = st18.h_blk.reshape(N18_p, 4, N18_p, 4).mean(axis=(1, 3))

    # ---- Stage 6 (1.875 m -> 0.46875 m): ANE `lv_walk` Pass 2 FULL SIGNAL on foreground 480 m x 480 m nest! ----
    t0 = time.perf_counter()
    N05_p = 256  # 256 * 1.875m = 480 m -> 1024x1024 @ 0.46875 m!
    N05 = N05_p * 4
    if cam_near_xy is not None:
        c0_18 = int(np.clip(round((cam_near_xy[0] - ox18) / 1.875) - N05_p // 2, 0, N18 - N05_p))
        r0_18 = int(np.clip(round((cam_near_xy[1] - oy18) / 1.875) - N05_p // 2, 0, N18 - N05_p))
    else:
        r0_18 = (N18 - N05_p) // 2
        c0_18 = (N18 - N05_p) // 2
    ox05 = ox18 + c0_18 * 1.875
    oy05 = oy18 + r0_18 * 1.875
    H18_sub = st18.h_total[r0_18 : r0_18 + N05_p, c0_18 : c0_18 + N05_p]
    H05_ane = uw.streamer.upsample_parent_walk(
        H18_sub, dx_fine=0.46875, ox_m=ox05, oy_m=oy05, family="canyon", amount=None, beds_fine_fn=beds_fn,
    ).astype(np.float64)
    # Blend outer 10% of the 0.469 m nest smoothly into the 1.875 m parent to eliminate any serrated crest seam!
    w05 = _outer_blend_mask(N05, N05, frac=0.10)
    H05_parent = _bilinear_resample(st18.h_total, ox18, oy18, 1.875, ox05, oy05, 0.46875, N05, N05)
    H05_blend = w05 * H05_ane + (1.0 - w05) * H05_parent
    st05 = NestedLevelState(
        dx_m=0.46875, ox_m=ox05, oy_m=oy05,
        h_bed=H05_blend, h_deb=np.zeros_like(H05_blend), h_blk=np.zeros_like(H05_blend),
        area_m2=np.full_like(H05_blend, 0.22), unit_id=np.zeros_like(H05_blend, dtype=np.int32),
    )
    print(f"  [Level 0.469m] ANE lv_walk Pass 2 ({time.perf_counter()-t0:.1f}s) | 1024x1024 (480m) | z=[{st05.h_total.min():.0f},{st05.h_total.max():.0f}]m", flush=True)

    return {30.0: st30, 7.5: st75, 1.875: st18, 0.46875: st05}
