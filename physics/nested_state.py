#!/usr/bin/env python3
"""Multi-Scale Nested Physical State Refinement (`physics/nested_state.py`).

Implements `02_replacements.md` Section 1 & Section 2:
  - Refines the world's physical state `(h_bed, h_deb, h_blk, area)` along the cascade's own lattice
    (`240 -> 30 -> 7.5 -> 1.875 m`) around any world pin, starting from the real `yomi_prime` world!
  - Fixed Dirichlet elevations on nest borders + parent boundary drainage area injection (`inflow_area`)
    where parent rivers cross the nest perimeter.
  - ONE physical stratigraphic column (`StratUnitSpec` in `log10 K`, `is_cliff`, `w0`, thickness-scaled
    `joint_spacing_m`) re-evaluated at the current bedrock surface on every step.
  - Zero per-panel sine joints, zero synthetic `x_tr` trenches, zero `ane_*_fin` high-pass textures.

Usage:
    /Users/krisalberic/Code/Pilgrim/build/td-venv/bin/python -u physics/nested_state.py --prove-2a
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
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


def utah_pin_column(z_rim_m: float = 2260.0) -> list[PH.StratUnitSpec]:
    """Colorado Plateau stratigraphic column anchored to actual tabular mesa rim `z_rim_m` (`yomi_prime` Utah plateau).

    Calibrated to Ward, Berlin & Anderson (2011), BlockLab (2019), and Roering et al. (1999) (`03_recovered_scouts.md` §3):
      - Massive sheer WingateCap (`108 m` thick, `log10 K = -7.10`, NO slope limit) keeps tabular plateau dead-flat (`<10 deg`).
      - Soft Chinle & Moenkopi shales (`25-33 deg` sculpted talus slopes) broken by crisp, resistant sandstone ledge ribs
        (`BlackLedge`, `MossBack`, `Shinarump`) poking horizontally out of the talus apron!
      - Wide resistant `WhiteRim` (`65 m`) & `CedarMesa` (`280 m`) lower sandstone benches arrest valley incision into
        broad flat inner canyon shelves matching Dead Horse Point / Island in the Sky (`<10 deg ~ 28-37%`, `40-60 ~ 11-15%`).
    """
    r = float(z_rim_m)
    return [
        PH.StratUnitSpec("CedarMesa",  r - 1250.0, r - 545.0, log10_k=-7.20, is_cliff=True,  w0_m_yr=0.000001, joint_spacing_m=64.0,  parting_m=2.2, boulder_frac=0.58),
        PH.StratUnitSpec("OrganRock",  r - 545.0,  r - 415.0, log10_k=-4.95, is_cliff=False, w0_m_yr=0.0060,   joint_spacing_m=2.0,   parting_m=0.3, boulder_frac=0.10),
        PH.StratUnitSpec("WhiteRim",   r - 415.0,  r - 350.0, log10_k=-7.15, is_cliff=True,  w0_m_yr=0.000001, joint_spacing_m=56.0,  parting_m=2.0, boulder_frac=0.60),
        PH.StratUnitSpec("Moenkopi",   r - 350.0,  r - 310.0, log10_k=-4.95, is_cliff=False, w0_m_yr=0.0060,   joint_spacing_m=2.0,   parting_m=0.3, boulder_frac=0.10),
        PH.StratUnitSpec("Shinarump",  r - 310.0,  r - 296.0, log10_k=-6.60, is_cliff=True,  w0_m_yr=0.000008, joint_spacing_m=18.0,  parting_m=1.0, boulder_frac=0.48),
        PH.StratUnitSpec("ChinleLo",   r - 296.0,  r - 244.0, log10_k=-4.95, is_cliff=False, w0_m_yr=0.0060,   joint_spacing_m=2.0,   parting_m=0.3, boulder_frac=0.10),
        PH.StratUnitSpec("MossBack",   r - 244.0,  r - 226.0, log10_k=-6.72, is_cliff=True,  w0_m_yr=0.000005, joint_spacing_m=22.0,  parting_m=1.2, boulder_frac=0.52),
        PH.StratUnitSpec("ChinleMid",  r - 226.0,  r - 178.0, log10_k=-4.95, is_cliff=False, w0_m_yr=0.0060,   joint_spacing_m=2.0,   parting_m=0.3, boulder_frac=0.10),
        PH.StratUnitSpec("BlackLedge", r - 178.0,  r - 166.0, log10_k=-6.52, is_cliff=True,  w0_m_yr=0.000010, joint_spacing_m=16.0,  parting_m=0.9, boulder_frac=0.45),
        PH.StratUnitSpec("ChinleHi",   r - 166.0,  r - 108.0, log10_k=-4.95, is_cliff=False, w0_m_yr=0.0060,   joint_spacing_m=2.0,   parting_m=0.3, boulder_frac=0.10),
        PH.StratUnitSpec("WingateCap", r - 108.0,  r + 600.0, log10_k=-7.10, is_cliff=True,  w0_m_yr=0.000001, joint_spacing_m=78.0,  parting_m=3.2, boulder_frac=0.62),
    ]


def make_strat_beds_fn(
    units: list[PH.StratUnitSpec],
    dip_x: float = 0.004,
    dip_y: float = -0.003,
    fold_amp_m: float = 8.0,
    fold_wl_m: float = 6400.0,
    fold_az_rad: float = 0.38,
):
    """Return a `beds(h_tile, ox_m, oy_m, dx_m)` callback matching `lv75` / `lv_walk`'s cliff-band training contract.

    Evaluates the EXACT same physical stratigraphic column (`is_cliff` units with structural dip & fold) so the
    unchanged Core ML ANE weights receive true cliff elevation bands instead of synthetic sine stripes.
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
    units: list[PH.StratUnitSpec] | None = None,
    seed: int = 42,
    cam_near_xy: tuple[float, float] | None = None,
) -> dict[float, NestedLevelState]:
    """FULL TOP-DOWN STACK (`960 -> 240 -> 30 -> 7.5 -> 1.875 -> 0.469 m`) around a `yomi_prime` canyon pin!

    Follows `02_replacements.md` Section 1 verbatim:
      - Parent `30 m` comes from `960 m -> G2 240 m -> lv30 30 m`.
      - `7.5 m` comes from `lv75_v5_pure_s1_dyn` (full signal, real stratigraphic `beds`) -> `yomi_cliff_bench` evolution.
      - `1.875 m` comes from `lv_walk_v5_s1_dyn` Pass 1 (full signal fed physically refined `7.5 m`!) -> short `yomi_cliff_bench` restore pass.
      - `0.46875 m` comes from `lv_walk_v5_s1_dyn` Pass 2 (full signal fed physically refined `1.875 m`!) for foreground micro-detail!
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

    if units is None:
        # Anchor WingateCap cleanly to the tabular plateau rim elevation (p72 of the 30 m plateau-canyon window!)
        z_rim = float(np.percentile(H30_sub, 72))
        units = utah_pin_column(z_rim_m=z_rim)
        print(f"  [Utah Stratigraphy] Anchored WingateCap base={z_rim-108:.0f}m (rim={z_rim:.0f}m, MossBack={z_rim-244:.0f}..{z_rim-226:.0f}m, WhiteRim={z_rim-415:.0f}..{z_rim-350:.0f}m, CedarMesa<{z_rim-545:.0f}m)", flush=True)

    common_kw = dict(
        m_area=0.50,
        g_dep=0.82,             # Keep debris aprons thin enough to expose BlackLedge/MossBack/Shinarump sandstone ribs!
        k_sed_mult=4.4,         # Carve crisp fine rills through debris skirt & strip loose scree off horizontal ribs!
        h_star_m=0.65,
        w_boulder_rate=6.5e-4,  # Ward 2011 balance: thin 2-8 m boulder armour without burying plinth!
        d_creep=0.0024,         # Lower Roering creep prevents over-smoothing Chinle/Moenkopi talus slopes!
        sc_debris=0.560,        # tan(29.2 deg) authentic Colorado Plateau talus/shale apron!
        sc_boulder=0.640,       # tan(32.6 deg) coarser fallen Wingate boulder talus!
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


def _hillshade_topdown(h: np.ndarray, dx: float, az: float = 315.0, alt: float = 45.0) -> np.ndarray:
    gy, gx = np.gradient(h, dx)
    azr, altr = math.radians(az), math.radians(alt)
    nx, ny, nz = -gx, -gy, np.ones_like(h)
    n = np.sqrt(nx * nx + ny * ny + nz * nz)
    lx, ly, lz = math.sin(azr) * math.cos(altr), math.cos(azr) * math.cos(altr), math.sin(altr)
    return np.clip((nx * lx + ny * ly + nz * lz) / n, 0.0, 1.0)


def prove_2a_vs_deadhorse(out_dir: Path) -> None:
    """Step 3 Proof: Nested physical 2A at PIN_UTAH vs REAL USGS 3DEP Dead Horse Point (10 m slope bands + top-down + pure clay)."""
    from stage_f import pure_renderer as PR
    from stage_f.unified_world import UnifiedWorld

    out_dir.mkdir(parents=True, exist_ok=True)
    # Real tabular Utah plateau rim site in `yomi_prime` (exact rim boundary: ~40% dead-flat mesa + ~60% scalloped Wingate canyon!)
    PIN_UTAH = (104600.0, 127000.0)

    # 1) Real Dead Horse Point reference (already on disk)
    H_dhp, ox_d, oy_d = PR.load_3dep_window(PR.DEFAULT_3DEP_MOAB, 38.470, -109.740, span_m=12000.0, dx_m=10.0)
    st_dhp = PR.slope_band_stats(H_dhp, 10.0)

    # 2) FULL TOP-DOWN STACK (`960 -> 240 -> 30 -> 7.5 -> 1.875 -> 0.469 m`) on real `yomi_prime` PIN_UTAH!
    with UnifiedWorld.from_preset("yomi_prime", size=160, seed=42, mode_30m="unified_ane", g2_mode="ane") as uw:
        nests = refine_canyon_nested(uw, PIN_UTAH[0], PIN_UTAH[1], seed=42, cam_near_xy=(PIN_UTAH[0] - 450.0, PIN_UTAH[1] + 80.0))
        H240, ox240, oy240 = uw.query_centered(240.0, PIN_UTAH[0], PIN_UTAH[1], 256, 256)
        H240 = H240.astype(np.float64)

    st30 = nests[30.0]
    st75 = nests[7.5]
    st18 = nests[1.875]
    st05 = nests[0.46875]

    st_2a = PR.slope_band_stats(st75.h_total, 7.5)
    print(f"\n{'terrain (10 m grid)':<38} {'relief':>6} {'median':>7} {'<10':>6} {'10-25':>6} {'25-40':>6} {'40-60':>6} {'>60':>6}")
    print(PR.format_slope_row("REAL 3DEP Dead Horse Point (10 m)", st_dhp))
    print(PR.format_slope_row("STEP-3 NESTED 2A PIN_UTAH (7.5->10 m)", st_2a))

    # 3) Top-down 10 m NW-315 hillshade comparison (3.84 km x 3.84 km exact match to Fable's real_vs_2A_10m.png!)
    n384 = 384
    r0d = (H_dhp.shape[0] - n384) // 2
    c0d = (H_dhp.shape[1] - n384) // 2
    dhp_10 = H_dhp[r0d : r0d + n384, c0d : c0d + n384]
    h2a_10_full = ndimage.zoom(ndimage.gaussian_filter(st75.h_total, 0.5 / 0.75, mode="nearest"), 0.75, order=1, mode="nearest")
    r0u = (h2a_10_full.shape[0] - n384) // 2
    c0u = (h2a_10_full.shape[1] - n384) // 2
    u2a_10 = h2a_10_full[r0u : r0u + n384, c0u : c0u + n384]

    hs_d = (30 + 210 * _hillshade_topdown(dhp_10, 10.0)[::-1]).clip(0, 255).astype(np.uint8)
    hs_u = (30 + 210 * _hillshade_topdown(u2a_10, 10.0)[::-1]).clip(0, 255).astype(np.uint8)
    im_d = Image.fromarray(hs_d).resize((n384 * 2, n384 * 2), Image.NEAREST).convert("RGB")
    im_u = Image.fromarray(hs_u).resize((n384 * 2, n384 * 2), Image.NEAREST).convert("RGB")
    p_td_d = out_dir / "td_real_dhp.png"; im_d.save(p_td_d)
    p_td_u = out_dir / "td_nested_2a.png"; im_u.save(p_td_u)
    PR.stitch_side_by_side(
        [
            (f"REAL USGS 3DEP Dead Horse Point 10m (med={st_dhp['median']:.1f}, <10={st_dhp['lt10']:.0f}%, 25-40={st_dhp['b25_40']:.0f}%, 40-60={st_dhp['b40_60']:.0f}%, >60={st_dhp['gt60']:.1f}%)", p_td_d),
            (f"NESTED PHYSICAL 2A PIN_UTAH 10m (med={st_2a['median']:.1f}, <10={st_2a['lt10']:.0f}%, 25-40={st_2a['b25_40']:.0f}%, 40-60={st_2a['b40_60']:.0f}%, >60={st_2a['gt60']:.1f}%)", p_td_u),
        ],
        out_dir / "step3_topdown_2A_vs_deadhorse.png",
        "STEP 3 TOP-DOWN 10m (3.84 km) — REAL DEAD HORSE POINT vs NESTED PHYSICAL CLIFF-AND-BENCH (ZERO STAMPS)",
    )

    # 4) Pure-geometry 3D clipmap render of Nested 2A right beside existing REAL 3DEP Dead Horse Point pure clay!
    def _down2(H: np.ndarray, dx: float, ox: float, oy: float):
        ny, nx = H.shape
        ny2, nx2 = ny // 2, nx // 2
        return {"dx": dx * 2.0, "H": H[: 2 * ny2, : 2 * nx2].reshape(ny2, 2, nx2, 2).mean(axis=(1, 3)), "ox": ox, "oy": oy}

    ring_levels = [
        {"dx": 0.46875, "H": st05.h_total, "ox": st05.ox_m, "oy": st05.oy_m},
        _down2(st05.h_total, 0.46875, st05.ox_m, st05.oy_m),
        {"dx": 1.875, "H": st18.h_total, "ox": st18.ox_m, "oy": st18.oy_m},
        _down2(st18.h_total, 1.875, st18.ox_m, st18.oy_m),
        {"dx": 7.5, "H": st75.h_total, "ox": st75.ox_m, "oy": st75.oy_m},
        _down2(st75.h_total, 7.5, st75.ox_m, st75.oy_m),
        {"dx": 30.0, "H": st30.h_total, "ox": st30.ox_m, "oy": st30.oy_m},
        {"dx": 240.0, "H": H240, "ox": ox240, "oy": oy240},
    ]
    # Render REAL 1 m USGS 3DEP Island in the Sky / Shafer Canyon (from `USGS_1M_12_x60y426_UT_WestEast_B22.tif`)
    # through the EXACT same pure-clay clipmap renderer (1 m -> 2 m -> 4 m -> 8 m rings, ZERO bump/AO/mist!)
    tif_1m = REPO / "build" / "test_3dep_1m" / "dead_horse_point" / "USGS_1M_12_x60y426_UT_WestEast_B22.tif"
    ref_1m_png = out_dir / "ref_1m_3dep_island_sky_pure.png"
    if tif_1m.exists() and not ref_1m_png.exists():
        # Read 10 km full tile downsampled to 2 m (for far/mid) + 1.5 km native 1 m patch around overlook!
        H_1m_near, ox_1n, oy_1n = PR.load_3dep_1m_utm(tif_1m, center_xy_frac=(0.50, 0.52), span_m=2048.0, dx_m=1.0)
        H_1m_full, ox_1f, oy_1f = PR.load_3dep_1m_utm(tif_1m, center_xy_frac=(0.50, 0.50), span_m=9600.0, dx_m=4.0)
        st_1m = PR.slope_band_stats(H_1m_full, 4.0)
        print(PR.format_slope_row("REAL 1m 3DEP Shafer/IslandSky (4->10m)", st_1m))
        rings_1m = [
            {"dx": 1.0, "H": H_1m_near, "ox": ox_1n, "oy": oy_1n},
            _down2(H_1m_near, 1.0, ox_1n, oy_1n),
            {"dx": 4.0, "H": H_1m_full, "ox": ox_1f, "oy": oy_1f},
            _down2(H_1m_full, 4.0, ox_1f, oy_1f),
        ]
        # Place camera above the southern canyon looking N across the sheer 1 m Wingate cliffs!
        z_rim_1 = float(np.percentile(H_1m_full, 88))
        z_fl_1 = float(np.percentile(H_1m_full, 15))
        job_1m = PR.build_clipmap_job(
            rings_1m, ref_1m_png, out_dir / "work_1m_ref",
            cam_loc=[-400.0, -2200.0, z_rim_1 + 190.0], look_at=[100.0, 900.0, z_fl_1 + 130.0],
            lens_mm=28.0, samples=48, sun_az_deg=295.0, sun_el_deg=26.0, sun_energy=4.2, gi_strength=0.58, exposure=-0.75,
        )
        dt_1m = PR.render_job_sequential(job_1m, out_dir / "work_1m_ref" / "job.json")
        print(f"  Rendered REAL 1m 3DEP Island in the Sky in {dt_1m:.1f}s -> {ref_1m_png}", flush=True)

    # Frame camera out over the lower western canyon looking ESE straight across the sheer scalloped Wingate cliffs & plateau rim!
    z_rim_u = float(np.percentile(st75.h_total, 82))
    z_fl_u = float(np.percentile(st75.h_total, 10))
    # Auto-pick the deepest canyon cell on the W/NW side (`x < cx - 1000`) and aim toward the sheer rim face on the E/SE side!
    xs75 = st75.ox_m + (np.arange(st75.h_total.shape[1]) + 0.5) * 7.5
    ys75 = st75.oy_m + (np.arange(st75.h_total.shape[0]) + 0.5) * 7.5
    XX75, YY75 = np.meshgrid(xs75, ys75)
    west_cyn = (XX75 < PIN_UTAH[0] - 800.0) & (XX75 > PIN_UTAH[0] - 2400.0) & (np.abs(YY75 - PIN_UTAH[1]) < 1600.0)
    if west_cyn.any():
        idx_lo = int(np.argmin(np.where(west_cyn, st75.h_total, 1e9)))
        ri_lo, ci_lo = np.unravel_index(idx_lo, st75.h_total.shape)
        cam_x, cam_y = float(xs75[ci_lo]), float(ys75[ri_lo])
    else:
        cam_x, cam_y = PIN_UTAH[0] - 1800.0, PIN_UTAH[1] + 600.0
    cam_u = [cam_x, cam_y, z_rim_u + 120.0]
    look_u = [PIN_UTAH[0] + 600.0, PIN_UTAH[1] - 350.0, z_fl_u + 0.48 * (z_rim_u - z_fl_u)]
    png_u = out_dir / "step3_nested_2A_pure.png"
    job_u = PR.build_clipmap_job(
        ring_levels, png_u, out_dir / "work_nested_2a",
        cam_loc=cam_u, look_at=look_u, lens_mm=28.0, samples=48,
        sun_az_deg=215.0, sun_el_deg=25.0, sun_energy=4.2, gi_strength=0.56, exposure=-0.75,
    )
    dt_u = PR.render_job_sequential(job_u, out_dir / "work_nested_2a" / "job.json")
    print(f"  Rendered STEP-3 NESTED 2A in {dt_u:.1f}s -> {png_u}", flush=True)

    ref_use = ref_1m_png if ref_1m_png.exists() else (REPO / "build" / "pure_baselines" / "ref_3dep_dead_horse_point_pure.png")
    if ref_use.exists():
        PR.stitch_side_by_side(
            [
                (f"REAL 1m USGS 3DEP Island in the Sky / Dead Horse (pure clay, 0 effects)", ref_use),
                (f"STEP-3 NESTED PHYSICAL 2A PIN_UTAH (pure clay, 0 effects, med={st_2a['median']:.1f}deg, <10={st_2a['lt10']:.0f}%, >60={st_2a['gt60']:.1f}%)", png_u),
            ],
            out_dir / "step3_3d_2A_vs_deadhorse.png",
            "STEP 3 PURE GEOMETRY CLAY — REAL 1m USGS 3DEP vs NESTED PHYSICAL CLIFF-AND-BENCH",
        )
        print(f"Wrote 3D comparison plate: {out_dir / 'step3_3d_2A_vs_deadhorse.png'}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prove-2a", action="store_true")
    ap.add_argument("--out-dir", default=str(REPO / "build" / "step3_proof"))
    args = ap.parse_args()
    if args.prove_2a:
        prove_2a_vs_deadhorse(Path(args.out_dir))


if __name__ == "__main__":
    main()
