#!/usr/bin/env python3
"""Yomi-Terrain 2026 SOTA Native C++17 Physical World-Building Engine (`physics/engine.py`).

Self-compiles `physics/native/yomi_physics.cpp` -> `build/physics/libyomi_physics.dylib` with `-O3 -mcpu=native -std=c++17 -pthread`
and exposes clean NumPy interfaces for all 10 physical world-building pillars (working alongside `volumetric/caves/engine.py`
for Pillar 3 karst/aquifer hydrogeology and `stage_f/infinite_streamer.py` for ANE multi-scale synthesis):
  1. 3D Structural Geology & Lithology (`eval_lithology_surface`, `eval_lithology_volume`)
  2. Momentum-Conserving Stochastic Geomorphological Transport + Mass Wasting (`run_sgt_transport`)
  3. Subsurface Karst & Coupled Aquifer Hydrogeology (`volumetric/caves/engine.py` — coupled via Lithology & Springs)
  4. Glacial & Periglacial Ice Dynamics — Glen's Flow Law SIA + Cirques + Moraines (`run_glacial_dynamics`)
  5. Coastal Wave Refraction, Cliff Retreat & Longshore Drift (`run_coastal_waves`)
  6. 3D Voxel-FEM Stress-Coupled Rock Mechanics & Differential Weathering (`run_stress_weathering`)
  7. Aeolian Saltation/Avalanching Dunes & Bedrock Yardangs (`run_aeolian_dunes`)
  8. Subsurface Magmatism: Ring-Fault Calderas, Exhumed Necks/Dikes & Hex Columnar Basalt (`apply_ring_fault_caldera`, ...)
  9. Regolith Production, Orographic Climate & Biogeomorphology (`run_biogeomorphology`)
 10. Grid-Free 3D Walk-on-Spheres (WoS) Laplace/Screened-Poisson PDE Solver (`solve_wos_volume`)

Usage:
    /Users/krisalberic/Code/Pilgrim/build/td-venv/bin/python -u physics/engine.py --selftest
"""
from __future__ import annotations

import argparse
import ctypes
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO / "physics" / "native"
BUILD_LIB = REPO / "build" / "physics" / "libyomi_physics.dylib"

_LIB: ctypes.CDLL | None = None

_DP = ctypes.POINTER(ctypes.c_double)
_FP = ctypes.POINTER(ctypes.c_float)


def _c_dp(arr: np.ndarray | None):
    if arr is None:
        return ctypes.POINTER(ctypes.c_double)()
    return arr.ctypes.data_as(_DP)


def _c_fp(arr: np.ndarray | None):
    if arr is None:
        return ctypes.POINTER(ctypes.c_float)()
    return arr.ctypes.data_as(_FP)


def load_lib(force_rebuild: bool = False) -> ctypes.CDLL:
    """Compile (if needed) and load `build/physics/libyomi_physics.dylib`."""
    global _LIB
    if _LIB is not None and not force_rebuild:
        return _LIB

    src_cpp = NATIVE_DIR / "yomi_physics.cpp"
    deps = list(NATIVE_DIR.glob("*.h")) + [src_cpp]
    newest_src = max(p.stat().st_mtime for p in deps)
    need_build = force_rebuild or (not BUILD_LIB.exists()) or (BUILD_LIB.stat().st_mtime < newest_src)

    if need_build:
        BUILD_LIB.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "clang++", "-O3", "-mcpu=native", "-std=c++17", "-pthread",
            "-Wall", "-Wextra", "-Wno-unused-parameter",
            "-shared", "-fPIC", str(src_cpp), "-o", str(BUILD_LIB),
        ]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            raise RuntimeError(f"Failed compiling libyomi_physics.dylib:\n{r.stderr}\n{r.stdout}")
        if r.stderr.strip():
            print(f"[yomi_physics compile warnings]\n{r.stderr.strip()}", flush=True)

    lib = ctypes.CDLL(str(BUILD_LIB))

    # Register exact C ABI signatures
    lib.yomi_litho_eval_surface.argtypes = [
        _DP, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        _DP, _DP, ctypes.c_int, _DP, ctypes.c_int,
        _DP, _DP, _DP, _DP,
    ]
    lib.yomi_litho_eval_volume.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        _DP, _DP, ctypes.c_int, _DP, ctypes.c_int,
        _FP, _FP,
    ]
    lib.yomi_sgt_run.argtypes = [
        _DP, _DP, _DP, _DP, _DP, _DP,
        ctypes.c_int, ctypes.c_int, ctypes.c_double,
        _DP, ctypes.c_uint64,
    ]
    lib.yomi_spl_run.argtypes = [
        _DP, _DP, _DP, _DP, _DP, _DP,
        ctypes.c_int, ctypes.c_int, ctypes.c_double,
        _DP,
    ]
    lib.yomi_glacial_run.argtypes = [
        _DP, _DP, _DP, _DP, _DP,
        ctypes.c_int, ctypes.c_int, ctypes.c_double,
        _DP,
    ]
    lib.yomi_coastal_run.argtypes = [
        _DP, _DP, _DP, _DP,
        ctypes.c_int, ctypes.c_int, ctypes.c_double,
        _DP, ctypes.c_uint64,
    ]
    lib.yomi_stress_weathering_run.argtypes = [
        _FP, _FP, _FP, _FP,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        _DP, ctypes.c_uint64,
    ]
    lib.yomi_aeolian_run.argtypes = [
        _DP, _DP, _DP, _DP,
        ctypes.c_int, ctypes.c_int, ctypes.c_double,
        _DP,
    ]
    lib.yomi_magma_caldera.argtypes = [
        _DP, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        _DP, ctypes.c_uint64,
    ]
    lib.yomi_magma_neck_dikes.argtypes = [
        _DP, _DP, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        _DP, ctypes.c_uint64,
    ]
    lib.yomi_magma_columnar_basalt_3d.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_uint64,
        _FP,
    ]
    lib.yomi_biogeomorph_run.argtypes = [
        _DP, _DP, _DP, _DP, _DP, _DP, _DP,
        ctypes.c_int, ctypes.c_int, ctypes.c_double,
        _DP,
    ]
    lib.yomi_wos_solve_volume.argtypes = [
        _FP, _FP,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        _DP, ctypes.c_uint64,
    ]
    lib.yomi_cliff_bench_run.argtypes = [
        _DP, _DP, _DP,
        _DP, _DP, _DP,
        _DP, _DP,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        _DP, ctypes.c_int,
        _DP, ctypes.c_uint64,
    ]

    _LIB = lib
    return lib


# ---- Pillar 1: 3D Structural Geology & Lithology ----

@dataclass
class FaultSpec:
    x0: float
    y0: float
    strike_rad: float
    dip_rad: float = 1.05          # ~60 deg normal fault (use ~0.52 for 30 deg thrust)
    throw_m: float = 120.0
    half_len_m: float = 12000.0
    damage_width_m: float = 350.0


@dataclass
class IntrusionSpec:
    kind: int                      # 0=batholith, 1=laccolith, 2=volcanic_neck, 3=radial_dike
    cx: float
    cy: float
    cz: float
    rx: float
    ry: float
    rz: float
    strike_rad: float = 0.0
    hardness: float = 0.96
    dome_lift_m: float = 0.0


@dataclass(frozen=True)
class RockClass:
    """Rock properties of one class, as printed in Table III of Ward, Berlin & Anderson 2011
    (Earth Surf. Process. Landforms 36, 1023-1043). Their caprock is Book Cliffs sandstone and their substrate is
    Mancos Shale. Using the two classes for the units below is an assumption of this file, not a measurement."""
    name: str
    k_fluvial: float           # fluvial erodibility constant, 1/(m/yr) as printed, stream power exponents m = n = 1
    regolith_rate_m_yr: float  # bare-rock regolith production rate
    regolith_depth_m: float    # e-folding depth for the falloff of regolith production
    rockfall_slope: float      # slope (m/m) above which a cell is a rockfall source; inf: never


ROCK_CLASSES: dict[str, RockClass] = {
    "cliff": RockClass("caprock (rocktype 1)", 1.0e-7, 1.0e-6, 0.003, 3.0),
    "slope": RockClass("default substrate (rocktype 0)", 5.0e-6, 0.01, 0.01, float("inf")),
}

FT = 0.3048


@dataclass(frozen=True)
class RockUnit:
    name: str
    thickness_ft: tuple[float, float] | None  # published range; None: open-ended
    thickness_m: float                        # the value used; inf: open-ended
    rock_class: str                           # key of ROCK_CLASSES
    basis: str                                # where the thickness and the class come from
    joint_spacing_m: float | None = None      # None: no source read yet
    parting_m: float | None = None            # None: no source read yet


def _unit(name: str, lo_ft: float, hi_ft: float, rock_class: str, basis: str) -> RockUnit:
    """A unit whose thickness is the midpoint of its published range."""
    return RockUnit(name, (lo_ft, hi_ft), 0.5 * (lo_ft + hi_ft) * FT, rock_class, basis)


# The rock column of the plateau province, oldest first.
#
# Source: S. W. Lohman, 1974, The Geologic Story of Canyonlands National Park, U.S. Geological Survey Bulletin 1327,
# figure 9 ("Rock column of Canyonlands National Park"), read on 2 Dec 2026. Order and thickness ranges (feet) are as
# printed there. Three things below are not in the figure and are choices of this file:
#   1. Each unit is given the midpoint of its printed range. The ranges cover the whole park and are wide.
#   2. The Cutler Formation (800-1,000 ft) is printed undivided. Its three members are split here from statements in
#      the bulletin's text: Cedar Mesa Sandstone Member "500 to 600 feet or more" (550 ft used), Organ Rock Tongue at
#      least 305 ft (the height of a spire of it in Monument Basin), White Rim Sandstone Member the remaining 45 ft of
#      the 900 ft midpoint. The White Rim figure is arithmetic, not a measured thickness.
#   3. The class of each unit is read from the figure's wording on how it weathers ("forms highest cliffs", "forms
#      slopes broken by thin ledges"). Where the figure gives only the rock type, the class is an assumption and the
#      basis says so. Joint spacing and parting are left unset: no source for them has been read.
_L = "Lohman 1974, fig. 9"
PLATEAU_COLUMN: tuple[RockUnit, ...] = (
    RockUnit("Paradox Member of the Hermosa Formation and older rocks", None, float("inf"), "slope",
             f"{_L} prints no thickness; class assumed"),
    _unit("Hermosa Formation, upper member", 900.0, 1800.0, "cliff", f'{_L}: "forms steep canyon walls"'),
    _unit("Rico Formation", 250.0, 585.0, "slope", f'{_L}: "forms moderately steep slopes"'),
    RockUnit("Cutler Formation, Cedar Mesa Sandstone Member", (500.0, 600.0), 550.0 * FT, "cliff",
             "Lohman 1974, text on the benchlands: 500 to 600 feet or more, hard and well cemented"),
    RockUnit("Cutler Formation, Organ Rock Tongue", (305.0, 305.0), 305.0 * FT, "slope",
             "Lohman 1974, text on Monument Basin: a 305 ft spire of it; a lower bound"),
    RockUnit("Cutler Formation, White Rim Sandstone Member", (45.0, 45.0), 45.0 * FT, "cliff",
             "remainder of the 900 ft Cutler midpoint (arithmetic); Lohman: it caps the White Rim bench"),
    _unit("Moenkopi Formation, Hoskinnini Tongue", 0.0, 120.0, "cliff", f'{_L}: "forms ledges"'),
    _unit("Moenkopi Formation, upper member", 250.0, 940.0, "slope", f'{_L}: "forms slopes broken by thin ledges"'),
    _unit("Chinle Formation, Moss Back Member", 0.0, 80.0, "cliff",
          f"{_L}: sandstone and conglomerate; class assumed from the rock type"),
    _unit("Chinle Formation, upper member", 205.0, 740.0, "slope",
          f'{_L}: "forms steep slopes at base of highest cliffs"'),
    _unit("Wingate Sandstone", 210.0, 340.0, "cliff", f'{_L}: "forms highest cliffs"'),
    _unit("Kayenta Formation", 160.0, 300.0, "cliff",
          f'{_L}: "caps most high mesas and forms tops of highest cliffs"'),
    _unit("Navajo Sandstone", 325.0, 550.0, "cliff", f'{_L}: "residual rounded patches on highest mesas"; class assumed'),
    _unit("Entrada Sandstone", 400.0, 500.0, "cliff", f'{_L}: "forms steep-sided buttes"'),
    RockUnit("Rocks younger than the Entrada Sandstone", None, float("inf"), "slope",
             "not in the part of the column used here; class assumed"),
)


@dataclass
class LithologyConfig:
    seed: int = 42
    dip_x: float = 0.035
    dip_y: float = 0.015
    fold_amp_m: float = 48.0
    fold_wl_m: float = 4800.0
    fold_az_rad: float = 0.45
    bed_period_m: float = 28.0
    strata_contrast: float = 0.85
    joint_spacing_m: float = 42.0
    joint_az_rad: float = 0.32
    joint_throw_m: float = 0.35
    joint_weakness: float = 0.48
    solubility_base: float = 0.0
    faults: list[FaultSpec] = field(default_factory=list)
    intrusions: list[IntrusionSpec] = field(default_factory=list)
    # Named rock units, oldest first (empty: none). The first and last are open-ended. The column is fixed to the
    # world by one point: the top of `datum_unit` passes through `datum_xyz_m`. Dip, folds and faults do the rest.
    column: tuple[RockUnit, ...] = ()
    datum_unit: str = ""
    datum_xyz_m: tuple[float, float, float] | None = None

    def _pack(self):
        p = np.array([
            float(self.seed), self.dip_x, self.dip_y, self.fold_amp_m, self.fold_wl_m,
            self.fold_az_rad, self.bed_period_m, self.strata_contrast, self.joint_spacing_m,
            self.joint_az_rad, self.joint_throw_m, self.joint_weakness, self.solubility_base,
        ], dtype=np.float64)
        f = np.array(
            [[x.x0, x.y0, x.strike_rad, x.dip_rad, x.throw_m, x.half_len_m, x.damage_width_m] for x in self.faults],
            dtype=np.float64,
        ).ravel() if self.faults else None
        m = np.array(
            [[float(x.kind), x.cx, x.cy, x.cz, x.rx, x.ry, x.rz, x.strike_rad, x.hardness, x.dome_lift_m] for x in self.intrusions],
            dtype=np.float64,
        ).ravel() if self.intrusions else None
        return p, f, len(self.faults), m, len(self.intrusions)


def eval_lithology_surface(
    h_surface: np.ndarray,
    ox_m: float,
    oy_m: float,
    dx_m: float,
    cfg: LithologyConfig,
) -> dict[str, np.ndarray]:
    """Evaluate 3D deformed lithology `(hardness, solubility, joint_damage, z_strat)` on surface `h_surface (H, W)`."""
    lib = load_lib()
    h64 = np.ascontiguousarray(h_surface, dtype=np.float64)
    H, W = h64.shape
    hard = np.empty((H, W), dtype=np.float64)
    sol = np.empty((H, W), dtype=np.float64)
    jdmg = np.empty((H, W), dtype=np.float64)
    zst = np.empty((H, W), dtype=np.float64)
    p, f, nf, m, nm = cfg._pack()
    lib.yomi_litho_eval_surface(
        _c_dp(h64), H, W, float(ox_m), float(oy_m), float(dx_m),
        _c_dp(p), _c_dp(f), nf, _c_dp(m), nm,
        _c_dp(hard), _c_dp(sol), _c_dp(jdmg), _c_dp(zst),
    )
    out = {"hardness": hard, "solubility": sol, "joint_damage": jdmg, "z_strat": zst}
    if cfg.column:
        out["unit"] = unit_index(zst, cfg)
    return out


def column_contacts(cfg: LithologyConfig) -> np.ndarray:
    """Stratigraphic height (m) of the top of each unit of `cfg.column` but the last, oldest first."""
    names = [u.name for u in cfg.column]
    d = names.index(cfg.datum_unit)
    if not 1 <= d <= len(names) - 2 or cfg.datum_xyz_m is None:
        raise ValueError("the datum must be the top of a unit of finite thickness at one world point")
    x, y, z = cfg.datum_xyz_m
    lib = load_lib()
    p, f, nf, m, nm = cfg._pack()
    zst = np.empty((1, 1), dtype=np.float64)
    # A grid of one 1 m cell centred on the datum point.
    lib.yomi_litho_eval_surface(
        _c_dp(np.array([[z]], dtype=np.float64)), 1, 1, float(x) - 0.5, float(y) - 0.5, 1.0,
        _c_dp(p), _c_dp(f), nf, _c_dp(m), nm, None, None, None, _c_dp(zst),
    )
    above_base = np.cumsum([u.thickness_m for u in cfg.column[1:-1]])  # top of unit i above the top of unit 0
    return np.concatenate([[0.0], above_base]) - above_base[d - 1] + float(zst[0, 0])


def unit_index(z_strat: np.ndarray, cfg: LithologyConfig) -> np.ndarray:
    """Index into `cfg.column` of the unit at each stratigraphic height.

    Inside an intrusion the native function returns the plain height as `z_strat`, so the index means nothing there.
    """
    return np.searchsorted(column_contacts(cfg), z_strat, side="right").astype(np.int16)


def eval_lithology_volume(
    shape_xyz: tuple[int, int, int],
    origin_xyz_m: tuple[float, float, float],
    step_m: float,
    cfg: LithologyConfig,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate 3D deformed lithology `(hardness_3d, joint_damage_3d)` on `(nx, ny_up, nz_north)` float32 volume."""
    lib = load_lib()
    nx, ny, nz = [int(v) for v in shape_xyz]
    x0, y0, z0 = [float(v) for v in origin_xyz_m]
    hard = np.empty((nx, ny, nz), dtype=np.float32)
    jdmg = np.empty((nx, ny, nz), dtype=np.float32)
    p, f, nf, m, nm = cfg._pack()
    lib.yomi_litho_eval_volume(
        nx, ny, nz, x0, y0, z0, float(step_m),
        _c_dp(p), _c_dp(f), nf, _c_dp(m), nm,
        _c_fp(hard), _c_fp(jdmg),
    )
    return hard, jdmg


# ---- Pillar 2: Momentum-Conserving SGT + Mass Wasting ----

@dataclass
class SGTConfig:
    n_particles: int = 180000
    max_steps: int = 140
    dt: float = 0.65
    inertia: float = 0.52
    gravity: float = 3.2
    drag: float = 0.08
    evap: float = 0.008
    k_capacity: float = 3.8
    k_erode_sed: float = 0.35
    k_erode_bed: float = 0.14
    k_deposit: float = 0.42
    meander_bias: float = 0.18
    sea_level: float = 0.0
    delta_decel: float = 0.72
    talus_iters: int = 16
    rock_crit_tan: float = 0.88
    sed_repose_tan: float = 0.65
    root_slope_bonus: float = 0.22
    seed: int = 42


def run_sgt_transport(
    h_bed: np.ndarray,
    h_sed: np.ndarray | None,
    dx_m: float,
    cfg: SGTConfig = SGTConfig(),
    hardness: np.ndarray | None = None,
    precip: np.ndarray | None = None,
    root_cohesion: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Run momentum-conserving parcel sediment transport + Mohr-Coulomb cliff failure/talus relaxation."""
    lib = load_lib()
    hb = np.ascontiguousarray(h_bed, dtype=np.float64).copy()
    H, W = hb.shape
    hs = np.zeros((H, W), dtype=np.float64) if h_sed is None else np.ascontiguousarray(h_sed, dtype=np.float64).copy()
    fl = np.zeros((H, W), dtype=np.float64)
    hd = None if hardness is None else np.ascontiguousarray(hardness, dtype=np.float64)
    pr = None if precip is None else np.ascontiguousarray(precip, dtype=np.float64)
    rc = None if root_cohesion is None else np.ascontiguousarray(root_cohesion, dtype=np.float64)
    p = np.array([
        cfg.n_particles, cfg.max_steps, cfg.dt, cfg.inertia, cfg.gravity, cfg.drag, cfg.evap,
        cfg.k_capacity, cfg.k_erode_sed, cfg.k_erode_bed, cfg.k_deposit, cfg.meander_bias,
        cfg.sea_level, cfg.delta_decel, cfg.talus_iters, cfg.rock_crit_tan, cfg.sed_repose_tan,
        cfg.root_slope_bonus,
    ], dtype=np.float64)
    lib.yomi_sgt_run(_c_dp(hb), _c_dp(hs), _c_dp(hd), _c_dp(pr), _c_dp(rc), _c_dp(fl), H, W, float(dx_m), _c_dp(p), int(cfg.seed))
    return {"h_bed": hb, "h_sed": hs, "h_total": hb + hs, "flow_accum": fl}


@dataclass
class SPLConfig:
    steps: int = 55
    dt_yr: float = 2500.0
    k_erode: float = 2.6e-5
    m_area: float = 0.50
    uplift_rate: float = 0.0012
    sea_level: float = 0.0
    talus_tan: float = 0.85
    talus_substeps: int = 3
    max_elev_m: float = 1e9
    uplift_fade_border: bool = True


def run_stream_power_uplift(
    h_bed: np.ndarray,
    dx_m: float,
    cfg: SPLConfig = SPLConfig(),
    uplift: np.ndarray | None = None,
    hardness: np.ndarray | None = None,
    precip: np.ndarray | None = None,
    h_sed: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Run exact O(N) Braun-Willett (2013) / Cordonnier (2016) Implicit Fastscape Stream Power + Uplift + Mass-Conserving Talus."""
    lib = load_lib()
    hb = np.ascontiguousarray(h_bed, dtype=np.float64).copy()
    H, W = hb.shape
    hs = np.zeros((H, W), dtype=np.float64) if h_sed is None else np.ascontiguousarray(h_sed, dtype=np.float64).copy()
    up = None if uplift is None else np.ascontiguousarray(uplift, dtype=np.float64)
    hd = None if hardness is None else np.ascontiguousarray(hardness, dtype=np.float64)
    pr = None if precip is None else np.ascontiguousarray(precip, dtype=np.float64)
    area = np.zeros((H, W), dtype=np.float64)
    p = np.array([
        cfg.steps, cfg.dt_yr, cfg.k_erode, cfg.m_area, cfg.uplift_rate, cfg.sea_level,
        cfg.talus_tan, cfg.talus_substeps, cfg.max_elev_m, 1.0 if cfg.uplift_fade_border else 0.0,
    ], dtype=np.float64)
    lib.yomi_spl_run(_c_dp(hb), _c_dp(hs), _c_dp(up), _c_dp(hd), _c_dp(pr), _c_dp(area), H, W, float(dx_m), _c_dp(p))
    return {"h_bed": hb, "h_sed": hs, "h_total": hb + hs, "area_m2": area}


# ---- Unified Stratigraphic Column + Cliff-and-Bench Evolution (Howard-Selby / Roering / Glade / Yuan 2019) ----

@dataclass
class StratUnitSpec:
    name: str
    z_bot_m: float
    z_top_m: float
    log10_k: float
    is_cliff: bool = False
    w0_m_yr: float = 0.002
    joint_spacing_m: float = 20.0
    parting_m: float = 1.5
    solubility: float = 0.0
    boulder_frac: float = 0.55


@dataclass
class CliffBenchConfig:
    steps: int = 80
    dt_yr: float = 2500.0
    m_area: float = 0.50
    g_dep: float = 0.85
    k_sed_mult: float = 4.0
    h_star_m: float = 0.85
    w_boulder_rate: float = 2.0e-5
    d_creep: float = 0.012
    sc_debris: float = 0.675
    sc_boulder: float = 0.700
    undercut_thresh_m: float = 2.0
    debris_buttress_m: float = 4.0
    cliff_retreat_k: float = 0.00045
    joint_erode_boost: float = 1.6
    sea_level: float = float("nan")
    dip_x: float = 0.012
    dip_y: float = -0.008
    fold_amp_m: float = 24.0
    fold_wl_m: float = 5200.0
    fold_az_rad: float = 0.35
    joint_az_rad: float = 0.42
    creep_substeps: int = 8
    fix_border: bool = True
    seed: int = 42


def run_cliff_bench(
    h_bed: np.ndarray,
    dx_m: float,
    units: list[StratUnitSpec],
    cfg: CliffBenchConfig = CliffBenchConfig(),
    ox_m: float = 0.0,
    oy_m: float = 0.0,
    h_deb: np.ndarray | None = None,
    h_blk: np.ndarray | None = None,
    uplift: np.ndarray | None = None,
    inflow_area: np.ndarray | None = None,
    precip: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Run unified stratigraphic cliff-and-bench evolution (Yuan 2019 SPL-Dep + Heimsath + Howard-Selby + Roering)."""
    lib = load_lib()
    hb = np.ascontiguousarray(h_bed, dtype=np.float64).copy()
    H, W = hb.shape
    hd = np.zeros((H, W), dtype=np.float64) if h_deb is None else np.ascontiguousarray(h_deb, dtype=np.float64).copy()
    hk = np.zeros((H, W), dtype=np.float64) if h_blk is None else np.ascontiguousarray(h_blk, dtype=np.float64).copy()
    up = None if uplift is None else np.ascontiguousarray(uplift, dtype=np.float64)
    ia = None if inflow_area is None else np.ascontiguousarray(inflow_area, dtype=np.float64)
    pr = None if precip is None else np.ascontiguousarray(precip, dtype=np.float64)
    area = np.zeros((H, W), dtype=np.float64)
    uid = np.zeros((H, W), dtype=np.float64)
    u_arr = np.array(
        [[u.z_bot_m, u.z_top_m, u.log10_k, 1.0 if u.is_cliff else 0.0, u.w0_m_yr, u.joint_spacing_m, u.parting_m, u.solubility, u.boulder_frac] for u in units],
        dtype=np.float64,
    )
    u_flat = np.ascontiguousarray(u_arr.ravel(), dtype=np.float64)
    p = np.array([
        cfg.steps, cfg.dt_yr, cfg.m_area, cfg.g_dep, cfg.k_sed_mult, cfg.h_star_m, cfg.w_boulder_rate,
        cfg.d_creep, cfg.sc_debris, cfg.sc_boulder, cfg.undercut_thresh_m, cfg.debris_buttress_m,
        cfg.cliff_retreat_k, cfg.joint_erode_boost, cfg.sea_level,
        cfg.dip_x, cfg.dip_y, cfg.fold_amp_m, cfg.fold_wl_m, cfg.fold_az_rad, cfg.joint_az_rad,
        cfg.creep_substeps, 1.0 if cfg.fix_border else 0.0,
    ], dtype=np.float64)
    lib.yomi_cliff_bench_run(
        _c_dp(hb), _c_dp(hd), _c_dp(hk), _c_dp(up), _c_dp(ia), _c_dp(pr), _c_dp(area), _c_dp(uid),
        H, W, float(ox_m), float(oy_m), float(dx_m), _c_dp(u_flat), len(units), _c_dp(p), int(cfg.seed),
    )
    return {"h_bed": hb, "h_deb": hd, "h_blk": hk, "h_total": hb + hd + hk, "area_m2": area, "unit_id": uid.astype(np.int32)}


# ---- Pillar 4: Glacial & Periglacial Ice Dynamics ----

@dataclass
class GlacialConfig:
    steps: int = 120
    dt_yr: float = 8.0
    ela_m: float = 1350.0
    accum_max: float = 1.8
    ablation_grad: float = 0.0045
    glen_A: float = 1.6e-4
    slide_B: float = 0.045
    k_quarry: float = 0.0022
    k_frost: float = 0.0045
    moraine_ratio: float = 0.42
    sea_level: float = 0.0
    calving_rate: float = 0.45
    sun_south_bias: float = 0.20


def run_glacial_dynamics(
    h_bed: np.ndarray,
    dx_m: float,
    cfg: GlacialConfig = GlacialConfig(),
    h_moraine: np.ndarray | None = None,
    h_ice: np.ndarray | None = None,
    hardness: np.ndarray | None = None,
    mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Run Semi-Implicit Glen's Flow Law (n=3) SIA glacier erosion + cirque frost-shattering + moraines."""
    lib = load_lib()
    hb = np.ascontiguousarray(h_bed, dtype=np.float64).copy()
    H, W = hb.shape
    hm = np.zeros((H, W), dtype=np.float64) if h_moraine is None else np.ascontiguousarray(h_moraine, dtype=np.float64).copy()
    hi = np.zeros((H, W), dtype=np.float64) if h_ice is None else np.ascontiguousarray(h_ice, dtype=np.float64).copy()
    hd = None if hardness is None else np.ascontiguousarray(hardness, dtype=np.float64)
    mk = None if mask is None else np.ascontiguousarray(mask, dtype=np.float64)
    p = np.array([
        cfg.steps, cfg.dt_yr, cfg.ela_m, cfg.accum_max, cfg.ablation_grad, cfg.glen_A, cfg.slide_B,
        cfg.k_quarry, cfg.k_frost, cfg.moraine_ratio, cfg.sea_level, cfg.calving_rate, cfg.sun_south_bias,
    ], dtype=np.float64)
    lib.yomi_glacial_run(_c_dp(hb), _c_dp(hm), _c_dp(hi), _c_dp(hd), _c_dp(mk), H, W, float(dx_m), _c_dp(p))
    return {"h_bed": hb, "h_moraine": hm, "h_ice": hi, "h_total": hb + hm}


# ---- Pillar 5: Coastal Wave Mechanics & Cliff Retreat ----

@dataclass
class CoastalConfig:
    n_rays: int = 24000
    morph_steps: int = 18
    sea_level: float = 0.0
    wave_dir_rad: float = 0.25
    wave_spread_rad: float = 0.35
    k_cliff: float = 0.55
    platform_depth_m: float = 2.5
    k_longshore: float = 0.42
    beach_slope_tan: float = 0.08
    seed: int = 42


def run_coastal_waves(
    h_bed: np.ndarray,
    h_sand: np.ndarray | None,
    dx_m: float,
    cfg: CoastalConfig = CoastalConfig(),
    hardness: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Run Snell's-law wave-ray refraction, headland cliff retreat/abrasion platforms & CERC longshore drift."""
    lib = load_lib()
    hb = np.ascontiguousarray(h_bed, dtype=np.float64).copy()
    H, W = hb.shape
    hs = np.zeros((H, W), dtype=np.float64) if h_sand is None else np.ascontiguousarray(h_sand, dtype=np.float64).copy()
    wp = np.zeros((H, W), dtype=np.float64)
    hd = None if hardness is None else np.ascontiguousarray(hardness, dtype=np.float64)
    p = np.array([
        cfg.n_rays, cfg.morph_steps, cfg.sea_level, cfg.wave_dir_rad, cfg.wave_spread_rad,
        cfg.k_cliff, cfg.platform_depth_m, cfg.k_longshore, cfg.beach_slope_tan,
    ], dtype=np.float64)
    lib.yomi_coastal_run(_c_dp(hb), _c_dp(hs), _c_dp(wp), _c_dp(hd), H, W, float(dx_m), _c_dp(p), int(cfg.seed))
    return {"h_bed": hb, "h_sand": hs, "h_total": hb + hs, "wave_power": wp}


# ---- Pillar 6: 3D Voxel-FEM Stress-Coupled Rock Mechanics & Weathering ----

@dataclass
class StressWeatheringConfig:
    n_steps: int = 48
    stress_every: int = 4
    wos_every: int = 8
    redistance_every: int = 3
    fem_downsample: int = 2
    fem_cg_init: int = 110
    fem_cg_warm: int = 35
    poisson: float = 0.22
    rho_g: float = 23000.0
    sigma_lock_pa: float = 2.8e5
    lock_power: float = 1.65
    sigma_tens_pa: float = 1.4e5
    dt_step: float = 0.42
    bed_contrast: float = 0.78
    sap_y_world: float = -1e9
    sap_band_m: float = 6.0
    sap_boost: float = 2.2
    curv_smooth: float = 0.04
    border_fade_m: float = 7.0
    wos_walks: int = 24
    seed: int = 42


def run_stress_weathering(
    phi_sdf: np.ndarray,
    origin_xyz_m: tuple[float, float, float],
    step_m: float,
    cfg: StressWeatheringConfig = StressWeatheringConfig(),
    hardness_3d: np.ndarray | None = None,
    return_diagnostics: bool = True,
) -> dict[str, np.ndarray]:
    """Run coupled 3D Voxel-FEM gravity stress + Bruthans lock-in + Walk-on-Spheres + exact FSM level-set!"""
    lib = load_lib()
    phi = np.ascontiguousarray(phi_sdf, dtype=np.float32).copy()
    nx, ny, nz = phi.shape
    hd = None if hardness_3d is None else np.ascontiguousarray(hardness_3d, dtype=np.float32)
    st_out = np.empty_like(phi) if return_diagnostics else None
    wos_out = np.empty_like(phi) if return_diagnostics else None
    p = np.array([
        cfg.n_steps, cfg.stress_every, cfg.wos_every, cfg.redistance_every, cfg.fem_downsample,
        cfg.fem_cg_init, cfg.fem_cg_warm, cfg.poisson, cfg.rho_g, cfg.sigma_lock_pa, cfg.lock_power,
        cfg.sigma_tens_pa, cfg.dt_step, cfg.bed_contrast, cfg.sap_y_world, cfg.sap_band_m,
        cfg.sap_boost, cfg.curv_smooth, cfg.border_fade_m, cfg.wos_walks,
    ], dtype=np.float64)
    x0, y0, z0 = [float(v) for v in origin_xyz_m]
    lib.yomi_stress_weathering_run(
        _c_fp(phi), _c_fp(hd), _c_fp(st_out), _c_fp(wos_out),
        nx, ny, nz, x0, y0, z0, float(step_m), _c_dp(p), int(cfg.seed),
    )
    out = {"phi": phi}
    if return_diagnostics:
        out["stress_comp_pa"] = st_out
        out["wos_exposure"] = wos_out
    return out


# ---- Pillar 7: Aeolian (Wind) Dunes & Bedrock Yardangs ----

@dataclass
class AeolianConfig:
    steps: int = 160
    wind_dir_rad: float = 0.35
    wind_speed: float = 1.0
    bimodal_star: bool = False
    saltation_hop_cells: float = 2.6
    q_salt: float = 0.24
    q_rept: float = 0.04
    shadow_tan: float = 0.268
    sand_repose_tan: float = 0.649
    k_yardang: float = 0.018
    avalanche_substeps: int = 5
    periodic_bc: bool = False


def run_aeolian_dunes(
    h_bed: np.ndarray,
    h_sand: np.ndarray,
    dx_m: float,
    cfg: AeolianConfig = AeolianConfig(),
    hardness: np.ndarray | None = None,
    mask: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Run Desertscape-style saltation + 15 deg wind-shadow + 33 deg slip-face dunes & bedrock yardangs."""
    lib = load_lib()
    hb = np.ascontiguousarray(h_bed, dtype=np.float64).copy()
    hs = np.ascontiguousarray(h_sand, dtype=np.float64).copy()
    H, W = hb.shape
    hd = None if hardness is None else np.ascontiguousarray(hardness, dtype=np.float64)
    mk = None if mask is None else np.ascontiguousarray(mask, dtype=np.float64)
    p = np.array([
        cfg.steps, cfg.wind_dir_rad, cfg.wind_speed, 1.0 if cfg.bimodal_star else 0.0,
        cfg.saltation_hop_cells, cfg.q_salt, cfg.q_rept, cfg.shadow_tan, cfg.sand_repose_tan,
        cfg.k_yardang, cfg.avalanche_substeps, 1.0 if cfg.periodic_bc else 0.0,
    ], dtype=np.float64)
    lib.yomi_aeolian_run(_c_dp(hb), _c_dp(hs), _c_dp(hd), _c_dp(mk), H, W, float(dx_m), _c_dp(p))
    return {"h_bed": hb, "h_sand": hs, "h_total": hb + hs}


# ---- Pillar 8: Subsurface Magmatism & Post-Eruptive Collapse ----

@dataclass
class CalderaConfig:
    cx: float
    cy: float
    rx: float
    ry: float
    angle_rad: float = 0.25
    drop_m: float = 480.0
    rim_uplift_m: float = 160.0
    trapdoor_tilt: float = 0.28
    resurgent_m: float = 140.0
    n_benches: int = 2
    seed: int = 42


@dataclass
class VolcanicNeckConfig:
    cx: float
    cy: float
    neck_radius_m: float = 420.0
    neck_height_m: float = 520.0
    n_dikes: int = 4
    dike_len_m: float = 4200.0
    dike_width_m: float = 110.0
    dike_height_m: float = 210.0
    base_angle_rad: float = 0.4
    seed: int = 108


def apply_ring_fault_caldera(
    h_bed: np.ndarray,
    ox_m: float,
    oy_m: float,
    dx_m: float,
    cfg: CalderaConfig,
) -> np.ndarray:
    lib = load_lib()
    hb = np.ascontiguousarray(h_bed, dtype=np.float64).copy()
    H, W = hb.shape
    p = np.array([
        cfg.cx, cfg.cy, cfg.rx, cfg.ry, cfg.angle_rad, cfg.drop_m,
        cfg.rim_uplift_m, cfg.trapdoor_tilt, cfg.resurgent_m, float(cfg.n_benches),
    ], dtype=np.float64)
    lib.yomi_magma_caldera(_c_dp(hb), H, W, float(ox_m), float(oy_m), float(dx_m), _c_dp(p), int(cfg.seed))
    return hb


def apply_exhumed_volcanic_neck(
    h_bed: np.ndarray,
    ox_m: float,
    oy_m: float,
    dx_m: float,
    cfg: VolcanicNeckConfig,
    hardness: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    lib = load_lib()
    hb = np.ascontiguousarray(h_bed, dtype=np.float64).copy()
    hd = None if hardness is None else np.ascontiguousarray(hardness, dtype=np.float64).copy()
    H, W = hb.shape
    p = np.array([
        cfg.cx, cfg.cy, cfg.neck_radius_m, cfg.neck_height_m, float(cfg.n_dikes),
        cfg.dike_len_m, cfg.dike_width_m, cfg.dike_height_m, cfg.base_angle_rad,
    ], dtype=np.float64)
    lib.yomi_magma_neck_dikes(_c_dp(hb), _c_dp(hd), H, W, float(ox_m), float(oy_m), float(dx_m), _c_dp(p), int(cfg.seed))
    return hb, hd


def eval_columnar_basalt_3d(
    shape_xyz: tuple[int, int, int],
    origin_xyz_m: tuple[float, float, float],
    step_m: float,
    col_dia_m: float = 2.2,
    amp_m: float = 1.4,
    seed: int = 42,
) -> np.ndarray:
    """Evaluate exact 3D Voronoi hexagonal columnar basalt cooling-joint SDF displacement."""
    lib = load_lib()
    nx, ny, nz = [int(v) for v in shape_xyz]
    x0, y0, z0 = [float(v) for v in origin_xyz_m]
    out = np.empty((nx, ny, nz), dtype=np.float32)
    lib.yomi_magma_columnar_basalt_3d(nx, ny, nz, x0, y0, z0, float(step_m), float(col_dia_m), float(amp_m), int(seed), _c_fp(out))
    return out


# ---- Pillar 9: Regolith Production & Biogeomorphology ----

@dataclass
class BiogeomorphConfig:
    steps: int = 28
    wind_dir_rad: float = 0.20
    sea_level: float = 0.0
    base_precip: float = 1.0
    orog_lift_gain: float = 1.45
    rain_shadow_decay: float = 0.018
    treeline_m: float = 2150.0
    p0_weather: float = 0.22
    h_star_m: float = 3.2
    creep_coeff: float = 0.12
    peat_rate: float = 0.14
    max_regolith_m: float = 14.0


def run_biogeomorphology(
    h_bed: np.ndarray,
    h_reg: np.ndarray | None,
    dx_m: float,
    cfg: BiogeomorphConfig = BiogeomorphConfig(),
    hardness: np.ndarray | None = None,
    flow: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Run orographic precipitation/rain-shadow + Heimsath regolith weathering + root cohesion + peat wetlands."""
    lib = load_lib()
    hb = np.ascontiguousarray(h_bed, dtype=np.float64).copy()
    H, W = hb.shape
    hr = np.zeros((H, W), dtype=np.float64) if h_reg is None else np.ascontiguousarray(h_reg, dtype=np.float64).copy()
    pr = np.empty((H, W), dtype=np.float64)
    bio = np.empty((H, W), dtype=np.float64)
    rc = np.empty((H, W), dtype=np.float64)
    hd = None if hardness is None else np.ascontiguousarray(hardness, dtype=np.float64)
    fl = None if flow is None else np.ascontiguousarray(flow, dtype=np.float64)
    p = np.array([
        cfg.steps, cfg.wind_dir_rad, cfg.sea_level, cfg.base_precip, cfg.orog_lift_gain,
        cfg.rain_shadow_decay, cfg.treeline_m, cfg.p0_weather, cfg.h_star_m, cfg.creep_coeff,
        cfg.peat_rate, cfg.max_regolith_m,
    ], dtype=np.float64)
    lib.yomi_biogeomorph_run(_c_dp(hb), _c_dp(hr), _c_dp(pr), _c_dp(bio), _c_dp(rc), _c_dp(hd), _c_dp(fl), H, W, float(dx_m), _c_dp(p))
    return {"h_bed": hb, "h_reg": hr, "h_total": hb + hr, "precip": pr, "biomass": bio, "root_cohesion": rc}


# ---- Pillar 10: Grid-Free 3D Walk-on-Spheres PDE Solver ----

@dataclass
class WoSConfig:
    mode: int = 0                  # 0=exterior air exposure, 1=interior rock hydraulic seepage
    n_walks: int = 48
    max_steps: int = 48
    eps_hit: float = 0.35
    sigma: float = 0.0
    wet_y_world: float = 0.0
    wet_band_m: float = 4.0
    seed: int = 42


def solve_wos_volume(
    phi_sdf: np.ndarray,
    step_m: float,
    y0_world: float = 0.0,
    narrow_band_m: float = -1.0,
    cfg: WoSConfig = WoSConfig(),
) -> np.ndarray:
    """Solve 3D Laplace / Screened-Poisson PDE directly on 3D SDF via Walk-on-Spheres (zero meshing!)."""
    lib = load_lib()
    phi = np.ascontiguousarray(phi_sdf, dtype=np.float32)
    nx, ny, nz = phi.shape
    out = np.empty((nx, ny, nz), dtype=np.float32)
    p = np.array([
        float(cfg.mode), float(cfg.n_walks), float(cfg.max_steps),
        cfg.eps_hit, cfg.sigma, cfg.wet_y_world, cfg.wet_band_m,
    ], dtype=np.float64)
    lib.yomi_wos_solve_volume(_c_fp(phi), _c_fp(out), nx, ny, nz, float(step_m), float(y0_world), float(narrow_band_m), _c_dp(p), int(cfg.seed))
    return out


# ---- Comprehensive Quantitative Selftest Suite (All 10 Pillars!) ----

def selftest() -> None:
    print("=== Yomi-Terrain Native C++17 10-Pillar Physics Selftest ===", flush=True)
    t_all = time.perf_counter()
    load_lib(force_rebuild=True)

    # 1) Pillar 1: 3D Lithology (folded/faulted strata + joints + laccolith intrusion)  # numeric: test fixture, an analytic surface for the selftest; not production ground
    t0 = time.perf_counter()
    Y, X = np.meshgrid(np.linspace(0, 6000, 128), np.linspace(0, 6000, 128), indexing="ij")
    h_test = 600.0 + 400.0 * np.exp(-((X - 3000) ** 2 + (Y - 3000) ** 2) / (1800.0 ** 2))
    lcfg = LithologyConfig(
        faults=[FaultSpec(3000.0, 3000.0, strike_rad=0.4, dip_rad=1.0, throw_m=180.0, half_len_m=2800.0, damage_width_m=220.0)],
        intrusions=[IntrusionSpec(kind=1, cx=2200.0, cy=2400.0, cz=680.0, rx=450.0, ry=450.0, rz=260.0, dome_lift_m=120.0)],
    )
    lres = eval_lithology_surface(h_test, 0.0, 0.0, 6000.0 / 128.0, lcfg)
    assert np.isfinite(lres["hardness"]).all() and lres["hardness"].min() >= 0.07 and lres["hardness"].max() <= 1.0
    assert lres["hardness"].std() > 0.12 and lres["joint_damage"].max() > 0.3
    print(f"  OK Pillar 1 (3D Lithology/Faults/Joints/Intrusions): H=[{lres['hardness'].min():.2f}, {lres['hardness'].max():.2f}], std={lres['hardness'].std():.2f} ({time.perf_counter()-t0:.3f}s)")

    # 2) Pillar 2: Momentum-Conserving SGT + Mass Wasting  # numeric: test fixture, an analytic surface for the selftest; not production ground
    t0 = time.perf_counter()
    h_slope = 800.0 * np.clip(1.0 - X / 5200.0, 0.0, 1.0) - 40.0 * np.clip((X - 4800.0) / 1200.0, 0.0, 1.0)
    h_slope += 35.0 * np.sin(Y / 420.0) * np.exp(-((X - 2400.0) / 1600.0) ** 2)
    sres = run_sgt_transport(h_slope, None, dx_m=50.0, cfg=SGTConfig(n_particles=90000, max_steps=110, sea_level=0.0), hardness=lres["hardness"])
    assert np.isfinite(sres["h_total"]).all() and sres["h_sed"].max() > 1.0 and sres["flow_accum"].max() > 50.0
    print(f"  OK Pillar 2 (Momentum-Conserving Parcel Transport + Mass Wasting): max_sed={sres['h_sed'].max():.1f}m, max_flow={sres['flow_accum'].max():.0f} ({time.perf_counter()-t0:.3f}s)")

    # 2B) Exact O(N) Braun-Willett (2013) / Cordonnier (2016) Implicit Stream Power + Tectonic Uplift + Mass-Conserving Talus  # numeric: test fixture, an analytic surface for the selftest; not production ground
    t0 = time.perf_counter()
    rng_spl = np.random.default_rng(7)
    h_spl0 = 40.0 + 18.0 * rng_spl.random((128, 128))
    spl_res = run_stream_power_uplift(h_spl0, dx_m=30.0, cfg=SPLConfig(steps=45, dt_yr=3000.0, k_erode=3.2e-5, uplift_rate=0.0022), hardness=lres["hardness"])
    assert np.isfinite(spl_res["h_total"]).all() and spl_res["h_total"].max() > 180.0 and spl_res["area_m2"].max() > 1e6
    # Verify exact 100% mass conservation into h_sed during pure talus failure (k_erode=0, uplift=0)
    h_cliff = np.where((X > 1800.0) & (X < 4200.0) & (Y > 1800.0) & (Y < 4200.0), 420.0, 20.0)
    tal_res = run_stream_power_uplift(
        h_cliff, dx_m=30.0,
        cfg=SPLConfig(steps=4, dt_yr=100.0, k_erode=0.0, uplift_rate=0.0, sea_level=float("nan"), talus_tan=0.65, talus_substeps=6),
    )
    mass_err = abs(float(tal_res["h_total"].sum() - h_cliff.sum()))
    assert tal_res["h_sed"].max() > 1.0 and mass_err < 1e-6, f"Talus mass not conserved: max_sed={tal_res['h_sed'].max()}, err={mass_err}"
    # Verify hardness > 1.0 is NOT silently clamped to 1.0
    spl_h1 = run_stream_power_uplift(h_spl0, dx_m=30.0, cfg=SPLConfig(steps=20, dt_yr=3000.0, k_erode=3.2e-5, uplift_rate=0.0022), hardness=np.full_like(h_spl0, 1.0))
    spl_h4 = run_stream_power_uplift(h_spl0, dx_m=30.0, cfg=SPLConfig(steps=20, dt_yr=3000.0, k_erode=3.2e-5, uplift_rate=0.0022), hardness=np.full_like(h_spl0, 4.0))
    assert float(spl_h4["h_total"].mean()) > float(spl_h1["h_total"].mean()) + 1.0, "Hardness > 1.0 was silently clamped!"
    print(f"  OK Pillar 2B (Braun-Willett SPL + Conserved Talus): relief={spl_res['h_total'].max()-spl_res['h_total'].min():.1f}m, max_A={spl_res['area_m2'].max()/1e6:.2f}km2, talus_mass_err={mass_err:.2e} ({time.perf_counter()-t0:.3f}s)")

    # 2C) Unified Stratigraphic Cliff-and-Bench Evolution (Yuan 2019 + Heimsath + Howard-Selby + Roering)
    t0 = time.perf_counter()
    cb_units = [
        StratUnitSpec("Shale",   -200.0, 200.0, log10_k=-20.0, is_cliff=False, w0_m_yr=0.004, joint_spacing_m=2.0, boulder_frac=0.1),
        StratUnitSpec("Wingate",  200.0, 310.0, log10_k=-20.0, is_cliff=True,  w0_m_yr=0.0,   joint_spacing_m=80.0, boulder_frac=0.7),
    ]
    h_cb0 = np.where((X > 1800.0) & (X < 4200.0) & (Y > 1800.0) & (Y < 4200.0), 305.0, 170.0)
    cb_res = run_cliff_bench(
        h_cb0, dx_m=30.0, units=cb_units,
        cfg=CliffBenchConfig(steps=12, dt_yr=2000.0, dip_x=0.0, dip_y=0.0, fold_amp_m=0.0, fix_border=False, cliff_retreat_k=0.002),
    )
    cb_mass_err = abs(float(cb_res["h_total"].sum() - h_cb0.sum()))
    gy_cb, gx_cb = np.gradient(cb_res["h_total"], 30.0)
    max_sl_cb = float(np.degrees(np.arctan(np.hypot(gx_cb, gy_cb).max())))
    assert np.isfinite(cb_res["h_total"]).all() and cb_mass_err < 1e-6, f"Cliff-bench mass err: {cb_mass_err}"
    assert cb_res["h_blk"].max() > 1.0 and cb_res["h_deb"].max() > 1.0 and max_sl_cb > 60.0, (
        f"Expected boulder talus + sheer >60 deg cliff, got blk={cb_res['h_blk'].max():.1f}, deb={cb_res['h_deb'].max():.1f}, max_sl={max_sl_cb:.1f}"
    )
    print(f"  OK Pillar 2C (Cliff-Bench Undermining + Roering): max_blk={cb_res['h_blk'].max():.1f}m, max_sl={max_sl_cb:.1f}deg, mass_err={cb_mass_err:.2e} ({time.perf_counter()-t0:.3f}s)")

    # 4) Pillar 4: Glacial Glen's Flow Law SIA + Cirques + Moraines  # numeric: test fixture, an analytic surface for the selftest; not production ground
    t0 = time.perf_counter()
    h_alp = 1100.0 + 1600.0 * np.exp(-((X - 1800.0) ** 2 + (Y - 3000.0) ** 2) / (1900.0 ** 2))
    h_alp -= 220.0 * np.exp(-((Y - 3000.0) / 480.0) ** 2) * np.clip((X - 1600.0) / 2800.0, 0.0, 1.0)
    gres = run_glacial_dynamics(h_alp, dx_m=80.0, cfg=GlacialConfig(steps=90, ela_m=1750.0, sea_level=float("nan")), hardness=lres["hardness"])
    assert np.isfinite(gres["h_total"]).all() and gres["h_ice"].max() > 40.0 and gres["h_moraine"].max() > 1.0
    bed_cut = float((h_alp - gres["h_bed"]).max())
    assert bed_cut > 10.0, f"Expected glacial bed erosion, got {bed_cut}"
    print(f"  OK Pillar 4 (Glen SIA Glacier + Cirques + Moraines): max_ice={gres['h_ice'].max():.1f}m, max_cut={bed_cut:.1f}m, moraine={gres['h_moraine'].max():.1f}m ({time.perf_counter()-t0:.3f}s)")

    # 5) Pillar 5: Coastal Wave Refraction + Cliff Retreat + Longshore Drift  # numeric: test fixture, an analytic surface for the selftest; not production ground
    t0 = time.perf_counter()
    # Headland jutting out into deep sea on west (X < 2500)
    coast_x = 2600.0 - 900.0 * np.exp(-((Y - 3000.0) / 750.0) ** 2)
    h_coast = np.where(X > coast_x, 65.0 * np.tanh((X - coast_x) / 450.0), -45.0 * np.tanh((coast_x - X) / 700.0))
    cres = run_coastal_waves(h_coast, None, dx_m=50.0, cfg=CoastalConfig(n_rays=20000, morph_steps=10, wave_dir_rad=0.0))
    # Verify Snell's-law wave energy focusing: headland wave power MUST exceed sheltered bay wave power!
    pw_head = float(cres["wave_power"][56:72, :].max())
    pw_bay = float(cres["wave_power"][10:25, :].max())
    assert np.isfinite(cres["h_total"]).all() and pw_head > pw_bay * 1.25 and cres["h_sand"].max() > 0.2
    print(f"  OK Pillar 5 (Snell Wave Refraction + Longshore Drift): headland_P={pw_head:.2f} > bay_P={pw_bay:.2f}, max_sand={cres['h_sand'].max():.2f}m ({time.perf_counter()-t0:.3f}s)")

    # 6 & 10) Pillar 6 (3D Voxel-FEM Stress-Weathering) + Pillar 10 (Walk-on-Spheres PDE)
    t0 = time.perf_counter()
    nx, ny, nz = 72, 48, 48
    step = 0.6
    gx, gy, gz = np.meshgrid(np.arange(nx) * step, np.arange(ny) * step, np.arange(nz) * step, indexing="ij")
    # Sandstone fin running along X with small basal perforation near center -> stress arch MUST lock bridge!
    fin_half_z = 5.5
    fin_top = 20.0
    fin_x_end = 18.0
    d_z = np.abs(gz - 0.5 * nz * step) - fin_half_z
    d_y = gy - fin_top
    d_x = np.abs(gx - 0.5 * nx * step) - fin_x_end
    phi_fin = np.minimum(gy - 3.0, np.maximum.reduce([d_x, d_y, d_z])).astype(np.float32)
    # Initial small basal seepage notch in middle of fin (r = 3.2 m)
    r_notch = np.hypot(gx - 0.5 * nx * step, (gy - 6.5) * 1.15)
    phi_fin = np.maximum(phi_fin, (3.2 - r_notch).astype(np.float32))
    h3d, _ = eval_lithology_volume((nx, ny, nz), (0.0, 0.0, 0.0), step, LithologyConfig(bed_period_m=9.0, joint_spacing_m=24.0))
    sw = run_stress_weathering(
        phi_fin, (0.0, 0.0, 0.0), step,
        cfg=StressWeatheringConfig(n_steps=24, stress_every=4, wos_every=8, fem_downsample=2, sigma_lock_pa=1.6e5, sap_y_world=7.0, sap_band_m=4.5, sap_boost=1.8, border_fade_m=3.0),
        hardness_3d=h3d,
    )
    assert np.isfinite(sw["phi"]).all() and sw["stress_comp_pa"].max() > 5.0e4
    assert sw["wos_exposure"].min() < 0.75 and sw["wos_exposure"].max() > 0.85
    # Verify the arch lintel survived (solid voxels exist above the air opening at fin center!)
    mid_col = sw["phi"][nx // 2, :, nz // 2]
    has_air_below = bool((mid_col[8:16] > 0.0).any())
    has_rock_lintel = bool((mid_col[18:34] < 0.0).any())
    assert has_air_below and has_rock_lintel, f"Stress arch failed to lock lintel! air={has_air_below}, lintel={has_rock_lintel}"
    print(f"  OK Pillar 6+10 (3D Voxel-FEM Stress Weathering + WoS PDE): max_comp={sw['stress_comp_pa'].max()/1e6:.2f} MPa, arch_lintel_locked=True ({time.perf_counter()-t0:.3f}s)")

    # 7) Pillar 7: Aeolian Dunes & Yardangs  # numeric: test fixture, an analytic surface for the selftest; not production ground
    t0 = time.perf_counter()
    rng = np.random.default_rng(42)
    h_erg_bed = np.zeros((128, 128), dtype=np.float64)
    from scipy.ndimage import gaussian_filter as _gf
    h_erg_sand = np.clip(9.0 + 3.2 * _gf(rng.standard_normal((128, 128)), sigma=3.5, mode="wrap"), 0.0, None)
    ares = run_aeolian_dunes(h_erg_bed, h_erg_sand, dx_m=8.0, cfg=AeolianConfig(steps=420, q_salt=0.55, q_rept=0.025, saltation_hop_cells=5.0, periodic_bc=True))
    assert np.isfinite(ares["h_sand"]).all() and (ares["h_sand"].max() - ares["h_sand"].min()) > 4.0
    print(f"  OK Pillar 7 (Aeolian Saltation + 33 deg Slip-Face Dunes): sand_relief={ares['h_sand'].max() - ares['h_sand'].min():.1f}m ({time.perf_counter()-t0:.3f}s)")

    # 8) Pillar 8: Ring-Fault Caldera + Exhumed Shiprock Neck/Dikes + Hex Columnar Basalt  # numeric: test fixture, an analytic surface for the selftest; not production ground
    t0 = time.perf_counter()
    h_v = 2400.0 * np.exp(-((X - 3000) ** 2 + (Y - 3000) ** 2) / (1800.0 ** 2))
    h_cal = apply_ring_fault_caldera(h_v, 0.0, 0.0, 6000.0 / 128.0, CalderaConfig(3000.0, 3000.0, 720.0, 620.0))
    h_nk, hd_nk = apply_exhumed_volcanic_neck(np.zeros((128, 128)), 0.0, 0.0, 6000.0 / 128.0, VolcanicNeckConfig(3000.0, 3000.0), hardness=np.full((128, 128), 0.3))
    cb = eval_columnar_basalt_3d((32, 32, 32), (0.0, 0.0, 0.0), 0.5)
    assert (h_v.max() - h_cal[64, 64]) > 200.0 and h_nk.max() > 350.0 and hd_nk.max() > 0.90 and cb.std() > 0.15
    print(f"  OK Pillar 8 (Ring-Fault Caldera + Exhumed Neck/Dikes + Hex Basalt): caldera_drop={h_v.max()-h_cal[64,64]:.0f}m, neck={h_nk.max():.0f}m ({time.perf_counter()-t0:.3f}s)")

    # 9) Pillar 9: Regolith Production, Orographic Rain-Shadow & Biogeomorphology  # numeric: test fixture, an analytic surface for the selftest; not production ground
    t0 = time.perf_counter()
    # N-S mountain barrier at X=3000m with moist ocean on West (X < 1000m) -> leeward East MUST show rain shadow!
    h_bar = np.where(X < 900.0, -50.0, 450.0 + 1700.0 * np.exp(-((X - 2800.0) / 850.0) ** 2))
    bres = run_biogeomorphology(h_bar, None, dx_m=50.0, cfg=BiogeomorphConfig(steps=20, wind_dir_rad=0.0))
    pr_windward = float(bres["precip"][:, 32:54].mean())
    pr_leeward = float(bres["precip"][:, 78:110].mean())
    assert pr_windward > pr_leeward * 1.4 and bres["h_reg"].max() > 1.5 and bres["root_cohesion"].max() > 0.5
    print(f"  OK Pillar 9 (Orographic Rain-Shadow + Heimsath Regolith + Root Cohesion): rain_W={pr_windward:.2f} > rain_E={pr_leeward:.2f}, reg={bres['h_reg'].max():.1f}m ({time.perf_counter()-t0:.3f}s)")

    print(f"PASS: All C++17 physical world-building pillars verified in {time.perf_counter()-t_all:.2f}s!", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    selftest()
