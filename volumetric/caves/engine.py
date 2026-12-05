#!/usr/bin/env python3
"""Yomi-Terrain C++17 Hydrogeological Cave, Karst, Hall, Lava Tube & Sea-Cave/Arch Engine (`volumetric/caves/engine.py`).

Auto-compiles `build/volumetric/libyomi_caves.dylib` from `volumetric/caves/native/yomi_caves.cpp` with `-ffp-contract=off`
for bit-exact cross-platform hydrogeology and provides:
  - `CaveTile`: tile-grown subterranean network (karst passages, phreatic loops, vadose canyons, river piracy,
    stoping breakdown halls, volcanic lava tubes with skylights, coastal sea caves & natural arches).
  - `CaveTile.grow_from_streamer(...)`: grows directly on seamless `stage_f/infinite_streamer.py` (`7.5 m`) terrain.
  - `void_field`, `column`, `below`, `openings`, `extract_mesh`: exact 3D SDF sampling and watertight/carved `.ply`
    (for Blender Cycles Metal GPU) + `.glb`/`.obj` export via Marching Cubes (`skimage` + `trimesh`).
"""
from __future__ import annotations

import ctypes
import math
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

NATIVE_DIR = Path(__file__).resolve().parent / "native"
BUILD_DIR = REPO / "build" / "volumetric"
LIB_PATH = BUILD_DIR / "libyomi_caves.dylib"

# Rock lithology IDs matching `yomi_cave_grower.h` & `yomi_cave_kinds.h`
ROCK_LIMESTONE = 0
ROCK_SANDSTONE = 1
ROCK_SHALE = 2
ROCK_CRYSTALLINE = 3
ROCK_SHIELD = 4
ROCK_VOLCANIC = 5
ROCK_SAND = 6

PD = np.ctypeslib.ndpointer(np.float64, flags="C")
_LIB_CACHE = None


def load_lib() -> ctypes.CDLL:
    """Compile (if missing or stale) and load `libyomi_caves.dylib` with bit-exact `-ffp-contract=off`."""
    global _LIB_CACHE
    if _LIB_CACHE is not None:
        return _LIB_CACHE

    deps = list(NATIVE_DIR.glob("*.cpp")) + list(NATIVE_DIR.glob("*.h"))
    src = NATIVE_DIR / "yomi_caves.cpp"
    if not LIB_PATH.exists() or LIB_PATH.stat().st_mtime < max(d.stat().st_mtime for d in deps):
        BUILD_DIR.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["clang++", "-O3", "-std=c++17", "-ffp-contract=off", "-shared", "-fPIC", "-o", str(LIB_PATH), str(src)],
            check=True,
        )

    lib = ctypes.CDLL(str(LIB_PATH))
    lib.yomi_caves_grow_tile_at.argtypes = [
        PD, ctypes.c_int, ctypes.c_int, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_int, ctypes.c_int, ctypes.c_double, PD,
    ]
    lib.yomi_caves_grow_tile_at.restype = ctypes.c_void_p

    lib.yomi_caves_site_free.argtypes = [ctypes.c_void_p]
    lib.yomi_caves_site_free.restype = None

    lib.yomi_caves_site_touches.argtypes = [ctypes.c_void_p] + [ctypes.c_double] * 6
    lib.yomi_caves_site_touches.restype = ctypes.c_int

    lib.yomi_caves_site_void_field.argtypes = [
        ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, PD,
    ]
    lib.yomi_caves_site_void_field.restype = None

    lib.yomi_caves_site_column.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, PD]
    lib.yomi_caves_site_column.restype = ctypes.c_int

    lib.yomi_caves_site_below.argtypes = [ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, PD]
    lib.yomi_caves_site_below.restype = ctypes.c_int

    lib.yomi_caves_site_openings.argtypes = [ctypes.c_void_p, PD, ctypes.c_int]
    lib.yomi_caves_site_openings.restype = ctypes.c_int

    lib.yomi_caves_site_digest.argtypes = [ctypes.c_void_p]
    lib.yomi_caves_site_digest.restype = ctypes.c_uint64

    lib.yomi_caves_site_halls.argtypes = [ctypes.c_void_p, PD, ctypes.c_int]
    lib.yomi_caves_site_halls.restype = ctypes.c_int

    lib.yomi_caves_site_segments.argtypes = [ctypes.c_void_p, PD, ctypes.c_int]
    lib.yomi_caves_site_segments.restype = ctypes.c_int

    lib.yomi_caves_site_rock_info.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        PD, ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int),
    ]
    lib.yomi_caves_site_rock_info.restype = ctypes.c_int

    lib.yomi_caves_site_rock_fields.argtypes = [
        ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_int, ctypes.c_int, ctypes.c_double,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.yomi_caves_site_rock_fields.restype = None

    lib.yomi_caves_site_water_table.argtypes = [ctypes.c_void_p, PD, ctypes.c_int]
    lib.yomi_caves_site_water_table.restype = ctypes.c_int

    lib.yomi_caves_site_seated_delta.argtypes = [ctypes.c_void_p, PD, ctypes.c_int]
    lib.yomi_caves_site_seated_delta.restype = ctypes.c_int

    lib.yomi_caves_site_sinks.argtypes = [ctypes.c_void_p, PD, ctypes.c_int]
    lib.yomi_caves_site_sinks.restype = ctypes.c_int

    lib.yomi_caves_site_springs.argtypes = [ctypes.c_void_p, PD, ctypes.c_int]
    lib.yomi_caves_site_springs.restype = ctypes.c_int

    lib.yomi_caves_site_outcrop_field.argtypes = [
        ctypes.c_void_p, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, PD,
    ]
    lib.yomi_caves_site_outcrop_field.restype = None

    _LIB_CACHE = lib
    return lib


@dataclass
class CaveStats:
    passages_km: float
    connected_share: float
    segments: int
    halls: int
    sinks: int
    springs: int
    routed_sinks: int
    mouths: int
    stages: int
    seconds: float
    hall_void_m3: float
    tallest_hall_m: float
    drawn_halls: int
    lava_tubes: int
    sea_caves: int
    arches: int


@dataclass
class CliffAlcove:
    """Physically grounded deep undercut sandstone cliff alcove / recessed rock-shelter (Zion / Mesa Verde style)."""
    center_world: tuple[float, float, float]   # (x_east, y_up_floor_lip, z_north) on cliff face
    inward_xz: tuple[float, float]             # unit (ix, iz) pointing INTO the cliff rock (up-slope)
    depth_m: float = 26.0                      # concave undercut recess depth into cliff (15..35 m)
    width_m: float = 56.0                      # lateral arch span along cliff strike (30..85 m)
    height_m: float = 26.0                     # vaulted brow height above alcove floor lip (16..42 m)
    arch_power: float = 2.0                    # lateral arch fullness
    cavern_throat: bool = True                 # recessed shadowed inner seepage cavern mouth in back wall
    seed: int = 101


@dataclass
class CliffOverhangSpec:
    """Continuous 3D bedding-controlled & joint-block cliff overhang / undercut field across steep walls."""
    style: str = "sedimentary"        # "sedimentary" | "columnar_basalt" | "coastal_notch" | "karst_tower"
    max_recess_m: float = 7.5         # max horizontal undercut depth into steep rock face (m)
    min_slope_deg: float = 40.0       # strictly 0.0 overhang below this slope (preserves seamless chunk seams!)
    min_drop_m: float = 18.0          # minimum local cliff relief (m) required to engage overhangs
    bed_spacing_m: float = 18.0       # primary differential-resistance strata spacing (m)
    sea_level: float = 0.0            # used when style == "coastal_notch"
    master_bed_elevs: tuple[float, ...] = ()  # cliff-wide stratigraphic shale-contact horizons locking alcoves into host beds
    seed: int = 202


@dataclass
class NaturalArch:
    """True 3D natural rock arch punched cleanly through an existing narrow ridge neck (never glued-on CSG blocks)."""
    center_world: tuple[float, float, float]   # (x_east, y_up_floor, z_north) at arch center
    through_xz: tuple[float, float]            # unit (ux, uz) pointing THROUGH the opening
    span_m: float = 28.0                       # clear opening width (m)
    height_m: float = 22.0                     # arch vault height above floor (m)
    through_len_m: float = 64.0                # total tunnel cut length piercing both sides of existing ridge
    style: str = "sandstone"                   # "sandstone" | "karst"
    seed: int = 303


def _smax(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    """Zero-bias C1 polynomial smooth maximum."""
    h = np.maximum(k - np.abs(a - b), 0.0) / max(k, 1e-6)
    return np.maximum(a, b) + 0.25 * k * h * h


def _smin(a: np.ndarray, b: np.ndarray, k: float) -> np.ndarray:
    """Zero-bias C1 polynomial smooth minimum."""
    return -_smax(-a, -b, k)


def _rock_fbm3(x: np.ndarray, y: np.ndarray, z: np.ndarray, seed: int, wavelengths: tuple[float, ...], amps: tuple[float, ...]) -> np.ndarray:
    """Deterministic 3D non-axis-aligned multi-scale rock fracture noise (zero periodic horizontal stripes)."""
    rng = np.random.default_rng(int(seed))
    shape = np.broadcast_shapes(x.shape, y.shape, z.shape)
    out = np.zeros(shape, dtype=np.float64)
    for wl, amp in zip(wavelengths, amps):
        # Sum 2 oblique 3D wave directions per octave so no single axis dominates
        sub = np.zeros(shape, dtype=np.float64)
        for _ in range(2):
            d = rng.normal(size=3)
            # Keep wave vectors tilted obliquely (never purely vertical Z) so horizontal stripes cannot form
            d[1] *= 0.65
            d /= max(float(np.linalg.norm(d)), 1e-9)
            ph = float(rng.uniform(0.0, 2.0 * math.pi))
            k = 2.0 * math.pi / float(wl)
            sub += np.sin(k * (x * d[0] + y * d[1] + z * d[2]) + ph)
        out += amp * (0.5 * sub)
    return out


def alcove_void_field(
    alcoves: list[CliffAlcove],
    x0_w: float,
    y0_up: float,
    z0_w: float,
    sx: int,
    sy: int,
    sz: int,
    step_m: float,
) -> np.ndarray:
    """Compute `(sx, sy, sz)` signed void field (`< 0` inside alcove air, `> 0` in solid rock) for deep cliff alcoves."""
    out = np.full((int(sx), int(sy), int(sz)), 1e6, dtype=np.float64)
    if not alcoves:
        return out

    xs = float(x0_w) + np.arange(int(sx), dtype=np.float64) * float(step_m)
    ys = float(y0_up) + np.arange(int(sy), dtype=np.float64) * float(step_m)
    zs = float(z0_w) + np.arange(int(sz), dtype=np.float64) * float(step_m)

    for alc in alcoves:
        cx, cy, cz = [float(v) for v in alc.center_world]
        ix, iz = float(alc.inward_xz[0]), float(alc.inward_xz[1])
        inorm = max(math.hypot(ix, iz), 1e-9)
        ix, iz = ix / inorm, iz / inorm
        tx, tz = -iz, ix

        hw = 0.5 * float(alc.width_m)
        depth = float(alc.depth_m)
        height = float(alc.height_m)
        front_reach = max(24.0, 0.85 * depth)
        pad_xy = max(hw, depth * 1.8, front_reach) + 12.0

        ix0 = max(0, int(math.floor((cx - pad_xy - x0_w) / step_m)))
        ix1 = min(int(sx), int(math.ceil((cx + pad_xy - x0_w) / step_m)) + 1)
        iy0 = max(0, int(math.floor((cy - 16.0 - y0_up) / step_m)))
        iy1 = min(int(sy), int(math.ceil((cy + height + 16.0 - y0_up) / step_m)) + 1)
        iz0 = max(0, int(math.floor((cz - pad_xy - z0_w) / step_m)))
        iz1 = min(int(sz), int(math.ceil((cz + pad_xy - z0_w) / step_m)) + 1)
        if ix1 <= ix0 or iy1 <= iy0 or iz1 <= iz0:
            continue

        X = xs[ix0:ix1, None, None]
        Y = ys[None, iy0:iy1, None]
        Z = zs[None, None, iz0:iz1]

        dx = X - cx
        dz = Z - cz
        u = dx * ix + dz * iz     # + into cliff rock, - out into open air
        w = dx * tx + dz * tz     # along cliff strike
        v = Y - cy                # height above alcove floor lip

        rng = np.random.default_rng(int(alc.seed))

        # 3D asymmetric exfoliation & rock fracture displacement (broad -> fine, non-periodic!)
        n_macro = _rock_fbm3(u, v, w, int(alc.seed) + 11, (38.0, 19.0), (1.0, 0.55))
        n_med = _rock_fbm3(u, v, w, int(alc.seed) + 29, (11.0, 5.2, 2.6), (1.0, 0.48, 0.22))

        # 2 steep conjugate tectonic joint sets (sharp blocky angular sandstone fracture offsets!)
        j_off = np.zeros(n_macro.shape, dtype=np.float64)
        for j_i in range(2):
            ang = float(rng.uniform(-0.85, 0.85) + (j_i * 1.15))
            sp = float(rng.uniform(7.5, 12.5))
            coord = (u * math.cos(ang) + w * math.sin(ang) + 0.85 * n_macro) / sp
            frac_s = coord - np.floor(coord)
            dihedral = np.exp(-((np.minimum(frac_s, 1.0 - frac_s) * sp) / 0.55) ** 2)
            block_id = np.sin(np.floor(coord) * 12.9898 + float(alc.seed + 71 * j_i))
            j_off += 0.85 * block_id - 0.80 * dihedral

        # 5 crisp stepped sedimentary caprock & wall bedding ledges (real cantilevered slab spalling, NOT soft egg!)
        bed_z = cy + np.sort(rng.uniform(0.14 * height, 0.98 * height, size=5))
        bed_step = np.zeros(n_macro.shape, dtype=np.float64)
        for bi, bz in enumerate(bed_z):
            sign = 1.0 if (bi % 2 == 0) else -1.0
            bed_step += sign * 0.72 * np.tanh((Y - (bz + 0.45 * n_macro)) / 0.42)

        # Lateral natural asymmetry (real alcoves are never mirror symmetric)
        w_eff = w + 2.6 * n_macro + 0.10 * hw * np.tanh(u / max(depth, 1.0))
        wn = w_eff / max(hw, 1.0)

        # Gently rising concave sandy/talus alcove floor bench transitioning cleanly to outer cliff apron
        v_floor = (
            0.16 * np.maximum(u, 0.0)
            - 0.14 * np.maximum(-u, 0.0)
            + 2.0 * np.minimum(wn * wn, 1.6)
            + 0.70 * n_macro
            + 0.30 * n_med
        )

        # Angular flat-slab cantilevered sedimentary overhang with feathered horizontal bedding-plane lateral wings
        # (avoids vertical cookie-cutter side cuts on wide landscape views while keeping crisp flat spalled roof slabs!)
        u_pos = np.maximum(u, 0.0)
        wing_taper = np.power(np.clip(1.0 - 0.72 * (wn * wn), 0.06, 1.0), 1.45)
        d_eff = np.maximum((depth * wing_taper) + 2.2 * n_macro + 1.10 * j_off + 1.05 * bed_step, 2.5)
        h_eff = np.maximum(height * np.power(np.clip(1.0 - 0.55 * (wn * wn), 0.18, 1.0), 0.65) + 1.6 * n_macro + 0.85 * j_off, 3.5)
        u_n = u_pos / d_eff
        v_above = np.maximum(v - v_floor, 0.0)
        v_n = v_above / h_eff
        p_w = float(alc.arch_power)
        # High power on v_n (3.8) yields flat cantilevered caprock roof slabs; smooth wing_taper feathers ends into strata!
        q = np.power(np.abs(wn) ** max(p_w, 2.4) + np.power(u_n, 2.8) + np.power(v_n, 3.8), 1.0 / 2.8)

        r_scale = min(depth, height, hw)
        d_dome = (q - 1.0) * r_scale

        # Add fractured sandstone surface roughness on ceiling & walls (attenuated smoothly near sandy floor)
        wall_w = np.clip((v - v_floor) / 2.5, 0.0, 1.0)
        d_dome = d_dome + wall_w * (0.95 * n_med + 0.90 * j_off + 0.75 * bed_step)

        d_floor = v_floor - v
        d_front = -front_reach - u

        alc_sdf = _smax(d_dome, d_floor, k=1.1)
        alc_sdf = _smax(alc_sdf, d_front, k=1.2)

        # Optional recessed wide horizontal basal bedding-plane spring-seepage shadow recess (Zion Weeping Rock style —
        # low flat shale-contact undercut rather than a symmetrical centered cartoon mousehole doorway!)
        if alc.cavern_throat:
            t_side = 1.0 if (int(alc.seed) % 2 == 0) else -1.0
            w_t0 = t_side * 0.18 * hw
            w_curve = w - (w_t0 + 1.4 * n_macro)
            v_t_fl = v_floor - 1.2 + 0.04 * np.maximum(u - 0.6 * depth, 0.0)
            t_w = 0.44 * hw + 1.2 * n_med
            t_h = 4.6 + 0.8 * n_macro
            vt_n = np.maximum(v - v_t_fl, 0.0) / np.maximum(t_h, 2.0)
            wt_n = w_curve / np.maximum(t_w, 3.0)
            u_t_end = 1.22 * depth
            u_t_start = 0.52 * depth
            d_t_arch = (np.sqrt(wt_n * wt_n + (vt_n ** 2.4)) - 1.0) * np.minimum(t_w, t_h) + 0.50 * n_med
            d_t_fl = v_t_fl - v
            d_t_back = u - u_t_end
            d_t_front = u_t_start - u
            throat_sdf = _smax(_smax(d_t_arch, d_t_fl, k=1.8), _smax(d_t_back, d_t_front, k=2.8), k=2.6)
            alc_sdf = _smin(alc_sdf, throat_sdf, k=4.2)

        out[ix0:ix1, iy0:iy1, iz0:iz1] = np.minimum(out[ix0:ix1, iy0:iy1, iz0:iz1], alc_sdf)

    return out


def arch_void_field(
    arches: list[NaturalArch],
    x0_w: float,
    y0_up: float,
    z0_w: float,
    sx: int,
    sy: int,
    sz: int,
    step_m: float,
) -> np.ndarray:
    """Compute `(sx, sy, sz)` signed void field (`< 0` inside arch air) for natural ridge-neck stone arches."""
    out = np.full((int(sx), int(sy), int(sz)), 1e6, dtype=np.float64)
    if not arches:
        return out
    xs = float(x0_w) + np.arange(int(sx), dtype=np.float64) * float(step_m)
    ys = float(y0_up) + np.arange(int(sy), dtype=np.float64) * float(step_m)
    zs = float(z0_w) + np.arange(int(sz), dtype=np.float64) * float(step_m)

    for arch in arches:
        cx, cy, cz = [float(v) for v in arch.center_world]
        ux, uz = float(arch.through_xz[0]), float(arch.through_xz[1])
        un = max(math.hypot(ux, uz), 1e-9)
        ux, uz = ux / un, uz / un
        tx, tz = -uz, ux
        hw = 0.5 * float(arch.span_m)
        hh = float(arch.height_m)
        hl = 0.5 * float(arch.through_len_m)
        pad = max(hw, hl) + 14.0

        ix0 = max(0, int(math.floor((cx - pad - x0_w) / step_m)))
        ix1 = min(int(sx), int(math.ceil((cx + pad - x0_w) / step_m)) + 1)
        iy0 = max(0, int(math.floor((cy - 12.0 - y0_up) / step_m)))
        iy1 = min(int(sy), int(math.ceil((cy + hh + 14.0 - y0_up) / step_m)) + 1)
        iz0 = max(0, int(math.floor((cz - pad - z0_w) / step_m)))
        iz1 = min(int(sz), int(math.ceil((cz + pad - z0_w) / step_m)) + 1)
        if ix1 <= ix0 or iy1 <= iy0 or iz1 <= iz0:
            continue

        X = xs[ix0:ix1, None, None]
        Y = ys[None, iy0:iy1, None]
        Z = zs[None, None, iz0:iz1]
        dx, dz = X - cx, Z - cz
        u = dx * ux + dz * uz
        w = dx * tx + dz * tz
        v = Y - cy

        n_m = _rock_fbm3(u, v, w, int(arch.seed) + 17, (24.0, 10.0), (1.0, 0.48))
        n_f = _rock_fbm3(u, v, w, int(arch.seed) + 43, (5.5, 2.5), (0.65, 0.28))
        w_asym = w + 1.5 * n_m + 0.08 * hw * np.tanh((v - 0.5 * hh) / max(hh, 1.0))
        w_eff = w_asym / max(hw, 1.0)
        v_fl = -1.2 - 0.04 * np.abs(u) + 1.5 * (w_eff * w_eff) + 0.40 * n_m
        v_eff = np.maximum(v - v_fl, 0.0) / np.maximum(hh + 1.1 * n_m, 3.0)
        p_w = 2.05 if arch.style == "sandstone" else 1.90
        p_v = 2.15 if arch.style == "sandstone" else 1.95
        q = np.power(np.abs(w_eff) ** p_w + np.power(v_eff, p_v), 1.0 / 2.05)
        d_tube = (q - 1.0) * min(hw, hh) + 0.55 * n_f
        d_floor = v_fl - v
        d_ends = np.abs(u) - hl
        d_arch = _smax(_smax(d_tube, d_floor, k=1.4), d_ends, k=1.8)
        out[ix0:ix1, iy0:iy1, iz0:iz1] = np.minimum(out[ix0:ix1, iy0:iy1, iz0:iz1], d_arch)
    return out


def coastal_stratified_rock_delta(
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    x_ref: float,
    z_ref: float,
    seed: int = 307,
) -> np.ndarray:
    """Shared Pillar 1+5 dipping angular sedimentary bedrock & jittered-Voronoi fracture relief `(sx, sy, sz)`.

    Produces authentic non-uniform flat-faced rock courses, sharp recessed shale partings, and irregular vertical
    joint cleavage blocks (ZERO sinusoidal corduroy pillows, ZERO periodic Cartesian waffle grids!). Shared by
    main coastal sea cliffs, cave arch roofs, AND detached offshore sea stacks so strata match bed-for-bed.
    """
    sx, sy, sz = len(xs), len(ys), len(zs)
    dx_r = xs[:, None] - float(x_ref)
    dz_r = zs[None, :] - float(z_ref)
    # Gentle tectonic dip + broad natural fold (continuous across cliffs & offshore sea stacks)
    fold_xz = 1.5 * np.sin(dx_r / 34.0 + 0.4) + 1.0 * np.cos(dz_r / 29.0 - 0.3)
    dip_xz = 0.048 * dx_r - 0.022 * dz_r + fold_xz  # (sx, sz)

    # Non-uniform irregular sedimentary stratigraphic column from y=-24m to y=+140m (varying 1.65..3.65m beds
    # so every 12m cliff buttress or offshore sea stack slices through 4-5 distinct crisp stone courses!)
    rng = np.random.default_rng(int(seed))
    edges_list = [-24.0]
    while edges_list[-1] < 145.0:
        edges_list.append(edges_list[-1] + float(rng.uniform(1.65, 3.65)))
    bed_edges = np.asarray(edges_list, dtype=np.float64)
    n_beds = len(bed_edges) - 1
    # Alternating hard blocky sandstone/limestone courses (-outward) and recessed shale beds (+inward)
    bed_resist = rng.uniform(-0.56, 0.48, size=n_beds)
    for bi in range(1, n_beds):
        if bed_resist[bi] * bed_resist[bi - 1] > 0.06:
            bed_resist[bi] *= -0.82
    bed_part_amp = rng.uniform(0.24, 0.46, size=len(bed_edges))

    # Build fast 1D stratigraphic lookup table (0.05m resolution) — strictly C-infinity smooth at 0.36m voxel scale
    # so Marching Cubes produces crisp angular rock ledges with ZERO Minecraft staircasing or rounded corduroy!
    lut_y0, lut_y1, lut_dy = -24.0, 145.0, 0.05
    lut_y = np.arange(lut_y0, lut_y1 + 0.5 * lut_dy, lut_dy, dtype=np.float64)
    lut_bed = np.zeros_like(lut_y)
    lut_part = np.zeros_like(lut_y)
    for bi in range(n_beds):
        y_a, y_b = bed_edges[bi], bed_edges[bi + 1]
        # Crisp flat-faced sedimentary rock courses with smooth 0.52m bevels (resolvable cleanly on 0.36m voxels!)
        w_in = 0.5 * (np.tanh((lut_y - y_a) / 0.52) - np.tanh((lut_y - y_b) / 0.52))
        lut_bed += w_in * bed_resist[bi]
    for ci, yc in enumerate(bed_edges):
        # Crisp recessed horizontal bedding-plane parting crevice between stone courses
        lut_part += bed_part_amp[ci] * np.exp(-(((lut_y - yc) / 0.44) ** 2))
    lut_total = lut_bed + lut_part  # positive = recessed into rock, negative = proud hard rock course

    # 2D non-periodic jittered Voronoi vertical fracture crevices (strictly continuous edge distance -> ZERO jumps!)
    cell_s = 9.2
    wx_2 = xs[:, None]
    wz_2 = zs[None, :]
    ix0 = np.floor(wx_2 / cell_s).astype(np.int64)
    iz0 = np.floor(wz_2 / cell_s).astype(np.int64)

    def _h2(ia: np.ndarray, ib: np.ndarray, sd: np.uint64) -> np.ndarray:
        with np.errstate(over="ignore"):
            h = (ia.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)) ^ (ib.astype(np.uint64) * np.uint64(0xBF58476D1CE4E5B9)) ^ sd
            h = h + np.uint64(0x9E3779B97F4A7C15)
            h = (h ^ (h >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            h = (h ^ (h >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            h = h ^ (h >> np.uint64(31))
        return (h >> np.uint64(40)).astype(np.float64) * (1.0 / 8388608.0) - 1.0

    sd64 = np.uint64(seed + 911)
    d1 = np.full((sx, sz), 1e18, dtype=np.float64)
    d2 = np.full((sx, sz), 1e18, dtype=np.float64)
    for dz_i in (-1, 0, 1):
        for dx_i in (-1, 0, 1):
            cx_i = ix0 + dx_i
            cz_i = iz0 + dz_i
            ox_c = (cx_i.astype(np.float64) + 0.5 + 0.38 * _h2(cx_i, cz_i, sd64 + np.uint64(17))) * cell_s
            oz_c = (cz_i.astype(np.float64) + 0.5 + 0.38 * _h2(cx_i, cz_i, sd64 + np.uint64(59))) * cell_s
            dc = np.hypot(wx_2 - ox_c, wz_2 - oz_c)
            m1 = dc < d1
            m2 = (~m1) & (dc < d2)
            d2 = np.where(m1, d1, np.where(m2, dc, d2))
            d1 = np.where(m1, dc, d1)

    edge_d = 0.5 * (d2 - d1)
    # Continuous vertical joint cleavage clefts (0.68m half-width resolves smoothly without voxel stepping!)
    joint_cleft = 0.30 * np.exp(-((edge_d / 0.68) ** 2))

    # Continuous multi-scale 3D angular rock fracture undulation (breaks horizontal beds into natural cliff buttresses!)
    X3 = xs[:, None, None]
    Y3 = ys[None, :, None]
    Z3 = zs[None, None, :]
    crag_var = _rock_fbm3(X3, Y3 * 1.4, Z3, seed + 41, (14.0, 5.8, 2.4), (0.38, 0.24, 0.11))
    # Modulate stratigraphic elevation slightly by smooth 3D rock fracture warp so ledges crack & pinch naturally
    y_strat = Y3 + dip_xz[:, None, :] + 0.45 * crag_var
    li = np.clip(np.round((y_strat - lut_y0) / lut_dy).astype(np.int32), 0, len(lut_y) - 1)
    bed_val = lut_total[li]
    # Modulate bed projection smoothly laterally so hard ledges break into natural cliff outcrops
    lat_mod = 0.72 + 0.42 * _rock_fbm3(X3, Y3 * 0.45, Z3, seed + 83, (18.0, 7.5), (0.65, 0.35))
    out = bed_val * np.clip(lat_mod, 0.30, 1.35) + joint_cleft[:, None, :] + 0.55 * crag_var
    return ndimage.gaussian_filter(out, sigma=0.45, mode="nearest")


def cliff_overhang_recess(
    spec: CliffOverhangSpec,
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    ht: np.ndarray,
    slope_deg_xz: np.ndarray,
    drop_xz: np.ndarray,
) -> np.ndarray:
    """Compute `(sx, sy, sz)` horizontal cliff-face recess (metres INTO rock, positive = true 3D undercut overhang!).

    Zero everywhere `slope < min_slope_deg` or `drop < min_drop_m`, guaranteeing 100% seamless chunk boundaries.
    """
    sx, sy, sz = len(xs), len(ys), len(zs)
    # Smooth slope & cliff-height gate strictly zero on gentle slopes & plateaus
    s_gate = np.clip((slope_deg_xz - float(spec.min_slope_deg)) / 12.0, 0.0, 1.0)
    s_gate = s_gate * s_gate * (3.0 - 2.0 * s_gate)
    d_gate = np.clip((drop_xz - float(spec.min_drop_m)) / 16.0, 0.0, 1.0)
    d_gate = d_gate * d_gate * (3.0 - 2.0 * d_gate)
    xz_gate = s_gate * d_gate
    if float(xz_gate.max()) < 1e-4:
        return np.zeros((sx, sy, sz), dtype=np.float64)

    X = xs[:, None, None]
    Y = ys[None, :, None]
    Z = zs[None, None, :]

    # Protect upper caprock rim (top 5 m of cliff stays intact cantilevered slab!) and suppress far from surface
    depth_below_surf = ht[:, None, :] - Y
    # Only deform within +/- 18 m of the natural cliff face (zero effect deep inside mountain or high in sky!)
    near_face = np.exp(-((depth_below_surf / 18.0) ** 2))
    # Caprock brow protection: keep highest rim ledges proud while recessing soft strata right below them!
    h_loc_max = ndimage.maximum_filter(ht, size=max(5, int(round(12.0 / max(abs(xs[1] - xs[0]), 0.5)))))
    rim_protect = np.clip((h_loc_max[:, None, :] - 5.0 - Y) / 6.0, 0.0, 1.0)

    rng = np.random.default_rng(int(spec.seed))
    recess_max = float(spec.max_recess_m)

    # Optional cliff-wide master stratigraphic shale-contact horizons (`master_bed_elevs`):
    # Runs a continuous horizontal recessed bedding seam all the way across steep cliff walls at the exact
    # stratigraphic horizon(s) where alcoves nucleate so alcoves lock naturally into cliff-wide geology!
    master_bed = np.zeros((sx, sy, sz), dtype=np.float64)
    if spec.master_bed_elevs:
        x_mid = 0.5 * float(xs[0] + xs[-1])
        z_mid = 0.5 * float(zs[0] + zs[-1])
        n_mb = _rock_fbm3(X, Y * 0.15, Z, int(spec.seed) + 61, (85.0, 32.0), (1.05, 0.42))
        dip_mb = 0.011 * (X - x_mid) - 0.008 * (Z - z_mid) + n_mb
        for mb_y in spec.master_bed_elevs:
            dy_mb = (Y + dip_mb) - float(mb_y)
            up_m = np.clip((dy_mb + 2.8) / 3.4, 0.0, 1.0)
            dn_m = np.clip((6.6 - dy_mb) / 1.9, 0.0, 1.0)
            seam = (up_m * up_m * (3.0 - 2.0 * up_m)) * (dn_m * dn_m * (3.0 - 2.0 * dn_m))
            master_bed = np.maximum(master_bed, 0.76 * recess_max * seam)

    if spec.style == "coastal_notch":
        # Authentic wave-cut basal sea-cliff notch right above waterline (`sea_level - 1 m .. +6.5 m`)
        h_sea = Y - float(spec.sea_level)
        notch = np.exp(-(((h_sea - 1.6) / 2.6) ** 2))
        n_w = _rock_fbm3(X, Y, Z, int(spec.seed) + 7, (22.0, 9.0), (0.30, 0.15))
        raw = recess_max * np.clip(notch * (0.85 + n_w), 0.0, 1.25)
        return raw * xz_gate[:, None, :] * near_face * rim_protect

    if spec.style == "karst_tower":
        # Chinese fenglin / tropical tower karst 3D basal swamp/water-table solution notch (Monroe 1976; Waltham 2008):
        # 1) Deep continuous horizontal water-table / floodplain lateral corrosion notch strictly at tower base (`0..7 m` above plain)!
        # 2) Irregular non-periodic paleo-phreatic bedding overhangs (gated by broad 50m 3D fracture patches — ZERO periodic waffle grids!).
        dx_step = max(abs(float(xs[1] - xs[0])) if sx > 1 else 1.0, 0.4)
        z_plain_base = float(np.percentile(ht, 18))
        h_above_plain = Y - z_plain_base
        basal_notch = np.exp(-(((h_above_plain - 2.6) / 3.2) ** 2))
        n_broad = _rock_fbm3(X, Y * 0.35, Z, int(spec.seed) + 19, (68.0, 31.0), (0.70, 0.35))
        n_fine = _rock_fbm3(X, Y * 0.25, Z, int(spec.seed) + 31, (19.0, 8.5), (0.55, 0.28))
        # Irregular non-uniform bedding ledges (`22..38 m` apart, active only in natural fracture lenses where `n_broad > 0.22`)
        sp_k = max(float(spec.bed_spacing_m) * 1.8, 26.0)
        ph_k = ((Y + 0.012 * X - 0.009 * Z + 3.2 * n_broad) / sp_k) % 1.0
        lens_gate = np.clip((n_broad - 0.18) / 0.45, 0.0, 1.0)
        bed_ledge = np.exp(-(((ph_k - 0.35) / 0.09) ** 2)) * lens_gate
        raw = np.maximum(recess_max * np.clip(0.92 * basal_notch * (0.85 + 0.30 * n_fine) + 0.38 * bed_ledge, 0.0, 1.20), master_bed)
        h_sm_k = ndimage.gaussian_filter(ht, sigma=max(2.0, 7.0 / dx_step), mode="nearest")
        backing_k = np.clip((h_sm_k - (ht - 9.0)) / 8.0, 0.0, 1.0)
        return raw * xz_gate[:, None, :] * backing_k[:, None, :] * near_face * rim_protect

    if spec.style == "columnar_basalt":
        # Polygonal vertical basalt joint columns (3-axis 60-deg joint prism walls) + horizontal flow-contact undercuts!
        col_d = 6.5
        a0 = float(rng.uniform(0.0, math.pi / 3.0))
        col_step = np.zeros((sx, 1, sz), dtype=np.float64)
        for k_j in range(3):
            ang = a0 + k_j * (math.pi / 3.0)
            c_coord = (xs[:, None] * math.cos(ang) + zs[None, :] * math.sin(ang)) / col_d
            cell_id = np.floor(c_coord)
            frac = c_coord - cell_id
            # Sharp vertical joint groove + stepped hexagonal column faces!
            groove = np.exp(-((np.minimum(frac, 1.0 - frac) * col_d) / 0.45) ** 2)
            col_step[:, 0, :] += 0.38 * np.sin(cell_id * 19.13 + k_j * 7.7) + 0.55 * groove
        # Basal lava-flow contact notch + colonnade/entablature transition bench
        flow_z = Y + 0.015 * X - 0.012 * Z
        flow_notch = np.maximum(0.0, np.sin(2.0 * math.pi * flow_z / max(float(spec.bed_spacing_m), 10.0))) ** 2.6
        raw = np.maximum(recess_max * (0.65 * flow_notch + 0.35 * np.clip(col_step, -0.4, 1.2)), master_bed)
        return raw * xz_gate[:, None, :] * near_face * rim_protect

    # Default: "sedimentary" (Colorado Plateau Wingate/Kayenta/Navajo & stratified limestone karst cliff overhangs!)
    # Physically grounded differential-resistance ledges: solid resistant sandstone blocks stepping cleanly over
    # recessed shale undercuts (2.5..4.5 m recess with sloped talus base & crisp overhang brow — ZERO thin floating wafers!).
    n_dip = _rock_fbm3(X, Y * 0.12, Z, int(spec.seed) + 13, (110.0, 48.0), (1.8, 0.7))
    z_bed = Y + 0.016 * X - 0.012 * Z + n_dip
    sp1 = max(float(spec.bed_spacing_m), 12.0)
    # Asymmetric geological notch: gradual sloped shale base rising into a crisp recessed undercut directly
    # underneath a thick solid resistant caprock ledge (55% thick caprock, 45% recessed shale -> ZERO thin fins!)
    ph1 = (z_bed / sp1) - np.floor(z_bed / sp1)
    # Ramp smoothly from 0 at ph1=0.05 -> peak 1.0 at ph1=0.38 -> crisp bevel back to 0 by ph1=0.52; solid caprock 0.52..1.0!
    up_r = np.clip((ph1 - 0.04) / 0.34, 0.0, 1.0)
    dn_r = np.clip((0.54 - ph1) / 0.14, 0.0, 1.0)
    soft1 = (up_r * up_r * (3.0 - 2.0 * up_r)) * (dn_r * dn_r * (3.0 - 2.0 * dn_r))
    # Broad gentle conjugate joint block modulation (steps overhangs laterally without shredding thin spurs!)
    j_mod = np.ones((sx, 1, sz), dtype=np.float64)
    for j_i in range(2):
        ang = float(rng.uniform(-0.7, 0.7) + j_i * 1.4)
        jsp = float(rng.uniform(16.0, 26.0))
        coord = (xs[:, None] * math.cos(ang) + zs[None, :] * math.sin(ang)) / jsp
        bid = np.floor(coord)
        j_mod[:, 0, :] *= 0.76 + 0.34 * (0.5 + 0.5 * np.sin(bid * 17.31 + j_i * 5.9))
    n_det = _rock_fbm3(X, Y, Z, int(spec.seed) + 37, (16.0, 7.0), (0.12, 0.06))
    # Strictly non-negative inward recess (0..recess_max) so rock never balloons outward into floating shelves
    raw = np.maximum(recess_max * np.clip(soft1 * j_mod + 0.35 * n_det * soft1, 0.0, 1.05), master_bed)
    # Also suppress overhangs on thin convex ridges/spurs (`local_mean < ht - 6 m`) so narrow fins never slice through!
    h_sm_spur = ndimage.gaussian_filter(ht, sigma=max(2.0, 8.0 / max(abs(xs[1] - xs[0]), 0.5)), mode="nearest")
    backing_gate = np.clip((h_sm_spur - (ht - 8.0)) / 8.0, 0.0, 1.0)
    return raw * xz_gate[:, None, :] * backing_gate[:, None, :] * near_face * rim_protect


def karst_hydro_void_field(
    springs_world: np.ndarray,
    sinks_world: np.ndarray,
    ground_fn,
    x0_w: float,
    y0_up: float,
    z0_w: float,
    sx: int,
    sy: int,
    sz: int,
    step_m: float,
    seed: int = 404,
) -> np.ndarray:
    """Sculpt crisp 3D karst resurgence spring caverns (at aquifer daylight!) and stepped swallet/ponor entrance funnels."""
    out = np.full((int(sx), int(sy), int(sz)), 1e6, dtype=np.float64)
    if (springs_world is None or not len(springs_world)) and (sinks_world is None or not len(sinks_world)):
        return out
    xs = float(x0_w) + np.arange(int(sx), dtype=np.float64) * float(step_m)
    ys = float(y0_up) + np.arange(int(sy), dtype=np.float64) * float(step_m)
    zs = float(z0_w) + np.arange(int(sz), dtype=np.float64) * float(step_m)
    x1_w, z1_w = xs[-1], zs[-1]

    # 1) Active resurgence spring caverns cutting horizontally into the cliff/valley headwall right at aquifer water table!
    if springs_world is not None and len(springs_world):
        for k, row in enumerate(springs_world):
            sx_w, sy_w, sz_w, active, q_m3s = [float(v) for v in row[:5]]
            if not (x0_w - 30.0 <= sx_w <= x1_w + 30.0 and z0_w - 30.0 <= sz_w <= z1_w + 30.0):
                continue
            # Local uphill direction INTO the spring headwall
            gx = (ground_fn(sx_w + 8.0, sz_w) - ground_fn(sx_w - 8.0, sz_w)) / 16.0
            gz = (ground_fn(sx_w, sz_w + 8.0) - ground_fn(sx_w, sz_w - 8.0)) / 16.0
            gn = max(math.hypot(gx, gz), 1e-4)
            ix, iz = gx / gn, gz / gn
            tx, tz = -iz, ix
            # Scale spring portal cleanly by routed discharge (bigger river resurgence -> wider arched spring grotto!)
            sc_q = float(np.clip(1.0 + 0.18 * math.log1p(max(q_m3s, 0.0)), 0.85, 1.85))
            hw = 5.5 * sc_q
            hh = 6.2 * sc_q
            depth = 22.0 * sc_q
            pad = max(depth, hw) + 12.0
            ix0 = max(0, int(math.floor((sx_w - pad - x0_w) / step_m)))
            ix1 = min(int(sx), int(math.ceil((sx_w + pad - x0_w) / step_m)) + 1)
            iy0 = max(0, int(math.floor((sy_w - 6.0 - y0_up) / step_m)))
            iy1 = min(int(sy), int(math.ceil((sy_w + hh + 8.0 - y0_up) / step_m)) + 1)
            iz0 = max(0, int(math.floor((sz_w - pad - z0_w) / step_m)))
            iz1 = min(int(sz), int(math.ceil((sz_w + pad - z0_w) / step_m)) + 1)
            if ix1 <= ix0 or iy1 <= iy0 or iz1 <= iz0:
                continue
            X, Y, Z = xs[ix0:ix1, None, None], ys[None, iy0:iy1, None], zs[None, None, iz0:iz1]
            u = (X - sx_w) * ix + (Z - sz_w) * iz
            w = (X - sx_w) * tx + (Z - sz_w) * tz
            v = Y - (sy_w - 1.2)
            nf = _rock_fbm3(u, v, w, int(seed) + 19 * k, (10.0, 4.2), (0.65, 0.30))
            d_arch = (np.sqrt((w / hw) ** 2 + (np.maximum(v, 0.0) / hh) ** 2) - 1.0) * min(hw, hh) + nf
            d_fl = -v + 0.3 * nf
            d_end = _smax(u - depth, -14.0 - u, k=2.0)
            d_sp = _smax(_smax(d_arch, d_fl, k=1.2), d_end, k=1.6)
            out[ix0:ix1, iy0:iy1, iz0:iz1] = np.minimum(out[ix0:ix1, iy0:iy1, iz0:iz1], d_sp)

    # 2) Major karst swallets / ponor funnel shafts opening downward from sinkhole centers into the vadose zone!
    if sinks_world is not None and len(sinks_world):
        for k, row in enumerate(sinks_world):
            kx_w, ky_w, kz_w, km2, kind = [float(v) for v in row[:5]]
            if not (x0_w - 25.0 <= kx_w <= x1_w + 25.0 and z0_w - 25.0 <= kz_w <= z1_w + 25.0):
                continue
            r_top = float(np.clip(5.5 + 3.2 * math.sqrt(max(km2, 0.05)), 5.0, 14.0))
            shaft_d = float(np.clip(14.0 + 4.0 * math.sqrt(max(km2, 0.05)), 12.0, 26.0))
            pad = r_top + 8.0
            ix0 = max(0, int(math.floor((kx_w - pad - x0_w) / step_m)))
            ix1 = min(int(sx), int(math.ceil((kx_w + pad - x0_w) / step_m)) + 1)
            iy0 = max(0, int(math.floor((ky_w - shaft_d - 4.0 - y0_up) / step_m)))
            iy1 = min(int(sy), int(math.ceil((ky_w + 8.0 - y0_up) / step_m)) + 1)
            iz0 = max(0, int(math.floor((kz_w - pad - z0_w) / step_m)))
            iz1 = min(int(sz), int(math.ceil((kz_w + pad - z0_w) / step_m)) + 1)
            if ix1 <= ix0 or iy1 <= iy0 or iz1 <= iz0:
                continue
            X, Y, Z = xs[ix0:ix1, None, None], ys[None, iy0:iy1, None], zs[None, None, iz0:iz1]
            r_xy = np.hypot(X - kx_w, Z - kz_w)
            t_depth = np.clip((ky_w - Y) / shaft_d, 0.0, 1.0)
            # Flared doline rim funnel narrowing cleanly into a rocky vertical vadose ponor throat
            r_fun = r_top * (0.34 + 0.66 * np.exp(-3.2 * t_depth))
            nf = _rock_fbm3(X, Y, Z, int(seed) + 31 * k + 7, (8.0, 3.5), (0.70, 0.32))
            d_rad = (r_xy - r_fun) + nf
            d_bot = (ky_w - shaft_d) - Y
            d_sw = _smax(d_rad, d_bot, k=1.5)
            out[ix0:ix1, iy0:iy1, iz0:iz1] = np.minimum(out[ix0:ix1, iy0:iy1, iz0:iz1], d_sw)
    return out


def _export_ply_ascii_or_binary(verts: np.ndarray, faces: np.ndarray, vcol_rgb_u8: np.ndarray | None, out_path: Path):
    """Export clean triangle PLY compatible with Blender 5 `bpy.ops.wm.ply_import` (Z-up world frame)."""
    import trimesh
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if vcol_rgb_u8 is not None and vcol_rgb_u8.shape[1] == 3:
        rgba = np.concatenate([vcol_rgb_u8, np.full((len(verts), 1), 255, dtype=np.uint8)], axis=1)
    else:
        rgba = vcol_rgb_u8
    m = trimesh.Trimesh(vertices=verts.astype(np.float32), faces=faces.astype(np.int32), vertex_colors=rgba, process=False)
    m.export(str(out_path))


def _taubin_smooth(V: np.ndarray, F: np.ndarray, iters: int = 6, lam: float = 0.5, mu: float = -0.53) -> np.ndarray:
    """Volume-preserving Taubin smoothing with boundary vertices pinned."""
    if iters <= 0 or not len(F):
        return V
    V = np.asarray(V, dtype=np.float64).copy()
    e_all = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]], axis=0)
    e_sorted = np.sort(e_all, axis=1)
    uniq, counts = np.unique(e_sorted, axis=0, return_counts=True)
    boundary = np.zeros(len(V), dtype=bool)
    b_edges = uniq[counts == 1]
    if len(b_edges):
        boundary[b_edges.ravel()] = True
    u = np.concatenate([uniq[:, 0], uniq[:, 1]])
    v = np.concatenate([uniq[:, 1], uniq[:, 0]])
    deg = np.bincount(u, minlength=len(V)).astype(np.float64)
    interior = (~boundary) & (deg > 0)
    inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0)
    for _ in range(int(iters)):
        for alpha in (lam, mu):
            acc = np.zeros_like(V)
            np.add.at(acc, u, V[v])
            avg = acc * inv_deg[:, None]
            V[interior] += alpha * (avg[interior] - V[interior])
    return V.astype(np.float32)


def generate_breakdown_boulders_ply(
    centers_xyz: np.ndarray,
    widths: np.ndarray,
    out_ply: Path | str,
    seed: int = 7,
    avoid_xyz: tuple[float, float, float] | np.ndarray | None = None,
    clear: float = 9.0,
    rough: float = 0.095,
    floor_fn=None,
    aspect_tall: float = 1.0,
    embed_frac: float = 0.24,
    subdiv: int = 2,
    scree_cobbles: int = 3,
) -> Path | None:
    """Generate high-detail angular fractured rockfall blocks + talus scree cobbles (Z-up PLY), strictly floor-grounded."""
    from scipy.spatial import ConvexHull

    rng = np.random.default_rng(int(seed))
    avoid = np.asarray(avoid_xyz, dtype=np.float64) if avoid_xyz is not None else None
    Vs, Fs, off = [], [], 0

    def _subdivide_once(Vb: np.ndarray, Fb: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        edge: dict[tuple[int, int], int] = {}
        nv = [Vb]
        n0 = len(Vb)
        F2 = []
        for a_, b_, c_ in Fb:
            def _mid(p: int, q: int) -> int:
                key = (p, q) if p < q else (q, p)
                if key not in edge:
                    edge[key] = n0 + len(edge)
                    nv.append((0.5 * (Vb[p] + Vb[q]))[None])
                return edge[key]
            ab, bc, ca = _mid(int(a_), int(b_)), _mid(int(b_), int(c_)), _mid(int(c_), int(a_))
            F2.extend([[a_, ab, ca], [ab, b_, bc], [ca, bc, c_], [ab, bc, ca]])
        return np.concatenate(nv, axis=0), np.asarray(F2, dtype=np.int32)

    def _unit_icosphere(n_sub: int) -> tuple[np.ndarray, np.ndarray]:
        """Uniform subdivided icosphere (zero coarse ConvexHull origami crease lines!)."""
        phi = 0.5 * (1.0 + math.sqrt(5.0))
        V = np.array([
            [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
            [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
            [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
        ], dtype=np.float64)
        V /= np.linalg.norm(V, axis=1, keepdims=True)
        F = np.array([
            [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
            [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
            [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
            [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
        ], dtype=np.int32)
        for _ in range(int(n_sub)):
            V, F = _subdivide_once(V, F)
            V /= np.linalg.norm(V, axis=1, keepdims=True)
        return V, F

    ico_hi = _unit_icosphere(max(2, int(subdiv) + 1))  # 1,280 uniform faces per hero rockfall block!
    ico_lo = _unit_icosphere(max(2, int(subdiv)))      # 320 uniform faces per scree cobble!

    def _make_rock_mesh(L: float, B: float, T: float, n_sub: int, r_amp: float) -> tuple[np.ndarray, np.ndarray]:
        """Sculpt a sharp angular fractured cliff rockfall block via crisp planar joint/bedding cleavage cuts
        on a high-res uniform icosphere (ZERO melted potatoes, ZERO sparse 8-tri origami!)."""
        V0, Fb = ico_hi if n_sub >= int(subdiv) else ico_lo
        Vb = V0.copy()
        # 1) Carve 11..15 crisp planar rock cleavage faces (flat bedding top/bottom + sharp tectonic joint facets!)
        n_planes = int(rng.integers(11, 16))
        for p_i in range(n_planes):
            if p_i < 2:
                n_p = np.array([rng.uniform(-0.14, 0.14), rng.uniform(-0.14, 0.14), 1.0 if p_i == 0 else -1.0])
                n_p /= np.linalg.norm(n_p)
                d_cut = float(rng.uniform(0.54, 0.72))
            else:
                n_p = rng.normal(size=3)
                n_p[2] *= 0.48
                n_p /= max(float(np.linalg.norm(n_p)), 1e-9)
                d_cut = float(rng.uniform(0.50, 0.84))
            proj = Vb @ n_p
            # Crisp weathered rock arris (`k_bev = 0.024` -> sharp broken stone edges, NEVER melted potatoes!)
            k_bev = 0.024
            excess = 0.5 * ((proj - d_cut) + np.sqrt((proj - d_cut) ** 2 + k_bev * k_bev))
            Vb = Vb - (0.97 * excess)[:, None] * n_p[None, :]

        # 2) Scale to angular rockfall slab proportions [L, B, T]
        Vb = Vb * np.array([0.58 * L, 0.58 * B, 0.58 * T])

        # 3) Subtle crisp fractured surface relief + sharp horizontal cleavage steps (NO Taubin melting!)
        R_dir = Vb / np.maximum(np.linalg.norm(Vb, axis=1, keepdims=True), 1e-6)
        w = np.zeros(len(Vb), dtype=np.float64)
        for k_ in range(5):
            d_ = rng.normal(size=3)
            d_ /= max(float(np.linalg.norm(d_)), 1e-9)
            wl = max(L / (1.5 * (1.9 ** k_)), 0.12)
            ph = rng.uniform(0.0, 2.0 * math.pi)
            s = np.sin(Vb @ d_ * (2.0 * math.pi / wl) + ph)
            w += (0.50 * s + 0.50 * (1.0 - 2.0 * np.abs(s))) * (0.56 ** k_)
        bed_w = 0.22 * np.tanh(np.sin(Vb[:, 2] * (2.0 * math.pi / max(0.28 * T, 0.16)) + rng.uniform(0, 6.28)) * 4.0)
        Vb = Vb + R_dir * (r_amp * L * (0.20 * w + 0.14 * bed_w))[:, None]
        return Vb, Fb.copy()

    for idx in range(len(centers_xyz)):
        c0 = np.asarray(centers_xyz[idx], dtype=np.float64)
        W = float(widths[idx]) if idx < len(widths) else 6.0
        if avoid is not None and np.linalg.norm(c0 - avoid) < clear:
            continue
        # Main fractured caprock blocks (1..3 per talus cluster) + surrounding smaller scree cobbles
        n_blocks = int(rng.integers(1, 4))
        total_items = n_blocks + int(scree_cobbles)
        for k in range(total_items):
            is_cobble = k >= n_blocks
            if is_cobble:
                L = float(rng.uniform(0.35, 1.15))
                B = float(rng.uniform(0.55 * L, 0.90 * L))
                T = float(rng.uniform(0.28 * L, 0.65 * L))
                Vb, Fb = _make_rock_mesh(L, B, T, max(1, int(subdiv) - 1), rough * 1.15)
                off_xy = rng.normal(0.0, max(1.1, 0.34 * W), size=2)
                tilt = 0.32
                emb = max(float(embed_frac), 0.32)
            else:
                L = float(rng.uniform(max(1.2, 0.16 * W), max(2.6, 0.38 * W)))
                B = float(rng.uniform(0.52 * L, 0.86 * L))
                T = float(rng.uniform(0.34 * L, 0.62 * L)) * float(aspect_tall)
                Vb, Fb = _make_rock_mesh(L, B, T, int(subdiv), rough)
                off_xy = rng.normal(0.0, max(0.7, 0.18 * W), size=2)
                tilt = 0.22
                emb = float(embed_frac)

            a, b, c = rng.uniform(0, 6.28), rng.uniform(-tilt, tilt), rng.uniform(-tilt, tilt)
            Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
            Rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
            Ry = np.array([[math.cos(c), 0, math.sin(c)], [0, 1, 0], [-math.sin(c), 0, math.cos(c)]])
            Vb = Vb @ (Rz @ Rx @ Ry).T
            bx = float(c0[0] + off_xy[0])
            by = float(c0[1] + off_xy[1])
            if avoid is not None and math.hypot(bx - float(avoid[0]), by - float(avoid[1])) < clear:
                continue
            if floor_fn is not None:
                rad_x = 0.45 * float(Vb[:, 0].max() - Vb[:, 0].min())
                rad_y = 0.45 * float(Vb[:, 1].max() - Vb[:, 1].min())
                zs_f = []
                for sx_o, sy_o in ((0.0, 0.0), (rad_x, 0.0), (-rad_x, 0.0), (0.0, rad_y), (0.0, -rad_y)):
                    zf = floor_fn(bx + sx_o, by + sy_o)
                    if zf is not None and math.isfinite(zf):
                        zs_f.append(float(zf))
                if not zs_f:
                    continue
                base_z = min(zs_f)
            else:
                base_z = float(c0[2])
            Vb += np.array([[bx, by, base_z - float(Vb[:, 2].min()) - emb * T]])
            Vs.append(Vb.astype(np.float32))
            Fs.append(Fb + off)
            off += len(Vb)
    if not Vs:
        return None
    V_all = np.concatenate(Vs, axis=0)
    F_all = np.concatenate(Fs, axis=0)
    C_all = np.zeros((len(V_all), 3), dtype=np.uint8)
    C_all[:, 0] = 45
    C_all[:, 2] = 255
    out_p = Path(out_ply)
    _export_ply_ascii_or_binary(V_all, F_all, C_all, out_p)
    return out_p


class CaveTile:
    """Manages one grown 3D volumetric cave/karst/lava-tube/sea-cave tile from C++ `yomi_caves`."""

    def __init__(
        self,
        ptr: int,
        stats: CaveStats,
        H_window: np.ndarray,
        n: int,
        margin: int,
        dx: float,
        x0_w: float,
        z0_w: float,
    ):
        self._lib = load_lib()
        self._ptr = ctypes.c_void_p(ptr)
        self.stats = stats
        self.H = np.asarray(H_window, dtype=np.float64)
        self.n = int(n)
        self.margin = int(margin)
        self.dx = float(dx)
        self.x0 = float(x0_w)
        self.z0 = float(z0_w)
        self.tile_m = float(self.n) * self.dx

    def close(self):
        if getattr(self, "_ptr", None) is not None and self._ptr.value:
            self._lib.yomi_caves_site_free(self._ptr)
            self._ptr = ctypes.c_void_p(None)

    def __del__(self):
        self.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    @classmethod
    def grow_from_heightfield(
        cls,
        H_window: np.ndarray,
        n: int = 256,
        margin: int = 128,
        dx: float = 7.5,
        x0: float = 0.0,
        z0: float = 0.0,
        tx: int = 0,
        ty: int = 0,
        rock: int = ROCK_LIMESTONE,
        coast_rock: int = -1,
        sea: float = float("nan"),
        keep_hall_inputs: bool = False,
    ) -> "CaveTile":
        """Grow a tile's full C++ cave network directly from an `(n + 2*margin, n + 2*margin)` height window."""
        lib = load_lib()
        H = np.ascontiguousarray(H_window, dtype=np.float64)
        exp_side = int(n) + 2 * int(margin)
        if H.shape != (exp_side, exp_side):
            raise ValueError(f"Expected H_window shape {(exp_side, exp_side)}, got {H.shape}")
        st = np.zeros(16, dtype=np.float64)
        st[15] = 1.0 if keep_hall_inputs else 0.0
        ptr = lib.yomi_caves_grow_tile_at(
            H.ravel(), int(n), int(margin), float(dx), float(x0), float(z0),
            int(tx), int(ty), int(rock), int(coast_rock), float(sea), st,
        )
        if not ptr:
            raise RuntimeError("yomi_caves_grow_tile_at returned NULL")
        coast_packed = int(round(st[15]))
        sea_caves = coast_packed % 1000
        arches = coast_packed // 1000
        stats = CaveStats(
            passages_km=float(st[0]),
            connected_share=float(st[1]),
            segments=int(round(st[2])),
            halls=int(round(st[3])),
            sinks=int(round(st[4])),
            springs=int(round(st[5])),
            routed_sinks=int(round(st[6])),
            mouths=int(round(st[7])),
            stages=int(round(st[8])),
            seconds=float(st[9]),
            hall_void_m3=float(st[10]),
            tallest_hall_m=float(st[11]),
            drawn_halls=int(round(st[13])),
            lava_tubes=int(round(st[14])),
            sea_caves=sea_caves,
            arches=arches,
        )
        return cls(ptr, stats, H, n, margin, dx, x0, z0)

    @classmethod
    def grow_from_streamer(
        cls,
        streamer,
        tx: int = 0,
        ty: int = 0,
        rock: int = ROCK_LIMESTONE,
        coast_rock: int = -1,
        sea: float = float("nan"),
        n: int = 256,
        margin: int = 128,
        dx: float = 7.5,
        origin_world_xy: tuple[float, float] = (0.0, 0.0),
    ) -> "CaveTile":
        """Query seamless `(n + 2*margin)` terrain @ `7.5 m` from `InfiniteTerrainStreamer` and grow C++ caves."""
        tile_m = float(n) * float(dx)
        x0_w = float(origin_world_xy[0]) + float(tx) * tile_m
        z0_w = float(origin_world_xy[1]) + float(ty) * tile_m
        q_x0 = x0_w - float(margin) * float(dx)
        q_z0 = z0_w - float(margin) * float(dx)
        side = int(n) + 2 * int(margin)
        H_win = streamer.query_region(float(dx), q_x0, q_z0, side, side).astype(np.float64)
        return cls.grow_from_heightfield(
            H_win, n=n, margin=margin, dx=dx, x0=x0_w, z0=z0_w, tx=tx, ty=ty,
            rock=rock, coast_rock=coast_rock, sea=sea,
        )

    def digest(self) -> int:
        return int(self._lib.yomi_caves_site_digest(self._ptr))

    def touches(self, x0_w: float, y0_up: float, z0_w: float, x1_w: float, y1_up: float, z1_w: float) -> bool:
        return bool(self._lib.yomi_caves_site_touches(self._ptr, x0_w, y0_up, z0_w, x1_w, y1_up, z1_w))

    def void_field(self, x0_w: float, y0_up: float, z0_w: float, sx: int, sy: int, sz: int, step: float, chunk: int = 48) -> np.ndarray:
        """Return `(sx, sy, sz)` float64 signed void field (negative inside cave, positive outside) on world lattice.

        Automatically bricks large volumes into `chunk^3` sub-blocks with O(1) `touches()` culling so C++ `carve_block`
        only evaluates locally overlapping cave segments (100x-500x faster on mountain-scale boxes, bit-exact identical).
        """
        sx, sy, sz = int(sx), int(sy), int(sz)
        step = float(step)
        x0_w, y0_up, z0_w = float(x0_w), float(y0_up), float(z0_w)
        if sx <= chunk and sy <= chunk and sz <= chunk:
            if not self.touches(x0_w, y0_up, z0_w, x0_w + (sx - 1) * step, y0_up + (sy - 1) * step, z0_w + (sz - 1) * step):
                return np.full((sx, sy, sz), 1e9, dtype=np.float64)
            out = np.empty(sx * sy * sz, dtype=np.float64)
            self._lib.yomi_caves_site_void_field(self._ptr, x0_w, y0_up, z0_w, sx, sy, sz, step, out)
            return out.reshape((sx, sy, sz))

        out = np.full((sx, sy, sz), 1e9, dtype=np.float64)
        for ix in range(0, sx, chunk):
            nx = min(chunk, sx - ix)
            bx0 = x0_w + ix * step
            bx1 = bx0 + (nx - 1) * step
            for iy in range(0, sy, chunk):
                ny = min(chunk, sy - iy)
                by0 = y0_up + iy * step
                by1 = by0 + (ny - 1) * step
                for iz in range(0, sz, chunk):
                    nz = min(chunk, sz - iz)
                    bz0 = z0_w + iz * step
                    bz1 = bz0 + (nz - 1) * step
                    if not self.touches(bx0, by0, bz0, bx1, by1, bz1):
                        continue
                    sub = np.empty(nx * ny * nz, dtype=np.float64)
                    self._lib.yomi_caves_site_void_field(self._ptr, bx0, by0, bz0, nx, ny, nz, step, sub)
                    out[ix:ix + nx, iy:iy + ny, iz:iz + nz] = sub.reshape((nx, ny, nz))
        return out

    def column(self, x_w: float, y_up: float, z_w: float, reach: float = 80.0) -> tuple[bool, float, float]:
        """Return `(inside_cave, floor_y, roof_y)` at world `(x_w, y_up, z_w)`."""
        fr = np.zeros(2, dtype=np.float64)
        ok = self._lib.yomi_caves_site_column(self._ptr, float(x_w), float(y_up), float(z_w), float(reach), fr)
        return bool(ok), float(fr[0]), float(fr[1])

    def below(self, x_w: float, z_w: float, top_up: float, depth: float = 220.0) -> tuple[bool, float, float]:
        """Return `(has_hollow, floor_y, roof_y)` for first cavity below `top_up` at world `(x_w, z_w)`."""
        fr = np.zeros(2, dtype=np.float64)
        ok = self._lib.yomi_caves_site_below(self._ptr, float(x_w), float(z_w), float(top_up), float(depth), fr)
        return bool(ok), float(fr[0]), float(fr[1])

    def ground_at(self, x_w: float, z_w: float) -> float:
        """Bilinear natural surface height matching C++ `ground(x0 + (c - margin + 0.5)*dx)` indexing."""
        fx = (float(x_w) - self.x0) / self.dx + self.margin - 0.5
        fz = (float(z_w) - self.z0) / self.dx + self.margin - 0.5
        return float(ndimage.map_coordinates(self.H, [[fz], [fx]], order=1, mode="nearest")[0])

    def openings(self, world_frame: bool = True) -> np.ndarray:
        """Return `(M, 4)` array of `(x_east, y_up, z_north, width)` if `world_frame=True`, else site-local `(x, y_north, z_up, width)`."""
        buf = np.zeros((2048, 4), dtype=np.float64)
        n = int(self._lib.yomi_caves_site_openings(self._ptr, buf.ravel(), 2048))
        arr = buf[:min(n, 2048)].copy()
        if not len(arr):
            return arr
        if world_frame:
            # Site local q = (x_local, y_local=z_north_local, z_up, width) -> world (x_east, y_up, z_north, width)
            return np.stack([self.x0 + arr[:, 0], arr[:, 2], self.z0 + arr[:, 1], arr[:, 3]], axis=1)
        return arr

    def halls(self, world_frame: bool = True) -> list[dict]:
        """Return grown stoping breakdown halls with world bounding box, volume, height, and doline coordinates."""
        probe = np.zeros((1, 13), dtype=np.float64)
        n = int(self._lib.yomi_caves_site_halls(self._ptr, probe.ravel(), 0))
        if n <= 0:
            return []
        buf = np.zeros((n, 13), dtype=np.float64)
        self._lib.yomi_caves_site_halls(self._ptr, buf.ravel(), n)
        out = []
        ox = self.x0 if world_frame else 0.0
        oz = self.z0 if world_frame else 0.0
        for r in buf:
            if world_frame:
                box = (ox + float(r[0]), float(r[2]), oz + float(r[1]), ox + float(r[3]), float(r[5]), oz + float(r[4]))
                dol = None if math.isnan(r[10]) else (ox + float(r[10]), float(r[12]), oz + float(r[11]))
            else:
                box = tuple(float(v) for v in r[:6])
                dol = None if math.isnan(r[10]) else (float(r[10]), float(r[11]), float(r[12]))
            center = (0.5 * (box[0] + box[3]), 0.5 * (box[1] + box[4]), 0.5 * (box[2] + box[5]))
            out.append({
                "box": box,
                "center": center,
                "void_m3": float(r[6]),
                "tallest_m": float(r[7]),
                "plan_m": (float(r[8]), float(r[9])),
                "doline": dol,
            })
        return out

    def segments(self, world_frame: bool = True) -> np.ndarray:
        """Return `(M, 14)` segments in Blender Z-up order `(ax, ay_north, az_up, bx, by_north, bz_up, w0, h0, w1, h1, active, open, kind, branch)`."""
        probe = np.zeros((1, 14), dtype=np.float64)
        n = int(self._lib.yomi_caves_site_segments(self._ptr, probe.ravel(), 0))
        if n <= 0:
            return np.zeros((0, 14), dtype=np.float64)
        buf = np.zeros((n, 14), dtype=np.float64)
        self._lib.yomi_caves_site_segments(self._ptr, buf.ravel(), n)
        if world_frame:
            buf[:, 0] += self.x0
            buf[:, 3] += self.x0
            buf[:, 1] += self.z0
            buf[:, 4] += self.z0
        return buf

    def water_table(self) -> np.ndarray | None:
        """Return `(n, n)` active aquifer hydraulic head (water-table elevation in meters) over the core tile, or None."""
        probe = np.zeros(1, dtype=np.float64)
        cnt = int(self._lib.yomi_caves_site_water_table(self._ptr, probe, 0))
        if cnt != self.n * self.n:
            return None
        buf = np.empty(cnt, dtype=np.float64)
        self._lib.yomi_caves_site_water_table(self._ptr, buf, cnt)
        return buf.reshape((self.n, self.n))

    def seated_delta(self) -> np.ndarray | None:
        """Return `(n, n)` karst surface seating delta (`Hs - H_orig`: dolines, blind valleys, spring pocket valleys, collapse skylights)."""
        probe = np.zeros(1, dtype=np.float64)
        cnt = int(self._lib.yomi_caves_site_seated_delta(self._ptr, probe, 0))
        if cnt != self.n * self.n:
            return None
        buf = np.empty(cnt, dtype=np.float64)
        self._lib.yomi_caves_site_seated_delta(self._ptr, buf, cnt)
        return buf.reshape((self.n, self.n))

    def sinks(self, world_frame: bool = True) -> np.ndarray:
        """Return `(M, 5)` sinks/swallets: `(x_east, y_up, z_north, km2, kind)` if `world_frame=True` else site-local."""
        probe = np.zeros(5, dtype=np.float64)
        n = int(self._lib.yomi_caves_site_sinks(self._ptr, probe, 0))
        if n <= 0:
            return np.zeros((0, 5), dtype=np.float64)
        buf = np.zeros((n, 5), dtype=np.float64)
        self._lib.yomi_caves_site_sinks(self._ptr, buf.ravel(), n)
        if world_frame:
            return np.stack([self.x0 + buf[:, 0], buf[:, 2], self.z0 + buf[:, 1], buf[:, 3], buf[:, 4]], axis=1)
        return buf

    def springs(self, world_frame: bool = True) -> np.ndarray:
        """Return `(M, 5)` springs: `(x_east, y_up, z_north, active_today, discharge_m3s)` if `world_frame=True`."""
        probe = np.zeros(5, dtype=np.float64)
        n = int(self._lib.yomi_caves_site_springs(self._ptr, probe, 0))
        if n <= 0:
            return np.zeros((0, 5), dtype=np.float64)
        buf = np.zeros((n, 5), dtype=np.float64)
        self._lib.yomi_caves_site_springs(self._ptr, buf.ravel(), n)
        if world_frame:
            return np.stack([self.x0 + buf[:, 0], buf[:, 2], self.z0 + buf[:, 1], buf[:, 3], buf[:, 4]], axis=1)
        return buf

    def outcrop_field(
        self,
        x0_w: float,
        y0_up: float,
        z0_w: float,
        sx: int,
        sy: int,
        sz: int,
        step: float,
        outcrop_m: float = 1.4,
    ) -> np.ndarray:
        """Evaluate C++17 `carve_native` CarveRock undulating joint-thrown cliff-band field (`(sx, sy, sz)` float64)."""
        out = np.zeros(int(sx) * int(sy) * int(sz), dtype=np.float64)
        if float(outcrop_m) <= 0.0:
            return out.reshape((int(sx), int(sy), int(sz)))
        self._lib.yomi_caves_site_outcrop_field(
            self._ptr, float(x0_w), float(y0_up), float(z0_w),
            int(sx), int(sy), int(sz), float(step), float(outcrop_m), out,
        )
        return out.reshape((int(sx), int(sy), int(sz)))

    def detect_natural_arches(
        self,
        max_arches: int = 2,
        min_ridge_prom_m: float = 24.0,
        neck_dist_m: float = 28.0,
        style: str = "sandstone",
        seed: int = 303,
    ) -> list[NaturalArch]:
        """Scan tile heightfield for existing narrow high-relief ridge necks suitable for natural stone arches."""
        m = self.margin
        H_core = self.H[m:m + self.n, m:m + self.n]
        h_sm = ndimage.gaussian_filter(H_core, sigma=max(2.0, 26.0 / self.dx), mode="nearest")
        prom = H_core - h_sm
        pad_c = max(14, int(round(90.0 / self.dx)))
        order = np.argsort(-prom.ravel())
        arches: list[NaturalArch] = []
        picked: list[tuple[float, float]] = []

        for k in order[:5000]:
            if prom.ravel()[k] < 10.0:
                break
            r, c = divmod(int(k), self.n)
            if not (pad_c <= r < self.n - pad_c and pad_c <= c < self.n - pad_c):
                continue
            wx = self.x0 + (c + 0.5) * self.dx
            wz = self.z0 + (r + 0.5) * self.dx
            if any(math.hypot(wx - px, wz - pz) < 220.0 for px, pz in picked):
                continue
            h_crest = self.ground_at(wx, wz)
            best_dir = None
            best_drop = 0.0
            best_fl = 0.0
            for deg in range(0, 180, 30):
                ar = math.radians(deg)
                ux, uz = math.cos(ar), math.sin(ar)
                h_pos = min(self.ground_at(wx + d * ux, wz + d * uz) for d in (neck_dist_m, neck_dist_m + 14.0))
                h_neg = min(self.ground_at(wx - d * ux, wz - d * uz) for d in (neck_dist_m, neck_dist_m + 14.0))
                drop_both = min(h_crest - h_pos, h_crest - h_neg)
                if drop_both > best_drop:
                    best_drop = drop_both
                    best_dir = (ux, uz)
                    best_fl = max(h_pos, h_neg)
            if best_dir is None or best_drop < float(min_ridge_prom_m):
                continue
            arch_h = float(np.clip(best_drop - 11.0, 12.0, 26.0))
            arch_w = float(np.clip(1.25 * arch_h, 16.0, 34.0))
            arches.append(NaturalArch(
                center_world=(wx, best_fl + 1.5, wz),
                through_xz=best_dir,
                span_m=arch_w,
                height_m=arch_h,
                through_len_m=max(64.0, 2.4 * neck_dist_m),
                style=style,
                seed=int(seed) + len(arches) * 53,
            ))
            picked.append((wx, wz))
            if len(arches) >= int(max_arches):
                break
        return arches

    def export_rock_structure(
        self,
        box_world: tuple[float, float, float, float, float, float],
        out_npz: Path | str,
        h_und: float = 0.5,
    ) -> Path:
        """Export C++ CarveRock bed/joint structure `.npz` for Blender Cycles adaptive micro-displacement."""
        x0_w, y0_up, z0_w, x1_w, y1_up, z1_w = [float(v) for v in box_world]
        joints_az = np.zeros(2, dtype=np.float64)
        spacing = ctypes.c_double(0.0)
        n_joints = ctypes.c_int(0)
        nb = int(self._lib.yomi_caves_site_rock_info(
            self._ptr, None, None, None, 0, joints_az, ctypes.byref(spacing), ctypes.byref(n_joints),
        ))
        part = np.ascontiguousarray(np.zeros(max(nb, 1), dtype=np.float64))
        rates = np.ascontiguousarray(np.zeros(max(nb + 1, 1), dtype=np.float64))
        hard = np.ascontiguousarray(np.zeros(max(nb + 1, 1), dtype=np.uint8))
        self._lib.yomi_caves_site_rock_info(
            self._ptr,
            part.ctypes.data if nb > 0 else None,
            rates.ctypes.data if nb > 0 else None,
            hard.ctypes.data if nb > 0 else None,
            nb, joints_az, ctypes.byref(spacing), ctypes.byref(n_joints),
        )
        part = part[:nb]
        rates = rates[:nb + 1] if nb > 0 else rates[:0]
        hard = hard[:nb + 1] if nb > 0 else hard[:0]
        nj = int(n_joints.value)
        js = max(float(spacing.value), 1.0)

        ox_site = x0_w - self.x0
        oy_site = z0_w - self.z0
        nx = max(2, int(math.ceil((x1_w - x0_w) / h_und)) + 1)
        ny = max(2, int(math.ceil((z1_w - z0_w) / h_und)) + 1)
        nz = max(2, int(math.ceil((y1_up - y0_up) / h_und)) + 1)

        und_flat = np.ascontiguousarray(np.zeros(nx * ny, dtype=np.float64))
        self._lib.yomi_caves_site_rock_fields(
            self._ptr, ox_site, oy_site, nx, ny, float(h_und), und_flat.ctypes.data,
            -1, 0, -1, None, None,
        )
        und = und_flat.reshape((ny, nx)).T.astype(np.float32)

        planes: dict[str, np.ndarray] = {}
        corners = [
            (ox_site, oy_site),
            (ox_site + (nx - 1) * h_und, oy_site),
            (ox_site, oy_site + (ny - 1) * h_und),
            (ox_site + (nx - 1) * h_und, oy_site + (ny - 1) * h_und),
        ]
        for k in range(nj):
            az = float(joints_az[k])
            a_rad = math.radians(az)
            ca, sa = math.cos(a_rad), math.sin(a_rad)
            ts = [cx * ca - cy * sa for cx, cy in corners]
            i0 = int(math.floor(min(ts) / js)) - 2
            i1 = int(math.ceil(max(ts) / js)) + 2
            cnt = max(1, i1 - i0 + 1)
            pos = np.ascontiguousarray(np.zeros(cnt, dtype=np.float64))
            ap = np.ascontiguousarray(np.zeros(cnt, dtype=np.float64))
            self._lib.yomi_caves_site_rock_fields(
                self._ptr, ox_site, oy_site, 0, 0, h_und, None,
                k, i0, i1, pos.ctypes.data, ap.ctypes.data,
            )
            # Offset plane positions to match world-space Blender shader coordinates
            planes[f"joint{k}_pos"] = pos + (self.x0 * ca - self.z0 * sa)
            planes[f"joint{k}_ap"] = ap

        out_p = Path(out_npz)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_p,
            origin=np.array([x0_w, z0_w, y0_up], dtype=np.float64),
            shape=np.array([nx, ny, nz], dtype=np.int64),
            h=float(h_und),
            und=und,
            partings=part,
            sol=rates,
            hard=hard.astype(bool),
            joint_az=joints_az[:nj],
            **planes,
        )
        return out_p

    def surface_attrs_for_mesh(self, verts_ply: np.ndarray) -> np.ndarray:
        """Compute `(N, 3)` uint8 rock surface attributes (R=height over floor 0..4m, G=wet active, B=dry) for Blender."""
        from scipy.spatial import cKDTree

        segs = self.segments(world_frame=True)
        if not len(segs) or not len(verts_ply):
            C = np.zeros((len(verts_ply), 3), dtype=np.uint8)
            C[:, 0] = 200
            C[:, 2] = 255
            return C
        mids = 0.5 * (segs[:, 0:3] + segs[:, 3:6])
        _, idx = cKDTree(mids).query(verts_ply)
        # Segment floor sits slightly below center in p_z, clamped cleanly for mud/floodband transitions
        floor_z = mids[idx, 2] - 0.3
        h = verts_ply[:, 2] - floor_z
        active = segs[idx, 10] > 0.5
        C = np.zeros((len(verts_ply), 3), dtype=np.uint8)
        C[:, 0] = np.clip(h / 4.0, 0.0, 1.0) * 255.0
        C[:, 1] = np.where(active, 255, 0)
        C[:, 2] = np.where(active, 0, 255)
        return C

    def detect_cliff_alcoves(
        self,
        min_slope_deg: float = 48.0,
        min_drop_m: float = 45.0,
        max_alcoves: int = 4,
        depth_range: tuple[float, float] = (20.0, 30.0),
        width_range: tuple[float, float] = (46.0, 64.0),
        height_range: tuple[float, float] = (22.0, 30.0),
        min_spacing_m: float = 160.0,
        seed: int = 101,
    ) -> list[CliffAlcove]:
        """Scan this tile's terrain heightfield for sheer high-relief cliffs and place physically grounded undercut alcoves."""
        rng = np.random.default_rng(int(seed))
        m = self.margin
        H_core = self.H[m:m + self.n, m:m + self.n]
        gy, gx = np.gradient(H_core, self.dx)
        grad_mag = np.hypot(gx, gy)
        sl_deg = np.degrees(np.arctan(grad_mag))
        hi9 = ndimage.maximum_filter(H_core, size=9)
        lo9 = ndimage.minimum_filter(H_core, size=9)
        drop = hi9 - lo9

        # Prefer sheer cliff walls with substantial caprock overburden above and clear valley apron below
        valid = (sl_deg >= float(min_slope_deg)) & (drop >= float(min_drop_m))
        if not valid.any():
            return []
        score = np.where(valid, sl_deg * drop, -1.0)
        order = np.argsort(-score.ravel())
        pad_c = max(14, int(round(90.0 / self.dx)))
        alcoves: list[CliffAlcove] = []
        picked_xy: list[tuple[float, float]] = []

        for k in order[:8000]:
            if score.ravel()[k] <= 0.0:
                break
            r, c = divmod(int(k), self.n)
            if not (pad_c <= r < self.n - pad_c and pad_c <= c < self.n - pad_c):
                continue
            wx = self.x0 + (c + 0.5) * self.dx
            wz = self.z0 + (r + 0.5) * self.dx
            if any(math.hypot(wx - px, wz - pz) < float(min_spacing_m) for px, pz in picked_xy):
                continue

            # Smoothed local up-slope gradient -> robust inward normal into the cliff massif
            g_win_x = float(gx[max(0, r - 1):r + 2, max(0, c - 1):c + 2].mean())
            g_win_z = float(gy[max(0, r - 1):r + 2, max(0, c - 1):c + 2].mean())
            gn = math.hypot(g_win_x, g_win_z)
            if gn < 1e-4:
                continue
            ix, iz = g_win_x / gn, g_win_z / gn

            # Sample cliff profile along inward normal: out -40m (apron) .. in +45m (caprock plateau)
            s_out = np.array([self.ground_at(wx - d * ix, wz - d * iz) for d in (12.0, 22.0, 34.0, 46.0)])
            s_in = np.array([self.ground_at(wx + d * ix, wz + d * iz) for d in (12.0, 24.0, 36.0, 48.0)])
            h_base = float(np.percentile(s_out, 25))
            h_rim = float(np.percentile(s_in, 80))
            cliff_h = h_rim - h_base
            if cliff_h < float(min_drop_m):
                continue

            depth_m = float(rng.uniform(*depth_range))
            width_m = float(rng.uniform(*width_range))
            # Keep solid caprock overhang >= 16 m above brow lip
            max_h = min(float(height_range[1]), max(16.0, 0.52 * cliff_h))
            min_h = min(float(height_range[0]), max_h)
            height_m = float(rng.uniform(min_h, max_h))
            # Place alcove floor lip right at the lower cliff-skirt sapping horizon (3..8 m above apron so eye-level stands under the overhang!)
            floor_y = h_base + float(rng.uniform(3.0, 7.5))
            if floor_y + height_m > h_rim - 14.0:
                continue

            # Shift anchor horizontally onto the exact cliff toe contour at lower-alcove height (`floor_y + 0.30 * height`)
            mid_target = floor_y + 0.30 * height_m
            best_s = 0.0
            best_err = 1e9
            for s_probe in np.linspace(-18.0, 18.0, 37):
                hp = self.ground_at(wx + s_probe * ix, wz + s_probe * iz)
                err = abs(hp - mid_target)
                if err < best_err:
                    best_err, best_s = err, float(s_probe)
            cx_w = wx + best_s * ix
            cz_w = wz + best_s * iz

            alcoves.append(CliffAlcove(
                center_world=(cx_w, float(floor_y), cz_w),
                inward_xz=(ix, iz),
                depth_m=depth_m,
                width_m=width_m,
                height_m=height_m,
                arch_power=2.0,
                cavern_throat=True,
                seed=int(seed) + len(alcoves) * 37,
            ))
            picked_xy.append((cx_w, cz_w))
            if len(alcoves) >= int(max_alcoves):
                break
        return alcoves

    def extract_mesh(
        self,
        box_world: tuple[float, float, float, float, float, float],  # (x0_w, y0_up, z0_w, x1_w, y1_up, z1_w)
        step_m: float = 0.75,
        mode: str = "carved",  # "carved" (natural rock minus void) | "void" (caves solid in cutaway)
        export_ply: Path | str | None = None,
        export_glb: Path | str | None = None,
        export_obj: Path | str | None = None,
        ply_elevation_color: bool = False,
        taubin_iters: int = 0,
        surface_attrs: bool = False,
        split_surface_ply: Path | str | None = None,
        surface_normal_min: float = 0.72,
        alcoves: list[CliffAlcove] | None = None,
        overhang_spec: CliffOverhangSpec | None = None,
        arches: list[NaturalArch] | None = None,
        carve_outcrop_m: float = 0.0,
        apply_karst_seating: bool = True,
        carve_springs_sinks: bool = False,
        fine_heightfield: tuple[np.ndarray, float, float, float] | None = None,
        watertight_export: bool = True,
        return_sdf: bool = False,
        stress_weathering=None,
        lithology_cfg=None,
        columnar_basalt_amp_m: float = 0.0,
        columnar_basalt_dia_m: float = 2.0,
        ply_stress_color: bool = False,
        use_dual_contour: bool = True,
    ) -> dict:
        """Sample C++17 void field + `carve_native` CarveRock cliff-band outcrops + karst seating + springs/swallets
        + 3D Voronoi columnar basalt + 3D Voxel-FEM stress-coupled weathering & Walk-on-Spheres PDE + alcoves/arches,
        extract sharp-featured mesh via Ju et al. (2002) Hermite QEF Dual Contouring (ZERO Taubin!), and export."""
        from skimage.measure import marching_cubes
        from volumetric.caves.dual_contour import extract_dual_contour_mesh
        import trimesh
        import physics as PH

        x0, y0, z0, x1, y1, z1 = [float(v) for v in box_world]
        sx = max(4, int(math.floor((x1 - x0) / step_m)) + 1)
        sy = max(4, int(math.floor((y1 - y0) / step_m)) + 1)
        sz = max(4, int(math.floor((z1 - z0) / step_m)) + 1)
        # Machine-safety voxel budget guard (`02_replacements.md` Rule 4: memory check before any voxel allocation!)
        if sx * sy * sz > 16_000_000:
            scale_step = ((sx * sy * sz) / 14_000_000.0) ** (1.0 / 3.0)
            step_m = float(step_m) * scale_step
            sx = max(4, int(math.floor((x1 - x0) / step_m)) + 1)
            sy = max(4, int(math.floor((y1 - y0) / step_m)) + 1)
            sz = max(4, int(math.floor((z1 - z0) / step_m)) + 1)

        if self.touches(x0, y0, z0, x1, y1, z1):
            void = self.void_field(x0, y0, z0, sx, sy, sz, step_m)  # (sx, sy, sz): void < 0 inside cave
        else:
            void = np.full((sx, sy, sz), 1e9, dtype=np.float64)
        if alcoves:
            alc_void = alcove_void_field(alcoves, x0, y0, z0, sx, sy, sz, step_m)
            void = np.minimum(void, alc_void)
        if arches:
            arch_void = arch_void_field(arches, x0, y0, z0, sx, sy, sz, step_m)
            void = np.minimum(void, arch_void)
        if carve_springs_sinks:
            sp_w = self.springs(world_frame=True)
            sk_w = self.sinks(world_frame=True)
            kh_void = karst_hydro_void_field(sp_w, sk_w, self.ground_at, x0, y0, z0, sx, sy, sz, step_m)
            void = np.minimum(void, kh_void)

        # Select heightfield for natural surface (optional sub-meter streamed fine patch or tile's 7.5 m grid)
        if fine_heightfield is not None:
            H_eval = np.asarray(fine_heightfield[0], dtype=np.float64)
            dx_eval = float(fine_heightfield[1])
            qx0_eval = float(fine_heightfield[2])
            qz0_eval = float(fine_heightfield[3])
        else:
            H_eval = self.H
            dx_eval = self.dx
            qx0_eval = self.x0 - self.margin * self.dx
            qz0_eval = self.z0 - self.margin * self.dx

        if mode == "void":
            # Pad outer 1-voxel slice so cutaway solid closes cleanly at box walls
            sdf = void.copy()
            sdf[0, :, :] = np.maximum(sdf[0, :, :], 0.25)
            sdf[-1, :, :] = np.maximum(sdf[-1, :, :], 0.25)
            sdf[:, 0, :] = np.maximum(sdf[:, 0, :], 0.25)
            sdf[:, -1, :] = np.maximum(sdf[:, -1, :], 0.25)
            sdf[:, :, 0] = np.maximum(sdf[:, :, 0], 0.25)
            sdf[:, :, -1] = np.maximum(sdf[:, :, -1], 0.25)
        elif mode == "carved":
            # Compose exact natural ground SDF + coupled C++17 karst seating delta (dolines, blind valleys,
            # spring pocket valleys, collapse skylights!) + continuous 3D cliff overhangs + caves/alcoves/arches!
            xs = x0 + np.arange(sx, dtype=np.float64) * step_m
            zs = z0 + np.arange(sz, dtype=np.float64) * step_m
            ys = y0 + np.arange(sy, dtype=np.float64) * step_m
            xx, zz = np.meshgrid(xs, zs, indexing="ij")  # (sx, sz)
            fi = (zz - qz0_eval) / dx_eval - 0.5
            fj = (xx - qx0_eval) / dx_eval - 0.5
            coords = np.stack([fi.ravel(), fj.ravel()], axis=0)
            ht_lin = ndimage.map_coordinates(H_eval, coords, order=1, mode="nearest").reshape((sx, sz))
            # TVD-clamped C^2 cubic B-spline (`order=3`) eliminates 1.88 m / 7.5 m bilinear grid-facet creases on steep 70+ deg
            # cliffs & karst towers while clamping strictly within the 2x2 cell min/max (zero Gibbs rim overshoot!) and tapering
            # to `ht_lin` on the outer 5 m border so `hole` cutouts stitch with 0.000 m seam!
            ht_cub_raw = ndimage.map_coordinates(H_eval, coords, order=3, mode="nearest").reshape((sx, sz))
            ny_e, nx_e = H_eval.shape
            i0_c = np.clip(np.floor(fi).astype(np.int32), 0, ny_e - 1)
            i1_c = np.clip(i0_c + 1, 0, ny_e - 1)
            j0_c = np.clip(np.floor(fj).astype(np.int32), 0, nx_e - 1)
            j1_c = np.clip(j0_c + 1, 0, nx_e - 1)
            c00 = H_eval[i0_c, j0_c]; c01 = H_eval[i0_c, j1_c]
            c10 = H_eval[i1_c, j0_c]; c11 = H_eval[i1_c, j1_c]
            ht_cub = np.clip(ht_cub_raw, np.minimum(np.minimum(c00, c01), np.minimum(c10, c11)), np.maximum(np.maximum(c00, c01), np.maximum(c10, c11)))
            ex_b = np.minimum(xs - x0, (x0 + (sx - 1) * step_m) - xs)
            ez_b = np.minimum(zs - z0, (z0 + (sz - 1) * step_m) - zs)
            w_cub = np.clip((np.minimum(ex_b[:, None], ez_b[None, :]) - 2.5) / 5.5, 0.0, 1.0)
            w_cub = w_cub * w_cub * (3.0 - 2.0 * w_cub)
            ht = (1.0 - w_cub) * ht_lin + w_cub * ht_cub

            # Apply C++17 karst surface seating delta (`Hs - H_orig`) seamlessly onto fine heightfield!
            if apply_karst_seating:
                dh_k = self.seated_delta()
                if dh_k is not None and float(np.max(np.abs(dh_k))) > 1e-3:
                    ki = (zz - self.z0) / self.dx - 0.5
                    kj = (xx - self.x0) / self.dx - 0.5
                    in_tile = (ki >= 0.0) & (ki <= self.n - 1.0) & (kj >= 0.0) & (kj <= self.n - 1.0)
                    dh_samp = ndimage.map_coordinates(
                        dh_k, np.stack([ki.ravel(), kj.ravel()], axis=0), order=3, mode="constant", cval=0.0,
                    ).reshape((sx, sz))
                    ht = ht + np.where(in_tile, dh_samp * w_cub, 0.0)

            # Smooth heightfield ONLY for slope gating (kills isolated 1-pixel ANE gradient spikes -> ZERO pinhole dimples!)
            ht_g = ndimage.gaussian_filter(ht, sigma=max(0.85, 1.4 / max(step_m, 0.3)), mode="nearest")
            gz_ht, gx_ht = np.gradient(ht_g, step_m)
            grad_ht = np.hypot(gx_ht, gz_ht)
            invn = 1.0 / np.sqrt(1.0 + grad_ht * grad_ht)

            # Perimeter taper for overhang/coastal relief -> 0.000m seam vs outer terrain
            edge_f = None
            ht_base = ht
            if alcoves:
                # Analytical 33-deg rockfall colluvial talus apron cone (Kirkby & Statham 1975) deposited on the
                # cliff-foot bench directly downslope (`-inward_xz`) of each alcove mouth, feathered cleanly by `w_cub`!
                z_thal_guard = float(np.percentile(ht_g, 8)) + 1.6
                above_thal = np.clip((ht_g - z_thal_guard) / 2.5, 0.0, 1.0)
                rest_slope = 1.0 - np.clip((grad_ht - 0.72) / 0.36, 0.0, 1.0)
                talus_dh = np.zeros_like(ht)
                for alc in alcoves:
                    acx, acy, acz = [float(v) for v in alc.center_world]
                    aix, aiz = float(alc.inward_xz[0]), float(alc.inward_xz[1])
                    ain = max(math.hypot(aix, aiz), 1e-9)
                    aix, aiz = aix / ain, aiz / ain
                    atx, atz = -aiz, aix
                    dx_a = xx - acx
                    dz_a = zz - acz
                    u_out = -(dx_a * aix + dz_a * aiz)
                    w_lat = dx_a * atx + dz_a * atz
                    below_lip = np.clip(((acy - 2.0) - ht_g) / 5.0, 0.0, 1.0)
                    half_fan = 0.36 * float(alc.width_m) + 0.42 * np.maximum(u_out, 0.0)
                    u_gate = np.clip((u_out - 3.0) / 10.0, 0.0, 1.0) * np.exp(-((np.maximum(u_out - 20.0, 0.0) / 36.0) ** 2))
                    w_gate = np.exp(-((w_lat / np.maximum(half_fan, 8.0)) ** 2))
                    ang_f = np.arctan2(w_lat, np.maximum(u_out, 4.0))
                    r_f = np.hypot(np.maximum(u_out, 0.0), w_lat)
                    chute = 1.0 + 0.14 * np.sin(ang_f * 9.0 + float(alc.seed)) + 0.07 * np.sin(r_f / 2.4)
                    amp_t = min(0.28 * float(alc.depth_m), 7.2)
                    talus_dh = np.maximum(talus_dh, amp_t * below_lip * rest_slope * above_thal * u_gate * w_gate * chute)
                ht_base = ht_base + talus_dh * w_cub

            if overhang_spec is not None:
                ex_f = np.minimum(xs - x0, (x0 + (sx - 1) * step_m) - xs)
                ez_f = np.minimum(zs - z0, (z0 + (sz - 1) * step_m) - zs)
                edge_f = np.clip(np.minimum(ex_f[:, None], ez_f[None, :]) / 11.0, 0.0, 1.0)
                edge_f = edge_f * edge_f * (3.0 - 2.0 * edge_f)
                if overhang_spec.style == "coastal_notch":
                    # Relax tiny 2.5D ANE vertical ridge-flute curtains strictly on near-vertical coastal walls (>52 deg)
                    # BEFORE adding outcrop/basalt/recess offsets so nothing is ever overwritten!
                    vert_w = np.clip((grad_ht - 1.25) / 0.85, 0.0, 1.0)
                    vert_w = vert_w * vert_w * (3.0 - 2.0 * vert_w) * edge_f
                    if float(vert_w.max()) > 1e-4:
                        ht_rel = ndimage.gaussian_filter(ht_base, sigma=max(2.5, 2.2 / max(step_m, 0.3)), mode="nearest")
                        ht_base = (1.0 - 0.72 * vert_w) * ht_base + (0.72 * vert_w) * ht_rel
                elif overhang_spec.style == "columnar_basalt":
                    # Flood-basalt colonnade / entablature step steepening (`24 m` lava flow units): turns >= 30 deg
                    # volcanic gorge walls into crisp vertical 65-78 deg basalt colonnade cliffs separated by flat flow-top benches!
                    col_gate = np.clip((grad_ht - 0.56) / 0.34, 0.0, 1.0)
                    col_gate = col_gate * col_gate * (3.0 - 2.0 * col_gate) * edge_f * w_cub
                    if float(col_gate.max()) > 1e-4:
                        h_flow = max(float(overhang_spec.bed_spacing_m), 22.0)
                        ht_sm_c = ndimage.gaussian_filter(ht_base, sigma=max(1.6, 3.0 / max(step_m, 0.35)), mode="nearest")
                        u_fl = (ht_sm_c / h_flow) - np.floor(ht_sm_c / h_flow)
                        s_pi_c = np.sin(np.pi * u_fl)
                        dh_col = -0.21 * h_flow * np.sin(2.0 * np.pi * u_fl) * (s_pi_c * s_pi_c)
                        ht_base = ht_base + col_gate * dh_col

            if ht_base is not ht:
                ht_g = ndimage.gaussian_filter(ht_base, sigma=max(0.85, 1.3 / max(step_m, 0.3)), mode="nearest")
                gz_ht, gx_ht = np.gradient(ht_g, step_m)
                grad_ht = np.hypot(gx_ht, gz_ht)
                invn = 1.0 / np.sqrt(1.0 + grad_ht * grad_ht)

            natural_sdf = (ys[None, :, None] - ht_base[:, None, :]) * invn[:, None, :]

            # Authentic C++17 `carve_native` CarveRock undulating cliff-band outcrops on sheer cliffs only
            # (pre-smoothed slope gate + continuous smooth outcrop -> zero pinhole dimples or waffle grids!)
            if float(carve_outcrop_m) > 0.0:
                steep = np.clip((grad_ht - 0.85) / 0.60, 0.0, 1.0)
                steep = steep * steep * (3.0 - 2.0 * steep)
                if float(steep.max()) > 1e-4:
                    depth_s = ht_base[:, None, :] - ys[None, :, None]
                    near_f = np.exp(-((depth_s / 12.0) ** 2))
                    h_sm_b = ndimage.gaussian_filter(ht_base, sigma=max(2.0, 8.0 / max(step_m, 0.5)), mode="nearest")
                    back_g = np.clip((h_sm_b - (ht_base - 8.0)) / 8.0, 0.0, 1.0)
                    outcrop_d = self.outcrop_field(x0, y0, z0, sx, sy, sz, step_m, outcrop_m=float(carve_outcrop_m))
                    if step_m < 2.2:
                        sig_xz = max(0.6, 1.35 / max(step_m, 0.35))
                        outcrop_d = ndimage.gaussian_filter(outcrop_d, sigma=(sig_xz, 0.30, sig_xz), mode="nearest")
                    natural_sdf = natural_sdf + outcrop_d * (steep * w_cub)[:, None, :] * back_g[:, None, :] * near_f

            # Pillar 8: Exact 3D Voronoi Polygonal Hexagonal Columnar Basalt Cooling Joints strictly on steep (>= 50 deg) colonnade cliffs!
            cb_amp = float(columnar_basalt_amp_m)
            if cb_amp <= 0.0 and overhang_spec is not None and overhang_spec.style == "columnar_basalt":
                cb_amp = 1.30
            if cb_amp > 0.0:
                steep_b = np.clip((grad_ht - 1.18) / 0.52, 0.0, 1.0)
                steep_b = steep_b * steep_b * (3.0 - 2.0 * steep_b) * (edge_f if edge_f is not None else w_cub)
                if float(steep_b.max()) > 1e-4:
                    depth_b = ht_base[:, None, :] - ys[None, :, None]
                    near_b = np.exp(-((depth_b / 11.0) ** 2))
                    cb_d = PH.eval_columnar_basalt_3d(
                        (sx, sy, sz), (x0, y0, z0), step_m,
                        col_dia_m=float(columnar_basalt_dia_m), amp_m=cb_amp, seed=777,
                    ).astype(np.float64)
                    natural_sdf = natural_sdf + cb_d * steep_b[:, None, :] * near_b

            # Cliff overhang recess for all supported styles (`sedimentary`, `columnar_basalt`, `coastal_notch`)
            if overhang_spec is not None:
                sl_deg = np.degrees(np.arctan(grad_ht))
                win = max(5, int(round(22.0 / max(step_m, 0.5))))
                drop_xz = ndimage.maximum_filter(ht_base, size=win) - ndimage.minimum_filter(ht_base, size=win)
                recess = cliff_overhang_recess(overhang_spec, xs, ys, zs, ht_base, sl_deg, drop_xz)
                natural_sdf = natural_sdf + recess * edge_f[:, None, :]

                if overhang_spec.style == "coastal_notch":
                    # Carry bedrock stratification continuously across the coastal headland & cave arch brow
                    rock_w = np.clip((grad_ht - 0.12) / 0.28, 0.0, 1.0)
                    rock_w = rock_w * rock_w * (3.0 - 2.0 * rock_w)
                    above_sea = np.clip((ys[None, :, None] + 2.5) / 3.0, 0.0, 1.0)
                    if float(rock_w.max()) > 1e-4:
                        near_c = np.exp(-((natural_sdf / 4.8) ** 2))
                        x_ref = float(x0 + 0.5 * (sx - 1) * step_m)
                        z_ref = float(z0 + 0.5 * (sz - 1) * step_m)
                        crag_3d = coastal_stratified_rock_delta(xs, ys, zs, x_ref=x_ref, z_ref=z_ref)
                        natural_sdf = natural_sdf + crag_3d * (rock_w * edge_f)[:, None, :] * near_c * above_sea

            # Organically weathered cave/archway intersection (crisp fractured brow on coastal caves too!)
            k_smax = 1.25
            sdf = _smax(natural_sdf, -void, k=k_smax)

            # Pillar 6 + Pillar 1 + Pillar 10: Real 3D Voxel-FEM Linear Elasticity Gravity Stress + Bruthans Lock-In
            # + Walk-on-Spheres 3D Weathering Exposure + Exact Zhao 3D Fast Sweeping directly on the real terrain SDF!
            stress_comp_pa = None
            wos_exposure = None
            if stress_weathering is not None:
                lcfg = lithology_cfg if lithology_cfg is not None else PH.LithologyConfig(
                    seed=101, dip_x=0.03, dip_y=0.015, fold_amp_m=1.2, fold_wl_m=60.0,
                    bed_period_m=6.0, strata_contrast=0.88, joint_spacing_m=18.0, joint_weakness=0.48,
                )
                h3d_vol, _ = PH.eval_lithology_volume((sx, sy, sz), (x0, y0, z0), step_m, lcfg)
                sw_res = PH.run_stress_weathering(
                    sdf.astype(np.float32), (x0, y0, z0), step_m,
                    cfg=stress_weathering, hardness_3d=h3d_vol, return_diagnostics=True,
                )
                sdf = sw_res["phi"].astype(np.float64)
                stress_comp_pa = sw_res["stress_comp_pa"]
                wos_exposure = sw_res["wos_exposure"]
        else:
            raise ValueError(f"Unknown mode={mode!r}, use 'carved' or 'void'")

        if not (sdf.min() < 0.0 < sdf.max()):
            return {"vertices": 0, "faces": 0, "empty": True}

        # Transpose (sx, sy, sz) -> (ix, iz_north, iy_up) so Blender PLY is native Z-up!
        # Purge tiny disconnected floating solid rock islands from carved SDF BEFORE Marching Cubes
        # (guarantees ZERO floating rock slivers or detached droplets in open air!)
        if mode == "carved":
            solid = sdf < 0.0
            lbl, n_cc = ndimage.label(solid)
            if n_cc > 1:
                counts = np.bincount(lbl.ravel())
                counts[0] = 0
                max_c = int(counts.max())
                keep_ids = counts >= max(64, int(0.02 * max_c))
                keep_ids[0] = False
                drop = solid & (~keep_ids[lbl])
                if drop.any():
                    sdf = np.where(drop, np.maximum(np.abs(sdf), 0.35), sdf)

        # Extract sharp-featured surface via Ju et al. (2002) Dual Contouring + Hermite QEF (ZERO Taubin smoothing!)
        # With sdf < 0 inside solid and sdf > 0 in air, outward normals point into air.
        sdf_xzy = np.ascontiguousarray(np.transpose(sdf, (0, 2, 1)), dtype=np.float32)
        if use_dual_contour:
            verts_ply, faces = extract_dual_contour_mesh(
                sdf_xzy, origin_xyz=(x0, z0, y0), step_m=step_m, iso=0.0, svd_trunc=0.22, redistance=False,
            )
            verts_local = verts_ply - np.array([[x0, z0, y0]], dtype=np.float32)
        else:
            verts_local, faces, normals_ply, _ = marching_cubes(
                sdf_xzy, level=0.0, spacing=(step_m, step_m, step_m), gradient_direction="descent",
            )
            verts_ply = verts_local + np.array([[x0, z0, y0]], dtype=np.float32)
            if taubin_iters > 0:
                verts_ply = _taubin_smooth(verts_ply, faces, iters=taubin_iters)

        vcol = None
        if ply_stress_color and mode == "carved" and stress_comp_pa is not None:
            # Map live 3D Voxel-FEM principal compressive stress (Pa) onto extracted surface vertices!
            vf_xzy = np.transpose(stress_comp_pa, (0, 2, 1))
            coords_v = np.stack([verts_local[:, 0] / step_m, verts_local[:, 1] / step_m, verts_local[:, 2] / step_m], axis=0)
            vals = ndimage.map_coordinates(vf_xzy, coords_v, order=1, mode="nearest")
            hi = max(float(np.percentile(vals, 98)), 1e-4)
            t = np.clip(vals / hi, 0.0, 1.0)
            stops = np.array([0.0, 0.30, 0.65, 1.0], dtype=np.float64)
            pal = np.array([[0.12, 0.22, 0.45], [0.10, 0.72, 0.78], [0.96, 0.78, 0.16], [0.95, 0.20, 0.14]], dtype=np.float64)
            rgb = np.stack([np.interp(t, stops, pal[:, c]) for c in range(3)], axis=1) * 255.0
            vcol = np.clip(rgb, 0, 255).astype(np.uint8)
        elif ply_elevation_color:
            # High-contrast 4-stop multi-tier karst survey ramp (deep sapphire -> cyan-teal -> golden amber -> coral)
            zv = verts_ply[:, 2]
            z_lo, z_hi = float(np.percentile(zv, 2)), float(np.percentile(zv, 98))
            t = np.clip((zv - z_lo) / max(z_hi - z_lo, 1.0), 0.0, 1.0)
            stops = np.array([0.0, 0.36, 0.70, 1.0], dtype=np.float64)
            pal = np.array([
                [0.06, 0.36, 0.98],   # Deep active phreatic water-table trunk
                [0.04, 0.86, 0.78],   # Mid vadose canyon galleries
                [0.98, 0.72, 0.14],   # Upper fossil karst level
                [1.00, 0.36, 0.16],   # High canyon-rim passages & towering stoping domes
            ], dtype=np.float64)
            rgb = np.stack([np.interp(t, stops, pal[:, c]) for c in range(3)], axis=1) * 255.0
            vcol = np.clip(rgb, 0, 255).astype(np.uint8)
        elif surface_attrs:
            vcol = self.surface_attrs_for_mesh(verts_ply)

        def _write_compact(tri_mask: np.ndarray, path: Path):
            f_sub = faces[tri_mask]
            used = np.unique(f_sub)
            remap = np.full(len(verts_ply), -1, dtype=np.int32)
            remap[used] = np.arange(len(used), dtype=np.int32)
            vc = vcol[used] if vcol is not None else None
            _export_ply_ascii_or_binary(verts_ply[used], remap[f_sub], vc, path)

        if export_ply is not None:
            wrote_split = False
            if split_surface_ply is not None and mode == "carved":
                fi_v = (verts_ply[:, 1] - qz0_eval) / dx_eval - 0.5
                fj_v = (verts_ply[:, 0] - qx0_eval) / dx_eval - 0.5
                g_v = ndimage.map_coordinates(H_eval, np.stack([fi_v, fj_v], axis=0), order=1, mode="nearest")
                on_surf = np.abs(verts_ply[:, 2] - g_v) < max(1.2, 1.8 * step_m)
                fn = np.cross(verts_ply[faces[:, 1]] - verts_ply[faces[:, 0]], verts_ply[faces[:, 2]] - verts_ply[faces[:, 0]])
                fn_z = fn[:, 2] / np.maximum(np.linalg.norm(fn, axis=1), 1e-9)
                surf_mask = on_surf[faces].all(axis=1) & (fn_z > float(surface_normal_min))
                if surf_mask.any() and (~surf_mask).any():
                    _write_compact(surf_mask, Path(split_surface_ply))
                    _write_compact(~surf_mask, Path(export_ply))
                    wrote_split = True
            if not wrote_split:
                _export_ply_ascii_or_binary(verts_ply, faces, vcol, Path(export_ply))

        # Standard Y-up export (.glb / .obj): swap (X_east, Y_north, Z_up) -> (X_east, Z_up, Y_north) + reverse winding!
        is_wt = False
        if export_glb is not None or export_obj is not None:
            if watertight_export and mode == "carved":
                sdf_wt = sdf_xzy.copy()
                sdf_wt[0, :, :] = np.maximum(sdf_wt[0, :, :], 0.25)
                sdf_wt[-1, :, :] = np.maximum(sdf_wt[-1, :, :], 0.25)
                sdf_wt[:, 0, :] = np.maximum(sdf_wt[:, 0, :], 0.25)
                sdf_wt[:, -1, :] = np.maximum(sdf_wt[:, -1, :], 0.25)
                sdf_wt[:, :, 0] = np.maximum(sdf_wt[:, :, 0], 0.25)
                sdf_wt[:, :, -1] = np.maximum(sdf_wt[:, :, -1], 0.25)
                v_wt_loc, f_wt, _, _ = marching_cubes(
                    sdf_wt, level=0.0, spacing=(step_m, step_m, step_m), gradient_direction="descent",
                )
                v_wt = v_wt_loc + np.array([[x0, z0, y0]], dtype=np.float32)
                if taubin_iters > 0:
                    v_wt = _taubin_smooth(v_wt, f_wt, iters=taubin_iters)
                verts_yup = v_wt[:, [0, 2, 1]]
                faces_yup = f_wt[:, [0, 2, 1]]
            else:
                verts_yup = verts_ply[:, [0, 2, 1]]
                faces_yup = faces[:, [0, 2, 1]]
            mesh = trimesh.Trimesh(vertices=verts_yup, faces=faces_yup, process=False)
            is_wt = bool(mesh.is_watertight)
            for p_out in (export_glb, export_obj):
                if p_out is not None:
                    p = Path(p_out)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    mesh.export(str(p))

        res = {
            "vertices": int(len(verts_ply)),
            "faces": int(len(faces)),
            "empty": False,
            "step_m": float(step_m),
            "shape": (sx, sy, sz),
            "watertight": is_wt,
            "mean_fn_z": float(np.cross(verts_ply[faces[:, 1]] - verts_ply[faces[:, 0]], verts_ply[faces[:, 2]] - verts_ply[faces[:, 0]])[:, 2].mean()),
        }
        if return_sdf:
            res["sdf_xzy"] = sdf_xzy
            res["origin_xzy"] = (x0, z0, y0)
        if mode == "carved" and stress_comp_pa is not None:
            res["max_comp_mpa"] = round(float(stress_comp_pa.max()) / 1e6, 3)
            res["stress_comp_pa"] = stress_comp_pa
            res["wos_exposure"] = wos_exposure
        return res


def selftest():
    import trimesh

    # Build synthetic karst plateau + coastal cliff to test ALL C++ cave kinds + cliff alcoves deterministically!
    n, margin, dx = 256, 128, 7.5
    side = n + 2 * margin
    xs = (np.arange(side) - margin + 0.5) * dx
    zs = (np.arange(side) - margin + 0.5) * dx
    zz, xx = np.meshgrid(zs, xs, indexing="ij")

    # 1) High-relief karst plateau sloping into a deep central river canyon -> multi-level passages + breakdown halls
    canyon = np.exp(-(((zz - 960.0) / 150.0) ** 2))
    H_karst = (460.0 - 210.0 * canyon + 55.0 * np.sin(xx / 280.0) * np.cos(zz / 310.0) + 18.0 * np.sin(xx / 95.0)).astype(np.float64)
    tile_k1 = CaveTile.grow_from_heightfield(H_karst, n=n, margin=margin, dx=dx, rock=ROCK_LIMESTONE, tx=1, ty=2)
    tile_k2 = CaveTile.grow_from_heightfield(H_karst, n=n, margin=margin, dx=dx, rock=ROCK_LIMESTONE, tx=1, ty=2)
    assert tile_k1.digest() == tile_k2.digest(), "C++ cave grower is not deterministic!"
    assert tile_k1.stats.passages_km > 1.0 and tile_k1.stats.mouths >= 1, f"Expected karst passages+mouths, got {tile_k1.stats}"

    # 2) Volcanic highland -> lava tubes with skylights
    H_volc = (320.0 - 0.12 * xx - 0.08 * np.abs(zz - 960.0) + 12.0 * np.sin(xx / 180.0) * np.sin(zz / 210.0)).astype(np.float64)
    tile_v = CaveTile.grow_from_heightfield(H_volc, n=n, margin=margin, dx=dx, rock=ROCK_VOLCANIC, tx=3, ty=1)
    assert tile_v.stats.lava_tubes >= 1, f"Expected lava tubes on volcanic slope, got {tile_v.stats}"

    # 3) Coastal crystalline sheer sea cliff (>= 10m within 3 cells) + narrow 55m headland -> sea caves & coastal arches
    H_coast = np.where(xx < 920.0, -8.0, np.where(xx < 975.0, 38.0 * ((xx - 920.0) / 18.0).clip(0.0, 1.0), 38.0 + 0.03 * (xx - 975.0))).astype(np.float64)
    peninsula = np.exp(-(((zz - 960.0) / 28.0) ** 2)) * (xx > 740.0) * (xx < 950.0) * 44.0
    H_coast = np.maximum(H_coast, -8.0 + peninsula)
    tile_s = CaveTile.grow_from_heightfield(H_coast, n=n, margin=margin, dx=dx, rock=ROCK_CRYSTALLINE, coast_rock=ROCK_CRYSTALLINE, sea=0.0, tx=2, ty=4)
    assert tile_s.stats.sea_caves >= 1, f"Expected coastal sea caves, got {tile_s.stats}"

    # 4) Steep sandstone escarpment -> automatic CliffAlcove detection + watertight carved GLB export!
    H_cliff = (140.0 + 135.0 * np.clip((xx - 940.0) / 26.0, 0.0, 1.0) + 8.0 * np.sin(zz / 110.0)).astype(np.float64)
    tile_a = CaveTile.grow_from_heightfield(H_cliff, n=n, margin=margin, dx=dx, rock=ROCK_LIMESTONE, tx=0, ty=0)
    alcoves = tile_a.detect_cliff_alcoves(min_slope_deg=45.0, min_drop_m=60.0, max_alcoves=2, seed=77)
    assert len(alcoves) >= 1, "Expected automatic detection of deep cliff alcove on steep escarpment"

    # 5) Verify inspection APIs, rock structure export, positive floor normals, fn_z > 0.72 split, and watertight `.glb`!
    opns = tile_k1.openings(world_frame=True)
    segs = tile_k1.segments(world_frame=True)
    halls = tile_k1.halls(world_frame=True)
    assert len(segs) > 10 and segs.shape[1] == 14
    with tempfile.TemporaryDirectory() as td:
        cx, cy, cz, _ = opns[0] if len(opns) else (960.0, tile_k1.ground_at(960.0, 960.0) - 8.0, 960.0, 12.0)
        box = (cx - 40.0, cy - 30.0, cz - 40.0, cx + 40.0, cy + 30.0, cz + 40.0)
        rock_npz = tile_k1.export_rock_structure(box, Path(td) / "rock.npz", h_und=0.5)
        rz = np.load(rock_npz)
        assert len(rz["partings"]) > 10 and rz["und"].ndim == 2
        res = tile_k1.extract_mesh(
            box, step_m=1.25, mode="carved",
            export_ply=Path(td) / "test.ply",
            export_glb=Path(td) / "test.glb",
            taubin_iters=0, surface_attrs=True,
            split_surface_ply=Path(td) / "surf.ply",
        )
        assert not res["empty"] and res["faces"] > 500 and res["watertight"]
        assert res["mean_fn_z"] > 0.0, f"Expected upward +Z mean exterior normal, got {res['mean_fn_z']}"
        ply_sz = (Path(td) / "test.ply").stat().st_size + ((Path(td) / "surf.ply").stat().st_size if (Path(td) / "surf.ply").exists() else 0)
        assert ply_sz > 10000 and (Path(td) / "test.glb").stat().st_size > 10000

        a0 = alcoves[0]
        ax, ay, az = a0.center_world
        abox = (ax - 45.0, ay - 12.0, az - 45.0, ax + 45.0, ay + a0.height_m + 24.0, az + 45.0)
        ares = tile_a.extract_mesh(
            abox, step_m=1.25, mode="carved", alcoves=[a0],
            carve_outcrop_m=1.4,
            export_ply=Path(td) / "alcove.ply",
            export_glb=Path(td) / "alcove.glb",
            split_surface_ply=Path(td) / "alcove_top.ply",
        )
        assert not ares["empty"] and ares["faces"] > 500 and ares["watertight"]
        m_alc = trimesh.load(Path(td) / "alcove.glb", force="mesh")
        assert m_alc.is_watertight, "Expected watertight alcove+outcrop GLB"
        # Verify TRUE negative-slope 3D overhanging ceilings exist (downward-facing face normals Y < -0.20 in Y-up GLB!)
        ovh_frac = float((m_alc.face_normals[:, 1] < -0.20).mean())
        assert ovh_frac > 0.02, f"Expected real downward-facing 3D overhangs, got {ovh_frac:.4f}"

    wt = tile_k1.water_table()
    dh_k = tile_k1.seated_delta()
    sinks_w = tile_k1.sinks(world_frame=True)
    springs_w = tile_k1.springs(world_frame=True)
    assert wt is not None and wt.shape == (n, n) and np.isfinite(wt).all()
    assert dh_k is not None and dh_k.shape == (n, n) and float(dh_k.min()) < -0.5
    assert len(sinks_w) >= 1 and len(springs_w) >= 1

    print(
        f"OK volumetric/caves/engine.py PASS: "
        f"karst={tile_k1.stats.passages_km:.1f}km ({len(halls)} halls, {len(segs)} segs, {len(sinks_w)} sinks, {len(springs_w)} springs, "
        f"wt=[{wt.min():.0f},{wt.max():.0f}]m, dH_karst_min={dh_k.min():.1f}m, {tile_k1.stats.seconds:.2f}s) | "
        f"lava_tubes={tile_v.stats.lava_tubes} | sea_caves={tile_s.stats.sea_caves} (arches={tile_s.stats.arches}) | "
        f"alcoves+overhangs={len(alcoves)} ({ares['faces']} tris, ovh_ceil={ovh_frac*100:.1f}%, wt={m_alc.is_watertight})"
    )


if __name__ == "__main__":
    selftest()
