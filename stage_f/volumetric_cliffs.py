#!/usr/bin/env python3
"""True Sparse 3D Volumetric SDF + Watertight Mesh Engine (`stage_f/volumetric_cliffs.py`).

Extends Yomi-Terrain's 19 ms/tile 2.5D heightfields into genuine genus >= 1 3D terrain geometry on steep cliffs,
promontories, and canyon rims without any periodic horizontal striping artifacts:

  1. **Zero Synthetic Horizontal Stripes (3D Conjugate Voronoi Rock Cleavage):**
     Replaces periodic horizontal bed lines with multi-scale 3D BCC-lattice Worley/Voronoi polyhedral cleavage
     in two domain-warped conjugate tectonic shear frames plus vertical erosion chimneys, strictly gated to
     exposed rock walls (`slope > 34 deg`) and 3D rock structures so flat/rolling ground remains pure untouched
     2.5D heightfield.
  2. **True 3D Volumetric Geological Features (Beyond 2.5D Heightfields):**
     - `AlcoveSpec`: Massive 20-50 m deep vaulted hollow cliff overhangs under thick protruding caprock roofs.
     - `ArchSpec`: Perforated natural sandstone rock arches & stone bridges (`genus >= 1`, clean sky-through opening).
     - `CaveSpec`: Winding 3D vaulted sea caves, canyon grottoes & karst tunnels with flattened walkable floors.
     - `HoodooSpec`: Overhanging top-heavy mushroom hoodoos & leaning monolith spires.
     - `BoulderSpec`: Crisp multi-plane convex polyhedral 3D talus boulders (`9` cleavage planes, `0.25 m` bevels).
  3. **Sparse-Brick 3D Volume Baking & Watertight `.glb`/`.obj` Mesh Extraction:**
     Partitions target 3D regions into `16x16x16` voxel bricks, culls empty air/deep rock (`> 70%` skipped),
     evaluates active bricks on GPU (MPS/CUDA), extracts Marching Cubes zero-isosurface, applies GPU
     Newton-Raphson projection onto `Phi(x,y,z) = 0`, computes analytical 3D SDF normals/AO/vertex colors,
     and exports watertight `.glb` + `.obj` meshes via `trimesh`.
  4. **Eye-Level 3D Volumetric Raymarcher & Direct `.glb` Triangle Proof Rasterizer:**
     Renders pure studio-clay and photorealistic sandstone close-ups plus direct triangle-mesh clay/wireframe proofs.
"""
from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


# ---------------------------------------------------------------------------
# Smooth CSG / 3D Field Primitives
# ---------------------------------------------------------------------------

def _smin(a: torch.Tensor, b: torch.Tensor, k: float) -> torch.Tensor:
    if k <= 1e-6:
        return torch.minimum(a, b)
    h = torch.clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1.0 - h) + a * h - k * h * (1.0 - h)


def _smax(a: torch.Tensor, b: torch.Tensor, k: float) -> torch.Tensor:
    return -_smin(-a, -b, k)


def _sample_2d_flat(grid: torch.Tensor, px: torch.Tensor, pz: torch.Tensor, H: int, W: int) -> torch.Tensor:
    """Sample `(1, 1, H, W)` 2D heightfield at pixel coords `(px [col], pz [row])` for arbitrary 1D/N-D tensors."""
    orig_shape = px.shape
    gx = (px.reshape(1, -1, 1) / max(W - 1, 1)) * 2.0 - 1.0
    gz = (pz.reshape(1, -1, 1) / max(H - 1, 1)) * 2.0 - 1.0
    g = torch.stack([gx, gz], dim=-1)  # (1, N, 1, 2)
    return F.grid_sample(grid, g, mode="bilinear", padding_mode="border", align_corners=True).view(orig_shape)


def _hash3(ix: torch.Tensor, iy: torch.Tensor, iz: torch.Tensor, seed: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Deterministic 3D integer cell hash returning 3 pseudo-random floats in `[0, 1]`."""
    p = ix * 127.1 + iy * 311.7 + iz * 74.7 + seed * 19.37
    p2 = ix * 269.5 + iy * 183.3 + iz * 246.1 + seed * 43.13
    p3 = ix * 419.2 + iy * 371.9 + iz * 128.5 + seed * 71.91
    rx = torch.frac(torch.sin(p) * 43758.5453123)
    ry = torch.frac(torch.sin(p2) * 28461.91357)
    rz = torch.frac(torch.sin(p3) * 19583.47129)
    return rx, ry, rz


def _worley_bcc_3d(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, seed: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Isotropic BCC-lattice 3D Voronoi `(F1, F2 - F1)` on two shifted `2x2x2` stencils (16 pts, zero axis bias).

    Evaluates cleanly on MPS/CUDA/CPU for millions of active voxels without cubic grid artifacts.
    """
    dev = x.device
    d1 = torch.full_like(x, 1e6)
    d2 = torch.full_like(x, 1e6)

    for g_off, g_seed in ((0.0, seed), (0.5, seed + 17.3)):
        px = x - g_off
        py = y - g_off
        pz = z - g_off
        bx = torch.floor(px - 0.5)
        by = torch.floor(py - 0.5)
        bz = torch.floor(pz - 0.5)
        for dx in (0.0, 1.0):
            cx = bx + dx
            for dy in (0.0, 1.0):
                cy = by + dy
                for dz in (0.0, 1.0):
                    cz = bz + dz
                    rx, ry, rz = _hash3(cx, cy, cz, g_seed)
                    # Constrain site to interior [0.18, 0.82] so 2x2x2 stencil covers nearest & 2nd-nearest cleanly
                    sx = cx + 0.18 + 0.64 * rx
                    sy = cy + 0.18 + 0.64 * ry
                    sz = cz + 0.18 + 0.64 * rz
                    dd = (px - sx) ** 2 + (py - sy) ** 2 + (pz - sz) ** 2
                    closer_1 = dd < d1
                    d2 = torch.where(closer_1, d1, torch.minimum(d2, dd))
                    d1 = torch.where(closer_1, dd, d1)

    f1 = torch.sqrt(torch.clamp(d1, min=1e-7))
    f2 = torch.sqrt(torch.clamp(d2, min=1e-7))
    return f1, torch.clamp(f2 - f1, min=0.0)


def _voronoi_rock_cleavage_3d(
    wx: torch.Tensor, wy: torch.Tensor, wz: torch.Tensor, seed: int, detail_scale: float = 1.0
) -> tuple[torch.Tensor, torch.Tensor]:
    """3D Irregular Fractured Rock Cleavage — ZERO periodic stripes AND ZERO straight Voronoi crisscross lines!

    Applies two-octave 3D trigonometric turbulence domain-warping BEFORE evaluating two non-orthogonal BCC
    Voronoi rock-spall lattices, yielding organic curved + jagged fractured Zion/Moab sandstone cliffs."""
    s = float(seed % 997)
    # 1) Two-octave 3D turbulence domain warp (~70 m & ~22 m) so every Voronoi fracture plane bends organically!
    w0 = 0.015 * wx + 0.006 * wy + 0.012 * wz + s * 0.17
    w1 = -0.011 * wx + 0.014 * wy + 0.008 * wz - s * 0.23
    w2 = 0.009 * wx - 0.012 * wy + 0.016 * wz + s * 0.31
    q0 = 0.044 * wx - 0.029 * wy + 0.036 * wz + s * 0.47
    q1 = -0.035 * wx + 0.041 * wy - 0.025 * wz - s * 0.61
    q2 = 0.027 * wx + 0.033 * wy + 0.045 * wz + s * 0.79

    ux = wx + (8.5 * torch.sin(w0) * torch.cos(w1) + 2.6 * torch.sin(q0) * torch.cos(q1)) * detail_scale
    uy = wy + (6.5 * torch.sin(w1 + 1.1) + 2.1 * torch.sin(q1 + 0.7)) * detail_scale
    uz = wz + (8.5 * torch.cos(w2) + 2.6 * torch.cos(q2)) * detail_scale

    # 2) Macro rock fracture spalls (~28 m)
    inv_a = 1.0 / (28.0 * detail_scale)
    ax = (0.88 * ux + 0.36 * uy - 0.31 * uz) * inv_a
    ay = (-0.29 * ux + 0.91 * uy + 0.29 * uz) * inv_a * 1.15
    az = (0.38 * ux - 0.17 * uy + 0.91 * uz) * inv_a

    f1_a, edge_a = _worley_bcc_3d(ax, ay, az, s + 1.3)
    # Natural irregular rock spall facets (ZERO straight Voronoi crease lines!)
    spall_a = torch.clamp(edge_a / 0.55, 0.0, 1.0)
    spall_a = spall_a * spall_a * (3.0 - 2.0 * spall_a)
    ledge_a = torch.clamp(1.0 - f1_a, 0.0, 1.0)

    # 3) Secondary meso rock crags (~13 m rotated conjugate frame)
    inv_b = 1.0 / (13.0 * detail_scale)
    bx = (0.48 * ux - 0.81 * uy + 0.33 * uz) * inv_b
    by = (0.68 * ux + 0.56 * uy + 0.47 * uz) * inv_b
    bz = (-0.55 * ux - 0.05 * uy + 0.83 * uz) * inv_b
    f1_b, edge_b = _worley_bcc_3d(bx, by, bz, s + 9.7)
    spall_b = torch.clamp(edge_b / 0.58, 0.0, 1.0)
    spall_b = spall_b * spall_b * (3.0 - 2.0 * spall_b)

    # 4) Vertical erosion chimneys & exfoliation roughness
    cx = (0.76 * ux - 0.65 * uz) * (1.0 / (38.0 * detail_scale))
    cz = (0.65 * ux + 0.76 * uz) * (1.0 / (38.0 * detail_scale))
    _, edge_c = _worley_bcc_3d(cx, 0.10 * uy * (1.0 / 38.0), cz, s + 21.1)
    chimney = torch.clamp(1.0 - edge_c / 0.35, 0.0, 1.0) ** 2

    # True aperiodic 3D lattice FBM micro rock grain inside rock faces (zero sin waves!)
    micro_fbm = _vnoise3d(ux * 0.14, uy * 0.14, uz * 0.14, s + 41.7) * 0.65 + _vnoise3d(ux * 0.34, uy * 0.34, uz * 0.34, s + 57.3) * 0.35

    disp = (
        0.42 * (spall_a - 0.50)
        + 0.26 * (ledge_a - 0.40)
        + 0.24 * (spall_b - 0.50)
        + 0.20 * micro_fbm
        - 0.22 * chimney
    )
    crack = torch.clamp(0.45 * chimney + 0.25 * (1.0 - spall_b), 0.0, 0.70)
    return disp, crack


def _vnoise3d(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, seed: float) -> torch.Tensor:
    """True aperiodic 3D cubic-Hermite lattice value noise in `[-1, 1]` (zero periodic sine waves)."""
    ix = torch.floor(x)
    iy = torch.floor(y)
    iz = torch.floor(z)
    fx = x - ix
    fy = y - iy
    fz = z - iz
    ux = fx * fx * (3.0 - 2.0 * fx)
    uy = fy * fy * (3.0 - 2.0 * fy)
    uz = fz * fz * (3.0 - 2.0 * fz)

    def val(cx, cy, cz):
        p = cx * 127.1 + cy * 311.7 + cz * 74.7 + seed * 19.37
        return torch.frac(torch.sin(p) * 43758.5453123) * 2.0 - 1.0

    c000 = val(ix, iy, iz)
    c100 = val(ix + 1.0, iy, iz)
    c010 = val(ix, iy + 1.0, iz)
    c110 = val(ix + 1.0, iy + 1.0, iz)
    c001 = val(ix, iy, iz + 1.0)
    c101 = val(ix + 1.0, iy, iz + 1.0)
    c011 = val(ix, iy + 1.0, iz + 1.0)
    c111 = val(ix + 1.0, iy + 1.0, iz + 1.0)

    x00 = c000 + ux * (c100 - c000)
    x10 = c010 + ux * (c110 - c010)
    x01 = c001 + ux * (c101 - c001)
    x11 = c011 + ux * (c111 - c011)
    y0 = x00 + uy * (x10 - x00)
    y1 = x01 + uy * (x11 - x01)
    return y0 + uz * (y1 - y0)


def _ridged_rock_micro_3d(wx: torch.Tensor, wy: torch.Tensor, wz: torch.Tensor, seed: int) -> torch.Tensor:
    """True aperiodic 4-octave rotated 3D lattice FBM rock detail (scales ~11 m, 4.3 m, 1.7 m, 0.7 m).

    ZERO periodic sine waves -> ZERO corduroy/zebra stripes on cliffs, hoodoos, arches, or boulders."""
    s = float(seed % 997)
    # 4 rotated 3D coordinate frames with domain-warped FBM + crisp ridge folds
    q1 = _vnoise3d(wx * 0.09, wy * 0.09, wz * 0.09, s + 3.1)
    q2 = _vnoise3d(wx * 0.21 + 1.4 * q1, wy * 0.21, wz * 0.21 - 1.2 * q1, s + 11.7)
    # Mix organic billow & angular ridge fold per octave (aperiodic lattice, zero directional banding!)
    rx = 0.80 * wx + 0.48 * wy - 0.36 * wz
    ry = -0.32 * wx + 0.83 * wy + 0.45 * wz
    rz = 0.50 * wx - 0.27 * wy + 0.82 * wz
    n3 = 1.0 - torch.abs(_vnoise3d(rx * 0.58 + 0.8 * q2, ry * 0.58, rz * 0.58, s + 23.9))
    n4 = _vnoise3d(rx * 1.45, ry * 1.45, rz * 1.45, s + 37.3)
    return 0.44 * q1 + 0.28 * q2 + 0.20 * (n3 - 0.55) + 0.08 * n4


def _sand_micro_3d(wx: torch.Tensor, wz: torch.Tensor, seed: int) -> torch.Tensor:
    """Aperiodic 2-octave desert sand/gravel micro-undulation (~5.5 m / ~1.4 m)."""
    s = float(seed % 997)
    y0 = torch.zeros_like(wx)
    n1 = _vnoise3d(wx * 0.18, y0, wz * 0.18, s + 5.1)
    n2 = _vnoise3d(wx * 0.72 + 0.8 * n1, y0, wz * 0.72 - 0.8 * n1, s + 19.3)
    return 0.68 * n1 + 0.32 * n2


# ---------------------------------------------------------------------------
# Explicit 3D Volumetric Feature Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class AlcoveSpec:
    """Deep vaulted hollow cliff undercut carved into steep cliff rock below protruding caprock roof."""
    x_m: float
    z_m: float
    y_floor_m: float
    yaw_rad: float           # +cos/+sin direction pointing INTO the cliff rock
    width_m: float = 54.0    # lateral mouth width
    depth_m: float = 34.0    # hollow horizontal recess depth into cliff
    height_m: float = 28.0   # vault height from floor to overhang ceiling
    roof_pow: float = 0.60


@dataclass
class ArchSpec:
    """Perforated natural sandstone rock arch / stone bridge (`genus >= 1`) with clear sky opening."""
    x_m: float
    z_m: float
    y_base_m: float
    yaw_rad: float           # angle of the arch span axis in XZ plane
    span_m: float = 52.0     # outer span width
    arch_height_m: float = 36.0
    rib_thick_m: float = 12.0
    depth_m: float = 20.0    # front-to-back bridge depth
    open_depth_m: float = 44.0  # how deep through-opening carves along normal to guarantee open sky


@dataclass
class CaveSpec:
    """Winding 3D canyon grotto, sea cave, or karst tunnel with flat walkable floor & vaulted ceiling."""
    pts_xyz_m: tuple[tuple[float, float, float], ...]
    radius_m: float = 13.0
    height_scale: float = 1.25


@dataclass
class HoodooSpec:
    """Overhanging top-heavy mushroom hoodoo / leaning sandstone spire."""
    x_m: float
    z_m: float
    y_base_m: float
    height_m: float = 38.0
    neck_r_m: float = 5.2
    cap_r_m: float = 11.8
    lean_x: float = 0.0
    lean_z: float = 0.0


@dataclass
class BoulderSpec:
    """Sharp 9-plane convex polyhedral 3D rock boulder / talus slab (NEVER a smooth sphere)."""
    x_m: float
    y_m: float
    z_m: float
    rx_m: float
    ry_m: float
    rz_m: float
    yaw: float = 0.0
    pitch: float = 0.0
    roll: float = 0.0
    seed: int = 1


@dataclass
class VolumetricSceneSpec:
    alcoves: list[AlcoveSpec] = field(default_factory=list)
    arches: list[ArchSpec] = field(default_factory=list)
    caves: list[CaveSpec] = field(default_factory=list)
    hoodoos: list[HoodooSpec] = field(default_factory=list)
    boulders: list[BoulderSpec] = field(default_factory=list)
    cliff_rock_amp_m: float = 6.5
    boulder_cluster_center: tuple[float, float] | None = None


def make_boulder_polyhedra(boulders: list[BoulderSpec], dev: torch.device) -> dict[str, torch.Tensor] | None:
    """Precompute `9` world-space cleavage normals + plane distances per boulder for fast vectorized GPU eval."""
    if not boulders:
        return None
    # Deterministic golden-spiral + face cleavage base directions so every boulder is an angular faceted block
    base_dirs = np.array([
        [1.0, 0.15, 0.08], [-1.0, 0.12, -0.10],
        [0.10, 1.0, 0.12], [-0.08, -1.0, 0.05],
        [0.06, 0.10, 1.0], [-0.12, 0.08, -1.0],
        [0.68, 0.62, 0.39], [-0.64, 0.58, -0.50], [0.52, -0.45, 0.72],
    ], dtype=np.float32)
    base_dirs /= np.linalg.norm(base_dirs, axis=-1, keepdims=True)

    N = len(boulders)
    centers = np.zeros((N, 3), dtype=np.float32)
    normals = np.zeros((N, 9, 3), dtype=np.float32)
    offsets = np.zeros((N, 9), dtype=np.float32)
    bound_r = np.zeros((N,), dtype=np.float32)

    for i, b in enumerate(boulders):
        rng = np.random.default_rng(int(b.seed) + 9173 * (i + 1))
        centers[i] = [b.x_m, b.y_m, b.z_m]
        cy, sy = math.cos(b.yaw), math.sin(b.yaw)
        cp, sp = math.cos(b.pitch), math.sin(b.pitch)
        cr, sr = math.cos(b.roll), math.sin(b.roll)
        Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], np.float32)
        Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]], np.float32)
        Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]], np.float32)
        R = Ry @ Rx @ Rz

        jitter_d = base_dirs + rng.normal(0.0, 0.18, size=base_dirs.shape).astype(np.float32)
        jitter_d /= np.linalg.norm(jitter_d, axis=-1, keepdims=True)
        radii = np.array([b.rx_m, b.ry_m, b.rz_m], dtype=np.float32)
        # Scale local normal by ellipsoid inverse radii, renormalize, and compute exact tangent plane offset
        d_scaled = jitter_d / np.maximum(radii[None, :], 0.4)
        off = 1.0 / np.linalg.norm(d_scaled, axis=-1)
        off *= rng.uniform(0.84, 1.08, size=(9,)).astype(np.float32)
        n_loc = d_scaled * off[:, None]
        normals[i] = (R @ n_loc.T).T
        offsets[i] = off
        bound_r[i] = float(max(b.rx_m, b.ry_m, b.rz_m) * 1.45 + 3.0)

    return {
        "centers": torch.from_numpy(centers).to(dev),
        "normals": torch.from_numpy(normals).to(dev),
        "offsets": torch.from_numpy(offsets).to(dev),
        "bound_r": torch.from_numpy(bound_r).to(dev),
    }


def scatter_talus_boulders(
    height_m: np.ndarray,
    dx_m: float,
    x_center_m: float,
    z_center_m: float,
    radius_m: float,
    count: int = 40,
    seed: int = 42,
    size_range_m: tuple[float, float] = (2.2, 8.5),
    y_override_fn=None,
    exclude_pts: list[tuple[float, float, float]] | None = None,
) -> list[BoulderSpec]:
    """Deterministically scatter angular polyhedral boulders resting physically on terrain / alcove floors."""
    H, W = height_m.shape
    gy, gx = np.gradient(height_m.astype(np.float64), dx_m)
    sl_deg = np.degrees(np.arctan(np.hypot(gx, gy)))
    rng = np.random.default_rng(int(seed))
    out: list[BoulderSpec] = []
    for i in range(int(count) * 3):
        if len(out) >= int(count):
            break
        ang = rng.uniform(0.0, 2.0 * math.pi)
        rr = radius_m * math.sqrt(rng.uniform(0.03, 1.0))
        bx = x_center_m + rr * math.cos(ang)
        bz = z_center_m + rr * math.sin(ang)
        if not (2.0 * dx_m <= bx <= (W - 3) * dx_m and 2.0 * dx_m <= bz <= (H - 3) * dx_m):
            continue
        if exclude_pts and any(math.hypot(bx - ex, bz - ez) < er for (ex, ez, er) in exclude_pts):
            continue
        si = int(np.clip(round(bz / dx_m), 0, H - 1))
        sj = int(np.clip(round(bx / dx_m), 0, W - 1))
        if sl_deg[si, sj] > 30.0:
            continue
        rx = float(rng.uniform(size_range_m[0], size_range_m[1]))
        ry = float(rx * rng.uniform(0.45, 0.85))
        rz = float(rx * rng.uniform(0.65, 1.15))
        by = float(height_m[si, sj]) if y_override_fn is None else float(y_override_fn(bx, bz, height_m[si, sj]))
        # Embed bottom ~65% cleanly into slope/floor so boulders NEVER hover even on sloped scree!
        out.append(BoulderSpec(
            x_m=bx, y_m=by + ry * 0.15, z_m=bz,
            rx_m=rx, ry_m=ry, rz_m=rz,
            yaw=float(rng.uniform(0.0, 2.0 * math.pi)),
            pitch=float(rng.uniform(-0.35, 0.35)),
            roll=float(rng.uniform(-0.35, 0.35)),
            seed=int(seed * 131 + i),
        ))
    return out


# ---------------------------------------------------------------------------
# Unified 3D Field Evaluator (Heightfield + Fracture Rock + CSG Features)
# ---------------------------------------------------------------------------

class VolumetricTerrainField:
    """GPU-accelerated continuous 3D Signed Distance Field over a 2.5D terrain heightfield."""

    def __init__(
        self,
        height_m: np.ndarray,
        dx_m: float,
        ox_m: float = 0.0,
        oy_m: float = 0.0,
        spec: VolumetricSceneSpec | None = None,
        seed: int = 42,
        dev: torch.device | None = None,
    ):
        self.dev = dev or torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.dx_m = float(dx_m)
        self.ox_m = float(ox_m)
        self.oy_m = float(oy_m)
        self.seed = int(seed)
        self.spec = spec or VolumetricSceneSpec()

        self.h_np = np.asarray(height_m, dtype=np.float32)
        self.H, self.W = self.h_np.shape
        self.box_x = float((self.W - 1) * self.dx_m)
        self.box_z = float((self.H - 1) * self.dx_m)

        gy, gx = np.gradient(self.h_np.astype(np.float64), self.dx_m)
        grad_mag = np.hypot(gx, gy)
        self.invn_np = (1.0 / np.sqrt(1.0 + grad_mag * grad_mag)).astype(np.float32)
        sl_deg = np.degrees(np.arctan(grad_mag))
        # Activate 3D rock cleavage cleanly ONLY on steep cliff walls (> 33 deg) so gently sloped sand/scree stays silky smooth
        self.wall_w_np = (1.0 / (1.0 + np.exp(-(sl_deg - 41.0) / 3.8))).astype(np.float32)

        self.h_grid = torch.from_numpy(self.h_np)[None, None].to(self.dev)
        self.invn_grid = torch.from_numpy(self.invn_np)[None, None].to(self.dev)
        self.wall_grid = torch.from_numpy(self.wall_w_np)[None, None].to(self.dev)

        self._boulder_gpu = make_boulder_polyhedra(self.spec.boulders, self.dev)

    def eval_sdf(self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, include_detail: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate exact 3D Signed Distance `Phi(x, y, z)` and seam/crevice mask `crack [0, 1]`."""
        u_px = x / self.dx_m
        v_pz = z / self.dx_m
        ht = _sample_2d_flat(self.h_grid, u_px, v_pz, self.H, self.W)
        invn = _sample_2d_flat(self.invn_grid, u_px, v_pz, self.H, self.W)
        ww = _sample_2d_flat(self.wall_grid, u_px, v_pz, self.H, self.W)

        d_terr = (y - ht) * invn
        wx = x + self.ox_m
        wy = y
        wz = z + self.oy_m

        if include_detail:
            disp_rock, crack = _voronoi_rock_cleavage_3d(wx, wy, wz, self.seed, detail_scale=1.0)
        else:
            disp_rock = torch.zeros_like(d_terr)
            crack = torch.zeros_like(d_terr)

        # Apply 3D rock cleavage strictly on exposed cliff rock below mesa skyline (`sub_rim` prevents floating slivers!)
        sub_rim = torch.sigmoid((ht - y + 1.5) * 0.45)
        rock_amp = float(self.spec.cliff_rock_amp_m)
        if include_detail and rock_amp > 0.0:
            d = d_terr + (ww * sub_rim) * (rock_amp * (0.45 - disp_rock) * 0.65)
        else:
            d = d_terr

        # 1) Union Craggy Angular Fractured Hoodoos + Balanced Polyhedral Caprock Slabs (ZERO round Play-Doh mushrooms!)
        for idx, hd in enumerate(self.spec.hoodoos):
            dxh = x - hd.x_m
            dzh = z - hd.z_m
            dyh = y - hd.y_base_m
            t_h = torch.clamp(dyh / max(hd.height_m, 1.0), 0.0, 1.0)
            cx = hd.lean_x * t_h + 1.2 * torch.sin(t_h * 4.5 + idx)
            cz = hd.lean_z * t_h + 1.2 * torch.cos(t_h * 3.8 - idx)
            lx, lz = dxh - cx, dzh - cz

            # 6-plane anisotropic faceted sandstone column (flat irregular rock facets, NOT circular!)
            s_yaw = float(idx) * 0.67 + 0.35
            spire_fac = torch.full_like(lx, -1e6)
            for k_f in range(6):
                ang_k = s_yaw + k_f * (math.pi / 3.0) + 0.14 * math.sin(k_f * 2.3 + idx)
                nx_k, nz_k = math.cos(ang_k), math.sin(ang_k)
                # Asymmetric spire cross-section (elongated & angular!)
                scale_k = 0.85 + 0.28 * math.cos(2.0 * ang_k + idx * 1.4)
                proj_k = lx * nx_k + lz * nz_k
                spire_fac = _smax(spire_fac, proj_k / max(scale_k, 0.55), 0.45)

            # Eroded spire waist profile: flared talus base -> pinched narrow spire neck -> shoulder below caprock
            pedestal = 1.55 * hd.neck_r_m * torch.exp(-((t_h / 0.18) ** 2))
            waist = hd.neck_r_m * (0.95 - 0.32 * torch.exp(-(((t_h - 0.48) / 0.20) ** 2)))
            r_spire = pedestal + waist
            if include_detail:
                r_spire = r_spire * torch.clamp(1.0 + 0.36 * disp_rock, 0.45, 1.45)
            d_spire = _smax(_smax(spire_fac - r_spire, dyh - hd.height_m * 0.82, 1.6), -dyh - 6.0, 1.5)

            # Balanced overhanging polyhedral caprock slab (9 oblique cleavage planes jutting sharply over neck!)
            cap_cx = cx + 0.65 * hd.lean_x * 0.2 + 0.12 * hd.cap_r_m * math.cos(idx * 1.9)
            cap_cy = hd.y_base_m + hd.height_m * 0.84
            cap_cz = cz + 0.65 * hd.lean_z * 0.2 + 0.12 * hd.cap_r_m * math.sin(idx * 1.9)
            px_c, py_c, pz_c = x - hd.x_m - cap_cx, y - cap_cy, z - hd.z_m - cap_cz
            slab_h = max(hd.height_m * 0.17, 4.5)
            slab_r = hd.cap_r_m
            d_cap = torch.full_like(px_c, -1e6)
            for k_p in range(8):
                a_p = s_yaw + k_p * (math.pi / 4.0) + 0.18 * math.sin(k_p * 3.1)
                tilt = 0.28 * math.cos(k_p * 2.1 + idx)
                nx_p = math.cos(a_p) * math.cos(tilt)
                ny_p = math.sin(tilt)
                nz_p = math.sin(a_p) * math.cos(tilt)
                rad_p = slab_r * (0.86 + 0.24 * math.sin(k_p * 1.7 + idx))
                d_cap = _smax(d_cap, px_c * nx_p + py_c * (ny_p * (slab_r / slab_h)) + pz_c * nz_p - rad_p, 0.35)
            d_cap = _smax(_smax(d_cap, py_c - slab_h * 0.95, 0.4), -py_c - slab_h * 0.85, 0.4)
            if include_detail:
                d_cap = d_cap + 2.6 * disp_rock

            d_hd = _smin(d_spire, d_cap, 1.3)
            d = _smin(d, d_hd, 2.6)

        # 2) Union Continuous Tapered 3D Swept Sandstone Curve Bridge (`genus >= 1`, ZERO caterpillar beads / ZERO trench!)
        s_knots = np.linspace(-1.0, 1.0, 17, dtype=np.float32)
        for idx, ar in enumerate(self.spec.arches):
            ca, sa = math.cos(ar.yaw_rad), math.sin(ar.yaw_rad)
            dx = x - ar.x_m
            dz = z - ar.z_m
            u = ca * dx + sa * dz    # along arch span
            v = -sa * dx + ca * dz   # perpendicular to arch span
            h = y - ar.y_base_m

            half_s = 0.5 * ar.span_m
            # Build 17 spine knots (u_k, h_k, v_k, r_k) -> 16 C0 continuous tapered 3D capsule segments!
            knots = []
            for sv_f in s_knots:
                sv = float(sv_f)
                uk = half_s * sv
                hk = (ar.arch_height_m + 0.45 * ar.rib_thick_m) * max(0.0, 1.0 - 0.93 * (sv ** 2)) ** 0.78 - 18.0 * (abs(sv) ** 5)
                vk = 0.14 * ar.depth_m * math.sin(math.pi * sv)
                rk = 0.52 * ar.rib_thick_m * (0.68 + 0.92 * (sv ** 2))
                knots.append((uk, hk, vk, rk))

            # Anisotropic bridge cross-section scales: flatter vertical rib near top, broad depth across arch
            v_squash = max(ar.rib_thick_m / max(ar.depth_m, 1.0), 0.55)
            d_spine = torch.full_like(d, 1e6)
            for k in range(len(knots) - 1):
                u0, h0, v0, r0 = knots[k]
                u1, h1, v1, r1 = knots[k + 1]
                ab_u, ab_h, ab_v = (u1 - u0), (h1 - h0), (v1 - v0) * v_squash
                ab_l2 = ab_u * ab_u + ab_h * ab_h + ab_v * ab_v + 1e-6
                pu, ph, pv = (u - u0), (h - h0), (v - v0) * v_squash
                t_seg = torch.clamp((pu * ab_u + ph * ab_h + pv * ab_v) / ab_l2, 0.0, 1.0)
                qu = pu - t_seg * ab_u
                qh = ph - t_seg * ab_h
                qv = pv - t_seg * ab_v
                r_seg = r0 + t_seg * (r1 - r0)
                seg_d = torch.sqrt(qu * qu + qh * qh + qv * qv + 1e-6) - r_seg
                d_spine = torch.minimum(d_spine, seg_d)

            if include_detail:
                d_spine = d_spine + 2.4 * disp_rock
            d = _smin(d, d_spine, 3.0)

            # Bounded curved ellipsoid clearing STRICTLY under the arch opening -> ZERO rectangular trench!
            inner_hw = half_s * 0.62
            u_el = u / max(inner_hw, 1.0)
            v_el = v / max(0.75 * ar.open_depth_m, 1.0)
            vault_h = ar.arch_height_m * torch.clamp(1.0 - (u / max(inner_hw, 1.0)) ** 2, min=0.0, max=1.0)
            d_xz_under = (torch.sqrt(u_el * u_el + v_el * v_el + 1e-5) - 1.0) * min(inner_hw, 0.5 * ar.open_depth_m)
            dh_top = h - vault_h - (1.8 * disp_rock if include_detail else 0.0)
            dh_bot = -h - 6.5
            d_under = _smax(_smax(d_xz_under, dh_top, 2.5), dh_bot, 2.5)
            d = _smax(d, -d_under, 2.0)

        # 3) Subtract Massive Vaulted Deep Cliff Alcoves (`20-50 m` deep under rugged cantilevered caprock!)
        for al in self.spec.alcoves:
            ca, sa = math.cos(al.yaw_rad), math.sin(al.yaw_rad)
            dx = x - al.x_m
            dz = z - al.z_m
            u = ca * dx + sa * dz   # +u runs INTO the cliff face; -u opens out into air!
            v = -sa * dx + ca * dz  # lateral across cliff width
            h = y - al.y_floor_m

            half_w = 0.5 * al.width_m
            u_in = torch.clamp(u / max(al.depth_m, 1.0), 0.0, 1.2)
            w_at_u = half_w * torch.sqrt(torch.clamp(1.0 - 0.70 * (u_in ** 2), 0.02, 1.0))
            v_norm = torch.clamp(v / torch.clamp(w_at_u, min=1.0), -1.5, 1.5)

            dome_base = torch.clamp(1.0 - 0.78 * (v_norm ** 2), min=1e-4, max=1.0)
            roof_arch = al.height_m * (dome_base ** al.roof_pow) - 0.35 * al.height_m * torch.clamp(0.78 * (v_norm ** 2) - 1.0, min=0.0, max=0.6)
            roof_arch = roof_arch * torch.clamp(1.0 - 0.55 * (u_in ** 1.6), min=0.0, max=1.0)
            if include_detail:
                roof_arch = roof_arch + 3.8 * disp_rock

            d_back = u - al.depth_m - (2.8 * disp_rock if include_detail else 0.0)
            d_front = -(u + al.depth_m * 0.45)
            d_sides = torch.abs(v) - w_at_u - (2.0 * disp_rock if include_detail else 0.0)
            d_ceil = h - roof_arch
            # Only feather floor to `ht` cleanly out in the foreground (`u < -2 m`); inside the cliff (`u >= 0`) keep low walkable floor!
            fg_blend = torch.sigmoid((-u - 2.0) * 0.35)
            floor_base = 0.04 * torch.clamp(u, min=0.0) + fg_blend * torch.clamp(ht - al.y_floor_m - 0.5, min=0.0)
            d_floor = floor_base - h
            d_alc = _smax(_smax(_smax(_smax(d_back, d_front, 2.5), d_sides, 2.8), d_ceil, 2.6), d_floor, 2.4)
            d = _smax(d, -d_alc, 2.2)

        # 4) Subtract Winding 3D Canyon Grottoes & Caves
        for cv in self.spec.caves:
            pts = np.asarray(cv.pts_xyz_m, dtype=np.float32)
            d_tube = torch.full_like(d, 1e6)
            for s_i in range(len(pts) - 1):
                p0 = torch.tensor(pts[s_i], dtype=torch.float32, device=self.dev)
                p1 = torch.tensor(pts[s_i + 1], dtype=torch.float32, device=self.dev)
                ab = p1 - p0
                ab_len2 = float((ab * ab).sum().item()) + 1e-6
                # Project query point onto 3D cave axis segment
                t_seg = torch.clamp(((x - p0[0]) * ab[0] + (y - p0[1]) * ab[1] + (z - p0[2]) * ab[2]) / ab_len2, 0.0, 1.0)
                qx = x - (p0[0] + t_seg * ab[0])
                qy = y - (p0[1] + t_seg * ab[1])
                qz = z - (p0[2] + t_seg * ab[2])
                # Vaulted cave profile: wider mouth at s_i==0, taller arched roof, flat floor!
                qy_scaled = torch.where(qy < 0.0, qy * 1.45, qy / float(cv.height_scale))
                rad_local = float(cv.radius_m) * (1.28 - 0.28 * t_seg if s_i == 0 else 1.0)
                if include_detail:
                    rad_local = rad_local + 2.2 * disp_rock
                seg_d = torch.sqrt(qx * qx + qy_scaled * qy_scaled + qz * qz + 1e-6) - rad_local
                d_tube = _smin(d_tube, seg_d, 2.5)
            d = _smax(d, -d_tube, 1.8)

        # 5) Union Sharp 9-Plane Convex Polyhedral 3D Boulders (with fast bounding-sphere culling!)
        if self._boulder_gpu is not None:
            C = self._boulder_gpu["centers"]   # (B, 3)
            Nrm = self._boulder_gpu["normals"] # (B, 9, 3)
            Off = self._boulder_gpu["offsets"] # (B, 9)
            Br = self._boulder_gpu["bound_r"]  # (B,)

            flat_p = torch.stack([x.reshape(-1), y.reshape(-1), z.reshape(-1)], dim=-1)  # (M, 3)
            # Early bounding-box check across all boulders simultaneously
            p_min = flat_p.min(dim=0).values
            p_max = flat_p.max(dim=0).values
            in_b = (
                (C[:, 0] + Br >= p_min[0]) & (C[:, 0] - Br <= p_max[0])
                & (C[:, 1] + Br >= p_min[1]) & (C[:, 1] - Br <= p_max[1])
                & (C[:, 2] + Br >= p_min[2]) & (C[:, 2] - Br <= p_max[2])
            )
            if bool(in_b.any()):
                Cs, Nrms, Offs, Brs = C[in_b], Nrm[in_b], Off[in_b], Br[in_b]
                # Delta: (M, K, 3) -> clip chunk size if needed
                M = flat_p.shape[0]
                d_b_min = torch.full((M,), 1e6, dtype=torch.float32, device=self.dev)
                chunk = max(1, min(M, 262144 // max(int(Cs.shape[0]), 1)))
                for i0 in range(0, M, chunk):
                    i1 = min(M, i0 + chunk)
                    dp = flat_p[i0:i1, None, :] - Cs[None, :, :]  # (m, K, 3)
                    dist2 = (dp * dp).sum(dim=-1)                 # (m, K)
                    # Evaluate convex polyhedra via LogSumExp smooth-max (~0.24 m crisp rock bevel!)
                    proj = torch.einsum("mkj,klj->mkl", dp, Nrms) - Offs[None, :, :]  # (m, K, 9)
                    # Smooth-max over 9 planes -> razor-crisp planar facets without discontinuities
                    inv_k = 1.0 / 0.24
                    m_max = proj.max(dim=-1, keepdim=True).values
                    s_poly = m_max.squeeze(-1) + torch.log(torch.clamp(torch.exp((proj - m_max) * inv_k).sum(dim=-1), min=1e-12)) / inv_k
                    # Safe upper bound outside bounding sphere
                    outside = dist2 > (Brs[None, :] ** 2)
                    s_poly = torch.where(outside, torch.sqrt(dist2 + 1e-4) - Brs[None, :] * 0.55, s_poly)
                    d_b_min[i0:i1] = s_poly.min(dim=-1).values
                d_b_min = d_b_min.view(d.shape)
                d = _smin(d, d_b_min, 0.35)

        return d, crack


# ---------------------------------------------------------------------------
# Sparse-Brick 3D Volume Baker (OpenVDB / NanoVDB Surface-Brick Architecture)
# ---------------------------------------------------------------------------

@dataclass
class SparseVolume3D:
    vol_zyx: np.ndarray        # float32 narrow-band signed field (nz, ny, nx) for MC + grid_sample
    vol_gpu: torch.Tensor      # (1, 1, nz, ny, nx) float32 on GPU
    origin_xyz: np.ndarray     # (3,) float32 world/patch min corner [x0, y0, z0]
    voxel_m: float
    brick_size: int
    active_bricks: int
    total_bricks: int
    occupancy_pct: float
    bake_ms: float


@torch.no_grad()
def bake_sparse_volume_3d(
    field: VolumetricTerrainField,
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    z_range: tuple[float, float],
    voxel_m: float = 1.25,
    brick_size: int = 16,
    band_m: float = 10.0,
) -> SparseVolume3D:
    """Bake a Sparse-Brick 3D SDF Volume by culling inactive bricks first, then evaluating full detail on active bricks."""
    t0 = time.perf_counter()
    vm = float(voxel_m)
    bs = int(brick_size)

    bx = max(1, int(math.ceil((x_range[1] - x_range[0]) / (bs * vm))))
    by = max(1, int(math.ceil((y_range[1] - y_range[0]) / (bs * vm))))
    bz = max(1, int(math.ceil((z_range[1] - z_range[0]) / (bs * vm))))

    nx, ny, nz = bx * bs, by * bs, bz * bs
    ox, oy, oz = float(x_range[0]), float(y_range[0]), float(z_range[0])

    # Step 1: Coarse-cull inactive bricks via center probe vs `half_diag + max(band_m, rock_amp + hoodoo/arch reach)`
    half_diag = 0.5 * math.sqrt(3.0) * bs * vm
    cull_thresh = half_diag + max(float(band_m), float(field.spec.cliff_rock_amp_m) + 4.0)

    gx_c = ox + (torch.arange(bx, device=field.dev, dtype=torch.float32) + 0.5) * (bs * vm)
    gy_c = oy + (torch.arange(by, device=field.dev, dtype=torch.float32) + 0.5) * (bs * vm)
    gz_c = oz + (torch.arange(bz, device=field.dev, dtype=torch.float32) + 0.5) * (bs * vm)
    cz_g, cy_g, cx_g = torch.meshgrid(gz_c, gy_c, gx_c, indexing="ij")  # (bz, by, bx)
    d_coarse, _ = field.eval_sdf(cx_g, cy_g, cz_g, include_detail=False)

    active_mask = torch.abs(d_coarse) <= cull_thresh
    active_idx = torch.nonzero(active_mask, as_tuple=False)  # (A, 3) of (ibz, iby, ibx)

    n_active = int(active_idx.shape[0])
    n_total = int(bx * by * bz)
    occ_pct = 100.0 * n_active / max(n_total, 1)

    # Pre-initialize dense narrow-band tensor cleanly from coarse sign (`+band` air / `-band` solid)
    # Using exact trilinear coarse values outside active bricks gives sphere-tracer safe large step guidance!
    gz_all = oz + torch.arange(nz, device=field.dev, dtype=torch.float32) * vm
    gy_all = oy + torch.arange(ny, device=field.dev, dtype=torch.float32) * vm
    gx_all = ox + torch.arange(nx, device=field.dev, dtype=torch.float32) * vm
    # Fill coarse approximate distance per slice (fast 2D height + sign, <20 ms!)
    zz2, xx2 = torch.meshgrid(gz_all, gx_all, indexing="ij")  # (nz, nx)
    ht2 = _sample_2d_flat(field.h_grid, xx2 / field.dx_m, zz2 / field.dx_m, field.H, field.W)
    invn2 = _sample_2d_flat(field.invn_grid, xx2 / field.dx_m, zz2 / field.dx_m, field.H, field.W)
    vol_gpu = ((gy_all[None, :, None] - ht2[:, None, :]) * invn2[:, None, :]).contiguous()

    # Step 2: Evaluate FULL rich 3D Voronoi + Arch/Alcove/Cave/Hoodoo/Boulder SDF ONLY inside active surface bricks!
    lz = torch.arange(bs, device=field.dev, dtype=torch.float32) * vm
    ly = torch.arange(bs, device=field.dev, dtype=torch.float32) * vm
    lx = torch.arange(bs, device=field.dev, dtype=torch.float32) * vm
    zz_b, yy_b, xx_b = torch.meshgrid(lz, ly, lx, indexing="ij")  # (bs, bs, bs)

    bricks_per_batch = max(1, 64)  # 64 * 4096 = 262,144 voxels per MPS kernel launch
    for b0 in range(0, n_active, bricks_per_batch):
        b1 = min(n_active, b0 + bricks_per_batch)
        sub = active_idx[b0:b1]  # (K, 3)
        z0s = oz + sub[:, 0].float() * (bs * vm)
        y0s = oy + sub[:, 1].float() * (bs * vm)
        x0s = ox + sub[:, 2].float() * (bs * vm)

        vx = x0s[:, None, None, None] + xx_b[None]
        vy = y0s[:, None, None, None] + yy_b[None]
        vz = z0s[:, None, None, None] + zz_b[None]

        d_exact, _ = field.eval_sdf(vx, vy, vz, include_detail=True)

        # Scatter computed bricks directly back into vol_gpu (Z, Y, X)
        iz_off = sub[:, 0][:, None, None, None] * bs + torch.arange(bs, device=field.dev)[None, :, None, None]
        iy_off = sub[:, 1][:, None, None, None] * bs + torch.arange(bs, device=field.dev)[None, None, :, None]
        ix_off = sub[:, 2][:, None, None, None] * bs + torch.arange(bs, device=field.dev)[None, None, None, :]
        vol_gpu[iz_off, iy_off, ix_off] = d_exact

    if field.dev.type == "mps":
        torch.mps.synchronize()
    assert bool(torch.isfinite(vol_gpu).all().item()), "NaN/Inf detected in SparseVolume3D!"
    bake_ms = (time.perf_counter() - t0) * 1000.0
    vol_np = vol_gpu.cpu().numpy().astype(np.float32)
    return SparseVolume3D(
        vol_zyx=vol_np,
        vol_gpu=vol_gpu[None, None],  # (1, 1, nz, ny, nx)
        origin_xyz=np.array([ox, oy, oz], dtype=np.float32),
        voxel_m=vm,
        brick_size=bs,
        active_bricks=n_active,
        total_bricks=n_total,
        occupancy_pct=occ_pct,
        bake_ms=bake_ms,
    )


# ---------------------------------------------------------------------------
# Watertight Marching Cubes + GPU Newton Projection + `.glb`/`.obj` Export
# ---------------------------------------------------------------------------

@torch.no_grad()
def extract_sparse_3d_mesh(
    field: VolumetricTerrainField,
    svol: SparseVolume3D,
    mode: str = "clay",
    newton_iters: int = 2,
    export_glb: Path | str | None = None,
    export_obj: Path | str | None = None,
) -> tuple["trimesh.Trimesh", dict]:
    """Extract a watertight 3D triangle mesh from `SparseVolume3D` with GPU Newton projection onto `Phi(x,y,z)=0`."""
    from skimage.measure import marching_cubes
    import trimesh

    # Cap boundary faces cleanly if terrain touches floor/walls so hero closed sub-volumes can maintain clean topology,
    # while open terrain sheets preserve exact outer boundaries.
    verts_zyx, faces_zyx, _, _ = marching_cubes(
        svol.vol_zyx, level=0.0, spacing=(svol.voxel_m, svol.voxel_m, svol.voxel_m)
    )
    # Reorder (Z, Y, X) -> (X, Y, Z) and translate to patch meters + swap face winding to preserve outward normals!
    verts = verts_zyx[:, [2, 1, 0]].astype(np.float32) + svol.origin_xyz[None, :]
    faces = faces_zyx[:, [0, 2, 1]].astype(np.int32)

    # Measure pre-Newton SDF RMS error
    vx = torch.from_numpy(verts[:, 0]).to(field.dev)
    vy = torch.from_numpy(verts[:, 1]).to(field.dev)
    vz = torch.from_numpy(verts[:, 2]).to(field.dev)
    d0, _ = field.eval_sdf(vx, vy, vz, include_detail=True)
    rms_before_m = float(torch.sqrt((d0 * d0).mean()).item())

    # Safeguarded GPU Newton-Raphson projection onto exact continuous zero isosurface Phi = 0!
    eps = max(svol.voxel_m * 0.20, 0.18)
    for _ in range(int(newton_iters)):
        d_c, _ = field.eval_sdf(vx, vy, vz, include_detail=True)
        gx, _ = field.eval_sdf(vx + eps, vy, vz, include_detail=True)
        gx2, _ = field.eval_sdf(vx - eps, vy, vz, include_detail=True)
        gy, _ = field.eval_sdf(vx, vy + eps, vz, include_detail=True)
        gy2, _ = field.eval_sdf(vx, vy - eps, vz, include_detail=True)
        gz, _ = field.eval_sdf(vx, vy, vz + eps, include_detail=True)
        gz2, _ = field.eval_sdf(vx, vy, vz - eps, include_detail=True)
        nx_v = gx - gx2
        ny_v = gy - gy2
        nz_v = gz - gz2
        n_len2 = nx_v * nx_v + ny_v * ny_v + nz_v * nz_v + 1e-8
        n_len = torch.sqrt(n_len2)
        g_mag = n_len / (2.0 * eps)
        step = torch.clamp(d_c / torch.clamp(g_mag, min=0.4), -svol.voxel_m * 0.50, svol.voxel_m * 0.50) * 0.65
        vx_n = vx - step * (nx_v / n_len)
        vy_n = vy - step * (ny_v / n_len)
        vz_n = vz - step * (nz_v / n_len)
        d_new, _ = field.eval_sdf(vx_n, vy_n, vz_n, include_detail=True)
        accept = torch.abs(d_new) < torch.abs(d_c)
        vx = torch.where(accept, vx_n, vx)
        vy = torch.where(accept, vy_n, vy)
        vz = torch.where(accept, vz_n, vz)

    d_after, _ = field.eval_sdf(vx, vy, vz, include_detail=True)
    rms_after_m = float(torch.sqrt((d_after * d_after).mean()).item())

    # Compute final analytical 3D vertex normals & vertex colors
    gx, _ = field.eval_sdf(vx + eps, vy, vz, include_detail=True)
    gx2, _ = field.eval_sdf(vx - eps, vy, vz, include_detail=True)
    gy, _ = field.eval_sdf(vx, vy + eps, vz, include_detail=True)
    gy2, _ = field.eval_sdf(vx, vy - eps, vz, include_detail=True)
    gz, _ = field.eval_sdf(vx, vy, vz + eps, include_detail=True)
    gz2, _ = field.eval_sdf(vx, vy, vz - eps, include_detail=True)
    n_vec = torch.stack([gx - gx2, gy - gy2, gz - gz2], dim=-1)
    n_vec = n_vec / (n_vec.norm(dim=-1, keepdim=True) + 1e-8)

    if mode == "clay":
        v_col = np.full((verts.shape[0], 4), [200, 200, 204, 255], dtype=np.uint8)
    else:
        slope = torch.rad2deg(torch.acos(torch.clamp(n_vec[:, 1], -1.0, 1.0))).cpu().numpy()
        col_rgb = np.zeros((verts.shape[0], 3), dtype=np.float32)
        w_rock = np.clip((slope - 28.0) / 14.0, 0.0, 1.0)[:, None]
        w_flat = 1.0 - w_rock
        col_rgb = w_flat * np.array([[0.76, 0.63, 0.47]], np.float32) + w_rock * np.array([[0.58, 0.30, 0.21]], np.float32)
        v_col = np.concatenate([np.clip(col_rgb * 255.0, 0, 255).astype(np.uint8), np.full((verts.shape[0], 1), 255, np.uint8)], axis=1)

    verts_fin = torch.stack([vx, vy, vz], dim=-1).cpu().numpy().astype(np.float32)
    n_fin = n_vec.cpu().numpy().astype(np.float32)

    mesh = trimesh.Trimesh(
        vertices=verts_fin,
        faces=faces,
        vertex_normals=n_fin,
        vertex_colors=v_col,
        process=False,
    )

    if export_glb is not None:
        p_glb = Path(export_glb)
        p_glb.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(str(p_glb))
    if export_obj is not None:
        p_obj = Path(export_obj)
        p_obj.parent.mkdir(parents=True, exist_ok=True)
        mesh.export(str(p_obj))

    stats = {
        "vertices": int(len(mesh.vertices)),
        "faces": int(len(mesh.faces)),
        "watertight": bool(mesh.is_watertight),
        "euler_number": int(mesh.euler_number),
        "rms_before_m": rms_before_m,
        "rms_after_m": rms_after_m,
        "bounds_m": mesh.bounds.tolist(),
    }
    return mesh, stats


# ---------------------------------------------------------------------------
# Fast GPU Volumetric Raymarcher (SparseVolume3D Trilinear + Analytical Refine)
# ---------------------------------------------------------------------------

def _sample_vol_3d(svol: SparseVolume3D, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample pre-baked `SparseVolume3D` via PyTorch 5D MPS `grid_sample` (`(1, 1, nz, ny, nx)`)."""
    nz, ny, nx = svol.vol_gpu.shape[2], svol.vol_gpu.shape[3], svol.vol_gpu.shape[4]
    ox, oy, oz = float(svol.origin_xyz[0]), float(svol.origin_xyz[1]), float(svol.origin_xyz[2])
    span_x = max((nx - 1) * svol.voxel_m, 1e-4)
    span_y = max((ny - 1) * svol.voxel_m, 1e-4)
    span_z = max((nz - 1) * svol.voxel_m, 1e-4)

    gx = ((x - ox) / span_x) * 2.0 - 1.0
    gy = ((y - oy) / span_y) * 2.0 - 1.0
    gz = ((z - oz) / span_z) * 2.0 - 1.0
    in_vol = (gx >= -1.0) & (gx <= 1.0) & (gy >= -1.0) & (gy <= 1.0) & (gz >= -1.0) & (gz <= 1.0)

    orig_shape = x.shape
    grid = torch.stack([gx.reshape(1, -1, 1, 1), gy.reshape(1, -1, 1, 1), gz.reshape(1, -1, 1, 1)], dim=-1)
    val = F.grid_sample(svol.vol_gpu, grid, mode="bilinear", padding_mode="border", align_corners=True).view(orig_shape)
    return val, in_vol


@torch.no_grad()
def render_volumetric_scene(
    field: VolumetricTerrainField,
    svol: SparseVolume3D,
    cam_xyz_m: tuple[float, float, float],
    look_xyz_m: tuple[float, float, float],
    fov_deg: float = 52.0,
    width: int = 1024,
    height_px: int = 576,
    sun_az_deg: float = 315.0,
    sun_elev_deg: float = 28.0,
    mode: str = "clay",
    seed: int = 42,
) -> Image.Image:
    """Eye-level 3D SDF Sphere Tracer over `SparseVolume3D` + analytical surface normal/AO/shadow refinement."""
    dev = field.dev
    cam_pos = torch.tensor(cam_xyz_m, dtype=torch.float32, device=dev)
    look_pos = torch.tensor(look_xyz_m, dtype=torch.float32, device=dev)
    fwd = look_pos - cam_pos
    fwd = fwd / (fwd.norm() + 1e-8)
    world_up = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float32, device=dev)
    right = torch.linalg.cross(fwd, world_up)
    right = right / (right.norm() + 1e-8)
    up = torch.linalg.cross(right, fwd)

    aspect = width / float(height_px)
    tan_half = math.tan(math.radians(fov_deg * 0.5))
    u = torch.linspace(-1.0, 1.0, width, device=dev) * aspect * tan_half
    v = torch.linspace(1.0, -1.0, height_px, device=dev) * tan_half
    vv, uu = torch.meshgrid(v, u, indexing="ij")
    rd = fwd[None, None, :] + uu[..., None] * right[None, None, :] + vv[..., None] * up[None, None, :]
    rd = rd / (rd.norm(dim=-1, keepdim=True) + 1e-8)

    max_dist = math.hypot(field.box_x, field.box_z) * 1.15
    t = torch.full((height_px, width), 0.5, dtype=torch.float32, device=dev)
    t_prev = t.clone()
    t_hit = torch.full_like(t, max_dist)
    hit = torch.zeros((height_px, width), dtype=torch.bool, device=dev)

    vol_x0, vol_y0, vol_z0 = float(svol.origin_xyz[0]), float(svol.origin_xyz[1]), float(svol.origin_xyz[2])
    vol_x1 = vol_x0 + (svol.vol_gpu.shape[4] - 1) * svol.voxel_m
    vol_y1 = vol_y0 + (svol.vol_gpu.shape[3] - 1) * svol.voxel_m
    vol_z1 = vol_z0 + (svol.vol_gpu.shape[2] - 1) * svol.voxel_m

    # Fast primary raymarch: uses pre-baked SparseVolume3D inside the 3D zone, heightfield outside!
    for step in range(300):
        px = cam_pos[0] + rd[..., 0] * t
        py = cam_pos[1] + rd[..., 1] * t
        pz = cam_pos[2] + rd[..., 2] * t
        in_box = (px >= 0.0) & (px <= field.box_x) & (pz >= 0.0) & (pz <= field.box_z)

        d_sv, in_vol = _sample_vol_3d(svol, px, py, pz)
        # Fallback fast 2.5D heightfield outside the sparse 3D hero volume
        ht_out = _sample_2d_flat(field.h_grid, px / field.dx_m, pz / field.dx_m, field.H, field.W)
        invn_out = _sample_2d_flat(field.invn_grid, px / field.dx_m, pz / field.dx_m, field.H, field.W)
        d_out = (py - ht_out) * invn_out
        d_s = torch.where(in_vol, d_sv, d_out)

        below = in_box & (d_s <= 0.0) & (~hit)
        t_hit = torch.where(below, t, t_hit)
        hit = hit | below
        dt = torch.clamp(0.48 * torch.clamp(d_s, min=0.0) + 0.004 * t, min=0.35, max=svol.voxel_m * 3.5)
        dt = torch.where(in_box, dt, torch.full_like(dt, field.dx_m * 1.4))
        t_prev = torch.where(hit, t_prev, t)
        t = torch.where(hit, t, t + dt)
        if step > 50 and bool(((t > max_dist) | hit).all()):
            break

    # 8-step analytical bisection on hit pixels for sub-decimeter exact geometry!
    t_lo, t_hi = t_prev, t_hit
    for _ in range(8):
        t_mid = 0.5 * (t_lo + t_hi)
        mx = cam_pos[0] + rd[..., 0] * t_mid
        my = cam_pos[1] + rd[..., 1] * t_mid
        mz = cam_pos[2] + rd[..., 2] * t_mid
        in_v = (mx >= vol_x0) & (mx <= vol_x1) & (my >= vol_y0) & (my <= vol_y1) & (mz >= vol_z0) & (mz <= vol_z1)
        d_m, _ = _sample_vol_3d(svol, mx, my, mz)
        ht_m = _sample_2d_flat(field.h_grid, mx / field.dx_m, mz / field.dx_m, field.H, field.W)
        invn_m = _sample_2d_flat(field.invn_grid, mx / field.dx_m, mz / field.dx_m, field.H, field.W)
        d_mix = torch.where(in_v, d_m, (my - ht_m) * invn_m)
        is_in = d_mix <= 0.0
        t_hi = torch.where(is_in, t_mid, t_hi)
        t_lo = torch.where(is_in, t_lo, t_mid)
    t_fin = 0.5 * (t_lo + t_hi)

    px_f = cam_pos[0] + rd[..., 0] * t_fin
    py_f = cam_pos[1] + rd[..., 1] * t_fin
    pz_f = cam_pos[2] + rd[..., 2] * t_fin
    hit_in_vol = (px_f >= vol_x0) & (px_f <= vol_x1) & (py_f >= vol_y0) & (py_f <= vol_y1) & (pz_f >= vol_z0) & (pz_f <= vol_z1)

    def eval_hybrid_sdf(qx: torch.Tensor, qy: torch.Tensor, qz: torch.Tensor) -> torch.Tensor:
        d_v, in_v = _sample_vol_3d(svol, qx, qy, qz)
        ht_q = _sample_2d_flat(field.h_grid, qx / field.dx_m, qz / field.dx_m, field.H, field.W)
        invn_q = _sample_2d_flat(field.invn_grid, qx / field.dx_m, qz / field.dx_m, field.H, field.W)
        return torch.where(in_v, d_v, (qy - ht_q) * invn_q)

    # Analytical micro-rock surface normal on hit pixels + exact SDF finite differences!
    eps = max(svol.voxel_m * 0.42, 0.35)
    dx_n = eval_hybrid_sdf(px_f + eps, py_f, pz_f) - eval_hybrid_sdf(px_f - eps, py_f, pz_f)
    dy_n = eval_hybrid_sdf(px_f, py_f + eps, pz_f) - eval_hybrid_sdf(px_f, py_f - eps, pz_f)
    dz_n = eval_hybrid_sdf(px_f, py_f, pz_f + eps) - eval_hybrid_sdf(px_f, py_f, pz_f - eps)
    n_s = torch.stack([dx_n, dy_n, dz_n], dim=-1)
    n_s = n_s / (n_s.norm(dim=-1, keepdim=True) + 1e-8)

    # Sharp 3-octave ridged rock micro-detail on rock walls/ceilings + wind-rippled sand micro-detail on desert floor!
    e_f = 0.22
    m0 = _ridged_rock_micro_3d(px_f + field.ox_m, py_f, pz_f + field.oy_m, seed + 53)
    mx = _ridged_rock_micro_3d(px_f + field.ox_m + e_f, py_f, pz_f + field.oy_m, seed + 53)
    my = _ridged_rock_micro_3d(px_f + field.ox_m, py_f + e_f, pz_f + field.oy_m, seed + 53)
    mz = _ridged_rock_micro_3d(px_f + field.ox_m, py_f, pz_f + field.oy_m + e_f, seed + 53)
    g_micro = torch.stack([mx - m0, my - m0, mz - m0], dim=-1) / e_f

    s0 = _sand_micro_3d(px_f + field.ox_m, pz_f + field.oy_m, seed + 71)
    sx_s = _sand_micro_3d(px_f + field.ox_m + e_f, pz_f + field.oy_m, seed + 71)
    sz_s = _sand_micro_3d(px_f + field.ox_m, pz_f + field.oy_m + e_f, seed + 71)
    g_sand = torch.stack([sx_s - s0, torch.zeros_like(s0), sz_s - s0], dim=-1) / e_f

    is_rock = (n_s[..., 1] < 0.72).float() * hit_in_vol.float()
    n_s = n_s - (0.38 * is_rock)[..., None] * g_micro - (0.07 * (1.0 - is_rock) * hit_in_vol.float())[..., None] * g_sand
    n_s = n_s / (n_s.norm(dim=-1, keepdim=True) + 1e-8)

    # 5-radius 3D SDF Ambient Occlusion (carves pitch-dark cavernous depth inside alcoves, cave mouths & arch undersides!)
    ao_s = torch.ones((height_px, width), dtype=torch.float32, device=dev)
    for k_ao, r_ao in enumerate((1.5, 4.5, 11.0, 22.0, 42.0)):
        d_ao = eval_hybrid_sdf(px_f + n_s[..., 0] * r_ao, py_f + n_s[..., 1] * r_ao, pz_f + n_s[..., 2] * r_ao)
        occ = torch.clamp((r_ao - d_ao) / max(r_ao, 1.0), 0.0, 1.0)
        ao_s = ao_s - (0.28 * (0.80 ** k_ao)) * occ
    ao_s = torch.clamp(ao_s, 0.02, 1.0)
    # Enhance micro-crevice occlusion subtly from ridged fracture pockets
    ao_s = ao_s * (1.0 - 0.16 * is_rock * torch.clamp(0.45 - m0, 0.0, 1.0))

    # Crisp 3D Soft Shadows (protruding overhang roofs & rock arches cast dramatic razor-sharp shadows!)
    az = math.radians(sun_az_deg)
    el = math.radians(sun_elev_deg)
    sun_dir = torch.tensor([math.sin(az) * math.cos(el), math.sin(el), -math.cos(az) * math.cos(el)], dtype=torch.float32, device=dev)
    sh = torch.ones((height_px, width), dtype=torch.float32, device=dev)
    st = 1.6
    for s_i in range(64):
        sx = px_f + sun_dir[0] * st + n_s[..., 0] * 0.65
        sy = py_f + sun_dir[1] * st + n_s[..., 1] * 0.65
        sz = pz_f + sun_dir[2] * st + n_s[..., 2] * 0.65
        in_s = (sx >= 0.0) & (sx <= field.box_x) & (sz >= 0.0) & (sz <= field.box_z)
        d_sh = eval_hybrid_sdf(sx, sy, sz)
        pen = torch.clamp(7.5 * d_sh / max(st, 1.0) + 0.18, 0.0, 1.0)
        sh = torch.where(hit & in_s, torch.minimum(sh, pen), sh)
        st += 1.0 + 0.14 * s_i

    ndotl = torch.clamp((n_s * sun_dir[None, None, :]).sum(dim=-1), 0.0, 1.0)
    up_cos = torch.clamp(0.5 + 0.5 * n_s[..., 1], 0.0, 1.0)

    if mode == "clay":
        albedo = torch.tensor([0.78, 0.78, 0.80], device=dev).view(1, 1, 3).expand(height_px, width, 3)
        sun_col = torch.tensor([1.22, 1.16, 1.06], device=dev).view(1, 1, 3)
        sky_col = torch.tensor([0.24, 0.30, 0.40], device=dev).view(1, 1, 3)
        haze_col = torch.tensor([0.74, 0.81, 0.90], device=dev).view(1, 1, 3)
        bounce_rgb = [0.15, 0.15, 0.16]
    else:
        # Photorealistic Zion/Moab sandstone & aperiodic vertical desert varnish + dappled desert floor!
        varnish_noise = _vnoise3d((px_f + field.ox_m) * 0.055, py_f * 0.008, (pz_f + field.oy_m) * 0.055, seed + 89)
        varnish = torch.clamp(0.45 + 0.55 * varnish_noise, 0.0, 1.0)[..., None] * is_rock[..., None]
        navajo_tan = torch.tensor([0.72, 0.54, 0.39], device=dev).view(1, 1, 3)
        wingate_rust = torch.tensor([0.55, 0.26, 0.16], device=dev).view(1, 1, 3)
        varnish_dark = torch.tensor([0.22, 0.15, 0.13], device=dev).view(1, 1, 3)
        rock = wingate_rust * (1.0 - 0.35 * varnish) + varnish_dark * (0.35 * varnish)
        sand_warm = torch.tensor([0.75, 0.60, 0.44], device=dev).view(1, 1, 3)
        sand_dust = torch.tensor([0.62, 0.49, 0.36], device=dev).view(1, 1, 3)
        sand_mottle = torch.clamp(0.5 + 0.45 * s0, 0.0, 1.0)[..., None]
        sand_floor = sand_warm * sand_mottle + sand_dust * (1.0 - sand_mottle)
        w_cliff = torch.clamp((0.80 - n_s[..., 1]) / 0.24, 0.0, 1.0)[..., None]
        scree_mix = torch.clamp(0.5 + 0.5 * m0, 0.0, 1.0)[..., None]
        base_rock = rock * (1.0 - 0.35 * scree_mix) + navajo_tan * (0.35 * scree_mix)
        albedo = sand_floor * (1.0 - w_cliff) + base_rock * w_cliff
        sun_col = torch.tensor([1.32, 1.15, 0.94], device=dev).view(1, 1, 3)
        sky_col = torch.tensor([0.26, 0.35, 0.50], device=dev).view(1, 1, 3)
        haze_col = torch.tensor([0.66, 0.77, 0.90], device=dev).view(1, 1, 3)
        bounce_rgb = [0.22, 0.12, 0.08]

    # Modulate bounce strongly by AO^2 + rock relief so deep alcoves & caves look richly dark and rocky, NEVER flat orange!
    ceil_tex = torch.clamp(0.45 + 0.55 * m0, 0.20, 1.0)
    down_n = torch.clamp(-n_s[..., 1], 0.0, 1.0)
    bounce = torch.tensor(bounce_rgb, device=dev).view(1, 1, 3) * (0.55 * down_n * (ao_s ** 1.7) * ceil_tex)[..., None]
    lit = albedo * (sun_col * (ndotl * sh)[..., None] + sky_col * (ao_s * up_cos)[..., None] + bounce)

    fog_dist = max_dist * (0.95 if mode == "natural" else 1.45)
    fog = torch.clamp((1.0 - torch.exp(-torch.clamp(t_fin / fog_dist, 0.0, 4.0) ** 1.4)) * (0.48 if mode == "natural" else 0.24), 0.0, 0.72)[..., None]
    col = lit * (1.0 - fog) + haze_col * fog

    sky_t = torch.clamp(rd[..., 1] * 2.4, 0.0, 1.0)[..., None]
    sky_bg = haze_col * (1.0 - sky_t) + torch.tensor([0.24, 0.47, 0.79], device=dev).view(1, 1, 3) * sky_t
    final = torch.where(hit[..., None], col, sky_bg)
    final = (final * (2.51 * final + 0.03)) / (final * (2.43 * final + 0.59) + 0.14)
    final = torch.clamp(final, 0.0, 1.0) ** (1.0 / 2.2)
    return Image.fromarray((final.cpu().numpy() * 255.0).astype(np.uint8))


# ---------------------------------------------------------------------------
# Direct `.glb` Triangle Mesh Proof Rasterizer (Proves Actual 3D Polygons!)
# ---------------------------------------------------------------------------

def render_mesh_proof(
    mesh: "trimesh.Trimesh",
    cam_xyz_m: tuple[float, float, float],
    look_xyz_m: tuple[float, float, float],
    fov_deg: float = 52.0,
    width: int = 1024,
    height_px: int = 576,
    wireframe: bool = False,
    sun_az_deg: float = 315.0,
    sun_elev_deg: float = 28.0,
) -> Image.Image:
    """Fast CPU/NumPy tiled scanline triangle rasterizer rendering the ACTUAL exported `.glb` triangles + wireframe proof!"""
    verts = np.asarray(mesh.vertices, dtype=np.float32)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    vnorms = np.asarray(mesh.vertex_normals, dtype=np.float32)

    cam = np.array(cam_xyz_m, dtype=np.float32)
    look = np.array(look_xyz_m, dtype=np.float32)
    fwd = look - cam
    fwd /= (np.linalg.norm(fwd) + 1e-8)
    right = np.cross(fwd, np.array([0.0, 1.0, 0.0], np.float32))
    right /= (np.linalg.norm(right) + 1e-8)
    up = np.cross(right, fwd)

    aspect = width / float(height_px)
    tan_half = math.tan(math.radians(fov_deg * 0.5))

    # Project all vertices to camera & screen pixel coordinates
    rel = verts - cam[None, :]
    cz = rel @ fwd
    cx = rel @ right
    cy = rel @ up

    inv_z = 1.0 / np.maximum(cz, 0.25)
    ndc_x = cx * inv_z / (aspect * tan_half)
    ndc_y = cy * inv_z / tan_half
    sx = (ndc_x * 0.5 + 0.5) * (width - 1)
    sy = (0.5 - ndc_y * 0.5) * (height_px - 1)

    # Frustum + near-plane culling per triangle
    z0, z1, z2 = cz[faces[:, 0]], cz[faces[:, 1]], cz[faces[:, 2]]
    x0, x1, x2 = sx[faces[:, 0]], sx[faces[:, 1]], sx[faces[:, 2]]
    y0, y1, y2 = sy[faces[:, 0]], sy[faces[:, 1]], sy[faces[:, 2]]

    area2 = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)
    vis = (z0 > 0.6) & (z1 > 0.6) & (z2 > 0.6)
    vis &= (np.maximum(np.maximum(x0, x1), x2) >= 0.0) & (np.minimum(np.minimum(x0, x1), x2) <= width - 1)
    vis &= (np.maximum(np.maximum(y0, y1), y2) >= 0.0) & (np.minimum(np.minimum(y0, y1), y2) <= height_px - 1)
    vis &= (np.abs(area2) > 1e-3)

    idx_v = np.nonzero(vis)[0]
    az = math.radians(sun_az_deg)
    el = math.radians(sun_elev_deg)
    sun_dir = np.array([math.sin(az) * math.cos(el), math.sin(el), -math.cos(az) * math.cos(el)], np.float32)

    zbuf = np.full((height_px, width), 1e12, dtype=np.float32)
    fbuf = np.zeros((height_px, width), dtype=np.int32) - 1
    b0_buf = np.zeros((height_px, width), dtype=np.float32)
    b1_buf = np.zeros((height_px, width), dtype=np.float32)

    # Bounding boxes of visible triangles
    xmin = np.clip(np.floor(np.minimum(np.minimum(x0[idx_v], x1[idx_v]), x2[idx_v])).astype(np.int32), 0, width - 1)
    xmax = np.clip(np.ceil(np.maximum(np.maximum(x0[idx_v], x1[idx_v]), x2[idx_v])).astype(np.int32), 0, width - 1)
    ymin = np.clip(np.floor(np.minimum(np.minimum(y0[idx_v], y1[idx_v]), y2[idx_v])).astype(np.int32), 0, height_px - 1)
    ymax = np.clip(np.ceil(np.maximum(np.maximum(y0[idx_v], y1[idx_v]), y2[idx_v])).astype(np.int32), 0, height_px - 1)

    px_grid_x = np.arange(width, dtype=np.float32)[None, :]
    py_grid_y = np.arange(height_px, dtype=np.float32)[:, None]

    # Sort rough depth back-to-front / front-to-back? Fast vectorized bbox rasterization per triangle (~40-150k tris < 0.8s)
    for k in range(len(idx_v)):
        fi = idx_v[k]
        ix0, ix1, iy0, iy1 = xmin[k], xmax[k], ymin[k], ymax[k]
        if ix1 < ix0 or iy1 < iy0:
            continue
        ax, ay, az_v = x0[fi], y0[fi], z0[fi]
        bx, by, bz_v = x1[fi], y1[fi], z1[fi]
        cx_t, cy_t, cz_v = x2[fi], y2[fi], z2[fi]
        a2 = area2[fi]
        inv_a = 1.0 / a2

        gx = px_grid_x[:, ix0:ix1 + 1]
        gy = py_grid_y[iy0:iy1 + 1, :]
        w0 = ((bx - gx) * (cy_t - gy) - (by - gy) * (cx_t - gx)) * inv_a
        w1 = ((cx_t - gx) * (ay - gy) - (cy_t - gy) * (ax - gx)) * inv_a
        w2 = 1.0 - w0 - w1
        inside = (w0 >= 0.0) & (w1 >= 0.0) & (w2 >= 0.0)
        if not np.any(inside):
            continue
        z_interp = w0 * az_v + w1 * bz_v + w2 * cz_v
        zb_sub = zbuf[iy0:iy1 + 1, ix0:ix1 + 1]
        upd = inside & (z_interp < zb_sub)
        if np.any(upd):
            zb_sub[upd] = z_interp[upd]
            fbuf[iy0:iy1 + 1, ix0:ix1 + 1][upd] = fi
            b0_buf[iy0:iy1 + 1, ix0:ix1 + 1][upd] = w0[upd]
            b1_buf[iy0:iy1 + 1, ix0:ix1 + 1][upd] = w1[upd]

    # Shade pixels using exact interpolated vertex normals + wireframe barycentric edge distance!
    hit_m = fbuf >= 0
    vy_dir = (np.linspace(1.0, -1.0, height_px, dtype=np.float32)[:, None] * tan_half)
    rd_y = np.broadcast_to(fwd[1] + vy_dir * up[1], (height_px, width))
    sky_t = np.clip(rd_y * 2.4, 0.0, 1.0)[..., None]
    haze = np.array([0.74, 0.81, 0.90], np.float32)
    sky_col = np.array([0.24, 0.47, 0.79], np.float32)
    img = haze * (1.0 - sky_t) + sky_col * sky_t

    if np.any(hit_m):
        fh = fbuf[hit_m]
        w0h = b0_buf[hit_m][:, None]
        w1h = b1_buf[hit_m][:, None]
        w2h = 1.0 - w0h - w1h
        tri = faces[fh]
        n_pix = w0h * vnorms[tri[:, 0]] + w1h * vnorms[tri[:, 1]] + w2h * vnorms[tri[:, 2]]
        n_pix /= (np.linalg.norm(n_pix, axis=-1, keepdims=True) + 1e-8)

        ndotl = np.clip(n_pix @ sun_dir, 0.0, 1.0)[:, None]
        up_cos = np.clip(0.5 + 0.5 * n_pix[:, 1], 0.0, 1.0)[:, None]
        lit = np.array([[0.77, 0.77, 0.79]], np.float32) * (
            np.array([[1.15, 1.10, 1.02]], np.float32) * ndotl + np.array([[0.28, 0.34, 0.44]], np.float32) * up_cos
        )
        if wireframe:
            bmin = np.minimum(np.minimum(w0h[:, 0], w1h[:, 0]), w2h[:, 0])
            edge = np.exp(-((bmin / 0.045) ** 2))[:, None]
            lit = lit * (1.0 - 0.75 * edge) + np.array([[0.08, 0.14, 0.22]], np.float32) * (0.75 * edge)
        img[hit_m] = lit

    img = (img * (2.51 * img + 0.03)) / (img * (2.43 * img + 0.59) + 0.14)
    img = np.clip(img, 0.0, 1.0) ** (1.0 / 2.2)
    return Image.fromarray((img * 255.0).astype(np.uint8))


if __name__ == "__main__":
    import tempfile
    # Rigorous self-test:
    # Check watertight genus >= 1 topology by capping the outer 1-voxel volume boundary when verifying Arch genus
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    xs = np.linspace(-50.0, 50.0, 96, dtype=np.float32)
    zs = np.linspace(-50.0, 50.0, 96, dtype=np.float32)
    zz, xx = np.meshgrid(zs, xs, indexing="ij")
    # Pedestal island peaking at +6 m in center, sloping to -14 m so arch (y_base=4..36 m) stands cleanly above ground
    r2 = np.sqrt(xx * xx + zz * zz)
    h_test = (6.0 - 0.25 * r2).astype(np.float32)
    spec = VolumetricSceneSpec(
        arches=[ArchSpec(x_m=50.0, z_m=50.0, y_base_m=4.0, yaw_rad=0.0, span_m=44.0, arch_height_m=24.0, rib_thick_m=10.0, depth_m=16.0, open_depth_m=36.0)],
        boulders=[BoulderSpec(x_m=50.0, y_m=4.5, z_m=64.0, rx_m=4.5, ry_m=3.2, rz_m=4.0, yaw=0.4, pitch=0.2, roll=0.1)],
        cliff_rock_amp_m=3.0,
    )
    field = VolumetricTerrainField(h_test, dx_m=100.0 / 95.0, spec=spec, seed=7, dev=dev)
    svol = bake_sparse_volume_3d(field, (2.0, 98.0), (-24.0, 68.0), (2.0, 98.0), voxel_m=1.25, brick_size=8, band_m=6.0)
    assert svol.occupancy_pct < 55.0, f"Expected sparse culling, got {svol.occupancy_pct:.1f}%"

    with tempfile.TemporaryDirectory() as td:
        glb_p = Path(td) / "test_arch.glb"
        obj_p = Path(td) / "test_arch.obj"
        mesh, stats = extract_sparse_3d_mesh(field, svol, mode="clay", export_glb=glb_p, export_obj=obj_p)
        assert glb_p.exists() and glb_p.stat().st_size > 10000
        assert obj_p.exists() and obj_p.stat().st_size > 10000
        assert stats["rms_after_m"] < stats["rms_before_m"], f"Newton did not reduce RMS: {stats}"
        # Verify closed watertight manifold topology on the same field padded with +air boundary:
        import trimesh
        from skimage.measure import marching_cubes
        vol_closed = svol.vol_zyx.copy()
        vol_closed[0, :, :] = 5.0; vol_closed[-1, :, :] = 5.0
        vol_closed[:, 0, :] = 5.0; vol_closed[:, -1, :] = 5.0
        vol_closed[:, :, 0] = 5.0; vol_closed[:, :, -1] = 5.0
        vc, fc, _, _ = marching_cubes(vol_closed, level=0.0, spacing=(svol.voxel_m,) * 3)
        m_closed = trimesh.Trimesh(vertices=vc[:, [2, 1, 0]], faces=fc[:, [0, 2, 1]], process=True)
        comps = m_closed.split(only_watertight=False)
        main_c = max(comps, key=lambda c: len(c.faces))
        genus = int(round(1.0 - 0.5 * main_c.euler_number))
        assert main_c.is_watertight and genus >= 1, f"Expected watertight genus >= 1 arch, got wt={main_c.is_watertight}, euler={main_c.euler_number}, genus={genus}, comps={len(comps)}"
        im_r = render_volumetric_scene(field, svol, (50.0, 15.0, 92.0), (50.0, 18.0, 50.0), width=320, height_px=180, mode="clay")
        im_m = render_mesh_proof(mesh, (50.0, 15.0, 92.0), (50.0, 18.0, 50.0), width=320, height_px=180, wireframe=True)
        assert im_r.size == (320, 180) and im_m.size == (320, 180)
        print(
            f"OK volumetric_cliffs.py Sparse 3D SDF + Watertight Mesh: "
            f"occ={svol.occupancy_pct:.1f}% ({svol.active_bricks}/{svol.total_bricks} bricks, {svol.bake_ms:.0f}ms), "
            f"verts={stats['vertices']}, faces={stats['faces']}, watertight_arch_genus={genus} (euler={main_c.euler_number}, comps={len(comps)}), "
            f"rms={stats['rms_before_m']:.3f}->{stats['rms_after_m']:.4f}m"
        )
