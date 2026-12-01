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
    rough: float = 0.06,
) -> Path | None:
    """Generate angular subdivided rockfall slabs (Z-up PLY) on cave/chamber floors, keeping `clear` m from camera."""
    from scipy.spatial import ConvexHull

    rng = np.random.default_rng(int(seed))
    avoid = np.asarray(avoid_xyz, dtype=np.float64) if avoid_xyz is not None else None
    Vs, Fs, off = [], [], 0
    for idx in range(len(centers_xyz)):
        c0 = np.asarray(centers_xyz[idx], dtype=np.float64)
        W = float(widths[idx]) if idx < len(widths) else 8.0
        if avoid is not None and np.linalg.norm(c0 - avoid) < clear:
            continue
        n_clump = int(rng.integers(2, 5))
        for k in range(n_clump):
            L = float(rng.uniform(max(1.0, 0.14 * W), max(2.2, 0.34 * W)))
            B = float(rng.uniform(0.55 * L, 0.85 * L))
            T = float(rng.uniform(0.28, 0.85))
            P = rng.uniform(-0.5, 0.5, (int(rng.integers(14, 24)), 3))
            P = np.sign(P) * (np.abs(P) ** 0.6) * (0.5 / (0.5 ** 0.6))
            P[:, 2] = np.clip(P[:, 2] * 1.25, -0.5, 0.5)
            Vb = P * np.array([L, B, T])
            hull = ConvexHull(Vb)
            used = np.unique(hull.simplices)
            remap = np.full(len(Vb), -1, dtype=np.int32)
            remap[used] = np.arange(len(used), dtype=np.int32)
            Vb = Vb[used]
            Fb = remap[hull.simplices]
            # 1 midpoint subdivision so rock sides fracture smoothly without flat-paper facets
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
            Vb = np.concatenate(nv, axis=0)
            Fb = np.asarray(F2, dtype=np.int32)
            # Subtle fracture waviness perpendicular to side faces (keep flat bedding tops/bottoms)
            fn = np.cross(Vb[Fb[:, 1]] - Vb[Fb[:, 0]], Vb[Fb[:, 2]] - Vb[Fb[:, 0]])
            N = np.zeros_like(Vb)
            for j in range(3):
                np.add.at(N, Fb[:, j], fn)
            N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-9)
            side = 1.0 - np.abs(N[:, 2]) ** 4
            w = np.zeros(len(Vb))
            for k_ in range(3):
                d_ = rng.normal(size=3)
                d_ /= max(float(np.linalg.norm(d_)), 1e-9)
                w += np.sin(Vb @ d_ * (2.0 * math.pi / max(L / (1.5 + k_), 0.8)) + rng.uniform(0, 6.28)) * (0.7 ** k_)
            Vb = Vb + N * (rough * L * (w / 2.0) * side)[:, None]
            # Random rotation + partial floor embed
            a, b, c = rng.uniform(0, 6.28), rng.uniform(-0.18, 0.18), rng.uniform(-0.18, 0.18)
            Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
            Rx = np.array([[1, 0, 0], [0, math.cos(b), -math.sin(b)], [0, math.sin(b), math.cos(b)]])
            Ry = np.array([[math.cos(c), 0, math.sin(c)], [0, 1, 0], [-math.sin(c), 0, math.cos(c)]])
            Vb = Vb @ (Rz @ Rx @ Ry).T
            off_xy = rng.normal(0.0, max(0.7, 0.18 * W), size=2)
            base_z = c0[2] + (0.45 * T if (k > 0 and rng.uniform() < 0.25) else 0.0)
            Vb += np.array([[c0[0] + off_xy[0], c0[1] + off_xy[1], base_z - Vb[:, 2].min() - 0.08 * T]])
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

    def void_field(self, x0_w: float, y0_up: float, z0_w: float, sx: int, sy: int, sz: int, step: float) -> np.ndarray:
        """Return `(sx, sy, sz)` float64 signed void field (negative inside cave, positive outside) on world lattice."""
        out = np.empty(int(sx) * int(sy) * int(sz), dtype=np.float64)
        self._lib.yomi_caves_site_void_field(self._ptr, float(x0_w), float(y0_up), float(z0_w), int(sx), int(sy), int(sz), float(step), out)
        return out.reshape((int(sx), int(sy), int(sz)))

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
    ) -> dict:
        """Sample C++ void field + natural surface over `box_world`, run Marching Cubes, and export Z-up `.ply` + Y-up `.glb`/`.obj`."""
        from skimage.measure import marching_cubes
        import trimesh

        x0, y0, z0, x1, y1, z1 = [float(v) for v in box_world]
        sx = max(4, int(math.floor((x1 - x0) / step_m)) + 1)
        sy = max(4, int(math.floor((y1 - y0) / step_m)) + 1)
        sz = max(4, int(math.floor((z1 - z0) / step_m)) + 1)

        void = self.void_field(x0, y0, z0, sx, sy, sz, step_m)  # (sx, sy, sz): void < 0 inside cave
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
            # Compose exact C++ natural ground SDF with void: sdf = max(natural_sdf, -void)
            # Negative inside rock solid, positive in air/cave void!
            gx_h, gz_h = np.gradient(self.H, self.dx)  # dH/dz = gy_arr, dH/dx = gx_arr
            gz_arr, gx_arr = gx_h, gz_h
            invn_arr = 1.0 / np.sqrt(1.0 + gx_arr * gx_arr + gz_arr * gz_arr)

            xs = x0 + np.arange(sx, dtype=np.float64) * step_m
            zs = z0 + np.arange(sz, dtype=np.float64) * step_m
            ys = y0 + np.arange(sy, dtype=np.float64) * step_m
            xx, zz = np.meshgrid(xs, zs, indexing="ij")  # (sx, sz)
            fi = (zz - self.z0) / self.dx + self.margin - 0.5
            fj = (xx - self.x0) / self.dx + self.margin - 0.5
            coords = np.stack([fi.ravel(), fj.ravel()], axis=0)
            ht = ndimage.map_coordinates(self.H, coords, order=1, mode="nearest").reshape((sx, sz))
            invn = ndimage.map_coordinates(invn_arr, coords, order=1, mode="nearest").reshape((sx, sz))

            natural_sdf = (ys[None, :, None] - ht[:, None, :]) * invn[:, None, :]
            sdf = np.maximum(natural_sdf, -void)
        else:
            raise ValueError(f"Unknown mode={mode!r}, use 'carved' or 'void'")

        if not (sdf.min() < 0.0 < sdf.max()):
            return {"vertices": 0, "faces": 0, "empty": True}

        # Transpose (sx, sy, sz) -> (ix, iz_north, iy_up) so Blender PLY is native Z-up!
        # With sdf < 0 inside solid and sdf > 0 in air, `gradient_direction='descent'` yields outward +normals into air.
        sdf_xzy = np.transpose(sdf, (0, 2, 1))
        verts_local, faces, normals_ply, _ = marching_cubes(
            sdf_xzy, level=0.0, spacing=(step_m, step_m, step_m), gradient_direction="descent",
        )
        verts_ply = verts_local + np.array([[x0, z0, y0]], dtype=np.float32)
        if taubin_iters > 0:
            verts_ply = _taubin_smooth(verts_ply, faces, iters=taubin_iters)

        vcol = None
        if ply_elevation_color:
            # Vibrant warm-gold -> teal-blue elevation gradient so deep multi-level karst tiers read clearly!
            zv = verts_ply[:, 2]
            t = np.clip((zv - zv.min()) / max(zv.max() - zv.min(), 1.0), 0.0, 1.0)
            r = (0.18 + 0.78 * t) * 255.0
            g = (0.58 + 0.28 * np.sin(math.pi * t)) * 255.0
            b = (0.90 - 0.58 * t) * 255.0
            vcol = np.clip(np.stack([r, g, b], axis=1), 0, 255).astype(np.uint8)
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
                fi_v = (verts_ply[:, 1] - self.z0) / self.dx + self.margin - 0.5
                fj_v = (verts_ply[:, 0] - self.x0) / self.dx + self.margin - 0.5
                g_v = ndimage.map_coordinates(self.H, np.stack([fi_v, fj_v], axis=0), order=1, mode="nearest")
                on_surf = np.abs(verts_ply[:, 2] - g_v) < max(1.2, 1.8 * step_m)
                fn = np.cross(verts_ply[faces[:, 1]] - verts_ply[faces[:, 0]], verts_ply[faces[:, 2]] - verts_ply[faces[:, 0]])
                fn_z = fn[:, 2] / np.maximum(np.linalg.norm(fn, axis=1), 1e-9)
                surf_mask = on_surf[faces].all(axis=1) & (fn_z > 0.35)
                if surf_mask.any() and (~surf_mask).any():
                    _write_compact(surf_mask, Path(split_surface_ply))
                    _write_compact(~surf_mask, Path(export_ply))
                    wrote_split = True
            if not wrote_split:
                _export_ply_ascii_or_binary(verts_ply, faces, vcol, Path(export_ply))

        # Standard Y-up export (.glb / .obj): swap (X_east, Y_north, Z_up) -> (X_east, Z_up, Y_north) + reverse winding!
        if export_glb is not None or export_obj is not None:
            verts_yup = verts_ply[:, [0, 2, 1]]
            faces_yup = faces[:, [0, 2, 1]]
            mesh = trimesh.Trimesh(vertices=verts_yup, faces=faces_yup, process=False)
            for p_out in (export_glb, export_obj):
                if p_out is not None:
                    p = Path(p_out)
                    p.parent.mkdir(parents=True, exist_ok=True)
                    mesh.export(str(p))

        return {
            "vertices": int(len(verts_ply)),
            "faces": int(len(faces)),
            "empty": False,
            "step_m": float(step_m),
            "shape": (sx, sy, sz),
            "mean_fn_z": float(np.cross(verts_ply[faces[:, 1]] - verts_ply[faces[:, 0]], verts_ply[faces[:, 2]] - verts_ply[faces[:, 0]])[:, 2].mean()),
        }


def selftest():
    # Build synthetic karst plateau + coastal cliff to test ALL C++ cave kinds deterministically!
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
    # Narrow rocky headland peninsula jutting out into sea (`y in 600..1300`) so waves carve both sea caves & arches!
    peninsula = np.exp(-(((zz - 960.0) / 28.0) ** 2)) * (xx > 740.0) * (xx < 950.0) * 44.0
    H_coast = np.maximum(H_coast, -8.0 + peninsula)
    tile_s = CaveTile.grow_from_heightfield(H_coast, n=n, margin=margin, dx=dx, rock=ROCK_CRYSTALLINE, coast_rock=ROCK_CRYSTALLINE, sea=0.0, tx=2, ty=4)
    assert tile_s.stats.sea_caves >= 1, f"Expected coastal sea caves, got {tile_s.stats}"

    # 4) Verify inspection APIs, rock structure export, positive floor normals, and mesh export (.ply + .glb)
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
            taubin_iters=4, surface_attrs=True,
            split_surface_ply=Path(td) / "surf.ply",
        )
        assert not res["empty"] and res["faces"] > 500
        assert res["mean_fn_z"] > 0.0, f"Expected upward +Z mean exterior normal, got {res['mean_fn_z']}"
        ply_sz = (Path(td) / "test.ply").stat().st_size + ((Path(td) / "surf.ply").stat().st_size if (Path(td) / "surf.ply").exists() else 0)
        assert ply_sz > 10000 and (Path(td) / "test.glb").stat().st_size > 10000

    print(
        f"OK volumetric/caves/engine.py PASS: "
        f"karst={tile_k1.stats.passages_km:.1f}km ({len(halls)} halls, {len(segs)} segs, {tile_k1.stats.tallest_hall_m:.1f}m tallest, {tile_k1.stats.mouths} mouths, {tile_k1.stats.seconds:.2f}s) | "
        f"lava_tubes={tile_v.stats.lava_tubes} | sea_caves={tile_s.stats.sea_caves} (arches={tile_s.stats.arches}) | "
        f"mesh={res['faces']} tris (fn_z={res['mean_fn_z']:.1f})"
    )


if __name__ == "__main__":
    selftest()
