"""Measuring Pilgrim's canonical world against lidar (docs/atlas_contract.md milestone M2). Reads Pilgrim; writes only here.

    python stage_f/atlas_pilgrim.py places [--out build/atlas/m2/places.json]
    python stage_f/atlas_pilgrim.py level30 [--out-dir build/atlas/m2/level30]
    python stage_f/atlas_pilgrim.py near    [--out-dir build/atlas/m2/near]
    python stage_f/atlas_pilgrim.py water   [--out-dir build/atlas/m2/water]
    python stage_f/atlas_pilgrim.py karst   [--out-dir build/atlas/m2/karst]
    python stage_f/atlas_pilgrim.py parent30 [--out-dir build/atlas/m2/parent30]
    python stage_f/atlas_pilgrim.py bakeoff  [--out-dir build/atlas/m2/bakeoff]
    python stage_f/atlas_pilgrim.py chain240 [--out-dir build/atlas/m2/chain240]

`places`: for every folder of build/test_3dep_1m/, where the centre of its lidar tile lies in Pilgrim's world. The world's
table of real places (world-r77-real/real30.npy, written by Pilgrim's world_real_cells.py) gives each 7.68 km cell the
latitude and longitude of its centre, their change along the cell's rows and columns, the piece's lift and the weight of
real ground in it (0 off Earth and on the joins between pieces).

`level30`: at each place that is land in the world, the game's 30 m ground (its learnt 30 m level over the world's
stored 240 m ground, with the far level's drainage) beside the lidar of the same place averaged to 30 m, on the game's own
lattice, 9.6 km square about the tile's centre. The game's ground comes from Pilgrim's `source_bench` (a copy of the
build of 3 Dec 09:59 in build/atlas/m2/bin, driven by build/atlas/m2/run/bench.py with the launch settings frozen in
build/atlas/m2/run/env_frozen.json). The numbers it prints say where to look; they grade nothing.

`near`: the three learnt levels below 30 m (7.5 m, 1.875 m, 0.47 m) at the same places, each beside the lidar of the
place averaged to the level's cell. This build's benches cannot draw them as the game does (source_bench's `ground` leaves
the 7.5 m cells out; tdrt_bench's walking command is retired), so the levels are called in Pilgrim's own runtime library
(the copy in build/atlas/m2/bin) with the arguments the game gives them, read from yomi_td_erosion_exec.h on 3 Dec
(erode_wall, erode_fine_level, erode_foot): the game's 30 m ground with the far level's drainage as 30 m block means,
the cell's place in the world for the noise, the game's seeds, the landform weights and climate of the place from the
world's files, the world's strata loaded. NOT included, because they live in the game's own code: the fade between
neighbouring cells, the river carve and the hold off the water's bed, the talus and rock maps, overhangs. The cells are
laid about the place's window, not on the game's own cell lattice. So this is the models as the game calls them, on
the game's ground; it is not a capture of the game's screen.

`water`: where water would run on the lidar's 30 m ground and on the game's, by one routine on both (pits filled to
their spill, each cell draining to its lowest neighbour, cells counted downstream), over the squares `level30` saved.
It is not the game's own river solve (that needs the game); it asks whether the game's ground sends water where the real
ground does, and how much of each ground is closed hollow.

`karst`: no lidar karst on this disk is land in the world (Puerto Rico's is under the world's sea). So the game's ground
at the karst place Pilgrim's caves page names (its checked cave mouth, x 8,959,226 z -3,822,716) is drawn beside
Puerto Rico's lidar at the same cell and extent: a comparison of the kind of ground, NOT of one place.

`parent30`: the same 7.5 m and 1.875 m calls as `near`, on the same windows, but with the real 30 m ground of the place
(Copernicus GLO-30 from Pilgrim's build/sources-1920/earth30, plus the piece's lift) as the 30 m parent in place of the
game's learnt 30 m level. It asks how much of the gap `near` found comes from the 30 m level. The game does not show
this ground today.

`bakeoff`: two sets of exported models on the same real 30 m ground at the same windows, each through its own runtime:
Pilgrim's (lv75-v2-karst, lv-walk-v2, through Pilgrim's library) and this repository's newer exports
(lv75_v5_pure_s1_dyn, lv_walk_v5_s1_dyn, through this repository's streamer, as stage_f/atlas_exam.py draws a window).
Both are told one landform family per place, fixed in TRUE_FAMILY below before the run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# This repository's own copy of Pilgrim's canonical world, taken on 3 Dec 2026 (Pilgrim at bbd7ff8ec) with
# `cp -cRL ~/Code/Pilgrim/build/terrain-diffusion/world-r77-real build/world/`. The upgraded world is built from it here.
WORLD = ROOT / "build" / "world" / "world-r77-real"
LIDAR_1M = ROOT / "build" / "test_3dep_1m"
CELL_M = 7680.0
WINDOW_M = 3840.0


def world_table():
    t = np.load(WORLD / "real30.npy", mmap_mode="r")
    origin = json.loads((WORLD / "coarse.json").read_text())["origin_cells"]
    return t, origin


def tile_centres() -> dict:
    import rasterio
    from rasterio.warp import transform
    out = {}
    for d in sorted(p for p in LIDAR_1M.iterdir() if p.is_dir()):
        tifs = sorted(d.glob("*.tif"))
        if not tifs:
            continue
        with rasterio.open(tifs[0]) as r:
            cx, cy = r.transform * (r.width / 2, r.height / 2)
            lo, la = transform(r.crs, "EPSG:4326", [cx], [cy])
            out[d.name] = {"tile": tifs[0].name, "tiles_in_folder": len(tifs), "width": r.width, "height": r.height,
                           "cell_m": float(r.res[0]), "lat": float(la[0]), "lon": float(lo[0])}
    return out


def locate(t, origin, lat: float, lon: float) -> dict:
    """The world point whose source place is (lat, lon): the nearest real cell, then the point inside it."""
    w = np.asarray(t[..., 7])
    la, lo = np.asarray(t[..., 0], dtype=np.float64), np.asarray(t[..., 1], dtype=np.float64)
    dlon = (lo - lon + 180.0) % 360.0 - 180.0
    d_km = 111.2 * np.hypot(la - lat, dlon * np.cos(np.radians(lat)))
    d_km = np.where(w > 0, d_km, np.inf)
    r, c = np.unravel_index(int(np.argmin(d_km)), d_km.shape)
    a = np.array([[t[r, c, 2], t[r, c, 4]], [t[r, c, 3], t[r, c, 5]]], dtype=np.float64)   # d(lat, lon) / d(u, v)
    u, v = np.linalg.solve(a, np.array([lat - la[r, c], (lon - lo[r, c] + 180.0) % 360.0 - 180.0]))
    return {"cell_rc": [int(r), int(c)], "cell_centre_off_km": round(float(d_km[r, c]), 2), "u": round(float(u), 3),
            "v": round(float(v), 3), "inside_cell": bool(abs(u) <= 0.5 and abs(v) <= 0.5),
            "world_x_m": float((c + origin[1] + 0.5 + v) * CELL_M), "world_z_m": float((r + origin[0] + 0.5 + u) * CELL_M),
            "real_weight": round(float(w[r, c]), 3), "lift_m": round(float(t[r, c, 6]), 1)}


def places(out: Path) -> dict:
    t, origin = world_table()
    geo = np.load(WORLD / "geology.npz")
    cells = np.load(WORLD / "geology-cells.npy", mmap_mode="r")
    res = {}
    for name, tile in tile_centres().items():
        p = locate(t, origin, tile["lat"], tile["lon"])
        r, c = p["cell_rc"]
        rock, form = int(cells[0, r, c]), int(cells[1, r, c])
        p["rock"] = str(geo["rocks"][rock]) if rock >= 0 else "sea"
        p["landform"] = str(geo["landforms"][form]) if form >= 0 else "sea"
        p["in_world"] = bool(p["cell_centre_off_km"] <= 4.0 * 2 ** 0.5 and p["real_weight"] > 0)
        res[name] = {**tile, **p}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1))
    print("| place | lat, lon | in world | world x, z (km) | real weight | lift (m) | rock | landform |")
    print("|---|---|---|---|---:|---:|---|---|")
    for k, v in res.items():
        print(f"| {k} | {v['lat']:.3f}, {v['lon']:.3f} | {'yes' if v['in_world'] else 'no, nearest real cell ' + str(v['cell_centre_off_km']) + ' km off'} | "
              f"{v['world_x_m'] / 1000:.1f}, {v['world_z_m'] / 1000:.1f} | {v['real_weight']} | {v['lift_m']} | {v['rock']} | {v['landform']} |")
    return res


def latlon(t, origin, x: np.ndarray, z: np.ndarray):
    """Latitude and longitude of world points (metres), by each point's own cell of the table."""
    fr, fc = z / CELL_M, x / CELL_M
    r, c = np.floor(fr).astype(int) - origin[0], np.floor(fc).astype(int) - origin[1]
    u, v = fr - np.floor(fr) - 0.5, fc - np.floor(fc) - 0.5
    tt = np.asarray(t[r.min():r.max() + 1, c.min():c.max() + 1], dtype=np.float64)
    q = tt[r - r.min(), c - c.min()]
    return q[..., 0] + u * q[..., 2] + v * q[..., 4], q[..., 1] + u * q[..., 3] + v * q[..., 5]


def lidar_on(tif: Path, lat: np.ndarray, lon: np.ndarray, cell_m: float) -> np.ndarray:
    """The lidar tile averaged to cell_m and read at (lat, lon), NaN outside it."""
    import rasterio
    from rasterio.warp import transform
    from scipy import ndimage
    with rasterio.open(tif) as d:
        a = d.read(1).astype(np.float32)
        a[a < -1000.0] = np.nan
        k = max(1, int(round(cell_m / d.res[0])))
        h, w = (a.shape[0] // k) * k, (a.shape[1] // k) * k
        with np.errstate(invalid="ignore"):
            b = np.nanmean(a[:h, :w].reshape(h // k, k, w // k, k), axis=(1, 3))
        xs, ys = transform("EPSG:4326", d.crs, lon.ravel().tolist(), lat.ravel().tolist())
        col, row = ~d.transform * (np.array(xs), np.array(ys))
    rr, cc = row / k - 0.5, col / k - 0.5
    ok = (rr >= 0) & (cc >= 0) & (rr <= b.shape[0] - 1) & (cc <= b.shape[1] - 1)
    out = ndimage.map_coordinates(np.nan_to_num(b, nan=float(np.nanmean(b))), [rr, cc], order=1, mode="nearest")
    holes = ndimage.map_coordinates(np.isnan(b).astype(np.float32), [rr, cc], order=1, mode="nearest")
    out[~ok | (holes > 0.0)] = np.nan      # outside the tile, or touching a block with no lidar return
    return out.reshape(lat.shape)


def hillshade(h: np.ndarray, cell_m: float) -> np.ndarray:
    """One light for every picture: from the lattice's upper left at 45 degrees, no stretch. The world's pieces are
    turned against north (North America by about a quarter turn), so this is not the compass north-west."""
    gy, gx = np.gradient(np.nan_to_num(h, nan=float(np.nanmean(h))), cell_m)
    az, alt = np.radians(315.0), np.radians(45.0)
    slope, aspect = np.arctan(np.hypot(gx, gy)), np.arctan2(gy, -gx)
    s = np.sin(alt) * np.cos(slope) + np.cos(alt) * np.sin(slope) * np.cos(az - np.pi / 2 - aspect)
    return (255.0 * np.clip(s, 0.0, 1.0)).astype(np.uint8)


def measures(h: np.ndarray, cell_m: float, band_m: float) -> dict:
    from scipy import ndimage
    gy, gx = np.gradient(h, cell_m)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    hp = h - ndimage.gaussian_filter(h, band_m / cell_m)
    e = int(2 * band_m / cell_m)
    return {"relief_p5_p95_m": round(float(np.percentile(h, 95) - np.percentile(h, 5)), 1),
            "pct_over_30deg": round(float((slope > 30).mean() * 100), 2), "pct_over_45deg": round(float((slope > 45).mean() * 100), 2),
            f"rms_under_{band_m:g}m": round(float(hp[e:-e, e:-e].std()), 2)}


def game_ground(x0: float, z0: float, step: float, n: int, levels: str, dirs: list, out: Path) -> np.ndarray:
    import sys
    sys.path.insert(0, str(ROOT / "build" / "atlas" / "m2" / "run"))
    import bench
    rc, _s, so, err = bench.run(["ground", repr(float(x0)), repr(float(z0)), repr(float(step)), n, out, f"--levels={levels}", *dirs])
    if rc != 0:
        raise RuntimeError(f"source_bench ground failed: {so} {err[-3:]}")
    return np.fromfile(out, np.float32).reshape(n, n).astype(np.float64)


def level30(out_dir: Path) -> dict:
    import sys
    from PIL import Image, ImageDraw
    from scipy import ndimage
    sys.path.insert(0, str(ROOT / "build" / "atlas" / "m2" / "run"))
    import bench
    t, origin = world_table()
    P = json.loads((ROOT / "build" / "atlas" / "m2" / "places.json").read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    n, step = 320, 30.0
    res, tiles = {}, []
    for name, p in P.items():
        if p["rock"] == "sea" or not p["in_world"]:
            res[name] = {"skipped": "sea in the world"}
            continue
        x0 = np.floor((p["world_x_m"] - 0.5 * n * step) / step) * step + 0.5 * step
        z0 = np.floor((p["world_z_m"] - 0.5 * n * step) / step) * step + 0.5 * step
        far = out_dir / name / "far"
        for fx in (x0, x0 + (n - 1) * step):
            for fz in (z0, z0 + (n - 1) * step):
                rc, _s, so, err = bench.run(["erode_far", repr(float(fx)), repr(float(fz)), far])
                if rc != 0:
                    raise RuntimeError(f"erode_far failed at {name}: {so} {err[-3:]}")
        g = game_ground(x0, z0, step, n, "far", [far], out_dir / name / "game30.f32")
        gm = game_ground(x0, z0, step, n, "none", [], out_dir / name / "game30_model.f32")
        X, Z = np.meshgrid(x0 + np.arange(n) * step, z0 + np.arange(n) * step)
        la, lo = latlon(t, origin, X, Z)
        real = lidar_on(sorted((LIDAR_1M / name).glob("*.tif"))[0], la, lo, step)
        ok = np.isfinite(real)
        half = 0                                    # the largest square about the centre with lidar in every cell
        while half < n // 2 and ok[n // 2 - half - 1:n // 2 + half + 1, n // 2 - half - 1:n // 2 + half + 1].all():
            half += 1
        if half < 48:
            res[name] = {"skipped": f"lidar covers only {2 * half * step / 1000:.1f} km about the tile's centre"}
            continue
        sl = np.s_[n // 2 - half:n // 2 + half, n // 2 - half:n // 2 + half]
        r_, g_, m_ = real[sl], g[sl], gm[sl]
        d = (g_ - g_.mean()) - (r_ - r_.mean())
        hp = lambda a: a - ndimage.gaussian_filter(a, 240.0 / step)
        e = 16
        res[name] = {"cells": list(r_.shape), "landform_in_world": p["landform"], "rock_in_world": p["rock"],
                     "real": measures(r_, step, 240.0), "game": measures(g_, step, 240.0),
                     "rms_height_difference_m": round(float(d.std()), 1),
                     "far_level_change_rms_m": round(float((g_ - m_).std()), 2),
                     "corr_of_relief_under_240m": round(float(np.corrcoef(hp(r_)[e:-e, e:-e].ravel(), hp(g_)[e:-e, e:-e].ravel())[0, 1]), 3)}
        np.save(out_dir / name / "real30.npy", r_.astype(np.float32))
        np.save(out_dir / name / "game30.npy", g_.astype(np.float32))
        tiles.append((name, r_, g_))
    (out_dir / "level30.json").write_text(json.dumps(res, indent=1))
    for k in range(0, len(tiles), 2):                         # two places a sheet: at most four terrains an image
        part = tiles[k:k + 2]
        S = 640
        sheet = Image.new("RGB", (2 * S + 30, len(part) * (S + 40) + 10), (24, 24, 24))
        dr = ImageDraw.Draw(sheet)
        for j, (name, r_, g_) in enumerate(part):
            for i, (lab, a) in enumerate((("REAL: lidar averaged to 30 m", r_), ("GAME: Pilgrim's 30 m ground", g_))):
                im = Image.fromarray(hillshade(a, step)).resize((S, S), Image.NEAREST)
                sheet.paste(im, (10 + i * (S + 10), 40 + j * (S + 40)))
                dr.text((14 + i * (S + 10), 22 + j * (S + 40)), f"{name}  {lab}  {a.shape[1] * step / 1000:.1f} km wide, 30 m cells, same light", fill=(235, 235, 235))
        f = out_dir / f"sheet30_{'_'.join(nm for nm, _, _ in part)}.jpg"
        sheet.save(f, quality=88)
        print("wrote", f, round(f.stat().st_size / 1e6, 2), "MB")
    print("| place | world calls it | relief p5-p95 real / game (m) | over 30 deg real / game (%) | over 45 deg real / game (%) | "
          "relief under 240 m, RMS real / game (m) | its correlation | height difference RMS (m) | far level's change RMS (m) |")
    print("|---|---|---|---|---|---|---:|---:|---:|")
    for k, v in res.items():
        if "skipped" in v:
            print(f"| {k} | {v['skipped']} | | | | | | | |")
            continue
        a, b = v["real"], v["game"]
        print(f"| {k} | {v['rock_in_world']}, {v['landform_in_world']} | {a['relief_p5_p95_m']} / {b['relief_p5_p95_m']} | "
              f"{a['pct_over_30deg']} / {b['pct_over_30deg']} | {a['pct_over_45deg']} / {b['pct_over_45deg']} | "
              f"{a['rms_under_240m']} / {b['rms_under_240m']} | {v['corr_of_relief_under_240m']} | {v['rms_height_difference_m']} | {v['far_level_change_rms_m']} |")
    return res


class Runtime:
    """Pilgrim's runtime library, called as the game calls it (tdrt_c.h, ABI 2)."""

    def __init__(self):
        import ctypes as C
        import os
        run = ROOT / "build" / "atlas" / "m2" / "run"
        for k, v in json.loads((run / "env_frozen.json").read_text()).items():
            if k.startswith("TDRT_"):
                os.environ[k] = str(v)
        self.C, self.lib = C, C.CDLL(str(ROOT / "build" / "atlas" / "m2" / "bin" / "libtdrt.dylib"))
        L = self.lib

        class Cfg(C.Structure):
            _fields_ = [("abi_version", C.c_int), ("models_dir", C.c_char_p), ("release_dir", C.c_char_p), ("seed", C.c_uint64),
                        ("cond_snr", C.c_void_p), ("histogram", C.c_void_p), ("decoder_steps", C.c_int),
                        ("cache_bytes", C.c_size_t), ("cpu_threads", C.c_int), ("coarse", C.c_void_p),
                        ("coarse_block", C.c_int), ("raw", C.c_void_p), ("user", C.c_void_p), ("latent_batch_min", C.c_int),
                        ("latents", C.c_void_p), ("latents_box", C.c_int64 * 4), ("latents_has", C.c_void_p),
                        ("latents_id", C.c_char_p)]
        L.tdrt_abi_version.restype = C.c_int
        L.tdrt_create.restype = C.c_void_p
        L.tdrt_create.argtypes = [C.POINTER(Cfg), C.c_char_p, C.c_size_t]
        pil = Path("/Users/krisalberic/Code/Pilgrim/build")
        cfg = Cfg(abi_version=L.tdrt_abi_version(), models_dir=str(pil / "tdrt" / "models").encode(),
                  release_dir=str(pil / "terrain-diffusion" / "models").encode(), seed=GAME_SEED, decoder_steps=1, cpu_threads=6)
        self.err = C.create_string_buffer(512)
        self.rt = L.tdrt_create(C.byref(cfg), self.err, 512)
        if not self.rt:
            raise RuntimeError(f"tdrt_create: {self.err.value.decode()}")
        L.tdrt_strata_load.argtypes = [C.c_void_p, C.c_char_p, C.c_char_p, C.c_size_t]
        self.strata = L.tdrt_strata_load(self.rt, str(WORLD).encode(), self.err, 512) == 0
        self.strata_note = "" if self.strata else self.err.value.decode()
        fp = C.POINTER(C.c_float)
        L.tdrt_wall_available.argtypes = L.tdrt_walk_is_level.argtypes = [C.c_void_p]
        L.tdrt_wall_detail.argtypes = [C.c_void_p, fp, C.c_int, C.c_int, C.c_int, C.c_int, C.c_int64, C.c_int64, C.c_uint64, fp,
                                       fp, C.c_float, fp, fp, C.c_size_t, C.POINTER(C.c_double), C.c_char_p, C.c_size_t]
        L.tdrt_walk_level.argtypes = [C.c_void_p, fp, C.c_int, C.c_int, C.c_int, C.c_int, C.c_double, C.c_int64, C.c_int64,
                                      C.c_uint64, fp, fp, C.c_float, fp, fp, fp, C.c_size_t, C.POINTER(C.c_double), C.c_char_p,
                                      C.c_size_t]
        if L.tdrt_wall_available(self.rt) != 1 or L.tdrt_walk_is_level(self.rt) != 1:
            raise RuntimeError("the 7.5 m level or the walking level did not load")

    def _p(self, a):
        return a.ctypes.data_as(self.C.POINTER(self.C.c_float)) if a is not None else None

    def wall(self, g30, win0, n, gi0, gj0, seed, labels, clim):
        """(the ground the model saw, its detail, seconds): tdrt_wall_detail as erode_wall calls it."""
        g30 = np.ascontiguousarray(g30, np.float32)
        out, seen, ms = np.zeros((n, n), np.float32), np.zeros((n, n), np.float32), self.C.c_double(0)
        rc = self.lib.tdrt_wall_detail(self.rt, self._p(g30), g30.shape[0], win0, win0, n, gi0, gj0, seed, self._p(labels),
                                       self._p(clim), 1.0, self._p(out), self._p(seen), n * n, self.C.byref(ms), self.err, 512)
        if rc != 0:
            raise RuntimeError(f"tdrt_wall_detail: {self.err.value.decode()}")
        return seen.astype(np.float64), out.astype(np.float64), ms.value / 1000.0

    def walk(self, coarse, win0, n, dx, gi0, gj0, seed, labels, clim):
        """(the parent as the model saw it, its detail, seconds): tdrt_walk_level as erode_fine_level and erode_foot call it."""
        coarse = np.ascontiguousarray(coarse, np.float32)
        out, seen, ms = np.zeros((n, n), np.float32), np.zeros((n, n), np.float32), self.C.c_double(0)
        rc = self.lib.tdrt_walk_level(self.rt, self._p(coarse), coarse.shape[0], win0, win0, n, dx, gi0, gj0, seed,
                                      self._p(labels), self._p(clim), 1.0, None, self._p(out), self._p(seen), n * n,
                                      self.C.byref(ms), self.err, 512)
        if rc != 0:
            raise RuntimeError(f"tdrt_walk_level: {self.err.value.decode()}")
        return seen.astype(np.float64), out.astype(np.float64), ms.value / 1000.0


GAME_SEED = 1                                             # YOMI_TERRAIN_DIFFUSION_SEED of the launch
SEED_WALL, SEED_FINE, SEED_FOOT = 0x7A11C0DE5EED, 0x57A1C0DE1875, 0xF007C0DE0468   # the game's, per level
ALIAS = {"tower karst": "karst", "canyon plateau": "canyon", "glacial ranges": "glacial"}


def place_inputs(x: float, z: float, level_json: Path):
    """The landform weights and climate the game tells a cell at (x, z): schema_weights and the bake's climate, read
    from the world's files. The climate here is the nearest cell's (the game blends four and corrects the temperature
    to the ground's height: a small difference)."""
    fam = json.loads(level_json.read_text())["families"]
    geo = np.load(WORLD / "geology.npz")
    names = [str(v) for v in geo["landforms"]]
    cells = np.load(WORLD / "geology-cells.npy", mmap_mode="r")
    origin = json.loads((WORLD / "coarse.json").read_text())["origin_cells"]
    u, v = x / CELL_M - 0.5, z / CELL_M - 0.5
    j0, i0 = int(np.floor(u)), int(np.floor(v))
    a, b = u - j0, v - i0
    w = np.zeros(len(fam), np.float32)
    told = {}
    for di in (0, 1):
        for dj in (0, 1):
            wt = (a if dj else 1 - a) * (b if di else 1 - b)
            fid = int(cells[1, i0 + di - origin[0], j0 + dj - origin[1]])
            name = names[fid] if fid >= 0 else "sea"
            key = ALIAS.get(name, name).replace(" ", "_")
            if key in fam:
                w[fam.index(key)] += wt
            told[name] = round(told.get(name, 0.0) + float(wt), 3)
    co = np.load(WORLD / "coarse.npy", mmap_mode="r")
    r, c = int(np.floor(z / CELL_M)) - origin[0], int(np.floor(x / CELL_M)) - origin[1]
    clim = np.array([co[2, r, c], co[3, r, c] / 100.0, max(0.0, co[4, r, c])], np.float32)
    return w, clim, told


def pick_window(t, origin, p: dict, tifs: list):
    """Rule of step 2.B: of the four 3.84 km windows of a 2 x 2 grid about the tile's centre, the one with the largest
    lidar height range (read at 30 m), among those with lidar in every cell. Corners on the world's 30 m lattice."""
    best = None
    cx, cz = np.round(p["world_x_m"] / 30.0) * 30.0, np.round(p["world_z_m"] / 30.0) * 30.0
    for tif in tifs:
        for dz in (-WINDOW_M, 0.0):
            for dx in (-WINDOW_M, 0.0):
                x0, z0 = cx + dx, cz + dz
                X, Z = np.meshgrid(x0 + (np.arange(128) + 0.5) * 30.0, z0 + (np.arange(128) + 0.5) * 30.0)
                la, lo = latlon(t, origin, X, Z)
                h = lidar_on(tif, la, lo, 30.0)
                if np.isfinite(h).all() and (best is None or float(np.ptp(h)) > best[0]):
                    best = (float(np.ptp(h)), x0, z0, tif)
        if best is not None:
            break
    return best


def near_measures(h: np.ndarray, cell_m: float) -> dict:
    from scipy import ndimage
    gy, gx = np.gradient(h, cell_m)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    out = {"relief_p5_p95_m": round(float(np.percentile(h, 95) - np.percentile(h, 5)), 1)}
    for d in (30, 45, 60):
        out[f"pct_over_{d}deg"] = round(float((slope > d).mean() * 100), 2)
    e = 16
    hp = (h - ndimage.gaussian_filter(h, 8.0))[e:-e, e:-e]          # relief finer than about 8 cells
    out["rms_under_8_cells_m"] = round(float(hp.std()), 3)
    return out


def pair(real: np.ndarray, game: np.ndarray, parent: np.ndarray, cell_m: float) -> dict:
    from scipy import ndimage
    e = 16
    hp = lambda a: (a - ndimage.gaussian_filter(a, 8.0))[e:-e, e:-e]
    return {"real": near_measures(real, cell_m), "game": near_measures(game, cell_m),
            "game_parent_level_alone": near_measures(parent, cell_m),
            "level_adds_rms_m": round(float((game - parent).std()), 3),
            "corr_of_relief_under_8_cells": round(float(np.corrcoef(hp(real).ravel(), hp(game).ravel())[0, 1]), 3),
            "rms_height_difference_m": round(float(((game - game.mean()) - (real - real.mean())).std()), 2)}


def near(out_dir: Path) -> dict:
    import sys
    from PIL import Image, ImageDraw
    sys.path.insert(0, str(ROOT / "build" / "atlas" / "m2" / "run"))
    import bench
    t, origin = world_table()
    P = json.loads((ROOT / "build" / "atlas" / "m2" / "places.json").read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    pil = Path("/Users/krisalberic/Code/Pilgrim/build/tdrt")
    rt = Runtime()
    res = {"strata_loaded": rt.strata, "strata_note": rt.strata_note}
    sheets = []
    for name, p in P.items():
        if p["rock"] == "sea" or not p["in_world"]:
            res[name] = {"skipped": "sea in the world"}
            continue
        w = pick_window(t, origin, p, sorted((LIDAR_1M / name).glob("*.tif")))
        if w is None:
            res[name] = {"skipped": "none of the four windows about the tile's centre has lidar in every cell"}
            continue
        _rng, wx0, wz0, tif = w
        d = out_dir / name
        d.mkdir(exist_ok=True)
        # 7.5 m: one cell of 640 (the window's 512 and 64 more each side), its 30 m grid 16 blocks wider each side
        N7, MC = 640, 16
        ex0, ez0 = wx0 - 480.0, wz0 - 480.0
        gx0, gz0 = ex0 - MC * 30.0, ez0 - MC * 30.0
        n_s = N7 + 2 * MC * 4
        far = ROOT / "build" / "atlas" / "m2" / "level30" / name / "far"
        for fx in (gx0, gx0 + n_s * 7.5):
            for fz in (gz0, gz0 + n_s * 7.5):
                rc, _s, so, err = bench.run(["erode_far", repr(float(fx)), repr(float(fz)), far])
                if rc != 0:
                    raise RuntimeError(f"erode_far failed at {name}: {so} {err[-3:]}")
        base = game_ground(gx0 + 3.75, gz0 + 3.75, 7.5, n_s, "far", [far], d / "base75.f32")
        g30 = base.reshape(n_s // 4, 4, n_s // 4, 4).mean(axis=(1, 3))
        lab7, clim, told = place_inputs(ex0 + 0.5 * N7 * 7.5, ez0 + 0.5 * N7 * 7.5, pil / "lv75-v2-karst-models" / "level.json")
        seen7, det7, s7 = rt.wall(g30, MC * 4, N7, int(round(ez0 / 7.5)), int(round(ex0 / 7.5)), GAME_SEED ^ SEED_WALL,
                                  lab7 if lab7.any() else None, clim)
        g7 = seen7 + det7
        # 1.875 m: one cell of 1152 about the window's middle, from 320 cells of the 7.5 m ground
        N2, M2 = 1152, 320
        c0 = (N7 - M2) // 2
        mx0, mz0 = ex0 + c0 * 7.5 + 16 * 7.5, ez0 + c0 * 7.5 + 16 * 7.5
        labw, _c, _t = place_inputs(mx0 + 0.5 * N2 * 1.875, mz0 + 0.5 * N2 * 1.875, pil / "lv-walk-v2-models" / "level.json")
        seen2, det2, s2 = rt.walk(g7[c0:c0 + M2, c0:c0 + M2], 64, N2, 1.875, int(round(mz0 / 1.875)), int(round(mx0 / 1.875)),
                                  GAME_SEED ^ SEED_FINE, labw if labw.any() else None, clim)
        g2 = seen2 + det2
        # 0.47 m: one cell of 1024 about the middle, from 288 cells of the 1.875 m ground
        N05, M05, dx05 = 1024, 288, 0.46875
        f0 = (N2 - M05) // 2
        fx0, fz0 = mx0 + f0 * 1.875 + 16 * 1.875, mz0 + f0 * 1.875 + 16 * 1.875
        seen05, det05, s05 = rt.walk(g2[f0:f0 + M05, f0:f0 + M05], 64, N05, dx05, int(round(fz0 / dx05)), int(round(fx0 / dx05)),
                                     GAME_SEED ^ SEED_FOOT, labw if labw.any() else None, clim)
        g05 = seen05 + det05

        def lidar(x0, z0, n, cell):
            X, Z = np.meshgrid(x0 + (np.arange(n) + 0.5) * cell, z0 + (np.arange(n) + 0.5) * cell)
            la, lo = latlon(t, origin, X, Z)
            return lidar_on(tif, la, lo, cell)
        r7 = lidar(wx0, wz0, 512, 7.5)
        a7, b7 = g7[64:576, 64:576], seen7[64:576, 64:576]
        q = (N2 - 1024) // 2
        r2 = lidar(mx0 + q * 1.875, mz0 + q * 1.875, 1024, 1.875)
        a2, b2 = g2[q:q + 1024, q:q + 1024], seen2[q:q + 1024, q:q + 1024]
        r05 = lidar(fx0, fz0, N05, dx05)
        rec = {"window_corner_world_m": [wx0, wz0], "lidar_tile": tif.name, "world_calls_it": f"{p['rock']}, {p['landform']}",
               "landforms_told": told, "climate_told_T_sigma_P": [round(float(v), 2) for v in clim],
               "label_weight_reaching_7.5m_model": round(float(lab7.sum()), 3),
               "seconds": {"7.5": round(s7, 2), "1.875": round(s2, 2), "0.47": round(s05, 2)}}
        for key, real, game, parent, cell in (("7.5", r7, a7, b7, 7.5), ("1.875", r2, a2, b2, 1.875), ("0.47", r05, g05, seen05, dx05)):
            if not np.isfinite(real).all():
                rec[key] = {"skipped": f"lidar gaps in {float((~np.isfinite(real)).mean() * 100):.1f} % of the cells"}
                continue
            rec[key] = pair(real, game, parent, cell)
            np.save(d / f"real_{key}.npy", real.astype(np.float32))
            np.save(d / f"game_{key}.npy", game.astype(np.float32))
        res[name] = rec
        (out_dir / "near.json").write_text(json.dumps(res, indent=1))
        m = 256                                                   # the middle 512 of each 1024 lattice, one pixel a cell
        sheets.append((name, [("REAL lidar at 7.5 m, 3.84 km", r7, 7.5), ("GAME 7.5 m level, 3.84 km", a7, 7.5),
                              ("REAL lidar at 1.875 m, middle 960 m", r2[m:m + 512, m:m + 512], 1.875),
                              ("GAME 1.875 m level, middle 960 m", a2[m:m + 512, m:m + 512], 1.875)],
                       [("REAL lidar (1 m) read at 0.47 m, middle 240 m", r05[m:m + 512, m:m + 512], dx05),
                        ("GAME 0.47 m level, middle 240 m", g05[m:m + 512, m:m + 512], dx05)]))
        print(name, json.dumps({k: rec[k] for k in ("landforms_told", "seconds")}), flush=True)
    S = 512
    for name, four, _two in sheets:                               # one place a sheet: four terrains, one pixel a cell
        sheet = Image.new("RGB", (2 * S + 30, 2 * (S + 40) + 10), (24, 24, 24))
        dr = ImageDraw.Draw(sheet)
        for k, (lab, a, cell) in enumerate(four):
            i, j = k % 2, k // 2
            sheet.paste(Image.fromarray(hillshade(a, cell)), (10 + i * (S + 10), 40 + j * (S + 40)))
            dr.text((14 + i * (S + 10), 22 + j * (S + 40)), f"{name}  {lab}, 1 px = 1 cell, same light", fill=(235, 235, 235))
        f = out_dir / f"near_{name}.jpg"
        sheet.save(f, quality=90)
        print("wrote", f, round(f.stat().st_size / 1e6, 2), "MB")
    for k in range(0, len(sheets), 2):                            # the 0.47 m level, two places a sheet
        part = sheets[k:k + 2]
        sheet = Image.new("RGB", (2 * S + 30, len(part) * (S + 40) + 10), (24, 24, 24))
        dr = ImageDraw.Draw(sheet)
        for j, (name, _four, two) in enumerate(part):
            for i, (lab, a, cell) in enumerate(two):
                sheet.paste(Image.fromarray(hillshade(a, cell)), (10 + i * (S + 10), 40 + j * (S + 40)))
                dr.text((14 + i * (S + 10), 22 + j * (S + 40)), f"{name}  {lab}, 1 px = 1 cell", fill=(235, 235, 235))
        f = out_dir / f"foot_{'_'.join(nm for nm, _, _ in part)}.jpg"
        sheet.save(f, quality=90)
        print("wrote", f, round(f.stat().st_size / 1e6, 2), "MB")
    print("| place | level | over 30 deg real / game (%) | over 45 deg real / game (%) | over 60 deg real / game (%) | "
          "relief under 8 cells, RMS real / game / game's parent alone (m) | its correlation | the level adds, RMS (m) |")
    print("|---|---|---|---|---|---|---:|---:|")
    for name, v in res.items():
        if not isinstance(v, dict):
            continue
        if "skipped" in v:
            print(f"| {name} | {v['skipped']} | | | | | | |")
            continue
        for key in ("7.5", "1.875", "0.47"):
            r = v[key]
            if "skipped" in r:
                print(f"| {name} | {key} m | {r['skipped']} | | | | | |")
                continue
            a, b, c = r["real"], r["game"], r["game_parent_level_alone"]
            print(f"| {name} | {key} m | {a['pct_over_30deg']} / {b['pct_over_30deg']} | {a['pct_over_45deg']} / {b['pct_over_45deg']} | "
                  f"{a['pct_over_60deg']} / {b['pct_over_60deg']} | {a['rms_under_8_cells_m']} / {b['rms_under_8_cells_m']} / "
                  f"{c['rms_under_8_cells_m']} | {r['corr_of_relief_under_8_cells']} | {r['level_adds_rms_m']} |")
    return res


def drain(h: np.ndarray, cell_m: float):
    """(filled ground, drained area in km2): pits filled to their spill from the edges inward (priority flood,
    Barnes et al. 2014), each cell draining to the neighbour it was reached from, areas summed downstream."""
    import heapq
    n, m = h.shape
    filled = np.full((n, m), np.inf)
    recv = np.full(n * m, -1, np.int64)
    done = np.zeros((n, m), bool)
    heap, order = [], []
    for i in range(n):
        for j in range(m):
            if i in (0, n - 1) or j in (0, m - 1):
                filled[i, j] = h[i, j]
                done[i, j] = True
                heapq.heappush(heap, (float(h[i, j]), i, j))
    nb = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
    while heap:
        z, i, j = heapq.heappop(heap)
        order.append(i * m + j)
        for di, dj in nb:
            a, b = i + di, j + dj
            if 0 <= a < n and 0 <= b < m and not done[a, b]:
                done[a, b] = True
                filled[a, b] = max(float(h[a, b]), z)
                recv[a * m + b] = i * m + j
                heapq.heappush(heap, (float(filled[a, b]), a, b))
    area = np.full(n * m, cell_m * cell_m / 1e6)
    for k in reversed(order):
        if recv[k] >= 0:
            area[recv[k]] += area[k]
    return filled, area.reshape(n, m)


def hollows(h: np.ndarray, filled: np.ndarray, cell_m: float, min_depth_m: float) -> dict:
    """Closed hollows: ground below its own spill level by min_depth_m or more somewhere."""
    from scipy import ndimage
    depth = filled - h
    lab, k = ndimage.label(depth > 0.25)
    if k == 0:
        return {"count_per_km2": 0.0, "area_pct": 0.0, "deepest_m": 0.0}
    mx = ndimage.maximum(depth, lab, np.arange(1, k + 1))
    keep = np.isin(lab, np.flatnonzero(mx >= min_depth_m) + 1)
    km2 = h.size * cell_m * cell_m / 1e6
    return {"count_per_km2": round(float((mx >= min_depth_m).sum() / km2), 2), "area_pct": round(float(keep.mean() * 100), 2),
            "deepest_m": round(float(depth.max()), 1)}


def lines_picture(h: np.ndarray, area: np.ndarray, cell_m: float, min_km2: float, size: int):
    """The ground's hillshade, light, with the cells draining min_km2 or more in black."""
    from PIL import Image
    g = 110.0 + 0.55 * hillshade(h, cell_m).astype(np.float64)
    g[area >= min_km2] = 0.0
    return Image.fromarray(g.astype(np.uint8)).resize((size, size), Image.NEAREST)


def water(out_dir: Path) -> dict:
    from PIL import Image, ImageDraw
    from scipy import ndimage
    src = ROOT / "build" / "atlas" / "m2" / "level30"
    out_dir.mkdir(parents=True, exist_ok=True)
    res, tiles = {}, []
    MIN_KM2 = 0.25
    kept = {k for k, v in json.loads((src / "level30.json").read_text()).items() if "skipped" not in v}
    for d in sorted(q for q in src.iterdir() if q.name in kept):
        real, game = np.load(d / "real30.npy").astype(np.float64), np.load(d / "game30.npy").astype(np.float64)
        fr, ar = drain(real, 30.0)
        fg, ag = drain(game, 30.0)
        cr, cg = ar >= MIN_KM2, ag >= MIN_KM2
        near_g = ndimage.distance_transform_edt(~cg) * 30.0
        near_r = ndimage.distance_transform_edt(~cr) * 30.0
        res[d.name] = {"line_cells_real": int(cr.sum()), "line_cells_game": int(cg.sum()),
                       "real_lines_within_90m_of_a_game_line_pct": round(float((near_g[cr] <= 90.0).mean() * 100), 1),
                       "game_lines_within_90m_of_a_real_line_pct": round(float((near_r[cg] <= 90.0).mean() * 100), 1),
                       "hollows_real": hollows(real, fr, 30.0, 2.0), "hollows_game": hollows(game, fg, 30.0, 2.0)}
        tiles.append((d.name, real, ar, game, ag))
    (out_dir / "water.json").write_text(json.dumps(res, indent=1))
    S = 640
    for k in range(0, len(tiles), 2):
        part = tiles[k:k + 2]
        sheet = Image.new("RGB", (2 * S + 30, len(part) * (S + 40) + 10), (24, 24, 24))
        dr = ImageDraw.Draw(sheet)
        for j, (name, real, ar, game, ag) in enumerate(part):
            for i, (lab, h, a) in enumerate((("REAL lidar at 30 m", real, ar), ("GAME 30 m ground", game, ag))):
                sheet.paste(lines_picture(h, a, 30.0, MIN_KM2, S), (10 + i * (S + 10), 40 + j * (S + 40)))
                dr.text((14 + i * (S + 10), 22 + j * (S + 40)), f"{name}  {lab}: black = cells draining {MIN_KM2} km2 or more inside the square", fill=(235, 235, 235))
        f = out_dir / f"water_{'_'.join(nm for nm, *_ in part)}.jpg"
        sheet.save(f, quality=88)
        print("wrote", f, round(f.stat().st_size / 1e6, 2), "MB")
    print("| place | real lines a game line follows (%) | game lines a real line follows (%) | closed hollows over 2 m deep, share of ground real / game (%) |")
    print("|---|---:|---:|---|")
    for k, v in res.items():
        print(f"| {k} | {v['real_lines_within_90m_of_a_game_line_pct']} | {v['game_lines_within_90m_of_a_real_line_pct']} | "
              f"{v['hollows_real']['area_pct']} / {v['hollows_game']['area_pct']} |")
    return res


KARST_SITE = (8959226.25, -3822716.25)        # docs/systems/caves.md in Pilgrim: the checked cave mouth on tower karst


def karst(out_dir: Path) -> dict:
    import sys
    import rasterio
    from PIL import Image, ImageDraw
    sys.path.insert(0, str(ROOT / "build" / "atlas" / "m2" / "run"))
    import bench
    out_dir.mkdir(parents=True, exist_ok=True)
    pil = Path("/Users/krisalberic/Code/Pilgrim/build/tdrt")
    # the game: 9.6 km at 30 m about the site, and its middle 3.84 km at 7.5 m (the 7.5 m level as in `near`)
    cx, cz = np.round(KARST_SITE[0] / 30.0) * 30.0, np.round(KARST_SITE[1] / 30.0) * 30.0
    far = out_dir / "far"
    x30, z30 = cx - 4800.0, cz - 4800.0
    for fx in (x30, x30 + 9600.0):
        for fz in (z30, z30 + 9600.0):
            rc, _s, so, err = bench.run(["erode_far", repr(float(fx)), repr(float(fz)), far])
            if rc != 0:
                raise RuntimeError(f"erode_far failed: {so} {err[-3:]}")
    methods = sorted({json.loads(q.read_text()).get("method", "?") for q in far.glob("far_*.json")})
    g30 = game_ground(x30 + 15.0, z30 + 15.0, 30.0, 320, "far", [far], out_dir / "game30.f32")
    m30 = game_ground(x30 + 15.0, z30 + 15.0, 30.0, 320, "none", [], out_dir / "game30_model.f32")
    N7, MC = 640, 16
    ex0, ez0 = cx - 1920.0 - 480.0, cz - 1920.0 - 480.0
    gx0, gz0 = ex0 - MC * 30.0, ez0 - MC * 30.0
    n_s = N7 + 2 * MC * 4
    base = game_ground(gx0 + 3.75, gz0 + 3.75, 7.5, n_s, "far", [far], out_dir / "base75.f32")
    rt = Runtime()
    lab7, clim, told = place_inputs(cx, cz, pil / "lv75-v2-karst-models" / "level.json")
    seen7, det7, _s7 = rt.wall(base.reshape(n_s // 4, 4, n_s // 4, 4).mean(axis=(1, 3)), MC * 4, N7, int(round(ez0 / 7.5)),
                               int(round(ex0 / 7.5)), GAME_SEED ^ SEED_WALL, lab7 if lab7.any() else None, clim)
    g7 = (seen7 + det7)[64:576, 64:576]
    # Puerto Rico's lidar: the tile at 30 m about its centre, and by the window rule at 7.5 m
    with rasterio.open(sorted((LIDAR_1M / "pr_karst").glob("*.tif"))[0]) as d:
        a = d.read(1).astype(np.float32)
        a[a < -1000.0] = np.nan

    def blocks(k):
        h, w = (a.shape[0] // k) * k, (a.shape[1] // k) * k
        with np.errstate(invalid="ignore"):
            return np.nanmean(a[:h, :w].reshape(h // k, k, w // k, k), axis=(1, 3))
    b30 = blocks(30)
    c = b30.shape[0] // 2
    r30 = b30[c - 160:c + 160, c - 160:c + 160]
    from scipy import ndimage
    fine = blocks(5)                                          # 5 m blocks, then read at 7.5 m (bilinear)
    yy, xx = np.meshgrid((np.arange(int(fine.shape[0] / 1.5)) + 0.5) * 1.5 - 0.5, (np.arange(int(fine.shape[1] / 1.5)) + 0.5) * 1.5 - 0.5, indexing="ij")
    b75 = ndimage.map_coordinates(np.nan_to_num(fine, nan=float(np.nanmean(fine))), [yy, xx], order=1, mode="nearest")
    gap = ndimage.map_coordinates(np.isnan(fine).astype(np.float32), [yy, xx], order=1, mode="nearest") > 0
    c7 = b75.shape[0] // 2
    best = None
    for dy in (-512, 0):
        for dx in (-512, 0):
            w = b75[c7 + dy:c7 + dy + 512, c7 + dx:c7 + dx + 512]
            if not gap[c7 + dy:c7 + dy + 512, c7 + dx:c7 + dx + 512].any() and (best is None or np.ptp(w) > np.ptp(best)):
                best = w
    r7 = best
    res = {"site_world_m": list(KARST_SITE), "world_calls_it": told, "far_level_method_there": methods,
           "far_level_change_rms_m": round(float((g30 - m30).std()), 2),
           "pr_karst_30m_gaps_pct": round(float(np.isnan(r30).mean() * 100), 2), "pr_karst_7.5m_window_found": r7 is not None}
    r30f = np.nan_to_num(r30, nan=float(np.nanmin(r30)))
    pairs = [("30", r30f, g30, 30.0, 4.0)] + ([("7.5", r7, g7, 7.5, 2.0)] if r7 is not None else [])
    for key, real, game, cell, deep in pairs:
        fr, _a = drain(real, cell)
        fg, _a = drain(game, cell)
        res[key] = {"real": {**near_measures(real, cell), "hollows": hollows(real, fr, cell, deep)},
                    "game": {**near_measures(game, cell), "hollows": hollows(game, fg, cell, deep)}, "hollow_min_depth_m": deep}
    (out_dir / "karst.json").write_text(json.dumps(res, indent=1))
    S = 512
    sheet = Image.new("RGB", (2 * S + 30, len(pairs) * (S + 40) + 10), (24, 24, 24))
    dr = ImageDraw.Draw(sheet)
    for j, (key, real, game, cell, _d) in enumerate(pairs):
        for i, (lab, h) in enumerate(((f"REAL karst: Puerto Rico lidar at {key} m (another place)", real),
                                      (f"GAME: Pilgrim's karst ground at {key} m", game))):
            im = Image.fromarray(hillshade(h, cell))
            sheet.paste(im if im.size == (S, S) else im.resize((S, S), Image.BICUBIC), (10 + i * (S + 10), 40 + j * (S + 40)))
            dr.text((14 + i * (S + 10), 22 + j * (S + 40)), f"{lab}, {h.shape[0] * cell / 1000:.1f} km wide, same light", fill=(235, 235, 235))
    f = out_dir / "karst_kind.jpg"
    sheet.save(f, quality=90)
    print("wrote", f, round(f.stat().st_size / 1e6, 2), "MB")
    print(json.dumps(res, indent=1))
    return res


EARTH30 = Path("/Users/krisalberic/Code/Pilgrim/build/sources-1920/earth30")


def copernicus(la: np.ndarray, lo: np.ndarray) -> np.ndarray:
    """Copernicus GLO-30 heights (metres) read at (lat, lon), bilinear, from Pilgrim's tiles."""
    import rasterio
    from scipy import ndimage
    out = np.full(la.shape, np.nan)
    for a in range(int(np.floor(la.min())), int(np.floor(la.max())) + 1):
        for b in range(int(np.floor(lo.min())), int(np.floor(lo.max())) + 1):
            f = EARTH30 / f"Copernicus_DSM_COG_10_{'N' if a >= 0 else 'S'}{abs(a):02d}_00_{'W' if b < 0 else 'E'}{abs(b):03d}_00_DEM.tif"
            with rasterio.open(f) as d:
                arr = d.read(1).astype(np.float64) * float(d.scales[0] or 1.0) + float(d.offsets[0] or 0.0)
                col, row = ~d.transform * (lo.ravel(), la.ravel())
            v = ndimage.map_coordinates(arr, [row - 0.5, col - 0.5], order=1, mode="nearest").reshape(la.shape)
            m = (np.floor(la) == a) & (np.floor(lo) == b)
            out[m] = v[m]
    return out


def parent30(out_dir: Path) -> dict:
    from PIL import Image, ImageDraw
    t, origin = world_table()
    P = json.loads((ROOT / "build" / "atlas" / "m2" / "places.json").read_text())
    near_dir = ROOT / "build" / "atlas" / "m2" / "near"
    NR = json.loads((near_dir / "near.json").read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    pil = Path("/Users/krisalberic/Code/Pilgrim/build/tdrt")
    rt = Runtime()
    res = {}
    S = 512
    for name, rec in NR.items():
        if not isinstance(rec, dict) or "window_corner_world_m" not in rec or "skipped" in rec.get("7.5", {}):
            continue
        wx0, wz0 = rec["window_corner_world_m"]
        N7, MC = 640, 16
        ex0, ez0 = wx0 - 480.0, wz0 - 480.0
        gx0, gz0 = ex0 - MC * 30.0, ez0 - MC * 30.0
        M30 = N7 // 4 + 2 * MC
        X, Z = np.meshgrid(gx0 + (np.arange(M30) + 0.5) * 30.0, gz0 + (np.arange(M30) + 0.5) * 30.0)
        la, lo = latlon(t, origin, X, Z)
        g30 = copernicus(la, lo) + P[name]["lift_m"]
        lab7, clim, _told = place_inputs(ex0 + 0.5 * N7 * 7.5, ez0 + 0.5 * N7 * 7.5, pil / "lv75-v2-karst-models" / "level.json")
        seen7, det7, _s = rt.wall(g30, MC * 4, N7, int(round(ez0 / 7.5)), int(round(ex0 / 7.5)), GAME_SEED ^ SEED_WALL,
                                  lab7 if lab7.any() else None, clim)
        g7 = seen7 + det7
        N2, M2 = 1152, 320
        c0 = (N7 - M2) // 2
        mx0, mz0 = ex0 + c0 * 7.5 + 16 * 7.5, ez0 + c0 * 7.5 + 16 * 7.5
        labw, _c, _t = place_inputs(mx0 + 0.5 * N2 * 1.875, mz0 + 0.5 * N2 * 1.875, pil / "lv-walk-v2-models" / "level.json")
        seen2, det2, _s = rt.walk(g7[c0:c0 + M2, c0:c0 + M2], 64, N2, 1.875, int(round(mz0 / 1.875)), int(round(mx0 / 1.875)),
                                  GAME_SEED ^ SEED_FINE, labw if labw.any() else None, clim)
        q = (N2 - 1024) // 2
        new = {"7.5": g7[64:576, 64:576], "1.875": (seen2 + det2)[q:q + 1024, q:q + 1024]}
        par = {"7.5": seen7[64:576, 64:576], "1.875": seen2[q:q + 1024, q:q + 1024]}
        r = {}
        for key, cell in (("7.5", 7.5), ("1.875", 1.875)):
            real, game = np.load(near_dir / name / f"real_{key}.npy").astype(np.float64), np.load(near_dir / name / f"game_{key}.npy").astype(np.float64)
            dz = lambda a: float(np.sqrt(np.mean(((a - a.mean()) - (real - real.mean())) ** 2)))
            r[key] = {"real": near_measures(real, cell), "game_as_drawn": near_measures(game, cell),
                      "on_real_30m": near_measures(new[key], cell), "real_30m_parent_alone": near_measures(par[key], cell),
                      "height_diff_rms_m": {"game_as_drawn": round(dz(game), 1), "on_real_30m": round(dz(new[key]), 1)}}
            np.save(out_dir / f"{name}_{key}.npy", new[key].astype(np.float32))
            m = 0 if key == "7.5" else 256
            tiles = [("REAL lidar", real), ("GAME as drawn today", game), ("GAME's models on real 30 m ground", new[key])]
            sheet = Image.new("RGB", (3 * S + 40, S + 50), (24, 24, 24))
            dr = ImageDraw.Draw(sheet)
            for i, (lab, a) in enumerate(tiles):
                sheet.paste(Image.fromarray(hillshade(a[m:m + 512, m:m + 512], cell)), (10 + i * (S + 10), 40))
                dr.text((14 + i * (S + 10), 22), f"{name}  {lab}, {key} m, {512 * cell / 1000:.2f} km, 1 px = 1 cell", fill=(235, 235, 235))
            sheet.save(out_dir / f"parent30_{name}_{key}.jpg", quality=90)
        res[name] = r
    (out_dir / "parent30.json").write_text(json.dumps(res, indent=1))
    print("| place | level | over 30 deg: lidar / game today / on real 30 m (%) | over 45 deg (%) | over 60 deg (%) | relief under 8 cells RMS (m) | height difference from lidar RMS: today / on real 30 m (m) |")
    print("|---|---|---|---|---|---|---|")
    for name, r in res.items():
        for key in ("7.5", "1.875"):
            a, b, c = r[key]["real"], r[key]["game_as_drawn"], r[key]["on_real_30m"]
            f = lambda k: f"{a[k]} / {b[k]} / {c[k]}"
            h = r[key]["height_diff_rms_m"]
            print(f"| {name} | {key} m | {f('pct_over_30deg')} | {f('pct_over_45deg')} | {f('pct_over_60deg')} | {f('rms_under_8_cells_m')} | {h['game_as_drawn']} / {h['on_real_30m']} |")
    return res


# The family told to both model sets at each place: my reading of the real place's kind, written before the run.
TRUE_FAMILY = {"arches": "canyon", "dead_horse_point": "canyon", "crater_lake": "volcanic_highlands",
               "death_valley": "basin_and_range", "great_sand_dunes": "basin_and_range",
               "devils_postpile": "glacial", "yosemite": "glacial"}


COP240 = Path("/Users/krisalberic/Code/Pilgrim/build/td-train/cop240_global.tif")   # the source of the world's real 240 m store


def chain240(out_dir: Path) -> dict:
    """The stack as designed: the world's real 240 m ground is the only real input, the 30 m model draws 30 m from it
    (the streamer's default 30 m export, which is the v2-karst student, not v5), the 7.5 m and walking models draw the rest. Beside it: the same finer models fed
    Copernicus 30 m (from `bakeoff`), the game as drawn today (from `near`), and lidar. The 240 m ground is read here
    from the file the world's 240 m store was baked from, bilinear at cell centres (the bake averages 16 points a
    cell), with the piece's lift."""
    import sys
    import rasterio
    from PIL import Image, ImageDraw
    from scipy import ndimage
    sys.path.insert(0, str(ROOT))
    from stage_f import atlas_exam as AE
    from stage_f import hybrid_hydro as HH
    from stage_f.infinite_streamer import InfiniteTerrainStreamer
    t, origin = world_table()
    P = json.loads((ROOT / "build" / "atlas" / "m2" / "places.json").read_text())
    near_dir = ROOT / "build" / "atlas" / "m2" / "near"
    bake_dir = ROOT / "build" / "atlas" / "m2" / "bakeoff"
    NR = json.loads((near_dir / "near.json").read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    res, S, C = {}, 512, 9600.0                                   # C: the centre of 30 m tile (1, 1) in the streamer's metres
    with rasterio.open(COP240) as d:
        for name, rec in NR.items():
            if not isinstance(rec, dict) or "window_corner_world_m" not in rec or "skipped" in rec.get("7.5", {}):
                continue
            wx0, wz0 = rec["window_corner_world_m"]
            cx, cz = wx0 + 1920.0, wz0 + 1920.0
            X, Z = np.meshgrid(cx - C + (np.arange(80) + 0.5) * 240.0, cz - C + (np.arange(80) + 0.5) * 240.0)
            la, lo = latlon(t, origin, X, Z)
            col, row = ~d.transform * (lo.ravel(), la.ravel())
            r0, c0 = int(np.floor(row.min())) - 2, int(np.floor(col.min())) - 2
            win = rasterio.windows.Window(c0, r0, int(np.ceil(col.max())) + 3 - c0, int(np.ceil(row.max())) + 3 - r0)
            arr = d.read(1, window=win).astype(np.float64)
            h240 = ndimage.map_coordinates(arr, [row - 0.5 - r0, col - 0.5 - c0], order=1, mode="nearest").reshape(X.shape) + P[name]["lift_m"]
            fam = TRUE_FAMILY[name]
            src = AE.RealGround(np.zeros((8, 8)), fam)
            src.h240 = h240.astype(np.float32)
            st = InfiniteTerrainStreamer(earth_source=src, seed=42, mode_30m="unified_ane", g2_mode="ane", as_trained_inputs=True)
            tile30 = np.asarray(st._get_30_tile(1, 1), dtype=np.float64)       # 7.68 km about the window's centre
            _, acc = HH.pf_d8_acc_jit(np.ascontiguousarray(tile30))
            st.set_refined(30.0, tile30, 192 * 30.0, 192 * 30.0, log10_area_m2=np.log10(np.maximum(acc * 900.0, 900.0)))
            h7 = st.query_region(7.5, C - 1920.0, C - 1920.0, 512, 512).astype(np.float64)
            h2 = st.query_region(1.875, C - 960.0, C - 960.0, 1024, 1024).astype(np.float64)
            # the same 3.84 km at 30 m: lidar, Copernicus, the v5 30 m model from 240 m, the game's 30 m level
            real7 = np.load(near_dir / name / "real_7.5.npy").astype(np.float64)
            X3, Z3 = np.meshgrid(wx0 + (np.arange(128) + 0.5) * 30.0, wz0 + (np.arange(128) + 0.5) * 30.0)
            la3, lo3 = latlon(t, origin, X3, Z3)
            b4 = lambda a: a.reshape(128, 4, 128, 4).mean(axis=(1, 3))
            at30 = {"lidar": b4(real7), "copernicus_30m": copernicus(la3, lo3) + P[name]["lift_m"],
                    "v2_karst_30m_model_from_240m": tile30[64:192, 64:192], "game_today": b4(np.load(near_dir / name / "game_7.5.npy").astype(np.float64))}
            dif = lambda a, b: round(float(((a - a.mean()) - (b - b.mean())).std()), 1)
            r = {"family_told": fam, "30": {k: {**near_measures(v, 30.0), "height_diff_rms_m": dif(v, at30["lidar"]),
                                                "mean_minus_lidar_m": round(float(v.mean() - at30["lidar"].mean()), 1)} for k, v in at30.items()}}
            for key, cell, mine in (("7.5", 7.5, h7), ("1.875", 1.875, h2)):
                real = np.load(near_dir / name / f"real_{key}.npy").astype(np.float64)
                arms = (("v5_from_real_240m", mine), ("v5_on_copernicus_30m", np.load(bake_dir / f"{name}_v5_ours_{key}.npy").astype(np.float64)),
                        ("game_today", np.load(near_dir / name / f"game_{key}.npy").astype(np.float64)))
                hp = lambda a: (a - ndimage.gaussian_filter(a, 8.0))[16:-16, 16:-16].ravel()
                row_ = {"real": near_measures(real, cell)}
                for tag, a in arms:
                    row_[tag] = {**near_measures(a, cell), "height_diff_rms_m": dif(a, real),
                                 "corr_fine_relief": round(float(np.corrcoef(hp(real), hp(a))[0, 1]), 3)}
                np.save(out_dir / f"{name}_v5_from240_{key}.npy", mine.astype(np.float32))
                r[key] = row_
                m = 0 if key == "7.5" else 256
                sheet = Image.new("RGB", (2 * S + 30, 2 * (S + 30) + 20), (24, 24, 24))
                dr = ImageDraw.Draw(sheet)
                tiles = (("REAL lidar", real), ("real 240 m -> v2-karst 30 m model -> v5 finer models", mine),
                         ("v5 finer models on Copernicus 30 m", arms[1][1]), ("GAME as drawn today (v2 from 240 m)", arms[2][1]))
                for i, (lab, a) in enumerate(tiles):
                    x, y = 10 + (i % 2) * (S + 10), 30 + (i // 2) * (S + 30)
                    sheet.paste(Image.fromarray(hillshade(a[m:m + 512, m:m + 512], cell)), (x, y))
                    dr.text((x + 4, y - 16), f"{name}  {lab}, {key} m, {512 * cell / 1000:.2f} km, 1 px = 1 cell", fill=(235, 235, 235))
                sheet.save(out_dir / f"chain240_{name}_{key}.jpg", quality=90)
            res[name] = r
            (out_dir / "chain240.json").write_text(json.dumps(res, indent=1))
            print(name, "done", flush=True)
    print("| place | at 30 m, over 30 deg: lidar / Copernicus / v2-karst 30 m from 240 m / game (%) | height diff from lidar RMS: Copernicus / v2-karst from 240 / game (m) |")
    print("|---|---|---|")
    for name, r in res.items():
        a = r["30"]
        print(f"| {name} | {a['lidar']['pct_over_30deg']} / {a['copernicus_30m']['pct_over_30deg']} / {a['v2_karst_30m_model_from_240m']['pct_over_30deg']} / {a['game_today']['pct_over_30deg']} | "
              f"{a['copernicus_30m']['height_diff_rms_m']} / {a['v2_karst_30m_model_from_240m']['height_diff_rms_m']} / {a['game_today']['height_diff_rms_m']} |")
    print("| place | level | over 30 deg: lidar / v5 from 240 m / v5 on Copernicus 30 / game (%) | over 45 deg (%) | over 60 deg (%) | relief under 8 cells RMS (m) | height diff from lidar RMS (m) | fine relief corr with lidar |")
    print("|---|---|---|---|---|---|---|---|")
    for name, r in res.items():
        for key in ("7.5", "1.875"):
            q = r[key]; tags = ("v5_from_real_240m", "v5_on_copernicus_30m", "game_today")
            f = lambda k: " / ".join(str(q[x][k]) for x in ("real",) + tags)
            g = lambda k: " / ".join(str(q[x][k]) for x in tags)
            print(f"| {name} | {key} m | {f('pct_over_30deg')} | {f('pct_over_45deg')} | {f('pct_over_60deg')} | {f('rms_under_8_cells_m')} | {g('height_diff_rms_m')} | {g('corr_fine_relief')} |")
    return res


def bakeoff(out_dir: Path) -> dict:
    import sys
    from PIL import Image, ImageDraw
    from scipy import ndimage
    sys.path.insert(0, str(ROOT))
    from stage_f import atlas_exam as AE
    t, origin = world_table()
    P = json.loads((ROOT / "build" / "atlas" / "m2" / "places.json").read_text())
    near_dir = ROOT / "build" / "atlas" / "m2" / "near"
    NR = json.loads((near_dir / "near.json").read_text())
    out_dir.mkdir(parents=True, exist_ok=True)
    pil = Path("/Users/krisalberic/Code/Pilgrim/build/tdrt")
    rt = Runtime()
    fam7 = json.loads((pil / "lv75-v2-karst-models" / "level.json").read_text())["families"]
    famw = json.loads((pil / "lv-walk-v2-models" / "level.json").read_text())["families"]
    res, S = {}, 512
    for name, rec in NR.items():
        if not isinstance(rec, dict) or "window_corner_world_m" not in rec or "skipped" in rec.get("7.5", {}):
            continue
        wx0, wz0 = rec["window_corner_world_m"]
        N7, MC = 640, 16
        ex0, ez0 = wx0 - 480.0, wz0 - 480.0
        gx0, gz0 = ex0 - MC * 30.0, ez0 - MC * 30.0
        M30 = N7 // 4 + 2 * MC
        X, Z = np.meshgrid(gx0 + (np.arange(M30) + 0.5) * 30.0, gz0 + (np.arange(M30) + 0.5) * 30.0)
        la, lo = latlon(t, origin, X, Z)
        g30 = copernicus(la, lo) + P[name]["lift_m"]
        fam = TRUE_FAMILY[name]
        # Pilgrim's v2 models through Pilgrim's library, told the one family
        lab7 = np.zeros(len(fam7), np.float32); lab7[fam7.index(fam)] = 1.0
        labw = np.zeros(len(famw), np.float32); labw[famw.index(fam)] = 1.0
        _l, clim, _t = place_inputs(ex0 + 0.5 * N7 * 7.5, ez0 + 0.5 * N7 * 7.5, pil / "lv75-v2-karst-models" / "level.json")
        seen7, det7, _s = rt.wall(g30, MC * 4, N7, int(round(ez0 / 7.5)), int(round(ex0 / 7.5)), GAME_SEED ^ SEED_WALL, lab7, clim)
        g7 = seen7 + det7
        N2, M2 = 1152, 320
        c0 = (N7 - M2) // 2
        mx0, mz0 = ex0 + c0 * 7.5 + 16 * 7.5, ez0 + c0 * 7.5 + 16 * 7.5
        seen2, det2, _s = rt.walk(g7[c0:c0 + M2, c0:c0 + M2], 64, N2, 1.875, int(round(mz0 / 1.875)), int(round(mx0 / 1.875)),
                                  GAME_SEED ^ SEED_FINE, labw, clim)
        q = (N2 - 1024) // 2
        v2 = {"7.5": g7[64:576, 64:576], "1.875": (seen2 + det2)[q:q + 1024, q:q + 1024]}
        # this repository's v5 exports through its own streamer, same 30 m ground, same family
        real7 = np.load(near_dir / name / "real_7.5.npy").astype(np.float64)
        win = {"g30": g30, "real": real7, "family": fam}
        h7, s7 = AE.draw(win, "dropped")
        h2, _ = AE.draw(win, "dropped", walk_cells=1024)
        v5 = {"7.5": h7, "1.875": h2}
        r = {"family_told": fam}
        for key, cell in (("7.5", 7.5), ("1.875", 1.875)):
            real = np.load(near_dir / name / f"real_{key}.npy").astype(np.float64)
            hp = lambda a: (a - ndimage.gaussian_filter(a, 8.0))[16:-16, 16:-16].ravel()
            row = {"real": near_measures(real, cell)}
            for tag, a in (("v2_pilgrim", v2[key]), ("v5_ours", v5[key])):
                row[tag] = {**near_measures(a, cell),
                            "height_diff_rms_m": round(float(((a - a.mean()) - (real - real.mean())).std()), 1),
                            "corr_fine_relief": round(float(np.corrcoef(hp(real), hp(a))[0, 1]), 3)}
                np.save(out_dir / f"{name}_{tag}_{key}.npy", a.astype(np.float32))
            r[key] = row
            m = 0 if key == "7.5" else 256
            sheet = Image.new("RGB", (3 * S + 40, S + 50), (24, 24, 24))
            dr = ImageDraw.Draw(sheet)
            for i, (lab, a) in enumerate((("REAL lidar", real), ("Pilgrim's v2 models on real 30 m", v2[key]), ("our v5 exports on real 30 m", v5[key]))):
                sheet.paste(Image.fromarray(hillshade(a[m:m + 512, m:m + 512], cell)), (10 + i * (S + 10), 40))
                dr.text((14 + i * (S + 10), 22), f"{name}  {lab}, {key} m, {512 * cell / 1000:.2f} km, 1 px = 1 cell", fill=(235, 235, 235))
            sheet.save(out_dir / f"bakeoff_{name}_{key}.jpg", quality=90)
        res[name] = r
        (out_dir / "bakeoff.json").write_text(json.dumps(res, indent=1))
        print(name, "done", flush=True)
    print("| place (family told) | level | over 30 deg: lidar / v2 / v5 (%) | over 45 deg (%) | over 60 deg (%) | relief under 8 cells RMS (m) | height diff from lidar RMS v2 / v5 (m) | fine relief correlation with lidar v2 / v5 |")
    print("|---|---|---|---|---|---|---|---|")
    for name, r in res.items():
        for key in ("7.5", "1.875"):
            a, b, c = r[key]["real"], r[key]["v2_pilgrim"], r[key]["v5_ours"]
            f = lambda k: f"{a[k]} / {b[k]} / {c[k]}"
            print(f"| {name} ({r['family_told']}) | {key} m | {f('pct_over_30deg')} | {f('pct_over_45deg')} | {f('pct_over_60deg')} | {f('rms_under_8_cells_m')} | "
                  f"{b['height_diff_rms_m']} / {c['height_diff_rms_m']} | {b['corr_fine_relief']} / {c['corr_fine_relief']} |")
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["places", "level30", "near", "water", "karst", "parent30", "bakeoff", "chain240"])
    ap.add_argument("--out")
    ap.add_argument("--out-dir")
    args = ap.parse_args()
    if args.what == "places":
        places(Path(args.out) if args.out else ROOT / "build" / "atlas" / "m2" / "places.json")
    elif args.what in ("near", "water", "karst", "parent30", "bakeoff", "chain240"):
        {"near": near, "water": water, "karst": karst, "parent30": parent30, "bakeoff": bakeoff, "chain240": chain240}[args.what](
            Path(args.out_dir) if args.out_dir else ROOT / "build" / "atlas" / "m2" / args.what)
    else:
        level30(Path(args.out_dir) if args.out_dir else ROOT / "build" / "atlas" / "m2" / "level30")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
