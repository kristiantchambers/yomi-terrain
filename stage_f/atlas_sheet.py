"""Framed clay views and comparison sheets (docs/atlas_contract.md, rules R1 and R6).

A view (camera and sun) comes from stage_f/atlas_frame.frame_views. This module gathers the ground that view can
see, at the cell size each distance needs, and renders it with stage_f/pure_renderer. Atlas panels that show the
world as it is use this path. A comparison sheet runs the same path on real ground and on the world.

Sampling. Ring k reaches out to the distance at which one of its cells spans one pixel, so every quad on screen
is between one and two pixels wide. For the world the rings have cells of 0.94, 1.875, 3.75, 7.5, 15 and 30 m:
the 0.47 m level is shown averaged to 0.94 m, the 1.875 m level also feeds the 3.75 m ring, and the 7.5 m level
the 15 m ring. For real ground the rings have cells of 1, 2, 4, 8, 16 and 32 m: block means of the 1 m lidar
tile where it exists, and the 3DEP 10 m product beyond it. Averaging is the only resampling of fine data, and
no level is ever upsampled to stand in for a finer one. Ground beyond the reach of the coarsest ring is not shown.

Shadows from ground outside the frame come from one grid of 60 m cells (64 m for real ground), 7.68 km either
side of the camera. It is that coarse because the Blender script refuses a job of more than 1.8 M quads and the
visible rings need about 1.7 M of them. A shadow that enters the frame from outside is therefore placed to
within about 60 m, on real and synthetic ground alike.

Usage:
    python stage_f/atlas_sheet.py baseline2a    # real Dead Horse Point against the world at the 2A pin
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stage_f import pure_renderer as PR
from stage_f.atlas_frame import FRAME_CELL_M, PINS, SENSOR_MM, frame_views, one_pixel_distance_m
from stage_f.yomi_prime_map import hillshade_nw315

# (cell of the ring, cell of the cascade level it is taken from)
RINGS_WORLD = ((0.9375, 0.46875), (1.875, 1.875), (3.75, 1.875), (7.5, 7.5), (15.0, 7.5), (30.0, 30.0))
RINGS_REAL = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
SHADOW_CELL_M = 60.0
SHADOW_CELL_REAL_M = 64.0
SHADOW_HALF_M = 7680.0
FRAME_FIELD_CELLS = 334  # 334 cells of 30 m: the 10 km square of the framing rule
BACK_CELLS = 32
EDGE_CELLS = 8
MAX_LATERAL = 1.3
SAMPLES = 64


def block_mean(h: np.ndarray, k: int) -> np.ndarray:
    n0, n1 = (h.shape[0] // k) * k, (h.shape[1] // k) * k
    return h[:n0, :n1].reshape(n0 // k, k, n1 // k, k).mean(axis=(1, 3))


def lateral_ratio(view: dict) -> float:
    """Widest sideways reach of the frame per metre of forward ground distance, over the four frame corners."""
    cam = np.asarray(view["cam_loc"], dtype=np.float64)
    fwd = np.asarray(view["look_at"], dtype=np.float64) - cam
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    tan_h = 0.5 * SENSOR_MM / view["lens_mm"] * (1.0 + PR.FRAME_PAD)  # render: half-width of the padded frame
    tan_v = tan_h * view["resolution"][1] / view["resolution"][0]
    flat = np.array([fwd[0], fwd[1], 0.0])
    flat /= np.linalg.norm(flat)
    worst = 0.0
    for b in (-1.0, 1.0):
        ray = fwd + tan_h * right + b * tan_v * up
        ahead = float(ray @ flat)
        if ahead > 1e-3:
            worst = max(worst, abs(float(ray @ right)) / ahead)
    return min(worst, MAX_LATERAL)


def view_window(view: dict, cell_m: float, bounds: tuple[float, float, float, float] | None = None) -> tuple[float, float, int, int]:
    """Lower-left corner and size in cells of the grid that holds what the view sees at this cell size."""
    az = math.radians(view["view_az_deg"])
    fx, fy = round(math.sin(az)), round(math.cos(az))  # render: unit step of a cardinal view direction
    reach = one_pixel_distance_m(cell_m)
    side = reach * lateral_ratio(view) + EDGE_CELLS * cell_m
    cx, cy = view["cam_loc"][0], view["cam_loc"][1]
    back, ahead = -BACK_CELLS * cell_m, reach + EDGE_CELLS * cell_m
    xs = [cx + back * fx - side * fy, cx + ahead * fx + side * fy, cx + back * fx + side * fy, cx + ahead * fx - side * fy]
    ys = [cy + back * fy - side * fx, cy + ahead * fy + side * fx, cy + back * fy + side * fx, cy + ahead * fy - side * fx]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    if bounds is not None:
        x0, y0, x1, y1 = max(x0, bounds[0]), max(y0, bounds[1]), min(x1, bounds[2]), min(y1, bounds[3])
    snap = 2.0 * cell_m
    x0, y0 = math.ceil(x0 / snap) * snap, math.ceil(y0 / snap) * snap
    nx, ny = int((x1 - x0) // snap) * 2, int((y1 - y0) // snap) * 2
    return x0, y0, nx, ny


def world_frame_field(uw, pin: tuple[float, float]) -> tuple[np.ndarray, float, float, float]:
    """The 10 km square of world around a pin at 30 m cells, the input of the framing rule."""
    h, ox, oy = uw.query_centered(FRAME_CELL_M, pin[0], pin[1], FRAME_FIELD_CELLS, FRAME_FIELD_CELLS)
    return np.asarray(h, dtype=np.float64), FRAME_CELL_M, ox, oy


def world_view_levels(uw, view: dict, bounds: tuple[float, float, float, float]) -> tuple[list[dict], dict]:
    """Rings and shadow grid for one view, read from the world's cascade with no change to any height."""
    rings = []
    for cell, native in RINGS_WORLD:
        x0, y0, nx, ny = view_window(view, cell, bounds)
        k = int(round(cell / native))
        h = np.asarray(uw.query_height(native, x0, y0, nx * k, ny * k), dtype=np.float64)
        rings.append({"dx": cell, "H": block_mean(h, k) if k > 1 else h, "ox": x0, "oy": y0})
    n = int(round(2.0 * SHADOW_HALF_M / SHADOW_CELL_M))
    h30, x30, y30 = uw.query_centered(FRAME_CELL_M, view["cam_loc"][0], view["cam_loc"][1], 2 * n, 2 * n)
    sx, sy = math.ceil(x30 / SHADOW_CELL_M) * SHADOW_CELL_M, math.ceil(y30 / SHADOW_CELL_M) * SHADOW_CELL_M
    i0, j0 = int(round((sx - x30) / FRAME_CELL_M)), int(round((sy - y30) / FRAME_CELL_M))
    return rings, {"dx": SHADOW_CELL_M, "H": block_mean(np.asarray(h30, dtype=np.float64)[j0:, i0:], 2), "ox": sx, "oy": sy}


def audit_job(job: dict) -> None:
    """Rule R1: the job holds ground in one clay material, one sun and the sky. Nothing else."""
    extras = [k for k in ("planes", "water_ribbons", "meshes", "haze", "heightfield") if k in job]
    if extras:
        raise ValueError(f"job holds more than clay ground: {extras}")
    for hf in job["heightfields"]:
        if hf["material"] != "pure_clay" or hf.get("displace"):
            raise ValueError(f"heightfield {hf['name']} is not plain clay")
    if len(job["lights"]) != 1 or job["lights"][0]["type"] != "SUN":
        raise ValueError("job must hold exactly one sun")


def count_quads(job: dict) -> int:
    """Quads the Blender script will build for a job, by its own region, hole and frame tests.

    Run before Blender is started, so that a job over the limit is refused here. A Blender process that exits on
    its own quad guard has been followed by two aborts of the next Blender start (2 Dec 2026, in the loading of
    its Metal shader archive).
    """
    total = 0
    for spec in job["heightfields"]:
        h = np.load(spec["npz"])["H"]
        dx = spec["dx"]
        ox, oy = spec["origin"]
        x0, y0, x1, y1 = spec["region"]
        c0, c1 = max(int((x0 - ox) / dx), 0), min(int(math.ceil((x1 - ox) / dx)), h.shape[1])
        r0, r1 = max(int((y0 - oy) / dx), 0), min(int(math.ceil((y1 - oy) / dx)), h.shape[0])
        sub = h[r0:r1, c0:c1].astype(np.float64)
        ny, nx = sub.shape
        x = ox + (np.arange(c0, c0 + nx) + 0.5) * dx
        y = oy + (np.arange(r0, r0 + ny) + 0.5) * dx
        qx = np.broadcast_to(0.5 * (x[:-1] + x[1:])[None, :], (ny - 1, nx - 1))
        qy = np.broadcast_to(0.5 * (y[:-1] + y[1:])[:, None], (ny - 1, nx - 1))
        qz = 0.25 * (sub[:-1, :-1] + sub[1:, :-1] + sub[:-1, 1:] + sub[1:, 1:])
        keep = np.ones(qz.shape, dtype=bool)
        if "hole" in spec:
            hx0, hy0, hx1, hy1 = spec["hole"]
            keep &= ~((qx > hx0) & (qx < hx1) & (qy > hy0) & (qy < hy1))
        fc = spec["frustum_clip"]
        cam = np.asarray(fc["cam_loc"], dtype=np.float64)
        fwd = np.asarray(fc["look_at"], dtype=np.float64) - cam
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        half_x = 0.5 * SENSOR_MM / fc["lens"] * (1.0 + fc["frame_pad"])  # render: half-width of the padded frame
        half_y = half_x * fc["res"][1] / fc["res"][0]
        rel = np.stack([qx - cam[0], qy - cam[1], qz - cam[2]], -1)
        depth = rel @ fwd
        safe = np.maximum(depth, 1e-6)
        in_frame = (depth > 0.0) & (np.abs(rel @ right) <= half_x * safe) & (np.abs(rel @ up) <= half_y * safe)
        keep &= ~in_frame if fc.get("invert_cone") else in_frame
        total += int(keep.sum())
    return total


def render_view(rings: list[dict], caster: dict, view: dict, out_png: Path, work_dir: Path) -> float:
    """Render one view. Returns the render time in seconds."""
    job = PR.build_clipmap_job(
        rings, out_png, work_dir,
        cam_loc=view["cam_loc"], look_at=view["look_at"], lens_mm=view["lens_mm"],
        resolution=tuple(view["resolution"]), samples=SAMPLES,
        sun_az_deg=view["sun_az_deg"], sun_el_deg=view["sun_el_deg"], shadow_caster=caster,
    )
    audit_job(job)
    quads = count_quads(job)
    if quads > job["max_heightfield_quads"]:
        raise ValueError(f"job needs {quads} quads, over the limit of {job['max_heightfield_quads']}; Blender not started")
    return PR.render_job_sequential(job, work_dir / "job.json")


def render_world_views(uw, pin: tuple[float, float], out_dir: Path, name: str, n_views: int = 1) -> list[tuple[dict, Path]]:
    """Frame the world at a pin by the rule and render each view. The world is shown as the cascade gives it."""
    rows, cols = uw.world.h960.shape
    bounds = (0.0, 0.0, cols * float(uw.world.dx_m), rows * float(uw.world.dx_m))
    h, dx, ox, oy = world_frame_field(uw, pin)
    out = []
    for i, view in enumerate(frame_views(h, dx, ox, oy, n_views=n_views)):
        rings, caster = world_view_levels(uw, view, bounds)
        png = out_dir / f"{name}_view{i + 1}.png"
        render_view(rings, caster, view, png, out_dir / f"work_{name}_view{i + 1}")
        out.append((view, png))
    return out


# ---------------------------------------------------------------------------------------------------------------
# Real ground

REAL_2A = {
    "name": "Dead Horse Point, Utah (USGS 3DEP)",
    "tif_1m": ROOT / "build/test_3dep_1m/dead_horse_point/USGS_1M_12_x60y426_UT_WestEast_B22.tif",
    "tif_10m": ROOT / "build/test_3dep/USGS_13_n39w110.tif",
    "origin_utm": (600000.0, 4250000.0),  # local (0, 0); EPSG:26912
    "epsg": 26912,
}


class RealGround:
    """A 1 m lidar tile and the 10 m product around it, read onto grids in the tile's local metres."""

    def __init__(self, spec: dict):
        import rasterio

        self.spec = spec
        with rasterio.open(spec["tif_1m"]) as ds:
            if abs(ds.res[0] - 1.0) > 1e-6 or ds.crs.to_epsg() != spec["epsg"]:
                raise ValueError("expected a 1 m tile in the stated projection")
            c0 = int(round(spec["origin_utm"][0] - ds.bounds.left))
            r0 = int(round(ds.bounds.top - spec["origin_utm"][1])) - 10000
            raw = ds.read(1)[r0:r0 + 10000, c0:c0 + 10000]
            if ds.nodata is not None and (raw == ds.nodata).any():
                raise ValueError("the 1 m tile holds empty cells")
        self.h1 = np.ascontiguousarray(raw[::-1])  # row 0 = south
        self.side = 10000.0

    def _tile_block(self, cell: float, x0: float, y0: float, nx: int, ny: int) -> tuple[np.ndarray, slice, slice]:
        """Block means of the tile for the cells of a grid that lie wholly inside it."""
        k = int(round(cell))
        i0, i1 = max(0, math.ceil(-x0 / cell)), min(nx, math.floor((self.side - x0) / cell))
        j0, j1 = max(0, math.ceil(-y0 / cell)), min(ny, math.floor((self.side - y0) / cell))
        if i1 <= i0 or j1 <= j0:
            return np.zeros((0, 0)), slice(0, 0), slice(0, 0)
        c0, r0 = int(round(x0 + i0 * cell)), int(round(y0 + j0 * cell))
        sub = self.h1[r0:r0 + (j1 - j0) * k, c0:c0 + (i1 - i0) * k].astype(np.float64)
        return block_mean(sub, k) if k > 1 else sub, slice(j0, j1), slice(i0, i1)

    def _product(self, cell: float, x0: float, y0: float, nx: int, ny: int) -> np.ndarray:
        """The 10 m product on a local grid: bilinear below 12 m cells, area mean above."""
        import rasterio
        from rasterio.transform import from_origin
        from rasterio.warp import Resampling, reproject

        ex, ny0 = self.spec["origin_utm"]
        dst = np.full((ny, nx), np.nan, dtype=np.float64)
        with rasterio.open(self.spec["tif_10m"]) as ds:
            scale = float(ds.scales[0]) if ds.scales and ds.scales[0] else 1.0
            reproject(
                source=rasterio.band(ds, 1), destination=dst,
                dst_transform=from_origin(ex + x0, ny0 + y0 + ny * cell, cell, cell),
                dst_crs=f"EPSG:{self.spec['epsg']}", dst_nodata=np.nan,
                resampling=Resampling.bilinear if cell < 12.0 else Resampling.average, num_threads=6,
            )
        if not np.isfinite(dst).all():
            raise ValueError("the 10 m product does not cover this grid")
        return dst[::-1] * scale  # row 0 = south

    def grid(self, cell: float, x0: float, y0: float, nx: int, ny: int) -> np.ndarray:
        block, rows, cols = self._tile_block(cell, x0, y0, nx, ny)
        if block.shape == (ny, nx):
            return block
        out = self._product(cell, x0, y0, nx, ny)
        if block.size:
            out[rows, cols] = block
        return out

    def frame_field(self) -> tuple[np.ndarray, float, float, float]:
        return block_mean(self.h1.astype(np.float64), int(FRAME_CELL_M)), FRAME_CELL_M, 0.0, 0.0

    def view_levels(self, view: dict) -> tuple[list[dict], dict]:
        rings = []
        tile = (0.0, 0.0, self.side, self.side)
        for cell in RINGS_REAL:
            # Rings finer than the 10 m product come from the lidar tile alone and stop at its edge.
            x0, y0, nx, ny = view_window(view, cell, tile if cell < 8.0 else None)
            rings.append({"dx": cell, "H": self.grid(cell, x0, y0, nx, ny), "ox": x0, "oy": y0})
        c = SHADOW_CELL_REAL_M
        n = int(round(2.0 * SHADOW_HALF_M / c))
        sx = math.floor((view["cam_loc"][0] - SHADOW_HALF_M) / c) * c
        sy = math.floor((view["cam_loc"][1] - SHADOW_HALF_M) / c) * c
        return rings, {"dx": c, "H": self.grid(c, sx, sy, n, n), "ox": sx, "oy": sy}


# ---------------------------------------------------------------------------------------------------------------
# Sheets

def save_jpeg(png: Path, limit_bytes: int = 1_900_000) -> Path:
    """Write a JPEG beside a PNG, lowering quality until it is under the limit."""
    im = Image.open(png).convert("RGB")
    jpg = png.with_suffix(".jpg")
    for q in (93, 90, 86, 82, 76, 70):
        im.save(jpg, format="JPEG", quality=q, optimize=True)
        if jpg.stat().st_size < limit_bytes:
            return jpg
    raise ValueError(f"{jpg} is over {limit_bytes} bytes at quality 70")


def quad_total(work_dir: Path) -> int:
    for line in (work_dir / "blender.log").read_text().splitlines():
        if line.startswith("heightfield quads:"):
            return int(line.split(":")[1])
    return -1


def hillshade_pair(real: np.ndarray, world: np.ndarray, cell_real: float, cell_world: float, repeat: int, out_png: Path, title: str) -> Path:
    """Two top-down hillshades side by side, light from the north-west, each cell drawn as repeat x repeat pixels."""
    tiles = []
    for h, cell in ((real, cell_real), (world, cell_world)):
        shade = (255.0 * hillshade_nw315(h, dx=cell)).astype(np.uint8)[::-1]  # north up
        tiles.append(Image.fromarray(np.repeat(np.repeat(shade, repeat, axis=0), repeat, axis=1)))
    w, hgt = max(t.size[0] for t in tiles), max(t.size[1] for t in tiles)
    pad, head = 10, 44
    canvas = Image.new("RGB", (2 * w + 3 * pad, hgt + head + pad), (18, 20, 24))
    from PIL import ImageDraw
    from stage_f.yomi_prime_map import load_font
    draw = ImageDraw.Draw(canvas)
    draw.text((pad, 6), title, fill=(235, 238, 244), font=load_font(16))
    for i, (t, cap) in enumerate(zip(tiles, (f"real, {cell_real:g} m cells", f"world, {cell_world:g} m cells"))):
        x = pad + i * (w + pad)
        draw.text((x, 26), cap, fill=(205, 210, 218), font=load_font(13))
        canvas.paste(t, (x, head))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    return out_png


def level_numbers(h: np.ndarray, cell: float) -> dict:
    gy, gx = np.gradient(h.astype(np.float64), cell)
    s = np.degrees(np.arctan(np.hypot(gx, gy)))[1:-1, 1:-1]  # numeric: slope angle of the height grid
    return {"relief_m": float(h.max() - h.min()), "median_slope_deg": float(np.median(s)),
            "pct_over_25": float(100.0 * (s >= 25.0).mean()), "pct_over_40": float(100.0 * (s >= 40.0).mean()),
            "pct_under_5": float(100.0 * (s < 5.0).mean())}


def baseline_2a(out_dir: Path) -> None:
    """Step 0.7: real Dead Horse Point against the unmodified world at the 2A pin. Two views each, one rule."""
    from stage_f.unified_world import UnifiedWorld

    out_dir.mkdir(parents=True, exist_ok=True)
    log: dict = {"renders": []}
    real = RealGround(REAL_2A)
    panels: list[tuple[str, Path]] = []
    hr, dxr, oxr, oyr = real.frame_field()
    real_views = frame_views(hr, dxr, oxr, oyr, n_views=2)
    real_pngs = []
    for i, view in enumerate(real_views):
        rings, caster = real.view_levels(view)
        png, work = out_dir / f"real_view{i + 1}.png", out_dir / f"work_real_view{i + 1}"
        sec = render_view(rings, caster, view, png, work)
        log["renders"].append({"what": f"real view {i + 1}", "view": view, "seconds": round(sec, 1), "quads": quad_total(work)})
        real_pngs.append(png)
        print(f"real view {i + 1}: {sec:.1f} s, {quad_total(work)} quads", flush=True)

    with UnifiedWorld.from_preset("yomi_prime", size=160, seed=42, mode_30m="unified_ane", g2_mode="ane") as uw:
        rows, cols = uw.world.h960.shape
        bounds = (0.0, 0.0, cols * float(uw.world.dx_m), rows * float(uw.world.dx_m))
        hw, dxw, oxw, oyw = world_frame_field(uw, PINS["2A"])
        world_views = frame_views(hw, dxw, oxw, oyw, n_views=2)
        world_pngs = []
        for i, view in enumerate(world_views):
            t0 = time.perf_counter()
            rings, caster = world_view_levels(uw, view, bounds)
            read_s = time.perf_counter() - t0
            png, work = out_dir / f"world_view{i + 1}.png", out_dir / f"work_world_view{i + 1}"
            sec = render_view(rings, caster, view, png, work)
            log["renders"].append({"what": f"world view {i + 1}", "view": view, "seconds": round(sec, 1),
                                   "read_seconds": round(read_s, 1), "quads": quad_total(work)})
            world_pngs.append(png)
            print(f"world view {i + 1}: read {read_s:.1f} s, render {sec:.1f} s, {quad_total(work)} quads", flush=True)

        # Level ladder: the same 10 km square top-down at 30 m and 7.5 m cells, and 30.72 km at 240 m cells.
        n75 = int(round(10000.0 / 7.5))
        w75, _, _ = uw.query_centered(7.5, PINS["2A"][0], PINS["2A"][1], n75, n75)
        w240, _, _ = uw.query_centered(240.0, PINS["2A"][0], PINS["2A"][1], 128, 128)
    r30 = hr
    r8 = block_mean(real.h1.astype(np.float64), 8)
    r240 = real.grid(240.0, 5040.0 - 64 * 240.0, 5040.0 - 64 * 240.0, 128, 128)
    ladder = [
        ("240", r240, np.asarray(w240, dtype=np.float64), 240.0, 240.0, 6, "30.7 km square, each cell drawn 6 x 6 pixels"),
        ("30", r30, hw, 30.0, 30.0, 3, "10 km square, each cell drawn 3 x 3 pixels"),
        ("7p5", r8, np.asarray(w75, dtype=np.float64), 8.0, 7.5, 1, "10 km square, one cell per pixel"),
    ]
    log["ladder"] = {}
    ladder_pngs = []
    for name, hr_l, hw_l, cr, cw, rep, note in ladder:
        png = hillshade_pair(hr_l, hw_l, cr, cw, rep, out_dir / f"ladder_{name}m.png",
                             f"Top-down hillshade, light from the north-west. {note}.")
        ladder_pngs.append(png)
        log["ladder"][name] = {"real": level_numbers(hr_l, cr), "world": level_numbers(hw_l, cw)}

    for i in range(2):
        panels.append((f"Real ground: Dead Horse Point, Utah (USGS 3DEP). View {i + 1}, looking {real_views[i]['view']}.", real_pngs[i]))
        panels.append((f"Yomi Prime world at the 2A pin, as the cascade gives it. View {i + 1}, looking {world_views[i]['view']}.", world_pngs[i]))
    sheet = out_dir / "baseline_2a_sheet.png"
    PR.stitch_side_by_side(panels, sheet, "2A baseline. Same framing rule, same render job, plain clay. Left: real. Right: synthetic.")
    (out_dir / "baseline_2a_log.json").write_text(json.dumps(log, indent=1))
    for png in [sheet, *ladder_pngs]:
        print("wrote", save_jpeg(png), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("cmd", choices=["baseline2a"])
    ap.add_argument("--out-dir", default=str(ROOT / "build/atlas/baseline_2a"))
    args = ap.parse_args()
    baseline_2a(Path(args.out_dir))
    return 0


if __name__ == "__main__":
    sys.exit(main())
