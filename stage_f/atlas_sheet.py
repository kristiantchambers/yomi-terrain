"""Framed clay views of the world (docs/atlas_contract.md, rules R1 and R6).

A view (camera and sun) comes from stage_f/atlas_frame.frame_views. This module gathers the ground that view can
see, at the cell size each distance needs, and renders it with stage_f/pure_renderer. Atlas panels that show the
world as it is use this path, and so do the comparison sheets.

Sampling. Ring k has cells of RINGS_WORLD[k] metres and reaches out to the distance at which one of its cells
spans one pixel, so every quad on screen is between one and two pixels wide. The 0.47 m level is shown averaged
to 0.94 m, the 1.875 m level also feeds the 3.75 m ring, and the 7.5 m level the 15 m ring; averaging is the
only resampling. No level is ever upsampled. Ground beyond the reach of the 30 m ring (22.4 km) is not shown.

Shadows from ground outside the frame come from one 30 m grid, SHADOW_HALF_CELLS cells either side of the camera.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from stage_f import pure_renderer as PR
from stage_f.atlas_frame import FRAME_CELL_M, LENS_MM, SENSOR_MM, frame_views, one_pixel_distance_m

# (cell of the ring, cell of the cascade level it is taken from)
RINGS_WORLD = ((0.9375, 0.46875), (1.875, 1.875), (3.75, 1.875), (7.5, 7.5), (15.0, 7.5), (30.0, 30.0))
SHADOW_CELL_M = 30.0
SHADOW_HALF_CELLS = 256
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
    n = 2 * SHADOW_HALF_CELLS
    hs, sx, sy = uw.query_centered(SHADOW_CELL_M, view["cam_loc"][0], view["cam_loc"][1], n, n)
    return rings, {"dx": SHADOW_CELL_M, "H": np.asarray(hs, dtype=np.float64), "ox": sx, "oy": sy}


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


def render_view(rings: list[dict], caster: dict, view: dict, out_png: Path, work_dir: Path) -> float:
    """Render one view. Returns the render time in seconds."""
    job = PR.build_clipmap_job(
        rings, out_png, work_dir,
        cam_loc=view["cam_loc"], look_at=view["look_at"], lens_mm=view["lens_mm"],
        resolution=tuple(view["resolution"]), samples=SAMPLES,
        sun_az_deg=view["sun_az_deg"], sun_el_deg=view["sun_el_deg"], shadow_caster=caster,
    )
    audit_job(job)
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
