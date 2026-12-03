"""Pins and the framing function for atlas comparison sheets (docs/atlas_contract.md, rules R3 and R6).

One function takes a height field and returns cameras and suns. It is run on the real 1 m tile and on the panel.
Neither camera is placed by hand.

The rule, in order:

1. The field is a square of FINE_BOX_M (the side of one 3DEP 1 m tile), averaged to 30 m cells.
2. Local relief at a cell is the highest minus the lowest ground within RELIEF_RADIUS_M.
3. The view direction at a cell is the compass direction (N, E, S or W) closest to downhill on the surface
   averaged over the same radius, so the camera stands on the high side and looks toward the low side.
4. The camera stands SUBJECT_DIST_M back from the subject and looks at the subject's ground.
5. A subject is allowed only if the view's ground out to FINE_REACH_M lies inside the square. Beyond that
   distance 10 m data is fine enough (two pixels per cell or less), so both terrains can be shown at the same
   sampling.
6. View 1 takes the allowed subject with the greatest local relief. View 2 takes the greatest that is at least
   SECOND_VIEW_MIN_M away from the first.
7. The camera rises in 10 m steps from 100 m above its ground until no visible ground is nearer than
   NEAR_MIN_M, the distance at which a 1 m cell spans two pixels.
8. The sun stands SUN_REL_AZ_DEG from the view direction at SUN_EL_DEG.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage

# World coordinates in metres of each panel's pin in the yomi_prime world (seed 42, 153.6 km).
# Values are the ones found in stage_f/yomi_prime_atlas.py at the handover. They change only with the owner's
# approval. For 2A the pin is the centre of the plateau window; the viewpoint comes from frame_views().
PINS: dict[str, tuple[float, float]] = {
    "1A": (101280.0, 58080.0),
    "2A": (104600.0, 127000.0),
    "3A": (34080.0, 114720.0),
    "3A_flank": (27255.0, 114615.0),
    "4A": (61920.0, 64800.0),
    "4B": (54345.0, 56775.0),
    "5A": (149160.0, 125880.0),
    "5B": (59388.9, 58325.4),
}

FINE_BOX_M = 10000.0
FRAME_CELL_M = 30.0
RELIEF_RADIUS_M = 1500.0
SUBJECT_DIST_M = 1500.0
SECOND_VIEW_MIN_M = 2000.0
LENS_MM = 28.0
SENSOR_MM = 36.0
RESOLUTION = (960, 680)
FOV_PAD = 1.18
NEAR_MIN_M = 350.0
SUN_REL_AZ_DEG = -80.0
SUN_EL_DEG = 26.0

CARDINALS = (("N", 0.0, 1.0, 0.0), ("E", 1.0, 0.0, 90.0), ("S", 0.0, -1.0, 180.0), ("W", -1.0, 0.0, 270.0))


def one_pixel_distance_m(cell_m: float) -> float:
    """Distance at which a cell of this size spans one pixel of the frame."""
    return cell_m * LENS_MM * RESOLUTION[0] / SENSOR_MM


FINE_REACH_M = 0.5 * one_pixel_distance_m(10.0)


def _to_frame_cells(h: np.ndarray, dx: float) -> np.ndarray:
    k = int(round(FRAME_CELL_M / dx))
    if k < 1 or abs(k * dx - FRAME_CELL_M) > 1e-6:
        raise ValueError(f"cell size {dx} m does not divide {FRAME_CELL_M} m")
    n0, n1 = (h.shape[0] // k) * k, (h.shape[1] // k) * k
    return h[:n0, :n1].reshape(n0 // k, k, n1 // k, k).mean(axis=(1, 3))


def _nearest_visible_ground_m(h: np.ndarray, cam: np.ndarray, look: np.ndarray) -> float:
    """Shortest distance from the camera to ground seen in the frame, by marching a grid of frame rays."""
    fwd = look - cam
    fwd /= np.linalg.norm(fwd)
    right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    tan_h = 0.5 * SENSOR_MM / LENS_MM  # render: half-width of the frame at unit distance
    tan_v = tan_h * RESOLUTION[1] / RESOLUTION[0]
    a, b = np.meshgrid(np.linspace(-1.0, 1.0, 13), np.linspace(-1.0, 1.0, 9))
    dirs = fwd[None, :] + (a.ravel() * tan_h)[:, None] * right[None, :] + (b.ravel() * tan_v)[:, None] * up[None, :]
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    nearest = math.inf
    ny, nx = h.shape
    for t in np.arange(5.0, NEAR_MIN_M + 55.0, 5.0):
        p = cam[None, :] + t * dirs
        i = np.floor(p[:, 0] / FRAME_CELL_M).astype(int)
        j = np.floor(p[:, 1] / FRAME_CELL_M).astype(int)
        ok = (i >= 0) & (i < nx) & (j >= 0) & (j < ny)
        hit = ok.copy()
        hit[ok] = p[ok, 2] <= h[j[ok], i[ok]]
        if hit.any():
            nearest = float(t)
            break
    return nearest


def frame_views(h: np.ndarray, dx: float, ox: float, oy: float, n_views: int = 2) -> list[dict]:
    """Cameras and suns for a square height field (row 0 = south) with lower-left corner (ox, oy)."""
    side = min(h.shape) * dx
    if abs(side - FINE_BOX_M) > 2.0 * FRAME_CELL_M:
        raise ValueError(f"field side is {side:.0f} m, the rule is defined for {FINE_BOX_M:.0f} m")
    g = _to_frame_cells(np.asarray(h, dtype=np.float64), dx)
    ny, nx = g.shape
    r = int(round(RELIEF_RADIUS_M / FRAME_CELL_M))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disk = (xx * xx + yy * yy) <= r * r
    relief = ndimage.maximum_filter(g, footprint=disk, mode="nearest") - ndimage.minimum_filter(g, footprint=disk, mode="nearest")
    # numeric: regional mean surface, used only to tell the high side from the low side
    regional = ndimage.uniform_filter(g, size=2 * r + 1, mode="nearest")
    gy, gx = np.gradient(regional, FRAME_CELL_M)

    half = math.atan(0.5 * SENSOR_MM / LENS_MM) * FOV_PAD  # render: padded half field of view
    lateral = FINE_REACH_M * math.tan(half)  # render: half-width of the view at the fine-data reach
    box = (nx * FRAME_CELL_M, ny * FRAME_CELL_M)
    margin = 2.0 * FRAME_CELL_M

    def inside(x: float, y: float) -> bool:
        return margin <= x <= box[0] - margin and margin <= y <= box[1] - margin

    views: list[dict] = []
    order = np.argsort(relief, axis=None)[::-1]
    for flat in order:
        j, i = divmod(int(flat), nx)
        sx, sy = (i + 0.5) * FRAME_CELL_M, (j + 0.5) * FRAME_CELL_M
        if any(math.hypot(sx - v["_sx"], sy - v["_sy"]) < SECOND_VIEW_MIN_M for v in views):
            continue
        down = (-gx[j, i], -gy[j, i])
        name, cx, cy, az = max(CARDINALS, key=lambda c: c[1] * down[0] + c[2] * down[1])
        px, py = sx - SUBJECT_DIST_M * cx, sy - SUBJECT_DIST_M * cy
        fx, fy = px + FINE_REACH_M * cx, py + FINE_REACH_M * cy
        corners = [(px, py), (fx - lateral * cy, fy + lateral * cx), (fx + lateral * cy, fy - lateral * cx)]
        if not all(inside(x, y) for x, y in corners):
            continue
        z_cam_ground = float(g[int(py // FRAME_CELL_M), int(px // FRAME_CELL_M)])
        look = np.array([sx, sy, float(g[j, i])])
        height, nearest = 100.0, 0.0
        while True:
            cam = np.array([px, py, z_cam_ground + height])
            nearest = _nearest_visible_ground_m(g, cam, look.copy())
            if nearest >= NEAR_MIN_M or height >= 600.0:
                break
            height += 10.0
        views.append({
            "_sx": sx, "_sy": sy,
            "subject": [ox + sx, oy + sy, float(look[2])],
            "cam_loc": [ox + px, oy + py, float(cam[2])],
            "look_at": [ox + sx, oy + sy, float(look[2])],
            "view": name,
            "view_az_deg": az,
            "lens_mm": LENS_MM,
            "resolution": list(RESOLUTION),
            "sun_az_deg": (az + SUN_REL_AZ_DEG) % 360.0,
            "sun_el_deg": SUN_EL_DEG,
            "cam_height_m": height,
            "nearest_ground_m": nearest,
            "local_relief_m": float(relief[j, i]),
        })
        if len(views) == n_views:
            break
    for v in views:
        v.pop("_sx")
        v.pop("_sy")
    return views
