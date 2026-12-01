#!/usr/bin/env python3
"""True 3D Volumetric Fractured Rock Cliff Overhangs & Raymarcher (`stage_f/volumetric_cliffs.py`).

Extends Yomi-Terrain's 19 ms/tile 2.5D heightfields into TRUE 3D volumetric cliff architecture on steep rock walls
(`slope > 40 deg`) using **3D Staggered Polyhedral Block Cleavage** locked to our Unified 3D Subsurface Crust:

    SDF(x, y, z) = (y - h(x, z)) / sqrt(1 + ||grad h(x, z)||^2) + wall_weight(x, z) * sub_rim * Delta_block(x, y, z)

Key architectural properties (ZERO smooth melted-wax vertical flutes!):
  - **Stratified Horizontal Beds:** Divides rock elevation `z_strat` into discrete geological rock beds
    (aperiodic thicknesses 14-36 m, hard Wingate caprock slabs interleaved with recessed Chinle shale beds).
  - **Staggered Vertical Joint Blocks (Dry-Stacked Masonry):** Inside each horizontal bed `b`, fractures the rock
    along intersecting angular tectonic joint planes whose horizontal phase SHIFTS per bed `b` — so vertical
    cracks terminate cleanly at horizontal bedding planes instead of dripping continuously down the cliff!
  - **Crisp Planar Block Facets:** Adjacent rock blocks step inward/outward cleanly in flat recessed slabs
    with razor-sharp bevels (`< 0.6 m`), true horizontal overhanging sandstone lintels, and angular crevice AO.
  - **Guaranteed Zero Floating Specks:** Strictly carves inward (`Delta_block >= 0`) below the mesa skyline (`sub_rim`).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from stage_f import hybrid_hydro as HH  # noqa: E402


def _sample_2d(grid: torch.Tensor, px: torch.Tensor, pz: torch.Tensor, H: int, W: int) -> torch.Tensor:
    gx = (px / max(W - 1, 1)) * 2.0 - 1.0
    gz = (pz / max(H - 1, 1)) * 2.0 - 1.0
    g = torch.stack([gx, gz], dim=-1).view(1, -1, 1, 2)
    return F.grid_sample(grid, g, mode="bilinear", padding_mode="border", align_corners=True).view(px.shape)


def _hash_torch(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, seed: float) -> torch.Tensor:
    """Fast deterministic GPU hash in [0, 1] from integer grid indices `(a, b, c)`."""
    h = torch.sin(a * 127.1 + b * 311.7 + c * 74.7 + seed * 19.19) * 43758.5453123
    return h - torch.floor(h)


def _stratified_block_cleavage_torch(
    wx_m: torch.Tensor, wy_m: torch.Tensor, wz_m: torch.Tensor,
    bed_thick_m: float, dip_x: float, dip_y: float, block_w_m: float, seed: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate **3D Staggered Polyhedral Rock-Block Cleavage** at exact 3D world coordinates `(wx, wy, wz)`.

    Returns `(recess_norm [0, 1.3], r_bed [0, 1])`:
      - Soft shale beds recess deeply inward (`recess ~ 0.75-1.15`) under flush hard caprock roofs (`recess ~ 0.0-0.25`)!
      - Inside each discrete horizontal bed `bid`, intersecting tectonic joint planes cut crisp flat-faced stone blocks
        whose horizontal phase shifts cleanly from bed to bed (ZERO vertical candle-wax drips!).
      - Sharp `~0.6 m` chamfer transitions preserve crisp angular rock corners and clean planar bedding seams!"""
    s_f = float(seed % 997)
    # Gentle 4.2 km tectonic anticline undulation (matches hybrid_hydro.py)
    fold = 9.0 * (
        0.65 * torch.sin(wx_m * (2.0 * math.pi / 4400.0) + s_f * 0.137) * torch.cos(wz_m * (2.0 * math.pi / 4400.0) - s_f * 0.137)
        + 0.35 * torch.sin((wx_m + wz_m) * (2.0 * math.pi / 2800.0) + 1.3)
    )
    zs = wy_m + dip_x * wx_m + dip_y * wz_m + fold

    # 1) Major geological formation resistance R(z_strat) in [0, 1] (thick Wingate caprock vs recessed Chinle shale!)
    u_maj = zs * (2.0 * math.pi / max(bed_thick_m, 45.0))
    col_maj = 0.62 * torch.sin(u_maj + 0.4) + 0.24 * torch.sin(2.11 * u_maj + 1.1) + 0.14 * torch.cos(3.47 * u_maj - 0.7)
    r_bed = torch.sigmoid((col_maj - 0.05) * 4.5)  # crisp hard caprock [~0.95] vs soft shale [~0.05]

    # 2) Discrete horizontal masonry rock beds (variable bed height via gentle vertical warp -> ~16-24 m thick slabs!)
    slab_h = max(block_w_m * 0.45, 13.0)
    z_warped = zs + (slab_h * 0.30) * torch.sin(zs * (2.0 * math.pi / (slab_h * 3.7)) + 0.8)
    z_idx_f = z_warped / slab_h
    bid = torch.floor(z_idx_f)
    fz = z_idx_f - bid  # [0, 1) position inside this rock slab

    # Crisp horizontal bedding parting notch strictly right at the bed contact (`fz ~ 0` or `fz ~ 1`)
    dist_bed_m = torch.minimum(fz, 1.0 - fz) * slab_h
    bed_seam = torch.exp(-((dist_bed_m / 0.95) ** 2))  # tight < 1 m crisp horizontal bedding crack!

    # Per-bed horizontal stagger offset (shifts vertical joint grid per layer -> dry-stacked stone masonry!)
    stagger_x = (_hash_torch(bid, torch.zeros_like(bid), torch.ones_like(bid), s_f + 3.1) - 0.5) * block_w_m * 1.6
    stagger_z = (_hash_torch(bid, torch.ones_like(bid), torch.zeros_like(bid), s_f + 7.7) - 0.5) * block_w_m * 1.6

    # Rotate horizontal coordinates into intersecting regional conjugate fracture axes (~78 deg apart, planar!)
    c1, s1 = 0.857, 0.515
    c2, s2 = -0.358, 0.934
    ux = (c1 * (wx_m + stagger_x) + s1 * (wz_m + stagger_z)) / max(block_w_m, 10.0)
    vz = (c2 * (wx_m + stagger_x) + s2 * (wz_m + stagger_z)) / max(block_w_m * 1.18, 12.0)

    # Smooth-chamfered block step evaluation across neighboring 2D joint cells (eliminates discontinuous SDF jumps
    # while keeping flat planar faces + razor-sharp ~0.7 m bevel edges — ZERO smooth wavy sine curves!)
    iu = torch.floor(ux)
    iv = torch.floor(vz)
    fu = ux - iu
    fv = vz - iv

    # Sharp chamfer interpolation (flat plateau inside [0.06, 0.94], crisp 0.06-cell bevel strictly at joint plane!)
    bevel = 0.07
    su = torch.clamp((fu - 0.5 + bevel) / (2.0 * bevel), 0.0, 1.0)
    sv = torch.clamp((fv - 0.5 + bevel) / (2.0 * bevel), 0.0, 1.0)
    # Wait: step edge sits at fu = 0 and fu = 1 -> evaluate nearest cell & 1-neighbor bevel around integer boundaries!
    # Shift grid by +0.5 so integer boundaries sit cleanly at fu = 0.5!
    ux_s = ux + 0.5
    vz_s = vz + 0.5
    iu0 = torch.floor(ux_s)
    iv0 = torch.floor(vz_s)
    fu0 = ux_s - iu0
    fv0 = vz_s - iv0
    wu = torch.clamp((fu0 - (0.5 - bevel)) / (2.0 * bevel), 0.0, 1.0)
    wv = torch.clamp((fv0 - (0.5 - bevel)) / (2.0 * bevel), 0.0, 1.0)
    # Bilinear blend of 4 neighboring block depths ONLY inside the narrow 0.07-cell bevel strip -> flat planar block faces!
    b00 = _hash_torch(iu0, bid, iv0, s_f + 11.3)
    b10 = _hash_torch(iu0 + 1.0, bid, iv0, s_f + 11.3)
    b01 = _hash_torch(iu0, bid, iv0 + 1.0, s_f + 11.3)
    b11 = _hash_torch(iu0 + 1.0, bid, iv0 + 1.0, s_f + 11.3)
    # Quantize block recess to discrete planar cleavage steps (0.0, 0.35, 0.72, 1.0) -> chiseled masonry look!
    b00 = torch.floor(b00 * 3.99) * 0.33
    b10 = torch.floor(b10 * 3.99) * 0.33
    b01 = torch.floor(b01 * 3.99) * 0.33
    b11 = torch.floor(b11 * 3.99) * 0.33
    blk_depth = (b00 * (1.0 - wu) + b10 * wu) * (1.0 - wv) + (b01 * (1.0 - wu) + b11 * wu) * wv

    # Crisp thin vertical joint hairline right along the bevel seam (0.7 m wide fracture crack!)
    d_joint_u = torch.abs(fu0 - 0.5) * block_w_m
    d_joint_v = torch.abs(fv0 - 0.5) * (block_w_m * 1.18)
    j_crack = torch.maximum(torch.exp(-((d_joint_u / 0.85) ** 2)), torch.exp(-((d_joint_v / 0.85) ** 2)))

    # Smoothly blend vertical step across bed contact (over ~0.8 m -> crisp horizontal overhang ledge, zero SDF tearing!)
    # Combine:
    #   - Major stratigraphic shale alcove undercut (`(1 - r_bed)` recessed under flush caprock!)
    #   - Per-block staggered planar rock cleavage step (`blk_depth` stronger on hard sandstone walls!)
    #   - Crisp thin horizontal bedding seam & vertical joint hairlines!
    shale_alcove = (1.0 - r_bed) * 0.85
    stone_step = (0.28 + 0.32 * r_bed) * blk_depth
    recess = torch.clamp(shale_alcove + stone_step + 0.16 * bed_seam + 0.14 * j_crack, 0.0, 1.35)
    return recess, r_bed


@torch.no_grad()
def render_volumetric_terrain_3d(
    height_m: np.ndarray,
    dx_m: float,
    ox_m: float = 0.0,
    oy_m: float = 0.0,
    cam_frac: tuple[float, float] = (0.12, 0.88),
    look_frac: tuple[float, float] = (0.64, 0.34),
    cam_alt_above_m: float = 280.0,
    look_alt_offset_m: float = -90.0,
    fov_deg: float = 50.0,
    width: int = 968,
    height_px: int = 540,
    sun_az_deg: float = 312.0,
    sun_elev_deg: float = 26.0,
    mode: str = "clay",
    biome: str = "sandstone_pillars",
    overhang_m: float = 10.0,
    river_mask: np.ndarray | None = None,
    seed: int = 42,
    dev: torch.device | None = None,
) -> Image.Image:
    """True 3D Volumetric SDF Raymarcher with staggered polyhedral block-fractured rock cliffs,
    overhanging sandstone lintels, recessed shale alcoves, 3D soft shadows, and 3D SDF AO."""
    if dev is None:
        dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    p = HH.FAMILY_PRIOR.get(str(biome).strip().lower(), HH._DEFAULT_PRIOR)
    bed_thick_m = float(p.strata_period_m) if p.strata_amp > 0.1 else 140.0
    dip_x = float(p.dip_tan) * 0.78
    dip_y = float(p.dip_tan) * 0.62

    h_np = np.asarray(height_m, dtype=np.float32)
    H, W = h_np.shape
    h_min = float(h_np.min())
    h_rel = h_np - h_min
    h_grid = torch.from_numpy(h_rel)[None, None].to(dev)

    gy, gx = np.gradient(h_rel.astype(np.float64), dx_m)
    grad_mag = np.hypot(gx, gy)
    inv_norm = (1.0 / np.sqrt(1.0 + grad_mag * grad_mag)).astype(np.float32)
    sl_deg = np.degrees(np.arctan(grad_mag))
    # Activate volumetric rock cleavage strictly on rock cliff walls (> 38 deg -> full at > 54 deg)
    wall_w_np = (1.0 / (1.0 + np.exp(-(sl_deg - 46.0) / 4.0))).astype(np.float32)
    if overhang_m <= 0.0:
        wall_w_np[:] = 0.0

    invn_grid = torch.from_numpy(inv_norm)[None, None].to(dev)
    wall_grid = torch.from_numpy(wall_w_np)[None, None].to(dev)
    riv_grid = torch.from_numpy(np.asarray(river_mask, np.float32))[None, None].to(dev) if river_mask is not None else None

    ov_amp = float(overhang_m)
    block_w = max(dx_m * 9.5, 28.0)

    def eval_sdf(px_m: torch.Tensor, py_rel: torch.Tensor, pz_m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        u_px = px_m / dx_m
        v_pz = pz_m / dx_m
        ht = _sample_2d(h_grid, u_px, v_pz, H, W)
        invn = _sample_2d(invn_grid, u_px, v_pz, H, W)
        ww = _sample_2d(wall_grid, u_px, v_pz, H, W)
        d_base = (py_rel - ht) * invn

        wx = px_m + float(ox_m)
        wy_abs = py_rel + h_min
        wz = pz_m + float(oy_m)
        recess, r_bed = _stratified_block_cleavage_torch(wx, wy_abs, wz, bed_thick_m, dip_x, dip_y, block_w, seed)
        if ov_amp > 0.0:
            # Strictly carving INWARD below the mesa skyline (`sub_rim`) guarantees ZERO floating specks!
            sub_rim = torch.sigmoid((ht - py_rel - 2.0) * 0.55)
            d_vol = d_base + (ww * sub_rim) * (ov_amp * recess)
        else:
            d_vol = d_base
        return d_vol, r_bed

    cx = cam_frac[0] * (W - 1) * dx_m
    cz = cam_frac[1] * (H - 1) * dx_m
    ci, cj = int(np.clip(cam_frac[1] * (H - 1), 0, H - 1)), int(np.clip(cam_frac[0] * (W - 1), 0, W - 1))
    cy = float(h_rel[ci, cj]) + float(cam_alt_above_m)

    lx = look_frac[0] * (W - 1) * dx_m
    lz = look_frac[1] * (H - 1) * dx_m
    li, lj = int(np.clip(look_frac[1] * (H - 1), 0, H - 1)), int(np.clip(look_frac[0] * (W - 1), 0, W - 1))
    ly = float(h_rel[li, lj]) + float(look_alt_offset_m)

    cam_pos = torch.tensor([cx, cy, cz], dtype=torch.float32, device=dev)
    fwd = torch.tensor([lx - cx, ly - cy, lz - cz], dtype=torch.float32, device=dev)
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

    # Conservative 3D SDF Sphere-Tracing (0.42*SDF preserves crisp angular block corners without overstepping!)
    max_dist = math.hypot(W * dx_m, H * dx_m) * 1.15
    t = torch.full((height_px, width), dx_m * 0.4, dtype=torch.float32, device=dev)
    t_prev = t.clone()
    t_hit = torch.full_like(t, max_dist)
    hit = torch.zeros((height_px, width), dtype=torch.bool, device=dev)

    box_x = float((W - 1) * dx_m)
    box_z = float((H - 1) * dx_m)
    for step in range(260):
        px_m = cam_pos[0] + rd[..., 0] * t
        py_m = cam_pos[1] + rd[..., 1] * t
        pz_m = cam_pos[2] + rd[..., 2] * t
        in_box = (px_m >= 0.0) & (px_m <= box_x) & (pz_m >= 0.0) & (pz_m <= box_z)
        d_s, _ = eval_sdf(px_m, py_m, pz_m)
        below = in_box & (d_s <= 0.0) & (~hit)
        t_hit = torch.where(below, t, t_hit)
        hit = hit | below
        dt = torch.clamp(0.42 * torch.clamp(d_s, min=0.0) + 0.005 * t, min=dx_m * 0.25, max=dx_m * 3.5)
        dt = torch.where(in_box, dt, torch.full_like(dt, dx_m * 1.2))
        t_prev = torch.where(hit, t_prev, t)
        t = torch.where(hit, t, t + dt)
        if step > 56 and bool(((t > max_dist) | hit).all()):
            break

    # 8-iteration bisection on SDF == 0 for razor-sharp angular rock edges!
    t_lo, t_hi = t_prev, t_hit
    for _ in range(8):
        t_mid = 0.5 * (t_lo + t_hi)
        d_m, _ = eval_sdf(cam_pos[0] + rd[..., 0] * t_mid, cam_pos[1] + rd[..., 1] * t_mid, cam_pos[2] + rd[..., 2] * t_mid)
        is_in = d_m <= 0.0
        t_hi = torch.where(is_in, t_mid, t_hi)
        t_lo = torch.where(is_in, t_lo, t_mid)
    t_fin = 0.5 * (t_lo + t_hi)

    px_f = cam_pos[0] + rd[..., 0] * t_fin
    py_f = cam_pos[1] + rd[..., 1] * t_fin
    pz_f = cam_pos[2] + rd[..., 2] * t_fin

    # Tight finite-difference 3D SDF normal (captures crisp 90-deg block corners & downward overhang roofs!)
    eps = max(dx_m * 0.20, 0.28)
    d_xp, _ = eval_sdf(px_f + eps, py_f, pz_f)
    d_xm, _ = eval_sdf(px_f - eps, py_f, pz_f)
    d_yp, _ = eval_sdf(px_f, py_f + eps, pz_f)
    d_ym, _ = eval_sdf(px_f, py_f - eps, pz_f)
    d_zp, _ = eval_sdf(px_f, py_f, pz_f + eps)
    d_zm, _ = eval_sdf(px_f, py_f, pz_f - eps)
    n_s = torch.stack([d_xp - d_xm, d_yp - d_ym, d_zp - d_zm], dim=-1)
    n_s = n_s / (n_s.norm(dim=-1, keepdim=True) + 1e-8)

    _, r_bed_hit = eval_sdf(px_f, py_f, pz_f)

    # Multi-scale 3D SDF Ambient Occlusion (highlights crisp rock block crevices & recessed alcoves!)
    ao_s = torch.ones((height_px, width), dtype=torch.float32, device=dev)
    for k_ao, r_ao in enumerate((dx_m * 0.7, dx_m * 2.0, dx_m * 4.8, dx_m * 10.5, dx_m * 21.0)):
        d_ao, _ = eval_sdf(px_f + n_s[..., 0] * r_ao, py_f + n_s[..., 1] * r_ao, pz_f + n_s[..., 2] * r_ao)
        occ = torch.clamp((r_ao - d_ao) / max(r_ao, 1.0), 0.0, 1.0)
        ao_s = ao_s - (0.21 * (0.78 ** k_ao)) * occ
    ao_s = torch.clamp(ao_s, 0.15, 1.0)

    # Clean 3D Volumetric Soft Shadows (tight normal offset + smooth conservative march -> zero banding!)
    az = math.radians(sun_az_deg)
    el = math.radians(sun_elev_deg)
    sun_dir = torch.tensor([math.sin(az) * math.cos(el), math.sin(el), -math.cos(az) * math.cos(el)], dtype=torch.float32, device=dev)
    sh = torch.ones((height_px, width), dtype=torch.float32, device=dev)
    st = dx_m * 1.8
    for s_i in range(60):
        sx = px_f + sun_dir[0] * st + n_s[..., 0] * (dx_m * 0.45)
        sy = py_f + sun_dir[1] * st + n_s[..., 1] * (dx_m * 0.45)
        sz = pz_f + sun_dir[2] * st + n_s[..., 2] * (dx_m * 0.45)
        in_s = (sx >= 0.0) & (sx <= box_x) & (sz >= 0.0) & (sz <= box_z)
        d_sh, _ = eval_sdf(sx, sy, sz)
        pen = torch.clamp(4.5 * d_sh / max(st, 1.0) + 0.30, 0.0, 1.0)
        sh = torch.where(hit & in_s, torch.minimum(sh, pen), sh)
        st += dx_m * (0.70 + 0.085 * s_i)

    ndotl = torch.clamp((n_s * sun_dir[None, None, :]).sum(dim=-1), 0.0, 1.0)
    up_cos = torch.clamp(0.5 + 0.5 * n_s[..., 1], 0.0, 1.0)
    slope_deg = torch.rad2deg(torch.acos(torch.clamp(n_s[..., 1], -1.0, 1.0)))

    if mode == "clay":
        albedo = torch.tensor([0.78, 0.76, 0.72], device=dev).view(1, 1, 3).expand(height_px, width, 3)
        sun_col = torch.tensor([1.22, 1.14, 1.02], device=dev).view(1, 1, 3)
        sky_col = torch.tensor([0.26, 0.32, 0.42], device=dev).view(1, 1, 3)
        haze_col = torch.tensor([0.74, 0.80, 0.88], device=dev).view(1, 1, 3)
    else:
        cap_col = torch.tensor([0.58, 0.29, 0.19], device=dev).view(1, 1, 3)
        shale_col = torch.tensor([0.66, 0.50, 0.36], device=dev).view(1, 1, 3)
        rock = shale_col * (1.0 - r_bed_hit[..., None]) + cap_col * r_bed_hit[..., None]
        flat_col = torch.tensor([0.74, 0.61, 0.46], device=dev).view(1, 1, 3)
        scree = torch.tensor([0.62, 0.46, 0.34], device=dev).view(1, 1, 3)
        w_rock = torch.clamp((slope_deg - 28.0) / 14.0, 0.0, 1.0)[..., None]
        w_scree = torch.clamp((slope_deg - 10.0) / 14.0, 0.0, 1.0)[..., None] * (1.0 - w_rock)
        w_flat = 1.0 - w_rock - w_scree
        albedo = w_flat * flat_col + w_scree * scree + w_rock * rock
        if riv_grid is not None:
            riv_s = _sample_2d(riv_grid, px_f / dx_m, pz_f / dx_m, H, W)
            water_col = torch.tensor([0.14, 0.32, 0.48], device=dev).view(1, 1, 3)
            rw = torch.clamp(riv_s, 0.0, 0.88)[..., None]
            albedo = albedo * (1.0 - rw) + water_col * rw
        sun_col = torch.tensor([1.28, 1.12, 0.94], device=dev).view(1, 1, 3)
        sky_col = torch.tensor([0.28, 0.36, 0.48], device=dev).view(1, 1, 3)
        haze_col = torch.tensor([0.68, 0.77, 0.88], device=dev).view(1, 1, 3)

    b_rgb = [0.16, 0.16, 0.17] if mode == "clay" else [0.22, 0.14, 0.09]
    bounce = torch.tensor(b_rgb, device=dev).view(1, 1, 3) * torch.clamp(-n_s[..., 1], 0.0, 1.0)[..., None] * ao_s[..., None]
    lit = albedo * (sun_col * (ndotl * sh)[..., None] + sky_col * (ao_s * up_cos)[..., None] + bounce)
    fog_dist = max_dist * (0.85 if mode == "natural" else 1.35)
    fog = torch.clamp((1.0 - torch.exp(-torch.clamp(t_fin / fog_dist, 0.0, 4.0) ** 1.4)) * (0.55 if mode == "natural" else 0.30), 0.0, 0.75)[..., None]
    col = lit * (1.0 - fog) + haze_col * fog

    sky_t = torch.clamp(rd[..., 1] * 2.5, 0.0, 1.0)[..., None]
    sky_bg = haze_col * (1.0 - sky_t) + torch.tensor([0.26, 0.46, 0.76], device=dev).view(1, 1, 3) * sky_t
    final = torch.where(hit[..., None], col, sky_bg)
    final = (final * (2.51 * final + 0.03)) / (final * (2.43 * final + 0.59) + 0.14)
    final = torch.clamp(final, 0.0, 1.0) ** (1.0 / 2.2)
    return Image.fromarray((final.cpu().numpy() * 255.0).astype(np.uint8))


if __name__ == "__main__":
    h = np.broadcast_to(np.where(np.arange(128)[None, :] < 64, 1800.0, 1620.0), (128, 128)).astype(np.float32)
    from scipy import ndimage
    h = ndimage.gaussian_filter(h, sigma=1.2)
    im = render_volumetric_terrain_3d(h, dx_m=7.5, width=320, height_px=180, mode="clay", overhang_m=10.0)
    assert im.size == (320, 180)
    print("OK volumetric_cliffs.py (3D staggered polyhedral rock blocks) selftest:", im.size)
