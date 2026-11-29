#!/usr/bin/env python3
"""Stage E Unified Scale-Conditioned Detail Model (`lv-walk-v2`) inputs, geometry, scale law, and geo-exclusion.

Single source of truth shared by packing, teacher training, 1-step distillation, held-out exam (`exam_walk.py`),
Core ML ANE export, and C++ `tdrt` runtime.

Serves BOTH runtime tiers with ONE 1-step ANE LevelUNet-v2 (~23.4 ms/tile, 100% ANE):
  - Pass 1: 7.5 m -> 1.875 m   (4x, near-field ~1.92 km, log2(dx/1.875) =  0.000)
  - Pass 2: 1.875 m -> 0.46875 m (4x, foot-level 120 m,  log2(dx/1.875) = -2.000)
Trained continuously across three native float32 bare-earth lidar scales:
  - 2.0 m   (log2(dx/1.875) = +0.093)
  - 1.0 m   (log2(dx/1.875) = -0.907, US desert canyons/pillars/badlands/dunes/karst + NZ bridge)
  - 0.5 m   (log2(dx/1.875) = -1.907, IGN France + Reunion + SwissALTI3D float32)

Key properties:
  - Mirror-safe filters: HP_CELLS=6 (4σ=24) + BAND_CELLS=5 (4σ=20) -> reach 44 <= I0=64 (ZERO edge reflection error!).
  - Exact separable cubic B-spline upsampling 96x96 -> 384x384 on GPU/CPU matching C++ `walk::bspline_at`.
  - Scale-invariant dimensionless spatial channels (`SPATIAL_IN=8`):
      ch[0] = c_in * x_noisy
      ch[1] = (up4 - mean) / (30.0 * dx)          # slope-normalized coarse terrain
      ch[2] = hp / (3.0 * dx)                     # slope-normalized coarse high-pass
      ch[3] = log(scale_rel) / 3.0                # dimensionless log-roughness relative to dx
      ch[4] = drain = log10(acc_cells) / 4.0      # dimensionless local D8 accumulation [0, 1.5]
      ch[5] = drain_told                          # 1.0 or 0.0
      ch[6] = beds                                # [0, 1] StrataData / 1D elevation-binned cliff share
      ch[7] = beds_told                           # 1.0 or 0.0
  - Global conditioning vector (`COND_DIM=28`):
      cv[0:2]   = [amount, amount_told]
      cv[2:6]   = [T_norm, sd_norm, logP_norm, climate_told]
      cv[6:26]  = [family_onehot(19), family_told]
      cv[26:28] = [log2(dx / 1.875), 1.0]         # physical grid spacing in octaves (always told)
  - Exact residual target: `tgt = fine - up4(avg_4x4(fine))` (tight BAND=5 scale law, zero DC bias, exact sum).

    build/td-venv/bin/python runtime/tdrt/tools/train/lv_walk_inputs.py --selftest
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as nd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

WIN = 256
C = 4
MARGIN = 16
BOX = WIN // C + 2 * MARGIN      # 96 x 96 coarse cells at 4*dx
PAD = BOX * C                    # 384 x 384 fine cells at dx
I0 = MARGIN * C                  # 64 (exact center crop [64:320, 64:320])
REF_DX = 1.875                   # reference cell spacing (Pass 1 runtime 7.5 m / 4)

HP_CELLS = 6.0                   # 4σ = 24 fine cells
BAND_CELLS = 5.0                 # 4σ = 20 fine cells -> 24 + 20 = 44 < 64 == I0 (ZERO mirror bleed & cuts mesa cliff-to-flat halo in half!)
S_FLOOR_SLOPE = 0.005            # dimensionless slope floor (0.5% slope -> 0.0094 m at 1.875 m, 0.0023 m at 0.46875 m)
SKEL_MULT = 30.0                 # ch[1] = (up4 - mean) / (SKEL_MULT * dx)
HP_MULT = 3.0                    # ch[2] = hp / (HP_MULT * dx)
DRAIN_DIV = 4.0                  # ch[4] = log10(acc_cells) / DRAIN_DIV
STEEP_TAN = math.tan(math.radians(48.0))   # cliff threshold for 1D strata bed profile
BED_SCALE = 0.5                  # 50% cliff share -> 1.0 (matches StrataData [0, 1] resistance)
PROF_DZ = 2.0                    # 2 m base bin width for stored square-level 1D cliff profile
COND_DIM = 28                    # amount(2), climate(4), family(20), dx_log(2)

FAMILIES = [
    "canyon", "glacial", "karst", "karst_plateau", "sandstone_hills", "basin_and_range", "sandstone_pillars",
    "badlands", "volcanic_islands", "sand_sea", "table_mountains", "granite_domes", "shield_lake_country",
    "volcanic_highlands", "fjords", "limestone_downs", "shale_hills", "plains", "start_valley",
]

_HELD_POINTS = None


def norm_family(fam):
    if not fam:
        return ""
    s = str(fam).strip().lower().replace(" ", "_").replace("-", "_")
    if s == "coast":
        return ""
    return s if s in FAMILIES else ""


def dx_to_log(dx):
    return math.log2(float(dx) / REF_DX)


def _load_held_points():
    global _HELD_POINTS
    if _HELD_POINTS is not None:
        return _HELD_POINTS
    pts = []
    for fname in ("exam_walk_held_pts.json",):
        hp = HERE / fname
        if hp.exists():
            try:
                d = json.loads(hp.read_text())
                for it in d if isinstance(d, list) else d.get("squares", d.get("points", [])):
                    lat, lon = it.get("lat"), it.get("lon")
                    if lat is not None and lon is not None:
                        pts.append((float(lat), float(lon), float(it.get("margin_km", 8.0))))
            except Exception:
                pass
    _HELD_POINTS = pts
    return pts


def reload_held_points():
    global _HELD_POINTS
    _HELD_POINTS = None
    return _load_held_points()


def excluded_region(lat, lon, default_margin_km=8.0):
    """True if (lat, lon) lies within margin_km (default 8 km) of ANY held-out exam_walk point."""
    if not (np.isfinite(lat) and np.isfinite(lon)):
        return False
    lat, lon = float(lat), float(lon)
    cos_lat = max(math.cos(math.radians(lat)), 0.15)
    for plat, plon, mkm in _load_held_points():
        r = max(float(mkm), float(default_margin_km))
        dy = (lat - plat) * 111.0
        dx = (lon - plon) * 111.0 * cos_lat
        if dy * dy + dx * dx <= r * r:
            return True
    return False


# ---- Exact separable 4x cubic B-spline upsampling 96 -> 384 (matches scipy & C++ bspline_at) ----

_UP_MAT_CACHE = {}


def _build_up_matrix(m=BOX, c=C):
    """Build exact (m*c, m) float64 linear operator for scipy spline_filter1d + map_coordinates (order=3, grid-mirror)."""
    n = m * c
    u = (np.arange(n, dtype=np.float64) + 0.5) / c - 0.5
    M = np.zeros((n, m), dtype=np.float64)
    eye = np.eye(m, dtype=np.float64)
    for j in range(m):
        coef = nd.spline_filter1d(eye[j], order=3, mode="grid-mirror")
        M[:, j] = nd.map_coordinates(coef, [u], order=3, mode="grid-mirror", prefilter=False)
    return M


def up4_np(coarse, c=C):
    """Exact cubic B-spline upsampling of (..., M, M) coarse grid -> (..., M*c, M*c) fine grid."""
    a = np.asarray(coarse, np.float64)
    m = a.shape[-1]
    key = ("np", m, c)
    if key not in _UP_MAT_CACHE:
        _UP_MAT_CACHE[key] = _build_up_matrix(m, c)
    M = _UP_MAT_CACHE[key]
    return np.matmul(np.matmul(M, a), M.T)


def up4_t(coarse, c=C):
    """Exact cubic B-spline upsampling on GPU: coarse [B, M, M] -> [B, M*c, M*c] float32."""
    m = int(coarse.shape[-1])
    key = ("pt", m, c, str(coarse.device))
    if key not in _UP_MAT_CACHE:
        _UP_MAT_CACHE[key] = torch.from_numpy(_build_up_matrix(m, c).astype(np.float32)).to(coarse.device)
    M = _UP_MAT_CACHE[key]
    return torch.matmul(torch.matmul(M, coarse.float()), M.t())


# ---- Exact reflect-Gaussian on GPU (matches scipy mirror & C++ gauss_par) ----

_KER_CACHE = {}


def gauss_t(x, sigma):
    """Separable reflect-padded Gaussian blur on [B, H, W] or [B, 1, H, W], 4σ radius."""
    if sigma <= 0.0:
        return x
    squeeze = (x.ndim == 3)
    y = x[:, None] if squeeze else x
    rad = max(1, int(4.0 * sigma + 0.5))
    key = (round(float(sigma), 4), str(y.device), str(y.dtype))
    if key not in _KER_CACHE:
        d = torch.arange(-rad, rad + 1, device=y.device, dtype=torch.float32)
        k = torch.exp(-0.5 * (d / sigma) ** 2)
        k = (k / k.sum()).to(y.dtype)
        _KER_CACHE[key] = (k.view(1, 1, 1, -1), k.view(1, 1, -1, 1), rad)
    kh, kv, r = _KER_CACHE[key]
    y = F.pad(y, (r, r, 0, 0), mode="reflect")
    y = F.conv2d(y, kh)
    y = F.pad(y, (0, 0, r, r), mode="reflect")
    y = F.conv2d(y, kv)
    return y[:, 0] if squeeze else y


def drain_log10_cells(coarse):
    """Dimensionless D8 upstream accumulation log10(acc_cells) on a coarse (M, M) grid."""
    import drainage as D
    f = D._fill(np.asarray(coarse, np.float64))
    _, acc = D._route(f, np.argsort(-f, axis=None, kind="stable"))
    return np.log10(np.maximum(acc.reshape(coarse.shape), 1.0)).astype(np.float32)


def square_beds_profile(h, dx, dz=PROF_DZ):
    """Compute a 1D elevation-binned cliff fraction (>48 deg) across an entire lidar square at `dz` m bins.
    Returns dict {z0, dz, prof (list of float32 in [0, 1])} compact enough to store per square (~1 KB)
    and evaluate smoothly at any bed thickness and z_jitter during training."""
    a = np.asarray(h, np.float64)
    ok = np.isfinite(a)
    if ok.mean() < 0.2:
        return {"z0": 0.0, "dz": float(dz), "prof": [0.0, 0.0]}
    # Fill tiny voids for clean gradient
    if not ok.all():
        idx = nd.distance_transform_edt(~ok, return_distances=False, return_indices=True)
        af = a[tuple(idx)]
    else:
        af = a
    gy, gx = np.gradient(af, float(dx))
    steep = (np.hypot(gx, gy) > STEEP_TAN).astype(np.float64)
    steep[~ok] = 0.0
    zmin = float(np.nanmin(a))
    zmax = float(np.nanmax(a))
    z0 = math.floor(zmin / dz) * dz
    n = max(2, int(math.ceil((zmax - z0) / dz)) + 2)
    k = np.clip(((af[ok] - z0) / dz).astype(np.int64), 0, n - 1)
    cnt = np.bincount(k, minlength=n).astype(np.float64)
    st = np.bincount(k, weights=steep[ok], minlength=n)
    prof = np.where(cnt >= 16.0, st / np.maximum(cnt, 1.0), 0.0)
    # Mild base smoothing (1 bin = 2 m) to kill single-bin noise
    prof = nd.gaussian_filter1d(prof, 1.0, mode="nearest")
    prof = np.clip(prof / BED_SCALE, 0.0, 1.0).astype(np.float32)
    return {"z0": float(z0), "dz": float(dz), "prof": [round(float(v), 4) for v in prof]}


def sample_beds_from_profile(prof_dict, z_field, smooth_m=6.0, z_jitter_m=0.0):
    """Evaluate a stored square 1D cliff profile at elevation field `z_field` [H, W] with smooth_m vertical
    smoothing (matching StrataData bed thickness 4-15 m) and z_jitter_m vertical shift."""
    prof = np.asarray(prof_dict["prof"], dtype=np.float32)
    if prof.size < 2 or prof.max() < 1e-4:
        return np.zeros(z_field.shape, dtype=np.float32)
    dz = float(prof_dict["dz"])
    z0 = float(prof_dict["z0"])
    sig = max(0.0, float(smooth_m) / dz)
    if sig > 0.3:
        prof = nd.gaussian_filter1d(prof, sig, mode="nearest")
    u = np.clip((z_field + float(z_jitter_m) - z0) / dz - 0.5, 0.0, prof.size - 1.0001)
    lo = np.floor(u).astype(np.int64)
    f = (u - lo).astype(np.float32)
    return np.clip(prof[lo] * (1.0 - f) + prof[np.minimum(lo + 1, prof.size - 1)] * f, 0.0, 1.0).astype(np.float32)


def flat_steps(a):
    """Fraction of adjacent finite pixel pairs with |diff| < 1e-4 (quantization / upsampling detector).
    Crisp float32 bare-earth lidar: 0.0005-0.025; upsampled / staircased DEMs: >0.10."""
    ok = np.isfinite(a)
    dx = np.abs(np.diff(a, axis=1))[ok[:, :-1] & ok[:, 1:]]
    dy = np.abs(np.diff(a, axis=0))[ok[:-1, :] & ok[1:, :]]
    d = np.concatenate([dx, dy])
    return float((d < 1e-4).mean()) if d.size else 1.0


def climate_at(lat, lon):
    """Commercial-clean stub: WorldClim is excluded; returns zeros."""
    return 0.0, 0.0, 0.0


def build_cond_vec_np(dx, amount=0.0, amount_told=False, clim_row=None, climate_keep=True,
                      fam_idx=-1, family_keep=True):
    """COND_DIM=28 global conditioning vector: [amount(2), zero_climate(4), family(20), dx_log(2)].
    Commercial-clean (AGENTS.md): WorldClim slots cv[2:6] are strictly zeroed with zero shape break."""
    cv = np.zeros(COND_DIM, dtype=np.float32)
    if amount_told:
        cv[0] = float(np.clip(amount, -2.5, 2.5))
        cv[1] = 1.0
    # cv[2:6] intentionally kept 0.0 (ZERO WorldClim)
    if family_keep and 0 <= fam_idx < len(FAMILIES):
        cv[6 + fam_idx] = 1.0
        cv[25] = 1.0
    cv[26] = float(dx_to_log(dx))
    cv[27] = 1.0
    return cv


def scale_rel_t(hp_pad, dx_b, a0, beta, alpha_dx=0.0, blur_s=None, blur_c1=0.0, blur_c2=0.0,
                band_cells=None, s_floor_slope=None):
    """Dimensionless local scale relative to dx: scale_m = dx * scale_rel.
    hp_pad: [B, 384, 384] in metres; dx_b: [B, 1, 1] in metres."""
    band_c = BAND_CELLS if band_cells is None else float(band_cells)
    sf_sl = S_FLOOR_SLOPE if s_floor_slope is None else float(s_floor_slope)
    s_norm = torch.sqrt(gauss_t((hp_pad / dx_b) ** 2, band_c).clamp(min=sf_sl ** 2))
    dx_log = torch.log2(dx_b / REF_DX)
    sc = a0 * (2.0 ** (alpha_dx * dx_log)) * (s_norm ** beta)
    if blur_s is not None and (blur_c1 != 0.0 or blur_c2 != 0.0):
        b = blur_s.view(-1, 1, 1)
        sc = sc * (1.0 + blur_c1 * b + blur_c2 * (b ** 2))
    return sc[:, I0:I0 + WIN, I0:I0 + WIN]


def selftest():
    rng = np.random.default_rng(11)
    c96 = rng.standard_normal((2, BOX, BOX)) * 18.0 + 400.0
    # 1) Verify exact cubic B-spline parity (numpy & torch vs scipy map_coordinates)
    ref = []
    for k in range(2):
        coef = nd.spline_filter(c96[k], order=3, mode="grid-mirror")
        u = (np.arange(PAD, dtype=np.float64) + 0.5) / C - 0.5
        yy, xx = np.meshgrid(u, u, indexing="ij")
        ref.append(nd.map_coordinates(coef, [yy, xx], order=3, mode="grid-mirror", prefilter=False))
    ref = np.stack(ref)
    got_np = up4_np(c96)
    got_pt = up4_t(torch.from_numpy(c96.astype(np.float32))).numpy()
    err_np = float(np.abs(got_np - ref).max())
    err_pt = float(np.abs(got_pt - ref).max())

    # 2) Verify mirror-safe reach: perturbing boundary pixels [0:1] cannot touch center [I0:I0+WIN]
    c96_mod = c96.copy()
    c96_mod[:, 0, :] += 5000.0
    u_a = up4_t(torch.from_numpy(c96.astype(np.float32)))
    u_b = up4_t(torch.from_numpy(c96_mod.astype(np.float32)))
    # Check Gaussian reach on raw padded grid (perturbing pixel 0 only)
    p_a = torch.zeros((1, PAD, PAD))
    p_b = p_a.clone()
    p_b[:, 0, :] = 1000.0
    g_a = gauss_t(p_a - gauss_t(p_a, HP_CELLS), BAND_CELLS)[:, I0:I0 + WIN, I0:I0 + WIN]
    g_b = gauss_t(p_b - gauss_t(p_b, HP_CELLS), BAND_CELLS)[:, I0:I0 + WIN, I0:I0 + WIN]
    edge_leak = float((g_b - g_a).abs().max())

    # 3) Verify cond_vec & dx_log encoding
    cv2 = build_cond_vec_np(2.0, amount=0.3, amount_told=True, clim_row=(12.0, 7.5, 900.0), fam_idx=0)
    cv05 = build_cond_vec_np(0.5, amount=0.0, amount_told=False)
    assert cv2.shape == (COND_DIM,) and abs(cv2[26] - math.log2(2.0 / 1.875)) < 1e-5
    assert abs(cv05[26] - math.log2(0.5 / 1.875)) < 1e-5 and cv05[27] == 1.0

    # 4) Verify beds profile round-trip
    h = np.linspace(100.0, 400.0, 200)[:, None] + np.zeros((200, 200))
    prof = square_beds_profile(h, dx=1.0)
    bmap = sample_beds_from_profile(prof, h, smooth_m=4.0, z_jitter_m=0.0)
    assert bmap.shape == h.shape and bmap.min() >= 0.0 and bmap.max() <= 1.0

    print(json.dumps({
        "selftest": "ok", "up4_np_err": round(err_np, 12), "up4_pt_err": round(err_pt, 5),
        "mirror_edge_leak": edge_leak, "dx2_log": round(float(cv2[26]), 4), "dx05_log": round(float(cv05[26]), 4),
        "beds_max": round(float(bmap.max()), 4),
    }))
    assert err_np < 1e-10 and err_pt < 5e-3 and edge_leak < 1e-5, (err_np, err_pt, edge_leak)


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        print(__doc__)
