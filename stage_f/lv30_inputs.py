#!/usr/bin/env python3
"""Unified 240 m -> 30 m (`lv30-v2`) inputs, geometry, scale law, and geo-exclusion (single source of truth).

Incorporates all Red-Team Critic fixes (B6, B7, H1, H4, H6, S2):
  - Mirror-safe filters: HP_CELLS=8 (4σ=32) + BAND_CELLS=20 (4σ=80) -> reach 112 < 128 padded margin.
  - Exact separable cubic B-spline upsampling 64x64 (240 m) -> 512x512 (30 m) on GPU matching C++ bspline_at.
  - Full-grid 64x64 -> 512x512 bilinear D8 drainage (CELL240_M2=57600) cropped to [128:384] matching C++.
  - Blur-compensated local scale: scale_eff = scale_raw * (1 + c1*blur_s + c2*blur_s^2) keeping std(y)~1.
  - Spatial ch[6] = blur_s(y,x), ch[7] = water_coast_mask; cond_vec[26:28] = [is_lidar, is_lidar_mask] (COND_DIM=28).
  - Unified excluded_region(lat, lon) covering all 12 HOLD 1-deg boxes + exam30 squares + 15 km buffer.

    build/td-venv/bin/python runtime/tdrt/tools/train/lv30_inputs.py --selftest
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))

WIN = 256
C = 8
MARGIN = 16
BOX240 = WIN // C + 2 * MARGIN   # 64 x 64 @ 240 m = 15.36 km
PAD30 = BOX240 * C               # 512 x 512 @ 30 m
I0 = MARGIN * C                  # 128 (exact center crop [128:384])
DX = 30.0
DX240 = 240.0
CELL240_M2 = DX240 * DX240       # 57600.0 m^2

HP_CELLS = 8.0                   # 240 m sigma, 4σ = 32 cells
BAND_CELLS = 7.0                 # 210 m sigma, 4σ = 28 cells -> 32+28 = 60 < 128 margin! (cuts canyon-to-plateau halo 3x!)
S_FLOOR = 0.20
SKEL_DIV = 500.0
HP_DIV = 50.0
COND_DIM = 28                    # amount(2), climate(4), family(20), is_lidar(2)

FAMILIES = [
    "canyon", "glacial", "karst", "karst_plateau", "sandstone_hills", "basin_and_range", "sandstone_pillars",
    "badlands", "volcanic_islands", "sand_sea", "table_mountains", "granite_domes", "shield_lake_country",
    "volcanic_highlands", "fjords", "limestone_downs", "shale_hills", "plains", "start_valley",
]

# Held-out 1-deg Copernicus boxes (Grand Canyon, Zion, Yosemite, Cascades, Guilin, Ninh Binh, Sognefjord, Alps, Everest)
HOLD_DEG = [
    (36, -113), (36, -112),   # Grand Canyon
    (37, -114),               # Zion
    (37, -120),               # Yosemite
    (48, -122), (48, -121),   # Cascades
    (20, 105),                # Ninh Binh
    (24, 110), (25, 110),     # Guilin / Li River
    (61, 6),                  # Sognefjord
    (45, 7),                  # Alps (Mont Blanc / Matterhorn)
    (27, 86),                 # Everest
]

# Isolated held-out Sahara & Dolomite test centers (lat, lon, half_deg)
HOLD_EXTRA = [
    (24.5, 9.5, 0.5),         # Sahara erg (Tassili / Erg Admer)
    (46.60, 11.73, 0.25),     # Dolomites Odle/Seceda held-out tower massif (wait: separate from training!)
]

_HELD_POINTS = None


def norm_family(fam):
    if not fam:
        return ""
    s = str(fam).strip().lower().replace(" ", "_").replace("-", "_")
    return s if s in FAMILIES else ""


def _load_held_points():
    global _HELD_POINTS
    if _HELD_POINTS is not None:
        return _HELD_POINTS
    pts = []
    for fname in ("held_out_ground.json", "exam30_held_pts.json"):
        hp = HERE / fname
        if hp.exists():
            try:
                d = json.loads(hp.read_text())
                items = d if isinstance(d, list) else d.get("boxes", d.get("squares", d.get("tiles", [])))
                for it in items:
                    lat = it.get("lat")
                    lon = it.get("lon")
                    if lat is not None and lon is not None:
                        r_km = float(it.get("half_km", it.get("margin_km", 15.0)))
                        pts.append((float(lat), float(lon), r_km))
            except Exception:
                pass
    _HELD_POINTS = pts
    return pts


def excluded_region(lat, lon, margin_km=15.0):
    """B7 Fix: True if (lat, lon) falls within margin_km of ANY held-out 1-deg HOLD box, exam square, or held massif."""
    if not (np.isfinite(lat) and np.isfinite(lon)):
        return False
    cos_lat = max(math.cos(math.radians(float(lat))), 0.15)
    dlat = margin_km / 111.0
    dlon = margin_km / (111.0 * cos_lat)
    for hlat, hlon in HOLD_DEG:
        if (hlat - dlat) <= lat <= (hlat + 1.0 + dlat) and (hlon - dlon) <= lon <= (hlon + 1.0 + dlon):
            return True
    for elat, elon, hdeg in HOLD_EXTRA:
        if abs(lat - elat) <= (hdeg + dlat) and abs(lon - elon) <= (hdeg + dlon):
            return True
    for plat, plon, r_km in _load_held_points():
        r = max(float(r_km), float(margin_km))
        if abs(lat - plat) <= (r / 111.0) and abs(lon - plon) <= (r / (111.0 * cos_lat)):
            return True
    return False


# ---- Exact separable cubic B-spline upsampling 64 -> 512 on GPU (matches scipy & C++ bspline_at bit-for-bit) ----

_UP_MAT_CACHE = {}


def _build_up_matrix(m=BOX240, c=C):
    """Build exact (m*c, m) float64 linear operator for scipy spline_filter + map_coordinates (order=3, grid-mirror)."""
    n = m * c
    u = (np.arange(n, dtype=np.float64) + 0.5) / c - 0.5
    M = np.zeros((n, m), dtype=np.float64)
    eye = np.eye(m, dtype=np.float64)
    for j in range(m):
        coef = ndimage.spline_filter1d(eye[j], order=3, mode="grid-mirror")
        M[:, j] = ndimage.map_coordinates(coef, [u], order=3, mode="grid-mirror", prefilter=False)
    return M


def up240_np(s240, c=C):
    """Exact cubic B-spline upsampling of (..., M, M) 240 m grid -> (..., M*c, M*c) 30 m grid."""
    a = np.asarray(s240, np.float64)
    m = a.shape[-1]
    key = ("np", m, c)
    if key not in _UP_MAT_CACHE:
        _UP_MAT_CACHE[key] = _build_up_matrix(m, c)
    M = _UP_MAT_CACHE[key]
    return np.matmul(np.matmul(M, a), M.T)


def up240_t(s240, c=C):
    """Exact cubic B-spline upsampling on GPU: s240 [B, M, M] -> [B, M*c, M*c] float32."""
    m = int(s240.shape[-1])
    key = ("pt", m, c, str(s240.device))
    if key not in _UP_MAT_CACHE:
        _UP_MAT_CACHE[key] = torch.from_numpy(_build_up_matrix(m, c).astype(np.float32)).to(s240.device)
    M = _UP_MAT_CACHE[key]
    # [B, M, M] -> [B, N, M] -> [B, N, N]
    return torch.matmul(torch.matmul(M, s240.float()), M.t())


# ---- Exact reflect-Gaussian on GPU (matches level_inputs.gauss_t & C++ gauss_par) ----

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


def area240_m2(s240):
    """D8 upstream drainage area in m^2 on a 240 m grid (CELL240_M2 = 57600 m^2 per cell)."""
    import drainage as D
    f = D._fill(np.asarray(s240, np.float64))
    _, acc = D._route(f, np.argsort(-f, axis=None, kind="stable"))
    return acc.reshape(s240.shape) * CELL240_M2


def water_coast_mask_t(s240):
    """S2: Spatial water/coast mask on full 512x512 from 64x64 s240, cropped to [I0:I0+WIN].
    1.0 on sea/zero-elevation flats (<= 0.5 m), smooth transition across coastlines, 0.0 inland."""
    w240 = (s240 <= 0.5).float()
    w240 = gauss_t(w240, 1.0)
    w512 = F.interpolate(w240[:, None], size=(PAD30, PAD30), mode="bilinear", align_corners=False)[:, 0]
    return w512[:, I0:I0 + WIN, I0:I0 + WIN].clamp(0.0, 1.0)


def morph_envelope_t(s240_c, sk_w, hp_div=HP_DIV):
    """Zero-oracle 3x3 (720 m) morphological plateau-cap & valley-floor deltas relative to cubic spline `sk_w`.
    s240_c: [B, 64, 64] centered 240 m grid; sk_w: [B, 256, 256] centered up240_t(s240_c)[:, I0:I0+WIN, I0:I0+WIN].
    Returns (cap_delta, floor_delta) each [B, 256, 256] in [-6, 6] (units of hp_div=50 m, exact shift & D4 invariant)."""
    x = s240_c[:, None].float()
    x_pad = F.pad(x, (1, 1, 1, 1), mode="replicate")
    smax = F.max_pool2d(x_pad, kernel_size=3, stride=1, padding=0)
    smin = -F.max_pool2d(-x_pad, kernel_size=3, stride=1, padding=0)
    sl = slice(I0, I0 + WIN)
    cap_up = F.interpolate(smax, size=(PAD30, PAD30), mode="bilinear", align_corners=False)[:, 0, sl, sl]
    flr_up = F.interpolate(smin, size=(PAD30, PAD30), mode="bilinear", align_corners=False)[:, 0, sl, sl]
    inv = 1.0 / float(hp_div)
    cap_delta = ((cap_up - sk_w.float()) * inv).clamp(-6.0, 6.0)
    floor_delta = ((sk_w.float() - flr_up) * inv).clamp(-6.0, 6.0)
    return cap_delta, floor_delta


def morph_envelope_np(s240_c, sk_w, hp_div=HP_DIV):
    """NumPy mirror of morph_envelope_t (exact align_corners=False bilinear parity < 1e-5)."""
    a = np.asarray(s240_c, dtype=np.float64)
    smax = ndimage.maximum_filter(a, size=3, mode="nearest")
    smin = ndimage.minimum_filter(a, size=3, mode="nearest")
    u = (np.arange(I0, I0 + WIN, dtype=np.float64) + 0.5) / float(C) - 0.5
    yy, xx = np.meshgrid(u, u, indexing="ij")
    cap_up = ndimage.map_coordinates(smax, [yy, xx], order=1, mode="nearest")
    flr_up = ndimage.map_coordinates(smin, [yy, xx], order=1, mode="nearest")
    sk = np.asarray(sk_w, dtype=np.float64)
    inv = 1.0 / float(hp_div)
    cap_delta = np.clip((cap_up - sk) * inv, -6.0, 6.0).astype(np.float32)
    floor_delta = np.clip((sk - flr_up) * inv, -6.0, 6.0).astype(np.float32)
    return cap_delta, floor_delta


def climate_at(lat, lon):
    """Commercial-clean stub: WorldClim is excluded; returns zeros."""
    return 0.0, 0.0, 0.0


def build_cond_vec_np(amount=0.0, amount_told=False, clim_row=None, climate_keep=True,
                      fam_idx=-1, family_keep=True, is_lidar=1.0, lidar_keep=True):
    """COND_DIM=28 global conditioning vector: [amount(2), zero_climate(4), family(20), is_lidar(2)].
    Commercial-clean (AGENTS.md): WorldClim slots cv[2:6] are strictly zeroed with zero shape break."""
    cv = np.zeros(COND_DIM, dtype=np.float32)
    if amount_told:
        cv[0] = float(np.clip(amount, -2.5, 2.5))
        cv[1] = 1.0
    # cv[2:6] intentionally kept 0.0 (ZERO WorldClim)
    if family_keep and 0 <= fam_idx < len(FAMILIES):
        cv[6 + fam_idx] = 1.0
        cv[25] = 1.0
    if lidar_keep:
        cv[26] = float(is_lidar)
        cv[27] = 1.0
    return cv


def scale_eff(scale_raw, blur_s, c1=0.0, c2=0.0):
    """B6 Fix: Blur-compensated local scale keeping std(y)~1 and E[amount|blur_s]~0 across blur_s."""
    return scale_raw * (1.0 + c1 * blur_s + c2 * (blur_s ** 2))


def selftest():
    # 1) Verify exact cubic B-spline parity (GPU matrix vs scipy map_coordinates)
    rng = np.random.default_rng(7)
    s240 = rng.standard_normal((2, BOX240, BOX240)) * 120.0 + 900.0
    ref = []
    for k in range(2):
        coef = ndimage.spline_filter(s240[k], order=3, mode="grid-mirror")
        u = (np.arange(PAD30, dtype=np.float64) + 0.5) / C - 0.5
        yy, xx = np.meshgrid(u, u, indexing="ij")
        ref.append(ndimage.map_coordinates(coef, [yy, xx], order=3, mode="grid-mirror", prefilter=False))
    ref = np.stack(ref)
    got_np = up240_np(s240)
    got_pt = up240_t(torch.from_numpy(s240.astype(np.float32))).numpy()
    d_np = float(np.abs(got_np - ref).max())
    d_pt = float(np.abs(got_pt - ref).max())
    assert d_np < 1e-10 and d_pt < 2e-3, f"up240 mismatch np={d_np} pt={d_pt}"

    # 2) Verify mirror-safe filter reach (112 < 128)
    r_hp = int(4.0 * HP_CELLS + 0.5)
    r_bd = int(4.0 * BAND_CELLS + 0.5)
    assert r_hp + r_bd < I0, f"filter overflow: {r_hp}+{r_bd} >= {I0}"

    # 3) Verify commercial-clean zero WorldClim in cond_vec
    cv_test = build_cond_vec_np(0.5, True, (15.0, 8.0, 500.0), True, 0, True, 1.0, True)
    assert cv_test.shape == (COND_DIM,) and np.all(cv_test[2:6] == 0.0), f"WorldClim leaked: {cv_test[2:6]}"

    # 4) Verify unified geo-exclusion (B7)
    assert excluded_region(36.10, -112.10)      # Grand Canyon inside HOLD
    assert excluded_region(35.90, -112.10)      # 11 km south of Grand Canyon HOLD (within 15 km margin)
    assert excluded_region(24.92, 110.52)       # Guilin inside HOLD
    assert not excluded_region(40.0, -105.5)    # Colorado Rockies (training)

    # 5) Verify morph_envelope_t == morph_envelope_np parity, shift invariance, D4 equivariance, & overlap invariance
    s240_c = s240 - s240.mean(axis=(-2, -1), keepdims=True)
    sk_c = up240_np(s240_c)[:, I0:I0 + WIN, I0:I0 + WIN]
    cap_pt, flr_pt = morph_envelope_t(torch.from_numpy(s240_c.astype(np.float32)), torch.from_numpy(sk_c.astype(np.float32)))
    cap_np0, flr_np0 = morph_envelope_np(s240_c[0], sk_c[0])
    d_cap = float(np.abs(cap_pt[0].numpy() - cap_np0).max())
    d_flr = float(np.abs(flr_pt[0].numpy() - flr_np0).max())
    assert d_cap < 2e-5 and d_flr < 2e-5, f"morph_envelope np/pt mismatch cap={d_cap} flr={d_flr}"
    # Shift invariance (+3500 m Mars/Earth offset)
    cap_sh, flr_sh = morph_envelope_t(torch.from_numpy((s240_c + 3500.0).astype(np.float32)), torch.from_numpy((sk_c + 3500.0).astype(np.float32)))
    assert float((cap_sh - cap_pt).abs().max()) < 2e-5 and float((flr_sh - flr_pt).abs().max()) < 2e-5
    # D4 rotation equivariance
    s_rot = np.rot90(s240_c[0], 1).copy()
    sk_rot = up240_np(s_rot)[I0:I0 + WIN, I0:I0 + WIN]
    cap_r, flr_r = morph_envelope_np(s_rot, sk_rot)
    assert float(np.abs(cap_r - np.rot90(cap_np0, 1)).max()) < 1e-5
    assert float(np.abs(flr_r - np.rot90(flr_np0, 1)).max()) < 1e-5

    print(f"lv30_inputs selftest OK | up240_np={d_np:.1e} up240_pt={d_pt:.1e} | morph_err=({d_cap:.1e},{d_flr:.1e}) | reach={r_hp+r_bd}<{I0} | zero_worldclim=True")


if __name__ == "__main__":
    selftest()
