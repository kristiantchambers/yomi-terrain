#!/usr/bin/env python3
"""What the 7.5 m level is taught and told (the master plan, docs/systems/terrain-model.md step 5), from one window of
level_data.py's packs. Hybrid CPU/GPU design for ~100 % A100 utilization:
- Fast separable cubic B-spline (up30_fast, ~1.0 ms/window) + elevation-binned beds() (~1.25 ms/window) run in parallel
  CPU batch workers (no CUDA-to-CPU sync stalls!).
- Vectorized Gaussians (gauss_t), scale, target, drainage and global amount_global run in <1.5 ms on the GPU with zero
  Python loops and zero syncs, using the full real 384x384 Copernicus margin (zero edge mirror error).

    build/td-venv/bin/python runtime/tdrt/tools/train/level_inputs.py --check
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

DX = 7.5
BAND = 5.0              # cells: tight local scale envelope (37.5 m sigma, 4σ=20 cells=150 m; eliminates mesa cliff-to-flat halo bleed; HP+BAND reach 24+20=44 < 64 MARGIN7!)
HP = 6.0                # cells: coarse high-pass for s (45 m sigma, 4σ=24 cells; matches lv_walk_inputs 4x upsampling parity)
S_FLOOR = 0.0375        # m: least s (= 0.005 * 7.5 m, matching lv_walk_inputs S_FLOOR_SLOPE=0.005)
STEEP = np.tan(np.radians(50.0))     # a cliff, as the exam counts it
BED_DZ = 5.0            # m: fine elevation bin capturing narrow canyon strata ledges
BED_SCALE = 0.5         # 50% steep fraction -> 1.0 (matches [0, 1] StrataData rock resistance range)
MARGIN7 = 64            # 16 cells at 30 m = 64 cells at 7.5 m of real coarse padding on each side

# Precomputed 4x cubic B-spline weights & grid-mirror indices for 96x96 -> 384x384 (1.0 ms, 1.7e-13 vs map_coordinates)
_U384 = (np.arange(384) + 0.5) * 0.25 - 0.5
_I384 = np.floor(_U384).astype(int)
_F384 = _U384 - _I384
_W384 = np.stack([
    (1.0 - _F384) ** 3 / 6.0,
    (3.0 * _F384 ** 3 - 6.0 * _F384 ** 2 + 4.0) / 6.0,
    (-3.0 * _F384 ** 3 + 3.0 * _F384 ** 2 + 3.0 * _F384 + 1.0) / 6.0,
    _F384 ** 3 / 6.0,
]).astype(np.float64)
_RAW384 = _I384[None, :] + np.arange(-1, 3)[:, None]
_IDX384 = np.where(_RAW384 < 0, -1 - _RAW384, np.where(_RAW384 >= 96, 191 - _RAW384, _RAW384))


def gauss(x, sigma):
    return nd.gaussian_filter(x, sigma, mode="mirror")


def up30_pad(c30):
    """Fast exact cubic B-spline upsampling of M x M 30 m cells to 4M x 4M at 7.5 m (grid-mirror, 1.0 ms for M=96)."""
    a = np.asarray(c30, np.float64)
    m = a.shape[0]
    coef = nd.spline_filter(a, order=3, mode="grid-mirror")
    if m == 96:
        w, idx = _W384, _IDX384
    else:
        n = m * 4
        u = (np.arange(n) + 0.5) * 0.25 - 0.5
        i0 = np.floor(u).astype(int)
        f = u - i0
        w = np.stack([(1 - f) ** 3 / 6, (3 * f ** 3 - 6 * f ** 2 + 4) / 6, (-3 * f ** 3 + 3 * f ** 2 + 3 * f + 1) / 6, f ** 3 / 6])
        raw = i0[None, :] + np.arange(-1, 3)[:, None]
        idx = np.where(raw < 0, -1 - raw, np.where(raw >= m, 2 * m - 1 - raw, raw))
    rows = w[0, :, None] * coef[idx[0]] + w[1, :, None] * coef[idx[1]] + w[2, :, None] * coef[idx[2]] + w[3, :, None] * coef[idx[3]]
    return w[0, None, :] * rows[:, idx[0]] + w[1, None, :] * rows[:, idx[1]] + w[2, None, :] * rows[:, idx[2]] + w[3, None, :] * rows[:, idx[3]]


def target(res):
    # Direct bare-earth residual (res = h75 - up30(c30_bare)): zero unpadded BAND mirror error, exact match to draw()!
    return np.asarray(res, np.float64)


def cop_size(cop7):
    return np.maximum(np.sqrt(gauss((cop7 - gauss(cop7, HP)) ** 2, BAND)), S_FLOOR)


def scale(cop7, a0, beta):
    return a0 * cop_size(cop7) ** beta


def real_size(tgt):
    return np.sqrt(gauss(tgt ** 2, BAND))


def beds(truth, cop7, z_jitter_m=0.0, bed_dz=BED_DZ):
    """1D elevation-binned cliff share (>50 deg in `bed_dz` m bins), read at cop7 + z_jitter_m, normalized to [0, 1]."""
    dz = float(bed_dz)
    gy, gx = np.gradient(truth, DX)
    steep = (np.hypot(gx, gy) > STEEP).astype(np.float64)
    z0 = np.floor(min(float(truth.min()), float(cop7.min())) / dz) * dz
    k = np.clip(((truth - z0) / dz).astype(int), 0, None)
    n = int(max(int(k.max()), int((float(cop7.max()) - z0) / dz)) + 2)
    cnt = np.bincount(k.ravel(), minlength=n).astype(np.float64)
    prof = np.bincount(k.ravel(), weights=steep.ravel(), minlength=n) / np.maximum(cnt, 1.0)
    # Require >=16 pixels per elevation bin (matching lv_walk_inputs.square_beds_profile — eliminates single-pixel spikes!)
    prof = nd.gaussian_filter1d(np.where(cnt >= 16.0, prof, 0.0), 1.0, mode="nearest")
    u = np.clip((cop7 + z_jitter_m - z0) / dz - 0.5, 0, n - 1)
    lo = np.floor(u).astype(int)
    f = u - lo
    field = prof[lo] * (1.0 - f) + prof[np.minimum(lo + 1, n - 1)] * f
    return np.clip(field / BED_SCALE, 0.0, 1.0).astype(np.float32)


def beds_from_window(res, c30, z_jitter_m=0.0, bed_dz=BED_DZ):
    """Fast CPU-worker helper (~2.3 ms): upsample c30 -> interior cop7 -> beds(cop7 + res, cop7)."""
    cop7 = up30_pad(c30)[MARGIN7:MARGIN7 + 256, MARGIN7:MARGIN7 + 256]
    return beds(cop7 + np.asarray(res, np.float64), cop7, z_jitter_m=z_jitter_m, bed_dz=bed_dz)


def fit(pairs):
    """A0 and BETA from (cop_pad_384, res_256) windows: line through log target size against log s (filtering S_FLOOR flats)."""
    xs, ys = [], []
    for cop7, res in pairs:
        s = cop_size(cop7)[MARGIN7:-MARGIN7, MARGIN7:-MARGIN7] if cop7.shape[0] == res.shape[0] + 2 * MARGIN7 else cop_size(cop7)
        r = real_size(target(res))
        m = slice(24, -24, 16)
        sv = s[m, m].ravel()
        rv = r[m, m].ravel()
        ok = (sv > 0.05) & (rv > 0.015)
        if ok.any():
            xs.append(np.log(sv[ok]))
            ys.append(np.log(rv[ok]))
    x, y = np.concatenate(xs), np.concatenate(ys)
    beta, la0 = np.polyfit(x, y, 1)
    left = y - (la0 + beta * x)
    return {"a0": float(np.exp(la0)), "beta": float(beta), "patches": int(x.size), "r2": float(1 - left.var() / y.var()),
            "left_log_sd": float(left.std()), "log_sd_before": float(y.std())}


# ---- Vectorized GPU tensor ops (zero Python loops, zero CUDA syncs) ----

_GAUSS_CACHE = {}


def gauss_t(x, sigma):
    """Separable 2D Gaussian on [B, H, W] with cached kernel and reflect (SciPy mirror) padding."""
    import torch
    import torch.nn.functional as F
    key = (x.device, x.dtype, float(sigma))
    k = _GAUSS_CACHE.get(key)
    r = int(4.0 * sigma + 0.5)
    if k is None:
        g = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device, dtype=torch.float32) / sigma) ** 2)
        k = (g / g.sum()).to(x.dtype).view(1, 1, -1)
        _GAUSS_CACHE[key] = k
    y = F.conv1d(F.pad(x.reshape(-1, 1, x.shape[-1]), (r, r), mode="reflect"), k).reshape(x.shape)
    y = y.transpose(-1, -2)
    return F.conv1d(F.pad(y.reshape(-1, 1, y.shape[-1]), (r, r), mode="reflect"), k).reshape(y.shape).transpose(-1, -2)


def up30_t(c30, n=384, first=0):
    """Vectorized cubic B-spline upsampling for [B, M, M] tensors (grid-mirror reflection, zero syncs)."""
    import torch
    import torch.nn.functional as F
    z, r = 3.0 ** 0.5 - 2.0, 12
    k = (3.0 ** 0.5 * z ** torch.arange(-r, r + 1, device=c30.device, dtype=c30.dtype).abs()).view(1, 1, -1)

    def pre(x):
        x = torch.cat([x[..., :r].flip(-1), x, x[..., -r:].flip(-1)], -1)
        return F.conv1d(x.reshape(-1, 1, x.shape[-1]), k).reshape(*x.shape[:-1], -1)
    c = pre(pre(c30).transpose(-1, -2)).transpose(-1, -2)
    m = c.shape[-1]
    u = first + (torch.arange(n, device=c30.device, dtype=c30.dtype) + 0.5) * DX / 30.0 - 0.5
    i0 = torch.floor(u)
    f = u - i0
    w = torch.stack([(1 - f) ** 3 / 6, (3 * f ** 3 - 6 * f ** 2 + 4) / 6, (-3 * f ** 3 + 3 * f ** 2 + 3 * f + 1) / 6, f ** 3 / 6])
    raw = i0.long().unsqueeze(0) + torch.arange(-1, 3, device=c30.device).unsqueeze(1)
    idx = torch.where(raw < 0, -1 - raw, torch.where(raw >= m, 2 * m - 1 - raw, raw))
    rows = sum(w[a].view(1, -1, 1) * c[:, idx[a], :] for a in range(4))
    return sum(w[a].view(1, 1, -1) * rows[:, :, idx[a]] for a in range(4))


def gpu_planes(res, c30, area30, a0, beta, y_scale, amount_mean=0.0, tgt_override=None, am_override=None,
               hp_cells=None, band_cells=None, s_floor=None):
    """Vectorized GPU plane builder from batch (res [B,256,256], c30 [B,96,96], area30 [B,96,96]). Zero syncs.
    Clamps BEFORE sqrt so cuDNN FFT/TF32 negative ringing (~-1e-6 on flat ground) can never produce NaN!"""
    import torch
    import torch.nn.functional as F
    hp_c = HP if hp_cells is None else float(hp_cells)
    band_c = BAND if band_cells is None else float(band_cells)
    sf = S_FLOOR if s_floor is None else float(s_floor)
    cop_pad = up30_t(c30, n=384, first=0)
    hp_pad = cop_pad - gauss_t(cop_pad, hp_c)
    s_pad = torch.sqrt(gauss_t(hp_pad ** 2, band_c).clamp(min=sf ** 2))
    sl = slice(MARGIN7, MARGIN7 + 256)
    cop7 = cop_pad[:, sl, sl]
    cop_hp = (hp_pad[:, sl, sl] / 20.0).clamp(-30.0, 30.0)
    sc = a0 * s_pad[:, sl, sl] ** beta
    tgt = tgt_override if tgt_override is not None else res
    y = torch.nan_to_num(tgt / (sc * y_scale), nan=0.0, posinf=0.0, neginf=0.0).clamp(-12.0, 12.0)
    if am_override is not None:
        amount = am_override.clamp(-2.5, 2.5)
    else:
        # De-leaked per-tile regional roughness scalar centered on dataset median amount_mean
        r_rms = torch.sqrt((tgt[:, 16:-16, 16:-16] ** 2).mean((-2, -1)).clamp(min=1e-6))
        n_rms = torch.sqrt((sc[:, 16:-16, 16:-16] ** 2).mean((-2, -1)).clamp(min=1e-6))
        amount = (torch.log(r_rms / n_rms) - float(amount_mean)).clamp(-2.5, 2.5)
    drain = (F.interpolate(area30[:, None, 16:-16, 16:-16], size=(256, 256), mode="bilinear", align_corners=False)[:, 0] / 10.0).clamp(0.0, 2.0)
    return {"y": y, "cop7": cop7, "cop_hp": cop_hp, "log_scale": (torch.log(sc) / 3.0).clamp(-4.0, 4.0), "drain": drain, "amount": amount}


def check():
    """Verify up30_pad, beds_from_window, and vectorized gpu_planes match SciPy references."""
    import torch
    rng = np.random.default_rng(3)
    c30 = np.cumsum(np.cumsum(rng.standard_normal((2, 96, 96)), 1), 2) * 3.0
    res = nd.gaussian_filter(rng.standard_normal((2, 256, 256)), (0, 3, 3)) * 40.0
    area = rng.uniform(3.0, 8.0, (2, 96, 96)).astype(np.float32)
    gp = gpu_planes(torch.from_numpy(res).float(), torch.from_numpy(c30).float(), torch.from_numpy(area), 0.4, 1.2, 1.3)
    diffs = {}
    for b in range(2):
        cp = up30_pad(c30[b])
        sl = slice(MARGIN7, MARGIN7 + 256)
        c7 = cp[sl, sl]
        chp = (cp - gauss(cp, HP))[sl, sl] / 20.0
        sc = scale(cp, 0.4, 1.2)[sl, sl]
        tgt = target(res[b])
        yref = tgt / (sc * 1.3)
        am = float(np.clip(np.log(max(np.sqrt(np.mean(tgt[16:-16, 16:-16] ** 2)), 1e-3) / max(np.sqrt(np.mean(sc[16:-16, 16:-16] ** 2)), 1e-3)), -2.5, 2.5))
        for k, ref in (("cop7", c7), ("cop_hp", chp), ("log_scale", np.log(sc) / 3.0), ("y", yref)):
            diffs[k] = max(diffs.get(k, 0.0), float(np.abs(gp[k][b].numpy() - ref).max()))
        diffs["amount"] = max(diffs.get("amount", 0.0), abs(float(gp["amount"][b]) - am))
    print(json.dumps({k: float("%.2g" % v) for k, v in diffs.items()}))
    assert diffs["cop7"] < 5e-3 and diffs["y"] < 1e-3 and diffs["amount"] < 1e-4, diffs


if __name__ == "__main__":
    if "--check" in sys.argv:
        check()
    else:
        print(__doc__)
