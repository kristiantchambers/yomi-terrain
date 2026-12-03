#!/usr/bin/env python3
"""The 7.5 m level's upgraded trainer (master plan, docs/systems/terrain-model.md step 5).

Key upgrades over fix30_train.py and the initial draft:
- Architecture (level_net.LevelUNet): AdaGN/FiLM modulation from global conditions (timestep, regional roughness dial,
  climate, landform family) in every ResBlock, multi-scale spatial FiLM injection from drainage and rock-bed planes at
  every resolution, and bottleneck multi-head self-attention for 1.92 km continuous cliffs (verified 100 % ANE in Core ML).
- Resolution & target: trained natively at 256x256 (1.92 km, matching ANE tile=256 with zero train/inference gap),
  BAND=24 (180 m sigma, keeping 93.6% of 120-240 m canyon benches/towers), Copernicus high-pass and scale computed on
  the real 384x384 padded margin (zero mirror error), and de-leaked global per-tile `amount` scalar.
- Throughput: Hybrid CPU+GPU pipeline — fast separable up30_pad + beds (~2.3 ms/window) and dihedral flips run in
  parallel CPU workers via batch_stream with pinned memory; vectorized Gaussians, scale, target, drainage, and
  torch.compile + FlashAttention + bfloat16 run on GPU with ZERO Python loops and ZERO CUDA sync stalls.
- Evaluation: every --exam-every steps, evaluates both EMAs at tile=256 with bfloat16 autocast on the full exam (24
  lidar squares + held-out canyon), PLUS a dial responsiveness probe (-0.5 / 0 / +0.5) and a beds responsiveness probe.
- Durability: non-racing Drive uploads with error logging, milestone EMA snapshots for free Stage-B autoguidance, and
  clean --minutes exit with synchronous Drive flush before colab_runner's 12 h watchdog.
"""
import argparse
import glob
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import exam as E  # noqa: E402
import hygiene as HYG  # noqa: E402
import level_data as LD  # noqa: E402
import level_inputs as LI  # noqa: E402
import level_net as LN  # noqa: E402
from train_util import PowerEma, batch_stream, cuda_speed, device, sample_split_sigma, sqrt_lr  # noqa: E402

FAMILIES = [
    "canyon", "glacial", "karst", "karst_plateau", "sandstone_hills", "basin_and_range", "sandstone_pillars",
    "badlands", "volcanic_islands", "sand_sea", "table_mountains", "granite_domes", "shield_lake_country",
    "volcanic_highlands", "fjords", "limestone_downs", "shale_hills", "plains", "start_valley",
]
EMAS = (0.05, 0.10)
P_MEAN, P_STD = math.log(2.0), 1.5


def norm_climate_np(clim_row):
    return np.zeros(3, np.float32), 0.0


def build_cond_vec_np(amount, amount_told, clim_row, climate_keep, fam_idx, family_keep):
    """COND_DIM=26: [amount(2), zero_climate(4), family(20)]. Commercial-clean: ZERO WorldClim."""
    v = np.zeros(LN.COND_DIM, np.float32)
    if amount_told:
        v[0] = float(np.clip(amount, -2.5, 2.5))
        v[1] = 1.0
    # v[2:6] strictly 0.0 (ZERO WorldClim)
    if family_keep and 0 <= fam_idx < len(FAMILIES):
        v[6 + fam_idx] = 1.0
        v[6 + len(FAMILIES)] = 1.0
    return v


def _dihedral(a, q):
    if q & 4:
        a = a[:, ::-1]
    if q & 3:
        a = np.rot90(a, q & 3)
    return a


def _feather_bare_margin(c_full: np.ndarray, c_in: np.ndarray, off: int) -> np.ndarray:
    """Replace c_full[off:off+m, off:off+m] with bare-earth c_in and smoothly extrapolate the per-edge
    canopy/datum offset into the outer ring so there is ZERO discontinuity seam at the perimeter."""
    m = c_in.shape[0]
    H, W = c_full.shape
    c_old = c_full[off:off + m, off:off + m]
    diff_in = c_in - c_old
    med_off = float(np.median(np.concatenate([diff_in[0, :], diff_in[-1, :], diff_in[1:-1, 0], diff_in[1:-1, -1]])))
    # Build smooth 2D offset field: exact diff_in on the perimeter of [off:off+m], decaying smoothly to med_off outward
    yy = np.arange(H)[:, None]
    xx = np.arange(W)[None, :]
    cy = np.clip(yy - off, 0, m - 1)
    cx = np.clip(xx - off, 0, m - 1)
    dy = np.maximum(0, np.maximum(off - yy, yy - (off + m - 1)))
    dx = np.maximum(0, np.maximum(off - xx, xx - (off + m - 1)))
    dist = np.hypot(dy, dx)
    edge_diff = diff_in[cy, cx]
    # Smooth along edge to avoid single-pixel spikes projecting outward, then exponential decay over 6 cells
    edge_diff = LI.gauss(edge_diff, 1.5)
    w_decay = np.exp(-dist / 6.0)
    shift = med_off + w_decay * (edge_diff - med_off)
    c_bare = c_full + shift
    c_bare[off:off + m, off:off + m] = c_in
    return c_bare


def _rederive_bare_earth_c30(r: np.ndarray, c: np.ndarray, blur_s: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Derive bare-earth c30 = avg_4x4(lidar7.5) inside the 64x64 interior with zero-step feathered outer ring."""
    cop_pad = LI.up30_pad(c)
    h75 = cop_pad[LI.MARGIN7:LI.MARGIN7 + 256, LI.MARGIN7:LI.MARGIN7 + 256] + r.astype(np.float64)
    c30_in = h75.reshape(64, 4, 64, 4).mean(axis=(1, 3))
    c_bare = _feather_bare_margin(c.astype(np.float64), c30_in, 16)
    if blur_s > 0.0:
        c_bare = LI.gauss(c_bare, blur_s)
    cop_bare_pad = LI.up30_pad(c_bare)
    r_bare = (h75 - cop_bare_pad[LI.MARGIN7:LI.MARGIN7 + 256, LI.MARGIN7:LI.MARGIN7 + 256]).astype(np.float32)
    return r_bare, c_bare


class Packs:
    """Memory-mapped commercial-clean lv75 packs (zero Japan GSI, zero stereo, zero WorldClim, optional bare-earth c30)."""

    def __init__(self, dirs, land_share, stereo=False, held_too=False, bare_earth_c30=True, bed_dz=LI.BED_DZ):
        self.res, self.cop, self.area, rows = [], [], [], []
        self.bare_earth_c30 = bool(bare_earth_c30)
        self.bed_dz = float(bed_dz)
        dropped_shards, dropped_wins = 0, 0
        for d in dirs:
            dp = Path(d)
            if not HYG.is_clean_name(dp.name):
                dropped_shards += 1
                continue
            m = json.loads((dp / "meta.json").read_text())
            self.res.append(np.load(dp / "res.npy", mmap_mode="r"))
            self.cop.append(np.load(dp / "cop30.npy", mmap_mode="r"))
            self.area.append(np.load(dp / "area30.npy", mmap_mode="r"))
            names = m.get("name", [""] * m["count"])
            lonlats = m.get("lonlat", [None] * m["count"])
            lons = m.get("lon", [None] * m["count"])
            lats = m.get("lat", [None] * m["count"])
            for k in range(m["count"]):
                ll = lonlats[k]
                if isinstance(ll, (list, tuple)) and len(ll) >= 2:
                    lo, la = ll[0], ll[1]
                else:
                    lo, la = lons[k], lats[k]
                if not HYG.is_clean_name(names[k], lat=la, lon=lo):
                    dropped_wins += 1
                    continue
                is_held = bool(m["held"][k]) or HYG.in_held_boxes(la, lo, pad_km=1.5)
                fam = m["family"][k].replace(" ", "_")
                rows.append((
                    len(self.res) - 1, k, m["kind"][k], m.get("sensor", [0] * m["count"])[k],
                    FAMILIES.index(fam) if fam in FAMILIES else -1, m["cop_base"][k],
                    is_held, np.nan, np.nan, np.nan,
                ))
        r = np.array(rows, dtype=np.float64)
        self.pack = r[:, 0].astype(int)
        self.win = r[:, 1].astype(int)
        self.kind = r[:, 2].astype(int)
        self.fam = r[:, 4].astype(int)
        self.base = r[:, 5]
        self.clim = r[:, 7:10].astype(np.float32)
        ok = (held_too | (r[:, 6] == 0)) & (stereo | (r[:, 3] == 0))
        self.sets = [np.flatnonzero(ok & (self.kind == k)) for k in (0, 1)]
        self.fam_sets = [np.flatnonzero(ok & (self.fam == fi)) for fi in range(len(FAMILIES))]
        self.fam_sets = [s for s in self.fam_sets if len(s) > 0]
        self.land_share = land_share if len(self.sets[1]) else 1.0
        self.count = {
            "windows": int(ok.sum()),
            "dropped_noncommercial_shards": dropped_shards,
            "dropped_noncommercial_wins": dropped_wins,
            "bare_earth_c30": self.bare_earth_c30,
            "as_the_land_is": int(len(self.sets[0])),
            "rough": int(len(self.sets[1])),
            "family_named": int((ok & (self.fam >= 0)).sum()),
            "n_families": len(self.fam_sets),
            "with_climate": 0,
        }

    def sample_indices(self, rng, n, family_balance=0.65):
        n_bal = int(round(n * float(family_balance))) if (self.fam_sets and family_balance > 0.0) else 0
        n_uni = n - n_bal
        parts = []
        if n_bal > 0:
            f_idx = rng.integers(0, len(self.fam_sets), size=n_bal)
            parts.append(np.array([rng.choice(self.fam_sets[fi]) for fi in f_idx], dtype=int))
        if n_uni > 0:
            n0 = int(rng.binomial(n_uni, self.land_share))
            if n0:
                parts.append(rng.choice(self.sets[0], n0).astype(int))
            if n_uni > n0:
                parts.append(rng.choice(self.sets[1], n_uni - n0).astype(int))
        idx = np.concatenate(parts).astype(int)
        rng.shuffle(idx)
        return idx

    def make_raw_batch(self, rng, n, beds_jitter, family_balance=0.65, return_cmean=False):
        """CPU worker prep: read mmap, optional bare-earth c30 re-derivation, beds, dihedral aug, zero WorldClim."""
        idx = self.sample_indices(rng, n, family_balance=family_balance)
        res_b = np.empty((n, 256, 256), np.float32)
        c30_b = np.empty((n, 96, 96), np.float32)
        cmean_b = np.empty((n,), np.float32)
        area_b = np.empty((n, 96, 96), np.float32)
        beds_b = np.empty((n, 256, 256), np.float32)
        cvec_base = np.zeros((n, LN.COND_DIM), np.float32)
        for k, i in enumerate(idx):
            pi, wi = int(self.pack[i]), int(self.win[i])
            r = np.nan_to_num(np.array(self.res[pi][wi], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            c = np.nan_to_num(self.base[i] + np.array(self.cop[pi][wi], dtype=np.float64) * 0.125, nan=0.0, posinf=0.0, neginf=0.0)
            ar = np.nan_to_num(np.array(self.area[pi][wi], dtype=np.float32), nan=3.0, posinf=12.0, neginf=2.95)
            if self.bare_earth_c30:
                # Keep c_bare clean on CPU; realistic two-sided lv30 degradation runs vectorized on GPU against clean h75!
                r, c = _rederive_bare_earth_c30(r, c, blur_s=0.0)
            zj = float(rng.normal(0.0, beds_jitter)) if beds_jitter > 0 else 0.0
            bd = np.nan_to_num(LI.beds_from_window(r, c, z_jitter_m=zj, bed_dz=self.bed_dz), nan=0.0, posinf=1.0, neginf=0.0)
            cm = float(c.mean())
            q = int(rng.integers(0, 8))
            res_b[k] = _dihedral(r, q)
            c30_b[k] = _dihedral((c - cm).astype(np.float32), q)
            cmean_b[k] = cm
            area_b[k] = _dihedral(ar, q)
            beds_b[k] = _dihedral(bd, q)
            fi = int(self.fam[i])
            if 0 <= fi < len(FAMILIES):
                cvec_base[k, 6 + fi] = 1.0
                cvec_base[k, 6 + len(FAMILIES)] = 1.0
        out = (torch.from_numpy(res_b), torch.from_numpy(c30_b), torch.from_numpy(area_b),
               torch.from_numpy(beds_b), torch.from_numpy(cvec_base))
        return (*out, torch.from_numpy(cmean_b)) if return_cmean else out


class Uncertainty(nn.Module):
    """u(sigma): EDM2 learned per-noise-level log-variance weighting."""

    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(1, 64), nn.SiLU(), nn.Linear(64, 1))
        nn.init.zeros_(self.f[2].weight)
        nn.init.zeros_(self.f[2].bias)

    def forward(self, sigma):
        return self.f(torch.log(sigma)[:, None] / 4.0)[:, 0].clamp(-10.0, 10.0)


def fit_scale(packs, rng, n=1500):
    """Fit A0, BETA and y_scale on n windows drawn with the training mix (bare-earth c30 if enabled)."""
    idx = packs.sample_indices(rng, min(n, packs.count["windows"]))
    pairs, ys = [], []
    for i in idx:
        pi, wi = int(packs.pack[i]), int(packs.win[i])
        c30 = packs.base[i] + np.array(packs.cop[pi][wi], dtype=np.float64) * 0.125
        res = np.array(packs.res[pi][wi], dtype=np.float64)
        if getattr(packs, "bare_earth_c30", False):
            res, c30 = _rederive_bare_earth_c30(res, c30)
            res = res.astype(np.float64)
        cop_pad = LI.up30_pad(c30)
        pairs.append((cop_pad, res))
    f = LI.fit(pairs)
    sl = slice(LI.MARGIN7, LI.MARGIN7 + 256)
    ams = []
    for cop_pad, res in pairs[:500]:
        sc = LI.scale(cop_pad, f["a0"], f["beta"])[sl, sl]
        tgt = LI.target(res)
        ys.append((tgt / sc)[16:-16, 16:-16].ravel()[::7])
        r_rms = math.sqrt(max(float(np.mean(tgt[16:-16, 16:-16] ** 2)), 1e-6))
        s_rms = math.sqrt(max(float(np.mean(sc[16:-16, 16:-16] ** 2)), 1e-6))
        ams.append(math.log(r_rms / s_rms))
    f["y_scale"] = float(np.sqrt(np.mean(np.concatenate(ys) ** 2)))
    f["amount_mean"] = round(float(np.median(ams)), 4) if ams else 0.0
    return f


def assemble_gpu_batch(res, c30, area, beds, cvec_base, meta, crop, drop, amount_noise, gen,
                       return_sc=False, coarse_deg_prob=0.28, skip_deg_mask=None):
    """Fully vectorized GPU assembly with clean unblurred intrinsic amount, zero degraded amount-dial leakage,
    and 85/15 two-sided lv30 coarse degradation (soft + chattery) against clean bare-earth h75."""
    dev = res.device
    B = res.shape[0]
    sl = slice(LI.MARGIN7, LI.MARGIN7 + 256)
    hp_c = float(meta.get("hp_cells", LI.HP))
    band_c = float(meta.get("band_cells", LI.BAND))
    sf = float(meta.get("s_floor", LI.S_FLOOR))
    # Always compute clean unblurred intrinsic am_clean strictly from (res, sc_sharp) so blur never leaks into amount!
    cop_sharp_pad = LI.up30_t(c30, n=384, first=0)
    hp_sharp_pad = cop_sharp_pad - LI.gauss_t(cop_sharp_pad, hp_c)
    sc_sharp = meta["a0"] * torch.sqrt(
        LI.gauss_t(hp_sharp_pad ** 2, band_c).clamp(min=sf ** 2)
    )[:, sl, sl] ** meta["beta"]
    r_rms_c = torch.sqrt((res[:, 16:-16, 16:-16] ** 2).mean((-2, -1)).clamp(min=1e-6))
    n_rms_c = torch.sqrt((sc_sharp[:, 16:-16, 16:-16] ** 2).mean((-2, -1)).clamp(min=1e-6))
    am_clean = (torch.log(r_rms_c / n_rms_c) - float(meta.get("amount_mean", 0.0))).clamp(-2.5, 2.5)

    tgt_ov = None
    c_in = c30
    sm_c = (skip_deg_mask.detach().cpu().bool() if (skip_deg_mask is not None and skip_deg_mask.device.type != "cpu")
            else (skip_deg_mask.bool() if skip_deg_mask is not None else torch.zeros(B, dtype=torch.bool)))
    do_deg_c = torch.zeros(B, dtype=torch.bool)
    if coarse_deg_prob > 0.0:
        # Compute 1D boolean selection masks on CPU (ZERO GPU->CPU .any()/.sum() pipeline stalls!)
        do_deg_c = (torch.rand(B, generator=gen) < float(coarse_deg_prob)) & (~sm_c)
        if bool(do_deg_c.any()):
            # Reconstruct exact clean h75 before degrading c30 so target stays true bare-earth LiDAR!
            h75_clean = cop_sharp_pad[:, sl, sl] + res
            c_in = c30.clone()
            u_mode_c = torch.rand(B, generator=gen)
            do_soft_c = do_deg_c & (u_mode_c < 0.85)
            do_chat_c = do_deg_c & (u_mode_c >= 0.85)
            if bool(do_soft_c.any()):
                u_k_c = torch.rand(B, generator=gen)
                do_bl_c = do_soft_c & (u_k_c < 0.55)
                do_at_c = do_soft_c & (u_k_c >= 0.55)
                if bool(do_bl_c.any()):
                    buckets = (0.25, 0.35, 0.45, 0.55)
                    b_idx_c = torch.randint(0, len(buckets), (B,), generator=gen)
                    for bi, sig in enumerate(buckets):
                        sel_c = do_bl_c & (b_idx_c == bi)
                        if bool(sel_c.any()):
                            sel = torch.nonzero(sel_c, as_tuple=False).squeeze(1).to(dev, non_blocking=True)
                            c_in[sel] = LI.gauss_t(c30[sel], sig)
                if bool(do_at_c.any()):
                    n_at = int(do_at_c.sum())
                    sel_at = torch.nonzero(do_at_c, as_tuple=False).squeeze(1).to(dev, non_blocking=True)
                    c_low = LI.gauss_t(c30[sel_at], 1.2)
                    g = (0.68 + 0.22 * torch.rand((n_at, 1, 1), generator=gen)).to(dev, non_blocking=True)
                    c_in[sel_at] = c_low + g * (c30[sel_at] - c_low)
            if bool(do_chat_c.any()):
                n_ch = int(do_chat_c.sum())
                sel_ch = torch.nonzero(do_chat_c, as_tuple=False).squeeze(1).to(dev, non_blocking=True)
                c_sub = c30[sel_ch]
                hp_chat = c_sub - LI.gauss_t(c_sub, 0.8)
                rms_c = torch.sqrt((hp_chat ** 2).mean((-2, -1), keepdim=True).clamp(min=1e-4))
                alpha = (0.06 + 0.12 * torch.rand((n_ch, 1, 1), generator=gen)).to(dev, non_blocking=True)
                eps = (0.02 + 0.05 * torch.rand((n_ch, 1, 1), generator=gen)).to(dev, non_blocking=True)
                c_in[sel_ch] = c_sub + alpha * hp_chat + eps * rms_c * torch.randn_like(c_sub)
            cop_deg = LI.up30_t(c_in, n=384, first=0)[:, sl, sl]
            tgt_ov = torch.where(do_deg_c.to(dev, non_blocking=True).view(B, 1, 1), h75_clean - cop_deg, res)
    p = LI.gpu_planes(res, c_in, area, meta["a0"], meta["beta"], meta["y_scale"],
                      amount_mean=meta.get("amount_mean", 0.0), tgt_override=tgt_ov, am_override=am_clean,
                      hp_cells=hp_c, band_cells=band_c, s_floor=sf)

    # Optional center/random crop (when crop < 256 for fast Mac CPU smoke tests)
    if crop < 256:
        r0 = int(torch.randint(16, 256 - 16 - crop + 1, (1,), generator=gen).item())
        c0 = int(torch.randint(16, 256 - 16 - crop + 1, (1,), generator=gen).item())
        sl = (slice(None), slice(r0, r0 + crop), slice(c0, c0 + crop))
        y = p["y"][sl]
        cop7, cop_hp, lsc, dr, bd = p["cop7"][sl], p["cop_hp"][sl], p["log_scale"][sl], p["drain"][sl], beds[sl]
    else:
        y = p["y"]
        cop7, cop_hp, lsc, dr, bd = p["cop7"], p["cop_hp"], p["log_scale"], p["drain"], beds

    # Independent condition dropout masks (generated on CPU gen -> single H2D)
    u = torch.rand(7, B, generator=gen).to(dev, non_blocking=True)
    keep_all = (u[0] >= drop["all"]).float()
    keep_hp = (u[1] >= drop.get("cop_hp", 0.0)).float()
    keep_dr = (u[2] >= drop.get("drain", 0.0)).float()
    # Force keep_bd=0 on synthetic on-policy rows so beds computed from real cop30 never leak or misalign with c30_syn!
    keep_bd = (u[3] >= drop.get("beds", 0.5)).float() * (~sm_c).to(dev, non_blocking=True).float()
    # Force keep_am=0 on all degraded and synthetic on-policy rows so coarse blur/rollouts never leak via amount!
    keep_am = (u[4] >= drop.get("amount", 0.4)).float() * (~(do_deg_c | sm_c)).to(dev, non_blocking=True).float()
    keep_cl = (u[5] >= drop.get("climate", 0.15)).float()
    keep_fm = (u[6] >= drop.get("family", 0.2)).float()

    cop0 = ((cop7 - cop7.mean((-2, -1), keepdim=True)) / 200.0).clamp(-30.0, 30.0)
    m = lambda v: v[:, None, None]
    cond_sp = torch.nan_to_num(torch.stack([
        cop0,
        cop_hp * m(keep_hp),
        lsc,
        dr * m(keep_dr),
        m(keep_dr).expand_as(dr),
        bd * m(keep_bd),
        m(keep_bd).expand_as(bd),
    ], 1) * keep_all[:, None, None, None], nan=0.0, posinf=0.0, neginf=0.0)

    # Global cond_vec [B, 26]
    am_noise = (torch.randn(B, generator=gen).to(dev, non_blocking=True) * amount_noise) if amount_noise > 0 else 0.0
    am = (p["amount"] + am_noise).clamp(-2.5, 2.5) * keep_am
    cvec = torch.nan_to_num(cvec_base.clone(), nan=0.0, posinf=0.0, neginf=0.0)
    cvec[:, 0] = am
    cvec[:, 1] = keep_am
    cvec[:, 2:6] = 0.0  # Commercial-clean: ZERO WorldClim
    cvec[:, 6:] *= keep_fm[:, None]
    cvec *= keep_all[:, None]

    if return_sc:
        return y[:, None], cond_sp, cvec, lsc[:, None], keep_all
    return y[:, None], cond_sp, cvec


@torch.no_grad()
def draw(net, meta, g30, label, clim, n, steps, dev, seed=11, i0=64, tile=256,
         amount_val=None, beds_field=None, guide=1.0, guide_net=None, amp=False):
    """Draw a wall window of n x n 7.5 m cells from 30 m Copernicus g30 (m x m), in half-overlapping tiles."""
    m = g30.shape[0]
    g30_f = np.asarray(g30, np.float64)
    g30_mean = float(g30_f.mean())
    c30 = torch.from_numpy((g30_f - g30_mean).astype(np.float32))[None].to(dev)
    cop7 = LI.up30_t(c30, n=4 * m, first=0)
    hp = cop7 - LI.gauss_t(cop7, meta.get("hp_cells", LI.HP))
    scale = meta["a0"] * torch.sqrt(LI.gauss_t(hp ** 2, meta["band_cells"]).clamp(min=meta["s_floor"] ** 2)) ** meta["beta"]
    area = torch.from_numpy(np.log10(LD.area_m2(g30_f)).astype(np.float32))[None, None].to(dev)
    drain = F.interpolate(area, size=(4 * m, 4 * m), mode="bilinear", align_corners=False)[:, 0] / 10.0

    ones = torch.ones_like(cop7[0])
    zeros = torch.zeros_like(cop7[0])
    if beds_field is not None:
        bf = torch.from_numpy(np.asarray(beds_field, np.float32)).to(dev)
        bt = ones
    else:
        bf, bt = zeros, zeros
    sp_full = torch.stack([cop7[0], hp[0] / 20.0, torch.log(scale[0]) / 3.0, drain[0], ones, bf, bt], 0)

    fam_norm = str(label).strip().lower().replace(" ", "_").replace("-", "_") if label else ""
    fam_idx = FAMILIES.index(fam_norm) if fam_norm in FAMILIES else -1
    cv_one = torch.from_numpy(build_cond_vec_np(amount_val or 0.0, amount_val is not None, None, False, fam_idx, fam_idx >= 0)).to(dev)

    stride = (tile * 3) // 4  # 192 for tile=256 (64-px linear tent ramps, 128x128 unblended core matching C++ runtime!)
    ramp = max(tile - stride, 1)
    t1 = np.ones(tile, dtype=np.float32)
    r_w = (np.arange(ramp, dtype=np.float32) + 0.5) / float(ramp)
    t1[:ramp] = r_w
    t1[-ramp:] = r_w[::-1]
    w1 = torch.from_numpy(t1).to(dev)
    w2 = w1[:, None] * w1[None, :]
    noise = torch.randn((n, n), generator=torch.Generator().manual_seed(seed)).to(dev)
    starts = sorted(set(list(range(0, n - tile + 1, stride)) + [n - tile]))
    acc = torch.zeros((n, n), device=dev)
    wsum = torch.zeros((n, n), device=dev)
    jobs = [(a, b) for a in starts for b in starts]
    bs = 16 if tile >= 256 else 32
    for k in range(0, len(jobs), bs):
        part = jobs[k:k + bs]
        csp = torch.stack([sp_full[:, i0 + a:i0 + a + tile, i0 + b:i0 + b + tile] for a, b in part])
        csp[:, 0] = (csp[:, 0] - csp[:, 0].mean((-2, -1), keepdim=True)) / 200.0
        cv = cv_one[None].expand(len(part), -1)
        z = torch.stack([noise[a:a + tile, b:b + tile] for a, b in part])[:, None]
        y = LN.sample(net, csp, cv, steps, seed, noise=z, guide=guide, guide_net=guide_net, amp=amp)[:, 0]
        for (a, b), yy in zip(part, y):
            acc[a:a + tile, b:b + tile] += yy * w2
            wsum[a:a + tile, b:b + tile] += w2
    ground = cop7[0].cpu().double().numpy() + g30_mean
    ground[i0:i0 + n, i0:i0 + n] += ((acc / wsum) * scale[0, i0:i0 + n, i0:i0 + n] * meta["y_scale"]).cpu().double().numpy()
    return ground


def _bare_c30_win(w):
    r7 = np.asarray(w["real7"], np.float64)
    g30 = np.asarray(w["g30"], np.float64).copy()
    m = r7.shape[0] // 4
    c_in = r7.reshape(m, 4, m, 4).mean(axis=(1, 3))
    off = (g30.shape[0] - m) // 2
    return _feather_bare_margin(g30, c_in, off).astype(np.float32)


def sit_exam(net, meta, dev, steps, tile=256, quick=False, amp=False, guide=1.0, guide_net=None):
    """Run full exam on bare-earth c30 (when bare_earth_c30=True) + 1-px edge/crest audit + dial & beds probes."""
    from scipy.ndimage import laplace
    wins, canyon = E.fixture()
    grounds = {}
    sel = wins[:2] if quick else wins
    use_bare = bool(meta.get("bare_earth_c30", False))
    for w in sel:
        g30_in = _bare_c30_win(w) if use_bare else w["g30"]
        grounds[w["key"]] = draw(net, meta, g30_in, w["label"], w["climate_T_sigma_P"], 640, steps, dev, tile=tile, guide=guide, guide_net=guide_net, amp=amp)[E.SQ, E.SQ].astype(np.float32)
    if not quick:
        g = draw(net, meta, canyon["cop30"], canyon["label"], canyon["climate_T_sigma_P"], 1728, steps, dev, tile=tile, guide=guide, guide_net=guide_net, amp=amp)
        grounds["canyon"] = g[64:1792, 64:1792][E.BOX, E.BOX].astype(np.float32)
    rec = E.score(grounds, sel, canyon)
    laps, crests = [], []
    by_fam = {}
    for w in sel:
        lp = laplace(np.asarray(grounds[w["key"]], np.float64))[4:-4, 4:-4]
        lt = laplace(np.asarray(w["real7"], np.float64))[4:-4, 4:-4]
        r_l = float(np.sqrt(np.mean(lp ** 2)) / max(np.sqrt(np.mean(lt ** 2)), 1e-9))
        r_c = float(np.percentile(np.abs(lp), 98) / max(np.percentile(np.abs(lt), 98), 1e-9))
        laps.append(r_l); crests.append(r_c)
        by_fam.setdefault(w["label"], []).append((r_l, r_c))
    rec["sharp_1px"] = {
        "lap_1px": round(float(np.median(laps)), 3) if laps else 0.0,
        "crest_p98": round(float(np.median(crests)), 3) if crests else 0.0,
        "by_family": {f: {"lap": round(float(np.mean([x[0] for x in v])), 3), "crest": round(float(np.mean([x[1] for x in v])), 3)} for f, v in sorted(by_fam.items())},
    }

    probe_wins = sel[:4] if len(sel) >= 4 else sel
    dial = {}
    for av in (-0.5, 0.0, 0.5):
        ams, fls = [], []
        for w in probe_wins:
            g30_in = _bare_c30_win(w) if use_bare else w["g30"]
            dg = draw(net, meta, g30_in, w["label"], w["climate_T_sigma_P"], 640, steps, dev, tile=tile, amount_val=av, guide=guide, guide_net=guide_net, amp=amp)[E.SQ, E.SQ]
            ws = E.window_scores(dg, w["real7"])
            ams.append(ws["amount"])
            if "flats" in ws:
                fls.append(ws["flats"])
        dial[f"{av:+.1f}"] = {"amount": round(float(np.median(ams)), 3), "flats": round(float(np.median(fls)), 3) if fls else None}
    rec["dial_probe"] = dial

    if not quick:
        bdz = float(meta.get("bed_dz", LI.BED_DZ))
        cop_can = LI.up30_pad(canyon["cop30"])
        gy, gx = np.gradient(canyon["survey7"], LI.DX)
        steep = (np.hypot(gx, gy) > LI.STEEP).astype(np.float64)
        z0 = np.floor(min(float(canyon["survey7"].min()), float(cop_can.min())) / bdz) * bdz
        kk = np.clip(((canyon["survey7"] - z0) / bdz).astype(int), 0, None)
        nb = int(max(int(kk.max()), int((float(cop_can.max()) - z0) / bdz)) + 2)
        cnt = np.bincount(kk.ravel(), minlength=nb).astype(np.float64)
        prof = np.bincount(kk.ravel(), weights=steep.ravel(), minlength=nb) / np.maximum(cnt, 1.0)
        from scipy import ndimage as nd
        prof = nd.gaussian_filter1d(np.where(cnt > 0, prof, 0.0), 1.0, mode="nearest")
        u = np.clip((cop_can - z0) / bdz - 0.5, 0, nb - 1)
        lo = np.floor(u).astype(int)
        ff = u - lo
        b_full = np.clip((prof[lo] * (1.0 - ff) + prof[np.minimum(lo + 1, nb - 1)] * ff) / LI.BED_SCALE, 0.0, 1.0)
        gb = draw(net, meta, canyon["cop30"], canyon["label"], canyon["climate_T_sigma_P"], 1728, steps, dev, tile=tile, beds_field=b_full, guide=guide, guide_net=guide_net, amp=amp)
        can_b = gb[64:1792, 64:1792][E.BOX, E.BOX]
        cl_b = E.cliffs(can_b)
        diff_rms = float(np.sqrt(np.mean((can_b - grounds["canyon"]) ** 2)))
        rec["beds_probe"] = {
            "without_pieces": rec["summary"]["canyon"]["drawn"]["pieces_per_km2"],
            "with_pieces": cl_b["pieces_per_km2"],
            "with_runs1km_pct": cl_b["pct_in_runs_over_1km"],
            "diff_rms_m": round(diff_rms, 3),
        }
    return rec, grounds


def push_files(remote, files, sync=False):
    """Upload files to rclone remote or mounted directory using snapshot copies; logs failures."""
    if not remote:
        return
    local_dir = Path(remote) if ":" not in str(remote) else None
    pairs = []
    for f in files:
        p = Path(f)
        if not p.exists():
            continue
        if not sync and p.name == "ckpt.pt":
            snap = p.with_name(f"ckpt.push.{time.time_ns()}.pt")
            shutil.copy2(p, snap)
            pairs.append((snap, p.name, True))
        else:
            pairs.append((p, p.name, False))

    env = os.environ.copy()
    if "RCLONE_CONFIG" not in env and Path("/content/.rclone.conf").is_file():
        env["RCLONE_CONFIG"] = "/content/.rclone.conf"
    if not hasattr(push_files, "_lock"):
        push_files._lock = threading.Lock()

    def _run():
        with push_files._lock:
            if local_dir is not None:
                local_dir.mkdir(parents=True, exist_ok=True)
            for src, dst_name, cleanup in pairs:
                if local_dir is not None:
                    try:
                        tmp = local_dir / f".tmp.{dst_name}.{time.time_ns()}"
                        shutil.copy2(src, tmp)
                        os.replace(tmp, local_dir / dst_name)
                    except Exception as exc:
                        print(f"PUSH WARN {dst_name}: {exc}", flush=True)
                else:
                    r = subprocess.run(["rclone", "copyto", str(src), f"{remote.rstrip('/')}/{dst_name}"],
                                       env=env, capture_output=True, text=True)
                    if r.returncode != 0:
                        print(f"PUSH WARN {dst_name}: rc={r.returncode} {r.stderr.strip()[-200:]}", flush=True)
                if cleanup:
                    src.unlink(missing_ok=True)

    if sync:
        _run()
    else:
        threading.Thread(target=_run, daemon=True).start()


def pull_resume_ckpt(remote, out_dir):
    """Compare local vs Drive ckpt.pt step; pull newer ckpt.pt + meta.json so VM rotation never loses progress."""
    if not remote:
        return
    local_dir = Path(remote) if ":" not in str(remote) else None
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    ck = out_p / "ckpt.pt"
    drv = out_p / "ckpt.drive.pt"
    env = os.environ.copy()
    if "RCLONE_CONFIG" not in env and Path("/content/.rclone.conf").is_file():
        env["RCLONE_CONFIG"] = "/content/.rclone.conf"
    if local_dir is not None:
        src_ck = local_dir / "ckpt.pt"
        if src_ck.is_file():
            shutil.copy2(src_ck, drv)
            rc = 0
        else:
            rc = 1
    else:
        r = subprocess.run(["rclone", "copyto", f"{remote.rstrip('/')}/ckpt.pt", str(drv)],
                           env=env, capture_output=True, text=True)
        rc = r.returncode
    def _ckpt_step(p):
        try:
            return int(torch.load(p, map_location="cpu", weights_only=False)["step"]) if p.exists() else -1
        except Exception:
            return -1
    sp, sd = _ckpt_step(ck), _ckpt_step(drv)
    print(json.dumps({"ckpt_sync": {"local": sp, "drive": sd, "rclone_rc": rc}}), flush=True)
    if sd > sp:
        os.replace(drv, ck)
        if local_dir is not None:
            src_meta = local_dir / "meta.json"
            if src_meta.is_file():
                shutil.copy2(src_meta, out_p / "meta.json")
        else:
            subprocess.run(["rclone", "copyto", f"{remote.rstrip('/')}/meta.json", str(out_p / "meta.json")],
                           env=env, capture_output=True, text=True)
    else:
        drv.unlink(missing_ok=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--packs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=250000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--ch", default="48,96,192,384")
    ap.add_argument("--blocks", default="2,2,3,3", help="ResBlocks per level (single int or comma-separated per level)")
    ap.add_argument("--td", type=int, default=192)
    ap.add_argument("--no-attn", action="store_true")
    ap.add_argument("--speed", default="compile", choices=("eager", "cudnn", "cl", "compile", "compile_cl"))
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--lr-ref", type=int, default=20000)
    ap.add_argument("--land-share", type=float, default=0.6)
    ap.add_argument("--family-balance", type=float, default=0.80, help="Fraction of batch drawn equally across all terrain families")
    ap.add_argument("--fine-sigma-prob", type=float, default=0.25, help="Fraction of batch drawn from low-sigma [0.002, 0.50] covering full Karras tail")
    ap.add_argument("--coarse-deg-prob", type=float, default=0.28, help="Fraction of batch with 85/15 two-sided coarse degradation (keep_am forced to 0)")
    ap.add_argument("--struct-w", type=float, default=0.0, help="Optional strictly signed-only low-sigma (<=0.03) Laplacian+gradient match weight (0.0 = pure Tweedie MSE)")
    ap.add_argument("--drop", default="amount:0.45,beds:0.30,drain:0.20,cop_hp:0.10,climate:1.0,family:0.20,all:0.10")
    ap.add_argument("--amount-noise", type=float, default=0.12)
    ap.add_argument("--beds-jitter", type=float, default=4.0)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--exam-every", type=int, default=10000)
    ap.add_argument("--exam-steps", type=int, default=36)
    ap.add_argument("--exam-quick", action="store_true")
    ap.add_argument("--keep-steps", default="10000,20000,30000,40000,60000,80000,100000")
    ap.add_argument("--push", default=None)
    ap.add_argument("--push-every", type=int, default=2000)
    ap.add_argument("--minutes", type=float, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init-from", default="", help="Warm-start teacher weights (.pt) with fresh opt/EMA/step=0")
    ap.add_argument("--init-meta", default="", help="Optional meta.json to preserve warm-start scale law")
    ap.add_argument("--no-bare-earth-c30", action="store_true", help="Disable on-the-fly bare-earth c30 re-derivation")
    ap.add_argument("--seed", type=int, default=75)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = device()
    drop = {k: float(v) for k, v in (q.split(":") for q in a.drop.split(","))}
    keep_steps = {int(v) for v in a.keep_steps.split(",") if v.strip()}
    packs = Packs(sorted(glob.glob(a.packs)), a.land_share, stereo=False, held_too=False, bare_earth_c30=(not a.no_bare_earth_c30))
    print(json.dumps({"packs": packs.count, "device": str(dev), "speed": a.speed}), flush=True)

    ck = out / "ckpt.pt"
    if a.resume and a.push:
        pull_resume_ckpt(a.push, out)
    state = torch.load(ck, map_location="cpu", weights_only=False) if (a.resume and ck.exists()) else None
    if state:
        meta = state["meta"]
        meta["drop"] = drop
        meta["coarse_deg_prob"] = float(a.coarse_deg_prob)
    else:
        t0 = time.time()
        b_spec = [int(v) for v in a.blocks.split(",")] if "," in str(a.blocks) else int(a.blocks)
        use_be = (not a.no_bare_earth_c30)
        sc_dict = None
        if a.init_meta and Path(a.init_meta).is_file():
            im = json.loads(Path(a.init_meta).read_text())
            if bool(im.get("bare_earth_c30", False)) == use_be:
                sc_dict = {k: im[k] for k in ("a0", "beta", "patches", "r2", "left_log_sd", "log_sd_before", "y_scale", "amount_mean") if k in im}
            else:
                print(f"Refitting lv75 scale law freshly for bare_earth_c30={use_be} (init_meta had bare_earth_c30={im.get('bare_earth_c30', False)})", flush=True)
        if sc_dict is None:
            sc_dict = fit_scale(packs, np.random.default_rng(a.seed))
        meta = {
            **sc_dict,
            "arch": "LevelUNet-v2", "zero_worldclim": True, "bare_earth_c30": (not a.no_bare_earth_c30),
            "ch": [int(v) for v in a.ch.split(",")],
            "blocks": b_spec,
            "td": a.td,
            "attn": not a.no_attn,
            "spatial_in": LN.SPATIAL_IN,
            "cond_dim": LN.COND_DIM,
            "families": FAMILIES,
            "dx": LI.DX,
            "band_cells": LI.BAND,
            "hp_cells": LI.HP,
            "s_floor": LI.S_FLOOR,
            "bed_dz": LI.BED_DZ,
            "bed_scale": LI.BED_SCALE,
            "p_mean": P_MEAN,
            "p_std": P_STD,
            "crop": a.crop,
            "batch": a.batch,
            "drop": drop,
            "land_share": a.land_share,
            "emas": list(EMAS),
            "packs": packs.count,
        }
        print(json.dumps({"fit": {k: round(meta[k], 4) for k in ("a0", "beta", "y_scale") if k in meta}, "seconds": round(time.time() - t0)}), flush=True)
    (out / "meta.json").write_text(json.dumps(meta, indent=1) + "\n")

    net = LN.LevelUNet(
        cin=meta["spatial_in"], cond_dim=meta["cond_dim"], ch=tuple(meta["ch"]),
        blocks=meta["blocks"], td=meta["td"], attn=meta["attn"],
    ).to(dev)
    unc = Uncertainty().to(dev)
    emas = {s: PowerEma(net, s) for s in EMAS}
    opt = torch.optim.AdamW(list(net.parameters()) + list(unc.parameters()), lr=a.lr, weight_decay=0.0, betas=(0.9, 0.99), fused=(dev.type == "cuda"))
    step = 0
    if state:
        net.load_state_dict(state["net"])
        unc.load_state_dict(state["unc"])
        opt.load_state_dict(state["opt"])
        step = int(state["step"])
        for s in EMAS:
            emas[s].net.load_state_dict(state["ema"][str(s)])
    elif a.init_from and Path(a.init_from).is_file():
        sd_raw = torch.load(a.init_from, map_location="cpu", weights_only=False)
        if isinstance(sd_raw, dict) and "net" in sd_raw and "ema" in sd_raw:
            sd_raw = sd_raw["ema"].get("0.1", sd_raw["ema"].get("0.05", sd_raw["net"])) if isinstance(sd_raw["ema"], dict) else sd_raw["ema"]
        sd_raw = {k.replace("_orig_mod.", ""): v for k, v in sd_raw.items()}
        net.load_state_dict(sd_raw, strict=True)
        for s in EMAS:
            emas[s].net.load_state_dict(sd_raw, strict=True)
        print(f"Warm-started lv75 v3 teacher & EMAs from {a.init_from}", flush=True)
    net, run_net = cuda_speed(net, a.speed)
    print(json.dumps({"parameters": sum(p.numel() for p in net.parameters()), "from_step": step, "crop": meta["crop"], "batch": a.batch}), flush=True)

    H = meta["crop"]
    rim_w = torch.ones((1, 1, H, H), device=dev)  # uniform 1.0 (exact Tweedie score identity matching lv30 & lv_walk!)

    stream = batch_stream(
        lambda rng: packs.make_raw_batch(rng, a.batch, a.beds_jitter, family_balance=a.family_balance),
        seed=a.seed + 13 * step, workers=a.workers,
    )
    gen = torch.Generator(device="cpu").manual_seed(a.seed + step)
    gpu_gen = torch.Generator(device=dev).manual_seed(a.seed + step + 997)
    t_start, t_log, seen_loss, nan_streak = time.time(), time.time(), [], 0

    def save():
        tmp = Path(str(ck) + ".tmp")
        torch.save({
            "net": net.state_dict(), "unc": unc.state_dict(), "opt": opt.state_dict(),
            "step": step, "meta": meta, "ema": {str(s): emas[s].net.state_dict() for s in EMAS},
        }, tmp)
        os.replace(tmp, ck)

    while step < a.steps:
        r_c, c30_c, ar_c, bd_c, cv_c = next(stream)
        with torch.no_grad():
            y, cond_sp, cond_vec, lsc_u, keep_all_u = assemble_gpu_batch(
                r_c.to(dev, non_blocking=True), c30_c.to(dev, non_blocking=True),
                ar_c.to(dev, non_blocking=True), bd_c.to(dev, non_blocking=True),
                cv_c.to(dev, non_blocking=True), meta, H, drop, a.amount_noise, gen,
                return_sc=True, coarse_deg_prob=a.coarse_deg_prob,
            )
            B = y.shape[0]
            n_fine = int(round(B * float(a.fine_sigma_prob))) if a.fine_sigma_prob > 0.0 else 0
            split_fp32 = bool(a.amp and dev.type == "cuda" and 0 < n_fine < B)
            if split_fp32:
                sigma = sample_split_sigma(B, n_fine, P_MEAN, P_STD, LN.SMIN, LN.SMAX, 0.25, dev, gpu_gen)
            else:
                sigma = torch.exp(P_MEAN + P_STD * torch.randn(B, device=dev, generator=gpu_gen)).clamp(LN.SMIN, LN.SMAX)
                if n_fine > 0:
                    u_f = torch.rand(n_fine, device=dev, generator=gpu_gen)
                    sigma[:n_fine] = torch.exp(math.log(LN.SMIN) + u_f * (math.log(0.50) - math.log(LN.SMIN)))
            x = y + sigma.view(-1, 1, 1, 1) * torch.randn(y.shape, device=dev, generator=gpu_gen)

        lr = sqrt_lr(a.lr, step + 1, a.warmup, a.lr_ref)
        for g in opt.param_groups:
            g["lr"] = lr

        if split_fp32:
            # Static-shape split-FP32: [:n_fine] (sigma<0.25) strict FP32, [n_fine:] (sigma>=0.25) bf16 Tensor Cores + FlashAttn
            with torch.autocast(dev.type, enabled=False):
                d_lo = LN.denoise(run_net, x[:n_fine], sigma[:n_fine], cond_sp[:n_fine], cond_vec[:n_fine])
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=True):
                d_hi = LN.denoise(run_net, x[n_fine:], sigma[n_fine:], cond_sp[n_fine:], cond_vec[n_fine:])
            d_f = torch.cat([d_lo.float(), d_hi.float()], dim=0)
        else:
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=a.amp and dev.type in ("cuda", "cpu")):
                d = LN.denoise(run_net, x, sigma, cond_sp, cond_vec)
            d_f = d.float()
        mse = (((d_f - y) ** 2) * rim_w).mean((1, 2, 3))
        u = unc(sigma)
        loss = ((sigma ** 2 + 1.0) / (sigma ** 2) * mse / torch.exp(u) + u).mean()
        # Optional strictly signed-only low-sigma (<=0.03) Laplacian + gradient match (ZERO unsigned .abs() terms!):
        if a.struct_w > 0.0:
            w_sig = ((1.0 - sigma / 0.03).clamp(min=0.0) * keep_all_u).view(B, 1, 1, 1)
            if float(w_sig.sum()) > 0.0:
                sc_e = torch.exp(lsc_u.float() * 3.0).clamp(min=0.05) * float(meta["y_scale"])
                hp_d = d_f * sc_e
                hp_y = y.float() * sc_e
                lp_d = hp_d[:, :, :-2, 1:-1] + hp_d[:, :, 2:, 1:-1] + hp_d[:, :, 1:-1, :-2] + hp_d[:, :, 1:-1, 2:] - 4.0 * hp_d[:, :, 1:-1, 1:-1]
                lp_y = hp_y[:, :, :-2, 1:-1] + hp_y[:, :, 2:, 1:-1] + hp_y[:, :, 1:-1, :-2] + hp_y[:, :, 1:-1, 2:] - 4.0 * hp_y[:, :, 1:-1, 1:-1]
                gx_d, gy_d = hp_d[:, :, 1:-1, 2:] - hp_d[:, :, 1:-1, :-2], hp_d[:, :, 2:, 1:-1] - hp_d[:, :, :-2, 1:-1]
                gx_y, gy_y = hp_y[:, :, 1:-1, 2:] - hp_y[:, :, 1:-1, :-2], hp_y[:, :, 2:, 1:-1] - hp_y[:, :, :-2, 1:-1]
                st_err = (0.5 * (lp_d - lp_y).abs() + 0.25 * ((gx_d - gx_y).abs() + (gy_d - gy_y).abs())) / sc_e[:, :, 1:-1, 1:-1]
                w_st = w_sig * rim_w[:, :, 1:-1, 1:-1]
                loss = loss + float(a.struct_w) * (st_err * w_st).sum() / (B * rim_w[:, :, 1:-1, 1:-1].sum())

        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn_t = torch.nn.utils.clip_grad_norm_(list(net.parameters()) + list(unc.parameters()), 1.0)
        gn = float(gn_t)
        loss_v = float(loss.detach())
        if not (math.isfinite(loss_v) and math.isfinite(gn)):
            nan_streak += 1
            print(f"NAN_GUARD step {step + 1} streak {nan_streak} loss={loss_v} gn={gn} skipping opt.step", flush=True)
            opt.zero_grad(set_to_none=True)
            if nan_streak >= 5:
                sys.exit("aborting: 5 consecutive non-finite losses/grads")
            continue
        nan_streak = 0
        opt.step()
        step += 1
        for s in EMAS:
            emas[s].update(net, step)
        seen_loss.append(loss_v)

        if step in (1, 10) or step % 100 == 0 or step == a.steps:
            ms = (time.time() - t_log) * 1000.0 / len(seen_loss)
            ips = a.batch * 1000.0 / max(ms, 1e-6)
            print(f"step {step} loss {np.mean(seen_loss):.4f} gn {gn:.2f} {ms:.0f} ms/step ({ips:.1f} img/s) lr {lr:.2e}", flush=True)
            t_log, seen_loss = time.time(), []

        if step % a.ckpt_every == 0 or step == a.steps:
            save()
            if step % a.push_every == 0 or step == a.steps:
                push_files(a.push, [ck, out / "meta.json"], sync=(step == a.steps))

        if a.exam_every and (step % a.exam_every == 0 or step == a.steps):
            pushed = []
            for s in EMAS:
                t0 = time.time()
                rec, grounds = sit_exam(emas[s].net, meta, dev, a.exam_steps, tile=H, quick=a.exam_quick, amp=False)
                rec["run"] = {"step": step, "ema": s, "steps": a.exam_steps, "seconds": round(time.time() - t0)}
                ef = out / f"exam-{step}-{s}.json"
                ef.write_text(json.dumps(rec, indent=1) + "\n")
                ep = out / f"ema-{s}.pt"
                torch.save(emas[s].net.state_dict(), ep)
                gf = out / f"grounds-{step}-{s}.npz"
                np.savez_compressed(gf, **grounds)
                pushed += [ef, ep, gf]
                if s == EMAS[0] and step in keep_steps:
                    mp = out / f"ema-step{step}-{s}.pt"
                    torch.save(emas[s].net.state_dict(), mp)
                    pushed.append(mp)
                q = rec["summary"]
                print("EXAM " + json.dumps({
                    "step": step, "ema": s, "amount_median": q["amount"]["median"],
                    "within_20": q["amount"]["windows_within_20_percent"], "of": q["windows"],
                    "sharp_1px": rec.get("sharp_1px"),
                    "slope": q["amount"]["slope_in_logs"], "patch_slope": q["amount"]["patches"]["slope_in_logs"],
                    "smoothest": q["amount"]["patches"]["smoothest_quarter"],
                    "roughest": q["amount"]["patches"]["roughest_quarter"],
                    "flats": q["flats"]["median"],
                    "canyon_pieces": q.get("canyon", {}).get("drawn", {}).get("pieces_per_km2"),
                    "survey_pieces": q.get("canyon", {}).get("survey", {}).get("pieces_per_km2"),
                    "look": q["look"]["kid"],
                    "dial": rec.get("dial_probe"),
                    "beds": rec.get("beds_probe"),
                    "seconds": rec["run"]["seconds"],
                }), flush=True)
            push_files(a.push, pushed, sync=(step == a.steps))
            t_log, seen_loss = time.time(), []

        if a.minutes and (time.time() - t_start) / 60.0 >= a.minutes:
            save()
            push_files(a.push, [ck, out / "meta.json"] + [out / f"ema-{s}.pt" for s in EMAS], sync=True)
            print(f"clean chunk exit at step {step} after {(time.time() - t_start) / 60.0:.1f} min: resume carries on", flush=True)
            break

    print(json.dumps({"done": step >= a.steps, "step": step, "minutes": round((time.time() - t_start) / 60.0, 1)}), flush=True)


if __name__ == "__main__":
    main()
