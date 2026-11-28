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
from train_util import PowerEma, batch_stream, cuda_speed, device, sqrt_lr  # noqa: E402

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


def _rederive_bare_earth_c30(r: np.ndarray, c: np.ndarray, blur_s: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Blueprint v3.2 Phase 4 fix: derive bare-earth c30 = avg_4x4(lidar7.5) inside the 64x64 interior
    and rim-align the 16-cell outer margin seamlessly so c30 is free of Copernicus canopy bias and
    res_bare = fine - up30(c30_bare) matches C++ runtime.cpp:1630-1665. Optional mild blur_s (0.15-0.40)
    keeps lv75 equally sharp on both bare-earth lv30 v3 outputs and slightly softer cop30 exam inputs."""
    cop_pad = LI.up30_pad(c)
    h75 = cop_pad[LI.MARGIN7:LI.MARGIN7 + 256, LI.MARGIN7:LI.MARGIN7 + 256] + r.astype(np.float64)
    c30_in = h75.reshape(64, 4, 64, 4).mean(axis=(1, 3))
    c_old_in = c[16:80, 16:80]
    # Rim offset between bare-earth lidar30 and legacy cop30 at the 64x64 perimeter -> smooth shift on outer ring
    rim_old = np.concatenate([c_old_in[0, :], c_old_in[-1, :], c_old_in[1:-1, 0], c_old_in[1:-1, -1]])
    rim_new = np.concatenate([c30_in[0, :], c30_in[-1, :], c30_in[1:-1, 0], c30_in[1:-1, -1]])
    off = float(np.median(rim_new - rim_old))
    c_bare = (c + off).astype(np.float64)
    c_bare[16:80, 16:80] = c30_in
    if blur_s > 0.0:
        c_bare = LI.gauss(c_bare, blur_s)
    cop_bare_pad = LI.up30_pad(c_bare)
    r_bare = (h75 - cop_bare_pad[LI.MARGIN7:LI.MARGIN7 + 256, LI.MARGIN7:LI.MARGIN7 + 256]).astype(np.float32)
    return r_bare, c_bare


class Packs:
    """Memory-mapped commercial-clean lv75 packs (zero Japan GSI, zero stereo, zero WorldClim, optional bare-earth c30)."""

    def __init__(self, dirs, land_share, stereo=False, held_too=False, bare_earth_c30=True):
        self.res, self.cop, self.area, rows = [], [], [], []
        self.bare_earth_c30 = bool(bare_earth_c30)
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
            for k in range(m["count"]):
                ll = lonlats[k]
                lo, la = (ll[0], ll[1]) if (isinstance(ll, (list, tuple)) and len(ll) >= 2) else (None, None)
                if not HYG.is_clean_name(names[k], lat=la, lon=lo):
                    dropped_wins += 1
                    continue
                fam = m["family"][k].replace(" ", "_")
                rows.append((
                    len(self.res) - 1, k, m["kind"][k], m.get("sensor", [0] * m["count"])[k],
                    FAMILIES.index(fam) if fam in FAMILIES else -1, m["cop_base"][k],
                    bool(m["held"][k]), np.nan, np.nan, np.nan,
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

    def make_raw_batch(self, rng, n, beds_jitter, family_balance=0.65):
        """CPU worker prep: read mmap, optional bare-earth c30 re-derivation, beds, dihedral aug, zero WorldClim."""
        idx = self.sample_indices(rng, n, family_balance=family_balance)
        res_b = np.empty((n, 256, 256), np.float32)
        c30_b = np.empty((n, 96, 96), np.float32)
        area_b = np.empty((n, 96, 96), np.float32)
        beds_b = np.empty((n, 256, 256), np.float32)
        cvec_base = np.zeros((n, LN.COND_DIM), np.float32)
        for k, i in enumerate(idx):
            pi, wi = int(self.pack[i]), int(self.win[i])
            r = np.nan_to_num(np.array(self.res[pi][wi], dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
            c = np.nan_to_num(self.base[i] + np.array(self.cop[pi][wi], dtype=np.float64) * 0.125, nan=0.0, posinf=0.0, neginf=0.0)
            ar = np.nan_to_num(np.array(self.area[pi][wi], dtype=np.float32), nan=3.0, posinf=12.0, neginf=2.95)
            if self.bare_earth_c30:
                bs_aug = float(rng.uniform(0.15, 0.40)) if rng.random() < 0.25 else 0.0
                r, c = _rederive_bare_earth_c30(r, c, blur_s=bs_aug)
            zj = float(rng.normal(0.0, beds_jitter)) if beds_jitter > 0 else 0.0
            bd = np.nan_to_num(LI.beds_from_window(r, c, z_jitter_m=zj), nan=0.0, posinf=1.0, neginf=0.0)
            q = int(rng.integers(0, 8))
            res_b[k] = _dihedral(r, q)
            c30_b[k] = _dihedral((c - float(c.mean())).astype(np.float32), q)
            area_b[k] = _dihedral(ar, q)
            beds_b[k] = _dihedral(bd, q)
            fi = int(self.fam[i])
            if 0 <= fi < len(FAMILIES):
                cvec_base[k, 6 + fi] = 1.0
                cvec_base[k, 6 + len(FAMILIES)] = 1.0
        return (torch.from_numpy(res_b), torch.from_numpy(c30_b), torch.from_numpy(area_b),
                torch.from_numpy(beds_b), torch.from_numpy(cvec_base))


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
    for cop_pad, res in pairs[:500]:
        sc = LI.scale(cop_pad, f["a0"], f["beta"])[sl, sl]
        ys.append((LI.target(res) / sc)[16:-16, 16:-16].ravel()[::7])
    f["y_scale"] = float(np.sqrt(np.mean(np.concatenate(ys) ** 2)))
    return f


def assemble_gpu_batch(res, c30, area, beds, cvec_base, meta, crop, drop, amount_noise, gen, return_sc=False):
    """Fully vectorized GPU assembly (zero Python loops, zero CUDA syncs) -> (y, cond_sp, cond_vec)."""
    dev = res.device
    B = res.shape[0]
    p = LI.gpu_planes(res, c30, area, meta["a0"], meta["beta"], meta["y_scale"])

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
    keep_bd = (u[3] >= drop.get("beds", 0.5)).float()
    keep_am = (u[4] >= drop.get("amount", 0.4)).float()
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
    hp = cop7 - LI.gauss_t(cop7, LI.HP)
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

    fam_idx = FAMILIES.index(label) if label in FAMILIES else -1
    cl_row = [float(v) for v in clim.split(",")] if clim else None
    cv_one = torch.from_numpy(build_cond_vec_np(amount_val or 0.0, amount_val is not None, cl_row, True, fam_idx, True)).to(dev)

    w1 = torch.from_numpy(np.hanning(tile + 2)[1:-1].astype(np.float32)).to(dev)
    w2 = w1[:, None] * w1[None, :]
    noise = torch.randn((n, n), generator=torch.Generator().manual_seed(seed)).to(dev)
    starts = sorted(set(list(range(0, n - tile + 1, tile // 2)) + [n - tile]))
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
    # Rim-align outer Copernicus margin to bare-earth c_in (matches _rederive_bare_earth_c30 — zero border cliff!)
    c_old = g30[off:off + m, off:off + m]
    rim_old = np.concatenate([c_old[0, :], c_old[-1, :], c_old[1:-1, 0], c_old[1:-1, -1]])
    rim_new = np.concatenate([c_in[0, :], c_in[-1, :], c_in[1:-1, 0], c_in[1:-1, -1]])
    g30 = g30 + float(np.median(rim_new - rim_old))
    g30[off:off + m, off:off + m] = c_in
    return g30.astype(np.float32)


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
        cop_can = LI.up30_pad(canyon["cop30"])
        gy, gx = np.gradient(canyon["survey7"], LI.DX)
        steep = (np.hypot(gx, gy) > LI.STEEP).astype(np.float64)
        z0 = np.floor(min(float(canyon["survey7"].min()), float(cop_can.min())) / LI.BED_DZ) * LI.BED_DZ
        kk = np.clip(((canyon["survey7"] - z0) / LI.BED_DZ).astype(int), 0, None)
        nb = int(max(int(kk.max()), int((float(cop_can.max()) - z0) / LI.BED_DZ)) + 2)
        cnt = np.bincount(kk.ravel(), minlength=nb).astype(np.float64)
        prof = np.bincount(kk.ravel(), weights=steep.ravel(), minlength=nb) / np.maximum(cnt, 1.0)
        from scipy import ndimage as nd
        prof = nd.gaussian_filter1d(np.where(cnt > 0, prof, 0.0), 1.0, mode="nearest")
        u = np.clip((cop_can - z0) / LI.BED_DZ - 0.5, 0, nb - 1)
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
    """Upload files to rclone remote using snapshot copies (no race on ckpt.pt); logs failures."""
    if not remote:
        return
    pairs = []
    for f in files:
        p = Path(f)
        if not p.exists():
            continue
        if not sync and p.name == "ckpt.pt":
            snap = p.with_name("ckpt.push.pt")
            shutil.copy2(p, snap)
            pairs.append((snap, p.name, True))
        else:
            pairs.append((p, p.name, False))

    def _run():
        for src, dst_name, cleanup in pairs:
            r = subprocess.run(["rclone", "copyto", str(src), f"{remote}/{dst_name}"], capture_output=True, text=True)
            if r.returncode != 0:
                print(f"PUSH WARN {dst_name}: rc={r.returncode} {r.stderr.strip()[-200:]}", flush=True)
            if cleanup:
                src.unlink(missing_ok=True)

    if sync:
        _run()
    else:
        threading.Thread(target=_run, daemon=True).start()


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
    ap.add_argument("--warmup", type=int, default=4000)
    ap.add_argument("--lr-ref", type=int, default=20000)
    ap.add_argument("--land-share", type=float, default=0.6)
    ap.add_argument("--family-balance", type=float, default=0.65, help="Fraction of batch drawn equally across all terrain families")
    ap.add_argument("--fine-sigma-prob", type=float, default=0.35, help="Fraction of batch drawn from low-sigma [0.002, 0.50] covering full Karras tail")
    ap.add_argument("--struct-w", type=float, default=0.08, help="Low-sigma (<=0.15) symmetric Laplacian+gradient structural match weight")
    ap.add_argument("--drop", default="amount:0.25,beds:0.30,drain:0.2,cop_hp:0.10,climate:0.15,family:0.2,all:0.1")
    ap.add_argument("--amount-noise", type=float, default=0.12)
    ap.add_argument("--beds-jitter", type=float, default=4.0)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--exam-every", type=int, default=20000)
    ap.add_argument("--exam-steps", type=int, default=36)
    ap.add_argument("--exam-quick", action="store_true")
    ap.add_argument("--keep-steps", default="20000,40000,80000,120000,160000,200000")
    ap.add_argument("--push", default=None)
    ap.add_argument("--push-every", type=int, default=10000)
    ap.add_argument("--minutes", type=float, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init-from", default="", help="Warm-start teacher weights (.pt) with fresh opt/EMA/step=0")
    ap.add_argument("--init-meta", default="", help="Optional meta.json to preserve warm-start scale law")
    ap.add_argument("--no-bare-earth-c30", action="store_true", help="Disable on-the-fly bare-earth c30 re-derivation")
    ap.add_argument("--stereo", action="store_true")
    ap.add_argument("--held-too", action="store_true")
    ap.add_argument("--seed", type=int, default=75)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = device()
    drop = {k: float(v) for k, v in (q.split(":") for q in a.drop.split(","))}
    keep_steps = {int(v) for v in a.keep_steps.split(",") if v.strip()}
    packs = Packs(sorted(glob.glob(a.packs)), a.land_share, a.stereo, a.held_too, bare_earth_c30=(not a.no_bare_earth_c30))
    print(json.dumps({"packs": packs.count, "device": str(dev), "speed": a.speed}), flush=True)

    ck = out / "ckpt.pt"
    if a.resume and a.push:
        drv = out / "ckpt.drive.pt"
        r = subprocess.run(["rclone", "copyto", f"{a.push}/ckpt.pt", str(drv)], capture_output=True, text=True)
        def _ckpt_step(p):
            try:
                return int(torch.load(p, map_location="cpu", weights_only=False)["step"]) if p.exists() else -1
            except Exception:
                return -1
        sp, sd = _ckpt_step(ck), _ckpt_step(drv)
        print(json.dumps({"ckpt_sync": {"local": sp, "drive": sd, "rclone_rc": r.returncode}}), flush=True)
        if sd > sp:
            os.replace(drv, ck)
        else:
            drv.unlink(missing_ok=True)
    state = torch.load(ck, map_location="cpu", weights_only=False) if (a.resume and ck.exists()) else None
    if state:
        meta = state["meta"]
    else:
        t0 = time.time()
        b_spec = [int(v) for v in a.blocks.split(",")] if "," in str(a.blocks) else int(a.blocks)
        use_be = (not a.no_bare_earth_c30)
        sc_dict = None
        if a.init_meta and Path(a.init_meta).is_file():
            im = json.loads(Path(a.init_meta).read_text())
            if bool(im.get("bare_earth_c30", False)) == use_be:
                sc_dict = {k: im[k] for k in ("a0", "beta", "patches", "r2", "left_log_sd", "log_sd_before", "y_scale") if k in im}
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
    opt = torch.optim.AdamW(list(net.parameters()) + list(unc.parameters()), lr=a.lr, weight_decay=1e-4, betas=(0.9, 0.99), fused=(dev.type == "cuda"))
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
    rim_w = torch.full((1, 1, H, H), 0.35, device=dev)
    if H > 48:
        rim_w[:, :, 16:-16, 16:-16] = 1.0
    else:
        rim_w.fill_(1.0)
    rim_w = rim_w / rim_w.mean()

    stream = batch_stream(
        lambda rng: packs.make_raw_batch(rng, a.batch, a.beds_jitter, family_balance=a.family_balance),
        seed=a.seed + 13 * step, workers=a.workers,
    )
    gen = torch.Generator(device="cpu").manual_seed(a.seed + step)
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
                cv_c.to(dev, non_blocking=True), meta, H, drop, a.amount_noise, gen, return_sc=True,
            )
            B = y.shape[0]
            sigma = torch.exp(P_MEAN + P_STD * torch.randn(B, generator=gen)).clamp(LN.SMIN, LN.SMAX)
            if a.fine_sigma_prob > 0.0:
                use_fine = torch.rand(B, generator=gen) < float(a.fine_sigma_prob)
                if use_fine.any():
                    u_f = torch.rand(int(use_fine.sum()), generator=gen)
                    sigma[use_fine] = torch.exp(math.log(LN.SMIN) + u_f * (math.log(0.50) - math.log(LN.SMIN)))
            sigma = sigma.to(dev, non_blocking=True)
            x = y + sigma.view(-1, 1, 1, 1) * torch.randn(y.shape, generator=gen).to(dev, non_blocking=True)

        lr = sqrt_lr(a.lr, step + 1, a.warmup, a.lr_ref)
        for g in opt.param_groups:
            g["lr"] = lr

        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=a.amp and dev.type in ("cuda", "cpu")):
            d = LN.denoise(run_net, x, sigma, cond_sp, cond_vec)
        d_f = d.float()
        mse = (((d_f - y) ** 2) * rim_w).mean((1, 2, 3))
        u = unc(sigma)
        loss = ((sigma ** 2 + 1.0) / (sigma ** 2) * mse / torch.exp(u) + u).mean()
        # Low-sigma (<=0.15) tapered signed+unsigned 1-px Laplacian + gradient match
        # using un-dropped lsc_u and steady B*rim_w normalization (zero phase jitter):
        if a.struct_w > 0.0:
            w_sig = ((1.0 - sigma / 0.15).clamp(min=0.0) * keep_all_u).view(B, 1, 1, 1)
            if float(w_sig.sum()) > 0.0:
                sc_e = torch.exp(lsc_u.float() * 3.0).clamp(min=0.05) * float(meta["y_scale"])
                hp_d = d_f * sc_e
                hp_y = y.float() * sc_e
                lp_d = hp_d[:, :, :-2, 1:-1] + hp_d[:, :, 2:, 1:-1] + hp_d[:, :, 1:-1, :-2] + hp_d[:, :, 1:-1, 2:] - 4.0 * hp_d[:, :, 1:-1, 1:-1]
                lp_y = hp_y[:, :, :-2, 1:-1] + hp_y[:, :, 2:, 1:-1] + hp_y[:, :, 1:-1, :-2] + hp_y[:, :, 1:-1, 2:] - 4.0 * hp_y[:, :, 1:-1, 1:-1]
                gx_d, gy_d = hp_d[:, :, 1:-1, 2:] - hp_d[:, :, 1:-1, :-2], hp_d[:, :, 2:, 1:-1] - hp_d[:, :, :-2, 1:-1]
                gx_y, gy_y = hp_y[:, :, 1:-1, 2:] - hp_y[:, :, 1:-1, :-2], hp_y[:, :, 2:, 1:-1] - hp_y[:, :, :-2, 1:-1]
                gd_d = torch.sqrt(gx_d * gx_d + gy_d * gy_d + 1e-6)
                gd_y = torch.sqrt(gx_y * gx_y + gy_y * gy_y + 1e-6)
                st_err = (0.5 * (lp_d - lp_y).abs() + 0.5 * (lp_d.abs() - lp_y.abs()).abs()
                          + 0.25 * ((gx_d - gx_y).abs() + (gy_d - gy_y).abs())
                          + 0.25 * (gd_d - gd_y).abs()) / sc_e[:, :, 1:-1, 1:-1]
                w_st = w_sig * rim_w[:, :, 1:-1, 1:-1]
                loss = loss + float(a.struct_w) * (st_err * w_st).sum() / (B * rim_w[:, :, 1:-1, 1:-1].sum())

        if not torch.isfinite(loss):
            nan_streak += 1
            print("NAN_GUARD " + json.dumps({
                "step": step + 1, "streak": nan_streak,
                "y_ok": bool(y.isfinite().all()), "csp_ok": bool(cond_sp.isfinite().all()),
                "cv_ok": bool(cond_vec.isfinite().all()), "d_ok": bool(d.isfinite().all()),
                "u_ok": bool(u.isfinite().all()), "y_max": round(float(y.abs().max()), 2),
                "csp_max": round(float(cond_sp.abs().max()), 2),
                "sig_min": round(float(sigma.min()), 5), "sig_max": round(float(sigma.max()), 2),
            }), flush=True)
            opt.zero_grad(set_to_none=True)
            if nan_streak >= 5:
                sys.exit("aborting: 5 consecutive non-finite losses")
            continue
        nan_streak = 0

        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(list(net.parameters()) + list(unc.parameters()), 1.0))
        if not math.isfinite(gn):
            nan_streak += 1
            print(f"NAN_GRAD step {step + 1} streak {nan_streak} skipping opt.step", flush=True)
            opt.zero_grad(set_to_none=True)
            if nan_streak >= 5:
                sys.exit("aborting: 5 consecutive non-finite grad norms")
            continue
        opt.step()
        step += 1
        for s in EMAS:
            emas[s].update(net, step)
        seen_loss.append(float(loss.detach()))

        if step in (1, 10) or step % 100 == 0 or step == a.steps:
            ms = (time.time() - t_log) * 1000.0 / len(seen_loss)
            print(f"step {step} loss {np.mean(seen_loss):.4f} gn {gn:.2f} {ms:.0f} ms/step lr {lr:.2e}", flush=True)
            t_log, seen_loss = time.time(), []

        if step % a.ckpt_every == 0 or step == a.steps:
            save()
            if step % a.push_every == 0 or step == a.steps:
                push_files(a.push, [ck, out / "meta.json"], sync=(step == a.steps))

        if a.exam_every and (step % a.exam_every == 0 or step == a.steps):
            pushed = []
            for s in EMAS:
                t0 = time.time()
                rec, grounds = sit_exam(emas[s].net, meta, dev, a.exam_steps, tile=H, quick=a.exam_quick, amp=a.amp)
                rec["run"] = {"step": step, "ema": s, "steps": a.exam_steps, "seconds": round(time.time() - t0)}
                ef = out / f"exam-{step}-{s}.json"
                ef.write_text(json.dumps(rec, indent=1) + "\n")
                ep = out / f"ema-{s}.pt"
                torch.save(emas[s].net.state_dict(), ep)
                np.savez_compressed(out / f"grounds-{s}.npz", **grounds)
                pushed += [ef, ep]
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
