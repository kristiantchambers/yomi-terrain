#!/usr/bin/env python3
"""Stage E Unified Scale-Conditioned Detail Model (`lv-walk-v2`) EDM Teacher Trainer.

One `LevelUNet-v2` (ch=(48,96,192,384), blocks=(2,2,3,3), td=192, attn=True, SPATIAL_IN=8, COND_DIM=28;
31.8M params, verified 100% ANE off=0, ~23.4 ms/tile) serving BOTH runtime tiers:
  - Pass 1: 7.5 m -> 1.875 m     (4x, near-field ~1.92 km, dx_log =  0.000)
  - Pass 2: 1.875 m -> 0.46875 m (4x, foot-level 120 m,   dx_log = -2.000)

Trained continuously across three native float32 bare-earth lidar scales (30% 2.0m / 30% 1.0m / 40% 0.5m) with:
  - Scale-invariant dimensionless spatial channels + continuous log2(dx / 1.875) conditioning.
  - Dynamic full-square 1D cliff-bed strata injection (`beds`, smooth_m in [4, 15] m + z_jitter, 50% dropout).
  - Mild 20% coarse-grid blur augmentation (sigma in [0.15, 0.40]) to eliminate 2-pass recursive cascade drift.
  - Pure EDM MSE + learned Uncertainty(sigma), uniform rim_w=1.0, PowerEMA (0.05, 0.10), milestone EMAs for autoguidance.
  - Live `exam_walk.py` scoring every 20k steps across 2.0 m, 1.0 m, 0.5 m, AND true 2-pass `8m -> 2m -> 0.5m` cascade!

    python -u runtime/tdrt/tools/train/lv_walk_train.py --packs 'build/td-train/lv_walk/lv_walk-*' \
        --out build/td-train/lv-walk-v2-a --steps 160000 --batch 32 --amp
"""
import argparse
import glob
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import exam_walk as EW  # noqa: E402
import hygiene as HYG  # noqa: E402
import level_net as LN  # noqa: E402
import level_train as LT  # noqa: E402
import lv_walk_inputs as I  # noqa: E402
from train_util import PowerEma, batch_stream, cuda_speed, device, sample_split_sigma, sqrt_lr  # noqa: E402

EMAS = (0.05, 0.10)
P_MEAN, P_STD = math.log(1.5), 1.4
BLUR_BUCKETS = (0.10, 0.16, 0.22, 0.28)


class PacksWalk:
    """Memory-mapped commercial-clean lv_walk shards (zero Japan GSI, zero stereo, zero WorldClim)."""

    def __init__(self, pattern):
        all_dirs = sorted(Path(p) for p in glob.glob(pattern) if (Path(p) / "res0.npy").exists())
        dirs = [d for d in all_dirs if HYG.is_clean_name(d.name)]
        dropped_shards = len(all_dirs) - len(dirs)
        if not dirs:
            raise SystemExit(f"no commercial-clean lv_walk packs matching {pattern!r}")
        self.res0, self.coarse, self.area, self.cvec_base = [], [], [], []
        self.dx_arr, self.cmean_arr, self.sq_names, self.profiles = [], [], [], []
        self.pool_2m, self.pool_1m, self.pool_05m = [], [], []
        self.fam_2m, self.fam_1m, self.fam_05m = {}, {}, {}
        self.scarce_2m, self.scarce_1m, self.scarce_05m = [], [], []
        self.pool_scarce = []
        by_fam = {}
        dropped_wins = 0
        for d in dirs:
            r = np.load(d / "res0.npy", mmap_mode="r")
            c = np.load(d / "coarse.npy", mmap_mode="r")
            a = np.load(d / "area.npy", mmap_mode="r")
            meta = json.loads((d / "meta.json").read_text())
            profs = json.loads((d / "profiles.json").read_text()) if (d / "profiles.json").exists() else {}
            p_idx = len(self.res0)
            self.res0.append(r)
            self.coarse.append(c)
            self.area.append(a)
            self.profiles.append(profs)
            N = len(meta)
            cv = np.zeros((N, I.COND_DIM), dtype=np.float32)
            dxs = np.zeros(N, dtype=np.float32)
            cms = np.zeros(N, dtype=np.float32)
            sqs = []
            for k, m in enumerate(meta):
                dx = float(m.get("dx", 2.0))
                dxs[k] = dx
                cms[k] = float(m.get("c_mean", 0.0))
                sq_name = m.get("sq", "")
                sqs.append(sq_name)
                ll = m.get("lonlat")
                if isinstance(ll, (list, tuple)) and len(ll) >= 2:
                    lo, la = ll[0], ll[1]
                else:
                    lo, la = m.get("lon"), m.get("lat")
                if not HYG.is_clean_name(sq_name, lat=la, lon=lo) or HYG.in_held_boxes(la, lo, pad_km=0.5):
                    dropped_wins += 1
                    continue
                fam = I.norm_family(m.get("family", ""))
                fi = I.FAMILIES.index(fam) if fam else -1
                if fam:
                    by_fam[fam] = by_fam.get(fam, 0) + 1
                # Commercial-clean: climate strictly None (cv[2:6]=0.0)
                cv[k] = I.build_cond_vec_np(dx, 0.0, False, None, False, fi, fi >= 0)
                pair = (p_idx, k)
                is_sc = fam in ("canyon", "table_mountains", "karst_plateau", "fjords")
                if dx >= 1.5:
                    self.pool_2m.append(pair)
                    if fam:
                        self.fam_2m.setdefault(fam, []).append(pair)
                    if is_sc:
                        self.scarce_2m.append(pair)
                elif dx >= 0.75:
                    self.pool_1m.append(pair)
                    if fam:
                        self.fam_1m.setdefault(fam, []).append(pair)
                    if is_sc:
                        self.scarce_1m.append(pair)
                else:
                    self.pool_05m.append(pair)
                    if fam:
                        self.fam_05m.setdefault(fam, []).append(pair)
                    if is_sc:
                        self.scarce_05m.append(pair)
                if is_sc:
                    self.pool_scarce.append(pair)
            self.cvec_base.append(cv)
            self.dx_arr.append(dxs)
            self.cmean_arr.append(cms)
            self.sq_names.append(sqs)

        self.pool_2m = np.array(self.pool_2m, dtype=np.int32).reshape(-1, 2)
        self.pool_1m = np.array(self.pool_1m, dtype=np.int32).reshape(-1, 2)
        self.pool_05m = np.array(self.pool_05m, dtype=np.int32).reshape(-1, 2)
        self.fam_2m = [np.array(v, dtype=np.int32).reshape(-1, 2) for v in self.fam_2m.values() if len(v) > 0]
        self.fam_1m = [np.array(v, dtype=np.int32).reshape(-1, 2) for v in self.fam_1m.values() if len(v) > 0]
        self.fam_05m = [np.array(v, dtype=np.int32).reshape(-1, 2) for v in self.fam_05m.values() if len(v) > 0]
        self.scarce_2m = np.array(self.scarce_2m, dtype=np.int32).reshape(-1, 2)
        self.scarce_1m = np.array(self.scarce_1m, dtype=np.int32).reshape(-1, 2)
        self.scarce_05m = np.array(self.scarce_05m, dtype=np.int32).reshape(-1, 2)
        self.pool_scarce = np.array(self.pool_scarce, dtype=np.int32).reshape(-1, 2)
        self.all_pairs = np.vstack([p for p in (self.pool_2m, self.pool_1m, self.pool_05m) if len(p)])
        self.summary = {
            "shards": len(dirs), "dropped_noncommercial_shards": dropped_shards, "dropped_noncommercial_wins": dropped_wins,
            "windows": len(self.all_pairs),
            "n_2m": len(self.pool_2m), "n_1m": len(self.pool_1m), "n_05m": len(self.pool_05m),
            "n_fams_by_scale": {"2m": len(self.fam_2m), "1m": len(self.fam_1m), "05m": len(self.fam_05m)},
            "scarce": len(self.pool_scarce), "with_climate": 0, "families": by_fam,
        }

    def sample_indices(self, rng, batch, share_2m=0.30, share_1m=0.30, share_05m=0.40, family_balance=0.80, scarce_share=0.15):
        pools = [(self.pool_2m, self.fam_2m, self.scarce_2m, share_2m),
                 (self.pool_1m, self.fam_1m, self.scarce_1m, share_1m),
                 (self.pool_05m, self.fam_05m, self.scarce_05m, share_05m)]
        avail = [(p, fp, sp, w) for p, fp, sp, w in pools if len(p) > 0]
        if len(avail) <= 1:
            return self.all_pairs[rng.integers(0, len(self.all_pairs), size=batch)]
        tot_w = sum(w for _, _, _, w in avail)
        counts = [int(round(batch * w / tot_w)) for _, _, _, w in avail]
        counts[0] += batch - sum(counts)
        out = []
        for (pool, fpools, spool, _), n in zip(avail, counts):
            if n <= 0:
                continue
            n_sc = int(round(n * float(scarce_share))) if (len(spool) > 0 and scarce_share > 0.0) else 0
            n_rem = n - n_sc
            n_bal = int(round(n_rem * float(family_balance))) if (fpools and family_balance > 0.0) else 0
            n_uni = n_rem - n_bal
            if n_sc > 0:
                out.append(spool[rng.integers(0, len(spool), size=n_sc)])
            if n_bal > 0:
                f_idx = rng.integers(0, len(fpools), size=n_bal)
                for fi in f_idx:
                    fp = fpools[fi]
                    out.append(fp[rng.integers(0, len(fp), size=1)])
            if n_uni > 0:
                out.append(pool[rng.integers(0, len(pool), size=n_uni)])
        pairs = np.vstack(out)
        rng.shuffle(pairs)
        return pairs

    def make_raw_batch(self, rng, batch, share_2m=0.30, share_1m=0.30, share_05m=0.40, family_balance=0.80, scarce_share=0.15):
        """Ultra-fast CPU batch fetch + D4 dihedral aug + 512-entry 1D strata LUT (evaluated at full 256x256 on GPU)."""
        pairs = self.sample_indices(rng, batch, share_2m, share_1m, share_05m, family_balance=family_balance, scarce_share=scarce_share)
        LUT_N = 512
        rs = np.empty((batch, I.WIN, I.WIN), dtype=np.float32)
        cs = np.empty((batch, I.BOX, I.BOX), dtype=np.float32)
        ar = np.empty((batch, I.BOX, I.BOX), dtype=np.float32)
        bd = np.zeros((batch, LUT_N + 2), dtype=np.float32)  # [z_lo, inv_step, lut[0..LUT_N-1]]
        cv = np.empty((batch, I.COND_DIM), dtype=np.float32)
        dxs = np.empty((batch,), dtype=np.float32)
        for b, (pi, k) in enumerate(pairs):
            r0 = np.array(self.res0[pi][k], dtype=np.float32)
            c0 = np.array(self.coarse[pi][k], dtype=np.float32)
            a0 = np.array(self.area[pi][k], dtype=np.float32)
            dx = float(self.dx_arr[pi][k])
            cm = float(self.cmean_arr[pi][k])
            sq = self.sq_names[pi][k]
            prof = self.profiles[pi].get(sq)
            # Build 128-bin 1D elevation LUT on CPU (<0.02 ms), evaluated on full 256x256 up4(c0)+cm on GPU!
            if prof is not None:
                z_lo = float(c0.min()) + cm - 25.0
                z_hi = float(c0.max()) + cm + 25.0
                span = max(z_hi - z_lo, 1.0)
                z_grid = np.linspace(z_lo, z_lo + span, LUT_N, dtype=np.float32)
                smooth_m = float(rng.uniform(3.0, 12.0))
                z_jit = float(rng.uniform(-0.4 * smooth_m, 0.4 * smooth_m))
                bd[b, 0] = z_lo - cm  # relative to zero-mean c0 so GPU evaluates directly on u4_sharp!
                bd[b, 1] = float(LUT_N - 1) / span
                bd[b, 2:] = I.sample_beds_from_profile(prof, z_grid, smooth_m=smooth_m, z_jitter_m=z_jit)

            rot = int(rng.integers(0, 4))
            flp = bool(rng.integers(0, 2))
            if rot:
                r0 = np.rot90(r0, rot)
                c0 = np.rot90(c0, rot)
                a0 = np.rot90(a0, rot)
            if flp:
                r0 = np.fliplr(r0)
                c0 = np.fliplr(c0)
                a0 = np.fliplr(a0)
            rs[b] = r0
            cs[b] = c0
            ar[b] = a0
            cv[b] = self.cvec_base[pi][k]
            dxs[b] = dx
        return (torch.from_numpy(rs), torch.from_numpy(cs), torch.from_numpy(ar),
                torch.from_numpy(bd), torch.from_numpy(cv), torch.from_numpy(dxs))


@torch.no_grad()
def fit_scale_walk(packs, dev, n_samples=1536, seed=7):
    """Empirically fit multi-scale law (a0, beta, alpha_dx, y_scale), blur compensation (blur_c1, blur_c2),
    and per-scale amount centering directly on the packed 2m / 1m / 0.5m dataset."""
    rng = np.random.default_rng(seed)
    n_take = min(n_samples, len(packs.all_pairs))
    rs_c, cs_c, _, _, _, dx_c = packs.make_raw_batch(rng, n_take, 0.40, 0.25, 0.35)
    bs = 64
    log_s, log_dx_o, log_r = [], [], []

    # Pass 1: joint log-linear regression log(r_norm) = log(a0) + beta * log(s_norm) + alpha_dx * log2(dx / REF_DX)
    for k0 in range(0, n_take, bs):
        r0 = rs_c[k0:k0 + bs].to(dev)
        c0 = cs_c[k0:k0 + bs].to(dev)
        dxb = dx_c[k0:k0 + bs].to(dev).view(-1, 1, 1)
        u4 = I.up4_t(c0)
        hp = u4 - I.gauss_t(u4, I.HP_CELLS)
        s_norm = torch.sqrt(I.gauss_t((hp / dxb) ** 2, I.BAND_CELLS).clamp(min=I.S_FLOOR_SLOPE ** 2))[:, I.I0:I.I0 + I.WIN, I.I0:I.I0 + I.WIN]
        r_norm = torch.sqrt(I.gauss_t((r0 / dxb) ** 2, I.BAND_CELLS).clamp(min=1e-8))
        dx_oct = torch.log2(dxb / I.REF_DX).expand_as(s_norm)
        ss = s_norm[:, 16:-16:16, 16:-16:16].reshape(-1).cpu().numpy()
        rr = r_norm[:, 16:-16:16, 16:-16:16].reshape(-1).cpu().numpy()
        dd = dx_oct[:, 16:-16:16, 16:-16:16].reshape(-1).cpu().numpy()
        ok = (ss > 0.02) & (rr > 0.005)
        if ok.any():
            log_s.append(np.log(ss[ok]))
            log_r.append(np.log(rr[ok]))
            log_dx_o.append(dd[ok])

    ls, lr, ldo = np.concatenate(log_s), np.concatenate(log_r), np.concatenate(log_dx_o)
    X = np.stack([np.ones_like(ls), ls, ldo * math.log(2.0)], axis=1)
    coef = np.linalg.lstsq(X, lr, rcond=None)[0]
    a0 = float(math.exp(coef[0]))
    beta = float(np.clip(coef[1], 0.5, 1.25))
    alpha_dx = float(np.clip(coef[2], -0.4, 0.4))

    # Pass 2: measure y_scale at blur=0, per-scale std, blur compensation, and per-scale amount medians
    test_blurs = [0.0, 0.15, 0.30, 0.45]
    blur_stds = {}
    per_scale_sq = {"2m": [0.0, 0], "1m": [0.0, 0], "05m": [0.0, 0]}
    am_by = {"2m": [], "1m": [], "05m": []}

    for bl in test_blurs:
        sq_sum, cnt = 0.0, 0
        for k0 in range(0, min(n_take, 768), bs):
            r0 = rs_c[k0:k0 + bs].to(dev)
            c0 = cs_c[k0:k0 + bs].to(dev)
            dxs = dx_c[k0:k0 + bs]
            dxb = dxs.to(dev).view(-1, 1, 1)
            u4_sharp = I.up4_t(c0)[:, I.I0:I.I0 + I.WIN, I.I0:I.I0 + I.WIN]
            fine = u4_sharp + r0
            c_b = I.gauss_t(c0, bl) if bl > 0 else c0
            u4_b = I.up4_t(c_b)
            hp_b = u4_b - I.gauss_t(u4_b, I.HP_CELLS)
            sc_m = dxb * I.scale_rel_t(hp_b, dxb, a0, beta, alpha_dx)
            tgt = fine - u4_b[:, I.I0:I.I0 + I.WIN, I.I0:I.I0 + I.WIN]
            yn = (tgt / sc_m).clamp(-12.0, 12.0)
            sq_sum += float((yn ** 2).sum())
            cnt += yn.numel()
            if bl == 0.0:
                r_tile = torch.sqrt((tgt ** 2).mean((-2, -1)).clamp(min=1e-6))
                s_tile = torch.sqrt((sc_m ** 2).mean((-2, -1)).clamp(min=1e-6))
                ams = torch.log(r_tile / s_tile).cpu().numpy()
                yn_np = (yn ** 2).mean((-2, -1)).cpu().numpy()
                for bi, dxv in enumerate(dxs.numpy()):
                    tag = "2m" if dxv >= 1.5 else ("1m" if dxv >= 0.75 else "05m")
                    per_scale_sq[tag][0] += float(yn_np[bi])
                    per_scale_sq[tag][1] += 1
                    am_by[tag].append(float(ams[bi]))
        blur_stds[bl] = math.sqrt(sq_sum / max(cnt, 1))

    y_scale = float(blur_stds[0.0])
    ratios = np.array([blur_stds[b] / max(y_scale, 1e-6) for b in test_blurs])
    bs_arr = np.array(test_blurs)
    A = np.stack([bs_arr[1:], bs_arr[1:] ** 2], axis=1)
    c1, c2 = np.linalg.lstsq(A, ratios[1:] - 1.0, rcond=None)[0]
    c1, c2 = float(max(c1, 0.0)), float(max(c2, 0.0))

    scale_stds = {k: round(math.sqrt(v[0] / max(v[1], 1)) / y_scale, 3) for k, v in per_scale_sq.items() if v[1] > 0}
    am_med = {k: round(float(np.median(v)), 4) for k, v in am_by.items() if v}
    return {
        "a0": round(a0, 5), "beta": round(beta, 5), "alpha_dx": round(alpha_dx, 5),
        "y_scale": round(y_scale, 5),
        "blur_c1": round(c1, 4), "blur_c2": round(c2, 4),
        "blur_raw_ratios": {str(k): round(v / y_scale, 3) for k, v in blur_stds.items()},
        "per_scale_y_std": scale_stds,
        "amount_mean_2m": am_med.get("2m", 0.0),
        "amount_mean_1m": am_med.get("1m", am_med.get("2m", 0.0)),
        "amount_mean_05m": am_med.get("05m", am_med.get("2m", 0.0)),
    }


@torch.no_grad()
def synthesize_pass1_coarse_gpu(pass1_net, c96_c, meta, dev, gen, amp=True, fam_vec=None):
    """Blueprint v3.2 Phase 5 fix: synthesize on-policy Pass-1 (8m -> 2m) 96x96 coarse grids for 0.5 m Pass-2.
    Coarsens c96_c (96x96 @ 2m) -> 24x24 @ 8m -> reflect-pads to 96x96 @ 8m -> runs frozen 1-step pass1_net
    at dx=2.0m (256x256 output) -> center-crops [80:176, 80:176] (exact 96x96 @ 2m aligned with c96_c)."""
    B = c96_c.shape[0]
    c8 = F.avg_pool2d(c96_c[:, None], 4, 4)[:, 0]              # [B, 24, 24] @ 8m
    x_pad = c8[:, None]
    rem = 36
    while rem > 0:
        step = min(rem, int(x_pad.shape[-1]) - 1, int(x_pad.shape[-2]) - 1)
        x_pad = F.pad(x_pad, (step, step, step, step), mode="reflect")
        rem -= step
    c8_pad = x_pad[:, 0]                                       # [B, 96, 96] @ 8m
    c8_pad = c8_pad - c8_pad.mean((-2, -1), keepdim=True)
    u4_p1 = I.up4_t(c8_pad)                                    # [B, 384, 384] @ 2m
    hp_c = float(meta.get("hp_cells", I.HP_CELLS))
    band_c = float(meta.get("band_cells", I.BAND_CELLS))
    sf_sl = float(meta.get("s_floor_slope", I.S_FLOOR_SLOPE))
    hp_p1 = u4_p1 - I.gauss_t(u4_p1, hp_c)
    dxb2 = torch.full((B, 1, 1), 2.0, device=dev, dtype=torch.float32)
    sc_rel = I.scale_rel_t(hp_p1, dxb2, meta["a0"], meta["beta"], meta.get("alpha_dx", 0.0),
                           band_cells=band_c, s_floor_slope=sf_sl)
    sc_m = dxb2 * sc_rel
    sl = slice(I.I0, I.I0 + I.WIN)
    u4_w, hp_w = u4_p1[:, sl, sl], hp_p1[:, sl, sl]
    cop0 = ((u4_w - u4_w.mean((-2, -1), keepdim=True)) / (I.SKEL_MULT * dxb2)).clamp(-15.0, 15.0)
    cop_hp = (hp_w / (I.HP_MULT * dxb2)).clamp(-20.0, 20.0)
    log_sc = (torch.log(sc_rel.clamp(min=1e-5)) / 3.0).clamp(-4.0, 4.0)
    zeros = torch.zeros_like(cop0)
    csp_p1 = torch.stack([cop0, cop_hp, log_sc, zeros, zeros, zeros, zeros], dim=1)
    cv_p1 = torch.zeros((B, I.COND_DIM), device=dev, dtype=torch.float32)
    if fam_vec is not None:
        cv_p1[:, 6:26] = fam_vec[:, 6:26]
    cv_p1[:, 26] = float(I.dx_to_log(2.0))
    cv_p1[:, 27] = 1.0
    z_p1 = torch.randn((B, 1, I.WIN, I.WIN), generator=gen).to(dev, non_blocking=True)
    s_max = torch.full((B,), LN.SMAX, device=dev)
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
        y_p1 = LN.denoise(pass1_net, z_p1 * LN.SMAX, s_max, csp_p1, cv_p1).float()
    if int(meta.get("student_steps", 1)) >= 2:
        smid = float(meta.get("mid_sigma", 1.8))
        z_p2 = torch.randn((B, 1, I.WIN, I.WIN), generator=gen).to(dev, non_blocking=True)
        s_mid = torch.full((B,), smid, device=dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda" and smid >= 0.25):
            y_p1 = LN.denoise(pass1_net, y_p1 + z_p2 * smid, s_mid, csp_p1, cv_p1).float()
    y_p1 = y_p1[:, 0]
    h2m = u4_w + y_p1 * sc_m * float(meta["y_scale"])          # [B, 256, 256] @ 2m
    c96_syn = h2m[:, 80:176, 80:176]                           # [B, 96, 96] @ 2m exact center!
    c96_syn = c96_syn + (c96_c.mean((-2, -1), keepdim=True) - c96_syn.mean((-2, -1), keepdim=True))
    return c96_syn


@torch.no_grad()
def assemble_gpu_batch_walk(r0, c96, ar96, beds256, cvec_base, dx_t, meta, drop, amount_noise, gen,
                            blur_prob=0.20, pass1_net=None, pass1_prob=0.0, amp=True, return_syn_mask=False,
                            return_sc=False, dx_cpu=None, extra_syn_mask=None):
    """Vectorized GPU batch builder matching exam_walk.py and C++ runtime bit-for-bit, with on-policy Pass-1
    rollout conditioning, clean unblurred intrinsic am_raw, and zero blur_s / amount-dial leakage."""
    B = r0.shape[0]
    dev = r0.device
    dxb = dx_t.view(B, 1, 1)
    sl = slice(I.I0, I.I0 + I.WIN)

    c_mean = c96.mean((-2, -1), keepdim=True)
    c_c = c96 - c_mean
    u4_sharp_pad = I.up4_t(c_c)
    u4_sharp = u4_sharp_pad[:, sl, sl]
    fine = u4_sharp + r0

    # Optional on-policy synthetic Pass-1 rollout conditioning on 0.5 m samples (recomputes D8 ar96; zero GT drain leak!)
    c_b = c_c.clone()
    ar_in = ar96
    dx_cpu = dx_cpu if dx_cpu is not None else (dx_t.detach().cpu() if dx_t.device.type != "cpu" else dx_t)
    is_syn_c = (extra_syn_mask.detach().cpu().bool() if (extra_syn_mask is not None and extra_syn_mask.device.type != "cpu")
                else (extra_syn_mask.bool().clone() if extra_syn_mask is not None else torch.zeros(B, dtype=torch.bool)))
    do_deg_c = torch.zeros(B, dtype=torch.bool)
    if pass1_net is not None and pass1_prob > 0.0:
        do_p1_c = (dx_cpu < 0.75) & (~is_syn_c) & (torch.rand(B, generator=gen) < pass1_prob)
        if bool(do_p1_c.any()):
            idx_p1_g = torch.nonzero(do_p1_c, as_tuple=False).squeeze(1).to(dev, non_blocking=True)
            c_syn = synthesize_pass1_coarse_gpu(
                pass1_net, c_c[idx_p1_g], meta, dev, gen, amp=amp, fam_vec=cvec_base[idx_p1_g]
            )
            c_b[idx_p1_g] = c_syn
            c_np = c_syn.detach().cpu().numpy()
            if len(c_np) > 1:
                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(max_workers=min(len(c_np), 8)) as ex:
                    ar_syn = np.stack(list(ex.map(lambda x: I.drain_log10_cells(x).astype(np.float32), [c_np[j] for j in range(len(c_np))])), axis=0)
            else:
                ar_syn = I.drain_log10_cells(c_np[0]).astype(np.float32)[None]
            ar_in = ar96.clone()
            ar_in[idx_p1_g] = torch.from_numpy(ar_syn).to(dev, non_blocking=True)
            is_syn_c = is_syn_c | do_p1_c

    # Mild two-sided Pass-1 coarse degradation (0.18 on dx<0.75 for 2-pass cascade, blur_prob=0.10 on 1m/2m):
    # Heavy synthetic blur/chatter without a blur_s oracle makes Pass 2 fight itself (chatter on casc_glacial + soft w05_canyon);
    # true 2-pass cascade alignment is finished in lv_walk_distill.py Phase B with frozen on-policy --pass1-ckpt.
    if blur_prob > 0.0:
        u_b_c = torch.rand(B, generator=gen)
        p_05 = 0.0 if (pass1_net is not None and pass1_prob > 0.0) else max(float(blur_prob), 0.18)
        p_deg_c = torch.where(dx_cpu < 0.75, torch.full_like(dx_cpu, p_05),
                              torch.full_like(dx_cpu, float(blur_prob)))
        do_deg_c = (u_b_c < p_deg_c) & (~is_syn_c)
        if bool(do_deg_c.any()):
            u_mode_c = torch.rand(B, generator=gen)
            do_soft_c = do_deg_c & (u_mode_c < 0.60)
            do_chat_c = do_deg_c & (u_mode_c >= 0.60)
            if bool(do_soft_c.any()):
                u_kind_c = torch.rand(B, generator=gen)
                do_blur_c = do_soft_c & (u_kind_c < 0.55)
                do_atten_c = do_soft_c & (u_kind_c >= 0.55)
                if bool(do_blur_c.any()):
                    b_idx_c = torch.randint(0, len(BLUR_BUCKETS), (B,), generator=gen)
                    for bi, sig in enumerate(BLUR_BUCKETS):
                        sel_c = do_blur_c & (b_idx_c == bi)
                        if bool(sel_c.any()):
                            sel = torch.nonzero(sel_c, as_tuple=False).squeeze(1).to(dev, non_blocking=True)
                            c_b[sel] = I.gauss_t(c_c[sel], sig)
                if bool(do_atten_c.any()):
                    n_at = int(do_atten_c.sum())
                    sel_at = torch.nonzero(do_atten_c, as_tuple=False).squeeze(1).to(dev, non_blocking=True)
                    c_low = I.gauss_t(c_c[sel_at], 1.2)
                    g = (0.65 + 0.25 * torch.rand((n_at, 1, 1), generator=gen)).to(dev, non_blocking=True)
                    c_b[sel_at] = c_low + g * (c_c[sel_at] - c_low)
            if bool(do_chat_c.any()):
                n_ch = int(do_chat_c.sum())
                sel_ch = torch.nonzero(do_chat_c, as_tuple=False).squeeze(1).to(dev, non_blocking=True)
                c_sub = c_c[sel_ch]
                hp_c = c_sub - I.gauss_t(c_sub, 0.8)
                rms_c = torch.sqrt((hp_c ** 2).mean((-2, -1), keepdim=True).clamp(min=0.0025))
                alpha = (0.04 + 0.06 * torch.rand((n_ch, 1, 1), generator=gen)).to(dev, non_blocking=True)
                eps = (0.01 + 0.02 * torch.rand((n_ch, 1, 1), generator=gen)).to(dev, non_blocking=True)
                c_b[sel_ch] = c_sub + alpha * hp_c + eps * rms_c * torch.randn_like(c_sub)

    u4_pad = I.up4_t(c_b)
    hp_c = float(meta.get("hp_cells", I.HP_CELLS))
    band_c = float(meta.get("band_cells", I.BAND_CELLS))
    sf_sl = float(meta.get("s_floor_slope", I.S_FLOOR_SLOPE))
    hp_pad = u4_pad - I.gauss_t(u4_pad, hp_c)
    sc_rel = I.scale_rel_t(hp_pad, dxb, meta["a0"], meta["beta"], meta.get("alpha_dx", 0.0),
                           band_cells=band_c, s_floor_slope=sf_sl)
    sc_m = dxb * sc_rel

    sl = slice(I.I0, I.I0 + I.WIN)
    u4_w = u4_pad[:, sl, sl]
    hp_w = hp_pad[:, sl, sl]
    tgt = fine - u4_w
    y = torch.nan_to_num(tgt / (sc_m * float(meta["y_scale"])), nan=0.0, posinf=0.0, neginf=0.0).clamp(-12.0, 12.0)

    # Drainage: bilinear upsample interior [16:80, 16:80] of 96x96 coarse log10(acc_cells) + mild ±0.15 jitter
    a_core = ar_in[:, None, I.MARGIN:I.MARGIN + I.WIN // I.C, I.MARGIN:I.MARGIN + I.WIN // I.C]
    dr_jit = (torch.rand((B, 1, 1), generator=gen).to(dev, non_blocking=True) * 0.30 - 0.15)
    dr = ((F.interpolate(a_core, size=(I.WIN, I.WIN), mode="bilinear", align_corners=False)[:, 0] + dr_jit) / I.DRAIN_DIV).clamp(0.0, 1.5)

    # Clean intrinsic per-tile roughness scalar from UNBLURRED (r0, sc_m_sharp) — never leaks Pass-1/blur inflation!
    hp_sharp_pad = u4_sharp_pad - I.gauss_t(u4_sharp_pad, hp_c)
    sc_m_sharp = dxb * I.scale_rel_t(hp_sharp_pad, dxb, meta["a0"], meta["beta"], meta.get("alpha_dx", 0.0),
                                     band_cells=band_c, s_floor_slope=sf_sl)
    r_tile = torch.sqrt((r0[:, 16:-16, 16:-16] ** 2).mean((-2, -1)).clamp(min=1e-6))
    s_tile = torch.sqrt((sc_m_sharp[:, 16:-16, 16:-16] ** 2).mean((-2, -1)).clamp(min=1e-6))
    am_c = torch.where(dx_t >= 1.5, float(meta.get("amount_mean_2m", 0.0)),
                       torch.where(dx_t >= 0.75, float(meta.get("amount_mean_1m", 0.0)),
                                   float(meta.get("amount_mean_05m", 0.0))))
    am_raw = torch.log(r_tile / s_tile) - am_c

    def keep(p):
        return (torch.rand(B, generator=gen).to(dev, non_blocking=True) >= p).float()

    keep_all = keep(drop.get("all", 0.08))
    keep_hp = keep(drop.get("skel_hp", 0.10))
    keep_dr = keep(drop.get("drain", 0.25))
    # Never leak real GT cliff-bed profiles onto synthetic lv75/Pass-1 rollout rows!
    keep_bd = keep(drop.get("beds", 0.50)) * (~is_syn_c.to(dev, non_blocking=True)).float()
    # Force keep_am=0 on Pass-1 synthetic & degraded rows so unconditioned denoiser learns full cascade recovery!
    keep_am = keep(drop.get("amount", 0.50)) * (~(is_syn_c | do_deg_c).to(dev, non_blocking=True)).float()
    keep_cl = keep(drop.get("climate", 0.20))
    keep_fm = keep(drop.get("family", 0.20))

    m4 = lambda k: k[:, None, None]
    cop0 = ((u4_w - u4_w.mean((-2, -1), keepdim=True)) / (I.SKEL_MULT * dxb)).clamp(-15.0, 15.0)
    cop_hp = (hp_w / (I.HP_MULT * dxb)).clamp(-20.0, 20.0)
    log_sc = (torch.log(sc_rel.clamp(min=1e-5)) / 3.0).clamp(-4.0, 4.0)

    if beds256.ndim == 2:
        # 1D LUT [B, LUT_N+2] evaluated on actual coarse elevation u4_w + c_mean (matches runtime & Pass-1 cascade!)
        z_lo_rel = beds256[:, 0].view(B, 1, 1)
        inv_step = beds256[:, 1].view(B, 1, 1)
        lut = beds256[:, 2:]
        lut_n = lut.shape[1]
        z_rel = u4_w + c_mean
        u_lut = ((z_rel - z_lo_rel) * inv_step).clamp(0.0, float(lut_n - 1) - 1e-4)
        lo_idx = u_lut.long()
        frac = u_lut - lo_idx.float()
        v0 = torch.gather(lut, 1, lo_idx.reshape(B, -1)).view(B, I.WIN, I.WIN)
        v1 = torch.gather(lut, 1, (lo_idx + 1).clamp(max=lut_n - 1).reshape(B, -1)).view(B, I.WIN, I.WIN)
        beds256 = (v0 * (1.0 - frac) + v1 * frac).clamp(0.0, 1.0)
    elif beds256.shape[-1] != I.WIN or beds256.shape[-2] != I.WIN:
        beds256 = F.interpolate(beds256[:, None], size=(I.WIN, I.WIN), mode="bilinear", align_corners=False)[:, 0]

    cond_sp = torch.nan_to_num(torch.stack([
        cop0,
        cop_hp * m4(keep_hp),
        log_sc,
        dr * m4(keep_dr),
        m4(keep_dr).expand_as(dr),
        beds256 * m4(keep_bd),
        m4(keep_bd).expand_as(beds256),
    ], 1) * keep_all[:, None, None, None], nan=0.0, posinf=0.0, neginf=0.0)

    am_n = (torch.randn(B, generator=gen).to(dev, non_blocking=True) * amount_noise) if amount_noise > 0 else 0.0
    cvec = torch.nan_to_num(cvec_base.clone(), nan=0.0, posinf=0.0, neginf=0.0)
    cvec[:, 0] = (am_raw + am_n).clamp(-2.5, 2.5) * keep_am
    cvec[:, 1] = keep_am
    cvec[:, 2:6] = 0.0  # Commercial-clean: ZERO WorldClim
    cvec[:, 6:26] *= keep_fm[:, None]
    # Keep dx_log (cv[26:28]) ALWAYS told except during unconditional keep_all==0 CFG dropout
    cvec *= keep_all[:, None]
    if return_sc:
        return y[:, None], cond_sp, cvec, sc_rel[:, None], keep_all
    if return_syn_mask:
        return y[:, None], cond_sp, cvec, is_syn_c.to(dev, non_blocking=True)
    return y[:, None], cond_sp, cvec


class Uncertainty(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1, hidden), nn.SiLU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, sigma):
        return self.net(torch.log(sigma)[:, None] / 4.0)[:, 0].clamp(-6.0, 6.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--packs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=160000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--ckpt-every", type=int, default=2000)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--lr-ref", type=int, default=20000)
    ap.add_argument("--ch", default="48,96,192,384")
    ap.add_argument("--blocks", default="2,2,3,3")
    ap.add_argument("--td", type=int, default=192)
    ap.add_argument("--share-2m", type=float, default=0.30)
    ap.add_argument("--share-1m", type=float, default=0.30)
    ap.add_argument("--share-05m", type=float, default=0.40)
    ap.add_argument("--family-balance", type=float, default=0.80, help="Fraction of each scale pool drawn equally across terrain families")
    ap.add_argument("--scarce-share", type=float, default=0.20, help="Fraction of each scale pool drawn from scarce steep/cliff families")
    ap.add_argument("--drop-beds", type=float, default=0.25, help="Strata beds dropout probability (overrides meta on resume)")
    ap.add_argument("--drop-amount", type=float, default=0.55, help="Amount dial dropout probability (overrides meta on resume)")
    ap.add_argument("--fine-sigma-prob", type=float, default=0.25, help="Fraction of batch drawn from low-sigma [0.002, 0.50] covering full Karras tail")
    ap.add_argument("--struct-w", type=float, default=0.0, help="Optional strictly signed-only low-sigma (<=0.03) Laplacian+gradient match (0.0 = pure Tweedie MSE)")
    ap.add_argument("--blur-prob", type=float, default=0.15)
    ap.add_argument("--exam-every", type=int, default=20000)
    ap.add_argument("--exam-steps", type=int, default=36)
    ap.add_argument("--exam-quick", action="store_true")
    ap.add_argument("--milestone-every", type=int, default=20000)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--speed", default="compile", choices=("eager", "cudnn", "cl", "compile", "compile_cl"))
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init-from", default="", help="Warm-start teacher weights (.pt) with fresh opt/EMA/step=0")
    ap.add_argument("--init-meta", default="", help="Optional meta.json to preserve exact warm-start scale law")
    ap.add_argument("--pass1-ckpt", default="", help="Frozen 1-step Pass-1 checkpoint for synthetic Pass-1 rollout conditioning")
    ap.add_argument("--pass1-prob", type=float, default=0.25, help="Fraction of 0.5m windows using synthetic Pass-1 rollout")
    ap.add_argument("--push", default="")
    ap.add_argument("--minutes", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = device()
    torch.manual_seed(a.seed)
    packs = PacksWalk(a.packs)
    print("PACKS_WALK " + json.dumps({k: v for k, v in packs.summary.items() if k != "families"}), flush=True)

    ch = tuple(int(v) for v in a.ch.split(","))
    blocks = tuple(int(v) for v in a.blocks.split(","))

    if a.resume and a.push:
        LT.pull_resume_ckpt(a.push, out)
    meta_f = out / "meta.json"
    if a.resume and meta_f.exists():
        meta = json.loads(meta_f.read_text())
        meta.setdefault("drop", {})
        meta["drop"]["beds"] = float(a.drop_beds)
        meta["drop"]["amount"] = float(a.drop_amount)
    else:
        if a.init_meta and Path(a.init_meta).is_file():
            im = json.loads(Path(a.init_meta).read_text())
            sc_info = {k: im[k] for k in ("a0", "beta", "alpha_dx", "y_scale", "blur_c1", "blur_c2", "blur_raw_ratios", "per_scale_y_std", "amount_mean_2m", "amount_mean_1m", "amount_mean_05m") if k in im}
        else:
            sc_info = fit_scale_walk(packs, dev)
        meta = {
            **sc_info,
            "arch": "LevelUNet-v2", "zero_worldclim": True, "pass1_prob": a.pass1_prob if a.pass1_ckpt else 0.0,
            "level": "lv_walk",
            "ch": list(ch), "blocks": list(blocks), "td": a.td, "attn": True, "attn_levels": None,
            "spatial_in": LN.SPATIAL_IN, "cond_dim": I.COND_DIM, "families": I.FAMILIES,
            "ref_dx": I.REF_DX, "coarse_factor": I.C, "crop": I.WIN, "margin": I.MARGIN,
            "hp_cells": I.HP_CELLS, "band_cells": I.BAND_CELLS, "s_floor_slope": I.S_FLOOR_SLOPE,
            "skel_mult": I.SKEL_MULT, "hp_mult": I.HP_MULT, "drain_div": I.DRAIN_DIV,
            "p_mean": P_MEAN, "p_std": P_STD, "batch": a.batch, "blur_prob": a.blur_prob,
            "shares": {"2m": a.share_2m, "1m": a.share_1m, "05m": a.share_05m},
            "drop": {"amount": float(a.drop_amount), "drain": 0.25, "beds": float(a.drop_beds), "skel_hp": 0.10, "climate": 1.0, "family": 0.20, "all": 0.08},
            "packs": packs.summary,
        }
        meta_f.write_text(json.dumps(meta, indent=1) + "\n")
    print("META " + json.dumps({k: meta[k] for k in ("a0", "beta", "alpha_dx", "y_scale", "blur_c1", "blur_c2", "per_scale_y_std") if k in meta}), flush=True)

    net = LN.LevelUNet(cin=LN.SPATIAL_IN, cond_dim=I.COND_DIM, ch=ch, blocks=blocks, td=a.td, attn=True).to(dev)
    unc = Uncertainty().to(dev)
    emas = {p: PowerEma(net, p) for p in EMAS}
    opt = torch.optim.AdamW(list(net.parameters()) + list(unc.parameters()), lr=a.lr, betas=(0.9, 0.99), weight_decay=0.0, fused=(dev.type == "cuda"))

    pass1_net = None
    if a.pass1_ckpt and Path(a.pass1_ckpt).is_file() and a.pass1_prob > 0.0:
        pass1_net = LN.LevelUNet(cin=LN.SPATIAL_IN, cond_dim=I.COND_DIM, ch=ch, blocks=blocks, td=a.td, attn=True).to(dev).eval()
        sd_p1 = torch.load(a.pass1_ckpt, map_location="cpu", weights_only=False)
        if isinstance(sd_p1, dict) and "net" in sd_p1 and "ema" in sd_p1:
            sd_p1 = sd_p1["ema"].get("0.05", sd_p1["net"]) if isinstance(sd_p1["ema"], dict) else sd_p1["ema"]
        sd_p1 = {k.replace("_orig_mod.", ""): v for k, v in sd_p1.items()}
        pass1_net.load_state_dict(sd_p1, strict=True)
        for p in pass1_net.parameters():
            p.requires_grad_(False)
        # Keep frozen pass1_net eager bf16 (variable-length idx_p1_g sub-batches would trigger torch.compile recompiles!)
        print(f"Loaded frozen Pass-1 rollout conditioner from {a.pass1_ckpt} (p={a.pass1_prob}, eager bf16)", flush=True)

    ck = out / "ckpt.pt"
    step = 0
    if a.resume and ck.exists():
        st = torch.load(ck, map_location="cpu", weights_only=False)
        net.load_state_dict(st["net"])
        unc.load_state_dict(st["unc"])
        opt.load_state_dict(st["opt"])
        for p, em in emas.items():
            if str(p) in st["ema"]:
                em.net.load_state_dict(st["ema"][str(p)])
        step = int(st["step"])
        print(f"resumed at step {step}", flush=True)
    elif a.init_from and Path(a.init_from).is_file():
        sd_raw = torch.load(a.init_from, map_location="cpu", weights_only=False)
        if isinstance(sd_raw, dict) and "net" in sd_raw and "ema" in sd_raw:
            sd_raw = sd_raw["ema"].get("0.1", sd_raw["ema"].get("0.05", sd_raw["net"])) if isinstance(sd_raw["ema"], dict) else sd_raw["ema"]
        sd_raw = {k.replace("_orig_mod.", ""): v for k, v in sd_raw.items()}
        net.load_state_dict(sd_raw, strict=True)
        for em in emas.values():
            em.net.load_state_dict(sd_raw, strict=True)
        print(f"Warm-started lv-walk v3 teacher & EMAs from {a.init_from}", flush=True)

    net, run = cuda_speed(net, a.speed)
    nparams = sum(p.numel() for p in net.parameters()) / 1e6
    print(f"LvWalk Teacher | {nparams:.2f}M params | dev={dev} | amp={a.amp} | speed={a.speed}", flush=True)

    stream = batch_stream(
        lambda rng: packs.make_raw_batch(rng, a.batch, a.share_2m, a.share_1m, a.share_05m,
                                         family_balance=a.family_balance, scarce_share=a.scarce_share),
        seed=a.seed + 17 * step, workers=a.workers,
    )
    gen = torch.Generator(device="cpu").manual_seed(a.seed + step)
    gpu_gen = torch.Generator(device=dev).manual_seed(a.seed + step + 997)
    t_start, t_log, seen, nan_streak = time.time(), time.time(), [], 0

    def save():
        tmp = Path(str(ck) + ".tmp")
        torch.save({
            "net": net.state_dict(), "unc": unc.state_dict(), "opt": opt.state_dict(),
            "ema": {str(p): em.net.state_dict() for p, em in emas.items()},
            "step": step, "meta": meta,
        }, tmp)
        os.replace(tmp, ck)

    ga = max(1, int(a.grad_accum))
    while step < a.steps:
        opt.zero_grad(set_to_none=True)
        mse_sum, ok_step = 0.0, True
        for _ in range(ga):
            r0_c, c96_c, ar_c, bd_c, cv_c, dx_c = next(stream)
            y, cond_sp, cond_vec, sc_rel_u, keep_all_u = assemble_gpu_batch_walk(
                r0_c.to(dev, non_blocking=True), c96_c.to(dev, non_blocking=True),
                ar_c.to(dev, non_blocking=True), bd_c.to(dev, non_blocking=True),
                cv_c.to(dev, non_blocking=True), dx_c.to(dev, non_blocking=True),
                meta, meta["drop"], 0.10, gen, blur_prob=a.blur_prob,
                pass1_net=pass1_net, pass1_prob=(a.pass1_prob if pass1_net is not None else 0.0),
                amp=a.amp, return_sc=True, dx_cpu=dx_c,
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
            x_t = y + sigma.view(-1, 1, 1, 1) * torch.randn(y.shape, device=dev, generator=gpu_gen)

            if split_fp32:
                # Static-shape split-FP32: [:n_fine] (sigma<0.25) strict FP32, [n_fine:] (sigma>=0.25) bf16 Tensor Cores + FlashAttn
                with torch.autocast(dev.type, enabled=False):
                    pred_lo = LN.denoise(run, x_t[:n_fine], sigma[:n_fine], cond_sp[:n_fine], cond_vec[:n_fine])
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=True):
                    pred_hi = LN.denoise(run, x_t[n_fine:], sigma[n_fine:], cond_sp[n_fine:], cond_vec[n_fine:])
                pred_f = torch.cat([pred_lo.float(), pred_hi.float()], dim=0)
            else:
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=a.amp and dev.type in ("cuda", "cpu")):
                    pred = LN.denoise(run, x_t, sigma, cond_sp, cond_vec)
                pred_f = pred.float()
            w_edm = ((sigma ** 2 + 1.0) / (sigma ** 2)).view(-1, 1, 1, 1)
            mse = (w_edm * ((pred_f - y) ** 2)).mean((1, 2, 3))
            u_w = unc(sigma)
            loss = (mse / torch.exp(u_w) + u_w).mean()

            # Strictly signed-only low-sigma (<=0.03) 1-px Laplacian + gradient match (ZERO unsigned .abs() grain!):
            if a.struct_w > 0.0:
                w_sig = ((1.0 - sigma / 0.03).clamp(min=0.0) * keep_all_u).view(B, 1, 1, 1)
                if float(w_sig.sum()) > 0.0:
                    sc_e = sc_rel_u.float().clamp(min=1e-4) * float(meta["y_scale"])
                    hp_d = pred_f * sc_e
                    hp_y = y.float() * sc_e
                    lp_d = hp_d[:, :, :-2, 1:-1] + hp_d[:, :, 2:, 1:-1] + hp_d[:, :, 1:-1, :-2] + hp_d[:, :, 1:-1, 2:] - 4.0 * hp_d[:, :, 1:-1, 1:-1]
                    lp_y = hp_y[:, :, :-2, 1:-1] + hp_y[:, :, 2:, 1:-1] + hp_y[:, :, 1:-1, :-2] + hp_y[:, :, 1:-1, 2:] - 4.0 * hp_y[:, :, 1:-1, 1:-1]
                    gx_d, gy_d = hp_d[:, :, 1:-1, 2:] - hp_d[:, :, 1:-1, :-2], hp_d[:, :, 2:, 1:-1] - hp_d[:, :, :-2, 1:-1]
                    gx_y, gy_y = hp_y[:, :, 1:-1, 2:] - hp_y[:, :, 1:-1, :-2], hp_y[:, :, 2:, 1:-1] - hp_y[:, :, :-2, 1:-1]
                    st_err = (0.5 * (lp_d - lp_y).abs() + 0.25 * ((gx_d - gx_y).abs() + (gy_d - gy_y).abs())) / sc_e[:, :, 1:-1, 1:-1]
                    loss = loss + float(a.struct_w) * (st_err * w_sig).sum() / (B * st_err.shape[-2] * st_err.shape[-1])

            (loss / ga).backward()
            mse_v = float(mse.mean().detach())
            if not math.isfinite(mse_v):
                ok_step = False
                break
            mse_sum += mse_v

        if not ok_step:
            opt.zero_grad(set_to_none=True)
            nan_streak += 1
            print(f"NAN_GUARD step {step + 1} streak={nan_streak}", flush=True)
            if nan_streak >= 5:
                raise SystemExit("aborting: 5 consecutive NaN losses")
            continue
        nan_streak = 0

        lr = sqrt_lr(a.lr, step + 1, a.warmup, a.lr_ref)
        for g in opt.param_groups:
            g["lr"] = lr
        gn = float(torch.nn.utils.clip_grad_norm_(list(net.parameters()) + list(unc.parameters()), 1.0))
        if not math.isfinite(gn):
            opt.zero_grad(set_to_none=True)
            nan_streak += 1
            print(f"NAN_GRAD step {step + 1} streak={nan_streak}", flush=True)
            if nan_streak >= 5:
                raise SystemExit("aborting: 5 consecutive non-finite grad norms")
            continue
        opt.step()
        step += 1
        for em in emas.values():
            em.update(net, step)
        seen.append(mse_sum / ga)

        if step % a.log_every == 0 or step == a.steps:
            dt = time.time() - t_log
            ips = (len(seen) * a.batch * ga) / max(dt, 1e-6)
            print(f"step {step} /{a.steps} | mse={np.mean(seen):.4f} | lr={lr:.2e} | {ips:.1f} img/s | {(time.time() - t_start)/60:.1f}m", flush=True)
            t_log, seen = time.time(), []

        if a.ckpt_every and step % a.ckpt_every == 0 and not (a.milestone_every and step % a.milestone_every == 0):
            save()
            LT.push_files(a.push, [ck, meta_f], sync=False)

        if a.milestone_every and step % a.milestone_every == 0:
            save()
            pushed = [ck, meta_f]
            for p, em in emas.items():
                ep = out / f"ema-{p}.pt"
                torch.save(em.net.state_dict(), ep)
                mp = out / f"ema-step{step}-{p}.pt"
                shutil.copy2(ep, mp)
                pushed += [ep, mp]
            if a.exam_every and step % a.exam_every == 0 and EW.FIX.exists():
                for p, em in emas.items():
                    t_e = time.time()
                    rec, grounds = EW.evaluate_model(
                        em.net, meta, dev, steps=a.exam_steps, quick=a.exam_quick, amp=False, return_grounds=True,
                    )
                    rec["step"] = step
                    rec["ema"] = p
                    rec["seconds"] = round(time.time() - t_e, 1)
                    ef = out / f"exam-{step}-ema{p}.json"
                    ef.write_text(json.dumps(rec, indent=1) + "\n")
                    pushed.append(ef)
                    s = rec["summary"]
                    print(f"EXAM_WALK step={step} ema={p} ({rec['seconds']}s) | "
                          f"2m(am={s['dx_2m'].get('amount_med')},fl={s['dx_2m'].get('flats_med')},kid={s['dx_2m'].get('kid')}) | "
                          f"05m(am={s['dx_05m'].get('amount_med')},fl={s['dx_05m'].get('flats_med')},o45={s['dx_05m'].get('over45_med')},kid={s['dx_05m'].get('kid')}) | "
                          f"casc(am={s['cascade_2pass'].get('amount_med')},kid={s['cascade_2pass'].get('kid')}) | "
                          f"probes={json.dumps(s['probes'])}", flush=True)
                    if p == 0.10:
                        gf = out / f"grounds-{step}-ema{p}.npz"
                        np.savez_compressed(gf, **grounds)
                        pushed.append(gf)
            LT.push_files(a.push, pushed, sync=(step == a.steps))

        if a.minutes and (time.time() - t_start) / 60.0 >= a.minutes:
            save()
            pushed = [ck, meta_f]
            for p, em in emas.items():
                ep = out / f"ema-{p}.pt"
                torch.save(em.net.state_dict(), ep)
                pushed.append(ep)
            LT.push_files(a.push, pushed, sync=True)
            print(f"clean chunk exit at step {step} after {(time.time() - t_start) / 60.0:.1f} min", flush=True)
            break


if __name__ == "__main__":
    main()
