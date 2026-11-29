#!/usr/bin/env python3
"""Stage D Unified 240 m -> 30 m (`lv30-v2`) EDM Teacher Trainer.

Critic-hardened design (all B1-B7, H1-H6, S1-S5 fixes):
  - Backbone: 5-level dual-attention LevelUNet-v2 ch=(48,96,192,256,384), blocks=(2,2,2,3,3), attn_levels=(3,4),
    cond_dim=28 (38.2 M params, verified 100.0% ANE off=0, 22.7 ms/tile, fp16_rel=0.0089).
  - Pure EDM MSE + learned Uncertainty(sigma) + uniform rim_w=1.0 (exact Tweedie score identity, crisp stride=192 seams).
  - Mirror-safe scale law (hp_cells=8, band_cells=7 -> I.BAND_CELLS=7.0) with clean unblurred intrinsic `am_raw`
    and zero blur_s oracle leak (`keep_am=0` on degraded skeletons, `85/15` soft/chattery G2->30m degradation).
  - Balanced batch mix: 65% bare-earth lidar (is_lidar=1), 15% paired US/EU Copernicus (is_lidar=0, kills H1 confound),
    20% global bare Copernicus (is_lidar=0, Himalayas/Andes/Sahara/coasts). 70% sharp / 30% blurred s240 (S5).
  - Evaluates exam30.py (including H1 source_probe kill gate at step 40k, dial_probe, soft_skel_probe, seam_probe).

    python -u runtime/tdrt/tools/train/lv30_train.py --packs 'build/td-train/lv30*/lv30-*' --out build/td-train/lv30-v2-a --steps 160000 --amp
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

import exam30 as E30  # noqa: E402
import hygiene as HYG  # noqa: E402
import level_net as LN  # noqa: E402
import level_train as LT  # noqa: E402
import lv30_inputs as I  # noqa: E402
from train_util import PowerEma, batch_stream, cuda_speed, device, sample_split_sigma, sqrt_lr  # noqa: E402

EMAS = (0.05, 0.10)
P_MEAN, P_STD = math.log(2.0), 1.5
BLUR_BUCKETS = (0.20, 0.35, 0.50, 0.65, 0.75)


class Packs30:
    """Memory-mapped loader over commercial-clean lv30-* shards (zero Japan GSI, zero stereo, zero WorldClim)."""

    def __init__(self, pattern):
        all_dirs = sorted(Path(p) for p in glob.glob(pattern) if (Path(p) / "res0.npy").exists())
        dirs = [d for d in all_dirs if HYG.is_clean_name(d.name)]
        dropped_shards = len(all_dirs) - len(dirs)
        if not dirs:
            raise SystemExit(f"no commercial-clean lv30 packs matching {pattern!r}")
        self.res0, self.s240, self.area, self.cvec_base, self.is_lid = [], [], [], [], []
        self.pool_lid, self.pool_cop_pair, self.pool_cop_glob = [], [], []
        self.lid_by_fam = {}
        self.scarce_by_fam = {"sandstone_pillars": [], "karst_plateau": [], "karst": []}
        n_fam, n_coast, dropped_wins = 0, 0, 0
        for d in dirs:
            if not ((d / "s240.npy").exists() and (d / "area240.npy").exists() and (d / "meta.json").exists()):
                continue
            r = np.load(d / "res0.npy", mmap_mode="r")
            s = np.load(d / "s240.npy", mmap_mode="r")
            a = np.load(d / "area240.npy", mmap_mode="r")
            meta = json.loads((d / "meta.json").read_text())
            p_idx = len(self.res0)
            self.res0.append(r)
            self.s240.append(s)
            self.area.append(a)
            N = len(meta)
            cv = np.zeros((N, I.COND_DIM), dtype=np.float32)
            il = np.zeros(N, dtype=np.float32)
            for k, m in enumerate(meta):
                ll = m.get("lonlat")
                if isinstance(ll, (list, tuple)) and len(ll) >= 2:
                    lo, la = ll[0], ll[1]
                else:
                    lo, la = m.get("lon"), m.get("lat")
                if not HYG.is_clean_name(m.get("name", ""), lat=la, lon=lo) or HYG.in_held_boxes(la, lo, pad_km=2.0):
                    dropped_wins += 1
                    continue
                fam = I.norm_family(m.get("family", ""))
                fi = I.FAMILIES.index(fam) if fam else -1
                if fi >= 0:
                    n_fam += 1
                lid = float(m.get("is_lidar", 0))
                il[k] = lid
                # Commercial-clean: climate strictly None (cv[2:6]=0.0)
                cv[k] = I.build_cond_vec_np(0.0, False, None, False, fi, fi >= 0, lid, True)
                pair = (p_idx, k)
                if lid > 0.5:
                    self.pool_lid.append(pair)
                    if fam:
                        self.lid_by_fam.setdefault(fam, []).append(pair)
                    nm_l = m.get("name", "").lower()
                    if fam == "sandstone_pillars" or "pillar" in nm_l:
                        self.scarce_by_fam["sandstone_pillars"].append(pair)
                    elif fam == "karst_plateau":
                        self.scarce_by_fam["karst_plateau"].append(pair)
                    elif fam == "karst" or "karst" in d.name.lower():
                        self.scarce_by_fam["karst"].append(pair)
                elif int(m.get("paired_geo", 0)) == 1:
                    self.pool_cop_pair.append(pair)
                else:
                    self.pool_cop_glob.append(pair)
                if float((m.get("stats") or {}).get("coast_frac", 0.0)) >= 0.08:
                    n_coast += 1
            self.cvec_base.append(cv)
            self.is_lid.append(il)

        self.pool_lid = np.array(self.pool_lid, dtype=np.int32).reshape(-1, 2)
        self.lid_fam_pools = [np.array(v, dtype=np.int32).reshape(-1, 2) for v in self.lid_by_fam.values() if len(v) > 0]
        self.pool_cop_pair = np.array(self.pool_cop_pair, dtype=np.int32).reshape(-1, 2)
        self.pool_cop_glob = np.array(self.pool_cop_glob, dtype=np.int32).reshape(-1, 2)
        self.scarce_pools = [np.array(v, dtype=np.int32).reshape(-1, 2) for v in self.scarce_by_fam.values() if len(v) > 0]
        self.all_pairs = np.vstack([p for p in (self.pool_lid, self.pool_cop_pair, self.pool_cop_glob) if len(p)])
        self.summary = {
            "shards": len(dirs), "dropped_noncommercial_shards": dropped_shards, "dropped_noncommercial_wins": dropped_wins,
            "windows": len(self.all_pairs),
            "lidar": len(self.pool_lid), "lidar_fams": len(self.lid_fam_pools), "cop_paired": len(self.pool_cop_pair), "cop_global": len(self.pool_cop_glob),
            "pillars_karst": {k: len(v) for k, v in self.scarce_by_fam.items()}, "family_named": n_fam, "with_climate": 0, "coastal": n_coast,
        }

    def sample_indices(self, rng, batch, lidar_share=0.65, paired_share=0.15, family_balance=0.80, scarce_share=0.15):
        """Sample (pack_idx, row_idx) pairs respecting 65% lidar / 15% paired cop / 20% global cop with equal family balance & equal sub-family scarce cliff/karst boost."""
        if len(self.pool_lid) == 0 or (len(self.pool_cop_pair) == 0 and len(self.pool_cop_glob) == 0):
            sel = rng.integers(0, len(self.all_pairs), size=batch)
            return self.all_pairs[sel]
        n_lid = int(round(batch * lidar_share))
        n_pair = int(round(batch * paired_share)) if len(self.pool_cop_pair) else 0
        n_glob = max(0, batch - n_lid - n_pair) if len(self.pool_cop_glob) else 0
        rem = batch - n_lid - n_pair - n_glob
        n_lid += rem
        out = []
        if n_lid > 0:
            n_sc = int(round(n_lid * float(scarce_share))) if (self.scarce_pools and scarce_share > 0.0) else 0
            n_rem = n_lid - n_sc
            n_bal = int(round(n_rem * float(family_balance))) if (self.lid_fam_pools and family_balance > 0.0) else 0
            n_uni = n_rem - n_bal
            if n_sc > 0:
                s_idx = rng.integers(0, len(self.scarce_pools), size=n_sc)
                for si in s_idx:
                    sp = self.scarce_pools[si]
                    out.append(sp[rng.integers(0, len(sp), size=1)])
            if n_bal > 0:
                f_idx = rng.integers(0, len(self.lid_fam_pools), size=n_bal)
                for fi in f_idx:
                    fp = self.lid_fam_pools[fi]
                    out.append(fp[rng.integers(0, len(fp), size=1)])
            if n_uni > 0:
                out.append(self.pool_lid[rng.integers(0, len(self.pool_lid), size=n_uni)])
        if n_pair > 0:
            out.append(self.pool_cop_pair[rng.integers(0, len(self.pool_cop_pair), size=n_pair)])
        if n_glob > 0:
            out.append(self.pool_cop_glob[rng.integers(0, len(self.pool_cop_glob), size=n_glob)])
        pairs = np.vstack(out)
        rng.shuffle(pairs)
        return pairs

    def make_raw_batch(self, rng, batch, lidar_share=0.65, paired_share=0.15, family_balance=0.80, scarce_share=0.15):
        """Fast CPU batch fetch + D4 dihedral flips/rotations -> pinned tensors for GPU assembly."""
        pairs = self.sample_indices(rng, batch, lidar_share, paired_share, family_balance=family_balance, scarce_share=scarce_share)
        rs = np.empty((batch, I.WIN, I.WIN), dtype=np.float32)
        s24 = np.empty((batch, I.BOX240, I.BOX240), dtype=np.float32)
        ar = np.empty((batch, I.BOX240, I.BOX240), dtype=np.float32)
        cv = np.empty((batch, I.COND_DIM), dtype=np.float32)
        il = np.empty((batch,), dtype=np.float32)
        for b, (pi, k) in enumerate(pairs):
            r0 = np.array(self.res0[pi][k], dtype=np.float32)
            s0 = np.array(self.s240[pi][k], dtype=np.float32)
            a0 = np.array(self.area[pi][k], dtype=np.float32)
            rot = int(rng.integers(0, 4))
            flp = bool(rng.integers(0, 2))
            if rot:
                r0 = np.rot90(r0, rot)
                s0 = np.rot90(s0, rot)
                a0 = np.rot90(a0, rot)
            if flp:
                r0 = np.fliplr(r0)
                s0 = np.fliplr(s0)
                a0 = np.fliplr(a0)
            rs[b] = r0
            s24[b] = s0
            ar[b] = a0
            cv[b] = self.cvec_base[pi][k]
            il[b] = self.is_lid[pi][k]
        return (torch.from_numpy(rs), torch.from_numpy(s24), torch.from_numpy(ar),
                torch.from_numpy(cv), torch.from_numpy(il))


@torch.no_grad()
def fit_scale_30(packs, dev, n_samples=1024, seed=7):
    """Empirically fit (a0, beta, y_scale), quadratic blur compensation (blur_c1, blur_c2), and per-source amount
    centering (amount_mean_lid, amount_mean_cop) directly on the packed dataset (B6 & H4 fixes!)."""
    rng = np.random.default_rng(seed)
    n_take = min(n_samples, len(packs.all_pairs))
    rs_c, s24_c, _, _, il_c = packs.make_raw_batch(rng, n_take)
    bs = 64
    log_h, log_r = [], []
    # Pass 1: fit a0, beta on sharp (blur_s=0) patches
    for k0 in range(0, n_take, bs):
        r0 = rs_c[k0:k0 + bs].to(dev)
        s24 = s24_c[k0:k0 + bs].to(dev)
        sm = s24.mean((-2, -1), keepdim=True)
        sk = I.up240_t(s24 - sm)
        hp = sk - I.gauss_t(sk, I.HP_CELLS)
        h_rms = torch.sqrt(I.gauss_t(hp ** 2, I.BAND_CELLS).clamp(min=I.S_FLOOR ** 2))[:, I.I0:I.I0 + I.WIN, I.I0:I.I0 + I.WIN]
        r_rms = torch.sqrt(I.gauss_t(r0 ** 2, I.BAND_CELLS).clamp(min=I.S_FLOOR ** 2))
        # Subsample every 16 px
        hs = h_rms[:, 16:-16:16, 16:-16:16].reshape(-1).cpu().numpy()
        rr = r_rms[:, 16:-16:16, 16:-16:16].reshape(-1).cpu().numpy()
        ok = (hs > 0.5) & (rr > 0.2)
        if ok.any():
            log_h.append(np.log(hs[ok]))
            log_r.append(np.log(rr[ok]))
    lh, lr = np.concatenate(log_h), np.concatenate(log_r)
    beta, log_a0 = np.polyfit(lh, lr, 1)
    beta = float(np.clip(beta, 0.5, 1.3))
    a0 = float(math.exp(log_a0))

    # Pass 2: measure y_scale at blur=0 AND raw std(tgt/scale_raw) across blur buckets {0, 0.25, 0.50, 0.75}
    test_blurs = [0.0, 0.25, 0.50, 0.75]
    blur_stds = {}
    am_lid, am_cop = [], []
    for bl in test_blurs:
        sq_sum, cnt = 0.0, 0
        for k0 in range(0, min(n_take, 512), bs):
            r0 = rs_c[k0:k0 + bs].to(dev)
            s24 = s24_c[k0:k0 + bs].to(dev)
            il = il_c[k0:k0 + bs]
            sm = s24.mean((-2, -1), keepdim=True)
            sk_sharp = I.up240_t(s24 - sm)[:, I.I0:I.I0 + I.WIN, I.I0:I.I0 + I.WIN]
            g30 = sk_sharp + r0
            s24_b = I.gauss_t(s24 - sm, bl) if bl > 0 else (s24 - sm)
            sk_b = I.up240_t(s24_b)
            hp_b = sk_b - I.gauss_t(sk_b, I.HP_CELLS)
            sc_raw = a0 * torch.sqrt(I.gauss_t(hp_b ** 2, I.BAND_CELLS).clamp(min=I.S_FLOOR ** 2)) ** beta
            sc_w = sc_raw[:, I.I0:I.I0 + I.WIN, I.I0:I.I0 + I.WIN]
            tgt = g30 - sk_b[:, I.I0:I.I0 + I.WIN, I.I0:I.I0 + I.WIN]
            yn = (tgt / sc_w).clamp(-12.0, 12.0)
            sq_sum += float((yn ** 2).sum())
            cnt += yn.numel()
            if bl == 0.0:
                # Per-tile log-ratio amount (before centering)
                r_tile = torch.sqrt((tgt ** 2).mean((-2, -1)).clamp(min=I.S_FLOOR ** 2))
                s_tile = torch.sqrt((sc_w ** 2).mean((-2, -1)).clamp(min=I.S_FLOOR ** 2))
                ams = torch.log(r_tile / s_tile).cpu().numpy()
                for v, lv in zip(ams, il.numpy()):
                    (am_lid if lv > 0.5 else am_cop).append(float(v))
        blur_stds[bl] = math.sqrt(sq_sum / max(cnt, 1))

    y_scale = float(blur_stds[0.0])
    # Fit scale_eff(b) / scale_raw(b) = 1 + c1*b + c2*b^2 so std(tgt / (scale_eff * y_scale)) == 1.0!
    ratios = np.array([blur_stds[b] / max(y_scale, 1e-6) for b in test_blurs])
    bs_arr = np.array(test_blurs)
    # Constrained quadratic through (0, 1): ratios - 1 = c1 * b + c2 * b^2
    A = np.stack([bs_arr[1:], bs_arr[1:] ** 2], axis=1)
    c1, c2 = np.linalg.lstsq(A, ratios[1:] - 1.0, rcond=None)[0]
    c1, c2 = float(max(c1, 0.0)), float(max(c2, 0.0))

    am_lid_mu = float(np.median(am_lid)) if am_lid else 0.0
    am_cop_mu = float(np.median(am_cop)) if am_cop else am_lid_mu
    return {
        "a0": a0, "beta": beta, "y_scale": y_scale,
        "blur_c1": round(c1, 4), "blur_c2": round(c2, 4),
        "blur_raw_ratios": {str(k): round(v / y_scale, 3) for k, v in blur_stds.items()},
        "amount_mean_lid": round(am_lid_mu, 4), "amount_mean_cop": round(am_cop_mu, 4),
    }


@torch.no_grad()
def assemble_gpu_batch_30(r0, s240, ar240, cvec_base, is_lid, meta, drop, amount_noise, gen,
                          blur_prob=0.35, return_sc=False, skip_deg_mask=None):
    """Vectorized GPU batch builder with two-sided G2->30m degradation (soft+chattery) and ZERO blur_s oracle leak."""
    B = r0.shape[0]
    dev = r0.device
    s_mean = s240.mean((-2, -1), keepdim=True)
    s240_c = s240 - s_mean
    sl = slice(I.I0, I.I0 + I.WIN)
    sk_sharp_512 = I.up240_t(s240_c)
    sk_sharp = sk_sharp_512[:, sl, sl]
    g30 = sk_sharp + r0

    # Two-sided realistic G2->30m coarse degradation (85% soft/HP-attenuated, 15% mild chattery overshoot), ZERO blur_s oracle leak!
    s240_b = s240_c.clone()
    sm_c = (skip_deg_mask.detach().cpu().bool() if (skip_deg_mask is not None and skip_deg_mask.device.type != "cpu")
            else (skip_deg_mask.bool() if skip_deg_mask is not None else torch.zeros(B, dtype=torch.bool)))
    do_deg_c = torch.zeros(B, dtype=torch.bool)
    if blur_prob > 0.0:
        do_deg_c = (torch.rand(B, generator=gen) < float(blur_prob)) & (~sm_c)
        if bool(do_deg_c.any()):
            u_m_c = torch.rand(B, generator=gen)
            do_soft_c = do_deg_c & (u_m_c < 0.85)
            do_chat_c = do_deg_c & (u_m_c >= 0.85)
            if bool(do_soft_c.any()):
                u_k_c = torch.rand(B, generator=gen)
                do_bl_c = do_soft_c & (u_k_c < 0.55)
                do_at_c = do_soft_c & (u_k_c >= 0.55)
                if bool(do_bl_c.any()):
                    buckets = (0.26, 0.32, 0.38)
                    b_idx_c = torch.randint(0, len(buckets), (B,), generator=gen)
                    for bi, sig in enumerate(buckets):
                        sel_c = do_bl_c & (b_idx_c == bi)
                        if bool(sel_c.any()):
                            sel = torch.nonzero(sel_c, as_tuple=False).squeeze(1).to(dev, non_blocking=True)
                            s240_b[sel] = I.gauss_t(s240_c[sel], sig)
                if bool(do_at_c.any()):
                    n_at = int(do_at_c.sum())
                    sel_at = torch.nonzero(do_at_c, as_tuple=False).squeeze(1).to(dev, non_blocking=True)
                    s_low = I.gauss_t(s240_c[sel_at], 1.2)
                    g = (0.80 + 0.15 * torch.rand((n_at, 1, 1), generator=gen)).to(dev, non_blocking=True)
                    s240_b[sel_at] = s_low + g * (s240_c[sel_at] - s_low)
            if bool(do_chat_c.any()):
                n_ch = int(do_chat_c.sum())
                sel_ch = torch.nonzero(do_chat_c, as_tuple=False).squeeze(1).to(dev, non_blocking=True)
                s_sub = s240_c[sel_ch]
                hp_s = s_sub - I.gauss_t(s_sub, 0.8)
                rms_s = torch.sqrt((hp_s ** 2).mean((-2, -1), keepdim=True).clamp(min=0.04))
                alpha = (0.03 + 0.06 * torch.rand((n_ch, 1, 1), generator=gen)).to(dev, non_blocking=True)
                eps = (0.01 + 0.02 * torch.rand((n_ch, 1, 1), generator=gen)).to(dev, non_blocking=True)
                s240_b[sel_ch] = s_sub + alpha * hp_s + eps * rms_s * torch.randn_like(s_sub)

    hp_c = float(meta.get("hp_cells", I.HP_CELLS))
    band_c = float(meta.get("band_cells", I.BAND_CELLS))
    s_fl = float(meta.get("s_floor", I.S_FLOOR))
    sk512 = I.up240_t(s240_b)
    hp512 = sk512 - I.gauss_t(sk512, hp_c)
    sc512 = meta["a0"] * torch.sqrt(I.gauss_t(hp512 ** 2, band_c).clamp(min=s_fl ** 2)) ** meta["beta"]

    sk_w = sk512[:, sl, sl]
    hp_w = hp512[:, sl, sl]
    sc_w = sc512[:, sl, sl]
    tgt = g30 - sk_w
    y = (tgt / (sc_w * meta["y_scale"])).clamp(-10.0, 10.0)

    # Full-grid 64x64 -> 512x512 bilinear drain cropped to [128:384] (B6)
    dr = F.interpolate(ar240[:, None], size=(I.PAD30, I.PAD30), mode="bilinear", align_corners=False)[:, 0, sl, sl] / 10.0
    # Water/coast mask from true uncentered elevation (s240_b + s_mean) (S2)
    wc = I.water_coast_mask_t(s240_b + s_mean)

    # Clean intrinsic per-tile amount from UNBLURRED (r0, sc_sharp_w) centered by (is_lidar) — never leaks blur inflation!
    hp_sharp_512 = sk_sharp_512 - I.gauss_t(sk_sharp_512, hp_c)
    sc_sharp_w = meta["a0"] * torch.sqrt(I.gauss_t(hp_sharp_512 ** 2, band_c).clamp(min=s_fl ** 2))[:, sl, sl] ** meta["beta"]
    r_tile = torch.sqrt((r0 ** 2).mean((-2, -1)).clamp(min=s_fl ** 2))
    s_tile = torch.sqrt((sc_sharp_w ** 2).mean((-2, -1)).clamp(min=s_fl ** 2))
    am_center = torch.where(is_lid > 0.5, float(meta["amount_mean_lid"]), float(meta["amount_mean_cop"]))
    am_raw = torch.log(r_tile / s_tile) - am_center

    # Independent condition dropout (force keep_am=0 on degraded skeletons so uncond denoiser learns soft-handoff recovery!)
    def keep(p):
        return (torch.rand(B, generator=gen).to(dev, non_blocking=True) >= p).float()

    keep_all = keep(drop.get("all", 0.10))
    keep_hp = keep(drop.get("skel_hp", 0.15))
    keep_dr = keep(drop.get("drain", 0.20))
    keep_am = keep(drop.get("amount", 0.40)) * (~(do_deg_c | sm_c)).to(dev, non_blocking=True).float()
    keep_cl = keep(drop.get("climate", 0.15))
    keep_fm = keep(drop.get("family", 0.15))
    keep_li = keep(drop.get("is_lidar", 0.20))

    m4 = lambda k: k[:, None, None]
    skel0 = (sk_w - sk_w.mean((-2, -1), keepdim=True)) / float(meta["skel_div"])
    skel_hp = (hp_w / float(meta["hp_div"])).clamp(-30.0, 30.0)
    lsc = (torch.log(sc_w) / 3.0).clamp(-4.0, 4.0)
    blur_plane = torch.zeros((B, I.WIN, I.WIN), device=dev, dtype=torch.float32)  # zeroed (eliminates blur_s oracle leak!)

    cond_sp = torch.nan_to_num(torch.stack([
        skel0,
        skel_hp * m4(keep_hp),
        lsc,
        dr * m4(keep_dr),
        m4(keep_dr).expand_as(dr),
        blur_plane,
        wc,
    ], 1) * keep_all[:, None, None, None], nan=0.0, posinf=0.0, neginf=0.0)

    am_n = (torch.randn(B, generator=gen).to(dev, non_blocking=True) * amount_noise) if amount_noise > 0 else 0.0
    cvec = torch.nan_to_num(cvec_base.clone(), nan=0.0, posinf=0.0, neginf=0.0)
    cvec[:, 0] = (am_raw + am_n).clamp(-2.5, 2.5) * keep_am
    cvec[:, 1] = keep_am
    cvec[:, 2:6] = 0.0  # Commercial-clean: ZERO WorldClim
    cvec[:, 6:26] *= keep_fm[:, None]
    cvec[:, 26:28] *= keep_li[:, None]
    cvec *= keep_all[:, None]

    if return_sc:
        return y[:, None], cond_sp, cvec, sc_w[:, None], keep_all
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
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--lr-ref", type=int, default=20000)
    ap.add_argument("--ch", default="48,96,192,256,384")
    ap.add_argument("--blocks", default="2,2,2,3,3")
    ap.add_argument("--attn-levels", default="3,4")
    ap.add_argument("--td", type=int, default=192)
    ap.add_argument("--lidar-share", type=float, default=0.65)
    ap.add_argument("--paired-share", type=float, default=0.15)
    ap.add_argument("--family-balance", type=float, default=0.80, help="Equal terrain-family balancing inside bare-earth LiDAR slots")
    ap.add_argument("--scarce-share", type=float, default=0.15, help="Fraction of LiDAR slots drawn from scarce karst/pillar/cliff pool")
    ap.add_argument("--fine-sigma-prob", type=float, default=0.25, help="Fraction of batch drawn from low-sigma [0.002, 0.50] covering full Karras tail")
    ap.add_argument("--struct-w", type=float, default=0.0, help="Optional strictly signed-only low-sigma (<=0.03) Laplacian+gradient match (0.0 = pure Tweedie MSE)")
    ap.add_argument("--blur-prob", type=float, default=0.35)
    ap.add_argument("--exam-every", type=int, default=10000)
    ap.add_argument("--exam-steps", type=int, default=36)
    ap.add_argument("--exam-quick", action="store_true")
    ap.add_argument("--ckpt-every", type=int, default=2500)
    ap.add_argument("--milestone-every", type=int, default=10000)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--speed", default="compile", choices=("eager", "cudnn", "cl", "compile", "compile_cl"))
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init-from", default="", help="Warm-start teacher weights (.pt) with fresh opt/EMA/step=0")
    ap.add_argument("--init-meta", default="", help="Optional meta.json to preserve exact warm-start scale law")
    ap.add_argument("--push", default="")
    ap.add_argument("--minutes", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = device()
    torch.manual_seed(a.seed)
    packs = Packs30(a.packs)
    print("PACKS30 " + json.dumps(packs.summary), flush=True)

    ch = tuple(int(v) for v in a.ch.split(","))
    blocks = tuple(int(v) for v in a.blocks.split(","))
    attn_levels = tuple(int(v) for v in a.attn_levels.split(",")) if a.attn_levels else None

    if a.resume and a.push:
        LT.pull_resume_ckpt(a.push, out)
    meta_f = out / "meta.json"
    if a.resume and meta_f.exists():
        meta = json.loads(meta_f.read_text())
        meta["blur_prob"] = float(a.blur_prob)
        meta["scarce_share"] = float(a.scarce_share)
        meta_f.write_text(json.dumps(meta, indent=1) + "\n")
    else:
        if a.init_meta and Path(a.init_meta).is_file():
            im = json.loads(Path(a.init_meta).read_text())
            sc_info = {k: im[k] for k in ("a0", "beta", "y_scale", "blur_c1", "blur_c2", "blur_raw_ratios", "amount_mean_lid", "amount_mean_cop") if k in im}
        else:
            sc_info = fit_scale_30(packs, dev)
        meta = {
            **sc_info,
            "arch": "LevelUNet-v2", "zero_worldclim": True,
            "ch": list(ch), "blocks": list(blocks), "td": a.td, "attn": True,
            "attn_levels": list(attn_levels) if attn_levels is not None else None,
            "spatial_in": LN.SPATIAL_IN, "cond_dim": I.COND_DIM, "families": I.FAMILIES,
            "dx": I.DX, "coarse_factor": I.C, "crop": I.WIN,
            "hp_cells": I.HP_CELLS, "band_cells": I.BAND_CELLS, "s_floor": I.S_FLOOR,
            "skel_div": I.SKEL_DIV, "hp_div": I.HP_DIV, "coarse_cell_m2": I.CELL240_M2,
            "bed_dz": 15.0, "bed_scale": 0.5,
            "p_mean": P_MEAN, "p_std": P_STD, "batch": a.batch, "blur_prob": a.blur_prob,
            "drop": {"amount": 0.40, "drain": 0.20, "skel_hp": 0.15, "climate": 1.0, "family": 0.15, "is_lidar": 0.20, "all": 0.10},
            "packs": packs.summary,
        }
        meta_f.write_text(json.dumps(meta, indent=1) + "\n")
    print("META " + json.dumps({k: meta[k] for k in ("a0", "beta", "y_scale", "blur_c1", "blur_c2", "blur_raw_ratios", "amount_mean_lid", "amount_mean_cop")}), flush=True)

    net = LN.LevelUNet(cin=LN.SPATIAL_IN, cond_dim=I.COND_DIM, ch=ch, blocks=blocks, td=a.td,
                       attn=True, attn_levels=attn_levels).to(dev)
    unc = Uncertainty().to(dev)
    emas = {p: PowerEma(net, p) for p in EMAS}
    opt = torch.optim.AdamW(list(net.parameters()) + list(unc.parameters()), lr=a.lr, betas=(0.9, 0.99), weight_decay=0.0, fused=(dev.type == "cuda"))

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
        print(f"Warm-started lv30 v3 teacher & EMAs from {a.init_from}", flush=True)

    net, run = cuda_speed(net, a.speed)
    nparams = sum(p.numel() for p in net.parameters()) / 1e6
    print(f"Lv30 Teacher | {nparams:.2f}M params | dev={dev} | amp={a.amp} | speed={a.speed}", flush=True)

    stream = batch_stream(lambda rng: packs.make_raw_batch(rng, a.batch, a.lidar_share, a.paired_share,
                                                           family_balance=a.family_balance, scarce_share=a.scarce_share),
                          seed=a.seed + 17 * step, workers=a.workers)
    gen = torch.Generator(device="cpu").manual_seed(a.seed + step)
    t_start, t_log, seen, nan_streak = time.time(), time.time(), [], 0

    def save():
        tmp = Path(str(ck) + ".tmp")
        torch.save({
            "net": net.state_dict(), "unc": unc.state_dict(), "opt": opt.state_dict(),
            "ema": {str(p): em.net.state_dict() for p, em in emas.items()},
            "step": step, "meta": meta,
        }, tmp)
        os.replace(tmp, ck)

    gpu_gen = torch.Generator(device=dev).manual_seed(a.seed + step + 997)
    while step < a.steps:
        r0_c, s24_c, ar_c, cv_c, il_c = next(stream)
        y, cond_sp, cond_vec, sc_w_u, keep_all_u = assemble_gpu_batch_30(
            r0_c.to(dev, non_blocking=True), s24_c.to(dev, non_blocking=True),
            ar_c.to(dev, non_blocking=True), cv_c.to(dev, non_blocking=True),
            il_c.to(dev, non_blocking=True), meta, meta["drop"], 0.12, gen, blur_prob=a.blur_prob,
            return_sc=True,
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
        if a.struct_w > 0.0:
            w_sig = ((1.0 - sigma / 0.03).clamp(min=0.0) * keep_all_u).view(B, 1, 1, 1)
            if float(w_sig.sum()) > 0.0:
                sc_e = sc_w_u.float().clamp(min=0.05) * float(meta["y_scale"])
                hp_d = pred_f * sc_e
                hp_y = y.float() * sc_e
                lp_d = hp_d[:, :, :-2, 1:-1] + hp_d[:, :, 2:, 1:-1] + hp_d[:, :, 1:-1, :-2] + hp_d[:, :, 1:-1, 2:] - 4.0 * hp_d[:, :, 1:-1, 1:-1]
                lp_y = hp_y[:, :, :-2, 1:-1] + hp_y[:, :, 2:, 1:-1] + hp_y[:, :, 1:-1, :-2] + hp_y[:, :, 1:-1, 2:] - 4.0 * hp_y[:, :, 1:-1, 1:-1]
                gx_d, gy_d = hp_d[:, :, 1:-1, 2:] - hp_d[:, :, 1:-1, :-2], hp_d[:, :, 2:, 1:-1] - hp_d[:, :, :-2, 1:-1]
                gx_y, gy_y = hp_y[:, :, 1:-1, 2:] - hp_y[:, :, 1:-1, :-2], hp_y[:, :, 2:, 1:-1] - hp_y[:, :, :-2, 1:-1]
                st_err = (0.5 * (lp_d - lp_y).abs() + 0.25 * ((gx_d - gx_y).abs() + (gy_d - gy_y).abs())) / sc_e[:, :, 1:-1, 1:-1]
                loss = loss + float(a.struct_w) * (st_err * w_sig).sum() / (B * st_err.shape[-2] * st_err.shape[-1])

        lr = sqrt_lr(a.lr, step + 1, a.warmup, a.lr_ref)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(list(net.parameters()) + list(unc.parameters()), 1.0))
        mse_v = float(mse.mean().detach())
        if not (math.isfinite(mse_v) and math.isfinite(gn)):
            opt.zero_grad(set_to_none=True)
            nan_streak += 1
            print(f"NAN_GUARD step {step + 1} streak={nan_streak} mse={mse_v} gn={gn}", flush=True)
            if nan_streak >= 5:
                raise SystemExit("aborting: 5 consecutive non-finite losses/grads")
            continue
        nan_streak = 0
        opt.step()
        step += 1
        for em in emas.values():
            em.update(net, step)
        seen.append(mse_v)

        if step % a.log_every == 0 or step == a.steps:
            dt = time.time() - t_log
            ips = (len(seen) * a.batch) / max(dt, 1e-6)
            print(f"step {step} /{a.steps} | mse={np.mean(seen):.4f} | lr={lr:.2e} | {ips:.1f} img/s | {(time.time() - t_start)/60:.1f}m", flush=True)
            t_log, seen = time.time(), []

        if a.ckpt_every and step % a.ckpt_every == 0 and not (a.milestone_every and step % a.milestone_every == 0):
            save()
            LT.push_files(a.push, [ck, meta_f], sync=False)

        if (a.milestone_every and step % a.milestone_every == 0) or (a.exam_every and step % a.exam_every == 0):
            save()
            pushed = [ck, meta_f]
            if a.milestone_every and step % a.milestone_every == 0:
                for p, em in emas.items():
                    ep = out / f"ema-{p}.pt"
                    torch.save(em.net.state_dict(), ep)
                    mp = out / f"ema-step{step}-{p}.pt"
                    shutil.copy2(ep, mp)
                    pushed += [ep, mp]
            if a.exam_every and step % a.exam_every == 0 and E30.FIX.exists():
                for p, em in emas.items():
                    t_e = time.time()
                    rec, grounds = E30.evaluate(em.net, meta, dev, steps=a.exam_steps, quick=a.exam_quick, amp=False)
                    rec["step"] = step
                    rec["ema"] = p
                    rec["seconds"] = round(time.time() - t_e, 1)
                    ef = out / f"exam-{step}-ema{p}.json"
                    ef.write_text(json.dumps(rec, indent=1) + "\n")
                    pushed.append(ef)
                    print(f"EXAM30 step={step} ema={p} " + json.dumps({
                        "am": rec["amount_median"], "w20": rec["within_20"], "of": rec["lidar_windows"],
                        "flats": rec["flats_median"], "sm": rec["smoothest_q"], "rg": rec["roughest_q"],
                        "o35": rec["over35_drawn"], "o35_t": rec["over35_truth"], "kid": rec["kid"],
                        "seam": rec.get("seam_probe"), "sec": rec["seconds"],
                    }), flush=True)
                    if p == 0.10:
                        gf = out / f"grounds-{step}-ema{p}.npz"
                        np.savez_compressed(gf, **grounds)
                        pushed.append(gf)
                        print("  SOURCE_PROBE " + json.dumps(rec.get("source_probe")), flush=True)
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
