#!/usr/bin/env python3
"""Production Stage G2 1-Step / 2-Step Distiller (`g2_distill.py`, exact Pilgrim lv30-v2 mirror + 2-scale log DemGrad):
Phase A (Heun ECT, r/sigma: 0.75 -> 0.95) -> Phase B (5:1 TTUR DMD2 + GroupNorm R3GAN + log DemGrad + f-distill).

Usage:
  ~/Code/Pilgrim/build/td-venv/bin/python stage_g/g2_distill.py \
      --teacher-ckpt build/g2_train_dry/ema-0.05.pt --pack build/g2-check5-pack \
      --fixture build/exam240_fixture.npz --out build/g2_distill_dry --student-steps 1 --dry-run
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import geometry as G  # noqa: E402
import g2_net as N  # noqa: E402
import g2_optim as O  # noqa: E402
import hf_sync as HFS  # noqa: E402
import pack_data as P  # noqa: E402


def _worker_init(_):
    gc.disable()


class _RawPrefetchDS(torch.utils.data.IterableDataset):
    def __init__(self, ds: P.G2ShardDataset, train_idx: np.ndarray, bs: int, seed: int,
                 family_share: float = 0.65, blur_prob: float = 0.30):
        self.ds = ds
        self.train_idx = train_idx
        self.fam_pools, self.other_pool = ds.build_sampler_pools(train_idx)
        self.family_share = float(family_share)
        self.blur_prob = float(blur_prob)
        self.bs = int(bs)
        self.seed = int(seed)

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info is not None else 0
        rng = np.random.default_rng(self.seed + 1009 * (wid + 1))
        while True:
            sel = self.ds.sample_balanced_indices(
                self.train_idx, self.fam_pools, self.other_pool, self.bs, rng, self.family_share
            )
            yield self.ds.make_cpu_raw(sel, rng, blur_prob=self.blur_prob)


def _make_raw_stream(ds: P.G2ShardDataset, train_idx: np.ndarray, bs: int, seed: int, workers: int,
                     family_share: float = 0.65, blur_prob: float = 0.30):
    if workers <= 0:
        rng = np.random.default_rng(seed)
        fam_pools, other_pool = ds.build_sampler_pools(train_idx)
        while True:
            sel = ds.sample_balanced_indices(train_idx, fam_pools, other_pool, bs, rng, family_share)
            yield ds.make_cpu_raw(sel, rng, blur_prob=blur_prob)
    loader = torch.utils.data.DataLoader(
        _RawPrefetchDS(ds, train_idx, bs, seed, family_share=family_share, blur_prob=blur_prob),
        batch_size=None,
        num_workers=workers,
        prefetch_factor=4,
        pin_memory=True,
        worker_init_fn=_worker_init,
    )
    for raw in loader:
        yield raw


def _atomic_save(obj: dict, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def sync_async(out_dir: Path, sync_dir: str | Path | None, names: tuple[str, ...], wait: bool = False):
    HFS.sync_files_target(out_dir, str(sync_dir) if sync_dir else None, names, wait=wait)


def sample_distill_sigma_g(
    bs: int, s_lo: float, s_hi: float, dev: torch.device, gen: torch.Generator,
    n_fp32: int | None = None, split_cut: float = 0.25,
) -> tuple[torch.Tensor, int]:
    """Static-shape stratified log-uniform sigma: [:n_fp32] in [s_lo, split_cut) (FP32), [n_fp32:] in [split_cut, s_hi] (bf16)."""
    if s_lo >= split_cut or s_hi <= split_cut:
        u = torch.rand(bs, generator=gen).to(dev)
        sig = torch.exp(math.log(s_lo) + u * (math.log(s_hi) - math.log(s_lo)))
        return sig, (bs if s_hi <= split_cut else 0)
    if bs <= 1:
        u = torch.rand(1, generator=gen).to(dev)
        sig = torch.exp(math.log(s_lo) + u * (math.log(s_hi) - math.log(s_lo)))
        return sig, (1 if float(sig.item()) < split_cut else 0)
    if n_fp32 is None:
        frac = (math.log(split_cut) - math.log(s_lo)) / max(math.log(s_hi) - math.log(s_lo), 1e-6)
        n_fp32 = max(1, min(bs - 1, int(round(bs * frac))))
    else:
        n_fp32 = max(0, min(bs, int(n_fp32)))
    u = torch.rand(bs, generator=gen).to(dev)
    sig = torch.empty(bs, device=dev, dtype=torch.float32)
    if n_fp32 > 0:
        sig[:n_fp32] = torch.exp(math.log(s_lo) + u[:n_fp32] * (math.log(split_cut) - math.log(s_lo)))
    if n_fp32 < bs:
        sig[n_fp32:] = torch.exp(math.log(split_cut) + u[n_fp32:] * (math.log(s_hi) - math.log(split_cut)))
    return sig, n_fp32


def _as_fp32(res, return_feats: bool):
    if not return_feats:
        return res.float()
    d, f = res
    return d.float(), [t.float() for t in f]


def denoise_g2_split_fp32(
    net: torch.nn.Module,
    x: torch.Tensor,
    sigma: torch.Tensor,
    csp: torch.Tensor,
    cv: torch.Tensor,
    *,
    amp: bool = False,
    return_feats: bool = False,
    n_fp32: int | None = None,
    split_cut: float = 0.25,
):
    """Static-shape Split-FP32 wrapper for Stage G denoise_g2: strict FP32 below split_cut, bf16 above (always returns FP32)."""
    use_bf16 = bool(amp and x.device.type == "cuda")
    if not use_bf16:
        with torch.autocast(x.device.type, enabled=False):
            return _as_fp32(N.denoise_g2(net, x, sigma, csp, cv, return_feats=return_feats), return_feats)
    bs = int(x.shape[0])
    if n_fp32 is not None:
        nf = max(0, min(bs, int(n_fp32)))
        if nf == 0:
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                res = N.denoise_g2(net, x, sigma, csp, cv, return_feats=return_feats)
            return _as_fp32(res, return_feats)
        if nf == bs:
            with torch.autocast("cuda", enabled=False):
                res = N.denoise_g2(net, x, sigma, csp, cv, return_feats=return_feats)
            return _as_fp32(res, return_feats)
        with torch.autocast("cuda", enabled=False):
            r_lo = N.denoise_g2(net, x[:nf], sigma[:nf], csp[:nf], cv[:nf], return_feats=return_feats)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=True):
            r_hi = N.denoise_g2(net, x[nf:], sigma[nf:], csp[nf:], cv[nf:], return_feats=return_feats)
        if not return_feats:
            return torch.cat([r_lo.float(), r_hi.float()], dim=0)
        d_lo, f_lo = r_lo
        d_hi, f_hi = r_hi
        return (
            torch.cat([d_lo.float(), d_hi.float()], dim=0),
            [torch.cat([a.float(), b.float()], dim=0) for a, b in zip(f_lo, f_hi)],
        )
    # Dynamic exact split for eager variable-batch calls (e.g. PatchGAN on real_mask)
    lo_idx = torch.nonzero(sigma < float(split_cut), as_tuple=False).squeeze(1)
    hi_idx = torch.nonzero(sigma >= float(split_cut), as_tuple=False).squeeze(1)
    if lo_idx.numel() == 0:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=True):
            res = N.denoise_g2(net, x, sigma, csp, cv, return_feats=return_feats)
        return _as_fp32(res, return_feats)
    if hi_idx.numel() == 0:
        with torch.autocast("cuda", enabled=False):
            res = N.denoise_g2(net, x, sigma, csp, cv, return_feats=return_feats)
        return _as_fp32(res, return_feats)
    with torch.autocast("cuda", enabled=False):
        r_lo = N.denoise_g2(net, x[lo_idx], sigma[lo_idx], csp[lo_idx], cv[lo_idx], return_feats=return_feats)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=True):
        r_hi = N.denoise_g2(net, x[hi_idx], sigma[hi_idx], csp[hi_idx], cv[hi_idx], return_feats=return_feats)
    inv = torch.empty(bs, dtype=torch.long, device=x.device)
    inv[lo_idx] = torch.arange(lo_idx.numel(), device=x.device)
    inv[hi_idx] = torch.arange(hi_idx.numel(), device=x.device) + lo_idx.numel()
    if not return_feats:
        return torch.cat([r_lo.float(), r_hi.float()], dim=0)[inv]
    d_lo, f_lo = r_lo
    d_hi, f_hi = r_hi
    return (
        torch.cat([d_lo.float(), d_hi.float()], dim=0)[inv],
        [torch.cat([a.float(), b.float()], dim=0)[inv] for a, b in zip(f_lo, f_hi)],
    )


def _teacher_denoise(
    run_t: torch.nn.Module,
    run_guide: torch.nn.Module | None,
    x: torch.Tensor,
    sigma: torch.Tensor,
    csp: torch.Tensor,
    cv: torch.Tensor,
    guide: float,
    apg_eta: float,
    amp: bool,
    dev: torch.device,
    n_fp32: int | None = None,
) -> torch.Tensor:
    """Teacher denoiser with Guidance Interval ([0.4, 25.0]), optional APG autoguidance, and Split-FP32 <0.25."""
    d_c = denoise_g2_split_fp32(run_t, x, sigma, csp, cv, amp=amp, n_fp32=n_fp32).float()
    if guide == 1.0 or run_guide is None:
        return d_c
    active = ((sigma >= 0.4) & (sigma <= 25.0)).view(-1, 1, 1, 1)
    d_u = denoise_g2_split_fp32(run_guide, x, sigma, csp, cv, amp=amp, n_fp32=n_fp32).float()
    d_guided = N.apply_apg(d_c, d_u, guide, apg_eta=apg_eta)
    return torch.where(active, d_guided, d_c)


def _exam_composite_score(rep: dict) -> float:
    """Hardened composite score (lower is better): Nyquist PSD (Cop + LiDAR), unpaired dry-land flats, lakes, hydro, ridges, seam."""
    b60 = rep.get("below_60") or {}
    a60 = rep.get("above_60") or {}
    lid = rep.get("lidar_240") or {}
    nk = rep.get("below_60_nonkarst_hydro") or {}
    seam = rep.get("seam") or {}
    hp_err = abs(float(b60.get("hp_ratio_med", 1.5)) - 1.0) + 0.5 * abs(float(a60.get("hp_ratio_med", 1.5)) - 1.0)
    b0_err = abs(float(b60.get("band0_ratio_med", 1.5)) - 1.0) + 0.5 * abs(float(a60.get("band0_ratio_med", 1.5)) - 1.0)
    psd48_err = abs(float(b60.get("psd_048_070_med", 0.5)) - 1.0)
    lid_err = (abs(float(lid.get("psd_048_070_med", 1.0)) - 1.0) * 2.5 + abs(float(lid.get("hp_ratio_med", 1.0)) - 1.0) * 1.5) if lid else 0.0
    ownflat_r = float(b60.get("ownflat_lap_nowat_ratio_med", b60.get("ownflat_lap_ratio_med", 1.0)))
    ffrac_r = float(b60.get("flat_frac_ratio_med", 1.0))
    flat_err = abs(ownflat_r - 1.0) + 0.5 * abs(ffrac_r - 1.0)
    lk_std = b60.get("lake_std_med_m")
    lake_err = max(0.0, float(lk_std) - 0.5) if lk_std is not None else 0.0
    drift_err = float(b60.get("plan_mean_drift_med_m", 20.0)) / 10.0
    pit_pair = nk.get("flood_pit_gt10m_pct_drawn_vs_truth", [5.0, 0.7])
    pit_err = max(0.0, float(pit_pair[0]) - float(pit_pair[1])) / 2.0
    rdg_pair = b60.get("rdg_ge4km_drawn_vs_truth_pct", [50.0, 70.0])
    rdg_err = max(0.0, float(rdg_pair[1]) - float(rdg_pair[0])) / 20.0
    skid = max(0.0, float(b60.get("struct_kid", 50.0)))
    seam_val = float(seam.get("seam_shifted_ratio", seam.get("seam_ratio", 1.0)))
    rho_f = float(seam.get("rho_feather_s25", 1.0))
    seam_err = abs(seam_val - 1.0) + max(0.0, 0.99 - rho_f) * 10.0
    # Strict >=0.95 detail floor + weak-family & high-freq overshoot penalties so best.pt never hides weak/hot outliers
    by_fam = rep.get("by_family") or {}
    cst = rep.get("coastal") or {}
    worst = rep.get("worst_windows") or {}
    fam_p48 = [float(v["psd48"]) for v in by_fam.values() if isinstance(v, dict) and v.get("psd48") is not None]
    fam_b0 = [float(v["b0_land"]) for v in by_fam.values() if isinstance(v, dict) and v.get("b0_land") is not None]
    min_fam_p48 = min(fam_p48) if fam_p48 else 1.0
    min_fam_b0 = min(fam_b0) if fam_b0 else 1.0
    hot_vals = list(fam_p48)
    for grp in (cst, a60):
        if grp.get("psd_048_070_med") is not None:
            hot_vals.append(float(grp["psd_048_070_med"]))
    for item in (worst.get("psd48") or []):
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            hot_vals.append(float(item[1]))
    hot_over = max((max(0.0, v - 1.08) for v in hot_vals), default=0.0)
    fam_def = max(0.0, 0.95 - min_fam_p48) + max(0.0, 0.95 - min_fam_b0)
    floor95 = (
        max(0.0, 0.95 - float(b60.get("hp_ratio_med", 1.0)))
        + max(0.0, 0.95 - float(b60.get("band0_ratio_med", 1.0)))
        + max(0.0, 0.95 - float(b60.get("psd_048_070_med", 1.0)))
        + (max(0.0, 0.95 - float(lid.get("band0_ratio_med", 1.0))) + max(0.0, 0.95 - float(lid.get("psd_048_070_med", 1.0))) if lid else 0.0)
    )
    return round(
        2.0 * hp_err + 2.5 * b0_err + 2.5 * psd48_err + lid_err + 1.2 * flat_err + 1.0 * lake_err
        + 0.4 * drift_err + 0.8 * pit_err + 0.6 * rdg_err + 0.25 * skid + 2.0 * seam_err
        + 8.0 * floor95 + 4.0 * fam_def + 4.0 * hot_over,
        5,
    )


def _eval_student(net: torch.nn.Module, dev: torch.device, fixture_path: Path, scale_meta: dict, amp: bool,
                  student_steps: int = 1, sheet_path: Path | None = None, title: str = "",
                  split: str = "val", sigma_mid: float = N.SIGMA_MID_2STEP,
                  json_path: Path | None = None, grounds_path: Path | None = None) -> dict:
    import exam240 as EX
    t0 = time.time()
    rep, vis, bvis = EX.evaluate_model(
        "g2", g2_net=net.eval(), g2_dev=dev, g2_scale_meta=scale_meta, g2_steps=student_steps,
        g2_guide=1.0, amp=False, fixture_path=fixture_path, skip_lv30=True, return_buyer_vis=True,
        split=split, g2_sigma_mid=sigma_mid,
    )
    if sheet_path is not None:
        EX.render_g2_sheet(fixture_path, vis, bvis, sheet_path, title=title)
    if json_path is not None:
        json_path.write_text(json.dumps(rep, indent=1) + "\n")
    if grounds_path is not None:
        arrs = {f"w_{k}": np.asarray(v, dtype=np.float32) for k, v in vis.items()}
        arrs.update({f"b_{k}": np.asarray(v, dtype=np.float32) for k, v in bvis.items()})
        np.savez_compressed(grounds_path, **arrs)
    b60 = rep.get("below_60") or {}
    a60 = rep.get("above_60") or {}
    lid = rep.get("lidar_240") or {}
    cst = rep.get("coastal") or {}
    return {
        "score": _exam_composite_score(rep),
        "split": split,
        "elapsed_s": round(time.time() - t0, 1),
        "below_60": {k: b60.get(k) for k in (
            "hp_ratio_med", "hp_within_20", "band0_ratio_med", "band0_within_10",
            "psd_048_070_med", "plan_mean_drift_med_m", "hs_corr_med", "hs_corr_7km_med",
            "flat_lap_ratio_med", "flat_frac_ratio_med", "ownflat_lap_ratio_med", "ownflat_lap_nowat_ratio_med",
            "lake_std_med_m", "rdg_ge4km_drawn_vs_truth_pct", "patch_kid", "struct_kid",
            "coherence_drawn_vs_truth", "soft_sink_m_drawn_vs_truth", "flood_pit_gt10m_pct_drawn_vs_truth",
        )},
        "nk_hydro": rep.get("below_60_nonkarst_hydro"),
        "above_60": {k: a60.get(k) for k in ("hp_ratio_med", "band0_ratio_med", "psd_048_070_med", "flat_lap_ratio_med", "ownflat_lap_nowat_ratio_med", "flat_frac_ratio_med", "lake_std_med_m", "struct_kid", "flood_pit_gt10m_pct_drawn_vs_truth")},
        "lidar_240": {k: lid.get(k) for k in ("hp_ratio_med", "band0_ratio_med", "psd_048_070_med", "struct_kid")},
        "coastal": {k: cst.get(k) for k in ("hp_ratio_med", "band0_ratio_med", "psd_048_070_med", "ownflat_lap_nowat_ratio_med")},
        "by_family": rep.get("by_family"),
        "worst_windows": rep.get("worst_windows"),
        "buyer_maps": rep.get("buyer_maps"),
        "seam": rep.get("seam"),
        "source_lidar_preserve": rep.get("source_lidar_preserve"),
        "blur": rep.get("blur_probe"),
        "drain_drop": rep.get("drain_drop_probe"),
        "family_swap": rep.get("family_swap_probe"),
    }


@torch.no_grad()
def _synthesize_g1_c960_gpu(g1_net, g1_meta: dict, g1_scale: dict, c960_pad: torch.Tensor,
                            gen: torch.Generator, sea_c960: torch.Tensor | None = None,
                            fam_idx_g2: np.ndarray | None = None, d8_pool=None, amp: bool = True) -> torch.Tensor:
    """Coarsen c960_pad [B, 80, 80] @ 960 m -> 10x10 @ 7.68 km -> reflect-pad to 40x40
    -> compute true breached D8 drainage + family conditioning matching inference
    -> run frozen G1 student (1-step or 2-step) -> center crop [88:168, 88:168] = exact [B, 80, 80] @ 960 m."""
    import torch.nn.functional as F
    import g1_geometry as G1

    dev = c960_pad.device
    B = c960_pad.shape[0]
    def _pad_10_to_40(t10):
        x_p = t10
        rem = 15
        while rem > 0:
            st = min(rem, int(x_p.shape[-1]) - 1, int(x_p.shape[-2]) - 1)
            x_p = F.pad(x_p, (st, st, st, st), mode="reflect")
            rem -= st
        return x_p[:, 0]
    c7_40 = _pad_10_to_40(F.avg_pool2d(c960_pad[:, None].float(), 8, 8))  # [B, 40, 40] @ 7.68 km
    sk_pad = G1.up_plan_t(c7_40)  # [B, 320, 320] @ 960 m
    if sea_c960 is not None:
        s7_40 = _pad_10_to_40(F.avg_pool2d(sea_c960[:, None].float(), 8, 8))
        oc_pad = G.gauss_t(F.interpolate(s7_40[:, None], scale_factor=G1.COARSE_FACTOR, mode="bilinear", align_corners=False), 2.0)[:, 0].clamp(0.0, 1.0)
    else:
        s7_40 = torch.zeros_like(c7_40)
        oc_pad = torch.zeros_like(sk_pad)
    sc_pad, hp_pad = G1.compute_scale_t(sk_pad, g1_scale, sketch_s=0.0, c7680=c7_40, sea_c=s7_40, ocean_mask=oc_pad)
    zeros = torch.zeros_like(sk_pad)
    v2_ch = (int(g1_meta.get("spatial_in", G1.SPATIAL_IN)) == G1.V2_SPATIAL_IN)

    # Compute true breached D8 drainage on c7_40 (matching g1_net.py inference, NOT drainage-dropped!)
    c7_np = c7_40.detach().cpu().numpy()
    def _d8_g1(arr):
        if v2_ch:
            p = G1.CTX_PAD
            ctx = np.pad(arr, ((p, p), (p, p)), mode="reflect")
            return G1.log_area7680_breached(ctx, crop_sz=arr.shape[0]).astype(np.float32)
        return G1.log_area7680(arr).astype(np.float32)
    dr_list = list(d8_pool.map(_d8_g1, [c7_np[i] for i in range(B)])) if d8_pool is not None else [_d8_g1(c7_np[i]) for i in range(B)]
    dr_c_t = torch.from_numpy(np.stack(dr_list, axis=0)).to(dev)
    dr_pad = F.interpolate(dr_c_t[:, None], scale_factor=G1.COARSE_FACTOR, mode="bilinear", align_corners=False)[:, 0]

    re_pad, rr_pad = None, None
    if v2_ch:
        re_c, rr_c = G1.compute_regional_context_100km_t(c7_40, crop_sz=40)
        re_pad = F.interpolate(re_c[:, None], scale_factor=G1.COARSE_FACTOR, mode="bilinear", align_corners=False)[:, 0]
        rr_pad = F.interpolate(rr_c[:, None], scale_factor=G1.COARSE_FACTOR, mode="bilinear", align_corners=False)[:, 0]
    csp_pad = G1.build_cond_sp_t(
        sk_pad, hp_pad, sc_pad, dr_pad, oc_pad,
        sketch_s=0.0, amount_map=0.0, keep_hp=1.0, keep_dr=1.0, keep_amap=0.0, keep_all=1.0,
        lake_mask=(zeros if v2_ch else None), keep_lake=0.0, reg_elev=re_pad, reg_relf=rr_pad,
        v2_channels=v2_ch,
    )
    sl = slice(G1.PAD_MARGIN, G1.PAD_MARGIN + G1.WIN)
    csp = csp_pad[:, :, sl, sl].contiguous()
    cv = torch.zeros((B, int(g1_meta.get("cond_dim", G1.COND_DIM))), device=dev, dtype=torch.float32)
    if fam_idx_g2 is not None:
        for bi, fi_g2 in enumerate(fam_idx_g2):
            fi_g2_i = int(fi_g2)
            if 0 <= fi_g2_i < len(G.FAMILIES):
                fname = G.FAMILIES[fi_g2_i]
                if fname in G1.FAMILIES:
                    g1_fi = G1.FAMILIES.index(fname)
                    cv[bi, 2 + g1_fi] = 1.0
                    cv[bi, 2 + len(G1.FAMILIES)] = 1.0
    z = torch.randn((B, 1, G1.WIN, G1.WIN), generator=gen).to(dev)
    s_max = torch.full((B,), N.SMAX, device=dev)
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
        y = N.denoise_g2(g1_net, z * N.SMAX, s_max, csp, cv).float()
    if int(g1_meta.get("student_steps", 1)) >= 2:
        ms = float(g1_meta.get("sigma_mid", N.SIGMA_MID_2STEP))
        z2 = torch.randn((B, 1, G1.WIN, G1.WIN), generator=gen).to(dev)
        s_mid = torch.full((B,), ms, device=dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda" and ms >= 0.25):
            y = N.denoise_g2(g1_net, y + ms * z2, s_mid, csp, cv).float()
    h960 = G1.decode_target_t(y, sk_pad[:, sl, sl], sc_pad[:, sl, sl], g1_scale)  # [B, 256, 256]
    c960_syn = h960[:, 88:168, 88:168]  # exact [B, 80, 80] center
    c960_syn = c960_syn + (c960_pad.mean((-2, -1), keepdim=True) - c960_syn.mean((-2, -1), keepdim=True))
    return c960_syn.contiguous()


def _sample_student_train(run_s: torch.nn.Module, y_shape: tuple, csp: torch.Tensor, cv: torch.Tensor,
                          gen: torch.Generator, dev: torch.device, amp: bool,
                          student_steps: int, sigma_mid: float, detach_first: bool = True,
                          return_noises: bool = False):
    bs = y_shape[0]
    z1 = torch.randn(y_shape, generator=gen).to(dev)
    s_max = torch.full((bs,), N.SMAX, device=dev)
    x_init = z1 * N.SMAX
    if student_steps <= 1:
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
            x_gen = N.denoise_g2(run_s, x_init, s_max, csp, cv).float()
        return (x_gen, z1, None) if return_noises else (x_gen, x_init, s_max)

    z2 = torch.randn(y_shape, generator=gen).to(dev)
    s_mid = torch.full((bs,), float(sigma_mid), device=dev)
    if detach_first:
        with torch.no_grad():
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
                x0_1 = N.denoise_g2(run_s, x_init, s_max, csp, cv).float()
        x_mid = x0_1.detach() + float(sigma_mid) * z2
    else:
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
            x0_1 = N.denoise_g2(run_s, x_init, s_max, csp, cv).float()
        x_mid = x0_1 + float(sigma_mid) * z2
    use_amp2 = bool(amp and dev.type == "cuda" and float(sigma_mid) >= 0.25)
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_amp2):
        x_gen = N.denoise_g2(run_s, x_mid, s_mid, csp, cv).float()
    return (x_gen, z1, z2) if return_noises else (x_gen, x_mid, s_mid)


def distill(args):
    t_global = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    sync_dir = args.sync_dir or None
    fixture_path = Path(args.fixture) if args.fixture else None

    if args.dry_run:
        args.ect_steps = 2
        args.d_warmup = 2
        args.g_steps = 4
        args.ttur = 2
        args.bs_ect = 4
        args.bs_b = 4
        args.eval_every = 4
        args.save_every = 4
        args.log_every = 1
        args.workers = 0
        args.speed = "eager"
        args.amp = False

    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    ds = P.G2ShardDataset(args.pack)
    n_val = min(32, max(8, ds.n // 16))
    val_idx = np.unique(np.linspace(0, max(ds.n - 1, 0), n_val, dtype=np.int64))
    val_mask = np.zeros(ds.n, dtype=bool)
    val_mask[val_idx] = True
    train_idx = np.flatnonzero(~val_mask)
    workers = args.workers if args.workers >= 0 else (0 if sys.platform == "darwin" else max(4, min(12, (os.cpu_count() or 8) - 2)))
    ds.ensure_sharp_area_cache(workers=(max(1, min(os.cpu_count() or 4, 48)) if not args.dry_run else 1))

    teacher, info = N.load_g2_from_ckpt(Path(args.teacher_ckpt), dev)
    meta = dict(info["meta"])
    scale_meta = N.extract_scale_meta(meta)
    if args.student_steps >= 2 and float(args.sigma_mid) < 0.35:
        raise ValueError(f"--sigma-mid must be >= 0.35 for Split-FP32 parity (got {args.sigma_mid})")
    meta["student_steps"] = int(args.student_steps)
    meta["sigma_mid"] = float(args.sigma_mid)
    teacher.eval().requires_grad_(False)
    guide_net = None
    if args.guide_ckpt and args.teacher_guide > 1.0:
        if not Path(args.guide_ckpt).is_file():
            raise FileNotFoundError(f"--guide-ckpt not found: {args.guide_ckpt}")
        guide_net, _ = N.load_g2_from_ckpt(Path(args.guide_ckpt), dev)
        guide_net.eval().requires_grad_(False)

    student = N.build_g2_net(meta).to(dev)
    if args.init_student_ckpt:
        if not Path(args.init_student_ckpt).is_file():
            raise FileNotFoundError(f"--init-student-ckpt not found: {args.init_student_ckpt}")
        s_init, _ = N.load_g2_from_ckpt(Path(args.init_student_ckpt), dev)
        student.load_state_dict(s_init.state_dict())
        del s_init
        print(f"Initialized G2 student from {args.init_student_ckpt}", flush=True)
    else:
        student.load_state_dict(teacher.state_dict())
    student_ema = copy.deepcopy(student).eval().requires_grad_(False)
    target_ema = copy.deepcopy(student).eval().requires_grad_(False)
    anchor_net = copy.deepcopy(student).eval().requires_grad_(False)

    g1_sync_net, g1_sync_meta, g1_sync_scale = None, None, None
    if args.g1_sync_ckpt and args.g1_sync_prob > 0.0:
        if not Path(args.g1_sync_ckpt).is_file():
            raise FileNotFoundError(f"--g1-sync-ckpt not found: {args.g1_sync_ckpt}")
        import g1_net as N1
        g1_sync_net, g1_info = N1.load_g1_from_ckpt(Path(args.g1_sync_ckpt), dev)
        g1_sync_meta = g1_info["meta"]
        g1_sync_scale = N1.extract_scale_meta(g1_sync_meta)
        g1_sync_net.eval().requires_grad_(False)
        print(f"Loaded frozen G1 sync synthesizer: {args.g1_sync_ckpt} (prob={args.g1_sync_prob})", flush=True)
    fake_net = N.build_g2_net(meta).to(dev)
    fake_net.load_state_dict(teacher.state_dict())
    unc = O.PerChannelUncertainty(G.OUT_CH).to(dev)

    with torch.no_grad():
        _, tap_sample = N.denoise_g2(
            teacher,
            torch.zeros((1, G.OUT_CH, 128, 128), device=dev),
            torch.ones((1,), device=dev),
            torch.zeros((1, G.COND_SP_CH, 128, 128), device=dev),
            torch.zeros((1, G.COND_DIM), device=dev),
            return_feats=True,
        )
    tap_ch = [int(f.shape[1]) for f in tap_sample]
    disc_head = O.MultiScaleDiscHead(tap_ch, hidden=192 if not args.dry_run else 32).to(dev)
    dem_disc = O.DemGradDiscHead(hidden=64 if not args.dry_run else 16).to(dev)
    bce_head = O.FDistillBCEHead(tap_ch[-1], hidden=192 if not args.dry_run else 32).to(dev)

    opt_ect = torch.optim.AdamW(list(student.parameters()) + list(unc.parameters()), lr=args.lr_ect, betas=(0.9, 0.99))
    opt_g = torch.optim.AdamW(student.parameters(), lr=args.lr_g, betas=(0.9, 0.99))
    opt_fake = torch.optim.AdamW(fake_net.parameters(), lr=args.lr_fake, betas=(0.9, 0.99))
    opt_disc = torch.optim.AdamW(
        list(disc_head.parameters()) + list(dem_disc.parameters()) + list(bce_head.parameters()),
        lr=args.lr_disc, betas=(0.5, 0.99),
    )

    ckpt_path = out_dir / "ckpt_distill.pt"
    ect_path = out_dir / "ect_done.pt"
    if args.resume and not ckpt_path.is_file() and sync_dir:
        HFS.pull_resume_target(sync_dir, out_dir, ("ckpt_distill.pt", "ect_done.pt", "student_ema.pt", "best.pt", "distill.jsonl", "eval_distill.jsonl"))

    ect_done, d_warm_done, g_done = 0, 0, 0
    best_score = float("inf")
    if args.resume and ckpt_path.is_file():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        student.load_state_dict(ck["student"])
        student_ema.load_state_dict(ck["student_ema"])
        target_ema.load_state_dict(ck["target_ema"])
        anchor_net.load_state_dict(ck["anchor_net"])
        fake_net.load_state_dict(ck["fake_net"])
        disc_head.load_state_dict(ck["disc_head"])
        dem_disc.load_state_dict(ck["dem_disc"])
        bce_head.load_state_dict(ck["bce_head"])
        unc.load_state_dict(ck["unc"])
        opt_ect.load_state_dict(ck["opt_ect"])
        opt_g.load_state_dict(ck["opt_g"])
        opt_fake.load_state_dict(ck["opt_fake"])
        opt_disc.load_state_dict(ck["opt_disc"])
        for pg in opt_ect.param_groups: pg["lr"] = args.lr_ect
        for pg in opt_g.param_groups: pg["lr"] = args.lr_g
        for pg in opt_fake.param_groups: pg["lr"] = args.lr_fake
        for pg in opt_disc.param_groups: pg["lr"] = args.lr_disc
        ect_done = int(ck["ect_done"])
        d_warm_done = int(ck["d_warm_done"])
        g_done = int(ck["g_done"])
        best_score = float(ck.get("best_score", float("inf")))
        print(f"Resumed distill: ect={ect_done}/{args.ect_steps} d_warm={d_warm_done}/{args.d_warmup} g={g_done}/{args.g_steps} best={best_score}", flush=True)

    run_s = torch.compile(student) if (dev.type == "cuda" and args.speed == "compile") else student
    run_t = torch.compile(teacher) if (dev.type == "cuda" and args.speed == "compile") else teacher
    run_guide = torch.compile(guide_net) if (guide_net is not None and dev.type == "cuda" and args.speed == "compile") else guide_net
    run_tgt = torch.compile(target_ema) if (dev.type == "cuda" and args.speed == "compile") else target_ema
    run_anc = torch.compile(anchor_net) if (dev.type == "cuda" and args.speed == "compile") else anchor_net
    run_fake = torch.compile(fake_net) if (dev.type == "cuda" and args.speed == "compile") else fake_net

    drop_distill = {**P.DEFAULT_DROP, "all": 0.0}
    print(json.dumps({
        "recipe": meta.get("recipe"), "device": str(dev), "student_steps": args.student_steps,
        "sigma_mid": args.sigma_mid, "tap_ch": tap_ch, "ect_steps": args.ect_steps,
        "d_warmup": args.d_warmup, "g_steps": args.g_steps, "ttur": args.ttur,
        "teacher_guide": args.teacher_guide, "teacher_apg_eta": args.teacher_apg_eta,
        "has_guide_net": guide_net is not None, "w_gan": args.w_gan, "w_anc": args.w_anc,
        "blur_prob": args.blur_prob, "scale": scale_meta,
    }), flush=True)

    sync_files = ("ckpt_distill.pt", "ect_done.pt", "student_ema.pt", "best.pt", "distill.jsonl", "eval_distill.jsonl")

    def save_ckpt(wait_sync: bool = False):
        _atomic_save({
            "student": student.state_dict(), "student_ema": student_ema.state_dict(),
            "target_ema": target_ema.state_dict(), "anchor_net": anchor_net.state_dict(),
            "fake_net": fake_net.state_dict(), "disc_head": disc_head.state_dict(),
            "dem_disc": dem_disc.state_dict(), "bce_head": bce_head.state_dict(),
            "unc": unc.state_dict(), "opt_ect": opt_ect.state_dict(), "opt_g": opt_g.state_dict(),
            "opt_fake": opt_fake.state_dict(), "opt_disc": opt_disc.state_dict(),
            "ect_done": ect_done, "d_warm_done": d_warm_done, "g_done": g_done,
            "best_score": best_score, "meta": meta,
        }, ckpt_path)
        _atomic_save({"ema": student_ema.state_dict(), "ect_done": ect_done, "g_done": g_done, "meta": meta}, out_dir / "student_ema.pt")
        sync_async(out_dir, sync_dir, sync_files, wait=wait_sync)

    stop_for_time = False

    # ==== PHASE A: Forward 2nd-Order Heun ECT Warm-Start ====
    if ect_done < args.ect_steps:
        print(f"\n=== Phase A (Heun ECT): {ect_done} -> {args.ect_steps} (bs={args.bs_ect}) ===", flush=True)
        gen = torch.Generator(device="cpu").manual_seed(args.seed + 202 + ect_done)
        stream = _make_raw_stream(ds, train_idx, args.bs_ect, seed=args.seed + 303 + ect_done,
                                  workers=workers, family_share=args.family_share, blur_prob=args.blur_prob)
        losses = []
        nan_streak = 0

        while ect_done < args.ect_steps:
            if args.max_minutes > 0 and (time.time() - t_global) / 60.0 >= args.max_minutes:
                stop_for_time = True
                break
            t0 = time.perf_counter()
            raw = next(stream)
            b = P.assemble_g2_batch(raw, dev, scale_meta=scale_meta, drop=drop_distill, amount_noise=0.10, gen=gen, crop_sz=G.WIN)
            y, csp, cv, mask = b["y"], b["cond_sp"], b["cond_vec"], b["mask"]
            bs = y.shape[0]

            prog = min(1.0, float(ect_done) / float(max(args.ect_steps, 1)))
            q_step = 0.25 * (0.20 ** prog)
            ratio = 1.0 - q_step
            with torch.no_grad():
                n_lo = max(1, bs // 8)
                sigma, nf_ect = sample_distill_sigma_g(bs, 0.05, N.SMAX, dev, gen, n_fp32=n_lo, split_cut=0.35)
                n_max = max(1, (bs - nf_ect) // 2)
                sigma[nf_ect:nf_ect + n_max] = N.SMAX
                if args.student_steps >= 2 and (bs - nf_ect - n_max) >= 1:
                    n_mid = max(1, (bs - nf_ect) // 4)
                    sigma[nf_ect + n_max:min(bs, nf_ect + n_max + n_mid)] = float(args.sigma_mid)
                r_sig = (sigma * ratio).clamp(min=N.SMIN)
                x_t = y + sigma.view(bs, 1, 1, 1) * torch.randn(y.shape, generator=gen).to(dev)
                d1 = _teacher_denoise(run_t, run_guide, x_t, sigma, csp, cv, args.teacher_guide, args.teacher_apg_eta, args.amp, dev, n_fp32=nf_ect)
                v1 = (x_t - d1) / sigma.view(bs, 1, 1, 1)
                x_eu = x_t + (r_sig - sigma).view(bs, 1, 1, 1) * v1
                d2 = _teacher_denoise(run_t, run_guide, x_eu, r_sig, csp, cv, args.teacher_guide, args.teacher_apg_eta, args.amp, dev, n_fp32=nf_ect)
                v2 = (x_eu - d2) / r_sig.view(bs, 1, 1, 1)
                x_r = x_t + 0.5 * (r_sig - sigma).view(bs, 1, 1, 1) * (v1 + v2)
                tgt = denoise_g2_split_fp32(run_tgt, x_r, r_sig, csp, cv, amp=args.amp, n_fp32=nf_ect).float()

            stu = denoise_g2_split_fp32(run_s, x_t, sigma, csp, cv, amp=args.amp, n_fp32=nf_ect).float()
            diff = stu - tgt
            huber = (torch.sqrt(diff.pow(2) + 0.03 ** 2) - 0.03) * mask
            cm = huber.sum(dim=(2, 3)) / mask.sum(dim=(2, 3)).clamp(min=1.0)
            cm = cm / (sigma - r_sig).clamp(min=1e-3).view(bs, 1) * sigma.clamp(max=10.0).view(bs, 1)
            uw = unc(sigma)
            loss_cm = (cm / torch.exp(uw) + uw).mean()
            if not torch.isfinite(loss_cm):
                nan_streak += 1
                if nan_streak >= 20:
                    raise RuntimeError(f"g2_distill Phase A aborted after {nan_streak} consecutive non-finite losses")
                continue

            opt_ect.zero_grad(set_to_none=True)
            loss_cm.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(list(student.parameters()) + list(unc.parameters()), 1.0))
            if not math.isfinite(gn):
                opt_ect.zero_grad(set_to_none=True)
                nan_streak += 1
                if nan_streak >= 20:
                    raise RuntimeError(f"g2_distill Phase A aborted after {nan_streak} consecutive non-finite grad norms")
                continue
            nan_streak = 0
            opt_ect.step()

            with torch.no_grad():
                for pt, ps in zip(target_ema.parameters(), student.parameters()):
                    pt.lerp_(ps, 0.02)
                for pe, ps in zip(student_ema.parameters(), student.parameters()):
                    pe.lerp_(ps, 0.01)

            ect_done += 1
            losses.append(float(loss_cm.detach()))
            if ect_done % args.log_every == 0 or ect_done == args.ect_steps or ect_done <= 2:
                rec = {
                    "phase": "ect", "step": ect_done, "ratio": round(ratio, 3),
                    "loss_cm": round(float(np.mean(losses)), 4),
                    "ms_step": round((time.perf_counter() - t0) * 1e3, 1),
                    "elapsed_min": round((time.time() - t_global) / 60.0, 2),
                }
                with open(out_dir / "distill.jsonl", "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(json.dumps(rec), flush=True)
                losses.clear()

            if args.save_every > 0 and ect_done % args.save_every == 0:
                save_ckpt(wait_sync=False)

        if not stop_for_time and ect_done >= args.ect_steps:
            student.load_state_dict(student_ema.state_dict())
            anchor_net.load_state_dict(student_ema.state_dict())
            _atomic_save({"ema": student_ema.state_dict(), "ect_step": ect_done, "meta": meta}, ect_path)
            if fixture_path is not None and fixture_path.is_file():
                ev = _eval_student(
                    student_ema, dev, fixture_path, scale_meta, args.amp, student_steps=args.student_steps,
                    sheet_path=out_dir / "eval_ect.jpg", title=f"ECT {args.student_steps}-step",
                    sigma_mid=args.sigma_mid, json_path=out_dir / "eval_ect.json",
                )
                with open(out_dir / "eval_distill.jsonl", "a") as f:
                    f.write(json.dumps({"phase": "ect", "step": ect_done, **ev}) + "\n")
                print(f"[EVAL ECT] {json.dumps(ev)}", flush=True)
                if ev["score"] < best_score:
                    best_score = ev["score"]
                    _atomic_save({"ema": student_ema.state_dict(), "phase": "ect", "score": best_score, "meta": meta}, out_dir / "best.pt")
                if sync_dir is not None:
                    sync_async(out_dir, sync_dir, ("eval_ect.jpg", "eval_ect.json"), wait=False)
            save_ckpt(wait_sync=True)

    if stop_for_time:
        save_ckpt(wait_sync=True)
        return

    if ect_path.is_file() and g_done == 0 and d_warm_done == 0:
        anchor_net.load_state_dict(torch.load(ect_path, map_location="cpu", weights_only=False)["ema"])

    # ==== PHASE B: 5:1 TTUR DMD2 + GroupNorm R3GAN + 2-scale log DemGrad + Crisp Physical Losses ====
    print(f"\n=== Phase B (5:1 TTUR, {args.student_steps}-step): d_warm={d_warm_done}/{args.d_warmup}, g={g_done}/{args.g_steps} (bs={args.bs_b}) ===", flush=True)
    from concurrent.futures import ThreadPoolExecutor
    d8_pool = ThreadPoolExecutor(max_workers=min(8, max(2, os.cpu_count() or 4))) if (g1_sync_net is not None and args.g1_sync_prob > 0.0) else None
    gen_b = torch.Generator(device="cpu").manual_seed(args.seed + 809 + g_done)
    stream_b = _make_raw_stream(ds, train_idx, args.bs_b, seed=args.seed + 907 + g_done,
                                workers=workers, family_share=args.family_share, blur_prob=args.blur_prob)

    def _fetch_phase_b_batch():
        raw = next(stream_b)
        bs_cur = int(raw["h_pad"].shape[0])
        is_syn = torch.zeros(bs_cur, device=dev, dtype=torch.bool)
        if g1_sync_net is not None and args.g1_sync_prob > 0.0:
            do_syn = torch.rand(bs_cur, generator=gen_b) < float(args.g1_sync_prob)
            if do_syn.any():
                c_orig = torch.from_numpy(raw["c960_b"]).to(dev)
                sea_orig = torch.from_numpy(raw["sea_c"]).to(dev) if "sea_c" in raw else None
                sel_idx = np.flatnonzero(do_syn.numpy())
                fam_sel = raw["fam_idx"][sel_idx] if "fam_idx" in raw else None
                sel_d = do_syn.to(dev)
                c_syn = _synthesize_g1_c960_gpu(
                    g1_sync_net, g1_sync_meta, g1_sync_scale, c_orig[sel_d], gen_b,
                    sea_c960=(sea_orig[sel_d] if sea_orig is not None else None),
                    fam_idx_g2=fam_sel, d8_pool=d8_pool, amp=args.amp,
                )
                c_new = c_orig.clone()
                c_new[sel_d] = c_syn
                c_new_np = c_new.cpu().numpy()
                raw = dict(raw)
                raw["c960_b"] = c_new_np
                # Recompute D8 drainage in parallel directly on G1-synthesized c960 so dr_c matches synthesized heights!
                dr_new = np.array(raw["dr_c"], copy=True)
                dr_syn_list = list(d8_pool.map(G.log_area960, [c_new_np[bi] for bi in sel_idx])) if d8_pool is not None else [G.log_area960(c_new_np[bi]) for bi in sel_idx]
                for bi, dr_arr in zip(sel_idx, dr_syn_list):
                    dr_new[bi] = dr_arr
                raw["dr_c"] = dr_new
                raw["blur_s"] = np.where(do_syn.numpy(), 0.0, raw["blur_s"]).astype(np.float32)
                is_syn = sel_d
        b = P.assemble_g2_batch(raw, dev, scale_meta=scale_meta, drop=drop_distill, gen=gen_b, crop_sz=G.WIN)
        return b, is_syn

    d_nan_streak = 0

    def _d_step(use_step2: bool = True) -> dict[str, float]:
        nonlocal d_nan_streak
        b, is_syn = _fetch_phase_b_batch()
        y, csp, cv, mask = b["y"], b["cond_sp"], b["cond_vec"], b["mask"]
        bs = y.shape[0]
        real_mask = ~is_syn

        for m in (fake_net, disc_head, dem_disc, bce_head):
            for p in m.parameters():
                p.requires_grad_(True)

        with torch.no_grad():
            x_gen_det, _, _ = _sample_student_train(
                run_s, y.shape, csp, cv, gen_b, dev, args.amp,
                student_steps=(2 if (args.student_steps >= 2 and use_step2) else 1), sigma_mid=args.sigma_mid, detach_first=True,
            )
            s_dm, nf_dm = sample_distill_sigma_g(bs, 0.10, 25.0, dev, gen_b, split_cut=0.25)
            z_dm = torch.randn(y.shape, generator=gen_b).to(dev)
            x_dm_f = x_gen_det + s_dm.view(bs, 1, 1, 1) * z_dm
            x_dm_r = y + s_dm.view(bs, 1, 1, 1) * z_dm

        f_pred, f_dm_feats = denoise_g2_split_fp32(run_fake, x_dm_f, s_dm, csp, cv, amp=args.amp, return_feats=True, n_fp32=nf_dm)
        w_f = ((s_dm ** 2 + 1.0) / (s_dm ** 2)).view(bs, 1, 1, 1)
        f_loss = (w_f * ((f_pred.float() - x_gen_det).pow(2)) * mask).sum() / mask.sum().clamp(min=1.0)
        d_bad = False
        if torch.isfinite(f_loss):
            opt_fake.zero_grad(set_to_none=True)
            f_loss.backward()
            gn_f = float(torch.nn.utils.clip_grad_norm_(fake_net.parameters(), 1.0))
            if math.isfinite(gn_f):
                opt_fake.step()
            else:
                opt_fake.zero_grad(set_to_none=True)
                d_bad = True
        else:
            d_bad = True

        with torch.no_grad():
            h_gen_det = G.decode_target_t(x_gen_det, b["sk"], b["sc"], scale_meta)
            dg_r = dem_disc.dem_features(b["h"], b["sea"]).detach()
            dg_f = dem_disc.dem_features(h_gen_det, b["sea"]).detach()

        l_dem = O.r3gan_d_loss(lambda xs: dem_disc(xs[0]), [dg_r], [dg_f], gamma_r12=0.5, eps_std=0.05)
        l_r3 = l_dem.new_zeros(())
        l_bce = l_dem.new_zeros(())
        # Paired feature R3GAN & BCE strictly on REAL rows (~is_syn); ZERO paired feature GAN on synthetic G1 inputs!
        if real_mask.sum() >= 2:
            yr, xgr, cspr, cvr = y[real_mask], x_gen_det[real_mask], csp[real_mask], cv[real_mask]
            br = int(yr.shape[0])
            with torch.no_grad():
                u_g = torch.rand(br, generator=gen_b).to(dev)
                s_g = torch.exp(math.log(0.05) + u_g * (math.log(1.5) - math.log(0.05)))
                zg = torch.randn(yr.shape, generator=gen_b).to(dev)
                _, fr = denoise_g2_split_fp32(fake_net, yr + s_g.view(br, 1, 1, 1) * zg, s_g, cspr, cvr, amp=args.amp, return_feats=True)
                _, ff = denoise_g2_split_fp32(fake_net, xgr + s_g.view(br, 1, 1, 1) * zg, s_g, cspr, cvr, amp=args.amp, return_feats=True)
                _, fr_dm = denoise_g2_split_fp32(fake_net, x_dm_r[real_mask], s_dm[real_mask], cspr, cvr, amp=args.amp, return_feats=True)
                fr = [f.detach().float() for f in fr]
                ff = [f.detach().float() for f in ff]
                fmid_r_dm = fr_dm[-1].detach().float()
                fmid_f_dm = f_dm_feats[-1][real_mask].detach().float()
            l_r3 = O.r3gan_d_loss(disc_head, fr, ff, gamma_r12=0.5, eps_std=0.05)
            l_bce = bce_head.bce_d_loss(bce_head(fmid_r_dm), bce_head(fmid_f_dm))
        d_tot = l_r3 + 0.75 * l_dem + l_bce

        if torch.isfinite(d_tot):
            opt_disc.zero_grad(set_to_none=True)
            d_tot.backward()
            gn_d = float(torch.nn.utils.clip_grad_norm_(
                list(disc_head.parameters()) + list(dem_disc.parameters()) + list(bce_head.parameters()), 1.0
            ))
            if math.isfinite(gn_d):
                opt_disc.step()
            else:
                opt_disc.zero_grad(set_to_none=True)
                d_bad = True
        else:
            d_bad = True
        d_nan_streak = (d_nan_streak + 1) if d_bad else 0
        if d_nan_streak >= 20:
            raise RuntimeError(f"g2_distill Phase B D-step aborted after {d_nan_streak} consecutive non-finite steps")
        return {"f_loss": float(f_loss.detach()), "d_r3": float(l_r3.detach()), "d_dem": float(l_dem.detach()), "d_bce": float(l_bce.detach())}

    while d_warm_done < args.d_warmup:
        if args.max_minutes > 0 and (time.time() - t_global) / 60.0 >= args.max_minutes:
            stop_for_time = True
            break
        ds_m = _d_step(use_step2=(args.student_steps >= 2))
        d_warm_done += 1
        if d_warm_done % 25 == 0 or d_warm_done == args.d_warmup:
            print(json.dumps({"phase": "d_warm", "step": d_warm_done, **{k: round(v, 4) for k, v in ds_m.items()}}), flush=True)

    if stop_for_time:
        save_ckpt(wait_sync=True)
        return

    hist: dict[str, list[float]] = {k: [] for k in ("dmd", "gan", "anc", "spec", "nyq", "crest", "flat", "oc", "ov", "wjs_std", "f_loss", "d_r3", "d_dem", "d_bce", "ms")}
    nan_streak_b = 0
    while g_done < args.g_steps:
        if args.max_minutes > 0 and (time.time() - t_global) / 60.0 >= args.max_minutes:
            stop_for_time = True
            break

        t0 = time.perf_counter()
        use_step2 = (args.student_steps >= 2)
        last_d = {}
        for _ in range(args.ttur):
            last_d = _d_step(use_step2=use_step2)

        b, is_syn = _fetch_phase_b_batch()
        y, csp, cv, mask = b["y"], b["cond_sp"], b["cond_vec"], b["mask"]
        bs = y.shape[0]
        real_mask = ~is_syn

        for m in (fake_net, disc_head, dem_disc, bce_head):
            for p in m.parameters():
                p.requires_grad_(False)

        s_max = torch.full((bs,), N.SMAX, device=dev)
        x_gen, z1_g, z2_g = _sample_student_train(
            run_s, y.shape, csp, cv, gen_b, dev, args.amp,
            student_steps=(2 if use_step2 else 1), sigma_mid=args.sigma_mid,
            detach_first=args.detach_first, return_noises=True,
        )

        # 1) DMD2 weighted by decoupled JS f-distill w_JS (Split-FP32 <0.25 down to sigma=0.10)
        with torch.no_grad():
            s_dm, nf_dm = sample_distill_sigma_g(bs, 0.10, 25.0, dev, gen_b, split_cut=0.25)
            x_dm = x_gen.detach() + s_dm.view(bs, 1, 1, 1) * torch.randn(y.shape, generator=gen_b).to(dev)
            d_real = _teacher_denoise(run_t, run_guide, x_dm, s_dm, csp, cv, args.teacher_guide, args.teacher_apg_eta, args.amp, dev, n_fp32=nf_dm)
            d_fake, f_dm = denoise_g2_split_fp32(run_fake, x_dm, s_dm, csp, cv, amp=args.amp, return_feats=True, n_fp32=nf_dm)
            d_fake = d_fake.float()
            w_js = bce_head.js_weight(bce_head(f_dm[-1].float()))
            norm = (x_gen.detach() - d_real).abs().mean(dim=(2, 3), keepdim=True).clamp(min=0.05)
            grad_dm = ((d_fake - d_real) / norm).clamp(-5.0, 5.0)
            dmd_tgt = (x_gen.detach() - grad_dm).detach()
        loss_dmd = 0.5 * (w_js * mask * (x_gen - dmd_tgt).pow(2)).sum() / mask.sum().clamp(min=1.0)

        # 2) GroupNorm R3GAN on REAL rows (~is_syn) + unpaired 3-scale Stride-1 log-compressed DEM derivatives on ALL rows
        with torch.no_grad():
            lr_dem = [l.detach() for l in dem_disc(dem_disc.dem_features(b["h"], b["sea"]))]
        h_gen = G.decode_target_t(x_gen, b["sk"], b["sc"], scale_meta)
        lf_dem = dem_disc(dem_disc.dem_features(h_gen, b["sea"]))
        loss_gan = float(args.w_dem_rel) * O.r3gan_g_loss(lr_dem, lf_dem)
        if real_mask.sum() >= 2:
            yr, xgr, cspr, cvr = y[real_mask], x_gen[real_mask], csp[real_mask], cv[real_mask]
            br = int(yr.shape[0])
            with torch.no_grad():
                u_g = torch.rand(br, generator=gen_b).to(dev)
                s_g = torch.exp(math.log(0.05) + u_g * (math.log(1.5) - math.log(0.05)))
                zg = torch.randn(yr.shape, generator=gen_b).to(dev)
                _, fr_g = denoise_g2_split_fp32(fake_net, yr + s_g.view(br, 1, 1, 1) * zg, s_g, cspr, cvr, amp=args.amp, return_feats=True)
                lr_g = [l.detach() for l in disc_head([f.float() for f in fr_g])]
            _, fg_g = denoise_g2_split_fp32(fake_net, xgr + s_g.view(br, 1, 1, 1) * zg, s_g, cspr, cvr, amp=args.amp, return_feats=True)
            lf_g = disc_head([f.float() for f in fg_g])
            loss_gan = loss_gan + O.r3gan_g_loss(lr_g, lf_g)

        # 3) Clean EMA ECT anchor tether along anchor_net's OWN frozen trajectory (same z1, z2 -> anchors BOTH Step-1 & Step-2!)
        loss_anc = x_gen.new_zeros(())
        if args.w_anc > 0.0:
            with torch.no_grad():
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=args.amp and dev.type == "cuda"):
                    x_anc = N.denoise_g2(run_anc, z1_g * N.SMAX, s_max, csp, cv).float()
                if use_step2 and z2_g is not None:
                    s_mid_a = torch.full((bs,), float(args.sigma_mid), device=dev)
                    use_amp2_a = bool(args.amp and dev.type == "cuda" and float(args.sigma_mid) >= 0.25)
                    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=use_amp2_a):
                        x_anc = N.denoise_g2(run_anc, x_anc + float(args.sigma_mid) * z2_g, s_mid_a, csp, cv).float()
            loss_anc = ((torch.sqrt((x_gen - x_anc).pow(2) + 0.03 ** 2) - 0.03) * mask).sum() / mask.sum().clamp(min=1.0)

        # 4) Pixel-aligned & GT-paired physical losses STRICTLY on real_mask (~is_syn) so misaligned G1 synthetic rows never conflict!
        n_real = int(real_mask.sum())
        l_spec = h_gen.new_zeros(())
        l_nyq = h_gen.new_zeros(())
        l_crest = h_gen.new_zeros(())
        l_lake = h_gen.new_zeros(())
        l_sink = h_gen.new_zeros(())
        l_flat = h_gen.new_zeros(())
        l_ocean = h_gen.new_zeros(())
        if n_real >= 2:
            hg_r, ht_r, sea_r = h_gen[real_mask], b["h"][real_mask], b["sea"][real_mask]
            l_spec = O.spectral_6band_loss(hg_r, ht_r, sea_r)
            l_nyq = O.nyquist_sharpness_loss(hg_r, ht_r, sea_r)
            if args.w_crest > 0.0:
                l_crest = O.crest_sharpness_loss(hg_r, ht_r, sea_r, eps=0.10, deficit_mult=1.0)
        if n_real >= 1:
            hg_r, ht_r, sea_r, sc_r = h_gen[real_mask], b["h"][real_mask], b["sea"][real_mask], b["sc"][real_mask]
            l_lake = O.lake_flatness_loss(hg_r, b["lake"][real_mask], b["lake_told"][real_mask])
            l_sink = O.minpool_soft_sink_loss(hg_r, ht_r, sc_r, sea_r, b["is_karst"][real_mask])
            if args.w_flat > 0.0:
                with torch.no_grad():
                    h_sm = G.gauss_t(ht_r, 3.0)
                    gy_t = h_sm[:, 2:, 1:-1] - h_sm[:, :-2, 1:-1]
                    gx_t = h_sm[:, 1:-1, 2:] - h_sm[:, 1:-1, :-2]
                    sl_t = 0.5 * torch.hypot(gx_t, gy_t)
                    lap_t = (ht_r[:, :-2, 1:-1] + ht_r[:, 2:, 1:-1] + ht_r[:, 1:-1, :-2] + ht_r[:, 1:-1, 2:] - 4.0 * ht_r[:, 1:-1, 1:-1]).abs()
                    land_in = (sea_r[:, 1:-1, 1:-1] < 0.25).float()
                    flat_m = (sl_t < (G.DX * math.tan(math.radians(2.0)))).float() * (lap_t < 4.5).float() * land_in
                    f_cnt = flat_m.sum(dim=(1, 2))
                    has_f = (f_cnt >= 16.0).float()
                if float(has_f.sum()) > 0.0:
                    lap_p = (hg_r[:, :-2, 1:-1] + hg_r[:, 2:, 1:-1] + hg_r[:, 1:-1, :-2] + hg_r[:, 1:-1, 2:] - 4.0 * hg_r[:, 1:-1, 1:-1]).abs()
                    f_den = torch.nn.functional.avg_pool2d(flat_m[:, None], 7, stride=1, padding=3)[:, 0].clamp(min=1e-4)
                    lp7 = (torch.nn.functional.avg_pool2d(((lap_p ** 2) * flat_m)[:, None], 7, stride=1, padding=3)[:, 0] / f_den + 1e-8).sqrt()
                    lt7 = (torch.nn.functional.avg_pool2d(((lap_t ** 2) * flat_m)[:, None], 7, stride=1, padding=3)[:, 0] / f_den + 1e-8).sqrt()
                    per_f = ((torch.log(lp7 + 0.05) - torch.log(lt7 + 0.05)).pow(2) * flat_m).sum(dim=(1, 2)) / f_cnt.clamp(min=16.0)
                    l_flat = (per_f * has_f).sum() / float(max(n_real, 1))
            if args.w_ocean > 0.0:
                oc_m = (sea_r[:, 1:-1, 1:-1] > 0.55).float()
                o_cnt = oc_m.sum(dim=(1, 2))
                has_o = (o_cnt >= 16.0).float()
                if float(has_o.sum()) > 0.0:
                    lap_p_o = hg_r[:, :-2, 1:-1] + hg_r[:, 2:, 1:-1] + hg_r[:, 1:-1, :-2] + hg_r[:, 1:-1, 2:] - 4.0 * hg_r[:, 1:-1, 1:-1]
                    lap_t_o = ht_r[:, :-2, 1:-1] + ht_r[:, 2:, 1:-1] + ht_r[:, 1:-1, :-2] + ht_r[:, 1:-1, 2:] - 4.0 * ht_r[:, 1:-1, 1:-1]
                    hp_p_o = (hg_r - G.gauss_t(hg_r, 1.0))[:, 1:-1, 1:-1]
                    hp_t_o = (ht_r - G.gauss_t(ht_r, 1.0))[:, 1:-1, 1:-1]
                    sc_oc = sc_r[:, 1:-1, 1:-1].clamp(1.0, 10.0)
                    err_o = ((hp_p_o - hp_t_o) / sc_oc).pow(2) + 0.1 * ((lap_p_o - lap_t_o) / sc_oc).pow(2)
                    per_o = (err_o * oc_m).sum(dim=(1, 2)) / o_cnt.clamp(min=16.0)
                    l_ocean = (per_o * has_o).sum() / float(max(n_real, 1))
        # On synthetic G1 rows, keep deep open ocean (sea > 0.75) quiet without GT target alignment
        n_syn = int(is_syn.sum())
        if args.w_ocean > 0.0 and n_syn >= 1:
            hg_s, sea_s, sc_s = h_gen[is_syn], b["sea"][is_syn], b["sc"][is_syn]
            oc_ms = (sea_s[:, 1:-1, 1:-1] > 0.75).float()
            o_cnts = oc_ms.sum(dim=(1, 2))
            has_os = (o_cnts >= 16.0).float()
            if float(has_os.sum()) > 0.0:
                lap_s = hg_s[:, :-2, 1:-1] + hg_s[:, 2:, 1:-1] + hg_s[:, 1:-1, :-2] + hg_s[:, 1:-1, 2:] - 4.0 * hg_s[:, 1:-1, 1:-1]
                hp_s = (hg_s - G.gauss_t(hg_s, 1.0))[:, 1:-1, 1:-1]
                sc_os = sc_s[:, 1:-1, 1:-1].clamp(1.0, 10.0)
                err_os = (hp_s / sc_os).pow(2) + 0.1 * (lap_s / sc_os).pow(2)
                per_os = (err_os * oc_ms).sum(dim=(1, 2)) / o_cnts.clamp(min=16.0)
                l_ocean = l_ocean + 0.5 * (per_os * has_os).sum() / float(max(n_syn, 1))
        gan_w = args.w_gan * min(1.0, float(g_done + 1) / 200.0)
        loss_phys = 0.22 * l_spec + 0.28 * l_nyq + float(args.w_crest) * l_crest + 0.15 * l_lake + 0.08 * l_sink + float(args.w_flat) * l_flat + float(args.w_ocean) * l_ocean
        loss_main = loss_dmd + gan_w * loss_gan + args.w_anc * loss_anc + loss_phys
        if not torch.isfinite(loss_main):
            nan_streak_b += 1
            if nan_streak_b >= 20:
                raise RuntimeError(f"g2_distill Phase B aborted after {nan_streak_b} consecutive non-finite losses")
            continue

        opt_g.zero_grad(set_to_none=True)
        # Backward main losses first so 2-step + fake_net activation graphs free before disjoint overlap pass (saves ~35GB VRAM, identical grads!)
        loss_main.backward()
        del x_gen, h_gen, loss_main

        l_ov = y.new_zeros(())
        if g_done % 4 == 0:
            max_sh = min(28, G.PAD_MARGIN)
            dy_s = int(torch.randint(12, max_sh + 1, (1,), generator=gen_b).item())
            dx_s = int(torch.randint(12, max_sh + 1, (1,), generator=gen_b).item())
            z_pad = torch.randn((bs, G.OUT_CH, G.PAD_WIN, G.PAD_WIN), generator=gen_b).to(dev)
            z2_pad = torch.randn((bs, G.OUT_CH, G.PAD_WIN, G.PAD_WIN), generator=gen_b).to(dev) if use_step2 else None
            za = z_pad[:, :, G.PAD_MARGIN:G.PAD_MARGIN + G.WIN, G.PAD_MARGIN:G.PAD_MARGIN + G.WIN]
            zb = z_pad[:, :, G.PAD_MARGIN + dy_s:G.PAD_MARGIN + G.WIN + dy_s, G.PAD_MARGIN + dx_s:G.PAD_MARGIN + G.WIN + dx_s]
            csp_a = b["csp_pad"][:, :, G.PAD_MARGIN:G.PAD_MARGIN + G.WIN, G.PAD_MARGIN:G.PAD_MARGIN + G.WIN]
            csp_b = b["csp_pad"][:, :, G.PAD_MARGIN + dy_s:G.PAD_MARGIN + G.WIN + dy_s, G.PAD_MARGIN + dx_s:G.PAD_MARGIN + G.WIN + dx_s]
            with torch.no_grad():
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=args.amp and dev.type == "cuda"):
                    xa = N.denoise_g2(run_s, za * N.SMAX, s_max, csp_a, cv).float()
                    if use_step2:
                        z2a = z2_pad[:, :, G.PAD_MARGIN:G.PAD_MARGIN + G.WIN, G.PAD_MARGIN:G.PAD_MARGIN + G.WIN]
                        s_mid = torch.full((bs,), float(args.sigma_mid), device=dev)
                        xa = N.denoise_g2(run_s, xa + float(args.sigma_mid) * z2a, s_mid, csp_a, cv).float()
                ha = G.decode_target_t(xa, b["sk_pad"][:, G.PAD_MARGIN:G.PAD_MARGIN + G.WIN, G.PAD_MARGIN:G.PAD_MARGIN + G.WIN], b["sc_pad"][:, G.PAD_MARGIN:G.PAD_MARGIN + G.WIN, G.PAD_MARGIN:G.PAD_MARGIN + G.WIN], scale_meta).detach()
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=args.amp and dev.type == "cuda"):
                xb1 = N.denoise_g2(run_s, zb * N.SMAX, s_max, csp_b, cv).float()
                if use_step2:
                    z2b = z2_pad[:, :, G.PAD_MARGIN + dy_s:G.PAD_MARGIN + G.WIN + dy_s, G.PAD_MARGIN + dx_s:G.PAD_MARGIN + G.WIN + dx_s]
                    s_mid = torch.full((bs,), float(args.sigma_mid), device=dev)
                    xb1_in = xb1.detach() if args.detach_first else xb1
                    xb = N.denoise_g2(run_s, xb1_in + float(args.sigma_mid) * z2b, s_mid, csp_b, cv).float()
                else:
                    xb = xb1
            hb = G.decode_target_t(xb, b["sk_pad"][:, G.PAD_MARGIN + dy_s:G.PAD_MARGIN + G.WIN + dy_s, G.PAD_MARGIN + dx_s:G.PAD_MARGIN + G.WIN + dx_s],
                                   b["sc_pad"][:, G.PAD_MARGIN + dy_s:G.PAD_MARGIN + G.WIN + dy_s, G.PAD_MARGIN + dx_s:G.PAD_MARGIN + G.WIN + dx_s], scale_meta)
            l_ov = O.overlap_consistency_loss(ha, hb, dy_s, dx_s, halo=G.HALO) / 50.0
            if not torch.isfinite(l_ov):
                opt_g.zero_grad(set_to_none=True)
                nan_streak_b += 1
                if nan_streak_b >= 20:
                    raise RuntimeError(f"g2_distill Phase B aborted after {nan_streak_b} consecutive non-finite overlap losses")
                continue
            (0.05 * l_ov).backward()

        gn_g = float(torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0))
        if not math.isfinite(gn_g):
            opt_g.zero_grad(set_to_none=True)
            nan_streak_b += 1
            if nan_streak_b >= 20:
                raise RuntimeError(f"g2_distill Phase B aborted after {nan_streak_b} consecutive non-finite grad norms")
            continue
        nan_streak_b = 0
        opt_g.step()

        with torch.no_grad():
            for pe, ps in zip(student_ema.parameters(), student.parameters()):
                pe.lerp_(ps, 0.01)

        g_done += 1
        hist["dmd"].append(float(loss_dmd.detach()))
        hist["gan"].append(float(loss_gan.detach()))
        hist["anc"].append(float(loss_anc.detach()))
        hist["spec"].append(float(l_spec.detach()))
        hist["nyq"].append(float(l_nyq.detach()))
        hist["crest"].append(float(l_crest.detach()))
        hist["flat"].append(float(l_flat.detach()))
        hist["oc"].append(float(l_ocean.detach()))
        hist["ov"].append(float(l_ov.detach()))
        hist["wjs_std"].append(float(w_js.std()))
        for k in ("f_loss", "d_r3", "d_dem", "d_bce"):
            hist[k].append(last_d.get(k, 0.0))
        hist["ms"].append((time.perf_counter() - t0) * 1e3)

        if g_done % args.log_every == 0 or g_done == args.g_steps or g_done <= 2:
            vram = round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.type == "cuda" else 0.0
            rec = {
                "phase": "phase_b", "g_step": g_done,
                **{k: round(float(np.mean(hist[k])), 4) for k in ("dmd", "gan", "anc", "spec", "nyq", "crest", "flat", "oc", "ov", "wjs_std", "f_loss", "d_r3", "d_dem", "d_bce")},
                "ms_gstep": round(float(np.median(hist["ms"])), 1),
                "vram_gb": vram, "elapsed_min": round((time.time() - t_global) / 60.0, 2),
            }
            with open(out_dir / "distill.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
            for v in hist.values():
                v.clear()

        if args.eval_every > 0 and fixture_path is not None and fixture_path.is_file() and (g_done % args.eval_every == 0 or g_done == args.g_steps):
            gp = out_dir / f"grounds_g{g_done:04d}.npz"
            ev = _eval_student(
                student_ema, dev, fixture_path, scale_meta, args.amp, student_steps=args.student_steps,
                sheet_path=out_dir / f"eval_g{g_done:04d}.jpg", title=f"PhaseB {args.student_steps}-step g={g_done}",
                sigma_mid=args.sigma_mid, json_path=out_dir / f"eval_g{g_done:04d}.json", grounds_path=gp,
            )
            with open(out_dir / "eval_distill.jsonl", "a") as f:
                f.write(json.dumps({"phase": "phase_b", "g_step": g_done, **ev}) + "\n")
            print(f"[EVAL g={g_done}] {json.dumps(ev)}", flush=True)
            if ev["score"] < best_score:
                best_score = ev["score"]
                _atomic_save({"ema": student_ema.state_dict(), "g_step": g_done, "score": best_score, "meta": meta}, out_dir / "best.pt")
                print(f"  [NEW BEST] g={g_done} score={best_score}", flush=True)
            if sync_dir is not None:
                sync_async(out_dir, sync_dir, (f"eval_g{g_done:04d}.jpg", f"eval_g{g_done:04d}.json", f"grounds_g{g_done:04d}.npz", "best.pt", "eval_distill.jsonl"), wait=False)

        if args.save_every > 0 and (g_done % args.save_every == 0 or g_done == args.g_steps):
            save_ckpt(wait_sync=False)

    if d8_pool is not None:
        d8_pool.shutdown(wait=False)
    save_ckpt(wait_sync=True)
    print(f"g2_distill finished in {(time.time() - t_global) / 60.0:.2f} min (ect={ect_done}, g={g_done}, best={best_score})", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--teacher-ckpt", required=True)
    ap.add_argument("--guide-ckpt", default="")
    ap.add_argument("--teacher-guide", type=float, default=1.35)
    ap.add_argument("--teacher-apg-eta", type=float, default=1.0)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--fixture", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sync-dir", default="")
    ap.add_argument("--student-steps", type=int, choices=(1, 2), default=1)
    ap.add_argument("--sigma-mid", type=float, default=N.SIGMA_MID_2STEP)
    ap.add_argument("--detach-first", action="store_true", help="Detach Step-1 in 2-step mode (default: end-to-end backprop)")
    ap.add_argument("--ect-steps", type=int, default=3000)
    ap.add_argument("--bs-ect", type=int, default=32)
    ap.add_argument("--d-warmup", type=int, default=200)
    ap.add_argument("--g-steps", type=int, default=2000)
    ap.add_argument("--ttur", type=int, default=5)
    ap.add_argument("--bs-b", type=int, default=16)
    ap.add_argument("--lr-ect", type=float, default=1e-4)
    ap.add_argument("--lr-g", type=float, default=1e-4)
    ap.add_argument("--lr-fake", type=float, default=2e-4)
    ap.add_argument("--lr-disc", type=float, default=2e-4)
    ap.add_argument("--w-gan", type=float, default=0.06)
    ap.add_argument("--w-dem-rel", type=float, default=1.0, help="Relative weight of 3-scale Stride-1 DemGrad inside loss_gan")
    ap.add_argument("--w-crest", type=float, default=0.25, help="Land-masked 1-px + L4 cliff-crest sharpness weight")
    ap.add_argument("--w-anc", type=float, default=0.015)
    ap.add_argument("--w-flat", type=float, default=0.10)
    ap.add_argument("--w-ocean", type=float, default=0.20)
    ap.add_argument("--family-share", type=float, default=0.65)
    ap.add_argument("--blur-prob", type=float, default=0.30)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--workers", type=int, default=-1)
    ap.add_argument("--speed", choices=("eager", "cudnn", "compile"), default="cudnn")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-minutes", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--init-student-ckpt", default="", help="Optional distilled student ckpt to initialize Phase B sync from")
    ap.add_argument("--g1-sync-ckpt", default="", help="Optional frozen 1-step G1 v2 student for brief unpaired G1->G2 Phase B sync")
    ap.add_argument("--g1-sync-prob", type=float, default=0.40)
    ap.add_argument("--dry-run", action="store_true")
    distill(ap.parse_args())


if __name__ == "__main__":
    main()
