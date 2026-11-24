#!/usr/bin/env python3
"""Check #5 A100 Micro-Benchmark (~1.0-1.5 Colab units):
  - Arm A: AdamW + PerChannelUncertainty, L3(3x3)+L4(5x5 d=1)+ctx(2) (250 @ 128 + 250 @ 256)
  - Arm B: CMuon + DispersiveLoss(0.25) + PerChannelUncertainty, same arch (250 @ 128 + 250 @ 256)
  - Arm C: CMuon + DispersiveLoss(0.25), L3(3x3)+L4(5x5 d=1,2)+ctx(2,3) (100 @ 128 + 150 @ 256)
  - Phase B Sanity: ECT + per-channel DMD2 + R3GAN (4-scale incl. 128x128 + DEM grad) +
    decoupled BCE f-distill (w_JS = sigmoid(+D_bce)) + 4 physical DEM regularizers (5:1 TTUR)

Enforces a hard wall-clock budget (--max-minutes 13.5) so the Colab session never overruns.

    Mac dry-run:
      ~/Code/Pilgrim/build/td-venv/bin/python stage_g/bench_check5.py --pack build/g2-check5-pack --out build/check5_dry --dry-run
    Colab A100:
      python3 -u stage_g/bench_check5.py --pack /content/work/g2-check5-pack --out /content/work/out --amp --speed compile
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import geometry as G  # noqa: E402
import g2_net as N  # noqa: E402
import g2_optim as O  # noqa: E402
import pack_data as P  # noqa: E402

P_STD = 1.5


class _PrefetchRawDS(torch.utils.data.IterableDataset):
    """Multi-worker CPU sketch-degradation prefetcher (zero GPU stall on Colab)."""

    def __init__(self, ds: P.G2ShardDataset, train_idx: np.ndarray, bs: int, seed: int):
        self.ds = ds
        self.train_idx = train_idx
        self.bs = int(bs)
        self.seed = int(seed)

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info is not None else 0
        rng = np.random.default_rng(self.seed + 1009 * (wid + 1))
        while True:
            sel = self.train_idx[rng.integers(0, len(self.train_idx), size=self.bs)]
            yield self.ds.make_cpu_raw(sel, rng)


def _raw_iter(ds: P.G2ShardDataset, train_idx: np.ndarray, bs: int, seed: int, dev: torch.device):
    nw = 4 if dev.type == "cuda" else 0
    if nw == 0:
        rng = np.random.default_rng(seed)
        while True:
            sel = train_idx[rng.integers(0, len(train_idx), size=bs)]
            yield ds.make_cpu_raw(sel, rng)
    loader = torch.utils.data.DataLoader(
        _PrefetchRawDS(ds, train_idx, bs, seed),
        batch_size=None, num_workers=nw, prefetch_factor=4, persistent_workers=False, pin_memory=True,
    )
    for raw in loader:
        yield raw


def _setup_speed(net: torch.nn.Module, speed: str, dev: torch.device):
    if dev.type != "cuda" or speed == "eager":
        return net, net
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    if speed == "compile":
        return net, torch.compile(net)
    return net, net


def _sync(dev: torch.device):
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()


def _reset_vram(dev: torch.device):
    gc.collect()
    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _peak_vram_gb(dev: torch.device) -> float:
    if dev.type == "cuda":
        return round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2)
    return 0.0


@torch.no_grad()
def _eval_val_edm(run_net, val_batches: list[dict], dev: torch.device, amp: bool) -> dict:
    """Fixed-seed masked EDM MSE across held-out validation slice."""
    gen = torch.Generator(device="cpu").manual_seed(999)
    ch_err = torch.zeros(G.OUT_CH, dtype=torch.float64)
    ch_w = torch.zeros(G.OUT_CH, dtype=torch.float64)
    for b in val_batches:
        y, csp, cv, mask = b["y"], b["cond_sp"], b["cond_vec"], b["mask"]
        B = y.shape[0]
        sigma = torch.exp(torch.randn(B, generator=gen) * P_STD + math.log(1.2)).clamp(N.SMIN, N.SMAX).to(dev)
        z = torch.randn(y.shape, generator=gen).to(dev)
        noisy = y + sigma.view(B, 1, 1, 1) * z
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
            pred = N.denoise_g2(run_net, noisy, sigma, csp, cv).float()
        w_edm = ((sigma ** 2 + 1.0) / (sigma ** 2)).view(B, 1, 1, 1)
        sq = (pred - y).pow(2) * w_edm * mask
        ch_err += sq.sum(dim=(0, 2, 3)).cpu().double()
        ch_w += (w_edm * mask).sum(dim=(0, 2, 3)).cpu().double()
    per_ch = (ch_err / ch_w.clamp(min=1.0)).tolist()
    return {
        "val_mse_total": round(float(np.mean(per_ch)), 5),
        "val_mse_ch": [round(float(v), 5) for v in per_ch],
    }


def run_teacher_arm(
    name: str,
    ds: P.G2ShardDataset,
    train_idx: np.ndarray,
    val_batches_256: list[dict],
    dev: torch.device,
    use_cmuon: bool,
    disp_w: float,
    l4_dilations: tuple[int, ...],
    dilations: tuple[int, ...],
    steps_128: int,
    steps_256: int,
    bs_128: int,
    bs_256: int,
    amp: bool,
    speed: str,
    small_dry: bool,
    t_global_start: float,
    max_minutes: float,
) -> tuple[dict, torch.nn.Module]:
    print(f"\n=== Teacher Arm: {name} ===", flush=True)
    torch.manual_seed(42)
    rng = np.random.default_rng(1234)
    gen = torch.Generator(device="cpu").manual_seed(1234)

    ch = (16, 32, 64, 96, 128) if small_dry else (48, 96, 192, 256, 384)
    blocks = (2, 2, 2, 2, 2) if small_dry else (2, 2, 2, 3, 3)
    td = 64 if small_dry else 192
    net = N.G2UNet(ch=ch, blocks=blocks, td=td, dilations=dilations, l3_attn=True, l4_dilations=l4_dilations).to(dev)
    unc = O.PerChannelUncertainty(G.OUT_CH).to(dev)
    params_m = round(sum(p.numel() for p in net.parameters()) / 1e6, 2)

    opt = O.build_g2_optimizer(net, unc, use_cmuon=use_cmuon, adam_lr=3e-4, muon_lr=1.5e-3)
    ema = O.PowerEma(net, sigma_rel=0.05)

    arm_res = {
        "name": name, "params_m": params_m, "use_cmuon": use_cmuon, "disp_w": disp_w,
        "l4_dilations": list(l4_dilations), "dilations": list(dilations), "stages": {},
    }

    step_total = 0
    for res_hw, n_steps, bs, p_mean in (
        (128, steps_128, bs_128, math.log(1.2) - math.log(2.0)),
        (256, steps_256, bs_256, math.log(1.2)),
    ):
        _reset_vram(dev)
        net, run_net = _setup_speed(net, speed, dev)
        net.train()
        stream = _raw_iter(ds, train_idx, bs, seed=1234 + res_hw, dev=dev)
        # Warmup steps excluded from steady-state ms/step timing (covers torch.compile graph capture)
        warmup = min(5 if (dev.type == "cuda" and speed == "compile") else 1, max(1, n_steps // 5))
        losses, disp_vals, step_times = [], [], []
        t_stage = time.time()
        for s_i in range(n_steps):
            if (time.time() - t_global_start) / 60.0 >= max_minutes:
                print(f"  [TIME CAP] stopping {name}@{res_hw} at {s_i}/{n_steps}", flush=True)
                break
            raw = next(stream)
            batch = P.assemble_g2_batch(raw, dev, crop_sz=res_hw, rng=rng)
            y, csp, cv, mask = batch["y"], batch["cond_sp"], batch["cond_vec"], batch["mask"]

            _sync(dev)
            t0 = time.perf_counter()

            sigma = torch.exp(torch.randn(bs, generator=gen) * P_STD + p_mean).clamp(N.SMIN, N.SMAX).to(dev)
            z = torch.randn(y.shape, generator=gen).to(dev)
            noisy = y + sigma.view(bs, 1, 1, 1) * z

            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
                pred, feats = N.denoise_g2(run_net, noisy, sigma, csp, cv, return_feats=True)
            pred_f = pred.float()
            w_edm = ((sigma ** 2 + 1.0) / (sigma ** 2)).view(bs, 1, 1, 1)
            per_ch = ((pred_f - y).pow(2) * w_edm * mask).sum(dim=(2, 3)) / mask.sum(dim=(2, 3)).clamp(min=1.0)
            uw = unc(sigma)
            loss_edm = (per_ch / torch.exp(uw) + uw).mean()
            loss_disp = O.dispersive_loss(feats[-1]) if disp_w > 0.0 else pred_f.new_zeros(())
            loss = loss_edm + disp_w * loss_disp

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()

            step_total += 1
            ema.update(net, step_total)

            _sync(dev)
            dt_ms = (time.perf_counter() - t0) * 1e3
            if s_i >= warmup:
                step_times.append(dt_ms)
            losses.append(float(loss_edm.detach()))
            disp_vals.append(float(loss_disp.detach()))

        val_stat = _eval_val_edm(ema.net.eval(), val_batches_256, dev, amp) if res_hw == 256 else {}
        ms_med = round(float(np.median(step_times)) if step_times else 0.0, 2)
        st_rec = {
            "steps_done": len(losses), "batch": bs, "ms_per_step_med": ms_med,
            "img_per_s": round(bs / max(ms_med / 1000.0, 1e-6), 1) if ms_med > 0 else 0.0,
            "peak_vram_gb": _peak_vram_gb(dev),
            "loss_start": round(float(np.mean(losses[:min(10, len(losses))])), 4) if losses else None,
            "loss_end": round(float(np.mean(losses[-min(20, len(losses)):])), 4) if losses else None,
            "disp_end": round(float(np.mean(disp_vals[-min(20, len(disp_vals)):])), 4) if disp_vals else None,
            "elapsed_s": round(time.time() - t_stage, 1),
            **val_stat,
        }
        arm_res["stages"][f"res_{res_hw}"] = st_rec
        print(f"  [{name} @{res_hw}] {json.dumps(st_rec)}", flush=True)

    return arm_res, ema.net.eval()


def run_phase_b_sanity(
    teacher_net: torch.nn.Module,
    ds: P.G2ShardDataset,
    train_idx: np.ndarray,
    dev: torch.device,
    ect_steps: int,
    d_warmup: int,
    g_steps: int,
    ttur: int,
    bs: int,
    amp: bool,
    speed: str,
    t_global_start: float,
    max_minutes: float,
) -> dict:
    print("\n=== Phase B Distillation Micro-Bench (ECT + DMD2 + R3GAN + f-distill + 4 Physical Losses) ===", flush=True)
    _reset_vram(dev)
    rng = np.random.default_rng(777)
    gen = torch.Generator(device="cpu").manual_seed(777)

    teacher = copy.deepcopy(teacher_net).to(dev).eval().requires_grad_(False)
    student = copy.deepcopy(teacher_net).to(dev).train().requires_grad_(True)
    target_ema = copy.deepcopy(student).eval().requires_grad_(False)
    anchor_net = copy.deepcopy(student).eval().requires_grad_(False)
    fake_net = copy.deepcopy(teacher_net).to(dev).train().requires_grad_(True)

    # Probe tap channel dims
    with torch.no_grad():
        _, probe_f = N.denoise_g2(
            teacher, torch.zeros(1, G.OUT_CH, 256, 256, device=dev),
            torch.tensor([1.0], device=dev),
            torch.zeros(1, G.COND_SP_CH, 256, 256, device=dev),
            torch.zeros(1, G.COND_DIM, device=dev), return_feats=True,
        )
    tap_ch = [int(f.shape[1]) for f in probe_f]
    disc_head = O.MultiScaleDiscHead(tap_ch, hidden=192 if tap_ch[-1] >= 256 else 48).to(dev)
    dem_disc = O.DemGradDiscHead(hidden=64 if tap_ch[-1] >= 256 else 24).to(dev)
    bce_head = O.FDistillBCEHead(tap_ch[-1], hidden=192 if tap_ch[-1] >= 256 else 48).to(dev)
    unc = O.PerChannelUncertainty(G.OUT_CH).to(dev)

    opt_g = torch.optim.AdamW(list(student.parameters()) + list(unc.parameters()), lr=1e-4, betas=(0.9, 0.99))
    opt_fake = torch.optim.AdamW(fake_net.parameters(), lr=2e-4, betas=(0.9, 0.99))
    opt_disc = torch.optim.AdamW(list(disc_head.parameters()) + list(dem_disc.parameters()) + list(bce_head.parameters()),
                                 lr=2e-4, betas=(0.5, 0.99))

    student, run_s = _setup_speed(student, speed, dev)
    teacher, run_t = _setup_speed(teacher, speed, dev)
    target_ema, run_tgt = _setup_speed(target_ema, speed, dev)
    anchor_net, run_anc = _setup_speed(anchor_net, speed, dev)
    fake_net, run_fake = _setup_speed(fake_net, speed, dev)

    pb_stream = _raw_iter(ds, train_idx, bs, seed=7777, dev=dev)

    def fetch(b_sz: int):
        raw = next(pb_stream)
        return P.assemble_g2_batch(raw, dev, crop_sz=256, rng=rng)

    # 1. ECT warm-start timing
    ect_times, ect_losses = [], []
    ect_warm = min(3 if (dev.type == "cuda" and speed == "compile") else 1, max(1, ect_steps // 4))
    for k in range(ect_steps):
        if (time.time() - t_global_start) / 60.0 >= max_minutes:
            break
        b = fetch(bs)
        y, csp, cv, mask = b["y"], b["cond_sp"], b["cond_vec"], b["mask"]
        _sync(dev)
        t0 = time.perf_counter()
        with torch.no_grad():
            u = torch.rand(bs, generator=gen).to(dev)
            sigma = torch.exp(math.log(0.05) + u * (math.log(N.SMAX) - math.log(0.05)))
            sigma[:max(1, bs // 2)] = N.SMAX
            r_sig = (sigma * 0.85).clamp(min=N.SMIN)
            x_t = y + sigma.view(bs, 1, 1, 1) * torch.randn(y.shape, generator=gen).to(dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
                d1 = N.denoise_g2(run_t, x_t, sigma, csp, cv).float()
                x_r = x_t + (r_sig - sigma).view(bs, 1, 1, 1) * ((x_t - d1) / sigma.view(bs, 1, 1, 1))
                tgt = N.denoise_g2(run_tgt, x_r, r_sig, csp, cv).float()
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
            stu = N.denoise_g2(run_s, x_t, sigma, csp, cv).float()
        diff = stu - tgt
        huber = (torch.sqrt(diff.pow(2) + 0.03 ** 2) - 0.03) * mask
        cm_ch = huber.sum(dim=(2, 3)) / mask.sum(dim=(2, 3)).clamp(min=1.0)
        cm_ch = cm_ch / (sigma - r_sig).clamp(min=1e-3).view(bs, 1) * sigma.clamp(max=10.0).view(bs, 1)
        uw = unc(sigma)
        loss_cm = (cm_ch / torch.exp(uw) + uw).mean()
        opt_g.zero_grad(set_to_none=True)
        loss_cm.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt_g.step()
        with torch.no_grad():
            for pt, ps in zip(target_ema.parameters(), student.parameters()):
                pt.lerp_(ps, 0.02)
        _sync(dev)
        if k >= ect_warm:
            ect_times.append((time.perf_counter() - t0) * 1e3)
        ect_losses.append(float(loss_cm.detach()))

    anchor_net.load_state_dict(student.state_dict())

    def d_step():
        b = fetch(bs)
        y, csp, cv, mask = b["y"], b["cond_sp"], b["cond_vec"], b["mask"]
        for p in fake_net.parameters():
            p.requires_grad_(True)
        for m in (disc_head, dem_disc, bce_head):
            for p in m.parameters():
                p.requires_grad_(True)

        with torch.no_grad():
            z_g = torch.randn(y.shape, generator=gen).to(dev)
            s_max = torch.full((bs,), N.SMAX, device=dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
                x_gen_det = N.denoise_g2(run_s, z_g * N.SMAX, s_max, csp, cv).float()
            u_dm = torch.rand(bs, generator=gen).to(dev)
            s_dm = torch.exp(math.log(0.4) + u_dm * (math.log(25.0) - math.log(0.4)))
            z_dm = torch.randn(y.shape, generator=gen).to(dev)
            x_dm_f = x_gen_det + s_dm.view(bs, 1, 1, 1) * z_dm
            x_dm_r = y + s_dm.view(bs, 1, 1, 1) * z_dm

        # 1) Pure EDM update on fake_net (also captures s_dm fake bottleneck feat for BCE f-distill!)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
            f_pred, f_dm_feats = N.denoise_g2(run_fake, x_dm_f, s_dm, csp, cv, return_feats=True)
        w_f = ((s_dm ** 2 + 1.0) / (s_dm ** 2)).view(bs, 1, 1, 1)
        f_loss = (w_f * ((f_pred.float() - x_gen_det).pow(2)) * mask).mean()
        opt_fake.zero_grad(set_to_none=True)
        f_loss.backward()
        torch.nn.utils.clip_grad_norm_(fake_net.parameters(), 1.0)
        opt_fake.step()

        # 2) Detached discriminators: R3GAN (4-scale s_g in [0.05, 1.5] + decoded DEM grad) + BCE f-distill (s_dm)
        with torch.no_grad():
            u_g = torch.rand(bs, generator=gen).to(dev)
            s_g = torch.exp(math.log(0.05) + u_g * (math.log(1.5) - math.log(0.05)))
            zg = torch.randn(y.shape, generator=gen).to(dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
                _, fr = N.denoise_g2(fake_net, y + s_g.view(bs, 1, 1, 1) * zg, s_g, csp, cv, return_feats=True)
                _, ff = N.denoise_g2(fake_net, x_gen_det + s_g.view(bs, 1, 1, 1) * zg, s_g, csp, cv, return_feats=True)
                _, fr_dm = N.denoise_g2(fake_net, x_dm_r, s_dm, csp, cv, return_feats=True)
            fr = [f.detach().float() for f in fr]
            ff = [f.detach().float() for f in ff]
            fmid_r_dm = fr_dm[-1].detach().float()
            fmid_f_dm = f_dm_feats[-1].detach().float()
            h_gen_det = G.decode_targets_t(x_gen_det, b["pm"], b["ps"], spread_told=b["st"], strength_s=b["s"])
            dg_r = dem_disc.dem_features(b["h"]).detach()
            dg_f = dem_disc.dem_features(h_gen_det).detach()

        l_r3 = O.r3gan_d_loss(disc_head, fr, ff, gamma_r12=0.5, eps_std=0.05)
        l_dem = O.r3gan_d_loss(lambda xs: [dem_disc(xs[0])], [dg_r], [dg_f], gamma_r12=0.5, eps_std=0.05)
        l_bce = bce_head.bce_d_loss(bce_head(fmid_r_dm), bce_head(fmid_f_dm))
        d_tot = l_r3 + 0.5 * l_dem + l_bce
        opt_disc.zero_grad(set_to_none=True)
        d_tot.backward()
        torch.nn.utils.clip_grad_norm_(list(disc_head.parameters()) + list(dem_disc.parameters()) + list(bce_head.parameters()), 1.0)
        opt_disc.step()
        return float(f_loss.detach()), float(d_tot.detach())

    for _ in range(d_warmup):
        if (time.time() - t_global_start) / 60.0 >= max_minutes:
            break
        d_step()

    g_times, dmd_vals, phys_vals = [], [], []
    g_warm = min(2, max(1, g_steps // 4))
    for g_i in range(g_steps):
        if (time.time() - t_global_start) / 60.0 >= max_minutes:
            break
        _sync(dev)
        t0 = time.perf_counter()
        for _ in range(ttur):
            d_step()

        b = fetch(bs)
        y, csp, cv, mask = b["y"], b["cond_sp"], b["cond_vec"], b["mask"]
        for m in (fake_net, disc_head, dem_disc, bce_head):
            for p in m.parameters():
                p.requires_grad_(False)

        z_g = torch.randn(y.shape, generator=gen).to(dev)
        s_max = torch.full((bs,), N.SMAX, device=dev)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
            x_gen = N.denoise_g2(run_s, z_g * N.SMAX, s_max, csp, cv).float()

        # Per-channel DMD2 weighted by decoupled JS f-distill w_JS = sigmoid(+D_bce)
        with torch.no_grad():
            u_dm = torch.rand(bs, generator=gen).to(dev)
            s_dm = torch.exp(math.log(0.4) + u_dm * (math.log(25.0) - math.log(0.4)))
            x_dm = x_gen.detach() + s_dm.view(bs, 1, 1, 1) * torch.randn(y.shape, generator=gen).to(dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
                d_real = N.denoise_g2(run_t, x_dm, s_dm, csp, cv).float()
                d_fake, f_dm = N.denoise_g2(fake_net, x_dm, s_dm, csp, cv, return_feats=True)
                d_fake = d_fake.float()
            w_js = bce_head.js_weight(bce_head(f_dm[-1].float()))
            norm = (x_gen.detach() - d_real).abs().mean(dim=(2, 3), keepdim=True).clamp(min=0.05)
            grad_dm = ((d_fake - d_real) / norm).clamp(-5.0, 5.0)
            dmd_tgt = (x_gen.detach() - grad_dm).detach()
        loss_dmd = 0.5 * (w_js * mask * (x_gen - dmd_tgt).pow(2)).mean()

        # R3GAN generator loss on 4-scale features + decoded DEM grad
        with torch.no_grad():
            u_g = torch.rand(bs, generator=gen).to(dev)
            s_g = torch.exp(math.log(0.05) + u_g * (math.log(1.5) - math.log(0.05)))
            zg = torch.randn(y.shape, generator=gen).to(dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
                _, fr_g = N.denoise_g2(fake_net, y + s_g.view(bs, 1, 1, 1) * zg, s_g, csp, cv, return_feats=True)
            lr_g = [l.detach() for l in disc_head([f.float() for f in fr_g])]
            lr_dem = dem_disc(dem_disc.dem_features(b["h"])).detach()

        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
            _, fg_g = N.denoise_g2(fake_net, x_gen + s_g.view(bs, 1, 1, 1) * zg, s_g, csp, cv, return_feats=True)
        lf_g = disc_head([f.float() for f in fg_g])
        h_gen = G.decode_targets_t(x_gen, b["pm"], b["ps"], spread_told=b["st"], strength_s=b["s"])
        lf_dem = dem_disc(dem_disc.dem_features(h_gen))
        loss_gan = O.r3gan_g_loss(lr_g, lf_g) + 0.5 * O.r3gan_g_loss([lr_dem], [lf_dem])

        # Anchor + 4 differentiable physical regularizers
        with torch.no_grad():
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
                x_anc = N.denoise_g2(run_anc, z_g * N.SMAX, s_max, csp, cv).float()
        loss_anc = (torch.sqrt((x_gen - x_anc).pow(2) + 0.03 ** 2) - 0.03).mean()

        l_sp = O.spread_consistency_loss(h_gen, b["ps"], b["sea"])
        l_spec = O.spectral_6band_loss(h_gen, b["h"], b["sea"])
        l_sink = O.soft_sink_match_loss(h_gen, b["h"], b["sea"])
        l_ov = h_gen.new_zeros(())
        if g_i % 4 == 0:
            # Stop-grad overlap shift-consistency on a 24-px shifted crop sharing world noise
            # (cuts extra student activation memory 50%+ vs backpropping both crops simultaneously)
            dy_s, dx_s = 24, 24
            csp_s = b["csp_pad"][:, :, 32 + dy_s:32 + dy_s + 256, 32 + dx_s:32 + dx_s + 256]
            z_pad = torch.randn((bs, G.OUT_CH, G.PAD_WIN, G.PAD_WIN), generator=gen).to(dev)
            za = z_pad[:, :, 32:32 + 256, 32:32 + 256]
            zb = z_pad[:, :, 32 + dy_s:32 + dy_s + 256, 32 + dx_s:32 + dx_s + 256]
            with torch.no_grad():
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
                    xa = N.denoise_g2(run_s, za * N.SMAX, s_max, b["csp_pad"][:, :, 32:288, 32:288], cv).float()
                ha = G.decode_targets_t(xa, b["pm_pad"][:, 32:288, 32:288], b["ps_pad"][:, 32:288, 32:288], spread_told=b["st"], strength_s=b["s"]).detach()
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
                xb = N.denoise_g2(run_s, zb * N.SMAX, s_max, csp_s, cv).float()
            hb = G.decode_targets_t(xb, b["pm_pad"][:, 32 + dy_s:288 + dy_s, 32 + dx_s:288 + dx_s],
                                    b["ps_pad"][:, 32 + dy_s:288 + dy_s, 32 + dx_s:288 + dx_s], spread_told=b["st"], strength_s=b["s"])
            l_ov = O.overlap_consistency_loss(ha, hb, dy_s, dx_s) / 50.0

        loss_phys = 0.08 * l_sp + 0.08 * l_spec + 0.04 * l_sink + 0.05 * l_ov
        loss_g = loss_dmd + 0.02 * loss_gan + 0.05 * loss_anc + loss_phys
        assert torch.isfinite(loss_g), f"Non-finite Phase B G-loss: {loss_g}"

        opt_g.zero_grad(set_to_none=True)
        loss_g.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt_g.step()

        _sync(dev)
        if g_i >= g_warm:
            g_times.append((time.perf_counter() - t0) * 1e3)
        dmd_vals.append(float(loss_dmd.detach()))
        phys_vals.append(float(loss_phys.detach()))

    res = {
        "batch": bs, "ttur": ttur, "tap_ch": tap_ch,
        "ect_steps": len(ect_losses),
        "ect_ms_per_step_med": round(float(np.median(ect_times)) if ect_times else 0.0, 2),
        "g_steps": len(dmd_vals),
        "dmd_ms_per_gstep_med": round(float(np.median(g_times)) if g_times else 0.0, 2),
        "peak_vram_gb": _peak_vram_gb(dev),
        "ect_loss_end": round(float(ect_losses[-1]), 4) if ect_losses else None,
        "dmd_loss_end": round(float(dmd_vals[-1]), 4) if dmd_vals else None,
        "phys_loss_end": round(float(phys_vals[-1]), 4) if phys_vals else None,
        "all_finite": True,
    }
    print("  [Phase B]", json.dumps(res), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--speed", default="compile", choices=("eager", "compile"))
    ap.add_argument("--dry-run", action="store_true", help="Fast 2-step Mac sanity run with small U-Net")
    ap.add_argument("--max-minutes", type=float, default=13.5)
    a = ap.parse_args()

    t_global = time.time()
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    gpu_name = torch.cuda.get_device_name(0) if dev.type == "cuda" else str(dev)
    print(f"Check #5 bench | dev={dev} ({gpu_name}) | amp={a.amp} | speed={a.speed} | dry={a.dry_run}", flush=True)

    ds = P.G2ShardDataset(a.pack)
    n_val = min(32, max(8, ds.n // 8))
    train_idx = np.arange(0, ds.n - n_val)
    val_idx = np.arange(ds.n - n_val, ds.n)

    # Fixed 256x256 validation batches (identical across Arms A, B, C)
    rng_v = np.random.default_rng(555)
    vb_sz = 4 if a.dry_run else 16
    val_batches = []
    for k0 in range(0, len(val_idx), vb_sz):
        raw_v = ds.make_cpu_raw(val_idx[k0:k0 + vb_sz], rng_v, clean_only=False)
        val_batches.append(P.assemble_g2_batch(raw_v, dev, crop_sz=256, center_crop=True))

    vram_gb = (torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)) if dev.type == "cuda" else 0.0
    if a.dry_run:
        s128, s256, c128, c256 = 2, 2, 2, 2
        bs128, bs256, bs_pb = 4, 4, 2
        ect_s, dw_s, g_s, ttur = 2, 2, 2, 2
    elif vram_gb >= 36.0:
        s128, s256, c128, c256 = 250, 250, 100, 150
        bs128, bs256, bs_pb = 64, 32, 16
        ect_s, dw_s, g_s, ttur = 60, 20, 20, 5
    else:
        # 24 GB GPU (e.g. L4): half batch sizes to keep plenty of VRAM headroom during Phase B
        s128, s256, c128, c256 = 200, 200, 80, 100
        bs128, bs256, bs_pb = 32, 16, 8
        ect_s, dw_s, g_s, ttur = 40, 15, 15, 5
    print(f"Schedule | vram={vram_gb:.1f}GB | bs=({bs128},{bs256},{bs_pb}) | steps=({s128},{s256})", flush=True)

    arm_a, _ = run_teacher_arm(
        "ArmA_AdamW_L4d1", ds, train_idx, val_batches, dev,
        use_cmuon=False, disp_w=0.0, l4_dilations=(1,), dilations=(2,),
        steps_128=s128, steps_256=s256, bs_128=bs128, bs_256=bs256,
        amp=a.amp, speed=a.speed, small_dry=a.dry_run, t_global_start=t_global, max_minutes=a.max_minutes,
    )
    arm_b, net_b = run_teacher_arm(
        "ArmB_CMuon_Disp_L4d1", ds, train_idx, val_batches, dev,
        use_cmuon=True, disp_w=0.25, l4_dilations=(1,), dilations=(2,),
        steps_128=s128, steps_256=s256, bs_128=bs128, bs_256=bs256,
        amp=a.amp, speed=a.speed, small_dry=a.dry_run, t_global_start=t_global, max_minutes=a.max_minutes,
    )
    arm_c, _ = run_teacher_arm(
        "ArmC_CMuon_Disp_L4d12", ds, train_idx, val_batches, dev,
        use_cmuon=True, disp_w=0.25, l4_dilations=(1, 2), dilations=(2, 3),
        steps_128=c128, steps_256=c256, bs_128=bs128, bs_256=bs256,
        amp=a.amp, speed=a.speed, small_dry=a.dry_run, t_global_start=t_global, max_minutes=a.max_minutes,
    )
    phase_b = run_phase_b_sanity(
        net_b, ds, train_idx, dev,
        ect_steps=ect_s, d_warmup=dw_s, g_steps=g_s, ttur=ttur, bs=bs_pb,
        amp=a.amp, speed=a.speed, t_global_start=t_global, max_minutes=a.max_minutes,
    )

    # Project full Stage G hours & Colab units on this GPU for equal sample budget:
    # Teacher: 3.2M samples @ 128 + 1.92M samples @ 256; Distill: 48k ECT samples + 48k DMD G-samples (5:1 TTUR)
    ms128 = arm_b["stages"]["res_128"]["ms_per_step_med"]
    ms256 = arm_b["stages"]["res_256"]["ms_per_step_med"]
    ms_ect = phase_b["ect_ms_per_step_med"]
    ms_g = phase_b["dmd_ms_per_gstep_med"]
    u_hr = 1.95 if "L4" in gpu_name else (10.0 if "H100" in gpu_name else 6.8)
    t_steps_128 = 3_200_000 / max(bs128, 1)
    t_steps_256 = 1_920_000 / max(bs256, 1)
    d_steps_ect = 48_000 / max(bs_pb, 1)
    d_steps_g = 48_000 / max(bs_pb, 1)
    t_hrs = (t_steps_128 * ms128 + t_steps_256 * ms256) / 3.6e6
    d_hrs = (d_steps_ect * ms_ect + d_steps_g * ms_g) / 3.6e6
    proj = {
        "gpu_units_per_hr": u_hr,
        "teacher_3p2M128_1p92M256_hrs": round(t_hrs, 2),
        "teacher_units_est": round(t_hrs * u_hr, 1),
        "distill_48kECT_48kDMD_hrs": round(d_hrs, 2),
        "distill_units_est": round(d_hrs * u_hr, 1),
        "total_gpu_units_est": round((t_hrs + d_hrs) * u_hr, 1),
    }

    report = {
        "gpu": gpu_name,
        "torch": torch.__version__,
        "dry_run": a.dry_run,
        "total_elapsed_s": round(time.time() - t_global, 1),
        "arm_a": arm_a,
        "arm_b": arm_b,
        "arm_c": arm_c,
        "phase_b": phase_b,
        "projections": proj,
    }
    out_f = out_dir / "check5_a100_bench.json"
    out_f.write_text(json.dumps(report, indent=1) + "\n")
    print("\nDONE Check #5:", json.dumps(proj), f"-> {out_f}", flush=True)


if __name__ == "__main__":
    main()
