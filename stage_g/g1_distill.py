#!/usr/bin/env python3
"""Stage G1 (7.68 km / buyer sketch -> 960 m) 1-step distillation (Phase A Heun ECT + Phase B DMD2 + R3GAN + DemGrad).

Exact battle-tested mirror of `g2_distill.py` adapted for Stage G1's compact 18.04M LevelG2UNet (`SPATIAL_IN=9`):
  - Phase A (2,500 steps): 2nd-order Heun teacher trajectory ECT initialization to true 1-step student.
  - Phase B (1,500 g-steps, 5:1 TTUR): DMD2 f-distill + GroupNorm multi-scale R3GAN + 2-scale log DemGrad
    + 6-band spectral & Nyquist sharpness + overlap shift consistency + EMA ECT anchor tether.
  - Regular Drive checkpoints (`ect_done.pt`, `ckpt_distill.pt`, `student_ema.pt`, `best.pt`) every 500 steps.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import geometry as G  # noqa: E402
import g1_geometry as G1  # noqa: E402
import g1_net as N1  # noqa: E402
import g1_pack as P1  # noqa: E402
import g1_train as T1  # noqa: E402
import g2_distill as D2  # noqa: E402
import g2_net as N  # noqa: E402
import g2_optim as O  # noqa: E402
import g2_train as T2  # noqa: E402
import hf_sync as HFS  # noqa: E402


def _eval_g1_student(student_net: nn.Module, dev: torch.device, fixture_path: Path, scale_meta: dict,
                     student_steps: int, amp: bool, sheet_path: Path, sigma_mid: float = N.SIGMA_MID_2STEP,
                     grounds_path: Path | None = None) -> dict:
    import exam960 as EX1
    rep, vis, bvis = EX1.evaluate_g1(
        student_net.eval(), dev, fixture_path, scale_meta,
        steps=student_steps, sigma_mid=sigma_mid, guide=1.0, amp=False, sheet_path=sheet_path, split="val",
    )
    if grounds_path is not None:
        arrs = {f"w_{k}": np.asarray(v, dtype=np.float32) for k, v in vis.items()}
        arrs.update({f"b_{k}": np.asarray(v, dtype=np.float32) for k, v in bvis.items()})
        np.savez_compressed(grounds_path, **arrs)
    return rep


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

    teacher, info = N1.load_g1_from_ckpt(Path(args.teacher_ckpt), dev)
    meta = dict(info["meta"])
    v2_ch = (int(meta.get("spatial_in", G1.SPATIAL_IN)) == G1.V2_SPATIAL_IN)
    cond_sp_ch = G1.V2_COND_SP_CH if v2_ch else G1.COND_SP_CH
    scale_meta = N1.extract_scale_meta(meta)
    if args.student_steps >= 2 and float(args.sigma_mid) < 0.35:
        raise ValueError(f"--sigma-mid must be >= 0.35 for Split-FP32 parity (got {args.sigma_mid})")
    meta["student_steps"] = int(args.student_steps)
    meta["sigma_mid"] = float(args.sigma_mid)
    teacher.eval().requires_grad_(False)

    ds = P1.G1ShardDataset(Path(args.pack), v2_channels=v2_ch)
    n_val = min(64, max(8, ds.n // 50)) if not args.dry_run else min(8, ds.n // 4)
    val_idx = set(np.linspace(0, max(0, ds.n - 1), n_val, dtype=int).tolist())
    train_idx = np.array([i for i in range(ds.n) if i not in val_idx], dtype=np.int64)
    workers = args.workers if args.workers >= 0 else (0 if sys.platform == "darwin" else max(4, min(12, (os.cpu_count() or 8) - 2)))
    ds.ensure_sharp_area_cache(workers=(max(1, min(os.cpu_count() or 4, 48)) if not args.dry_run else 1))
    guide_net = None
    if args.guide_ckpt and args.teacher_guide > 1.0:
        if not Path(args.guide_ckpt).is_file():
            raise FileNotFoundError(f"--guide-ckpt not found: {args.guide_ckpt}")
        guide_net, _ = N1.load_g1_from_ckpt(Path(args.guide_ckpt), dev)
        guide_net.eval().requires_grad_(False)

    student = N1.build_g1_net(meta).to(dev)
    student.load_state_dict(teacher.state_dict())
    student_ema = copy.deepcopy(student).eval().requires_grad_(False)
    target_ema = copy.deepcopy(student).eval().requires_grad_(False)
    anchor_net = copy.deepcopy(student).eval().requires_grad_(False)
    fake_net = N1.build_g1_net(meta).to(dev)
    fake_net.load_state_dict(teacher.state_dict())
    unc = O.PerChannelUncertainty(G1.OUT_CH).to(dev)

    with torch.no_grad():
        _, tap_sample = N.denoise_g2(
            teacher,
            torch.zeros((1, G1.OUT_CH, 128, 128), device=dev),
            torch.ones((1,), device=dev),
            torch.zeros((1, cond_sp_ch, 128, 128), device=dev),
            torch.zeros((1, G1.COND_DIM), device=dev),
            return_feats=True,
        )
    tap_ch = [int(f.shape[1]) for f in tap_sample]
    disc_head = O.MultiScaleDiscHead(tap_ch, hidden=160 if not args.dry_run else 32).to(dev)
    dem_disc = O.DemGradDiscHead(hidden=64 if not args.dry_run else 16).to(dev)
    bce_head = O.FDistillBCEHead(tap_ch[-1], hidden=160 if not args.dry_run else 32).to(dev)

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
        print(f"Resumed G1 distill: ect={ect_done}/{args.ect_steps} d_warm={d_warm_done}/{args.d_warmup} g={g_done}/{args.g_steps} best={best_score}", flush=True)
    elif args.init_ect and Path(args.init_ect).is_file():
        ec = torch.load(Path(args.init_ect), map_location="cpu", weights_only=False)
        sd_e = ec["ema"] if isinstance(ec, dict) and "ema" in ec else ec
        student.load_state_dict(sd_e)
        student_ema.load_state_dict(sd_e)
        target_ema.load_state_dict(sd_e)
        anchor_net.load_state_dict(sd_e)
        ect_done = int(args.ect_steps)
        T2._atomic_save({"ema": student_ema.state_dict(), "ect_done": ect_done, "meta": meta}, ect_path)
        print(f"Initialized G1 Phase B cleanly from ECT checkpoint {args.init_ect} (ect={ect_done}, fresh Phase B d_warm=0, g=0)", flush=True)

    run_s = torch.compile(student) if (dev.type == "cuda" and args.speed == "compile") else student
    run_t = torch.compile(teacher) if (dev.type == "cuda" and args.speed == "compile") else teacher
    run_guide = torch.compile(guide_net) if (guide_net is not None and dev.type == "cuda" and args.speed == "compile") else guide_net
    run_tgt = torch.compile(target_ema) if (dev.type == "cuda" and args.speed == "compile") else target_ema
    run_anc = torch.compile(anchor_net) if (dev.type == "cuda" and args.speed == "compile") else anchor_net
    run_fake = torch.compile(fake_net) if (dev.type == "cuda" and args.speed == "compile") else fake_net

    drop_distill = {**P1.DEFAULT_G1_DROP, "all": 0.0}
    print(json.dumps({
        "stage": "g1_distill", "device": str(dev), "student_steps": args.student_steps,
        "tap_ch": tap_ch, "ect_steps": args.ect_steps, "d_warmup": args.d_warmup, "g_steps": args.g_steps,
        "ttur": args.ttur, "teacher_guide": args.teacher_guide, "has_guide_net": guide_net is not None,
        "w_gan": args.w_gan, "w_anc": args.w_anc, "sketch_prob": args.sketch_prob,
    }), flush=True)

    sync_files = ("ckpt_distill.pt", "ect_done.pt", "student_ema.pt", "best.pt", "distill.jsonl", "eval_distill.jsonl")

    def save_ckpt(wait_sync: bool = False):
        T2._atomic_save({
            "student": student.state_dict(), "student_ema": student_ema.state_dict(),
            "target_ema": target_ema.state_dict(), "anchor_net": anchor_net.state_dict(),
            "fake_net": fake_net.state_dict(), "disc_head": disc_head.state_dict(),
            "dem_disc": dem_disc.state_dict(), "bce_head": bce_head.state_dict(),
            "unc": unc.state_dict(), "opt_ect": opt_ect.state_dict(), "opt_g": opt_g.state_dict(),
            "opt_fake": opt_fake.state_dict(), "opt_disc": opt_disc.state_dict(),
            "ect_done": ect_done, "d_warm_done": d_warm_done, "g_done": g_done,
            "best_score": best_score, "meta": meta,
        }, ckpt_path)
        T2._atomic_save({"ema": student_ema.state_dict(), "ect_done": ect_done, "g_done": g_done, "meta": meta}, out_dir / "student_ema.pt")
        T2.sync_async(out_dir, sync_dir, sync_files, wait=wait_sync)

    stop_for_time = False

    # ==== PHASE A: 2nd-Order Heun ECT Warm-Start ====
    if ect_done < args.ect_steps:
        print(f"\n=== G1 Phase A (Heun ECT): {ect_done} -> {args.ect_steps} (bs={args.bs_ect}) ===", flush=True)
        gen = torch.Generator(device="cpu").manual_seed(args.seed + 202 + ect_done)
        stream = T1._make_g1_raw_stream(ds, train_idx, args.bs_ect, seed=args.seed + 303 + ect_done,
                                        workers=workers, family_share=0.65, sketch_prob=args.sketch_prob)
        losses = []
        nan_streak = 0
        while ect_done < args.ect_steps:
            if args.max_minutes > 0 and (time.time() - t_global) / 60.0 >= args.max_minutes:
                stop_for_time = True
                break
            t0 = time.perf_counter()
            b = P1.assemble_g1_batch(next(stream), dev, scale_meta=scale_meta, drop=drop_distill, amount_noise=0.12, gen=gen, v2_channels=v2_ch)
            y, csp, cv, mask = b["y"], b["cond_sp"], b["cond_vec"], b["mask"]
            bs = y.shape[0]
            prog = min(1.0, float(ect_done) / float(max(args.ect_steps, 1)))
            ratio = 1.0 - 0.25 * (0.20 ** prog)
            with torch.no_grad():
                n_lo = max(1, bs // 8)
                sigma, nf_ect = D2.sample_distill_sigma_g(bs, 0.05, N.SMAX, dev, gen, n_fp32=n_lo, split_cut=0.35)
                n_max = max(1, (bs - nf_ect) // 2)
                sigma[nf_ect:nf_ect + n_max] = N.SMAX
                if args.student_steps >= 2 and (bs - nf_ect - n_max) >= 1:
                    n_mid = max(1, (bs - nf_ect) // 4)
                    sigma[nf_ect + n_max:min(bs, nf_ect + n_max + n_mid)] = float(args.sigma_mid)
                r_sig = (sigma * ratio).clamp(min=N.SMIN)
                x_t = y + sigma.view(bs, 1, 1, 1) * torch.randn(y.shape, generator=gen).to(dev)
                d1 = D2._teacher_denoise(run_t, run_guide, x_t, sigma, csp, cv, args.teacher_guide, args.teacher_apg_eta, args.amp, dev, n_fp32=nf_ect)
                v1 = (x_t - d1) / sigma.view(bs, 1, 1, 1)
                x_eu = x_t + (r_sig - sigma).view(bs, 1, 1, 1) * v1
                d2 = D2._teacher_denoise(run_t, run_guide, x_eu, r_sig, csp, cv, args.teacher_guide, args.teacher_apg_eta, args.amp, dev, n_fp32=nf_ect)
                v2 = (x_eu - d2) / r_sig.view(bs, 1, 1, 1)
                x_r = x_t + 0.5 * (r_sig - sigma).view(bs, 1, 1, 1) * (v1 + v2)
                tgt = D2.denoise_g2_split_fp32(run_tgt, x_r, r_sig, csp, cv, amp=args.amp, n_fp32=nf_ect).float()

            stu = D2.denoise_g2_split_fp32(run_s, x_t, sigma, csp, cv, amp=args.amp, n_fp32=nf_ect).float()
            diff = stu - tgt
            huber = (torch.sqrt(diff.pow(2) + 0.03 ** 2) - 0.03) * mask
            cm = huber.sum(dim=(2, 3)) / mask.sum(dim=(2, 3)).clamp(min=1.0)
            cm = cm / (sigma - r_sig).clamp(min=1e-3).view(bs, 1) * sigma.clamp(max=10.0).view(bs, 1)
            uw = unc(sigma)
            loss_cm = (cm / torch.exp(uw) + uw).mean()
            if not torch.isfinite(loss_cm):
                nan_streak += 1
                if nan_streak >= 20:
                    raise RuntimeError(f"g1_distill Phase A aborted after {nan_streak} consecutive non-finite losses")
                continue

            opt_ect.zero_grad(set_to_none=True)
            loss_cm.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(list(student.parameters()) + list(unc.parameters()), 1.0))
            if not math.isfinite(gn):
                opt_ect.zero_grad(set_to_none=True)
                nan_streak += 1
                if nan_streak >= 20:
                    raise RuntimeError(f"g1_distill Phase A aborted after {nan_streak} consecutive non-finite grad norms")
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
                rec = {"phase": "ect", "step": ect_done, "ratio": round(ratio, 3),
                       "loss_cm": round(float(np.mean(losses)), 4),
                       "ms_step": round((time.perf_counter() - t0) * 1e3, 1),
                       "elapsed_min": round((time.time() - t_global) / 60.0, 2)}
                with open(out_dir / "distill.jsonl", "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(json.dumps(rec), flush=True)
                losses.clear()
            if args.save_every > 0 and ect_done % args.save_every == 0:
                save_ckpt(wait_sync=False)

        if not stop_for_time and ect_done >= args.ect_steps:
            student.load_state_dict(student_ema.state_dict())
            anchor_net.load_state_dict(student_ema.state_dict())
            T2._atomic_save({"ema": student_ema.state_dict(), "ect_step": ect_done, "meta": meta}, ect_path)
            if fixture_path is not None and fixture_path.is_file():
                ev = _eval_g1_student(student_ema, dev, fixture_path, scale_meta, args.student_steps, False, out_dir / "eval_ect.jpg", sigma_mid=args.sigma_mid)
                with open(out_dir / "eval_distill.jsonl", "a") as f:
                    f.write(json.dumps({"phase": "ect", "step": ect_done, **ev}) + "\n")
                print(f"[G1 EVAL ECT] {json.dumps(ev)}", flush=True)
                if ev["score"] < best_score:
                    best_score = ev["score"]
                    T2._atomic_save({"ema": student_ema.state_dict(), "phase": "ect", "score": best_score, "meta": meta}, out_dir / "best.pt")
                if sync_dir:
                    T2.sync_async(out_dir, sync_dir, ("eval_ect.jpg",), wait=False)
            save_ckpt(wait_sync=True)

    if stop_for_time:
        save_ckpt(wait_sync=True)
        return

    if ect_path.is_file() and g_done == 0 and d_warm_done == 0:
        anchor_net.load_state_dict(torch.load(ect_path, map_location="cpu", weights_only=False)["ema"])

    # ==== PHASE B: 5:1 TTUR DMD2 + GroupNorm R3GAN + 2-scale log DemGrad ====
    print(f"\n=== G1 Phase B (5:1 TTUR, {args.student_steps}-step): d_warm={d_warm_done}/{args.d_warmup}, g={g_done}/{args.g_steps} (bs={args.bs_b}) ===", flush=True)
    gen_b = torch.Generator(device="cpu").manual_seed(args.seed + 809 + g_done)
    stream_b = T1._make_g1_raw_stream(ds, train_idx, args.bs_b, seed=args.seed + 907 + g_done,
                                      workers=workers, family_share=0.55, sketch_prob=args.sketch_prob)

    d_nan_streak = 0

    def _d_step(use_step2: bool = True) -> dict[str, float]:
        nonlocal d_nan_streak
        b = P1.assemble_g1_batch(next(stream_b), dev, scale_meta=scale_meta, drop=drop_distill, amount_noise=0.12, gen=gen_b, v2_channels=v2_ch)
        y, csp, cv, mask = b["y"], b["cond_sp"], b["cond_vec"], b["mask"]
        bs = y.shape[0]
        for m in (fake_net, disc_head, dem_disc, bce_head):
            for p in m.parameters():
                p.requires_grad_(True)

        with torch.no_grad():
            x_gen_det, _, _ = D2._sample_student_train(
                run_s, y.shape, csp, cv, gen_b, dev, args.amp,
                student_steps=(2 if (args.student_steps >= 2 and use_step2) else 1), sigma_mid=args.sigma_mid, detach_first=True,
            )
            s_dm, nf_dm = D2.sample_distill_sigma_g(bs, 0.10, 25.0, dev, gen_b, split_cut=0.25)
            z_dm = torch.randn(y.shape, generator=gen_b).to(dev)
            x_dm_f = x_gen_det + s_dm.view(bs, 1, 1, 1) * z_dm
            x_dm_r = y + s_dm.view(bs, 1, 1, 1) * z_dm

        f_pred, f_dm_feats = D2.denoise_g2_split_fp32(run_fake, x_dm_f, s_dm, csp, cv, amp=args.amp, return_feats=True, n_fp32=nf_dm)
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
            u_g = torch.rand(bs, generator=gen_b).to(dev)
            s_g = torch.exp(math.log(0.05) + u_g * (math.log(1.5) - math.log(0.05)))
            zg = torch.randn(y.shape, generator=gen_b).to(dev)
            _, fr = D2.denoise_g2_split_fp32(fake_net, y + s_g.view(bs, 1, 1, 1) * zg, s_g, csp, cv, amp=args.amp, return_feats=True)
            _, ff = D2.denoise_g2_split_fp32(fake_net, x_gen_det + s_g.view(bs, 1, 1, 1) * zg, s_g, csp, cv, amp=args.amp, return_feats=True)
            _, fr_dm = D2.denoise_g2_split_fp32(run_fake, x_dm_r, s_dm, csp, cv, amp=args.amp, return_feats=True, n_fp32=nf_dm)
            fr = [f.detach().float() for f in fr]
            ff = [f.detach().float() for f in ff]
            fmid_r_dm = fr_dm[-1].detach().float()
            fmid_f_dm = f_dm_feats[-1].detach().float()
            h_gen_det = G1.decode_target_t(x_gen_det, b["sk"], b["sc"], scale_meta)
            dg_r = dem_disc.dem_features(b["h"], b["sea"], ref_m=float(args.dem_ref_m)).detach()
            dg_f = dem_disc.dem_features(h_gen_det, b["sea"], ref_m=float(args.dem_ref_m)).detach()

        l_r3 = O.r3gan_d_loss(disc_head, fr, ff, gamma_r12=0.5, eps_std=0.05)
        l_dem = O.r3gan_d_loss(lambda xs: dem_disc(xs[0]), [dg_r], [dg_f], gamma_r12=0.5, eps_std=0.05)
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
            raise RuntimeError(f"g1_distill Phase B D-step aborted after {d_nan_streak} consecutive non-finite steps")
        return {"f_loss": float(f_loss.detach()), "d_r3": float(l_r3.detach()), "d_dem": float(l_dem.detach()), "d_bce": float(l_bce.detach())}

    while d_warm_done < args.d_warmup:
        if args.max_minutes > 0 and (time.time() - t_global) / 60.0 >= args.max_minutes:
            save_ckpt(wait_sync=True)
            return
        ds_m = _d_step(use_step2=(args.student_steps >= 2))
        d_warm_done += 1
        if d_warm_done % 25 == 0 or d_warm_done == args.d_warmup:
            print(json.dumps({"phase": "d_warm", "step": d_warm_done, **{k: round(v, 4) for k, v in ds_m.items()}}), flush=True)

    hist: dict[str, list[float]] = {k: [] for k in ("dmd", "gan", "anc", "spec", "nyq", "crest", "flat", "oc", "sink", "ov", "f_loss", "d_r3", "d_dem", "d_bce", "ms")}
    nan_streak_b = 0
    while g_done < args.g_steps:
        if args.max_minutes > 0 and (time.time() - t_global) / 60.0 >= args.max_minutes:
            save_ckpt(wait_sync=True)
            return
        t0 = time.perf_counter()
        use_step2 = (args.student_steps >= 2)
        last_d = {}
        for _ in range(args.ttur):
            last_d = _d_step(use_step2=use_step2)

        b = P1.assemble_g1_batch(next(stream_b), dev, scale_meta=scale_meta, drop=drop_distill, amount_noise=0.12, gen=gen_b, v2_channels=v2_ch)
        y, csp, cv, mask = b["y"], b["cond_sp"], b["cond_vec"], b["mask"]
        bs = y.shape[0]
        for m in (fake_net, disc_head, dem_disc, bce_head):
            for p in m.parameters():
                p.requires_grad_(False)

        s_max = torch.full((bs,), N.SMAX, device=dev)
        x_gen, x_in_anc, sig_anc = D2._sample_student_train(
            run_s, y.shape, csp, cv, gen_b, dev, args.amp,
            student_steps=(2 if use_step2 else 1), sigma_mid=args.sigma_mid, detach_first=args.detach_first,
        )

        with torch.no_grad():
            s_dm, nf_dm = D2.sample_distill_sigma_g(bs, 0.10, 25.0, dev, gen_b, split_cut=0.25)
            x_dm = x_gen.detach() + s_dm.view(bs, 1, 1, 1) * torch.randn(y.shape, generator=gen_b).to(dev)
            d_real = D2._teacher_denoise(run_t, run_guide, x_dm, s_dm, csp, cv, args.teacher_guide, args.teacher_apg_eta, args.amp, dev, n_fp32=nf_dm)
            d_fake, f_dm = D2.denoise_g2_split_fp32(run_fake, x_dm, s_dm, csp, cv, amp=args.amp, return_feats=True, n_fp32=nf_dm)
            d_fake = d_fake.float()
            w_js = bce_head.js_weight(bce_head(f_dm[-1].float()))
            norm = (x_gen.detach() - d_real).abs().mean(dim=(2, 3), keepdim=True).clamp(min=0.05)
            grad_dm = ((d_fake - d_real) / norm).clamp(-5.0, 5.0)
            dmd_tgt = (x_gen.detach() - grad_dm).detach()
        loss_dmd = 0.5 * (w_js * mask * (x_gen - dmd_tgt).pow(2)).sum() / mask.sum().clamp(min=1.0)

        with torch.no_grad():
            u_g = torch.rand(bs, generator=gen_b).to(dev)
            s_g = torch.exp(math.log(0.05) + u_g * (math.log(1.5) - math.log(0.05)))
            zg = torch.randn(y.shape, generator=gen_b).to(dev)
            _, fr_g = D2.denoise_g2_split_fp32(fake_net, y + s_g.view(bs, 1, 1, 1) * zg, s_g, csp, cv, amp=args.amp, return_feats=True)
            lr_g = [l.detach() for l in disc_head([f.float() for f in fr_g])]
            lr_dem = [l.detach() for l in dem_disc(dem_disc.dem_features(b["h"], b["sea"], ref_m=float(args.dem_ref_m)))]

        _, fg_g = D2.denoise_g2_split_fp32(fake_net, x_gen + s_g.view(bs, 1, 1, 1) * zg, s_g, csp, cv, amp=args.amp, return_feats=True)
        lf_g = disc_head([f.float() for f in fg_g])
        h_gen = G1.decode_target_t(x_gen, b["sk"], b["sc"], scale_meta)
        lf_dem = dem_disc(dem_disc.dem_features(h_gen, b["sea"], ref_m=float(args.dem_ref_m)))
        loss_gan = O.r3gan_g_loss(lr_g, lf_g) + float(args.w_dem_rel) * O.r3gan_g_loss(lr_dem, lf_dem)

        with torch.no_grad():
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=args.amp and dev.type == "cuda"):
                x_anc = N.denoise_g2(run_anc, x_in_anc, sig_anc, csp, cv).float()
        loss_anc = ((torch.sqrt((x_gen - x_anc).pow(2) + 0.03 ** 2) - 0.03) * mask).sum() / mask.sum().clamp(min=1.0)

        l_spec = O.spectral_6band_loss(h_gen, b["h"], b["sea"], eps=0.10, deficit_mult=1.0)
        l_nyq = O.nyquist_sharpness_loss(h_gen, b["h"], b["sea"], eps=0.10, deficit_mult=1.0)
        l_crest = O.crest_sharpness_loss(h_gen, b["h"], b["sea"], eps=0.10, deficit_mult=1.0) if args.w_crest > 0.0 else h_gen.new_zeros(())
        l_lake = O.lake_flatness_loss(h_gen, b["lake"], b["lake_told"]) if v2_ch else h_gen.new_zeros(())
        l_sink = O.minpool_soft_sink_loss(h_gen, b["h"], b["sc"], b["sea"], b["is_karst"])

        # Smooth macro-slope (<2 deg on sigma=3 smoothed h_true) flat-basin quietness + bathymetry-safe flat-sea guard
        h_true = b["h"]
        l_flat = h_gen.new_zeros(())
        if args.w_flat > 0.0:
            with torch.no_grad():
                h_sm = G.gauss_t(h_true, 3.0)
                gy_t = h_sm[:, 2:, 1:-1] - h_sm[:, :-2, 1:-1]
                gx_t = h_sm[:, 1:-1, 2:] - h_sm[:, 1:-1, :-2]
                sl_t = 0.5 * torch.hypot(gx_t, gy_t)
                lap_t_raw = (h_true[:, :-2, 1:-1] + h_true[:, 2:, 1:-1] + h_true[:, 1:-1, :-2] + h_true[:, 1:-1, 2:] - 4.0 * h_true[:, 1:-1, 1:-1]).abs()
                land_in = (b["sea"][:, 1:-1, 1:-1] < 0.25).float()
                flat_m = (sl_t < (G1.DX * math.tan(math.radians(2.0)))).float() * (lap_t_raw < 15.0).float() * land_in
                f_cnt = flat_m.sum(dim=(1, 2))
                has_f = (f_cnt >= 16.0).float()
            if float(has_f.sum()) > 0.0:
                lap_p = (h_gen[:, :-2, 1:-1] + h_gen[:, 2:, 1:-1] + h_gen[:, 1:-1, :-2] + h_gen[:, 1:-1, 2:] - 4.0 * h_gen[:, 1:-1, 1:-1]).abs()
                f_den = torch.nn.functional.avg_pool2d(flat_m[:, None], 7, stride=1, padding=3)[:, 0].clamp(min=1e-4)
                lp7 = (torch.nn.functional.avg_pool2d(((lap_p ** 2) * flat_m)[:, None], 7, stride=1, padding=3)[:, 0] / f_den + 1e-8).sqrt()
                lt7 = (torch.nn.functional.avg_pool2d(((lap_t_raw ** 2) * flat_m)[:, None], 7, stride=1, padding=3)[:, 0] / f_den + 1e-8).sqrt()
                per_f = ((torch.log(lp7 + 0.10) - torch.log(lt7 + 0.10)).pow(2) * flat_m).sum(dim=(1, 2)) / f_cnt.clamp(min=16.0)
                l_flat = (per_f * has_f).sum() / float(bs)

        l_ocean = h_gen.new_zeros(())
        if args.w_ocean > 0.0:
            lap_p_o = h_gen[:, :-2, 1:-1] + h_gen[:, 2:, 1:-1] + h_gen[:, 1:-1, :-2] + h_gen[:, 1:-1, 2:] - 4.0 * h_gen[:, 1:-1, 1:-1]
            lap_t_o = h_true[:, :-2, 1:-1] + h_true[:, 2:, 1:-1] + h_true[:, 1:-1, :-2] + h_true[:, 1:-1, 2:] - 4.0 * h_true[:, 1:-1, 1:-1]
            hp_p_o = (h_gen - G.gauss_t(h_gen, 1.0))[:, 1:-1, 1:-1]
            hp_t_o = (h_true - G.gauss_t(h_true, 1.0))[:, 1:-1, 1:-1]
            # Strictly flat seafloor/shelf (NEVER penalize real seamounts/trenches with sc_oc<=10 explosion!)
            flat_oc = (b["sea"][:, 1:-1, 1:-1] > 0.55).float() * (hp_t_o.abs() < 8.0).float() * (lap_t_o.abs() < 12.0).float()
            fo_cnt = flat_oc.sum(dim=(1, 2))
            has_fo = (fo_cnt >= 16.0).float()
            if float(has_fo.sum()) > 0.0:
                sc_oc = b["sc"][:, 1:-1, 1:-1].clamp(min=5.0)
                err_o = (((hp_p_o - hp_t_o) / sc_oc).pow(2) + 0.1 * ((lap_p_o - lap_t_o) / sc_oc).pow(2)).clamp(max=4.0)
                per_o = (err_o * flat_oc).sum(dim=(1, 2)) / fo_cnt.clamp(min=16.0)
                l_ocean = (per_o * has_fo).sum() / float(bs)
        gan_w = args.w_gan * min(1.0, float(g_done + 1) / 200.0)
        loss_main = (
            loss_dmd + gan_w * loss_gan + args.w_anc * loss_anc
            + float(args.w_spec) * l_spec + float(args.w_nyq) * l_nyq + float(args.w_crest) * l_crest + 0.15 * l_lake
            + float(args.w_sink) * l_sink + float(args.w_flat) * l_flat + float(args.w_ocean) * l_ocean
        )
        if not torch.isfinite(loss_main):
            nan_streak_b += 1
            if nan_streak_b >= 20:
                raise RuntimeError(f"g1_distill Phase B aborted after {nan_streak_b} consecutive non-finite losses")
            continue

        opt_g.zero_grad(set_to_none=True)
        # Backward main losses first so 2-step + fake_net activation graphs free before disjoint overlap pass (saves ~35GB VRAM, identical grads!)
        loss_main.backward()
        del x_gen, h_gen, loss_main

        l_ov = y.new_zeros(())
        if g_done % 4 == 0:
            dy_s, dx_s = 24, 24
            z_pad = torch.randn((bs, G1.OUT_CH, G1.PAD_WIN, G1.PAD_WIN), generator=gen_b).to(dev)
            z2_pad = torch.randn((bs, G1.OUT_CH, G1.PAD_WIN, G1.PAD_WIN), generator=gen_b).to(dev) if use_step2 else None
            za = z_pad[:, :, 32:288, 32:288]
            zb = z_pad[:, :, 32 + dy_s:288 + dy_s, 32 + dx_s:288 + dx_s]
            csp_a = b["csp_pad"][:, :, 32:288, 32:288]
            csp_b = b["csp_pad"][:, :, 32 + dy_s:288 + dy_s, 32 + dx_s:288 + dx_s]
            with torch.no_grad():
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=args.amp and dev.type == "cuda"):
                    xa = N.denoise_g2(run_s, za * N.SMAX, s_max, csp_a, cv).float()
                    if use_step2:
                        s_mid = torch.full((bs,), float(args.sigma_mid), device=dev)
                        xa = N.denoise_g2(run_s, xa + float(args.sigma_mid) * z2_pad[:, :, 32:288, 32:288], s_mid, csp_a, cv).float()
                ha = G1.decode_target_t(xa, b["sk_pad"][:, 32:288, 32:288], b["sc_pad"][:, 32:288, 32:288], scale_meta).detach()
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=args.amp and dev.type == "cuda"):
                xb1 = N.denoise_g2(run_s, zb * N.SMAX, s_max, csp_b, cv).float()
                if use_step2:
                    s_mid = torch.full((bs,), float(args.sigma_mid), device=dev)
                    xb1_in = xb1.detach() if args.detach_first else xb1
                    xb = N.denoise_g2(run_s, xb1_in + float(args.sigma_mid) * z2_pad[:, :, 32 + dy_s:288 + dy_s, 32 + dx_s:288 + dx_s], s_mid, csp_b, cv).float()
                else:
                    xb = xb1
            hb = G1.decode_target_t(xb, b["sk_pad"][:, 32 + dy_s:288 + dy_s, 32 + dx_s:288 + dx_s],
                                    b["sc_pad"][:, 32 + dy_s:288 + dy_s, 32 + dx_s:288 + dx_s], scale_meta)
            l_ov = O.overlap_consistency_loss(ha, hb, dy_s, dx_s, halo=G1.HALO) / 50.0
            if not torch.isfinite(l_ov):
                opt_g.zero_grad(set_to_none=True)
                nan_streak_b += 1
                if nan_streak_b >= 20:
                    raise RuntimeError(f"g1_distill Phase B aborted after {nan_streak_b} consecutive non-finite overlap losses")
                continue
            (0.05 * l_ov).backward()

        gn_g = float(torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0))
        if not math.isfinite(gn_g):
            opt_g.zero_grad(set_to_none=True)
            nan_streak_b += 1
            if nan_streak_b >= 20:
                raise RuntimeError(f"g1_distill Phase B aborted after {nan_streak_b} consecutive non-finite grad norms")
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
        hist["sink"].append(float(l_sink.detach()))
        hist["ov"].append(float(l_ov.detach()))
        for k in ("f_loss", "d_r3", "d_dem", "d_bce"):
            hist[k].append(last_d[k])
        hist["ms"].append((time.perf_counter() - t0) * 1e3)

        if g_done % args.log_every == 0 or g_done == args.g_steps or g_done <= 2:
            rec = {"phase": "phase_b", "g_step": g_done,
                   **{k: round(float(np.mean(hist[k])), 4) for k in ("dmd", "gan", "anc", "spec", "nyq", "crest", "flat", "oc", "sink", "ov", "f_loss", "d_r3", "d_dem", "d_bce")},
                   "ms_gstep": round(float(np.median(hist["ms"])), 1),
                   "elapsed_min": round((time.time() - t_global) / 60.0, 2)}
            with open(out_dir / "distill.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
            for v in hist.values(): v.clear()

        if args.eval_every > 0 and fixture_path is not None and fixture_path.is_file() and (g_done % args.eval_every == 0 or g_done == args.g_steps):
            gp = out_dir / f"grounds_g{g_done:04d}.npz"
            ev = _eval_g1_student(student_ema, dev, fixture_path, scale_meta, args.student_steps, False,
                                  out_dir / f"eval_g{g_done:04d}.jpg", sigma_mid=args.sigma_mid, grounds_path=gp)
            with open(out_dir / "eval_distill.jsonl", "a") as f:
                f.write(json.dumps({"phase": "phase_b", "g_step": g_done, **ev}) + "\n")
            print(f"[G1 EVAL g={g_done}] {json.dumps(ev)}", flush=True)
            if ev["score"] < best_score:
                best_score = ev["score"]
                T2._atomic_save({"ema": student_ema.state_dict(), "phase": "phase_b", "g_step": g_done, "score": best_score, "meta": meta}, out_dir / "best.pt")
                print(f"  [G1 NEW BEST] g={g_done} score={best_score}", flush=True)
            if sync_dir:
                T2.sync_async(out_dir, sync_dir, (f"eval_g{g_done:04d}.jpg", f"grounds_g{g_done:04d}.npz", "eval_distill.jsonl", "best.pt"), wait=False)

        if args.save_every > 0 and (g_done % args.save_every == 0 or g_done == args.g_steps):
            save_ckpt(wait_sync=False)

    save_ckpt(wait_sync=True)
    print(f"g1_distill finished in {(time.time() - t_global) / 60.0:.2f} min (ect={ect_done}, g={g_done}, best={best_score})", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--teacher-ckpt", required=True)
    ap.add_argument("--guide-ckpt", default="")
    ap.add_argument("--init-ect", default="", help="Initialize Phase B cleanly from an existing ect_done.pt (d_warm=0, g=0)")
    ap.add_argument("--teacher-guide", type=float, default=1.35)
    ap.add_argument("--teacher-apg-eta", type=float, default=1.0)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--fixture", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sync-dir", default="")
    ap.add_argument("--student-steps", type=int, choices=(1, 2), default=1)
    ap.add_argument("--sigma-mid", type=float, default=N.SIGMA_MID_2STEP)
    ap.add_argument("--detach-first", action="store_true", help="Detach Step-1 in 2-step mode (default: end-to-end backprop)")
    ap.add_argument("--ect-steps", type=int, default=2500)
    ap.add_argument("--d-warmup", type=int, default=200)
    ap.add_argument("--g-steps", type=int, default=1500)
    ap.add_argument("--ttur", type=int, default=5)
    ap.add_argument("--bs-ect", type=int, default=32)
    ap.add_argument("--bs-b", type=int, default=16)
    ap.add_argument("--lr-ect", type=float, default=1e-4)
    ap.add_argument("--lr-g", type=float, default=1e-4)
    ap.add_argument("--lr-fake", type=float, default=2e-4)
    ap.add_argument("--lr-disc", type=float, default=2e-4)
    ap.add_argument("--w-gan", type=float, default=0.05)
    ap.add_argument("--w-dem-rel", type=float, default=0.50, help="Relative weight of 3-scale Stride-1 DemGrad inside loss_gan")
    ap.add_argument("--dem-ref-m", type=float, default=6.0, help="DemGrad log-compression scale ref_m (6m supervises plains/karst + cliffs!)")
    ap.add_argument("--w-spec", type=float, default=0.16, help="Symmetric 6-band land spectral weight")
    ap.add_argument("--w-nyq", type=float, default=0.14, help="Symmetric land-masked Nyquist + Laplacian sharpness weight")
    ap.add_argument("--w-crest", type=float, default=0.12, help="Land-masked 1-px + L4 cliff-crest sharpness weight")
    ap.add_argument("--w-anc", type=float, default=0.015)
    ap.add_argument("--w-flat", type=float, default=0.25)
    ap.add_argument("--w-ocean", type=float, default=0.05)
    ap.add_argument("--w-sink", type=float, default=0.10)
    ap.add_argument("--sketch-prob", type=float, default=0.55)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--workers", type=int, default=-1)
    ap.add_argument("--speed", choices=("eager", "cudnn", "compile"), default="cudnn")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-minutes", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--dry-run", action="store_true")
    distill(ap.parse_args())


if __name__ == "__main__":
    main()
