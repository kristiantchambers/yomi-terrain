#!/usr/bin/env python3
"""Production Stage G 1-Step / 2-Step Distiller (`g2_distill.py`):
Phase A (Heun ECT, r/sigma: 0.75 -> 0.95) -> Phase B (5:1 TTUR DMD2 + GroupNorm R3GAN + f-distill + Crisp DEM Losses).

All 5 forensic distillation bugs fixed:
  1. Forward Heun ECT schedule (`q_step = 0.25 * (0.20 ** prog)` -> `r/sigma: 0.75 -> 0.95`, 2nd-order Heun teacher step).
  2. Snapshots `student_ema` (never raw `student`) into `anchor_net` and `ect_done.pt` at ECT completion.
  3. GroupNorm(8, c) input normalization on every `MultiScaleDiscHead` and `FDistillBCEHead` branch.
  4. Removes blur-rewarding `soft_sink` / `coherence` penalties; replaces with explicit Nyquist `0.48-1.0 km`
     radial PSD + 1-px Laplacian sharpness loss and masks `spread_consistency_loss` strictly to clean `spread_told=1`.
  5. Supports both `--student-steps 1` and `--student-steps 2` (2-step half-stride lattice fusion at `sigma_mid=1.5`).

Usage:
  ~/Code/Pilgrim/build/td-venv/bin/python stage_g/g2_distill.py \
      --teacher-ckpt build/g2_train_dry/ema-0.05.pt --pack build/g2-check5-pack \
      --fixture build/exam240_fixture.npz --out build/g2_distill_dry --student-steps 2 --dry-run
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
                 family_share: float = 0.65, clean_share: float = 0.75):
        self.ds = ds
        self.train_idx = train_idx
        self.fam_pools, self.other_pool = ds.build_sampler_pools(train_idx)
        self.family_share = float(family_share)
        self.clean_share = float(clean_share)
        self.bs = int(bs)
        self.seed = int(seed)

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info is not None else 0
        rng = np.random.default_rng(self.seed + 1009 * (wid + 1))
        while True:
            sel = P.G2ShardDataset.sample_balanced_indices(
                self.train_idx, self.fam_pools, self.other_pool, self.bs, rng, self.family_share
            )
            yield self.ds.make_cpu_raw(sel, rng, clean_share=self.clean_share)


def _make_raw_stream(ds: P.G2ShardDataset, train_idx: np.ndarray, bs: int, seed: int, workers: int,
                     family_share: float = 0.65, clean_share: float = 0.75):
    if workers <= 0:
        rng = np.random.default_rng(seed)
        fam_pools, other_pool = ds.build_sampler_pools(train_idx)
        while True:
            sel = P.G2ShardDataset.sample_balanced_indices(train_idx, fam_pools, other_pool, bs, rng, family_share)
            yield ds.make_cpu_raw(sel, rng, clean_share=clean_share)
    loader = torch.utils.data.DataLoader(
        _RawPrefetchDS(ds, train_idx, bs, seed, family_share=family_share, clean_share=clean_share),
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
) -> torch.Tensor:
    """Teacher denoiser with optional Guidance Interval ([0.4, 25.0]) + APG autoguidance."""
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
        d_c = N.denoise_g2(run_t, x, sigma, csp, cv).float()
        if guide == 1.0 or run_guide is None:
            return d_c
        d_u = N.denoise_g2(run_guide, x, sigma, csp, cv).float()
    active = ((sigma >= 0.4) & (sigma <= 25.0)).view(-1, 1, 1, 1)
    if not active.any():
        return d_c
    d_guided = N.apply_apg(d_c, d_u, guide, apg_eta=apg_eta)
    return torch.where(active, d_guided, d_c)


def _exam_composite_score(rep: dict) -> float:
    """Hardened composite score (lower is better): Nyquist PSD, 960 m drift, non-karst pit>10m, ridges, seam, dial."""
    b60 = rep.get("below_60") or {}
    a60 = rep.get("above_60") or {}
    nk = rep.get("below_60_nonkarst_hydro") or {}
    seam = rep.get("seam") or {}
    dial = rep.get("dial_probe") or {}
    hp_err = abs(float(b60.get("hp_ratio_med", 1.5)) - 1.0) + 0.5 * abs(float(a60.get("hp_ratio_med", 1.5)) - 1.0)
    b0_err = abs(float(b60.get("band0_ratio_med", 1.5)) - 1.0) + 0.5 * abs(float(a60.get("band0_ratio_med", 1.5)) - 1.0)
    psd48_err = abs(float(b60.get("psd_048_070_med", 0.5)) - 1.0)
    drift_err = float(b60.get("plan_mean_drift_med_m", 20.0)) / 10.0
    pit_pair = nk.get("flood_pit_gt10m_pct_drawn_vs_truth", [5.0, 0.7])
    pit_err = max(0.0, float(pit_pair[0]) - float(pit_pair[1])) / 2.0
    rdg_pair = b60.get("rdg_ge4km_drawn_vs_truth_pct", [50.0, 70.0])
    rdg_err = max(0.0, float(rdg_pair[1]) - float(rdg_pair[0])) / 20.0
    skid = max(0.0, float(b60.get("struct_kid", 50.0)))
    seam_err = abs(float(seam.get("seam_ratio", 1.2)) - 1.0)
    dial_err = abs(float(dial.get("log_slope", 0.5)) - 1.0) + (0.0 if dial.get("monotonic", False) else 0.5)
    return round(
        2.0 * hp_err + 2.5 * b0_err + 3.0 * psd48_err + 0.4 * drift_err
        + 0.8 * pit_err + 0.6 * rdg_err + 0.25 * skid + 1.5 * seam_err + 0.5 * dial_err,
        5,
    )


def _eval_student(net: torch.nn.Module, dev: torch.device, fixture_path: Path, amp: bool,
                  student_steps: int = 1, sheet_path: Path | None = None, title: str = "") -> dict:
    import exam240 as EX
    t0 = time.time()
    rep, vis, bvis = EX.evaluate_model(
        "g2", g2_net=net.eval(), g2_dev=dev, g2_steps=student_steps, g2_guide=1.0,
        amp=amp, fixture_path=fixture_path, skip_lv30=True, return_buyer_vis=True,
    )
    if sheet_path is not None:
        EX.render_g2_sheet(fixture_path, vis, bvis, sheet_path, title=title)
    b60 = rep.get("below_60") or {}
    a60 = rep.get("above_60") or {}
    lid = rep.get("lidar_240") or {}
    cst = rep.get("coastal") or {}
    return {
        "score": _exam_composite_score(rep),
        "elapsed_s": round(time.time() - t0, 1),
        "below_60": {k: b60.get(k) for k in (
            "hp_ratio_med", "hp_within_20", "band0_ratio_med", "band0_within_10",
            "psd_048_070_med", "plan_mean_drift_med_m", "hs_corr_med", "hs_corr_7km_med",
            "rdg_ge4km_drawn_vs_truth_pct", "patch_kid", "struct_kid",
            "coherence_drawn_vs_truth", "soft_sink_m_drawn_vs_truth", "flood_pit_gt10m_pct_drawn_vs_truth",
        )},
        "nk_hydro": rep.get("below_60_nonkarst_hydro"),
        "above_60": {k: a60.get(k) for k in ("hp_ratio_med", "band0_ratio_med", "psd_048_070_med", "struct_kid", "flood_pit_gt10m_pct_drawn_vs_truth")},
        "lidar_240": {k: lid.get(k) for k in ("hp_ratio_med", "band0_ratio_med", "psd_048_070_med", "struct_kid")},
        "coastal": {k: cst.get(k) for k in ("hp_ratio_med", "band0_ratio_med")},
        "seam": rep.get("seam"),
        "dial": rep.get("dial_probe"),
        "sketch": rep.get("sketch_probe"),
        "untold": rep.get("untold_spread_probe"),
        "family_swap": rep.get("family_swap_probe"),
    }


def _sample_student_train(run_s: torch.nn.Module, y_shape: tuple, csp: torch.Tensor, cv: torch.Tensor,
                          gen: torch.Generator, dev: torch.device, amp: bool,
                          student_steps: int, sigma_mid: float, detach_first: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate student output `x_gen` for 1-step or 2-step distillation (returns x_gen, x_in_last, sig_last)."""
    bs = y_shape[0]
    z1 = torch.randn(y_shape, generator=gen).to(dev)
    s_max = torch.full((bs,), N.SMAX, device=dev)
    x_init = z1 * N.SMAX
    if student_steps <= 1:
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
            x_gen = N.denoise_g2(run_s, x_init, s_max, csp, cv).float()
        return x_gen, x_init, s_max

    z2 = torch.randn(y_shape, generator=gen).to(dev)
    s_mid = torch.full((bs,), float(sigma_mid), device=dev)
    if detach_first:
        with torch.no_grad():
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
                x0_1 = N.denoise_g2(run_s, x_init, s_max, csp, cv).float()
        x_mid = x0_1.detach() + float(sigma_mid) * z2
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
            x_gen = N.denoise_g2(run_s, x_mid, s_mid, csp, cv).float()
        return x_gen, x_mid, s_mid
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
        x_gen = N.denoise_g2(run_s, x_init, s_max, csp, cv).float()
    return x_gen, x_init, s_max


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
    train_idx = np.arange(n_val, ds.n)

    teacher, info = N.load_g2_from_ckpt(Path(args.teacher_ckpt), dev)
    meta = dict(info["meta"])
    meta["student_steps"] = int(args.student_steps)
    meta["sigma_mid"] = float(args.sigma_mid)
    teacher.eval().requires_grad_(False)
    guide_net = None
    if args.guide_ckpt and Path(args.guide_ckpt).is_file() and args.teacher_guide > 1.0:
        guide_net, _ = N.load_g2_from_ckpt(Path(args.guide_ckpt), dev)
        guide_net.eval().requires_grad_(False)

    student = copy.deepcopy(teacher).train().requires_grad_(True)
    student_ema = copy.deepcopy(student).eval().requires_grad_(False)
    target_ema = copy.deepcopy(student).eval().requires_grad_(False)
    anchor_net = copy.deepcopy(student).eval().requires_grad_(False)
    fake_net = copy.deepcopy(teacher).train().requires_grad_(True)

    with torch.no_grad():
        _, probe_f = N.denoise_g2(
            teacher,
            torch.zeros(1, G.OUT_CH, 256, 256, device=dev),
            torch.tensor([1.0], device=dev),
            torch.zeros(1, G.COND_SP_CH, 256, 256, device=dev),
            torch.zeros(1, G.COND_DIM, device=dev),
            return_feats=True,
        )
    tap_ch = [int(f.shape[1]) for f in probe_f]
    disc_head = O.MultiScaleDiscHead(tap_ch, hidden=192 if tap_ch[-1] >= 256 else 48).to(dev)
    dem_disc = O.DemGradDiscHead(hidden=64 if tap_ch[-1] >= 256 else 24).to(dev)
    bce_head = O.FDistillBCEHead(tap_ch[-1], hidden=192 if tap_ch[-1] >= 256 else 48).to(dev)
    unc = O.PerChannelUncertainty(G.OUT_CH).to(dev)

    opt_ect = torch.optim.AdamW(list(student.parameters()) + list(unc.parameters()), lr=args.ect_lr, betas=(0.9, 0.99))
    opt_g = torch.optim.AdamW(student.parameters(), lr=args.g_lr, betas=(0.5, 0.99))
    opt_fake = torch.optim.AdamW(fake_net.parameters(), lr=args.d_lr, betas=(0.9, 0.99))
    opt_disc = torch.optim.AdamW(
        list(disc_head.parameters()) + list(dem_disc.parameters()) + list(bce_head.parameters()),
        lr=args.d_lr, betas=(0.5, 0.99),
    )

    ect_done = 0
    d_warm_done = 0
    g_done = 0
    best_score = 1e9

    ckpt_path = out_dir / "ckpt_distill.pt"
    ect_path = out_dir / "ect_done.pt"
    if args.resume and not ckpt_path.is_file() and sync_dir:
        n_pulled = HFS.pull_resume_target(sync_dir, out_dir, ("ckpt_distill.pt", "ect_done.pt", "student_ema.pt", "best.pt", "distill.jsonl", "eval_distill.jsonl"))
        if n_pulled:
            print(f"Pulled {n_pulled} distill resume files from {sync_dir}", flush=True)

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
        ect_done = int(ck["ect_done"])
        d_warm_done = int(ck["d_warm_done"])
        g_done = int(ck["g_done"])
        best_score = float(ck.get("best_score", 1e9))
        print(f"Resumed distill: ect={ect_done} d_warm={d_warm_done} g={g_done} best_score={best_score}", flush=True)

    run_t = torch.compile(teacher) if (dev.type == "cuda" and args.speed == "compile") else teacher
    run_guide = (torch.compile(guide_net) if (dev.type == "cuda" and args.speed == "compile") else guide_net) if guide_net is not None else None
    run_s = torch.compile(student) if (dev.type == "cuda" and args.speed == "compile") else student
    run_tgt = torch.compile(target_ema) if (dev.type == "cuda" and args.speed == "compile") else target_ema
    run_anc = torch.compile(anchor_net) if (dev.type == "cuda" and args.speed == "compile") else anchor_net
    run_fake = torch.compile(fake_net) if (dev.type == "cuda" and args.speed == "compile") else fake_net

    workers = args.workers if args.workers >= 0 else (0 if sys.platform == "darwin" else max(2, min(8, (os.cpu_count() or 4) - 2)))
    sync_names = ("ckpt_distill.pt", "ect_done.pt", "student_ema.pt", "best.pt", "distill.jsonl", "eval_distill.jsonl")

    def save_ckpt(wait_sync: bool = False):
        _atomic_save({
            "student": student.state_dict(),
            "student_ema": student_ema.state_dict(),
            "target_ema": target_ema.state_dict(),
            "anchor_net": anchor_net.state_dict(),
            "fake_net": fake_net.state_dict(),
            "disc_head": disc_head.state_dict(),
            "dem_disc": dem_disc.state_dict(),
            "bce_head": bce_head.state_dict(),
            "unc": unc.state_dict(),
            "opt_ect": opt_ect.state_dict(),
            "opt_g": opt_g.state_dict(),
            "opt_fake": opt_fake.state_dict(),
            "opt_disc": opt_disc.state_dict(),
            "ect_done": ect_done,
            "d_warm_done": d_warm_done,
            "g_done": g_done,
            "best_score": best_score,
            "meta": meta,
        }, ckpt_path)
        _atomic_save({"ema": student_ema.state_dict(), "g_step": g_done, "ect_step": ect_done, "meta": meta}, out_dir / "student_ema.pt")
        sync_async(out_dir, sync_dir, sync_names, wait=wait_sync)

    print(
        json.dumps({
            "arch": meta.get("arch"),
            "device": str(dev),
            "tap_ch": tap_ch,
            "student_steps": args.student_steps,
            "sigma_mid": args.sigma_mid,
            "teacher_guide": args.teacher_guide,
            "teacher_apg_eta": args.teacher_apg_eta,
            "has_guide_net": guide_net is not None,
            "ect_steps": args.ect_steps,
            "bs_ect": args.bs_ect,
            "d_warmup": args.d_warmup,
            "g_steps": args.g_steps,
            "ttur": args.ttur,
            "bs_b": args.bs_b,
            "family_share": args.family_share,
            "clean_share": args.clean_share,
        }),
        flush=True,
    )

    stop_for_time = False

    # ==== PHASE A: Forward 2nd-Order Heun ECT Warm-Start (q_step: 0.25 -> 0.05, r/sigma: 0.75 -> 0.95) ====
    if ect_done < args.ect_steps:
        print(f"\n=== Phase A (Heun ECT): {ect_done} -> {args.ect_steps} (bs={args.bs_ect}) ===", flush=True)
        rng = np.random.default_rng(args.seed + 101 + ect_done)
        gen = torch.Generator(device="cpu").manual_seed(args.seed + 202 + ect_done)
        stream = _make_raw_stream(ds, train_idx, args.bs_ect, seed=args.seed + 303 + ect_done,
                                  workers=workers, family_share=args.family_share, clean_share=args.clean_share)
        losses = []

        while ect_done < args.ect_steps:
            if args.max_minutes > 0 and (time.time() - t_global) / 60.0 >= args.max_minutes:
                stop_for_time = True
                break
            t0 = time.perf_counter()
            raw = next(stream)
            b = P.assemble_g2_batch(raw, dev, crop_sz=256, rng=rng)
            y, csp, cv, mask = b["y"], b["cond_sp"], b["cond_vec"], b["mask"]
            bs = args.bs_ect

            # Pilgrim's exact proven ECT annealing: q_step 0.25 -> 0.05 (r/sigma: 0.75 -> 0.95) + 2nd-order Heun!
            prog = min(1.0, float(ect_done) / float(max(args.ect_steps, 1)))
            q_step = 0.25 * (0.20 ** prog)
            ratio = 1.0 - q_step
            with torch.no_grad():
                u = torch.rand(bs, generator=gen).to(dev)
                sigma = torch.exp(math.log(0.05) + u * (math.log(N.SMAX) - math.log(0.05)))
                n_max = max(1, bs // 2)
                sigma[:n_max] = N.SMAX
                if args.student_steps >= 2 and bs >= 4:
                    n_mid = max(1, bs // 4)
                    sigma[n_max:n_max + n_mid] = float(args.sigma_mid)
                r_sig = (sigma * ratio).clamp(min=N.SMIN)
                x_t = y + sigma.view(bs, 1, 1, 1) * torch.randn(y.shape, generator=gen).to(dev)
                d1 = _teacher_denoise(run_t, run_guide, x_t, sigma, csp, cv, args.teacher_guide, args.teacher_apg_eta, args.amp, dev)
                v1 = (x_t - d1) / sigma.view(bs, 1, 1, 1)
                x_eu = x_t + (r_sig - sigma).view(bs, 1, 1, 1) * v1
                d2 = _teacher_denoise(run_t, run_guide, x_eu, r_sig, csp, cv, args.teacher_guide, args.teacher_apg_eta, args.amp, dev)
                v2 = (x_eu - d2) / r_sig.view(bs, 1, 1, 1)
                x_r = x_t + 0.5 * (r_sig - sigma).view(bs, 1, 1, 1) * (v1 + v2)
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=args.amp and dev.type == "cuda"):
                    tgt = N.denoise_g2(run_tgt, x_r, r_sig, csp, cv).float()

            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=args.amp and dev.type == "cuda"):
                stu = N.denoise_g2(run_s, x_t, sigma, csp, cv).float()
            diff = stu - tgt
            huber = (torch.sqrt(diff.pow(2) + 0.03 ** 2) - 0.03) * mask
            m_sum = mask.sum(dim=(2, 3))
            active = (m_sum > 0.5).float()
            cm_ch = huber.sum(dim=(2, 3)) / m_sum.clamp(min=1.0)
            cm_ch = cm_ch / (sigma - r_sig).clamp(min=1e-3).view(bs, 1) * sigma.clamp(max=10.0).view(bs, 1)
            uw = unc(sigma)
            loss_cm = ((cm_ch / torch.exp(uw) + uw) * active).sum() / active.sum().clamp(min=1.0)
            assert torch.isfinite(loss_cm), f"Non-finite ECT loss at step {ect_done}"

            opt_ect.zero_grad(set_to_none=True)
            loss_cm.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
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
            # Snapshot clean `student_ema` (never raw noisy `student`) into anchor & starting student!
            student.load_state_dict(student_ema.state_dict())
            anchor_net.load_state_dict(student_ema.state_dict())
            _atomic_save({"ema": student_ema.state_dict(), "ect_step": ect_done, "meta": meta}, ect_path)
            if fixture_path is not None and fixture_path.is_file():
                ev = _eval_student(
                    student_ema, dev, fixture_path, args.amp, student_steps=args.student_steps,
                    sheet_path=out_dir / "eval_ect.jpg", title=f"ECT {args.student_steps}-step",
                )
                with open(out_dir / "eval_distill.jsonl", "a") as f:
                    f.write(json.dumps({"phase": "ect", "step": ect_done, **ev}) + "\n")
                print(f"[EVAL ECT] {json.dumps(ev)}", flush=True)
                if ev["score"] < best_score:
                    best_score = ev["score"]
                    _atomic_save({"ema": student_ema.state_dict(), "phase": "ect", "score": best_score, "meta": meta}, out_dir / "best.pt")
                if sync_dir is not None:
                    sync_async(out_dir, sync_dir, ("eval_ect.jpg",), wait=False)
            save_ckpt(wait_sync=True)

    if stop_for_time:
        save_ckpt(wait_sync=True)
        print("Stopped cleanly at max-minutes during Phase A.", flush=True)
        return

    if ect_path.is_file() and g_done == 0 and d_warm_done == 0:
        anchor_net.load_state_dict(torch.load(ect_path, map_location="cpu", weights_only=False)["ema"])

    # ==== PHASE B: 5:1 TTUR DMD2 + GroupNorm R3GAN + Decoupled BCE f-distill + Crisp Physical Losses ====
    print(f"\n=== Phase B (5:1 TTUR, {args.student_steps}-step): d_warm={d_warm_done}/{args.d_warmup}, g={g_done}/{args.g_steps} (bs={args.bs_b}) ===", flush=True)
    rng_b = np.random.default_rng(args.seed + 701 + g_done)
    gen_b = torch.Generator(device="cpu").manual_seed(args.seed + 809 + g_done)
    stream_b = _make_raw_stream(ds, train_idx, args.bs_b, seed=args.seed + 907 + g_done,
                                workers=workers, family_share=args.family_share, clean_share=args.clean_share)
    bs = args.bs_b

    def _d_step() -> dict[str, float]:
        raw = next(stream_b)
        b = P.assemble_g2_batch(raw, dev, crop_sz=256, rng=rng_b)
        y, csp, cv, mask = b["y"], b["cond_sp"], b["cond_vec"], b["mask"]

        for m in (fake_net, disc_head, dem_disc, bce_head):
            for p in m.parameters():
                p.requires_grad_(True)

        with torch.no_grad():
            x_gen_det, _, _ = _sample_student_train(
                run_s, y.shape, csp, cv, gen_b, dev, args.amp,
                student_steps=args.student_steps, sigma_mid=args.sigma_mid, detach_first=True,
            )
            u_dm = torch.rand(bs, generator=gen_b).to(dev)
            s_dm = torch.exp(math.log(0.4) + u_dm * (math.log(25.0) - math.log(0.4)))
            z_dm = torch.randn(y.shape, generator=gen_b).to(dev)
            x_dm_f = x_gen_det + s_dm.view(bs, 1, 1, 1) * z_dm
            x_dm_r = y + s_dm.view(bs, 1, 1, 1) * z_dm

        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=args.amp and dev.type == "cuda"):
            f_pred, f_dm_feats = N.denoise_g2(run_fake, x_dm_f, s_dm, csp, cv, return_feats=True)
        w_f = ((s_dm ** 2 + 1.0) / (s_dm ** 2)).view(bs, 1, 1, 1)
        f_loss = (w_f * ((f_pred.float() - x_gen_det).pow(2)) * mask).sum() / mask.sum().clamp(min=1.0)
        opt_fake.zero_grad(set_to_none=True)
        f_loss.backward()
        torch.nn.utils.clip_grad_norm_(fake_net.parameters(), 1.0)
        opt_fake.step()

        with torch.no_grad():
            u_g = torch.rand(bs, generator=gen_b).to(dev)
            s_g = torch.exp(math.log(0.05) + u_g * (math.log(1.5) - math.log(0.05)))
            zg = torch.randn(y.shape, generator=gen_b).to(dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=args.amp and dev.type == "cuda"):
                _, fr = N.denoise_g2(fake_net, y + s_g.view(bs, 1, 1, 1) * zg, s_g, csp, cv, return_feats=True)
                _, ff = N.denoise_g2(fake_net, x_gen_det + s_g.view(bs, 1, 1, 1) * zg, s_g, csp, cv, return_feats=True)
                _, fr_dm = N.denoise_g2(fake_net, x_dm_r, s_dm, csp, cv, return_feats=True)
            fr = [f.detach().float() for f in fr]
            ff = [f.detach().float() for f in ff]
            fmid_r_dm = fr_dm[-1].detach().float()
            fmid_f_dm = f_dm_feats[-1].detach().float()
            h_gen_det = G.decode_targets_t(x_gen_det, b["pm"], b["ps"], spread_told=b["st"], strength_s=b["s"])
            dg_r = dem_disc.dem_features(b["h"], b["sea"]).detach()
            dg_f = dem_disc.dem_features(h_gen_det, b["sea"]).detach()

        l_r3 = O.r3gan_d_loss(disc_head, fr, ff, gamma_r12=0.5, eps_std=0.05)
        l_dem = O.r3gan_d_loss(lambda xs: dem_disc(xs[0]), [dg_r], [dg_f], gamma_r12=0.5, eps_std=0.05)
        dr_bce = bce_head(fmid_r_dm)
        df_bce = bce_head(fmid_f_dm)
        l_bce = bce_head.bce_d_loss(dr_bce, df_bce)
        d_tot = l_r3 + 0.75 * l_dem + l_bce

        opt_disc.zero_grad(set_to_none=True)
        d_tot.backward()
        torch.nn.utils.clip_grad_norm_(
            list(disc_head.parameters()) + list(dem_disc.parameters()) + list(bce_head.parameters()), 1.0
        )
        opt_disc.step()
        return {
            "f_loss": float(f_loss.detach()),
            "d_r3": float(l_r3.detach()),
            "d_dem": float(l_dem.detach()),
            "d_bce": float(l_bce.detach()),
        }

    while d_warm_done < args.d_warmup:
        if args.max_minutes > 0 and (time.time() - t_global) / 60.0 >= args.max_minutes:
            stop_for_time = True
            break
        ds_m = _d_step()
        d_warm_done += 1
        if d_warm_done % 25 == 0 or d_warm_done == args.d_warmup:
            print(json.dumps({"phase": "d_warm", "step": d_warm_done, **{k: round(v, 4) for k, v in ds_m.items()}}), flush=True)

    if stop_for_time:
        save_ckpt(wait_sync=True)
        return

    hist: dict[str, list[float]] = {k: [] for k in ("dmd", "gan", "anc", "sp", "spec", "nyq", "ov", "wjs_std", "f_loss", "d_r3", "d_dem", "d_bce", "ms")}
    while g_done < args.g_steps:
        if args.max_minutes > 0 and (time.time() - t_global) / 60.0 >= args.max_minutes:
            stop_for_time = True
            break

        t0 = time.perf_counter()
        last_d = {}
        for _ in range(args.ttur):
            last_d = _d_step()

        raw = next(stream_b)
        b = P.assemble_g2_batch(raw, dev, crop_sz=256, rng=rng_b)
        y, csp, cv, mask = b["y"], b["cond_sp"], b["cond_vec"], b["mask"]

        for m in (fake_net, disc_head, dem_disc, bce_head):
            for p in m.parameters():
                p.requires_grad_(False)

        # For 2-step students, alternate refining step 2 (75% of G-steps) and step 1 (25%) so both sigmas stay sharp
        use_step2 = (args.student_steps >= 2) and (g_done % 4 != 3)
        s_max = torch.full((bs,), N.SMAX, device=dev)
        x_gen, x_in_anc, sig_anc = _sample_student_train(
            run_s, y.shape, csp, cv, gen_b, dev, args.amp,
            student_steps=(2 if use_step2 else 1), sigma_mid=args.sigma_mid, detach_first=True,
        )

        # 1) Per-channel DMD2 weighted by exact decoupled JS f-distill w_JS = sigmoid(+D_bce)
        with torch.no_grad():
            u_dm = torch.rand(bs, generator=gen_b).to(dev)
            s_dm = torch.exp(math.log(0.4) + u_dm * (math.log(25.0) - math.log(0.4)))
            x_dm = x_gen.detach() + s_dm.view(bs, 1, 1, 1) * torch.randn(y.shape, generator=gen_b).to(dev)
            d_real = _teacher_denoise(run_t, run_guide, x_dm, s_dm, csp, cv, args.teacher_guide, args.teacher_apg_eta, args.amp, dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=args.amp and dev.type == "cuda"):
                d_fake, f_dm = N.denoise_g2(fake_net, x_dm, s_dm, csp, cv, return_feats=True)
                d_fake = d_fake.float()
            w_js = bce_head.js_weight(bce_head(f_dm[-1].float()))
            norm = (x_gen.detach() - d_real).abs().mean(dim=(2, 3), keepdim=True).clamp(min=0.05)
            grad_dm = ((d_fake - d_real) / norm).clamp(-5.0, 5.0)
            dmd_tgt = (x_gen.detach() - grad_dm).detach()
        loss_dmd = 0.5 * (w_js * mask * (x_gen - dmd_tgt).pow(2)).sum() / mask.sum().clamp(min=1.0)

        # 2) GroupNorm R3GAN generator loss on 4-scale features + decoded DEM gradient
        with torch.no_grad():
            u_g = torch.rand(bs, generator=gen_b).to(dev)
            s_g = torch.exp(math.log(0.05) + u_g * (math.log(1.5) - math.log(0.05)))
            zg = torch.randn(y.shape, generator=gen_b).to(dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=args.amp and dev.type == "cuda"):
                _, fr_g = N.denoise_g2(fake_net, y + s_g.view(bs, 1, 1, 1) * zg, s_g, csp, cv, return_feats=True)
            lr_g = [l.detach() for l in disc_head([f.float() for f in fr_g])]
            lr_dem = [l.detach() for l in dem_disc(dem_disc.dem_features(b["h"], b["sea"]))]

        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=args.amp and dev.type == "cuda"):
            _, fg_g = N.denoise_g2(fake_net, x_gen + s_g.view(bs, 1, 1, 1) * zg, s_g, csp, cv, return_feats=True)
        lf_g = disc_head([f.float() for f in fg_g])
        h_gen = G.decode_targets_t(x_gen, b["pm"], b["ps"], spread_told=b["st"], strength_s=b["s"])
        lf_dem = dem_disc(dem_disc.dem_features(h_gen, b["sea"]))
        loss_gan = O.r3gan_g_loss(lr_g, lf_g) + 1.0 * O.r3gan_g_loss(lr_dem, lf_dem)

        # 3) Clean EMA ECT anchor tether (evaluated at exact matching step & input)
        with torch.no_grad():
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=args.amp and dev.type == "cuda"):
                x_anc = N.denoise_g2(run_anc, x_in_anc, sig_anc, csp, cv).float()
        loss_anc = ((torch.sqrt((x_gen - x_anc).pow(2) + 0.03 ** 2) - 0.03) * mask).sum() / mask.sum().clamp(min=1.0)

        # 4) Masked clean spread + 6-band spectral + Nyquist 0.48-1.0 km sharpness + overlap consistency
        clean_sp_mask = (b["st"] > 0.5) & (b["s"] < 0.05)
        l_sp = O.spread_consistency_loss(h_gen, b["ps"], b["sea"], valid_mask=clean_sp_mask)
        l_spec = O.spectral_6band_loss(h_gen, b["h"], b["sea"])
        l_nyq = O.nyquist_sharpness_loss(h_gen, b["h"], b["sea"])
        l_ov = h_gen.new_zeros(())
        if g_done % 4 == 0:
            dy_s, dx_s = 24, 24
            z_pad = torch.randn((bs, G.OUT_CH, G.PAD_WIN, G.PAD_WIN), generator=gen_b).to(dev)
            za = z_pad[:, :, 32:288, 32:288]
            zb = z_pad[:, :, 32 + dy_s:288 + dy_s, 32 + dx_s:288 + dx_s]
            with torch.no_grad():
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=args.amp and dev.type == "cuda"):
                    xa = N.denoise_g2(run_s, za * N.SMAX, s_max, b["csp_pad"][:, :, 32:288, 32:288], cv).float()
                ha = G.decode_targets_t(xa, b["pm_pad"][:, 32:288, 32:288], b["ps_pad"][:, 32:288, 32:288],
                                        spread_told=b["st"], strength_s=b["s"]).detach()
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=args.amp and dev.type == "cuda"):
                xb = N.denoise_g2(run_s, zb * N.SMAX, s_max, b["csp_pad"][:, :, 32 + dy_s:288 + dy_s, 32 + dx_s:288 + dx_s], cv).float()
            hb = G.decode_targets_t(xb, b["pm_pad"][:, 32 + dy_s:288 + dy_s, 32 + dx_s:288 + dx_s],
                                    b["ps_pad"][:, 32 + dy_s:288 + dy_s, 32 + dx_s:288 + dx_s],
                                    spread_told=b["st"], strength_s=b["s"])
            l_ov = O.overlap_consistency_loss(ha, hb, dy_s, dx_s) / 50.0

        gan_w = args.w_gan * min(1.0, float(g_done + 1) / 200.0)
        loss_phys = 0.08 * l_sp + 0.10 * l_spec + 0.10 * l_nyq + 0.05 * l_ov
        loss_g = loss_dmd + gan_w * loss_gan + args.w_anc * loss_anc + loss_phys
        assert torch.isfinite(loss_g), f"Non-finite Phase B G-loss at g={g_done}: dmd={loss_dmd} gan={loss_gan}"

        opt_g.zero_grad(set_to_none=True)
        loss_g.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt_g.step()

        g_done += 1
        ema_decay = min(0.995, float(1 + g_done) / float(10 + g_done))
        with torch.no_grad():
            for pe, ps in zip(student_ema.parameters(), student.parameters()):
                pe.lerp_(ps, 1.0 - ema_decay)

        hist["dmd"].append(float(loss_dmd.detach()))
        hist["gan"].append(float(loss_gan.detach()))
        hist["anc"].append(float(loss_anc.detach()))
        hist["sp"].append(float(l_sp.detach()))
        hist["spec"].append(float(l_spec.detach()))
        hist["nyq"].append(float(l_nyq.detach()))
        hist["ov"].append(float(l_ov.detach()))
        hist["wjs_std"].append(float(w_js.std()))
        hist["f_loss"].append(last_d["f_loss"])
        hist["d_r3"].append(last_d["d_r3"])
        hist["d_dem"].append(last_d["d_dem"])
        hist["d_bce"].append(last_d["d_bce"])
        hist["ms"].append((time.perf_counter() - t0) * 1e3)

        if g_done % args.log_every == 0 or g_done == args.g_steps or g_done <= 2:
            vram = round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.type == "cuda" else 0.0
            rec = {
                "phase": "phase_b", "g_step": g_done,
                **{k: round(float(np.mean(v)), 4) for k, v in hist.items() if k != "ms"},
                "ms_gstep": round(float(np.median(hist["ms"])), 1),
                "vram_gb": vram,
                "elapsed_min": round((time.time() - t_global) / 60.0, 2),
            }
            with open(out_dir / "distill.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
            for v in hist.values():
                v.clear()

        if args.eval_every > 0 and fixture_path is not None and fixture_path.is_file() and (g_done % args.eval_every == 0 or g_done == args.g_steps):
            jpg_name = f"eval_g{g_done:04d}.jpg"
            ev = _eval_student(
                student_ema, dev, fixture_path, args.amp, student_steps=args.student_steps,
                sheet_path=out_dir / jpg_name, title=f"PhaseB {args.student_steps}-step g={g_done}",
            )
            with open(out_dir / "eval_distill.jsonl", "a") as f:
                f.write(json.dumps({"phase": "phase_b", "g_step": g_done, **ev}) + "\n")
            print(f"[EVAL g={g_done}] {json.dumps(ev)}", flush=True)
            if ev["score"] < best_score:
                best_score = ev["score"]
                _atomic_save({"ema": student_ema.state_dict(), "g_step": g_done, "score": best_score, "meta": meta}, out_dir / "best.pt")
                print(f"  [NEW BEST] g={g_done} score={best_score}", flush=True)
            student.train()
            if sync_dir is not None:
                sync_async(out_dir, sync_dir, (jpg_name, "best.pt", "eval_distill.jsonl"), wait=False)

        if args.save_every > 0 and (g_done % args.save_every == 0 or g_done == args.g_steps):
            save_ckpt(wait_sync=False)

    save_ckpt(wait_sync=True)
    print(f"g2_distill finished in {(time.time() - t_global) / 60.0:.2f} min (g_done={g_done}, best_score={best_score})", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--teacher-ckpt", required=True)
    ap.add_argument("--guide-ckpt", default="")
    ap.add_argument("--teacher-guide", type=float, default=1.0)
    ap.add_argument("--teacher-apg-eta", type=float, default=0.25)
    ap.add_argument("--student-steps", type=int, choices=(1, 2), default=2)
    ap.add_argument("--sigma-mid", type=float, default=N.SIGMA_MID_2STEP)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--fixture", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sync-dir", default="")
    ap.add_argument("--ect-steps", type=int, default=3000)
    ap.add_argument("--bs-ect", type=int, default=32)
    ap.add_argument("--d-warmup", type=int, default=150)
    ap.add_argument("--g-steps", type=int, default=3000)
    ap.add_argument("--ttur", type=int, default=5)
    ap.add_argument("--bs-b", type=int, default=16)
    ap.add_argument("--family-share", type=float, default=0.65)
    ap.add_argument("--clean-share", type=float, default=0.75)
    ap.add_argument("--ect-lr", type=float, default=1e-4)
    ap.add_argument("--g-lr", type=float, default=5e-5)
    ap.add_argument("--d-lr", type=float, default=2e-4)
    ap.add_argument("--w-gan", type=float, default=0.02)
    ap.add_argument("--w-anc", type=float, default=0.05)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--workers", type=int, default=-1)
    ap.add_argument("--speed", choices=("eager", "compile"), default="compile")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-minutes", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    distill(a)


if __name__ == "__main__":
    main()
