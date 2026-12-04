#!/usr/bin/env python3
"""Stage F / Tier B True 1-Step Distiller (`lv30_distill.py`, v3):
  - Phase A (ECT warm-start, default 3,000 steps): locks geometry & zero mode collapse.
  - Phase B (Fixed-normalizer 5:1 TTUR DMD2 + Detached Multi-Scale PatchGAN + 2-scale log DemGrad):
      * Optional `--g2-onpolicy-ckpt` (`--onpolicy-prob 0.35`): synthesizes on-policy 240 m inputs via
        frozen G2 v2 1-step student. On synthetic rows (`is_syn`), applies ONLY unpaired DMD2 + unpaired
        DemGrad + ECT anchor, and ZERO paired feature PatchGAN (`lid_mask = (is_lid > 0.5) & (~is_syn)`).
      * Auto-selects `best.pt` on `exam30.py` composite score and pushes to Drive.
      * Commercial-clean: zero WorldClim, zero Japan GSI / ArcticDEM / REMA / AK IFSAR.
"""
import argparse
import copy
import glob
import json
import math
import os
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
import hybrid_hydro as HH  # noqa: E402
import level_net as LN  # noqa: E402
import level_train as LT  # noqa: E402
import lv30_inputs as I  # noqa: E402
import lv30_train as T30  # noqa: E402
import onpolicy as OP  # noqa: E402
from train_util import (  # noqa: E402
    PowerEma, batch_stream, cuda_speed, denoise_split_fp32, device,
    pull_resume_distill, sample_distill_sigma, sample_student_train,
)


@torch.no_grad()
def teacher_guided(run_t, run_g, x_t, sigma, cond_sp, cond_vec, guide, amp=False, sig_lo=0.4, sig_hi=25.0, n_fp32=None):
    """Autoguided teacher restricted to [sig_lo, sig_hi] with Split-FP32 below sigma<0.25."""
    d = denoise_split_fp32(run_t, LN.denoise, x_t, sigma, cond_sp, cond_vec, amp=amp, n_fp32=n_fp32).float()
    if run_g is not None and guide != 1.0:
        in_band = ((sigma >= sig_lo) & (sigma <= sig_hi)).float().view(-1, 1, 1, 1)
        if bool(in_band.any()):
            u = denoise_split_fp32(run_g, LN.denoise, x_t, sigma, cond_sp, cond_vec, amp=amp, n_fp32=n_fp32).float()
            d = d + in_band * (guide - 1.0) * (d - u)
    return d


def set_requires_grad(mod, flag):
    for p in mod.parameters():
        p.requires_grad_(flag)


def load_weights(path):
    sd = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict):
        if "ema" in sd and isinstance(sd["ema"], dict):
            em = sd["ema"]
            if "0.05" in em and isinstance(em["0.05"], dict):
                sd = em["0.05"]
            elif "0.1" in em and isinstance(em["0.1"], dict):
                sd = em["0.1"]
            else:
                sd = em
        elif "net" in sd and isinstance(sd["net"], dict):
            sd = sd["net"]
    return {k.replace("_orig_mod.", ""): v for k, v in sd.items()}


def exam30_score(rec: dict) -> float:
    am = float(rec.get("amount_median", 0.5))
    fl = float(rec.get("flats_median", 1.5))
    sm = float(rec.get("smoothest_q", 0.5))
    rg = float(rec.get("roughest_q", 0.5))
    kid = max(0.0, float(rec.get("kid", 1.0)))
    o35 = float(rec.get("over35_drawn", 0.0))
    o35_t = max(float(rec.get("over35_truth", 1.0)), 1.0)
    bands = rec.get("bands_median") or [0.5]
    b0 = float(bands[0]) if len(bands) else 0.5
    return round(
        2.0 * abs(am - 1.0) + 1.5 * abs(fl - 1.0) + 1.5 * abs(b0 - 1.0)
        + 1.0 * abs(sm - 1.0) + 1.0 * abs(rg - 1.0)
        + 0.5 * kid + 0.5 * abs(o35 - o35_t) / o35_t,
        5,
    )


def _decode_rel_h30(x_norm: torch.Tensor, cond_sp: torch.Tensor, meta: dict) -> torch.Tensor:
    sk_rel = cond_sp[:, 0] * float(meta["skel_div"])
    sc_w = torch.exp(cond_sp[:, 2] * 3.0)
    return sk_rel + x_norm[:, 0] * sc_w * float(meta["y_scale"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--teacher-ema", default="ema-0.1.pt")
    ap.add_argument("--guide-ema", default="")
    ap.add_argument("--guide", type=float, default=1.15)
    ap.add_argument("--packs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ect-steps", type=int, default=2500, help="Phase A ECT warm-start steps")
    ap.add_argument("--dmd-steps", type=int, default=1200, help="Phase B DMD2+GAN+DemGrad generator steps")
    ap.add_argument("--ttur", type=int, default=5, help="D-steps per G-step in Phase B (default 5:1)")
    ap.add_argument("--d-warmup", type=int, default=200, help="fake_net + disc warmup steps before Phase B G-steps")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--fake-lr", type=float, default=2e-4)
    ap.add_argument("--disc-lr", type=float, default=2e-4)
    ap.add_argument("--gan-w", type=float, default=0.008)
    ap.add_argument("--demgrad-w", type=float, default=0.0)
    ap.add_argument("--sharp-w", type=float, default=0.09, help="Slope-masked 1-pixel edge/crest sharpness weight on real paired LiDAR")
    ap.add_argument("--syn-sharp-w", type=float, default=0.06, help="Shift-invariant slope-masked 1-px sharpness weight strictly on on-policy synthetic G2 LiDAR rows")
    ap.add_argument("--sharp-min-deg", type=float, default=10.0, help="Slope threshold (deg) above which sharpness matching applies (14.0 keeps flat mesa tops clean)")
    ap.add_argument("--sharp-slope-sigma", type=float, default=2.0, help="Gaussian pre-smooth sigma (cells) for slope mask (0.5 avoids bleeding cliff energy onto narrow mesa caps)")
    ap.add_argument("--sharp-deficit-mult", type=float, default=1.5, help="Deficit multiplier in pixel_sharpness_loss (1.0 avoids peak inflation)")
    ap.add_argument("--sharp-overshoot-mult", type=float, default=1.5, help="Overshoot multiplier in pixel_sharpness_loss")
    ap.add_argument("--flat-w", type=float, default=0.22, help="Disjoint dual-bucket (<2.5 deg + 2.5-5.0 deg, local 8x8 + global) flat 1-px Laplacian quietness weight (paired + unpaired G2 synthetic)")
    ap.add_argument("--blur-prob", type=float, default=0.12, help="Coarse s240 degradation probability on real rows (overrides stale teacher meta blur_prob)")
    ap.add_argument("--scarce-share", type=float, default=0.25, help="Equal sub-family scarce cliffs/karst share (sandstone_pillars/karst_plateau/karst)")
    ap.add_argument("--anchor-w", type=float, default=0.002)
    ap.add_argument("--huber-c", type=float, default=0.03)
    ap.add_argument("--student-steps", type=int, choices=(1, 2), default=1)
    ap.add_argument("--mid-sigma", type=float, default=1.2)
    ap.add_argument("--also-eval-2step", action="store_true", help="Also run & save 2-step exam alongside 1-step")
    ap.add_argument("--g2-onpolicy-ckpt", default="", help="Optional frozen G2 checkpoint (1/2-step student OR baked multi-step teacher) for unpaired Phase B")
    ap.add_argument("--g2-guide-ckpt", default="", help="Optional G2 autoguidance checkpoint (e.g. ema-step20000.pt) when using baked multi-step G2 teacher")
    ap.add_argument("--g2-steps", type=int, default=0, help="Sampling steps for G2 synthesizer (0=auto from ckpt, e.g. 16 for baked teacher)")
    ap.add_argument("--g2-guide", type=float, default=1.25, help="Autoguidance scale when using baked multi-step G2 teacher")
    ap.add_argument("--onpolicy-prob", type=float, default=0.35, help="Fraction of Phase B batch using synthetic G2 s240")
    ap.add_argument("--exam-every", type=int, default=500)
    ap.add_argument("--exam-quick", action="store_true")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--speed", default="compile", choices=("eager", "cudnn", "cl", "compile", "compile_cl"))
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init-ect", default="", help="Optional clean Phase A student-ect.pt to start fresh Phase B (fresh fake_net=teacher, fresh disc_head, d_warmed=False)")
    ap.add_argument("--push", default="")
    ap.add_argument("--minutes", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    if a.dry_run:
        a.ect_steps = 2
        a.d_warmup = 2
        a.dmd_steps = 2
        a.ttur = 1
        a.batch = 4
        a.workers = 0
        a.log_every = 1
        a.exam_every = 0
        a.speed = "eager"
        a.amp = False

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tdir = Path(a.teacher)
    dev = device()
    torch.manual_seed(a.seed)

    tmeta = json.loads((tdir / "meta.json").read_text())
    ch = tuple(tmeta["ch"])
    blocks = tuple(tmeta["blocks"])
    td = int(tmeta["td"])
    attn_levels = tuple(tmeta["attn_levels"]) if tmeta.get("attn_levels") is not None else None
    cond_dim = int(tmeta["cond_dim"])

    def make_net():
        sp_sl = tuple(tmeta["sp_slice"]) if tmeta.get("sp_slice") is not None else None
        return LN.LevelUNet(cin=tmeta["spatial_in"], cond_dim=cond_dim, ch=ch, blocks=blocks, td=td,
                            attn=bool(tmeta["attn"]), attn_levels=attn_levels, sp_slice=sp_sl).to(dev)

    t_sd = load_weights(tdir / a.teacher_ema)
    teacher = make_net().eval()
    teacher.load_state_dict(t_sd)
    set_requires_grad(teacher, False)

    guide_net = None
    if a.guide_ema and a.guide != 1.0:
        guide_net = make_net().eval()
        gp = Path(a.guide_ema) if Path(a.guide_ema).is_file() else (tdir / a.guide_ema)
        g_sd = load_weights(gp)
        if g_sd["inp.weight"].shape[1] < int(tmeta["spatial_in"]):
            g_sd, n_gexp = LN.expand_spatial_channels_zero_init(g_sd, guide_net)
            print(f"Zero-init expanded guide_net ({n_gexp} tensors) -> cin={tmeta['spatial_in']}", flush=True)
        guide_net.load_state_dict(g_sd)
        set_requires_grad(guide_net, False)

    g2_net, g2_meta, g2_scale = None, None, None
    if a.g2_onpolicy_ckpt and Path(a.g2_onpolicy_ckpt).is_file() and a.onpolicy_prob > 0.0:
        g2_net, g2_meta, g2_scale = OP.load_frozen_g2(
            a.g2_onpolicy_ckpt, dev, guide_ckpt=a.g2_guide_ckpt or None,
            compile_for_multistep=(a.speed.startswith("compile") and int(a.g2_steps) > 2),
        )
        print(f"Loaded frozen G2 on-policy synthesizer: {a.g2_onpolicy_ckpt} (prob={a.onpolicy_prob}, steps={a.g2_steps}, guide={a.g2_guide})", flush=True)

    student = make_net()
    student.load_state_dict(t_sd)
    target_ema = copy.deepcopy(student).eval()
    set_requires_grad(target_ema, False)
    anchor_net = copy.deepcopy(student).eval()
    set_requires_grad(anchor_net, False)
    eval_ema = PowerEma(student, 0.05)

    fake_net = make_net()
    fake_net.load_state_dict(t_sd)
    tap_ch = [ch[-3], ch[-2], ch[-1]] if len(ch) >= 3 else [ch[-1]]
    disc_head = LN.MultiScaleDiscHead(tap_ch, hidden=192 if not a.dry_run else 32).to(dev)
    dem_disc = OP.DemGradDiscHead(hidden=64 if not a.dry_run else 16, ref_m=5.0).to(dev)
    unc = T30.Uncertainty().to(dev)

    opt_g = torch.optim.AdamW(list(student.parameters()) + list(unc.parameters()), lr=a.lr, betas=(0.9, 0.99))
    opt_fake = torch.optim.AdamW(fake_net.parameters(), lr=a.fake_lr, betas=(0.9, 0.99))
    opt_disc = torch.optim.AdamW(
        list(disc_head.parameters()) + list(dem_disc.parameters()),
        lr=a.disc_lr, betas=(0.5, 0.99),
    )

    meta = dict(tmeta, distilled=True, distill_method="ect+dmd2_ttur5_msgan_demgrad_onpolicy",
                teacher_ema=a.teacher_ema, guide_ema=a.guide_ema, guide=a.guide,
                student_steps=int(a.student_steps), mid_sigma=float(a.mid_sigma),
                gan_w=a.gan_w, demgrad_w=a.demgrad_w, sharp_w=a.sharp_w, syn_sharp_w=a.syn_sharp_w,
                sharp_min_deg=float(a.sharp_min_deg), sharp_slope_sigma=float(a.sharp_slope_sigma),
                sharp_deficit_mult=float(a.sharp_deficit_mult), sharp_overshoot_mult=float(a.sharp_overshoot_mult),
                flat_w=a.flat_w, anchor_w=a.anchor_w, ttur=a.ttur,
                blur_prob=float(a.blur_prob), scarce_share=float(a.scarce_share),
                g2_onpolicy=bool(g2_net is not None), onpolicy_prob=float(a.onpolicy_prob),
                g2_steps=int(a.g2_steps), g2_guide=float(a.g2_guide),
                zero_worldclim=True)
    meta_f = out / "meta.json"
    ck = out / "ckpt.pt"
    if a.resume and a.push:
        pull_resume_distill(a.push, out)
    ect_done, dmd_done, d_warmed, best_score = 0, 0, False, float("inf")
    if a.resume and ck.exists():
        st = torch.load(ck, map_location="cpu", weights_only=False)
        student.load_state_dict(st["net"])
        target_ema.load_state_dict(st["target"])
        anchor_net.load_state_dict(st["anchor"])
        eval_ema.net.load_state_dict(st["ema"])
        fake_net.load_state_dict(st["fake"])
        disc_head.load_state_dict(st["disc"])
        if a.student_steps >= 2 and float(a.mid_sigma) < 0.35:
            raise ValueError(f"--mid-sigma must be >= 0.35 for Split-FP32 parity (got {a.mid_sigma})")
        d_warmed = bool(st.get("d_warmed", False))
        dmd_done = int(st.get("dmd_done", 0))
        best_score = float(st.get("best_score", float("inf")))
        if "dem_disc" in st:
            try:
                dem_disc.load_state_dict(st["dem_disc"])
                if "opt_disc" in st:
                    opt_disc.load_state_dict(st["opt_disc"])
            except Exception as _e:
                print(f"Upgraded DemGradDiscHead detected on resume ({_e}) -> re-warming Phase B cleanly!", flush=True)
                d_warmed = False
                dmd_done = 0
                best_score = float("inf")
        else:
            print("Legacy ckpt without dem_disc -> re-warming Phase B cleanly!", flush=True)
            d_warmed = False
            dmd_done = 0
            best_score = float("inf")
        unc.load_state_dict(st["unc"])
        opt_g.load_state_dict(st["opt_g"])
        opt_fake.load_state_dict(st["opt_fake"])
        ect_done = int(st["ect_done"])
        for pg in opt_g.param_groups:
            pg["lr"] = a.lr
        for pg in opt_fake.param_groups:
            pg["lr"] = a.fake_lr
        for pg in opt_disc.param_groups:
            pg["lr"] = a.disc_lr
        print(f"resumed: ect={ect_done}/{a.ect_steps} dmd={dmd_done}/{a.dmd_steps} d_warmed={d_warmed} best={best_score} lrs=({a.lr:.1e},{a.fake_lr:.1e},{a.disc_lr:.1e})", flush=True)
    elif a.init_ect and Path(a.init_ect).is_file():
        ect_sd = load_weights(a.init_ect)
        student.load_state_dict(ect_sd)
        target_ema.load_state_dict(ect_sd)
        anchor_net.load_state_dict(ect_sd)
        eval_ema.net.load_state_dict(ect_sd)
        set_requires_grad(target_ema, False)
        set_requires_grad(anchor_net, False)
        ect_done = int(a.ect_steps)
        print(f"initialized clean Phase B from ECT: {a.init_ect} (ect={ect_done}, dmd=0, d_warmed=False)", flush=True)
    # Write authoritative current-run meta AFTER pull_resume_distill so resumed CLI updates never get overwritten!
    meta_f.write_text(json.dumps(meta, indent=1) + "\n")

    student, run_s = cuda_speed(student, a.speed)
    teacher, run_t = cuda_speed(teacher, a.speed)
    target_ema, run_tgt = cuda_speed(target_ema, a.speed)
    anchor_net, run_anc = cuda_speed(anchor_net, a.speed)
    run_g = cuda_speed(guide_net, a.speed)[1] if guide_net is not None else None
    fake_net, run_fake = cuda_speed(fake_net, a.speed)

    drop = dict(meta["drop"])
    drop["all"] = 0.0
    gen = torch.Generator(device="cpu").manual_seed(a.seed + ect_done + dmd_done)
    t_start = time.time()

    use_mesa = bool(tmeta.get("mesa_env", False) or (int(tmeta.get("spatial_in", 8)) == 10 and not tmeta.get("hybrid_hydro", False)))
    use_hybrid = bool(tmeta.get("hybrid_hydro", False) or int(tmeta.get("spatial_in", 8)) >= 11)
    assert not (use_mesa and use_hybrid), "mesa_env and hybrid_hydro are mutually exclusive"
    if a.dry_run and not glob.glob(a.packs):
        def _fake_stream():
            while True:
                base = (
                    torch.randn(a.batch, I.WIN, I.WIN),
                    torch.randn(a.batch, I.BOX240, I.BOX240) * 50.0 + 300.0,
                    torch.full((a.batch, I.BOX240, I.BOX240), 5.0),
                    torch.zeros(a.batch, I.COND_DIM),
                    torch.ones(a.batch),
                )
                if use_hybrid:
                    yield base + (
                        base[1].clone(),
                        torch.zeros(a.batch),
                        torch.randn(a.batch, I.WIN, I.WIN) * 5.0,
                        torch.full((a.batch, 2, I.WIN, I.WIN), 20, dtype=torch.uint8),
                    )
                else:
                    yield base
        stream = _fake_stream()
    else:
        packs = T30.Packs30(a.packs, mesa_pools=use_mesa)
        if use_hybrid:
            HH.warmup_jit()
        stream = batch_stream(
            lambda rng: packs.make_raw_batch(
                rng, a.batch, 0.70, 0.12, scarce_share=float(meta.get("scarce_share", 0.15)),
                hybrid_hydro=use_hybrid, blur_prob=(float(meta.get("blur_prob", 0.12)) if use_hybrid else 0.0),
            ),
            seed=a.seed + 31 * (ect_done + dmd_done), workers=a.workers,
        )

    def save():
        tmp = Path(str(ck) + ".tmp")
        torch.save({
            "net": student.state_dict(), "target": target_ema.state_dict(), "anchor": anchor_net.state_dict(),
            "ema": eval_ema.net.state_dict(), "fake": fake_net.state_dict(), "disc": disc_head.state_dict(),
            "dem_disc": dem_disc.state_dict(), "unc": unc.state_dict(), "opt_g": opt_g.state_dict(),
            "opt_fake": opt_fake.state_dict(), "opt_disc": opt_disc.state_dict(),
            "ect_done": ect_done, "dmd_done": dmd_done, "d_warmed": d_warmed,
            "best_score": best_score, "meta": meta,
        }, tmp)
        os.replace(tmp, ck)

    def fetch_batch(allow_onpolicy: bool = False):
        raw_b = next(stream)
        if use_hybrid:
            r0_c, s24_c, ar_c, cv_c, il_c, s24in_c, isdeg_c, ph_c, rd_c = raw_b
            s24_deg_g = s24in_c.to(dev, non_blocking=True)
            ph_g = ph_c.to(dev, non_blocking=True)
            rd_g = rd_c.to(dev, non_blocking=True)
        else:
            r0_c, s24_c, ar_c, cv_c, il_c = raw_b
            s24_deg_g, isdeg_c, ph_g, rd_g = None, None, None, None
        r0 = r0_c.to(dev, non_blocking=True)
        s24 = s24_c.to(dev, non_blocking=True)
        ar = ar_c.to(dev, non_blocking=True)
        cv = cv_c.to(dev, non_blocking=True)
        il = il_c.to(dev, non_blocking=True)
        B = r0.shape[0]
        # True real 30 m elevation (relative to tile mean) for unpaired DemGrad reference
        s_m_real = s24.mean((-2, -1), keepdim=True)
        h_real_clean = I.up240_t(s24 - s_m_real)[:, I.I0:I.I0 + I.WIN, I.I0:I.I0 + I.WIN] + r0

        is_syn = torch.zeros(B, device=dev, dtype=torch.bool)
        do_syn_c = torch.zeros(B, dtype=torch.bool)
        s24_in = s24
        ar_in = ar
        r0_in = r0
        s24_deg_arg = s24_deg_g
        isdeg_arg = isdeg_c
        ph_arg = ph_g
        rsdf_syn_g = None
        rd_arg = rd_g
        if allow_onpolicy and g2_net is not None and a.onpolicy_prob > 0.0:
            # Whole-batch on-policy draw (same expected fraction a.onpolicy_prob, ZERO tiny unbatched B=5 G2 calls or dynamic-shape stalls!)
            if float(torch.rand((), generator=gen)) < float(a.onpolicy_prob):
                s24_syn = OP.synthesize_g2_s240_gpu(
                    g2_net, g2_meta, g2_scale, s24, gen, amp=a.amp,
                    steps=int(a.g2_steps), guide=float(a.g2_guide),
                    fam_oh=cv[:, 6:26], use_drain=True,
                )
                s24_in = s24_syn
                s_np = s24_syn.detach().cpu().numpy()
                ar_syn = np.stack([np.log10(I.area240_m2(s_np[j])).astype(np.float32) for j in range(B)], axis=0)
                ar_in = torch.from_numpy(ar_syn).to(dev, non_blocking=True)
                sm_syn = s24_syn.mean((-2, -1), keepdim=True)
                sk_syn = I.up240_t(s24_syn - sm_syn)[:, I.I0:I.I0 + I.WIN, I.I0:I.I0 + I.WIN]
                r0_in = h_real_clean - sk_syn
                do_syn_c = torch.ones(B, dtype=torch.bool)
                is_syn = torch.ones(B, device=dev, dtype=torch.bool)
                if use_hybrid:
                    from concurrent.futures import ThreadPoolExecutor
                    cv_np = cv_c.numpy()
                    fams_syn = []
                    for j in range(B):
                        if float(cv_np[j, 25]) > 0.5:
                            fi = int(np.argmax(cv_np[j, 6:25]))
                            fams_syn.append(I.FAMILIES[fi] if float(cv_np[j, 6 + fi]) > 0.5 else "")
                        else:
                            fams_syn.append("")
                    wo_list = [
                        (int(torch.randint(-5000, 5000, (), generator=gen)), int(torch.randint(-5000, 5000, (), generator=gen)))
                        for _ in range(B)
                    ]
                    sd_list = [int(torch.randint(1, 1_000_000, (), generator=gen)) for _ in range(B)]

                    def _syn_hy(j):
                        hp_j, pr_j, _ = HH.compute_physics_prior_res_30(
                            s_np[j], family=fams_syn[j], world_origin_240=wo_list[j], seed=sd_list[j],
                            return_full=True, prior_mode="v1",
                        )
                        return pr_j, HH.extract_river_sdf_from_dem(hp_j, acc_thresh=110.0, width_px=2.0)

                    if B > 1:
                        with ThreadPoolExecutor(max_workers=min(B, 8)) as ex:
                            hy_res = list(ex.map(_syn_hy, range(B)))
                    else:
                        hy_res = [_syn_hy(0)]
                    ph_list = [r[0] for r in hy_res]
                    rs_list = [r[1] for r in hy_res]
                    s24_deg_arg = s24_syn
                    isdeg_arg = torch.ones(B)
                    ph_arg = torch.from_numpy(np.stack(ph_list, axis=0)).to(dev, non_blocking=True)
                    rsdf_syn_g = torch.from_numpy(np.stack(rs_list, axis=0)).to(dev, non_blocking=True)
                    rd_arg = None

        # Skip coarse blur ONLY on synthetic rows via per-row mask (keep full robustness on real rows!)
        y, cond_sp, cond_vec = T30.assemble_gpu_batch_30(
            r0_in, s24_in, ar_in, cv, il, meta, drop, 0.10, gen,
            blur_prob=float(meta.get("blur_prob", 0.12)), skip_deg_mask=do_syn_c,
            phys_res=ph_arg, river_sdf=rsdf_syn_g, s240_in=s24_deg_arg, is_deg_cpu=isdeg_arg, riv_dist_u8=rd_arg,
        )
        return y, cond_sp, cond_vec, il, is_syn, h_real_clean

    def run_d_step(y, cond_sp, cond_vec, is_lid, is_syn, h_real_clean, use_step2=None):
        """Pure EDM on fake_net (Split-FP32 <0.25); paired MultiScaleDiscHead (~is_syn); unpaired DemGrad on all LiDAR."""
        B = y.shape[0]
        set_requires_grad(fake_net, True)
        set_requires_grad(disc_head, True)
        set_requires_grad(dem_disc, True)
        n_st_d = (2 if use_step2 else 1) if use_step2 is not None else a.student_steps
        with torch.no_grad():
            x_gen_det, _, _ = sample_student_train(
                run_s, LN.denoise, y.shape, cond_sp, cond_vec, gen, dev, a.amp, LN.SMAX,
                student_steps=n_st_d, mid_sigma=a.mid_sigma, detach_first=True,
            )
            s_dm, nf_dm = sample_distill_sigma(B, 0.03, 25.0, dev, gen, split_cut=0.25)
            x_dm = x_gen_det + s_dm.view(-1, 1, 1, 1) * torch.randn(y.shape, generator=gen).to(dev, non_blocking=True)

        f_pred = denoise_split_fp32(run_fake, LN.denoise, x_dm, s_dm, cond_sp, cond_vec, amp=a.amp, n_fp32=nf_dm)
        w_f = ((s_dm ** 2 + 1.0) / (s_dm ** 2)).view(-1, 1, 1, 1)
        f_loss = (w_f * ((f_pred.float() - x_gen_det) ** 2)).mean()
        if torch.isfinite(f_loss):
            opt_fake.zero_grad(set_to_none=True)
            f_loss.backward()
            gn_f = float(torch.nn.utils.clip_grad_norm_(fake_net.parameters(), 1.0))
            if math.isfinite(gn_f):
                opt_fake.step()
            else:
                opt_fake.zero_grad(set_to_none=True)

        d_loss_val, dem_loss_val = 0.0, 0.0
        d_tot = None
        # 1) Paired feature PatchGAN strictly on REAL LiDAR rows (ZERO on synthetic G2 inputs!)
        lid_paired = (is_lid > 0.5) & (~is_syn)
        if int(lid_paired.sum()) >= 2 and a.gan_w > 0:
            y_l = y[lid_paired]
            xg_l = x_gen_det[lid_paired]
            csp_l = cond_sp[lid_paired]
            cv_l = cond_vec[lid_paired]
            Bl = y_l.shape[0]
            with torch.no_grad():
                u_g = torch.rand(Bl, generator=gen).to(dev, non_blocking=True)
                s_g = torch.exp(math.log(0.03) + u_g * (math.log(1.5) - math.log(0.03)))
                zg = torch.randn(y_l.shape, generator=gen).to(dev, non_blocking=True)
                _, feats_r = denoise_split_fp32(fake_net, LN.denoise, y_l + s_g.view(-1, 1, 1, 1) * zg, s_g, csp_l, cv_l, amp=a.amp, return_feats=True)
                _, feats_f = denoise_split_fp32(fake_net, LN.denoise, xg_l + s_g.view(-1, 1, 1, 1) * zg, s_g, csp_l, cv_l, amp=a.amp, return_feats=True)
                feats_r = [f.detach().float() for f in feats_r]
                feats_f = [f.detach().float() for f in feats_f]
            lr_list = disc_head(feats_r)
            lf_list = disc_head(feats_f)
            d_loss = sum(0.5 * (F.relu(1.0 - lr).mean() + F.relu(1.0 + lf).mean()) for lr, lf in zip(lr_list, lf_list)) / len(lr_list)
            d_tot = d_loss
            d_loss_val = float(d_loss.detach())

        # 2) Unpaired 3-scale log DemGrad discriminator on ALL LiDAR samples (including on-policy synthetic G2!)
        lid_any = (is_lid > 0.5)
        if int(lid_any.sum()) >= 2 and a.demgrad_w > 0:
            with torch.no_grad():
                h_gen_det = _decode_rel_h30(x_gen_det[lid_any], cond_sp[lid_any], meta)
                dg_r = dem_disc.dem_features(h_real_clean[lid_any]).detach()
                dg_f = dem_disc.dem_features(h_gen_det).detach()
            l_dem = OP.r3gan_d_loss(dem_disc, dg_r, dg_f, gamma_r12=0.5, eps_std=0.05)
            d_tot = (d_tot + 0.75 * l_dem) if d_tot is not None else (0.75 * l_dem)
            dem_loss_val = float(l_dem.detach())

        if d_tot is not None and torch.isfinite(d_tot):
            opt_disc.zero_grad(set_to_none=True)
            d_tot.backward()
            gn_d = float(torch.nn.utils.clip_grad_norm_(list(disc_head.parameters()) + list(dem_disc.parameters()), 1.0))
            if math.isfinite(gn_d):
                opt_disc.step()
            else:
                opt_disc.zero_grad(set_to_none=True)
        return float(f_loss.detach()) if torch.isfinite(f_loss) else 0.0, d_loss_val, dem_loss_val

    def check_time():
        if a.minutes and (time.time() - t_start) / 60.0 >= a.minutes:
            save()
            torch.save(eval_ema.net.state_dict(), out / "ema.pt")
            LT.push_files(a.push, [ck, meta_f, out / "ema.pt"], sync=True)
            print(f"clean chunk exit: ect={ect_done} dmd={dmd_done} after {(time.time() - t_start)/60:.1f}m", flush=True)
            return True
        return False

    if a.student_steps >= 2 and float(a.mid_sigma) < 0.35:
        raise ValueError(f"--mid-sigma must be >= 0.35 for Split-FP32 parity (got {a.mid_sigma})")

    # ==== PHASE A: ECT Warm-Start (Static-Shape Split-FP32 below sigma<0.35 -> r_sig>=0.2625 in bf16) ====
    t_log, seen_cm, nan_streak = time.time(), [], 0
    while ect_done < a.ect_steps:
        y, cond_sp, cond_vec, _, _, _ = fetch_batch(allow_onpolicy=False)
        B = y.shape[0]
        with torch.no_grad():
            n_lo = max(1, B // 8)
            sigma, nf_ect = sample_distill_sigma(B, 0.05, LN.SMAX, dev, gen, n_fp32=n_lo, split_cut=0.35)
            n_max = max(1, (B - nf_ect) // 2)
            sigma[nf_ect:nf_ect + n_max] = LN.SMAX
            if a.student_steps >= 2 and (B - nf_ect - n_max) >= 1:
                n_mid = max(1, (B - nf_ect) // 4)
                sigma[nf_ect + n_max:min(B, nf_ect + n_max + n_mid)] = float(a.mid_sigma)
            prog = min(1.0, ect_done / max(1, a.ect_steps))
            q_step = 0.25 * (0.20 ** prog)
            r_sig = (sigma * (1.0 - q_step)).clamp(min=LN.SMIN)
            x_t = y + sigma.view(-1, 1, 1, 1) * torch.randn(y.shape, generator=gen).to(dev, non_blocking=True)
            d1 = teacher_guided(run_t, run_g, x_t, sigma, cond_sp, cond_vec, a.guide, amp=a.amp, n_fp32=nf_ect)
            v1 = (x_t - d1) / sigma.view(-1, 1, 1, 1)
            x_eu = x_t + (r_sig - sigma).view(-1, 1, 1, 1) * v1
            d2 = teacher_guided(run_t, run_g, x_eu, r_sig, cond_sp, cond_vec, a.guide, amp=a.amp, n_fp32=nf_ect)
            v2 = (x_eu - d2) / r_sig.view(-1, 1, 1, 1)
            x_r = x_t + 0.5 * (r_sig - sigma).view(-1, 1, 1, 1) * (v1 + v2)
            tgt_pred = denoise_split_fp32(run_tgt, LN.denoise, x_r, r_sig, cond_sp, cond_vec, amp=a.amp, n_fp32=nf_ect).float()

        stu_pred = denoise_split_fp32(run_s, LN.denoise, x_t, sigma, cond_sp, cond_vec, amp=a.amp, n_fp32=nf_ect)
        diff = stu_pred.float() - tgt_pred
        huber = torch.sqrt(diff ** 2 + a.huber_c ** 2) - a.huber_c
        cm_per = huber.mean((1, 2, 3)) / (sigma - r_sig).clamp(min=1e-3) * sigma.clamp(max=10.0)
        u_w = unc(sigma)
        loss_cm = (cm_per / torch.exp(u_w) + u_w).mean()

        if not torch.isfinite(loss_cm):
            nan_streak += 1
            if nan_streak >= 20:
                raise RuntimeError(f"lv30_distill Phase A aborted after {nan_streak} consecutive non-finite steps")
            continue
        opt_g.zero_grad(set_to_none=True)
        loss_cm.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(list(student.parameters()) + list(unc.parameters()), 1.0))
        if not math.isfinite(gn):
            opt_g.zero_grad(set_to_none=True)
            nan_streak += 1
            if nan_streak >= 20:
                raise RuntimeError(f"lv30_distill Phase A aborted after {nan_streak} consecutive non-finite grad norms")
            continue
        nan_streak = 0
        opt_g.step()
        ect_done += 1
        with torch.no_grad():
            for pt, ps in zip(target_ema.parameters(), student.parameters()):
                pt.lerp_(ps, 0.02)
        eval_ema.update(student, ect_done)
        seen_cm.append(float(cm_per.mean().detach()))

        if ect_done % a.log_every == 0 or ect_done == a.ect_steps:
            print(f"[Phase A ECT] {ect_done:5d}/{a.ect_steps} | cm={np.mean(seen_cm):.4f} | {(time.time()-t_log):.1f}s", flush=True)
            t_log, seen_cm = time.time(), []
        if check_time():
            return

    if not d_warmed:
        anchor_net.load_state_dict(eval_ema.net.state_dict())
        set_requires_grad(anchor_net, False)
        torch.save(eval_ema.net.state_dict(), out / "student-ect.pt")
        ect_push = [ck, meta_f, out / "student-ect.pt"]
        if E30.FIX.exists() and not a.dry_run:
            eval_list = [a.student_steps] + ([2] if (a.also_eval_2step and a.student_steps == 1) else [])
            for ns_ev in eval_list:
                rec, grounds_ect = E30.evaluate(eval_ema.net, meta, dev, steps=ns_ev, quick=a.exam_quick, amp=False, mid_sigma=a.mid_sigma)
                sc = exam30_score(rec)
                rec["score"] = sc
                ef = out / f"exam-ect-{ns_ev}step.json"
                gf = out / f"grounds-ect-{ns_ev}step.npz"
                ef.write_text(json.dumps(rec, indent=1) + "\n")
                np.savez_compressed(gf, **grounds_ect)
                ect_push += [ef, gf]
                if ns_ev == a.student_steps and sc < best_score:
                    best_score = sc
                    torch.save(eval_ema.net.state_dict(), out / "best.pt")
                    ect_push.append(out / "best.pt")
                print(f"EXAM30 [ECT {ns_ev}-step] " + json.dumps({"score": sc, **{k: rec[k] for k in ("amount_median", "within_20", "flats_median", "over35_drawn", "kid")}}), flush=True)
        print(f"[Phase B] warming fake_net + MultiScaleDiscHead + DemGrad for {a.d_warmup} steps...", flush=True)
        for w_i in range(a.d_warmup):
            y, csp, cv, il, is_syn, hr = fetch_batch(allow_onpolicy=True)
            use_s2_w = (a.student_steps >= 2) and (w_i % 4 != 3)
            fl, dl, dml = run_d_step(y, csp, cv, il, is_syn, hr, use_step2=use_s2_w)
            if (w_i + 1) % max(1, a.d_warmup // 4) == 0:
                print(f"  d_warmup {w_i+1}/{a.d_warmup} | fake_edm={fl:.4f} disc={dl:.4f} dem={dml:.4f}", flush=True)
        d_warmed = True
        save()
        LT.push_files(a.push, ect_push, sync=False)

    # ==== PHASE B: Fixed-Normalizer DMD2 (5:1 TTUR, Split-FP32 <0.25) + Multi-Scale PatchGAN + Sharp/Flat ====
    t_log, nan_streak = time.time(), 0
    seen_dmd, seen_gan, seen_dem, seen_sh, seen_fl, seen_anc, seen_f, seen_d = [], [], [], [], [], [], [], []
    while dmd_done < a.dmd_steps:
        use_step2 = (a.student_steps >= 2) and (dmd_done % 4 != 3)
        for _ in range(a.ttur):
            y_d, csp_d, cv_d, il_d, syn_d, hr_d = fetch_batch(allow_onpolicy=True)
            fl, dl, _ = run_d_step(y_d, csp_d, cv_d, il_d, syn_d, hr_d, use_step2=use_step2)
            seen_f.append(fl)
            seen_d.append(dl)

        y, cond_sp, cond_vec, is_lid, is_syn, h_real_clean = fetch_batch(allow_onpolicy=True)
        B = y.shape[0]
        set_requires_grad(fake_net, False)
        set_requires_grad(disc_head, False)
        set_requires_grad(dem_disc, False)
        x_gen, x_in_anc, sig_anc = sample_student_train(
            run_s, LN.denoise, y.shape, cond_sp, cond_vec, gen, dev, a.amp, LN.SMAX,
            student_steps=(2 if use_step2 else 1), mid_sigma=a.mid_sigma, detach_first=False,
        )

        # 2a) Fixed-normalizer DMD2 on ALL rows (real + on-policy G2 synthetic!) with Split-FP32 <0.25
        with torch.no_grad():
            s_dm, nf_dm = sample_distill_sigma(B, 0.03, 25.0, dev, gen, split_cut=0.25)
            z_dm = torch.randn(y.shape, generator=gen).to(dev, non_blocking=True)
            x_dm = x_gen.detach() + s_dm.view(-1, 1, 1, 1) * z_dm
            d_real = teacher_guided(run_t, run_g, x_dm, s_dm, cond_sp, cond_vec, a.guide, amp=a.amp, n_fp32=nf_dm)
            d_fake = denoise_split_fp32(run_fake, LN.denoise, x_dm, s_dm, cond_sp, cond_vec, amp=a.amp, n_fp32=nf_dm).float()
            norm = (x_gen.detach() - d_real).abs().mean((1, 2, 3), keepdim=True).clamp(min=0.05)
            grad_dm = ((d_fake - d_real) / norm).clamp(-5.0, 5.0)
            dmd_tgt = (x_gen.detach() - grad_dm).detach()
        loss_dmd = 0.5 * ((x_gen - dmd_tgt) ** 2).mean()

        # 2b) Paired multi-scale PatchGAN strictly on REAL LiDAR rows (~is_syn) with Split-FP32 <0.25
        loss_gan = torch.zeros((), device=dev)
        lid_paired = (is_lid > 0.5) & (~is_syn)
        if int(lid_paired.sum()) >= 2 and a.gan_w > 0:
            xg_l = x_gen[lid_paired]
            csp_l = cond_sp[lid_paired]
            cv_l = cond_vec[lid_paired]
            Bl = xg_l.shape[0]
            u_g = torch.rand(Bl, generator=gen).to(dev, non_blocking=True)
            s_g = torch.exp(math.log(0.03) + u_g * (math.log(1.5) - math.log(0.03)))
            zg = torch.randn(xg_l.shape, generator=gen).to(dev, non_blocking=True)
            _, feats_g = denoise_split_fp32(fake_net, LN.denoise, xg_l + s_g.view(-1, 1, 1, 1) * zg, s_g, csp_l, cv_l, amp=a.amp, return_feats=True)
            lg_list = disc_head([f.float() for f in feats_g])
            loss_gan = sum(-lg.mean() for lg in lg_list) / len(lg_list)

        # 2c) Optional DemGrad + slope-masked (>=15 deg) sharpness + localized dual-bucket (<2.5 & 2.5-7.5 deg) flat quietness
        loss_dem = torch.zeros((), device=dev)
        loss_sharp = torch.zeros((), device=dev)
        loss_syn_sharp = torch.zeros((), device=dev)
        loss_flat = torch.zeros((), device=dev)
        lid_any = (is_lid > 0.5)
        dx_m = float(meta.get("dx", I.DX))
        if int(lid_any.sum()) >= 2 and a.demgrad_w > 0:
            h_gen_l = _decode_rel_h30(x_gen[lid_any], cond_sp[lid_any], meta)
            with torch.no_grad():
                lr_dem = [l.detach() for l in dem_disc(dem_disc.dem_features(h_real_clean[lid_any]))]
            lf_dem = dem_disc(dem_disc.dem_features(h_gen_l))
            loss_dem = OP.r3gan_g_loss(lr_dem, lf_dem)
        if int(lid_paired.sum()) >= 2 and (a.sharp_w > 0 or a.flat_w > 0):
            h_gen_p = _decode_rel_h30(x_gen[lid_paired], cond_sp[lid_paired], meta)
            h_real_p = h_real_clean[lid_paired]
            if a.sharp_w > 0:
                loss_sharp = OP.pixel_sharpness_loss(
                    h_gen_p, h_real_p, scale_ref=0.25,
                    deficit_mult=float(a.sharp_deficit_mult), overshoot_mult=float(a.sharp_overshoot_mult),
                    dx=dx_m, min_deg=float(a.sharp_min_deg), slope_sigma=float(a.sharp_slope_sigma), unpaired=False,
                )
            if a.flat_w > 0:
                loss_flat = (
                    OP.flat_quietness_loss(h_gen_p, h_real_p, dx=dx_m, min_deg=0.0, max_deg=2.5, eps=0.03, unpaired=False, overshoot_mult=1.8, local_w=0.5)
                    + OP.flat_quietness_loss(h_gen_p, h_real_p, dx=dx_m, min_deg=2.5, max_deg=5.0, eps=0.03, unpaired=False, overshoot_mult=1.8, local_w=0.5)
                )
        lid_syn = (is_lid > 0.5) & is_syn
        if int(lid_syn.sum()) >= 2 and (a.syn_sharp_w > 0 or a.flat_w > 0):
            h_gen_s = _decode_rel_h30(x_gen[lid_syn], cond_sp[lid_syn], meta)
            syn_frac = lid_syn.float().mean()
            if a.syn_sharp_w > 0:
                loss_syn_sharp = syn_frac * OP.pixel_sharpness_loss(
                    h_gen_s, h_real_clean[lid_syn], scale_ref=0.25,
                    deficit_mult=float(a.sharp_deficit_mult), overshoot_mult=float(a.sharp_overshoot_mult),
                    dx=dx_m, min_deg=float(a.sharp_min_deg), slope_sigma=float(a.sharp_slope_sigma), unpaired=True,
                )
            if a.flat_w > 0:
                loss_flat = loss_flat + syn_frac * (
                    OP.flat_quietness_loss(h_gen_s, h_real_clean[lid_syn], dx=dx_m, min_deg=0.0, max_deg=2.5, eps=0.03, unpaired=True, overshoot_mult=1.8, local_w=0.5)
                    + OP.flat_quietness_loss(h_gen_s, h_real_clean[lid_syn], dx=dx_m, min_deg=2.5, max_deg=5.0, eps=0.03, unpaired=True, overshoot_mult=1.8, local_w=0.5)
                )

        # 2d) Matched-step anchor against Phase A geometry
        nf_anc = B if (use_step2 and float(a.mid_sigma) < 0.25) else 0
        with torch.no_grad():
            x_anc = denoise_split_fp32(run_anc, LN.denoise, x_in_anc, sig_anc, cond_sp, cond_vec, amp=a.amp, n_fp32=nf_anc).float()
        da = x_gen - x_anc
        loss_anc = (torch.sqrt(da ** 2 + a.huber_c ** 2) - a.huber_c).mean()

        loss_g = (
            loss_dmd + a.gan_w * loss_gan + a.demgrad_w * loss_dem
            + a.sharp_w * loss_sharp + a.syn_sharp_w * loss_syn_sharp + a.flat_w * loss_flat + a.anchor_w * loss_anc
        )
        if not torch.isfinite(loss_g):
            nan_streak += 1
            if nan_streak >= 20:
                raise RuntimeError(f"lv30_distill Phase B aborted after {nan_streak} consecutive non-finite steps")
            continue
        opt_g.zero_grad(set_to_none=True)
        loss_g.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0))
        if not math.isfinite(gn):
            opt_g.zero_grad(set_to_none=True)
            nan_streak += 1
            if nan_streak >= 20:
                raise RuntimeError(f"lv30_distill Phase B aborted after {nan_streak} consecutive non-finite grad norms")
            continue
        nan_streak = 0
        opt_g.step()
        dmd_done += 1
        eval_ema.update(student, ect_done + dmd_done)

        seen_dmd.append(float(loss_dmd.detach()))
        seen_gan.append(float(loss_gan.detach()))
        seen_dem.append(float(loss_dem.detach()))
        seen_sh.append(float(loss_sharp.detach()))
        seen_fl.append(float(loss_flat.detach()))
        seen_anc.append(float(loss_anc.detach()))

        if dmd_done % a.log_every == 0 or dmd_done == a.dmd_steps:
            print(f"[Phase B DMD2+GAN] G={dmd_done:4d}/{a.dmd_steps} | dmd={np.mean(seen_dmd):.4f} "
                  f"gan={np.mean(seen_gan):+.3f} sh={np.mean(seen_sh):.3f} fl={np.mean(seen_fl):.3f} anc={np.mean(seen_anc):.4f} | "
                  f"fake={np.mean(seen_f):.4f} disc={np.mean(seen_d):.4f} | {(time.time()-t_log):.1f}s", flush=True)
            t_log = time.time()
            seen_dmd, seen_gan, seen_dem, seen_sh, seen_fl, seen_anc, seen_f, seen_d = [], [], [], [], [], [], [], []

        if a.exam_every and (dmd_done % a.exam_every == 0 or dmd_done == a.dmd_steps):
            sp = out / f"student-g{dmd_done}.pt"
            torch.save(eval_ema.net.state_dict(), sp)
            torch.save(eval_ema.net.state_dict(), out / "ema.pt")
            pushed = [ck, meta_f, sp, out / "ema.pt"]
            if E30.FIX.exists():
                eval_list = [a.student_steps] + ([2] if (a.also_eval_2step and a.student_steps == 1) else [])
                for ns_ev in eval_list:
                    t_e = time.time()
                    rec, grounds_g = E30.evaluate(eval_ema.net, meta, dev, steps=ns_ev, quick=a.exam_quick, amp=False, mid_sigma=a.mid_sigma)
                    sc = exam30_score(rec)
                    rec["g_step"] = dmd_done
                    rec["score"] = sc
                    rec["seconds"] = round(time.time() - t_e, 1)
                    ef = out / f"exam-g{dmd_done}-{ns_ev}step.json"
                    ef.write_text(json.dumps(rec, indent=1) + "\n")
                    gf = out / f"grounds-g{dmd_done}-{ns_ev}step.npz"
                    np.savez_compressed(gf, **grounds_g)
                    pushed += [ef, gf]
                    if ns_ev == a.student_steps and sc < best_score:
                        best_score = sc
                        torch.save(eval_ema.net.state_dict(), out / "best.pt")
                        pushed.append(out / "best.pt")
                    print(f"EXAM30 [{ns_ev}-step G={dmd_done}] " + json.dumps({
                        "score": sc, "best": best_score,
                        "am": rec["amount_median"], "w20": rec["within_20"], "of": rec["lidar_windows"],
                        "flats": rec["flats_median"], "sm": rec["smoothest_q"], "rg": rec["roughest_q"],
                        "o35": rec["over35_drawn"], "o35_t": rec["over35_truth"], "kid": rec["kid"],
                        "seam": rec.get("seam_probe"), "dial": rec.get("dial_probe"),
                        "spline": rec.get("spline_probe"), "sec": rec["seconds"],
                    }), flush=True)
            save()
            LT.push_files(a.push, pushed, sync=(dmd_done == a.dmd_steps))

        if check_time():
            return

    save()
    if not (out / "best.pt").exists():
        torch.save(eval_ema.net.state_dict(), out / "best.pt")
    print(f"lv30_distill DONE | ect={ect_done} dmd={dmd_done} best={best_score}", flush=True)


if __name__ == "__main__":
    main()
