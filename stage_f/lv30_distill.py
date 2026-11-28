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
import level_net as LN  # noqa: E402
import level_train as LT  # noqa: E402
import lv30_inputs as I  # noqa: E402
import lv30_train as T30  # noqa: E402
import onpolicy as OP  # noqa: E402
from train_util import PowerEma, batch_stream, cuda_speed, device, pull_resume_distill  # noqa: E402


@torch.no_grad()
def teacher_guided(run_t, run_g, x_t, sigma, cond_sp, cond_vec, guide, amp=False, sig_lo=0.4, sig_hi=25.0):
    """Autoguided teacher restricted to [sig_lo, sig_hi]."""
    dev = x_t.device
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type in ("cuda", "cpu")):
        d = LN.denoise(run_t, x_t, sigma, cond_sp, cond_vec).float()
        if run_g is not None and guide != 1.0:
            in_band = ((sigma >= sig_lo) & (sigma <= sig_hi)).float().view(-1, 1, 1, 1)
            if in_band.any():
                u = LN.denoise(run_g, x_t, sigma, cond_sp, cond_vec).float()
                d = d + in_band * (guide - 1.0) * (d - u)
    return d


def set_requires_grad(mod, flag):
    for p in mod.parameters():
        p.requires_grad_(flag)


def load_weights(path):
    sd = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(sd, dict):
        if "ema" in sd and isinstance(sd["ema"], dict):
            return sd["ema"].get("0.05", sd["ema"]) if "0.05" in sd["ema"] else sd["ema"]
        if "net" in sd and isinstance(sd["net"], dict):
            return sd["net"]
    return {k.replace("_orig_mod.", ""): v for k, v in sd.items()}


def exam30_score(rec: dict) -> float:
    am = float(rec.get("amount_median", 0.5))
    fl = float(rec.get("flats_median", 1.5))
    sm = float(rec.get("smoothest_q", 0.5))
    rg = float(rec.get("roughest_q", 0.5))
    kid = max(0.0, float(rec.get("kid", 1.0)))
    o35 = float(rec.get("over35_drawn", 0.0))
    o35_t = max(float(rec.get("over35_truth", 1.0)), 1.0)
    return round(
        2.0 * abs(am - 1.0) + 1.5 * abs(fl - 1.0) + 1.0 * abs(sm - 1.0)
        + 1.0 * abs(rg - 1.0) + 0.5 * kid + 0.5 * abs(o35 - o35_t) / o35_t,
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
    ap.add_argument("--guide", type=float, default=1.25)
    ap.add_argument("--packs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ect-steps", type=int, default=3000, help="Phase A ECT warm-start steps")
    ap.add_argument("--dmd-steps", type=int, default=1500, help="Phase B DMD2+GAN+DemGrad generator steps")
    ap.add_argument("--ttur", type=int, default=5, help="D-steps per G-step in Phase B (default 5:1)")
    ap.add_argument("--d-warmup", type=int, default=200, help="fake_net + disc warmup steps before Phase B G-steps")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--fake-lr", type=float, default=2e-4)
    ap.add_argument("--disc-lr", type=float, default=2e-4)
    ap.add_argument("--gan-w", type=float, default=0.02)
    ap.add_argument("--demgrad-w", type=float, default=0.02)
    ap.add_argument("--sharp-w", type=float, default=0.12, help="Asymmetric 1-pixel edge/crest sharpness weight (unpaired-safe)")
    ap.add_argument("--anchor-w", type=float, default=0.05)
    ap.add_argument("--huber-c", type=float, default=0.03)
    ap.add_argument("--g2-onpolicy-ckpt", default="", help="Optional frozen G2 v2 1-step student for unpaired Phase B")
    ap.add_argument("--onpolicy-prob", type=float, default=0.35, help="Fraction of Phase B batch using synthetic G2 s240")
    ap.add_argument("--exam-every", type=int, default=500)
    ap.add_argument("--exam-quick", action="store_true")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--speed", default="compile", choices=("eager", "cudnn", "cl", "compile", "compile_cl"))
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--resume", action="store_true")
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
        return LN.LevelUNet(cin=tmeta["spatial_in"], cond_dim=cond_dim, ch=ch, blocks=blocks, td=td,
                            attn=bool(tmeta["attn"]), attn_levels=attn_levels).to(dev)

    t_sd = load_weights(tdir / a.teacher_ema)
    teacher = make_net().eval()
    teacher.load_state_dict(t_sd)
    set_requires_grad(teacher, False)

    guide_net = None
    if a.guide_ema and a.guide != 1.0:
        guide_net = make_net().eval()
        guide_net.load_state_dict(load_weights(tdir / a.guide_ema))
        set_requires_grad(guide_net, False)

    g2_net, g2_meta, g2_scale = None, None, None
    if a.g2_onpolicy_ckpt and Path(a.g2_onpolicy_ckpt).is_file() and a.onpolicy_prob > 0.0:
        g2_net, g2_meta, g2_scale = OP.load_frozen_g2(a.g2_onpolicy_ckpt, dev)
        print(f"Loaded frozen G2 on-policy synthesizer: {a.g2_onpolicy_ckpt} (prob={a.onpolicy_prob})", flush=True)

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
                gan_w=a.gan_w, demgrad_w=a.demgrad_w, anchor_w=a.anchor_w, ttur=a.ttur,
                g2_onpolicy=bool(g2_net is not None), onpolicy_prob=float(a.onpolicy_prob),
                zero_worldclim=True)
    meta_f = out / "meta.json"
    meta_f.write_text(json.dumps(meta, indent=1) + "\n")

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
        if "dem_disc" in st:
            dem_disc.load_state_dict(st["dem_disc"])
        unc.load_state_dict(st["unc"])
        opt_g.load_state_dict(st["opt_g"])
        opt_fake.load_state_dict(st["opt_fake"])
        if "opt_disc" in st and "dem_disc" in st:
            opt_disc.load_state_dict(st["opt_disc"])
        ect_done = int(st["ect_done"])
        dmd_done = int(st["dmd_done"])
        d_warmed = bool(st.get("d_warmed", False))
        best_score = float(st.get("best_score", float("inf")))
        print(f"resumed: ect={ect_done}/{a.ect_steps} dmd={dmd_done}/{a.dmd_steps} d_warmed={d_warmed} best={best_score}", flush=True)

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

    if a.dry_run and not glob.glob(a.packs):
        def _fake_stream():
            while True:
                yield (
                    torch.randn(a.batch, I.WIN, I.WIN),
                    torch.randn(a.batch, I.BOX240, I.BOX240) * 50.0 + 300.0,
                    torch.full((a.batch, I.BOX240, I.BOX240), 5.0),
                    torch.zeros(a.batch, I.COND_DIM),
                    torch.ones(a.batch),
                )
        stream = _fake_stream()
    else:
        packs = T30.Packs30(a.packs)
        stream = batch_stream(lambda rng: packs.make_raw_batch(rng, a.batch, 0.70, 0.12),
                              seed=a.seed + 31 * (ect_done + dmd_done), workers=a.workers)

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
        r0_c, s24_c, ar_c, cv_c, il_c = next(stream)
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
        s24_in = s24
        if allow_onpolicy and g2_net is not None and a.onpolicy_prob > 0.0:
            do_syn = torch.rand(B, generator=gen).to(dev, non_blocking=True) < float(a.onpolicy_prob)
            if do_syn.any():
                s24_in = s24.clone()
                s24_in[do_syn] = OP.synthesize_g2_s240_gpu(g2_net, g2_meta, g2_scale, s24[do_syn], gen, amp=a.amp)
                is_syn = do_syn

        y, cond_sp, cond_vec = T30.assemble_gpu_batch_30(
            r0, s24_in, ar, cv, il, meta, drop, 0.10, gen,
            blur_prob=(0.0 if (is_syn.all()) else meta.get("blur_prob", 0.30)),
        )
        return y, cond_sp, cond_vec, il, is_syn, h_real_clean

    def run_d_step(y, cond_sp, cond_vec, is_lid, is_syn, h_real_clean):
        """Pure EDM on fake_net; paired MultiScaleDiscHead on real LiDAR (~is_syn); unpaired DemGrad on all LiDAR."""
        B = y.shape[0]
        set_requires_grad(fake_net, True)
        set_requires_grad(disc_head, True)
        set_requires_grad(dem_disc, True)
        with torch.no_grad():
            z_gen = torch.randn(y.shape, generator=gen).to(dev, non_blocking=True)
            s_max = torch.full((B,), LN.SMAX, device=dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=a.amp and dev.type in ("cuda", "cpu")):
                x_gen_det = LN.denoise(run_s, z_gen * LN.SMAX, s_max, cond_sp, cond_vec).float()
            u_dm = torch.rand(B, generator=gen).to(dev, non_blocking=True)
            s_dm = torch.exp(math.log(0.03) + u_dm * (math.log(25.0) - math.log(0.03)))
            x_dm = x_gen_det + s_dm.view(-1, 1, 1, 1) * torch.randn(y.shape, generator=gen).to(dev, non_blocking=True)

        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=a.amp and dev.type in ("cuda", "cpu")):
            f_pred = LN.denoise(run_fake, x_dm, s_dm, cond_sp, cond_vec)
        w_f = ((s_dm ** 2 + 1.0) / (s_dm ** 2)).view(-1, 1, 1, 1)
        f_loss = (w_f * ((f_pred.float() - x_gen_det) ** 2)).mean()
        opt_fake.zero_grad(set_to_none=True)
        f_loss.backward()
        torch.nn.utils.clip_grad_norm_(fake_net.parameters(), 1.0)
        opt_fake.step()

        d_loss_val, dem_loss_val = 0.0, 0.0
        d_tot = None
        # 1) Paired feature PatchGAN strictly on REAL LiDAR rows (ZERO on synthetic G2 inputs!)
        lid_paired = (is_lid > 0.5) & (~is_syn)
        if lid_paired.sum() >= 2 and a.gan_w > 0:
            y_l = y[lid_paired]
            xg_l = x_gen_det[lid_paired]
            csp_l = cond_sp[lid_paired]
            cv_l = cond_vec[lid_paired]
            Bl = y_l.shape[0]
            with torch.no_grad():
                u_g = torch.rand(Bl, generator=gen).to(dev, non_blocking=True)
                s_g = torch.exp(math.log(0.05) + u_g * (math.log(1.5) - math.log(0.05)))
                zg = torch.randn(y_l.shape, generator=gen).to(dev, non_blocking=True)
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=a.amp and dev.type in ("cuda", "cpu")):
                    _, feats_r = LN.denoise(fake_net, y_l + s_g.view(-1, 1, 1, 1) * zg, s_g, csp_l, cv_l, return_feats=True)
                    _, feats_f = LN.denoise(fake_net, xg_l + s_g.view(-1, 1, 1, 1) * zg, s_g, csp_l, cv_l, return_feats=True)
                feats_r = [f.detach().float() for f in feats_r]
                feats_f = [f.detach().float() for f in feats_f]
            lr_list = disc_head(feats_r)
            lf_list = disc_head(feats_f)
            d_loss = sum(0.5 * (F.relu(1.0 - lr).mean() + F.relu(1.0 + lf).mean()) for lr, lf in zip(lr_list, lf_list)) / len(lr_list)
            d_tot = d_loss
            d_loss_val = float(d_loss.detach())

        # 2) Unpaired 2-scale log DemGrad discriminator on ALL LiDAR samples (including on-policy synthetic G2!)
        lid_any = (is_lid > 0.5)
        if lid_any.sum() >= 2 and a.demgrad_w > 0:
            with torch.no_grad():
                h_gen_det = _decode_rel_h30(x_gen_det[lid_any], cond_sp[lid_any], meta)
                dg_r = dem_disc.dem_features(h_real_clean[lid_any]).detach()
                dg_f = dem_disc.dem_features(h_gen_det).detach()
            l_dem = OP.r3gan_d_loss(dem_disc, dg_r, dg_f, gamma_r12=0.5, eps_std=0.05)
            d_tot = (d_tot + 0.75 * l_dem) if d_tot is not None else (0.75 * l_dem)
            dem_loss_val = float(l_dem.detach())

        if d_tot is not None:
            opt_disc.zero_grad(set_to_none=True)
            d_tot.backward()
            torch.nn.utils.clip_grad_norm_(list(disc_head.parameters()) + list(dem_disc.parameters()), 1.0)
            opt_disc.step()
        return float(f_loss.detach()), d_loss_val, dem_loss_val

    def check_time():
        if a.minutes and (time.time() - t_start) / 60.0 >= a.minutes:
            save()
            torch.save(eval_ema.net.state_dict(), out / "ema.pt")
            LT.push_files(a.push, [ck, meta_f, out / "ema.pt"], sync=True)
            print(f"clean chunk exit: ect={ect_done} dmd={dmd_done} after {(time.time() - t_start)/60:.1f}m", flush=True)
            return True
        return False

    # ==== PHASE A: ECT Warm-Start ====
    t_log, seen_cm = time.time(), []
    while ect_done < a.ect_steps:
        y, cond_sp, cond_vec, _, _, _ = fetch_batch(allow_onpolicy=False)
        B = y.shape[0]
        with torch.no_grad():
            u_t = torch.rand(B, generator=gen).to(dev, non_blocking=True)
            sigma = torch.exp(math.log(0.05) + u_t * (math.log(LN.SMAX) - math.log(0.05)))
            sigma[:max(1, B // 2)] = LN.SMAX
            prog = min(1.0, ect_done / max(1, a.ect_steps))
            q_step = 0.25 * (0.20 ** prog)
            r_sig = (sigma * (1.0 - q_step)).clamp(min=LN.SMIN)
            x_t = y + sigma.view(-1, 1, 1, 1) * torch.randn(y.shape, generator=gen).to(dev, non_blocking=True)
            d1 = teacher_guided(run_t, run_g, x_t, sigma, cond_sp, cond_vec, a.guide, amp=a.amp)
            v1 = (x_t - d1) / sigma.view(-1, 1, 1, 1)
            x_eu = x_t + (r_sig - sigma).view(-1, 1, 1, 1) * v1
            d2 = teacher_guided(run_t, run_g, x_eu, r_sig, cond_sp, cond_vec, a.guide, amp=a.amp)
            v2 = (x_eu - d2) / r_sig.view(-1, 1, 1, 1)
            x_r = x_t + 0.5 * (r_sig - sigma).view(-1, 1, 1, 1) * (v1 + v2)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=a.amp and dev.type in ("cuda", "cpu")):
                tgt_pred = LN.denoise(run_tgt, x_r, r_sig, cond_sp, cond_vec).float()

        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=a.amp and dev.type in ("cuda", "cpu")):
            stu_pred = LN.denoise(run_s, x_t, sigma, cond_sp, cond_vec)
        diff = stu_pred.float() - tgt_pred
        huber = torch.sqrt(diff ** 2 + a.huber_c ** 2) - a.huber_c
        cm_per = huber.mean((1, 2, 3)) / (sigma - r_sig).clamp(min=1e-3) * sigma.clamp(max=10.0)
        u_w = unc(sigma)
        loss_cm = (cm_per / torch.exp(u_w) + u_w).mean()

        if not torch.isfinite(loss_cm):
            continue
        opt_g.zero_grad(set_to_none=True)
        loss_cm.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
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
        if E30.FIX.exists() and not a.dry_run:
            rec, grounds_ect = E30.evaluate(eval_ema.net, meta, dev, steps=1, quick=a.exam_quick, amp=False)
            sc = exam30_score(rec)
            rec["score"] = sc
            (out / "exam-ect-1step.json").write_text(json.dumps(rec, indent=1) + "\n")
            np.savez_compressed(out / "grounds-ect-1step.npz", **grounds_ect)
            if sc < best_score:
                best_score = sc
                torch.save(eval_ema.net.state_dict(), out / "best.pt")
            print("EXAM30 [ECT 1-step] " + json.dumps({"score": sc, **{k: rec[k] for k in ("amount_median", "within_20", "flats_median", "over35_drawn", "kid")}}), flush=True)
        print(f"[Phase B] warming fake_net + MultiScaleDiscHead + DemGrad for {a.d_warmup} steps...", flush=True)
        for w_i in range(a.d_warmup):
            y, csp, cv, il, is_syn, hr = fetch_batch(allow_onpolicy=True)
            fl, dl, dml = run_d_step(y, csp, cv, il, is_syn, hr)
            if (w_i + 1) % max(1, a.d_warmup // 4) == 0:
                print(f"  d_warmup {w_i+1}/{a.d_warmup} | fake_edm={fl:.4f} disc={dl:.4f} dem={dml:.4f}", flush=True)
        d_warmed = True
        save()
        ect_push = [ck, meta_f, out / "student-ect.pt"]
        for p_opt in (out / "best.pt", out / "exam-ect-1step.json", out / "grounds-ect-1step.npz"):
            if p_opt.exists():
                ect_push.append(p_opt)
        LT.push_files(a.push, ect_push, sync=False)

    # ==== PHASE B: Fixed-Normalizer DMD2 (5:1 TTUR) + Detached Multi-Scale PatchGAN + Unpaired DemGrad ====
    t_log = time.time()
    seen_dmd, seen_gan, seen_dem, seen_anc, seen_f, seen_d = [], [], [], [], [], []
    while dmd_done < a.dmd_steps:
        for _ in range(a.ttur):
            y_d, csp_d, cv_d, il_d, syn_d, hr_d = fetch_batch(allow_onpolicy=True)
            fl, dl, _ = run_d_step(y_d, csp_d, cv_d, il_d, syn_d, hr_d)
            seen_f.append(fl)
            seen_d.append(dl)

        y, cond_sp, cond_vec, is_lid, is_syn, h_real_clean = fetch_batch(allow_onpolicy=True)
        B = y.shape[0]
        set_requires_grad(fake_net, False)
        set_requires_grad(disc_head, False)
        set_requires_grad(dem_disc, False)
        z_gen = torch.randn(y.shape, generator=gen).to(dev, non_blocking=True)
        s_max = torch.full((B,), LN.SMAX, device=dev)

        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=a.amp and dev.type in ("cuda", "cpu")):
            x_gen = LN.denoise(run_s, z_gen * LN.SMAX, s_max, cond_sp, cond_vec).float()

        # 2a) Fixed-normalizer DMD2 on ALL rows (real + on-policy G2 synthetic!)
        with torch.no_grad():
            u_dm = torch.rand(B, generator=gen).to(dev, non_blocking=True)
            s_dm = torch.exp(math.log(0.03) + u_dm * (math.log(25.0) - math.log(0.03)))
            z_dm = torch.randn(y.shape, generator=gen).to(dev, non_blocking=True)
            x_dm = x_gen.detach() + s_dm.view(-1, 1, 1, 1) * z_dm
            d_real = teacher_guided(run_t, run_g, x_dm, s_dm, cond_sp, cond_vec, a.guide, amp=a.amp)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=a.amp and dev.type in ("cuda", "cpu")):
                d_fake = LN.denoise(run_fake, x_dm, s_dm, cond_sp, cond_vec).float()
            norm = (x_gen.detach() - d_real).abs().mean((1, 2, 3), keepdim=True).clamp(min=0.05)
            grad_dm = ((d_fake - d_real) / norm).clamp(-5.0, 5.0)
            dmd_tgt = (x_gen.detach() - grad_dm).detach()
        loss_dmd = 0.5 * ((x_gen - dmd_tgt) ** 2).mean()

        # 2b) Paired multi-scale PatchGAN strictly on REAL LiDAR rows (~is_syn)
        loss_gan = torch.zeros((), device=dev)
        lid_paired = (is_lid > 0.5) & (~is_syn)
        if lid_paired.sum() >= 2 and a.gan_w > 0:
            xg_l = x_gen[lid_paired]
            csp_l = cond_sp[lid_paired]
            cv_l = cond_vec[lid_paired]
            Bl = xg_l.shape[0]
            u_g = torch.rand(Bl, generator=gen).to(dev, non_blocking=True)
            s_g = torch.exp(math.log(0.03) + u_g * (math.log(1.5) - math.log(0.03)))
            zg = torch.randn(xg_l.shape, generator=gen).to(dev, non_blocking=True)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=a.amp and dev.type in ("cuda", "cpu")):
                _, feats_g = LN.denoise(fake_net, xg_l + s_g.view(-1, 1, 1, 1) * zg, s_g, csp_l, cv_l, return_feats=True)
            lg_list = disc_head([f.float() for f in feats_g])
            loss_gan = sum(-lg.mean() for lg in lg_list) / len(lg_list)

        # 2c) Unpaired 3-scale log DemGrad + asymmetric 1-px sharpness on ALL LiDAR rows (real + on-policy G2!)
        loss_dem = torch.zeros((), device=dev)
        loss_sharp = torch.zeros((), device=dev)
        lid_any = (is_lid > 0.5)
        if lid_any.sum() >= 2 and (a.demgrad_w > 0 or a.sharp_w > 0):
            h_gen_l = _decode_rel_h30(x_gen[lid_any], cond_sp[lid_any], meta)
            if a.demgrad_w > 0:
                with torch.no_grad():
                    lr_dem = [l.detach() for l in dem_disc(dem_disc.dem_features(h_real_clean[lid_any]))]
                lf_dem = dem_disc(dem_disc.dem_features(h_gen_l))
                loss_dem = OP.r3gan_g_loss(lr_dem, lf_dem)
            if a.sharp_w > 0:
                loss_sharp = OP.pixel_sharpness_loss(h_gen_l, h_real_clean[lid_any], scale_ref=5.0, deficit_mult=1.8)

        # 2d) Fixed-SMAX anchor against Phase A geometry
        with torch.no_grad():
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=a.amp and dev.type in ("cuda", "cpu")):
                x_anc = LN.denoise(run_anc, z_gen * LN.SMAX, s_max, cond_sp, cond_vec).float()
        da = x_gen - x_anc
        loss_anc = (torch.sqrt(da ** 2 + a.huber_c ** 2) - a.huber_c).mean()

        loss_g = loss_dmd + a.gan_w * loss_gan + a.demgrad_w * loss_dem + a.sharp_w * loss_sharp + a.anchor_w * loss_anc
        if not torch.isfinite(loss_g):
            continue
        opt_g.zero_grad(set_to_none=True)
        loss_g.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt_g.step()
        dmd_done += 1
        eval_ema.update(student, ect_done + dmd_done)

        seen_dmd.append(float(loss_dmd.detach()))
        seen_gan.append(float(loss_gan.detach()))
        seen_dem.append(float(loss_dem.detach()))
        seen_anc.append(float(loss_anc.detach()))

        if dmd_done % a.log_every == 0 or dmd_done == a.dmd_steps:
            print(f"[Phase B DMD2+GAN+DemGrad] G={dmd_done:4d}/{a.dmd_steps} | dmd={np.mean(seen_dmd):.4f} "
                  f"gan={np.mean(seen_gan):+.3f} dem={np.mean(seen_dem):.3f} anc={np.mean(seen_anc):.4f} | "
                  f"fake={np.mean(seen_f):.4f} disc={np.mean(seen_d):.4f} | {(time.time()-t_log):.1f}s", flush=True)
            t_log = time.time()
            seen_dmd, seen_gan, seen_dem, seen_anc, seen_f, seen_d = [], [], [], [], [], []

        if a.exam_every and (dmd_done % a.exam_every == 0 or dmd_done == a.dmd_steps):
            save()
            sp = out / f"student-g{dmd_done}.pt"
            torch.save(eval_ema.net.state_dict(), sp)
            torch.save(eval_ema.net.state_dict(), out / "ema.pt")
            pushed = [ck, meta_f, sp, out / "ema.pt"]
            if E30.FIX.exists():
                t_e = time.time()
                rec, grounds_g = E30.evaluate(eval_ema.net, meta, dev, steps=1, quick=a.exam_quick, amp=False)
                sc = exam30_score(rec)
                rec["g_step"] = dmd_done
                rec["score"] = sc
                rec["seconds"] = round(time.time() - t_e, 1)
                ef = out / f"exam-g{dmd_done}-1step.json"
                ef.write_text(json.dumps(rec, indent=1) + "\n")
                gf = out / f"grounds-g{dmd_done}-1step.npz"
                np.savez_compressed(gf, **grounds_g)
                pushed += [ef, gf]
                if sc < best_score:
                    best_score = sc
                    torch.save(eval_ema.net.state_dict(), out / "best.pt")
                    pushed.append(out / "best.pt")
                print(f"EXAM30 [1-step G={dmd_done}] " + json.dumps({
                    "score": sc, "best": best_score,
                    "am": rec["amount_median"], "w20": rec["within_20"], "of": rec["lidar_windows"],
                    "flats": rec["flats_median"], "sm": rec["smoothest_q"], "rg": rec["roughest_q"],
                    "o35": rec["over35_drawn"], "o35_t": rec["over35_truth"], "kid": rec["kid"],
                    "seam": rec.get("seam_probe"), "dial": rec.get("dial_probe"), "sec": rec["seconds"],
                }), flush=True)
            LT.push_files(a.push, pushed, sync=(dmd_done == a.dmd_steps))

        if check_time():
            return

    if not (out / "best.pt").exists():
        torch.save(eval_ema.net.state_dict(), out / "best.pt")
    print(f"lv30_distill DONE | ect={ect_done} dmd={dmd_done} best={best_score}", flush=True)


if __name__ == "__main__":
    main()
