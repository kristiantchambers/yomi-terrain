#!/usr/bin/env python3
"""Stage F / Tier B True 1-Step Distiller for lv-walk v3 (`lv_walk_distill.py`):
  - Phase A (`--ect-steps`, default 3,000): Heun ECT warm-start (50% batch at SMAX).
  - Phase B (`--dmd-steps`, default 1,500 G-steps, 5:1 TTUR + 200 warmup):
      * Fixed-normalizer DMD2 + Detached MultiScaleDiscHead (real samples `~is_syn` only)
        + Unpaired 2-scale log DemGrad R3GAN across all 2.0 m / 1.0 m / 0.5 m scales!
      * `--pass1-ckpt` + `--pass1-prob 0.25`: synthesizes on-policy Pass-1 (`8m -> 2m`) rollouts on 0.5 m
        samples to eliminate 2-pass cascade `hp_pad` spectral shift (`spec_fine` / `am ~1.00`).
      * Auto `best.pt` selection on `exam_walk.py` composite score + commercial-clean zero WorldClim.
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
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import exam_walk as EW  # noqa: E402
import level_net as LN  # noqa: E402
import level_train as LT  # noqa: E402
import lv_walk_inputs as IW  # noqa: E402
import lv_walk_train as TW  # noqa: E402
import onpolicy as OP  # noqa: E402
from train_util import (  # noqa: E402
    PowerEma, batch_stream, cuda_speed, denoise_split_fp32, device,
    pull_resume_distill, sample_distill_sigma, sample_student_train,
)


@torch.no_grad()
def teacher_guided(run_t, run_g, x_t, sigma, cond_sp, cond_vec, guide, amp=False, sig_lo=0.4, sig_hi=25.0, n_fp32=None):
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
            sd = sd["ema"].get("0.05", sd["ema"]) if "0.05" in sd["ema"] else sd["ema"]
        elif "net" in sd and isinstance(sd["net"], dict):
            sd = sd["net"]
    return {k.replace("_orig_mod.", ""): v for k, v in sd.items()}


def exam_walk_score(rec: dict) -> float:
    s = rec["summary"]
    def _f(d: dict, k: str, default: float) -> float:
        v = d.get(k)
        return float(default if v is None else v)
    am2 = _f(s["dx_2m"], "amount_med", 0.5)
    fl2 = _f(s["dx_2m"], "flats_med", 1.0)
    am05 = _f(s["dx_05m"], "amount_med", 0.5)
    fl05 = _f(s["dx_05m"], "flats_med", 1.0)
    kid05 = max(0.0, _f(s["dx_05m"], "kid", 1.0))
    amc = _f(s["cascade_2pass"], "amount_med", 0.5)
    kidc = max(0.0, _f(s["cascade_2pass"], "kid", 1.0))
    floor95 = max(0.0, 0.95 - am2) + max(0.0, 0.95 - am05) + 1.5 * max(0.0, 0.95 - amc)
    # Penalize worst-window edge/crest overshoot & softening + per-cascade spread so best.pt never hides outliers
    all_w = list(rec.get("by_window", {}).values()) + list(rec.get("by_cascade", {}).values())
    w_lap = max((abs(float(w.get("lap_1px", 1.0)) - 1.0) for w in all_w), default=0.0)
    w_cr = max((abs(float(w.get("crest_p98", 1.0)) - 1.0) for w in all_w), default=0.0)
    casc_err = sum(abs(float(w.get("amount", 0.5)) - 1.0) + 0.5 * abs(float(w.get("lap_1px", 1.0)) - 1.0)
                   for w in rec.get("by_cascade", {}).values())
    return round(
        1.5 * abs(am2 - 1.0) + 1.5 * abs(am05 - 1.0) + 2.0 * abs(amc - 1.0)
        + 1.0 * abs(fl2 - 1.0) + 1.0 * abs(fl05 - 1.0) + 0.5 * kidc + 0.3 * kid05 + 8.0 * floor95
        + 2.5 * w_lap + 2.0 * w_cr + 1.5 * casc_err,
        5,
    )


def _decode_rel_walk(x_norm: torch.Tensor, cond_sp: torch.Tensor, dx_t: torch.Tensor, meta: dict) -> torch.Tensor:
    dxb = dx_t.view(-1, 1, 1)
    u4_rel = cond_sp[:, 0] * (IW.SKEL_MULT * dxb)
    sc_m = dxb * torch.exp(cond_sp[:, 2] * 3.0)
    return u4_rel + x_norm[:, 0] * sc_m * float(meta["y_scale"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--teacher", default="", help="Teacher directory (optional if --teacher-meta and --teacher-ema are file paths)")
    ap.add_argument("--teacher-ema", default="ema-0.1.pt", help="Teacher checkpoint filename inside --teacher, or direct path")
    ap.add_argument("--teacher-meta", default="", help="Optional explicit teacher meta.json path (overrides <teacher>/meta.json)")
    ap.add_argument("--guide-ema", default="", help="Guide checkpoint filename inside --teacher, or direct path")
    ap.add_argument("--guide", type=float, default=1.20)
    ap.add_argument("--packs", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ect-steps", type=int, default=3000)
    ap.add_argument("--dmd-steps", type=int, default=1500)
    ap.add_argument("--ttur", type=int, default=5)
    ap.add_argument("--d-warmup", type=int, default=200)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--fake-lr", type=float, default=2e-4)
    ap.add_argument("--disc-lr", type=float, default=2e-4)
    ap.add_argument("--gan-w", type=float, default=0.02)
    ap.add_argument("--demgrad-w", type=float, default=0.02)
    ap.add_argument("--sharp-w", type=float, default=0.15, help="Slope-separated (>=10 deg) 1-pixel edge/crest sharpness weight")
    ap.add_argument("--syn-sharp-w", type=float, default=0.0, help="Shift-invariant slope-separated (>=10 deg, unpaired) sharpness weight ONLY on is_syn cascade rows")
    ap.add_argument("--flat-w", type=float, default=0.0, help="Dual-bucket [0,2.5)+[2.5,5.0) deg flat-ground quietness weight across real and synthetic rows")
    ap.add_argument("--anchor-w", type=float, default=0.05)
    ap.add_argument("--huber-c", type=float, default=0.03)
    ap.add_argument("--student-steps", type=int, choices=(1, 2), default=1)
    ap.add_argument("--mid-sigma", type=float, default=1.8)
    ap.add_argument("--detach-first", action="store_true", help="Detach Step-1 in 2-step mode (default: end-to-end backprop through Step-1 -> Step-2)")
    ap.add_argument("--blur-prob", type=float, default=0.10)
    ap.add_argument("--scarce-share", type=float, default=0.20)
    ap.add_argument("--pass1-ckpt", default="", help="Optional frozen 1-step Pass-1 ckpt (or 'ect' to use Phase A anchor)")
    ap.add_argument("--pass1-prob", type=float, default=0.35, help="Fraction of 0.5 m samples conditioned on Pass-1 rollout")
    ap.add_argument("--lv75-onpolicy-ckpt", default="", help="Optional frozen lv75 1-step student for unpaired Phase B (7.5m -> 2m)")
    ap.add_argument("--lv75-onpolicy-meta", default="", help="Optional meta.json path for lv75 student")
    ap.add_argument("--lv75-onpolicy-prob", type=float, default=0.30, help="Fraction of 2 m samples conditioned on lv75 on-policy rollout")
    ap.add_argument("--also-eval-2step", action="store_true", help="Also run & save 2-step exam alongside 1-step")
    ap.add_argument("--exam-every", type=int, default=500)
    ap.add_argument("--exam-quick", action="store_true")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--workers", type=int, default=6)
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
    if a.exam_every and not a.dry_run and not EW.FIX.is_file():
        raise FileNotFoundError(f"exam_walk fixture not found (set STAGE_F_FIXTURES or copy to {EW.FIX})")
    tdir = Path(a.teacher) if a.teacher else Path(a.teacher_ema).parent
    tmeta_p = Path(a.teacher_meta) if a.teacher_meta else (tdir / "meta.json")
    dev = device()
    torch.manual_seed(a.seed)

    tmeta = json.loads(tmeta_p.read_text())
    ch = tuple(tmeta["ch"])
    blocks = tuple(tmeta["blocks"])
    td = int(tmeta["td"])
    cond_dim = int(tmeta["cond_dim"])
    attn_levels = tuple(tmeta["attn_levels"]) if tmeta.get("attn_levels") is not None else None
    sp_slice = tuple(tmeta["sp_slice"]) if tmeta.get("sp_slice") is not None else None

    def make_net():
        return LN.LevelUNet(
            cin=tmeta["spatial_in"], cond_dim=cond_dim, ch=ch, blocks=blocks, td=td,
            attn=bool(tmeta["attn"]), attn_levels=attn_levels, sp_slice=sp_slice,
        ).to(dev)

    t_ema_p = Path(a.teacher_ema) if Path(a.teacher_ema).is_file() else (tdir / a.teacher_ema)
    t_sd = load_weights(t_ema_p)
    teacher = make_net().eval()
    teacher.load_state_dict(t_sd)
    set_requires_grad(teacher, False)

    guide_net = None
    if a.guide_ema and a.guide != 1.0:
        g_ema_p = Path(a.guide_ema) if Path(a.guide_ema).is_file() else (tdir / a.guide_ema)
        guide_net = make_net().eval()
        guide_net.load_state_dict(load_weights(g_ema_p))
        set_requires_grad(guide_net, False)

    student = make_net()
    student.load_state_dict(t_sd)
    target_ema = copy.deepcopy(student).eval()
    set_requires_grad(target_ema, False)
    anchor_net = copy.deepcopy(student).eval()
    set_requires_grad(anchor_net, False)
    eval_ema = PowerEma(student, 0.05)

    pass1_net = None
    if a.pass1_ckpt == "ect":
        pass1_net = anchor_net
    elif a.pass1_ckpt == "live":
        pass1_net = eval_ema.net
        print(f"Using live updating student EMA for on-policy Pass-1 rollouts (prob={a.pass1_prob})", flush=True)
    elif a.pass1_ckpt:
        if not Path(a.pass1_ckpt).is_file():
            raise FileNotFoundError(f"--pass1-ckpt not found: {a.pass1_ckpt}")
        pass1_net = make_net().eval()
        pass1_net.load_state_dict(load_weights(a.pass1_ckpt))
        set_requires_grad(pass1_net, False)
        print(f"Loaded frozen Pass-1 rollout ckpt: {a.pass1_ckpt} (prob={a.pass1_prob})", flush=True)

    lv75_net, lv75_meta = None, None
    if a.lv75_onpolicy_ckpt and a.lv75_onpolicy_prob > 0.0:
        if not Path(a.lv75_onpolicy_ckpt).is_file():
            raise FileNotFoundError(f"--lv75-onpolicy-ckpt not found: {a.lv75_onpolicy_ckpt}")
        lv75_net, lv75_meta = OP.load_frozen_lv75(a.lv75_onpolicy_ckpt, a.lv75_onpolicy_meta or None, dev)
        print(f"Loaded frozen lv75 on-policy synthesizer: {a.lv75_onpolicy_ckpt} (prob={a.lv75_onpolicy_prob})", flush=True)

    fake_net = make_net()
    fake_net.load_state_dict(t_sd)
    tap_ch = [ch[-3], ch[-2], ch[-1]] if len(ch) >= 3 else [ch[-1]]
    disc_head = LN.MultiScaleDiscHead(tap_ch, hidden=192 if not a.dry_run else 32).to(dev)
    dem_disc = OP.DemGradDiscHead(hidden=64 if not a.dry_run else 16, ref_m=0.5).to(dev)
    unc = TW.Uncertainty().to(dev)

    opt_g = torch.optim.AdamW(list(student.parameters()) + list(unc.parameters()), lr=a.lr, betas=(0.9, 0.99))
    opt_fake = torch.optim.AdamW(fake_net.parameters(), lr=a.fake_lr, betas=(0.9, 0.99))
    opt_disc = torch.optim.AdamW(
        list(disc_head.parameters()) + list(dem_disc.parameters()),
        lr=a.disc_lr, betas=(0.5, 0.99),
    )

    eff_guide = float(a.guide) if guide_net is not None else 1.0
    meta = dict(tmeta, distilled=True, distill_method="ect+dmd2_ttur5_msgan_demgrad_pass1",
                teacher_ema=str(t_ema_p.name), guide_ema=(Path(a.guide_ema).name if a.guide_ema else ""), guide=eff_guide,
                student_steps=int(a.student_steps), mid_sigma=float(a.mid_sigma),
                blur_prob=float(a.blur_prob), scarce_share=float(a.scarce_share),
                gan_w=a.gan_w, demgrad_w=a.demgrad_w, sharp_w=float(a.sharp_w), syn_sharp_w=float(a.syn_sharp_w),
                flat_w=float(a.flat_w), anchor_w=a.anchor_w, ttur=a.ttur,
                pass1_prob=float(a.pass1_prob),
                lv75_onpolicy=bool(lv75_net is not None), lv75_onpolicy_prob=float(a.lv75_onpolicy_prob),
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
        unc.load_state_dict(st["unc"])
        opt_g.load_state_dict(st["opt_g"])
        opt_fake.load_state_dict(st["opt_fake"])
        ect_done = int(st["ect_done"])
        dmd_done = int(st["dmd_done"])
        d_warmed = bool(st.get("d_warmed", False))
        best_score = float(st.get("best_score", float("inf")))
        try:
            if "dem_disc" in st:
                dem_disc.load_state_dict(st["dem_disc"])
                if "opt_disc" in st:
                    opt_disc.load_state_dict(st["opt_disc"])
            else:
                raise RuntimeError("legacy ckpt without dem_disc")
        except Exception as _e:
            print(f"Upgraded DemGradDiscHead detected on resume ({_e}) -> re-warming Phase B cleanly!", flush=True)
            d_warmed = False
            dmd_done = 0
            best_score = float("inf")
        for pg in opt_g.param_groups:
            pg["lr"] = a.lr
        for pg in opt_fake.param_groups:
            pg["lr"] = a.fake_lr
        for pg in opt_disc.param_groups:
            pg["lr"] = a.disc_lr
        print(f"resumed lv-walk: ect={ect_done}/{a.ect_steps} dmd={dmd_done}/{a.dmd_steps} d_warmed={d_warmed} best={best_score} lrs=({a.lr:.1e},{a.fake_lr:.1e},{a.disc_lr:.1e})", flush=True)

    student, run_s = cuda_speed(student, a.speed)
    teacher, run_t = cuda_speed(teacher, a.speed)
    target_ema, run_tgt = cuda_speed(target_ema, a.speed)
    anchor_net, run_anc = cuda_speed(anchor_net, a.speed)
    run_g = cuda_speed(guide_net, a.speed)[1] if guide_net is not None else None
    fake_net, run_fake = cuda_speed(fake_net, a.speed)

    sh = meta.get("shares", {"2m": 0.48, "1m": 0.20, "05m": 0.32})
    drop = dict(meta["drop"])
    drop["all"] = 0.0
    gen = torch.Generator(device="cpu").manual_seed(a.seed + ect_done + dmd_done)
    t_start = time.time()

    if a.dry_run and not glob.glob(a.packs):
        def _fake_stream():
            while True:
                yield (
                    torch.randn(a.batch, IW.WIN, IW.WIN),
                    torch.randn(a.batch, IW.BOX, IW.BOX) * 4.0,
                    torch.full((a.batch, IW.BOX, IW.BOX), 3.0),
                    torch.zeros(a.batch, IW.WIN, IW.WIN),
                    torch.zeros(a.batch, IW.COND_DIM),
                    torch.tensor([2.0, 1.0, 0.5, 0.5][:a.batch], dtype=torch.float32),
                )
        stream = _fake_stream()
    else:
        packs = TW.PacksWalk(a.packs)
        stream = batch_stream(
            lambda rng: packs.make_raw_batch(rng, a.batch, sh["2m"], sh["1m"], sh["05m"], family_balance=0.80, scarce_share=a.scarce_share),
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

    def fetch_batch(allow_pass1: bool = False):
        r0_c, c96_c, ar_c, bd_c, cv_c, dx_c = next(stream)
        r0 = r0_c.to(dev, non_blocking=True)
        c96 = c96_c.to(dev, non_blocking=True)
        ar = ar_c.to(dev, non_blocking=True)
        bd = bd_c.to(dev, non_blocking=True)
        cv = cv_c.to(dev, non_blocking=True)
        dx = dx_c.to(dev, non_blocking=True)
        # True real fine elevation (relative to tile mean) for unpaired DemGrad reference
        c_rel = c96 - c96.mean((-2, -1), keepdim=True)
        h_real_clean = IW.up4_t(c_rel)[:, IW.I0:IW.I0 + IW.WIN, IW.I0:IW.I0 + IW.WIN] + r0

        # Optional on-policy lv75 (30m -> 7.5m/8m) synthesis for 2 m Pass-1 rows in Phase B
        B = r0.shape[0]
        r0_in, c96_in, ar_in = r0, c96, ar
        do_lv75_c = torch.zeros(B, dtype=torch.bool)
        if allow_pass1 and lv75_net is not None and a.lv75_onpolicy_prob > 0.0:
            do_lv75_c = (dx_c >= 1.5) & (torch.rand(B, generator=gen) < float(a.lv75_onpolicy_prob))
            if bool(do_lv75_c.any()):
                idx_75_g = torch.nonzero(do_lv75_c, as_tuple=False).squeeze(1).to(dev, non_blocking=True)
                c8_syn = OP.synthesize_lv75_c8_gpu(
                    lv75_net, lv75_meta, c96[idx_75_g], gen, amp=a.amp, fam_vec=cv[idx_75_g],
                )
                c96_in = c96.clone()
                c96_in[idx_75_g] = c8_syn
                from concurrent.futures import ThreadPoolExecutor
                c8_np = c8_syn.detach().cpu().numpy()
                if len(c8_np) > 1:
                    with ThreadPoolExecutor(max_workers=min(len(c8_np), 8)) as ex:
                        ar_syn = np.stack(list(ex.map(lambda x: IW.drain_log10_cells(x).astype(np.float32), [c8_np[j] for j in range(len(c8_np))])), axis=0)
                else:
                    ar_syn = IW.drain_log10_cells(c8_np[0]).astype(np.float32)[None]
                ar_in = ar.clone()
                ar_in[idx_75_g] = torch.from_numpy(ar_syn).to(dev, non_blocking=True)
                c_syn_rel = c8_syn - c8_syn.mean((-2, -1), keepdim=True)
                u4_syn = IW.up4_t(c_syn_rel)[:, IW.I0:IW.I0 + IW.WIN, IW.I0:IW.I0 + IW.WIN]
                r0_in = r0.clone()
                r0_in[idx_75_g] = h_real_clean[idx_75_g] - u4_syn

        use_p1 = pass1_net if (allow_pass1 and pass1_net is not None and a.pass1_prob > 0.0) else None
        y, cond_sp, cond_vec, is_syn = TW.assemble_gpu_batch_walk(
            r0_in, c96_in, ar_in, bd, cv, dx,
            meta, drop, 0.08, gen, blur_prob=float(a.blur_prob),
            pass1_net=use_p1, pass1_prob=(a.pass1_prob if use_p1 is not None else 0.0),
            amp=a.amp, return_syn_mask=True, dx_cpu=dx_c, extra_syn_mask=do_lv75_c,
        )
        return y, cond_sp, cond_vec, dx, is_syn, h_real_clean

    if a.student_steps >= 2 and float(a.mid_sigma) < 0.35:
        raise ValueError(f"--mid-sigma must be >= 0.35 for Split-FP32 parity (got {a.mid_sigma})")

    def run_d_step(y, cond_sp, cond_vec, dx_t, is_syn, h_real_clean, use_step2=None):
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
        real_mask = ~is_syn
        if int(real_mask.sum()) >= 2 and a.gan_w > 0:
            y_r = y[real_mask]
            xg_r = x_gen_det[real_mask]
            csp_r = cond_sp[real_mask]
            cv_r = cond_vec[real_mask]
            Br = y_r.shape[0]
            with torch.no_grad():
                u_g = torch.rand(Br, generator=gen).to(dev, non_blocking=True)
                s_g = torch.exp(math.log(0.03) + u_g * (math.log(1.5) - math.log(0.03)))
                zg = torch.randn(y_r.shape, generator=gen).to(dev, non_blocking=True)
                _, feats_r = denoise_split_fp32(fake_net, LN.denoise, y_r + s_g.view(-1, 1, 1, 1) * zg, s_g, csp_r, cv_r, amp=a.amp, return_feats=True)
                _, feats_f = denoise_split_fp32(fake_net, LN.denoise, xg_r + s_g.view(-1, 1, 1, 1) * zg, s_g, csp_r, cv_r, amp=a.amp, return_feats=True)
                feats_r = [f.detach().float() for f in feats_r]
                feats_f = [f.detach().float() for f in feats_f]
            lr_list = disc_head(feats_r)
            lf_list = disc_head(feats_f)
            d_loss = sum(0.5 * (F.relu(1.0 - lr).mean() + F.relu(1.0 + lf).mean()) for lr, lf in zip(lr_list, lf_list)) / len(lr_list)
            d_tot = d_loss
            d_loss_val = float(d_loss.detach())

        if a.demgrad_w > 0:
            sref = (5.0 * dx_t / 30.0).clamp(min=0.04)
            with torch.no_grad():
                h_gen_det = _decode_rel_walk(x_gen_det, cond_sp, dx_t, meta)
                dg_r = dem_disc.dem_features(h_real_clean, scale_ref=sref).detach()
                dg_f = dem_disc.dem_features(h_gen_det, scale_ref=sref).detach()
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

    # ==== PHASE A: ECT Warm-Start (Static-Shape Split-FP32 below sigma<0.35 -> r_sig>=0.2625 in bf16) ====
    t_log, seen_cm, nan_streak = time.time(), [], 0
    while ect_done < a.ect_steps:
        y, cond_sp, cond_vec, _, _, _ = fetch_batch(allow_pass1=False)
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
                raise RuntimeError(f"lv_walk_distill Phase A aborted after {nan_streak} consecutive non-finite steps")
            continue
        opt_g.zero_grad(set_to_none=True)
        loss_cm.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(list(student.parameters()) + list(unc.parameters()), 1.0))
        if not math.isfinite(gn):
            opt_g.zero_grad(set_to_none=True)
            nan_streak += 1
            if nan_streak >= 20:
                raise RuntimeError(f"lv_walk_distill Phase A aborted after {nan_streak} consecutive non-finite grad norms")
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
            print(f"[Phase A ECT walk] {ect_done:5d}/{a.ect_steps} | cm={np.mean(seen_cm):.4f} | {(time.time()-t_log):.1f}s", flush=True)
            t_log, seen_cm = time.time(), []
        if check_time():
            return

    if not d_warmed:
        anchor_net.load_state_dict(eval_ema.net.state_dict())
        set_requires_grad(anchor_net, False)
        if pass1_net is None and a.pass1_prob > 0.0:
            # Automatically use live updating student EMA for on-policy Pass-1 rollouts (avoids stale blurry ECT mismatch!)
            pass1_net = eval_ema.net
            print(f"[Phase B walk] using live student EMA for on-policy Pass-1 rollouts (prob={a.pass1_prob})", flush=True)
        torch.save(eval_ema.net.state_dict(), out / "student-ect.pt")
        ect_push = [ck, meta_f, out / "student-ect.pt"]
        if EW.FIX.exists() and not a.dry_run:
            eval_list = [a.student_steps] + ([2] if (a.also_eval_2step and a.student_steps == 1) else [])
            for ns_ev in eval_list:
                rec, grounds_ect = EW.evaluate_model(eval_ema.net, meta, dev, steps=ns_ev, quick=a.exam_quick, amp=False, return_grounds=True, mid_sigma=a.mid_sigma)
                sc = exam_walk_score(rec)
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
                s = rec["summary"]
                print(f"EXAM_WALK [ECT {ns_ev}-step] score={sc} | 2m={s['dx_2m'].get('amount_med')}/{s['dx_2m'].get('kid')} | "
                      f"05m={s['dx_05m'].get('amount_med')}/{s['dx_05m'].get('kid')} | "
                      f"casc={s['cascade_2pass'].get('amount_med')}/{s['cascade_2pass'].get('kid')}", flush=True)
        print(f"[Phase B walk] warming fake_net + MultiScaleDiscHead + DemGrad for {a.d_warmup} steps...", flush=True)
        for w_i in range(a.d_warmup):
            y, csp, cv, dx, is_syn, hr = fetch_batch(allow_pass1=True)
            use_s2_w = (a.student_steps >= 2)
            fl, dl, dml = run_d_step(y, csp, cv, dx, is_syn, hr, use_step2=use_s2_w)
            if (w_i + 1) % max(1, a.d_warmup // 4) == 0:
                print(f"  d_warmup {w_i+1}/{a.d_warmup} | fake_edm={fl:.4f} disc={dl:.4f} dem={dml:.4f}", flush=True)
        d_warmed = True
        save()
        LT.push_files(a.push, ect_push, sync=False)

    # ==== PHASE B: Fixed-Normalizer DMD2 (5:1 TTUR, Split-FP32 <0.25) + Detached Multi-Scale PatchGAN + Optional DemGrad ====
    if pass1_net is None and a.pass1_prob > 0.0:
        pass1_net = eval_ema.net
    t_log, nan_streak = time.time(), 0
    seen_dmd, seen_gan, seen_dem, seen_sh, seen_fl, seen_anc, seen_f, seen_d = [], [], [], [], [], [], [], []
    while dmd_done < a.dmd_steps:
        use_step2 = (a.student_steps >= 2)
        for _ in range(a.ttur):
            y_d, csp_d, cv_d, dx_d, syn_d, hr_d = fetch_batch(allow_pass1=True)
            fl, dl, _ = run_d_step(y_d, csp_d, cv_d, dx_d, syn_d, hr_d, use_step2=use_step2)
            seen_f.append(fl)
            seen_d.append(dl)

        y, cond_sp, cond_vec, dx_t, is_syn, h_real_clean = fetch_batch(allow_pass1=True)
        B = y.shape[0]
        set_requires_grad(fake_net, False)
        set_requires_grad(disc_head, False)
        set_requires_grad(dem_disc, False)
        x_gen, x_in_anc, sig_anc = sample_student_train(
            run_s, LN.denoise, y.shape, cond_sp, cond_vec, gen, dev, a.amp, LN.SMAX,
            student_steps=(2 if use_step2 else 1), mid_sigma=a.mid_sigma, detach_first=a.detach_first,
        )

        with torch.no_grad():
            s_dm, nf_dm = sample_distill_sigma(B, 0.03, 25.0, dev, gen, split_cut=0.25)
            z_dm = torch.randn(y.shape, generator=gen).to(dev, non_blocking=True)
            x_dm = x_gen.detach() + s_dm.view(-1, 1, 1, 1) * z_dm
            d_real = teacher_guided(run_t, run_g, x_dm, s_dm, cond_sp, cond_vec, a.guide, amp=a.amp, n_fp32=nf_dm)
            d_fake = denoise_split_fp32(run_fake, LN.denoise, x_dm, s_dm, cond_sp, cond_vec, amp=a.amp, n_fp32=nf_dm).float()
            norm = (x_gen.detach() - d_real).abs().mean((1, 2, 3), keepdim=True).clamp(min=0.05)
            grad_dm = ((d_fake - d_real) / norm).clamp(-5.0, 5.0)
            dmd_tgt = (x_gen.detach() - grad_dm).detach()
        syn_w_val = 0.65 if (a.demgrad_w > 0 or a.sharp_w > 0 or a.syn_sharp_w > 0 or a.flat_w > 0) else 1.0
        w_syn = torch.where(is_syn, syn_w_val, 1.0).view(-1, 1, 1, 1)
        loss_dmd = 0.5 * (w_syn * ((x_gen - dmd_tgt) ** 2)).mean()

        loss_gan = torch.zeros((), device=dev)
        real_mask = ~is_syn
        if int(real_mask.sum()) >= 2 and a.gan_w > 0:
            xg_r = x_gen[real_mask]
            csp_r = cond_sp[real_mask]
            cv_r = cond_vec[real_mask]
            Br = xg_r.shape[0]
            u_g = torch.rand(Br, generator=gen).to(dev, non_blocking=True)
            s_g = torch.exp(math.log(0.03) + u_g * (math.log(1.5) - math.log(0.03)))
            zg = torch.randn(xg_r.shape, generator=gen).to(dev, non_blocking=True)
            _, feats_g = denoise_split_fp32(fake_net, LN.denoise, xg_r + s_g.view(-1, 1, 1, 1) * zg, s_g, csp_r, cv_r, amp=a.amp, return_feats=True)
            lg_list = disc_head([f.float() for f in feats_g])
            loss_gan = sum(-lg.mean() for lg in lg_list) / len(lg_list)

        sref = (5.0 * dx_t / 30.0).clamp(min=0.04)
        flat_eps = (0.008 * dx_t).clamp(min=0.004)
        need_dem = (a.demgrad_w > 0 or a.sharp_w > 0 or a.syn_sharp_w > 0 or a.flat_w > 0)
        h_gen_r = _decode_rel_walk(x_gen, cond_sp, dx_t, meta) if need_dem else None
        loss_dem = torch.zeros((), device=dev)
        if a.demgrad_w > 0:
            with torch.no_grad():
                lr_dem = [l.detach() for l in dem_disc(dem_disc.dem_features(h_real_clean, scale_ref=sref))]
            lf_dem = dem_disc(dem_disc.dem_features(h_gen_r, scale_ref=sref))
            loss_dem = OP.r3gan_g_loss(lr_dem, lf_dem)

        loss_sharp = torch.zeros((), device=dev)
        loss_flat = torch.zeros((), device=dev)
        if int(real_mask.sum()) >= 2:
            if a.sharp_w > 0:
                loss_sharp = OP.pixel_sharpness_loss(
                    h_gen_r[real_mask], h_real_clean[real_mask], scale_ref=sref[real_mask],
                    deficit_mult=1.0, overshoot_mult=1.0, dx=dx_t[real_mask], min_deg=10.0, slope_sigma=2.0, unpaired=False,
                )
            if a.flat_w > 0:
                loss_flat = (
                    OP.flat_quietness_loss(h_gen_r[real_mask], h_real_clean[real_mask], dx=dx_t[real_mask], min_deg=0.0, max_deg=2.5, eps=flat_eps[real_mask], unpaired=False, overshoot_mult=1.8, local_w=0.5)
                    + OP.flat_quietness_loss(h_gen_r[real_mask], h_real_clean[real_mask], dx=dx_t[real_mask], min_deg=2.5, max_deg=5.0, eps=flat_eps[real_mask], unpaired=False, overshoot_mult=1.8, local_w=0.5)
                )

        loss_syn_sharp = torch.zeros((), device=dev)
        if bool(is_syn.any()):
            syn_frac = is_syn.float().mean()
            if a.syn_sharp_w > 0:
                loss_syn_sharp = syn_frac * OP.pixel_sharpness_loss(
                    h_gen_r[is_syn], h_real_clean[is_syn], scale_ref=sref[is_syn],
                    deficit_mult=1.0, overshoot_mult=1.0, dx=dx_t[is_syn], min_deg=10.0, slope_sigma=2.0, unpaired=True,
                )
            if a.flat_w > 0:
                loss_flat = loss_flat + syn_frac * (
                    OP.flat_quietness_loss(h_gen_r[is_syn], h_real_clean[is_syn], dx=dx_t[is_syn], min_deg=0.0, max_deg=2.5, eps=flat_eps[is_syn], unpaired=True, overshoot_mult=1.8, local_w=0.5)
                    + OP.flat_quietness_loss(h_gen_r[is_syn], h_real_clean[is_syn], dx=dx_t[is_syn], min_deg=2.5, max_deg=5.0, eps=flat_eps[is_syn], unpaired=True, overshoot_mult=1.8, local_w=0.5)
                )

        loss_anc = torch.zeros((), device=dev)
        if a.anchor_w > 0:
            nf_anc = B if (use_step2 and float(a.mid_sigma) < 0.25) else 0
            with torch.no_grad():
                x_anc = denoise_split_fp32(run_anc, LN.denoise, x_in_anc, sig_anc, cond_sp, cond_vec, amp=a.amp, n_fp32=nf_anc).float()
            da = x_gen - x_anc
            loss_anc = (w_syn * (torch.sqrt(da ** 2 + a.huber_c ** 2) - a.huber_c)).mean()

        loss_g = (loss_dmd + a.gan_w * loss_gan + a.demgrad_w * loss_dem
                  + a.sharp_w * loss_sharp + a.syn_sharp_w * loss_syn_sharp
                  + a.flat_w * loss_flat + a.anchor_w * loss_anc)
        if not torch.isfinite(loss_g):
            nan_streak += 1
            if nan_streak >= 20:
                raise RuntimeError(f"lv_walk_distill Phase B aborted after {nan_streak} consecutive non-finite steps")
            continue
        opt_g.zero_grad(set_to_none=True)
        loss_g.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0))
        if not math.isfinite(gn):
            opt_g.zero_grad(set_to_none=True)
            nan_streak += 1
            if nan_streak >= 20:
                raise RuntimeError(f"lv_walk_distill Phase B aborted after {nan_streak} consecutive non-finite grad norms")
            continue
        nan_streak = 0
        opt_g.step()
        dmd_done += 1
        eval_ema.update(student, ect_done + dmd_done)

        seen_dmd.append(float(loss_dmd.detach()))
        seen_gan.append(float(loss_gan.detach()))
        seen_dem.append(float(loss_dem.detach()))
        seen_sh.append(float((loss_sharp + loss_syn_sharp).detach()))
        seen_fl.append(float(loss_flat.detach()))
        seen_anc.append(float(loss_anc.detach()))

        if dmd_done % a.log_every == 0 or dmd_done == a.dmd_steps:
            print(f"[Phase B walk] G={dmd_done:4d}/{a.dmd_steps} | dmd={np.mean(seen_dmd):.4f} "
                  f"gan={np.mean(seen_gan):+.3f} dem={np.mean(seen_dem):.3f} sh={np.mean(seen_sh):.4f} fl={np.mean(seen_fl):.4f} anc={np.mean(seen_anc):.4f} | "
                  f"fake={np.mean(seen_f):.4f} disc={np.mean(seen_d):.4f} | {(time.time()-t_log):.1f}s", flush=True)
            t_log = time.time()
            seen_dmd, seen_gan, seen_dem, seen_sh, seen_fl, seen_anc, seen_f, seen_d = [], [], [], [], [], [], [], []

        if a.exam_every and (dmd_done % a.exam_every == 0 or dmd_done == a.dmd_steps):
            sp = out / f"student-g{dmd_done}.pt"
            torch.save(eval_ema.net.state_dict(), sp)
            torch.save(eval_ema.net.state_dict(), out / "ema.pt")
            pushed = [ck, meta_f, sp, out / "ema.pt"]
            if EW.FIX.exists():
                eval_list = [a.student_steps] + ([2] if (a.also_eval_2step and a.student_steps == 1) else [])
                for ns_ev in eval_list:
                    t_e = time.time()
                    rec, grounds_g = EW.evaluate_model(eval_ema.net, meta, dev, steps=ns_ev, quick=a.exam_quick, amp=False, return_grounds=True, mid_sigma=a.mid_sigma)
                    sc = exam_walk_score(rec)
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
                    s = rec["summary"]
                    print(f"EXAM_WALK [{ns_ev}-step G={dmd_done}] score={sc} best={best_score} ({rec['seconds']}s) | "
                          f"2m(am={s['dx_2m'].get('amount_med')},fl={s['dx_2m'].get('flats_med')},kid={s['dx_2m'].get('kid')}) | "
                          f"05m(am={s['dx_05m'].get('amount_med')},fl={s['dx_05m'].get('flats_med')},o45={s['dx_05m'].get('over45_med')},kid={s['dx_05m'].get('kid')}) | "
                          f"casc(am={s['cascade_2pass'].get('amount_med')},kid={s['cascade_2pass'].get('kid')}) | "
                          f"probes={json.dumps(s['probes'])}", flush=True)
            save()
            LT.push_files(a.push, pushed, sync=(dmd_done == a.dmd_steps))

        if check_time():
            return

    save()
    if not (out / "best.pt").exists():
        torch.save(eval_ema.net.state_dict(), out / "best.pt")
    print(f"lv_walk_distill DONE | ect={ect_done} dmd={dmd_done} best={best_score}", flush=True)


if __name__ == "__main__":
    main()
