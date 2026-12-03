#!/usr/bin/env python3
"""Stage F / Tier B True 1-Step Distiller for lv75 v3 (`level_distill.py`):
  Upgraded from legacy continuous-time DMD (which had the broken normalizer bug) to the proven:
  - Phase A (`--ect-steps`, default 3,000): Heun ECT warm-start (50% batch at SMAX).
  - Phase B (`--dmd-steps`, default 1,500 G-steps, 5:1 TTUR + 200 warmup):
      * Fixed-normalizer DMD2 (`|x_gen - d_real|.mean().clamp(0.05)`) + Guidance Interval `[0.4, 25.0]`
      * Detached MultiScaleDiscHead on real bare-earth LiDAR (`~is_syn`)
      * Unpaired 2-scale log DemGrad R3GAN on ALL samples (including on-policy `lv30 v3` synthetic `c30`!)
      * Real honest `cop30` inputs (`--bare-earth-c30` default False) + `--lv30-onpolicy-ckpt` (`--onpolicy-prob 0.35`) + symmetric pixel sharpness + `<3°` flat quietness
      * Auto `best.pt` checkpointing on `exam.py` composite score + commercial-clean zero WorldClim.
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
import exam as E  # noqa: E402
import level_data as LD  # noqa: E402
import level_inputs as LI  # noqa: E402
import level_net as LN  # noqa: E402
import level_train as LT  # noqa: E402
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


@torch.no_grad()
def sample_fewstep(net, cond_sp, cond_vec, nsteps, mid_sigma, seed, noise=None, noise2=None, amp=False):
    dev = cond_sp.device
    g = torch.Generator(device="cpu").manual_seed(seed)
    if noise is None:
        noise = torch.randn((cond_sp.shape[0], 1) + cond_sp.shape[2:], generator=g).to(dev)
    smax = torch.full((cond_sp.shape[0],), LN.SMAX, device=dev)
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type in ("cuda", "cpu")):
        x0 = LN.denoise(net, noise * LN.SMAX, smax, cond_sp, cond_vec).float()
    if nsteps <= 1:
        return x0
    z2 = noise2 if noise2 is not None else torch.randn(x0.shape, generator=g).to(dev)
    ms = float(mid_sigma)
    smid = torch.full((cond_sp.shape[0],), ms, device=dev)
    with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type in ("cuda", "cpu") and ms >= 0.25):
        return LN.denoise(net, x0 + z2 * ms, smid, cond_sp, cond_vec).float()


@torch.no_grad()
def draw_fewstep(net, meta, g30, label, clim, n, nsteps, mid_sigma, dev, seed=11, i0=64, tile=256,
                 amount_val=None, beds_field=None, amp=False):
    m = g30.shape[0]
    g30_f = np.asarray(g30, np.float64)
    g30_mean = float(g30_f.mean())
    c30 = torch.from_numpy((g30_f - g30_mean).astype(np.float32))[None].to(dev)
    cop7 = LI.up30_t(c30, n=4 * m, first=0)
    hp = cop7 - LI.gauss_t(cop7, float(meta.get("hp_cells", LI.HP)))
    scale = meta["a0"] * torch.sqrt(LI.gauss_t(hp ** 2, meta["band_cells"]).clamp(min=meta["s_floor"] ** 2)) ** meta["beta"]
    area = torch.from_numpy(np.log10(LD.area_m2(g30_f)).astype(np.float32))[None, None].to(dev)
    drain = F.interpolate(area, size=(4 * m, 4 * m), mode="bilinear", align_corners=False)[:, 0] / 10.0

    ones = torch.ones_like(cop7[0])
    zeros = torch.zeros_like(cop7[0])
    if beds_field is not None:
        bf, bt = torch.from_numpy(np.asarray(beds_field, np.float32)).to(dev), ones
    else:
        bf, bt = zeros, zeros
    sp_full = torch.stack([cop7[0], hp[0] / 20.0, torch.log(scale[0]) / 3.0, drain[0], ones, bf, bt], 0)

    fam_norm = str(label).strip().lower().replace(" ", "_").replace("-", "_") if label else ""
    fam_idx = LT.FAMILIES.index(fam_norm) if fam_norm in LT.FAMILIES else -1
    # Commercial-clean: zero WorldClim (clim=None)
    cv_one = torch.from_numpy(LT.build_cond_vec_np(amount_val or 0.0, amount_val is not None, None, False, fam_idx, fam_idx >= 0)).to(dev)

    stride = (tile * 3) // 4  # 192 for tile=256 (64-px linear tent ramps, 128x128 unblended core matching C++ runtime!)
    ramp = max(tile - stride, 1)
    t1 = np.ones(tile, dtype=np.float32)
    r_w = (np.arange(ramp, dtype=np.float32) + 0.5) / float(ramp)
    t1[:ramp] = r_w
    t1[-ramp:] = r_w[::-1]
    w1 = torch.from_numpy(t1).to(dev)
    w2 = w1[:, None] * w1[None, :]
    noise = torch.randn((n, n), generator=torch.Generator().manual_seed(seed)).to(dev)
    noise2 = torch.randn((n, n), generator=torch.Generator().manual_seed(seed + 10007)).to(dev) if nsteps >= 2 else None
    starts = sorted(set(list(range(0, n - tile + 1, stride)) + [n - tile]))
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
        z2 = torch.stack([noise2[a:a + tile, b:b + tile] for a, b in part])[:, None] if noise2 is not None else None
        y = sample_fewstep(net, csp, cv, nsteps, mid_sigma, seed, noise=z, noise2=z2, amp=amp)[:, 0]
        for (a, b), yy in zip(part, y):
            acc[a:a + tile, b:b + tile] += yy * w2
            wsum[a:a + tile, b:b + tile] += w2
    ground = cop7[0].cpu().double().numpy() + g30_mean
    ground[i0:i0 + n, i0:i0 + n] += ((acc / wsum) * scale[0, i0:i0 + n, i0:i0 + n] * meta["y_scale"]).cpu().double().numpy()
    return ground


def _lap_crest_ratios(grounds: dict, sel: list) -> dict:
    from scipy.ndimage import laplace
    laps, crests = [], []
    for w in sel:
        k = w["key"]
        if k not in grounds:
            continue
        lp = laplace(np.asarray(grounds[k], np.float64))[4:-4, 4:-4]
        lt = laplace(np.asarray(w["real7"], np.float64))[4:-4, 4:-4]
        r_rms = float(np.sqrt(np.mean(lp ** 2)) / max(np.sqrt(np.mean(lt ** 2)), 1e-9))
        r_p98 = float(np.percentile(np.abs(lp), 98) / max(np.percentile(np.abs(lt), 98), 1e-9))
        laps.append(r_rms)
        crests.append(r_p98)
    return {
        "lap_1px": round(float(np.median(laps)), 3) if laps else 0.0,
        "crest_p98": round(float(np.median(crests)), 3) if crests else 0.0,
    }


def sit_exam_fewstep(net, meta, dev, nsteps, mid_sigma, tile=256, quick=False, amp=False):
    wins, canyon = E.fixture()
    sel = wins[:2] if quick else wins
    grounds = {}
    for w in sel:
        grounds[w["key"]] = draw_fewstep(net, meta, w["g30"], w["label"], w["climate_T_sigma_P"], 640, nsteps, mid_sigma, dev, tile=tile, amp=amp)[E.SQ, E.SQ].astype(np.float32)
    if not quick:
        g = draw_fewstep(net, meta, canyon["cop30"], canyon["label"], canyon["climate_T_sigma_P"], 1728, nsteps, mid_sigma, dev, tile=tile, amp=amp)
        grounds["canyon"] = g[64:1792, 64:1792][E.BOX, E.BOX].astype(np.float32)
    rec = E.score(grounds, sel, canyon)
    rec["sharp_1px"] = _lap_crest_ratios(grounds, sel)
    probe_wins = sel[:4] if len(sel) >= 4 else sel
    dial = {}
    for av in (-0.5, 0.0, 0.5):
        ams = []
        for w in probe_wins:
            dg = draw_fewstep(net, meta, w["g30"], w["label"], w["climate_T_sigma_P"], 640, nsteps, mid_sigma, dev, tile=tile, amount_val=av, amp=amp)[E.SQ, E.SQ]
            ams.append(E.window_scores(dg, w["real7"])["amount"])
        dial[f"{av:+.1f}"] = round(float(np.median(ams)), 3)
    rec["dial_probe"] = dial
    return rec, grounds


def exam75_score(rec: dict) -> float:
    q = rec["summary"]
    am = float(q["amount"]["median"])
    fl = float(q["flats"]["median"])
    sm = float(q["amount"]["patches"]["smoothest_quarter"])
    rg = float(q["amount"]["patches"]["roughest_quarter"])
    kid = max(0.0, float(q["look"]["kid"]))
    s1 = rec.get("sharp_1px") or {}
    lap1 = float(s1.get("lap_1px", am))
    cr98 = float(s1.get("crest_p98", am))
    floor98 = (
        max(0.0, 0.98 - am) + max(0.0, 0.98 - lap1) + max(0.0, 0.98 - cr98)
        + 0.5 * max(0.0, 0.95 - sm) + 0.5 * max(0.0, 0.95 - rg)
    )
    return round(
        2.0 * abs(am - 1.0) + 2.0 * abs(lap1 - 1.0) + 2.0 * abs(cr98 - 1.0)
        + 1.5 * abs(fl - 1.0) + 0.8 * abs(sm - 1.0) + 0.8 * abs(rg - 1.0) + 0.5 * kid + 10.0 * floor98,
        5,
    )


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


def _decode_rel_h75(x_norm: torch.Tensor, cond_sp: torch.Tensor, meta: dict) -> torch.Tensor:
    cop_rel = cond_sp[:, 0] * 200.0
    sc_w = torch.exp(cond_sp[:, 2] * 3.0)
    return cop_rel + x_norm[:, 0] * sc_w * float(meta["y_scale"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--teacher", default="", help="Teacher directory (optional if --teacher-meta and --teacher-ema are file paths)")
    ap.add_argument("--teacher-ema", default="ema-0.1.pt", help="Teacher checkpoint filename inside --teacher, or direct path")
    ap.add_argument("--teacher-meta", default="", help="Optional explicit teacher meta.json path (overrides <teacher>/meta.json)")
    ap.add_argument("--guide-ema", default="", help="Guide checkpoint filename inside --teacher, or direct path")
    ap.add_argument("--guide", type=float, default=1.25)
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
    ap.add_argument("--demgrad-w", type=float, default=0.0)
    ap.add_argument("--sharp-w", type=float, default=0.08, help="Symmetric 1-pixel edge/crest sharpness weight on real LiDAR rows")
    ap.add_argument("--syn-sharp-w", type=float, default=0.05, help="Symmetric 1-pixel edge/crest sharpness weight on synthetic G30 on-policy rows")
    ap.add_argument("--flat-w", type=float, default=0.06, help="Strictly <3 deg flat quietness weight (OP.flat_quietness_loss, zero cliff dulling)")
    ap.add_argument("--anchor-w", type=float, default=0.05)
    ap.add_argument("--huber-c", type=float, default=0.03)
    ap.add_argument("--student-steps", type=int, choices=(1, 2), default=1)
    ap.add_argument("--mid-sigma", type=float, default=1.8)
    ap.add_argument("--also-eval-2step", action="store_true", help="Also run & save 2-step exam alongside 1-step")
    ap.add_argument("--bare-earth-c30", action="store_true", default=False)
    ap.add_argument("--no-bare-earth-c30", dest="bare_earth_c30", action="store_false")
    ap.add_argument("--coarse-deg-prob", type=float, default=-1.0, help="Coarse blur/chatter probability on real rows (-1 => 0.28 if bare_earth_c30 else 0.0)")
    ap.add_argument("--lv30-onpolicy-ckpt", default="", help="Optional frozen lv30 v3 1-step student for unpaired Phase B")
    ap.add_argument("--lv30-onpolicy-meta", default="", help="Optional meta.json path for lv30 student")
    ap.add_argument("--onpolicy-prob", type=float, default=0.35)
    ap.add_argument("--exam-every", type=int, default=500)
    ap.add_argument("--exam-quick", action="store_true")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--speed", default="compile", choices=("eager", "cudnn", "cl", "compile", "compile_cl"))
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--push", default="")
    ap.add_argument("--minutes", type=float, default=0.0)
    ap.add_argument("--held-too", action="store_true")
    ap.add_argument("--seed", type=int, default=175)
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
    tdir = Path(a.teacher) if a.teacher else Path(a.teacher_ema).parent
    tmeta_p = Path(a.teacher_meta) if a.teacher_meta else (tdir / "meta.json")
    tmeta = json.loads(tmeta_p.read_text())
    dev = device()
    torch.manual_seed(a.seed)
    H = int(tmeta.get("crop", 256))
    assert H == 256, f"level_distill requires native H=256 (got {H}) so h_real_clean matches assemble_gpu_batch"
    if a.student_steps >= 2 and float(a.mid_sigma) < 0.35:
        raise ValueError(f"--mid-sigma must be >= 0.35 for Split-FP32 parity (got {a.mid_sigma})")
    ch = tuple(tmeta["ch"])
    attn_levels = tuple(tmeta["attn_levels"]) if tmeta.get("attn_levels") is not None else None
    sp_slice = tuple(tmeta["sp_slice"]) if tmeta.get("sp_slice") is not None else None

    def make_net():
        return LN.LevelUNet(
            cin=tmeta["spatial_in"], cond_dim=tmeta["cond_dim"], ch=ch,
            blocks=tmeta["blocks"], td=tmeta["td"], attn=bool(tmeta["attn"]),
            attn_levels=attn_levels, sp_slice=sp_slice,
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

    lv30_net, lv30_meta = None, None
    if a.lv30_onpolicy_ckpt and Path(a.lv30_onpolicy_ckpt).is_file() and a.onpolicy_prob > 0.0:
        lv30_net, lv30_meta = OP.load_frozen_lv30(a.lv30_onpolicy_ckpt, a.lv30_onpolicy_meta or None, dev)
        print(f"Loaded frozen lv30 on-policy synthesizer: {a.lv30_onpolicy_ckpt} (prob={a.onpolicy_prob})", flush=True)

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
    dem_disc = OP.DemGradDiscHead(hidden=64 if not a.dry_run else 16, ref_m=1.5).to(dev)
    unc = LT.Uncertainty().to(dev)

    opt_g = torch.optim.AdamW(list(student.parameters()) + list(unc.parameters()), lr=a.lr, betas=(0.9, 0.99))
    opt_fake = torch.optim.AdamW(fake_net.parameters(), lr=a.fake_lr, betas=(0.9, 0.99))
    opt_disc = torch.optim.AdamW(
        list(disc_head.parameters()) + list(dem_disc.parameters()),
        lr=a.disc_lr, betas=(0.5, 0.99),
    )

    coarse_deg_prob = float(a.coarse_deg_prob) if float(a.coarse_deg_prob) >= 0.0 else (0.28 if a.bare_earth_c30 else 0.0)
    eff_guide = float(a.guide) if guide_net is not None else 1.0
    meta = {
        **tmeta, "distilled": True, "distill_method": "ect+dmd2_ttur5_msgan_demgrad_onpolicy",
        "teacher_ema": str(t_ema_p.name), "guide_ema": (Path(a.guide_ema).name if a.guide_ema else ""), "guide": eff_guide,
        "student_steps": int(a.student_steps), "mid_sigma": float(a.mid_sigma),
        "gan_w": a.gan_w, "demgrad_w": a.demgrad_w, "sharp_w": a.sharp_w, "syn_sharp_w": a.syn_sharp_w,
        "flat_w": a.flat_w, "anchor_w": a.anchor_w, "ttur": a.ttur,
        "huber_c": a.huber_c, "bare_earth_c30": bool(a.bare_earth_c30), "coarse_deg_prob": coarse_deg_prob,
        "lv30_onpolicy": bool(lv30_net is not None), "onpolicy_prob": float(a.onpolicy_prob),
        "zero_worldclim": True,
    }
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
            dem_disc.load_state_dict(st["dem_disc"])
            opt_disc.load_state_dict(st["opt_disc"])
        except Exception as _e:
            print(f"Upgraded DemGradDiscHead detected on resume ({_e}) -> re-warming Phase B from ECT cleanly!", flush=True)
            d_warmed = False
            dmd_done = 0
            best_score = float("inf")
        for pg in opt_g.param_groups:
            pg["lr"] = a.lr
        for pg in opt_fake.param_groups:
            pg["lr"] = a.fake_lr
        for pg in opt_disc.param_groups:
            pg["lr"] = a.disc_lr
        print(f"resumed lv75 distill: ect={ect_done}/{a.ect_steps} dmd={dmd_done}/{a.dmd_steps} d_warmed={d_warmed} best={best_score} lrs=({a.lr:.1e},{a.fake_lr:.1e},{a.disc_lr:.1e})", flush=True)

    student, run_s = cuda_speed(student, a.speed)
    teacher, run_t = cuda_speed(teacher, a.speed)
    target_ema, run_tgt = cuda_speed(target_ema, a.speed)
    anchor_net, run_anc = cuda_speed(anchor_net, a.speed)
    run_g = cuda_speed(guide_net, a.speed)[1] if guide_net is not None else None
    fake_net, run_fake = cuda_speed(fake_net, a.speed)

    rim_w = torch.ones((1, 1, H, H), device=dev)  # uniform 1.0 matching level_train.py (exact Tweedie parity)

    drop = dict(meta["drop"])
    drop["all"] = 0.0
    gen = torch.Generator(device="cpu").manual_seed(a.seed + ect_done + dmd_done)
    t_start = time.time()

    pack_paths = sorted(glob.glob(a.packs))
    if a.dry_run and not pack_paths:
        def _fake_stream():
            while True:
                yield (
                    torch.randn(a.batch, 256, 256),
                    torch.randn(a.batch, 96, 96) * 20.0,
                    torch.full((a.batch, 96, 96), 4.0),
                    torch.zeros(a.batch, 256, 256),
                    torch.zeros(a.batch, LN.COND_DIM),
                    torch.full((a.batch,), 800.0),
                )
        stream = _fake_stream()
    else:
        bed_dz_val = float(tmeta.get("bed_dz", LI.BED_DZ))
        packs = LT.Packs(pack_paths, tmeta.get("land_share", 0.6), False, False, bare_earth_c30=a.bare_earth_c30, bed_dz=bed_dz_val)
        print(json.dumps({"packs": packs.count, "device": str(dev), "bare_earth_c30": a.bare_earth_c30, "bed_dz": bed_dz_val}), flush=True)
        stream = batch_stream(lambda rng: packs.make_raw_batch(rng, a.batch, 4.0, family_balance=0.80, return_cmean=True),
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
        r_c, c30_c, ar_c, bd_c, cv_c, cm_c = next(stream)
        r = r_c.to(dev, non_blocking=True)
        c30 = c30_c.to(dev, non_blocking=True)
        ar = ar_c.to(dev, non_blocking=True)
        bd = bd_c.to(dev, non_blocking=True)
        cv = cv_c.to(dev, non_blocking=True)
        cm = cm_c.to(dev, non_blocking=True)
        B = r.shape[0]
        # Exact aligned real 7.5 m LiDAR elevation (first=0 on 384x384 then crop [MARGIN7:MARGIN7+256], NEVER first=MARGIN7!)
        sl_m = slice(LI.MARGIN7, LI.MARGIN7 + 256)
        cop_real = LI.up30_t(c30, n=384, first=0)[:, sl_m, sl_m]
        h_real_clean = cop_real + r

        is_syn = torch.zeros(B, device=dev, dtype=torch.bool)
        do_syn_c = torch.zeros(B, dtype=torch.bool)
        c30_in = c30
        ar_in = ar
        r_in = r
        if allow_onpolicy and lv30_net is not None and a.onpolicy_prob > 0.0:
            do_syn_c = torch.rand(B, generator=gen) < float(a.onpolicy_prob)
            if bool(do_syn_c.any()):
                idx_syn = torch.nonzero(do_syn_c, as_tuple=False).squeeze(1)
                idx_syn_g = idx_syn.to(dev, non_blocking=True)
                c30_in = c30.clone()
                c30_syn = OP.synthesize_lv30_c30_gpu(lv30_net, lv30_meta, c30[idx_syn_g], gen, amp=a.amp, c_mean=cm[idx_syn_g], fam_oh=cv[idx_syn_g, 6:26])
                c30_in[idx_syn_g] = c30_syn
                # Recompute D8 drainage on synthesized c30 in parallel (NEVER leak GT coarse drainage!) & real residual vs syn coarse
                from concurrent.futures import ThreadPoolExecutor
                ar_in = ar.clone()
                c_np = c30_syn.detach().cpu().numpy()
                if len(c_np) > 1:
                    with ThreadPoolExecutor(max_workers=min(len(c_np), 8)) as ex:
                        ar_syn = np.stack(list(ex.map(lambda x: np.log10(LD.area_m2(x)).astype(np.float32), [c_np[j] for j in range(len(c_np))])), axis=0)
                else:
                    ar_syn = np.log10(LD.area_m2(c_np[0])).astype(np.float32)[None]
                ar_in[idx_syn_g] = torch.from_numpy(ar_syn).to(dev, non_blocking=True)
                cop_syn = LI.up30_t(c30_syn, n=384, first=0)[:, sl_m, sl_m]
                r_in = r.clone()
                r_in[idx_syn_g] = (cop_real[idx_syn_g] + r[idx_syn_g]) - cop_syn
                is_syn = do_syn_c.to(dev, non_blocking=True)

        # Skip coarse blur ONLY on synthetic rows via per-row mask (default 0.0 for real cop30, 0.28 for bare_earth_c30)
        y, cond_sp, cond_vec = LT.assemble_gpu_batch(
            r_in, c30_in, ar_in, bd, cv, meta, H, drop, 0.12, gen,
            coarse_deg_prob=coarse_deg_prob, skip_deg_mask=do_syn_c,
        )
        return y, cond_sp, cond_vec, is_syn, h_real_clean

    def run_d_step(y, cond_sp, cond_vec, is_syn, h_real_clean, use_step2=None):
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
        f_loss = (w_f * ((f_pred.float() - x_gen_det) ** 2) * rim_w).mean()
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
            y_l = y[real_mask]
            xg_l = x_gen_det[real_mask]
            csp_l = cond_sp[real_mask]
            cv_l = cond_vec[real_mask]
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

        if a.demgrad_w > 0:
            with torch.no_grad():
                h_gen_det = _decode_rel_h75(x_gen_det, cond_sp, meta)
                dg_r = dem_disc.dem_features(h_real_clean).detach()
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

    # ==== PHASE A: Heun ECT Warm-Start (Static-Shape Split-FP32 below sigma<0.35 -> r_sig>=0.2625 in bf16) ====
    t_log, seen_cm, nan_streak = time.time(), [], 0
    while ect_done < a.ect_steps:
        y, cond_sp, cond_vec, _, _ = fetch_batch(allow_onpolicy=False)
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
        huber = (torch.sqrt(diff ** 2 + a.huber_c ** 2) - a.huber_c) * rim_w
        cm_per = huber.mean((1, 2, 3)) / (sigma - r_sig).clamp(min=1e-3) * sigma.clamp(max=10.0)
        u_w = unc(sigma)
        loss_cm = (cm_per / torch.exp(u_w) + u_w).mean()

        if not torch.isfinite(loss_cm):
            nan_streak += 1
            if nan_streak >= 20:
                raise RuntimeError(f"level_distill Phase A aborted after {nan_streak} consecutive non-finite steps")
            continue
        opt_g.zero_grad(set_to_none=True)
        loss_cm.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(list(student.parameters()) + list(unc.parameters()), 1.0))
        if not math.isfinite(gn):
            opt_g.zero_grad(set_to_none=True)
            nan_streak += 1
            if nan_streak >= 20:
                raise RuntimeError(f"level_distill Phase A aborted after {nan_streak} consecutive non-finite grad norms")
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
            print(f"[Phase A ECT lv75] {ect_done:5d}/{a.ect_steps} | cm={np.mean(seen_cm):.4f} | {(time.time()-t_log):.1f}s", flush=True)
            t_log, seen_cm = time.time(), []
        if check_time():
            return

    if not d_warmed:
        anchor_net.load_state_dict(eval_ema.net.state_dict())
        set_requires_grad(anchor_net, False)
        torch.save(eval_ema.net.state_dict(), out / "student-ect.pt")
        ect_push = [ck, meta_f, out / "student-ect.pt"]
        if E.FIX.exists() and not a.dry_run:
            eval_list = [a.student_steps] + ([2] if (a.also_eval_2step and a.student_steps == 1) else [])
            for ns_ev in eval_list:
                rec, grounds_ect = sit_exam_fewstep(eval_ema.net, meta, dev, ns_ev, a.mid_sigma, tile=H, quick=a.exam_quick, amp=False)
                sc = exam75_score(rec)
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
                q = rec["summary"]
                print(f"EXAM75 [ECT {ns_ev}-step] " + json.dumps({
                    "score": sc, "am": q["amount"]["median"], "w20": q["amount"]["windows_within_20_percent"],
                    "flats": q["flats"]["median"], "kid": q["look"]["kid"],
                }), flush=True)
        print(f"[Phase B lv75] warming fake_net + MultiScaleDiscHead + DemGrad for {a.d_warmup} steps...", flush=True)
        for w_i in range(a.d_warmup):
            y, csp, cv, is_syn, hr = fetch_batch(allow_onpolicy=True)
            use_s2_w = (a.student_steps >= 2) and (w_i % 4 != 3)
            fl, dl, dml = run_d_step(y, csp, cv, is_syn, hr, use_step2=use_s2_w)
            if (w_i + 1) % max(1, a.d_warmup // 4) == 0:
                print(f"  d_warmup {w_i+1}/{a.d_warmup} | fake_edm={fl:.4f} disc={dl:.4f} dem={dml:.4f}", flush=True)
        d_warmed = True
        save()
        LT.push_files(a.push, ect_push, sync=False)

    # ==== PHASE B: Fixed-Normalizer DMD2 (5:1 TTUR, Split-FP32 <0.25) + MultiScaleDiscHead + Unpaired DemGrad ====
    t_log, nan_streak = time.time(), 0
    seen_dmd, seen_gan, seen_dem, seen_sh, seen_fl, seen_anc, seen_f, seen_d = [], [], [], [], [], [], [], []
    while dmd_done < a.dmd_steps:
        use_step2 = (a.student_steps >= 2) and (dmd_done % 4 != 3)
        for _ in range(a.ttur):
            y_d, csp_d, cv_d, syn_d, hr_d = fetch_batch(allow_onpolicy=True)
            fl, dl, _ = run_d_step(y_d, csp_d, cv_d, syn_d, hr_d, use_step2=use_step2)
            seen_f.append(fl)
            seen_d.append(dl)

        y, cond_sp, cond_vec, is_syn, h_real_clean = fetch_batch(allow_onpolicy=True)
        B = y.shape[0]
        set_requires_grad(fake_net, False)
        set_requires_grad(disc_head, False)
        set_requires_grad(dem_disc, False)
        x_gen, x_in_anc, sig_anc = sample_student_train(
            run_s, LN.denoise, y.shape, cond_sp, cond_vec, gen, dev, a.amp, LN.SMAX,
            student_steps=(2 if use_step2 else 1), mid_sigma=a.mid_sigma, detach_first=True,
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
        loss_dmd = 0.5 * (((x_gen - dmd_tgt) ** 2) * rim_w).mean()

        loss_gan = torch.zeros((), device=dev)
        real_mask = ~is_syn
        if int(real_mask.sum()) >= 2 and a.gan_w > 0:
            xg_l = x_gen[real_mask]
            csp_l = cond_sp[real_mask]
            cv_l = cond_vec[real_mask]
            Bl = xg_l.shape[0]
            u_g = torch.rand(Bl, generator=gen).to(dev, non_blocking=True)
            s_g = torch.exp(math.log(0.03) + u_g * (math.log(1.5) - math.log(0.03)))
            zg = torch.randn(xg_l.shape, generator=gen).to(dev, non_blocking=True)
            _, feats_g = denoise_split_fp32(fake_net, LN.denoise, xg_l + s_g.view(-1, 1, 1, 1) * zg, s_g, csp_l, cv_l, amp=a.amp, return_feats=True)
            lg_list = disc_head([f.float() for f in feats_g])
            loss_gan = sum(-lg.mean() for lg in lg_list) / len(lg_list)

        need_dem = (a.demgrad_w > 0 or a.sharp_w > 0 or a.syn_sharp_w > 0 or a.flat_w > 0)
        h_gen_r = _decode_rel_h75(x_gen, cond_sp, meta) if need_dem else None
        loss_dem = torch.zeros((), device=dev)
        if a.demgrad_w > 0:
            with torch.no_grad():
                lr_dem = [l.detach() for l in dem_disc(dem_disc.dem_features(h_real_clean))]
            lf_dem = dem_disc(dem_disc.dem_features(h_gen_r))
            loss_dem = OP.r3gan_g_loss(lr_dem, lf_dem)

        loss_sharp = torch.zeros((), device=dev)
        loss_flat = torch.zeros((), device=dev)
        if int(real_mask.sum()) >= 2:
            if a.sharp_w > 0:
                loss_sharp = OP.pixel_sharpness_loss(
                    h_gen_r[real_mask], h_real_clean[real_mask], scale_ref=0.10,
                    deficit_mult=1.0, overshoot_mult=1.0, dx=7.5, min_deg=10.0, slope_sigma=2.0, unpaired=False,
                )
            if a.flat_w > 0:
                loss_flat = (
                    OP.flat_quietness_loss(h_gen_r[real_mask], h_real_clean[real_mask], dx=7.5, min_deg=0.0, max_deg=2.5, eps=0.02, unpaired=False, overshoot_mult=1.8, local_w=0.5)
                    + OP.flat_quietness_loss(h_gen_r[real_mask], h_real_clean[real_mask], dx=7.5, min_deg=2.5, max_deg=5.0, eps=0.02, unpaired=False, overshoot_mult=1.8, local_w=0.5)
                )

        loss_syn_sharp = torch.zeros((), device=dev)
        syn_mask = is_syn
        if int(syn_mask.sum()) >= 2:
            syn_frac = syn_mask.float().mean()
            if a.syn_sharp_w > 0:
                loss_syn_sharp = syn_frac * OP.pixel_sharpness_loss(
                    h_gen_r[syn_mask], h_real_clean[syn_mask], scale_ref=0.10,
                    deficit_mult=1.0, overshoot_mult=1.0, dx=7.5, min_deg=10.0, slope_sigma=2.0, unpaired=True,
                )
            if a.flat_w > 0:
                loss_flat = loss_flat + syn_frac * (
                    OP.flat_quietness_loss(h_gen_r[syn_mask], h_real_clean[syn_mask], dx=7.5, min_deg=0.0, max_deg=2.5, eps=0.02, unpaired=True, overshoot_mult=1.8, local_w=0.5)
                    + OP.flat_quietness_loss(h_gen_r[syn_mask], h_real_clean[syn_mask], dx=7.5, min_deg=2.5, max_deg=5.0, eps=0.02, unpaired=True, overshoot_mult=1.8, local_w=0.5)
                )

        nf_anc = B if (use_step2 and float(a.mid_sigma) < 0.25) else 0
        with torch.no_grad():
            x_anc = denoise_split_fp32(run_anc, LN.denoise, x_in_anc, sig_anc, cond_sp, cond_vec, amp=a.amp, n_fp32=nf_anc).float()
        da = x_gen - x_anc
        loss_anc = ((torch.sqrt(da ** 2 + a.huber_c ** 2) - a.huber_c) * rim_w).mean()

        loss_g = (loss_dmd + a.gan_w * loss_gan + a.demgrad_w * loss_dem
                  + a.sharp_w * loss_sharp + a.syn_sharp_w * loss_syn_sharp
                  + a.flat_w * loss_flat + a.anchor_w * loss_anc)
        if not torch.isfinite(loss_g):
            nan_streak += 1
            if nan_streak >= 20:
                raise RuntimeError(f"level_distill Phase B aborted after {nan_streak} consecutive non-finite steps")
            continue
        opt_g.zero_grad(set_to_none=True)
        loss_g.backward()
        gn = float(torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0))
        if not math.isfinite(gn):
            opt_g.zero_grad(set_to_none=True)
            nan_streak += 1
            if nan_streak >= 20:
                raise RuntimeError(f"level_distill Phase B aborted after {nan_streak} consecutive non-finite grad norms")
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
            print(f"[Phase B lv75] G={dmd_done:4d}/{a.dmd_steps} | dmd={np.mean(seen_dmd):.4f} "
                  f"gan={np.mean(seen_gan):+.3f} dem={np.mean(seen_dem):.3f} sh={np.mean(seen_sh):.4f} "
                  f"fl={np.mean(seen_fl):.4f} anc={np.mean(seen_anc):.4f} | "
                  f"fake={np.mean(seen_f):.4f} disc={np.mean(seen_d):.4f} | {(time.time()-t_log):.1f}s", flush=True)
            t_log = time.time()
            seen_dmd, seen_gan, seen_dem, seen_sh, seen_fl, seen_anc, seen_f, seen_d = [], [], [], [], [], [], [], []

        if a.exam_every and (dmd_done % a.exam_every == 0 or dmd_done == a.dmd_steps):
            sp = out / f"student-g{dmd_done}.pt"
            torch.save(eval_ema.net.state_dict(), sp)
            torch.save(eval_ema.net.state_dict(), out / "ema.pt")
            pushed = [ck, meta_f, sp, out / "ema.pt"]
            if E.FIX.exists():
                eval_list = [a.student_steps] + ([2] if (a.also_eval_2step and a.student_steps == 1) else [])
                for ns_ev in eval_list:
                    t_e = time.time()
                    rec, grounds_g = sit_exam_fewstep(eval_ema.net, meta, dev, ns_ev, a.mid_sigma, tile=H, quick=a.exam_quick, amp=False)
                    sc = exam75_score(rec)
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
                    q = rec["summary"]
                    print(f"EXAM75 [{ns_ev}-step G={dmd_done}] " + json.dumps({
                        "score": sc, "best": best_score,
                        "am": q["amount"]["median"], "w20": q["amount"]["windows_within_20_percent"], "of": q["windows"],
                        "sharp_1px": rec.get("sharp_1px"),
                        "sm": q["amount"]["patches"]["smoothest_quarter"], "rg": q["amount"]["patches"]["roughest_quarter"],
                        "flats": q["flats"]["median"], "kid": q["look"]["kid"],
                        "dial": rec.get("dial_probe"), "sec": rec["seconds"],
                    }), flush=True)
            save()
            LT.push_files(a.push, pushed, sync=(dmd_done == a.dmd_steps))

        if check_time():
            return

    save()
    if not (out / "best.pt").exists():
        torch.save(eval_ema.net.state_dict(), out / "best.pt")
    print(f"level_distill (lv75) DONE | ect={ect_done} dmd={dmd_done} best={best_score}", flush=True)


if __name__ == "__main__":
    main()
