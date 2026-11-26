#!/usr/bin/env python3
"""Production Stage G 960 m -> 240 m Teacher Trainer (`g2_train.py`).

Clean-room EDM trainer for `LevelG2UNet` (Pilgrim `LevelUNet-v2` adapted for 5-level 960 m -> 240 m terrain):
  - `GroupNorm(8, c)` + global L3/L4 self-attention (bounded O(1) activations, full 61.44 km watershed ERF,
    zero FP16 ANE overflow) with bounded `AdamW(2e-4)` and `P_MEAN = log(2.0)`.
  - Balanced 19-family sampling from step 0 (`--family-share 0.65`), configurable clean-plan share (`--clean-share`),
    `PerChannelUncertainty(3)`, dual `PowerEma(0.05, 0.10)`, and matched `ema-guide.pt` at 25% of Stage 2.
  - Monitors `h_mid_rms` and `cemb_fam_ratio` continuously to guard against activation blowup or weak family conditioning.

Usage:
  ~/Code/Pilgrim/build/td-venv/bin/python stage_g/g2_train.py \
      --pack build/g2-check5-pack --fixture build/exam240_fixture.npz --out build/g2_train_dry --dry-run
"""
from __future__ import annotations

import argparse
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


def _set_opt_lr(opt: torch.optim.Optimizer, lr: float):
    for g in opt.param_groups:
        g["lr"] = lr


@torch.no_grad()
def _cemb_family_ratio(net: torch.nn.Module, dev: torch.device) -> float:
    """Measure ||cemb(karst) - cemb(glacial)|| / ||temb(t=0)|| (Pilgrim lv30 healthy reference: ~0.82)."""
    cv_k = torch.from_numpy(G.build_cond_vec_np(G.FAMILIES.index("karst"), True, 0.0, False))[None].to(dev)
    cv_g = torch.from_numpy(G.build_cond_vec_np(G.FAMILIES.index("glacial"), True, 0.0, False))[None].to(dev)
    t0 = torch.zeros(1, device=dev)
    h2 = net.td // 2
    f = torch.exp(-torch.arange(h2, device=dev, dtype=torch.float32) * (9.2 / h2))
    ang = t0[:, None] * f[None, :] * 100.0
    te = net.temb(torch.cat([torch.sin(ang), torch.cos(ang)], dim=1))
    ck, cg = net.cemb(cv_k), net.cemb(cv_g)
    return round(float((ck - cg).norm() / te.norm().clamp(min=1e-6)), 4)


@torch.no_grad()
def _eval_val_edm(net: torch.nn.Module, val_batches: list[dict], dev: torch.device, amp: bool,
                  p_mean: float, p_std: float = 1.4) -> dict:
    net.eval()
    gen = torch.Generator(device="cpu").manual_seed(999)
    ch_err = torch.zeros(G.OUT_CH, dtype=torch.float64)
    ch_w = torch.zeros(G.OUT_CH, dtype=torch.float64)
    hmid_rms = []
    for b in val_batches:
        y, csp, cv, mask = b["y"], b["cond_sp"], b["cond_vec"], b["mask"]
        B = y.shape[0]
        sigma = torch.exp(torch.randn(B, generator=gen) * p_std + p_mean).clamp(N.SMIN, N.SMAX).to(dev)
        z = torch.randn(y.shape, generator=gen).to(dev)
        noisy = y + sigma.view(B, 1, 1, 1) * z
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type == "cuda"):
            pred, feats = N.denoise_g2(net, noisy, sigma, csp, cv, return_feats=True)
        hmid_rms.append(float(feats[-1].float().pow(2).mean().sqrt()))
        w_edm = ((sigma ** 2 + 1.0) / (sigma ** 2)).view(B, 1, 1, 1)
        sq = (pred.float() - y).pow(2) * w_edm * mask
        ch_err += sq.sum(dim=(0, 2, 3)).cpu().double()
        ch_w += (w_edm * mask).sum(dim=(0, 2, 3)).cpu().double()
    per_ch = [float(ch_err[c] / ch_w[c]) if float(ch_w[c]) > 0.0 else 0.0 for c in range(G.OUT_CH)]
    active_ch = [v for c, v in enumerate(per_ch) if float(ch_w[c]) > 0.0]
    return {
        "val_mse_total": round(float(np.mean(active_ch)) if active_ch else 0.0, 5),
        "val_mse_ch": [round(float(v), 5) for v in per_ch],
        "h_mid_rms": round(float(np.mean(hmid_rms)), 2),
        "cemb_fam_ratio": _cemb_family_ratio(net, dev),
    }


def _run_exam240(
    net: torch.nn.Module,
    dev: torch.device,
    fixture_path: Path,
    steps: int = 20,
    guide: float = 1.0,
    guide_net: torch.nn.Module | None = None,
    apg_eta: float = 1.0,
    amp: bool = True,
    sheet_path: Path | None = None,
) -> dict:
    import exam240 as EX
    t0 = time.time()
    rep, vis, bvis = EX.evaluate_model(
        "g2", g2_net=net.eval(), g2_dev=dev, g2_steps=steps,
        g2_guide=guide, g2_guide_net=guide_net, g2_apg_eta=apg_eta,
        amp=amp, fixture_path=fixture_path, skip_lv30=True, return_buyer_vis=True,
    )
    if sheet_path is not None:
        EX.render_g2_sheet(fixture_path, vis, bvis, sheet_path, title=f"steps={steps} g={guide} eta={apg_eta}")
    rep["elapsed_s"] = round(time.time() - t0, 1)
    return rep


def _compact_exam(rep: dict) -> dict:
    out = {"elapsed_s": rep.get("elapsed_s")}
    for k in ("below_60", "above_60", "lidar_240", "coastal"):
        g = rep.get(k) or {}
        if g:
            out[k] = {
                "hp": g.get("hp_ratio_med"),
                "hp_in20": g.get("hp_within_20"),
                "b0": g.get("band0_ratio_med"),
                "b0_in10": g.get("band0_within_10"),
                "psd48": g.get("psd_048_070_med"),
                "drift_m": g.get("plan_mean_drift_med_m"),
                "hs": g.get("hs_corr_med"),
                "hs7km": g.get("hs_corr_7km_med"),
                "rdg4km": g.get("rdg_ge4km_drawn_vs_truth_pct"),
                "pit10": g.get("flood_pit_gt10m_pct_drawn_vs_truth"),
                "fill_m": g.get("mean_fill_m_drawn_vs_truth"),
                "amp_kid": g.get("patch_kid"),
                "struct_kid": g.get("struct_kid"),
                "coh": g.get("coherence_drawn_vs_truth"),
                "ssink": g.get("soft_sink_m_drawn_vs_truth"),
            }
    out["nk_hydro"] = rep.get("below_60_nonkarst_hydro")
    out["seam"] = rep.get("seam")
    out["dial"] = rep.get("dial_probe")
    out["sketch"] = rep.get("sketch_probe")
    out["untold"] = rep.get("untold_spread_probe")
    out["family_swap"] = rep.get("family_swap_probe")
    return out


def _eval_sweep(args, dev: torch.device):
    out_dir = Path(args.out)
    fixture_path = Path(args.fixture)
    assert fixture_path.is_file(), f"Fixture not found: {fixture_path}"

    guide_p = out_dir / "ema-guide.pt"
    guide_net = N.load_g2_from_ckpt(guide_p, dev)[0] if guide_p.is_file() else None
    results = []
    for ema_name in ("ema-0.05.pt", "ema-0.10.pt"):
        ep = out_dir / ema_name
        if not ep.is_file():
            continue
        net, _ = N.load_g2_from_ckpt(ep, dev)
        configs = [(1.0, 1.0, False)]
        if guide_net is not None:
            configs += [(1.25, 1.0, True), (1.25, 0.25, True), (1.5, 0.25, True), (1.5, 0.0, True)]
        for g_val, eta_val, use_ag in configs:
            tag = f"{ema_name[:-3]}_g{g_val}_eta{eta_val}_{'ag' if use_ag else 'noag'}"
            rep = _run_exam240(
                net, dev, fixture_path, steps=args.exam_steps,
                guide=g_val, guide_net=(guide_net if use_ag else None),
                apg_eta=eta_val, amp=args.amp,
                sheet_path=out_dir / f"sweep_{tag}.jpg",
            )
            rec = {"tag": tag, "ema": ema_name, "guide": g_val, "apg_eta": eta_val, "autoguidance": use_ag, **_compact_exam(rep)}
            results.append(rec)
            print(f"[SWEEP {tag}] {json.dumps(rec)}", flush=True)
    (out_dir / "eval_sweep.json").write_text(json.dumps(results, indent=1) + "\n")
    sync_async(out_dir, args.sync_dir or None, ("eval_sweep.json",), wait=True)


def train(args):
    t_global = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    sync_dir = args.sync_dir or None
    fixture_path = Path(args.fixture) if args.fixture else None

    if args.dry_run:
        args.steps_128 = 2
        args.steps_256 = 2
        args.bs_128 = 4
        args.bs_256 = 4
        args.val_every = 2
        args.save_every = 2
        args.exam_every = 0
        args.workers = 0
        args.speed = "eager"
        args.amp = False

    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    if dev.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    if args.eval_sweep:
        _eval_sweep(args, dev)
        return

    ds = P.G2ShardDataset(args.pack)
    n_val = min(32, max(8, ds.n // 16))
    val_idx = np.arange(0, n_val)
    train_idx = np.arange(n_val, ds.n)

    rng_v = np.random.default_rng(999)
    val_batches = []
    vbs = min(8, len(val_idx))
    for i in range(0, len(val_idx), vbs):
        raw_v = ds.make_cpu_raw(val_idx[i:i + vbs], rng_v, clean_share=args.clean_share)
        val_batches.append(P.assemble_g2_batch(raw_v, dev, crop_sz=256, center_crop=True))

    meta = N.default_arch_meta(dry_run=args.dry_run)
    torch.manual_seed(args.seed)
    net = N.build_g2_net(meta).to(dev)
    unc = O.PerChannelUncertainty(G.OUT_CH).to(dev)
    opt = O.build_g2_optimizer(net, unc, adam_lr=args.adam_lr, wd=args.wd)
    ema05 = O.PowerEma(net, sigma_rel=0.05)
    ema10 = O.PowerEma(net, sigma_rel=0.10)

    step_total = 0
    done_128 = 0
    done_256 = 0
    guide_saved = (out_dir / "ema-guide.pt").is_file()

    ckpt_path = out_dir / "ckpt.pt"
    if args.resume and not ckpt_path.is_file() and sync_dir:
        n_pulled = HFS.pull_resume_target(sync_dir, out_dir, ("ckpt.pt", "ema-0.05.pt", "ema-0.10.pt", "ema-guide.pt", "train.jsonl", "eval.jsonl"))
        if n_pulled:
            print(f"Pulled {n_pulled} resume files from {sync_dir}", flush=True)
        guide_saved = (out_dir / "ema-guide.pt").is_file()

    if args.resume and ckpt_path.is_file():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["net"])
        unc.load_state_dict(ck["unc"])
        opt.load_state_dict(ck["opt"])
        ema05.net.load_state_dict(ck["ema05"])
        ema10.net.load_state_dict(ck["ema10"])
        step_total = int(ck["step_total"])
        done_128 = int(ck["done_128"])
        done_256 = int(ck["done_256"])
        guide_saved = bool(ck.get("guide_saved", guide_saved))
        print(f"Resumed from {ckpt_path}: step_total={step_total} done_128={done_128} done_256={done_256}", flush=True)
    elif args.init_from and Path(args.init_from).is_file():
        ck = torch.load(args.init_from, map_location="cpu", weights_only=False)
        sd = ck.get("ema", ck.get("net", ck))
        net.load_state_dict(sd)
        ema05.net.load_state_dict(sd)
        ema10.net.load_state_dict(sd)
        print(f"Warm-started net & EMAs from {args.init_from} (fresh optimizer & LR schedule)", flush=True)

    params_m = round(sum(p.numel() for p in net.parameters()) / 1e6, 2)
    workers = args.workers if args.workers >= 0 else (0 if sys.platform == "darwin" else max(2, min(8, (os.cpu_count() or 4) - 2)))
    print(
        json.dumps({
            "arch": meta["arch"],
            "device": str(dev),
            "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else str(dev),
            "params_m": params_m,
            "n_train": len(train_idx),
            "n_val": len(val_idx),
            "workers": workers,
            "steps_128": args.steps_128,
            "bs_128": args.bs_128,
            "steps_256": args.steps_256,
            "bs_256": args.bs_256,
            "p_mean_256": round(args.p_mean_256, 4),
            "p_std": round(args.p_std, 4),
            "lr_ref": args.lr_ref,
            "init_from": args.init_from,
            "family_share": args.family_share,
            "clean_share": args.clean_share,
            "adam_lr": args.adam_lr,
            "wd": args.wd,
        }),
        flush=True,
    )

    sync_files = ("ckpt.pt", "ema-0.05.pt", "ema-0.10.pt", "ema-guide.pt", "train.jsonl", "eval.jsonl")

    def save_checkpoint(wait_sync: bool = False):
        _atomic_save({
            "net": net.state_dict(),
            "unc": unc.state_dict(),
            "opt": opt.state_dict(),
            "ema05": ema05.net.state_dict(),
            "ema10": ema10.net.state_dict(),
            "step_total": step_total,
            "done_128": done_128,
            "done_256": done_256,
            "guide_saved": guide_saved,
            "meta": meta,
        }, ckpt_path)
        _atomic_save({"ema": ema05.net.state_dict(), "step": step_total, "sigma_rel": 0.05, "meta": meta}, out_dir / "ema-0.05.pt")
        _atomic_save({"ema": ema10.net.state_dict(), "step": step_total, "sigma_rel": 0.10, "meta": meta}, out_dir / "ema-0.10.pt")
        sync_async(out_dir, sync_dir, sync_files, wait=wait_sync)

    stages = [
        ("res128", 128, args.steps_128, args.bs_128, args.p_mean_256 - math.log(2.0), 1.0, 500, 4000),
        ("res256", 256, args.steps_256, args.bs_256, args.p_mean_256, 1.0 if args.steps_128 == 0 else 0.85, 500, args.lr_ref),
    ]

    stop_for_time = False
    for st_name, res_hw, st_target, bs, p_mean, lr_mult, warm_s, ref_s in stages:
        st_done = done_128 if res_hw == 128 else done_256
        if st_target <= 0 or st_done >= st_target:
            if st_target > 0:
                print(f"Stage {st_name} already complete ({st_done}/{st_target}).", flush=True)
            continue

        if dev.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        run_net = torch.compile(net) if (dev.type == "cuda" and args.speed == "compile") else net
        net.train()

        rng = np.random.default_rng(args.seed + res_hw * 17 + st_done)
        gen = torch.Generator(device="cpu").manual_seed(args.seed + res_hw * 31 + st_done)
        stream = _make_raw_stream(
            ds, train_idx, bs, seed=args.seed + res_hw * 53 + st_done,
            workers=workers, family_share=args.family_share, clean_share=args.clean_share,
        )

        loss_acc, rms_acc, dt_acc = [], [], []
        print(f"\n=== Stage {st_name} ({meta['arch']}): {st_done} -> {st_target} (bs={bs}, clean_share={args.clean_share}) ===", flush=True)

        while st_done < st_target:
            if args.max_minutes > 0 and (time.time() - t_global) / 60.0 >= args.max_minutes:
                print(f"[TIME CAP] {args.max_minutes}m reached at {st_name} step {st_done}/{st_target}", flush=True)
                stop_for_time = True
                break

            cur_lr = O.sqrt_lr(args.adam_lr * lr_mult, st_done, warmup_steps=warm_s, ref_steps=ref_s)
            _set_opt_lr(opt, cur_lr)

            t0 = time.perf_counter()
            raw = next(stream)
            batch = P.assemble_g2_batch(raw, dev, crop_sz=res_hw, rng=rng)
            y, csp, cv, mask = batch["y"], batch["cond_sp"], batch["cond_vec"], batch["mask"]

            sigma = torch.exp(torch.randn(bs, generator=gen) * args.p_std + p_mean).clamp(N.SMIN, N.SMAX).to(dev)
            z = torch.randn(y.shape, generator=gen).to(dev)
            noisy = y + sigma.view(bs, 1, 1, 1) * z

            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=args.amp and dev.type == "cuda"):
                pred, feats = N.denoise_g2(run_net, noisy, sigma, csp, cv, return_feats=True)
            pred_f = pred.float()
            w_edm = ((sigma ** 2 + 1.0) / (sigma ** 2)).view(bs, 1, 1, 1)
            m_sum = mask.sum(dim=(2, 3))
            active = (m_sum > 0.5).float()
            per_ch = ((pred_f - y).pow(2) * w_edm * mask).sum(dim=(2, 3)) / m_sum.clamp(min=1.0)
            uw = unc(sigma)
            ch_loss = (per_ch / torch.exp(uw) + uw) * active
            loss = ch_loss.sum() / active.sum().clamp(min=1.0)

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at {st_name} step {st_done}: loss={loss}")

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()

            step_total += 1
            st_done += 1
            if res_hw == 128:
                done_128 = st_done
            else:
                done_256 = st_done
            ema05.update(net, step_total)
            ema10.update(net, step_total)

            loss_acc.append(float(loss.detach()))
            rms_acc.append(float(feats[-1].detach().float().pow(2).mean().sqrt()))
            dt_acc.append((time.perf_counter() - t0) * 1e3)

            # Save matched-distribution autoguidance snapshot at 25% of Stage 2 (256x256)
            if res_hw == 256 and not guide_saved and st_done >= max(1, int(0.25 * st_target)):
                _atomic_save({"ema": ema10.net.state_dict(), "step": step_total, "done_256": st_done, "meta": meta}, out_dir / "ema-guide.pt")
                guide_saved = True
                print(f"  [GUIDE SNAPSHOT] saved ema-guide.pt at done_256={st_done}", flush=True)

            if st_done % args.log_every == 0 or st_done == st_target or st_done <= 2:
                vram = round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.type == "cuda" else 0.0
                rec = {
                    "stage": st_name, "st_step": st_done, "step": step_total,
                    "loss_edm": round(float(np.mean(loss_acc)), 4),
                    "h_mid_rms": round(float(np.mean(rms_acc)), 2),
                    "lr": round(cur_lr, 6), "ms_step": round(float(np.median(dt_acc)), 1),
                    "img_s": round(bs / max(float(np.median(dt_acc)) / 1000.0, 1e-6), 1),
                    "vram_gb": vram, "elapsed_min": round((time.time() - t_global) / 60.0, 2),
                }
                with open(out_dir / "train.jsonl", "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(json.dumps(rec), flush=True)
                loss_acc.clear(); rms_acc.clear(); dt_acc.clear()

            if args.val_every > 0 and (st_done % args.val_every == 0 or st_done == st_target):
                v05 = _eval_val_edm(ema05.net, val_batches, dev, args.amp, args.p_mean_256, args.p_std)
                v10 = _eval_val_edm(ema10.net, val_batches, dev, args.amp, args.p_mean_256, args.p_std)
                vrec = {"stage": st_name, "st_step": st_done, "step": step_total, "ema05": v05, "ema10": v10}
                with open(out_dir / "eval.jsonl", "a") as f:
                    f.write(json.dumps(vrec) + "\n")
                print(f"[VAL {st_name} {st_done}] {json.dumps(vrec)}", flush=True)
                net.train()

            if args.save_every > 0 and (st_done % args.save_every == 0 or st_done == st_target):
                save_checkpoint(wait_sync=False)

            if (
                res_hw == 256
                and args.exam_every > 0
                and fixture_path is not None
                and fixture_path.is_file()
                and (st_done % args.exam_every == 0 or st_done == st_target)
            ):
                rep = _run_exam240(
                    ema05.net, dev, fixture_path, steps=args.exam_steps,
                    guide=1.0, apg_eta=1.0, amp=args.amp,
                    sheet_path=out_dir / f"exam_s{st_done:06d}.jpg",
                )
                erec = {"stage": st_name, "st_step": st_done, "step": step_total, "exam240": _compact_exam(rep)}
                with open(out_dir / "eval.jsonl", "a") as f:
                    f.write(json.dumps(erec) + "\n")
                print(f"[EXAM240 {st_done}] {json.dumps(erec['exam240'])}", flush=True)
                if sync_dir is not None:
                    sync_async(out_dir, sync_dir, (f"exam_s{st_done:06d}.jpg", "eval.jsonl"), wait=False)
                net.train()

        save_checkpoint(wait_sync=True)
        if stop_for_time:
            break

    if not stop_for_time and args.run_sweep_at_end and fixture_path is not None and fixture_path.is_file():
        _eval_sweep(args, dev)

    print(f"g2_train finished in {(time.time() - t_global) / 60.0:.2f} min (step_total={step_total}, stop_for_time={stop_for_time})", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--fixture", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sync-dir", default="")
    ap.add_argument("--steps-128", type=int, default=0)
    ap.add_argument("--steps-256", type=int, default=80000)
    ap.add_argument("--bs-128", type=int, default=64)
    ap.add_argument("--bs-256", type=int, default=32)
    ap.add_argument("--adam-lr", type=float, default=2e-4)
    ap.add_argument("--lr-ref", type=int, default=12000)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--p-mean-256", type=float, default=-0.2)
    ap.add_argument("--p-std", type=float, default=1.4)
    ap.add_argument("--init-from", default="")
    ap.add_argument("--family-share", type=float, default=0.65)
    ap.add_argument("--clean-share", type=float, default=0.75)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--exam-every", type=int, default=10000)
    ap.add_argument("--exam-steps", type=int, default=20)
    ap.add_argument("--workers", type=int, default=-1)
    ap.add_argument("--speed", choices=("eager", "compile"), default="compile")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-minutes", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-sweep", action="store_true")
    ap.add_argument("--run-sweep-at-end", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    train(a)


if __name__ == "__main__":
    main()
