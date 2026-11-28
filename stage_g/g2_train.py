#!/usr/bin/env python3
"""Production Stage G2 960 m -> 240 m Teacher Trainer (`g2_train.py`, exact Pilgrim lv30-v2 mirror).

Clean-room EDM teacher trainer for 1-channel `LevelG2UNet`:
  - Exact 1-to-1 mirror of Pilgrim's proven `lv30_train.py`:
      * Pure 1-channel EDM MSE + learned `Uncertainty(sigma)` (`P_MEAN = log(2.0)`, `P_STD = 1.5`).
      * Coarse-derived mirror-safe scale law empirically fitted at step 0 (`fit_scale_g2`), with quadratic `blur_s`
        compensation (`70%` sharp / `30%` blurred) and fast `area960` D8 drainage injected at every resolution.
      * Bounded `AdamW(2e-4)`, `warmup=2000`, `lr_ref=20000`, dual `PowerEma(0.05, 0.10)`.
      * Saves `ema-guide.pt` at `--guide-step` (default 20,000) for mature 6x-8x Autoguidance.
      * Evaluates `exam240` (including flat-floor |Laplacian| ratio, dial_probe, blur_probe, drain_drop_probe).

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
                 family_share: float = 0.65, paired_share: float = 0.25, blur_prob: float = 0.30):
        self.ds = ds
        self.train_idx = train_idx
        self.fam_pools, self.other_pool = ds.build_sampler_pools(train_idx)
        self.family_share = float(family_share)
        self.paired_share = float(paired_share)
        self.blur_prob = float(blur_prob)
        self.bs = int(bs)
        self.seed = int(seed)

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info is not None else 0
        rng = np.random.default_rng(self.seed + 1009 * (wid + 1))
        while True:
            sel = self.ds.sample_balanced_indices(
                self.train_idx, self.fam_pools, self.other_pool, self.bs, rng,
                family_share=self.family_share, paired_share=self.paired_share,
            )
            yield self.ds.make_cpu_raw(sel, rng, blur_prob=self.blur_prob)


def _make_raw_stream(ds: P.G2ShardDataset, train_idx: np.ndarray, bs: int, seed: int, workers: int,
                     family_share: float = 0.65, paired_share: float = 0.25, blur_prob: float = 0.30):
    if workers <= 0:
        rng = np.random.default_rng(seed)
        fam_pools, other_pool = ds.build_sampler_pools(train_idx)
        while True:
            sel = ds.sample_balanced_indices(
                train_idx, fam_pools, other_pool, bs, rng,
                family_share=family_share, paired_share=paired_share,
            )
            yield ds.make_cpu_raw(sel, rng, blur_prob=blur_prob)
    loader = torch.utils.data.DataLoader(
        _RawPrefetchDS(ds, train_idx, bs, seed, family_share=family_share, paired_share=paired_share, blur_prob=blur_prob),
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
                  p_mean: float, p_std: float = 1.5) -> dict:
    net.eval()
    gen = torch.Generator(device="cpu").manual_seed(999)
    err_sum = 0.0
    w_sum = 0.0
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
        err_sum += float(sq.sum().cpu())
        w_sum += float((w_edm * mask).sum().cpu())
    val_mse = err_sum / max(w_sum, 1e-8)
    return {
        "val_mse": round(val_mse, 5),
        "h_mid_rms": round(float(np.mean(hmid_rms)), 2),
        "cemb_fam_ratio": _cemb_family_ratio(net, dev),
    }


def _run_exam240(
    net: torch.nn.Module,
    dev: torch.device,
    fixture_path: Path,
    scale_meta: dict,
    steps: int = 20,
    guide: float = 1.0,
    guide_net: torch.nn.Module | None = None,
    apg_eta: float = 1.0,
    amp: bool = True,
    sheet_path: Path | None = None,
    split: str = "val",
) -> dict:
    import exam240 as EX
    t0 = time.time()
    rep, vis, bvis = EX.evaluate_model(
        "g2", g2_net=net.eval(), g2_dev=dev, g2_scale_meta=scale_meta, g2_steps=steps,
        g2_guide=guide, g2_guide_net=guide_net, g2_apg_eta=apg_eta,
        amp=amp, fixture_path=fixture_path, skip_lv30=True, return_buyer_vis=True,
        split=split,
    )
    if sheet_path is not None:
        EX.render_g2_sheet(fixture_path, vis, bvis, sheet_path, title=f"steps={steps} g={guide} ({split})")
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
                "flat_lap": g.get("flat_lap_ratio_med"),
                "ownflat": g.get("ownflat_lap_ratio_med"),
                "ownflat_nw": g.get("ownflat_lap_nowat_ratio_med"),
                "flat_frac": g.get("flat_frac_ratio_med"),
                "hess95": g.get("hess_p95_ratio_med"),
                "rdg4km": g.get("rdg_ge4km_drawn_vs_truth_pct"),
                "pit10": g.get("flood_pit_gt10m_pct_drawn_vs_truth"),
                "fill_m": g.get("mean_fill_m_drawn_vs_truth"),
                "amp_kid": g.get("patch_kid"),
                "struct_kid": g.get("struct_kid"),
                "coh": g.get("coherence_drawn_vs_truth"),
                "ssink": g.get("soft_sink_m_drawn_vs_truth"),
            }
    out["nk_hydro"] = rep.get("below_60_nonkarst_hydro")
    out["by_family"] = rep.get("by_family")
    out["worst_windows"] = rep.get("worst_windows")
    out["source_lidar_preserve"] = rep.get("source_lidar_preserve")
    out["seam"] = rep.get("seam")
    out["dial"] = rep.get("dial_probe")
    out["blur"] = rep.get("blur_probe")
    out["drain_drop"] = rep.get("drain_drop_probe")
    out["family_swap"] = rep.get("family_swap_probe")
    return out


def _contiguous_sd(module: torch.nn.Module) -> dict:
    """Return contiguous CPU state_dict so channels_last training weights load cleanly on MPS/CoreML."""
    return {k: v.detach().contiguous().cpu() for k, v in module.state_dict().items()}


def _eval_sweep(args, dev: torch.device):
    import g2_distill as D
    out_dir = Path(args.out)
    fixture_path = Path(args.fixture)
    assert fixture_path.is_file(), f"Fixture not found: {fixture_path}"

    # Collect all available guide snapshots (ema-step010000.pt, ema-step020000.pt, or fallback ema-guide.pt)
    guide_paths = sorted(out_dir.glob("ema-step*.pt"))
    if not guide_paths and (out_dir / "ema-guide.pt").is_file():
        guide_paths = [out_dir / "ema-guide.pt"]
    guide_nets = [(gp.name, str(gp), N.load_g2_from_ckpt(gp, dev)[0]) for gp in guide_paths]

    results = []
    for ema_name in ("ema-0.05.pt", "ema-0.10.pt"):
        ep = out_dir / ema_name
        if not ep.is_file():
            continue
        net, info = N.load_g2_from_ckpt(ep, dev)
        sc_meta = N.extract_scale_meta(info["meta"])
        # Baseline (no autoguidance)
        configs: list[tuple[float, float, str | None, str | None, torch.nn.Module | None]] = [(1.0, 1.0, None, None, None)]
        for gname, gpath, gnet in guide_nets:
            for g_val in (1.15, 1.25, 1.35, 1.50):
                configs.append((g_val, 1.0, gname, gpath, gnet))
        for g_val, eta_val, gname, gpath, gnet in configs:
            gtag = gname[:-3] if gname else "noag"
            tag = f"{ema_name[:-3]}_{gtag}_g{g_val}"
            rep = _run_exam240(
                net, dev, fixture_path, sc_meta, steps=args.exam_steps,
                guide=g_val, guide_net=gnet, apg_eta=eta_val, amp=False,
                sheet_path=out_dir / f"sweep_{tag}.jpg",
            )
            score = D._exam_composite_score(rep)
            rec = {
                "tag": tag, "score": score, "teacher_ckpt": str(ep), "ema": ema_name,
                "guide_ckpt": gpath or "", "guide_name": gname or "none",
                "guide": g_val, "apg_eta": eta_val, "autoguidance": gnet is not None,
                **_compact_exam(rep),
            }
            results.append(rec)
            print(f"[SWEEP {tag}] score={score} {json.dumps(rec)}", flush=True)

    results.sort(key=lambda r: float(r["score"]))
    (out_dir / "eval_sweep.json").write_text(json.dumps(results, indent=1) + "\n")
    if results:
        winner = results[0]
        (out_dir / "sweep_winner.json").write_text(json.dumps(winner, indent=1) + "\n")
        print(f"[SWEEP WINNER] {winner['tag']} score={winner['score']} teacher={winner['teacher_ckpt']} guide={winner['guide_ckpt']} g={winner['guide']}", flush=True)
    sync_async(out_dir, args.sync_dir or None, ("eval_sweep.json", "sweep_winner.json"), wait=True)


def train(args):
    t_global = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    sync_dir = args.sync_dir or None
    fixture_path = Path(args.fixture) if args.fixture else None

    if args.dry_run:
        args.steps_256 = 2
        args.bs_256 = 4
        args.val_every = 2
        args.save_every = 2
        args.exam_every = 0
        args.guide_steps = "1"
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
    val_idx = np.unique(np.linspace(0, max(ds.n - 1, 0), n_val, dtype=np.int64))
    val_mask = np.zeros(ds.n, dtype=bool)
    val_mask[val_idx] = True
    train_idx = np.flatnonzero(~val_mask)

    workers = args.workers if args.workers >= 0 else (0 if sys.platform == "darwin" else max(4, min(16, (os.cpu_count() or 8) - 2)))
    ds.ensure_sharp_area_cache(workers=(max(1, min(os.cpu_count() or 4, 48)) if not args.dry_run else 1))

    ckpt_path = out_dir / "ckpt.pt"
    meta_path = out_dir / "meta.json"
    guide_steps_list = sorted({int(s.strip()) for s in str(args.guide_steps).split(",") if s.strip()})
    guide_filenames = tuple(f"ema-step{s:06d}.pt" for s in guide_steps_list)
    if args.resume and not ckpt_path.is_file() and sync_dir:
        n_pulled = HFS.pull_resume_target(sync_dir, out_dir, ("ckpt.pt", "meta.json", "ema-0.05.pt", "ema-0.10.pt", "ema-guide.pt", *guide_filenames, "train.jsonl", "eval.jsonl"))
        if n_pulled:
            print(f"Pulled {n_pulled} resume files from {sync_dir}", flush=True)

    # Load or empirically fit mirror-safe lv30 scale law
    scale_meta = None
    if args.resume and ckpt_path.is_file():
        ck_peek = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        scale_meta = N.extract_scale_meta(ck_peek.get("meta"))
        del ck_peek
    elif args.init_from and Path(args.init_from).is_file() and (not args.refit_scale):
        ck_peek = torch.load(args.init_from, map_location="cpu", weights_only=False)
        scale_meta = N.extract_scale_meta(ck_peek.get("meta"))
        del ck_peek
    elif meta_path.is_file():
        scale_meta = N.extract_scale_meta(json.loads(meta_path.read_text()))
    if scale_meta is None:
        n_fit = min(128, len(train_idx)) if args.dry_run else 1024
        scale_meta = P.fit_scale_g2(
            ds, train_idx, dev, n_samples=n_fit, seed=args.seed,
            hp_cells=args.hp_cells, band_cells=args.band_cells,
        )
        print(f"Fitted lv30-mirror scale law ({n_fit} tiles): {json.dumps(scale_meta)}", flush=True)

    meta = N.default_arch_meta(dry_run=args.dry_run, scale_meta=scale_meta)
    meta_path.write_text(json.dumps(meta, indent=1) + "\n")

    rng_v = np.random.default_rng(999)
    val_batches = []
    vbs = min(8, len(val_idx))
    for i in range(0, len(val_idx), vbs):
        raw_v = ds.make_cpu_raw(val_idx[i:i + vbs], rng_v, clean_only=True)
        val_batches.append(P.assemble_g2_batch(raw_v, dev, scale_meta=scale_meta, drop={}, amount_noise=0.0, crop_sz=G.WIN))

    torch.manual_seed(args.seed)
    net = N.build_g2_net(meta).to(dev)
    if dev.type == "cuda":
        net = net.to(memory_format=torch.channels_last)
    unc = O.PerChannelUncertainty(G.OUT_CH).to(dev)
    opt = O.build_g2_optimizer(net, unc, adam_lr=args.adam_lr, wd=args.wd)
    ema05 = O.PowerEma(net, sigma_rel=0.05)
    ema10 = O.PowerEma(net, sigma_rel=0.10)

    step_total = 0
    saved_guides: set[int] = {s for s in guide_steps_list if (out_dir / f"ema-step{s:06d}.pt").is_file()}

    if args.resume and ckpt_path.is_file():
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        net.load_state_dict(ck["net"])
        unc.load_state_dict(ck["unc"])
        opt.load_state_dict(ck["opt"])
        ema05.net.load_state_dict(ck["ema05"])
        ema10.net.load_state_dict(ck["ema10"])
        step_total = int(ck["step_total"])
        saved_guides.update(int(x) for x in ck.get("saved_guides", []))
        print(f"Resumed from {ckpt_path}: step_total={step_total}/{args.steps_256}", flush=True)
    elif args.init_from and Path(args.init_from).is_file():
        ck = torch.load(args.init_from, map_location="cpu", weights_only=False)
        sd = ck.get("ema", ck.get("net", ck))
        sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
        adapted = N.adapt_state_dict_for_warmstart(sd, net, zero_cond_slots=(0, 1))
        net.load_state_dict(adapted)
        ema05.net.load_state_dict(adapted)
        ema10.net.load_state_dict(adapted)
        print(f"Warm-started net & EMAs from {args.init_from} (zero-padded new channels & reset cond[0:2])", flush=True)

    params_m = round(sum(p.numel() for p in net.parameters()) / 1e6, 2)
    print(json.dumps({
        "recipe": meta["recipe"], "arch": meta["arch"], "device": str(dev),
        "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else str(dev),
        "params_m": params_m, "n_train": len(train_idx), "n_val": len(val_idx), "workers": workers,
        "steps_256": args.steps_256, "bs_256": args.bs_256, "p_mean": round(args.p_mean_256, 4),
        "p_std": round(args.p_std, 4), "adam_lr": args.adam_lr, "warmup": args.warmup, "lr_ref": args.lr_ref,
        "guide_steps": guide_steps_list, "family_share": args.family_share, "blur_prob": args.blur_prob,
        "channels_last": dev.type == "cuda", "scale": scale_meta,
    }), flush=True)

    sync_files = ("ckpt.pt", "meta.json", "ema-0.05.pt", "ema-0.10.pt", "ema-guide.pt", *guide_filenames, "train.jsonl", "eval.jsonl")

    def save_checkpoint(wait_sync: bool = False):
        _atomic_save({
            "net": _contiguous_sd(net), "unc": _contiguous_sd(unc), "opt": opt.state_dict(),
            "ema05": _contiguous_sd(ema05.net), "ema10": _contiguous_sd(ema10.net),
            "step_total": step_total, "saved_guides": sorted(saved_guides), "meta": meta,
        }, ckpt_path)
        _atomic_save({"ema": _contiguous_sd(ema05.net), "step": step_total, "sigma_rel": 0.05, "meta": meta}, out_dir / "ema-0.05.pt")
        _atomic_save({"ema": _contiguous_sd(ema10.net), "step": step_total, "sigma_rel": 0.10, "meta": meta}, out_dir / "ema-0.10.pt")
        sync_async(out_dir, sync_dir, sync_files, wait=wait_sync)

    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    run_net = torch.compile(net) if (dev.type == "cuda" and args.speed == "compile") else net
    net.train()

    gen = torch.Generator(device="cpu").manual_seed(args.seed + 31 * step_total)
    gpu_gen = torch.Generator(device=dev).manual_seed(args.seed + 997 + step_total)
    stream = _make_raw_stream(
        ds, train_idx, args.bs_256, seed=args.seed + 53 * step_total,
        workers=workers, family_share=args.family_share, paired_share=args.paired_share, blur_prob=args.blur_prob,
    )

    loss_acc, rms_acc, dt_acc = [], [], []
    stop_for_time = False
    print(f"\n=== Training G2 (lv30-mirror 1ch): {step_total} -> {args.steps_256} (bs={args.bs_256}, blur_prob={args.blur_prob}) ===", flush=True)

    while step_total < args.steps_256:
        if args.max_minutes > 0 and (time.time() - t_global) / 60.0 >= args.max_minutes:
            print(f"[TIME CAP] {args.max_minutes}m reached at step {step_total}/{args.steps_256}", flush=True)
            stop_for_time = True
            break

        cur_lr = O.sqrt_lr(args.adam_lr, step_total, warmup_steps=args.warmup, ref_steps=args.lr_ref)
        _set_opt_lr(opt, cur_lr)

        t0 = time.perf_counter()
        ga = max(1, int(args.grad_accum))
        opt.zero_grad(set_to_none=True)
        loss_sum = 0.0
        rms_sum = 0.0
        ok_step = True
        bs = int(args.bs_256)
        for _ in range(ga):
            raw = next(stream)
            batch = P.assemble_g2_batch(raw, dev, scale_meta=scale_meta, drop=P.DEFAULT_DROP, amount_noise=0.10, gen=gen, crop_sz=G.WIN)
            y, csp, cv, mask = batch["y"], batch["cond_sp"], batch["cond_vec"], batch["mask"]
            bs = y.shape[0]

            n_fine = int(round(bs * float(args.fine_sigma_prob))) if args.fine_sigma_prob > 0.0 else 0
            if args.amp and dev.type == "cuda" and 0 < n_fine < bs:
                # Exact train/inference parity: FP32 for sigma in [0.01, 0.25), exact truncated EDM lognormal bf16 for [0.25, SMAX]
                sigma = O.sample_split_sigma(bs, n_fine, args.p_mean_256, args.p_std, 0.01, N.SMAX, 0.25, dev, gpu_gen)
                z = torch.randn(y.shape, device=dev, generator=gpu_gen)
                noisy = y + sigma.view(bs, 1, 1, 1) * z
                with torch.autocast(dev.type, enabled=False):
                    pred_lo, feats_lo = N.denoise_g2(run_net, noisy[:n_fine], sigma[:n_fine], csp[:n_fine], cv[:n_fine], return_feats=True)
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=True):
                    pred_hi, feats_hi = N.denoise_g2(run_net, noisy[n_fine:], sigma[n_fine:], csp[n_fine:], cv[n_fine:], return_feats=True)
                pred_f = torch.cat([pred_lo.float(), pred_hi.float()], dim=0)
                feats = [torch.cat([a.float(), b.float()], dim=0) for a, b in zip(feats_lo, feats_hi)]
            else:
                sigma = torch.exp(torch.randn(bs, device=dev, generator=gpu_gen) * args.p_std + args.p_mean_256).clamp(N.SMIN, N.SMAX)
                if n_fine > 0:
                    u_f = torch.rand(n_fine, device=dev, generator=gpu_gen)
                    sigma[:n_fine] = torch.exp(math.log(0.01) + u_f * (math.log(0.25) - math.log(0.01)))
                z = torch.randn(y.shape, device=dev, generator=gpu_gen)
                noisy = y + sigma.view(bs, 1, 1, 1) * z
                with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=args.amp and dev.type == "cuda"):
                    pred, feats = N.denoise_g2(run_net, noisy, sigma, csp, cv, return_feats=True)
                pred_f = pred.float()
            w_edm = ((sigma ** 2 + 1.0) / (sigma ** 2)).view(bs, 1, 1, 1)
            m_sum = mask.sum(dim=(2, 3)).clamp(min=1.0)
            mse = ((pred_f - y).pow(2) * w_edm * mask).sum(dim=(2, 3)) / m_sum
            uw = unc(sigma)
            loss = (mse / torch.exp(uw) + uw).mean()

            # Option B Pro-Critic tapered physical guards (normalized per-sample over bs, + 1e-8 safe sqrt):
            # - Sink guard: mid-low taper sigma < 0.50 (pits lock in during [0.15, 0.50])
            # - Flat guard: ultra-low taper sigma < 0.08, <2 deg & lap_t < 4.5, log floor +0.05 (kills Uyuni/Dhaulagiri without over-smoothing flats)
            if args.sink_w > 0.0 or args.flat_w > 0.0:
                w_sink = (1.0 - sigma / 0.50).clamp(min=0.0)
                w_flat = (1.0 - sigma / 0.08).clamp(min=0.0)
                if float(w_sink.sum()) > 0.0 or float(w_flat.sum()) > 0.0:
                    h_pred = G.decode_target_t(pred_f, batch["sk"], batch["sc"], scale_meta)
                    h_true = batch["h"]
                    sc_norm = batch["sc"].clamp(min=G.S_FLOOR)
                    if args.sink_w > 0.0 and float(w_sink.sum()) > 0.0:
                        idx_s = torch.nonzero(w_sink > 0.0, as_tuple=False).squeeze(1)
                        loss_sink = O.minpool_soft_sink_loss(
                            h_pred[idx_s], h_true[idx_s], sc_norm[idx_s], batch["sea"][idx_s], batch["is_karst"][idx_s],
                            sample_w=w_sink[idx_s], batch_denom=float(bs),
                        )
                        loss = loss + float(args.sink_w) * loss_sink
                    if args.flat_w > 0.0 and float(w_flat.sum()) > 0.0:
                        gy_t = h_true[:, 2:, 1:-1] - h_true[:, :-2, 1:-1]
                        gx_t = h_true[:, 1:-1, 2:] - h_true[:, 1:-1, :-2]
                        sl_t = 0.5 * torch.hypot(gx_t, gy_t)
                        lap_p = (h_pred[:, :-2, 1:-1] + h_pred[:, 2:, 1:-1] + h_pred[:, 1:-1, :-2] + h_pred[:, 1:-1, 2:] - 4.0 * h_pred[:, 1:-1, 1:-1]).abs()
                        lap_t = (h_true[:, :-2, 1:-1] + h_true[:, 2:, 1:-1] + h_true[:, 1:-1, :-2] + h_true[:, 1:-1, 2:] - 4.0 * h_true[:, 1:-1, 1:-1]).abs()
                        land_in = (batch["sea"][:, 1:-1, 1:-1] < 0.25).float()
                        flat_m = (sl_t < (G.DX * math.tan(math.radians(2.0)))).float() * (lap_t < 4.5).float() * land_in
                        f_cnt = flat_m.sum(dim=(1, 2))
                        has_f = (f_cnt >= 16.0).float() * w_flat
                        if float(has_f.sum()) > 0.0:
                            f_den = torch.nn.functional.avg_pool2d(flat_m[:, None], 7, stride=1, padding=3)[:, 0].clamp(min=1e-4)
                            lp7 = (torch.nn.functional.avg_pool2d(((lap_p ** 2) * flat_m)[:, None], 7, stride=1, padding=3)[:, 0] / f_den + 1e-8).sqrt()
                            lt7 = (torch.nn.functional.avg_pool2d(((lap_t ** 2) * flat_m)[:, None], 7, stride=1, padding=3)[:, 0] / f_den + 1e-8).sqrt()
                            per_f = ((torch.log(lp7 + 0.05) - torch.log(lt7 + 0.05)).abs() * flat_m).sum(dim=(1, 2)) / f_cnt.clamp(min=16.0)
                            loss = loss + float(args.flat_w) * (per_f * has_f).sum() / float(bs)

            loss_v = float(loss.detach())
            if not math.isfinite(loss_v):
                ok_step = False
                break
            (loss / float(ga)).backward()
            loss_sum += loss_v / float(ga)
            rms_sum += float(feats[-1].detach().float().pow(2).mean().sqrt()) / float(ga)

        if not ok_step:
            opt.zero_grad(set_to_none=True)
            print(f"NAN_GUARD G2 step {step_total + 1} non-finite microbatch loss skipping opt.step", flush=True)
            continue
        gn = float(torch.nn.utils.clip_grad_norm_(list(net.parameters()) + list(unc.parameters()), 1.0))
        if not math.isfinite(gn):
            opt.zero_grad(set_to_none=True)
            print(f"NAN_GUARD G2 step {step_total + 1} loss={loss_sum} gn={gn} skipping opt.step", flush=True)
            continue
        opt.step()

        step_total += 1
        ema05.update(net, step_total)
        ema10.update(net, step_total)

        loss_acc.append(loss_sum)
        rms_acc.append(rms_sum)
        dt_acc.append((time.perf_counter() - t0) * 1e3)

        for gs in guide_steps_list:
            if gs not in saved_guides and step_total >= max(1, gs):
                sd_g = _contiguous_sd(ema05.net)
                gp = out_dir / f"ema-step{gs:06d}.pt"
                _atomic_save({"ema": sd_g, "step": step_total, "sigma_rel": 0.05, "meta": meta}, gp)
                if not (out_dir / "ema-guide.pt").is_file():
                    _atomic_save({"ema": sd_g, "step": step_total, "sigma_rel": 0.05, "meta": meta}, out_dir / "ema-guide.pt")
                saved_guides.add(gs)
                print(f"  [GUIDE SNAPSHOT] saved {gp.name} at step={step_total}", flush=True)
                if sync_dir is not None:
                    sync_async(out_dir, sync_dir, (gp.name, "ema-guide.pt"), wait=False)

        if step_total % args.log_every == 0 or step_total == args.steps_256 or step_total <= 2:
            vram = round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.type == "cuda" else 0.0
            rec = {
                "step": step_total, "loss_edm": round(float(np.mean(loss_acc)), 4),
                "h_mid_rms": round(float(np.mean(rms_acc)), 2), "lr": round(cur_lr, 6),
                "ms_step": round(float(np.median(dt_acc)), 1),
                "img_s": round((bs * ga) / max(float(np.median(dt_acc)) / 1000.0, 1e-6), 1),
                "vram_gb": vram, "elapsed_min": round((time.time() - t_global) / 60.0, 2),
            }
            with open(out_dir / "train.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
            loss_acc.clear(); rms_acc.clear(); dt_acc.clear()

        if args.val_every > 0 and (step_total % args.val_every == 0 or step_total == args.steps_256):
            v05 = _eval_val_edm(ema05.net, val_batches, dev, args.amp, args.p_mean_256, args.p_std)
            v10 = _eval_val_edm(ema10.net, val_batches, dev, args.amp, args.p_mean_256, args.p_std)
            vrec = {"step": step_total, "ema05": v05, "ema10": v10}
            with open(out_dir / "eval.jsonl", "a") as f:
                f.write(json.dumps(vrec) + "\n")
            print(f"[VAL {step_total}] {json.dumps(vrec)}", flush=True)
            net.train()

        if args.save_every > 0 and (step_total % args.save_every == 0 or step_total == args.steps_256):
            save_checkpoint(wait_sync=False)

        if (
            args.exam_every > 0
            and fixture_path is not None
            and fixture_path.is_file()
            and (step_total % args.exam_every == 0 or step_total == args.steps_256)
        ):
            rep = _run_exam240(
                ema05.net, dev, fixture_path, scale_meta, steps=args.exam_steps,
                guide=1.0, apg_eta=1.0, amp=False,
                sheet_path=out_dir / f"exam_s{step_total:06d}.jpg",
            )
            erec = {"step": step_total, "exam240": _compact_exam(rep)}
            with open(out_dir / "eval.jsonl", "a") as f:
                f.write(json.dumps(erec) + "\n")
            print(f"[EXAM240 {step_total}] {json.dumps(erec['exam240'])}", flush=True)
            if sync_dir is not None:
                sync_async(out_dir, sync_dir, (f"exam_s{step_total:06d}.jpg", "eval.jsonl"), wait=False)
            net.train()

    save_checkpoint(wait_sync=True)
    if not stop_for_time and args.run_sweep_at_end and fixture_path is not None and fixture_path.is_file():
        _eval_sweep(args, dev)

    print(f"g2_train finished in {(time.time() - t_global) / 60.0:.2f} min (step_total={step_total}, stop_for_time={stop_for_time})", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--fixture", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sync-dir", default="")
    ap.add_argument("--steps-256", type=int, default=100000)
    ap.add_argument("--bs-256", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=1, help="Gradient accumulation steps (e.g. --bs-256 32 --grad-accum 2 for A100-40GB exact bs=64 parity)")
    ap.add_argument("--adam-lr", type=float, default=2.0e-4)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--lr-ref", type=int, default=20000)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--p-mean-256", type=float, default=math.log(2.0))
    ap.add_argument("--p-std", type=float, default=1.5)
    ap.add_argument("--init-from", default="")
    ap.add_argument("--refit-scale", action="store_true", help="Re-fit scale_meta on the training pack even when --init-from is set")
    ap.add_argument("--guide-steps", default="20000,45000,55000,75000", help="Comma-separated guide milestone steps")
    ap.add_argument("--family-share", type=float, default=0.65)
    ap.add_argument("--paired-share", type=float, default=0.25)
    ap.add_argument("--hp-cells", type=float, default=G.HP_CELLS)
    ap.add_argument("--band-cells", type=float, default=G.BAND_CELLS)
    ap.add_argument("--blur-prob", type=float, default=0.30)
    ap.add_argument("--fine-sigma-prob", type=float, default=0.20, help="Fraction of batch from low sigma [0.01, 0.25) in strict FP32")
    ap.add_argument("--sink-w", type=float, default=0.08, help="Mid-low-sigma (<0.50) macro 2x/4x/8x minpool soft-sink weight")
    ap.add_argument("--flat-w", type=float, default=0.025, help="Ultra-low-sigma (<0.08) symmetric 7x7 RMS Laplacian log-match strictly on <2 deg flats")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--val-every", type=int, default=2500)
    ap.add_argument("--save-every", type=int, default=2500)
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
