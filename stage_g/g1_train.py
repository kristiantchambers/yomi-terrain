#!/usr/bin/env python3
"""Stage G1 (7.68 km / buyer sketch -> 960 m) 1-channel lv30-mirror teacher trainer + Autoguidance sweep.

Matches G2's proven training stack with G1's macro adaptations:
  - Compact 18.04M LevelG2UNet (`SPATIAL_IN=9`, `OUT_CH=1`, `SP_SLICE=(4, 9)`, `COND_DIM=22`, zero WorldClim)
  - 50% clean 7.68 km + 50% 5-mode buyer-map `sketch_s` degradations + NNLS scale compensation
  - Spatially-varying `amount_map` (40% dropout) + 50% dropped `area7680` D8 (cached at startup)
  - `channels_last` + fused CUDA AdamW + BF16 + `torch.compile`
  - Multi-milestone Autoguidance snapshots (`10k`, `20k`) + automatic sweep writing `sweep_winner.json`
  - Regular Drive checkpoints every 2.5k steps (`--sync-dir`) for zero lost work.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import geometry as G  # noqa: E402
import g1_geometry as G1  # noqa: E402
import g1_net as N1  # noqa: E402
import g1_pack as P1  # noqa: E402
import g2_net as N  # noqa: E402
import g2_optim as O  # noqa: E402
import g2_train as T2  # noqa: E402
import hf_sync as HFS  # noqa: E402


def _g1_worker_init(_):
    import gc
    gc.disable()
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"


class _G1RawPrefetchDS(torch.utils.data.IterableDataset):
    def __init__(self, ds: P1.G1ShardDataset, indices: np.ndarray, bs: int, seed: int,
                 family_share: float = 0.65, sketch_prob: float = 0.50):
        self.ds = ds
        self.indices = np.asarray(indices, dtype=np.int64)
        # Equal per-family pools + dedicated ultra-low-relief (Amazon/Mississippi) & coastal/fjord (Norway/Andes) pools!
        f_idx = ds.fam_idx[self.indices]
        self.fam_pools = [self.indices[f_idx == fi] for fi in range(len(G1.FAMILIES))]
        self.fam_pools = [p for p in self.fam_pools if len(p) > 0]
        self.glob_pool = self.indices[f_idx < 0]
        low_rel, coast_fj = [], []
        fj_i = G1.FAMILIES.index("fjords") if "fjords" in G1.FAMILIES else -1
        for gi in self.indices:
            m = ds.metas[int(gi)]
            sf = float(m.get("sea_frac", 0.0))
            sp = float(m.get("spread_mean_m", 999.0))
            la = float(m.get("lat", 0.0))
            z_min = float(m.get("elev_min_m", m.get("min_m", 0.0)))
            z_max = float(m.get("elev_max_m", m.get("max_m", 10.0)))
            if sf < 0.05 and sp < 18.0 and la <= 60.0 and z_min > -50.0 and z_max > 5.0:
                low_rel.append(int(gi))
            if (0.05 <= sf <= 0.85) or (fj_i >= 0 and int(ds.fam_idx[int(gi)]) == fj_i):
                coast_fj.append(int(gi))
        self.low_rel_pool = np.array(low_rel, dtype=np.int64)
        self.coast_fj_pool = np.array(coast_fj, dtype=np.int64)
        self.use_split = bool(len(self.fam_pools) > 0 and len(self.glob_pool) > 0 and family_share > 0.0)
        self.family_share = float(family_share)
        self.sketch_prob = float(sketch_prob)
        self.bs = int(bs)
        self.seed = int(seed)

    def _draw_indices(self, rng: np.random.Generator) -> np.ndarray:
        if self.use_split:
            n_lr = int(round(self.bs * 0.12)) if len(self.low_rel_pool) > 0 else 0
            n_cf = int(round(self.bs * 0.10)) if len(self.coast_fj_pool) > 0 else 0
            rem = self.bs - n_lr - n_cf
            n_f = int(round(rem * self.family_share))
            n_g = rem - n_f
            out = np.empty(self.bs, dtype=np.int64)
            pos = 0
            if n_lr > 0:
                out[pos:pos + n_lr] = self.low_rel_pool[rng.integers(0, len(self.low_rel_pool), size=n_lr)]
                pos += n_lr
            if n_cf > 0:
                out[pos:pos + n_cf] = self.coast_fj_pool[rng.integers(0, len(self.coast_fj_pool), size=n_cf)]
                pos += n_cf
            if n_f > 0:
                picks = rng.integers(0, len(self.fam_pools), size=n_f)
                for k, fp in enumerate(picks):
                    pool = self.fam_pools[int(fp)]
                    out[pos + k] = pool[int(rng.integers(0, len(pool)))]
                pos += n_f
            if n_g > 0:
                out[pos:] = self.glob_pool[rng.integers(0, len(self.glob_pool), size=n_g)]
            rng.shuffle(out)
            return out
        return rng.choice(self.indices, size=self.bs, replace=True)

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info is not None else 0
        rng = np.random.default_rng(self.seed + 1009 * (wid + 1) + 17)
        while True:
            yield self.ds.make_cpu_raw(self._draw_indices(rng), rng, sketch_prob=self.sketch_prob)


def _make_g1_raw_stream(ds: P1.G1ShardDataset, indices: np.ndarray, bs: int, seed: int,
                        workers: int, family_share: float = 0.55, sketch_prob: float = 0.50):
    pref_ds = _G1RawPrefetchDS(ds, indices, bs, seed, family_share=family_share, sketch_prob=sketch_prob)
    if workers <= 0:
        for raw in pref_ds:
            yield raw
        return
    # True multiprocessing DataLoader eliminates Python GIL stall on 96x96 breached Priority-Flood!
    n_w = min(int(workers), 12)
    loader = torch.utils.data.DataLoader(
        pref_ds,
        batch_size=None,
        num_workers=n_w,
        prefetch_factor=4,
        pin_memory=True,
        worker_init_fn=_g1_worker_init,
    )
    for raw in loader:
        yield raw


@torch.no_grad()
def _eval_val_edm(net: torch.nn.Module, val_batches: list[dict], dev: torch.device, amp: bool,
                  p_mean: float, p_std: float = 1.5) -> dict:
    net.eval()
    gen = torch.Generator(device="cpu").manual_seed(999)
    err_sum, w_sum = 0.0, 0.0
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
    return {
        "val_mse": round(err_sum / max(w_sum, 1e-8), 5),
        "h_mid_rms": round(float(np.mean(hmid_rms)), 2),
        "cemb_fam_ratio": T2._cemb_family_ratio(net, dev),
    }


def _eval_sweep_g1(args, dev: torch.device):
    import exam960 as EX1
    out_dir = Path(args.out)
    fixture_path = Path(args.fixture)
    assert fixture_path.is_file(), f"G1 fixture not found: {fixture_path}"

    guide_paths = sorted(out_dir.glob("ema-step*.pt"))
    if not guide_paths and (out_dir / "ema-guide.pt").is_file():
        guide_paths = [out_dir / "ema-guide.pt"]
    guide_nets = [(gp.name, str(gp), N1.load_g1_from_ckpt(gp, dev)[0]) for gp in guide_paths]

    results = []
    for ema_name in ("ema-0.05.pt", "ema-0.10.pt"):
        ep = out_dir / ema_name
        if not ep.is_file():
            continue
        net, info = N1.load_g1_from_ckpt(ep, dev)
        sc_meta = N1.extract_scale_meta(info["meta"])
        configs: list[tuple[float, float, str | None, str | None, torch.nn.Module | None]] = [(1.0, 1.0, None, None, None)]
        for gname, gpath, gnet in guide_nets:
            for g_val in (1.15, 1.25, 1.35, 1.50):
                configs.append((g_val, 1.0, gname, gpath, gnet))
        for g_val, eta_val, gname, gpath, gnet in configs:
            gtag = gname[:-3] if gname else "noag"
            tag = f"{ema_name[:-3]}_{gtag}_g{g_val}"
            rep, _, _ = EX1.evaluate_g1(
                net, dev, fixture_path, sc_meta, steps=args.exam_steps,
                guide=g_val, guide_net=gnet, apg_eta=eta_val, amp=False,
                sheet_path=out_dir / f"sweep_{tag}.jpg", split="val",
            )
            rec = {
                "tag": tag, "score": rep["score"], "teacher_ckpt": str(ep), "ema": ema_name,
                "guide_ckpt": gpath or "", "guide_name": gname or "none",
                "guide": g_val, "apg_eta": eta_val, "autoguidance": gnet is not None,
                **rep,
            }
            results.append(rec)
            print(f"[G1 SWEEP {tag}] score={rep['score']} {json.dumps(rep)}", flush=True)

    results.sort(key=lambda r: float(r["score"]))
    (out_dir / "eval_sweep.json").write_text(json.dumps(results, indent=1) + "\n")
    if results:
        win = results[0]
        (out_dir / "sweep_winner.json").write_text(json.dumps(win, indent=1) + "\n")
        print(f"[G1 SWEEP WINNER] {win['tag']} score={win['score']} teacher={win['teacher_ckpt']} guide={win['guide_ckpt']} g={win['guide']}", flush=True)
    T2.sync_async(out_dir, args.sync_dir or None, ("eval_sweep.json", "sweep_winner.json"), wait=True)


def train(args):
    import exam960 as EX1
    t_global = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    if args.dry_run:
        args.steps_256 = 2
        args.bs_256 = 4
        args.log_every = 1
        args.val_every = 2
        args.save_every = 2
        args.exam_every = 0
        args.guide_steps = "1"
        args.workers = 0
        args.speed = "eager"
        args.amp = False

    if args.eval_sweep:
        _eval_sweep_g1(args, dev)
        return

    sync_dir = args.sync_dir or None
    fixture_path = Path(args.fixture) if args.fixture else None
    v2_ch = (args.g1_arch == "v2")
    ds = P1.G1ShardDataset(Path(args.pack), v2_channels=v2_ch)
    n_val = min(64, max(8, ds.n // 50)) if not args.dry_run else min(8, ds.n // 4)
    val_idx = np.unique(np.linspace(0, ds.n - 1, n_val, dtype=np.int64))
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

    if meta_path.is_file():
        meta = json.loads(meta_path.read_text())
        scale_meta = N1.extract_scale_meta(meta)
        v2_ch = (int(meta.get("spatial_in", G1.SPATIAL_IN)) == G1.V2_SPATIAL_IN)
        ds.v2_channels = v2_ch
    else:
        n_fit = 64 if args.dry_run else 1024
        scale_meta = P1.fit_scale_g1(ds, train_idx, dev, n_samples=n_fit, seed=args.seed)
        print(f"Fitted G1 scale law ({n_fit} tiles): {json.dumps(scale_meta)}", flush=True)
        meta = N1.default_g1_arch_meta(dry_run=args.dry_run, scale_meta=scale_meta, g1_arch=args.g1_arch)
        meta_path.write_text(json.dumps(meta, indent=2) + "\n")

    val_batches = []
    rng_v = np.random.default_rng(12345)
    for k0 in range(0, len(val_idx), max(4, min(16, args.bs_256))):
        raw_v = ds.make_cpu_raw(val_idx[k0:k0 + max(4, min(16, args.bs_256))], rng_v, clean_only=True)
        val_batches.append(P1.assemble_g1_batch(raw_v, dev, scale_meta=scale_meta, drop={}, amount_noise=0.0, v2_channels=v2_ch))

    torch.manual_seed(args.seed)
    net = N1.build_g1_net(meta).to(dev)
    if dev.type == "cuda":
        net = net.to(memory_format=torch.channels_last)
    unc = O.PerChannelUncertainty(G1.OUT_CH).to(dev)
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
        print(f"Resumed G1 from {ckpt_path}: step_total={step_total}/{args.steps_256}", flush=True)

    ga = max(1, int(getattr(args, "grad_accum", 1)))
    params_m = round(sum(p.numel() for p in net.parameters()) / 1e6, 2)
    print(json.dumps({
        "stage": "g1", "recipe": meta["recipe"], "device": str(dev),
        "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else str(dev),
        "params_m": params_m, "n_train": len(train_idx), "n_val": len(val_idx),
        "steps_256": args.steps_256, "bs_256": args.bs_256, "grad_accum": ga, "adam_lr": args.adam_lr,
        "warmup": args.warmup, "lr_ref": args.lr_ref, "guide_steps": guide_steps_list,
        "sketch_prob": args.sketch_prob, "channels_last": dev.type == "cuda", "scale": scale_meta,
    }), flush=True)

    sync_files = ("ckpt.pt", "meta.json", "ema-0.05.pt", "ema-0.10.pt", "ema-guide.pt", *guide_filenames, "train.jsonl", "eval.jsonl")

    def save_checkpoint(wait_sync: bool = False):
        T2._atomic_save({
            "net": T2._contiguous_sd(net), "unc": T2._contiguous_sd(unc), "opt": opt.state_dict(),
            "ema05": T2._contiguous_sd(ema05.net), "ema10": T2._contiguous_sd(ema10.net),
            "step_total": step_total, "saved_guides": sorted(saved_guides), "meta": meta,
        }, ckpt_path)
        T2._atomic_save({"ema": T2._contiguous_sd(ema05.net), "step": step_total, "sigma_rel": 0.05, "meta": meta}, out_dir / "ema-0.05.pt")
        T2._atomic_save({"ema": T2._contiguous_sd(ema10.net), "step": step_total, "sigma_rel": 0.10, "meta": meta}, out_dir / "ema-0.10.pt")
        T2.sync_async(out_dir, sync_dir, sync_files, wait=wait_sync)

    if dev.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    run_net = torch.compile(net) if (dev.type == "cuda" and args.speed == "compile") else net
    net.train()

    gen = torch.Generator(device="cpu").manual_seed(args.seed + 31 * step_total)
    gpu_gen = torch.Generator(device=dev).manual_seed(args.seed + 997 + step_total)
    stream = _make_g1_raw_stream(
        ds, train_idx, args.bs_256, seed=args.seed + 53 * step_total,
        workers=workers, family_share=args.family_share, sketch_prob=args.sketch_prob,
    )

    loss_acc, rms_acc, dt_acc = [], [], []
    stop_for_time = False
    print(f"\n=== Training G1 (7.68km->960m 1ch): {step_total} -> {args.steps_256} (bs={args.bs_256}x{ga}={args.bs_256 * ga}, sketch_prob={args.sketch_prob}) ===", flush=True)

    while step_total < args.steps_256:
        if args.max_minutes > 0 and (time.time() - t_global) / 60.0 >= args.max_minutes:
            print(f"[TIME CAP] {args.max_minutes}m reached at step {step_total}/{args.steps_256}", flush=True)
            stop_for_time = True
            break

        cur_lr = O.sqrt_lr(args.adam_lr, step_total, warmup_steps=args.warmup, ref_steps=args.lr_ref)
        T2._set_opt_lr(opt, cur_lr)

        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss_sum, rms_sum, ok_step = 0.0, 0.0, True
        for _ga in range(ga):
            raw = next(stream)
            batch = P1.assemble_g1_batch(raw, dev, scale_meta=scale_meta, drop=P1.DEFAULT_G1_DROP, amount_noise=0.12, gen=gen, v2_channels=v2_ch)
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

            # Strictly tapered physical guards normalized per-sample over bs:
            if args.sink_w > 0.0 or args.flat_w > 0.0 or args.ocean_w > 0.0:
                w_sink = (1.0 - sigma / 0.50).clamp(min=0.0)
                w_flat = (1.0 - sigma / 0.08).clamp(min=0.0)
                w_oc = (1.0 - sigma / 0.50).clamp(min=0.0)
                if float(w_sink.sum()) > 0.0 or float(w_flat.sum()) > 0.0 or float(w_oc.sum()) > 0.0:
                    h_pred = G1.decode_target_t(pred_f, batch["sk"], batch["sc"], scale_meta)
                    h_true = batch["h"]
                    sc_norm = batch["sc"].clamp(min=G1.S_FLOOR)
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
                        flat_m = (sl_t < (G1.DX * math.tan(math.radians(2.0)))).float() * (lap_t < 15.0).float() * land_in
                        f_cnt = flat_m.sum(dim=(1, 2))
                        w_edm_f = (w_edm[:, 0, 0, 0] / torch.exp(uw[:, 0].detach())).clamp(max=250.0) * w_flat
                        has_f = (f_cnt >= 16.0).float() * w_edm_f
                        if float(has_f.sum()) > 0.0:
                            f_den = torch.nn.functional.avg_pool2d(flat_m[:, None], 7, stride=1, padding=3)[:, 0].clamp(min=1e-4)
                            lp7 = (torch.nn.functional.avg_pool2d(((lap_p ** 2) * flat_m)[:, None], 7, stride=1, padding=3)[:, 0] / f_den + 1e-8).sqrt()
                            lt7 = (torch.nn.functional.avg_pool2d(((lap_t ** 2) * flat_m)[:, None], 7, stride=1, padding=3)[:, 0] / f_den + 1e-8).sqrt()
                            per_f = ((torch.log(lp7 + 0.25) - torch.log(lt7 + 0.25)).pow(2) * flat_m).sum(dim=(1, 2)) / f_cnt.clamp(min=16.0)
                            loss = loss + float(args.flat_w) * (per_f * has_f).sum() / float(bs)
                    if args.ocean_w > 0.0 and float(w_oc.sum()) > 0.0:
                        oc_m = (batch["sea"][:, 1:-1, 1:-1] > 0.55).float()
                        o_cnt = oc_m.sum(dim=(1, 2))
                        w_edm_oc = (w_edm[:, 0, 0, 0] / torch.exp(uw[:, 0].detach())).clamp(max=250.0) * w_oc
                        has_o = (o_cnt >= 16.0).float() * w_edm_oc
                        if float(has_o.sum()) > 0.0:
                            lap_p_o = (h_pred[:, :-2, 1:-1] + h_pred[:, 2:, 1:-1] + h_pred[:, 1:-1, :-2] + h_pred[:, 1:-1, 2:] - 4.0 * h_pred[:, 1:-1, 1:-1])
                            lap_t_o = (h_true[:, :-2, 1:-1] + h_true[:, 2:, 1:-1] + h_true[:, 1:-1, :-2] + h_true[:, 1:-1, 2:] - 4.0 * h_true[:, 1:-1, 1:-1])
                            hp_p_o = (h_pred - G.gauss_t(h_pred, 1.0))[:, 1:-1, 1:-1]
                            hp_t_o = (h_true - G.gauss_t(h_true, 1.0))[:, 1:-1, 1:-1]
                            flat_oc = oc_m * (hp_t_o.abs() < 8.0).float() * (lap_t_o.abs() < 12.0).float()
                            fo_cnt = flat_oc.sum(dim=(1, 2))
                            has_fo = (fo_cnt >= 16.0).float() * w_edm_oc
                            if float(has_fo.sum()) > 0.0:
                                sc_oc = sc_norm[:, 1:-1, 1:-1].clamp(min=5.0)
                                err_o = (((hp_p_o - hp_t_o) / sc_oc).pow(2) + 0.1 * ((lap_p_o - lap_t_o) / sc_oc).pow(2)).clamp(max=4.0)
                                per_o = (err_o * flat_oc).sum(dim=(1, 2)) / fo_cnt.clamp(min=16.0)
                                loss = loss + float(args.ocean_w) * (per_o * has_fo).sum() / float(bs)

            loss_v = float(loss.detach())
            if not math.isfinite(loss_v):
                ok_step = False
                break
            (loss / float(ga)).backward()
            loss_sum += loss_v / float(ga)
            rms_sum += float(feats[-1].detach().float().pow(2).mean().sqrt()) / float(ga)

        if not ok_step:
            opt.zero_grad(set_to_none=True)
            print(f"NAN_GUARD G1 step {step_total + 1} non-finite microbatch loss skipping opt.step", flush=True)
            continue
        gn = float(torch.nn.utils.clip_grad_norm_(list(net.parameters()) + list(unc.parameters()), 1.0))
        if not math.isfinite(gn):
            opt.zero_grad(set_to_none=True)
            print(f"NAN_GUARD G1 step {step_total + 1} loss={loss_sum} gn={gn} skipping opt.step", flush=True)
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
                sd_g = T2._contiguous_sd(ema05.net)
                gp = out_dir / f"ema-step{gs:06d}.pt"
                T2._atomic_save({"ema": sd_g, "step": step_total, "sigma_rel": 0.05, "meta": meta}, gp)
                if not (out_dir / "ema-guide.pt").is_file():
                    T2._atomic_save({"ema": sd_g, "step": step_total, "sigma_rel": 0.05, "meta": meta}, out_dir / "ema-guide.pt")
                saved_guides.add(gs)
                print(f"  [G1 GUIDE SNAPSHOT] saved {gp.name} at step={step_total}", flush=True)
                if sync_dir is not None:
                    T2.sync_async(out_dir, sync_dir, (gp.name, "ema-guide.pt"), wait=False)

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
            print(f"[G1 VAL {step_total}] {json.dumps(vrec)}", flush=True)
            net.train()

        if args.save_every > 0 and (step_total % args.save_every == 0 or step_total == args.steps_256):
            save_checkpoint(wait_sync=False)

        if (
            args.exam_every > 0
            and fixture_path is not None
            and fixture_path.is_file()
            and (step_total % args.exam_every == 0 or step_total == args.steps_256)
        ):
            rep, _, _ = EX1.evaluate_g1(
                ema05.net, dev, fixture_path, scale_meta, steps=args.exam_steps,
                guide=1.0, amp=False, sheet_path=out_dir / f"exam_s{step_total:06d}.jpg", split="val",
            )
            erec = {"step": step_total, "exam960": rep}
            with open(out_dir / "eval.jsonl", "a") as f:
                f.write(json.dumps(erec) + "\n")
            print(f"[EXAM960 {step_total}] {json.dumps(rep)}", flush=True)
            if sync_dir is not None:
                T2.sync_async(out_dir, sync_dir, (f"exam_s{step_total:06d}.jpg", "eval.jsonl"), wait=False)
            net.train()

    save_checkpoint(wait_sync=True)
    if not stop_for_time and args.run_sweep_at_end and fixture_path is not None and fixture_path.is_file():
        _eval_sweep_g1(args, dev)

    print(f"g1_train finished in {(time.time() - t_global) / 60.0:.2f} min (step_total={step_total}, stop_for_time={stop_for_time})", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack", required=True)
    ap.add_argument("--fixture", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sync-dir", default="")
    ap.add_argument("--steps-256", type=int, default=100000)
    ap.add_argument("--bs-256", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--adam-lr", type=float, default=2.8e-4)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--lr-ref", type=int, default=20000)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--p-mean-256", type=float, default=math.log(2.0))
    ap.add_argument("--p-std", type=float, default=1.5)
    ap.add_argument("--guide-steps", default="15000,30000,50000")
    ap.add_argument("--family-share", type=float, default=0.65)
    ap.add_argument("--sketch-prob", type=float, default=0.45)
    ap.add_argument("--fine-sigma-prob", type=float, default=0.20, help="Fraction of batch drawn from low sigma [0.01, 0.25) in strict FP32")
    ap.add_argument("--sink-w", type=float, default=0.08, help="Mid-low-sigma (<0.50) per-sample tapered macro 2x/4x/8x minpool soft-sink weight")
    ap.add_argument("--flat-w", type=float, default=0.015, help="Low-sigma (<0.08) symmetric 7x7 RMS Laplacian log-match (+0.25 floor) on <2 deg & lap_t<15.0 flats")
    ap.add_argument("--ocean-w", type=float, default=0.025, help="EDM-parity low-sigma (<0.50) ocean surface quietness weight (sea>0.55, clamp[1,10], w_edm/exp(uw)<=250)")
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--val-every", type=int, default=2500)
    ap.add_argument("--save-every", type=int, default=2500)
    ap.add_argument("--exam-every", type=int, default=10000)
    ap.add_argument("--exam-steps", type=int, default=20)
    ap.add_argument("--workers", type=int, default=-1)
    ap.add_argument("--speed", choices=("eager", "compile"), default="compile")
    ap.add_argument("--amp", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--eval-sweep", action="store_true")
    ap.add_argument("--run-sweep-at-end", action="store_true")
    ap.add_argument("--max-minutes", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--g1-arch", choices=("v1", "v2"), default="v1", help="v1=18M 9-ch control, v2=~42M 13-ch full")
    ap.add_argument("--dry-run", action="store_true")
    train(ap.parse_args())


if __name__ == "__main__":
    main()
