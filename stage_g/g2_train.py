#!/usr/bin/env python3
"""Production Stage G 240 m Teacher Trainer (`g2_train.py`).

Clean-room two-stage progressive EDM trainer (41.00M `G2UNet`):
  - Stage 1 (128x128, bs=64, shifted P_MEAN = log(1.2) - log(2)): rapid global geomorphology convergence.
  - Stage 2 (256x256, bs=32 or 64, P_MEAN = log(1.2)): full 61.44 km structure + early `ema-guide.pt` snapshot.
  - Batched `CMuon` (Chunked Muon) + `PerChannelUncertainty(3)` + `dispersive_loss(0.25)` + dual `PowerEma(0.05, 0.10)`.
  - Pad-first 320x320 -> crop assembly (`assemble_g2_batch`), multi-worker Linux DataLoader with `gc.disable()`.
  - Atomic checkpoints (`ckpt.pt`, `ema-0.05.pt`, `ema-0.10.pt`, `ema-guide.pt`), `--resume`, `--max-minutes`,
    async `--sync-dir` (e.g. Google Drive mount), periodic `exam240` evaluation, and post-training `--eval-sweep`.

Usage:
  # Mac MPS dry-run:
  ~/Code/Pilgrim/build/td-venv/bin/python stage_g/g2_train.py \
      --pack build/g2-check5-pack --fixture build/exam240_fixture.npz --out build/g2_train_dry --dry-run

  # Colab H100/G4 production run:
  python3 -u stage_g/g2_train.py \
      --pack /content/shards --fixture /content/work/exam240_fixture.npz \
      --out /content/teacher_out --sync-dir /content/drive/MyDrive/yomi-terrain/g2/teacher \
      --amp --speed compile --resume
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import geometry as G  # noqa: E402
import g2_net as N  # noqa: E402
import g2_optim as O  # noqa: E402
import pack_data as P  # noqa: E402

P_STD = 1.5
ARCH_META = {
    "ch": [48, 96, 192, 256, 384],
    "blocks": [2, 2, 2, 3, 3],
    "td": 192,
    "dilations": [2],
    "l3_attn": True,
    "l4_dilations": [1],
}


def _worker_init(_):
    gc.disable()


class _RawPrefetchDS(torch.utils.data.IterableDataset):
    def __init__(self, ds: P.G2ShardDataset, train_idx: np.ndarray, bs: int, seed: int):
        self.ds = ds
        self.train_idx = train_idx
        self.bs = int(bs)
        self.seed = int(seed)

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid = info.id if info is not None else 0
        rng = np.random.default_rng(self.seed + 1009 * (wid + 1))
        n = len(self.train_idx)
        while True:
            sel = self.train_idx[rng.integers(0, n, size=self.bs)]
            yield self.ds.make_cpu_raw(sel, rng)


def _make_raw_stream(ds: P.G2ShardDataset, train_idx: np.ndarray, bs: int, seed: int, workers: int):
    if workers <= 0:
        rng = np.random.default_rng(seed)
        n = len(train_idx)
        while True:
            sel = train_idx[rng.integers(0, n, size=bs)]
            yield ds.make_cpu_raw(sel, rng)
    loader = torch.utils.data.DataLoader(
        _RawPrefetchDS(ds, train_idx, bs, seed),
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


_SYNC_LOCK = threading.Lock()


def _sync_files(out_dir: Path, sync_dir: Path, names: tuple[str, ...]):
    sync_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        src = out_dir / name
        if not src.is_file():
            continue
        dst = sync_dir / name
        tmp = sync_dir / (name + ".tmp")
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)


def sync_async(out_dir: Path, sync_dir: Path | None, names: tuple[str, ...], wait: bool = False):
    if sync_dir is None:
        return
    if wait:
        with _SYNC_LOCK:
            try:
                _sync_files(out_dir, sync_dir, names)
            except Exception as e:
                print(json.dumps({"sync_err": str(e)[:200]}), flush=True)
        return
    if not _SYNC_LOCK.acquire(blocking=False):
        return

    def _run():
        try:
            _sync_files(out_dir, sync_dir, names)
        except Exception as e:
            print(json.dumps({"sync_err": str(e)[:200]}), flush=True)
        finally:
            _SYNC_LOCK.release()

    threading.Thread(target=_run, daemon=True).start()


def _set_opt_lr(opt: torch.optim.Optimizer, muon_lr: float, adam_lr: float):
    for g in opt.param_groups:
        g["lr"] = muon_lr if g.get("mode") == "muon" else adam_lr


@torch.no_grad()
def _eval_val_edm(net: torch.nn.Module, val_batches: list[dict], dev: torch.device, amp: bool) -> dict:
    net.eval()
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
            pred = N.denoise_g2(net, noisy, sigma, csp, cv).float()
        w_edm = ((sigma ** 2 + 1.0) / (sigma ** 2)).view(B, 1, 1, 1)
        sq = (pred - y).pow(2) * w_edm * mask
        ch_err += sq.sum(dim=(0, 2, 3)).cpu().double()
        ch_w += (w_edm * mask).sum(dim=(0, 2, 3)).cpu().double()
    per_ch = (ch_err / ch_w.clamp(min=1.0)).tolist()
    return {
        "val_mse_total": round(float(np.mean(per_ch)), 5),
        "val_mse_ch": [round(float(v), 5) for v in per_ch],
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
                "amp_kid": g.get("patch_kid"),
                "struct_kid": g.get("struct_kid"),
                "coh": g.get("coherence_drawn_vs_truth"),
                "ssink": g.get("soft_sink_m_drawn_vs_truth"),
            }
    out["seam"] = rep.get("seam")
    out["dial"] = rep.get("dial_probe")
    out["sketch"] = rep.get("sketch_probe")
    out["untold"] = rep.get("untold_spread_probe")
    return out


def _eval_sweep(args, dev: torch.device):
    out_dir = Path(args.out)
    fixture_path = Path(args.fixture)
    assert fixture_path.is_file(), f"Fixture not found: {fixture_path}"

    def _load(p: Path) -> torch.nn.Module:
        sd = torch.load(p, map_location="cpu", weights_only=False)
        meta = sd.get("meta", ARCH_META) if isinstance(sd, dict) else ARCH_META
        w = sd["ema"] if (isinstance(sd, dict) and "ema" in sd) else (sd["net"] if (isinstance(sd, dict) and "net" in sd) else sd)
        m = N.G2UNet(
            ch=tuple(meta["ch"]), blocks=tuple(meta["blocks"]), td=int(meta["td"]),
            dilations=tuple(meta["dilations"]), l3_attn=bool(meta["l3_attn"]),
            l4_dilations=tuple(meta["l4_dilations"]),
        ).to(dev).eval()
        m.load_state_dict(w)
        return m

    guide_p = out_dir / "ema-guide.pt"
    guide_net = _load(guide_p) if guide_p.is_file() else None
    results = []
    for ema_name in ("ema-0.05.pt", "ema-0.10.pt"):
        ep = out_dir / ema_name
        if not ep.is_file():
            continue
        net = _load(ep)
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
    sync_async(out_dir, Path(args.sync_dir) if args.sync_dir else None, ("eval_sweep.json",), wait=True)


def train(args):
    t_global = time.time()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    sync_dir = Path(args.sync_dir) if args.sync_dir else None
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

    # Fixed 256x256 validation slice
    rng_v = np.random.default_rng(999)
    val_batches = []
    vbs = min(8, len(val_idx))
    for i in range(0, len(val_idx), vbs):
        raw_v = ds.make_cpu_raw(val_idx[i:i + vbs], rng_v)
        val_batches.append(P.assemble_g2_batch(raw_v, dev, crop_sz=256, center_crop=True))

    meta = (
        {"ch": [16, 32, 64, 96, 128], "blocks": [2, 2, 2, 2, 2], "td": 64, "dilations": [2], "l3_attn": True, "l4_dilations": [1]}
        if args.dry_run else dict(ARCH_META)
    )
    torch.manual_seed(args.seed)
    net = N.G2UNet(
        ch=tuple(meta["ch"]), blocks=tuple(meta["blocks"]), td=int(meta["td"]),
        dilations=tuple(meta["dilations"]), l3_attn=bool(meta["l3_attn"]),
        l4_dilations=tuple(meta["l4_dilations"]),
    ).to(dev)
    unc = O.PerChannelUncertainty(G.OUT_CH).to(dev)
    opt = O.build_g2_optimizer(net, unc, use_cmuon=True, adam_lr=args.adam_lr, muon_lr=args.muon_lr, wd=args.wd)
    ema05 = O.PowerEma(net, sigma_rel=0.05)
    ema10 = O.PowerEma(net, sigma_rel=0.10)

    step_total = 0
    done_128 = 0
    done_256 = 0
    guide_saved = (out_dir / "ema-guide.pt").is_file()

    # Auto-pull checkpoint from sync_dir on fresh VM if --resume and local ckpt missing
    ckpt_path = out_dir / "ckpt.pt"
    if args.resume and not ckpt_path.is_file() and sync_dir is not None and (sync_dir / "ckpt.pt").is_file():
        print(f"Pulling resume checkpoint from {sync_dir}...", flush=True)
        for fname in ("ckpt.pt", "ema-0.05.pt", "ema-0.10.pt", "ema-guide.pt", "train.jsonl", "eval.jsonl"):
            sp = sync_dir / fname
            if sp.is_file():
                shutil.copy2(sp, out_dir / fname)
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

    params_m = round(sum(p.numel() for p in net.parameters()) / 1e6, 2)
    workers = args.workers if args.workers >= 0 else (0 if sys.platform == "darwin" else max(2, min(8, (os.cpu_count() or 4) - 2)))
    print(
        json.dumps({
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
            "disp_w": args.disp_w,
            "muon_lr": args.muon_lr,
            "adam_lr": args.adam_lr,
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
        ("res128", 128, args.steps_128, args.bs_128, math.log(1.2) - math.log(2.0), 1.0, 1000, 4000),
        ("res256", 256, args.steps_256, args.bs_256, math.log(1.2), 0.65, 500, 4000),
    ]

    stop_for_time = False
    for st_name, res_hw, st_target, bs, p_mean, lr_mult, warm_s, ref_s in stages:
        st_done = done_128 if res_hw == 128 else done_256
        if st_done >= st_target:
            print(f"Stage {st_name} already complete ({st_done}/{st_target}).", flush=True)
            continue

        if dev.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        run_net = torch.compile(net) if (dev.type == "cuda" and args.speed == "compile") else net
        net.train()

        rng = np.random.default_rng(args.seed + res_hw * 17 + st_done)
        gen = torch.Generator(device="cpu").manual_seed(args.seed + res_hw * 31 + st_done)
        stream = _make_raw_stream(ds, train_idx, bs, seed=args.seed + res_hw * 53 + st_done, workers=workers)

        loss_acc, disp_acc, dt_acc = [], [], []
        t_log = time.time()
        print(f"\n=== Stage {st_name}: {st_done} -> {st_target} (bs={bs}, lr_mult={lr_mult}) ===", flush=True)

        while st_done < st_target:
            if args.max_minutes > 0 and (time.time() - t_global) / 60.0 >= args.max_minutes:
                print(f"[TIME CAP] {args.max_minutes}m reached at {st_name} step {st_done}/{st_target}", flush=True)
                stop_for_time = True
                break

            mu_lr = O.sqrt_lr(args.muon_lr * lr_mult, st_done, warmup_steps=warm_s, ref_steps=ref_s)
            ad_lr = O.sqrt_lr(args.adam_lr * lr_mult, st_done, warmup_steps=warm_s, ref_steps=ref_s)
            _set_opt_lr(opt, mu_lr, ad_lr)

            t0 = time.perf_counter()
            raw = next(stream)
            batch = P.assemble_g2_batch(raw, dev, crop_sz=res_hw, rng=rng)
            y, csp, cv, mask = batch["y"], batch["cond_sp"], batch["cond_vec"], batch["mask"]

            sigma = torch.exp(torch.randn(bs, generator=gen) * P_STD + p_mean).clamp(N.SMIN, N.SMAX).to(dev)
            z = torch.randn(y.shape, generator=gen).to(dev)
            noisy = y + sigma.view(bs, 1, 1, 1) * z

            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=args.amp and dev.type == "cuda"):
                pred, feats = N.denoise_g2(run_net, noisy, sigma, csp, cv, return_feats=True)
            pred_f = pred.float()
            w_edm = ((sigma ** 2 + 1.0) / (sigma ** 2)).view(bs, 1, 1, 1)
            per_ch = ((pred_f - y).pow(2) * w_edm * mask).sum(dim=(2, 3)) / mask.sum(dim=(2, 3)).clamp(min=1.0)
            uw = unc(sigma)
            loss_edm = (per_ch / torch.exp(uw) + uw).mean()
            loss_disp = O.dispersive_loss(feats[-1]) if args.disp_w > 0.0 else pred_f.new_zeros(())
            loss = loss_edm + args.disp_w * loss_disp

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at {st_name} step {st_done}: edm={loss_edm} disp={loss_disp}")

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

            loss_acc.append(float(loss_edm.detach()))
            disp_acc.append(float(loss_disp.detach()))
            dt_acc.append((time.perf_counter() - t0) * 1e3)

            # Save early autoguidance snapshot at ~20% of Stage 2 (256x256)
            if res_hw == 256 and not guide_saved and st_done >= max(1, int(0.20 * st_target)):
                _atomic_save({"ema": ema10.net.state_dict(), "step": step_total, "done_256": st_done, "meta": meta}, out_dir / "ema-guide.pt")
                guide_saved = True
                print(f"  [GUIDE SNAPSHOT] saved ema-guide.pt at done_256={st_done}", flush=True)

            if st_done % args.log_every == 0 or st_done == st_target or st_done <= 2:
                vram = round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev.type == "cuda" else 0.0
                rec = {
                    "stage": st_name, "st_step": st_done, "step": step_total,
                    "loss_edm": round(float(np.mean(loss_acc)), 4),
                    "loss_disp": round(float(np.mean(disp_acc)), 4),
                    "mu_lr": round(mu_lr, 6), "ms_step": round(float(np.median(dt_acc)), 1),
                    "img_s": round(bs / max(float(np.median(dt_acc)) / 1000.0, 1e-6), 1),
                    "vram_gb": vram, "elapsed_min": round((time.time() - t_global) / 60.0, 2),
                }
                with open(out_dir / "train.jsonl", "a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(json.dumps(rec), flush=True)
                loss_acc.clear(); disp_acc.clear(); dt_acc.clear()

            if args.val_every > 0 and (st_done % args.val_every == 0 or st_done == st_target):
                v05 = _eval_val_edm(ema05.net, val_batches, dev, args.amp)
                v10 = _eval_val_edm(ema10.net, val_batches, dev, args.amp)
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
    ap.add_argument("--steps-128", type=int, default=45000)
    ap.add_argument("--steps-256", type=int, default=45000)
    ap.add_argument("--bs-128", type=int, default=64)
    ap.add_argument("--bs-256", type=int, default=32)
    ap.add_argument("--muon-lr", type=float, default=1.5e-3)
    ap.add_argument("--adam-lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--disp-w", type=float, default=0.25)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--val-every", type=int, default=2000)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--exam-every", type=int, default=15000)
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
