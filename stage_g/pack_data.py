#!/usr/bin/env python3
"""Sharded Stage G 240 m data packer (bare-earth cop240_global.tif + NOAA ETOPO 2022 60s).

Extracts 288x288 (69.12 km) local LAEA windows at 240 m with:
  - 85-90% land & coast (50% stratified across 19 named families, ~23% global <=60 deg, ~15% >60 deg)
  - 10-15% ocean & continental shelf (with 240 m deep_sea_mask bit-packed for loss masking)
  - Strict < 2% cap on high-elevation flat arctic ice interiors (lat > 60, elev > 1000 m, spread < 10 m)
  - Strict verification that zero windows overlap any held-out macro-block (+ 50 km buffer).

Outputs mmap-ready shard arrays:
  h240_q.npy [N,288,288] uint16, h240_scale.npy [N,2] float32, plan_mean.npy [N,36,36] float32,
  plan_spread.npy [N,36,36] float32, sea_mask.npy [N,36,36] float16,
  deep_sea_bits.npy [N, 10368] uint8, meta.json, pack_summary.json.

    ~/Code/Pilgrim/build/td-venv/bin/python stage_g/pack_data.py --out build/g2-sample-pack --n 256 --workers 8 --verify
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait as cf_wait
from pathlib import Path

import numpy as np
import rasterio
import torch
from rasterio.enums import Resampling
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import geometry as G  # noqa: E402
import g2_net as N  # noqa: E402
import sketch as SK  # noqa: E402

_WORKER_CDS = None
_WORKER_EDS = None


def _init_worker(cop_path: str, etopo_path: str):
    global _WORKER_CDS, _WORKER_EDS
    _WORKER_CDS = rasterio.open(cop_path)
    _WORKER_EDS = rasterio.open(etopo_path)


def _extract_one(job: tuple) -> dict | None:
    lat, lon, fam, bucket = job
    if G.excluded_from_training(lat, lon):
        return None
    res = G.sample_laea_240(_WORKER_CDS, _WORKER_EDS, lat, lon, n=G.PAD_WIN)
    if res is None:
        return None
    h240, sea, _, _ = res
    sea_frac = float((sea >= 0.5).mean())

    if bucket == "ocean":
        if sea_frac < 0.85 or float(h240.min()) > -20.0:
            return None
    else:
        if sea_frac >= 0.85:
            return None

    pm36, ps36 = G.detrended_spread_240_to_1920(h240)
    sea36 = sea.reshape(36, 8, 36, 8).mean(axis=(1, 3)).astype(np.float16)

    land = sea < 0.5
    if land.any():
        elev_mean = float(h240[land].mean())
        land36 = sea36 < 0.25
        spread_mean = float(ps36[land36].mean()) if land36.any() else float(ps36.mean())
    else:
        elev_mean = float(h240.mean())
        spread_mean = float(ps36.mean())

    ice_like = bool(lat > 60.0 and elev_mean > 1000.0 and spread_mean < 10.0)

    h_min = float(h240.min())
    h_max = float(h240.max())
    step = max((h_max - h_min) / 65535.0, 1e-4)
    q = np.clip(np.rint((h240.astype(np.float64) - h_min) / step), 0, 65535).astype(np.uint16)
    quant_err = float(np.abs(q.astype(np.float64) * step + h_min - h240).max())

    deep_sea = ((h240 < -50.0) & (sea >= 0.5)).ravel()
    deep_bits = np.packbits(deep_sea)

    return {
        "q": q,
        "scale": np.array([h_min, step], dtype=np.float32),
        "pm36": pm36.astype(np.float32),
        "ps36": ps36.astype(np.float32),
        "sea36": sea36,
        "deep_bits": deep_bits,
        "meta": {
            "lat": round(float(lat), 4),
            "lon": round(float(lon), 4),
            "family": fam,
            "bucket": bucket,
            "gt60": bool(lat > 60.0),
            "sea_frac": round(sea_frac, 4),
            "elev_mean_m": round(elev_mean, 1),
            "spread_mean_m": round(spread_mean, 2),
            "ice_like": ice_like,
            "quant_max_err_m": round(quant_err, 4),
        },
    }


def _load_named_family_anchors() -> dict[str, list[tuple[float, float]]]:
    by_fam: dict[str, dict[tuple[float, float], tuple[float, float]]] = {f: {} for f in G.FAMILIES}
    for p in sorted(glob.glob(str(G.PILGRIM_REPO / "runtime/tdrt/tools/train/landform_places*.json"))):
        d = json.loads(Path(p).read_text())
        if not isinstance(d, dict) or "families" not in d:
            continue
        for k, items in d["families"].items():
            if k == "world":
                continue
            fam = G.norm_family(k)
            if not fam:
                continue
            for it in items:
                la, lo = float(it["lat"]), float(it["lon"])
                if not G.excluded_from_training(la, lo):
                    by_fam[fam][(round(la, 3), round(lo, 3))] = (la, lo)
    return {f: list(v.values()) for f, v in by_fam.items() if v}


def _build_candidate_jobs(n_target: int, seed: int = 2026) -> tuple[dict[str, list[tuple]], dict[str, int]]:
    rng = np.random.default_rng(seed)
    anchors = _load_named_family_anchors()

    with rasterio.open(G.COP240_DEFAULT) as cds, rasterio.open(G.ETOPO60_DEFAULT) as eds:
        a_cop = cds.read(1, out_shape=(145, 360), resampling=Resampling.nearest)
        cop_v = (a_cop != cds.nodata)
        et = eds.read(1, out_shape=(180, 360), resampling=Resampling.average)

    lats_c = np.arange(84.5, -60.5, -1.0)
    lons_c = np.arange(-179.5, 180.0, 1.0)
    et_cop = et[5:150, :]  # aligns with [85N..-60S]
    has_sea = ndimage.minimum_filter(et_cop, size=3) < -5.0
    has_land = ndimage.maximum_filter(et_cop, size=3) > 5.0

    land_le60, coast_le60, land_gt60 = [], [], []
    for r in range(145):
        la = float(lats_c[r])
        if la < -57.0 or la > 83.0:
            continue
        for c in range(360):
            if not cop_v[r, c]:
                continue
            lo = float(lons_c[c])
            if G.excluded_from_training(la, lo, buffer_km=35.0):
                continue
            if la > 60.0:
                land_gt60.append((la, lo))
            else:
                if has_sea[r, c] and has_land[r, c]:
                    coast_le60.append((la, lo))
                else:
                    land_le60.append((la, lo))

    ocean_pts = []
    lats_e = np.arange(89.5, -90.0, -1.0)
    for r in range(180):
        la = float(lats_e[r])
        if la < -57.0 or la > 72.0:
            continue
        for c in range(360):
            lo = float(lons_c[c])
            if -4500.0 <= float(et[r, c]) <= -60.0 and not G.excluded_from_training(la, lo):
                ocean_pts.append((la, lo))

    # Generous oversampled per-bucket pools so a bounded executor fills exact quotas quickly
    n_fam = int(round(n_target * 0.50))
    n_gt60 = int(round(n_target * 0.15))
    n_ocean = int(round(n_target * 0.12))
    n_glob = n_target - n_fam - n_gt60 - n_ocean
    quotas = {"family": n_fam, "global_le60": n_glob, "gt60": n_gt60, "ocean": n_ocean}

    pools: dict[str, list[tuple]] = {b: [] for b in quotas}
    # 1. Stratified named families (round-robin across shuffled family order for full coverage)
    fam_names = list(sorted(anchors.keys()))
    rng.shuffle(fam_names)
    for k in range(n_fam * 4):
        fam = fam_names[k % len(fam_names)]
        pts = anchors[fam]
        la0, lo0 = pts[int(rng.integers(0, len(pts)))]
        la = float(np.clip(la0 + rng.uniform(-0.18, 0.18), -57.0, 83.0))
        lo = float(((lo0 + rng.uniform(-0.18, 0.18) + 180.0) % 360.0) - 180.0)
        pools["family"].append((la, lo, fam, "family"))

    # 2. Global <= 60 deg (half coastal, half inland)
    for k in range(n_glob * 3):
        pool = coast_le60 if (k % 2 == 0 and coast_le60) else land_le60
        la0, lo0 = pool[int(rng.integers(0, len(pool)))]
        pools["global_le60"].append((la0 + float(rng.uniform(-0.35, 0.35)), lo0 + float(rng.uniform(-0.35, 0.35)), "", "global_le60"))

    # 3. > 60 deg (oversampled 4x because ice cap filtering discards high-flat domes past 2%)
    for _ in range(n_gt60 * 4):
        la0, lo0 = land_gt60[int(rng.integers(0, len(land_gt60)))]
        pools["gt60"].append((la0 + float(rng.uniform(-0.35, 0.35)), lo0 + float(rng.uniform(-0.35, 0.35)), "", "gt60"))

    # 4. Ocean & shelf
    for _ in range(n_ocean * 3):
        la0, lo0 = ocean_pts[int(rng.integers(0, len(ocean_pts)))]
        pools["ocean"].append((la0 + float(rng.uniform(-0.35, 0.35)), lo0 + float(rng.uniform(-0.35, 0.35)), "", "ocean"))

    for b in ("global_le60", "gt60", "ocean"):
        rng.shuffle(pools[b])

    return pools, quotas


def pack_shard(out_dir: Path, n_target: int = 256, workers: int = 8, seed: int = 2026) -> dict:
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pools, quotas = _build_candidate_jobs(n_target, seed=seed)
    ice_cap = max(1, int(math.floor(0.018 * n_target)))   # strictly < 2%

    picked = []
    counts = {b: 0 for b in quotas}
    cursors = {b: 0 for b in quotas}
    in_flight_by_b = {b: 0 for b in quotas}
    ice_count = 0

    max_in_flight = max(workers * 3, len(quotas) * 2)
    headroom = max(2, workers // 2)
    bucket_order = list(quotas.keys())
    rr = 0
    fut_bucket = {}

    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_worker,
        initargs=(str(G.COP240_DEFAULT), str(G.ETOPO60_DEFAULT)),
    ) as ex:
        try:
            while len(picked) < n_target:
                while len(fut_bucket) < max_in_flight:
                    submitted = False
                    for _ in range(len(bucket_order)):
                        b = bucket_order[rr % len(bucket_order)]
                        rr += 1
                        if (
                            counts[b] < quotas[b]
                            and cursors[b] < len(pools[b])
                            and counts[b] + in_flight_by_b[b] < quotas[b] + headroom
                        ):
                            fut = ex.submit(_extract_one, pools[b][cursors[b]])
                            cursors[b] += 1
                            in_flight_by_b[b] += 1
                            fut_bucket[fut] = b
                            submitted = True
                            break
                    if not submitted:
                        break

                if not fut_bucket:
                    break

                done, _ = cf_wait(fut_bucket.keys(), return_when=FIRST_COMPLETED)
                for fut in done:
                    b = fut_bucket.pop(fut)
                    in_flight_by_b[b] -= 1
                    res = fut.result()
                    if res is None or counts[b] >= quotas[b]:
                        continue
                    if res["meta"]["ice_like"]:
                        if ice_count >= ice_cap:
                            continue
                        ice_count += 1
                    counts[b] += 1
                    picked.append(res)
                    if len(picked) >= n_target:
                        break
        finally:
            for fut in fut_bucket:
                fut.cancel()

    if len(picked) < n_target:
        print(f"WARN: packed {len(picked)}/{n_target} windows (counts={counts})", flush=True)

    N_got = len(picked)
    np.save(out_dir / "h240_q.npy", np.stack([p["q"] for p in picked]))
    np.save(out_dir / "h240_scale.npy", np.stack([p["scale"] for p in picked]))
    np.save(out_dir / "plan_mean.npy", np.stack([p["pm36"] for p in picked]))
    np.save(out_dir / "plan_spread.npy", np.stack([p["ps36"] for p in picked]))
    np.save(out_dir / "sea_mask.npy", np.stack([p["sea36"] for p in picked]))
    np.save(out_dir / "deep_sea_bits.npy", np.stack([p["deep_bits"] for p in picked]))
    metas = [p["meta"] for p in picked]
    (out_dir / "meta.json").write_text(json.dumps(metas, indent=1) + "\n")

    elapsed = time.time() - t0
    fam_counts = {}
    for m in metas:
        if m["family"]:
            fam_counts[m["family"]] = fam_counts.get(m["family"], 0) + 1

    summary = {
        "n_windows": N_got,
        "elapsed_s": round(elapsed, 2),
        "windows_per_s": round(N_got / max(elapsed, 1e-6), 2),
        "est_50k_cpu_hours_8workers": round((50000.0 / max(N_got / max(elapsed, 1e-6), 1e-6)) / 3600.0, 2),
        "buckets": counts,
        "land_coast_pct": round(100.0 * sum(1 for m in metas if m["bucket"] != "ocean") / max(N_got, 1), 1),
        "gt60_pct": round(100.0 * sum(1 for m in metas if m["gt60"]) / max(N_got, 1), 1),
        "ice_like_count": sum(1 for m in metas if m["ice_like"]),
        "ice_like_pct": round(100.0 * sum(1 for m in metas if m["ice_like"]) / max(N_got, 1), 2),
        "max_quant_err_m": round(max(m["quant_max_err_m"] for m in metas), 4),
        "families_covered": len(fam_counts),
        "disk_mb": round(sum(f.stat().st_size for f in out_dir.iterdir() if f.is_file()) / (1024 * 1024), 1),
    }
    (out_dir / "pack_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print("Pack summary:", json.dumps(summary), flush=True)
    return summary


def verify_pack_and_train_step(pack_dir: Path) -> dict:
    """Verify zero held-out leaks, mmap decode, sketch degradation, D4 augmentation, and G2UNet step."""
    pack_dir = Path(pack_dir)
    hq = np.load(pack_dir / "h240_q.npy", mmap_mode="r")
    hsc = np.load(pack_dir / "h240_scale.npy", mmap_mode="r")
    pm_arr = np.load(pack_dir / "plan_mean.npy", mmap_mode="r")
    ps_arr = np.load(pack_dir / "plan_spread.npy", mmap_mode="r")
    sea_arr = np.load(pack_dir / "sea_mask.npy", mmap_mode="r")
    dbits = np.load(pack_dir / "deep_sea_bits.npy", mmap_mode="r")
    metas = json.loads((pack_dir / "meta.json").read_text())

    # 1. Zero held-out leaks
    leaks = [m for m in metas if G.excluded_from_training(m["lat"], m["lon"])]
    assert not leaks, f"Found held-out leakage in pack: {leaks[:3]}"

    # 2. Sample a B=8 training batch with D4 symmetry + sketch degradation + conditioning dropout
    rng = np.random.default_rng(7)
    idx = rng.integers(0, len(metas), size=8)
    B = len(idx)
    h_batch = np.empty((B, G.WIN, G.WIN), dtype=np.float32)
    pm_256 = np.empty((B, G.WIN, G.WIN), dtype=np.float32)
    ps_256 = np.empty((B, G.WIN, G.WIN), dtype=np.float32)
    oc_256 = np.empty((B, G.WIN, G.WIN), dtype=np.float32)
    deep_256 = np.empty((B, G.WIN, G.WIN), dtype=np.float32)
    cv_batch = np.empty((B, G.COND_DIM), dtype=np.float32)
    s_batch = np.empty(B, dtype=np.float32)
    st_batch = np.empty(B, dtype=np.float32)

    for b, i in enumerate(idx):
        m = metas[i]
        base_m, step_m = float(hsc[i, 0]), float(hsc[i, 1])
        h288 = hq[i].astype(np.float32) * step_m + base_m
        deep288 = np.unpackbits(dbits[i]).reshape(G.PAD_WIN, G.PAD_WIN).astype(np.float32)
        pm36 = pm_arr[i].astype(np.float32)
        ps36 = ps_arr[i].astype(np.float32)
        sea36 = sea_arr[i].astype(np.float32)

        # Random D4 symmetry on both 288 and 36 grids
        k_rot = int(rng.integers(0, 4))
        flip = bool(rng.random() < 0.5)
        h288 = np.rot90(h288, k_rot)
        deep288 = np.rot90(deep288, k_rot)
        pm36 = np.rot90(pm36, k_rot)
        ps36 = np.rot90(ps36, k_rot)
        sea36 = np.rot90(sea36, k_rot)
        if flip:
            h288 = np.fliplr(h288)
            deep288 = np.fliplr(deep288)
            pm36 = np.fliplr(pm36)
            ps36 = np.fliplr(ps36)
            sea36 = np.fliplr(sea36)

        deg_pm36, s_val, _ = SK.degrade_plan(pm36, ps36, sea36, rng)
        # Random 256x256 crop from 288x288 along 8-px coarse cell offset [0..4]
        ci, cj = int(rng.integers(0, 5)), int(rng.integers(0, 5))
        r0, c0 = ci * 8, cj * 8
        h_batch[b] = h288[r0:r0 + G.WIN, c0:c0 + G.WIN]
        deep_256[b] = deep288[r0:r0 + G.WIN, c0:c0 + G.WIN]
        pm_256[b] = G.up1920_np(deg_pm36)[r0:r0 + G.WIN, c0:c0 + G.WIN].astype(np.float32)
        ps_256[b] = G.upsample_spread_np(ps36)[r0:r0 + G.WIN, c0:c0 + G.WIN].astype(np.float32)
        oc_256[b] = G.upsample_mask_np(sea36)[r0:r0 + G.WIN, c0:c0 + G.WIN].astype(np.float32)

        spread_keep = bool(rng.random() < 0.5)
        fam = G.norm_family(m["family"])
        fi = G.FAMILIES.index(fam) if fam else -1
        fam_keep = bool(fi >= 0 and rng.random() < 0.75)
        cv_batch[b] = G.build_cond_vec_np(fi, fam_keep, s_val, spread_keep)
        s_batch[b] = s_val
        st_batch[b] = 1.0 if spread_keep else 0.0

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    net = N.G2UNet(ch=(24, 48, 96, 128, 192), blocks=2, td=96).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)

    h_t = torch.from_numpy(h_batch).to(dev)
    pm_t = torch.from_numpy(pm_256).to(dev)
    ps_t = torch.from_numpy(ps_256).to(dev)
    oc_t = torch.from_numpy(oc_256).to(dev)
    deep_t = torch.from_numpy(deep_256).to(dev)
    cv_t = torch.from_numpy(cv_batch).to(dev)
    s_t = torch.from_numpy(s_batch).to(dev)
    st_t = torch.from_numpy(st_batch).to(dev)

    y_tgt = G.encode_targets_t(h_t, pm_t, ps_t)
    cond_sp = G.build_cond_sp_t(pm_t, ps_t, oc_t, strength_s=s_t, spread_told=st_t)
    mask = torch.ones_like(y_tgt)
    mask[:, 1] = 1.0 - 0.9 * deep_t   # downweight fine detail loss over deep ocean (>50 m depth)

    losses = []
    for _ in range(2):
        opt.zero_grad()
        sigma = torch.exp(torch.randn(B, device=dev) * 1.2)
        noisy = y_tgt + torch.randn_like(y_tgt) * sigma.view(B, 1, 1, 1)
        pred = N.denoise_g2(net, noisy, sigma, cond_sp, cv_t)
        loss = (((pred - y_tgt) ** 2) * mask).mean()
        loss.backward()
        opt.step()
        losses.append(round(float(loss.item()), 4))

    res = {"verified": True, "n_windows": len(metas), "leaks": 0, "device": str(dev), "step_losses": losses}
    print("Verify batch & G2UNet step:", json.dumps(res), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(REPO / "build/g2-sample-pack"))
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    pack_shard(Path(a.out), n_target=a.n, workers=a.workers, seed=a.seed)
    if a.verify:
        verify_pack_and_train_step(Path(a.out))


if __name__ == "__main__":
    main()
