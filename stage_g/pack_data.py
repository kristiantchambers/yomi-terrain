#!/usr/bin/env python3
"""Sharded Stage G 240 m data packer (bare-earth cop240_global.tif + NOAA ETOPO 2022 60s)
and unified pad-first batch assembler (`assemble_g2_batch`).

Extracts PAD_WIN x PAD_WIN (320x320 = 76.8 km, 40x40 coarse) local LAEA windows at 240 m with:
  - 85-90% land & coast (50% stratified across 19 named families with sqrt(n_anchors) allocation &
    per-anchor duplication cap, ~23% cos(lat)-weighted global <=60 deg, ~15% cos(lat)-weighted >60 deg)
  - 10-15% cos(lat)-weighted ocean & continental shelf (with 240 m deep_sea_mask bit-packed)
  - Strict < 2% cap on high-elevation flat arctic ice interiors (lat > 60, elev > 1000 m, spread < 10 m)
  - Strict verification that zero windows overlap any held-out macro-block (+ 50 km buffer).
  - Pad-first encoding in `assemble_g2_batch`: runs `encode_targets_t` and `build_cond_sp_t` on full
    320x320 ground BEFORE cropping 256x256 (or 128x128), eliminating border V-kink reflections.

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

    c_sz = G.PAD_WIN // G.COARSE_FACTOR
    pm_c, ps_c = G.detrended_spread_240_to_1920(h240)
    sea_c = sea.reshape(c_sz, 8, c_sz, 8).mean(axis=(1, 3)).astype(np.float16)

    land = sea < 0.5
    if land.any():
        elev_mean = float(h240[land].mean())
        land_c = sea_c < 0.25
        spread_mean = float(ps_c[land_c].mean()) if land_c.any() else float(ps_c.mean())
    else:
        elev_mean = float(h240.mean())
        spread_mean = float(ps_c.mean())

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
        "pm_c": pm_c.astype(np.float32),
        "ps_c": ps_c.astype(np.float32),
        "sea_c": sea_c,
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


def _cos_weights(pts: list[tuple[float, float]]) -> np.ndarray:
    w = np.array([max(math.cos(math.radians(la)), 0.05) for la, _ in pts], dtype=np.float64)
    return w / w.sum()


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

    # Cap total family share when large n_target would over-duplicate scarce anchors (>15-20 copies/anchor)
    total_anchors = sum(len(v) for v in anchors.values())
    max_per_anchor = 18
    n_fam_raw = int(round(n_target * 0.50))
    n_fam = min(n_fam_raw, total_anchors * max_per_anchor) if n_target >= 1000 else n_fam_raw
    n_gt60 = int(round(n_target * 0.15))
    n_ocean = int(round(n_target * 0.12))
    n_glob = n_target - n_fam - n_gt60 - n_ocean
    quotas = {"family": n_fam, "global_le60": n_glob, "gt60": n_gt60, "ocean": n_ocean}

    pools: dict[str, list[tuple]] = {b: [] for b in quotas}

    # 1. Stratified named families: 1 round-robin pass over all 19 families first (full coverage even at n=256),
    # then sqrt(n_anchors)-weighted draws with wider +/-0.35 deg jitter and per-anchor cap for large packs.
    fam_names = list(sorted(anchors.keys()))
    rng.shuffle(fam_names)
    fam_w = np.array([math.sqrt(len(anchors[f])) for f in fam_names], dtype=np.float64)
    fam_w /= fam_w.sum()

    anchor_uses: dict[tuple[str, int], int] = {}
    cand_cap_per_anchor = max_per_anchor * 3 if n_target >= 1000 else 10**6

    def _draw_family_job(fam: str, jitter: float = 0.35):
        pts = anchors[fam]
        for _ in range(12):
            ai = int(rng.integers(0, len(pts)))
            if anchor_uses.get((fam, ai), 0) >= cand_cap_per_anchor:
                continue
            la0, lo0 = pts[ai]
            la = float(np.clip(la0 + rng.uniform(-jitter, jitter), -57.0, 83.0))
            lo = float(((lo0 + rng.uniform(-jitter, jitter) + 180.0) % 360.0) - 180.0)
            if not G.excluded_from_training(la, lo):
                anchor_uses[(fam, ai)] = anchor_uses.get((fam, ai), 0) + 1
                return (la, lo, fam, "family")
        la0, lo0 = pts[int(rng.integers(0, len(pts)))]
        return (la0, lo0, fam, "family")

    # Guarantee 4 full tight round-robin cycles over all 19 families upfront (covers small island families too)
    for _ in range(4):
        for fam in fam_names:
            pools["family"].append(_draw_family_job(fam, jitter=0.15))
    rem_fam = max(0, n_fam * 4 - len(pools["family"]))
    for fam in rng.choice(fam_names, size=rem_fam, p=fam_w):
        pools["family"].append(_draw_family_job(str(fam), jitter=0.35))

    # 2. Global <= 60 deg (cos(lat)-weighted, half coastal, half inland)
    w_coast = _cos_weights(coast_le60) if coast_le60 else None
    w_land = _cos_weights(land_le60)
    n_c_draw = (n_glob * 3) // 2
    n_l_draw = (n_glob * 3) - n_c_draw
    if coast_le60:
        for idx in rng.choice(len(coast_le60), size=n_c_draw, p=w_coast):
            la0, lo0 = coast_le60[int(idx)]
            pools["global_le60"].append((la0 + float(rng.uniform(-0.35, 0.35)), lo0 + float(rng.uniform(-0.35, 0.35)), "", "global_le60"))
    for idx in rng.choice(len(land_le60), size=n_l_draw, p=w_land):
        la0, lo0 = land_le60[int(idx)]
        pools["global_le60"].append((la0 + float(rng.uniform(-0.35, 0.35)), lo0 + float(rng.uniform(-0.35, 0.35)), "", "global_le60"))

    # 3. > 60 deg (cos(lat)-weighted, oversampled 4x for ice-cap filtering)
    w_gt60 = _cos_weights(land_gt60)
    for idx in rng.choice(len(land_gt60), size=n_gt60 * 4, p=w_gt60):
        la0, lo0 = land_gt60[int(idx)]
        pools["gt60"].append((la0 + float(rng.uniform(-0.35, 0.35)), lo0 + float(rng.uniform(-0.35, 0.35)), "", "gt60"))

    # 4. Ocean & shelf (cos(lat)-weighted)
    w_oc = _cos_weights(ocean_pts)
    for idx in rng.choice(len(ocean_pts), size=n_ocean * 3, p=w_oc):
        la0, lo0 = ocean_pts[int(idx)]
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
    np.save(out_dir / "plan_mean.npy", np.stack([p["pm_c"] for p in picked]))
    np.save(out_dir / "plan_spread.npy", np.stack([p["ps_c"] for p in picked]))
    np.save(out_dir / "sea_mask.npy", np.stack([p["sea_c"] for p in picked]))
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
        "pad_win": G.PAD_WIN,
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


class G2ShardDataset:
    """Memory-mapped reader over one or more packed Stage G shards."""

    def __init__(self, pack_dir: Path | str):
        d = Path(pack_dir)
        self.hq = np.load(d / "h240_q.npy", mmap_mode="r")
        self.hsc = np.load(d / "h240_scale.npy", mmap_mode="r")
        self.pm = np.load(d / "plan_mean.npy", mmap_mode="r")
        self.ps = np.load(d / "plan_spread.npy", mmap_mode="r")
        self.sea = np.load(d / "sea_mask.npy", mmap_mode="r")
        self.dbits = np.load(d / "deep_sea_bits.npy", mmap_mode="r")
        self.metas = json.loads((d / "meta.json").read_text())
        self.pad_win = int(self.hq.shape[-1])
        self.c_sz = int(self.pm.shape[-1])
        self.n = len(self.metas)

    def make_cpu_raw(self, idx: np.ndarray, rng: np.random.Generator, clean_only: bool = False) -> dict[str, np.ndarray]:
        B = len(idx)
        P = self.pad_win
        C = self.c_sz
        h_pad = np.empty((B, P, P), dtype=np.float32)
        deep_pad = np.empty((B, P, P), dtype=np.float32)
        pm_c = np.empty((B, C, C), dtype=np.float32)
        ps_c = np.empty((B, C, C), dtype=np.float32)
        sea_c = np.empty((B, C, C), dtype=np.float32)
        cv = np.empty((B, G.COND_DIM), dtype=np.float32)
        s_arr = np.empty(B, dtype=np.float32)
        st_arr = np.empty(B, dtype=np.float32)

        for b, i in enumerate(idx):
            m = self.metas[int(i)]
            base_m, step_m = float(self.hsc[i, 0]), float(self.hsc[i, 1])
            h = self.hq[i].astype(np.float32) * step_m + base_m
            dp = np.unpackbits(self.dbits[i])[:P * P].reshape(P, P).astype(np.float32)
            pmc = self.pm[i].astype(np.float32)
            psc = self.ps[i].astype(np.float32)
            sc = self.sea[i].astype(np.float32)

            if not clean_only:
                k_rot = int(rng.integers(0, 4))
                flip = bool(rng.random() < 0.5)
                if k_rot:
                    h = np.rot90(h, k_rot)
                    dp = np.rot90(dp, k_rot)
                    pmc = np.rot90(pmc, k_rot)
                    psc = np.rot90(psc, k_rot)
                    sc = np.rot90(sc, k_rot)
                if flip:
                    h = np.fliplr(h)
                    dp = np.fliplr(dp)
                    pmc = np.fliplr(pmc)
                    psc = np.fliplr(psc)
                    sc = np.fliplr(sc)

                deg_pm, deg_sea, s_val, _, force_drop = SK.degrade_plan(pmc, psc, sc, rng)
                spread_keep = False if force_drop else bool(rng.random() < 0.55)
            else:
                deg_pm, deg_sea, s_val, spread_keep = pmc, sc, 0.0, True

            fam = G.norm_family(m["family"])
            fi = G.FAMILIES.index(fam) if fam else -1
            fam_keep = bool(fi >= 0 and (clean_only or rng.random() < 0.75))

            h_pad[b] = h
            deep_pad[b] = dp
            pm_c[b] = deg_pm
            ps_c[b] = psc
            sea_c[b] = deg_sea
            cv[b] = G.build_cond_vec_np(fi, fam_keep, s_val, spread_keep)
            s_arr[b] = s_val
            st_arr[b] = 1.0 if spread_keep else 0.0

        return {
            "h_pad": h_pad, "deep_pad": deep_pad, "pm_c": pm_c, "ps_c": ps_c, "sea_c": sea_c,
            "cv": cv, "s": s_arr, "st": st_arr,
        }


@torch.no_grad()
def assemble_g2_batch(raw: dict[str, np.ndarray], dev: torch.device, crop_sz: int = G.WIN,
                      rng: np.random.Generator | None = None, center_crop: bool = False) -> dict[str, torch.Tensor]:
    """Pad-first GPU assembly: runs Gaussian targets & spatial conditioning on full PAD_WIN (320x320)
    BEFORE cropping `crop_sz x crop_sz` (256 or 128), eliminating border V-kink reflection artifacts."""
    h_pad = torch.from_numpy(raw["h_pad"]).to(dev, non_blocking=True)
    deep_pad = torch.from_numpy(raw["deep_pad"]).to(dev, non_blocking=True)
    pm_c = torch.from_numpy(raw["pm_c"]).to(dev, non_blocking=True)
    ps_c = torch.from_numpy(raw["ps_c"]).to(dev, non_blocking=True)
    sea_c = torch.from_numpy(raw["sea_c"]).to(dev, non_blocking=True)
    cv = torch.from_numpy(raw["cv"]).to(dev, non_blocking=True)
    s_t = torch.from_numpy(raw["s"]).to(dev, non_blocking=True)
    st_t = torch.from_numpy(raw["st"]).to(dev, non_blocking=True)

    pm_pad = G.up1920_t(pm_c)
    ps_pad = G.upsample_spread_t(ps_c)
    oc_pad = G.gauss_t(
        torch.nn.functional.interpolate(sea_c[:, None], scale_factor=G.COARSE_FACTOR, mode="bilinear", align_corners=False),
        1.5,
    )[:, 0].clamp(0.0, 1.0)

    # Pad-first encoding and spatial conditioning (zero border V-kinks inside the crop!)
    y_pad = G.encode_targets_t(h_pad, pm_pad, ps_pad, strength_s=s_t)
    csp_pad = G.build_cond_sp_t(pm_pad, ps_pad, oc_pad, strength_s=s_t, spread_told=st_t)

    P = int(h_pad.shape[-1])
    margin = (P - crop_sz) // 2
    if center_crop or rng is None or margin <= 16:
        r0 = c0 = margin
    else:
        # Pick 8-px aligned offset keeping >= 16 px real ground margin on every side
        lo = max(16, margin - 16)
        hi = min(P - crop_sz - 16, margin + 16)
        choices = list(range(lo, hi + 1, 8))
        r0 = int(rng.choice(choices))
        c0 = int(rng.choice(choices))

    sl_r = slice(r0, r0 + crop_sz)
    sl_c = slice(c0, c0 + crop_sz)
    y = y_pad[:, :, sl_r, sl_c].contiguous()
    csp = csp_pad[:, :, sl_r, sl_c].contiguous()
    h_c = h_pad[:, sl_r, sl_c].contiguous()
    pm_crop = pm_pad[:, sl_r, sl_c].contiguous()
    ps_crop = ps_pad[:, sl_r, sl_c].contiguous()
    oc_crop = oc_pad[:, sl_r, sl_c].contiguous()
    deep_c = deep_pad[:, sl_r, sl_c].contiguous()

    # Channel loss weights: y_base=1.0, y_res downweighted offshore, y_logS keeps 0.1 ocean/told floor
    mask = torch.ones_like(y)
    mask[:, 1] = 1.0 - 0.9 * deep_c
    mask[:, 2] = (0.1 + 0.9 * (1.0 - oc_crop)) * (0.1 + 0.9 * (1.0 - st_t.view(-1, 1, 1)))

    return {
        "y": y, "cond_sp": csp, "cond_vec": cv, "mask": mask,
        "h": h_c, "pm": pm_crop, "ps": ps_crop, "sea": oc_crop, "deep": deep_c,
        "s": s_t, "st": st_t,
        "y_pad": y_pad, "csp_pad": csp_pad, "pm_pad": pm_pad, "ps_pad": ps_pad, "oc_pad": oc_pad,
    }


def verify_pack_and_train_step(pack_dir: Path) -> dict:
    """Verify zero held-out leaks, PAD_WIN=320 pad-first encoding stats, and G2UNet forward+backward."""
    ds = G2ShardDataset(pack_dir)
    leaks = [m for m in ds.metas if G.excluded_from_training(m["lat"], m["lon"])]
    assert not leaks, f"Found held-out leakage in pack: {leaks[:3]}"

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    rng = np.random.default_rng(7)
    idx = rng.integers(0, ds.n, size=8)
    raw = ds.make_cpu_raw(idx, rng)
    batch = assemble_g2_batch(raw, dev, crop_sz=G.WIN, rng=rng)

    # Check clean pad-first y_res / y_base stats across 32 windows
    raw_c = ds.make_cpu_raw(np.arange(min(32, ds.n)), rng, clean_only=True)
    bc = assemble_g2_batch(raw_c, torch.device("cpu"), crop_sz=G.WIN, center_crop=True)
    land_m = (bc["sea"] < 0.25)
    yr_land = bc["y"][:, 1][land_m]
    yb_land = bc["y"][:, 0][land_m]

    net = N.G2UNet(ch=(24, 48, 96, 128, 192), blocks=2, td=96).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
    losses = []
    for _ in range(2):
        opt.zero_grad()
        B = batch["y"].shape[0]
        sigma = torch.exp(torch.randn(B, device=dev) * 1.2)
        noisy = batch["y"] + torch.randn_like(batch["y"]) * sigma.view(B, 1, 1, 1)
        pred = N.denoise_g2(net, noisy, sigma, batch["cond_sp"], batch["cond_vec"])
        loss = (((pred - batch["y"]) ** 2) * batch["mask"]).mean()
        loss.backward()
        opt.step()
        losses.append(round(float(loss.item()), 4))

    res = {
        "verified": True,
        "n_windows": ds.n,
        "pad_win": ds.pad_win,
        "leaks": 0,
        "device": str(dev),
        "clean_land_y_base_std": round(float(yb_land.std()), 4) if yr_land.numel() else None,
        "clean_land_y_res_std": round(float(yr_land.std()), 4) if yr_land.numel() else None,
        "clean_land_y_res_max": round(float(yr_land.abs().max()), 2) if yr_land.numel() else None,
        "step_losses": losses,
    }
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
