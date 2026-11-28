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
import torch
import torch.nn.functional as F
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import geometry as G  # noqa: E402
import g2_net as N  # noqa: E402

_WORKER_CDS = None
_WORKER_EDS = None


def _init_worker(cop_path: str, etopo_path: str):
    import rasterio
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
    pm_c, ps_c = G.detrended_spread_240_to_plan(h240)
    sea_c = sea.reshape(c_sz, G.COARSE_FACTOR, c_sz, G.COARSE_FACTOR).mean(axis=(1, 3)).astype(np.float16)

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


def _load_named_family_anchors(anchors_json: Path | None = None) -> dict[str, list[tuple[float, float]]]:
    p_std = Path(anchors_json) if anchors_json else (HERE / "family_anchors.json")
    if p_std.is_file():
        raw = json.loads(p_std.read_text())
        out = {}
        for k, pts in raw.items():
            fam = G.norm_family(k)
            if fam:
                valid = [(float(la), float(lo)) for la, lo in pts if not G.excluded_from_training(float(la), float(lo))]
                if valid:
                    out[fam] = valid
        return out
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


def _build_candidate_jobs(
    n_target: int,
    seed: int = 2026,
    cop_path: Path | None = None,
    etopo_path: Path | None = None,
    anchors_json: Path | None = None,
    total_n_for_cap: int | None = None,
) -> tuple[dict[str, list[tuple]], dict[str, int]]:
    import rasterio
    from rasterio.enums import Resampling
    rng = np.random.default_rng(seed)
    anchors = _load_named_family_anchors(anchors_json)
    cop_p = Path(cop_path) if cop_path else G.COP240_DEFAULT
    etopo_p = Path(etopo_path) if etopo_path else G.ETOPO60_DEFAULT

    with rasterio.open(cop_p) as cds, rasterio.open(etopo_p) as eds:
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

    # Cap total family share when large packs would over-duplicate scarce anchors (<=18 copies/anchor globally)
    total_anchors = sum(len(v) for v in anchors.values())
    max_per_anchor = 18
    cap_n = int(total_n_for_cap or n_target)
    fam_frac = min(0.50, (total_anchors * max_per_anchor) / max(float(cap_n), 1.0)) if cap_n >= 1000 else 0.50
    n_fam = int(round(n_target * fam_frac))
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


def pack_shard(
    out_dir: Path,
    n_target: int = 256,
    workers: int = 8,
    seed: int = 2026,
    cop_path: Path | None = None,
    etopo_path: Path | None = None,
    anchors_json: Path | None = None,
    total_n_for_cap: int | None = None,
) -> dict:
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cop_p = Path(cop_path) if cop_path else G.COP240_DEFAULT
    etopo_p = Path(etopo_path) if etopo_path else G.ETOPO60_DEFAULT
    pools, quotas = _build_candidate_jobs(
        n_target, seed=seed, cop_path=cop_p, etopo_path=etopo_p,
        anchors_json=anchors_json, total_n_for_cap=total_n_for_cap,
    )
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
        initargs=(str(cop_p), str(etopo_p)),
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


def _compute_area_chunk(args: tuple[str, int, int]) -> np.ndarray:
    """Worker helper for parallel sharp area960_sharp.npy precomputation."""
    sd_str, s0, s1 = args
    sd = Path(sd_str)
    hq = np.load(sd / "h240_q.npy", mmap_mode="r")
    hsc = np.load(sd / "h240_scale.npy", mmap_mode="r")
    c_sz = int(hq.shape[-1]) // G.COARSE_FACTOR
    out = np.empty((s1 - s0, c_sz, c_sz), dtype=np.float16)
    for k, li in enumerate(range(s0, s1)):
        h = hq[li].astype(np.float32) * float(hsc[li, 1]) + float(hsc[li, 0])
        out[k] = G.log_area960(G.coarse_mean_960(h)).astype(np.float16)
    return out


class G2ShardDataset:
    """Memory-mapped reader over one or more packed Stage G shards (zero Python-dict COW in DataLoader workers)."""

    def __init__(self, pack_dir: Path | str):
        d = Path(pack_dir)
        if (d / "h240_q.npy").is_file():
            shard_dirs = [d]
        else:
            shard_dirs = sorted(p.parent for p in d.glob("shard_*/h240_q.npy"))
            if not shard_dirs:
                shard_dirs = sorted(p.parent for p in d.glob("*/h240_q.npy"))
        assert shard_dirs, f"No Stage G shards (h240_q.npy) found under {d}"

        self.shard_dirs = shard_dirs
        self._shards = []
        self._offsets = [0]
        fam_idx_all = []
        src_lidar_all = []
        paired_all = []
        self.metas = []
        for sd in shard_dirs:
            hq = np.load(sd / "h240_q.npy", mmap_mode="r")
            hsc = np.load(sd / "h240_scale.npy", mmap_mode="r")
            pm = np.load(sd / "plan_mean.npy", mmap_mode="r")
            ps = np.load(sd / "plan_spread.npy", mmap_mode="r")
            sea = np.load(sd / "sea_mask.npy", mmap_mode="r")
            dbits = np.load(sd / "deep_sea_bits.npy", mmap_mode="r")
            lk_p = sd / "lake240_u8.npy"
            lk = np.load(lk_p, mmap_mode="r") if lk_p.is_file() else None
            ms = json.loads((sd / "meta.json").read_text())
            self._shards.append((hq, hsc, pm, ps, sea, dbits, lk))
            self._offsets.append(self._offsets[-1] + len(ms))
            self.metas.extend(ms)
            for m in ms:
                fam = G.norm_family(m.get("family", ""))
                fam_idx_all.append(G.FAMILIES.index(fam) if fam else -1)
                src_lidar_all.append(1.0 if float(m.get("source_is_lidar", 0.0)) > 0.5 else 0.0)
                paired_all.append(bool(m.get("is_paired", False) or m.get("bucket", "").startswith("paired")))

        self._offsets_np = np.array(self._offsets, dtype=np.int64)
        self.fam_idx = np.array(fam_idx_all, dtype=np.int16)
        self.source_is_lidar = np.array(src_lidar_all, dtype=np.float32)
        self.is_paired = np.array(paired_all, dtype=bool)
        self.pad_win = int(self._shards[0][0].shape[-1])
        self.c_sz = self.pad_win // G.COARSE_FACTOR
        self.n = int(self._offsets[-1])
        self.pack_dir = Path(pack_dir)
        self._area_sharp: np.ndarray | None = None
        cache_p = self.pack_dir / "area960_sharp.npy"
        if cache_p.is_file():
            arr = np.load(cache_p, mmap_mode="r")
            if arr.shape == (self.n, self.c_sz, self.c_sz):
                self._area_sharp = arr

    def ensure_sharp_area_cache(self, workers: int = 8) -> Path:
        """Precompute 50k sharp 80x80 log_area960 grids once (float16, ~640 MB) so bs=64 never CPU-stalls."""
        cache_p = self.pack_dir / "area960_sharp.npy"
        if self._area_sharp is not None and self._area_sharp.shape == (self.n, self.c_sz, self.c_sz):
            return cache_p
        if cache_p.is_file():
            arr = np.load(cache_p, mmap_mode="r")
            if arr.shape == (self.n, self.c_sz, self.c_sz):
                self._area_sharp = arr
                return cache_p

        t0 = time.time()
        shard_dirs = [str(d) for d in sorted(self.pack_dir.glob("shard_*")) if (d / "h240_q.npy").is_file()]
        if not shard_dirs:
            shard_dirs = [str(self.pack_dir)]
        n_w = max(1, int(workers))
        print(f"Precomputing sharp area960 D8 cache for {self.n} windows across {n_w} workers...", flush=True)

        out = np.empty((self.n, self.c_sz, self.c_sz), dtype=np.float16)
        # Split each shard into chunks of 512 windows for smooth multi-core load balancing
        jobs: list[tuple[str, int, int, int]] = []
        off = 0
        for sd_str in shard_dirs:
            n_s = int(np.load(Path(sd_str) / "h240_scale.npy", mmap_mode="r").shape[0])
            for s0 in range(0, n_s, 512):
                s1 = min(n_s, s0 + 512)
                jobs.append((sd_str, s0, s1, off + s0))
            off += n_s

        if n_w <= 1 or len(jobs) <= 1:
            for sd_str, s0, s1, g0 in jobs:
                out[g0:g0 + (s1 - s0)] = _compute_area_chunk((sd_str, s0, s1))
        else:
            with ProcessPoolExecutor(max_workers=min(n_w, len(jobs))) as ex:
                futs = {ex.submit(_compute_area_chunk, (sd_str, s0, s1)): (g0, s1 - s0) for sd_str, s0, s1, g0 in jobs}
                for fut in futs:
                    g0, cnt = futs[fut]
                    out[g0:g0 + cnt] = fut.result()

        tmp = self.pack_dir / "area960_sharp.tmp.npy"
        np.save(tmp, out)
        os.replace(tmp, cache_p)
        del out
        self._area_sharp = np.load(cache_p, mmap_mode="r")
        print(f"Saved sharp area960 cache {cache_p} ({cache_p.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s", flush=True)
        return cache_p

    def _locate(self, global_i: int) -> tuple[int, int]:
        si = int(np.searchsorted(self._offsets_np, global_i, side="right")) - 1
        return si, int(global_i - self._offsets_np[si])

    def build_sampler_pools(self, train_idx: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
        """Partition `train_idx` into per-family pools, global/other pool, and (if present) paired LiDAR/Cop pools."""
        tr = np.asarray(train_idx, dtype=np.int64)
        p_tr = self.is_paired[tr]
        self._paired_lid_pool = tr[p_tr & (self.source_is_lidar[tr] > 0.5)]
        self._paired_cop_pool = tr[p_tr & (self.source_is_lidar[tr] <= 0.5)]
        non_p = tr[~p_tr] if (len(self._paired_lid_pool) > 0 and len(self._paired_cop_pool) > 0) else tr
        f_tr = self.fam_idx[non_p]
        hard_fams = {G.FAMILIES.index(fn) for fn in ("table_mountains", "karst", "karst_plateau", "granite_domes", "volcanic_highlands") if fn in G.FAMILIES}
        relief_filtered_fams = {G.FAMILIES.index(fn) for fn in ("karst", "table_mountains") if fn in G.FAMILIES}
        fam_pools = []
        fam_weights = []
        for fi in range(len(G.FAMILIES)):
            pool = non_p[f_tr == fi]
            if len(pool) > 0:
                if fi in relief_filtered_fams and len(self.metas) == self.n:
                    keep = np.array([
                        float(self.metas[int(gi)].get("sea_frac", 0.0)) < 0.15
                        and float(self.metas[int(gi)].get("spread_mean_m", 0.0)) >= 12.0
                        for gi in pool
                    ], dtype=bool)
                    if int(keep.sum()) >= 32:
                        pool = pool[keep]
                fam_pools.append(pool)
                w_f = 2.0 if fi in hard_fams else 1.0
                fam_weights.append(w_f)
        self._fam_probs = np.array(fam_weights, dtype=np.float64)
        if len(self._fam_probs) > 0:
            self._fam_probs /= self._fam_probs.sum()
        other_pool = non_p[f_tr < 0]
        return fam_pools, other_pool

    def sample_balanced_indices(
        self,
        train_idx: np.ndarray,
        fam_pools: list[np.ndarray],
        other_pool: np.ndarray,
        bs: int,
        rng: np.random.Generator,
        family_share: float = 0.65,
        paired_share: float = 0.25,
    ) -> np.ndarray:
        """Draw `bs` indices with `paired_share` split 50/50 between paired LiDAR & co-registered Copernicus,
        and remaining slots balanced across named families + global/ocean."""
        out = np.empty(bs, dtype=np.int64)
        pl = getattr(self, "_paired_lid_pool", np.empty(0, dtype=np.int64))
        pc = getattr(self, "_paired_cop_pool", np.empty(0, dtype=np.int64))
        n_pair = int(round(bs * float(paired_share))) if (len(pl) > 0 and len(pc) > 0 and paired_share > 0.0) else 0
        n_pl = n_pair // 2
        n_pc = n_pair - n_pl
        if n_pl > 0:
            out[:n_pl] = pl[rng.integers(0, len(pl), size=n_pl)]
        if n_pc > 0:
            out[n_pl:n_pair] = pc[rng.integers(0, len(pc), size=n_pc)]

        rem = bs - n_pair
        if rem > 0:
            if not fam_pools or family_share <= 0.0:
                out[n_pair:] = train_idx[rng.integers(0, len(train_idx), size=rem)]
            else:
                n_fam = rem if len(other_pool) == 0 else int(round(rem * float(family_share)))
                n_other = rem - n_fam
                if n_fam > 0:
                    probs = getattr(self, "_fam_probs", None)
                    if probs is not None and len(probs) == len(fam_pools):
                        f_picks = rng.choice(len(fam_pools), size=n_fam, p=probs)
                    else:
                        f_picks = rng.integers(0, len(fam_pools), size=n_fam)
                    for k, fp in enumerate(f_picks):
                        pool = fam_pools[int(fp)]
                        out[n_pair + k] = pool[int(rng.integers(0, len(pool)))]
                if n_other > 0:
                    out[n_pair + n_fam:] = other_pool[rng.integers(0, len(other_pool), size=n_other)]
        rng.shuffle(out)
        return out

    def make_cpu_raw(self, idx: np.ndarray, rng: np.random.Generator, clean_only: bool = False,
                     blur_prob: float = 0.30) -> dict[str, np.ndarray]:
        B = len(idx)
        P = self.pad_win
        C = self.c_sz
        h_pad = np.empty((B, P, P), dtype=np.float32)
        deep_pad = np.empty((B, P, P), dtype=np.float32)
        lake_pad = np.zeros((B, P, P), dtype=np.float32)
        has_lake_arr = np.zeros(B, dtype=np.float32)
        c960_b = np.empty((B, C, C), dtype=np.float32)
        sea_c = np.empty((B, C, C), dtype=np.float32)
        dr_c = np.empty((B, C, C), dtype=np.float32)
        blur_arr = np.zeros(B, dtype=np.float32)
        fam_arr = np.empty(B, dtype=np.int64)
        src_lid_arr = np.empty(B, dtype=np.float32)

        for b, gi in enumerate(idx):
            gi_int = int(gi)
            si, li = self._locate(gi_int)
            hq, hsc, _, _, sea, dbits, lk_mm = self._shards[si]
            base_m, step_m = float(hsc[li, 0]), float(hsc[li, 1])
            h = hq[li].astype(np.float32) * step_m + base_m
            dp = np.unpackbits(dbits[li])[:P * P].reshape(P, P).astype(np.float32)
            lk = (lk_mm[li].astype(np.float32) / 255.0) if lk_mm is not None else np.zeros((P, P), dtype=np.float32)
            has_lk = 1.0 if lk_mm is not None else 0.0
            sc = G.reconstruct_sea_plan_np(h, sea[li])
            dr_cached = self._area_sharp[gi_int].astype(np.float32) if self._area_sharp is not None else None

            if not clean_only:
                k_rot = int(rng.integers(0, 4))
                flip = bool(rng.random() < 0.5)
                if k_rot:
                    h = np.rot90(h, k_rot)
                    dp = np.rot90(dp, k_rot)
                    lk = np.rot90(lk, k_rot)
                    sc = np.rot90(sc, k_rot)
                    if dr_cached is not None:
                        dr_cached = np.rot90(dr_cached, k_rot)
                if flip:
                    h = np.fliplr(h)
                    dp = np.fliplr(dp)
                    lk = np.fliplr(lk)
                    sc = np.fliplr(sc)
                    if dr_cached is not None:
                        dr_cached = np.fliplr(dr_cached)

            c960 = G.coarse_mean_960(h)
            bl = 0.0
            if (not clean_only) and blur_prob > 0.0 and rng.random() < blur_prob:
                bl = float(G.BLUR_BUCKETS[int(rng.integers(0, len(G.BLUR_BUCKETS)))])
                c960_use = ndimage.gaussian_filter(c960.astype(np.float64), bl, mode="mirror").astype(np.float32)
                dr_val = G.log_area960(c960_use)
            else:
                c960_use = c960
                dr_val = dr_cached if dr_cached is not None else G.log_area960(c960_use)

            h_pad[b] = h
            deep_pad[b] = dp
            lake_pad[b] = lk
            has_lake_arr[b] = has_lk
            c960_b[b] = c960_use
            sea_c[b] = sc
            dr_c[b] = dr_val
            blur_arr[b] = bl
            fam_arr[b] = int(self.fam_idx[gi_int])
            src_lid_arr[b] = float(self.source_is_lidar[gi_int])

        return {
            "h_pad": h_pad, "deep_pad": deep_pad, "lake_pad": lake_pad, "has_lake": has_lake_arr,
            "c960_b": c960_b, "sea_c": sea_c, "dr_c": dr_c, "blur_s": blur_arr,
            "fam_idx": fam_arr, "source_is_lidar": src_lid_arr,
        }


DEFAULT_DROP: dict[str, float] = {
    "all": 0.10,
    "plan_hp": 0.05,
    "drain": 0.25,
    "source": 0.15,
    "lake": 0.50,
    "family": 0.15,
}


@torch.no_grad()
def fit_scale_g2(ds: G2ShardDataset, train_idx: np.ndarray, dev: torch.device,
                 n_samples: int = 1024, seed: int = 7,
                 hp_cells: float = G.HP_CELLS, band_cells: float = G.BAND_CELLS) -> dict[str, float]:
    """Empirically fit (a0, beta, y_scale, blur_c1, blur_c2, amount_mean) on training shards (mirror of lv30_train)."""
    hp_c = float(hp_cells)
    bd_c = float(band_cells)
    assert int(4.0 * hp_c + 0.5) + int(4.0 * bd_c + 0.5) <= G.PAD_MARGIN, (
        f"Filter reach exceeds PAD_MARGIN={G.PAD_MARGIN}: hp={hp_c}, band={bd_c}"
    )
    rng = np.random.default_rng(seed)
    # Prefer land-bearing windows so open ocean does not skew land roughness regression
    land_idx = np.array([int(i) for i in train_idx if float(ds.metas[int(i)].get("sea_frac", 0.0)) < 0.75], dtype=np.int64)
    pool = land_idx if len(land_idx) >= 32 else np.asarray(train_idx, dtype=np.int64)
    n_take = min(int(n_samples), len(pool))
    sel = rng.choice(pool, size=n_take, replace=False)

    # Load sharp h_pad and c960 directly (fast, no D8 needed for scale fit)
    P = ds.pad_win
    C = ds.c_sz
    h_all = np.empty((n_take, P, P), dtype=np.float32)
    c_all = np.empty((n_take, C, C), dtype=np.float32)
    sea_all = np.empty((n_take, C, C), dtype=np.float32)
    for b, gi in enumerate(sel):
        si, li = ds._locate(int(gi))
        hq, hsc, _, _, sea, _, _ = ds._shards[si]
        h = hq[li].astype(np.float32) * float(hsc[li, 1]) + float(hsc[li, 0])
        h_all[b] = h
        c_all[b] = G.coarse_mean_960(h)
        sea_all[b] = G.reconstruct_sea_plan_np(h, sea[li])

    sl = slice(G.PAD_MARGIN, G.PAD_MARGIN + G.WIN)
    bs = 64
    log_h, log_r = [], []
    for k0 in range(0, n_take, bs):
        h_t = torch.from_numpy(h_all[k0:k0 + bs]).to(dev)
        c_t = torch.from_numpy(c_all[k0:k0 + bs]).to(dev)
        oc_t = F.interpolate(torch.from_numpy(sea_all[k0:k0 + bs])[:, None].to(dev),
                             scale_factor=G.COARSE_FACTOR, mode="bilinear", align_corners=False)[:, 0]
        sk = G.up_plan_t(c_t)
        hp = sk - G.gauss_t(sk, hp_c)
        h_rms = torch.sqrt(G.gauss_t(hp * hp, bd_c).clamp(min=G.S_FLOOR ** 2))[:, sl, sl]
        tgt = (h_t - sk)[:, sl, sl]
        r_rms = torch.sqrt(G.gauss_t(tgt * tgt, bd_c).clamp(min=G.S_FLOOR ** 2))
        land = (oc_t[:, sl, sl] < 0.25)
        hs = h_rms[:, 8:-8:8, 8:-8:8].reshape(-1).cpu().numpy()
        rr = r_rms[:, 8:-8:8, 8:-8:8].reshape(-1).cpu().numpy()
        lm = land[:, 8:-8:8, 8:-8:8].reshape(-1).cpu().numpy()
        ok = lm & (hs > 0.5) & (rr > 0.2)
        if ok.any():
            log_h.append(np.log(hs[ok]))
            log_r.append(np.log(rr[ok]))
    lh, lr = np.concatenate(log_h), np.concatenate(log_r)
    beta, log_a0 = np.polyfit(lh, lr, 1)
    beta = float(np.clip(beta, 0.5, 1.3))
    a0 = float(math.exp(log_a0))

    # Pass 2: fit y_scale at blur=0, quadratic blur compensation (blur_c1, blur_c2), and amount_mean
    test_blurs = (0.0, 0.25, 0.50, 0.75)
    blur_stds: dict[float, float] = {}
    am_vals: list[float] = []
    n_p2 = min(n_take, 512)
    for bl in test_blurs:
        sq_sum, cnt = 0.0, 0
        for k0 in range(0, n_p2, bs):
            h_t = torch.from_numpy(h_all[k0:k0 + bs]).to(dev)
            c_t = torch.from_numpy(c_all[k0:k0 + bs]).to(dev)
            oc_t = F.interpolate(torch.from_numpy(sea_all[k0:k0 + bs])[:, None].to(dev),
                                 scale_factor=G.COARSE_FACTOR, mode="bilinear", align_corners=False)[:, 0]
            c_b = G.gauss_t(c_t, bl) if bl > 0.0 else c_t
            sk = G.up_plan_t(c_b)
            hp = sk - G.gauss_t(sk, hp_c)
            sc_raw = a0 * torch.sqrt(G.gauss_t(hp * hp, bd_c).clamp(min=G.S_FLOOR ** 2)) ** beta
            sc_w = sc_raw[:, sl, sl]
            tgt = (h_t - sk)[:, sl, sl]
            land = (oc_t[:, sl, sl] < 0.25)
            yn = (tgt / sc_w.clamp(min=1e-4)).clamp(-12.0, 12.0)
            if land.any():
                sq_sum += float((yn[land] ** 2).sum())
                cnt += int(land.sum())
            if bl == 0.0:
                land_f = land.float()
                denom = land_f.sum(dim=(1, 2)).clamp(min=16.0)
                r_tile = torch.sqrt((((tgt ** 2) * land_f).sum(dim=(1, 2)) / denom).clamp(min=G.S_FLOOR ** 2))
                s_tile = torch.sqrt((((sc_w ** 2) * land_f).sum(dim=(1, 2)) / denom).clamp(min=G.S_FLOOR ** 2))
                am_vals.extend(torch.log(r_tile / s_tile).cpu().numpy().tolist())
        blur_stds[bl] = math.sqrt(sq_sum / max(cnt, 1))

    y_scale = float(blur_stds[0.0])
    ratios = np.array([blur_stds[b] / max(y_scale, 1e-6) for b in test_blurs])
    b1 = np.array(test_blurs[1:], dtype=np.float64)
    b2 = b1 ** 2
    rhs = ratios[1:] - 1.0
    c1, c2 = np.linalg.lstsq(np.stack([b1, b2], axis=1), rhs, rcond=None)[0]
    if c1 < 0.0:
        c1 = 0.0
        c2 = max(float(np.dot(b2, rhs) / max(float(np.dot(b2, b2)), 1e-12)), 0.0)
    elif c2 < 0.0:
        c2 = 0.0
        c1 = max(float(np.dot(b1, rhs) / max(float(np.dot(b1, b1)), 1e-12)), 0.0)
    c1, c2 = float(c1), float(c2)
    am_mu = float(np.median(am_vals)) if am_vals else 0.0
    return {
        "a0": round(a0, 5),
        "beta": round(beta, 5),
        "y_scale": round(y_scale, 5),
        "blur_c1": round(c1, 4),
        "blur_c2": round(c2, 4),
        "amount_mean": round(am_mu, 4),
        "hp_cells": round(hp_c, 3),
        "band_cells": round(bd_c, 3),
    }


@torch.no_grad()
def assemble_g2_batch(
    raw: dict[str, np.ndarray | torch.Tensor],
    dev: torch.device,
    scale_meta: dict | None = None,
    drop: dict[str, float] | None = None,
    amount_noise: float = 0.10,
    gen: torch.Generator | None = None,
    crop_sz: int = G.WIN,
) -> dict[str, torch.Tensor]:
    """Pad-first GPU assembly mirroring Pilgrim lv30_train bit-for-bit (zero mirror overflow on PAD_WIN=320)."""
    sm = {**G.DEFAULT_SCALE_META, **(scale_meta or {})}
    dp_cfg = DEFAULT_DROP if drop is None else drop

    def _td(x):
        return (x if torch.is_tensor(x) else torch.from_numpy(x)).to(dev, non_blocking=True)

    h_pad = _td(raw["h_pad"]).float()
    deep_pad = _td(raw["deep_pad"]).float()
    lake_pad = _td(raw["lake_pad"]).float() if "lake_pad" in raw else torch.zeros_like(h_pad)
    has_lake = _td(raw["has_lake"]).float() if "has_lake" in raw else torch.zeros((int(h_pad.shape[0]),), device=dev)
    c960_b = _td(raw["c960_b"]).float()
    sea_c = _td(raw["sea_c"]).float()
    dr_c = _td(raw["dr_c"]).float()
    blur_s = _td(raw["blur_s"]).float()
    fam_idx = _td(raw["fam_idx"]).long()
    src_lid = _td(raw["source_is_lidar"]).float() if "source_is_lidar" in raw else torch.zeros((int(h_pad.shape[0]),), device=dev)
    B = int(h_pad.shape[0])

    # Pad-first upsampling & mirror-safe scale law on full 320x320
    sk_pad = G.up_plan_t(c960_b)
    sc_pad, hp_pad = G.compute_scale_t(sk_pad, sm, blur_s=blur_s)
    dr_pad = F.interpolate(dr_c[:, None], scale_factor=G.COARSE_FACTOR, mode="bilinear", align_corners=False)[:, 0]
    oc_pad = G.gauss_t(
        F.interpolate(sea_c[:, None], scale_factor=G.COARSE_FACTOR, mode="bilinear", align_corners=False), 1.5
    )[:, 0].clamp(0.0, 1.0)
    y_pad = G.encode_target_t(h_pad, sk_pad, sc_pad, sm)

    # Mirror-safe center crop [margin:margin+crop_sz] (reach=32 <= margin=32 for crop_sz=256)
    P = int(h_pad.shape[-1])
    margin = (P - crop_sz) // 2
    sl = slice(margin, margin + crop_sz)
    y = y_pad[:, :, sl, sl].contiguous()
    h_c = h_pad[:, sl, sl].contiguous()
    sk_c = sk_pad[:, sl, sl].contiguous()
    hp_c = hp_pad[:, sl, sl].contiguous()
    sc_c = sc_pad[:, sl, sl].contiguous()
    dr_c_crop = dr_pad[:, sl, sl].contiguous()
    oc_c = oc_pad[:, sl, sl].contiguous()
    lake_c = lake_pad[:, sl, sl].contiguous()
    deep_c = deep_pad[:, sl, sl].contiguous()

    def _keep(p: float) -> torch.Tensor:
        if p <= 0.0:
            return torch.ones(B, device=dev, dtype=torch.float32)
        if p >= 1.0:
            return torch.zeros(B, device=dev, dtype=torch.float32)
        u = torch.rand(B, generator=gen).to(dev, non_blocking=True) if gen is not None else torch.rand(B, device=dev)
        return (u >= float(p)).float()

    keep_all = _keep(dp_cfg.get("all", 0.0))
    keep_hp = _keep(dp_cfg.get("plan_hp", 0.0))
    keep_dr = _keep(dp_cfg.get("drain", 0.0))
    keep_src = _keep(dp_cfg.get("source", 0.0))
    keep_lk = _keep(dp_cfg.get("lake", 0.50)) * has_lake
    keep_fm = _keep(dp_cfg.get("family", 0.0))

    csp_pad = G.build_cond_sp_t(sk_pad, hp_pad, sc_pad, dr_pad, oc_pad,
                                blur_s=blur_s, keep_hp=keep_hp, keep_dr=keep_dr, keep_all=keep_all,
                                lake_mask=lake_pad, keep_lake=keep_lk)
    csp = csp_pad[:, :, sl, sl].contiguous()

    # Global cond_vec [B, 22]: [source_is_lidar, source_told, family(19), family_told] * keep_all
    cv = torch.zeros((B, G.COND_DIM), device=dev, dtype=torch.float32)
    cv[:, 0] = src_lid * keep_src
    cv[:, 1] = keep_src
    valid_fm = (fam_idx >= 0) & (fam_idx < len(G.FAMILIES))
    fm_active = valid_fm.float() * keep_fm
    if valid_fm.any():
        vi = torch.nonzero(valid_fm, as_tuple=False).squeeze(1)
        cv[vi, 2 + fam_idx[vi]] = fm_active[vi]
    cv[:, 2 + len(G.FAMILIES)] = fm_active
    cv = cv * keep_all[:, None]

    karst_ids = (G.FAMILIES.index("karst"), G.FAMILIES.index("karst_plateau"))
    is_karst = ((fam_idx == karst_ids[0]) | (fam_idx == karst_ids[1])).float()
    mask = torch.ones_like(y)

    return {
        "y": y, "cond_sp": csp, "cond_vec": cv, "mask": mask,
        "h": h_c, "sk": sk_c, "sc": sc_c, "sea": oc_c, "lake": lake_c, "lake_told": (keep_lk * keep_all),
        "is_karst": is_karst, "source_is_lidar": src_lid, "deep": deep_c, "blur_s": blur_s,
        "sk_pad": sk_pad, "sc_pad": sc_pad, "csp_pad": csp_pad, "oc_pad": oc_pad,
    }


def verify_pack_and_train_step(pack_dir: Path) -> dict:
    """Verify zero held-out leaks (exact rotated-footprint check), empirical scale fit, and LevelG2UNet step."""
    ds = G2ShardDataset(pack_dir)
    leaks = [m for m in ds.metas if G.footprint_excluded_from_training(m["lat"], m["lon"], half_side_km=38.4, margin_km=10.0)]
    assert not leaks, f"Found held-out leakage in pack: {leaks[:3]}"

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    scale_meta = fit_scale_g2(ds, np.arange(ds.n), dev, n_samples=min(128, ds.n))
    rng = np.random.default_rng(7)
    gen = torch.Generator(device="cpu").manual_seed(7)
    idx = rng.integers(0, ds.n, size=8)
    raw = ds.make_cpu_raw(idx, rng)
    batch = assemble_g2_batch(raw, dev, scale_meta=scale_meta, gen=gen, crop_sz=G.WIN)

    raw_c = ds.make_cpu_raw(np.arange(min(32, ds.n)), rng, clean_only=True)
    bc = assemble_g2_batch(raw_c, torch.device("cpu"), scale_meta=scale_meta, drop={}, amount_noise=0.0, crop_sz=G.WIN)
    land_m = (bc["sea"] < 0.25)
    y_land = bc["y"][:, 0][land_m]

    net = N.build_g2_net(N.default_arch_meta(dry_run=True, scale_meta=scale_meta)).to(dev)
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
        "scale_meta": scale_meta,
        "clean_land_y_std": round(float(y_land.std()), 4) if y_land.numel() else None,
        "clean_land_y_max": round(float(y_land.abs().max()), 2) if y_land.numel() else None,
        "step_losses": losses,
    }
    print("Verify batch & LevelG2UNet step:", json.dumps(res), flush=True)
    return res


def _copy_dir_sync(src: Path, dst: Path):
    import shutil
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.iterdir()):
        if f.is_file():
            tmp = dst / (f.name + ".tmp")
            shutil.copy2(f, tmp)
            os.replace(tmp, dst / f.name)


def pack_multi_shards(
    out_dir: Path,
    n_total: int,
    shards: int,
    workers: int,
    seed: int,
    cop_path: Path | None = None,
    etopo_path: Path | None = None,
    anchors_json: Path | None = None,
    resume: bool = False,
    sync_dir: str | Path | None = None,
) -> dict:
    import hf_sync as HFS
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    hf_target = HFS.parse_hf_target(str(sync_dir)) if sync_dir else None
    hf_existing = set()
    if hf_target is not None and resume:
        try:
            api = HFS.hf_api()
            hf_existing = {Path(f).stem for f in api.list_repo_files(hf_target[0], repo_type="dataset") if f.startswith("shards/") and f.endswith(".g2z")}
        except Exception:
            hf_existing = set()

    per = [n_total // shards + (1 if i < (n_total % shards) else 0) for i in range(shards)]
    summaries = []
    for si, n_s in enumerate(per):
        sname = f"shard_{si:02d}"
        sd = out_dir / sname
        sd_sync = (Path(sync_dir) / sname) if (sync_dir and hf_target is None) else None
        if resume and hf_target is not None and sname in hf_existing:
            print(f"Skipping {sname} (already pushed to HF {hf_target[0]})", flush=True)
            if (sd / "pack_summary.json").is_file():
                summaries.append(json.loads((sd / "pack_summary.json").read_text()))
            continue
        if resume and (sd / "pack_summary.json").is_file():
            s = json.loads((sd / "pack_summary.json").read_text())
            print(f"Skipping existing {sname} ({s['n_windows']} windows)", flush=True)
            summaries.append(s)
            if hf_target is not None and sname not in hf_existing:
                HFS.push_shard_hf(sd, hf_target[0], sname)
            elif sd_sync is not None and not (sd_sync / "pack_summary.json").is_file():
                _copy_dir_sync(sd, sd_sync)
            continue
        if resume and sd_sync is not None and (sd_sync / "pack_summary.json").is_file():
            print(f"Copying already-synced {sname} from {sd_sync}...", flush=True)
            _copy_dir_sync(sd_sync, sd)
            summaries.append(json.loads((sd / "pack_summary.json").read_text()))
            continue
        print(f"\n=== Packing {sname}/{shards:02d} (n={n_s}, seed={seed + si * 997}) ===", flush=True)
        s = pack_shard(
            sd, n_target=n_s, workers=workers, seed=seed + si * 997,
            cop_path=cop_path, etopo_path=etopo_path, anchors_json=anchors_json,
            total_n_for_cap=n_total,
        )
        summaries.append(s)
        if hf_target is not None:
            HFS.push_shard_hf(sd, hf_target[0], sname)
        elif sd_sync is not None:
            print(f"  Syncing {sname} -> {sd_sync}...", flush=True)
            _copy_dir_sync(sd, sd_sync)

    tot_win = sum(s["n_windows"] for s in summaries)
    tot_mb = round(sum(s["disk_mb"] for s in summaries), 1)
    tot_ice = sum(s["ice_like_count"] for s in summaries)
    agg = {
        "n_windows": tot_win,
        "shards": shards,
        "pad_win": G.PAD_WIN,
        "disk_mb": tot_mb,
        "ice_like_count": tot_ice,
        "ice_like_pct": round(100.0 * tot_ice / max(tot_win, 1), 2),
        "max_quant_err_m": max((s["max_quant_err_m"] for s in summaries), default=0.0),
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
    }
    (out_dir / "pack_summary.json").write_text(json.dumps(agg, indent=1) + "\n")
    if sync_dir is not None and hf_target is None:
        import shutil
        Path(sync_dir).mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_dir / "pack_summary.json", Path(sync_dir) / "pack_summary.json")
    print("Multi-shard pack summary:", json.dumps(agg), flush=True)
    return agg


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(REPO / "build/g2-sample-pack"))
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--cop-path", default="")
    ap.add_argument("--etopo-path", default="")
    ap.add_argument("--anchors-json", default="")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--sync-dir", default="")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    cop_p = Path(a.cop_path) if a.cop_path else None
    etopo_p = Path(a.etopo_path) if a.etopo_path else None
    anc_p = Path(a.anchors_json) if a.anchors_json else None
    sync_p = a.sync_dir or None
    if a.shards > 1:
        pack_multi_shards(
            Path(a.out), n_total=a.n, shards=a.shards, workers=a.workers, seed=a.seed,
            cop_path=cop_p, etopo_path=etopo_p, anchors_json=anc_p, resume=a.resume, sync_dir=sync_p,
        )
    else:
        pack_shard(
            Path(a.out), n_target=a.n, workers=a.workers, seed=a.seed,
            cop_path=cop_p, etopo_path=etopo_p, anchors_json=anc_p,
        )
    if a.verify:
        verify_pack_and_train_step(Path(a.out))


if __name__ == "__main__":
    main()
