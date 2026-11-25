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
        self.metas = []
        for sd in shard_dirs:
            hq = np.load(sd / "h240_q.npy", mmap_mode="r")
            hsc = np.load(sd / "h240_scale.npy", mmap_mode="r")
            pm = np.load(sd / "plan_mean.npy", mmap_mode="r")
            ps = np.load(sd / "plan_spread.npy", mmap_mode="r")
            sea = np.load(sd / "sea_mask.npy", mmap_mode="r")
            dbits = np.load(sd / "deep_sea_bits.npy", mmap_mode="r")
            ms = json.loads((sd / "meta.json").read_text())
            self._shards.append((hq, hsc, pm, ps, sea, dbits))
            self._offsets.append(self._offsets[-1] + len(ms))
            self.metas.extend(ms)
            for m in ms:
                fam = G.norm_family(m.get("family", ""))
                fam_idx_all.append(G.FAMILIES.index(fam) if fam else -1)

        self._offsets_np = np.array(self._offsets, dtype=np.int64)
        self.fam_idx = np.array(fam_idx_all, dtype=np.int16)
        self.pad_win = int(self._shards[0][0].shape[-1])
        self.c_sz = self.pad_win // G.COARSE_FACTOR
        self.n = int(self._offsets[-1])

    def _locate(self, global_i: int) -> tuple[int, int]:
        si = int(np.searchsorted(self._offsets_np, global_i, side="right")) - 1
        return si, int(global_i - self._offsets_np[si])

    def build_sampler_pools(self, train_idx: np.ndarray) -> tuple[list[np.ndarray], np.ndarray]:
        """Partition `train_idx` into non-empty per-family pools (uniform across families) and non-family pool."""
        tr = np.asarray(train_idx, dtype=np.int64)
        f_tr = self.fam_idx[tr]
        fam_pools = [tr[f_tr == fi] for fi in range(len(G.FAMILIES))]
        fam_pools = [p for p in fam_pools if len(p) > 0]
        other_pool = tr[f_tr < 0]
        return fam_pools, other_pool

    @staticmethod
    def sample_balanced_indices(
        train_idx: np.ndarray,
        fam_pools: list[np.ndarray],
        other_pool: np.ndarray,
        bs: int,
        rng: np.random.Generator,
        family_share: float = 0.65,
    ) -> np.ndarray:
        """Draw `bs` indices with `family_share` balanced uniformly across named families and remainder global/ocean."""
        if not fam_pools or family_share <= 0.0:
            return train_idx[rng.integers(0, len(train_idx), size=bs)]
        n_fam = bs if len(other_pool) == 0 else int(round(bs * float(family_share)))
        n_other = bs - n_fam
        out = np.empty(bs, dtype=np.int64)
        if n_fam > 0:
            f_picks = rng.integers(0, len(fam_pools), size=n_fam)
            for k, fp in enumerate(f_picks):
                pool = fam_pools[int(fp)]
                out[k] = pool[int(rng.integers(0, len(pool)))]
        if n_other > 0:
            out[n_fam:] = other_pool[rng.integers(0, len(other_pool), size=n_other)]
        rng.shuffle(out)
        return out

    def make_cpu_raw(self, idx: np.ndarray, rng: np.random.Generator, clean_only: bool = False,
                     clean_share: float = 0.75) -> dict[str, np.ndarray]:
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
        warped_arr = np.empty(B, dtype=np.float32)

        for b, gi in enumerate(idx):
            gi_int = int(gi)
            si, li = self._locate(gi_int)
            hq, hsc, pm, ps, sea, dbits = self._shards[si]
            base_m, step_m = float(hsc[li, 0]), float(hsc[li, 1])
            h = hq[li].astype(np.float32) * step_m + base_m
            dp = np.unpackbits(dbits[li])[:P * P].reshape(P, P).astype(np.float32)
            if pm.shape[-1] == C and ps.shape[-1] == C and sea.shape[-1] == C:
                pmc = pm[li].astype(np.float32)
                psc = ps[li].astype(np.float32)
                sc = sea[li].astype(np.float32)
            else:
                pmc_f, psc_f = G.detrended_spread_240_to_plan(h)
                pmc = pmc_f.astype(np.float32)
                psc = psc_f.astype(np.float32)
                sc = G.reconstruct_sea_plan_np(h, sea[li])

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

                deg_pm, deg_sea, s_val, _, force_drop = SK.degrade_plan(pmc, psc, sc, rng, clean_share=clean_share)
                if force_drop:
                    spread_keep = False
                elif s_val <= 0.08:
                    spread_keep = bool(rng.random() < 0.75)
                else:
                    spread_keep = bool(rng.random() < 0.45)
            else:
                deg_pm, deg_sea, s_val, spread_keep, force_drop = pmc, sc, 0.0, True, False

            fi = int(self.fam_idx[gi_int])
            fam_keep = bool(fi >= 0 and (clean_only or rng.random() < 0.80))

            h_pad[b] = h
            deep_pad[b] = dp
            pm_c[b] = deg_pm
            ps_c[b] = psc
            sea_c[b] = deg_sea
            cv[b] = G.build_cond_vec_np(fi, fam_keep, s_val, spread_keep)
            s_arr[b] = s_val
            st_arr[b] = 1.0 if spread_keep else 0.0
            warped_arr[b] = 1.0 if force_drop else 0.0

        return {
            "h_pad": h_pad, "deep_pad": deep_pad, "pm_c": pm_c, "ps_c": ps_c, "sea_c": sea_c,
            "cv": cv, "s": s_arr, "st": st_arr, "warped": warped_arr,
        }


@torch.no_grad()
def assemble_g2_batch(raw: dict[str, np.ndarray | torch.Tensor], dev: torch.device, crop_sz: int = G.WIN,
                      rng: np.random.Generator | None = None, center_crop: bool = False) -> dict[str, torch.Tensor]:
    """Pad-first GPU assembly: runs Gaussian targets & spatial conditioning on full PAD_WIN (320x320)
    BEFORE cropping `crop_sz x crop_sz` (256 or 128), eliminating border V-kink reflection artifacts."""
    def _td(x):
        return (x if torch.is_tensor(x) else torch.from_numpy(x)).to(dev, non_blocking=True)

    h_pad = _td(raw["h_pad"])
    deep_pad = _td(raw["deep_pad"])
    pm_c = _td(raw["pm_c"])
    ps_c = _td(raw["ps_c"])
    sea_c = _td(raw["sea_c"])
    cv = _td(raw["cv"])
    s_t = _td(raw["s"])
    st_t = _td(raw["st"])
    warped_t = _td(raw["warped"]) if "warped" in raw else torch.zeros_like(s_t)

    pm_pad = G.up_plan_t(pm_c)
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
        # Pick COARSE_FACTOR-aligned offset keeping >= 16 px real ground margin on every side
        lo = max(16, margin - 16)
        hi = min(P - crop_sz - 16, margin + 16)
        choices = list(range(lo, hi + 1, G.COARSE_FACTOR))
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

    # Channel loss weights:
    #   - y_base (ch 0): active only on s > 0.005 sketches (y_base === 0 at s=0)
    #   - y_res  (ch 1): full weight on land & coastal shelves, downweighted offshore
    #   - y_logS (ch 2): zeroed on spatially warped sketches so un-warped ps never corrupts warped plans
    mask = torch.ones_like(y)
    mask[:, 0] = (s_t > 0.005).float().view(-1, 1, 1)
    mask[:, 1] = 1.0 - 0.9 * deep_c
    mask[:, 2] = (0.1 + 0.9 * (1.0 - oc_crop)) * (0.1 + 0.9 * (1.0 - st_t.view(-1, 1, 1))) * (1.0 - warped_t.view(-1, 1, 1))

    return {
        "y": y, "cond_sp": csp, "cond_vec": cv, "mask": mask,
        "h": h_c, "pm": pm_crop, "ps": ps_crop, "sea": oc_crop, "deep": deep_c,
        "s": s_t, "st": st_t, "warped": warped_t,
        "y_pad": y_pad, "csp_pad": csp_pad, "pm_pad": pm_pad, "ps_pad": ps_pad, "oc_pad": oc_pad,
    }


def verify_pack_and_train_step(pack_dir: Path) -> dict:
    """Verify zero held-out leaks, PAD_WIN=320 pad-first encoding stats, and LevelG2UNet forward+backward."""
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

    net = N.build_g2_net(N.default_arch_meta(dry_run=True)).to(dev)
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
