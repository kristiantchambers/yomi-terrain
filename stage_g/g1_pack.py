#!/usr/bin/env python3
"""Sharded Stage G1 960 m data packer (cop960_global_v2.tif + NOAA ETOPO 2022 60s) and batch assembler.

Extracts 30k continuous 0-360 deg random-azimuth local LAEA PAD_WINxPAD_WIN (320x320 @ 960 m = 307.2 km,
40x40 coarse 7.68 km cells) windows with:
  - Strict 160 km exclusion buffer around all 8 HELD_BLOCKS (zero pixel overlap even on 307.2 km windows)
  - Stratified across 19 named families, cos(lat)-weighted global <=60 deg, >60 deg, and 10% ocean/shelf
  - Strict < 2% cap on flat arctic ice interiors (lat > 60, elev > 1000 m, spread < 10 m)
  - Precomputed sharp 7.68 km D8 cache (`area7680_sharp.npy`, float16 `(N, 40, 40)`) with D4 rotation lookup
  - 50% clean 7.68 km + 50% 5-mode buyer-map `sketch_s` degradations + exact NNLS scale compensation
  - Spatially-varying smoothed `amount_map` dial (40% dropout) + 50% dropped `area7680` D8 conditioning.
"""
from __future__ import annotations

import argparse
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
import g1_geometry as G1  # noqa: E402
import g2_net as N  # noqa: E402
import pack_data as P2  # noqa: E402

_WORKER_CDS = None
_WORKER_EDS = None


def _init_worker(cop_path: str, etopo_path: str):
    import rasterio
    global _WORKER_CDS, _WORKER_EDS
    _WORKER_CDS = rasterio.open(cop_path)
    _WORKER_EDS = rasterio.open(etopo_path)


def _extract_one(job: tuple) -> dict | None:
    lat, lon, fam, bucket, az_deg = job
    if G1.excluded_from_g1_training(lat, lon):
        return None
    res = G1.sample_laea_960(_WORKER_CDS, _WORKER_EDS, lat, lon, n=G1.PAD_WIN, azimuth_deg=az_deg)
    if res is None:
        return None
    h960, sea, _, _ = res
    sea_frac = float((sea >= 0.5).mean())

    if bucket == "ocean":
        if sea_frac < 0.80 or float(h960.min()) > -20.0:
            return None
    else:
        if sea_frac >= 0.85:
            return None

    c_sz = G1.PAD_WIN // G1.COARSE_FACTOR  # 40
    c7680 = G1.coarse_mean_7680(h960)
    sea_c = sea.reshape(c_sz, G1.COARSE_FACTOR, c_sz, G1.COARSE_FACTOR).mean(axis=(1, 3)).astype(np.float16)

    land = sea < 0.5
    if land.any():
        elev_mean = float(h960[land].mean())
        spread_mean = float(np.std(h960[land] - G1.up_plan_np(c7680)[land]))
    else:
        elev_mean = float(h960.mean())
        spread_mean = float(np.std(h960 - G1.up_plan_np(c7680)))

    ice_like = bool(lat > 60.0 and elev_mean > 1000.0 and spread_mean < 12.0)

    h_min = float(h960.min())
    h_max = float(h960.max())
    step = max((h_max - h_min) / 65535.0, 1e-4)
    q = np.clip(np.rint((h960.astype(np.float64) - h_min) / step), 0, 65535).astype(np.uint16)
    deep_bits = np.packbits(((h960 < -50.0) & (sea >= 0.5)).ravel())

    return {
        "q": q,
        "scale": np.array([h_min, step], dtype=np.float32),
        "c7680": c7680.astype(np.float32),
        "sea_c": sea_c,
        "deep_bits": deep_bits,
        "meta": {
            "lat": round(float(lat), 4),
            "lon": round(float(lon), 4),
            "azimuth_deg": round(float(az_deg), 2),
            "family": fam,
            "bucket": bucket,
            "gt60": bool(lat > 60.0),
            "sea_frac": round(sea_frac, 4),
            "elev_mean_m": round(elev_mean, 1),
            "spread_mean_m": round(spread_mean, 2),
            "ice_like": ice_like,
        },
    }


def _build_candidate_jobs(
    n_target: int,
    seed: int = 2027,
    cop_path: Path | None = None,
    etopo_path: Path | None = None,
    anchors_json: Path | None = None,
    total_n_for_cap: int | None = None,
) -> tuple[dict[str, list[tuple]], dict[str, int]]:
    import rasterio
    from rasterio.enums import Resampling

    rng = np.random.default_rng(seed)
    # Filter anchors with the wider 160 km G1 exclusion buffer
    raw_anchors = P2._load_named_family_anchors(anchors_json)
    anchors = {
        f: [(la, lo) for la, lo in pts if not G1.excluded_from_g1_training(la, lo)]
        for f, pts in raw_anchors.items()
    }
    anchors = {f: pts for f, pts in anchors.items() if pts}

    cop_p = Path(cop_path) if cop_path else G1.COP960_DEFAULT
    etopo_p = Path(etopo_path) if etopo_path else G1.ETOPO60_DEFAULT

    with rasterio.open(cop_p) as cds, rasterio.open(etopo_p) as eds:
        a_cop = cds.read(1, out_shape=(145, 360), resampling=Resampling.nearest)
        cop_v = (a_cop != cds.nodata)
        et = eds.read(1, out_shape=(180, 360), resampling=Resampling.average)

    lats_c = np.arange(84.5, -60.5, -1.0)
    lons_c = np.arange(-179.5, 180.0, 1.0)
    et_cop = et[5:150, :]
    has_sea = ndimage.minimum_filter(et_cop, size=3) < -5.0
    has_land = ndimage.maximum_filter(et_cop, size=3) > 5.0

    land_le60, coast_le60, land_gt60 = [], [], []
    for r in range(145):
        la = float(lats_c[r])
        if la < -56.0 or la > 81.5:
            continue
        for c in range(360):
            if not cop_v[r, c]:
                continue
            lo = float(lons_c[c])
            if G1.excluded_from_g1_training(la, lo):
                continue
            if la > 60.0:
                land_gt60.append((la, lo))
            elif has_sea[r, c] and has_land[r, c]:
                coast_le60.append((la, lo))
            else:
                land_le60.append((la, lo))

    ocean_pts = []
    lats_e = np.arange(89.5, -90.0, -1.0)
    for r in range(180):
        la = float(lats_e[r])
        if la < -56.0 or la > 72.0:
            continue
        for c in range(360):
            lo = float(lons_c[c])
            if -4500.0 <= float(et[r, c]) <= -60.0 and not G1.excluded_from_g1_training(la, lo):
                ocean_pts.append((la, lo))

    total_anchors = sum(len(v) for v in anchors.values())
    max_per_anchor = 24
    cap_n = int(total_n_for_cap or n_target)
    fam_frac = min(0.45, (total_anchors * max_per_anchor) / max(float(cap_n), 1.0)) if cap_n >= 1000 else 0.45
    n_fam = int(round(n_target * fam_frac))
    n_gt60 = int(round(n_target * 0.15))
    n_ocean = int(round(n_target * 0.10))
    n_glob = n_target - n_fam - n_gt60 - n_ocean
    quotas = {"family": n_fam, "global_le60": n_glob, "gt60": n_gt60, "ocean": n_ocean}
    pools: dict[str, list[tuple]] = {b: [] for b in quotas}

    fam_names = list(sorted(anchors.keys()))
    rng.shuffle(fam_names)
    fam_w = np.array([math.sqrt(len(anchors[f])) for f in fam_names], dtype=np.float64)
    fam_w /= fam_w.sum()

    def _draw_fam(fam: str, jitter: float = 0.75):
        pts = anchors[fam]
        for _ in range(12):
            la0, lo0 = pts[int(rng.integers(0, len(pts)))]
            la = float(np.clip(la0 + rng.uniform(-jitter, jitter), -56.0, 81.5))
            lo = float(((lo0 + rng.uniform(-jitter, jitter) + 180.0) % 360.0) - 180.0)
            if not G1.excluded_from_g1_training(la, lo):
                return (la, lo, fam, "family", float(rng.uniform(0.0, 360.0)))
        la0, lo0 = pts[int(rng.integers(0, len(pts)))]
        return (la0, lo0, fam, "family", float(rng.uniform(0.0, 360.0)))

    for _ in range(4):
        for fam in fam_names:
            pools["family"].append(_draw_fam(fam, jitter=0.30))
    rem_fam = max(0, n_fam * 4 - len(pools["family"]))
    for fam in rng.choice(fam_names, size=rem_fam, p=fam_w):
        pools["family"].append(_draw_fam(str(fam), jitter=0.75))

    w_coast = P2._cos_weights(coast_le60) if coast_le60 else None
    w_land = P2._cos_weights(land_le60)
    n_c_draw = (n_glob * 3) // 2
    n_l_draw = (n_glob * 3) - n_c_draw
    if coast_le60:
        for idx in rng.choice(len(coast_le60), size=n_c_draw, p=w_coast):
            la0, lo0 = coast_le60[int(idx)]
            pools["global_le60"].append((la0 + float(rng.uniform(-0.5, 0.5)), lo0 + float(rng.uniform(-0.5, 0.5)), "", "global_le60", float(rng.uniform(0.0, 360.0))))
    for idx in rng.choice(len(land_le60), size=n_l_draw, p=w_land):
        la0, lo0 = land_le60[int(idx)]
        pools["global_le60"].append((la0 + float(rng.uniform(-0.5, 0.5)), lo0 + float(rng.uniform(-0.5, 0.5)), "", "global_le60", float(rng.uniform(0.0, 360.0))))

    w_gt60 = P2._cos_weights(land_gt60)
    for idx in rng.choice(len(land_gt60), size=n_gt60 * 4, p=w_gt60):
        la0, lo0 = land_gt60[int(idx)]
        pools["gt60"].append((la0 + float(rng.uniform(-0.5, 0.5)), lo0 + float(rng.uniform(-0.5, 0.5)), "", "gt60", float(rng.uniform(0.0, 360.0))))

    w_oc = P2._cos_weights(ocean_pts)
    for idx in rng.choice(len(ocean_pts), size=n_ocean * 3, p=w_oc):
        la0, lo0 = ocean_pts[int(idx)]
        pools["ocean"].append((la0 + float(rng.uniform(-0.5, 0.5)), lo0 + float(rng.uniform(-0.5, 0.5)), "", "ocean", float(rng.uniform(0.0, 360.0))))

    for b in ("global_le60", "gt60", "ocean"):
        rng.shuffle(pools[b])
    return pools, quotas


def pack_shards(
    out_dir: Path,
    n_total: int = 30000,
    n_shards: int = 6,
    workers: int = 16,
    seed: int = 2027,
    cop_path: Path | None = None,
    etopo_path: Path | None = None,
    anchors_json: Path | None = None,
) -> dict:
    t0 = time.time()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cop_p = Path(cop_path) if cop_path else G1.COP960_DEFAULT
    etopo_p = Path(etopo_path) if etopo_path else G1.ETOPO60_DEFAULT

    per_shard = [n_total // n_shards + (1 if i < (n_total % n_shards) else 0) for i in range(n_shards)]
    manifest_shards = []
    tot_written = 0
    for si, n_sh in enumerate(per_shard):
        sh_dir = out_dir / f"shard_{si:02d}"
        if (sh_dir / "meta.jsonl").is_file() and (sh_dir / "h_q.npy").is_file():
            existing_n = sum(1 for _ in open(sh_dir / "meta.jsonl"))
            if existing_n >= n_sh:
                print(f"[g1_pack] Reusing existing {sh_dir.name} ({existing_n} windows)", flush=True)
                manifest_shards.append({"path": sh_dir.name, "n": existing_n})
                tot_written += existing_n
                continue
        sh_dir.mkdir(parents=True, exist_ok=True)
        pools, quotas = _build_candidate_jobs(
            n_sh, seed=seed + 101 * si, cop_path=cop_p, etopo_path=etopo_p,
            anchors_json=anchors_json, total_n_for_cap=n_total,
        )
        ice_cap = max(1, int(math.floor(0.018 * n_sh)))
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

        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker, initargs=(str(cop_p), str(etopo_p))) as ex:
            try:
                while len(picked) < n_sh:
                    while len(fut_bucket) < max_in_flight:
                        submitted = False
                        for _ in range(len(bucket_order)):
                            b = bucket_order[rr % len(bucket_order)]
                            rr += 1
                            if (counts[b] < quotas[b] and cursors[b] < len(pools[b])
                                    and counts[b] + in_flight_by_b[b] < quotas[b] + headroom):
                                job = pools[b][cursors[b]]
                                cursors[b] += 1
                                fut = ex.submit(_extract_one, job)
                                fut_bucket[fut] = b
                                in_flight_by_b[b] += 1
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
                        item = fut.result()
                        if item is None or counts[b] >= quotas[b]:
                            continue
                        if item["meta"]["ice_like"]:
                            if ice_count >= ice_cap:
                                continue
                            ice_count += 1
                        picked.append(item)
                        counts[b] += 1
            finally:
                for f in fut_bucket:
                    f.cancel()

        N_cur = len(picked)
        np.save(sh_dir / "h_q.npy", np.stack([p["q"] for p in picked]))
        np.save(sh_dir / "h_scale.npy", np.stack([p["scale"] for p in picked]))
        np.save(sh_dir / "c7680.npy", np.stack([p["c7680"] for p in picked]))
        np.save(sh_dir / "sea_c.npy", np.stack([p["sea_c"] for p in picked]))
        np.save(sh_dir / "deep_bits.npy", np.stack([p["deep_bits"] for p in picked]))
        with open(sh_dir / "meta.jsonl", "w") as f:
            for p in picked:
                f.write(json.dumps(p["meta"]) + "\n")
        manifest_shards.append({"path": sh_dir.name, "n": N_cur})
        tot_written += N_cur
        print(json.dumps({
            "shard": sh_dir.name, "n": N_cur, "counts": counts,
            "ice_pct": round(100.0 * ice_count / max(N_cur, 1), 2),
            "elapsed_min": round((time.time() - t0) / 60.0, 2),
        }), flush=True)

    manifest = {
        "stage": "g1", "dx": G1.DX, "plan_dx": G1.PLAN_DX, "pad_win": G1.PAD_WIN,
        "coarse_factor": G1.COARSE_FACTOR, "n_total": tot_written, "shards": manifest_shards,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


# ---- Precompute sharp 7.68 km D8 worker ----

def _d8_g1_worker(c_chunk: np.ndarray) -> np.ndarray:
    out = np.empty(c_chunk.shape, dtype=np.float16)
    for k in range(c_chunk.shape[0]):
        out[k] = G1.log_area7680(c_chunk[k]).astype(np.float16)
    return out


class G1ShardDataset:
    """Memory-mapped sharded G1 dataset with precomputed sharp 7.68 km D8 and 5-mode buyer sketch synthesis."""

    def __init__(self, pack_dir: Path):
        self.pack_dir = Path(pack_dir)
        mf_path = self.pack_dir / "manifest.json"
        if mf_path.is_file():
            mf = json.loads(mf_path.read_text())
            self.shard_dirs = [self.pack_dir / s["path"] for s in mf["shards"]]
        else:
            self.shard_dirs = [self.pack_dir]

        self._shards = []
        self._offsets = [0]
        self.metas: list[dict] = []
        for sd in self.shard_dirs:
            hq = np.load(sd / "h_q.npy", mmap_mode="r")
            hsc = np.load(sd / "h_scale.npy", mmap_mode="r")
            c7 = np.load(sd / "c7680.npy", mmap_mode="r")
            sea = np.load(sd / "sea_c.npy", mmap_mode="r")
            db = np.load(sd / "deep_bits.npy", mmap_mode="r")
            self._shards.append((hq, hsc, c7, sea, db))
            self._offsets.append(self._offsets[-1] + int(hq.shape[0]))
            with open(sd / "meta.jsonl") as f:
                for line in f:
                    if line.strip():
                        self.metas.append(json.loads(line))

        self.n = self._offsets[-1]
        self.pad_win = int(self._shards[0][0].shape[1])
        self.c_sz = self.pad_win // G1.COARSE_FACTOR
        self.fam_idx = np.array([
            G1.FAMILIES.index(m["family"]) if m.get("family") in G1.FAMILIES else -1
            for m in self.metas
        ], dtype=np.int64)
        self.has_fam = self.fam_idx >= 0
        self.gt60 = np.array([bool(m.get("gt60", False)) for m in self.metas], dtype=np.bool_)
        self._area_sharp: np.ndarray | None = None
        cache_p = self.pack_dir / "area7680_sharp.npy"
        if cache_p.is_file():
            arr = np.load(cache_p, mmap_mode="r")
            if arr.shape == (self.n, self.c_sz, self.c_sz):
                self._area_sharp = arr

    def ensure_sharp_area_cache(self, workers: int = 16) -> Path:
        cache_p = self.pack_dir / "area7680_sharp.npy"
        if self._area_sharp is not None:
            return cache_p
        if cache_p.is_file():
            arr = np.load(cache_p, mmap_mode="r")
            if arr.shape == (self.n, self.c_sz, self.c_sz):
                self._area_sharp = arr
                return cache_p
        t0 = time.time()
        print(f"Precomputing sharp area7680 D8 cache for {self.n} windows ({workers} workers)...", flush=True)
        out = np.empty((self.n, self.c_sz, self.c_sz), dtype=np.float16)
        chunks = []
        for si, (_, _, c7, _, _) in enumerate(self._shards):
            off = self._offsets[si]
            n_sh = int(c7.shape[0])
            step = 1024
            for k0 in range(0, n_sh, step):
                k1 = min(k0 + step, n_sh)
                chunks.append((off + k0, off + k1, np.array(c7[k0:k1], dtype=np.float32)))
        if workers <= 1 or len(chunks) <= 1:
            for a, b, arr in chunks:
                out[a:b] = _d8_g1_worker(arr)
        else:
            with ProcessPoolExecutor(max_workers=min(workers, len(chunks))) as ex:
                futs = {ex.submit(_d8_g1_worker, arr): (a, b) for a, b, arr in chunks}
                for fut in futs:
                    a, b = futs[fut]
                    out[a:b] = fut.result()
        tmp_p = self.pack_dir / "area7680_sharp.tmp.npy"
        np.save(tmp_p, out)
        os.replace(tmp_p, cache_p)
        self._area_sharp = np.load(cache_p, mmap_mode="r")
        print(f"Saved {cache_p.name} ({out.nbytes / 1e6:.1f} MB) in {time.time() - t0:.1f}s", flush=True)
        return cache_p

    def _locate(self, gi: int) -> tuple[int, int]:
        lo, hi = 0, len(self._offsets) - 2
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self._offsets[mid] <= gi:
                lo = mid
            else:
                hi = mid - 1
        return lo, gi - self._offsets[lo]

    def make_cpu_raw(self, indices: np.ndarray, rng: np.random.Generator,
                     sketch_prob: float = 0.50, clean_only: bool = False) -> dict[str, np.ndarray]:
        B = len(indices)
        P, C = self.pad_win, self.c_sz
        h_pad = np.empty((B, P, P), dtype=np.float32)
        deep_pad = np.empty((B, P, P), dtype=np.float32)
        c7_deg = np.empty((B, C, C), dtype=np.float32)
        sea_c = np.empty((B, C, C), dtype=np.float32)
        dr_c = np.empty((B, C, C), dtype=np.float32)
        sketch_arr = np.zeros(B, dtype=np.float32)
        fam_arr = np.empty(B, dtype=np.int64)

        for b, gi in enumerate(indices):
            gi_int = int(gi)
            si, li = self._locate(gi_int)
            hq, hsc, c7, sea, db = self._shards[si]
            h = hq[li].astype(np.float32) * float(hsc[li, 1]) + float(hsc[li, 0])
            deep = np.unpackbits(db[li])[: P * P].reshape(P, P).astype(np.float32)
            c0 = np.array(c7[li], dtype=np.float32)
            sc0 = np.array(sea[li], dtype=np.float32)

            k_rot = 0
            flip = False
            if not clean_only:
                k_rot = int(rng.integers(0, 4))
                flip = bool(rng.integers(0, 2))
                if k_rot:
                    h = np.rot90(h, k_rot)
                    deep = np.rot90(deep, k_rot)
                    c0 = np.rot90(c0, k_rot)
                    sc0 = np.rot90(sc0, k_rot)
                if flip:
                    h = h[:, ::-1]
                    deep = deep[:, ::-1]
                    c0 = c0[:, ::-1]
                    sc0 = sc0[:, ::-1]

            if (not clean_only) and (sketch_prob > 0.0) and (rng.random() < sketch_prob):
                sk_s = float(G1.SKETCH_BUCKETS[int(rng.integers(0, len(G1.SKETCH_BUCKETS)))])
                c_in = G1.degrade_coarse_7680(c0, sc0, sk_s, rng)
                dr = G1.log_area7680(c_in)
            else:
                sk_s = 0.0
                c_in = c0
                if self._area_sharp is not None:
                    dr = self._area_sharp[gi_int].astype(np.float32)
                    if k_rot:
                        dr = np.rot90(dr, k_rot)
                    if flip:
                        dr = dr[:, ::-1]
                else:
                    dr = G1.log_area7680(c0)

            h_pad[b] = h
            deep_pad[b] = deep
            c7_deg[b] = c_in
            sea_c[b] = sc0
            dr_c[b] = dr
            sketch_arr[b] = sk_s
            fam_arr[b] = int(self.fam_idx[gi_int])

        return {
            "h_pad": h_pad, "deep_pad": deep_pad, "c7_deg": c7_deg,
            "sea_c": sea_c, "dr_c": dr_c, "sketch_s": sketch_arr, "fam_idx": fam_arr,
        }


DEFAULT_G1_DROP: dict[str, float] = {
    "all": 0.10,
    "plan_hp": 0.20,
    "drain": 0.50,        # 50% dropped so rough un-eroded buyer sketches work seamlessly!
    "amount_map": 0.40,   # 40% dropped spatial relief dial
    "amount": 0.40,
    "family": 0.15,
}


@torch.no_grad()
def fit_scale_g1(ds: G1ShardDataset, train_idx: np.ndarray, dev: torch.device,
                 n_samples: int = 1024, seed: int = 17) -> dict[str, float]:
    """Empirically fit (a0, beta, y_scale, sketch_c1, sketch_c2, amount_mean) on G1 shards."""
    rng = np.random.default_rng(seed)
    land_idx = np.array([int(i) for i in train_idx if float(ds.metas[int(i)].get("sea_frac", 0.0)) < 0.70], dtype=np.int64)
    pool = land_idx if len(land_idx) >= 32 else np.asarray(train_idx, dtype=np.int64)
    n_take = min(int(n_samples), len(pool))
    sel = rng.choice(pool, size=n_take, replace=False)

    P, C = ds.pad_win, ds.c_sz
    h_all = np.empty((n_take, P, P), dtype=np.float32)
    c_all = np.empty((n_take, C, C), dtype=np.float32)
    sea_all = np.empty((n_take, C, C), dtype=np.float32)
    for b, gi in enumerate(sel):
        si, li = ds._locate(int(gi))
        hq, hsc, c7, sea, _ = ds._shards[si]
        h_all[b] = hq[li].astype(np.float32) * float(hsc[li, 1]) + float(hsc[li, 0])
        c_all[b] = np.array(c7[li], dtype=np.float32)
        sea_all[b] = np.array(sea[li], dtype=np.float32)

    sl = slice(G1.PAD_MARGIN, G1.PAD_MARGIN + G1.WIN)
    bs = 64
    log_h, log_r = [], []
    for k0 in range(0, n_take, bs):
        h_t = torch.from_numpy(h_all[k0:k0 + bs]).to(dev)
        c_t = torch.from_numpy(c_all[k0:k0 + bs]).to(dev)
        oc_t = F.interpolate(torch.from_numpy(sea_all[k0:k0 + bs])[:, None].to(dev),
                             scale_factor=G1.COARSE_FACTOR, mode="bilinear", align_corners=False)[:, 0]
        sk = G1.up_plan_t(c_t)
        hp = sk - G.gauss_t(sk, G1.HP_CELLS)
        h_rms = torch.sqrt(G.gauss_t(hp * hp, G1.BAND_CELLS).clamp(min=G1.S_FLOOR ** 2))[:, sl, sl]
        tgt = (h_t - sk)[:, sl, sl]
        r_rms = torch.sqrt(G.gauss_t(tgt * tgt, G1.BAND_CELLS).clamp(min=G1.S_FLOOR ** 2))
        land = (oc_t[:, sl, sl] < 0.25)
        hs = h_rms[:, 8:-8:8, 8:-8:8].reshape(-1).cpu().numpy()
        rr = r_rms[:, 8:-8:8, 8:-8:8].reshape(-1).cpu().numpy()
        lm = land[:, 8:-8:8, 8:-8:8].reshape(-1).cpu().numpy()
        ok = lm & (hs > 2.0) & (rr > 1.0)
        if ok.any():
            log_h.append(np.log(hs[ok]))
            log_r.append(np.log(rr[ok]))
    lh, lr = np.concatenate(log_h), np.concatenate(log_r)
    beta, log_a0 = np.polyfit(lh, lr, 1)
    beta = float(np.clip(beta, 0.5, 1.3))
    a0 = float(math.exp(log_a0))

    test_sketches = (0.0, 0.35, 0.65, 1.0)
    sk_stds: dict[float, float] = {}
    am_vals: list[float] = []
    n_p2 = min(n_take, 512)
    for sv in test_sketches:
        sq_sum, cnt = 0.0, 0
        c_deg_all = c_all[:n_p2] if sv <= 0.0 else np.stack(
            [G1.degrade_coarse_7680(c_all[i], sea_all[i], sv, rng) for i in range(n_p2)]
        )
        for k0 in range(0, n_p2, bs):
            h_t = torch.from_numpy(h_all[k0:k0 + bs]).to(dev)
            c_t = torch.from_numpy(c_deg_all[k0:k0 + bs]).to(dev)
            oc_t = F.interpolate(torch.from_numpy(sea_all[k0:k0 + bs])[:, None].to(dev),
                                 scale_factor=G1.COARSE_FACTOR, mode="bilinear", align_corners=False)[:, 0]
            sk = G1.up_plan_t(c_t)
            hp = sk - G.gauss_t(sk, G1.HP_CELLS)
            sc_raw = a0 * torch.sqrt(G.gauss_t(hp * hp, G1.BAND_CELLS).clamp(min=G1.S_FLOOR ** 2)) ** beta
            sc_w = sc_raw[:, sl, sl]
            tgt = (h_t - sk)[:, sl, sl]
            land = (oc_t[:, sl, sl] < 0.25)
            yn = (tgt / sc_w.clamp(min=1e-4)).clamp(-12.0, 12.0)
            if land.any():
                sq_sum += float((yn[land] ** 2).sum())
                cnt += int(land.sum())
            if sv == 0.0:
                land_f = land.float()
                denom = land_f.sum(dim=(1, 2)).clamp(min=16.0)
                r_tile = torch.sqrt((((tgt ** 2) * land_f).sum(dim=(1, 2)) / denom).clamp(min=G1.S_FLOOR ** 2))
                s_tile = torch.sqrt((((sc_w ** 2) * land_f).sum(dim=(1, 2)) / denom).clamp(min=G1.S_FLOOR ** 2))
                am_vals.extend(torch.log(r_tile / s_tile).cpu().numpy().tolist())
        sk_stds[sv] = math.sqrt(sq_sum / max(cnt, 1))

    y_scale = float(sk_stds[0.0])
    ratios = np.array([sk_stds[s] / max(y_scale, 1e-6) for s in test_sketches])
    b1 = np.array(test_sketches[1:], dtype=np.float64)
    b2 = b1 ** 2
    rhs = ratios[1:] - 1.0
    c1, c2 = np.linalg.lstsq(np.stack([b1, b2], axis=1), rhs, rcond=None)[0]
    if c1 < 0.0:
        c1 = 0.0
        c2 = max(float(np.dot(b2, rhs) / max(float(np.dot(b2, b2)), 1e-12)), 0.0)
    elif c2 < 0.0:
        c2 = 0.0
        c1 = max(float(np.dot(b1, rhs) / max(float(np.dot(b1, b1)), 1e-12)), 0.0)
    am_mu = float(np.median(am_vals)) if am_vals else 0.0
    return {
        "a0": round(a0, 5),
        "beta": round(beta, 5),
        "y_scale": round(y_scale, 5),
        "sketch_c1": round(float(c1), 4),
        "sketch_c2": round(float(c2), 4),
        "amount_mean": round(am_mu, 4),
    }


@torch.no_grad()
def assemble_g1_batch(
    raw: dict[str, np.ndarray | torch.Tensor],
    dev: torch.device,
    scale_meta: dict | None = None,
    drop: dict[str, float] | None = None,
    amount_noise: float = 0.12,
    gen: torch.Generator | None = None,
    crop_sz: int = G1.WIN,
) -> dict[str, torch.Tensor]:
    """Pad-first GPU assembly for Stage G1 with spatially-varying amount_map and 50%-dropped area7680 D8."""
    sm = {**G1.DEFAULT_SCALE_META, **(scale_meta or {})}
    dp_cfg = DEFAULT_G1_DROP if drop is None else drop

    def _td(x):
        return (x if torch.is_tensor(x) else torch.from_numpy(x)).to(dev, non_blocking=True)

    h_pad = _td(raw["h_pad"]).float()
    deep_pad = _td(raw["deep_pad"]).float()
    c7_deg = _td(raw["c7_deg"]).float()
    sea_c = _td(raw["sea_c"]).float()
    dr_c = _td(raw["dr_c"]).float()
    sketch_s = _td(raw["sketch_s"]).float()
    fam_idx = _td(raw["fam_idx"]).long()
    B = int(h_pad.shape[0])

    sk_pad = G1.up_plan_t(c7_deg)
    sc_pad, hp_pad = G1.compute_scale_t(sk_pad, sm, sketch_s=sketch_s)
    dr_pad = F.interpolate(dr_c[:, None], scale_factor=G1.COARSE_FACTOR, mode="bilinear", align_corners=False)[:, 0]
    oc_pad = G.gauss_t(
        F.interpolate(sea_c[:, None], scale_factor=G1.COARSE_FACTOR, mode="bilinear", align_corners=False), 2.0
    )[:, 0].clamp(0.0, 1.0)
    y_pad = G1.encode_target_t(h_pad, sk_pad, sc_pad, sm)

    # Spatially-varying amount_map (smooth ~30 km Gaussian log-ratio of local residual RMS vs expected scale)
    tgt_pad = h_pad - sk_pad
    r_loc = torch.sqrt(G.gauss_t(tgt_pad * tgt_pad, G1.AMOUNT_MAP_SIGMA).clamp(min=G1.S_FLOOR ** 2))
    s_loc = torch.sqrt(G.gauss_t(sc_pad * sc_pad, G1.AMOUNT_MAP_SIGMA).clamp(min=G1.S_FLOOR ** 2))
    amap_pad = (torch.log(r_loc / s_loc) - float(sm.get("amount_mean", 0.0)))
    if amount_noise > 0.0:
        # Low-frequency smooth noise on amount_map prevents exact pixel leakage
        n_c = (torch.randn((B, 10, 10), generator=gen).to(dev, non_blocking=True) if gen is not None
               else torch.randn((B, 10, 10), device=dev)) * float(amount_noise)
        amap_pad = amap_pad + F.interpolate(n_c[:, None], size=amap_pad.shape[-2:], mode="bilinear", align_corners=False)[:, 0]
    amap_pad = amap_pad.clamp(-2.5, 2.5) * (1.0 - oc_pad)

    P = int(h_pad.shape[-1])
    margin = (P - crop_sz) // 2
    sl = slice(margin, margin + crop_sz)
    y = y_pad[:, :, sl, sl].contiguous()
    h_c = h_pad[:, sl, sl].contiguous()
    sk_c = sk_pad[:, sl, sl].contiguous()
    sc_c = sc_pad[:, sl, sl].contiguous()
    oc_c = oc_pad[:, sl, sl].contiguous()
    deep_c = deep_pad[:, sl, sl].contiguous()

    # Global per-tile relief amount
    tgt_c = h_c - sk_c
    land_w = (oc_c < 0.5).float()
    has_land = land_w.sum(dim=(1, 2)) >= 16.0
    w_use = torch.where(has_land.view(B, 1, 1), land_w, torch.ones_like(land_w))
    denom = w_use.sum(dim=(1, 2)).clamp(min=16.0)
    r_tile = torch.sqrt((((tgt_c ** 2) * w_use).sum(dim=(1, 2)) / denom).clamp(min=G1.S_FLOOR ** 2))
    s_tile = torch.sqrt((((sc_c ** 2) * w_use).sum(dim=(1, 2)) / denom).clamp(min=G1.S_FLOOR ** 2))
    am_raw = torch.log(r_tile / s_tile) - float(sm.get("amount_mean", 0.0))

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
    keep_amap = _keep(dp_cfg.get("amount_map", 0.0))
    keep_am = _keep(dp_cfg.get("amount", 0.0))
    keep_fm = _keep(dp_cfg.get("family", 0.0))

    csp_pad = G1.build_cond_sp_t(
        sk_pad, hp_pad, sc_pad, dr_pad, oc_pad,
        sketch_s=sketch_s, amount_map=amap_pad,
        keep_hp=keep_hp, keep_dr=keep_dr, keep_amap=keep_amap, keep_all=keep_all,
    )
    csp = csp_pad[:, :, sl, sl].contiguous()

    if amount_noise > 0.0:
        am_n = (torch.randn(B, generator=gen).to(dev, non_blocking=True) if gen is not None else torch.randn(B, device=dev)) * float(amount_noise)
    else:
        am_n = 0.0
    cv = torch.zeros((B, G1.COND_DIM), device=dev, dtype=torch.float32)
    cv[:, 0] = (am_raw + am_n).clamp(-2.5, 2.5) * keep_am
    cv[:, 1] = keep_am
    valid_fm = (fam_idx >= 0) & (fam_idx < len(G1.FAMILIES))
    fm_active = valid_fm.float() * keep_fm
    if valid_fm.any():
        vi = torch.nonzero(valid_fm, as_tuple=False).squeeze(1)
        cv[vi, 2 + fam_idx[vi]] = fm_active[vi]
    cv[:, 2 + len(G1.FAMILIES)] = fm_active
    cv = cv * keep_all[:, None]

    mask = (1.0 - 0.9 * deep_c)[:, None]
    return {
        "y": y, "cond_sp": csp, "cond_vec": cv, "mask": mask,
        "h": h_c, "sk": sk_c, "sc": sc_c, "sea": oc_c, "deep": deep_c, "sketch_s": sketch_s,
        "sk_pad": sk_pad, "sc_pad": sc_pad, "csp_pad": csp_pad, "oc_pad": oc_pad,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=30000)
    ap.add_argument("--shards", type=int, default=6)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--cop-path", default=str(G1.COP960_DEFAULT))
    ap.add_argument("--etopo-path", default=str(G1.ETOPO60_DEFAULT))
    ap.add_argument("--anchors-json", default="")
    ap.add_argument("--precompute-d8", action="store_true")
    a = ap.parse_args()
    mf = pack_shards(
        Path(a.out), n_total=a.n, n_shards=a.shards, workers=a.workers, seed=a.seed,
        cop_path=Path(a.cop_path), etopo_path=Path(a.etopo_path),
        anchors_json=(Path(a.anchors_json) if a.anchors_json else None),
    )
    if a.precompute_d8:
        ds = G1ShardDataset(Path(a.out))
        ds.ensure_sharp_area_cache(workers=a.workers)
    print("DONE g1_pack:", json.dumps(mf), flush=True)


if __name__ == "__main__":
    main()
