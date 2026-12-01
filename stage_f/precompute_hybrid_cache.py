#!/usr/bin/env python3
"""Parallel precomputer for Hybrid Physics x Neural `lv30` caches (`phys_res.npy` float16 + `riv_dist.npy` uint8).

Precomputes sharp `phys_res` (240 m -> 60 m world-coordinate physics prior residual) and 2-channel
quantized river distance fields (`acc >= 80` dense & `acc >= 180` main trunks) once per shard so
`lv30_train.py --hybrid-hydro` sustains 100% A100-80GB GPU utilization (~127 img/s) with zero CPU starvation.

    python -u stage_f/precompute_hybrid_cache.py --packs '/content/lv30_hybrid_data/lv30-*' --workers 8
"""
from __future__ import annotations

import argparse
import functools
import glob
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import hybrid_hydro as HH  # noqa: E402
import hygiene as HYG  # noqa: E402
import lv30_inputs as I  # noqa: E402


def _process_shard(shard_str: str, force: bool = False) -> dict:
    t0 = time.time()
    d = Path(shard_str)
    meta = json.loads((d / "meta.json").read_text())
    N = len(meta)
    ph_p, rd_p = d / "phys_res.npy", d / "riv_dist.npy"
    if not force and ph_p.exists() and rd_p.exists():
        try:
            if len(np.load(ph_p, mmap_mode="r")) == N and len(np.load(rd_p, mmap_mode="r")) == N:
                return {"shard": d.name, "windows": N, "status": "cached", "sec": 0.0}
        except Exception:
            pass

    res0 = np.load(d / "res0.npy")
    s240 = np.load(d / "s240.npy")
    ph_out = np.empty((N, I.WIN, I.WIN), dtype=np.float16)
    rd_out = np.empty((N, 2, I.WIN, I.WIN), dtype=np.uint8)
    base_seed = int(hashlib.md5(d.name.encode()).hexdigest()[:8], 16)
    for k in range(N):
        s0 = s240[k].astype(np.float32)
        r0 = res0[k].astype(np.float32)
        fam = I.norm_family(meta[k].get("family", ""))
        _, pr30, _ = HH.compute_physics_prior_res_30(
            s0, family=fam,
            world_origin_240=(int(base_seed % 5000) + k * 13, k * 29),
            seed=42 + k, return_full=False,
        )
        ph_out[k] = pr30.astype(np.float16)
        g30 = I.up240_np(s0)[I.I0:I.I0 + I.WIN, I.I0:I.I0 + I.WIN] + r0
        rd_out[k] = HH.extract_river_dist_2ch(g30)

    tmp_ph = d / "phys_res.tmp.npy"
    tmp_rd = d / "riv_dist.tmp.npy"
    np.save(tmp_ph, ph_out)
    np.save(tmp_rd, rd_out)
    tmp_ph.replace(ph_p)
    tmp_rd.replace(rd_p)
    return {"shard": d.name, "windows": N, "status": "computed", "sec": round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--packs", required=True, help="Glob pattern matching lv30-* shard directories")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--force", action="store_true", help="Recompute caches even if phys_res.npy and riv_dist.npy already exist")
    a = ap.parse_args()

    dirs = sorted(
        str(Path(p)) for p in glob.glob(a.packs)
        if (Path(p) / "res0.npy").exists() and (Path(p) / "meta.json").exists() and HYG.is_clean_name(Path(p).name)
    )
    if not dirs:
        raise SystemExit(f"no clean lv30 shards matching {a.packs!r}")

    # Compile Numba JIT once before forking workers
    HH.warmup_jit()
    t0 = time.time()
    n_comp, n_skip, tot_w = 0, 0, 0
    fn = functools.partial(_process_shard, force=bool(a.force))
    if a.workers <= 1 or len(dirs) == 1:
        res = [fn(d) for d in dirs]
    else:
        with ProcessPoolExecutor(max_workers=int(a.workers)) as ex:
            res = list(ex.map(fn, dirs))
    for r in res:
        tot_w += r["windows"]
        if r["status"] == "computed":
            n_comp += 1
        else:
            n_skip += 1
    print(f"HYBRID_CACHE DONE | shards={len(dirs)} (computed={n_comp}, cached={n_skip}) | windows={tot_w} | {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
