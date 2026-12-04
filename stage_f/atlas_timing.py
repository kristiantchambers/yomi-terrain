"""Timing of the generator against the two budgets of rule R13 (docs/atlas_contract.md), and the order test.

    python stage_f/atlas_timing.py budgets [--out build/atlas/timing.json]   # world build, and block times per level
    python stage_f/atlas_timing.py order   [--out build/atlas/order.json]    # one block from cold against the same
                                                                             # block drawn after its neighbours

World build: the time from the first import to a world that can answer a request, then the time to read the whole
world at 240 m cells. Block times: one 256 x 256 block per level at nine fixed places (a 3 x 3 lattice of 38.4 km
through the world, written here and not chosen by result), first with every tile cache emptied ("cold": all parents
are drawn too), then the block next to it on the east ("warm": some parents are already there). Each is run for the
default path and for the 2A path (as_trained_inputs). Nothing here grades ground; it reads a clock.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "6")

T_START = time.perf_counter()

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

WORLD_M = 153_600.0
BLOCK = 256
LEVELS_M = (30.0, 7.5, 1.875, 0.46875)
LATTICE_M = (38_400.0, 76_800.0, 115_200.0)
PIN_2A = (104_600.0, 127_000.0)


def build_world(as_trained: bool):
    from stage_f.unified_world import UnifiedWorld
    return UnifiedWorld.from_preset("yomi_prime", size=160, seed=42, mode_30m="unified_ane", g2_mode="ane",
                                    as_trained_inputs=as_trained)


def clear(uw) -> None:
    st = uw.streamer
    for name in ("cache_240", "cache_30_raw", "cache_30", "cache_75_raw", "cache_75", "cache_walk2", "cache_walk05"):
        getattr(st, name).clear()


def block_origin(scale: float, cx: float, cy: float) -> tuple[float, float]:
    half = 0.5 * BLOCK * scale
    return (np.floor((cx - half) / scale) * scale, np.floor((cy - half) / scale) * scale)


def time_blocks(uw) -> dict:
    out = {}
    for scale in LEVELS_M:
        cold, warm, land = [], [], []
        for cy in LATTICE_M:
            for cx in LATTICE_M:
                x0, y0 = block_origin(scale, cx, cy)
                clear(uw)
                t = time.perf_counter()
                h = uw.query_height(scale, x0, y0, BLOCK, BLOCK)
                cold.append(time.perf_counter() - t)
                t = time.perf_counter()
                uw.query_height(scale, x0 + BLOCK * scale, y0, BLOCK, BLOCK)
                warm.append(time.perf_counter() - t)
                land.append(bool(float(np.mean(h)) > 0.0))
        out[f"{scale:g}"] = {
            "cold_s": [round(v, 3) for v in cold], "warm_s": [round(v, 3) for v in warm], "above_sea": land,
            "cold_median_s": round(float(np.median(cold)), 3), "cold_max_s": round(float(np.max(cold)), 3),
            "warm_median_s": round(float(np.median(warm)), 3), "warm_max_s": round(float(np.max(warm)), 3),
        }
    return out


def budgets(out_path: Path) -> dict:
    res = {"threads": int(os.environ["OMP_NUM_THREADS"]), "block_cells": BLOCK}
    t = time.perf_counter()
    uw = build_world(True)
    res["build_s"] = round(time.perf_counter() - T_START, 2)
    res["build_s_without_imports"] = round(time.perf_counter() - t, 2)
    t = time.perf_counter()
    whole = uw.query_height(240.0, 0.0, 0.0, int(WORLD_M / 240), int(WORLD_M / 240))
    res["whole_world_240m_read_s"] = round(time.perf_counter() - t, 2)
    res["whole_world_240m_shape"] = list(whole.shape)
    res["world_build_total_s"] = round(res["build_s"] + res["whole_world_240m_read_s"], 2)
    res["blocks_2a_path"] = time_blocks(uw)
    uw.close()
    uw = build_world(False)
    res["blocks_default_path"] = time_blocks(uw)
    uw.close()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=1))
    print(f"world build {res['build_s']} s (imports included), whole world at 240 m {res['whole_world_240m_read_s']} s")
    for path in ("blocks_2a_path", "blocks_default_path"):
        print(f"\n{path}\n| cell (m) | cold median (s) | cold max (s) | warm median (s) | warm max (s) | places above sea |")
        print("|---:|---:|---:|---:|---:|---:|")
        for k, v in res[path].items():
            print(f"| {k} | {v['cold_median_s']} | {v['cold_max_s']} | {v['warm_median_s']} | {v['warm_max_s']} | "
                  f"{sum(v['above_sea'])} of {len(v['above_sea'])} |")
    return res


def order(out_path: Path) -> dict:
    """The same block, drawn first and drawn last. Any difference means the ground depends on what was asked before."""
    uw = build_world(True)
    res = {}
    for scale in LEVELS_M:
        x0, y0 = block_origin(scale, *PIN_2A)
        step = BLOCK * scale
        clear(uw)
        first = np.array(uw.query_height(scale, x0, y0, BLOCK, BLOCK), dtype=np.float64)
        clear(uw)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dx or dy:
                    uw.query_height(scale, x0 + dx * step, y0 + dy * step, BLOCK, BLOCK)
        last = np.array(uw.query_height(scale, x0, y0, BLOCK, BLOCK), dtype=np.float64)
        clear(uw)
        big = np.array(uw.query_height(scale, x0 - step, y0 - step, 3 * BLOCK, 3 * BLOCK), dtype=np.float64)
        inside = big[BLOCK:2 * BLOCK, BLOCK:2 * BLOCK]
        res[f"{scale:g}"] = {
            "max_abs_diff_first_vs_after_neighbours_m": float(np.abs(first - last).max()),
            "max_abs_diff_first_vs_inside_3x3_request_m": float(np.abs(first - inside).max()),
            "relief_m": float(first.max() - first.min()),
        }
    uw.close()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=1))
    print("| cell (m) | first vs after neighbours (m) | first vs inside a 3 x 3 request (m) | relief of the block (m) |")
    print("|---:|---:|---:|---:|")
    for k, v in res.items():
        print(f"| {k} | {v['max_abs_diff_first_vs_after_neighbours_m']:.3g} | "
              f"{v['max_abs_diff_first_vs_inside_3x3_request_m']:.3g} | {v['relief_m']:.1f} |")
    return res


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["budgets", "order"])
    ap.add_argument("--out")
    args = ap.parse_args()
    out = Path(args.out) if args.out else ROOT / "build" / "atlas" / f"{'timing' if args.what == 'budgets' else 'order'}.json"
    (budgets if args.what == "budgets" else order)(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
