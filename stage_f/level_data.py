#!/usr/bin/env python3
"""The 7.5 m level's training packs for the master plan (docs/systems/terrain-model.md step 5), in place of
fix75_data.py's. From every lidar tile of wall-data and its Copernicus pair (cop30_pairs.py --register): windows of 256
cells (1.92 km), --land of them drawn as the land is (uniformly over the tile) and up to --rough of its roughest others.
fix75_data.py took each tile's steepest three and a flat one one time in four, a tenth of the ground held, and the model
taught on them draws too much on smooth ground (docs/evidence/2026-11-18-model-ceiling, the teacher's test). Here smooth
ground is taught in its real share and cliffs are still seen often; the trainer sets the mix (each window's kind).

A window holds what a wall cell has in the game and the truth:
  res      the lidar less Copernicus brought to 7.5 m by the levels' cubic B-spline (up30), float16, 256 x 256
  cop30    Copernicus at 30 m over the window and 16 cells about it (the wall cell's margin), uint16 at 0.125 m over its
           cop_base, 96 x 96; the trainer brings it to 7.5 m itself
  area30   log10 of the area upstream in m2 on the tile's Copernicus (the depressions filled, D8), float16, 96 x 96
  and its tile's family, climate (WorldClim at the tile's centre) and place, its kind (0 as the land is, 1 picked rough)
  and its own measures (the relief under 30 m, the slope's 90th percentile, the share over 45 degrees).
What the model is told of the truth (how rough the place is, where it is steep by height) the trainer derives from res.

Left out: a tile without a pair; a window over 2 % void; a tile within 8 km of the exam's squares (held_out_ground.json,
level "exam"); and, unless --stereo, the Arctic's and Antarctica's tiles (abroad_wall's arcr and antr: ArcticDEM and
REMA are satellite stereo models, not lidar; they were 30 % of what fix75's first run saw:
docs/evidence/2026-11-18-model-ceiling). With --stereo they are packed and marked (sensor 1), for a trainer to tell the
model which it is learning from. The held-out tiles (wall-held) are packed apart (held). Each tile's grain (the share of level steps on
sloping ground: a coarser survey served fine) is in the summary, and --max-grain drops the tiles over it.

Out: OUT/lv75-<tag>-<k>/ (res.npy, cop30.npy, area30.npy and meta.json: arrays a trainer memory-maps), --shard windows
each, and OUT/summary-<tag>.json; the tag is p<part> unless --tag names it (level_pack_vm.py: a store's shard).

    python runtime/tdrt/tools/train/level_data.py --cop30 build/td-train/cop30 --out build/td-train/lv75 [--part 0/4]
    python runtime/tdrt/tools/train/level_data.py --selftest       # one made-up tile through the whole path
"""
import argparse
import json
import re
import sys
import zlib
from pathlib import Path

import numpy as np
from scipy import ndimage

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(HERE))

WIN, MARGIN, DX = 256, 16, 7.5
SIDE30 = WIN // 4 + 2 * MARGIN
STEREO = re.compile(r"^a7-.+-(arcr|antr)\d*-\d+$")       # abroad_wall's ArcticDEM and REMA tiles


def up30(c30, n, first=0.0):
    """The 30 m cells at the centres of n x n 7.5 m cells from `first` cells in: the levels' cubic B-spline, mirrored."""
    coef = ndimage.spline_filter(np.asarray(c30, np.float64), order=3, mode="grid-mirror")
    u = first + (np.arange(n) + 0.5) * DX / 30.0 - 0.5
    yy, xx = np.meshgrid(u, u, indexing="ij")
    return ndimage.map_coordinates(coef, [yy, xx], order=3, mode="grid-mirror", prefilter=False)


def area_m2(c30):
    """The area upstream of each 30 m cell (itself included), the depressions filled, D8 (drainage.py's routing)."""
    import drainage as D
    f = D._fill(np.asarray(c30, np.float64))
    _, acc = D._route(f, np.argsort(-f, axis=None, kind="stable"))
    return acc.reshape(c30.shape) * 900.0


def grain(h):
    """abroad_lidar.flat_steps at 7.5 m: the share of level one-cell steps where the ground slopes 3 degrees or more."""
    shares = []
    for g in (h, h.T):
        step, wide = g[:, 2:-1] - g[:, 1:-2], (g[:, 3:] - g[:, :-3]) / (3 * DX)
        on = np.isfinite(step) & np.isfinite(wide) & (np.abs(wide) > 0.05)
        if on.sum() > 1000:
            shares.append(float((np.abs(step[on]) < 0.01).mean()))
    return max(shares) if shares else 0.0


def tile_windows(tile, pair, land, rough, rough_min, rng):
    """One tile's windows: [{res, cop30, cop_base, area30, kind, stats, at}], and the tile's own record."""
    z = np.load(tile, allow_pickle=True)
    q = z["q"].astype(np.float64)
    h = np.where(q < 0, np.nan, q * float(z["step"]) + float(z["base"]))
    c30 = np.load(pair)["c30"].astype(np.float64)
    m = min(c30.shape[0], h.shape[0] // 4, c30.shape[1], h.shape[1] // 4)
    rec = {"family": str(z["families"][0]) if "families" in z.files and len(z["families"]) else "", "cells30": int(m)}
    if m * 4 < WIN:
        return [], rec
    c30, h = c30[:m, :m], h[:m * 4, :m * 4]
    if not np.isfinite(c30).all():
        c30 = np.where(np.isfinite(c30), c30, np.nanmedian(c30))
    rec["grain"] = round(grain(h), 4)
    cop = up30(c30, m * 4)
    pad = lambda a: np.pad(a, MARGIN, mode="symmetric")       # (the tile's edge mirrored, as up30 mirrors it)
    cp, ap = pad(c30), pad(np.log10(area_m2(c30)))
    full = np.where(np.isfinite(h), h, cop)                    # (each measure once over the tile, then by window)
    hp = full - ndimage.gaussian_filter(full, 2.0)
    gy, gx = np.gradient(full, DX)
    sl = np.degrees(np.arctan(np.hypot(gx, gy)))

    def boxes(a):
        c = np.pad(a, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
        return lambda i, j: (c[i + WIN, j + WIN] - c[i, j + WIN] - c[i + WIN, j] + c[i, j]) / (WIN * WIN)
    b1, b2, bv, b45 = boxes(hp), boxes(hp * hp), boxes(np.isnan(h).astype(np.float64)), boxes((sl > 45).astype(np.float64))
    cands = []
    for i in range(0, m * 4 - WIN + 1, WIN // 2):
        for j in range(0, m * 4 - WIN + 1, WIN // 2):
            if bv(i, j) > 0.02:
                continue
            fine = float(np.sqrt(max(b2(i, j) - b1(i, j) ** 2, 0.0)))
            cands.append((fine, i, j, float(np.percentile(sl[i:i + WIN:4, j:j + WIN:4], 90)), float(b45(i, j))))
    if not cands:
        return [], rec
    order = rng.permutation(len(cands))
    picked = [(0, cands[k]) for k in order[:land]]
    rest = sorted((cands[k] for k in order[land:]), reverse=True)
    picked += [(1, c) for c in rest[:rough] if c[0] >= rough_min]
    out = []
    for kind, (fine, i, j, p90, s45) in picked:
        r = h[i:i + WIN, j:j + WIN]
        c = cop[i:i + WIN, j:j + WIN]
        i30, j30 = i // 4, j // 4
        c96 = cp[i30:i30 + SIDE30, j30:j30 + SIDE30]
        base = float(np.floor(c96.min()))
        out.append({"res": (np.where(np.isfinite(r), r, c) - c).astype(np.float16), "cop_base": base,
                    "cop30": np.clip(np.round((c96 - base) / 0.125), 0, 65535).astype(np.uint16),
                    "area30": ap[i30:i30 + SIDE30, j30:j30 + SIDE30].astype(np.float16), "kind": kind, "stats": [fine, p90, s45], "at": [i, j]})
    return out, rec


def write_pack(items, path):
    path.mkdir(parents=True, exist_ok=True)
    for k in ("res", "cop30", "area30"):
        np.save(path / f"{k}.npy", np.stack([it[k] for it in items]))
    keys = ("name", "family", "kind", "sensor", "stats", "at", "cop_base", "climate", "lonlat", "held")
    (path / "meta.json").write_text(json.dumps({"win": WIN, "margin30": MARGIN, "dx": DX, "cop_step": 0.125, "count": len(items),
                                                **{k: [it[k] for it in items] for k in keys}}) + "\n")


def build(a):
    import held_out_ground as HOG
    pi, pn = (int(v) for v in a.part.split("/"))
    tag = getattr(a, "tag", None) or f"p{pi}"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tiles = [(p, False) for p in sorted(Path(a.tiles).glob("*.npz"))] + [(p, True) for p in sorted(Path(a.held).glob("*.npz"))]
    tiles = [t for t in tiles if zlib.crc32(t[0].name.encode()) % pn == pi][:a.limit or None]
    try:
        import climate_data as CD
        CD.grids()
    except Exception as e:      # (no WorldClim here: the windows carry no climate, and the summary says so)
        CD = None
        print(json.dumps({"climate": "none", "why": str(e)[:120]}), flush=True)
    try:
        from fetch_wall_data import centre_of
    except Exception:
        centre_of = None
    buf, k = [], 0
    s = {"part": a.part, "tiles": 0, "no_pair": 0, "near_exam": 0, "grainy": 0, "unread": 0, "stereo_left_out": 0, "windows": 0, "by_kind": [0, 0], "by_family": {},
         "by_source": {}, "grain": {}, "packs": 0, "climate": CD is not None}
    for p, held in tiles:
        stereo = bool(STEREO.match(p.stem))
        if stereo and not a.stereo:
            s["stereo_left_out"] += 1
            continue
        pair = Path(a.cop30) / p.name
        if not pair.exists():
            s["no_pair"] += 1
            continue
        lonlat = None
        try:
            lonlat = [float(v) for v in centre_of(p)] if centre_of else None
        except Exception:
            pass
        if lonlat and not held and HOG.near(lonlat[0], lonlat[1], 5.0, gap=8.0, levels=("exam",)):
            s["near_exam"] += 1
            continue
        try:
            ws, rec = tile_windows(p, pair, a.land, a.rough, a.rough_min, np.random.default_rng(zlib.crc32(p.name.encode())))
        except Exception as e:   # (a tile that does not read: counted, skipped)
            s["unread"] += 1
            print(json.dumps({"skip": p.name, "why": str(e)[:120]}), flush=True)
            continue
        if "grain" in rec:
            s["grain"][p.stem] = rec["grain"]
            if a.max_grain is not None and rec["grain"] > a.max_grain:
                s["grainy"] += 1
                continue
        clim = [float(v) for v in CD.at(lonlat[1], lonlat[0])] if CD and lonlat else None
        source = re.sub(r"\d+$", "", p.stem.split("-")[-2]) if p.stem.startswith("a7-") else p.stem.split("-")[0]
        for w in ws:
            w.update(name=f"{p.stem}-{w['at'][0]}-{w['at'][1]}", family=rec["family"], climate=clim, lonlat=lonlat, held=held, sensor=int(stereo))
            s["by_kind"][w["kind"]] += 1
            s["by_family"][rec["family"]] = s["by_family"].get(rec["family"], 0) + 1
            s["by_source"][source] = s["by_source"].get(source, 0) + 1
        s["tiles"] += 1
        s["windows"] += len(ws)
        buf += ws
        while len(buf) >= a.shard:
            write_pack(buf[:a.shard], out / f"lv75-{tag}-{k:03d}")
            buf, k = buf[a.shard:], k + 1
            print(json.dumps({"pack": k, "tiles": s["tiles"], "windows": s["windows"]}), flush=True)
    if buf:
        write_pack(buf, out / f"lv75-{tag}-{k:03d}")
        k += 1
    s["packs"] = k
    g = np.array(list(s["grain"].values()) or [0.0])
    s["grain_p50_p90_p99_max"] = [round(float(v), 4) for v in (*np.percentile(g, [50, 90, 99]), g.max())]
    (out / f"summary-{tag}.json").write_text(json.dumps(s) + "\n")
    print(json.dumps({k2: v for k2, v in s.items() if k2 != "grain"}), flush=True)
    return s


def selftest():
    """A made-up tile (a tilted fractal ground and its 30 m means) through the whole path: the window's truth comes back
    from res and cop30 as the trainer will rebuild it, and the area plane grows down the tilt."""
    import tempfile
    rng = np.random.default_rng(7)
    n = 1332
    f = np.fft.rfft2(rng.standard_normal((n, n)))
    ky, kx = np.meshgrid(np.fft.fftfreq(n), np.fft.rfftfreq(n), indexing="ij")
    h = np.fft.irfft2(f / np.maximum(np.hypot(ky, kx), 1.0 / n) ** 1.6, s=(n, n))
    h = 400.0 * h / h.std() / 8 + np.linspace(0, 300, n)[:, None]
    c30 = ndimage.gaussian_filter(h, 6.0)[:n // 4 * 4, :n // 4 * 4].reshape(n // 4, 4, n // 4, 4).mean((1, 3))
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        for d in ("tiles", "held", "cop30"):
            (t / d).mkdir()
        base = float(np.floor(h.min()))
        np.savez_compressed(t / "tiles/w-canyon-test.npz", q=np.round((h - base) / 0.25).astype(np.int16), step=0.25, base=base, crs="EPSG:32612",
                            bounds=np.array([400000.0, 4000000.0, 409990.0, 4009990.0]), families=np.array(["canyon"]))
        np.savez_compressed(t / "cop30/w-canyon-test.npz", c30=c30.astype(np.float32))
        np.savez_compressed(t / "tiles/a7-fjords-arcr7-0.npz", q=np.round((h - base) / 0.25).astype(np.int16), step=0.25, base=base, crs="EPSG:32612",
                            bounds=np.array([400000.0, 4000000.0, 409990.0, 4009990.0]), families=np.array(["fjords"]))      # (a stereo tile: left out)
        a = argparse.Namespace(tiles=str(t / "tiles"), held=str(t / "held"), cop30=str(t / "cop30"), out=str(t / "out"), land=4, rough=4, rough_min=0.2, shard=2000, part="0/1",
                               limit=0, max_grain=None, stereo=False)
        s = build(a)
        assert s["tiles"] == 1 and s["windows"] == 8 and s["by_kind"] == [4, 4] and s["stereo_left_out"] == 1, s
        p = t / "out/lv75-p0-000"
        meta = json.loads((p / "meta.json").read_text())
        res, cop30, area = (np.load(p / f"{k}.npy", mmap_mode="r") for k in ("res", "cop30", "area30"))
        assert res.shape == (8, WIN, WIN) and cop30.shape == (8, SIDE30, SIDE30) and area.shape == cop30.shape
        hq = np.round((h - base) / 0.25) * 0.25 + base
        worst = 0.0
        for k in range(8):
            i, j = meta["at"][k]
            cop7 = up30(meta["cop_base"][k] + cop30[k].astype(np.float64) * 0.125, WIN, first=MARGIN)      # as the trainer rebuilds it
            worst = max(worst, float(np.abs(cop7 + res[k].astype(np.float64) - hq[i:i + WIN, j:j + WIN]).max()))
        assert worst < 0.25, worst          # (the cop30 plane's 0.125 m steps and float16)
        assert area.max() > area.min() + 1.5 and np.isfinite(area).all()
        print(json.dumps({"selftest": "ok", "truth_rebuilt_within_m": round(worst, 3), "log10_area": [round(float(area.min()), 2), round(float(area.max()), 2)],
                          "grain": s["grain"], "stats_first": meta["stats"][0]}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tiles", default=str(REPO / "build/td-train/wall-data"))
    ap.add_argument("--held", default=str(REPO / "build/td-train/wall-held"))
    ap.add_argument("--cop30", default=str(REPO / "build/td-train/cop30"))
    ap.add_argument("--out", default=str(REPO / "build/td-train/lv75"))
    ap.add_argument("--land", type=int, default=4, help="windows a tile drawn as the land is")
    ap.add_argument("--rough", type=int, default=4, help="at most this many of the tile's roughest other windows")
    ap.add_argument("--rough-min", type=float, default=1.0, help="a rough window's least relief under 30 m, m")
    ap.add_argument("--max-grain", type=float, default=None, help="drop a tile whose grain is over this (see the summary's grain first)")
    ap.add_argument("--stereo", action="store_true", help="pack the Arctic's and Antarctica's satellite stereo tiles too, marked sensor 1")
    ap.add_argument("--shard", type=int, default=2000)
    ap.add_argument("--part", default="0/1")
    ap.add_argument("--tag", default=None, help="the packs' and the summary's name in place of p<part>")
    ap.add_argument("--limit", type=int, default=0, help="only this many tiles (a trial)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    selftest() if a.selftest else build(a)


if __name__ == "__main__":
    main()
