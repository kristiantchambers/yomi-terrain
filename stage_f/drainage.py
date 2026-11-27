#!/usr/bin/env python3
"""AT47 (13 Oct; the owner: "What about the foliage and water model? Can't we make those better?"): where the water runs,
from a place's own 30 m heights, as inputs for the cover model. AT33's canopy height knew each place's mean but little
inside it, and AT34's seasonal water was not there to learn from the heights and the climate alone (F1 0.07 even on its
training places): tree height and wet ground follow the valleys, the streams and the floodplains. Over the whole place
(a window cannot see the water coming from upstream): the depressions filled (priority flood, Barnes et al. 2014), each
cell drained to its steepest neighbour (D8), the area upstream accumulated, then four planes:

    log10 of the area upstream (km2), the wetness index ln(a / tan slope), the distance to the nearest stream (km; a stream
    drains 1 km2 or more), and the height above the stream the cell drains to (m; HAND: low on floodplains).

Cached beside the place's surface files as {place}_dr.npz (float16).

    python3 runtime/tdrt/tools/train/drainage.py --all [--workers 4]       (every place with 30 m heights)
"""
import argparse, heapq, sys, time
from pathlib import Path
import numpy as np
try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        if args and callable(args[0]) and len(args) == 1 and not kwargs:
            return args[0]
        return lambda f: f
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
DX = 30.0
STREAM_KM2 = 1.0
NAMES = ("log_area_km2", "wetness", "stream_km", "hand_m")


@njit(cache=True)
def _fill(h):
    """Priority flood with a small rise (every cell then drains): the filled heights."""
    n0, n1 = h.shape
    out = h.copy(); seen = np.zeros(h.shape, np.bool_)
    q = [(np.float64(0.0), np.int64(0))]; q.pop()
    for i in range(n0):
        for j in range(n1):
            if i == 0 or j == 0 or i == n0 - 1 or j == n1 - 1:
                seen[i, j] = True; heapq.heappush(q, (out[i, j], np.int64(i * n1 + j)))
    while len(q):
        z, k = heapq.heappop(q)
        i, j = k // n1, k % n1
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                a, b = i + di, j + dj
                if (di == 0 and dj == 0) or a < 0 or b < 0 or a >= n0 or b >= n1 or seen[a, b]:
                    continue
                seen[a, b] = True
                if out[a, b] <= z:
                    out[a, b] = z + 1e-4
                heapq.heappush(q, (out[a, b], np.int64(a * n1 + b)))
    return out


@njit(cache=True)
def _route(f, order):
    """D8 receivers on the filled heights and the cells upstream of each (itself included); order: cells by height, high first."""
    n0, n1 = f.shape
    recv = np.full(n0 * n1, -1, np.int64); acc = np.ones(n0 * n1)
    for k in range(n0 * n1):
        i, j = k // n1, k % n1
        best, bk = 0.0, -1
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                a, b = i + di, j + dj
                if (di == 0 and dj == 0) or a < 0 or b < 0 or a >= n0 or b >= n1:
                    continue
                s = (f[i, j] - f[a, b]) / (1.4142135 if di != 0 and dj != 0 else 1.0)
                if s > best:
                    best, bk = s, a * n1 + b
        recv[k] = bk
    for t in range(order.size):
        k = order[t]
        if recv[k] >= 0:
            acc[recv[k]] += acc[k]
    return recv, acc


@njit(cache=True)
def _hand(h, recv, stream, order_up):
    """The height above the stream cell each cell drains to (receivers first: order_up is low to high)."""
    n = h.size; base = np.empty(n)
    for t in range(n):
        k = order_up[t]
        if stream[k] or recv[k] < 0:
            base[k] = h[k]
        else:
            base[k] = base[recv[k]]
    return h - base


def planes(h, dx=DX):
    """(4, n, n) float32 planes (NAMES) of a place's heights (m)."""
    h = np.asarray(h, np.float64)
    f = _fill(h)
    order = np.argsort(-f, axis=None, kind="stable")
    recv, acc = _route(f, order)
    area = acc.reshape(h.shape) * dx * dx / 1e6
    gy, gx = np.gradient(h, dx)
    tanb = np.maximum(np.hypot(gx, gy), 1e-3)
    wet = np.log(acc.reshape(h.shape) * dx / tanb)
    stream = area >= STREAM_KM2
    dist = ndimage.distance_transform_edt(~stream) * dx / 1000.0
    hand = _hand(h.ravel(), recv, stream.ravel(), order[::-1].copy()).reshape(h.shape)
    return np.stack([np.log10(area + 1e-3), wet, np.minimum(dist, 20.0), np.clip(hand, -50.0, 3000.0)]).astype(np.float32)


def place_h30(p):
    """A place's 30 m heights from landform-data ({stem}.npz's {stem}_h30.npy, or the quantized _h30q.npz)."""
    f30, q30 = p.with_name(f"{p.stem}_h30.npy"), p.with_name(f"{p.stem}_h30q.npz")
    if f30.exists():
        return np.load(f30)
    z = np.load(q30)
    return z["q"].astype(np.float32) * float(z["step"]) + float(z["base"])


def run_one(args):
    p, out = args
    if out.exists():
        return str(out), 0.0
    t = time.time()
    pl = planes(place_h30(p))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, planes=pl.astype(np.float16), names=np.array(NAMES), stream_km2=STREAM_KM2)
    return str(out), time.time() - t


def main(argv):
    import train_landform30 as L
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--family", default=None)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    surf = L.W.TRAIN / "surface-data"
    jobs = []
    for d in sorted(L.DATA.iterdir()):
        if not d.is_dir() or (a.family and d.name != a.family.replace(" ", "_")):
            continue
        for p in sorted(d.glob("*.npz")):
            if p.stem.endswith(("_h30q",)) or "_" in p.stem and not p.stem.split("_")[0].isdigit() and not p.stem.startswith("p"):
                continue
            if not (p.with_name(f"{p.stem}_h30.npy").exists() or p.with_name(f"{p.stem}_h30q.npz").exists()):
                continue
            jobs.append((p, surf / d.name / f"{p.stem}_dr.npz"))
    planes(np.random.default_rng(0).normal(size=(64, 64)).cumsum(0))   # (compile once before the workers fork)
    from multiprocessing import Pool
    t0 = time.time()
    with Pool(a.workers) as pool:
        for k, (o, s) in enumerate(pool.imap_unordered(run_one, jobs), 1):
            if k % 25 == 0 or k == len(jobs):
                print(f"{k}/{len(jobs)} {time.time() - t0:.0f} s (last {s:.1f} s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
