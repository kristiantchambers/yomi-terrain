"""Alarm numbers for an atlas panel (docs/atlas_contract.md, rule R5 and appendix B).

An alarm is measured on a height field. It can show that a panel is not ready. It cannot show that it is.
The same function is run on the real 1 m tile and on a panel, over square windows of the same size.

Alarms:
    relief, median slope, share of area in five slope bands;
    cliff band (steeper than 60 degrees): line length per square km and height of its connected pieces;
    slope by height above the window's lowest point, in 15 m bins (the bin size of the cascade's beds statistic);
    height spectrum: RMS height in octave bands of wavelength.

Usage:
    python stage_f/atlas_alarms.py real2a                 # freeze the Dead Horse Point values at 1 m and 10 m
    python stage_f/atlas_alarms.py field heights.npy 0.94 # one square height field with its cell size in metres
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
REAL_2A_TIF = ROOT / "build/test_3dep_1m/dead_horse_point/USGS_1M_12_x60y426_UT_WestEast_B22.tif"
OUT_DIR = ROOT / "build/atlas/alarms"

WINDOW_M = 3840.0
SLOPE_BANDS = ((0, 10), (10, 25), (25, 40), (40, 60), (60, 91))
CLIFF_DEG = 60.0
STEEP_DEG = 50.0  # the threshold of the cascade's beds statistic
BIN_M = 15.0
OCTAVES_M = (2.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0, 256.0)


def slope_deg(h: np.ndarray, dx: float) -> np.ndarray:
    gy, gx = np.gradient(h.astype(np.float64), dx)
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def cliff_stats(h: np.ndarray, s: np.ndarray, dx: float) -> dict:
    band = s >= CLIFF_DEG
    area_km2 = h.size * dx * dx / 1e6
    # Half the perimeter of an elongated band is its length.
    edges = (band[:, 1:] != band[:, :-1]).sum() + (band[1:, :] != band[:-1, :]).sum()
    length_km = 0.5 * edges * dx / 1000.0
    lab, n = ndimage.label(band, structure=np.ones((3, 3), bool))
    heights = np.zeros(0)
    areas = np.zeros(0)
    if n:
        idx = np.arange(1, n + 1)
        zmax = ndimage.maximum(h, lab, idx)
        zmin = ndimage.minimum(h, lab, idx)
        cells = ndimage.sum(band, lab, idx)
        keep = cells * dx * dx >= 20.0
        heights = (zmax - zmin)[keep]
        areas = cells[keep]
    if heights.size:
        order = np.argsort(heights)
        cum = np.cumsum(areas[order]) / areas.sum()
        h50 = float(heights[order][np.searchsorted(cum, 0.5)])
        h90 = float(heights[order][min(np.searchsorted(cum, 0.9), heights.size - 1)])
    else:
        h50 = h90 = 0.0
    return {
        "cliff_line_km_per_km2": float(length_km / area_km2),
        "cliff_piece_height_m_area_median": h50,
        "cliff_piece_height_m_area_p90": h90,
    }


def height_profile(h: np.ndarray, s: np.ndarray) -> dict:
    z = h - h.min()
    k = np.floor(z / BIN_M).astype(int)
    n = int(k.max()) + 1
    cnt = np.bincount(k.ravel(), minlength=n).astype(np.float64)
    mean_slope = np.bincount(k.ravel(), weights=s.ravel(), minlength=n) / np.maximum(cnt, 1.0)
    steep = np.bincount(k.ravel(), weights=(s >= STEEP_DEG).ravel().astype(np.float64), minlength=n) / np.maximum(cnt, 1.0)
    ok = cnt >= 0.002 * h.size
    in_band = ok & (steep >= 0.15)
    runs = int(np.sum(in_band[1:] & ~in_band[:-1]) + (1 if in_band[0] else 0))
    return {
        "bin_m": BIN_M,
        "area_share": (cnt / h.size).round(4).tolist(),
        "mean_slope_deg": mean_slope.round(1).tolist(),
        "steep_share": steep.round(3).tolist(),
        "max_steep_share": float(steep[ok].max()) if ok.any() else 0.0,
        "separate_steep_height_bands": runs,
    }


def spectrum(h: np.ndarray, dx: float) -> dict:
    n = min(h.shape)
    z = h[:n, :n].astype(np.float64)
    yy, xx = np.mgrid[0:n, 0:n]
    a = np.c_[xx.ravel(), yy.ravel(), np.ones(n * n)]
    coef, *_ = np.linalg.lstsq(a[:: max(1, (n * n) // 200000)], z.ravel()[:: max(1, (n * n) // 200000)], rcond=None)
    z = z - (coef[0] * xx + coef[1] * yy + coef[2])
    w1 = np.hanning(n)  # numeric: taper so the window edge does not leak into the spectrum
    w = np.outer(w1, w1)
    f = np.fft.rfft2(z * w)
    p = (f.real ** 2 + f.imag ** 2)
    p[:, 1:-1] *= 2.0  # the half-plane transform holds each of these frequencies once instead of twice
    fy = np.fft.fftfreq(n, dx)[:, None]
    fx = np.fft.rfftfreq(n, dx)[None, :]
    fr = np.hypot(fx, fy)
    norm = float(n) ** 4 * float((w ** 2).mean())
    out = {}
    for lo, hi in zip(OCTAVES_M[:-1], OCTAVES_M[1:]):
        if lo < 2.0 * dx:
            out[f"{lo:g}-{hi:g} m"] = None
            continue
        sel = (fr > 1.0 / hi) & (fr <= 1.0 / lo)
        out[f"{lo:g}-{hi:g} m"] = float(np.sqrt(p[sel].sum() / norm))
    return out


def alarms(h: np.ndarray, dx: float) -> dict:
    """All alarm numbers for one height field with square cells of dx metres."""
    s = slope_deg(h, dx)
    trim = (slice(2, -2), slice(2, -2))
    st = s[trim]
    out = {
        "cell_m": dx,
        "side_m": float(min(h.shape) * dx),
        "relief_m": float(h.max() - h.min()),
        "median_slope_deg": float(np.median(st)),
    }
    for lo, hi in SLOPE_BANDS:
        name = f"area_pct_{lo}_{hi}" if hi < 91 else f"area_pct_over_{lo}"
        out[name] = float(100.0 * ((st >= lo) & (st < hi)).mean())
    out.update(cliff_stats(h, s, dx))
    out["by_height"] = height_profile(h, s)
    out["rms_height_m_by_wavelength"] = spectrum(h, dx)
    return out


def block_mean(h: np.ndarray, k: int) -> np.ndarray:
    n0, n1 = (h.shape[0] // k) * k, (h.shape[1] // k) * k
    return h[:n0, :n1].reshape(n0 // k, k, n1 // k, k).mean(axis=(1, 3))


def real_2a_windows() -> list[tuple[str, np.ndarray]]:
    """Four non-overlapping 3.84 km windows, a centred 2 x 2 grid on the Dead Horse Point 1 m tile."""
    import rasterio

    with rasterio.open(REAL_2A_TIF) as ds:
        h = ds.read(1).astype(np.float32)
        nodata = ds.nodata
        res = float(ds.res[0])
    if abs(res - 1.0) > 1e-6:
        raise SystemExit(f"expected a 1 m tile, got {res} m")
    n = int(WINDOW_M)
    oy = (h.shape[0] - 2 * n) // 2
    ox = (h.shape[1] - 2 * n) // 2
    out = []
    for j, ns in enumerate(("N", "S")):
        for i, ew in enumerate(("W", "E")):
            win = h[oy + j * n: oy + (j + 1) * n, ox + i * n: ox + (i + 1) * n]
            if nodata is not None and (win == nodata).any():
                raise SystemExit(f"window {ns}{ew} holds nodata cells")
            out.append((ns + ew, win))
    return out


SCALAR_KEYS = (
    "relief_m", "median_slope_deg", "area_pct_0_10", "area_pct_10_25", "area_pct_25_40", "area_pct_40_60",
    "area_pct_over_60", "cliff_line_km_per_km2", "cliff_piece_height_m_area_median", "cliff_piece_height_m_area_p90",
)


def table(rows: dict[str, dict]) -> str:
    names = list(rows)
    lines = ["| Alarm | " + " | ".join(names) + " | min to max |", "|---|" + "---:|" * (len(names) + 1)]

    def add(label, vals, fmt):
        present = [v for v in vals if v is not None]
        cells = [fmt.format(v) if v is not None else "n/a" for v in vals]
        band = f"{fmt.format(min(present))} to {fmt.format(max(present))}" if present else "n/a"
        lines.append(f"| {label} | " + " | ".join(cells) + f" | {band} |")

    for key in SCALAR_KEYS:
        add(key, [rows[n][key] for n in names], "{:.1f}")
    add("max_steep_share_in_a_15m_bin", [rows[n]["by_height"]["max_steep_share"] for n in names], "{:.2f}")
    add("separate_steep_height_bands", [rows[n]["by_height"]["separate_steep_height_bands"] for n in names], "{:.0f}")
    for band in rows[names[0]]["rms_height_m_by_wavelength"]:
        add(f"rms_height_m {band}", [rows[n]["rms_height_m_by_wavelength"][band] for n in names], "{:.3f}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("real2a")
    f = sub.add_parser("field")
    f.add_argument("npy")
    f.add_argument("dx", type=float)
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if args.cmd == "real2a":
        wins = real_2a_windows()
        at1 = {name: alarms(win, 1.0) for name, win in wins}
        at10 = {name: alarms(block_mean(win, 10), 10.0) for name, win in wins}
        (OUT_DIR / "real_2a.json").write_text(json.dumps({"1m": at1, "10m": at10}, indent=1))
        print("Dead Horse Point 1 m tile, four 3.84 km windows, 1 m cells\n")
        print(table(at1))
        print("\nSame windows averaged to 10 m cells\n")
        print(table(at10))
        return 0

    h = np.load(args.npy)
    res = {Path(args.npy).stem: alarms(h, args.dx)}
    (OUT_DIR / (Path(args.npy).stem + ".json")).write_text(json.dumps(res, indent=1))
    print(table(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
