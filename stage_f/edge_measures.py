#!/usr/bin/env python3
"""AT151 (30 Oct): how crisply a drawn ground keeps its breaks, against the real, on look_bench --save-arrays windows.
The models restore the real's amount of relief (total_bands.py) but spread it as even texture where the real keeps it in
sharp coherent lines with smooth ground between (`docs/evidence/2026-10-30-cop30-pairs/cliff-hillshades-*.jpg`). Per
window: the share of ground over 45 degrees, and the curvature's concentration (the share of the Laplacian's absolute
sum carried by the window's sharpest 5 % of cells: high where breaks are peaked, low where they are spread) and the breaks'
lines (of the sharpest 10 % of cells, the share in connected runs of 30 cells or more, 8-connected: a chute, a rim, a
ledge, where texture is short scattered bits); each as the drawn over the real, the medians over all windows and over the steep ones (the real over 45 degrees on 10 % or more).

    python3 runtime/tdrt/tools/train/edge_measures.py build/c7/lookbench/arrays-0148b-master-2m build/c7/lookbench/arrays-86000-g3 ...
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage


def measures(h, dx):
    gy, gx = np.gradient(h, dx)
    steep = float((np.degrees(np.arctan(np.hypot(gx, gy))) > 45).mean())
    lap = np.abs(h[2:, 1:-1] + h[:-2, 1:-1] + h[1:-1, 2:] + h[1:-1, :-2] - 4 * h[1:-1, 1:-1]) / dx ** 2
    flat = np.sort(lap.ravel())[::-1]
    conc = float(flat[:max(1, len(flat) // 20)].sum() / max(flat.sum(), 1e-12))
    mask = lap >= np.percentile(lap, 90)
    lab, n = ndimage.label(mask, structure=np.ones((3, 3), bool))
    sizes = np.bincount(lab.ravel())[1:] if n else np.array([0])
    lines = float(sizes[sizes >= 30].sum() / max(mask.sum(), 1))
    return steep, conc, lines


def main():
    out = {}
    for d in map(Path, sys.argv[1:]):
        z = np.load(d / "7.5m.npz")
        dx = float(z["dx"])
        real = [measures(w.astype(np.float64), dx) for w in z["real"]]
        drawn = [measures(w.astype(np.float64), dx) for w in z["drawn"]]
        steep_sel = np.array([r[0] >= 0.10 for r in real])
        rec = {}
        for name, sel in (("all", np.ones(len(real), bool)), ("steep", steep_sel)):
            idx = np.flatnonzero(sel)
            rs = np.array([drawn[i][0] / real[i][0] for i in idx if real[i][0] >= 0.01])
            rc = np.array([drawn[i][1] / real[i][1] for i in idx])
            rl = np.array([drawn[i][2] / real[i][2] for i in idx if real[i][2] > 1e-6])
            rec[name] = {"windows": int(len(idx)), "over_45": round(float(np.median(rs)), 3),
                         "edge_concentration": round(float(np.median(rc)), 3),
                         "real_concentration": round(float(np.median([real[i][1] for i in idx])), 3),
                         "lines": round(float(np.median(rl)), 3),
                         "real_lines": round(float(np.median([real[i][2] for i in idx])), 3)}
        out[d.name] = rec
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
