"""Canonical tests of the whole-world river pass (docs/atlas_contract.md, step 1.5).

T0 is here: the river solver under uniform uplift against the steady slope S = U / (K A^m). Tests T1 to T3 are
added at step 1.5. Nothing here grades a landscape of the world; it tests a solver on a known case.

Usage:
    python stage_f/atlas_canonical.py t0 [--out-dir build/atlas/m1/t15]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from physics.engine import SPLConfig, run_stream_power_uplift  # noqa: E402


def run_t0(out_dir: Path) -> dict:
    """T0: the river solver under uniform uplift against S = U / (K A^m)."""
    n, dx, U, K, m_exp, dt = 192, 100.0, 1.0e-3, 2.6e-5, 0.5, 2500.0
    # numeric: test fixture, a nearly level start with noise so that a drainage net can form; not production ground
    rng = np.random.default_rng(3)
    z = rng.random((n, n))
    z[0], z[-1], z[:, 0], z[:, -1] = 0.0, 0.0, 0.0, 0.0
    cfg = SPLConfig(steps=400, dt_yr=dt, k_erode=K, m_area=m_exp, uplift_rate=U, sea_level=float("nan"),
                    talus_substeps=0, uplift_fade_border=False)
    history = []
    for chunk in range(40):
        out = run_stream_power_uplift(z, dx, cfg)
        change = float(np.abs(out["h_bed"] - z).max())
        z = out["h_bed"]
        history.append(change)
        if change < 1.0e-6:
            break
    steady_chunks = len(history)
    before = z.copy()
    out = run_stream_power_uplift(z, dx, cfg)
    z, area = out["h_bed"], out["area_m2"]
    inner = np.zeros((n, n), bool)
    inner[1:-1, 1:-1] = True
    uplifted = U * dt * cfg.steps * inner.sum() * dx * dx
    stored = float((z - before).sum() * dx * dx)
    best = np.zeros((n, n))
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr or dc:
                nb = np.roll(np.roll(z, -dr, 0), -dc, 1)
                best = np.maximum(best, (z - nb) / (dx * math.hypot(dr, dc)))
    ratio = (best * K * area ** m_exp / U)[inner]
    res = {
        "grid": [n, n], "cell_m": dx, "U_m_yr": U, "K": K, "m": m_exp, "dt_yr": dt,
        "model_years_to_steady": steady_chunks * cfg.steps * dt, "last_chunk_max_change_m": history[-1],
        # numeric: summary of the measured ratio, a measurement
        "ratio_median": float(np.median(ratio)),
        "share_within_5pct": float((np.abs(ratio - 1.0) <= 0.05).mean()),
        "ratio_p05_p95": [float(np.percentile(ratio, 5)), float(np.percentile(ratio, 95))],
        "uplifted_m3": uplifted, "stored_change_m3": stored, "budget": stored / uplifted,
        "relief_m": float(z.max()),
    }
    np.savez_compressed(out_dir / "t0.npz", surface=z, area=area, ratio=ratio)
    (out_dir / "t0.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    return res


# ---------------------------------------------------------------------------------------------------------------


def figure_t0(out_dir: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from stage_f.atlas_sheet import save_jpeg
    from stage_f.yomi_prime_map import hillshade_nw315

    res = json.loads((out_dir / "t0.json").read_text())
    d = np.load(out_dir / "t0.npz")
    z, area = d["surface"], d["area"]
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(11, 5.4), dpi=150)
    fig.patch.set_facecolor("#121418")
    a0.imshow(hillshade_nw315(z, dx=res["cell_m"]), cmap="gray", vmin=0, vmax=1, origin="lower",
              interpolation="nearest")
    a0.set_title("T0: steady surface under uniform uplift, 192 x 192 cells of 100 m", color="#e6e9ef", fontsize=9)
    a0.tick_params(colors="#aab", labelsize=7)
    best = np.zeros(z.shape)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr or dc:
                best = np.maximum(best, (z - np.roll(np.roll(z, -dr, 0), -dc, 1)) / (res["cell_m"] * math.hypot(dr, dc)))
    a1.set_facecolor("#191c22")
    a1.loglog(area[1:-1, 1:-1].ravel(), best[1:-1, 1:-1].ravel(), ".", ms=1.5, color="#c9d1d9", label="cells")
    aa = np.array([area[1:-1, 1:-1].min(), area.max()])
    a1.loglog(aa, res["U_m_yr"] / (res["K"] * aa ** res["m"]), color="#ff7b72", lw=1.0, label="U / (K A^m)")
    a1.set_xlabel("upstream area (m2)", color="#aab", fontsize=8)
    a1.set_ylabel("slope to the receiver", color="#aab", fontsize=8)
    a1.tick_params(colors="#aab", labelsize=7)
    a1.legend(fontsize=7, facecolor="#191c22", edgecolor="#333", labelcolor="#ccd")
    fig.tight_layout()
    png = out_dir / "t0.png"
    fig.savefig(png, facecolor=fig.get_facecolor())
    plt.close(fig)
    return save_jpeg(png)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["t0"])
    ap.add_argument("--out-dir", default=str(ROOT / "build" / "atlas" / "m1" / "t15"))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    run_t0(out_dir)
    figure_t0(out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
