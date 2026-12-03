"""Canonical tests of the cliff solver (docs/atlas_contract.md, step 1.3, tests T0 to T5).

The set-up is the standard run of Ward, Berlin & Anderson (2011): a clifftop plane at 500 m tilting back at 0.001,
a front face at 32 degrees down to base level, 50 m of caprock over shale, 400,000 years in steps of one year.
The pass criteria and the measures were written in build/atlas/run_log.md before the first run and are repeated in
the report this file writes. Nothing here grades a landscape of the world; it tests a solver on a known case.

Usage:
    python stage_f/atlas_canonical.py t0      [--out-dir build/atlas/m1/t13]
    python stage_f/atlas_canonical.py cliffs  [--out-dir ...] [--only NAME ...] [--years N]
    python stage_f/atlas_canonical.py report  [--out-dir ...]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from physics.cliff_retreat import RetreatParams, run_retreat  # noqa: E402
from physics.engine import ROCK_CLASSES, RockClass, SPLConfig, run_stream_power_uplift  # noqa: E402

THREADS = 6

# Ward et al. (2011), appendix "Initial condition" and "Stratigraphy".
YMAX_M = 2400.0
RIM_Y_M = 1000.0
TOE_Y_M = 200.0
TOP_M = 500.0
CAPROCK_M = 50.0
BACK_TILT = 0.001
FACE_DEG = 32.0
YEARS = 400_000
BORDER_CELLS = 5
NOISE_WINDOWS_M = (10.0, 20.0, 40.0, 80.0, 160.0, 200.0)   # "every horizontal scale between 20 cells and one cell"
NOISE_RMS_M = 0.1                                           # not in the paper (deviation D5)
# Table III with the debris weathering rate of run 1-d (Table IV), the paper's example of a steady cliff and plinth.
DEBRIS = RockClass("rockfall debris (rocktype 2), run 1-d", 1.0e-7, 0.005, 0.1, float("inf"))

# Measures, fixed in the run log before the first run.
STEEP_TAN = math.tan(math.radians(50.0))   # numeric: the "steep" angle of contract appendix B
CLIFF_MIN_DROP_M = 20.0
LOWER_BAND = (0.2, 0.8)
TURN = (7, 4)                               # the structure is turned by atan(4/7) = 29.74 degrees

CASES = {
    # name: (rule, cell m, width m, turned, control)
    "ward_10": ("slope_threshold", 10.0, 2000.0, False, False),
    "control_10": ("slope_threshold", 10.0, 2000.0, False, True),
    "ward_turned_10": ("slope_threshold", 10.0, 2000.0, True, False),
    "ward_w1000_5": ("slope_threshold", 5.0, 1000.0, False, False),
    "ward_w1000_10": ("slope_threshold", 10.0, 1000.0, False, False),
    "ward_w1000_20": ("slope_threshold", 20.0, 1000.0, False, False),
    "um_10": ("undermining", 10.0, 2000.0, False, False),
    "um_turned_10": ("undermining", 10.0, 2000.0, True, False),
    "um_w1000_5": ("undermining", 5.0, 1000.0, False, False),
    "um_w1000_10": ("undermining", 10.0, 1000.0, False, False),
    "um_w1000_20": ("undermining", 20.0, 1000.0, False, False),
}


# ---------------------------------------------------------------------------------------------------------------
# Set-up

def frame(dx: float, width_m: float, turned: bool) -> dict:
    """Grid and the frame of the structure. x' runs along the cliff line, y' from base level up-dip."""
    ny = int(round(YMAX_M / dx))
    if not turned:
        return {"dx": dx, "W": int(round(width_m / dx)), "H": ny, "shift": 0, "cos": 1.0, "sin": 0.0, "pad": 0,
                "n_tr": int(round(width_m / dx)), "ny": ny, "turn_deg": 0.0}
    a, b = TURN
    norm = math.hypot(a, b)
    n = int(round(width_m / dx / norm))
    W, shift, pad = a * n, b * n, 8
    H = int(math.ceil(ny * norm / a + (W - 1) * b / a)) + 2 * pad
    # numeric: the turn angle of the test structure
    return {"dx": dx, "W": W, "H": H, "shift": shift, "cos": a / norm, "sin": b / norm, "pad": pad,
            "n_tr": int(norm * n), "ny": ny, "turn_deg": math.degrees(math.atan2(b, a))}


def structure_y(fr: dict) -> np.ndarray:
    """y' of every cell centre, in metres."""
    r, c = np.mgrid[0:fr["H"], 0:fr["W"]]
    return (-(c + 0.5) * fr["sin"] + (r + 0.5 - fr["pad"]) * fr["cos"]) * fr["dx"]


def with_wrap(a: np.ndarray, fr: dict, margin: int) -> np.ndarray:
    """The array with `margin` columns of its periodic images on each side (rows shifted at the wrap)."""
    left = np.roll(a, -fr["shift"], axis=0)[:, -margin:]
    right = np.roll(a, fr["shift"], axis=0)[:, :margin]
    return np.hstack([left, a, right])


def initial_surface(fr: dict, seed: int) -> tuple[np.ndarray, np.ndarray]:
    from scipy.ndimage import uniform_filter
    yp = structure_y(fr)
    # numeric: test fixture, the paper's initial escarpment (a plane and a 32 degree face); not production ground
    face = (yp - TOE_Y_M) * math.tan(math.radians(FACE_DEG))
    prof = np.clip(np.minimum(face, TOP_M - BACK_TILT * (yp - RIM_Y_M)), 0.0, None)
    fixed = (yp < BORDER_CELLS * fr["dx"]) | (yp > YMAX_M - BORDER_CELLS * fr["dx"])
    # numeric: test fixture, the paper's filtered noise on the initial surface; not production ground
    rng = np.random.default_rng(seed)
    noise = np.zeros(yp.shape)
    for w_m in NOISE_WINDOWS_M:
        w = int(round(w_m / fr["dx"]))
        if w < 1:
            continue
        white = rng.standard_normal(yp.shape)
        m = w + 1
        f = uniform_filter(with_wrap(white, fr, m), size=w, mode="nearest")[:, m:-m] if w > 1 else white
        noise += f / f.std()
    noise *= NOISE_RMS_M / noise.std()
    return prof + np.where(fixed, 0.0, noise), fixed


def sample(a: np.ndarray, fr: dict, nearest: bool = False) -> np.ndarray:
    """The array along transects: row t is the transect at x' = t + 0.5 cells, column k is y' = k + 0.5 cells."""
    xp, yp = np.meshgrid(np.arange(fr["n_tr"]) + 0.5, np.arange(fr["ny"]) + 0.5, indexing="ij")
    cf = xp * fr["cos"] - yp * fr["sin"] - 0.5
    rf = xp * fr["sin"] + yp * fr["cos"] + fr["pad"] - 0.5

    def at(r, c):
        k = np.floor_divide(c, fr["W"])
        return a[np.clip(r - k * fr["shift"], 0, fr["H"] - 1), c - k * fr["W"]]

    if nearest:
        return at(np.rint(rf).astype(int), np.rint(cf).astype(int))
    c0, r0 = np.floor(cf + 1e-9).astype(int), np.floor(rf + 1e-9).astype(int)
    tx, ty = np.clip(cf - c0, 0.0, 1.0), np.clip(rf - r0, 0.0, 1.0)
    # numeric: bilinear reading of the height grid along a transect that is turned to the grid
    return ((1 - ty) * ((1 - tx) * at(r0, c0) + tx * at(r0, c0 + 1))
            + ty * ((1 - tx) * at(r0 + 1, c0) + tx * at(r0 + 1, c0 + 1)))


# ---------------------------------------------------------------------------------------------------------------
# Measures

def cliffs_on(z: np.ndarray, dx: float) -> list[tuple[int, int, float]]:
    """Runs of steps of 50 degrees or more with a drop of 20 m or more: (index of foot, index of top, drop)."""
    steep = np.diff(z) / dx >= STEEP_TAN
    out, k, n = [], 0, steep.size
    while k < n:
        if steep[k]:
            k0 = k
            while k < n and steep[k]:
                k += 1
            if z[k] - z[k0] >= CLIFF_MIN_DROP_M:
                out.append((k0, k, float(z[k] - z[k0])))
        else:
            k += 1
    return out


def horn(surface: np.ndarray, fr: dict) -> tuple[np.ndarray, np.ndarray]:
    """3 x 3 (Horn) slope and the direction of steepest descent in degrees, east = 0, north = 90."""
    e = np.pad(with_wrap(surface, fr, 1), ((1, 1), (0, 0)), mode="edge")
    gx = ((e[:-2, 2:] + 2 * e[1:-1, 2:] + e[2:, 2:]) - (e[:-2, :-2] + 2 * e[1:-1, :-2] + e[2:, :-2])) / (8 * fr["dx"])
    gy = ((e[2:, :-2] + 2 * e[2:, 1:-1] + e[2:, 2:]) - (e[:-2, :-2] + 2 * e[:-2, 1:-1] + e[:-2, 2:])) / (8 * fr["dx"])
    # numeric: slope and aspect of the height grid, a measurement
    return np.hypot(gx, gy), np.degrees(np.arctan2(-gy, -gx))


def measure(state: dict, fr: dict) -> dict:
    dx = fr["dx"]
    Z = sample(state["surface"], fr)
    cover = sample(state["regolith"] + state["debris"], fr, nearest=True)
    debris = sample(state["debris"], fr, nearest=True)
    counts, heights, rims, feet, angles = [], [], [], [], []
    low_n = low_any = low_cm = low_deb = 0
    for t in range(Z.shape[0]):
        found = cliffs_on(Z[t], dx)
        counts.append(len(found))
        if not found:
            continue
        k0, k1, drop = max(found, key=lambda c: c[2])
        heights.append(drop)
        rims.append((k1 + 0.5) * dx)
        zf = float(Z[t, k0])
        feet.append(zf)
        sel = np.zeros(Z.shape[1], bool)
        sel[:k0] = (Z[t, :k0] >= LOWER_BAND[0] * zf) & (Z[t, :k0] <= LOWER_BAND[1] * zf)
        if sel.sum() >= 3:
            y = (np.arange(Z.shape[1])[sel] + 0.5) * dx
            # numeric: least-squares line through the lower slope of a transect, a measurement
            angles.append(math.degrees(math.atan(np.polyfit(y, Z[t, sel], 1)[0])))
            low_n += int(sel.sum())
            low_any += int((cover[t, sel] > 0.0).sum())
            low_cm += int((cover[t, sel] >= 0.01).sum())
            low_deb += int((debris[t, sel] > 0.0).sum())
    counts = np.array(counts)
    slope, aspect = horn(state["surface"], fr)
    cliff_cells = (slope >= STEEP_TAN) & ~state["fixed"]
    # numeric: the direction of the structure's dip in grid coordinates, for the comb measure
    downdip = math.degrees(math.atan2(-fr["cos"], fr["sin"]))
    rel = (aspect[cliff_cells] - downdip + 180.0) % 360.0 - 180.0
    hist = np.histogram(rel, bins=np.arange(-180.0, 181.0, 1.0))[0]
    to_lattice = np.abs((aspect[cliff_cells] + 22.5) % 45.0 - 22.5)
    med = lambda v: float(np.median(v)) if len(v) else float("nan")  # numeric: median over transects, a measurement
    L = state["ledger_m3"]
    return {
        "transects": int(counts.size),
        "share_one_cliff": float((counts == 1).mean()), "share_no_cliff": float((counts == 0).mean()),
        "share_two_or_more": float((counts >= 2).mean()),
        "cliff_height_m": med(heights), "cliff_foot_m": med(feet), "rim_y_m": med(rims),
        "retreat_m": med(rims) - RIM_Y_M if rims else float("nan"),
        "lower_slope_deg": med(angles),
        "lower_cover_share": low_any / low_n if low_n else float("nan"),
        "lower_cover_1cm_share": low_cm / low_n if low_n else float("nan"),
        "lower_debris_share": low_deb / low_n if low_n else float("nan"),
        "cliff_cells": int(cliff_cells.sum()),
        "aspect_rel_hist_1deg": hist.tolist(),
        "share_near_lattice": float((to_lattice <= 10.0).mean()) if cliff_cells.any() else float("nan"),
        "budget_rock": (L["rock_removed"] - L["stored_regolith_and_debris"] - L["exported"]) / L["rock_removed"],
        "budget_volume": (L["fall_in_total_volume"] - L["exported"]) / L["exported"],
    }


# ---------------------------------------------------------------------------------------------------------------
# Runs

def run_case(name: str, out_dir: Path, years: int) -> dict:
    rule, dx, width, turned, control = CASES[name]
    fr = frame(dx, width, turned)
    z0, fixed = initial_surface(fr, seed=11)
    classes = [ROCK_CLASSES["slope"], ROCK_CLASSES["slope" if control else "cliff"]]
    snaps = tuple(s for s in (100_000, 200_000, 300_000) if s < years)
    t0 = time.time()
    state = run_retreat(z0, np.zeros(z0.shape), np.array([TOP_M - CAPROCK_M]), classes, [1.0e9, CAPROCK_M], DEBRIS,
                        fixed, dx, years, rule=rule, params=RetreatParams(), shift_rows=fr["shift"], seed=5,
                        snapshot_steps=snaps)
    state["fixed"] = fixed
    m = measure(state, fr)
    m.update({"name": name, "rule": rule, "cell_m": dx, "width_m": width, "turn_deg": fr["turn_deg"],
              "control": control, "years": years, "grid": [fr["H"], fr["W"]], "seconds": round(time.time() - t0, 1),
              "ledger_m3": state["ledger_m3"], "failures": state["failures"],
              "failures_cancelled": state["failures_cancelled"],
              "event_loop_overflows": state["event_loop_overflows"]})
    rims = []
    for s in state["snapshots"]:
        Z = sample(s, fr)
        r = [(max(c, key=lambda q: q[2])[1] + 0.5) * dx for c in (cliffs_on(Z[t], dx) for t in range(Z.shape[0])) if c]
        rims.append(float(np.median(r)) if r else float("nan"))  # numeric: median over transects, a measurement
    m["rim_y_m_at_100_200_300_kyr"] = rims
    np.savez_compressed(out_dir / f"{name}.npz", surface=state["surface"], bedrock=state["bedrock"],
                        debris=state["debris"], regolith=state["regolith"], area=state["area_m2"], initial=z0,
                        fixed=fixed)
    (out_dir / f"{name}.json").write_text(json.dumps(m, indent=1))
    print(f"{name}: {m['seconds']} s, one cliff {m['share_one_cliff']:.2f}, height {m['cliff_height_m']:.1f} m, "
          f"lower slope {m['lower_slope_deg']:.1f} deg, retreat {m['retreat_m']:.0f} m", flush=True)
    return m


def run_cliffs(out_dir: Path, only: list[str] | None, years: int) -> None:
    names = only or list(CASES)
    # Longest first, so the six threads finish close together.
    names.sort(key=lambda n: -frame(*CASES[n][1:4])["H"] * frame(*CASES[n][1:4])["W"])
    with ThreadPoolExecutor(max_workers=THREADS) as pool:
        list(pool.map(lambda n: run_case(n, out_dir, years), names))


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
# Report

LOWER_SLOPE_DEG = (34.0 * 0.85, 34.0 * 1.15)


def _load(out_dir: Path, name: str) -> tuple[dict, dict]:
    m = json.loads((out_dir / f"{name}.json").read_text())
    d = dict(np.load(out_dir / f"{name}.npz"))
    return m, d


def _spread(vals: list[float]) -> float:
    v = np.array(vals, float)
    return float((v.max() - v.min()) / v.mean()) if np.isfinite(v).all() else float("nan")


def comb_prediction(straight: dict, turn_deg: float) -> float:
    """Share of cliff cells that would lie within 10 degrees of a grid axis or diagonal if the unturned run's
    aspects, taken relative to the dip, were turned with the structure."""
    hist = np.array(straight["aspect_rel_hist_1deg"], float)
    rel = np.arange(-180.0, 180.0, 1.0) + 0.5
    aspect = rel + (-90.0 + turn_deg)
    near = np.abs((aspect + 22.5) % 45.0 - 22.5) <= 10.0
    return float(hist[near].sum() / hist.sum()) if hist.sum() else float("nan")


def judge(out_dir: Path) -> dict:
    """Pass or fail of T1 to T4 for each rule, against the criteria written in the run log before the runs."""
    res = {}
    control = _load(out_dir, "control_10")[0]
    for key, tag in (("slope_threshold", "ward"), ("undermining", "um")):
        t1 = _load(out_dir, f"{tag}_10")[0]
        turned = _load(out_dir, f"{tag}_turned_10")[0]
        r3 = [_load(out_dir, f"{tag}_w1000_{c}")[0] for c in (5, 10, 20)]
        checks = {
            "T1a one cliff on at least 90% of transects": (t1["share_one_cliff"], t1["share_one_cliff"] >= 0.90),
            "T1b median cliff height at least 25 m": (t1["cliff_height_m"], t1["cliff_height_m"] >= 25.0),
            "T1c lower slope 28.9 to 39.1 degrees": (
                t1["lower_slope_deg"], LOWER_SLOPE_DEG[0] <= t1["lower_slope_deg"] <= LOWER_SLOPE_DEG[1]),
            "T1d cover on more than half of the lower slope": (t1["lower_cover_share"], t1["lower_cover_share"] > 0.5),
            "T1e control: any cliff on fewer than 10% of transects": (
                1.0 - control["share_no_cliff"], 1.0 - control["share_no_cliff"] < 0.10),
            "T2 rock budget within 0.001": (t1["budget_rock"], abs(t1["budget_rock"]) <= 1.0e-3),
            "T2 volume budget within 0.001": (t1["budget_volume"], abs(t1["budget_volume"]) <= 1.0e-3),
            "T3 cliff height spread over 5, 10, 20 m at most 0.15": (
                _spread([r["cliff_height_m"] for r in r3]), _spread([r["cliff_height_m"] for r in r3]) <= 0.15),
            "T3 lower slope spread at most 0.15": (
                _spread([r["lower_slope_deg"] for r in r3]), _spread([r["lower_slope_deg"] for r in r3]) <= 0.15),
            "T3 one cliff on at least 90% of transects at each cell size": (
                min(r["share_one_cliff"] for r in r3), min(r["share_one_cliff"] for r in r3) >= 0.90),
            "T4 cliff height within 15% of the unturned run": (
                turned["cliff_height_m"] / t1["cliff_height_m"],
                abs(turned["cliff_height_m"] / t1["cliff_height_m"] - 1.0) <= 0.15),
            "T4 lower slope within 15% of the unturned run": (
                turned["lower_slope_deg"] / t1["lower_slope_deg"],
                abs(turned["lower_slope_deg"] / t1["lower_slope_deg"] - 1.0) <= 0.15),
            "T4 one cliff on at least 90% of transects": (turned["share_one_cliff"], turned["share_one_cliff"] >= 0.90),
            "T4 no comb: share near grid directions at most 10 points over prediction": (
                turned["share_near_lattice"] - comb_prediction(t1, turned["turn_deg"]),
                turned["share_near_lattice"] - comb_prediction(t1, turned["turn_deg"]) <= 0.10),
        }
        res[key] = {k: {"value": float(v), "pass": bool(ok)} for k, (v, ok) in checks.items()}
    (out_dir / "judgement.json").write_text(json.dumps(res, indent=1))
    return res


def figure(out_dir: Path, names: list[str], out_name: str, title: str) -> Path:
    """Up to four terrains: top-down hillshade (light from the north-west) above the transect profiles."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from stage_f.atlas_sheet import save_jpeg
    from stage_f.yomi_prime_map import hillshade_nw315

    assert len(names) <= 4
    fig, axes = plt.subplots(2, len(names), figsize=(4.6 * len(names), 9.4), dpi=150,
                             gridspec_kw={"height_ratios": [2.2, 1.0]}, squeeze=False)
    fig.patch.set_facecolor("#121418")
    for i, name in enumerate(names):
        m, d = _load(out_dir, name)
        fr = frame(m["cell_m"], m["width_m"], m["turn_deg"] != 0.0)
        ax = axes[0, i]
        shade = hillshade_nw315(d["surface"], dx=fr["dx"])
        ax.imshow(shade, cmap="gray", vmin=0, vmax=1, origin="lower", interpolation="nearest",
                  extent=(0, fr["W"] * fr["dx"], 0, fr["H"] * fr["dx"]))
        ax.set_title(f"{name}\n{m['cell_m']:g} m cells, {m['years'] // 1000} kyr, turned {m['turn_deg']:.1f} deg",
                     color="#e6e9ef", fontsize=9)
        ax.set_aspect("equal")
        ax.tick_params(colors="#aab", labelsize=7)
        Z = sample(d["surface"], fr)
        Z0 = sample(d["initial"], fr)
        y = (np.arange(fr["ny"]) + 0.5) * fr["dx"]
        ax = axes[1, i]
        ax.set_facecolor("#191c22")
        # numeric: spread of the transects at each distance, for the drawing only
        lo, mid, hi = np.percentile(Z, [10, 50, 90], axis=0)
        ax.fill_between(y, lo, hi, color="#7f8fa6", alpha=0.45, lw=0, label="10th to 90th percentile")
        ax.plot(y, mid, color="#f0f2f6", lw=1.2, label="median transect")
        ax.plot(y, Z[Z.shape[0] // 2], color="#ffb454", lw=0.7, label="one transect")
        ax.plot(y, Z0.mean(0), color="#6cb6ff", lw=0.8, ls=":", label="start")
        ax.axhline(TOP_M - CAPROCK_M, color="#ff7b72", lw=0.6, ls="--", label="caprock base")
        ax.set_xlim(0, YMAX_M)
        ax.set_ylim(-10, 560)
        ax.set_aspect("equal")
        ax.tick_params(colors="#aab", labelsize=7)
        ax.set_xlabel("distance up-dip (m), no vertical exaggeration", color="#aab", fontsize=7)
        ax.text(0.02, 0.97, f"one cliff on {100 * m['share_one_cliff']:.0f}% of transects\n"
                f"cliff {m['cliff_height_m']:.0f} m, lower slope {m['lower_slope_deg']:.1f} deg\n"
                f"retreat {m['retreat_m']:.0f} m", transform=ax.transAxes, va="top", color="#e6e9ef", fontsize=7)
        if i == 0:
            ax.legend(fontsize=6, loc="lower right", facecolor="#191c22", edgecolor="#333", labelcolor="#ccd")
    fig.suptitle(title, color="#e6e9ef", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    png = out_dir / f"{out_name}.png"
    fig.savefig(png, facecolor=fig.get_facecolor())
    plt.close(fig)
    return save_jpeg(png)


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


def report(out_dir: Path) -> None:
    res = judge(out_dir)
    figure_t0(out_dir)
    figure(out_dir, ["ward_10", "um_10", "control_10"], "t1", "T1: one caprock over shale, 400 kyr. Slope-threshold "
           "rule, undermining rule, control (caprock given the shale class)")
    figure(out_dir, ["ward_w1000_5", "ward_w1000_10", "ward_w1000_20"], "t3_slope_threshold",
           "T3, slope-threshold rule: 5, 10 and 20 m cells")
    figure(out_dir, ["um_w1000_5", "um_w1000_10", "um_w1000_20"], "t3_undermining",
           "T3, undermining rule: 5, 10 and 20 m cells")
    figure(out_dir, ["ward_10", "ward_turned_10", "um_10", "um_turned_10"], "t4",
           "T4: the structure turned 29.74 degrees to the grid. Slope-threshold rule (left pair), undermining rule")
    cols = ["cell_m", "width_m", "turn_deg", "share_one_cliff", "share_two_or_more", "share_no_cliff",
            "cliff_height_m", "cliff_foot_m", "lower_slope_deg", "retreat_m", "lower_cover_share",
            "lower_cover_1cm_share", "lower_debris_share", "share_near_lattice", "failures", "failures_cancelled",
            "budget_rock", "budget_volume", "seconds"]
    print("| run | " + " | ".join(cols) + " | rim at 100, 200, 300 kyr |")
    print("|---|" + "---|" * (len(cols) + 1))
    for name in CASES:
        m = _load(out_dir, name)[0]
        cells = [f"{m[c]:.3g}" if isinstance(m[c], float) else str(m[c]) for c in cols]
        print(f"| {name} | " + " | ".join(cells) + " | " + ", ".join(f"{r:.0f}" for r in m["rim_y_m_at_100_200_300_kyr"]) + " |")
    for rule, checks in res.items():
        print(f"\n{rule}")
        for k, v in checks.items():
            print(f"  {'pass' if v['pass'] else 'FAIL'}  {k}: {v['value']:.4g}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["t0", "cliffs", "report"])
    ap.add_argument("--out-dir", default=str(ROOT / "build" / "atlas" / "m1" / "t13"))
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--years", type=int, default=YEARS)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.what == "t0":
        run_t0(out_dir)
    elif args.what == "cliffs":
        run_cliffs(out_dir, args.only, args.years)
    else:
        report(out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
