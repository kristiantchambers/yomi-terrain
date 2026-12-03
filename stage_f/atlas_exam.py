"""Ladder exam of the trained nets on real plateau ground (docs/atlas_contract.md, step 1.4).

The exported models are run through the streamer exactly as the 2A path runs them (as_trained_inputs), on the
held-out windows of the recipe's exam fixture: real Copernicus ground at 30 m as the input, lidar as the truth.
Each window is drawn once per arm of the beds channel:

    dropped   zeros, told 0 (what the 2A path does since step 1.2)
    truth     the trained statistic computed from the truth of the window (a ceiling probe, never a result)

The criteria were written in build/atlas/run_log.md before the first run. This file measures and draws; it does not
grade.

    python stage_f/atlas_exam.py run75   [--out-dir build/atlas/m1/exam]
    python stage_f/atlas_exam.py run30   [--out-dir build/atlas/m1/exam]   # the recipe's 30 m windows; their 240 m
                                                                           # input is the truth's own average, so
                                                                           # they are shown and not counted
    python stage_f/atlas_exam.py chain   [--out-dir ...]   # Grand Canyon tile: Copernicus at 240 m -> 30 m -> 7.5 m
    python stage_f/atlas_exam.py probe   [--out-dir ...]   # how far the beds channel moves the 7.5 m and walk models
    python stage_f/atlas_exam.py report  [--out-dir build/atlas/m1/exam]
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

import numpy as np  # noqa: E402
from scipy import ndimage  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from stage_f import atlas_alarms as AL  # noqa: E402

FIXTURE = ROOT / "build" / "stage_f_fixtures" / "exam_windows.npz"
OUT_DIR = ROOT / "build" / "atlas" / "m1" / "exam"
DX = 7.5
TILE_M = 1440.0          # the 7.5 m tile stride (192 cells)
TILE_CENTRE_M = 960.0    # half a 256-cell tile
ARMS = ("dropped", "truth")

# Beds, as the deployed 7.5 m model was trained (level.json of the export: bed_dz 15, bed_scale 0.5;
# stage_f/level_inputs.beds for the rest).
BED_DZ = 15.0
BED_SCALE = 0.5
STEEP_DEG = 50.0
MIN_CELLS = 16.0

# The arm rule of the contract, and floors below which a ratio means nothing (run log, before the first run).
RULE = (0.67, 1.5)
MEASURES = (("area_pct_over_60", 0.1), ("cliff_line_km_per_km2", 0.1), ("max_steep_share", 0.05))


class RealGround:
    """Real ground as the streamer's coarse source: the family told to the nets and a 240 m grid."""

    def __init__(self, g30: np.ndarray, family: str):
        n = g30.shape[0] // 8
        self.family = family
        self.h240 = g30[:n * 8, :n * 8].reshape(n, 8, n, 8).mean(axis=(1, 3)).astype(np.float32)
        self.rivers_world_m: list[dict] = []


def windows() -> list[dict]:
    z = np.load(FIXTURE)
    meta = json.loads(z["meta"].item())
    st = meta["steps_m"]
    out = []
    for i, m in enumerate(meta["windows"]):
        if m["label"] != "canyon":
            continue
        out.append({"key": m["key"], "land": m["land"], "family": "canyon",
                    "g30": m["g30_base"] + z[f"g30_{i}"].astype(np.float64) * st["g30"],
                    "real": m["real7_base"] + z[f"real7_{i}"].astype(np.float64) * st["real7"]})
    c = meta["canyon"]
    out.append({"key": "grand-canyon-x41y402", "land": "Grand Canyon, the held-out tile (10 m survey as truth)",
                "family": "canyon", "g30": c["cop30_base"] + z["canyon_cop30"].astype(np.float64) * st["canyon"],
                "real": c["survey7_base"] + z["canyon_survey7"].astype(np.float64) * st["canyon"]})
    return out


def beds_profile(truth: np.ndarray) -> dict:
    """The trained statistic's elevation profile for one window of truth (stage_f/level_inputs.beds, lines 83-91)."""
    s = AL.slope_deg(truth, DX)
    steep = (s > STEEP_DEG).astype(np.float64)
    z0 = float(np.floor(truth.min() / BED_DZ) * BED_DZ) - 40 * BED_DZ
    k = ((truth - z0) / BED_DZ).astype(int)
    n = int(k.max()) + 42
    cnt = np.bincount(k.ravel(), minlength=n).astype(np.float64)
    prof = np.bincount(k.ravel(), weights=steep.ravel(), minlength=n) / np.maximum(cnt, 1.0)
    prof = ndimage.gaussian_filter1d(np.where(cnt >= MIN_CELLS, prof, 0.0), 1.0, mode="nearest")
    return {"z0": z0, "prof": prof}


def beds_read(p: dict, parent_height: np.ndarray) -> np.ndarray:
    """Read a profile at the parent's height (stage_f/level_inputs.beds, lines 92-96)."""
    n = p["prof"].size
    u = np.clip((parent_height - p["z0"]) / BED_DZ - 0.5, 0, n - 1)
    lo = np.floor(u).astype(int)
    f = u - lo
    field = p["prof"][lo] * (1.0 - f) + p["prof"][np.minimum(lo + 1, n - 1)] * f
    return np.clip(field / BED_SCALE, 0.0, 1.0).astype(np.float32)


def draw(win: dict, arm: str, supply=None, walk_cells: int = 0) -> tuple[np.ndarray, float]:
    """One window through the streamer. `supply` overrides the arm's beds function (the probe uses it); with
    `walk_cells` the middle of the window is drawn at 1.875 m instead of the whole of it at 7.5 m."""
    from stage_f import hybrid_hydro as HH
    from stage_f.infinite_streamer import InfiniteTerrainStreamer

    g30, real = win["g30"], win["real"]
    n30, n7 = g30.shape[0], real.shape[0]
    half30 = n30 * 15.0
    # numeric: place the grid so that its centre is the centre of a 7.5 m tile and its corner is on the 30 m lattice
    k = int(np.ceil((half30 - TILE_CENTRE_M) / TILE_M))
    centre = TILE_M * k + TILE_CENTRE_M
    ox = centre - half30
    assert ox >= 0 and abs(ox / 30.0 - round(ox / 30.0)) < 1e-9
    st = InfiniteTerrainStreamer(earth_source=RealGround(g30, win["family"]), seed=42, mode_30m="unified_ane",
                                 g2_mode="ane", as_trained_inputs=True)
    _, acc = HH.pf_d8_acc_jit(np.ascontiguousarray(g30, dtype=np.float64))
    st.set_refined(30.0, g30, ox, ox, log10_area_m2=np.log10(np.maximum(acc * 900.0, 900.0)))
    if arm == "truth":
        prof = beds_profile(real)
        st.set_beds_supply(lambda cell_m, parent, x0, y0: beds_read(prof, parent) if cell_m == 7.5 else None)
    if supply is not None:
        st.set_beds_supply(supply)
    if walk_cells:
        x0 = centre - 0.5 * walk_cells * 1.875
        return st.query_region(1.875, x0, x0, walk_cells, walk_cells).astype(np.float64), 0.0
    x0 = centre - 0.5 * n7 * DX
    t = time.perf_counter()
    h = st.query_region(DX, x0, x0, n7, n7).astype(np.float64)
    return h, time.perf_counter() - t


def measures(h: np.ndarray) -> dict:
    s = AL.slope_deg(h, DX)
    st = s[2:-2, 2:-2]
    out = {"relief_m": float(h.max() - h.min()),
           "area_pct_over_45": float(100.0 * (st >= 45).mean()), "area_pct_over_50": float(100.0 * (st >= 50).mean()),
           "area_pct_over_60": float(100.0 * (st >= 60).mean())}
    out.update(AL.cliff_stats(h, s, DX))
    prof = AL.height_profile(h, s)
    out["max_steep_share"] = prof["max_steep_share"]
    out["separate_steep_height_bands"] = prof["separate_steep_height_bands"]
    return out


def steep_by_height(h: np.ndarray, z0: float, n: int) -> np.ndarray:
    s = AL.slope_deg(h, DX)
    k = np.clip(((h - z0) / BED_DZ).astype(int), 0, n - 1)
    cnt = np.bincount(k.ravel(), minlength=n).astype(np.float64)
    share = np.bincount(k.ravel(), weights=(s > STEEP_DEG).ravel().astype(np.float64), minlength=n) / np.maximum(cnt, 1.0)
    return np.where(cnt >= MIN_CELLS, share, np.nan)


def alarm(drawn: dict, real: dict) -> list[str]:
    raised = []
    for key, floor in MEASURES:
        d, r = drawn[key], real[key]
        if r < floor:
            if d > 2.0 * floor:
                raised.append(key)
        elif not (RULE[0] <= d / r <= RULE[1]):
            raised.append(key)
    return raised


def run75(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = {}
    for win in windows():
        grounds = {"real": win["real"]}
        row = {"land": win["land"], "cells": int(win["real"].shape[0]), "real": measures(win["real"])}
        prof = beds_profile(win["real"])
        told = prof["prof"]
        for arm in ARMS:
            h, sec = draw(win, arm)
            grounds[arm] = h
            m = measures(h)
            m["seconds"] = round(sec, 2)
            m["alarms"] = alarm(m, row["real"])
            drawn_share = steep_by_height(h, prof["z0"], told.size)
            ok = np.isfinite(drawn_share) & (np.arange(told.size) >= 0)
            # numeric: a measurement, the correlation over elevation bins between what the net was told and what it drew
            m["told_vs_drawn_corr"] = (float(np.corrcoef(told[ok], drawn_share[ok])[0, 1])
                                       if ok.sum() > 3 and told[ok].std() > 1e-6 and drawn_share[ok].std() > 1e-6 else None)
            row[arm] = m
        rows[win["key"]] = row
        np.savez_compressed(out_dir / f"grounds75_{win['key']}.npz", **grounds)
        print(win["key"], {a: row[a]["alarms"] for a in ARMS}, flush=True)
    (out_dir / "exam75.json").write_text(json.dumps(rows, indent=1))


FIXTURE30 = ROOT / "build" / "stage_f_fixtures" / "exam30_windows.npz"
PLATEAU30 = ("badlands", "sandstone_hills", "sandstone_pillars", "table_mountains", "canyon")


def measures30(h: np.ndarray) -> dict:
    s = AL.slope_deg(h, 30.0)[2:-2, 2:-2]
    fine = h - ndimage.gaussian_filter(h, 4.0)          # numeric: a measurement, the relief under about 240 m
    return {"relief_m": float(h.max() - h.min()), "relief_under_240m_rms_m": float(np.sqrt((fine[8:-8, 8:-8] ** 2).mean())),
            "area_pct_over_25": float(100.0 * (s >= 25).mean()), "area_pct_over_35": float(100.0 * (s >= 35).mean()),
            "area_pct_over_45": float(100.0 * (s >= 45).mean())}


def run30(out_dir: Path) -> None:
    """One 30 m tile per window, from the window's 240 m grid, as the streamer draws it."""
    from stage_f.infinite_streamer import InfiniteTerrainStreamer

    out_dir.mkdir(parents=True, exist_ok=True)
    z = np.load(FIXTURE30)
    rows, grounds = {}, {}
    for w in json.loads(z["meta"].item()):
        if w["family"] not in PLATEAU30:
            continue
        i = w["idx"]
        s240, real = z[f"s240_{i}"].astype(np.float64), z[f"g30_{i}"].astype(np.float64)
        src = RealGround(np.zeros((8, 8)), w["family"])
        # numeric: tile (1, 1) reads 240 m cells 8 to 71, so the window's grid is put there; the rim is never read
        src.h240 = np.pad(s240, 8, mode="edge").astype(np.float32)
        st = InfiniteTerrainStreamer(earth_source=src, seed=42, mode_30m="unified_ane", g2_mode="ane",
                                     as_trained_inputs=True)
        h = np.asarray(st._get_30_tile(1, 1), dtype=np.float64)
        honest = bool(w["is_lidar"])
        rows[w["tag"]] = {"family": w["family"], "truth": "lidar at 30 m" if honest else "Copernicus at 30 m",
                          "counts_in_exam": honest, "real": measures30(real), "drawn": measures30(h)}
        grounds[f"real_{w['tag']}"], grounds[f"drawn_{w['tag']}"] = real, h
        print(w["tag"], rows[w["tag"]]["real"], rows[w["tag"]]["drawn"], flush=True)
    (out_dir / "exam30.json").write_text(json.dumps(rows, indent=1))
    np.savez_compressed(out_dir / "grounds30.npz", **grounds)


PROBE_WINDOWS = ("az-x37y402-mixed", "az-x42y401-mixed", "az-x45y409-mixed", "ut-x50y417-mixed", "az-x37y400-mixed")


def probe(out_dir: Path) -> None:
    """A causal probe, not an exam: the same window drawn with the beds channel dropped, from the truth, all zero
    and all one (told 1 in the last three). It asks how far the channel can move the ground at all."""
    wins = {w["key"]: w for w in windows()}
    res = {}
    for key in PROBE_WINDOWS:
        w = wins[key]
        prof = beds_profile(w["real"])
        fields = {
            "dropped": None,
            "truth": lambda c, p, x, y: beds_read(prof, p) if c == 7.5 else None,
            "all_zero": lambda c, p, x, y: np.zeros(p.shape, np.float32) if c == 7.5 else None,
            "all_one": lambda c, p, x, y: np.ones(p.shape, np.float32) if c == 7.5 else None,
        }
        base, row = None, {"real_area_pct_over_50": float(100 * (AL.slope_deg(w["real"], DX) >= 50).mean())}
        for name, fn in fields.items():
            h, _ = draw(w, "dropped", supply=fn)
            base = h if base is None else base
            row[name] = {"area_pct_over_50": float(100 * (AL.slope_deg(h, DX) >= 50).mean()),
                         "rms_change_from_dropped_m": float(np.sqrt(((h - base) ** 2).mean()))}
        # The walk model on the middle 480 m, its 7.5 m parent drawn with beds dropped.
        walk = {}
        for name, fn in (("dropped", None), ("all_one", lambda c, p, x, y: np.ones(p.shape, np.float32) if c < 7.5 else None)):
            h, _ = draw(w, "dropped", supply=fn, walk_cells=256)
            walk[name] = h
        row["walk_1.875m"] = {
            "dropped_area_pct_over_50": float(100 * (AL.slope_deg(walk["dropped"], 1.875) >= 50).mean()),
            "all_one_area_pct_over_50": float(100 * (AL.slope_deg(walk["all_one"], 1.875) >= 50).mean()),
            "rms_change_m": float(np.sqrt(((walk["all_one"] - walk["dropped"]) ** 2).mean()))}
        res[key] = row
        print(key, json.dumps(row), flush=True)
    res["world at the 2A pin"] = probe_world()
    print("world at the 2A pin", json.dumps(res["world at the 2A pin"]), flush=True)
    (out_dir / "probe_beds.json").write_text(json.dumps(res, indent=1))


def probe_world() -> dict:
    """The same probe in the world at the 2A pin: beds dropped against beds one everywhere, at 7.5 m and 1.875 m."""
    from stage_f.unified_world import UnifiedWorld

    uw = UnifiedWorld.from_preset("yomi_prime", size=160, seed=42, mode_30m="unified_ane", g2_mode="ane",
                                  as_trained_inputs=True)
    row = {}
    for cell, n in ((7.5, 512), (1.875, 512)):
        got = {}
        for name, fn in (("dropped", None), ("all_one", lambda c, parent, x, y: np.ones(parent.shape, np.float32))):
            uw.streamer.set_beds_supply(fn)
            got[name] = np.asarray(uw.query_centered(cell, 104600.0, 127000.0, n, n)[0], dtype=np.float64)
        row[f"{cell:g}m"] = {
            "side_m": cell * n,
            "dropped_area_pct_over_50": float(100 * (AL.slope_deg(got["dropped"], cell) >= 50).mean()),
            "all_one_area_pct_over_50": float(100 * (AL.slope_deg(got["all_one"], cell) >= 50).mean()),
            "rms_change_m": float(np.sqrt(((got["all_one"] - got["dropped"]) ** 2).mean()))}
    uw.close()
    return row


def chain(out_dir: Path) -> None:
    """The held-out Grand Canyon tile from one rung higher: Copernicus averaged to 240 m is the only input, the
    30 m and 7.5 m models draw the rest, and the 10 m survey (independent of Copernicus) is the truth."""
    from stage_f.infinite_streamer import InfiniteTerrainStreamer

    win = windows()[-1]
    g30, real7 = win["g30"], win["real"]                       # 464 cells of 30 m; 720 cells of 7.5 m in its middle
    n240 = g30.shape[0] // 8
    s240 = g30.reshape(n240, 8, n240, 8).mean(axis=(1, 3))
    src = RealGround(np.zeros((8, 8)), "canyon")
    # numeric: 30 m tile (1, 1) reads 240 m cells 8 to 71 and its centre is cell 40; the 58-cell grid is centred
    # there (cells 11 to 68) and three cells of rim on each side repeat the edge value. That rim is a departure.
    src.h240 = np.pad(s240, ((11, 11), (11, 11)), mode="edge").astype(np.float32)
    st = InfiniteTerrainStreamer(earth_source=src, seed=42, mode_30m="unified_ane", g2_mode="ane", as_trained_inputs=True)
    tile30 = np.asarray(st._get_30_tile(1, 1), dtype=np.float64)          # 7.68 km, pixels 192 to 447
    from stage_f import hybrid_hydro as HH
    _, acc = HH.pf_d8_acc_jit(np.ascontiguousarray(tile30))
    st.set_refined(30.0, tile30, 192 * 30.0, 192 * 30.0, log10_area_m2=np.log10(np.maximum(acc * 900.0, 900.0)))
    centre = 320 * 30.0
    n = 448                                                                 # 3.36 km: every 30 m patch lies in the tile
    x0 = centre - 0.5 * n * DX
    drawn7 = st.query_region(DX, x0, x0, n, n).astype(np.float64)
    c = real7.shape[0] // 2
    real_mid = real7[c - n // 2:c + n // 2, c - n // 2:c + n // 2]
    real30 = real7.reshape(180, 4, 180, 4).mean(axis=(1, 3))                # the survey at 30 m, 5.4 km
    drawn30 = tile30[128 - 90:128 + 90, 128 - 90:128 + 90]
    cop30 = g30[232 - 90:232 + 90, 232 - 90:232 + 90]
    res = {"7.5m_3.36km": {"real": measures(real_mid), "drawn": measures(drawn7)},
           "30m_5.4km": {"real_survey": measures30(real30), "drawn": measures30(drawn30), "copernicus_30m": measures30(cop30)}}
    res["7.5m_3.36km"]["drawn"]["alarms"] = alarm(res["7.5m_3.36km"]["drawn"], res["7.5m_3.36km"]["real"])
    (out_dir / "chain_gc.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(out_dir / "grounds_chain_gc.npz", real7=real_mid, drawn7=drawn7, real30=real30, drawn30=drawn30, s240=s240)
    print(json.dumps(res, indent=1))


def sheet_chain(out_dir: Path) -> list[Path]:
    from PIL import Image, ImageDraw
    from stage_f.atlas_sheet import save_jpeg
    from stage_f.yomi_prime_map import hillshade_nw315, load_font

    d = np.load(out_dir / "grounds_chain_gc.npz")
    font = load_font(18)
    out = []
    for name, pair, dx, zoom, title in (
            ("chain_gc_30m", ("real30", "drawn30"), 30.0, 4, "Grand Canyon held-out tile, 30 m cells, 5.4 km"),
            ("chain_gc_7.5m", ("real7", "drawn7"), DX, 2, "Grand Canyon held-out tile, 7.5 m cells, 3.36 km")):
        n = d[pair[0]].shape[0] * zoom
        im = Image.new("RGB", (2 * n + 36, n + 44), (18, 20, 24))
        dr = ImageDraw.Draw(im)
        for i, (k, label) in enumerate(zip(pair, ("real: the 10 m survey", "synthetic: drawn from Copernicus averaged to 240 m"))):
            hs = hillshade_nw315(d[k][::-1], dx=dx)                         # render: row 0 is drawn at the bottom
            x = 12 + i * (n + 12)
            im.paste(Image.fromarray((hs * 255).astype(np.uint8)).resize((n, n), Image.NEAREST), (x, 32))
            dr.text((x, 6), f"{title}. {label}", fill=(200, 205, 215), font=font)
        png = out_dir / f"sheet_{name}.png"
        im.save(png)
        out.append(save_jpeg(png))
    return out


def sheet30(out_dir: Path, tags: list[str], name: str) -> Path:
    """Real beside drawn for up to two windows (four terrains), top-down, north-west light, whole pixels per cell."""
    from PIL import Image, ImageDraw
    from stage_f.atlas_sheet import save_jpeg
    from stage_f.yomi_prime_map import hillshade_nw315, load_font

    d = np.load(out_dir / "grounds30.npz")
    rows = json.loads((out_dir / "exam30.json").read_text())
    n, zoom, pad, head = 256, 3, 12, 30
    im = Image.new("RGB", (2 * n * zoom + 3 * pad, len(tags) * (n * zoom + head) + pad), (18, 20, 24))
    dr = ImageDraw.Draw(im)
    font = load_font(18)
    for r, tag in enumerate(tags):
        y = r * (n * zoom + head)
        note = "" if rows[tag]["counts_in_exam"] else " (not counted: its 240 m input is the average of this truth)"
        for c, (kind, label) in enumerate((("real", f"real, {rows[tag]['truth']}{note}"), ("drawn", "synthetic, from the real 240 m grid"))):
            hs = hillshade_nw315(d[f"{kind}_{tag}"][::-1], dx=30.0)   # render: row 0 of the fixture is drawn at the bottom
            x = pad + c * (n * zoom + pad)
            im.paste(Image.fromarray((hs * 255).astype(np.uint8)).resize((n * zoom, n * zoom), Image.NEAREST), (x, y + head))
            dr.text((x, y + 5), f"{tag}: {label}. 30 m cells, 7.68 km", fill=(200, 205, 215), font=font)
    png = out_dir / f"sheet30_{name}.png"
    im.save(png)
    return save_jpeg(png)


def sheet(out_dir: Path, key: str, land: str) -> Path:
    """Real beside each arm, top-down, lit from the north-west, every cell shown as a whole block of pixels."""
    from PIL import Image, ImageDraw
    from stage_f.atlas_sheet import save_jpeg
    from stage_f.yomi_prime_map import hillshade_nw315, load_font

    d = np.load(out_dir / f"grounds75_{key}.npz")
    names = ("real",) + ARMS
    n = d["real"].shape[0]
    zoom = max(1, 760 // n)
    pad, head = 12, 54
    w = len(names) * n * zoom + (len(names) + 1) * pad
    im = Image.new("RGB", (w, n * zoom + head + pad), (18, 20, 24))
    dr = ImageDraw.Draw(im)
    font = load_font(18)
    labels = {"real": "real (lidar)", "dropped": "synthetic: beds dropped", "truth": "synthetic: beds from the truth (ceiling probe)"}
    dr.text((pad, 6), f"{key}: {land}. 7.5 m cells, {n * DX / 1000:.2f} km, {zoom} px per cell, north-west light",
            fill=(230, 233, 239), font=font)
    for i, name in enumerate(names):
        hs = hillshade_nw315(d[name][::-1], dx=DX)       # render: row 0 of the fixture is drawn at the bottom
        tile = Image.fromarray((hs * 255).astype(np.uint8)).resize((n * zoom, n * zoom), Image.NEAREST)
        x = pad + i * (n * zoom + pad)
        im.paste(tile, (x, head))
        dr.text((x, 30), labels[name], fill=(170, 176, 190), font=font)
    png = out_dir / f"sheet75_{key}.png"
    im.save(png)
    return save_jpeg(png)


def report(out_dir: Path) -> None:
    rows = json.loads((out_dir / "exam75.json").read_text())
    cols = ("area_pct_over_45", "area_pct_over_60", "cliff_line_km_per_km2", "max_steep_share")
    print("| window | " + " | ".join(f"{c}: real / dropped / truth" for c in cols) + " | alarms dropped | alarms truth | told-drawn corr dropped / truth |")
    print("|---|" + "---|" * (len(cols) + 3))
    count = {a: 0 for a in ARMS}
    for key, r in rows.items():
        cells = [" / ".join(f"{r[a][c]:.3g}" for a in ("real",) + ARMS) for c in cols]
        for a in ARMS:
            count[a] += bool(r[a]["alarms"])
        short = {"area_pct_over_60": "60", "cliff_line_km_per_km2": "line", "max_steep_share": "share"}
        al = [", ".join(short[x] for x in r[a]["alarms"]) or "none" for a in ARMS]
        corr = " / ".join("n/a" if r[a]["told_vs_drawn_corr"] is None else f"{r[a]['told_vs_drawn_corr']:.2f}" for a in ARMS)
        print(f"| {key} | " + " | ".join(cells) + f" | {al[0]} | {al[1]} | {corr} |")
        sheet(out_dir, key, r["land"])
    print(f"\nwindows with an alarm: " + ", ".join(f"{a} {count[a]} of {len(rows)}" for a in ARMS))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["run75", "run30", "chain", "probe", "report"])
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args()
    {"run75": run75, "run30": run30, "chain": chain, "probe": probe, "report": report}[args.what](Path(args.out_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
