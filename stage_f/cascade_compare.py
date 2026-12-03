"""Fair, apples-to-apples full cascade comparison (240 m -> 30 m -> 7.5 m -> 1.875 m -> 0.47 m) on our rebaked
world-r77-real 240 m store: Pilgrim v2 exports vs yomi-terrain v5 exports, through ONE clean runtime, beside
exact area-averaged 1 m USGS 3DEP lidar at 1:1 native resolution (1 px = 1 cell, NW-315 deg light).

    OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 /Users/krisalberic/Code/Pilgrim/build/td-venv/bin/python \
        stage_f/cascade_compare.py [--places dead_horse_point yosemite ...] [--out-dir build/atlas/cascade_v2_vs_v5]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "stage_f"))

import atlas_pilgrim as AP
import world_store240 as W240
from stage_f.infinite_streamer import InfiniteTerrainStreamer

PILGRIM_TDRT = Path("/Users/krisalberic/Code/Pilgrim/build/tdrt")
V2_MODELS = {
    "lv30": PILGRIM_TDRT / "lv30-v2-karst-models",
    "lv75": PILGRIM_TDRT / "lv75-v2-karst-models",
    "walk": PILGRIM_TDRT / "lv-walk-v2-models",
}
V5_MODELS = {
    "lv30": ROOT / "build" / "exports" / "lv30_v5_s1_ane",
    "lv75": ROOT / "build" / "exports" / "lv75_v5_pure_s1_dyn",
    "walk": ROOT / "build" / "exports" / "lv_walk_v5_s1_dyn",
}


class _StoreEarthSource:
    """Minimal Earth source backed by a 240 m patch read directly from skeleton240."""
    def __init__(self, h240: np.ndarray, family: str):
        self.h240 = np.ascontiguousarray(h240, dtype=np.float32)
        self.family = str(family)
        self.rivers_world_m: list[dict] = []


def hillshade_nw315(h: np.ndarray, cell_m: float, alt_deg: float = 45.0) -> np.ndarray:
    """True NW-315 deg (upper-left) Lambertian hillshade on image coordinates (row=+y down, col=+x right).

    Surface normal n = (-gx, -gy, 1) / sqrt(gx^2 + gy^2 + 1).
    Sun vector toward upper-left at elevation `alt`: L = (-cos(alt)/sqrt(2), -cos(alt)/sqrt(2), sin(alt)).
    Dot product n . L = (cos(alt)/sqrt(2) * (gx + gy) + sin(alt)) / sqrt(gx^2 + gy^2 + 1).
    """
    a = np.nan_to_num(h.astype(np.float64), nan=float(np.nanmean(h)))
    gy, gx = np.gradient(a, float(cell_m))
    alt = np.radians(alt_deg)
    k = np.cos(alt) / np.sqrt(2.0)
    s = (k * (gx + gy) + np.sin(alt)) / np.sqrt(gx * gx + gy * gy + 1.0)
    return (255.0 * np.clip(s, 0.0, 1.0)).astype(np.uint8)


def lidar_exact_mean(
    tif: Path,
    r30_table: np.ndarray,
    origin: list[int],
    x0_m: float,
    z0_m: float,
    n: int,
    cell_m: float,
    lift_m: float,
) -> np.ndarray:
    """Exact area-averaged 1 m USGS 3DEP lidar on the world's lattice [x0_m, x0_m + n*cell_m) x [z0_m, z0_m + n*cell_m),
    lifted by the piece's lift. Uses M x M sub-samples per cell (~1 m spacing) so 7.5 m and 1.875 m have zero
    integer-block-rounding bias (fixing atlas_pilgrim's round(7.5)=8 m smoothing)."""
    import rasterio
    from rasterio.warp import transform

    sub = 8 if cell_m >= 15.0 else (8 if cell_m >= 5.0 else (2 if cell_m >= 1.5 else 1))
    M = n * sub
    step = cell_m / sub
    # Transform a 17x17 coarse lattice over the exact [x0_m, x0_m + n*cell_m] square via rasterio, then cubic-interp
    # to all M x M sub-sample centers (sub-millimeter accurate over 7.68 km, 500x faster than transforming 4M points).
    G = 33
    gx_c = np.linspace(x0_m, x0_m + n * cell_m, G)
    gz_c = np.linspace(z0_m, z0_m + n * cell_m, G)
    Xc, Zc = np.meshgrid(gx_c, gz_c)
    lac, loc = AP.latlon(r30_table, origin, Xc, Zc)

    with rasterio.open(tif) as d:
        xt_c, yt_c = transform("EPSG:4326", d.crs, loc.ravel().tolist(), lac.ravel().tolist())
        col_c, row_c = ~d.transform * (np.asarray(xt_c, dtype=np.float64), np.asarray(yt_c, dtype=np.float64))
        col_c, row_c = col_c.reshape(G, G), row_c.reshape(G, G)
        u = ((np.arange(M, dtype=np.float64) + 0.5) / M) * (G - 1)
        uu, vv = np.meshgrid(u, u)
        col = ndimage.map_coordinates(col_c, [vv, uu], order=1, mode="nearest")
        row = ndimage.map_coordinates(row_c, [vv, uu], order=1, mode="nearest")
        c0 = max(0, int(np.floor(col.min())) - 2)
        c1 = min(d.width, int(np.ceil(col.max())) + 3)
        r0 = max(0, int(np.floor(row.min())) - 2)
        r1 = min(d.height, int(np.ceil(row.max())) + 3)
        win = rasterio.windows.Window(c0, r0, c1 - c0, r1 - r0)
        arr = d.read(1, window=win).astype(np.float32)
        arr[arr < -1000.0] = np.nan

    rr = row - 0.5 - r0
    cc = col - 0.5 - c0
    ok = (rr >= 0.0) & (cc >= 0.0) & (rr <= arr.shape[0] - 1.0) & (cc <= arr.shape[1] - 1.0)
    valid_mean = float(np.nanmean(arr)) if np.isfinite(arr).any() else 0.0
    vals = ndimage.map_coordinates(np.nan_to_num(arr, nan=valid_mean), [rr, cc], order=1, mode="nearest")
    bad = ndimage.map_coordinates(np.isnan(arr).astype(np.float32), [rr, cc], order=1, mode="nearest") > 0.0
    vals[~ok | bad] = np.nan
    vals = vals.reshape(n, sub, n, sub)
    with np.errstate(invalid="ignore"):
        out = np.nanmean(vals, axis=(1, 3)) + float(lift_m)
    return out.astype(np.float64)


def metrics(h: np.ndarray, truth: np.ndarray, cell_m: float, hp_sigma_cells: float) -> dict:
    gy, gx = np.gradient(h, cell_m)
    sl = np.degrees(np.arctan(np.hypot(gx, gy)))
    gy_t, gx_t = np.gradient(truth, cell_m)
    sl_t = np.degrees(np.arctan(np.hypot(gx_t, gy_t)))

    e = max(8, int(round(2.0 * hp_sigma_cells)))
    if h.shape[0] <= 2 * e + 8:
        e = max(2, h.shape[0] // 8)
    hp = (h - ndimage.gaussian_filter(h, hp_sigma_cells))[e:-e, e:-e]
    hp_t = (truth - ndimage.gaussian_filter(truth, hp_sigma_cells))[e:-e, e:-e]
    rms_hp = float(hp.std())
    rms_hp_t = float(hp_t.std())
    ratio = rms_hp / max(rms_hp_t, 1e-6)
    corr = float(np.corrcoef(hp.ravel(), hp_t.ravel())[0, 1]) if rms_hp > 1e-6 and rms_hp_t > 1e-6 else 0.0
    err_rms = float(np.sqrt(np.mean(((h - h.mean()) - (truth - truth.mean())) ** 2)))
    return {
        "relief_ratio": round(ratio, 3),
        "hp_rms_m": round(rms_hp, 2),
        "hp_truth_m": round(rms_hp_t, 2),
        "hp_corr": round(corr, 3),
        "height_err_rms_m": round(err_rms, 1),
        "over30_pct": round(float((sl > 30.0).mean() * 100.0), 2),
        "over45_pct": round(float((sl > 45.0).mean() * 100.0), 2),
        "over60_pct": round(float((sl > 60.0).mean() * 100.0), 2),
        "truth_over30_pct": round(float((sl_t > 30.0).mean() * 100.0), 2),
        "truth_over45_pct": round(float((sl_t > 45.0).mean() * 100.0), 2),
        "truth_over60_pct": round(float((sl_t > 60.0).mean() * 100.0), 2),
    }


def make_quad_plate(
    title: str,
    panels: list[tuple[str, np.ndarray]],
    cell_m: float,
    out_path: Path,
    cols: int = 2,
) -> None:
    """Save strictly 1:1 native-resolution (1 px = 1 cell) plate with <= 4 terrains as JPEG < 2 MB."""
    assert 1 <= len(panels) <= 4
    H, W = panels[0][1].shape
    rows = (len(panels) + cols - 1) // cols
    pad, hdr, lbl = 10, 28, 22
    im = Image.new("RGB", (cols * W + (cols + 1) * pad, hdr + rows * (H + lbl + pad) + pad), (20, 20, 20))
    dw = ImageDraw.Draw(im)
    dw.text((pad, 6), title, fill=(240, 240, 240))
    for idx, (label, arr) in enumerate(panels):
        r, c = divmod(idx, cols)
        x = pad + c * (W + pad)
        y = hdr + r * (H + lbl + pad)
        dw.text((x + 2, y + 3), label, fill=(230, 230, 230))
        hs = hillshade_nw315(arr, cell_m)
        im.paste(Image.fromarray(hs), (x, y + lbl))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path, format="JPEG", quality=92, optimize=True)


def run_cascade_one(
    h240: np.ndarray,
    family: str,
    models: dict[str, Path],
    ox_m: float,
    oz_m: float,
    seed: int = 42,
    run_047: bool = False,
) -> dict[str, np.ndarray]:
    """Run one clean full cascade (240 -> 30 -> 7.5 -> 1.875 [-> 0.46875]) through InfiniteTerrainStreamer."""
    src = _StoreEarthSource(h240, family=family)
    st = InfiniteTerrainStreamer(
        earth_source=src,
        seed=seed,
        mode_30m="unified_ane",
        g2_mode="ane",
        lv30_ane_dir=models["lv30"],
        lv75_ane_dir=models["lv75"],
        lv_walk_ane_dir=models["walk"],
        use_crust_beds=False,
        as_trained_inputs=True,
    )
    out = {
        "30": st.query_region(30.0, ox_m, oz_m, 128, 128).astype(np.float64),
        "30_wide": st.query_region(30.0, ox_m - 1920.0, oz_m - 1920.0, 256, 256).astype(np.float64),
        "7.5": st.query_region(7.5, ox_m, oz_m, 512, 512).astype(np.float64),
        "1.875": st.query_region(1.875, ox_m + 1440.0, oz_m + 1440.0, 512, 512).astype(np.float64),
    }
    if run_047:
        out["0.46875"] = st.query_region(0.46875, ox_m + 1800.0, oz_m + 1800.0, 512, 512).astype(np.float64)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--places", nargs="*", default=[
        "dead_horse_point", "yosemite", "crater_lake", "devils_postpile",
        "arches", "great_sand_dunes", "death_valley",
    ])
    ap.add_argument("--out-dir", default=str(ROOT / "build" / "atlas" / "cascade_v2_vs_v5"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    r30_table, origin = AP.world_table()
    places_meta = json.loads((ROOT / "build" / "atlas" / "m2" / "places.json").read_text())
    near_meta = json.loads((ROOT / "build" / "atlas" / "m2" / "near" / "near.json").read_text())

    old_layer = W240.STORE / "real_pilgrim"
    new_layer = W240.STORE / "real"
    if not old_layer.exists():
        # Pre-swap fallback
        old_layer = W240.STORE / "real"
        new_layer = W240.STORE / "real_exact"
    print(f"Store layers: old={old_layer.name}, new={new_layer.name}", flush=True)

    summary = {"seed": args.seed, "old_layer": old_layer.name, "new_layer": new_layer.name, "places": {}}

    for name in args.places:
        t0 = time.perf_counter()
        rec = near_meta[name]
        p = places_meta[name]
        wx0, wz0 = float(rec["window_corner_world_m"][0]), float(rec["window_corner_world_m"][1])
        tif = ROOT / "build" / "test_3dep_1m" / name / rec["lidar_tile"]
        fam = AP.TRUE_FAMILY[name]
        lift = float(p["lift_m"])

        # Center a 128 x 128 @ 240 m (30.72 km) store patch around the 3.84 km window
        cx240 = int(round((wx0 + 1920.0) / 240.0))
        cz240 = int(round((wz0 + 1920.0) / 240.0))
        gx_base, gz_base = cx240 - 64, cz240 - 64
        ox_m = wx0 - gx_base * 240.0
        oz_m = wz0 - gz_base * 240.0

        h240_old = W240.read_cells(old_layer, gz_base, gx_base, 128, 128)
        h240_new = W240.read_cells(new_layer, gz_base, gx_base, 128, 128)
        assert np.isfinite(h240_old).all(), f"NaN in old 240m store at {name}"
        assert np.isfinite(h240_new).all(), f"NaN in new 240m store at {name}"

        run_047 = name in ("dead_horse_point", "yosemite")
        # Exact area-averaged lidar truth on identical lattice
        truth = {
            "30": lidar_exact_mean(tif, r30_table, origin, wx0, wz0, 128, 30.0, lift),
            "7.5": lidar_exact_mean(tif, r30_table, origin, wx0, wz0, 512, 7.5, lift),
            "1.875": lidar_exact_mean(tif, r30_table, origin, wx0 + 1440.0, wz0 + 1440.0, 512, 1.875, lift),
        }
        truth_wide = lidar_exact_mean(tif, r30_table, origin, wx0 - 1920.0, wz0 - 1920.0, 256, 30.0, lift)
        has_wide30 = bool(np.isfinite(truth_wide).all())
        if has_wide30:
            truth["30_wide"] = truth_wide
        if run_047:
            truth["0.46875"] = lidar_exact_mean(tif, r30_table, origin, wx0 + 1800.0, wz0 + 1800.0, 512, 0.46875, lift)

        # Three clean full cascades through identical InfiniteTerrainStreamer
        old_v2 = run_cascade_one(h240_old, fam, V2_MODELS, ox_m, oz_m, seed=args.seed, run_047=False)
        new_v2 = run_cascade_one(h240_new, fam, V2_MODELS, ox_m, oz_m, seed=args.seed, run_047=run_047)
        new_v5 = run_cascade_one(h240_new, fam, V5_MODELS, ox_m, oz_m, seed=args.seed, run_047=run_047)

        # Metrics at every level
        place_res = {"family": fam, "world_window_m": [wx0, wz0], "has_wide30": has_wide30, "levels": {}}
        for lvl, cell_m, hp_sig in (
            ("30_wide" if has_wide30 else "30", 30.0, 4.0),
            ("7.5", 7.5, 8.0),
            ("1.875", 1.875, 8.0),
        ):
            t_arr = truth[lvl]
            key_out = "30" if lvl.startswith("30") else lvl
            place_res["levels"][key_out] = {
                "old_store_v2": metrics(old_v2[lvl], t_arr, cell_m, hp_sig),
                "exact_store_v2": metrics(new_v2[lvl], t_arr, cell_m, hp_sig),
                "exact_store_v5": metrics(new_v5[lvl], t_arr, cell_m, hp_sig),
            }

        # Native 1:1 plates (<= 4 terrains per image, 1 px = 1 cell, NW-315 light)
        if has_wide30:
            make_quad_plate(
                f"{name} ({fam}) | 30 m | 7.68 km | 1 px = 1 cell | NW-315 deg",
                [
                    ("REAL LiDAR (30 m)", truth["30_wide"]),
                    ("Old 240 m store -> v2", old_v2["30_wide"]),
                    ("Rebaked 240 m -> v2", new_v2["30_wide"]),
                    ("Rebaked 240 m -> v5", new_v5["30_wide"]),
                ],
                30.0,
                out_dir / f"{name}_30m.jpg",
                cols=4,
            )

        make_quad_plate(
            f"{name} ({fam}) | 7.5 m | 3.84 km | 1 px = 1 cell | NW-315 deg",
            [
                ("REAL LiDAR (7.5 m)", truth["7.5"]),
                ("Old 240 m store -> v2 cascade", old_v2["7.5"]),
                ("Rebaked 240 m -> v2 cascade", new_v2["7.5"]),
                ("Rebaked 240 m -> v5 cascade", new_v5["7.5"]),
            ],
            7.5,
            out_dir / f"{name}_7.5m.jpg",
            cols=2,
        )

        make_quad_plate(
            f"{name} ({fam}) | 1.875 m | 960 m center | 1 px = 1 cell | NW-315 deg",
            [
                ("REAL LiDAR (1.875 m)", truth["1.875"]),
                ("Old 240 m store -> v2 cascade", old_v2["1.875"]),
                ("Rebaked 240 m -> v2 cascade", new_v2["1.875"]),
                ("Rebaked 240 m -> v5 cascade", new_v5["1.875"]),
            ],
            1.875,
            out_dir / f"{name}_1.875m.jpg",
            cols=2,
        )

        if run_047:
            make_quad_plate(
                f"{name} ({fam}) | 0.47 m | 240 m center | 1 px = 1 cell | NW-315 deg",
                [
                    ("REAL 1 m LiDAR (reference)", truth["0.46875"]),
                    ("Rebaked 240 m -> v2 (0.47 m)", new_v2["0.46875"]),
                    ("Rebaked 240 m -> v5 (0.47 m)", new_v5["0.46875"]),
                ],
                0.46875,
                out_dir / f"{name}_0.47m.jpg",
                cols=3,
            )

        dt = time.perf_counter() - t0
        place_res["seconds"] = round(dt, 1)
        summary["places"][name] = place_res
        l7 = place_res["levels"]["7.5"]
        l2 = place_res["levels"]["1.875"]
        print(
            f"[{name:16s}] {dt:4.1f}s | 7.5m >45deg real={l7['exact_store_v2']['truth_over45_pct']:5.2f}% "
            f"old_v2={l7['old_store_v2']['over45_pct']:5.2f}% new_v2={l7['exact_store_v2']['over45_pct']:5.2f}% new_v5={l7['exact_store_v5']['over45_pct']:5.2f}% | "
            f"1.875m >45deg real={l2['exact_store_v2']['truth_over45_pct']:5.2f}% "
            f"old_v2={l2['old_store_v2']['over45_pct']:5.2f}% new_v2={l2['exact_store_v2']['over45_pct']:5.2f}% new_v5={l2['exact_store_v5']['over45_pct']:5.2f}%",
            flush=True,
        )

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {out_dir / 'summary.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
