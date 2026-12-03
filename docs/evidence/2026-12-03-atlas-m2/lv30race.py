"""Scratch: the three 30 m exports on the same 240 m input, judged at 30 m against lidar and Copernicus 30 m.
Input A = 240 m read from cop240_global.tif (what the world's store was baked from); B = 8x8 means of Copernicus 30 m."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path("/Users/krisalberic/Code/yomi-terrain"); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "stage_f"))
import rasterio
from scipy import ndimage
from PIL import Image, ImageDraw
import atlas_pilgrim as AP
from stage_f import atlas_exam as AE
from stage_f.infinite_streamer import InfiniteTerrainStreamer

EXPORTS = {"v2_karst": ROOT / "build/exports/lv30_v2_karst_ane",
           "v2_plain": Path("/Users/krisalberic/Code/Pilgrim/build/tdrt/lv30-v2-models"),
           "v5": ROOT / "build/exports/lv30_v5_s1_ane"}
out = ROOT / "build/atlas/m2/lv30race"
t, origin = AP.world_table()
P = json.loads((ROOT / "build/atlas/m2/places.json").read_text())
NR = json.loads((ROOT / "build/atlas/m2/near/near.json").read_text())
near_dir = ROOT / "build/atlas/m2/near"
C, res = 9600.0, {}
d = rasterio.open(AP.COP240)
for name in sys.argv[1:]:
    wx0, wz0 = NR[name]["window_corner_world_m"]; cx, cz = wx0 + 1920.0, wz0 + 1920.0
    lift = P[name]["lift_m"]; fam = AP.TRUE_FAMILY[name]
    X, Z = np.meshgrid(cx - C + (np.arange(80) + 0.5) * 240.0, cz - C + (np.arange(80) + 0.5) * 240.0)
    la, lo = AP.latlon(t, origin, X, Z)
    col, row = ~d.transform * (lo.ravel(), la.ravel())
    r0, c0 = int(np.floor(row.min())) - 2, int(np.floor(col.min())) - 2
    arr = d.read(1, window=rasterio.windows.Window(c0, r0, int(np.ceil(col.max())) + 3 - c0, int(np.ceil(row.max())) + 3 - r0)).astype(np.float64)
    A = ndimage.map_coordinates(arr, [row - 0.5 - r0, col - 0.5 - c0], order=1, mode="nearest").reshape(X.shape) + lift
    X3, Z3 = np.meshgrid(cx - C + (np.arange(640) + 0.5) * 30.0, cz - C + (np.arange(640) + 0.5) * 30.0)
    la3, lo3 = AP.latlon(t, origin, X3, Z3)
    c30 = AP.copernicus(la3, lo3) + lift
    B = c30.reshape(80, 8, 80, 8).mean(axis=(1, 3))
    real7 = np.load(near_dir / name / "real_7.5.npy").astype(np.float64)
    lid = real7.reshape(128, 4, 128, 4).mean(axis=(1, 3))
    cop = c30[256:384, 256:384]
    hp = lambda a: (a - ndimage.gaussian_filter(a, 4.0))[8:-8, 8:-8]
    def score(a):
        e = (a - a.mean()) - (lid - lid.mean())
        return {**AP.near_measures(a, 30.0), "height_err_rms_m": round(float(e.std()), 1),
                "height_err_median_abs_m": round(float(np.median(np.abs(e - np.median(e)))), 1),
                "corr_relief_under_240m": round(float(np.corrcoef(hp(a).ravel(), hp(lid).ravel())[0, 1]), 3),
                "relief_under_240m_rms_m": round(float(hp(a).std()), 2)}
    r = {"family_told": fam, "lidar": {**AP.near_measures(lid, 30.0), "relief_under_240m_rms_m": round(float(hp(lid).std()), 2)},
         "copernicus_30m": score(cop)}
    up = lambda g: ndimage.zoom(g, 8, order=1)[256:384, 256:384]
    r["B_240m_upsampled_only"] = score(up(B))
    drawn = {}
    for tag, path in EXPORTS.items():
        for inp, g in (("A", A), ("B", B)):
            src = AE.RealGround(np.zeros((8, 8)), fam); src.h240 = g.astype(np.float32)
            try:
                st = InfiniteTerrainStreamer(earth_source=src, seed=42, mode_30m="unified_ane", g2_mode="ane", as_trained_inputs=True, lv30_ane_dir=path)
                assert Path(st._lv30_ane_dir) == path, st._lv30_ane_dir
                tile = np.asarray(st._get_30_tile(1, 1), dtype=np.float64)[64:192, 64:192]
            except Exception as ex:
                r[f"{tag}_from_{inp}"] = {"failed": repr(ex)[:300]}; print(name, tag, inp, "FAILED", repr(ex)[:300], flush=True); continue
            drawn[(tag, inp)] = tile
            r[f"{tag}_from_{inp}"] = score(tile)
            np.save(out / f"{name}_{tag}_{inp}_30.npy", tile.astype(np.float32))
    res[name] = r
    (out / "lv30race.json").write_text(json.dumps(res, indent=1))
    S = 512
    def sheet(fn, tiles):
        im = Image.new("RGB", (2 * S + 30, 2 * (S + 30) + 20), (24, 24, 24)); dr = ImageDraw.Draw(im)
        for i, (lab, a) in enumerate(tiles):
            if a is None: continue
            x, y = 10 + (i % 2) * (S + 10), 30 + (i // 2) * (S + 30)
            im.paste(Image.fromarray(AP.hillshade(a, 30.0)).resize((S, S), Image.NEAREST), (x, y))
            dr.text((x + 4, y - 16), f"{name}  {lab}, 30 m, 3.84 km, 1 cell = 4 px", fill=(235, 235, 235))
        im.save(out / fn, quality=90)
    g = lambda k: drawn.get(k)
    sheet(f"lv30race_{name}_B.jpg", (("REAL lidar", lid), ("Copernicus 30 m", cop), ("v2-karst 30 m model from 8x8-mean 240 m", g(("v2_karst", "B"))), ("v5 30 m model from 8x8-mean 240 m", g(("v5", "B")))))
    sheet(f"lv30race_{name}_more.jpg", (("REAL lidar", lid), ("v2 (plain) 30 m model from 8x8-mean 240 m", g(("v2_plain", "B"))), ("v2-karst from the WORLD's 240 m", g(("v2_karst", "A"))), ("v5 from the WORLD's 240 m", g(("v5", "A")))))
    print(name, "done", flush=True)
cols = ["copernicus_30m", "B_240m_upsampled_only", "v2_karst_from_B", "v2_plain_from_B", "v5_from_B", "v2_karst_from_A", "v2_plain_from_A", "v5_from_A"]
for key, title in (("height_err_rms_m", "height error against lidar, RMS m"), ("height_err_median_abs_m", "height error against lidar, median abs m"),
                   ("corr_relief_under_240m", "correlation with lidar of relief under 240 m"), ("pct_over_30deg", "ground over 30 deg, % (lidar first)"),
                   ("relief_under_240m_rms_m", "relief under 240 m, RMS m (lidar first)")):
    print(f"\n{title}\n| place | " + ("lidar | " if "lidar first" in title else "") + " | ".join(cols) + " |")
    for n, r in res.items():
        print(f"| {n} | " + (f"{r['lidar'][key]} | " if "lidar first" in title else "") + " | ".join(str(r[c].get(key, "fail")) for c in cols) + " |")
