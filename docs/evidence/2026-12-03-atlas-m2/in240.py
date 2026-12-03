"""Scratch: is the world's stored 240 m ground the kind of 240 m the 30 m model was trained on? Same v5 chain twice:
A = 240 m read from cop240_global.tif (what the world's store was baked from); B = 240 m as 8x8 block means of Copernicus 30 m."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path("/Users/krisalberic/Code/yomi-terrain"); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "stage_f"))
import rasterio
from scipy import ndimage
from PIL import Image, ImageDraw
import atlas_pilgrim as AP
from stage_f import atlas_exam as AE
from stage_f import hybrid_hydro as HH
from stage_f.infinite_streamer import InfiniteTerrainStreamer

out = ROOT / "build/atlas/m2/in240"
t, origin = AP.world_table()
P = json.loads((ROOT / "build/atlas/m2/places.json").read_text())
NR = json.loads((ROOT / "build/atlas/m2/near/near.json").read_text())
near_dir = ROOT / "build/atlas/m2/near"; bake = ROOT / "build/atlas/m2/bakeoff"
C, S, res = 9600.0, 512, {}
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
    hp = lambda a: a - ndimage.gaussian_filter(a, 2.0)
    r = {"240m_grids": {"A_minus_B_rms_m": round(float((A - B).std()), 1), "A_minus_B_mean_m": round(float((A - B).mean()), 1),
                        "relief_under_about_1km_rms_m_A": round(float(hp(A)[4:-4, 4:-4].std()), 1),
                        "relief_under_about_1km_rms_m_B": round(float(hp(B)[4:-4, 4:-4].std()), 1)}}
    real7 = np.load(near_dir / name / "real_7.5.npy").astype(np.float64)
    b4 = lambda a: a.reshape(128, 4, 128, 4).mean(axis=(1, 3))
    lid30 = b4(real7)
    dif = lambda a, b: round(float(((a - a.mean()) - (b - b.mean())).std()), 1)
    drawn = {}
    for tag, g in (("A_world_240m", A), ("B_blockmean_240m", B)):
        src = AE.RealGround(np.zeros((8, 8)), fam); src.h240 = g.astype(np.float32)
        st = InfiniteTerrainStreamer(earth_source=src, seed=42, mode_30m="unified_ane", g2_mode="ane", as_trained_inputs=True)
        tile30 = np.asarray(st._get_30_tile(1, 1), dtype=np.float64)
        _, acc = HH.pf_d8_acc_jit(np.ascontiguousarray(tile30))
        st.set_refined(30.0, tile30, 192 * 30.0, 192 * 30.0, log10_area_m2=np.log10(np.maximum(acc * 900.0, 900.0)))
        h7 = st.query_region(7.5, C - 1920.0, C - 1920.0, 512, 512).astype(np.float64)
        drawn[tag] = h7
        m30 = tile30[64:192, 64:192]
        r[tag] = {"30m": {**AP.near_measures(m30, 30.0), "height_diff_rms_m": dif(m30, lid30)},
                  "7.5m": {**AP.near_measures(h7, 7.5), "height_diff_rms_m": dif(h7, real7)}}
    c30w = c30[256:384, 256:384]
    r["lidar"] = {"30m": AP.near_measures(lid30, 30.0), "7.5m": AP.near_measures(real7, 7.5)}
    r["copernicus_30m"] = {"30m": {**AP.near_measures(c30w, 30.0), "height_diff_rms_m": dif(c30w, lid30)}}
    res[name] = r
    oncop = np.load(bake / f"{name}_v5_ours_7.5.npy").astype(np.float64)
    sheet = Image.new("RGB", (2 * S + 30, 2 * (S + 30) + 20), (24, 24, 24)); dr = ImageDraw.Draw(sheet)
    tiles = (("REAL lidar", real7), ("v5 from the WORLD's 240 m ground", drawn["A_world_240m"]),
             ("v5 from 240 m = 8x8 means of Copernicus 30 m", drawn["B_blockmean_240m"]), ("v5 finer models on Copernicus 30 m", oncop))
    for i, (lab, a) in enumerate(tiles):
        x, y = 10 + (i % 2) * (S + 10), 30 + (i // 2) * (S + 30)
        sheet.paste(Image.fromarray(AP.hillshade(a, 7.5)), (x, y))
        dr.text((x + 4, y - 16), f"{name}  {lab}, 7.5 m, 3.84 km, 1 px = 1 cell", fill=(235, 235, 235))
    sheet.save(out / f"in240_{name}_7.5.jpg", quality=90)
    # the two 240 m grids themselves, 19.2 km, 1 cell = 6 px
    g = Image.new("RGB", (2 * 480 + 30, 480 + 50), (24, 24, 24)); dg = ImageDraw.Draw(g)
    for i, (lab, a) in enumerate((("the WORLD's 240 m ground (cop240_global.tif)", A), ("8x8 means of Copernicus 30 m", B))):
        im = Image.fromarray(AP.hillshade(a, 240.0)).resize((480, 480), Image.NEAREST)
        g.paste(im, (10 + i * 490, 40)); dg.text((14 + i * 490, 22), f"{name}  {lab}, 240 m, 19.2 km, 1 cell = 6 px", fill=(235, 235, 235))
    g.save(out / f"in240_{name}_grids.jpg", quality=90)
    (out / "in240.json").write_text(json.dumps(res, indent=1))
    print(name, json.dumps(r["240m_grids"]), flush=True)
print("| place | over 30 deg at 30 m: lidar / Copernicus 30 / from world 240 / from block-mean 240 (%) | height diff from lidar at 30 m: Copernicus / world 240 / block-mean 240 (m) | at 7.5 m over 45 deg: lidar / world 240 / block-mean 240 (%) |")
for n, r in res.items():
    a, b, l, c = r["A_world_240m"], r["B_blockmean_240m"], r["lidar"], r["copernicus_30m"]
    print(f"| {n} | {l['30m']['pct_over_30deg']} / {c['30m']['pct_over_30deg']} / {a['30m']['pct_over_30deg']} / {b['30m']['pct_over_30deg']} | {c['30m']['height_diff_rms_m']} / {a['30m']['height_diff_rms_m']} / {b['30m']['height_diff_rms_m']} | {l['7.5m']['pct_over_45deg']} / {a['7.5m']['pct_over_45deg']} / {b['7.5m']['pct_over_45deg']} |")
