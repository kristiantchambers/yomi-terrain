"""Scratch: the exam's protocol at my own lidar places. A 7.68 km tile inside the 30 m lidar square of `level30`; the
240 m box is the exact 8x8 mean of the lidar where lidar covers it and mean-matched Copernicus means in the ring (as
lv30_data.pack_lidar_tile does). Beside it: the box from Copernicus means only (B) and from the world's mosaic (A)."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path("/Users/krisalberic/Code/yomi-terrain"); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "stage_f")); sys.path.insert(0, str(ROOT / "build/atlas/m2/run"))
import rasterio
from scipy import ndimage
from PIL import Image, ImageDraw
import atlas_pilgrim as AP
import stage_f.lv30_inputs as L30
names = sys.argv[1:]; sys.argv = [sys.argv[0]]
import lv30cue as Q
Q.EXPORTS["v2_plain"] = Path("/Users/krisalberic/Code/Pilgrim/build/tdrt/lv30-v2-models")
Q.MODELS["v2_plain"] = Q.IS.ANELevelModel(Q.EXPORTS["v2_plain"]); Q.META["v2_plain"] = json.loads((Q.EXPORTS["v2_plain"] / "level.json").read_text())
out = ROOT / "build/atlas/m2/exam_dhp"
t, origin = AP.world_table()
P = json.loads((ROOT / "build/atlas/m2/places.json").read_text())
NR = json.loads((ROOT / "build/atlas/m2/near/near.json").read_text())
d = rasterio.open(AP.COP240)
hp = lambda a: (a - ndimage.gaussian_filter(a, 4.0))[8:-8, 8:-8]
res = {}
for name in names:
    p = P[name]; lid_sq = np.load(ROOT / "build/atlas/m2/level30" / name / "real30.npy").astype(np.float64)
    n, step = 320, 30.0; o = (n - lid_sq.shape[0]) // 2
    x0 = np.floor((p["world_x_m"] - 0.5 * n * step) / step) * step + 0.5 * step
    z0 = np.floor((p["world_z_m"] - 0.5 * n * step) / step) * step + 0.5 * step
    lift = p["lift_m"]; fam = AP.TRUE_FAMILY[name]; clim = NR[name]["climate_told_T_sigma_P"]
    j = np.arange(-96, 416)                                            # the 512 cells of 30 m under the 64x64 box
    X, Z = np.meshgrid(x0 + step * j, z0 + step * j)
    la, lo = AP.latlon(t, origin, X, Z)
    c30 = AP.copernicus(la, lo) + lift
    B = c30.reshape(64, 8, 64, 8).mean(axis=(1, 3))
    lid512 = np.full((512, 512), np.nan); lid512[96 + o:96 + n - o, 96 + o:96 + n - o] = lid_sq
    with np.errstate(all="ignore"):
        Lm = lid512.reshape(64, 8, 64, 8)
        ok = np.isfinite(Lm).all(axis=(1, 3)); Lm = Lm.mean(axis=(1, 3))
    shift = float(np.median((Lm - B)[ok]))                              # the ring's datum matched to the lidar
    Lbox = np.where(ok, Lm, B + shift)
    col, row = ~d.transform * (lo.ravel(), la.ravel())                  # A: the mosaic read at the 64 cell centres
    X2, Z2 = np.meshgrid(x0 - 15.0 + step * (-96) + (np.arange(64) + 0.5) * 240.0, z0 - 15.0 + step * (-96) + (np.arange(64) + 0.5) * 240.0)
    la2, lo2 = AP.latlon(t, origin, X2, Z2); col, row = ~d.transform * (lo2.ravel(), la2.ravel())
    r0, c0 = int(np.floor(row.min())) - 2, int(np.floor(col.min())) - 2
    arr = d.read(1, window=rasterio.windows.Window(c0, r0, int(np.ceil(col.max())) + 3 - c0, int(np.ceil(row.max())) + 3 - r0)).astype(np.float64)
    A = ndimage.map_coordinates(arr, [row - 0.5 - r0, col - 0.5 - c0], order=1, mode="nearest").reshape(64, 64) + lift
    truth = lid512[128:384, 128:384]; assert np.isfinite(truth).all(), name
    cop = c30[128:384, 128:384]
    up = lambda s: (L30.up240_np(s - s.mean()) + s.mean())[128:384, 128:384]
    def sc(a):
        e = (a - a.mean()) - (truth - truth.mean())
        return {"height_err_rms_m": round(float(e.std()), 1), "relief_under_240m_ratio": round(float(hp(a).std() / hp(truth).std()), 3),
                "corr_relief_under_240m": round(float(np.corrcoef(hp(a).ravel(), hp(truth).ravel())[0, 1]), 3),
                "over30": round(float((np.degrees(np.arctan(np.hypot(*np.gradient(a, 30.0)))) > 30).mean() * 100), 1)}
    dr_ = {}
    for tag in ("v2_plain", "v2_karst", "v5"):
        for inp, g in (("lidar_mean", Lbox), ("B", B), ("A", A)):
            dr_[(tag, inp)] = Q.lv30_full(tag, g, fam, 0.0, None if tag == "v5" else clim)
    r = {"family": fam, "lidar_blocks_in_box": int(ok.sum()), "ring_shift_m": round(shift, 1), "truth_over30": sc(truth)["over30"],
         "truth_relief_under_240m_rms_m": round(float(hp(truth).std()), 2), "copernicus_30m": sc(cop), "lidar_mean_240_enlarged": sc(up(Lbox))}
    for k, a in dr_.items(): r[f"{k[0]}_from_{k[1]}"] = sc(a)
    res[name] = r; (out / "exam_dhp.json").write_text(json.dumps(res, indent=1))
    S = 256
    def sheet(fn, title, tiles):
        im = Image.new("RGB", (4 * S + 50, S + 50), (24, 24, 24)); dw = ImageDraw.Draw(im)
        for k, (lab, a) in enumerate(tiles):
            im.paste(Image.fromarray(AP.hillshade(a, 30.0)), (10 + k * (S + 10), 40)); dw.text((12 + k * (S + 10), 24), lab, fill=(235, 235, 235))
        dw.text((12, 6), f"{name} ({fam}): {title}, 30 m, 7.68 km, 1 px = 1 cell", fill=(235, 235, 235)); im.save(out / fn, quality=92)
    sheet(f"examway_{name}_1.jpg", "the exam's way and two real inputs", (("REAL lidar", truth), ("v2: 240 m = 8x8 means of the LIDAR (exam's way)", dr_[("v2_plain", "lidar_mean")]),
          ("v2: 240 m = 8x8 means of Copernicus 30 m", dr_[("v2_plain", "B")]), ("v2: the WORLD's stored 240 m", dr_[("v2_plain", "A")])))
    sheet(f"examway_{name}_2.jpg", "what the model is given, and Copernicus", (("REAL lidar", truth), ("given: 240 m lidar means, enlarged", up(Lbox)),
          ("Copernicus 30 m", cop), ("v5: 240 m = 8x8 means of the LIDAR", dr_[("v5", "lidar_mean")])))
    print(name, "done", flush=True)
keys = ["copernicus_30m", "lidar_mean_240_enlarged"] + [f"{a}_from_{b}" for b in ("lidar_mean", "B", "A") for a in ("v2_plain", "v2_karst", "v5")]
for key in ("corr_relief_under_240m", "relief_under_240m_ratio", "height_err_rms_m", "over30"):
    print(f"\n{key}\n| place | truth | " + " | ".join(keys) + " |")
    for nme, r in res.items():
        print(f"| {nme} | {r['truth_over30'] if key == 'over30' else ''} | " + " | ".join(str(r[k][key]) for k in keys) + " |")
