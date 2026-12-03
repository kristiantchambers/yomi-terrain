"""Scratch: the v2-karst 30 m model called directly (the streamer's unified_ane arithmetic, copied), with the things the
streamer leaves out switchable: the strata/talus post-pass (off here unless asked), the blur cue v2 was trained with
(blur plane + scale_eff), and climate (v2's conditioning). Inputs A (the world's 240 m) and B (8x8 means of 30 m)."""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path("/Users/krisalberic/Code/yomi-terrain"); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "stage_f"))
import rasterio
from scipy import ndimage
from PIL import Image, ImageDraw
import atlas_pilgrim as AP
import stage_f.lv30_inputs as L30
from stage_f import infinite_streamer as IS

EXPORTS = {"v2_karst": ROOT / "build/exports/lv30_v2_karst_ane", "v5": ROOT / "build/exports/lv30_v5_s1_ane"}
MODELS = {k: IS.ANELevelModel(p) for k, p in EXPORTS.items()}
META = {k: json.loads((p / "level.json").read_text()) for k, p in EXPORTS.items()}

def lv30(tag, s240, fam, blur_s=0.0, clim=None, seed=42):
    return lv30_full(tag, s240, fam, blur_s, clim, seed)[64:192, 64:192]


def lv30_full(tag, s240, fam, blur_s=0.0, clim=None, seed=42):
    m, net = META[tag], MODELS[tag]
    s = s240.astype(np.float64); s_mean = float(s.mean())
    sk_pad = L30.up240_np(s - s_mean)
    hp_pad = sk_pad - ndimage.gaussian_filter(sk_pad, float(m.get("hp_cells", 8.0)), mode="mirror")
    s_pad = np.sqrt(np.maximum(ndimage.gaussian_filter(hp_pad * hp_pad, float(m.get("band_cells", 20.0)), mode="mirror"), float(m.get("s_floor", 0.2)) ** 2))
    sl = slice(128, 384)
    sk_w = sk_pad[sl, sl]; h_macro = sk_w + s_mean
    hp_w = np.clip(hp_pad[sl, sl] / float(m.get("hp_div", 50.0)), -30.0, 30.0).astype(np.float32)
    sc_w = float(m["a0"]) * (s_pad[sl, sl] ** float(m["beta"]))
    sc_w = L30.scale_eff(sc_w, blur_s, float(m.get("blur_c1", 0.0)), float(m.get("blur_c2", 0.0)))
    lsc_w = np.clip(np.log(np.maximum(sc_w, 1e-6)) / 3.0, -4.0, 4.0).astype(np.float32)
    sk0_w = np.clip((sk_w - sk_w.mean()) / float(m.get("skel_div", 500.0)), -30.0, 30.0).astype(np.float32)
    log_a = np.log10(np.maximum(L30.area240_m2(s), 1.0))
    dr_w = np.clip(IS._interp64_to_256_center(log_a) / 10.0, 0.0, 2.0).astype(np.float32)
    w240 = ndimage.gaussian_filter((s <= 0.5).astype(np.float64), 1.0, mode="mirror")
    wat_w = np.clip(IS._interp64_to_256_center(w240), 0.0, 1.0).astype(np.float32)
    ones_w = np.ones((256, 256), np.float32); blur_w = np.full((256, 256), blur_s, np.float32)
    fams = m.get("families", L30.FAMILIES); fi = fams.index(fam) if fam in fams else -1
    cv = L30.build_cond_vec_np(amount=0.0, amount_told=False, fam_idx=fi, family_keep=(fi >= 0), is_lidar=1.0, lidar_keep=True)
    if clim is not None:                                   # v2's climate slots, as Pilgrim's lv30_inputs.build_cond_vec_np fills them
        t, sd, p = clim
        cv[2], cv[3], cv[4], cv[5] = (t - 10.0) / 15.0, (sd - 7.0) / 5.0, np.log10(max(p, 0.0) + 100.0) - 3.0, 1.0
    z30 = IS._world_randn_jit(192, 192, 256, 256, np.uint64(seed * 1000033 + 30))
    x = np.stack([z30 * net.sigma, sk0_w, hp_w, lsc_w, dr_w, ones_w, blur_w, wat_w], axis=0)[None]
    y = net.predict(x, cv[None])
    return h_macro + np.asarray(y).reshape(256, 256) * (sc_w * float(m["y_scale"]))

out = ROOT / "build/atlas/m2/lv30cue"; out.mkdir(parents=True, exist_ok=True)
race = ROOT / "build/atlas/m2/lv30race"
t, origin = AP.world_table()
P = json.loads((ROOT / "build/atlas/m2/places.json").read_text())
NR = json.loads((ROOT / "build/atlas/m2/near/near.json").read_text())
C, res = 9600.0, {}
d = rasterio.open(AP.COP240)
for name in sys.argv[1:]:
    wx0, wz0 = NR[name]["window_corner_world_m"]; cx, cz = wx0 + 1920.0, wz0 + 1920.0
    lift = P[name]["lift_m"]; fam = AP.TRUE_FAMILY[name]; clim = NR[name]["climate_told_T_sigma_P"]
    X, Z = np.meshgrid(cx - C + (np.arange(80) + 0.5) * 240.0, cz - C + (np.arange(80) + 0.5) * 240.0)
    la, lo = AP.latlon(t, origin, X, Z)
    col, row = ~d.transform * (lo.ravel(), la.ravel())
    r0, c0 = int(np.floor(row.min())) - 2, int(np.floor(col.min())) - 2
    arr = d.read(1, window=rasterio.windows.Window(c0, r0, int(np.ceil(col.max())) + 3 - c0, int(np.ceil(row.max())) + 3 - r0)).astype(np.float64)
    A = (ndimage.map_coordinates(arr, [row - 0.5 - r0, col - 0.5 - c0], order=1, mode="nearest").reshape(X.shape) + lift)[8:72, 8:72]
    X3, Z3 = np.meshgrid(cx - C + (np.arange(640) + 0.5) * 30.0, cz - C + (np.arange(640) + 0.5) * 30.0)
    la3, lo3 = AP.latlon(t, origin, X3, Z3)
    c30 = AP.copernicus(la3, lo3) + lift
    B = c30.reshape(80, 8, 80, 8).mean(axis=(1, 3))[8:72, 8:72]
    real7 = np.load(ROOT / "build/atlas/m2/near" / name / "real_7.5.npy").astype(np.float64)
    lid = real7.reshape(128, 4, 128, 4).mean(axis=(1, 3)); cop = c30[256:384, 256:384]
    hp = lambda a: (a - ndimage.gaussian_filter(a, 4.0))[8:-8, 8:-8]
    def score(a):
        e = (a - a.mean()) - (lid - lid.mean())
        return {"pct_over_30deg": AP.near_measures(a, 30.0)["pct_over_30deg"], "pct_over_45deg": AP.near_measures(a, 30.0)["pct_over_45deg"],
                "relief_under_240m_rms_m": round(float(hp(a).std()), 2), "height_err_rms_m": round(float(e.std()), 1),
                "corr_relief_under_240m": round(float(np.corrcoef(hp(a).ravel(), hp(lid).ravel())[0, 1]), 3)}
    arms = {"v2 A plain": ("v2_karst", A, 0.0, None), "v2 A blur .30": ("v2_karst", A, 0.30, None), "v2 A blur .45": ("v2_karst", A, 0.45, None),
            "v2 A blur .60": ("v2_karst", A, 0.60, None), "v2 A blur .45 +climate": ("v2_karst", A, 0.45, clim), "v2 A +climate": ("v2_karst", A, 0.0, clim),
            "v2 B plain": ("v2_karst", B, 0.0, None), "v2 B +climate": ("v2_karst", B, 0.0, clim), "v5 A plain": ("v5", A, 0.0, None), "v5 B plain": ("v5", B, 0.0, None)}
    r = {"family": fam, "climate": clim, "lidar": score(lid), "copernicus_30m": score(cop)}; drawn = {}
    for k, (tag, g, bl, cl) in arms.items():
        drawn[k] = lv30(tag, g, fam, bl, cl); r[k] = score(drawn[k])
    old = np.load(race / f"{name}_v2_karst_B_30.npy").astype(np.float64)       # the streamer's own run of the same thing
    r["direct_vs_streamer_v2_B_max_abs_m"] = round(float(np.abs(old - drawn["v2 B plain"]).max()), 3)
    res[name] = r; (out / "lv30cue.json").write_text(json.dumps(res, indent=1))
    S = 512; im = Image.new("RGB", (2 * S + 30, 2 * (S + 30) + 20), (24, 24, 24)); dr = ImageDraw.Draw(im)
    for i, (lab, a) in enumerate((("REAL lidar", lid), ("v2-karst from the WORLD's 240 m, as fed today", drawn["v2 A plain"]),
                                  ("v2-karst from the WORLD's 240 m, told blur 0.45", drawn["v2 A blur .45"]), ("v2-karst from 8x8-mean 240 m", drawn["v2 B plain"]))):
        x, y = 10 + (i % 2) * (S + 10), 30 + (i // 2) * (S + 30)
        im.paste(Image.fromarray(AP.hillshade(a, 30.0)).resize((S, S), Image.NEAREST), (x, y))
        dr.text((x + 4, y - 16), f"{name}  {lab}, 30 m, 3.84 km, 1 cell = 4 px", fill=(235, 235, 235))
    im.save(out / f"lv30cue_{name}.jpg", quality=90)
    print(name, "direct vs streamer (v2, B):", r["direct_vs_streamer_v2_B_max_abs_m"], "m max", flush=True)
if not res:
    keys = []
else:
    keys = ["lidar", "copernicus_30m"] + list(arms)
for key, title in () if not res else (("relief_under_240m_rms_m", "relief under 240 m, RMS m"), ("pct_over_30deg", "ground over 30 deg, %"), ("height_err_rms_m", "height error against lidar, RMS m"), ("corr_relief_under_240m", "correlation with lidar of relief under 240 m")):
    print(f"\n{title}\n| place | " + " | ".join(keys) + " |")
    for n, r in res.items():
        print(f"| {n} | " + " | ".join(str(r[k].get(key)) for k in keys) + " |")
