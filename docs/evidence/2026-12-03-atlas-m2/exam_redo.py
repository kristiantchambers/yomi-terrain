"""Scratch: the 30 m exam's own held-out windows (build/stage_f_fixtures/exam30_windows.npz: 240 m input = exact 8x8 mean
of the truth) through my direct caller, shown as plain clay beside the truth at 1 px = 1 cell. What does "exam quality"
look like, and does my caller reach it?"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path("/Users/krisalberic/Code/yomi-terrain"); sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "stage_f")); sys.path.insert(0, str(ROOT / "build/atlas/m2/run"))
from scipy import ndimage
from PIL import Image, ImageDraw
import atlas_pilgrim as AP
import stage_f.lv30_inputs as L30
sys.argv = [sys.argv[0]]                      # lv30cue's place loop then does nothing
import lv30cue as Q
Q.EXPORTS["v2_plain"] = Path("/Users/krisalberic/Code/Pilgrim/build/tdrt/lv30-v2-models")
Q.MODELS["v2_plain"] = Q.IS.ANELevelModel(Q.EXPORTS["v2_plain"]); Q.META["v2_plain"] = json.loads((Q.EXPORTS["v2_plain"] / "level.json").read_text())
out = ROOT / "build/atlas/m2/exam_redo"
z = np.load(ROOT / "build/stage_f_fixtures/exam30_windows.npz", allow_pickle=True)
meta = json.loads(str(z["meta"]))
hp = lambda a: (a - ndimage.gaussian_filter(a, 4.0))[8:-8, 8:-8]
rows = []
for m in meta:
    i = m["idx"]; s240 = z[f"s240_{i}"].astype(np.float64); g30 = z[f"g30_{i}"].astype(np.float64)
    fam = m.get("family") or ""; clim = m.get("climate")
    clim = clim if clim and np.all(np.isfinite(clim)) else None
    up = (L30.up240_np(s240 - s240.mean()) + s240.mean())[128:384, 128:384]
    # lv30 returns [64:192]; call the arithmetic for the whole tile by temporarily widening the crop
    def whole(tag, cl):
        full = Q.lv30.__wrapped__(tag, s240, fam, 0.0, cl) if hasattr(Q.lv30, "__wrapped__") else None
        return full
    r = {"idx": i, "tag": m["tag"], "family": fam, "is_lidar": m.get("is_lidar"), "over35_truth": m["stats"]["over35"]}
    d = {}
    for tag, cl in (("v2_plain", clim), ("v2_karst", clim), ("v5", None)):
        d[tag] = Q.lv30_full(tag, s240, fam, 0.0, cl)
    def sc(a):
        e = a - g30
        return {"height_err_rms_m": round(float(e.std()), 2), "relief_under_240m_ratio": round(float(hp(a).std() / max(hp(g30).std(), 1e-6)), 3),
                "corr_relief_under_240m": round(float(np.corrcoef(hp(a).ravel(), hp(g30).ravel())[0, 1]), 3),
                "over30": round(float((np.degrees(np.arctan(np.hypot(*np.gradient(a, 30.0)))) > 30).mean() * 100), 2)}
    r["truth"] = {"relief_under_240m_rms_m": round(float(hp(g30).std()), 2), "over30": sc(g30)["over30"]}
    r["upsample_only"] = sc(up)
    for tag in d: r[tag] = sc(d[tag])
    rows.append(r)
    S = 256
    im = Image.new("RGB", (4 * S + 50, S + 50), (24, 24, 24)); dr = ImageDraw.Draw(im)
    for k, (lab, a) in enumerate((("REAL (truth)", g30), ("what the model is given: 240 m, smoothly enlarged", up), ("v2 30 m model (exam's student)", d["v2_plain"]), ("v5 30 m model", d["v5"]))):
        im.paste(Image.fromarray(AP.hillshade(a, 30.0)), (10 + k * (S + 10), 40))
        dr.text((12 + k * (S + 10), 24), lab, fill=(235, 235, 235))
    dr.text((12, 6), f"exam window {i}: {m['tag']} ({fam or 'no family'}), 30 m, 7.68 km, 1 px = 1 cell", fill=(235, 235, 235))
    im.save(out / f"exam_{i:02d}.png")
(out / "exam_redo.json").write_text(json.dumps(rows, indent=1))
print("| idx | window | truth relief<240m (m) | over30 truth/v2/v5 (%) | relief ratio: upsample / v2 / v2-karst / v5 | height err RMS (m): upsample / v2 / v2-karst / v5 | corr fine relief: v2 / v5 |")
for r in rows:
    print(f"| {r['idx']} | {r['tag'][:28]} | {r['truth']['relief_under_240m_rms_m']} | {r['truth']['over30']} / {r['v2_plain']['over30']} / {r['v5']['over30']} | "
          f"{r['upsample_only']['relief_under_240m_ratio']} / {r['v2_plain']['relief_under_240m_ratio']} / {r['v2_karst']['relief_under_240m_ratio']} / {r['v5']['relief_under_240m_ratio']} | "
          f"{r['upsample_only']['height_err_rms_m']} / {r['v2_plain']['height_err_rms_m']} / {r['v2_karst']['height_err_rms_m']} / {r['v5']['height_err_rms_m']} | {r['v2_plain']['corr_relief_under_240m']} / {r['v5']['corr_relief_under_240m']} |")
med = lambda f: round(float(np.median([f(r) for r in rows])), 3)
print("medians: relief ratio v2", med(lambda r: r["v2_plain"]["relief_under_240m_ratio"]), "v5", med(lambda r: r["v5"]["relief_under_240m_ratio"]),
      "| height err: upsample", med(lambda r: r["upsample_only"]["height_err_rms_m"]), "v2", med(lambda r: r["v2_plain"]["height_err_rms_m"]), "v5", med(lambda r: r["v5"]["height_err_rms_m"]),
      "| corr v2", med(lambda r: r["v2_plain"]["corr_relief_under_240m"]), "v5", med(lambda r: r["v5"]["corr_relief_under_240m"]))
