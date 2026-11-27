#!/usr/bin/env python3
"""The exam a 7.5 m model sits before it is adopted (the master plan, docs/systems/terrain-model.md step 5): its ground
drawn on Copernicus where lidar tells the truth, scored on what November's tests found wrong
(docs/evidence/2026-11-18-model-ceiling). A model is adopted on this and the owner's pick of its pictures, never on a
training error.

What it draws on (exam_windows.npz, beside this file):
- 24 squares of 1.5 km on 12 USGS 3DEP 1 m tiles (the Colorado Plateau's rims, plateaus, slickrock and badlands, the
  Sierra's granite, the Palouse, Maine): the lidar as 7.5 m means, the Copernicus the game reads there (30 m cells over
  the 6 km about it), and the landform and climate the world holds for the place;
- the Grand Canyon tile the trainers held out: USGS's 10 m survey at 7.5 m over 5.4 km, Copernicus over 13.92 km.
The squares are held-out ground (held_out_ground.json, level "exam"): no training pack takes a window near them. Several
lie within 8 km of a site the earlier rounds trained on (the file's nearest_training_site_km), so today's models may
have seen them.

What it scores (drawn over real, 1 the real ground's):
  amount   the relief under 30 m, by window and by 240 m patch: the median, the windows within 20 %, the slope in logs
           (1: the model follows the place), the smoothest and the roughest quarter of patches
  flats    the real flats' roughness
  steep    the ground over 45 degrees, on the windows where the real has 3 % or more
  breaks   edge_measures.measures: how peaked the curvature is, and how much of the sharpest tenth lies in lines
  canyon   the held-out tile: cliff pieces a km2 and the cliff ground in runs over 1 km, beside the survey's
  look     a distance between the drawn and the real patches' forms: KID's estimator on eight measures of a 480 m
           patch, 0 where they are alike
  seconds  the bench's time a window (its start and the models' load included)

    python3 runtime/tdrt/tools/train/exam.py build/tdrt/fix75v2-cd-a100-s8000-models
    python3 runtime/tdrt/tools/train/exam.py build/tdrt/fix75v2-r1-s12-g1-models --steps 40 --guide 2 --name teacher-g2
    python3 runtime/tdrt/tools/train/exam.py --grounds drawn.npz --name step-40000     # grounds drawn elsewhere (a VM)
    python3 runtime/tdrt/tools/train/exam.py --sheet NAME [NAME ...]                    # the lidar beside those runs
Out: build/td-train/exam/<name>.json, <name>-grounds.npz (each window's drawn 200 x 200 cells, "canyon" 720 x 720), and
--sheet's sheet.jpg. A run takes about three minutes for a one-step model."""
import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
sys.path.insert(0, str(HERE))
import edge_measures  # noqa: E402
import hygiene as HYG  # noqa: E402

FIX = HYG.resolve_fixture("exam_windows.npz", HERE)
OUT = HERE.parent / "build/td-train/exam"
DX = 7.5
SQ = slice(300, 500)                    # the lidar square on the bench's 6 km (800 cells; its wall window 64..704)
BOX = slice(504, 1224)                  # the canyon tile's measured 5.4 km in the bench's 1,728-cell wall window
TARGETS = {"windows_within_20_percent": 20, "flats": (0.9, 1.1), "canyon_pieces_x_survey": 2.0}   # round A's


def fixture():
    z = np.load(FIX)
    meta = json.loads(z["meta"].item())
    st = meta["steps_m"]
    wins = [dict(m, real7=m["real7_base"] + z[f"real7_{i}"].astype(np.float64) * st["real7"], g30=m["g30_base"] + z[f"g30_{i}"].astype(np.float64) * st["g30"])
            for i, m in enumerate(meta["windows"])]
    c = meta["canyon"]
    canyon = dict(c, cop30=c["cop30_base"] + z["canyon_cop30"].astype(np.float64) * st["canyon"], survey7=c["survey7_base"] + z["canyon_survey7"].astype(np.float64) * st["canyon"])
    return wins, canyon


# ---- the measures (numpy alone: a trainer on a VM imports them) ----

def hp(x):
    """The relief under 30 m at 7.5 m: the height less its 15 m Gaussian."""
    return x - nd.gaussian_filter(x, 2.0)


def under(h):
    return float(np.sqrt((hp(h)[12:-12, 12:-12] ** 2).mean()))


def slope_deg(h):
    gy, gx = np.gradient(h, DX)
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def window_scores(drawn, real):
    r = {"under_30m_m": [round(under(drawn), 3), round(under(real), 3)]}
    r["amount"] = round(r["under_30m_m"][0] / r["under_30m_m"][1], 3)
    gy, gx = np.gradient(nd.gaussian_filter(real, 4.0), DX)
    flat = np.hypot(gx, gy) < np.tan(np.radians(8.0))
    if flat.mean() > 0.05:
        r["flats"] = round(float(np.sqrt((hp(drawn)[flat] ** 2).mean()) / np.sqrt((hp(real)[flat] ** 2).mean())), 3)
    s, sr = slope_deg(drawn), slope_deg(real)
    r["over45_pct"] = [round(float((s > 45).mean() * 100), 2), round(float((sr > 45).mean() * 100), 2)]
    hd, hr = hp(drawn), hp(real)
    r["patches_m"] = [[round(float(np.sqrt((hd[i:i + 32, j:j + 32] ** 2).mean())), 3), round(float(np.sqrt((hr[i:i + 32, j:j + 32] ** 2).mean())), 3)]
                      for i in range(4, 165, 32) for j in range(4, 165, 32)]
    d, t = edge_measures.measures(drawn, DX), edge_measures.measures(real, DX)
    r["curvature_peak"] = round(d[1] / t[1], 3)
    if t[2] > 1e-6:
        r["breaks_in_lines"] = round(d[2] / t[2], 3)
    return r


def cliffs(h):
    """A ground's cliffs on its own forms (the 19 Nov baseline's): ground over 50 degrees in 8-connected pieces."""
    s = slope_deg(h)
    cl, k = nd.label(s > 50, structure=np.ones((3, 3)))
    if not k:
        return {"pieces_per_km2": 0.0, "pct_in_runs_over_1km": 0, "over45_pct": round(float((s > 45).mean() * 100), 1)}
    cnt = nd.sum(np.ones_like(h), cl, index=np.arange(1, k + 1))
    length = np.array([max(o[0].stop - o[0].start, o[1].stop - o[1].start) * DX for o in nd.find_objects(cl)])
    flat = slope_deg(nd.gaussian_filter(h, 4.0)) < 8
    return {"pieces_per_km2": round(k / (h.shape[0] * DX / 1000.0) ** 2, 1), "pct_in_runs_over_1km": round(float(cnt[length >= 1000].sum() / cnt.sum() * 100)),
            "over45_pct": round(float((s > 45).mean() * 100), 1), "relief_under_30m_m": round(float(hp(h)[24:-24, 24:-24].std()), 2),
            "flat_roughness_m": round(float(hp(h)[flat].std()), 2) if flat.any() else None}


def patch_forms(h):
    """Eight measures of one 64-cell (480 m) patch: its relief in four bands (logs), its slopes, how peaked its curvature."""
    f = [np.log((nd.gaussian_filter(h, lo / DX / 2) - nd.gaussian_filter(h, hi / DX / 2))[8:-8, 8:-8].std() + 0.01) for lo, hi in ((15, 30), (30, 60), (60, 120), (120, 240))]
    s = slope_deg(h)
    lap = np.abs(nd.laplace(h))
    return f + [float(np.percentile(s, 50)), float(np.percentile(s, 90)), float(np.percentile(s, 99)),
                float(np.sort(lap.ravel())[::-1][:lap.size // 20].sum() / max(lap.sum(), 1e-12))]


def kid(x, y):
    """KID's estimator (the unbiased squared MMD, cubic kernel) between two sets of measures, each in the units of y's spread."""
    mu, sd = y.mean(0), y.std(0) + 1e-9
    x, y = (x - mu) / sd, (y - mu) / sd
    k = lambda a, b: (a @ b.T / a.shape[1] + 1.0) ** 3
    kxx, kyy, kxy = k(x, x), k(y, y), k(x, y)
    n, m = len(x), len(y)
    return float((kxx.sum() - np.trace(kxx)) / (n * (n - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1)) - 2 * kxy.mean())


def score(grounds, wins, canyon):
    """grounds: {window key: its drawn 200 x 200 cells; "canyon": 720 x 720}. The record the table prints."""
    by, fd, fr = {}, [], []
    for w in wins:
        d = np.asarray(grounds[w["key"]], np.float64)
        by[w["key"]] = dict(window_scores(d, w["real7"]), land=w["land"])
        for i in (4, 68, 132):
            for j in (4, 68, 132):
                fd.append(patch_forms(d[i:i + 64, j:j + 64])); fr.append(patch_forms(w["real7"][i:i + 64, j:j + 64]))
    a = np.array([v["amount"] for v in by.values()])
    td, re = np.array([v["under_30m_m"][0] for v in by.values()]), np.array([v["under_30m_m"][1] for v in by.values()])
    fl = np.array([v["flats"] for v in by.values() if "flats" in v])
    pt = np.array([p for v in by.values() for p in v["patches_m"]])
    lo, hi = np.percentile(pt[:, 1], [25, 75])
    steep = [v for v in by.values() if v["over45_pct"][1] >= 3.0]
    s = {"windows": len(by),
         "amount": {"median": round(float(np.median(a)), 2), "range": [round(float(a.min()), 2), round(float(a.max()), 2)],
                    "windows_within_20_percent": int((np.abs(np.log(a)) < np.log(1.2)).sum()), "slope_in_logs": round(float(np.polyfit(np.log(re), np.log(td), 1)[0]), 2),
                    "patches": {"n": int(len(pt)), "slope_in_logs": round(float(np.polyfit(np.log(pt[:, 1]), np.log(pt[:, 0]), 1)[0]), 2),
                                "smoothest_quarter": round(float(np.median(pt[pt[:, 1] <= lo, 0] / pt[pt[:, 1] <= lo, 1])), 2),
                                "roughest_quarter": round(float(np.median(pt[pt[:, 1] >= hi, 0] / pt[pt[:, 1] >= hi, 1])), 2)}},
         "flats": {"median": round(float(np.median(fl)), 2), "windows": int(len(fl))},
         "steep": {"windows": len(steep), "over45_median": round(float(np.median([v["over45_pct"][0] / v["over45_pct"][1] for v in steep])), 2) if steep else None},
         "breaks": {"curvature_peak_median": round(float(np.median([v["curvature_peak"] for v in by.values()])), 2),
                    "in_lines_median": round(float(np.median([v["breaks_in_lines"] for v in by.values() if "breaks_in_lines" in v])), 2)}}
    if "canyon" in grounds:
        d = np.asarray(grounds["canyon"], np.float64)
        s["canyon"] = {"drawn": cliffs(d), "survey": cliffs(canyon["survey7"])}
        s["canyon"]["pieces_x_survey"] = round(s["canyon"]["drawn"]["pieces_per_km2"] / max(s["canyon"]["survey"]["pieces_per_km2"], 1e-9), 2)
        for i in range(8, 720 - 63, 64):
            for j in range(8, 720 - 63, 64):
                fd.append(patch_forms(d[i:i + 64, j:j + 64])); fr.append(patch_forms(canyon["survey7"][i:i + 64, j:j + 64]))
    s["look"] = {"kid": round(kid(np.array(fd), np.array(fr)), 4), "patches": len(fd)}
    c = s.get("canyon", {}).get("pieces_x_survey")
    s["targets_met"] = {"windows_within_20_percent": s["amount"]["windows_within_20_percent"] >= TARGETS["windows_within_20_percent"],
                        "flats": TARGETS["flats"][0] <= s["flats"]["median"] <= TARGETS["flats"][1], "canyon_pieces": None if c is None else c <= TARGETS["canyon_pieces_x_survey"]}
    return {"summary": s, "by_window": by}


# ---- drawing a model folder as the game runs it (the Mac: tdrt_bench) ----

def draw(folder, steps, guide, gpu, wins, canyon, with_canyon=True):
    sys.path.insert(0, str(REPO / "runtime/tdrt/tools/worldplan"))
    import fine_chain_check as F
    # (the game's wall level is the folder's model alone, told the families in its level.json's order)
    labels = json.loads((Path(folder) / "level.json").read_text())["families"]
    env = {k: v for k, v in os.environ.items() if not k.startswith(("TDRT_", "YOMI_"))}
    env.update(TDRT_WALL_FIX=str(Path(folder).resolve()), LANDFORM_LABELS="v3")
    if steps:
        env["TDRT_WALL_FIX_STEPS"] = str(steps)
    if guide:
        env["TDRT_WALL_FIX_GUIDE"] = str(guide)
    if gpu or (steps and not (Path(folder) / "level.json").is_file()) or guide:
        env["TDRT_WALL_FIX_ANE"] = "0"
    grounds, secs = {}, {}
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=OUT) as tmp:
        t = Path(tmp)

        def wall(g30, m, n, label, clim):
            g30.astype(np.float32).tofile(t / "g30.f32")
            t0 = time.time()
            F.bench(["wall", t / "g30.f32", m, 64, 64, n, labels.index(label) if label in labels else -1, t / "w.f32", t / "wg.f32"], dict(env, TDRT_WALL_CLIMATE=clim),
                    timeout=7200)                # (a many-step teacher beside a running game: the canyon tile took over 15 minutes)
            g7 = F.spline_at(g30, 4 * m, DX)
            g7[64:64 + n, 64:64 + n] = np.fromfile(t / "wg.f32", np.float32).reshape(n, n).astype(np.float64) + np.fromfile(t / "w.f32", np.float32).reshape(n, n)
            return g7, time.time() - t0
        for w in wins:
            g7, secs[w["key"]] = wall(w["g30"], 200, 640, w["label"], w["climate_T_sigma_P"])
            grounds[w["key"]] = g7[SQ, SQ].astype(np.float32)
            print(w["key"], "drawn, %.1f s" % secs[w["key"]], flush=True)
        if with_canyon:
            g7, secs["canyon"] = wall(canyon["cop30"], 464, 1728, canyon["label"], canyon["climate_T_sigma_P"])
            grounds["canyon"] = g7[64:1792, 64:1792][BOX, BOX].astype(np.float32)
            print("canyon drawn, %.1f s" % secs["canyon"], flush=True)
    return grounds, secs


def table(name, rec):
    s = rec["summary"]
    a, p = s["amount"], s["amount"]["patches"]
    print(f"== {name}: {s['windows']} windows")
    print(f"amount  median {a['median']:.2f} ({a['range'][0]:.2f} to {a['range'][1]:.2f}), {a['windows_within_20_percent']} of {s['windows']} within 20 %, slope in logs {a['slope_in_logs']:.2f}"
          f" | patches: slope {p['slope_in_logs']:.2f}, the smoothest quarter x{p['smoothest_quarter']:.2f}, the roughest x{p['roughest_quarter']:.2f}")
    print(f"flats   x{s['flats']['median']:.2f} ({s['flats']['windows']} windows) | steep: over 45 degrees x{s['steep']['over45_median']} ({s['steep']['windows']} windows)"
          f" | breaks: curvature peak x{s['breaks']['curvature_peak_median']:.2f}, in lines x{s['breaks']['in_lines_median']:.2f}")
    if "canyon" in s:
        d, t = s["canyon"]["drawn"], s["canyon"]["survey"]
        print(f"canyon  cliff pieces {d['pieces_per_km2']} a km2 (the survey {t['pieces_per_km2']}), {d['pct_in_runs_over_1km']} % in runs over 1 km (the survey {t['pct_in_runs_over_1km']} %),"
              f" over 45 degrees {d['over45_pct']} % ({t['over45_pct']} %), flats' roughness {d['flat_roughness_m']} m ({t['flat_roughness_m']} m)")
    print(f"look    {s['look']['kid']:.4f} ({s['look']['patches']} patches; 0 is alike)" + (f" | seconds a window {s['seconds_median']:.1f}, the canyon tile {s['seconds_canyon']}" if "seconds_median" in s else ""))
    print("targets (round A):", ", ".join(f"{k} {'met' if v else 'not met' if v is not None else 'not scored'}" for k, v in s["targets_met"].items()))
    print("%-22s %-34s %6s %6s %s" % ("window", "land", "amount", "flats", "over 45 %: drawn, real"))
    for k, v in rec["by_window"].items():
        print("%-22s %-34s %6.2f %6s %s" % (k, v["land"][:34], v["amount"], v.get("flats", "-"), v["over45_pct"]))


def sheet(names, keys=("az-x37y400-typical", "az-x38y398-typical", "az-x37y402-mixed", "az-x42y401-mixed", "ut-x50y417-mixed")):
    from PIL import Image, ImageDraw, ImageFont
    wins, _ = fixture()
    runs = [(n, np.load(OUT / f"{n}-grounds.npz"), json.loads((OUT / f"{n}.json").read_text())["by_window"]) for n in names]
    font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 20)

    def shade(x):
        gy, gx = np.gradient(x.astype(np.float64), DX)
        return np.clip((gx * 0.5 + gy * 0.5 + 0.7071) / np.sqrt(gx * gx + gy * gy + 1), 0, 1)      # one light from the north-west, 45 degrees up
    P = 330
    img = Image.new("RGB", ((len(runs) + 1) * (P + 6) + 6, len(keys) * (P + 30) + 66), (18, 18, 22))
    d = ImageDraw.Draw(img)
    d.text((8, 8), "1.5 km at 7.5 m from above, one light. The number: the relief under 30 m as a multiple of the lidar's.", fill=(240, 240, 240), font=font)
    for j, h in enumerate(["real lidar (7.5 m means)"] + [n for n, _, _ in runs]):
        d.text((8 + j * (P + 6), 36), h[:34], fill=(200, 200, 200), font=font)
    for i, key in enumerate(keys):
        w = next(x for x in wins if x["key"] == key)
        y = 66 + i * (P + 30)
        d.text((8, y), w["land"] + "".join("   %s %.2f" % (n[:18], by[key]["amount"]) for n, _, by in runs), fill=(240, 240, 240), font=font)
        for j, x in enumerate([w["real7"]] + [g[key] for _, g, _ in runs]):
            img.paste(Image.fromarray((35 + 220 * shade(x)).astype(np.uint8)).resize((P, P), Image.LANCZOS).convert("RGB"), (6 + j * (P + 6), y + 26))
    img.save(OUT / "sheet.jpg", quality=86)
    print(OUT / "sheet.jpg")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("folder", nargs="?", help="a model folder (fix_export.py's), drawn through tdrt_bench as the game runs it")
    ap.add_argument("--steps", type=int, help="sampling steps in place of the folder's own (then on the GPU)")
    ap.add_argument("--guide", type=float, help="guidance in place of the folder's own (then on the GPU)")
    ap.add_argument("--gpu", action="store_true", help="the MLX graph on the GPU, not the Neural Engine program")
    ap.add_argument("--no-canyon", action="store_true", help="the squares alone (a many-step model's canyon tile is 169 tiles of every step)")
    ap.add_argument("--grounds", help="an .npz of grounds drawn elsewhere: each window's key (200 x 200), and canyon (720 x 720) if drawn")
    ap.add_argument("--name", help="the run's name (the folder's, or the file's)")
    ap.add_argument("--sheet", nargs="+", metavar="NAME", help="the lidar beside these runs' grounds")
    a = ap.parse_args()
    if a.sheet:
        return sheet(a.sheet)
    wins, canyon = fixture()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.grounds:
        grounds, secs, name = dict(np.load(a.grounds)), None, a.name or Path(a.grounds).stem
    else:
        if not a.folder:
            ap.error("a model folder, --grounds or --sheet")
        grounds, secs = draw(a.folder, a.steps, a.guide, a.gpu, wins, canyon, not a.no_canyon)
        name = a.name or Path(a.folder).name
    rec = score(grounds, wins, canyon)
    rec["run"] = {"folder": a.folder, "steps": a.steps, "guide": a.guide, "gpu": a.gpu, "grounds": a.grounds}
    if secs:
        rec["summary"]["seconds_median"] = round(float(np.median([v for k, v in secs.items() if k != "canyon"])), 1)
        rec["summary"]["seconds_canyon"] = round(secs["canyon"], 1) if "canyon" in secs else None
    np.savez_compressed(OUT / f"{name}-grounds.npz", **grounds)
    (OUT / f"{name}.json").write_text(json.dumps(rec, indent=1) + "\n")
    table(name, rec)


if __name__ == "__main__":
    main()
