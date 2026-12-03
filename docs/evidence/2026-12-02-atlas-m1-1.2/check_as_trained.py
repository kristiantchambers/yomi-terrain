import sys, json, numpy as np
sys.path.insert(0, ".")
from stage_f.unified_world import UnifiedWorld
from stage_f.atlas_frame import PINS
px, py = PINS["2A"]
def stats(h, dx):
    gy, gx = np.gradient(h.astype(np.float64), dx); sl = np.degrees(np.arctan(np.hypot(gx, gy)))
    return {"relief": round(float(h.max() - h.min()), 1), "median_slope": round(float(np.median(sl)), 2),
            "over25": round(100 * float((sl > 25).mean()), 2), "over40": round(100 * float((sl > 40).mean()), 2), "over50": round(100 * float((sl > 50).mean()), 2)}
out = {}
grids = {}
for flag in (False, True):
    with UnifiedWorld.from_preset("yomi_prime", size=160, seed=42, mode_30m="unified_ane", g2_mode="ane", as_trained_inputs=flag) as uw:
        h75, ox, oy = uw.query_centered(7.5, px, py, 768, 768)
        h18, ox2, oy2 = uw.query_centered(1.875, px, py, 768, 768)
        h05, ox3, oy3 = uw.query_centered(0.46875, px, py, 768, 768)
        grids[flag] = (np.asarray(h75), np.asarray(h18), np.asarray(h05))
        out["as_trained" if flag else "as_found"] = {"7.5": stats(h75, 7.5), "1.875": stats(h18, 1.875), "0.46875": stats(h05, 0.46875)}
        if flag:
            # identity: storing the cascade's own 30 m ground as the refined level must not change the 7.5 m ground
            h30, o30x, o30y = uw.query_centered(30.0, px, py, 512, 512)
            uw.streamer.set_refined(30.0, np.asarray(h30), o30x, o30y)
            again, _, _ = uw.query_centered(7.5, px, py, 768, 768)
            out["identity_max_abs_m"] = float(np.abs(np.asarray(again) - grids[True][0]).max())
            # a refined level that differs: is it what the finer level is built from?
            bump = np.asarray(h30).copy(); bump[240:272, 240:272] += 50.0
            uw.streamer.set_refined(30.0, bump, o30x, o30y)
            b75, _, _ = uw.query_centered(7.5, px, py, 768, 768)
            d = np.asarray(b75) - grids[True][0]
            out["bump_response"] = {"max_m": round(float(d.max()), 1), "cells_changed_share": round(float((np.abs(d) > 0.5).mean()), 4)}
            back = uw.query_height(30.0, o30x, o30y, 512, 512)
            out["refined_30_read_back_max_abs_m"] = float(np.abs(np.asarray(back) - bump).max())
for i, name in enumerate(("7.5", "1.875", "0.46875")):
    d = grids[True][i].astype(np.float64) - grids[False][i].astype(np.float64)
    out[f"difference_{name}"] = {"rms_m": round(float(np.sqrt((d ** 2).mean())), 3), "max_abs_m": round(float(np.abs(d).max()), 2)}
print(json.dumps(out, indent=1)); json.dump(out, open("build/atlas/m1/check_as_trained.json", "w"), indent=1)
