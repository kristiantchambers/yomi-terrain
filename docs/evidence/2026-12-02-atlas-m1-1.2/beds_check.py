"""Step 1.2 scratch: the trained beds statistic on the real tile against what the world side passes."""
import sys, json, importlib.util, numpy as np
sys.path.insert(0, ".")
from PIL import Image, ImageDraw
from stage_f import level_inputs as LI, lv_walk_inputs as LWI, hybrid_hydro as HH
from stage_f.atlas_sheet import RealGround, REAL_2A, block_mean
from stage_f.atlas_frame import PINS
from stage_f.unified_world import UnifiedWorld

spec = importlib.util.spec_from_file_location("old_ns", "build/atlas/m1/old_nested_state.py")
old = importlib.util.module_from_spec(spec); sys.modules['old_ns'] = old; spec.loader.exec_module(old)

def eta2(field, z, dz=15.0):
    """Share of the field's variance explained by 15 m elevation bins of z."""
    k = np.floor((z - z.min()) / dz).astype(int).ravel(); f = field.ravel().astype(np.float64)
    n = np.bincount(k); s = np.bincount(k, weights=f); m = s / np.maximum(n, 1)
    tot = f.var()
    return float(((m[k] - f.mean()) ** 2).mean() / tot) if tot > 1e-12 else float("nan")

def summary(name, b, z):
    return {"field": name, "mean": round(float(b.mean()), 3), "max": round(float(b.max()), 3),
            "share_over_0.12": round(float((b > 0.12).mean()), 3), "share_at_1": round(float((b >= 0.999).mean()), 3),
            "explained_by_elevation": round(eta2(b, z), 3)}

def trained75(truth75, c30, dz):
    LI.BED_DZ = dz
    cop7 = LI.up30_pad(c30)[64:320, 64:320]
    return LI.beds(truth75, cop7), cop7

out = []
# ---- real tile: four 1.92 km windows on a 2 x 2 grid about the tile centre, each with its 480 m halo ----
rg = RealGround(REAL_2A)
h1 = rg.h1
real_fields = []
for iy in (0, 1):
    for ix in (0, 1):
        x0 = 5000 - 1920 + ix * 1920; y0 = 5000 - 1920 + iy * 1920
        t1 = h1[y0:y0 + 1920, x0:x0 + 1920].astype(np.float64)
        truth75 = np.repeat(np.repeat(t1, 2, 0), 2, 1).reshape(256, 15, 256, 15).mean((1, 3))
        c30 = block_mean(h1[y0 - 480:y0 + 2400, x0 - 480:x0 + 2400].astype(np.float64), 30)
        for dz in (15.0, 5.0):
            b, cop7 = trained75(truth75, c30, dz)
            r = summary(f"real window ({ix},{iy}), trained lv75 beds, {dz:g} m bins", b, cop7); out.append(r)
            if dz == 15.0: real_fields.append((b, truth75))
        # walk pass 1 analogue: 2 m cells, profile of the whole 10 km square as trained
LWI_prof = LWI.square_beds_profile(block_mean(h1.astype(np.float64), 2), dx=2.0)
t2 = block_mean(h1[4040:4040 + 512, 4040:4040 + 512].astype(np.float64), 2)   # 512 m window at 2 m
bw = LWI.sample_beds_from_profile(LWI_prof, t2, smooth_m=7.5)
out.append(summary("real 512 m window at 2 m, trained lv_walk beds (square profile, 48 deg, smooth 7.5 m)", bw, t2))

# ---- world at the 2A pin: what the two world-side suppliers give on one 7.5 m tile ----
px, py = PINS["2A"]
with UnifiedWorld.from_preset("yomi_prime", size=160, seed=42, mode_30m="unified_ane", g2_mode="ane") as uw:
    x0 = np.floor((px - 960 - 480) / 30) * 30; y0 = np.floor((py - 960 - 480) / 30) * 30
    c30 = np.asarray(uw.query_height(30.0, x0, y0, 96, 96), np.float64)
    h75 = np.asarray(uw.query_height(7.5, x0 + 480, y0 + 480, 256, 256), np.float64)
    cop7 = LI.up30_pad(c30)[64:320, 64:320]
    fam = uw.streamer.family_at(px, py)
    crust = HH.sample_crust_beds(cop7, x0 + 480, y0 + 480, 7.5, family=fam, seed=uw.streamer.seed)
    z_rim = float(np.percentile(c30[16:80, 16:80], 72))
    units = old.utah_pin_column(z_rim_m=z_rim)
    cb = old.make_strat_beds_fn(units, dip_x=0.004, dip_y=-0.003, fold_amp_m=8.0, fold_wl_m=6400.0, fold_az_rad=0.38)(cop7, x0 + 480, y0 + 480, 7.5)
    LI.BED_DZ = 15.0
    self_stat = LI.beds(h75, cop7)
    out.append(summary(f"world tile at the pin, handover callback (old pin column), family {fam}", cb, cop7))
    out.append(summary("world tile at the pin, sample_crust_beds (the streamer's standard supplier)", crust, cop7))
    out.append(summary("world tile at the pin, trained statistic of the cascade's own 7.5 m ground", self_stat, cop7))
    gy, gx = np.gradient(h75, 7.5)
    out.append({"field": "world tile 7.5 m ground", "share_steeper_50deg": round(float((np.hypot(gx, gy) > LI.STEEP).mean()), 4)})
for b, t in real_fields:
    gy, gx = np.gradient(t, 7.5)
    out.append({"field": "real window 7.5 m ground", "share_steeper_50deg": round(float((np.hypot(gx, gy) > LI.STEEP).mean()), 4)})
print(json.dumps(out, indent=1))
json.dump(out, open("build/atlas/m1/beds_check.json", "w"), indent=1)

def tile_img(f, label):
    im = Image.fromarray((255 * np.clip(f[::-1], 0, 1)).astype(np.uint8)).resize((512, 512), Image.NEAREST).convert("RGB")
    canvas = Image.new("RGB", (512, 548), (16, 18, 22)); canvas.paste(im, (0, 36))
    ImageDraw.Draw(canvas).text((6, 10), label, fill=(230, 230, 230)); return canvas
panels = [tile_img(real_fields[0][0], "real: trained beds statistic (15 m bins)"),
          tile_img(cb, "world: handover callback"),
          tile_img(crust, "world: sample_crust_beds"),
          tile_img(self_stat, "world: trained statistic of its own 7.5 m ground")]
sheet = Image.new("RGB", (4 * 512 + 3 * 8, 548 + 30), (16, 18, 22))
ImageDraw.Draw(sheet).text((6, 8), "The beds input channel on one 1.92 km tile of 7.5 m cells. White = 1, black = 0. North up.", fill=(230, 230, 230))
for i, p in enumerate(panels): sheet.paste(p, (i * 520, 30))
sheet.save("build/atlas/m1/beds_check.png"); sheet.convert("RGB").save("build/atlas/m1/beds_check.jpg", quality=90)
