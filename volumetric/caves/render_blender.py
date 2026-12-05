"""Offline renders of the cave prototype in Blender (Cycles), from a job file: `blender -b -P render_blender.py -- job.json`.

A job: {"resolution": [w, h], "samples": n, "out": "x.png", "transparent": bool, "world": {...}, "camera": {...},
"lights": [...], "meshes": [{"path": "x.ply", "material": "vertex" | "limestone" | "terrain" | "water", ...}],
"heightfield": {"npz": ..., "key": "H", "dx": 7.5, "region": [x0, y0, x1, y1], "z_offset": 0}}.

Materials (neutral, procedural; the look is the game's, not this renderer's):
- vertex: the mesh's vertex colours (the cut-aways: each stage's colour), a little roughness;
- limestone: a buff-grey limestone whose tone changes bed by bed (by height), fine bump, sediment on floors (faces looking
  up), darker and wetter low down; for the walkthrough frames under a headlamp;
- terrain: grass on gentle ground, rock on steep; water: a still, dark, reflective surface.

The walls' relief (a mesh with "displace", the job's "rock" the structure dissolve.py dissolved it with): the beds' and
joints' fine form displaced as the frame renders, by Cycles' adaptive subdivision (finer near the camera, ~1 pixel):
each bed's edge crisp and its parting a groove, the joints' cracks, scallops (small where water runs, large in the old
dry tubes), each bed's own surface (smooth, pitted, laminated, or with chert nodules), broken faces on dry ceilings;
the beds' tones and the partings' and joints' dark lines from the same structure, so form and colour agree. The game
would do the same with its engine's displacement on the voxel mesh.
"""
import json
import math
import sys

import bpy
import numpy as np
from mathutils import Vector


def clear():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def setup_render(job):
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    dev_mode = str(job.get("device", "CPU")).upper()
    prefs = bpy.context.preferences.addons["cycles"].preferences
    if dev_mode in ("GPU", "METAL"):
        try:
            prefs.compute_device_type = "METAL"
            prefs.get_devices()
            for d in prefs.devices:
                d.use = d.type == "METAL"
            s.cycles.device = "GPU"
        except Exception:
            s.cycles.device = "CPU"
    else:
        prefs.compute_device_type = "NONE"
        s.cycles.device = "CPU"
        if hasattr(s.cycles, "denoiser"):
            try:
                s.cycles.denoiser = "OPENIMAGEDENOISE"
            except Exception:
                pass
    s.cycles.samples = int(job.get("samples", 32 if s.cycles.device == "CPU" else 64))
    s.cycles.use_denoising = bool(job.get("use_denoising", True))
    if hasattr(s.cycles, "use_adaptive_sampling"):
        s.cycles.use_adaptive_sampling = bool(job.get("adaptive_sampling", True))
        s.cycles.adaptive_threshold = float(job.get("adaptive_threshold", 0.05))
    s.cycles.max_bounces = int(job.get("bounces", 5))
    # Bound CPU threads & tile chunks so macOS WindowServer and Godot stay 100% responsive!
    s.render.threads_mode = "FIXED"
    s.render.threads = int(job.get("threads", 6))
    if hasattr(s.cycles, "use_auto_tile"):
        s.cycles.use_auto_tile = True
        default_tile = 128 if s.cycles.device == "GPU" else 64
        s.cycles.tile_size = int(job.get("tile_size", default_tile))
    s.render.resolution_x, s.render.resolution_y = job["resolution"]
    s.render.resolution_percentage = 100
    s.render.film_transparent = bool(job.get("transparent", False))
    s.render.image_settings.file_format = "PNG"
    s.render.image_settings.color_mode = "RGBA" if job.get("transparent") else "RGB"
    s.view_settings.view_transform = job.get("view_transform", "AgX")
    if "look" in job:
        try:
            s.view_settings.look = job["look"]
        except Exception:
            pass
    s.view_settings.exposure = float(job.get("exposure", 0.0))
    # Cap adaptive micropolygon dicing conservatively to prevent Metal GPU BVH memory spikes / rc=-6 crashes
    s.cycles.dicing_rate = max(float(job.get("dicing_rate", 2.0)), 1.75)
    s.cycles.offscreen_dicing_scale = max(float(job.get("offscreen_dicing", 10.0)), 8.0)
    s.cycles.max_subdivisions = min(int(job.get("max_subdivisions", 6)), 6)


def world(job):
    w = bpy.data.worlds.new("w"); bpy.context.scene.world = w
    w.use_nodes = True
    nt = w.node_tree; bg = nt.nodes["Background"]; L = nt.links
    spec = job.get("world", {"type": "color", "color": [0.02, 0.02, 0.02], "strength": 1.0})
    if spec["type"] == "sky":
        sky = nt.nodes.new("ShaderNodeTexSky")
        for k, v in spec.get("params", {}).items():
            try:
                setattr(sky, k, v)
            except Exception:
                pass
        L.new(sky.outputs["Color"], bg.inputs["Color"])
    elif spec["type"] == "clay_sky":
        # Clean monochrome atmospheric gallery sky dome with separate camera-ray visibility vs GI bounce strength:
        # luminous misty horizon grading to cool neutral zenith (ZERO sun-disc artifact, ZERO dark void!)
        # while keeping GI sky fill controlled (~0.26) so raking SUN light carves deep, razor-sharp sculptural shadows!
        tc = nt.nodes.new("ShaderNodeTexCoord")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ")
        L.new(tc.outputs["Generated"], sep.inputs[0])
        mr = nt.nodes.new("ShaderNodeMapRange"); mr.interpolation_type = "SMOOTHSTEP"
        mr.inputs["From Min"].default_value = 0.0
        mr.inputs["From Max"].default_value = float(spec.get("zenith_height", 0.42))
        L.new(sep.outputs["Z"], mr.inputs["Value"])
        mix_c = nt.nodes.new("ShaderNodeMix"); mix_c.data_type = "RGBA"
        L.new(mr.outputs["Result"], mix_c.inputs["Factor"])
        mix_c.inputs[6].default_value = (*spec.get("horizon_color", [0.76, 0.78, 0.80]), 1.0)
        mix_c.inputs[7].default_value = (*spec.get("zenith_color", [0.30, 0.34, 0.40]), 1.0)
        bg_cam = nt.nodes.new("ShaderNodeBackground")
        L.new(mix_c.outputs[2], bg_cam.inputs["Color"])
        bg_cam.inputs["Strength"].default_value = float(spec.get("sky_strength", 1.15))
        bg_gi = nt.nodes.new("ShaderNodeBackground")
        L.new(mix_c.outputs[2], bg_gi.inputs["Color"])
        bg_gi.inputs["Strength"].default_value = float(spec.get("gi_strength", spec.get("strength", 0.32)))
        lp = nt.nodes.new("ShaderNodeLightPath")
        ms = nt.nodes.new("ShaderNodeMixShader")
        L.new(lp.outputs["Is Camera Ray"], ms.inputs["Fac"])
        L.new(bg_gi.outputs["Background"], ms.inputs[1])
        L.new(bg_cam.outputs["Background"], ms.inputs[2])
        L.new(ms.outputs["Shader"], nt.nodes["World Output"].inputs["Surface"])
        return
    else:
        bg.inputs["Color"].default_value = (*spec["color"], 1.0)
    bg.inputs["Strength"].default_value = float(spec.get("strength", 1.0))


def look(obj, target):
    d = Vector(target) - obj.location
    obj.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()


def camera(spec):
    cam = bpy.data.cameras.new("cam")
    cam.type = spec.get("type", "PERSP")
    if cam.type == "ORTHO":
        cam.ortho_scale = float(spec["ortho_scale"])
    else:
        cam.lens = float(spec.get("lens", 24.0))
    cam.clip_start, cam.clip_end = spec.get("clip", [0.05, 20000.0])
    if "shift" in spec:
        cam.shift_x, cam.shift_y = spec["shift"]
    o = bpy.data.objects.new("cam", cam); bpy.context.scene.collection.objects.link(o)
    o.location = spec["location"]
    if "look_at" in spec:
        look(o, spec["look_at"])
    else:
        o.rotation_euler = [math.radians(a) for a in spec["rotation_deg"]]
    bpy.context.scene.camera = o


def light(spec):
    kind = spec.get("type", "POINT")
    L = bpy.data.lights.new("l", kind)
    L.energy = float(spec.get("energy", 100.0))
    L.color = spec.get("color", [1.0, 1.0, 1.0])
    if kind == "SUN":
        L.angle = math.radians(spec.get("angle_deg", 1.0))
    if kind in ("POINT", "SPOT"):
        L.shadow_soft_size = float(spec.get("size", 0.1))
    if kind == "SPOT":
        L.spot_size = math.radians(spec.get("spot_deg", 70.0)); L.spot_blend = float(spec.get("blend", 0.6))
    if kind == "AREA":
        L.size = float(spec.get("size", 1.0))
    o = bpy.data.objects.new("l", L); bpy.context.scene.collection.objects.link(o)
    o.location = spec.get("location", [0, 0, 0])
    if spec.get("hidden"):
        o.visible_camera = False
        o.visible_glossy = False   # (nor in the water's reflection)
    if "look_at" in spec:
        look(o, spec["look_at"])
    elif "rotation_deg" in spec:
        o.rotation_euler = [math.radians(a) for a in spec["rotation_deg"]]


def node(nt, kind, loc=(0, 0), **inputs):
    n = nt.nodes.new(kind); n.location = loc
    for k, v in inputs.items():
        n.inputs[k].default_value = v
    return n


def _float_image(name, rgba):
    """A float image (non-colour, channels packed) from an array (rows, columns, 4); row 0 at the bottom."""
    rows, cols, _ = rgba.shape
    img = bpy.data.images.new(name, cols, rows, alpha=True, float_buffer=True)
    img.colorspace_settings.name = "Non-Color"
    img.alpha_mode = "CHANNEL_PACKED"
    img.pixels.foreach_set(np.ascontiguousarray(rgba, np.float32).ravel())
    img.update()
    return img


def rock_images(path, max_px=16000):
    """The rock's structure (dissolve.structure, saved by views.save_structure) as images the shader samples:
    - beds, over height (5 mm a pixel): R the bed's relief (a hard bed stands 1.5 cm proud, a soft one 1.5 cm back, the
      parting between a 3 cm groove), G the bed's tone (hard beds pale grey, soft ones buff), B its surface (0 smooth,
      0.25 pitted, 0.75 chert nodules), A the distance to the nearest parting;
    - the beds' undulation over x, y (R);
    - each joint set, across its planes (1 cm a pixel): R the crack's relief (a 1.5 cm slot, 5 cm deep at full
      aperture, in a shallow 8 cm trough), G the distance to the nearest plane, B its aperture."""
    z = np.load(path)
    o, h = z["origin"], float(z["h"]); nx, ny, nz = [int(v) for v in z["shape"]]
    partings, sol, hard = z["partings"], z["sol"], z["hard"]
    out = {"origin": o, "h": h, "nx": nx, "ny": ny}
    lo, hi = o[2] - 1.5, o[2] + nz * h + 1.5
    step = max(0.005, (hi - lo) / max_px); n = int(np.ceil((hi - lo) / step)) + 1
    zz = lo + np.arange(n) * step
    b = np.searchsorted(partings, zz)
    dpart = np.minimum(np.abs(zz - partings[np.clip(b - 1, 0, len(partings) - 1)]), np.abs(partings[np.clip(b, 0, len(partings) - 1)] - zz))
    rng = np.random.default_rng(17)
    nb = len(partings) + 1
    tone = np.where(hard, rng.uniform(0.0, 0.42, nb), rng.uniform(0.55, 1.0, nb))
    style = np.where(hard, np.where(rng.uniform(0, 1, nb) < 0.3, 0.75, 0.0), np.where(rng.uniform(0, 1, nb) < 0.25, 0.25, 0.0))
    proud = np.where(hard, 0.015, -0.015)
    # (each bed's step crisp over ~6 mm either side of its parting)
    rel = proud[b] * np.tanh(dpart / 0.006) - 0.03 * np.exp(-(dpart / 0.012) ** 2)
    beds = np.stack([rel, tone[b], style[b], dpart], 1)[None]
    out["beds"] = (_float_image("beds", beds), lo, step, n)
    und = np.zeros((ny, nx, 4), np.float32); und[:, :, 0] = z["und"].T
    out["und"] = _float_image("und", und)
    out["joints"] = []
    corners = [(o[0], o[1]), (o[0] + nx * h, o[1]), (o[0], o[1] + ny * h), (o[0] + nx * h, o[1] + ny * h)]
    for k, az in enumerate(z["joint_az"]):
        a = np.radians(float(az))
        tt = [cx * np.cos(a) - cy * np.sin(a) for cx, cy in corners]
        lo_t, hi_t = min(tt) - 2.0, max(tt) + 2.0
        st = max(0.01, (hi_t - lo_t) / max_px); m = int(np.ceil((hi_t - lo_t) / st)) + 1
        t = lo_t + np.arange(m) * st
        pos, ap = z[f"joint{k}_pos"], z[f"joint{k}_ap"]
        i = np.clip(np.searchsorted(pos, t), 1, len(pos) - 1)
        d0, d1 = np.abs(t - pos[i - 1]), np.abs(pos[i] - t)
        d = np.minimum(d0, d1); a_ = np.where(d0 < d1, ap[i - 1], ap[i])
        rel_j = -a_ * (0.05 * np.exp(-(d / 0.0075) ** 2) + 0.02 * np.exp(-(d / 0.08) ** 2))
        img = _float_image(f"joint{k}", np.stack([rel_j, d, a_, np.zeros_like(d)], 1)[None])
        out["joints"].append((img, float(az), lo_t, st, m))
    return out


class G:
    """Shader-graph helpers on one node tree."""

    def __init__(self, nt):
        self.nt = nt; self.L = nt.links

    def link(self, src, dst):
        if isinstance(src, (int, float)):
            dst.default_value = src
        elif isinstance(src, tuple):
            dst.default_value = src
        else:
            self.L.new(src, dst)

    def math(self, op, a, b=None, c=None, clamp=False):
        n = self.nt.nodes.new("ShaderNodeMath"); n.operation = op; n.use_clamp = clamp
        for k, v in enumerate((a, b, c)):
            if v is not None:
                self.link(v, n.inputs[k])
        return n.outputs[0]

    def smooth(self, v, a, b):
        """0 below a, 1 above b (or the reverse when a > b), smoothly."""
        n = self.nt.nodes.new("ShaderNodeMapRange"); n.interpolation_type = "SMOOTHSTEP"
        n.inputs["From Min"].default_value = a; n.inputs["From Max"].default_value = b
        self.link(v, n.inputs["Value"]); return n.outputs["Result"]

    def xyz(self, x, y, z=0.0):
        n = self.nt.nodes.new("ShaderNodeCombineXYZ")
        for k, v in enumerate((x, y, z)):
            self.link(v, n.inputs[k])
        return n.outputs[0]

    def sep(self, v):
        n = self.nt.nodes.new("ShaderNodeSeparateXYZ"); self.link(v, n.inputs[0]); return n.outputs

    def image(self, img, vec):
        t = self.nt.nodes.new("ShaderNodeTexImage"); t.image = img; t.interpolation = "Linear"; t.extension = "EXTEND"
        self.link(vec, t.inputs["Vector"])
        s = self.nt.nodes.new("ShaderNodeSeparateColor"); self.link(t.outputs["Color"], s.inputs["Color"])
        return s.outputs[0], s.outputs[1], s.outputs[2], t.outputs["Alpha"]

    def row(self, img, coord, lo, step, n):
        """A one-row image sampled at a coordinate: its pixel i holds lo + i * step."""
        u = self.math("MULTIPLY_ADD", coord, 1.0 / (step * n), (0.5 - lo / step) / n)
        return self.image(img, self.xyz(u, 0.5))

    def voronoi(self, vec, scale, feature="F1", randomness=1.0):
        v = self.nt.nodes.new("ShaderNodeTexVoronoi"); v.feature = feature; v.voronoi_dimensions = "3D"
        self.link(vec, v.inputs["Vector"]); self.link(scale, v.inputs["Scale"])
        v.inputs["Randomness"].default_value = randomness
        return v.outputs

    def noise(self, vec, scale, detail=4.0, rough=0.5):
        n = self.nt.nodes.new("ShaderNodeTexNoise")
        self.link(vec, n.inputs["Vector"]); n.inputs["Scale"].default_value = scale
        n.inputs["Detail"].default_value = detail; n.inputs["Roughness"].default_value = rough
        return n.outputs["Fac"]


def rock_relief(g, rock, P, active, dry, up, hfloor, spec=None):
    """The walls' fine form (metres along the normal, + into the passage) from the rock's structure, and the colour
    keys that go with it: (relief, tone, parting line 0-1, crack 0-1)."""
    spec = spec or {}
    cliff_scale = float(spec.get("cliff_scale", 1.0))
    x, y, z = g.sep(P)
    o, h = rock["origin"], rock["h"]
    # the beds' undulation at x, y, then the bed at that height
    u = g.math("MULTIPLY_ADD", x, 1.0 / (h * rock["nx"]), (0.5 - o[0] / h) / rock["nx"])
    v = g.math("MULTIPLY_ADD", y, 1.0 / (h * rock["ny"]), (0.5 - o[1] / h) / rock["ny"])
    und = g.image(rock["und"], g.xyz(u, v))[0]
    ze = g.math("ADD", z, und)
    img, lo, step, n = rock["beds"]
    bed_rel, tone, style, dpart = g.row(img, ze, lo, step, n)
    clean_strata = bool(spec.get("clean_strata", False))
    if clean_strata:
        # Preserve broad C++ sedimentary bed shelf steps while clamping razor-narrow 2cm knife-slits
        # (prevents 1-pixel pitch-black "painted hairline" crevices on pure-clay displacement!)
        bed_rel = g.math("MAXIMUM", bed_rel, -0.012)
    if cliff_scale != 1.0:
        bed_rel = g.math("MULTIPLY", bed_rel, min(cliff_scale, 2.2))
    # the joints' cracks
    j_rel, crack_d = None, None
    joint_scale = float(spec.get("joint_scale", 0.0 if clean_strata else 1.0))
    if joint_scale > 0.0:
        wob = g.math("MULTIPLY", g.math("SUBTRACT", g.noise(P, 0.35, 3.0), 0.5), 0.6)   # (a joint is no ruled plane)
        for img, az, lo_t, st, m in rock["joints"]:
            a = math.radians(az)
            t = g.math("ADD", g.math("MULTIPLY_ADD", x, math.cos(a), g.math("MULTIPLY", y, -math.sin(a))), wob)
            r_, d_, _, _ = g.row(img, t, lo_t, st, m)
            on = g.smooth(g.noise(g.xyz(t, z, 0.0), 0.25, 2.0), 0.38, 0.5)          # (it opens and closes along its plane)
            r_ = g.math("MULTIPLY", r_, on); d_ = g.math("ADD", d_, g.math("MULTIPLY", g.math("SUBTRACT", 1.0, on), 0.05))
            j_rel = r_ if j_rel is None else g.math("ADD", j_rel, r_)
            crack_d = d_ if crack_d is None else g.math("MINIMUM", crack_d, d_)
        if j_rel is not None:
            j_rel = g.math("MULTIPLY", j_rel, joint_scale * (min(cliff_scale, 3.5) if cliff_scale != 1.0 else 1.0))
    else:
        j_rel = 0.0
    # scallops: dishes with sharp rims, ~10 cm where water runs today (fast flow, small scallops), ~30 cm in old dry
    # tubes (the slow phreatic water's), patchy
    sc_scale = g.math("MULTIPLY_ADD", active, 6.5, 3.3)
    f1 = g.voronoi(P, sc_scale, randomness=0.9)["Distance"]
    sc_depth = g.math("MULTIPLY", active, 0.012)
    patch = g.smooth(g.noise(P, 0.6, 3.0), 0.45, 0.6)
    scallop = g.math("MULTIPLY", g.math("MULTIPLY", g.math("SUBTRACT", g.math("MULTIPLY", f1, f1), 0.3), sc_depth), patch)
    # (each bed's pits and chert nodules and the spalled ceilings' facets are gone: the reviewer read them as braille
    # bumps, speckle and crazy paving; the carve's ledges, joints and pockets give the walls their form now)
    style_rel = 0.0
    # the rock's own roughness: omitted in pure-lithology mode (geometry comes strictly from beds & joints)
    if bool(spec.get("pure_lithology", False)):
        rough = 0.0
    else:
        rough = g.math("ADD", g.math("MULTIPLY", g.math("SUBTRACT", g.noise(P, 6.5, 8.0, 0.62), 0.5), 0.03 * min(cliff_scale, 2.5)),
                       g.math("MULTIPLY", g.math("MULTIPLY", g.math("SUBTRACT", g.noise(P, 24.0, 4.0, 0.55), 0.5), 0.012 * min(cliff_scale, 2.0)), 1.0))
        crag_amp = float(spec.get("crag_displacement", 0.0))
        if crag_amp > 0.0:
            if clean_strata:
                nw_c = g.nt.nodes.new("ShaderNodeTexNoise")
                nw_c.inputs["Scale"].default_value = 0.22; nw_c.inputs["Detail"].default_value = 3.0; nw_c.inputs["Roughness"].default_value = 0.55
                g.link(P, nw_c.inputs["Vector"])
                w_sub = g.nt.nodes.new("ShaderNodeVectorMath"); w_sub.operation = "SUBTRACT"
                g.link(nw_c.outputs["Color"], w_sub.inputs[0]); w_sub.inputs[1].default_value = (0.5, 0.5, 0.5)
                w_sc = g.nt.nodes.new("ShaderNodeVectorMath"); w_sc.operation = "SCALE"
                g.link(w_sub.outputs["Vector"], w_sc.inputs[0]); w_sc.inputs["Scale"].default_value = 1.65
                p_w = g.nt.nodes.new("ShaderNodeVectorMath"); p_w.operation = "ADD"
                g.link(P, p_w.inputs[0]); g.link(w_sc.outputs["Vector"], p_w.inputs[1])

                p_st = g.nt.nodes.new("ShaderNodeVectorMath"); p_st.operation = "MULTIPLY"
                g.link(p_w.outputs["Vector"], p_st.inputs[0]); p_st.inputs[1].default_value = (0.24, 0.24, float(spec.get("strata_z_scale", 1.35)))
                n_bed1 = g.noise(p_st.outputs["Vector"], 0.42, 6.0, 0.62)
                bed_shelf = g.math("SUBTRACT", g.smooth(n_bed1, 0.34, 0.66), 0.5)

                n_sp1 = g.noise(p_w.outputs["Vector"], 0.52, 6.0, 0.60)
                ridge1 = g.math("SUBTRACT", 0.55, g.math("ABSOLUTE", g.math("SUBTRACT", g.math("MULTIPLY", n_sp1, 2.0), 1.0)))
                n_sp2 = g.noise(p_w.outputs["Vector"], 1.65, 5.0, 0.64)
                ridge2 = g.math("SUBTRACT", 0.52, g.math("ABSOLUTE", g.math("SUBTRACT", g.math("MULTIPLY", n_sp2, 2.0), 1.0)))
                crag = g.math(
                    "MULTIPLY",
                    g.math("ADD", g.math("MULTIPLY", bed_shelf, 1.35),
                           g.math("ADD", g.math("MULTIPLY", ridge1, 0.85), g.math("MULTIPLY", ridge2, 0.42))),
                    crag_amp,
                )
            else:
                p_strat = g.nt.nodes.new("ShaderNodeVectorMath"); p_strat.operation = "MULTIPLY"
                g.link(P, p_strat.inputs[0]); p_strat.inputs[1].default_value = (0.38, 0.38, 1.35)
                n_ledge = g.noise(p_strat.outputs[0], 0.45, 7.0, 0.68)
                vf_edge = g.voronoi(P, float(spec.get("crag_voronoi_scale", 0.32)), feature="DISTANCE_TO_EDGE", randomness=0.95)["Distance"]
                cr_groove = g.math("MULTIPLY", g.smooth(vf_edge, 0.16, 0.0), -0.55)
                vf_f1 = g.voronoi(p_strat.outputs[0], 0.55, feature="F1", randomness=0.92)["Distance"]
                n_med = g.math("SUBTRACT", g.noise(P, 1.15, 6.0, 0.64), 0.5)
                crag = g.math("MULTIPLY", g.math("ADD", g.math("ADD", g.math("SUBTRACT", n_ledge, 0.5), cr_groove),
                                                 g.math("MULTIPLY_ADD", g.math("SUBTRACT", 0.5, vf_f1), 0.55, g.math("MULTIPLY", n_med, 0.65))),
                              crag_amp)
            rough = g.math("ADD", rough, crag)
    # solution pockets: crisp-rimmed, round-bottomed hollows 10-40 cm across, longer along the beds than across them,
    # as deep as a third of their width; where a slow noise runs high (most in the soft beds) they grow until they
    # meet, a honeycomb of spongework as in the scan, and thin out at a patch's edge (one small hollow a cell, alone on
    # a smooth wall, read as stamped spots); dark only deep inside
    pz = g.nt.nodes.new("ShaderNodeVectorMath"); pz.operation = "MULTIPLY"; g.link(P, pz.inputs[0])
    pz.inputs[1].default_value = (1.0, 1.0, 1.6)
    nc_ = g.nt.nodes.new("ShaderNodeTexNoise"); nc_.inputs["Scale"].default_value = 3.2; g.link(P, nc_.inputs["Vector"])
    pdv = g.nt.nodes.new("ShaderNodeVectorMath"); pdv.operation = "MULTIPLY_ADD"; g.link(nc_.outputs["Color"], pdv.inputs[0])
    pdv.inputs[1].default_value = (0.4, 0.4, 0.4); g.link(pz.outputs[0], pdv.inputs[2])   # (uneven, not round; more
    # read as stamped splats, bird's footprints on the ceiling)
    vo = g.voronoi(pdv.outputs[0], 2.2, randomness=1.0)
    cell = g.sep(vo["Color"])[0]
    soft = g.smooth(tone, 0.45, 0.6)
    dens = g.math("MULTIPLY", g.smooth(g.noise(P, 0.45, 3.0), 0.46, 0.64), g.math("MULTIPLY_ADD", soft, 0.65, 0.35))
    rr = g.math("MULTIPLY", g.math("MULTIPLY_ADD", cell, 0.45, 0.22), g.math("MULTIPLY_ADD", dens, 0.6, 0.4))
    q = g.math("DIVIDE", vo["Distance"], rr)
    # (a smooth rim, no upright wall: a sqrt bowl's rim was a lit cylinder, each pocket a punched hole)
    b1 = g.math("MAXIMUM", g.math("SUBTRACT", 1.0, g.math("MULTIPLY", q, q)), 0.0)
    bowl = g.math("MULTIPLY", b1, g.math("SQRT", b1))
    on = g.smooth(dens, 0.2, 0.45)
    # (off: the reviewer read the pockets as crowds of round pocks on every wall and ceiling, round 6; the carve's own
    # ledges and joints give the walls their form)
    pocket = g.math("MULTIPLY", g.math("MULTIPLY", bowl, on), 0.0)
    cav = g.math("MULTIPLY", bowl, 0.0)
    rel = g.math("SUBTRACT", g.math("ADD", g.math("ADD", g.math("ADD", bed_rel, j_rel), scallop), rough), pocket)
    # floors are sediment, not rock: where water runs, cobbles and gravel (rounded stones of ~12 and ~35 cm, packed);
    # where the passage is dry, its mud dried and cracked into ~40 cm polygons
    def stones(scale, height):
        # (fully random cells, their outlines jittered: at 0.9 the cobbles laid a hexagonal tiling)
        jit = g.nt.nodes.new("ShaderNodeVectorMath"); jit.operation = "MULTIPLY_ADD"
        nj = g.nt.nodes.new("ShaderNodeTexNoise"); nj.inputs["Scale"].default_value = scale * 0.7; g.link(P, nj.inputs["Vector"])
        g.link(nj.outputs["Color"], jit.inputs[0]); jit.inputs[1].default_value = (0.5 / scale,) * 3; g.link(P, jit.inputs[2])
        f = g.voronoi(jit.outputs[0], scale, randomness=1.0)["Distance"]
        return g.math("MULTIPLY", g.math("SQRT", g.math("MAXIMUM", g.math("SUBTRACT", 1.0, g.math("MULTIPLY", f, f)), 0.0)), height)
    cob = g.math("MAXIMUM", stones(8.0, 0.035), g.math("SUBTRACT", stones(2.8, 0.09), 0.03))
    nc = g.nt.nodes.new("ShaderNodeTexNoise"); nc.inputs["Scale"].default_value = 1.2; g.link(P, nc.inputs["Vector"])
    pd = g.nt.nodes.new("ShaderNodeVectorMath"); pd.operation = "MULTIPLY_ADD"; g.link(nc.outputs["Color"], pd.inputs[0])
    pd.inputs[1].default_value = (0.25, 0.25, 0.25); g.link(P, pd.inputs[2])
    # (two sizes of polygon, ~0.7 and ~0.3 m, in patches as the mud's thickness varies; only on near-level mud (under
    # ~12 degrees), never climbing the sides)
    edge_a = g.voronoi(pd.outputs[0], 1.4, feature="DISTANCE_TO_EDGE")["Distance"]
    edge_b = g.voronoi(pd.outputs[0], 3.3, feature="DISTANCE_TO_EDGE")["Distance"]
    pm = g.smooth(g.noise(P, 0.18, 2.0), 0.42, 0.58)
    cr_mud = g.math("MAXIMUM", g.math("MULTIPLY", g.smooth(edge_a, 0.018, 0.0), pm),
                    g.math("MULTIPLY", g.smooth(edge_b, 0.012, 0.0), g.math("SUBTRACT", 1.0, pm)))
    flat = g.smooth(g.sep(_geo(g)["Normal"])[2], 0.965, 0.985)
    mud = g.math("MULTIPLY", g.math("MULTIPLY", cr_mud, -0.006), flat)
    # (the cobbles' packed round cells and the mud's polygon tiling off: "bubble wrap" and an even tiling to the
    # reviewer, round 6; the floor is a soft sediment with a slow undulation)
    floor_rough = float(spec.get("floor_rough", 0.03))
    floor_rel = g.math(
        "ADD",
        g.math("MULTIPLY", g.math("SUBTRACT", g.noise(P, 1.1, 6.0, 0.62), 0.5), floor_rough),
        g.math("MULTIPLY", g.math("SUBTRACT", g.noise(P, 4.2, 5.0, 0.65), 0.5), floor_rough * 0.42),
    )
    rel = g.math("ADD", g.math("MULTIPLY", rel, g.math("SUBTRACT", 1.0, up)), g.math("MULTIPLY", floor_rel, up))
    rockness = g.math("SUBTRACT", 1.0, up)   # (the floor's sediment hides the partings and cracks)
    part = g.math("MULTIPLY", g.smooth(dpart, 0.014, 0.004), rockness)
    crack = g.math("MULTIPLY", g.smooth(crack_d, 0.008, 0.002), rockness) if crack_d is not None else 0.0
    return rel, tone, part, crack, g.math("MULTIPLY", cav, rockness)


def _geo(g):
    if not hasattr(g, "_geo_node"):
        g._geo_node = g.nt.nodes.new("ShaderNodeNewGeometry")
    return g._geo_node.outputs


def mat_vertex(spec):
    m = bpy.data.materials.new("vertex"); m.use_nodes = True
    nt = m.node_tree; bsdf = nt.nodes["Principled BSDF"]
    a = nt.nodes.new("ShaderNodeVertexColor"); a.layer_name = spec.get("layer", "Col")
    nt.links.new(a.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.65
    return m


def mat_limestone(spec, rock=None, name="limestone"):
    """Limestone, grey to buff bed by bed (a ramp on height), mottled, iron-stained; its surface told by the mesh's
    colour (views.surface_attrs): red the height over the floor, green today's water (mud and a wet sheen up to the
    flood line, a darker flood mark above), blue a dry passage (dust, flowstone patches). Floors (faces looking up)
    hold sediment. Fine bump: scallops and grain. With the rock's structure (rock_images), the beds' tones and the
    partings' and joints' lines come from it, and its relief is displaced (rock_relief)."""
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; bsdf = nt.nodes["Principled BSDF"]; L = nt.links

    def mix(fac, a, b, blend="MIX"):
        n = nt.nodes.new("ShaderNodeMix"); n.data_type = "RGBA"; n.blend_type = blend
        for src, idx in ((fac, 0), (a, 6), (b, 7)):
            if isinstance(src, (int, float)):
                n.inputs[idx].default_value = src
            elif isinstance(src, tuple):
                n.inputs[idx].default_value = (*src, 1.0)
            else:
                L.new(src, n.inputs[idx])
        return n.outputs[2]

    def maprange(v, a, b, c=0.0, d=1.0, smooth=True):
        n = nt.nodes.new("ShaderNodeMapRange"); n.interpolation_type = "SMOOTHSTEP" if smooth else "LINEAR"
        n.inputs["From Min"].default_value = a; n.inputs["From Max"].default_value = b
        n.inputs["To Min"].default_value = c; n.inputs["To Max"].default_value = d
        L.new(v, n.inputs["Value"]); return n.outputs["Result"]

    def math(op, a, b=None, c=None):
        n = nt.nodes.new("ShaderNodeMath"); n.operation = op
        for k, v in enumerate((a, b, c)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[k].default_value = v
            else:
                L.new(v, n.inputs[k])
        return n.outputs[0]

    def fracture(nrm, side=None):
        """(a hall's walls, carved at metres: broken rock in the normals, each Voronoi cell of 1-4 m a plane at its own
        tilt (a fracture face), so the coarse mesh's smooth plaster reads as broken faces; walls and ceilings only
        (`side`: 1 on a wall); the cells' edges drawn as lines read as crazy paving; spec["fracture"] its strength)"""
        if spec.get("fracture", 0.0) <= 0:
            return nrm
        for scale, w_ in ((0.3, 1.0), (0.8, 0.45)):
            vo = nt.nodes.new("ShaderNodeTexVoronoi"); vo.feature = "F1"; vo.inputs["Scale"].default_value = scale
            vo.inputs["Randomness"].default_value = 1.0
            L.new(tc.outputs["Object"], vo.inputs["Vector"])
            rel = nt.nodes.new("ShaderNodeVectorMath"); rel.operation = "SUBTRACT"
            L.new(tc.outputs["Object"], rel.inputs[0]); L.new(vo.outputs["Position"], rel.inputs[1])
            tilt = nt.nodes.new("ShaderNodeVectorMath"); tilt.operation = "SUBTRACT"
            L.new(vo.outputs["Color"], tilt.inputs[0]); tilt.inputs[1].default_value = (0.5, 0.5, 0.5)
            dot = nt.nodes.new("ShaderNodeVectorMath"); dot.operation = "DOT_PRODUCT"
            L.new(rel.outputs["Vector"], dot.inputs[0]); L.new(tilt.outputs["Vector"], dot.inputs[1])
            b2 = nt.nodes.new("ShaderNodeBump"); b2.inputs["Distance"].default_value = 0.5
            st_ = float(spec["fracture"]) * w_
            if side is not None:
                L.new(math("MULTIPLY", side, st_), b2.inputs["Strength"])
            else:
                b2.inputs["Strength"].default_value = st_
            L.new(dot.outputs["Value"], b2.inputs["Height"]); L.new(nrm, b2.inputs["Normal"]); nrm = b2.outputs["Normal"]
        return nrm

    tc = nt.nodes.new("ShaderNodeTexCoord")
    attr = nt.nodes.new("ShaderNodeAttribute"); attr.attribute_name = "Col"
    gam = nt.nodes.new("ShaderNodeGamma"); gam.inputs["Gamma"].default_value = 1 / 2.2   # (stored sRGB, read linear)
    L.new(attr.outputs["Color"], gam.inputs["Color"])
    sep = nt.nodes.new("ShaderNodeSeparateColor"); L.new(gam.outputs["Color"], sep.inputs["Color"])
    h = math("MULTIPLY", sep.outputs[0], 4.0)                 # metres over the floor
    active, dry = sep.outputs[1], sep.outputs[2]
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    sepn = nt.nodes.new("ShaderNodeSeparateXYZ"); L.new(geo.outputs["Normal"], sepn.inputs[0])
    up = maprange(sepn.outputs["Z"], 0.55, 0.85)
    relief = None
    if rock is not None:
        g = G(nt); g._geo_node = geo
        relief, tone, part, crack, cav = rock_relief(g, rock, tc.outputs["Object"], active, dry, up, h, spec=spec)
    # the beds: bands along height, distorted, through a ramp of grey to buff tones
    wave = nt.nodes.new("ShaderNodeTexWave"); wave.wave_type = "BANDS"; wave.bands_direction = "Z"
    wave.inputs["Scale"].default_value = spec.get("bed_scale", 0.07); wave.inputs["Distortion"].default_value = 3.0
    wave.inputs["Detail"].default_value = 4.0
    L.new(tc.outputs["Object"], wave.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeValToRGB"); cr = ramp.color_ramp
    # (the bands' tones close together: five contrasting tones through a banded noise drew contour rings on every hall's
    # vault, the reviewer's "contour banding", round 7; found by rendering the same mesh in a plain material: no rings)
    tones = spec.get("tones", [[0.45, 0.44, 0.41], [0.47, 0.45, 0.41], [0.44, 0.43, 0.41], [0.46, 0.44, 0.41], [0.45, 0.43, 0.39]])
    stops = [k / (len(tones) - 1) for k in range(len(tones))]
    if rock is not None:   # (each bed its tone: the hard beds pale grey, the soft ones buff to brown)
        tones = spec.get("bed_tones", [[0.47, 0.46, 0.43], [0.45, 0.44, 0.41], [0.45, 0.43, 0.39], [0.43, 0.41, 0.37]])
        # (the beds' tones close together: over a hall's vault, beds of 0.6-2.4 m in their own tones drew contour-line
        # stripes, round 6; the beds show as the carve's ledges, not as paint)
        stops = [0.0, 0.42, 0.55, 1.0]
    cr.elements[0].color = (*tones[0], 1); cr.elements[1].color = (*tones[-1], 1)
    for t, at in zip(tones[1:-1], stops[1:-1]):
        e = cr.elements.new(at); e.color = (*t, 1)
    L.new(tone if rock is not None else wave.outputs["Fac"], ramp.inputs["Fac"])
    mott = nt.nodes.new("ShaderNodeTexNoise"); mott.inputs["Scale"].default_value = 0.8; mott.inputs["Detail"].default_value = 10.0
    L.new(tc.outputs["Object"], mott.inputs["Vector"])
    col = mix(spec.get("mottle", 0.10), ramp.outputs["Color"], mott.outputs["Color"], "MULTIPLY")
    # a wall's own weathering, at the scale of the wall: patina darker and browner over zones of 10-40 m, and seepage
    # streaks running down the walls (a noise stretched along height), so a hall's vault is not one even plaster
    pat = nt.nodes.new("ShaderNodeTexNoise"); pat.inputs["Scale"].default_value = spec.get("patina_scale", 0.045)
    pat.inputs["Detail"].default_value = 3.0; L.new(tc.outputs["Object"], pat.inputs["Vector"])
    col = mix(maprange(pat.outputs["Fac"], 0.42, 0.62, 0.0, spec.get("patina", 0.30)), col, (0.20, 0.17, 0.14), "MULTIPLY")
    sq = nt.nodes.new("ShaderNodeMapping"); sq.inputs["Scale"].default_value = (1.0, 1.0, 0.06)
    L.new(tc.outputs["Object"], sq.inputs["Vector"])
    stk = nt.nodes.new("ShaderNodeTexNoise"); stk.inputs["Scale"].default_value = 0.6; stk.inputs["Detail"].default_value = 4.0
    L.new(sq.outputs["Vector"], stk.inputs["Vector"])
    side_ = math("SUBTRACT", 1.0, up)
    streak_col = tuple(spec.get("streak_color", [0.16, 0.14, 0.12]))
    col = mix(math("MULTIPLY", maprange(stk.outputs["Fac"], 0.55, 0.68, 0.0, spec.get("streaks", 0.3)), side_), col, streak_col)
    # iron stains: rust-brown where a slow noise runs high
    st = nt.nodes.new("ShaderNodeTexNoise"); st.inputs["Scale"].default_value = 0.25; st.inputs["Detail"].default_value = 6.0
    L.new(tc.outputs["Object"], st.inputs["Vector"])
    col = mix(maprange(st.outputs["Fac"], 0.58, 0.72, 0.0, spec.get("stains", 0.0)), col, (0.45, 0.30, 0.18))   # (off by
    # default: rust-brown blotches with no cause read as random decals, round 6)
    # dry passages: dust, and flowstone (cream to orange) in patches on the walls below 3 m
    fl = nt.nodes.new("ShaderNodeTexNoise"); fl.inputs["Scale"].default_value = 0.12; fl.inputs["Detail"].default_value = 2.0   # (patches
    # of a few metres: at 0.35 with fine detail, a hall's vault took metre flecks like paint)
    L.new(tc.outputs["Object"], fl.inputs["Vector"])
    flow = math("MULTIPLY", math("MULTIPLY", maprange(fl.outputs["Fac"], 0.60, 0.68), dry), maprange(h, 3.0, 2.0))
    dry_dust = float(spec.get("dry_dust", 0.25))
    if dry_dust > 0.0:
        col = mix(math("MULTIPLY", dry, dry_dust), col, tuple(spec.get("dust_color", [0.70, 0.67, 0.62])))
    col = mix(math("MULTIPLY", flow, spec.get("flowstone", 0.0)), col, (0.80, 0.66, 0.46))   # (off by default: tan
    # patches scattered over a hall's vault were "blotch decals", round 6)
    # today's water: mud and wet sheen up to ~1.2 m, a darker flood mark at 1.4-2.0 m
    mud = math("MULTIPLY", active, maprange(h, 1.5, 0.9))
    col = mix(math("MULTIPLY", mud, 0.85), col, (0.23, 0.19, 0.15))
    mark = math("MULTIPLY", active, math("MULTIPLY", maprange(h, 1.3, 1.5), maprange(h, 2.1, 1.8)))
    col = mix(math("MULTIPLY", mark, 0.45), col, (0.22, 0.21, 0.20))
    if rock is not None:   # (subtle mineral darkening in partings & joints; let real Cycles geometry + AO shade crevices!)
        col = mix(math("MULTIPLY", part, spec.get("partings", 0.12)), col, (0.18, 0.16, 0.14))
        col = mix(math("MULTIPLY", crack, spec.get("crack_dark", 0.25)), col, (0.12, 0.11, 0.10))
        col = mix(math("MULTIPLY", cav, 0.35), col, (0.14, 0.12, 0.10))
    # floors: sediment (plus optional lush moss/grass on high sunlit outdoor ledges & clifftops!)
    col = mix(math("MULTIPLY", up, float(spec.get("sediment_strength", 0.85))), col, tuple(spec.get("sediment", [0.32, 0.28, 0.23])))
    if "ledge_vegetation" in spec:
        veg_col = tuple(spec["ledge_vegetation"])
        veg_str = float(spec.get("ledge_veg_strength", 0.55))
        veg_n = nt.nodes.new("ShaderNodeTexNoise"); veg_n.inputs["Scale"].default_value = 0.14; veg_n.inputs["Detail"].default_value = 6.0
        L.new(tc.outputs["Object"], veg_n.inputs["Vector"])
        veg_m = math("MULTIPLY", math("MULTIPLY", up, maprange(veg_n.outputs["Fac"], 0.36, 0.64, 0.0, veg_str)),
                     maprange(sepn.outputs["Z"], 0.70, 0.92))
        col = mix(veg_m, col, veg_col)
    # Cycles physical Ambient Occlusion crevice & overhang contact darkening (kills flat Play-Doh shading!)
    ao_str = float(spec.get("ao_strength", 0.0))
    if ao_str > 0.0:
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.samples = 2
        ao.inputs["Distance"].default_value = float(spec.get("ao_distance", 4.5))
        L.new(col, ao.inputs["Color"])
        ao_dark = mix(ao_str, (1.0, 1.0, 1.0), ao.outputs["AO"])
        col = mix(1.0, col, ao_dark, "MULTIPLY")
    L.new(col, bsdf.inputs["Base Color"])
    wet = math("MAXIMUM", mud, math("MULTIPLY", up, active))
    base_rough = float(spec.get("roughness", 0.72))
    r_var = float(spec.get("roughness_var", 0.0))
    if r_var > 0.0:
        rn = nt.nodes.new("ShaderNodeTexNoise"); rn.inputs["Scale"].default_value = 1.4; rn.inputs["Detail"].default_value = 6.0
        L.new(tc.outputs["Object"], rn.inputs["Vector"])
        r_mod = maprange(rn.outputs["Fac"], 0.25, 0.75, max(0.25, base_rough - r_var), min(0.98, base_rough + r_var))
        r_wet = nt.nodes.new("ShaderNodeMix"); r_wet.data_type = "FLOAT"
        L.new(wet, r_wet.inputs["Factor"]); L.new(r_mod, r_wet.inputs[2]); r_wet.inputs[3].default_value = 0.22
        L.new(r_wet.outputs[0], bsdf.inputs["Roughness"])
    else:
        L.new(maprange(wet, 0.0, 1.0, base_rough, 0.22, False), bsdf.inputs["Roughness"])
    if relief is not None:   # (the relief displaced; a finer grain bumped)
        disp = nt.nodes.new("ShaderNodeDisplacement"); disp.space = "OBJECT"
        disp.inputs["Midlevel"].default_value = 0.0; disp.inputs["Scale"].default_value = 1.0
        L.new(relief, disp.inputs["Height"])
        L.new(disp.outputs["Displacement"], nt.nodes["Material Output"].inputs["Displacement"])
        m.displacement_method = "BOTH"; m.max_vertex_displacement = float(spec.get("max_displacement", 0.2))
        # the finest layer (a normal map's work): each bed its own grain (the hard beds fine and crystalline, the soft
        # ones coarse and sandy), polished smooth where water runs below its flood line, and almost none on mud
        hardb = maprange(tone, 0.5, 0.45)
        fine = nt.nodes.new("ShaderNodeTexNoise"); fine.inputs["Scale"].default_value = 110.0; fine.inputs["Detail"].default_value = 6.0
        coarse = nt.nodes.new("ShaderNodeTexNoise"); coarse.inputs["Scale"].default_value = 28.0; coarse.inputs["Detail"].default_value = 10.0
        coarse.inputs["Roughness"].default_value = 0.65
        for n_ in (fine, coarse):
            L.new(tc.outputs["Object"], n_.inputs["Vector"])
        grain = mix(hardb, coarse.outputs["Fac"], fine.outputs["Fac"])
        polish = math("MULTIPLY", active, maprange(h, 1.5, 0.9))
        strength = math("MULTIPLY", math("MULTIPLY_ADD", hardb, -0.15, spec.get("grain_bump", 0.32)),
                        math("MULTIPLY", math("MULTIPLY_ADD", polish, -0.7, 1.0), math("MULTIPLY_ADD", math("MULTIPLY", up, dry), -0.8, 1.0)))
        bump = nt.nodes.new("ShaderNodeBump"); L.new(strength, bump.inputs["Strength"])
        bump.inputs["Distance"].default_value = 0.01
        bw = nt.nodes.new("ShaderNodeRGBToBW"); L.new(grain, bw.inputs["Color"])
        L.new(bw.outputs["Val"], bump.inputs["Height"])
        nrm_out = fracture(bump.outputs["Normal"], math("SUBTRACT", 1.0, up))
        extra_bump = float(spec.get("crag_bump", 0.0))
        if extra_bump > 0.0:
            n_cb = nt.nodes.new("ShaderNodeTexNoise")
            n_cb.inputs["Scale"].default_value = float(spec.get("crag_bump_scale", 2.4))
            n_cb.inputs["Detail"].default_value = 12.0
            n_cb.inputs["Roughness"].default_value = 0.68
            L.new(tc.outputs["Object"], n_cb.inputs["Vector"])
            v_cb = nt.nodes.new("ShaderNodeTexVoronoi"); v_cb.feature = "DISTANCE_TO_EDGE"
            v_cb.inputs["Scale"].default_value = float(spec.get("crag_bump_scale", 2.4)) * 0.45
            L.new(tc.outputs["Object"], v_cb.inputs["Vector"])
            cb_h = math("MULTIPLY_ADD", v_cb.outputs["Distance"], 0.45, n_cb.outputs["Fac"])
            cb_node = nt.nodes.new("ShaderNodeBump")
            cb_node.inputs["Strength"].default_value = extra_bump
            cb_node.inputs["Distance"].default_value = float(spec.get("crag_bump_dist", 0.16))
            L.new(cb_h, cb_node.inputs["Height"])
            L.new(nrm_out, cb_node.inputs["Normal"])
            nrm_out = cb_node.outputs["Normal"]
        L.new(nrm_out, bsdf.inputs["Normal"])
        return m
    # bump: scallops (smooth voronoi) and grain
    vor = nt.nodes.new("ShaderNodeTexVoronoi"); vor.feature = "SMOOTH_F1"
    vor.inputs["Scale"].default_value = spec.get("scallop_scale", 3.0)
    L.new(tc.outputs["Object"], vor.inputs["Vector"])
    grain = nt.nodes.new("ShaderNodeTexNoise"); grain.inputs["Scale"].default_value = 22.0; grain.inputs["Detail"].default_value = 12.0
    L.new(tc.outputs["Object"], grain.inputs["Vector"])
    bump = nt.nodes.new("ShaderNodeBump"); bump.inputs["Strength"].default_value = spec.get("bump", 0.5)
    bump.inputs["Distance"].default_value = 0.05
    L.new(math("ADD", vor.outputs["Distance"], math("MULTIPLY", grain.outputs["Fac"], 0.6)), bump.inputs["Height"])
    # Also support high-frequency multi-scale rock normal bump for outdoor cliffs & non-displaced boulders
    extra_bump = float(spec.get("crag_bump", 0.0))
    if extra_bump > 0.0:
        n_cb = nt.nodes.new("ShaderNodeTexNoise")
        n_cb.inputs["Scale"].default_value = float(spec.get("crag_bump_scale", 2.4))
        n_cb.inputs["Detail"].default_value = 12.0
        n_cb.inputs["Roughness"].default_value = 0.68
        L.new(tc.outputs["Object"], n_cb.inputs["Vector"])
        v_cb = nt.nodes.new("ShaderNodeTexVoronoi"); v_cb.feature = "DISTANCE_TO_EDGE"
        v_cb.inputs["Scale"].default_value = float(spec.get("crag_bump_scale", 2.4)) * 0.45
        L.new(tc.outputs["Object"], v_cb.inputs["Vector"])
        cb_h = math("MULTIPLY_ADD", v_cb.outputs["Distance"], 0.45, n_cb.outputs["Fac"])
        cb_node = nt.nodes.new("ShaderNodeBump")
        cb_node.inputs["Strength"].default_value = extra_bump
        cb_node.inputs["Distance"].default_value = float(spec.get("crag_bump_dist", 0.14))
        L.new(cb_h, cb_node.inputs["Height"])
        L.new(fracture(bump.outputs["Normal"], math("SUBTRACT", 1.0, up)), cb_node.inputs["Normal"])
        L.new(cb_node.outputs["Normal"], bsdf.inputs["Normal"])
        return m
    L.new(fracture(bump.outputs["Normal"], math("SUBTRACT", 1.0, up)), bsdf.inputs["Normal"])
    return m


def mat_terrain(spec):
    m = bpy.data.materials.new("terrain"); m.use_nodes = True
    nt = m.node_tree; bsdf = nt.nodes["Principled BSDF"]; L = nt.links
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ"); L.new(geo.outputs["Normal"], sep.inputs[0])
    pos = nt.nodes.new("ShaderNodeSeparateXYZ"); L.new(geo.outputs["Position"], pos.inputs[0])
    # Natural slope-driven rock vs vegetation blend broken up by multi-scale 3D noise (ZERO periodic zebra stripes!)
    n_brk = nt.nodes.new("ShaderNodeTexNoise")
    n_brk.inputs["Scale"].default_value = 0.018; n_brk.inputs["Detail"].default_value = 7.0; n_brk.inputs["Roughness"].default_value = 0.62
    L.new(tc.outputs["Object"], n_brk.inputs["Vector"])
    nz_j = nt.nodes.new("ShaderNodeMath"); nz_j.operation = "MULTIPLY_ADD"
    nz_j.inputs[1].default_value = 0.14
    L.new(n_brk.outputs["Fac"], nz_j.inputs[0]); L.new(sep.outputs["Z"], nz_j.inputs[2])
    mr = nt.nodes.new("ShaderNodeMapRange"); mr.interpolation_type = "SMOOTHSTEP"
    mr.inputs["From Min"].default_value = float(spec.get("slope_min", 0.72))
    mr.inputs["From Max"].default_value = float(spec.get("slope_max", 0.90))
    L.new(nz_j.outputs[0], mr.inputs["Value"])

    # Two-tone natural bedrock variation from multi-scale 3D noise (never periodic wave stripes!)
    n_rock = nt.nodes.new("ShaderNodeTexNoise")
    n_rock.inputs["Scale"].default_value = float(spec.get("rock_scale", 0.022))
    n_rock.inputs["Detail"].default_value = 10.0; n_rock.inputs["Roughness"].default_value = 0.68
    L.new(tc.outputs["Object"], n_rock.inputs["Vector"])
    rock_a = (*spec.get("rock", [0.42, 0.40, 0.36]), 1.0)
    rock_b = (*spec.get("rock_alt", [r * 0.68 for r in spec.get("rock", [0.42, 0.40, 0.36])]), 1.0)
    rmix = nt.nodes.new("ShaderNodeMix"); rmix.data_type = "RGBA"
    rmix.inputs[6].default_value = rock_a; rmix.inputs[7].default_value = rock_b
    L.new(n_rock.outputs["Fac"], rmix.inputs["Factor"])

    # Natural multi-scale foliage/moss/soil mottling
    n_veg = nt.nodes.new("ShaderNodeTexNoise")
    n_veg.inputs["Scale"].default_value = float(spec.get("noise_scale", 0.032))
    n_veg.inputs["Detail"].default_value = 9.0; n_veg.inputs["Roughness"].default_value = 0.65
    L.new(tc.outputs["Object"], n_veg.inputs["Vector"])
    grass_a = (*spec.get("grass", [0.14, 0.21, 0.08]), 1.0)
    grass_b = (*spec.get("grass_alt", [g * 0.62 for g in spec.get("grass", [0.14, 0.21, 0.08])]), 1.0)
    vmix = nt.nodes.new("ShaderNodeMix"); vmix.data_type = "RGBA"
    vmix.inputs[6].default_value = grass_a; vmix.inputs[7].default_value = grass_b
    L.new(n_veg.outputs["Fac"], vmix.inputs["Factor"])

    # 3D Hemisphere Sky-Visibility (`AmbientOcclusion`) gate so dark cave alcoves, arch vaults & deep cliff overhangs
    # get dry sandy/rocky scree floors instead of bright green lawn grass growing underground!
    scree_col = (*spec.get("scree", [r * 0.86 for r in spec.get("rock", [0.42, 0.40, 0.36])]), 1.0)
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 6
    ao.inputs["Distance"].default_value = float(spec.get("veg_ao_dist", 28.0))
    ao_mr = nt.nodes.new("ShaderNodeMapRange"); ao_mr.interpolation_type = "SMOOTHSTEP"
    ao_mr.inputs["From Min"].default_value = float(spec.get("veg_ao_min", 0.52))
    ao_mr.inputs["From Max"].default_value = float(spec.get("veg_ao_max", 0.82))
    L.new(ao.outputs["AO"], ao_mr.inputs["Value"])

    fl_mix = nt.nodes.new("ShaderNodeMix"); fl_mix.data_type = "RGBA"
    fl_mix.inputs[6].default_value = scree_col
    L.new(vmix.outputs[2], fl_mix.inputs[7])
    L.new(ao_mr.outputs["Result"], fl_mix.inputs["Factor"])

    mix = nt.nodes.new("ShaderNodeMix"); mix.data_type = "RGBA"
    L.new(rmix.outputs[2], mix.inputs[6])
    L.new(fl_mix.outputs[2], mix.inputs[7])
    L.new(mr.outputs["Result"], mix.inputs["Factor"])
    col_out = mix.outputs[2]

    # Optional alpine snowline on high distant peaks (e.g. Nordic fjords!)
    if "snow_z" in spec:
        sz_j = nt.nodes.new("ShaderNodeMath"); sz_j.operation = "MULTIPLY_ADD"
        sz_j.inputs[1].default_value = 45.0
        L.new(n_brk.outputs["Fac"], sz_j.inputs[0]); L.new(pos.outputs["Z"], sz_j.inputs[2])
        smr = nt.nodes.new("ShaderNodeMapRange"); smr.interpolation_type = "SMOOTHSTEP"
        smr.inputs["From Min"].default_value = float(spec["snow_z"])
        smr.inputs["From Max"].default_value = float(spec["snow_z"]) + 90.0
        L.new(sz_j.outputs[0], smr.inputs["Value"])
        # Snow clings more on gentler upper slopes than vertical black cliffs
        s_sl = nt.nodes.new("ShaderNodeMapRange"); s_sl.interpolation_type = "SMOOTHSTEP"
        s_sl.inputs["From Min"].default_value = 0.48; s_sl.inputs["From Max"].default_value = 0.78
        L.new(sep.outputs["Z"], s_sl.inputs["Value"])
        smul = nt.nodes.new("ShaderNodeMath"); smul.operation = "MULTIPLY"
        L.new(smr.outputs["Result"], smul.inputs[0]); L.new(s_sl.outputs["Result"], smul.inputs[1])
        snmix = nt.nodes.new("ShaderNodeMix"); snmix.data_type = "RGBA"
        L.new(smul.outputs[0], snmix.inputs["Factor"])
        L.new(col_out, snmix.inputs[6])
        snmix.inputs[7].default_value = (0.76, 0.80, 0.86, 1.0)
        col_out = snmix.outputs[2]

    # Broad terrain shading variation + optional Rayleigh aerial perspective for multi-km in-game vistas!
    mod = nt.nodes.new("ShaderNodeMix"); mod.data_type = "RGBA"; mod.blend_type = "MULTIPLY"
    mod.inputs["Factor"].default_value = float(spec.get("mottle", 0.24))
    L.new(col_out, mod.inputs[6]); L.new(n_rock.outputs["Color"], mod.inputs[7])
    base_col_out = mod.outputs[2]
    if float(spec.get("aerial_haze_end", 0.0)) > 0.0:
        cd = nt.nodes.new("ShaderNodeCameraData")
        hmr = nt.nodes.new("ShaderNodeMapRange"); hmr.interpolation_type = "SMOOTHSTEP"
        hmr.inputs["From Min"].default_value = float(spec.get("aerial_haze_start", 550.0))
        hmr.inputs["From Max"].default_value = float(spec.get("aerial_haze_end", 6200.0))
        L.new(cd.outputs["View Z Depth"], hmr.inputs["Value"])
        hmul = nt.nodes.new("ShaderNodeMath"); hmul.operation = "MULTIPLY"
        hmul.inputs[1].default_value = float(spec.get("aerial_haze_max", 0.58))
        L.new(hmr.outputs["Result"], hmul.inputs[0])
        hmix = nt.nodes.new("ShaderNodeMix"); hmix.data_type = "RGBA"
        L.new(hmul.outputs[0], hmix.inputs["Factor"])
        L.new(base_col_out, hmix.inputs[6])
        hmix.inputs[7].default_value = (*spec.get("aerial_haze_color", [0.66, 0.73, 0.82]), 1.0)
        base_col_out = hmix.outputs[2]
    L.new(base_col_out, bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = float(spec.get("roughness", 0.88))
    bump_str = float(spec.get("bump", 0.72))
    if bump_str > 0.0:
        # Three-scale mountain crag + Voronoi cliff fracture + fine rock grain bump & optional true displacement
        n_mac = nt.nodes.new("ShaderNodeTexNoise")
        n_mac.inputs["Scale"].default_value = 0.025; n_mac.inputs["Detail"].default_value = 12.0; n_mac.inputs["Roughness"].default_value = 0.72
        L.new(tc.outputs["Object"], n_mac.inputs["Vector"])
        v_crg = nt.nodes.new("ShaderNodeTexVoronoi"); v_crg.feature = "F1"
        v_crg.inputs["Scale"].default_value = 0.045; v_crg.inputs["Randomness"].default_value = 0.95
        L.new(tc.outputs["Object"], v_crg.inputs["Vector"])
        mix_h = nt.nodes.new("ShaderNodeMath"); mix_h.operation = "MULTIPLY_ADD"
        mix_h.inputs[1].default_value = 0.45
        L.new(v_crg.outputs["Distance"], mix_h.inputs[0]); L.new(n_mac.outputs["Fac"], mix_h.inputs[2])
        bmp_m = nt.nodes.new("ShaderNodeBump")
        bmp_m.inputs["Strength"].default_value = min(1.0, bump_str * 1.25)
        bmp_m.inputs["Distance"].default_value = 5.5
        L.new(mix_h.outputs[0], bmp_m.inputs["Height"])
        n_b = nt.nodes.new("ShaderNodeTexNoise")
        n_b.inputs["Scale"].default_value = 0.24; n_b.inputs["Detail"].default_value = 10.0; n_b.inputs["Roughness"].default_value = 0.70
        L.new(tc.outputs["Object"], n_b.inputs["Vector"])
        bmp = nt.nodes.new("ShaderNodeBump")
        bmp.inputs["Strength"].default_value = min(1.0, bump_str * 0.85); bmp.inputs["Distance"].default_value = 0.95
        L.new(n_b.outputs["Fac"], bmp.inputs["Height"])
        L.new(bmp_m.outputs["Normal"], bmp.inputs["Normal"])
        L.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
        disp_m = float(spec.get("displace_m", 0.0))
        if disp_m > 0.0:
            sub_h = nt.nodes.new("ShaderNodeMath"); sub_h.operation = "SUBTRACT"
            sub_h.inputs[1].default_value = 0.65
            L.new(mix_h.outputs[0], sub_h.inputs[0])
            disp = nt.nodes.new("ShaderNodeDisplacement"); disp.space = "OBJECT"
            disp.inputs["Midlevel"].default_value = 0.0; disp.inputs["Scale"].default_value = disp_m
            L.new(sub_h.outputs[0], disp.inputs["Height"])
            L.new(disp.outputs["Displacement"], nt.nodes["Material Output"].inputs["Displacement"])
            m.displacement_method = "BOTH"; m.max_vertex_displacement = disp_m * 1.5
    return m


def mat_water(spec):
    m = bpy.data.materials.new("water"); m.use_nodes = True
    nt = m.node_tree; bsdf = nt.nodes["Principled BSDF"]; out = nt.nodes["Material Output"]; L = nt.links
    bsdf.inputs["Base Color"].default_value = (*spec.get("color", [0.04, 0.07, 0.10]), 1)
    bsdf.inputs["Roughness"].default_value = float(spec.get("roughness", 0.11))
    if "IOR" in bsdf.inputs:
        bsdf.inputs["IOR"].default_value = 1.333
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = float(spec.get("specular", 0.65))
    # Never apply an unbumped clearcoat lacquer over water (caused dead-flat CG mirror slabs!)
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = float(spec.get("coat", 0.0))
    wave_str = float(spec.get("wave_strength", 0.35))
    if wave_str > 0.0:
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        ws = float(spec.get("wave_scale", 0.14))
        w_dist = float(spec.get("wave_distance", 0.28))
        # 1) Directional wind swells (anisotropic along crest direction)
        mp1 = nt.nodes.new("ShaderNodeMapping")
        mp1.inputs["Scale"].default_value = (1.0, float(spec.get("swell_aniso", 2.4)), 1.0)
        mp1.inputs["Rotation"].default_value = (0.0, 0.0, float(spec.get("wave_angle", 0.35)))
        L.new(geo.outputs["Position"], mp1.inputs["Vector"])
        n1 = nt.nodes.new("ShaderNodeTexNoise")
        n1.inputs["Scale"].default_value = ws
        n1.inputs["Detail"].default_value = 5.0
        n1.inputs["Roughness"].default_value = 0.54
        L.new(mp1.outputs["Vector"], n1.inputs["Vector"])
        # 2) Cross-chop waves at oblique angle
        mp2 = nt.nodes.new("ShaderNodeMapping")
        mp2.inputs["Scale"].default_value = (1.8, 1.0, 1.0)
        mp2.inputs["Rotation"].default_value = (0.0, 0.0, float(spec.get("wave_angle", 0.35)) - 0.65)
        L.new(geo.outputs["Position"], mp2.inputs["Vector"])
        n2 = nt.nodes.new("ShaderNodeTexNoise")
        n2.inputs["Scale"].default_value = ws * 3.8
        n2.inputs["Detail"].default_value = 6.0
        n2.inputs["Roughness"].default_value = 0.58
        L.new(mp2.outputs["Vector"], n2.inputs["Vector"])
        # 3) Fine capillary wind ripples
        n3 = nt.nodes.new("ShaderNodeTexNoise")
        n3.inputs["Scale"].default_value = ws * 14.0
        n3.inputs["Detail"].default_value = 5.0
        n3.inputs["Roughness"].default_value = 0.60
        L.new(geo.outputs["Position"], n3.inputs["Vector"])
        add1 = nt.nodes.new("ShaderNodeMath"); add1.operation = "MULTIPLY_ADD"
        add1.inputs[1].default_value = 0.45
        L.new(n2.outputs["Fac"], add1.inputs[0]); L.new(n1.outputs["Fac"], add1.inputs[2])
        add2 = nt.nodes.new("ShaderNodeMath"); add2.operation = "MULTIPLY_ADD"
        add2.inputs[1].default_value = 0.22
        L.new(n3.outputs["Fac"], add2.inputs[0]); L.new(add1.outputs[0], add2.inputs[2])
        bmp = nt.nodes.new("ShaderNodeBump")
        bmp.inputs["Strength"].default_value = min(1.0, wave_str)
        bmp.inputs["Distance"].default_value = w_dist
        L.new(add2.outputs[0], bmp.inputs["Height"])
        L.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])

    # Optional camera-distance atmospheric mist fade (melts open ocean horizon smoothly into sky haze!)
    mist_end = float(spec.get("mist_end", 0.0))
    if mist_end > 0.0:
        mist_start = float(spec.get("mist_start", mist_end * 0.08))
        mist_str = float(spec.get("mist_strength", 0.92))
        mist_col = (*spec.get("mist_color", [0.80, 0.82, 0.84]), 1.0)
        cd = nt.nodes.new("ShaderNodeCameraData")
        lp = nt.nodes.new("ShaderNodeLightPath")
        mr = nt.nodes.new("ShaderNodeMapRange"); mr.interpolation_type = "SMOOTHSTEP"
        mr.inputs["From Min"].default_value = mist_start; mr.inputs["From Max"].default_value = mist_end
        mr.inputs["To Min"].default_value = 0.0; mr.inputs["To Max"].default_value = mist_str
        L.new(cd.outputs["View Z Depth"], mr.inputs["Value"])
        m_fac = nt.nodes.new("ShaderNodeMath"); m_fac.operation = "MULTIPLY"
        L.new(mr.outputs["Result"], m_fac.inputs[0]); L.new(lp.outputs["Is Camera Ray"], m_fac.inputs[1])
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = mist_col
        em.inputs["Strength"].default_value = float(spec.get("mist_emit", 0.98))
        m_sh = nt.nodes.new("ShaderNodeMixShader")
        L.new(m_fac.outputs[0], m_sh.inputs["Fac"])
        L.new(bsdf.outputs["BSDF"], m_sh.inputs[1])
        L.new(em.outputs["Emission"], m_sh.inputs[2])
        L.new(m_sh.outputs["Shader"], out.inputs["Surface"])
    return m


def mat_ghost(spec):
    """The ground made translucent for a block diagram: the terrain's colours (grass on the flats, rock on the steep),
    optional topographic elevation contours, and `alpha` opacity so the caves inside read clearly."""
    m = mat_terrain(spec); m.name = "ghost"
    nt = m.node_tree; L = nt.links; bsdf = nt.nodes["Principled BSDF"]; out = nt.nodes["Material Output"]
    c_step = float(spec.get("contour_step", 0.0))
    if c_step > 0.0:
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        sep = nt.nodes.new("ShaderNodeSeparateXYZ"); L.new(geo.outputs["Position"], sep.inputs[0])
        mod = nt.nodes.new("ShaderNodeMath"); mod.operation = "MODULO"
        mod.inputs[1].default_value = c_step
        L.new(sep.outputs["Z"], mod.inputs[0])
        frac = nt.nodes.new("ShaderNodeMath"); frac.operation = "DIVIDE"
        frac.inputs[1].default_value = c_step
        L.new(mod.outputs[0], frac.inputs[0])
        line = nt.nodes.new("ShaderNodeMapRange"); line.interpolation_type = "SMOOTHSTEP"
        line.inputs["From Min"].default_value = 0.06; line.inputs["From Max"].default_value = 0.0
        L.new(frac.outputs[0], line.inputs["Value"])
        mul = nt.nodes.new("ShaderNodeMath"); mul.operation = "MULTIPLY"
        mul.inputs[1].default_value = float(spec.get("contour_strength", 0.45))
        L.new(line.outputs["Result"], mul.inputs[0])
        base_link = bsdf.inputs["Base Color"].links[0].from_socket if bsdf.inputs["Base Color"].links else None
        cmix = nt.nodes.new("ShaderNodeMix"); cmix.data_type = "RGBA"
        L.new(mul.outputs[0], cmix.inputs["Factor"])
        if base_link is not None:
            L.new(base_link, cmix.inputs[6])
        cmix.inputs[7].default_value = (*spec.get("contour_color", [0.85, 0.90, 0.96]), 1.0)
        L.new(cmix.outputs[2], bsdf.inputs["Base Color"])
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mx = nt.nodes.new("ShaderNodeMixShader"); mx.inputs["Fac"].default_value = float(spec.get("alpha", 0.3))
    L.new(tr.outputs[0], mx.inputs[1]); L.new(bsdf.outputs[0], mx.inputs[2]); L.new(mx.outputs[0], out.inputs["Surface"])
    m.blend_method = "BLEND" if hasattr(m, "blend_method") else None
    return m


def mat_glow(spec):
    """Vertex colours lit and glowing a little of their own, to read through a translucent ground."""
    m = mat_vertex(spec); m.name = "glow"
    nt = m.node_tree; bsdf = nt.nodes["Principled BSDF"]
    a = [n for n in nt.nodes if n.type == "VERTEX_COLOR"][0]
    nt.links.new(a.outputs["Color"], bsdf.inputs["Emission Color"])
    bsdf.inputs["Emission Strength"].default_value = float(spec.get("emission", 0.6))
    return m


def mat_veil(spec):
    """The ground's surface over a block diagram: the ghost's colours, more of it opaque (its own `alpha`), so the land
    on top reads while the box's sides stay clear for the caves."""
    m = mat_ghost(spec); m.name = "veil"
    return m


def mat_clay(spec, rock=None, name="clay"):
    """Pure untextured monochrome matte geological clay with optional true 3D geometric micro-detail:
    - C++17 `rock_npz` adaptive Cycles micropolygon displacement (crisp bed edges, parting grooves, conjugate joints!)
    - Pure geometric Voronoi broken-rock planar cleavage (`fracture`) + fine stone micro-grain (`micro_grain`)
    - Physical Ambient Occlusion cavity shading + zero-noise camera-distance aerial perspective (`mist_end`)!
    ZERO PBR color textures or painted biome decals — 100% pure sculptural monochrome clay.
    """
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; bsdf = nt.nodes["Principled BSDF"]; out = nt.nodes["Material Output"]; L = nt.links
    base_col = (*spec.get("color", [0.76, 0.74, 0.70]), 1.0)
    tc = nt.nodes.new("ShaderNodeTexCoord")
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    sepn = nt.nodes.new("ShaderNodeSeparateXYZ"); L.new(geo.outputs["Normal"], sepn.inputs[0])

    def _mix_rgba(fac, a, b, blend="MIX"):
        n = nt.nodes.new("ShaderNodeMix"); n.data_type = "RGBA"; n.blend_type = blend
        for src, idx in ((fac, 0), (a, 6), (b, 7)):
            if isinstance(src, (int, float)):
                n.inputs[idx].default_value = src
            elif isinstance(src, tuple):
                n.inputs[idx].default_value = (*src, 1.0) if len(src) == 3 else src
            else:
                L.new(src, n.inputs[idx])
        return n.outputs[2]

    def _mr(v, a, b, c=0.0, d=1.0, smooth=True):
        n = nt.nodes.new("ShaderNodeMapRange"); n.interpolation_type = "SMOOTHSTEP" if smooth else "LINEAR"
        n.inputs["From Min"].default_value = a; n.inputs["From Max"].default_value = b
        n.inputs["To Min"].default_value = c; n.inputs["To Max"].default_value = d
        L.new(v, n.inputs["Value"]); return n.outputs["Result"]

    def _math(op, a, b=None):
        n = nt.nodes.new("ShaderNodeMath"); n.operation = op
        for k, v in enumerate((a, b)):
            if v is None:
                continue
            if isinstance(v, (int, float)):
                n.inputs[k].default_value = v
            else:
                L.new(v, n.inputs[k])
        return n.outputs[0]

    # Subtle monochrome clay shading (base albedo + optional physical AO cavity darkening)
    col_sock = None
    ao_str = float(spec.get("ao_strength", 0.42))
    if ao_str > 0.0:
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.samples = int(spec.get("ao_samples", 4))
        ao.inputs["Distance"].default_value = float(spec.get("ao_distance", 10.0))
        ao.inputs["Color"].default_value = base_col
        ao_dark = _mix_rgba(ao_str, (1.0, 1.0, 1.0, 1.0), ao.outputs["AO"])
        col_sock = _mix_rgba(1.0, base_col, ao_dark, "MULTIPLY")
    else:
        col_sock = None

    # Optional C++17 `rock_npz` true 3D geometric micropolygon displacement (pure monochrome clay — ZERO painted cracks!)
    nrm_sock = geo.outputs["Normal"]
    if rock is not None:
        g = G(nt); g._geo_node = geo
        up = _mr(sepn.outputs["Z"], 0.62, 0.88)
        clay_rock_spec = dict(spec)
        clay_rock_spec.setdefault("clean_strata", True)
        clay_rock_spec.setdefault("joint_scale", 0.0)
        clay_rock_spec.setdefault("floor_rough", 0.085)
        relief, _tone, part, crack, _cav = rock_relief(g, rock, tc.outputs["Object"], 0.0, 1.0, up, 4.0, spec=clay_rock_spec)
        # Default ZERO painted albedo lines in pure-clay mode (real 3D geometry + Cycles shadows shade every ledge!)
        p_dark = float(spec.get("parting_ao", 0.0))
        c_dark = float(spec.get("crack_ao", 0.0))
        base_for_cav = col_sock if col_sock is not None else base_col
        if p_dark > 0.0:
            base_for_cav = _mix_rgba(_math("MULTIPLY", part, p_dark), base_for_cav, (0.28, 0.27, 0.25, 1.0))
        if c_dark > 0.0 and isinstance(crack, (int, float)) is False:
            base_for_cav = _mix_rgba(_math("MULTIPLY", crack, c_dark), base_for_cav, (0.18, 0.17, 0.16, 1.0))
        col_sock = base_for_cav
        disp = nt.nodes.new("ShaderNodeDisplacement"); disp.space = "OBJECT"
        disp.inputs["Midlevel"].default_value = 0.0
        disp.inputs["Scale"].default_value = float(spec.get("disp_scale", 1.0))
        L.new(relief, disp.inputs["Height"])
        L.new(disp.outputs["Displacement"], out.inputs["Displacement"])
        m.displacement_method = "BOTH"
        m.max_vertex_displacement = float(spec.get("max_displacement", 0.38))

    # Optional pure geometric domain-warped rock cleavage facets (`fracture`: natural spalled rock faces on steep cliffs,
    # domain-warped by 3D noise so rock spalls NEVER read as straight-edged Voronoi polygon tiles!)
    frac_str = float(spec.get("fracture", 0.0))
    if frac_str > 0.0:
        f_slope = float(spec.get("fracture_slope_max", 0.80))
        side_mask = _mr(sepn.outputs["Z"], f_slope, max(0.1, f_slope - 0.30))
        f_scale = float(spec.get("fracture_scale", 0.35))
        f_dist = float(spec.get("fracture_dist", 0.35))
        # Domain-warp coordinate vector before Voronoi F1 so cleavage edges are jagged & geological
        nw_f = nt.nodes.new("ShaderNodeTexNoise")
        nw_f.inputs["Scale"].default_value = f_scale * 1.4
        nw_f.inputs["Detail"].default_value = 4.0
        nw_f.inputs["Roughness"].default_value = 0.58
        L.new(tc.outputs["Object"], nw_f.inputs["Vector"])
        wv_sub = nt.nodes.new("ShaderNodeVectorMath"); wv_sub.operation = "SUBTRACT"
        L.new(nw_f.outputs["Color"], wv_sub.inputs[0]); wv_sub.inputs[1].default_value = (0.5, 0.5, 0.5)
        wv_sc = nt.nodes.new("ShaderNodeVectorMath"); wv_sc.operation = "SCALE"
        L.new(wv_sub.outputs["Vector"], wv_sc.inputs[0]); wv_sc.inputs["Scale"].default_value = 0.55 / max(f_scale, 1e-3)
        vec_f = nt.nodes.new("ShaderNodeVectorMath"); vec_f.operation = "ADD"
        L.new(tc.outputs["Object"], vec_f.inputs[0]); L.new(wv_sc.outputs["Vector"], vec_f.inputs[1])
        for sc_mul, w_mul in ((1.0, 0.72), (2.3, 0.42)):
            vo = nt.nodes.new("ShaderNodeTexVoronoi"); vo.feature = "F1"
            vo.inputs["Scale"].default_value = f_scale * sc_mul
            vo.inputs["Randomness"].default_value = 1.0
            L.new(vec_f.outputs["Vector"], vo.inputs["Vector"])
            rel_v = nt.nodes.new("ShaderNodeVectorMath"); rel_v.operation = "SUBTRACT"
            L.new(vec_f.outputs["Vector"], rel_v.inputs[0]); L.new(vo.outputs["Position"], rel_v.inputs[1])
            tilt_v = nt.nodes.new("ShaderNodeVectorMath"); tilt_v.operation = "SUBTRACT"
            L.new(vo.outputs["Color"], tilt_v.inputs[0]); tilt_v.inputs[1].default_value = (0.5, 0.5, 0.5)
            dot_v = nt.nodes.new("ShaderNodeVectorMath"); dot_v.operation = "DOT_PRODUCT"
            L.new(rel_v.outputs["Vector"], dot_v.inputs[0]); L.new(tilt_v.outputs["Vector"], dot_v.inputs[1])
            b_f = nt.nodes.new("ShaderNodeBump"); b_f.inputs["Distance"].default_value = f_dist / sc_mul
            L.new(_math("MULTIPLY", side_mask, frac_str * w_mul), b_f.inputs["Strength"])
            L.new(dot_v.outputs["Value"], b_f.inputs["Height"])
            L.new(nrm_sock, b_f.inputs["Normal"])
            nrm_sock = b_f.outputs["Normal"]

    # Optional multi-scale pure-monochrome geological rock & soil micro-relief cascade (`geology_detail`):
    # Pure domain-warped fractal fBm + ridged multifractal normal relief (ZERO albedo paint, ZERO Voronoi polygon tiling!)
    # Bridges macro terrain vertices (2-30 m) down to genuine USGS 3DEP bare-earth crags, strata ledges & gravelly washes.
    g_str = float(spec.get("geology_detail", 0.0))
    if g_str > 0.0:
        g_scale = max(float(spec.get("geology_scale", 0.04)), 1e-4)
        g_relief = float(spec.get("geology_relief", 0.16))
        g_strata = float(spec.get("geology_strata", 2.0))
        g_slope_hi = float(spec.get("geology_rock_slope", 0.94))
        g_slope_lo = max(0.15, g_slope_hi - 0.18)
        # Slope mask: 1.0 on steep rock walls (> ~38 deg), ramping cleanly across 20-38 deg rocky flanks, 0.0 on valley floors
        rock_mask = _mr(sepn.outputs["Z"], g_slope_hi, g_slope_lo, 0.0, 1.0)
        flat_mask = _mr(sepn.outputs["Z"], g_slope_lo, g_slope_hi, 0.0, 1.0)

        # Domain-warp coordinates with smooth low-frequency 3D noise -> organic sinuous bedding, gullies & fractures
        vec_obj = tc.outputs["Object"]
        nw_g = nt.nodes.new("ShaderNodeTexNoise")
        nw_g.inputs["Scale"].default_value = g_scale * 0.85
        nw_g.inputs["Detail"].default_value = 3.0
        nw_g.inputs["Roughness"].default_value = 0.55
        L.new(vec_obj, nw_g.inputs["Vector"])
        gw_sub = nt.nodes.new("ShaderNodeVectorMath"); gw_sub.operation = "SUBTRACT"
        L.new(nw_g.outputs["Color"], gw_sub.inputs[0]); gw_sub.inputs[1].default_value = (0.5, 0.5, 0.5)
        gw_sc = nt.nodes.new("ShaderNodeVectorMath"); gw_sc.operation = "SCALE"
        L.new(gw_sub.outputs["Vector"], gw_sc.inputs[0]); gw_sc.inputs["Scale"].default_value = 0.42 / g_scale
        vec_warp = nt.nodes.new("ShaderNodeVectorMath"); vec_warp.operation = "ADD"
        L.new(vec_obj, vec_warp.inputs[0]); L.new(gw_sc.outputs["Vector"], vec_warp.inputs[1])

        if abs(g_strata - 1.0) > 1e-3:
            mp_st = nt.nodes.new("ShaderNodeMapping")
            mp_st.inputs["Scale"].default_value = (1.0, 1.0, g_strata)
            L.new(vec_warp.outputs["Vector"], mp_st.inputs["Vector"])
            vec_strata = mp_st.outputs["Vector"]
        else:
            vec_strata = vec_warp.outputs["Vector"]

        # 1) Macro erosional ribs & bedrock crag ridges (domain-warped ridged fBm — strong on steep cliffs, faint on flat floors!)
        n_mac = nt.nodes.new("ShaderNodeTexNoise")
        n_mac.inputs["Scale"].default_value = g_scale * 1.15
        n_mac.inputs["Detail"].default_value = 5.0
        n_mac.inputs["Roughness"].default_value = 0.58
        L.new(vec_warp.outputs["Vector"], n_mac.inputs["Vector"])
        ridge_mac = _math("SUBTRACT", 1.0, _math("ABSOLUTE", _math("SUBTRACT", _math("MULTIPLY", n_mac.outputs["Fac"], 2.0), 1.0)))
        b_mac = nt.nodes.new("ShaderNodeBump")
        b_mac.inputs["Distance"].default_value = (g_relief * 0.95) / g_scale
        L.new(_math("MULTIPLY", _math("ADD", _math("MULTIPLY", rock_mask, 0.85), 0.15), g_str * 0.85), b_mac.inputs["Strength"])
        L.new(ridge_mac, b_mac.inputs["Height"])
        L.new(nrm_sock, b_mac.inputs["Normal"])
        nrm_sock = b_mac.outputs["Normal"]

        # 2) Meso stratified cliff ledges & rocky outcrops (Z-stretched ridged multifractal — sharp geological shelves!)
        s_meso = g_scale * 3.4
        n_meso = nt.nodes.new("ShaderNodeTexNoise")
        n_meso.inputs["Scale"].default_value = s_meso
        n_meso.inputs["Detail"].default_value = 6.0
        n_meso.inputs["Roughness"].default_value = 0.58
        L.new(vec_strata, n_meso.inputs["Vector"])
        ridge_m = _math("SUBTRACT", 1.0, _math("ABSOLUTE", _math("SUBTRACT", _math("MULTIPLY", n_meso.outputs["Fac"], 2.0), 1.0)))
        b_meso = nt.nodes.new("ShaderNodeBump")
        b_meso.inputs["Distance"].default_value = (g_relief * 0.78) / s_meso
        L.new(_math("MULTIPLY", _math("ADD", _math("MULTIPLY", rock_mask, 0.74), 0.26), g_str * 0.82), b_meso.inputs["Strength"])
        L.new(ridge_m, b_meso.inputs["Height"])
        L.new(nrm_sock, b_meso.inputs["Normal"])
        nrm_sock = b_meso.outputs["Normal"]

        # 3) Fine alluvial gravel, scree, and braided wash rill texture (pure high-detail fractal noise — ZERO polygon cells!)
        s_fine = g_scale * 11.5
        n_fine = nt.nodes.new("ShaderNodeTexNoise")
        n_fine.inputs["Scale"].default_value = s_fine
        n_fine.inputs["Detail"].default_value = 8.0
        n_fine.inputs["Roughness"].default_value = 0.65
        L.new(vec_warp.outputs["Vector"], n_fine.inputs["Vector"])
        b_fine = nt.nodes.new("ShaderNodeBump")
        b_fine.inputs["Distance"].default_value = (g_relief * 0.58) / s_fine
        fine_w = _math("ADD", _math("MULTIPLY", flat_mask, 0.52), _math("MULTIPLY", rock_mask, 0.78))
        L.new(_math("MULTIPLY", fine_w, g_str * 0.80), b_fine.inputs["Strength"])
        L.new(n_fine.outputs["Fac"], b_fine.inputs["Height"])
        L.new(nrm_sock, b_fine.inputs["Normal"])
        nrm_sock = b_fine.outputs["Normal"]

        # 4) Micro mineral stone/sand grain (eliminates glossy plastic sheen on near-camera surfaces)
        s_mic = g_scale * 36.0
        n_mic = nt.nodes.new("ShaderNodeTexNoise")
        n_mic.inputs["Scale"].default_value = s_mic
        n_mic.inputs["Detail"].default_value = 5.0
        n_mic.inputs["Roughness"].default_value = 0.62
        L.new(vec_obj, n_mic.inputs["Vector"])
        b_mic = nt.nodes.new("ShaderNodeBump")
        b_mic.inputs["Distance"].default_value = (g_relief * 0.42) / s_mic
        b_mic.inputs["Strength"].default_value = min(0.85, g_str * 0.55)
        L.new(n_mic.outputs["Fac"], b_mic.inputs["Height"])
        L.new(nrm_sock, b_mic.inputs["Normal"])
        nrm_sock = b_mic.outputs["Normal"]

    # Optional wind-ripple normal relief strictly on gentle aeolian stoss slopes (keeps 33° slip faces glass-smooth!)
    rip_str = float(spec.get("ripple_strength", 0.0))
    if rip_str > 0.0:
        rip_scale = max(float(spec.get("ripple_scale", 0.35)), 1e-3)
        rip_ang = float(spec.get("ripple_angle", 0.0))
        rip_dist = float(spec.get("ripple_dist", 0.032 / rip_scale))
        # Mask: 0.0 on steep 33° slip faces (normal.z <= 0.85), 1.0 on gentle stoss backs (normal.z >= 0.93)
        stoss_m = _mr(sepn.outputs["Z"], 0.86, 0.94, 0.0, 1.0)
        mp_r = nt.nodes.new("ShaderNodeMapping")
        mp_r.inputs["Rotation"].default_value = (0.0, 0.0, rip_ang)
        L.new(tc.outputs["Object"], mp_r.inputs["Vector"])
        w_r = nt.nodes.new("ShaderNodeTexWave")
        w_r.wave_type = "BANDS"
        w_r.bands_direction = "X"
        w_r.wave_profile = "SIN"
        w_r.inputs["Scale"].default_value = rip_scale
        w_r.inputs["Distortion"].default_value = 2.6
        w_r.inputs["Detail"].default_value = 2.5
        w_r.inputs["Detail Scale"].default_value = 1.4
        L.new(mp_r.outputs["Vector"], w_r.inputs["Vector"])
        # Organic patchiness so ripples breathe naturally across sand sheets
        n_rp = nt.nodes.new("ShaderNodeTexNoise")
        n_rp.inputs["Scale"].default_value = rip_scale * 0.055
        n_rp.inputs["Detail"].default_value = 2.0
        L.new(tc.outputs["Object"], n_rp.inputs["Vector"])
        patch_m = _mr(n_rp.outputs["Fac"], 0.25, 0.75, 0.35, 1.0)
        b_r = nt.nodes.new("ShaderNodeBump")
        b_r.inputs["Distance"].default_value = rip_dist
        L.new(_math("MULTIPLY", _math("MULTIPLY", stoss_m, patch_m), rip_str), b_r.inputs["Strength"])
        L.new(w_r.outputs["Fac"], b_r.inputs["Height"])
        L.new(nrm_sock, b_r.inputs["Normal"])
        nrm_sock = b_r.outputs["Normal"]

    # Optional fine sculpted stone/erosion micro-grain geometric normal detail (eliminates plastic/Play-Doh sheen!)
    mg_str = float(spec.get("micro_grain", 0.0))
    if mg_str > 0.0:
        mg_scale = float(spec.get("micro_scale", 1.8))
        mg_dist = float(spec.get("micro_dist", 0.06))
        # Optional anisotropic stretch along horizontal strata `(1, 1, z_stretch)` for bedded stone!
        z_st = float(spec.get("micro_z_stretch", 1.0))
        vec_in = tc.outputs["Object"]
        if abs(z_st - 1.0) > 1e-3:
            mp = nt.nodes.new("ShaderNodeMapping")
            mp.inputs["Scale"].default_value = (1.0, 1.0, z_st)
            L.new(tc.outputs["Object"], mp.inputs["Vector"])
            vec_in = mp.outputs["Vector"]
        n1 = nt.nodes.new("ShaderNodeTexNoise")
        n1.inputs["Scale"].default_value = mg_scale
        n1.inputs["Detail"].default_value = 10.0; n1.inputs["Roughness"].default_value = 0.65
        L.new(vec_in, n1.inputs["Vector"])
        n2 = nt.nodes.new("ShaderNodeTexNoise")
        n2.inputs["Scale"].default_value = mg_scale * 4.5
        n2.inputs["Detail"].default_value = 8.0; n2.inputs["Roughness"].default_value = 0.60
        L.new(vec_in, n2.inputs["Vector"])
        h_g = _math("ADD", n1.outputs["Fac"], _math("MULTIPLY", n2.outputs["Fac"], 0.42))
        b_g = nt.nodes.new("ShaderNodeBump")
        b_g.inputs["Strength"].default_value = mg_str
        b_g.inputs["Distance"].default_value = mg_dist
        L.new(h_g, b_g.inputs["Height"])
        L.new(nrm_sock, b_g.inputs["Normal"])
        nrm_sock = b_g.outputs["Normal"]

    if nrm_sock is not geo.outputs["Normal"]:
        L.new(nrm_sock, bsdf.inputs["Normal"])

    if col_sock is not None:
        L.new(col_sock, bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = base_col
    bsdf.inputs["Roughness"].default_value = float(spec.get("roughness", 0.86))
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = float(spec.get("specular", 0.24))

    # Optional zero-noise distance aerial perspective (camera-ray only -> zero GI emission leak!)
    mist_end = float(spec.get("mist_end", 0.0))
    if mist_end > 0.0:
        mist_start = float(spec.get("mist_start", mist_end * 0.08))
        mist_str = float(spec.get("mist_strength", 0.52))
        mist_col = (*spec.get("mist_color", [0.76, 0.78, 0.80]), 1.0)
        cd = nt.nodes.new("ShaderNodeCameraData")
        lp = nt.nodes.new("ShaderNodeLightPath")
        m_raw = _math("MULTIPLY", _mr(cd.outputs["View Z Depth"], mist_start, mist_end, 0.0, 1.0), mist_str)
        m_fac = _math("MULTIPLY", m_raw, lp.outputs["Is Camera Ray"])
        em = nt.nodes.new("ShaderNodeEmission")
        em.inputs["Color"].default_value = mist_col
        em.inputs["Strength"].default_value = float(spec.get("mist_emit", 1.05))
        m_sh = nt.nodes.new("ShaderNodeMixShader")
        L.new(m_fac, m_sh.inputs["Fac"])
        L.new(bsdf.outputs["BSDF"], m_sh.inputs[1])
        L.new(em.outputs["Emission"], m_sh.inputs[2])
        L.new(m_sh.outputs["Shader"], out.inputs["Surface"])
    return m


def mat_aquifer(spec):
    """Clean translucent physical water-table surface for cutaway hydrogeology & aquifer visualization."""
    m = bpy.data.materials.new("aquifer"); m.use_nodes = True
    nt = m.node_tree; bsdf = nt.nodes["Principled BSDF"]; out = nt.nodes["Material Output"]; L = nt.links
    bsdf.inputs["Base Color"].default_value = (*spec.get("color", [0.10, 0.42, 0.72]), 1.0)
    bsdf.inputs["Roughness"].default_value = float(spec.get("roughness", 0.12))
    if "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = (*spec.get("color", [0.10, 0.42, 0.72]), 1.0)
        bsdf.inputs["Emission Strength"].default_value = float(spec.get("emission", 0.18))
    tr = nt.nodes.new("ShaderNodeBsdfTransparent")
    mx = nt.nodes.new("ShaderNodeMixShader")
    mx.inputs["Fac"].default_value = float(spec.get("alpha", 0.48))
    L.new(tr.outputs[0], mx.inputs[1]); L.new(bsdf.outputs[0], mx.inputs[2]); L.new(mx.outputs[0], out.inputs["Surface"])
    return m


def mat_pure_clay(spec, rock=None, name="pure_clay"):
    """Geometry-only clay BSDF: single diffuse clay shader with ZERO bump, ZERO AO tint, ZERO mist.
    When `rock` is supplied (3D rock meshes only), applies pure lithology bed/joint displacement only."""
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; out = nt.nodes["Material Output"]; L = nt.links
    for n_ in list(nt.nodes):
        if n_.type == "BSDF_PRINCIPLED":
            nt.nodes.remove(n_)
    diff = nt.nodes.new("ShaderNodeBsdfDiffuse")
    diff.inputs["Color"].default_value = (*spec.get("color", [0.76, 0.74, 0.70]), 1.0)
    diff.inputs["Roughness"].default_value = float(spec.get("roughness", 0.85))
    L.new(diff.outputs["BSDF"], out.inputs["Surface"])
    if rock is not None:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        geo = nt.nodes.new("ShaderNodeNewGeometry")
        sepn = nt.nodes.new("ShaderNodeSeparateXYZ"); L.new(geo.outputs["Normal"], sepn.inputs[0])
        mr = nt.nodes.new("ShaderNodeMapRange"); mr.interpolation_type = "SMOOTHSTEP"
        mr.inputs["From Min"].default_value = 0.62; mr.inputs["From Max"].default_value = 0.88
        L.new(sepn.outputs["Z"], mr.inputs["Value"])
        g = G(nt); g._geo_node = geo
        r_spec = dict(spec)
        r_spec["pure_lithology"] = True
        r_spec["floor_rough"] = 0.0
        relief, _, _, _, _ = rock_relief(g, rock, tc.outputs["Object"], 0.0, 1.0, mr.outputs["Result"], 4.0, spec=r_spec)
        disp = nt.nodes.new("ShaderNodeDisplacement"); disp.space = "OBJECT"
        disp.inputs["Midlevel"].default_value = 0.0
        disp.inputs["Scale"].default_value = float(spec.get("disp_scale", 1.0))
        L.new(relief, disp.inputs["Height"])
        L.new(disp.outputs["Displacement"], out.inputs["Displacement"])
        m.displacement_method = "BOTH"
        m.max_vertex_displacement = float(spec.get("max_displacement", 0.35))
    return m


def mat_flat_water(spec):
    """USGS Lidar Base Specification flat hydro-flattened water: smooth flat specular surface, ZERO wave bump, ZERO mist."""
    m = bpy.data.materials.new("flat_water"); m.use_nodes = True
    nt = m.node_tree; bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*spec.get("color", [0.025, 0.042, 0.062]), 1.0)
    bsdf.inputs["Roughness"].default_value = float(spec.get("roughness", 0.02))
    if "IOR" in bsdf.inputs:
        bsdf.inputs["IOR"].default_value = 1.333
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.5
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = 0.0
    return m


MATERIALS = {"vertex": mat_vertex, "limestone": mat_limestone, "terrain": mat_terrain, "clay": mat_clay,
             "pure_clay": mat_pure_clay, "flat_water": mat_flat_water,
             "aquifer": mat_aquifer, "water": mat_water, "ghost": mat_ghost, "glow": mat_glow, "veil": mat_veil}


def import_ply(spec, mats):
    before = set(bpy.data.objects)
    bpy.ops.wm.ply_import(filepath=spec["path"])
    objs = [o for o in bpy.data.objects if o not in before]
    for o in objs:
        if "offset" in spec:
            o.location = spec["offset"]
        mat_req = spec.get("material", "vertex")
        if spec.get("displace") and mat_req == "pure_clay" and "pure_clay_d" in mats:
            disp = True
            mat_use = mats["pure_clay_d"]
        elif spec.get("displace") and mat_req == "clay" and "clay_d" in mats:
            disp = True
            mat_use = mats["clay_d"]
        elif spec.get("displace") and "limestone_d" in mats:
            disp = True
            mat_use = mats["limestone_d"]
        else:
            disp = False
            mat_use = mats[mat_req]
        o.data.materials.clear(); o.data.materials.append(mat_use)
        if disp:   # (the relief diced to about a pixel near the camera, coarser away)
            sub = o.modifiers.new("relief", "SUBSURF"); sub.subdivision_type = "CATMULL_CLARK"
            sub.use_adaptive_subdivision = True; sub.adaptive_space = "PIXEL"
            sub.adaptive_pixel_size = float(spec.get("pixel", 1.0))
        elif int(spec.get("subdiv", 0)) > 0:
            sub = o.modifiers.new("smooth_subdiv", "SUBSURF"); sub.subdivision_type = "CATMULL_CLARK"
            sub.levels = int(spec["subdiv"]); sub.render_levels = int(spec["subdiv"])
        if spec.get("smooth", True):
            for p in o.data.polygons:
                p.use_smooth = True
        if "smooth_angle" in spec:   # (smooth over gentle bends, sharp at broken edges: a block's faces read as rock,
            # its arrises as fractures; flat-shaded its facets read as folded paper, smooth-shaded its edges as soap)
            for p in o.data.polygons:
                p.use_smooth = True
            ang_rad = math.radians(float(spec["smooth_angle"]))
            if hasattr(o.data, "set_sharp_from_angle"):
                o.data.set_sharp_from_angle(angle=ang_rad)
            mod_es = o.modifiers.new("RockEdgeSplit", "EDGE_SPLIT")
            mod_es.use_edge_angle = True
            mod_es.split_angle = ang_rad
    return objs


def _bilinear_sample_grid(H, ox, oy, dx, xs, ys):
    """Bilinear sample heightfield `H` (row=y, col=x, cell centers at ox+(c+0.5)*dx, oy+(r+0.5)*dx)."""
    ny, nx = H.shape
    fc = np.clip((xs - ox) / dx - 0.5, 0.0, nx - 1.0001)
    fr = np.clip((ys - oy) / dx - 0.5, 0.0, ny - 1.0001)
    c0 = np.floor(fc).astype(np.int32)
    r0 = np.floor(fr).astype(np.int32)
    dc = fc - c0
    dr = fr - r0
    return (
        H[r0, c0] * (1.0 - dc) * (1.0 - dr)
        + H[r0, c0 + 1] * dc * (1.0 - dr)
        + H[r0 + 1, c0] * (1.0 - dc) * dr
        + H[r0 + 1, c0 + 1] * dc * dr
    )


def heightfield(spec, mats):
    z = np.load(spec["npz"]); H = np.asarray(z[spec.get("key", "H")], dtype=np.float64); dx = float(spec.get("dx", 7.5))
    x0, y0, x1, y1 = spec["region"]
    ox, oy = spec.get("origin", (0.0, 0.0))   # (the grid's corner in the world: a padded grid starts off the site)
    c0, c1 = max(int((x0 - ox) / dx), 0), min(int(math.ceil((x1 - ox) / dx)), H.shape[1])
    r0, r1 = max(int((y0 - oy) / dx), 0), min(int(math.ceil((y1 - oy) / dx)), H.shape[0])
    sub = H[r0:r1, c0:c1] + float(spec.get("z_offset", 0.0))
    ny, nx = sub.shape
    if ny < 2 or nx < 2:
        return None, 0
    X, Y = np.meshgrid(ox + (np.arange(c0, c0 + nx) + 0.5) * dx, oy + (np.arange(r0, r0 + ny) + 0.5) * dx)

    # Optional Losasso & Hoppe (2004) outer-10% border morph to coarser clipmap level so ring borders coincide seamlessly
    if "blend_coarse" in spec:
        bc = spec["blend_coarse"]
        Hc = np.asarray(np.load(bc["npz"])[bc.get("key", "H")], dtype=np.float64) + float(bc.get("z_offset", 0.0))
        dxc = float(bc["dx"])
        oxc, oyc = bc.get("origin", (0.0, 0.0))
        zc = _bilinear_sample_grid(Hc, oxc, oyc, dxc, X, Y)
        bf = float(bc.get("band_frac", 0.10))
        bx0, by0, bx1, by1 = [float(v) for v in bc["box"]]
        bw = max((bx1 - bx0) * bf, 2.0 * dx)
        bh = max((by1 - by0) * bf, 2.0 * dx)
        ex = np.minimum(X - bx0, bx1 - X) / bw
        ey = np.minimum(Y - by0, by1 - Y) / bh
        alpha = 1.0 - np.clip(np.minimum(ex, ey), 0.0, 1.0)
        sub = (1.0 - alpha) * sub + alpha * zc

    V = np.stack([X.ravel(), Y.ravel(), sub.ravel()], 1).astype(np.float32)
    r, c = np.meshgrid(np.arange(ny - 1, dtype=np.int32), np.arange(nx - 1, dtype=np.int32), indexing="ij")
    a = (r * nx + c).ravel()
    F = np.stack([a, a + 1, a + nx + 1, a + nx], 1)

    keep = np.ones(len(F), dtype=np.bool_)
    if "hole" in spec:   # (the inner finer ring or carved region replaces the heightfield inside this exact box)
        hx0, hy0, hx1, hy1 = [float(v) for v in spec["hole"]]
        cx_f = 0.25 * (V[F[:, 0], 0] + V[F[:, 1], 0] + V[F[:, 2], 0] + V[F[:, 3], 0])
        cy_f = 0.25 * (V[F[:, 0], 1] + V[F[:, 1], 1] + V[F[:, 2], 1] + V[F[:, 3], 1])
        keep &= ~((cx_f > hx0) & (cx_f < hx1) & (cy_f > hy0) & (cy_f < hy1))
    if "holes" in spec and spec["holes"]:
        cx_f = 0.25 * (V[F[:, 0], 0] + V[F[:, 1], 0] + V[F[:, 2], 0] + V[F[:, 3], 0])
        cy_f = 0.25 * (V[F[:, 0], 1] + V[F[:, 1], 1] + V[F[:, 2], 1] + V[F[:, 3], 1])
        in_any_hole = np.zeros(len(F), dtype=np.bool_)
        for hx0, hy0, hx1, hy1 in spec["holes"]:
            in_any_hole |= ((cx_f > float(hx0)) & (cx_f < float(hx1)) & (cy_f > float(hy0)) & (cy_f < float(hy1)))
        if "hole_min_slope_deg" in spec:
            gy_h, gx_h = np.gradient(sub, dx)
            sl_h = np.degrees(np.arctan(np.hypot(gx_h, gy_h)))
            rad = max(2, int(round(9.0 / max(dx, 0.5))))
            sl_pad = np.pad(sl_h, rad, mode="edge")
            sl_dil = sl_h.copy()
            for dy_s in range(-rad, rad + 1, max(1, rad // 2)):
                for dx_s in range(-rad, rad + 1, max(1, rad // 2)):
                    sl_dil = np.maximum(sl_dil, sl_pad[rad + dy_s:rad + dy_s + ny, rad + dx_s:rad + dx_s + nx])
            rq = np.clip(((cy_f - (oy + r0 * dx)) / dx).astype(np.int32), 0, ny - 1)
            cq = np.clip(((cx_f - (ox + c0 * dx)) / dx).astype(np.int32), 0, nx - 1)
            in_any_hole &= (sl_dil[rq, cq] >= float(spec["hole_min_slope_deg"]))
        keep &= ~in_any_hole

    if "frustum_clip" in spec:
        # A quad's centre is projected through the camera. The quad is in the frame when its centre lands inside
        # the picture widened by frame_pad on every side. Visible rings keep the quads in the frame; a shadow
        # caster (invert_cone) keeps the rest, so the two never overlap.
        fc = spec["frustum_clip"]
        cam_p = np.asarray(fc["cam_loc"], dtype=np.float64)
        look_p = np.asarray(fc["look_at"], dtype=np.float64)
        fwd = look_p - cam_p; fwd /= np.linalg.norm(fwd)
        right3 = np.cross(fwd, np.array([0.0, 0.0, 1.0])); right3 /= np.linalg.norm(right3)
        up3 = np.cross(right3, fwd)
        lens_mm = float(fc.get("lens", 28.0))
        res_x, res_y = fc.get("res", (960, 680))
        pad = 1.0 + float(fc.get("frame_pad", 0.03))
        half_x = (18.0 / lens_mm) * pad
        half_y = (18.0 / lens_mm) * (float(res_y) / float(res_x)) * pad
        rel = 0.25 * (V[F[:, 0]] + V[F[:, 1]] + V[F[:, 2]] + V[F[:, 3]]).astype(np.float64) - cam_p
        depth = rel @ fwd
        safe = np.maximum(depth, 1e-6)
        in_frame = (depth > 0.0) & (np.abs(rel @ right3) <= half_x * safe) & (np.abs(rel @ up3) <= half_y * safe)
        keep &= (~in_frame) if bool(fc.get("invert_cone", False)) else in_frame

    if "max_slope_cut_deg" in spec:
        tan_lim = math.tan(math.radians(float(spec["max_slope_cut_deg"])))
        gy_s, gx_s = np.gradient(sub, dx)
        sl_cell = np.hypot(gx_s, gy_s)[:-1, :-1].ravel()
        keep &= (sl_cell <= tan_lim)

    if not keep.all():
        F = F[keep]
        if len(F) == 0:
            return None, 0
        # Compact vertex array so culled rings never carry unused vertices in Cycles BVH!
        used = np.unique(F.ravel())
        remap = np.full(len(V), -1, dtype=np.int32)
        remap[used] = np.arange(len(used), dtype=np.int32)
        V = V[used]
        F = remap[F]

    me = bpy.data.meshes.new(spec.get("name", "ground"))
    nv = len(V)
    nf = len(F)
    me.vertices.add(nv)
    me.vertices.foreach_set("co", np.ascontiguousarray(V, np.float32).ravel())
    me.loops.add(4 * nf)
    me.loops.foreach_set("vertex_index", np.ascontiguousarray(F, np.int32).ravel())
    me.polygons.add(nf)
    me.polygons.foreach_set("loop_start", np.arange(0, 4 * nf, 4, dtype=np.int32))
    me.polygons.foreach_set("loop_total", np.full(nf, 4, dtype=np.int32))
    me.polygons.foreach_set("use_smooth", np.ones(nf, dtype=bool))
    me.update(calc_edges=True)
    if keep.all():
        uv_layer = me.uv_layers.new(name="UVMap")
        u_arr = np.linspace(0.0, 1.0, nx, dtype=np.float32)
        v_arr = np.linspace(0.0, 1.0, ny, dtype=np.float32)
        UU, VV = np.meshgrid(u_arr, v_arr)
        uv_v = np.stack([UU.ravel(), VV.ravel()], axis=1)
        uv_layer.data.foreach_set("uv", uv_v[F.ravel()].ravel())
    o = bpy.data.objects.new(spec.get("name", "ground"), me); bpy.context.scene.collection.objects.link(o)
    me.materials.append(mats[spec.get("material", "terrain")])
    if not bool(spec.get("visible_camera", True)):
        o.visible_camera = False
        o.visible_glossy = False
        o.visible_diffuse = False
        o.visible_shadow = True
    if spec.get("subdiv", 0) > 0:
        sub_m = o.modifiers.new("detail", "SUBSURF"); sub_m.subdivision_type = "CATMULL_CLARK"
        sub_m.render_levels = int(spec["subdiv"]); sub_m.levels = 1
    if "skirt_z" in spec and keep.all():
        z_bot = float(spec["skirt_z"])
        perim = (
            [(0, c) for c in range(nx)]
            + [(r, nx - 1) for r in range(1, ny)]
            + [(ny - 1, c) for c in range(nx - 2, -1, -1)]
            + [(r, 0) for r in range(ny - 2, 0, -1)]
        )
        m_p = len(perim)
        top_v = [V[r_ * nx + c_].tolist() for r_, c_ in perim]
        bot_v = [[p[0], p[1], z_bot] for p in top_v]
        sv = top_v + bot_v
        sf = [(i, (i + 1) % m_p, m_p + (i + 1) % m_p, m_p + i) for i in range(m_p)]
        c_idx = [m_p + 0, m_p + (nx - 1), m_p + (nx - 1) + (ny - 1), m_p + 2 * (nx - 1) + (ny - 1)]
        sf.append((c_idx[0], c_idx[3], c_idx[2], c_idx[1]))
        sme = bpy.data.meshes.new("ground_skirt")
        sme.from_pydata(sv, [], sf)
        so = bpy.data.objects.new("ground_skirt", sme); bpy.context.scene.collection.objects.link(so)
        sme.materials.append(mats[spec.get("skirt_material", spec.get("material", "ghost"))])
    return o, nf


def haze(spec):
    """Air with a little mist in it over a box (x0, y0, z0, x1, y1, z1): light shafts show in it (a big chamber's
    skylight); density per metre, forward scattering."""
    x0, y0, z0, x1, y1, z1 = spec["box"]
    me = bpy.data.meshes.new("haze")
    V = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    F = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]
    me.from_pydata(V, [], F)
    o = bpy.data.objects.new("haze", me); bpy.context.scene.collection.objects.link(o)
    m = bpy.data.materials.new("haze"); m.use_nodes = True
    nt = m.node_tree; out = nt.nodes["Material Output"]
    for n_ in list(nt.nodes):
        if n_.type == "BSDF_PRINCIPLED":
            nt.nodes.remove(n_)
    vol = nt.nodes.new("ShaderNodeVolumePrincipled")
    vol.inputs["Density"].default_value = float(spec.get("density", 0.003))
    vol.inputs["Anisotropy"].default_value = float(spec.get("anisotropy", 0.6))
    vol.inputs["Color"].default_value = (*spec.get("color", [0.95, 0.95, 0.92]), 1.0)
    nt.links.new(vol.outputs["Volume"], out.inputs["Volume"])
    me.materials.append(m)
    o.visible_shadow = True


def _purge_orphans():
    try:
        bpy.ops.outliner.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    except Exception:
        for block_group in (bpy.data.meshes, bpy.data.materials, bpy.data.images, bpy.data.objects, bpy.data.worlds, bpy.data.lights, bpy.data.cameras, bpy.data.node_groups):
            for b in list(block_group):
                if b.users == 0:
                    block_group.remove(b)


def render_single_job(job):
    clear()
    _purge_orphans()
    setup_render(job)
    world(job)
    camera(job["camera"])
    for l in job.get("lights", []):
        light(l)
    mats = {k: f(job.get("material_params", {}).get(k, {})) for k, f in MATERIALS.items()}
    for k, spec in job.get("material_params", {}).items():   # (a variant: {"base": "glow", ...} under a name of its own)
        if k not in MATERIALS and spec.get("base") in MATERIALS:
            mats[k] = MATERIALS[spec["base"]](spec); mats[k].name = k
    if "rock" in job:
        r_imgs = rock_images(job["rock"])
        mats["limestone_d"] = mat_limestone(job.get("material_params", {}).get("limestone", {}), r_imgs, "limestone_d")
        mats["clay_d"] = mat_clay(job.get("material_params", {}).get("clay", {}), r_imgs, "clay_d")
        mats["pure_clay_d"] = mat_pure_clay(job.get("material_params", {}).get("pure_clay", {}), r_imgs, "pure_clay_d")
    for m in job.get("meshes", []):
        import_ply(m, mats)
    total_hf_quads = 0
    if "heightfield" in job:
        _, nq = heightfield(job["heightfield"], mats)
        total_hf_quads += nq
    for hf in job.get("heightfields", []):
        _, nq = heightfield(hf, mats)
        total_hf_quads += nq
    max_q = int(job.get("max_heightfield_quads", 1850000))
    print(f"heightfield quads: {total_hf_quads}", flush=True)
    if total_hf_quads > max_q:
        raise RuntimeError(f"Heightfield quad budget exceeded ({total_hf_quads} > {max_q}); aborting to protect GPU")
    if "haze" in job:
        haze(job["haze"])
    for p in job.get("planes", []):   # water surfaces: (x0, y0, x1, y1, zz)
        x0, y0, x1, y1, zz = p["rect"]
        me = bpy.data.meshes.new("plane")
        me.from_pydata([(x0, y0, zz), (x1, y0, zz), (x1, y1, zz), (x0, y1, zz)], [], [(0, 1, 2, 3)])
        o = bpy.data.objects.new("plane", me); bpy.context.scene.collection.objects.link(o)
        me.materials.append(mats[p.get("material", "water")])
    for rb in job.get("water_ribbons", []):  # bank-to-bank sloping river strips: verts=[[x,y,z],...], quads=[[i0,i1,i2,i3],...]
        me = bpy.data.meshes.new(rb.get("name", "river_ribbon"))
        me.from_pydata(rb["verts"], [], rb["quads"])
        o = bpy.data.objects.new(rb.get("name", "river_ribbon"), me); bpy.context.scene.collection.objects.link(o)
        me.materials.append(mats[rb.get("material", "flat_water")])

    s = bpy.context.scene
    if "auto_meter" in job:
        mspec = job["auto_meter"]
        orig_rx, orig_ry = s.render.resolution_x, s.render.resolution_y
        orig_smp = s.cycles.samples
        orig_den = s.cycles.use_denoising
        orig_dice = s.cycles.dicing_rate
        orig_sub = s.cycles.max_subdivisions
        probe_out = str(job["out"]) + ".probe.png"
        s.render.resolution_x, s.render.resolution_y = 240, 156
        s.cycles.samples = 8
        s.cycles.use_denoising = False
        s.cycles.dicing_rate = max(orig_dice, 5.0)
        s.cycles.max_subdivisions = min(orig_sub, 3)
        s.render.filepath = probe_out
        bpy.ops.render.render(write_still=True)
        p_img = bpy.data.images.load(probe_out)
        px = np.array(p_img.pixels[:], dtype=np.float32).reshape((-1, 4))
        bpy.data.images.remove(p_img)
        lum = 0.2126 * px[:, 0] + 0.7152 * px[:, 1] + 0.0722 * px[:, 2]
        min_l = float(mspec.get("min_lum", 0.02))
        tgt_l = float(mspec.get("target", 0.35))
        valid = lum[lum > min_l]
        if len(valid) < 40:
            valid = lum
        p75 = float(np.percentile(valid, 75))
        exp_old = float(s.view_settings.exposure)
        exp_new = float(np.clip(exp_old + math.log2(max(tgt_l, 0.03) / max(p75, 0.008)), -3.5, 5.2))
        s.view_settings.exposure = exp_new
        print(f"  [in-process meter] p75={p75:.3f} -> exposure {exp_old:+.2f} -> {exp_new:+.2f}", flush=True)
        s.render.resolution_x, s.render.resolution_y = orig_rx, orig_ry
        s.cycles.samples = orig_smp
        s.cycles.use_denoising = orig_den
        s.cycles.dicing_rate = orig_dice
        s.cycles.max_subdivisions = orig_sub

    s.render.filepath = job["out"]
    bpy.ops.render.render(write_still=True)
    _purge_orphans()


def main():
    payload = json.load(open(sys.argv[sys.argv.index("--") + 1]))
    jobs = payload["jobs"] if isinstance(payload, dict) and "jobs" in payload else [payload]
    for idx, j in enumerate(jobs):
        print(f"=== Blender batch view {idx + 1}/{len(jobs)} -> {j.get('out')} ===", flush=True)
        render_single_job(j)


if __name__ == "__main__":
    main()
