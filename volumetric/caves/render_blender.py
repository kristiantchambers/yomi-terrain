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
    prefs = bpy.context.preferences.addons["cycles"].preferences
    try:
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        for d in prefs.devices:
            d.use = d.type == "METAL"
        s.cycles.device = "GPU"
    except Exception:
        s.cycles.device = "CPU"
    s.cycles.samples = int(job.get("samples", 64))
    s.cycles.use_denoising = True
    s.cycles.max_bounces = int(job.get("bounces", 6))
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
    # (the relief diced at 1.5 pixels, coarser off screen: at 1 pixel a wall at the lens made tens of millions of
    # micropolygons and an 8-minute frame; no visible loss at 1600 x 1000)
    s.cycles.dicing_rate = float(job.get("dicing_rate", 1.5))
    s.cycles.offscreen_dicing_scale = float(job.get("offscreen_dicing", 8.0))
    s.cycles.max_subdivisions = int(job.get("max_subdivisions", 10))


def world(job):
    w = bpy.data.worlds.new("w"); bpy.context.scene.world = w
    w.use_nodes = True
    nt = w.node_tree; bg = nt.nodes["Background"]
    spec = job.get("world", {"type": "color", "color": [0.02, 0.02, 0.02], "strength": 1.0})
    if spec["type"] == "sky":
        sky = nt.nodes.new("ShaderNodeTexSky")
        for k, v in spec.get("params", {}).items():
            try:
                setattr(sky, k, v)
            except Exception:
                pass
        nt.links.new(sky.outputs["Color"], bg.inputs["Color"])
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
    if cliff_scale != 1.0:
        # Keep sedimentary bed steps crisp without turning dome ceilings into deep ringed steps
        bed_rel = g.math("MULTIPLY", bed_rel, min(cliff_scale, 2.2))
    # the joints' cracks
    j_rel, crack_d = None, None
    wob = g.math("MULTIPLY", g.math("SUBTRACT", g.noise(P, 0.35, 3.0), 0.5), 0.6)   # (a joint is no ruled plane)
    for img, az, lo_t, st, m in rock["joints"]:
        a = math.radians(az)
        t = g.math("ADD", g.math("MULTIPLY_ADD", x, math.cos(a), g.math("MULTIPLY", y, -math.sin(a))), wob)
        r_, d_, _, _ = g.row(img, t, lo_t, st, m)
        on = g.smooth(g.noise(g.xyz(t, z, 0.0), 0.25, 2.0), 0.38, 0.5)          # (it opens and closes along its plane)
        r_ = g.math("MULTIPLY", r_, on); d_ = g.math("ADD", d_, g.math("MULTIPLY", g.math("SUBTRACT", 1.0, on), 0.05))
        j_rel = r_ if j_rel is None else g.math("ADD", j_rel, r_)
        crack_d = d_ if crack_d is None else g.math("MINIMUM", crack_d, d_)
    if j_rel is not None and cliff_scale != 1.0:
        j_rel = g.math("MULTIPLY", j_rel, min(cliff_scale, 3.5))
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
    # the rock's own roughness: multi-scale angular cliff crags & fractured strata benches when cliff_scale > 1.0
    rough = g.math("ADD", g.math("MULTIPLY", g.math("SUBTRACT", g.noise(P, 6.5, 8.0, 0.62), 0.5), 0.03 * min(cliff_scale, 2.5)),
                   g.math("MULTIPLY", g.math("SUBTRACT", g.noise(P, 24.0, 4.0, 0.55), 0.5), 0.012 * min(cliff_scale, 2.0)))
    crag_amp = float(spec.get("crag_displacement", 0.0))
    if crag_amp > 0.0:
        # Anisotropic horizontal-layered fractured rock crag relief (sharp protruding ledges + angular block facets!)
        p_strat = g.nt.nodes.new("ShaderNodeVectorMath"); p_strat.operation = "MULTIPLY"
        g.link(P, p_strat.inputs[0]); p_strat.inputs[1].default_value = (0.38, 0.38, 1.35)
        n_ledge = g.noise(p_strat.outputs[0], 0.45, 7.0, 0.68)
        # Sharp angular rock facets via Voronoi F2-F1 fracture crevices + medium crags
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
    floor_rel = g.math("MULTIPLY", g.math("SUBTRACT", g.noise(P, 1.1, 3.0), 0.5), 0.03)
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

    mix = nt.nodes.new("ShaderNodeMix"); mix.data_type = "RGBA"
    L.new(rmix.outputs[2], mix.inputs[6])
    L.new(vmix.outputs[2], mix.inputs[7])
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

    # Broad terrain shading variation + crisp rock-ridge micro-bump
    mod = nt.nodes.new("ShaderNodeMix"); mod.data_type = "RGBA"; mod.blend_type = "MULTIPLY"
    mod.inputs["Factor"].default_value = float(spec.get("mottle", 0.24))
    L.new(col_out, mod.inputs[6]); L.new(n_rock.outputs["Color"], mod.inputs[7])
    L.new(mod.outputs[2], bsdf.inputs["Base Color"])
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
    nt = m.node_tree; bsdf = nt.nodes["Principled BSDF"]; L = nt.links
    bsdf.inputs["Base Color"].default_value = (*spec.get("color", [0.02, 0.06, 0.07]), 1)
    bsdf.inputs["Roughness"].default_value = float(spec.get("roughness", 0.04))
    if "IOR" in bsdf.inputs:
        bsdf.inputs["IOR"].default_value = 1.333
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = float(spec.get("specular", 0.72))
    if "Coat Weight" in bsdf.inputs:
        bsdf.inputs["Coat Weight"].default_value = float(spec.get("coat", 0.35))
        bsdf.inputs["Coat Roughness"].default_value = 0.02
    wave_str = float(spec.get("wave_strength", 0.16))
    if wave_str > 0.0:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        n1 = nt.nodes.new("ShaderNodeTexNoise")
        n1.inputs["Scale"].default_value = float(spec.get("wave_scale", 0.18))
        n1.inputs["Detail"].default_value = 6.0
        n1.inputs["Roughness"].default_value = 0.56
        L.new(tc.outputs["Object"], n1.inputs["Vector"])
        n2 = nt.nodes.new("ShaderNodeTexNoise")
        n2.inputs["Scale"].default_value = float(spec.get("wave_scale", 0.18)) * 4.5
        n2.inputs["Detail"].default_value = 5.0
        n2.inputs["Roughness"].default_value = 0.52
        L.new(tc.outputs["Object"], n2.inputs["Vector"])
        add = nt.nodes.new("ShaderNodeMath"); add.operation = "MULTIPLY_ADD"
        add.inputs[1].default_value = 0.38
        L.new(n2.outputs["Fac"], add.inputs[0]); L.new(n1.outputs["Fac"], add.inputs[2])
        bmp = nt.nodes.new("ShaderNodeBump")
        bmp.inputs["Strength"].default_value = wave_str
        bmp.inputs["Distance"].default_value = float(spec.get("wave_distance", 0.14))
        L.new(add.outputs[0], bmp.inputs["Height"])
        L.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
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


def mat_terrain_pbr(spec):
    """Data-driven photorealistic terrain material driven by baked high-res Albedo + Roughness + Micro-Detail maps
    (computed from real hydrology flow, curvature, slope, 3D crust strata, scree & alpine snow — ZERO blurry green paint!)."""
    m = bpy.data.materials.new("terrain_pbr"); m.use_nodes = True
    if "albedo_path" not in spec:
        return m
    nt = m.node_tree; bsdf = nt.nodes["Principled BSDF"]; L = nt.links
    uv = nt.nodes.new("ShaderNodeUVMap")
    tc = nt.nodes.new("ShaderNodeTexCoord")

    # High-res baked geological Albedo map (sRGB)
    img_col = bpy.data.images.load(spec["albedo_path"])
    img_col.colorspace_settings.name = "sRGB"
    t_col = nt.nodes.new("ShaderNodeTexImage"); t_col.image = img_col; t_col.extension = "EXTEND"
    L.new(uv.outputs["UV"], t_col.inputs["Vector"])

    # Subtle high-frequency rock grain variation + 3D world-Z horizontal strata on >55 deg vertical cliffs
    # (eliminates vertical 2D UV stretching on sheer Wingate sandstone & karst towers!)
    geo = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ"); L.new(geo.outputs["Normal"], sep.inputs[0])
    pos = nt.nodes.new("ShaderNodeSeparateXYZ"); L.new(geo.outputs["Position"], pos.inputs[0])

    n_micro = nt.nodes.new("ShaderNodeTexNoise")
    n_micro.inputs["Scale"].default_value = float(spec.get("grain_scale", 0.35))
    n_micro.inputs["Detail"].default_value = 12.0
    n_micro.inputs["Roughness"].default_value = 0.72
    L.new(tc.outputs["Object"], n_micro.inputs["Vector"])

    # 3D world-Z horizontal sedimentary banding for sheer vertical faces (`Normal.Z < 0.65`)
    sc_st = nt.nodes.new("ShaderNodeVectorMath"); sc_st.operation = "MULTIPLY"
    L.new(tc.outputs["Object"], sc_st.inputs[0])
    sc_st.inputs[1].default_value = (0.015, 0.015, float(spec.get("cliff_strata_z", 0.32)))
    n_st = nt.nodes.new("ShaderNodeTexNoise")
    n_st.inputs["Scale"].default_value = 1.0; n_st.inputs["Detail"].default_value = 8.0; n_st.inputs["Roughness"].default_value = 0.65
    L.new(sc_st.outputs[0], n_st.inputs["Vector"])
    st_mod = nt.nodes.new("ShaderNodeMapRange")
    st_mod.inputs["From Min"].default_value = 0.25; st_mod.inputs["From Max"].default_value = 0.75
    st_mod.inputs["To Min"].default_value = 0.70; st_mod.inputs["To Max"].default_value = 1.24
    L.new(n_st.outputs["Fac"], st_mod.inputs["Value"])
    cliff_v = nt.nodes.new("ShaderNodeMapRange"); cliff_v.interpolation_type = "SMOOTHSTEP"
    cliff_v.inputs["From Min"].default_value = 0.72; cliff_v.inputs["From Max"].default_value = 0.35
    L.new(sep.outputs["Z"], cliff_v.inputs["Value"])

    g_mod = nt.nodes.new("ShaderNodeMapRange")
    g_mod.inputs["From Min"].default_value = 0.0; g_mod.inputs["From Max"].default_value = 1.0
    g_mod.inputs["To Min"].default_value = 0.86; g_mod.inputs["To Max"].default_value = 1.14
    L.new(n_micro.outputs["Fac"], g_mod.inputs["Value"])
    cmix = nt.nodes.new("ShaderNodeMix"); cmix.data_type = "RGBA"; cmix.blend_type = "MULTIPLY"
    cmix.inputs["Factor"].default_value = float(spec.get("grain_albedo", 0.55))
    L.new(t_col.outputs["Color"], cmix.inputs[6]); L.new(g_mod.outputs["Result"], cmix.inputs[7])
    cmix2 = nt.nodes.new("ShaderNodeMix"); cmix2.data_type = "RGBA"; cmix2.blend_type = "MULTIPLY"
    L.new(cliff_v.outputs["Result"], cmix2.inputs["Factor"])
    L.new(cmix.outputs[2], cmix2.inputs[6]); L.new(st_mod.outputs["Result"], cmix2.inputs[7])
    L.new(cmix2.outputs[2], bsdf.inputs["Base Color"])

    # Optional baked Roughness map (Non-Color: snow/wet rock/glacier specular vs dry cliff & talus matte)
    if "roughness_path" in spec:
        img_r = bpy.data.images.load(spec["roughness_path"])
        img_r.colorspace_settings.name = "Non-Color"
        t_r = nt.nodes.new("ShaderNodeTexImage"); t_r.image = img_r; t_r.extension = "EXTEND"
        L.new(uv.outputs["UV"], t_r.inputs["Vector"])
        L.new(t_r.outputs["Color"], bsdf.inputs["Roughness"])
    else:
        bsdf.inputs["Roughness"].default_value = float(spec.get("roughness", 0.86))

    # Crisp TWO-OCTAVE rock cleavage & strata micro-bump gated STRICTLY to steep exposed cliff bedrock (> 37 deg)!
    # Flat benches, concave talus aprons, and snowfields stay glassy-crisp real neural bare earth (ZERO oatmeal bump!).
    steep = nt.nodes.new("ShaderNodeMapRange"); steep.interpolation_type = "SMOOTHSTEP"
    steep.inputs["From Min"].default_value = float(spec.get("steep_from_min", 0.80))
    steep.inputs["From Max"].default_value = float(spec.get("steep_from_max", 0.48))
    L.new(sep.outputs["Z"], steep.inputs["Value"])

    # Layer 1: Anisotropic horizontally-compressed fractured cliff strata ledges (1..6 m scale, steep cliffs ONLY)
    sc_v = nt.nodes.new("ShaderNodeVectorMath"); sc_v.operation = "MULTIPLY"
    L.new(tc.outputs["Object"], sc_v.inputs[0])
    sc_v.inputs[1].default_value = tuple(spec.get("bump_aniso", [0.16, 0.16, 0.85]))
    n_b1 = nt.nodes.new("ShaderNodeTexNoise")
    n_b1.inputs["Scale"].default_value = float(spec.get("bump_scale", 0.95))
    n_b1.inputs["Detail"].default_value = 15.0; n_b1.inputs["Roughness"].default_value = 0.76
    L.new(sc_v.outputs[0], n_b1.inputs["Vector"])
    v_b = nt.nodes.new("ShaderNodeTexVoronoi"); v_b.feature = "DISTANCE_TO_EDGE"
    v_b.inputs["Scale"].default_value = float(spec.get("bump_scale", 0.95)) * 0.65
    L.new(sc_v.outputs[0], v_b.inputs["Vector"])
    bh1 = nt.nodes.new("ShaderNodeMath"); bh1.operation = "MULTIPLY_ADD"
    bh1.inputs[1].default_value = 0.45
    L.new(v_b.outputs["Distance"], bh1.inputs[0]); L.new(n_b1.outputs["Fac"], bh1.inputs[2])

    b_str = nt.nodes.new("ShaderNodeMath"); b_str.operation = "MULTIPLY_ADD"
    b_str.inputs[1].default_value = float(spec.get("bump_rock", 0.72))
    b_str.inputs[2].default_value = float(spec.get("bump_flat", 0.0))
    L.new(steep.outputs["Result"], b_str.inputs[0])

    bmp1 = nt.nodes.new("ShaderNodeBump")
    bmp1.inputs["Distance"].default_value = float(spec.get("bump_dist", 0.45))
    L.new(b_str.outputs[0], bmp1.inputs["Strength"])
    L.new(bh1.outputs[0], bmp1.inputs["Height"])

    # Layer 2: High-frequency sub-meter rock grain gated by steepness (keeps talus & mesas razor clean!)
    n_b2 = nt.nodes.new("ShaderNodeTexNoise")
    n_b2.inputs["Scale"].default_value = float(spec.get("fine_bump_scale", 3.6))
    n_b2.inputs["Detail"].default_value = 12.0; n_b2.inputs["Roughness"].default_value = 0.72
    L.new(tc.outputs["Object"], n_b2.inputs["Vector"])
    fb_str = nt.nodes.new("ShaderNodeMath"); fb_str.operation = "MULTIPLY_ADD"
    fb_str.inputs[1].default_value = float(spec.get("fine_bump_str", 0.36))
    fb_str.inputs[2].default_value = float(spec.get("fine_bump_flat", 0.0))
    L.new(steep.outputs["Result"], fb_str.inputs[0])
    bmp2 = nt.nodes.new("ShaderNodeBump")
    bmp2.inputs["Distance"].default_value = float(spec.get("fine_bump_dist", 0.14))
    L.new(fb_str.outputs[0], bmp2.inputs["Strength"])
    L.new(n_b2.outputs["Fac"], bmp2.inputs["Height"])
    L.new(bmp1.outputs["Normal"], bmp2.inputs["Normal"])
    L.new(bmp2.outputs["Normal"], bsdf.inputs["Normal"])
    return m


MATERIALS = {"vertex": mat_vertex, "limestone": mat_limestone, "terrain": mat_terrain, "terrain_pbr": mat_terrain_pbr,
             "water": mat_water, "ghost": mat_ghost, "glow": mat_glow, "veil": mat_veil}


def import_ply(spec, mats):
    before = set(bpy.data.objects)
    bpy.ops.wm.ply_import(filepath=spec["path"])
    objs = [o for o in bpy.data.objects if o not in before]
    for o in objs:
        if "offset" in spec:
            o.location = spec["offset"]
        disp = spec.get("displace") and "limestone_d" in mats
        o.data.materials.clear(); o.data.materials.append(mats["limestone_d" if disp else spec.get("material", "vertex")])
        if disp:   # (the relief diced to about a pixel near the camera, coarser away)
            sub = o.modifiers.new("relief", "SUBSURF"); sub.subdivision_type = "CATMULL_CLARK"
            sub.use_adaptive_subdivision = True; sub.adaptive_space = "PIXEL"
            sub.adaptive_pixel_size = float(spec.get("pixel", 1.0))
        if spec.get("smooth", True):
            for p in o.data.polygons:
                p.use_smooth = True
        if "smooth_angle" in spec:   # (smooth over gentle bends, sharp at broken edges: a block's faces read as rock,
            # its arrises as fractures; flat-shaded its facets read as folded paper, smooth-shaded its edges as soap)
            for p in o.data.polygons:
                p.use_smooth = True
            o.data.set_sharp_from_angle(angle=math.radians(float(spec["smooth_angle"])))
    return objs


def heightfield(spec, mats):
    z = np.load(spec["npz"]); H = z[spec.get("key", "H")]; dx = float(spec.get("dx", 7.5))
    x0, y0, x1, y1 = spec["region"]
    ox, oy = spec.get("origin", (0.0, 0.0))   # (the grid's corner in the world: a padded grid starts off the site)
    c0, c1 = max(int((x0 - ox) / dx), 0), int(math.ceil((x1 - ox) / dx)); r0, r1 = max(int((y0 - oy) / dx), 0), int(math.ceil((y1 - oy) / dx))
    sub = H[r0:r1, c0:c1] + spec.get("z_offset", 0.0)
    ny, nx = sub.shape
    X, Y = np.meshgrid(ox + (np.arange(c0, c0 + nx) + 0.5) * dx, oy + (np.arange(r0, r0 + ny) + 0.5) * dx)
    V = np.stack([X.ravel(), Y.ravel(), sub.ravel()], 1).astype(np.float32)
    r, c = np.meshgrid(np.arange(ny - 1, dtype=np.int32), np.arange(nx - 1, dtype=np.int32), indexing="ij")
    a = (r * nx + c).ravel()
    F = np.stack([a, a + 1, a + nx + 1, a + nx], 1)
    if "hole" in spec:   # (the carved region's own ground replaces the heightfield there)
        hx0, hy0, hx1, hy1 = spec["hole"]
        cx_f = 0.25 * (V[F[:, 0], 0] + V[F[:, 1], 0] + V[F[:, 2], 0] + V[F[:, 3], 0])
        cy_f = 0.25 * (V[F[:, 0], 1] + V[F[:, 1], 1] + V[F[:, 2], 1] + V[F[:, 3], 1])
        F = F[~((cx_f > hx0) & (cx_f < hx1) & (cy_f > hy0) & (cy_f < hy1))]
    me = bpy.data.meshes.new("ground")
    nv = len(V)
    nf = len(F)
    # Vectorized C-speed foreach_set mesh construction (~40x faster than Python .tolist() on 1M+ vertices!)
    me.vertices.add(nv)
    me.vertices.foreach_set("co", np.ascontiguousarray(V, np.float32).ravel())
    me.loops.add(4 * nf)
    me.loops.foreach_set("vertex_index", np.ascontiguousarray(F, np.int32).ravel())
    me.polygons.add(nf)
    me.polygons.foreach_set("loop_start", np.arange(0, 4 * nf, 4, dtype=np.int32))
    me.polygons.foreach_set("loop_total", np.full(nf, 4, dtype=np.int32))
    me.polygons.foreach_set("use_smooth", np.ones(nf, dtype=bool))
    me.update(calc_edges=True)
    # Attach exact [0, 1]^2 UV map aligned to sub-grid (cols -> U, rows -> V) for baked high-res PBR terrain maps!
    uv_layer = me.uv_layers.new(name="UVMap")
    u_arr = np.linspace(0.0, 1.0, nx, dtype=np.float32)
    v_arr = np.linspace(0.0, 1.0, ny, dtype=np.float32)
    UU, VV = np.meshgrid(u_arr, v_arr)
    uv_v = np.stack([UU.ravel(), VV.ravel()], axis=1)
    loop_uvs = uv_v[F.ravel()].ravel()
    uv_layer.data.foreach_set("uv", loop_uvs)
    o = bpy.data.objects.new("ground", me); bpy.context.scene.collection.objects.link(o)
    me.materials.append(mats[spec.get("material", "terrain")])
    if spec.get("subdiv", 0) > 0:
        sub = o.modifiers.new("detail", "SUBSURF"); sub.subdivision_type = "CATMULL_CLARK"
        sub.render_levels = int(spec["subdiv"]); sub.levels = 1
    if "skirt_z" in spec:
        z_bot = float(spec["skirt_z"])
        # Build clean 4-sided translucent geological cutaway block skirt + base slab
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
        # Add clean base slab at z_bot using the 4 corner vertices
        c_idx = [m_p + 0, m_p + (nx - 1), m_p + (nx - 1) + (ny - 1), m_p + 2 * (nx - 1) + (ny - 1)]
        sf.append((c_idx[0], c_idx[3], c_idx[2], c_idx[1]))
        sme = bpy.data.meshes.new("ground_skirt")
        sme.from_pydata(sv, [], sf)
        so = bpy.data.objects.new("ground_skirt", sme); bpy.context.scene.collection.objects.link(so)
        sme.materials.append(mats[spec.get("skirt_material", spec.get("material", "ghost"))])
    return o


# ---- Procedural GPU-Instanced 3D Vegetation & Cleaved Talus Boulder Scatter ----

def _ico_sphere(subdiv=1):
    """Unit icosphere (V, F) in numpy for organic foliage clumps & angular cleaved boulders."""
    t = (1.0 + math.sqrt(5.0)) * 0.5
    V = np.array([
        [-1, t, 0], [1, t, 0], [-1, -t, 0], [1, -t, 0],
        [0, -1, t], [0, 1, t], [0, -1, -t], [0, 1, -t],
        [t, 0, -1], [t, 0, 1], [-t, 0, -1], [-t, 0, 1],
    ], dtype=np.float64)
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    F = np.array([
        [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
        [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
        [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
        [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
    ], dtype=np.int32)
    for _ in range(subdiv):
        v_list = list(V)
        mid_cache = {}
        new_f = []
        def _mid(i0, i1):
            k = (min(i0, i1), max(i0, i1))
            if k in mid_cache:
                return mid_cache[k]
            p = 0.5 * (v_list[i0] + v_list[i1])
            p = p / max(float(np.linalg.norm(p)), 1e-9)
            idx = len(v_list)
            v_list.append(p)
            mid_cache[k] = idx
            return idx
        for a, b, c in F:
            ab, bc, ca = _mid(int(a), int(b)), _mid(int(b), int(c)), _mid(int(c), int(a))
            new_f.extend([(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)])
        V = np.asarray(v_list, dtype=np.float64)
        F = np.asarray(new_f, dtype=np.int32)
    return V, F


def _mesh_from_tris(name, V, F, mat_idx=None, smooth=True, sharp_angle_deg=None):
    me = bpy.data.meshes.new(name)
    nv, nf = len(V), len(F)
    me.vertices.add(nv)
    me.vertices.foreach_set("co", np.ascontiguousarray(V, np.float32).ravel())
    me.loops.add(3 * nf)
    me.loops.foreach_set("vertex_index", np.ascontiguousarray(F, np.int32).ravel())
    me.polygons.add(nf)
    me.polygons.foreach_set("loop_start", np.arange(0, 3 * nf, 3, dtype=np.int32))
    me.polygons.foreach_set("loop_total", np.full(nf, 3, dtype=np.int32))
    me.polygons.foreach_set("use_smooth", np.full(nf, bool(smooth), dtype=bool))
    if mat_idx is not None:
        me.polygons.foreach_set("material_index", np.ascontiguousarray(mat_idx, np.int32))
    me.update(calc_edges=True)
    if sharp_angle_deg is not None:
        try:
            me.set_sharp_from_angle(angle=math.radians(float(sharp_angle_deg)))
        except Exception:
            pass
    return me


def _mat_instanced_foliage(name, col_a, col_b, roughness=0.72, sss=0.12):
    """Per-instance naturally varied foliage shader (`ObjectInfo.Random` blends dark/sunlit crowns seamlessly)."""
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; bsdf = nt.nodes["Principled BSDF"]; L = nt.links
    oi = nt.nodes.new("ShaderNodeObjectInfo")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    n1 = nt.nodes.new("ShaderNodeTexNoise")
    n1.inputs["Scale"].default_value = 1.8; n1.inputs["Detail"].default_value = 6.0; n1.inputs["Roughness"].default_value = 0.65
    L.new(tc.outputs["Object"], n1.inputs["Vector"])
    # Mix base tone by per-object Random so every tree in a 5,000-tree forest has unique natural tone
    mix_r = nt.nodes.new("ShaderNodeMix"); mix_r.data_type = "RGBA"
    L.new(oi.outputs["Random"], mix_r.inputs["Factor"])
    mix_r.inputs[6].default_value = (*col_a, 1.0)
    mix_r.inputs[7].default_value = (*col_b, 1.0)
    # Subtle leaf-cluster mottling
    mod = nt.nodes.new("ShaderNodeMapRange")
    mod.inputs["From Min"].default_value = 0.25; mod.inputs["From Max"].default_value = 0.78
    mod.inputs["To Min"].default_value = 0.74; mod.inputs["To Max"].default_value = 1.18
    L.new(n1.outputs["Fac"], mod.inputs["Value"])
    cm = nt.nodes.new("ShaderNodeMix"); cm.data_type = "RGBA"; cm.blend_type = "MULTIPLY"
    cm.inputs["Factor"].default_value = 0.75
    L.new(mix_r.outputs[2], cm.inputs[6]); L.new(mod.outputs["Result"], cm.inputs[7])
    L.new(cm.outputs[2], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = float(roughness)
    if sss > 0.0 and "Subsurface Weight" in bsdf.inputs:
        bsdf.inputs["Subsurface Weight"].default_value = float(sss)
        if "Subsurface Scale" in bsdf.inputs:
            bsdf.inputs["Subsurface Scale"].default_value = 0.15
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.45; bmp.inputs["Distance"].default_value = 0.25
    L.new(n1.outputs["Fac"], bmp.inputs["Height"])
    L.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def _mat_instanced_rock(name, col_a, col_b, roughness=0.84):
    """Per-instance weathered angular talus boulder shader with Voronoi fracture micro-bump."""
    m = bpy.data.materials.new(name); m.use_nodes = True
    nt = m.node_tree; bsdf = nt.nodes["Principled BSDF"]; L = nt.links
    oi = nt.nodes.new("ShaderNodeObjectInfo")
    tc = nt.nodes.new("ShaderNodeTexCoord")
    mix_r = nt.nodes.new("ShaderNodeMix"); mix_r.data_type = "RGBA"
    L.new(oi.outputs["Random"], mix_r.inputs["Factor"])
    mix_r.inputs[6].default_value = (*col_a, 1.0)
    mix_r.inputs[7].default_value = (*col_b, 1.0)
    n1 = nt.nodes.new("ShaderNodeTexNoise")
    n1.inputs["Scale"].default_value = 2.6; n1.inputs["Detail"].default_value = 10.0; n1.inputs["Roughness"].default_value = 0.72
    L.new(tc.outputs["Object"], n1.inputs["Vector"])
    cm = nt.nodes.new("ShaderNodeMix"); cm.data_type = "RGBA"; cm.blend_type = "MULTIPLY"
    cm.inputs["Factor"].default_value = 0.35
    L.new(mix_r.outputs[2], cm.inputs[6]); L.new(n1.outputs["Color"], cm.inputs[7])
    L.new(cm.outputs[2], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = float(roughness)
    bmp = nt.nodes.new("ShaderNodeBump")
    bmp.inputs["Strength"].default_value = 0.55; bmp.inputs["Distance"].default_value = 0.14
    L.new(n1.outputs["Fac"], bmp.inputs["Height"])
    L.new(bmp.outputs["Normal"], bsdf.inputs["Normal"])
    return m


def _build_scatter_prototypes(spec):
    """Build 4 diverse, organic 3D prototype meshes for hardware-instanced Cycles scattering."""
    kind = spec["kind"]
    seed = int(spec.get("seed", 101))
    n_var = int(spec.get("variants", 4))
    rng = np.random.default_rng(seed)

    if kind == "boulder":
        mat = _mat_instanced_rock(
            f"sc_{kind}",
            spec.get("color_a", [0.44, 0.24, 0.15]),
            spec.get("color_b", [0.62, 0.39, 0.24]),
            roughness=float(spec.get("roughness", 0.85)),
        )
        ico_v, ico_f = _ico_sphere(subdiv=2)
        protos = []
        for k in range(n_var):
            ax = rng.uniform([0.75, 0.65, 0.45], [1.35, 1.20, 0.90])
            V = ico_v * ax[None, :]
            # Carve 10..13 crisp flat cleavage planes (k_bev=0.025 -> sharp broken rock blocks, ZERO potatoes!)
            n_cuts = int(rng.integers(10, 14))
            for _ in range(n_cuts):
                nrm = rng.normal(size=3)
                nrm /= max(float(np.linalg.norm(nrm)), 1e-6)
                d = float(rng.uniform(0.54, 0.88)) * float(np.max(V @ nrm))
                proj = V @ nrm
                ov = proj - d
                excess = 0.5 * (ov + np.sqrt(ov * ov + 0.025 * 0.025))
                V = V - excess[:, None] * nrm[None, :]
            # Set resting base slightly sunk so boulders embed naturally into talus slopes
            V[:, 2] -= float(V[:, 2].min()) + 0.18 * float(np.ptp(V[:, 2]))
            me = _mesh_from_tris(f"proto_{kind}_{k}", V, ico_f, smooth=True, sharp_angle_deg=30.0)
            me.materials.append(mat)
            protos.append(me)
        return protos

    # Foliage + Bark materials for tree/shrub kinds
    mat_fol = _mat_instanced_foliage(
        f"sc_{kind}_fol",
        spec.get("color_a", [0.05, 0.11, 0.05]),
        spec.get("color_b", [0.13, 0.20, 0.09]),
        roughness=float(spec.get("roughness", 0.74)),
        sss=float(spec.get("sss", 0.10)),
    )
    mat_bark = _mat_instanced_rock(
        f"sc_{kind}_bark",
        spec.get("bark_color", [0.14, 0.10, 0.07]),
        [c * 1.35 for c in spec.get("bark_color", [0.14, 0.10, 0.07])],
        roughness=0.92,
    )
    ico_v, ico_f = _ico_sphere(subdiv=1)
    protos = []

    for k in range(n_var):
        verts_all, faces_all, mids_all = [], [], []
        v_off = 0

        def _add_part(V_p, F_p, m_id):
            nonlocal v_off
            verts_all.append(V_p)
            faces_all.append(F_p + v_off)
            mids_all.append(np.full(len(F_p), m_id, dtype=np.int32))
            v_off += len(V_p)

        def _add_trunk(r0, r1, h_t, z0=-0.25):
            ns = 6
            ang = np.linspace(0.0, 2.0 * math.pi, ns, endpoint=False)
            lean_x, lean_y = rng.uniform(-0.04, 0.04) * h_t, rng.uniform(-0.04, 0.04) * h_t
            vb = np.stack([r0 * np.cos(ang), r0 * np.sin(ang), np.full(ns, z0)], 1)
            vt = np.stack([lean_x + r1 * np.cos(ang), lean_y + r1 * np.sin(ang), np.full(ns, h_t)], 1)
            Vt = np.vstack([vb, vt])
            Ft = []
            for i in range(ns):
                j = (i + 1) % ns
                Ft.append((i, j, ns + j))
                Ft.append((i, ns + j, ns + i))
            _add_part(Vt, np.asarray(Ft, dtype=np.int32), 1)

        if kind == "pine":
            # Authentic jagged multi-whorl Nordic spruce/conifer (drooping irregular radial boughs, ZERO smooth cones!)
            h_tot = float(rng.uniform(0.90, 1.15))
            _add_trunk(0.065, 0.015, 0.72 * h_tot, z0=-0.22)
            n_tiers = int(rng.integers(5, 8))
            for t_i in range(n_tiers):
                frac = t_i / max(n_tiers - 1, 1)
                z_apex = (0.28 + 0.72 * frac) * h_tot
                rad_base = (0.44 * (1.0 - 0.76 * frac) + 0.06) * float(rng.uniform(0.86, 1.16))
                droop = (0.16 * (1.0 - 0.55 * frac) + 0.05) * h_tot
                nb = int(rng.integers(6, 9))
                rot0 = float(rng.uniform(0.0, 2.0 * math.pi))
                # Alternating outer branch tips and inner notches create ragged authentic spruce silhouettes!
                V_t = [[0.0, 0.0, z_apex + 0.08 * h_tot]]
                for b_i in range(2 * nb):
                    a = rot0 + b_i * math.pi / nb + float(rng.uniform(-0.14, 0.14))
                    is_tip = (b_i % 2 == 0)
                    rr = rad_base * (float(rng.uniform(0.82, 1.24)) if is_tip else float(rng.uniform(0.42, 0.62)))
                    zz = z_apex - droop * (float(rng.uniform(0.85, 1.25)) if is_tip else float(rng.uniform(0.25, 0.55)))
                    V_t.append([rr * math.cos(a), rr * math.sin(a), zz])
                F_t = [(0, 1 + i, 1 + ((i + 1) % (2 * nb))) for i in range(2 * nb)]
                _add_part(np.asarray(V_t, dtype=np.float64), np.asarray(F_t, dtype=np.int32), 0)

        elif kind == "juniper":
            # Gnarled irregular desert pinyon-juniper / sage scrub (crisp faceted multi-frond foliage sprigs, ZERO smooth balls!)
            _add_trunk(0.06, 0.03, 0.34, z0=-0.16)
            n_sprigs = int(rng.integers(14, 22))
            for _ in range(n_sprigs):
                ang = float(rng.uniform(0.0, 2.0 * math.pi))
                dist = float(rng.uniform(0.04, 0.44))
                cx_c, cy_c = dist * math.cos(ang), dist * math.sin(ang)
                cz_c = float(rng.uniform(0.18, 0.56))
                r_s = float(rng.uniform(0.14, 0.28))
                # Faceted angular 4-diamond leaf sprig (catches sunlight with ragged dry-brush silhouette)
                th = float(rng.uniform(0.0, 2.0 * math.pi))
                ca, sa = math.cos(th), math.sin(th)
                V_s = np.array([
                    [0.0, 0.0, r_s * 0.72],
                    [r_s * ca, r_s * sa, -r_s * 0.15],
                    [-r_s * sa * 0.85, r_s * ca * 0.85, r_s * 0.10],
                    [-r_s * ca * 0.90, -r_s * sa * 0.90, -r_s * 0.22],
                    [r_s * sa * 0.80, -r_s * ca * 0.80, 0.05 * r_s],
                    [0.0, 0.0, -r_s * 0.42],
                ], dtype=np.float64) + np.array([cx_c, cy_c, cz_c])
                F_s = np.array([
                    [0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1],
                    [5, 2, 1], [5, 3, 2], [5, 4, 3], [5, 1, 4],
                ], dtype=np.int32)
                _add_part(V_s, F_s, 0)

        else:
            # Realistic jagged subtropical/montane karst broadleaf/cedar canopy (26-34 angular leaf clusters — ZERO smooth marshmallow spheres!)
            h_tot = float(rng.uniform(0.85, 1.15))
            _add_trunk(0.07, 0.025, 0.52 * h_tot, z0=-0.28)
            n_cl = int(rng.integers(24, 34))
            for c_i in range(n_cl):
                frac = c_i / max(n_cl - 1, 1)
                ang = c_i * 2.399963 + float(rng.uniform(-0.35, 0.35))  # golden-angle phyllotaxis!
                # Natural umbrella/tiered crown envelope (narrower at top, wider & asymmetric mid-crown)
                rad_env = 0.50 * math.sin(0.25 + 2.45 * frac) + 0.10
                dist = rad_env * float(rng.uniform(0.35, 1.05))
                cx_c, cy_c = dist * math.cos(ang), dist * math.sin(ang)
                cz_c = (0.34 + 0.62 * frac) * h_tot + float(rng.uniform(-0.07, 0.07))
                rx = float(rng.uniform(0.14, 0.26))
                rz = float(rng.uniform(0.09, 0.17))
                th = float(rng.uniform(0.0, 2.0 * math.pi))
                ca, sa = math.cos(th), math.sin(th)
                # Craggy irregular 6-vertex octa-cluster with flat-shaded crisp foliage facets
                V_s = np.array([
                    [0.0, 0.0, rz * 1.15],
                    [rx * ca * 1.1, rx * sa * 1.1, -rz * 0.15],
                    [-rx * sa * 0.9, rx * ca * 0.9, rz * 0.20],
                    [-rx * ca * 1.05, -rx * sa * 1.05, -rz * 0.25],
                    [rx * sa * 0.95, -rx * ca * 0.95, rz * 0.10],
                    [0.0, 0.0, -rz * 0.70],
                ], dtype=np.float64) + np.array([cx_c, cy_c, cz_c])
                F_s = np.array([
                    [0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1],
                    [5, 2, 1], [5, 3, 2], [5, 4, 3], [5, 1, 4],
                ], dtype=np.int32)
                _add_part(V_s, F_s, 0)

        V_all = np.vstack(verts_all)
        F_all = np.vstack(faces_all)
        M_all = np.concatenate(mids_all)
        me = _mesh_from_tris(f"proto_{kind}_{k}", V_all, F_all, mat_idx=M_all, smooth=False)
        me.materials.append(mat_fol)
        me.materials.append(mat_bark)
        protos.append(me)
    return protos


def scatter_instances(spec, mats):
    """Hardware-instanced 3D scatter: places thousands of zero-overhead Cycles object instances from a compact .npz."""
    z = np.load(spec["npz"])
    pos = np.asarray(z["positions"], dtype=np.float32)
    if len(pos) == 0:
        return
    scl = np.asarray(z["scales"], dtype=np.float32)
    rot_z = np.asarray(z["rot_z"], dtype=np.float32)
    tilt = np.asarray(z["tilt"], dtype=np.float32) if "tilt" in z else None
    protos = _build_scatter_prototypes(spec)
    n_p = len(protos)
    col = bpy.data.collections.new(f"scatter_{spec['kind']}")
    bpy.context.scene.collection.children.link(col)
    z_stretch = float(spec.get("z_stretch", 1.0))
    link_fn = col.objects.link
    new_obj = bpy.data.objects.new
    for i in range(len(pos)):
        o = new_obj(f"sc_{i}", protos[i % n_p])
        o.location = (float(pos[i, 0]), float(pos[i, 1]), float(pos[i, 2]))
        s = float(scl[i])
        o.scale = (s, s, s * z_stretch)
        if tilt is not None:
            o.rotation_euler = (float(tilt[i, 0]), float(tilt[i, 1]), float(rot_z[i]))
        else:
            o.rotation_euler = (0.0, 0.0, float(rot_z[i]))
        link_fn(o)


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


def main():
    job = json.load(open(sys.argv[sys.argv.index("--") + 1]))
    clear()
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
        mats["limestone_d"] = mat_limestone(job.get("material_params", {}).get("limestone", {}), rock_images(job["rock"]), "limestone_d")
    for m in job.get("meshes", []):
        import_ply(m, mats)
    if "heightfield" in job:
        heightfield(job["heightfield"], mats)
    for hf in job.get("heightfields", []):
        heightfield(hf, mats)
    for sc in job.get("scatters", []):
        scatter_instances(sc, mats)
    if "haze" in job:
        haze(job["haze"])
    for p in job.get("planes", []):   # water surfaces: (x0, y0, x1, y1, z)
        x0, y0, x1, y1, zz = p["rect"]
        me = bpy.data.meshes.new("plane")
        me.from_pydata([(x0, y0, zz), (x1, y0, zz), (x1, y1, zz), (x0, y1, zz)], [], [(0, 1, 2, 3)])
        o = bpy.data.objects.new("plane", me); bpy.context.scene.collection.objects.link(o)
        me.materials.append(mats[p.get("material", "water")])
    bpy.context.scene.render.filepath = job["out"]
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    main()
