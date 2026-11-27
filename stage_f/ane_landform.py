#!/usr/bin/env python3
"""The cascade's landform models on the Apple Neural Engine (the owner, 10 Oct: "it would be awesome to be able to run at 8
or 4 bit"): a folded ONNX landform model (export_walk.py) -> a Core ML program, float16, then int8 (weights, or weights and
activations: W8A8, calibrated on the stage's own windows), each checked against ONNX Runtime fp32 on the same inputs and
timed on the Neural Engine. The graph translation and its Neural Engine workarounds are yomi-godot's
tools/terrain_diffusion/ane/convert.py (24 Sep 2026: Terrain Diffusion's decoder, the same EDM2 U-Net family, 100 % on the
ANE at 103 ms a 512 x 512 window, 0.39 m RMS against fp32), its notes kept below; here the input planes come from the
model (11 for the 60 m pilot, 22 for the 30 m stage), the noise label of a one-step model is baked in.

    build/td-venv/bin/python runtime/tdrt/tools/train/ane_landform.py check --folded build/tdrt/landform-export-cm-pilot/folded [--hw 256]
    build/td-venv/bin/python runtime/tdrt/tools/train/ane_landform.py check --folded DIR --quant w8|w8a8 [--calib N]

From convert.py:

Terrain Diffusion decoder on the Apple Neural Engine (GitHub #200): folded ONNX -> Core ML.

The folded release graph is interpreted node by node straight into a Core ML MIL
program (no PyTorch in between), channels-first (NCHW), float16, with rewrites
the ANE wants:

  * the noise-label path (Fourier features, embedding MLP, per-block modulation
    vectors) does not depend on the image and runs on the host (ONNX Runtime,
    cached per t); its (1, C, 1, 1) results are program inputs;
  * mp_sum's Unsqueeze/Concat/ReduceSum is an add, mp_silu is silu * const, the
    Tile/Reshape upsample is upsample_nearest_neighbor, the stride-2 Slice pair
    is one strided slice (or a depthwise 1x1 stride-2 conv), Div by a constant
    is Mul by its reciprocal;
  * EDM2's pixel norm (ReduceL2 over channels) has selectable float16-safe forms
    (see NORMS);
  * a subset of the graph (a "stage", by node-name predicate) can be built with
    its cut tensors as inputs/outputs, at any spatial size (the whole 512 window
    runs 100 % on the ANE, so no stage split or sub-tiling was needed);
  * scalar multiplies are folded into the neighbouring convs (fold_scalars).

Measured on the M5 Max (24 Sep 2026): the whole 512x512 window is 100 % ANE per
MLComputePlan, 103 ms a window (tanh SiLU), 0.39 m RMS / 4.3 m max heights vs the
fp32 reference end to end; 11 % slower MLX GPU decode while both run, +2 % ANE.
Two ANE pitfalls this converter works around:
  * slice_by_index with stride 2 returns wrong values on the ANE (79 % error at
    the first downsample): --down conv (depthwise 1x1 stride-2 conv) is exact;
  * the ANE's sigmoid / silu is a coarse approximation (13x fp16 rounding, 0.80 m
    RMS end to end): --silu tanh (v * (tanh(v/2)/2 + 1/2), fused, 103 ms) or
    --silu exp (v / (1 + exp(-v)), 114 ms, 0.45 m RMS / 3.0 m max).

  convert.py build  [--hw 512] [--silu tanh] [--norm scaled] [--out build/td-ane/v2/models]
  convert.py check  [--hw 512] ...     accuracy vs ONNX Runtime fp32 (same inputs)
  convert.py plan   <model.mlpackage>  compute-plan placement (ops / cost on ANE)
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FOLDED = Path(os.environ.get("TDRT_FOLDED") or "build/tdrt/landform-export-cm-pilot/folded")
OUT = ROOT.parent / "build/td-ane/landform"

NORMS = {
    # x / (eps + sqrt(sum x^2) * k): the ONNX arithmetic in float16 (overflows past |x|~16 at C=256)
    "plain": "reduce_l2_norm in fp16",
    # the same with x pre-scaled by 1/64 (sum of squares stays < 65504 for |x| < ~1000)
    "scaled": "reduce_l2_norm(x/64)*64",
    # max-scaled: m = max_c |x|, n = m * ||x/m||  (never overflows, relative error ~1e-3)
    "maxscaled": "m*||x/m||",
}


def _attrs(node):
    return {a.name: onnx.helper.get_attribute_value(a) for a in node.attribute}


class Lazy:
    """A value the rewrites keep symbolic until a consumer decides what it is."""
    def __init__(self, kind, **kw):
        self.kind = kind
        self.__dict__.update(kw)


class DecoderGraph:
    def __init__(self, name="decoder_model", folded=FOLDED, cond_in_program=False):
        """cond_in_program: the base model's conditioning vector cond_0 is a
        program input and its path (a small MLP into the per-block modulation)
        runs inside the program; only the noise-label path stays on the host."""
        self.name = name
        self.cond_in_program = cond_in_program
        self.path = folded / (name + ".onnx")
        self.model = onnx.load(str(self.path))
        g = self.model.graph
        self.nodes = [n for n in g.node]
        self.consts = {i.name: numpy_helper.to_array(i) for i in g.initializer}
        for n in self.nodes:
            if n.op_type == "Constant":
                self.consts[n.output[0]] = numpy_helper.to_array(_attrs(n)["value"])
        self.inputs = [i.name for i in g.input]
        xin = next(i for i in g.input if i.name == "x")
        self.channels = int(xin.type.tensor_type.shape.dim[1].dim_value or 5)   # (the landform models: 11, 22)
        self.output = g.output[0].name
        self.producer = {o: n for n in self.nodes for o in n.output}
        # Which values depend on the image input x (everything else is host work).
        dep = {"x", "cond_0"} if cond_in_program else {"x"}
        for n in self.nodes:
            if n.op_type == "Shape":
                continue    # static shapes are folded
            if any(i in dep for i in n.input if i):
                dep.update(n.output)
        self.xdep = dep
        # Host values consumed by image nodes: become program inputs.
        host = []
        for n in self.nodes:
            if n.output[0] in dep and n.op_type != "Shape":
                for i in n.input:
                    if i and i not in dep and i not in self.consts and i not in host and i not in ("x", "cond_0"):
                        # skip pure shape arithmetic (Shape-derived) -- those fold statically
                        if self._shape_derived(i):
                            continue
                        host.append(i)
        self.host_names = host
        self._host_sess = None
        self._host_cache = {}

    def _shape_derived(self, name, seen=None):
        """True when a non-image value is computed only from Shape nodes and constants."""
        if name in self.consts:
            return True
        n = self.producer.get(name)
        if n is None:
            return False
        if n.op_type == "Shape":
            return True
        return all(self._shape_derived(i) for i in n.input if i)

    # ---- host (noise-label) values -------------------------------------------------
    def host_values(self, t, cond=None):
        """Values of the noise-label (and, for the base model, conditioning)
        path; cond: the base model's (1, 58) conditioning vector (zeros if None)."""
        has_cond = "cond_0" in self.inputs
        if has_cond and cond is None:
            cond = np.zeros((1, 58), np.float32)
        key = (float(np.float32(t)), np.asarray(cond, np.float32).tobytes() if has_cond else b"")
        if key in self._host_cache:
            return self._host_cache[key]
        if self._host_sess is None:
            import onnxruntime as ort
            m = onnx.load(str(self.path))
            del m.graph.output[:]
            for h in self.host_names:
                m.graph.output.append(onnx.helper.make_tensor_value_info(h, onnx.TensorProto.FLOAT, None))
            opts = ort.SessionOptions()
            opts.log_severity_level = 3
            self._host_sess = ort.InferenceSession(m.SerializeToString(), opts, providers=["CPUExecutionProvider"])
        xs = np.zeros((1, self.channels, 64, 64), np.float32)
        feed = {"x": xs, "noise_labels": np.array([key[0]], np.float32)}
        if has_cond:
            feed["cond_0"] = np.asarray(cond, np.float32).reshape(1, -1)
        outs = self._host_sess.run(self.host_names, feed)
        vals = dict(zip(self.host_names, outs))
        self._host_cache[key] = vals
        return vals

    # ---- MIL emission ----------------------------------------------------------------
    def build_program(self, H, W, norm="scaled", down="slice", stage=None, cut_inputs=(), cut_outputs=None,
                      fold_scalars=True, fp32=False, silu="tanh", bake_t=None):
        """A MIL program for the image part of the graph at (1, 5, H, W).

        stage: optional predicate(node) selecting the nodes to emit; values the
        stage reads from outside become inputs (cut_inputs: [(name, shape)]) and
        cut_outputs names the values it returns (default: the graph output).
        """
        import coremltools as ct
        from coremltools.converters.mil import Builder as mb
        from coremltools.converters.mil.mil import types

        F = np.float32 if fp32 else np.float16
        TT = types.fp32 if fp32 else types.fp16
        host_shapes = {h: v.shape for h, v in self.host_values(1.0).items()}
        specs = []
        in_names = []
        if stage is None:
            specs.append(mb.TensorSpec(shape=(1, self.channels, H, W), dtype=TT))
            in_names.append("x")
            if self.cond_in_program:
                specs.append(mb.TensorSpec(shape=(1, 58), dtype=TT))
                in_names.append("cond_0")
        for name, shape in cut_inputs:
            specs.append(mb.TensorSpec(shape=tuple(shape), dtype=TT))
            in_names.append(name)
        used_host = [h for h in self.host_names if stage is None or any(
            h in n.input for n in self.nodes if stage(n))]
        # bake_t: the noise-label values for one t become constants (the runtime's
        # single-step decoder always runs at t_init), so the program's only input
        # is the image.
        baked = {h: v.astype(F) for h, v in self.host_values(bake_t).items()} if bake_t is not None else {}
        for h in used_host:
            if h in baked:
                continue
            specs.append(mb.TensorSpec(shape=tuple(host_shapes[h]), dtype=TT))
            in_names.append(h)
        outs = cut_outputs or [self.output]
        nodes = [n for n in self.nodes if n.op_type != "Constant" and (n.output[0] in self.xdep or self._shape_derived(n.output[0]))
                 and (stage is None or stage(n))]
        consts = self.consts

        def safe(name):
            return "v_" + "".join(c if c.isalnum() else "_" for c in name)

        def prog_fn(*args):
            env = {}
            for name, a in zip(in_names, args):
                env[name] = a
            for h in used_host:
                if h in baked:
                    # numpy when the conditioning path is in the program: its
                    # linear layers take these as weights
                    env[h] = baked[h] if self.cond_in_program else mb.const(val=baked[h])
            shapes = {}

            def shape_of(v):
                if isinstance(v, np.ndarray):
                    return v.shape
                if isinstance(v, Lazy):
                    return v.shape
                return tuple(v.shape)

            def val(i):
                if i in env:
                    return env[i]
                if i in consts:
                    return consts[i]
                raise KeyError(i)

            def is_np(v):
                return isinstance(v, (np.ndarray, np.generic, float, int))

            def scalar(v):
                a = np.asarray(v)
                return float(a.ravel()[0]) if a.size == 1 else None

            # AT131 (28 Oct): "mix:K", the first K SiLUs in graph order as tanh (fast) and the rest as exp (precise);
            # "xim:K" the other way about: the small student at 24 ms with tanh was 1.3-1.6 % off its GPU graph, 27.7 ms
            # with exp. How many there are: self.silu_count after the build.
            silu_seen = [0]

            def emit_silu(v):
                # The ANE's sigmoid/silu is a coarse approximation (~13x fp16 rounding,
                # 1-3 % relative error inside the decoder); exp and tanh are ~2x.
                k = silu_seen[0]
                silu_seen[0] += 1
                self.silu_count = silu_seen[0]
                mode = silu
                if silu.startswith(("mix:", "xim:")):
                    first = k < int(silu.split(":")[1])
                    mode = ("tanh" if first else "exp") if silu.startswith("mix:") else ("exp" if first else "tanh")
                if mode == "native" or fp32:
                    return mb.silu(x=v)
                if mode == "tanh":
                    # v * sigmoid(v) = v * (tanh(v / 2) / 2 + 1 / 2): the ANE fuses this form
                    hf = F(0.5)
                    return mb.mul(x=v, y=mb.add(x=mb.mul(x=mb.tanh(x=mb.mul(x=v, y=hf)), y=hf), y=hf))
                if mode == "tanh4":
                    # a + a * tanh(a), a = v / 2: fewer ops but slower on the ANE (119 vs 104 ms)
                    h_ = mb.mul(x=v, y=F(0.5))
                    return mb.add(x=h_, y=mb.mul(x=h_, y=mb.tanh(x=h_)))
                if mode == "expclip":
                    e = mb.exp(x=mb.clip(x=mb.mul(x=v, y=F(-1)), alpha=F(-20), beta=F(11)))
                else:
                    e = mb.exp(x=mb.mul(x=v, y=F(-1)))
                return mb.real_div(x=v, y=mb.add(x=e, y=F(1)))

            # Peephole folding of scalar multiplies into the linear convs around them.
            scale_of = {}   # var name -> (base var, scalar): var = base * scalar
            conv_of = {}    # var name -> conv kwargs that produced it
            add_of = {}     # var name -> (a, b)

            def conv(**kw):
                if fold_scalars and kw["x"].name in scale_of:
                    base, sc = scale_of[kw["x"].name]
                    kw = dict(kw, x=base, weight=(kw["weight"].astype(np.float32) * sc).astype(F))
                v = mb.conv(**kw)
                conv_of[v.name] = kw
                return v

            def scale(v, sc):
                """v * sc, pushed into the producing conv(s) when possible."""
                if fold_scalars:
                    if v.name in conv_of:
                        kw = conv_of[v.name]
                        kw = dict(kw, weight=(kw["weight"].astype(np.float32) * sc).astype(F),
                                  **({"bias": (kw["bias"].astype(np.float32) * sc).astype(F)} if "bias" in kw else {}))
                        return conv(**kw)
                    if v.name in scale_of:
                        base, s0 = scale_of[v.name]
                        return scale(base, s0 * sc)
                    if v.name in add_of:
                        a_, b_ = add_of[v.name]
                        if all(t.name in conv_of or t.name in scale_of for t in (a_, b_)):
                            r = mb.add(x=scale(a_, sc), y=scale(b_, sc))
                            add_of[r.name] = (a_, b_)
                            return r
                r = mb.mul(x=v, y=F(sc))
                scale_of[r.name] = (v, sc)
                return r

            def binop(op, x, y):
                if is_np(x) and is_np(y):
                    return {"Add": np.add, "Sub": np.subtract, "Mul": np.multiply,
                            "Div": (lambda a, b: np.floor_divide(a, b) if np.asarray(a).dtype.kind == "i" else np.divide(a, b)),
                            "Pow": np.power}[op](x, y)
                if op == "Div" and is_np(y):
                    op, y = "Mul", (1.0 / np.asarray(y, np.float32)).astype(np.float32)
                if op == "Sub" and is_np(y):
                    op, y = "Add", -np.asarray(y, np.float32)
                if op == "Pow":
                    assert scalar(y) == 2.0
                    return mb.mul(x=x, y=x)
                def c(v):
                    if is_np(v):
                        s = scalar(v)
                        return F(s) if s is not None else np.asarray(v, F)
                    return v
                if op == "Mul" and is_np(y) and scalar(y) is not None and not is_np(x):
                    return scale(x, scalar(y))
                if op == "Mul" and is_np(x) and scalar(x) is not None and not is_np(y):
                    return scale(y, scalar(x))
                f = {"Add": mb.add, "Sub": mb.sub, "Mul": mb.mul, "Div": mb.real_div}[op]
                r = f(x=c(x), y=c(y))
                if op == "Add" and not is_np(x) and not is_np(y):
                    add_of[r.name] = (x, y)
                return r

            for n in nodes:
                op, a = n.op_type, _attrs(n)
                ins = [val(i) if i else None for i in n.input]
                out = None
                if op == "Constant":
                    continue
                if op == "Shape":
                    out = np.array(shape_of(ins[0]), np.int64)
                elif op == "ConstantOfShape":
                    v = numpy_helper.to_array(a["value"]).astype(np.float32).ravel()[0]
                    out = np.full([int(s) for s in ins[0]], v, np.float32)
                elif op in ("Gather", "Cast") and is_np(ins[0]):   # (the master's level lookup: its baked index a float)
                    out = np.take(ins[0], np.asarray(ins[1]).astype(np.int64), axis=a.get("axis", 0)) if op == "Gather" else \
                        ins[0].astype(np.float32 if a["to"] in (1, 10) else np.int64)
                elif op in ("Add", "Sub", "Mul", "Div", "Pow"):
                    x, y = ins
                    # silu: Mul(v, Sigmoid(v)) where the Sigmoid was deferred
                    if op == "Mul" and isinstance(y, Lazy) and y.kind == "sigmoid" and y.x is x:
                        out = emit_silu(x)
                    elif op == "Mul" and isinstance(x, Lazy) and x.kind == "sigmoid" and x.x is y:
                        out = emit_silu(y)
                    else:
                        out = binop(op, x, y)
                elif op == "Sigmoid":
                    out = Lazy("sigmoid", x=ins[0], shape=shape_of(ins[0]))
                elif op == "Sqrt":
                    out = np.sqrt(ins[0]) if is_np(ins[0]) else mb.sqrt(x=ins[0])
                elif op == "Clip":
                    lo, hi = scalar(ins[1]), scalar(ins[2])
                    out = mb.clip(x=ins[0], alpha=F(lo), beta=F(hi))
                elif op == "Conv":
                    w = ins[1].astype(F)
                    p = a.get("pads", [0, 0, 0, 0])
                    kw = dict(x=ins[0], weight=w, strides=list(a.get("strides", [1, 1])),
                              pad_type="custom", pad=[p[0], p[2], p[1], p[3]], groups=a.get("group", 1))
                    if len(ins) > 2 and ins[2] is not None:
                        kw["bias"] = ins[2].astype(F)
                    out = conv(**kw)
                elif op == "ReduceL2":
                    x = ins[0]
                    # [1]: EDM2's pixel norm; [2]: the base model's per-head qkv norm
                    rax = [int(v) for v in a["axes"]]
                    assert a.get("keepdims", 1) == 1
                    if norm == "plain":
                        out = mb.reduce_l2_norm(x=x, axes=rax, keep_dims=True)
                    elif norm == "scaled":
                        s = mb.mul(x=x, y=F(1 / 64))
                        out = mb.mul(x=mb.reduce_l2_norm(x=s, axes=rax, keep_dims=True), y=F(64))
                    elif norm == "maxscaled":
                        m = mb.add(x=mb.reduce_max(x=mb.abs(x=x), axes=rax, keep_dims=True), y=F(1e-4))
                        s = mb.real_div(x=x, y=m)
                        out = mb.mul(x=mb.reduce_l2_norm(x=s, axes=rax, keep_dims=True), y=m)
                    else:
                        raise ValueError(norm)
                elif op == "Slice":
                    x = ins[0]
                    starts, ends = np.atleast_1d(ins[1]), np.atleast_1d(ins[2])
                    axes = np.atleast_1d(ins[3]) if len(ins) > 3 else np.arange(len(starts))
                    steps = np.atleast_1d(ins[4]) if len(ins) > 4 else np.ones(len(starts), np.int64)
                    if is_np(x):
                        sl = [slice(None)] * x.ndim
                        for s, e, ax, st in zip(starts, ends, axes, steps):
                            sl[int(ax)] = slice(int(s), int(min(e, x.shape[int(ax)])), int(st))
                        out = x[tuple(sl)]
                    elif not (len(axes) == 1 and int(steps[0]) == 2 and int(starts[0]) == 0):
                        shp = list(shape_of(x))
                        b, e, st = [0] * len(shp), list(shp), [1] * len(shp)
                        for s_, e_, ax, stp in zip(starts, ends, axes, steps):
                            ax = int(ax)
                            b[ax], e[ax], st[ax] = int(s_), int(min(e_, shp[ax])), int(stp)
                        out = mb.slice_by_index(x=x, begin=b, end=e, stride=st)
                    else:
                        ax = int(axes[0])
                        if isinstance(x, Lazy) and x.kind == "down":
                            # second half of the stride-2 pair: emit once for both axes
                            base = x.x
                            assert {x.axis, ax} == {2, 3}
                            if down == "conv":
                                C = shape_of(base)[1]
                                out = mb.conv(x=base, weight=np.ones((C, 1, 1, 1), F), strides=[2, 2],
                                              pad_type="valid", groups=C)
                            else:
                                shp = shape_of(base)
                                out = mb.slice_by_index(x=base, begin=[0, 0, 0, 0], end=list(shp), stride=[1, 1, 2, 2])
                        else:
                            shp = list(shape_of(x))
                            shp[ax] = (shp[ax] + 1) // 2
                            out = Lazy("down", x=x, axis=ax, shape=tuple(shp))
                elif op == "Unsqueeze":
                    x = ins[0]
                    axes = [int(v) for v in np.atleast_1d(ins[1])]
                    if is_np(x):
                        for ax in sorted(axes):
                            x = np.expand_dims(x, ax)
                        out = x
                    elif axes == [0]:
                        out = Lazy("stack1", x=x, shape=(1,) + shape_of(x))
                    elif len(shape_of(x)) == 4 and axes == [3]:
                        out = Lazy("up_rows", x=x, shape=shape_of(x)[:3] + (1,) + shape_of(x)[3:])
                    elif len(shape_of(x)) == 4 and axes == [4]:
                        out = Lazy("up_cols", x=x, shape=shape_of(x) + (1,))
                    else:
                        out = mb.expand_dims(x=x, axes=axes)
                elif op == "Concat":
                    ax = a["axis"]
                    if all(is_np(v) for v in ins):
                        out = np.concatenate([np.atleast_1d(v) for v in ins], ax)
                    elif all(isinstance(v, Lazy) and v.kind == "stack1" for v in ins) and ax == 0:
                        out = Lazy("stack", xs=[v.x for v in ins], shape=(len(ins),) + shape_of(ins[0].x))
                    elif ax == 0 and all((isinstance(v, Lazy) and v.kind == "stack1") or (is_np(v) and np.asarray(v).shape[0] == 1)
                                         for v in ins) and any(isinstance(v, Lazy) for v in ins):
                        # mp_sum of a baked (host) value and a program value
                        xs = [v.x if isinstance(v, Lazy) else np.asarray(v)[0] for v in ins]
                        lz = next(v for v in ins if isinstance(v, Lazy))
                        out = Lazy("stack", xs=xs, shape=(len(ins),) + shape_of(lz.x))
                    else:
                        parts = [v if not is_np(v) else np.asarray(v, F) for v in ins]
                        out = mb.concat(values=parts, axis=ax)
                elif op == "ReduceSum":
                    x = ins[0]
                    axes = [int(v) for v in np.atleast_1d(ins[1])]
                    assert isinstance(x, Lazy) and x.kind == "stack" and axes == [0]
                    out = x.xs[0]
                    for v in x.xs[1:]:
                        out = binop("Add", out, v) if (is_np(out) or is_np(v)) else mb.add(x=out, y=v)
                elif op == "Tile":
                    x = ins[0]
                    reps = [int(v) for v in ins[1]]
                    assert isinstance(x, Lazy) and x.kind in ("up_rows", "up_cols")
                    out = Lazy(x.kind + "_tiled", x=x.x, shape=tuple(s * r for s, r in zip(x.shape, reps)))
                elif op == "Reshape" and not (isinstance(ins[0], Lazy) and ins[0].kind in ("up_rows_tiled", "up_cols_tiled")):
                    # the base model's attention: (1, 3*C, 8, 8) <-> (1, heads, C/heads, 3, 64)
                    x = ins[0]
                    src = list(shape_of(x))
                    shp = [int(v) for v in np.atleast_1d(ins[1])]
                    shp = [src[i] if v == 0 else v for i, v in enumerate(shp)]
                    if -1 in shp:
                        k_ = shp.index(-1)
                        shp[k_] = int(np.prod(src)) // int(np.prod([v for v in shp if v != -1]))
                    out = np.reshape(x, shp) if is_np(x) else mb.reshape(x=x, shape=shp)
                elif op == "ReduceMean":
                    x = ins[0]
                    rax = [int(v) for v in (a["axes"] if "axes" in a else np.atleast_1d(ins[1]))]
                    kd = bool(a.get("keepdims", 1))
                    out = np.mean(x, axis=tuple(rax), keepdims=kd) if is_np(x) else mb.reduce_mean(x=x, axes=rax, keep_dims=kd)
                elif op == "MatMul":
                    x, w = ins
                    if is_np(x) and is_np(w):
                        out = np.matmul(x, w)
                    elif is_np(w) and np.asarray(w).ndim == 2:
                        out = mb.linear(x=x, weight=np.ascontiguousarray(np.asarray(w, np.float32).T).astype(F))
                    else:
                        out = mb.matmul(x=x, y=w if not is_np(w) else np.asarray(w, F))
                elif op == "Split":
                    sizes = [int(v) for v in np.atleast_1d(ins[1])]
                    out = mb.split(x=ins[0], split_sizes=sizes, axis=int(a.get("axis", 0)))
                elif op == "Squeeze":
                    out = mb.squeeze(x=ins[0], axes=[int(v) for v in np.atleast_1d(ins[1])])
                elif op == "Softmax":
                    out = mb.softmax(x=ins[0], axis=int(a.get("axis", -1)))
                elif op == "Einsum":
                    eq = a["equation"].decode() if isinstance(a["equation"], bytes) else a["equation"]
                    if eq == "nhcq,nhck->nhqk":      # q^T k
                        out = mb.matmul(x=ins[0], y=ins[1], transpose_x=True)
                    elif eq == "nhqk,nhck->nhcq":    # v p^T
                        out = mb.matmul(x=ins[1], y=ins[0], transpose_y=True)
                    else:
                        raise NotImplementedError(f"Einsum {eq}")
                elif op == "Reshape":
                    x = ins[0]
                    assert isinstance(x, Lazy) and x.kind in ("up_rows_tiled", "up_cols_tiled")
                    base = x.x
                    if x.kind == "up_rows_tiled":
                        # rows now; merged with the column repeat that always follows
                        B, C, h, w = shape_of(base)
                        out = Lazy("rows_doubled", x=base, shape=(B, C, 2 * h, w))
                    else:
                        if isinstance(base, Lazy) and base.kind == "rows_doubled":
                            out = mb.upsample_nearest_neighbor(x=base.x, scale_factor_height=2, scale_factor_width=2)
                        else:
                            out = mb.upsample_nearest_neighbor(x=base, scale_factor_height=1, scale_factor_width=2)
                else:
                    raise NotImplementedError(f"{op} {n.name}")
                if len(n.output) > 1:
                    for o_, v_ in zip(n.output, out):
                        env[o_] = v_
                else:
                    env[n.output[0]] = out
            res = []
            for o in outs:
                v = env[o]
                if isinstance(v, Lazy):
                    raise RuntimeError(f"output {o} is unresolved {v.kind}")
                res.append(v)
            return tuple(res) if len(res) > 1 else res[0]

        # mb.program needs a fixed-arity function
        argnames = ", ".join(safe(n) for n in in_names)
        src = f"def _f({argnames}):\n    return prog_fn({argnames})\n"
        scope = {"prog_fn": prog_fn}
        exec(src, scope)
        prog = mb.program(input_specs=specs, opset_version=ct.target.macOS15)(scope["_f"])
        return prog, in_names, used_host

    def convert(self, H, W, path, norm="scaled", down="slice", compute_units=None, **kw):
        import coremltools as ct
        prog, in_names, used_host = self.build_program(H, W, norm=norm, down=down, **kw)
        m = ct.convert(prog, convert_to="mlprogram",
                       compute_precision=ct.precision.FLOAT32 if kw.get("fp32") else ct.precision.FLOAT16,
                       compute_units=compute_units or ct.ComputeUnit.CPU_AND_NE,
                       minimum_deployment_target=ct.target.macOS15)
        m.save(str(path))
        return in_names, used_host


def plan_summary(mlmodel, compute_units=None, verbose=False):
    """Fraction of ops and of Core ML's estimated cost preferred on each device."""
    import coremltools as ct
    from coremltools.models.compute_plan import MLComputePlan
    plan = MLComputePlan.load_from_path(mlmodel.get_compiled_model_path(), compute_units or ct.ComputeUnit.CPU_AND_NE)
    fn = plan.model_structure.program.functions["main"]
    ops, cost, off = {}, {}, []
    for op in fn.block.operations:
        if op.operator_name == "const":
            continue
        u = plan.get_compute_device_usage_for_mlprogram_operation(op)
        c = plan.get_estimated_cost_for_mlprogram_operation(op)
        d = type(u.preferred_compute_device).__name__.replace("ML", "").replace("ComputeDevice", "") if u else "none"
        ops[d] = ops.get(d, 0) + 1
        cost[d] = cost.get(d, 0.0) + (c.weight if c else 0.0)
        if d != "NeuralEngine":
            off.append((op.operator_name, d, [type(s).__name__ for s in (u.supported_compute_devices if u else [])],
                        round(c.weight, 4) if c else None))
    n = sum(ops.values())
    tc = sum(cost.values()) or 1
    summary = {"ops": ops, "ops_ane_pct": 100 * ops.get("NeuralEngine", 0) / n,
               "cost_ane_pct": 100 * cost.get("NeuralEngine", 0) / tc}
    if verbose:
        summary["off_ane"] = off
    return summary


class Runner:
    """Core ML model + host noise-label values; call(x NCHW float32, t) -> NCHW float32."""
    def __init__(self, graph, path, in_names, used_host, compute_units=None):
        import coremltools as ct
        self.g = graph
        self.m = ct.models.MLModel(str(path), compute_units=compute_units or ct.ComputeUnit.CPU_AND_NE)
        self.spec_in = [n for n in self.m.get_spec().description.input]
        self.in_names = in_names
        self.used_host = used_host
        self.out_name = self.m.get_spec().description.output[0].name
        ft = self.m.get_spec().description.input[0].type.multiArrayType.dataType
        self.io_dtype = np.float32 if ft == 65568 else np.float16

    def feeds(self, t, cond=None, **extra):
        hv = self.g.host_values(t, cond)
        spec_names = [i.name for i in self.spec_in]
        feed = {}
        for spec_name, name in zip(spec_names, self.in_names):
            if name in extra:
                feed[spec_name] = extra[name].astype(self.io_dtype)
            else:
                feed[spec_name] = hv[name].astype(self.io_dtype)
        return feed

    def __call__(self, x, t, cond=None):
        feed = self.feeds(t, cond, x=x)
        return self.m.predict(feed)[self.out_name].astype(np.float32)


def reference(graph, x, t, cond=None):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    s = ort.InferenceSession(str(graph.path), opts, providers=["CPUExecutionProvider"])
    feed = {"x": x, "noise_labels": np.asarray(t, np.float32).reshape(1)}
    if cond is not None:
        feed["cond_0"] = np.asarray(cond, np.float32).reshape(1, -1)
    return s.run(None, feed)[0]



def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["check", "plan", "export"])
    ap.add_argument("path", nargs="?")
    ap.add_argument("--folded", type=Path, default=FOLDED, help="the folded export (export_walk.py's OUT/folded)")
    ap.add_argument("--name", default="landform_model")
    ap.add_argument("--hw", type=int, default=256)
    ap.add_argument("--norm", default="scaled", choices=list(NORMS))
    ap.add_argument("--down", default="conv", choices=["slice", "conv"])
    ap.add_argument("--silu", default="tanh", help="native, tanh, tanh4, exp, expclip; mix:K (the first K tanh, the rest exp), "
                    "xim:K (the first K exp, the rest tanh)")
    ap.add_argument("--quant", default="none", choices=["none", "w8", "w8a8"], help="int8 weights, or weights and activations")
    ap.add_argument("--calib", type=int, default=16, help="w8a8: calibration windows (the inputs the check draws)")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--models", type=Path, default=None, help="export: the model folder (TDRT_LANDFORM_MODELS) the compiled "
                    "landform_ane.mlmodelc and landform_ane.json go into (tdrt draws there with TDRT_LANDFORM_ANE=1)")
    ap.add_argument("--stem", default="landform_ane", help="export: the files' stem (master_ane: a master's export folder, "
                    "drawn by tdrt's draw_master and walking level with TDRT_MASTER_ANE=1, AT131)")
    args = ap.parse_args()
    import coremltools as ct
    if args.cmd == "plan":
        m = ct.models.MLModel(args.path, compute_units=ct.ComputeUnit.CPU_AND_NE)
        s = plan_summary(m, verbose=True)
        print({k: v for k, v in s.items() if k != "off_ane"})
        for o in s["off_ane"][:40]:
            print("  off ANE:", o)
        return
    import json
    g = DecoderGraph(args.name, folded=args.folded)
    t_max = float(np.float32(np.arctan(np.float32(80.0 / 0.5))))   # (a one-step model's single t)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"{args.name}_{args.hw}_{args.silu.replace(':', '-')}_fp16.mlpackage"
    t0 = time.time()
    in_names, used_host = g.convert(args.hw, args.hw, path, norm=args.norm, down=args.down, silu=args.silu, bake_t=t_max)
    rec = {"folded": str(args.folded), "channels": g.channels, "hw": args.hw, "silu": args.silu, "build_s": round(time.time() - t0, 1)}
    rec["silu_count"] = getattr(g, "silu_count", None)
    rng = np.random.default_rng(0)
    def inputs(n):   # x_t / sigma_data at t_max (noise) and conditioning planes of the trained ranges
        xs = []
        for _ in range(n):
            x = np.zeros((1, g.channels, args.hw, args.hw), np.float32)
            x[0, 0] = np.sin(t_max) * rng.standard_normal((args.hw, args.hw))
            x[0, 1:] = rng.normal(0, 0.5, (g.channels - 1, 1, 1)) + 0.1 * rng.standard_normal((g.channels - 1, args.hw, args.hw))
            xs.append(x.astype(np.float32))
        return xs
    if args.quant != "none":
        import coremltools.optimize as cto
        m = ct.models.MLModel(str(path))
        wcfg = cto.coreml.OptimizationConfig(global_config=cto.coreml.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8"))
        if args.quant == "w8a8":
            spec_in = m.get_spec().description.input[0].name
            calib = [{spec_in: x.astype(np.float16)} for x in inputs(args.calib)]
            acfg = cto.coreml.OptimizationConfig(global_config=cto.coreml.experimental.OpActivationLinearQuantizerConfig(mode="linear_symmetric"))
            m = cto.coreml.experimental.linear_quantize_activations(m, acfg, calib)
        m = cto.coreml.linear_quantize_weights(m, wcfg)
        path = args.out / f"{args.name}_{args.hw}_{args.silu}_{args.quant}.mlpackage"
        m.save(str(path))
    rec["model"] = str(path)
    r = Runner(g, path, in_names, used_host, compute_units=ct.ComputeUnit.CPU_AND_NE)
    rec["placement"] = {k: (round(v, 1) if isinstance(v, float) else v) for k, v in plan_summary(r.m).items()}
    errs = []
    for x in inputs(3):
        y = r(x, t_max)
        ref = reference(g, x, t_max)
        errs.append(float(np.sqrt(((y - ref) ** 2).mean()) / np.sqrt((ref ** 2).mean())))
    rec["rel_rms_error"] = round(max(errs), 5)
    x = inputs(1)[0]
    ts = []
    for _ in range(12):
        t1 = time.perf_counter(); r(x, t_max); ts.append(time.perf_counter() - t1)
    rec["ms_median"] = round(float(np.median(ts[2:])) * 1e3, 1)
    rec["ms_model_side"] = round(r.m.last_predict_duration_in_nano_seconds / 1e6, 1) if hasattr(r.m, "last_predict_duration_in_nano_seconds") else None
    if args.cmd == "export":   # the compiled program and its feature names beside the model tdrt loads
        import shutil
        if args.models is None:
            raise SystemExit("export: --models DIR")
        spec = r.m.get_spec().description
        dst = args.models / f"{args.stem}.mlmodelc"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(r.m.get_compiled_model_path(), dst)
        mj = args.folded / "master.json"   # (a master's planes: tdrt checks them against its slot's, AT131)
        planes = len(json.loads(mj.read_text())["planes_out"]) if mj.exists() else 1
        rec.update({"t": t_max, "input": spec.input[0].name, "output": spec.output[0].name, "planes": planes})
        (args.models / f"{args.stem}.json").write_text(json.dumps(rec, indent=1) + "\n")
    print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
