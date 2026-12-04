#!/usr/bin/env python3
"""Stage B exporter for LevelUNet (master plan, docs/systems/terrain-model.md step 5):
exports a trained or distilled LevelUNet checkpoint to:
  1. Core ML Apple Neural Engine programs (.mlmodelc) with 100 % Neural Engine placement (off=0 verified via
     MLComputePlan):
       - level_ane_s1.mlmodelc  (EDM step at SMAX: 1-step sample or step 1 of 2-step)
       - level_ane_s2.mlmodelc  (EDM step at mid_sigma: step 2 of 2-step, when --steps 2)
     Both accept live spatial conditioning x [1, 8, H, W] and global conditioning cond_vec [1, 26] (drama dial,
     climate, family) and return the EDM preconditioned prediction c_skip * x0 + c_out * F(x).
  2. MLX graph (.mlxfn + .safetensors + manifest.json) for GPU fallback / multi-step sampling, checked for < 1 %
     relative parity against PyTorch float32.
  3. level.json carrying scale parameters (a0, beta, y_scale, band_cells, hp_cells, s_floor, mid_sigma, steps, step).

    build/td-venv/bin/python runtime/tdrt/tools/train/level_export.py RUN_DIR OUT_DIR [--weights ema.pt] [--steps 2] [--quant none|w8]
"""
import argparse
import json
import math
import shutil
import sys
import time
import warnings
from pathlib import Path

import mlx.core as mx
import mlx.nn as mnn
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import level_net as LN  # noqa: E402
from ane_landform import plan_summary  # noqa: E402


# ---- MLX mirror of LevelUNet (NHWC) for GPU fallback & parity check ----

class MLXAdaRB(mnn.Module):
    def __init__(self, ci, co, td, sp_ch=0):
        super().__init__()
        self.n1 = mnn.GroupNorm(8, ci, pytorch_compatible=True)
        self.c1 = mnn.Conv2d(ci, co, 3, padding=1)
        self.t = mnn.Linear(td, co * 2)
        self.sp = mnn.Conv2d(sp_ch, co * 2, 1) if sp_ch else None
        self.n2 = mnn.GroupNorm(8, co, pytorch_compatible=True)
        self.c2 = mnn.Conv2d(co, co, 3, padding=1)
        self.sk = mnn.Conv2d(ci, co, 1) if ci != co else None

    def __call__(self, x, te, sp=None):
        h = self.c1(mnn.silu(self.n1(x)))
        tb = self.t(te)
        s, b = mx.split(tb, 2, axis=-1)
        h = self.n2(h) * (1.0 + s[:, None, None, :]) + b[:, None, None, :]
        if self.sp is not None and sp is not None:
            ss, sb = mx.split(self.sp(sp), 2, axis=-1)
            h = h * (1.0 + ss) + sb
        return self.c2(mnn.silu(h)) + (self.sk(x) if self.sk is not None else x)


class MLXBottleneckAttn(mnn.Module):
    def __init__(self, c, heads=8):
        super().__init__()
        self.heads = heads
        self.dh = c // heads
        self.scale = self.dh ** -0.5
        self.norm = mnn.GroupNorm(8, c, pytorch_compatible=True)
        self.qkv = mnn.Conv2d(c, c * 3, 1)
        self.proj = mnn.Conv2d(c, c, 1)

    def __call__(self, x):
        B, H, W, C = x.shape
        q, k, v = mx.split(self.qkv(self.norm(x)), 3, axis=-1)
        q = q.reshape(B, H * W, self.heads, self.dh).transpose(0, 2, 1, 3)
        k = k.reshape(B, H * W, self.heads, self.dh).transpose(0, 2, 1, 3)
        v = v.reshape(B, H * W, self.heads, self.dh).transpose(0, 2, 1, 3)
        attn = mx.softmax((q * self.scale) @ k.transpose(0, 1, 3, 2), axis=-1)
        out = (attn @ v).transpose(0, 2, 1, 3).reshape(B, H, W, C)
        return x + self.proj(out)


class MLXLevelUNet(mnn.Module):
    def __init__(self, cin=LN.SPATIAL_IN, cond_dim=LN.COND_DIM, ch=(48, 96, 192, 384), blocks=(2, 2, 3, 3), td=192,
                 attn=True, attn_levels=None, sp_slice=None):
        super().__init__()
        b_list = [blocks] * len(ch) if isinstance(blocks, int) else list(blocks)
        self.td = td
        self.sp_slice = (LN.SP_SLICE[0], int(cin)) if sp_slice is None else (int(sp_slice[0]), int(sp_slice[1]))
        self.attn_levels = tuple(attn_levels) if attn_levels is not None else None
        extra_attn = set(self.attn_levels) if self.attn_levels is not None else set()
        bot_attn = ((len(ch) - 1) in extra_attn) if self.attn_levels is not None else bool(attn)
        sp_ch = self.sp_slice[1] - self.sp_slice[0]
        self.temb0, self.temb2 = mnn.Linear(td, td), mnn.Linear(td, td)
        self.cemb0, self.cemb2 = mnn.Linear(cond_dim, td), mnn.Linear(td, td)
        self.inp = mnn.Conv2d(cin, ch[0], 3, padding=1)
        self.down, self.up = [], []
        self.down_attn = [] if self.attn_levels is not None else None
        self.up_attn = [] if self.attn_levels is not None else None
        c = ch[0]
        sk = []
        for idx, (co, nb) in enumerate(zip(ch, b_list)):
            self.down.append([MLXAdaRB(c if k == 0 else co, co, td, sp_ch=(sp_ch if k == 0 else 0)) for k in range(nb)])
            if self.attn_levels is not None:
                self.down_attn.append(MLXBottleneckAttn(co, heads=8) if (idx in extra_attn and idx < len(ch) - 1) else None)
            sk.append(co)
            c = co
        self.mid1 = MLXAdaRB(c, c, td, sp_ch=sp_ch)
        self.attn = MLXBottleneckAttn(c, heads=8) if bot_attn else None
        self.mid2 = MLXAdaRB(c, c, td, sp_ch=0)
        for i in reversed(range(len(ch))):
            co, nb = ch[i], b_list[i]
            self.up.append([MLXAdaRB((c + sk[i]) if k == 0 else co, co, td, sp_ch=(sp_ch if k == 0 else 0)) for k in range(nb)])
            if self.attn_levels is not None:
                self.up_attn.append(MLXBottleneckAttn(co, heads=8) if (i in extra_attn and i < len(ch) - 1) else None)
            c = co
        self.out_norm = mnn.GroupNorm(8, c, pytorch_compatible=True)
        self.out = mnn.Conv2d(c, 1, 3, padding=1)

    def __call__(self, x, t, cond_vec):
        h2 = self.td // 2
        f = mx.exp(-mx.arange(h2, dtype=mx.float32) * (9.2 / h2))
        ang = t.astype(mx.float32)[:, None] * f[None, :] * 100.0
        e = mx.concatenate([mx.sin(ang), mx.cos(ang)], axis=1).astype(x.dtype)
        te = self.temb2(mnn.silu(self.temb0(e))) + self.cemb2(mnn.silu(self.cemb0(cond_vec)))
        sp0 = x[..., self.sp_slice[0]:self.sp_slice[1]]
        sps = [sp0]
        for _ in range(len(self.down) - 1):
            B, H, W, C = sps[-1].shape
            sps.append(sps[-1].reshape(B, H // 2, 2, W // 2, 2, C).mean(axis=(2, 4)))
        h = self.inp(x)
        hs = []
        for i, bs in enumerate(self.down):
            for k, b in enumerate(bs):
                h = b(h, te, sps[i] if k == 0 else None)
            if self.down_attn is not None and self.down_attn[i] is not None:
                h = self.down_attn[i](h)
            hs.append(h)
            if i < len(self.down) - 1:
                B, H, W, C = h.shape
                h = h.reshape(B, H // 2, 2, W // 2, 2, C).mean(axis=(2, 4))
        h = self.mid1(h, te, sps[-1])
        if self.attn is not None:
            h = self.attn(h)
        h = self.mid2(h, te)
        for j, bs in enumerate(self.up):
            i = len(self.down) - 1 - j
            if j > 0:
                h = mx.repeat(mx.repeat(h, 2, axis=1), 2, axis=2)
            h = mx.concatenate([h, hs[i]], axis=-1)
            for k, b in enumerate(bs):
                h = b(h, te, sps[i] if k == 0 else None)
            if self.up_attn is not None and self.up_attn[j] is not None:
                h = self.up_attn[j](h)
        return self.out(mnn.silu(self.out_norm(h)))


def load_mlx_from_torch(mnet, sd):
    from mlx.utils import tree_unflatten
    items = []
    for k, v in sd.items():
        a = v.detach().cpu().float().numpy()
        if a.ndim == 4:
            a = a.transpose(0, 2, 3, 1)  # OIHW -> OHWI
        mk = (k.replace("temb.0.", "temb0.").replace("temb.2.", "temb2.")
               .replace("cemb.0.", "cemb0.").replace("cemb.2.", "cemb2."))
        items.append((mk, mx.array(a)))
    mnet.update(tree_unflatten(items))


# ---- Core ML ANE wrapper (bakes one EDM noise level sigma; dynamic cond_vec) ----

class BakedEDMStep(torch.nn.Module):
    """One EDM denoiser step at fixed sigma for Core ML ANE or dynamic-batch ONNX.
    Input x_raw [B, C_in, H, W]: channel 0 is noisy x (NOT yet scaled by c_in); channels 1.. are cond_sp.
    Input cond_vec [B, cond_dim]: live drama dial, climate (zeroed), family.
    Output [B, 1, H, W]: c_skip * x0 + c_out * net([c_in * x0, cond_sp], log(sigma)/4, cond_vec)."""

    def __init__(self, net, sigma, sd=1.0, ane_mode=True, onnx_mode=False):
        super().__init__()
        self.net = net
        self.net.set_ane_mode(ane_mode)
        self.net.set_onnx_mode(onnx_mode)
        self.c_skip = float(sd ** 2 / (sigma ** 2 + sd ** 2))
        self.c_out = float(sigma * sd / math.sqrt(sigma ** 2 + sd ** 2))
        self.c_in = float(1.0 / math.sqrt(sigma ** 2 + sd ** 2))
        with torch.no_grad():
            label = math.log(float(sigma)) / 4.0
            h2 = net.td // 2
            f = torch.exp(-torch.arange(h2, dtype=torch.float32) * (9.2 / h2))
            ang = torch.full((1,), label) * f[None, :] * 100.0
            te = net.temb(torch.cat([torch.sin(ang), torch.cos(ang)], 1))
            self.register_buffer("te_fixed", te)

    def forward(self, x_raw, cond_vec):
        x0 = x_raw[:, 0:1]
        cond_sp = x_raw[:, 1:]
        te = self.te_fixed + self.net.cemb(cond_vec)
        out = self.net.forward_with_emb(torch.cat([x0 * self.c_in, cond_sp], 1), te)
        return self.c_skip * x0 + self.c_out * out


def export_ane_step(tnet, sigma, hw, out_dir, stem, quant="none"):
    import coremltools as ct
    warnings.filterwarnings("ignore")
    cin = int(getattr(tnet, "cin", LN.SPATIAL_IN))
    cond_dim = int(tnet.cond_dim)
    mod = BakedEDMStep(tnet, sigma, ane_mode=True, onnx_mode=False).eval()
    try:
        rng = np.random.default_rng(7)
        x_np = rng.standard_normal((1, cin, hw, hw)).astype(np.float32)
        x_np[:, 0] *= float(sigma)
        cv_np = rng.standard_normal((1, cond_dim)).astype(np.float32)
        x_t, cv_t = torch.from_numpy(x_np), torch.from_numpy(cv_np)
        with torch.no_grad():
            ref = mod(x_t, cv_t).numpy()
            traced = torch.jit.trace(mod, (x_t, cv_t))
        t0 = time.time()
        ml = ct.convert(
            traced,
            inputs=[
                ct.TensorType(name="x", shape=(1, cin, hw, hw), dtype=np.float16),
                ct.TensorType(name="cond_vec", shape=(1, cond_dim), dtype=np.float16),
            ],
            outputs=[ct.TensorType(name="out", dtype=np.float16)],
            convert_to="mlprogram",
            compute_precision=ct.precision.FLOAT16,
            compute_units=ct.ComputeUnit.CPU_AND_NE,
            minimum_deployment_target=ct.target.macOS15,
        )
        if quant == "w8":
            import coremltools.optimize as cto
            ml = cto.coreml.linear_quantize_weights(
                ml, cto.coreml.OptimizationConfig(global_config=cto.coreml.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8"))
            )
        pkg = out_dir / f"{stem}.mlpackage"
        if pkg.exists():
            shutil.rmtree(pkg)
        ml.save(str(pkg))
        ml = ct.models.MLModel(str(pkg), compute_units=ct.ComputeUnit.CPU_AND_NE)
        plan = plan_summary(ml, verbose=True)
        off = [o for o in plan.get("off_ane", []) if o[1] != "none"]
        if off:
            raise SystemExit(f"ANE placement failed for {stem}: {len(off)} ops off ANE: {off[:8]}")
        spec = ml.get_spec().description
        oname = spec.output[0].name
        x_16, cv_16 = x_np.astype(np.float16), cv_np.astype(np.float16)
        for _ in range(3):
            got = np.asarray(ml.predict({"x": x_16, "cond_vec": cv_16})[oname], np.float32)
        if not np.isfinite(got).all():
            raise SystemExit(f"ANE FP16 non-finite output for {stem}")
        ts = []
        for _ in range(15):
            t1 = time.perf_counter()
            ml.predict({"x": x_16, "cond_vec": cv_16})
            ts.append((time.perf_counter() - t1) * 1e3)
        rel_rms = float(np.sqrt(np.mean((got - ref) ** 2)) / max(np.sqrt(np.mean(ref ** 2)), 1e-6))
        max_abs = float(np.abs(got - ref).max())
        if rel_rms > 0.05:
            raise SystemExit(f"ANE FP16 parity failed for {stem}: rel_rms={rel_rms:.5f} > 0.05")
        dst = out_dir / f"{stem}.mlmodelc"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(ml.get_compiled_model_path(), dst)
        shutil.rmtree(pkg)
        return {
            "stem": stem, "sigma": float(sigma), "hw": hw, "quant": quant, "output": oname,
            "ops_ane_pct": round(plan["ops_ane_pct"], 1), "off_ane": len(off),
            "fp16_rel_rms": round(rel_rms, 5), "fp16_max_abs": round(max_abs, 6),
            "ms_median": round(float(np.median(ts)), 1),
            "convert_s": round(time.time() - t0, 1),
        }
    finally:
        tnet.set_ane_mode(False)
        tnet.set_onnx_mode(False)


def export_onnx_step(tnet, sigma, hw, out_dir, stem):
    """Export dynamic-batch ONNX for cross-platform GPU/CPU inference (opset 18 + ORT B=1 & B=4 parity check)."""
    import onnxruntime as ort
    cin = int(getattr(tnet, "cin", LN.SPATIAL_IN))
    cond_dim = int(tnet.cond_dim)
    mod = BakedEDMStep(tnet, sigma, ane_mode=False, onnx_mode=True).eval()
    try:
        rng = np.random.default_rng(13)
        x1 = rng.standard_normal((1, cin, hw, hw)).astype(np.float32)
        x1[:, 0] *= float(sigma)
        cv1 = rng.standard_normal((1, cond_dim)).astype(np.float32)
        x4 = rng.standard_normal((4, cin, hw, hw)).astype(np.float32)
        x4[:, 0] *= float(sigma)
        cv4 = rng.standard_normal((4, cond_dim)).astype(np.float32)
        with torch.no_grad():
            ref1 = mod(torch.from_numpy(x1), torch.from_numpy(cv1)).numpy()
            ref4 = mod(torch.from_numpy(x4), torch.from_numpy(cv4)).numpy()
        onnx_path = out_dir / f"{stem}.onnx"
        torch.onnx.export(
            mod, (torch.from_numpy(x1), torch.from_numpy(cv1)), str(onnx_path),
            input_names=["x", "cond_vec"], output_names=["out"],
            dynamic_axes={"x": {0: "batch"}, "cond_vec": {0: "batch"}, "out": {0: "batch"}},
            opset_version=18, dynamo=False,
        )
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        got1 = sess.run(["out"], {"x": x1, "cond_vec": cv1})[0]
        got4 = sess.run(["out"], {"x": x4, "cond_vec": cv4})[0]
        rel1 = float(np.sqrt(np.mean((got1 - ref1) ** 2)) / max(np.sqrt(np.mean(ref1 ** 2)), 1e-6))
        rel4 = float(np.sqrt(np.mean((got4 - ref4) ** 2)) / max(np.sqrt(np.mean(ref4 ** 2)), 1e-6))
        max1 = float(np.abs(got1 - ref1).max())
        max4 = float(np.abs(got4 - ref4).max())
        if not (np.isfinite(got1).all() and np.isfinite(got4).all() and rel1 < 1e-3 and rel4 < 1e-3):
            raise SystemExit(f"ONNX parity failed for {stem}: rel1={rel1:.6f} rel4={rel4:.6f}")
        return {
            "path": onnx_path.name, "size_mb": round(onnx_path.stat().st_size / 1e6, 2),
            "rel_rms_b1": round(rel1, 6), "rel_rms_b4": round(rel4, 6),
            "max_abs_b1": round(max1, 6), "max_abs_b4": round(max4, 6),
        }
    finally:
        tnet.set_ane_mode(False)
        tnet.set_onnx_mode(False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", help="run dir containing meta.json and weights")
    ap.add_argument("out", help="destination model folder under build/tdrt/")
    ap.add_argument("--weights", default="ema.pt", help="weights file inside run dir (ema.pt, ema-0.05.pt, ckpt.pt)")
    ap.add_argument("--steps", type=int, default=0, choices=(0, 1, 2), help="0=auto from meta.json student_steps (default 1)")
    ap.add_argument("--mid-sigma", type=float, default=0.0, help="step 2 sigma (default: meta.json mid_sigma or 1.8)")
    ap.add_argument("--tile", type=int, default=0, help="tile size (default: meta.json crop)")
    ap.add_argument("--batches", default="1,16")
    ap.add_argument("--quant", default="none", choices=("none", "w8"))
    ap.add_argument("--no-ane", action="store_true")
    ap.add_argument("--no-onnx", action="store_true")
    a = ap.parse_args()

    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((run / "meta.json").read_text())
    n_steps = int(a.steps) if int(a.steps) > 0 else int(meta.get("student_steps", 1))
    wpath = run / a.weights
    ck = torch.load(wpath, map_location="cpu", weights_only=False)
    if isinstance(ck, dict) and "net" in ck and "ema" in ck:
        em = ck["ema"]
        sd = em.get("0.05", em.get("0.1", em)) if isinstance(em, dict) else em
        step = ck.get("step")
    elif isinstance(ck, dict) and "ema" in ck and isinstance(ck["ema"], dict):
        sd, step = ck["ema"], ck.get("step")
    else:
        sd, step = ck, None
    sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}

    hw = a.tile or int(meta["crop"])
    mid_sigma = a.mid_sigma or float(meta.get("mid_sigma", 1.8))
    ch = tuple(meta["ch"])
    blocks = meta["blocks"]
    td = int(meta["td"])
    attn = bool(meta["attn"])
    attn_levels = tuple(meta["attn_levels"]) if meta.get("attn_levels") is not None else None
    sp_slice = tuple(meta["sp_slice"]) if meta.get("sp_slice") is not None else None

    tnet = LN.LevelUNet(cin=meta["spatial_in"], cond_dim=meta["cond_dim"], ch=ch, blocks=blocks, td=td,
                        attn=attn, attn_levels=attn_levels, sp_slice=sp_slice).eval()
    tnet.load_state_dict(sd)

    # 1) MLX export + float32 parity check
    mnet = MLXLevelUNet(cin=meta["spatial_in"], cond_dim=meta["cond_dim"], ch=ch, blocks=blocks, td=td,
                        attn=attn, attn_levels=attn_levels, sp_slice=sp_slice)
    load_mlx_from_torch(mnet, sd)
    from mlx.utils import tree_flatten, tree_unflatten
    params = tree_flatten(mnet.parameters())
    names = [k for k, _ in params]
    weights = [v for _, v in params]
    nw = len(weights)

    def fun(*xs):
        mnet.update(tree_unflatten(list(zip(names, xs[:nw]))))
        return mnet(xs[nw], xs[nw + 1], xs[nw + 2])

    rng = np.random.default_rng(3)
    x_np = rng.standard_normal((2, meta["spatial_in"], hw, hw)).astype(np.float32)
    t_np = np.log(np.array([0.5, 20.0], np.float32)) / 4.0
    cv_np = rng.standard_normal((2, meta["cond_dim"])).astype(np.float32)
    with torch.no_grad():
        ref = tnet(torch.from_numpy(x_np), torch.from_numpy(t_np), torch.from_numpy(cv_np)).numpy()[:, 0]
    got = np.array(fun(*weights, mx.array(x_np.transpose(0, 2, 3, 1)), mx.array(t_np), mx.array(cv_np)))[..., 0]
    max_rel = float(np.abs(got - ref).max() / max(np.abs(ref).max(), 1e-6))
    rms_rel = float(np.sqrt(np.mean((got - ref) ** 2)) / max(np.sqrt(np.mean(ref ** 2)), 1e-6))
    print(json.dumps({"mlx_parity_max_rel": round(max_rel, 6), "mlx_parity_rms_rel": round(rms_rel, 6)}), flush=True)
    if rms_rel > 1e-2:
        raise SystemExit(f"MLX parity check failed: rms_rel={rms_rel}")

    batches = [int(b) for b in a.batches.split(",")]
    mx.save_safetensors(str(out / "level_model.safetensors"), {f"w{i}": w for i, w in enumerate(weights)})
    mlxfn = out / "level_model.mlxfn"
    if mlxfn.exists():
        mlxfn.unlink()
    with mx.exporter(str(mlxfn), fun) as exporter:
        for b in batches:
            exporter(*weights, mx.zeros((b, hw, hw, meta["spatial_in"])), mx.zeros((b,)), mx.zeros((b, meta["cond_dim"])))
    (out / "manifest.json").write_text(json.dumps({
        "format": 1, "layout": "NHWC",
        "models": {"level_model": {
            "weights": nw, "inputs": ["x_nhwc", "noise_labels", "cond_vec"], "batches": batches,
            "hw": hw, "channels": meta["spatial_in"], "cond_dim": meta["cond_dim"],
            "mlxfn": mlxfn.name, "safetensors": "level_model.safetensors", "dtype": "float32",
        }},
    }, indent=1) + "\n")

    # 2) Core ML ANE export (1-step or 2-step) + dynamic ONNX export
    ane_info, onnx_info = {}, {}
    if not a.no_ane:
        ane_info["step1"] = export_ane_step(tnet, LN.SMAX, hw, out, "level_ane_s1", quant=a.quant)
        if n_steps >= 2:
            ane_info["step2"] = export_ane_step(tnet, mid_sigma, hw, out, "level_ane_s2", quant=a.quant)
        print(json.dumps({"ane": ane_info}), flush=True)
    if not a.no_onnx:
        onnx_info["step1"] = export_onnx_step(tnet, LN.SMAX, hw, out, "level_s1")
        if n_steps >= 2:
            onnx_info["step2"] = export_onnx_step(tnet, mid_sigma, hw, out, "level_s2")
        print(json.dumps({"onnx": onnx_info}), flush=True)

    # 3) level.json metadata for runtime (preserve all amount_mean* keys; force blur_c1=blur_c2=0.0 zero-oracle parity)
    dx_val = meta.get("dx", meta.get("ref_dx", 1.875))
    info = {
        "arch": meta.get("arch", "LevelUNet-v2"), "level": meta.get("level", ""), "run": str(run), "weights": a.weights, "step": step,
        "dx": dx_val, "dx_m": dx_val, "ref_dx": meta.get("ref_dx", dx_val), "tile": hw, "steps": n_steps,
        "sigma": [LN.SMIN, LN.SMAX], "mid_sigma": mid_sigma, "cond_dim": meta["cond_dim"],
        "a0": meta["a0"], "beta": meta["beta"], "alpha_dx": meta.get("alpha_dx", 0.0), "y_scale": meta["y_scale"],
        "blur_c1": 0.0, "blur_c2": 0.0,
        "band_cells": meta["band_cells"], "hp_cells": meta["hp_cells"],
        "margin": meta.get("margin", 16), "bare_earth_c30": meta.get("bare_earth_c30", False),
        "s_floor": meta.get("s_floor", meta.get("s_floor_slope", 0.05)),
        "s_floor_slope": meta.get("s_floor_slope", 0.005),
        "skel_mult": meta.get("skel_mult", 30.0), "hp_mult": meta.get("hp_mult", 3.0), "drain_div": meta.get("drain_div", 4.0),
        "bed_dz": meta.get("bed_dz", 15.0), "bed_scale": meta.get("bed_scale", 0.5),
        "coarse_factor": meta.get("coarse_factor", 4), "coarse_cell_m2": meta.get("coarse_cell_m2", 900.0),
        "skel_div": meta.get("skel_div", 200.0), "hp_div": meta.get("hp_div", 20.0), "attn_levels": meta.get("attn_levels"),
        "families": meta["families"], "zero_worldclim": True,
        "mlx_parity_rms_rel": round(rms_rel, 6), "ane": ane_info, "onnx": onnx_info,
    }
    for k_am in ("amount_mean", "amount_mean_lid", "amount_mean_cop", "amount_mean_2m", "amount_mean_1m", "amount_mean_05m",
                 "per_scale_y_std", "cascade_pass2_amount", "spatial_in", "sp_slice", "hybrid_hydro", "mesa_env"):
        if k_am in meta:
            info[k_am] = meta[k_am]
    (out / "level.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps({"exported": str(out), "tile": hw, "steps": n_steps}), flush=True)


if __name__ == "__main__":
    main()
