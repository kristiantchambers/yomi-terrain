#!/usr/bin/env python3
"""Core ML (100% Apple Neural Engine) and dynamic ONNX exporter + verifier for Stage G `G2UNet`.

    ~/Code/Pilgrim/build/td-venv/bin/python stage_g/g2_export.py --selftest
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import geometry as G  # noqa: E402
import g2_net as N  # noqa: E402


def plan_summary(mlmodel, compute_units=None, verbose: bool = False) -> dict:
    """Summarize Core ML compute-plan device placement across MIL program operations."""
    import coremltools as ct
    from coremltools.models.compute_plan import MLComputePlan

    plan = MLComputePlan.load_from_path(mlmodel.get_compiled_model_path(), compute_units or ct.ComputeUnit.CPU_AND_NE)
    fn = plan.model_structure.program.functions["main"]
    ops, cost, off = {}, {}, []
    for op in fn.block.operations:
        if op.operator_name == "const":
            continue
        usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
        est = plan.get_estimated_cost_for_mlprogram_operation(op)
        dev = type(usage.preferred_compute_device).__name__.replace("ML", "").replace("ComputeDevice", "") if usage else "none"
        ops[dev] = ops.get(dev, 0) + 1
        cost[dev] = cost.get(dev, 0.0) + (est.weight if est else 0.0)
        if dev != "NeuralEngine":
            supported = [type(s).__name__ for s in (usage.supported_compute_devices if usage else [])]
            off.append((op.operator_name, dev, supported, round(est.weight, 4) if est else None))
    n_ops = max(sum(ops.values()), 1)
    tot_cost = sum(cost.values()) or 1.0
    out = {
        "ops": ops,
        "ops_ane_pct": 100.0 * ops.get("NeuralEngine", 0) / n_ops,
        "cost_ane_pct": 100.0 * cost.get("NeuralEngine", 0) / tot_cost,
    }
    if verbose:
        out["off_ane"] = off
    return out


class BakedG2Step(torch.nn.Module):
    """One EDM denoiser step of G2UNet at fixed sigma for Core ML Neural Engine inference.

    Accepts unit-normal noise z ~ N(0, 1) directly in channels 0..2 (absorbing sigma into
    c_in_z and c_skip_z so float16 input/skip quantization error drops ~33%).

    Inputs:
      - x_raw: [1, SPATIAL_IN=10, H, W] (channels 0..2 are unit-normal z; channels 3..9 are cond_sp)
      - cond_vec: [1, COND_DIM=22]
    Output:
      - [1, OUT_CH=3, H, W]: c_skip_z * z + c_out * net([c_in_z * z, cond_sp], log(sigma)/4, cond_vec)
    """

    def __init__(self, net: N.G2UNet, sigma: float = N.SMAX, sd: float = 1.0):
        super().__init__()
        self.net = net
        sig = float(sigma)
        self.c_skip_z = float(sig * (sd ** 2) / (sig ** 2 + sd ** 2))
        self.c_out = float(sig * sd / math.sqrt(sig ** 2 + sd ** 2))
        self.c_in_z = float(sig / math.sqrt(sig ** 2 + sd ** 2))
        with torch.no_grad():
            label = math.log(sig) / 4.0
            h2 = net.td // 2
            f = torch.exp(-torch.arange(h2, dtype=torch.float32) * (9.2 / h2))
            ang = torch.full((1,), label) * f[None, :] * 100.0
            te = net.temb(torch.cat([torch.sin(ang), torch.cos(ang)], dim=1))
            self.register_buffer("te_fixed", te)

    def forward(self, x_raw: torch.Tensor, cond_vec: torch.Tensor) -> torch.Tensor:
        z0 = x_raw[:, 0:G.OUT_CH]
        cond_sp = x_raw[:, G.OUT_CH:]
        te = self.te_fixed + self.net.cemb(cond_vec)
        out = self.net.forward_with_emb(torch.cat([z0 * self.c_in_z, cond_sp], dim=1), te)
        return self.c_skip_z * z0 + self.c_out * out


def export_coreml_ane(net: N.G2UNet, hw: int, out_dir: Path, stem: str = "g2_ane_s1",
                    sigma: float = N.SMAX, quant: str = "none", check_extreme: bool = True) -> dict:
    """Export BakedG2Step to Core ML float16 mlprogram, verify 100% ANE placement, parity & latency."""
    import coremltools as ct

    warnings.filterwarnings("ignore")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    prev_ane = any(getattr(m, "ane_mode", False) for m in net.modules() if isinstance(m, N.LocalNeighborhoodAttn))
    net.set_ane_mode(True)
    try:
        mod = BakedG2Step(net.eval(), sigma=sigma).eval()
        rng = np.random.default_rng(7)
        x_np = rng.standard_normal((1, net.cin, hw, hw)).astype(np.float32)
        cv_np = rng.standard_normal((1, net.cond_dim)).astype(np.float32)
        x_t, cv_t = torch.from_numpy(x_np), torch.from_numpy(cv_np)

        with torch.no_grad():
            ref = mod(x_t, cv_t).numpy()
            traced = torch.jit.trace(mod, (x_t, cv_t))

        t0 = time.time()
        ml = ct.convert(
            traced,
            inputs=[
                ct.TensorType(name="x", shape=(1, net.cin, hw, hw), dtype=np.float16),
                ct.TensorType(name="cond_vec", shape=(1, net.cond_dim), dtype=np.float16),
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
                ml,
                cto.coreml.OptimizationConfig(
                    global_config=cto.coreml.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8")
                ),
            )

        pkg = out_dir / f"{stem}.mlpackage"
        if pkg.exists():
            shutil.rmtree(pkg)
        ml.save(str(pkg))
        ml = ct.models.MLModel(str(pkg), compute_units=ct.ComputeUnit.CPU_AND_NE)
        plan = plan_summary(ml, verbose=True)
        off = [o for o in plan.get("off_ane", []) if o[1] != "none"]

        spec = ml.get_spec().description
        oname = spec.output[0].name
        x_16, cv_16 = x_np.astype(np.float16), cv_np.astype(np.float16)
        for _ in range(5):
            got = np.asarray(ml.predict({"x": x_16, "cond_vec": cv_16})[oname], np.float32)
        ts = []
        for _ in range(20):
            t1 = time.perf_counter()
            ml.predict({"x": x_16, "cond_vec": cv_16})
            ts.append((time.perf_counter() - t1) * 1e3)
        rel_rms = float(np.sqrt(np.mean((got - ref) ** 2)) / max(np.sqrt(np.mean(ref ** 2)), 1e-6))

        extreme_rel_rms = None
        if check_extreme:
            x_ext = x_np.copy()
            x_ext[:, G.OUT_CH:] *= 8.0
            cv_ext = cv_np * 8.0
            with torch.no_grad():
                ref_ext = mod(torch.from_numpy(x_ext), torch.from_numpy(cv_ext)).numpy()
            got_ext = np.asarray(ml.predict({"x": x_ext.astype(np.float16), "cond_vec": cv_ext.astype(np.float16)})[oname], np.float32)
            extreme_rel_rms = round(float(np.sqrt(np.mean((got_ext - ref_ext) ** 2)) / max(np.sqrt(np.mean(ref_ext ** 2)), 1e-6)), 5)

        dst = out_dir / f"{stem}.mlmodelc"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(ml.get_compiled_model_path(), dst)
        shutil.rmtree(pkg)
    finally:
        net.set_ane_mode(prev_ane)

    return {
        "stem": stem,
        "sigma": float(sigma),
        "hw": hw,
        "quant": quant,
        "output": oname,
        "ops": plan["ops"],
        "ops_ane_pct": round(plan["ops_ane_pct"], 2),
        "cost_ane_pct": round(plan["cost_ane_pct"], 2),
        "off_ane": len(off),
        "off_ane_details": off[:12],
        "fp16_rel_rms": round(rel_rms, 5),
        "fp16_extreme_std8_rel_rms": extreme_rel_rms,
        "ms_median": round(float(np.median(ts)), 2),
        "ms_p10": round(float(np.percentile(ts, 10)), 2),
        "ms_p90": round(float(np.percentile(ts, 90)), 2),
        "convert_s": round(time.time() - t0, 1),
    }


class _OnnxWrapper(torch.nn.Module):
    def __init__(self, net: N.G2UNet):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond_vec: torch.Tensor) -> torch.Tensor:
        return self.net(x, t, cond_vec)


def export_onnx(net: N.G2UNet, out_path: Path, opset: int = 18) -> dict:
    """Export G2UNet to ONNX with dynamic (B, H, W) and verify ORT CPU parity at 256x256 and 128x128."""
    import onnxruntime as ort

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    net = net.eval()
    prev_ane = any(getattr(m, "ane_mode", False) for m in net.modules() if isinstance(m, N.LocalNeighborhoodAttn))
    net.set_ane_mode(True)
    try:
        x = torch.randn(2, net.cin, 256, 256)
        t = torch.full((2,), float(math.log(N.SMAX) / 4.0))
        cv = torch.rand(2, net.cond_dim)
        kw = dict(
            input_names=["x", "t", "cond_vec"],
            output_names=["y"],
            opset_version=opset,
            dynamic_axes={
                "x": {0: "B", 2: "H", 3: "W"},
                "t": {0: "B"},
                "cond_vec": {0: "B"},
                "y": {0: "B", 2: "H", 3: "W"},
            },
        )
        t0 = time.time()
        try:
            torch.onnx.export(_OnnxWrapper(net).eval(), (x, t, cv), str(out_path), dynamo=False, **kw)
            how = "torchscript"
        except Exception as exc:
            print(f"torchscript onnx export failed ({type(exc).__name__}: {str(exc)[:160]}), trying dynamo", flush=True)
            torch.onnx.export(_OnnxWrapper(net).eval(), (x, t, cv), str(out_path), dynamo=True, **kw)
            how = "dynamo"
        export_s = time.time() - t0

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        sess = ort.InferenceSession(str(out_path), so, providers=["CPUExecutionProvider"])

        g = torch.Generator().manual_seed(11)
        x256 = torch.randn(4, net.cin, 256, 256, generator=g)
        t256 = torch.full((4,), float(math.log(N.SMAX) / 4.0))
        cv256 = torch.rand(4, net.cond_dim, generator=g)
        with torch.no_grad():
            ref256 = net(x256, t256, cv256).numpy()
        feeds256 = {"x": x256.numpy(), "t": t256.numpy(), "cond_vec": cv256.numpy()}
        got256 = sess.run(None, feeds256)[0]
        for _ in range(2):
            sess.run(None, feeds256)
        ts = []
        for _ in range(3):
            t1 = time.perf_counter()
            sess.run(None, feeds256)
            ts.append((time.perf_counter() - t1) / 4.0 * 1e3)
        d256 = got256 - ref256
        rel256 = float(np.sqrt(np.mean(d256 ** 2)) / max(np.sqrt(np.mean(ref256 ** 2)), 1e-8))

        x128 = torch.randn(3, net.cin, 128, 128, generator=g)
        t128 = torch.full((3,), float(math.log(0.5) / 4.0))
        cv128 = torch.rand(3, net.cond_dim, generator=g)
        with torch.no_grad():
            ref128 = net(x128, t128, cv128).numpy()
        got128 = sess.run(None, {"x": x128.numpy(), "t": t128.numpy(), "cond_vec": cv128.numpy()})[0]
        d128 = got128 - ref128
        rel128 = float(np.sqrt(np.mean(d128 ** 2)) / max(np.sqrt(np.mean(ref128 ** 2)), 1e-8))
    finally:
        net.set_ane_mode(prev_ane)

    return {
        "exporter": how,
        "export_s": round(export_s, 1),
        "onnx_mb": round(out_path.stat().st_size / (1024 * 1024), 1),
        "b4_256_max_abs": float(np.abs(d256).max()),
        "b4_256_rel_rms": rel256,
        "b3_128_max_abs": float(np.abs(d128).max()),
        "b3_128_rel_rms": rel128,
        "ort_cpu_ms_per_tile": round(float(np.median(ts)), 1),
    }


def selftest():
    torch.manual_seed(0)
    net = N.G2UNet(ch=(16, 32, 64, 96, 128), blocks=2, td=64).eval()
    with torch.no_grad():
        for m in net.modules():
            if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear)):
                torch.nn.init.normal_(m.weight, std=0.04)
    out_dir = G.REPO / "build/g2_export_selftest"
    ane = export_coreml_ane(net, hw=256, out_dir=out_dir, stem="test_ane")
    onnx = export_onnx(net, out_dir / "test.onnx")
    print("ANE:", json.dumps(ane))
    print("ONNX:", json.dumps(onnx))
    shutil.rmtree(out_dir)
    assert ane["off_ane"] == 0, f"Ops fell off ANE: {ane['off_ane_details']}"
    assert onnx["b4_256_rel_rms"] < 1e-4 and onnx["b3_128_rel_rms"] < 1e-4, "ONNX parity failed"
    print("g2_export selftest OK!")


def load_g2_from_ckpt(ckpt_path: Path | str) -> tuple[N.G2UNet, dict]:
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = sd.get("meta", {}) if isinstance(sd, dict) else {}
    ch = tuple(meta.get("ch", (48, 96, 192, 256, 384)))
    blocks = tuple(meta.get("blocks", (2, 2, 2, 3, 3)))
    td = int(meta.get("td", 192))
    dilations = tuple(meta.get("dilations", (2,)))
    l3_attn = bool(meta.get("l3_attn", True))
    l4_dilations = tuple(meta.get("l4_dilations", (1,)))
    w = sd["ema"] if (isinstance(sd, dict) and "ema" in sd) else (sd["net"] if (isinstance(sd, dict) and "net" in sd) else sd)
    net = N.G2UNet(ch=ch, blocks=blocks, td=td, dilations=dilations, l3_attn=l3_attn, l4_dilations=l4_dilations).eval()
    net.load_state_dict(w)
    return net, {k: v for k, v in sd.items() if k not in ("ema", "net", "opt", "student", "student_ema", "target_ema", "anchor_net", "fake_net")}


def export_checkpoint(ckpt_path: Path, out_dir: Path, stem: str = "g2_s1", hw: int = G.WIN, quant: str = "none") -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    net, ck_info = load_g2_from_ckpt(ckpt_path)
    ane = export_coreml_ane(net, hw=hw, out_dir=out_dir, stem=f"{stem}_ane", quant=quant)
    onnx = export_onnx(net, out_dir / f"{stem}.onnx")
    rep = {"ckpt": str(ckpt_path), "ckpt_info": ck_info, "ane": ane, "onnx": onnx}
    (out_dir / f"{stem}_export_report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print("ANE:", json.dumps(ane), flush=True)
    print("ONNX:", json.dumps(onnx), flush=True)
    assert ane["off_ane"] == 0, f"Ops fell off ANE: {ane['off_ane_details']}"
    assert onnx["b4_256_rel_rms"] < 1e-4 and onnx["b3_128_rel_rms"] < 1e-4, "ONNX parity failed"
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--out", default=str(G.REPO / "build/g2_export"))
    ap.add_argument("--stem", default="g2_s1")
    ap.add_argument("--hw", type=int, default=G.WIN)
    ap.add_argument("--quant", choices=("none", "w8"), default="none")
    a = ap.parse_args()
    if a.selftest:
        selftest()
    elif a.ckpt:
        export_checkpoint(Path(a.ckpt), Path(a.out), stem=a.stem, hw=a.hw, quant=a.quant)
