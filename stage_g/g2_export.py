#!/usr/bin/env python3
"""Core ML (100% Apple Neural Engine) and dynamic ONNX exporter + real-Earth parity verifier for Stage G (`LevelG2UNet`).

Supports 1-step or 2-step baked Core ML exports and real-terrain Alps/Grand Canyon FP16 parity & overflow checks.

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
    """One EDM denoiser step at fixed `sigma` for Core ML Neural Engine inference.

    When `unit_noise_input=True` (step 1 at SMAX=80): channels 0..2 are unit-normal `z ~ N(0, 1)`.
    When `unit_noise_input=False` (step 2 at sigma_mid): channels 0..2 are pre-noised `x_mid = x0_1 + sigma_mid * z2`.
    """

    def __init__(self, net: torch.nn.Module, sigma: float = N.SMAX, sd: float = 1.0, unit_noise_input: bool = True):
        super().__init__()
        self.net = net
        sig = float(sigma)
        if unit_noise_input:
            self.c_skip = float(sig * (sd ** 2) / (sig ** 2 + sd ** 2))
            self.c_in = float(sig / math.sqrt(sig ** 2 + sd ** 2))
        else:
            self.c_skip = float((sd ** 2) / (sig ** 2 + sd ** 2))
            self.c_in = float(1.0 / math.sqrt(sig ** 2 + sd ** 2))
        self.c_out = float(sig * sd / math.sqrt(sig ** 2 + sd ** 2))
        with torch.no_grad():
            label = math.log(sig) / 4.0
            h2 = net.td // 2
            f = torch.exp(-torch.arange(h2, dtype=torch.float32) * (9.2 / h2))
            ang = torch.full((1,), label) * f[None, :] * 100.0
            te = net.temb(torch.cat([torch.sin(ang), torch.cos(ang)], dim=1))
            self.register_buffer("te_fixed", te)

    def forward(self, x_raw: torch.Tensor, cond_vec: torch.Tensor) -> torch.Tensor:
        x0 = x_raw[:, 0:G.OUT_CH]
        cond_sp = x_raw[:, G.OUT_CH:]
        te = self.te_fixed + self.net.cemb(cond_vec)
        out = self.net.forward_with_emb(torch.cat([x0 * self.c_in, cond_sp], dim=1), te)
        return self.c_skip * x0 + self.c_out * out


class DynamicG2Step(torch.nn.Module):
    """Dynamic-sigma raw denoiser F_theta(x, t_sincos, cond_vec) for 100% ANE multi-step EDM baking.

    Zero sin/cos ops inside Core ML so 100% of ops stay on ANE, while EDM preconditioning
    (c_in * x_t and x_0 = c_skip * x_t + c_out * out) executes in FP32 around the ANE FP16 call
    to prevent FP16 precision loss at low sigma (0.002 .. 0.05).
    """

    def __init__(self, net: torch.nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor, t_sincos: torch.Tensor, cond_vec: torch.Tensor) -> torch.Tensor:
        te = self.net.temb(t_sincos) + self.net.cemb(cond_vec)
        return self.net.forward_with_emb(x, te)


def sigma_to_sincos_np(sigma: float, td: int) -> np.ndarray:
    h2 = int(td) // 2
    label = math.log(float(sigma)) / 4.0
    f = np.exp(-np.arange(h2, dtype=np.float32) * (9.2 / h2))
    ang = label * f * 100.0
    return np.concatenate([np.sin(ang), np.cos(ang)], axis=0)[None, :].astype(np.float32)


def ane_denoise_dynamic_np(ml, oname: str, x_t: np.ndarray, csp: np.ndarray, cv: np.ndarray,
                           sigma: float, td: int, sd: float = 1.0) -> np.ndarray:
    sig = float(sigma)
    c_skip = (sd ** 2) / (sig ** 2 + sd ** 2)
    c_out = sig * sd / math.sqrt(sig ** 2 + sd ** 2)
    c_in = 1.0 / math.sqrt(sig ** 2 + sd ** 2)
    xin = np.concatenate([(x_t * c_in).astype(np.float32), csp.astype(np.float32)], axis=0)[None]
    tsc = sigma_to_sincos_np(sig, td)
    f_out = np.asarray(
        ml.predict({"x": xin.astype(np.float16), "t_sincos": tsc.astype(np.float16), "cond_vec": cv.astype(np.float16)})[oname],
        np.float32,
    )[0]
    return (c_skip * x_t + c_out * f_out).astype(np.float32)


def ane_sample_heun_np(ml, oname: str, csp: np.ndarray, cv: np.ndarray, noise: np.ndarray,
                       steps: int, td: int, guide_ml=None, guide_oname: str | None = None,
                       guide: float = 1.0, sig_lo: float = 0.4, sig_hi: float = 25.0) -> np.ndarray:
    ts = (N.SMAX ** (1.0 / 7.0) + np.arange(steps, dtype=np.float64) / (steps - 1) * (N.SMIN ** (1.0 / 7.0) - N.SMAX ** (1.0 / 7.0))) ** 7.0
    ts = np.concatenate([ts, np.zeros(1, dtype=np.float64)])
    x = (noise * float(ts[0])).astype(np.float32)

    def step_fn(xi: np.ndarray, ti: float) -> np.ndarray:
        d = ane_denoise_dynamic_np(ml, oname, xi, csp, cv, ti, td)
        if guide != 1.0 and guide_ml is not None and guide_oname is not None and (sig_lo <= ti <= sig_hi):
            u = ane_denoise_dynamic_np(guide_ml, guide_oname, xi, csp, cv, ti, td)
            d = d + (float(guide) - 1.0) * (d - u)
        return d

    for i in range(steps):
        t, tn = float(ts[i]), float(ts[i + 1])
        d = (x - step_fn(x, t)) / t
        xn = x + (tn - t) * d
        if tn > 0.0:
            d2 = (xn - step_fn(xn, tn)) / tn
            xn = x + (tn - t) * 0.5 * (d + d2)
        x = xn.astype(np.float32)
    return x


def _real_earth_parity_check(mod: BakedG2Step, ml, oname: str, fixture_path: Path,
                             scale_meta: dict | None = None,
                             step1_mod: BakedG2Step | None = None, step1_ml=None,
                             step1_oname: str | None = None, sigma_mid: float | None = None) -> dict:
    """Measure Core ML FP16 vs PyTorch FP32 parity on real held-out Alps and Grand Canyon terrain (Step 1 or chained Step 2)."""
    z = np.load(fixture_path, allow_pickle=True)
    metas = {m["name"]: m for m in json.loads(str(z["meta"].item()))}
    sm = {**G.DEFAULT_SCALE_META, **(scale_meta or {})}
    out = {}
    picks = [n for n in ("alps_bernese", "co_grand_canyon", "co_painted_des") if n in metas]
    if len(picks) < 2:
        picks = [m["name"] for m in json.loads(str(z["meta"].item()))[:2]]
    for name in picks:
        m = metas[name]
        i = m["idx"]
        h320 = z[f"h448_{i}"][64:384, 64:384]
        c960 = G.coarse_mean_960(h320)
        sea_c = G.reconstruct_sea_plan_np(z[f"h448_{i}"], z[f"sea56_{i}"])[16:96, 16:96]
        lake_f = None
        lake_keep = 0.0
        if f"lake448_{i}" in z:
            lake_f = z[f"lake448_{i}"][64:384, 64:384].astype(np.float32) / 255.0
            lake_keep = 1.0
        sk_f, sc_f, csp_f = N.prepare_canvas_cond(
            c960, sea_c, sm, blur_s=0.0, drain_keep=True, lake_240=lake_f, lake_keep=lake_keep
        )
        if csp_f.shape[0] > mod.net.cin - G.OUT_CH:
            csp_f = csp_f[:mod.net.cin - G.OUT_CH]
        i0 = G.PAD_MARGIN
        csp = csp_f[:, i0:i0 + 256, i0:i0 + 256]
        fi = G.FAMILIES.index(G.norm_family(m["family"]))
        if mod.net.cin >= 10:
            cv = G.build_cond_vec_np(fi, True, source_is_lidar=1.0, source_told=True)[None].astype(np.float32)
        else:
            cv = G.build_cond_vec_np(fi, True, 0.0, False)[None].astype(np.float32)
        noise = G.world_noise(100 + i, 96, 96, 256, 256, G.OUT_CH)
        if step1_mod is not None and step1_ml is not None and step1_oname is not None and sigma_mid is not None:
            x1_np = np.concatenate([noise, csp], axis=0)[None].astype(np.float32)
            z2 = G.world_noise(100 + i + 1000003, 96, 96, 256, 256, G.OUT_CH)
            with torch.no_grad():
                x0_ref = step1_mod(torch.from_numpy(x1_np), torch.from_numpy(cv)).numpy()[0]
                x2_ref_np = np.concatenate([x0_ref + float(sigma_mid) * z2, csp], axis=0)[None].astype(np.float32)
                ref = mod(torch.from_numpy(x2_ref_np), torch.from_numpy(cv)).numpy()[0]
            x0_got = np.asarray(step1_ml.predict({"x": x1_np.astype(np.float16), "cond_vec": cv.astype(np.float16)})[step1_oname], np.float32)[0]
            x2_got_np = np.concatenate([x0_got + float(sigma_mid) * z2, csp], axis=0)[None].astype(np.float32)
            got = np.asarray(ml.predict({"x": x2_got_np.astype(np.float16), "cond_vec": cv.astype(np.float16)})[oname], np.float32)[0]
        else:
            x_np = np.concatenate([noise, csp], axis=0)[None].astype(np.float32)
            with torch.no_grad():
                ref = mod(torch.from_numpy(x_np), torch.from_numpy(cv)).numpy()[0]
            got = np.asarray(ml.predict({"x": x_np.astype(np.float16), "cond_vec": cv.astype(np.float16)})[oname], np.float32)[0]
        rel = float(np.sqrt(np.mean((got - ref) ** 2)) / max(np.sqrt(np.mean(ref ** 2)), 1e-6))
        h_ref = G.decode_target_np(ref, sk_f[i0:i0 + 256, i0:i0 + 256], sc_f[i0:i0 + 256, i0:i0 + 256], sm)
        h_got = G.decode_target_np(got, sk_f[i0:i0 + 256, i0:i0 + 256], sc_f[i0:i0 + 256, i0:i0 + 256], sm)
        diff = np.abs(h_got - h_ref)
        corr = float(np.corrcoef(h_ref.ravel(), h_got.ravel())[0, 1]) if np.isfinite(got).all() else float("nan")
        res_corr = float(np.corrcoef(ref.ravel(), got.ravel())[0, 1]) if np.isfinite(got).all() else float("nan")
        out[name] = {
            "finite": bool(np.isfinite(got).all()),
            "y_rel_rms": round(rel, 5),
            "elev_rms_m": round(float(np.sqrt(np.mean((h_got - h_ref) ** 2))), 3),
            "p50_elev_diff_m": round(float(np.percentile(diff, 50)), 3),
            "p99_elev_diff_m": round(float(np.percentile(diff, 99)), 3),
            "max_elev_diff_m": round(float(diff.max()), 3),
            "elev_corr": round(corr, 6),
            "res_corr": round(res_corr, 6),
        }
    return out


def export_coreml_ane(net: torch.nn.Module, hw: int, out_dir: Path, stem: str = "g2_ane_s1",
                      sigma: float = N.SMAX, unit_noise_input: bool = True, quant: str = "none",
                      fixture_path: Path | None = None, scale_meta: dict | None = None) -> dict:
    """Export BakedG2Step to Core ML float16 mlprogram, verify 100% ANE placement, parity & latency."""
    import coremltools as ct

    warnings.filterwarnings("ignore")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    net.set_ane_mode(True)
    try:
        mod = BakedG2Step(net.eval(), sigma=sigma, unit_noise_input=unit_noise_input).eval()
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

        real_earth = {}
        if fixture_path is not None and fixture_path.is_file() and hw == 256 and unit_noise_input:
            real_earth = _real_earth_parity_check(mod, ml, oname, fixture_path, scale_meta=scale_meta)

        dst = out_dir / f"{stem}.mlmodelc"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(ml.get_compiled_model_path(), dst)
        shutil.rmtree(pkg)
    finally:
        net.set_ane_mode(False)

    return {
        "stem": stem,
        "arch": getattr(net, "arch", "unknown"),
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
        "real_earth_fp16": real_earth,
        "ms_median": round(float(np.median(ts)), 2),
        "ms_p10": round(float(np.percentile(ts, 10)), 2),
        "ms_p90": round(float(np.percentile(ts, 90)), 2),
        "convert_s": round(time.time() - t0, 1),
    }


def export_coreml_ane_dynamic(net: torch.nn.Module, hw: int, out_dir: Path, stem: str = "g2_dyn_ane",
                              quant: str = "none") -> dict:
    """Export DynamicG2Step to Core ML float16 mlprogram, verify 100% ANE placement & multi-sigma (80/1.5/0.02) parity."""
    import coremltools as ct

    warnings.filterwarnings("ignore")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    net.set_ane_mode(True)
    try:
        mod = DynamicG2Step(net.eval()).eval()
        rng = np.random.default_rng(7)
        x_np = rng.standard_normal((1, net.cin, hw, hw)).astype(np.float32)
        cv_np = rng.standard_normal((1, net.cond_dim)).astype(np.float32)
        tsc0 = sigma_to_sincos_np(N.SMAX, net.td)

        with torch.no_grad():
            traced = torch.jit.trace(mod, (torch.from_numpy(x_np), torch.from_numpy(tsc0), torch.from_numpy(cv_np)))

        t0 = time.time()
        ml = ct.convert(
            traced,
            inputs=[
                ct.TensorType(name="x", shape=(1, net.cin, hw, hw), dtype=np.float16),
                ct.TensorType(name="t_sincos", shape=(1, net.td), dtype=np.float16),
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

        sigma_parity = {}
        for sig in (80.0, 1.5, 0.02):
            tsc = sigma_to_sincos_np(sig, net.td)
            with torch.no_grad():
                ref = mod(torch.from_numpy(x_np), torch.from_numpy(tsc), torch.from_numpy(cv_np)).numpy()
            got = np.asarray(ml.predict({"x": x_16, "t_sincos": tsc.astype(np.float16), "cond_vec": cv_16})[oname], np.float32)
            rel = float(np.sqrt(np.mean((got - ref) ** 2)) / max(np.sqrt(np.mean(ref ** 2)), 1e-6))
            sigma_parity[str(sig)] = {"finite": bool(np.isfinite(got).all()), "fp16_rel_rms": round(rel, 5)}

        tsc_16 = tsc0.astype(np.float16)
        for _ in range(5):
            ml.predict({"x": x_16, "t_sincos": tsc_16, "cond_vec": cv_16})
        ts = []
        for _ in range(20):
            t1 = time.perf_counter()
            ml.predict({"x": x_16, "t_sincos": tsc_16, "cond_vec": cv_16})
            ts.append((time.perf_counter() - t1) * 1e3)

        dst = out_dir / f"{stem}.mlmodelc"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(ml.get_compiled_model_path(), dst)
        shutil.rmtree(pkg)
    finally:
        net.set_ane_mode(False)

    max_rel = max(v["fp16_rel_rms"] for v in sigma_parity.values())
    all_fin = all(v["finite"] for v in sigma_parity.values())
    return {
        "stem": stem,
        "arch": getattr(net, "arch", "unknown"),
        "dynamic_t": True,
        "td": int(net.td),
        "hw": hw,
        "quant": quant,
        "output": oname,
        "ops": plan["ops"],
        "ops_ane_pct": round(plan["ops_ane_pct"], 2),
        "cost_ane_pct": round(plan["cost_ane_pct"], 2),
        "off_ane": len(off),
        "off_ane_details": off[:12],
        "finite": all_fin,
        "fp16_rel_rms": round(max_rel, 5),
        "sigma_parity": sigma_parity,
        "ms_median": round(float(np.median(ts)), 2),
        "ms_p10": round(float(np.percentile(ts, 10)), 2),
        "ms_p90": round(float(np.percentile(ts, 90)), 2),
        "convert_s": round(time.time() - t0, 1),
    }


def _real_earth_dynamic_g2_parity(net: torch.nn.Module, ml, oname: str, fixture_path: Path,
                                  scale_meta: dict | None = None, steps_list: tuple[int, ...] = (10, 20),
                                  guide_net: torch.nn.Module | None = None, guide_ml=None,
                                  guide_oname: str | None = None, guide: float = 1.0) -> dict:
    """Measure full chained multi-step Heun Core ML FP16 ANE vs PyTorch FP32 parity on real Alps & Grand Canyon."""
    z = np.load(fixture_path, allow_pickle=True)
    metas = {m["name"]: m for m in json.loads(str(z["meta"].item()))}
    sm = {**G.DEFAULT_SCALE_META, **(scale_meta or {})}
    picks = [n for n in ("alps_bernese", "co_grand_canyon", "co_painted_des") if n in metas]
    if len(picks) < 2:
        picks = [m["name"] for m in json.loads(str(z["meta"].item()))[:2]]
    ref_dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    net_ref = net.eval().to(ref_dev)
    gnet_ref = guide_net.eval().to(ref_dev) if guide_net is not None else None
    out = {}
    try:
        for st in steps_list:
            per_step = {}
            for name in picks:
                m = metas[name]
                i = m["idx"]
                h320 = z[f"h448_{i}"][64:384, 64:384]
                c960 = G.coarse_mean_960(h320)
                sea_c = G.reconstruct_sea_plan_np(z[f"h448_{i}"], z[f"sea56_{i}"])[16:96, 16:96]
                lake_f = z[f"lake448_{i}"][64:384, 64:384].astype(np.float32) / 255.0 if f"lake448_{i}" in z else None
                sk_f, sc_f, csp_f = N.prepare_canvas_cond(
                    c960, sea_c, sm, blur_s=0.0, drain_keep=True, lake_240=lake_f, lake_keep=(1.0 if lake_f is not None else 0.0)
                )
                if csp_f.shape[0] > net.cin - G.OUT_CH:
                    csp_f = csp_f[:net.cin - G.OUT_CH]
                i0 = G.PAD_MARGIN
                csp = csp_f[:, i0:i0 + 256, i0:i0 + 256]
                fi = G.FAMILIES.index(G.norm_family(m["family"]))
                cv = (G.build_cond_vec_np(fi, True, source_is_lidar=1.0, source_told=True) if net.cin >= 10
                      else G.build_cond_vec_np(fi, True, 0.0, False))[None].astype(np.float32)
                noise = G.world_noise(100 + i, 96, 96, 256, 256, G.OUT_CH)
                with torch.no_grad():
                    ref = N.sample_g2(
                        net_ref, torch.from_numpy(csp)[None].to(ref_dev), torch.from_numpy(cv).to(ref_dev),
                        steps=st, noise=torch.from_numpy(noise)[None].to(ref_dev),
                        guide=guide, guide_net=gnet_ref, apg_eta=1.0, amp=False,
                    ).cpu().numpy()[0]
                got = ane_sample_heun_np(
                    ml, oname, csp, cv, noise, steps=st, td=net.td,
                    guide_ml=guide_ml, guide_oname=guide_oname, guide=guide,
                )
                rel = float(np.sqrt(np.mean((got - ref) ** 2)) / max(np.sqrt(np.mean(ref ** 2)), 1e-6))
                h_ref = G.decode_target_np(ref, sk_f[i0:i0 + 256, i0:i0 + 256], sc_f[i0:i0 + 256, i0:i0 + 256], sm)
                h_got = G.decode_target_np(got, sk_f[i0:i0 + 256, i0:i0 + 256], sc_f[i0:i0 + 256, i0:i0 + 256], sm)
                diff = np.abs(h_got - h_ref)
                # Check flat-ground (<2 deg) Laplacian parity to ensure zero FP16 low-sigma chatter
                from scipy import ndimage
                gy_r, gx_r = np.gradient(h_ref.astype(np.float64), G.DX)
                fm = np.degrees(np.arctan(np.hypot(gx_r, gy_r))) < 2.0
                if fm.sum() > 32:
                    fl_ref = float(np.median(np.abs(ndimage.laplace(h_ref.astype(np.float64)))[fm]))
                    fl_got = float(np.median(np.abs(ndimage.laplace(h_got.astype(np.float64)))[fm]))
                    flat_ratio = round(fl_got / max(fl_ref, 1e-6), 4)
                else:
                    flat_ratio = 1.0
                per_step[name] = {
                    "finite": bool(np.isfinite(got).all()),
                    "y_rel_rms": round(rel, 5),
                    "elev_rms_m": round(float(np.sqrt(np.mean((h_got - h_ref) ** 2))), 3),
                    "p99_elev_diff_m": round(float(np.percentile(diff, 99)), 3),
                    "max_elev_diff_m": round(float(diff.max()), 3),
                    "flat_lap_ane_over_fp32": flat_ratio,
                    "elev_corr": round(float(np.corrcoef(h_ref.ravel(), h_got.ravel())[0, 1]), 6),
                    "res_corr": round(float(np.corrcoef(ref.ravel(), got.ravel())[0, 1]), 6),
                }
            out[f"heun_{st}step"] = per_step
    finally:
        net.to("cpu")
        if guide_net is not None:
            guide_net.to("cpu")
    return out


class _OnnxWrapper(torch.nn.Module):
    def __init__(self, net: torch.nn.Module):
        super().__init__()
        self.net = net

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond_vec: torch.Tensor) -> torch.Tensor:
        return self.net(x, t, cond_vec)


def export_onnx(net: torch.nn.Module, out_path: Path, opset: int = 18) -> dict:
    """Export Stage G net to ONNX with dynamic (B, H, W) and verify ORT CPU parity at 256x256 and 128x128."""
    import onnxruntime as ort

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    net = net.eval()
    net.set_onnx_mode(True)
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
        x1 = torch.randn(1, net.cin, 256, 256, generator=g)
        t1 = torch.full((1,), float(math.log(N.SMAX) / 4.0))
        cv1 = torch.rand(1, net.cond_dim, generator=g)
        with torch.no_grad():
            ref1 = net(x1, t1, cv1).numpy()
        got1 = sess.run(None, {"x": x1.numpy(), "t": t1.numpy(), "cond_vec": cv1.numpy()})[0]
        d1 = got1 - ref1
        rel1 = float(np.sqrt(np.mean(d1 ** 2)) / max(np.sqrt(np.mean(ref1 ** 2)), 1e-8))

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
            t1_p = time.perf_counter()
            sess.run(None, feeds256)
            ts.append((time.perf_counter() - t1_p) / 4.0 * 1e3)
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
        net.set_onnx_mode(False)

    return {
        "exporter": how,
        "export_s": round(export_s, 1),
        "onnx_mb": round(out_path.stat().st_size / (1024 * 1024), 1),
        "b1_256_max_abs": float(np.abs(d1).max()),
        "b1_256_rel_rms": rel1,
        "b4_256_max_abs": float(np.abs(d256).max()),
        "b4_256_rel_rms": rel256,
        "b3_128_max_abs": float(np.abs(d128).max()),
        "b3_128_rel_rms": rel128,
        "ort_cpu_ms_per_tile": round(float(np.median(ts)), 1),
    }


def selftest(full: bool = False):
    torch.manual_seed(0)
    fix = G.REPO / "build/exam240_fixture.npz"
    out_dir = G.REPO / "build/g2_export_selftest"
    net = N.build_g2_net(N.default_arch_meta(dry_run=(not full))).eval()
    # Keep proper Kaiming + 0.1 residual init; populate zero-init output head with realistic scale for parity check
    with torch.no_grad():
        torch.nn.init.normal_(net.out.weight, std=0.15)
    ane = export_coreml_ane(net, hw=256, out_dir=out_dir, stem="level_v2_ane", fixture_path=(fix if fix.is_file() else None))
    onnx = export_onnx(net, out_dir / "level_v2.onnx")
    print("ANE [level_v2]:", json.dumps(ane), flush=True)
    print("ONNX [level_v2]:", json.dumps(onnx), flush=True)
    assert ane["off_ane"] == 0, f"Ops fell off ANE: {ane['off_ane_details']}"
    assert onnx["b4_256_rel_rms"] < 1e-4 and onnx["b3_128_rel_rms"] < 1e-4, "ONNX parity failed"
    for sname, srep in (ane.get("real_earth_fp16") or {}).items():
        assert srep["y_rel_rms"] < 0.015 and srep["elev_rms_m"] < 2.0 and srep["max_elev_diff_m"] < 10.0, (
            f"Real Earth ANE FP16 drift on {sname}: {srep}"
        )
    shutil.rmtree(out_dir)
    print("g2_export selftest OK!")


def export_checkpoint(ckpt_path: Path, out_dir: Path, stem: str = "g2", hw: int = G.WIN,
                      quant: str = "none", fixture_path: Path | None = None,
                      dynamic_t: bool = False, guide_ckpt: Path | None = None, guide: float = 1.0) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    net, ck_info = N.load_g2_from_ckpt(ckpt_path, "cpu")
    meta = ck_info["meta"]
    scale_meta = N.extract_scale_meta(meta)

    if dynamic_t:
        import coremltools as ct
        ane_dyn = export_coreml_ane_dynamic(net, hw=hw, out_dir=out_dir, stem=f"{stem}_dyn_ane", quant=quant)
        onnx = export_onnx(net, out_dir / f"{stem}.onnx")
        assert ane_dyn["off_ane"] == 0, f"Dynamic ops fell off ANE: {ane_dyn['off_ane_details']}"
        assert ane_dyn["finite"] and ane_dyn["fp16_rel_rms"] < 0.05, f"Dynamic FP16 parity failed: {ane_dyn}"
        assert onnx["b1_256_rel_rms"] < 1e-4 and onnx["b4_256_rel_rms"] < 1e-4 and onnx["b3_128_rel_rms"] < 1e-4, "ONNX parity failed"

        guide_net, guide_ane, guide_onnx, guide_ml, guide_oname = None, None, None, None, None
        if guide_ckpt is not None and Path(guide_ckpt).is_file():
            guide_net, _ = N.load_g2_from_ckpt(guide_ckpt, "cpu")
            guide_ane = export_coreml_ane_dynamic(guide_net, hw=hw, out_dir=out_dir, stem=f"{stem}_guide_dyn_ane", quant=quant)
            guide_onnx = export_onnx(guide_net, out_dir / f"{stem}_guide.onnx")
            assert guide_ane["off_ane"] == 0, f"Guide dynamic ops fell off ANE: {guide_ane['off_ane_details']}"
            assert guide_ane["finite"] and guide_ane["fp16_rel_rms"] < 0.05, f"Guide dynamic FP16 parity failed: {guide_ane}"
            guide_ml = ct.models.CompiledMLModel(str(out_dir / f"{stem}_guide_dyn_ane.mlmodelc"), compute_units=ct.ComputeUnit.CPU_AND_NE)
            guide_oname = guide_ane["output"]

        chained_parity = {}
        if fixture_path is not None and fixture_path.is_file() and hw == 256:
            ml = ct.models.CompiledMLModel(str(out_dir / f"{stem}_dyn_ane.mlmodelc"), compute_units=ct.ComputeUnit.CPU_AND_NE)
            chained_parity = _real_earth_dynamic_g2_parity(
                net, ml, ane_dyn["output"], fixture_path, scale_meta=scale_meta,
                steps_list=(10, 20), guide_net=guide_net, guide_ml=guide_ml, guide_oname=guide_oname, guide=guide,
            )
            for sk, sites in chained_parity.items():
                for sname, srep in sites.items():
                    assert srep["finite"] and srep["y_rel_rms"] < 0.05 and srep["res_corr"] > 0.995, (
                        f"Real Earth dynamic {sk} ANE FP16 drift on {sname}: {srep}"
                    )

        rep = {
            "ckpt": str(ckpt_path), "guide_ckpt": (str(guide_ckpt) if guide_ckpt else None),
            "guide": float(guide), "ckpt_info": ck_info,
            "ane_dyn": ane_dyn, "onnx": onnx,
            "guide_ane_dyn": guide_ane, "guide_onnx": guide_onnx,
            "chained_real_earth_parity": chained_parity,
        }
        (out_dir / f"{stem}_export_report.json").write_text(json.dumps(rep, indent=1) + "\n")
        print(json.dumps(rep, indent=1), flush=True)
        return rep

    steps = int(meta.get("student_steps", 1))
    sigma_mid = float(meta.get("sigma_mid", N.SIGMA_MID_2STEP))

    ane_s1 = export_coreml_ane(net, hw=hw, out_dir=out_dir, stem=f"{stem}_s1_ane", sigma=N.SMAX,
                               unit_noise_input=True, quant=quant, fixture_path=fixture_path, scale_meta=scale_meta)
    ane_s2 = None
    if steps >= 2:
        ane_s2 = export_coreml_ane(net, hw=hw, out_dir=out_dir, stem=f"{stem}_s2_ane", sigma=sigma_mid,
                                   unit_noise_input=False, quant=quant, fixture_path=None)
        if fixture_path is not None and fixture_path.is_file() and hw == 256:
            import coremltools as ct
            net.set_ane_mode(True)
            try:
                mod1 = BakedG2Step(net.eval(), sigma=N.SMAX, unit_noise_input=True).eval()
                mod2 = BakedG2Step(net.eval(), sigma=sigma_mid, unit_noise_input=False).eval()
                ml1 = ct.models.CompiledMLModel(str(out_dir / f"{stem}_s1_ane.mlmodelc"), compute_units=ct.ComputeUnit.CPU_AND_NE)
                ml2 = ct.models.CompiledMLModel(str(out_dir / f"{stem}_s2_ane.mlmodelc"), compute_units=ct.ComputeUnit.CPU_AND_NE)
                ane_s2["real_earth_fp16"] = _real_earth_parity_check(
                    mod2, ml2, ane_s2["output"], fixture_path, scale_meta=scale_meta,
                    step1_mod=mod1, step1_ml=ml1, step1_oname=ane_s1["output"], sigma_mid=sigma_mid,
                )
            finally:
                net.set_ane_mode(False)
    onnx = export_onnx(net, out_dir / f"{stem}.onnx")
    rep = {"ckpt": str(ckpt_path), "ckpt_info": ck_info, "ane_s1": ane_s1, "ane_s2": ane_s2, "onnx": onnx}
    (out_dir / f"{stem}_export_report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print("ANE_S1:", json.dumps(ane_s1), flush=True)
    if ane_s2 is not None:
        print("ANE_S2:", json.dumps(ane_s2), flush=True)
    print("ONNX:", json.dumps(onnx), flush=True)
    assert ane_s1["off_ane"] == 0, f"S1 ops fell off ANE: {ane_s1['off_ane_details']}"
    assert math.isfinite(ane_s1["fp16_rel_rms"]) and ane_s1["fp16_rel_rms"] < 0.05, f"S1 FP16 parity failed: {ane_s1}"
    if ane_s2 is not None:
        assert ane_s2["off_ane"] == 0, f"S2 ops fell off ANE: {ane_s2['off_ane_details']}"
        assert math.isfinite(ane_s2["fp16_rel_rms"]) and ane_s2["fp16_rel_rms"] < 0.05, f"S2 FP16 parity failed: {ane_s2}"
        for sname, srep in (ane_s2.get("real_earth_fp16") or {}).items():
            assert srep.get("finite", True) and srep["y_rel_rms"] < 0.05 and srep["elev_rms_m"] < 2.5 and srep.get("res_corr", 1.0) > 0.995, (
                f"Real Earth Step-2 ANE FP16 overflow on {sname}: {srep}"
            )
    assert onnx["b1_256_rel_rms"] < 1e-4 and onnx["b4_256_rel_rms"] < 1e-4 and onnx["b3_128_rel_rms"] < 1e-4, "ONNX parity failed"
    for sname, srep in (ane_s1.get("real_earth_fp16") or {}).items():
        assert srep.get("finite", True) and srep["y_rel_rms"] < 0.05 and srep["elev_rms_m"] < 2.5 and srep.get("res_corr", 1.0) > 0.995, (
            f"Real Earth ANE FP16 overflow on {sname}: {srep}"
        )
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--full-bench", action="store_true")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--fixture", default=str(G.REPO / "build/exam240_fixture.npz"))
    ap.add_argument("--out", default=str(G.REPO / "build/g2_export"))
    ap.add_argument("--stem", default="g2")
    ap.add_argument("--hw", type=int, default=G.WIN)
    ap.add_argument("--quant", choices=("none", "w8"), default="none")
    ap.add_argument("--dynamic-t", action="store_true", help="Export dynamic-sigma Core ML ANE denoiser for multi-step baking")
    ap.add_argument("--guide-ckpt", default="", help="Optional Autoguidance guide checkpoint for dynamic-t baking")
    ap.add_argument("--guide", type=float, default=1.0, help="Autoguidance weight for chained real-Earth parity verification")
    a = ap.parse_args()
    if a.selftest or a.full_bench:
        selftest(full=a.full_bench)
    elif a.ckpt:
        fix = Path(a.fixture) if a.fixture else None
        gck = Path(a.guide_ckpt) if a.guide_ckpt else None
        export_checkpoint(
            Path(a.ckpt), Path(a.out), stem=a.stem, hw=a.hw, quant=a.quant, fixture_path=fix,
            dynamic_t=a.dynamic_t, guide_ckpt=gck, guide=a.guide,
        )
