#!/usr/bin/env python3
"""Core ML (100% Apple Neural Engine) and dynamic ONNX exporter + real-Earth 960 m parity verifier for Stage G1 (v1 & v2, 1-step & 2-step)."""
from __future__ import annotations

import argparse
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import geometry as G  # noqa: E402
import g1_geometry as G1  # noqa: E402
import g1_net as N1  # noqa: E402
import g2_export as E2  # noqa: E402
import g2_net as N  # noqa: E402


def _real_earth_g1_parity(mod: E2.BakedG2Step, ml, oname: str, fixture_path: Path,
                          scale_meta: dict | None = None, v2_channels: bool = False,
                          step1_mod: E2.BakedG2Step | None = None, step1_ml=None,
                          step1_oname: str | None = None, sigma_mid: float | None = None) -> dict:
    fx = np.load(fixture_path, allow_pickle=False)
    win_list = json.loads(str(fx["meta_json"]))["windows"]
    meta = {w["name"]: w for w in win_list}
    picks = [n for n in ("alps_bernese", "co_grand_canyon", "alps_dolomites_w", "colorado_plateau_w") if n in meta][:2]
    if not picks:
        picks = [win_list[0]["name"], win_list[min(1, len(win_list) - 1)]["name"]]
    sm = {**G1.DEFAULT_SCALE_META, **(scale_meta or {})}
    out = {}
    for name in picks:
        w = meta[name]
        c7 = fx[f"w_{name}_c7680"]
        sea_c = fx[f"w_{name}_sea_c"]
        sk_f, sc_f, csp_f = N1.prepare_canvas_cond_g1(
            c7, sea_pad=sea_c, scale_meta=sm, sketch_s=0.0, keep_dr=1.0, v2_channels=v2_channels,
        )
        i0 = G1.PAD_MARGIN
        csp = csp_f[:, i0:i0 + 256, i0:i0 + 256]
        fi = G1.FAMILIES.index(G.norm_family(w["family"]))
        cv = G.build_cond_vec_np(fi, True, 0.0, False)[None].astype(np.float32)
        noise = G.world_noise(700 + fi, 0, 0, 256, 256, G1.OUT_CH)
        if step1_mod is not None and step1_ml is not None and step1_oname is not None and sigma_mid is not None:
            x1_np = np.concatenate([noise, csp], axis=0)[None].astype(np.float32)
            z2 = G.world_noise(700 + fi + 1000003, 0, 0, 256, 256, G1.OUT_CH)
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
        h_ref = G1.decode_target_np(ref, sk_f[i0:i0 + 256, i0:i0 + 256], sc_f[i0:i0 + 256, i0:i0 + 256], sm)
        h_got = G1.decode_target_np(got, sk_f[i0:i0 + 256, i0:i0 + 256], sc_f[i0:i0 + 256, i0:i0 + 256], sm)
        out[name] = {
            "finite": bool(np.isfinite(got).all()),
            "y_rel_rms": round(rel, 5),
            "elev_rms_m": round(float(np.sqrt(np.mean((h_got - h_ref) ** 2))), 3),
            "max_elev_diff_m": round(float(np.abs(h_got - h_ref).max()), 3),
        }
    return out


def export_g1(ckpt_path: Path | None, out_dir: Path, fixture_path: Path | None = None,
              g1_arch: str = "v2", student_steps: int | None = None, sigma_mid: float | None = None,
              skip_coreml: bool = False, skip_onnx: bool = False) -> dict:
    warnings.filterwarnings("ignore")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cpu")
    if ckpt_path is not None and Path(ckpt_path).is_file():
        net, info = N1.load_g1_from_ckpt(ckpt_path, dev)
        scale_meta = N1.extract_scale_meta(info["meta"])
        meta = info["meta"]
    else:
        meta = N1.default_g1_arch_meta(dry_run=False, g1_arch=g1_arch)
        net = N1.build_g1_net(meta).to(dev).eval()
        scale_meta = N1.extract_scale_meta(meta)

    steps_eff = int(student_steps if student_steps is not None else meta.get("student_steps", 1))
    s_mid_eff = float(sigma_mid if sigma_mid is not None else meta.get("sigma_mid", N.SIGMA_MID_2STEP))
    v2_ch = (int(meta.get("spatial_in", G1.SPATIAL_IN)) == G1.V2_SPATIAL_IN)
    rep = {
        "stage": "g1", "g1_arch": "v2" if v2_ch else "v1",
        "spatial_in": int(net.cin), "student_steps": steps_eff, "sigma_mid": s_mid_eff,
        "params_m": round(sum(p.numel() for p in net.parameters()) / 1e6, 2), "scale": scale_meta,
    }

    steps_cfg = [("s1", N.SMAX, True)] if steps_eff == 1 else [
        ("s2_step1", N.SMAX, True),
        ("s2_step2", s_mid_eff, False),
    ]

    step1_tag, step1_out = None, None
    for tag, sig, unit_z in steps_cfg:
        if not skip_coreml:
            cm = E2.export_coreml_ane(net, hw=G1.WIN, out_dir=out_dir, stem=f"g1_ane_{tag}", sigma=sig,
                                      unit_noise_input=unit_z, fixture_path=None, scale_meta=scale_meta)
            assert cm["off_ane"] == 0, f"G1 {tag} ops fell off ANE: {cm['off_ane_details']}"
            assert math.isfinite(cm["fp16_rel_rms"]) and cm["fp16_rel_rms"] < 0.05, (
                f"G1 {tag} Core ML FP16 parity failed: {cm['fp16_rel_rms']}"
            )
            if fixture_path is not None and Path(fixture_path).is_file():
                import coremltools as ct
                net.set_ane_mode(True)
                try:
                    mod = E2.BakedG2Step(net.eval(), sigma=sig, unit_noise_input=unit_z).eval()
                    ml = ct.models.CompiledMLModel(str(out_dir / f"g1_ane_{tag}.mlmodelc"), compute_units=ct.ComputeUnit.CPU_AND_NE)
                    if unit_z:
                        cm["real_earth_parity"] = _real_earth_g1_parity(mod, ml, cm["output"], Path(fixture_path), scale_meta, v2_channels=v2_ch)
                    elif step1_tag is not None and step1_out is not None:
                        mod1 = E2.BakedG2Step(net.eval(), sigma=N.SMAX, unit_noise_input=True).eval()
                        ml1 = ct.models.CompiledMLModel(str(out_dir / f"g1_ane_{step1_tag}.mlmodelc"), compute_units=ct.ComputeUnit.CPU_AND_NE)
                        cm["real_earth_parity"] = _real_earth_g1_parity(
                            mod, ml, cm["output"], Path(fixture_path), scale_meta, v2_channels=v2_ch,
                            step1_mod=mod1, step1_ml=ml1, step1_oname=step1_out, sigma_mid=s_mid_eff,
                        )
                finally:
                    net.set_ane_mode(False)
                for sname, srep in (cm.get("real_earth_parity") or {}).items():
                    assert srep.get("finite", True) and math.isfinite(srep["y_rel_rms"]) and srep["y_rel_rms"] < 0.05, (
                        f"G1 {tag} real-earth ANE FP16 drift on {sname}: {srep}"
                    )
            if unit_z:
                step1_tag, step1_out = tag, cm["output"]
            rep[f"coreml_{tag}"] = cm
        if not skip_onnx and unit_z:
            onnx_rep = E2.export_onnx(net, out_dir / f"g1_s{steps_eff}.onnx")
            assert onnx_rep["b1_256_rel_rms"] < 1e-3 and onnx_rep["b4_256_rel_rms"] < 1e-3 and onnx_rep["b3_128_rel_rms"] < 1e-3, (
                f"G1 ONNX parity failed: {onnx_rep}"
            )
            rep[f"onnx_s{steps_eff}"] = onnx_rep

    (out_dir / "g1_export_report.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2), flush=True)
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--g1-arch", choices=("v1", "v2"), default="v2")
    ap.add_argument("--student-steps", type=int, choices=(1, 2), default=None)
    ap.add_argument("--sigma-mid", type=float, default=None)
    ap.add_argument("--out", default="build/g1_export")
    ap.add_argument("--fixture", default="")
    ap.add_argument("--skip-coreml", action="store_true")
    ap.add_argument("--skip-onnx", action="store_true")
    a = ap.parse_args()
    export_g1(
        Path(a.ckpt) if a.ckpt else None, Path(a.out), Path(a.fixture) if a.fixture else None,
        g1_arch=a.g1_arch, student_steps=a.student_steps, sigma_mid=a.sigma_mid,
        skip_coreml=a.skip_coreml, skip_onnx=a.skip_onnx,
    )


if __name__ == "__main__":
    main()
