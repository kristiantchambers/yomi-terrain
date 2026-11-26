#!/usr/bin/env python3
"""Core ML (100% Apple Neural Engine) and dynamic ONNX exporter + real-Earth 960 m parity verifier for Stage G1."""
from __future__ import annotations

import argparse
import json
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


def _real_earth_g1_parity(mod: E2.BakedG2Step, ml, oname: str, fixture_path: Path, scale_meta: dict | None = None) -> dict:
    fx = np.load(fixture_path, allow_pickle=False)
    meta = {w["name"]: w for w in json.loads(str(fx["meta_json"]))["windows"]}
    sm = {**G1.DEFAULT_SCALE_META, **(scale_meta or {})}
    out = {}
    for name in ("alps_bernese", "co_grand_canyon"):
        w = meta[name]
        c7 = fx[f"w_{name}_c7680"]
        sea_c = fx[f"w_{name}_sea_c"]
        sk_f, sc_f, csp_f = N1.prepare_canvas_cond_g1(c7, sea_pad=sea_c, scale_meta=sm, sketch_s=0.0, keep_dr=1.0)
        i0 = G1.PAD_MARGIN
        csp = csp_f[:, i0:i0 + 256, i0:i0 + 256]
        fi = G1.FAMILIES.index(G.norm_family(w["family"]))
        cv = G.build_cond_vec_np(fi, True, 0.0, False)[None].astype(np.float32)
        noise = G.world_noise(700 + fi, 0, 0, 256, 256, G1.OUT_CH)
        x_np = np.concatenate([noise, csp], axis=0)[None].astype(np.float32)
        with torch.no_grad():
            ref = mod(torch.from_numpy(x_np), torch.from_numpy(cv)).numpy()[0]
        got = np.asarray(ml.predict({"x": x_np.astype(np.float16), "cond_vec": cv.astype(np.float16)})[oname], np.float32)[0]
        rel = float(np.sqrt(np.mean((got - ref) ** 2)) / max(np.sqrt(np.mean(ref ** 2)), 1e-6))
        h_ref = G1.decode_target_np(ref, sk_f[i0:i0 + 256, i0:i0 + 256], sc_f[i0:i0 + 256, i0:i0 + 256], sm)
        h_got = G1.decode_target_np(got, sk_f[i0:i0 + 256, i0:i0 + 256], sc_f[i0:i0 + 256, i0:i0 + 256], sm)
        out[name] = {
            "y_rel_rms": round(rel, 5),
            "elev_rms_m": round(float(np.sqrt(np.mean((h_got - h_ref) ** 2))), 3),
            "max_elev_diff_m": round(float(np.abs(h_got - h_ref).max()), 3),
        }
    return out


def export_g1(ckpt_path: Path | None, out_dir: Path, fixture_path: Path | None = None,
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
        meta = N1.default_g1_arch_meta(dry_run=False)
        net = N1.build_g1_net(meta).to(dev).eval()
        scale_meta = N1.extract_scale_meta(meta)

    rep = {"stage": "g1", "params_m": round(sum(p.numel() for p in net.parameters()) / 1e6, 2), "scale": scale_meta}
    if not skip_coreml:
        cm = E2.export_coreml_ane(net, hw=G1.WIN, out_dir=out_dir, stem="g1_ane_s1", sigma=N.SMAX,
                                  unit_noise_input=True, fixture_path=None, scale_meta=scale_meta)
        if fixture_path is not None and Path(fixture_path).is_file():
            import coremltools as ct
            net.set_ane_mode(True)
            mod = E2.BakedG2Step(net.eval(), sigma=N.SMAX, unit_noise_input=True).eval()
            ml = ct.models.MLModel(cm["path"], compute_units=ct.ComputeUnit.CPU_AND_NE)
            oname = ml.get_spec().description.output[0].name
            cm["real_earth_parity"] = _real_earth_g1_parity(mod, ml, oname, Path(fixture_path), scale_meta)
            net.set_ane_mode(False)
        rep["coreml_s1"] = cm
    if not skip_onnx:
        rep["onnx_s1"] = E2.export_onnx_dynamic(net, out_dir=out_dir, stem="g1_s1", sigma=N.SMAX, unit_noise_input=True)
    (out_dir / "g1_export_report.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2), flush=True)
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--out", default="build/g1_export")
    ap.add_argument("--fixture", default="")
    ap.add_argument("--skip-coreml", action="store_true")
    ap.add_argument("--skip-onnx", action="store_true")
    a = ap.parse_args()
    export_g1(Path(a.ckpt) if a.ckpt else None, Path(a.out), Path(a.fixture) if a.fixture else None,
              skip_coreml=a.skip_coreml, skip_onnx=a.skip_onnx)


if __name__ == "__main__":
    main()
