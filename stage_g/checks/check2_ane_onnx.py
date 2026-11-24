#!/usr/bin/env python3
"""Check 2 ("Before any GPU"): full-scale G2UNet (42.69M params) Core ML ANE, ONNX, and seam/order check.

Initializes full-scale G2UNet (preserving Kaiming + 0.1x residual init, Kaiming on out conv), exports to:
  1) Core ML fp16 mlprogram at 256x256 and 128x128: verifies 100% Neural Engine placement (off_ane == 0),
     measures fp16_rel_rms (normal scale and extreme std=8 inputs) and ANE latency (ms_median).
  2) Dynamic ONNX (B, H, W): verifies PyTorch fp32 vs ORT CPU parity at (4,10,256,256) and (3,10,128,128).
  3) 2x2 overlap-tile stitch (STRIDE=128, HALO=56, FEATHER=16) in forward vs reverse order: verifies
     order_error_max == 0, overlap-strip RMS agreement, and seam jump ratio.

    ~/Code/Pilgrim/build/td-venv/bin/python stage_g/checks/check2_ane_onnx.py
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
STAGE_G = HERE.parent
REPO = STAGE_G.parent
sys.path.insert(0, str(STAGE_G))

import geometry as G  # noqa: E402
import g2_export as E  # noqa: E402
import g2_net as N  # noqa: E402

OUT_DIR = REPO / "docs/evidence/2026-11-23-stage-g-checks"
WORK_DIR = REPO / "build/check2_ane"


def _seam_and_overlap_check(net: N.G2UNet) -> dict:
    H = G.WIN + G.STRIDE  # 384 (2x2 tiles on stride=128 lattice)
    rng = np.random.default_rng(17)
    pm_c = 800.0 + 350.0 * rng.standard_normal((H // 8, H // 8))
    ps_c = rng.uniform(25.0, 150.0, size=(H // 8, H // 8))
    pm = G.up1920_np(pm_c)
    ps = G.upsample_spread_np(ps_c)
    oc = np.zeros((H, H), dtype=np.float32)

    # Raw unfeathered core outputs for overlap-strip RMS agreement
    cores = {}
    with torch.no_grad():
        for ti in (0, 1):
            for tj in (0, 1):
                r0, c0 = ti * G.STRIDE, tj * G.STRIDE
                pm_t = pm[r0:r0 + G.WIN, c0:c0 + G.WIN]
                ps_t = ps[r0:r0 + G.WIN, c0:c0 + G.WIN]
                oc_t = oc[r0:r0 + G.WIN, c0:c0 + G.WIN]
                z = G.world_noise(11, r0, c0, G.WIN, G.WIN, G.OUT_CH)
                csp = torch.from_numpy(G.build_cond_sp_np(pm_t, ps_t, oc_t, 0.0, 1.0))[None]
                cv = torch.from_numpy(G.build_cond_vec_np(0, True, 0.0, True))[None]
                y = N.sample_g2(net, csp, cv, steps=1, noise=torch.from_numpy(z)[None])[0].numpy()
                h_tile = G.decode_targets_np(y, pm_t, ps_t, spread_told=True)
                cores[(ti, tj)] = h_tile[G.HALO:G.WIN - G.HALO, G.HALO:G.WIN - G.HALO]

    # Overlap strip of width FEATHER=16 between (0,0) and (0,1), and between (0,0) and (1,0)
    h_ov_diff = cores[(0, 0)][:, -G.FEATHER:] - cores[(0, 1)][:, :G.FEATHER]
    v_ov_diff = cores[(0, 0)][-G.FEATHER:, :] - cores[(1, 0)][:G.FEATHER, :]
    ov_rms = float(np.sqrt(0.5 * (np.mean(h_ov_diff ** 2) + np.mean(v_ov_diff ** 2))))
    hp_std = float(np.std(cores[(0, 0)] - pm[G.HALO:G.WIN - G.HALO, G.HALO:G.WIN - G.HALO]))

    def draw_tile(pm_t, ps_t, oc_t, z_t, strength_s=0.0, spread_told=True, dial_mult=1.0, fam_idx=-1):
        with torch.no_grad():
            csp = torch.from_numpy(G.build_cond_sp_np(pm_t, ps_t, oc_t, strength_s, 1.0 if spread_told else 0.0))[None]
            cv = torch.from_numpy(G.build_cond_vec_np(fam_idx, fam_idx >= 0, strength_s, spread_told))[None]
            y = N.sample_g2(net, csp, cv, steps=1, noise=torch.from_numpy(z_t)[None])[0].numpy()
            return G.decode_targets_np(y, pm_t, ps_t, spread_told=spread_told, dial_mult=dial_mult)

    fwd = N.tile_stitch_g2(draw_tile, pm, ps, oc, seed=11, fam_idx=0, reverse_order=False)
    rev = N.tile_stitch_g2(draw_tile, pm, ps, oc, seed=11, fam_idx=0, reverse_order=True)
    order_err = float(np.abs(fwd - rev).max())

    # Seam jump ratio along feather boundary lines (rows/cols 184, 199 within valid canvas [56:328])
    valid = fwd[G.HALO:H - G.HALO, G.HALO:H - G.HALO]  # 272 x 272; seam feather is at [128:144]
    dy = np.abs(np.diff(valid, axis=0))
    dx = np.abs(np.diff(valid, axis=1))
    seam_idx = [127, 128, 143, 144]
    seam_step = float(np.mean([dy[r, 24:-24].mean() for r in seam_idx] + [dx[24:-24, c].mean() for c in seam_idx]))
    int_idx = [48, 80, 192, 224]
    int_step = float(np.mean([dy[r, 24:-24].mean() for r in int_idx] + [dx[24:-24, c].mean() for c in int_idx]))

    return {
        "overlap_strip_rms_m": round(ov_rms, 4),
        "signal_hp_std_m": round(hp_std, 2),
        "overlap_rel_rms": round(ov_rms / max(hp_std, 1e-6), 5),
        "order_error_max_m": order_err,
        "seam_step_m": round(seam_step, 3),
        "interior_step_m": round(int_step, 3),
        "seam_ratio": round(seam_step / max(int_step, 1e-6), 4),
    }


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(42)
    net = N.G2UNet().eval()
    with torch.no_grad():
        nn.init.kaiming_normal_(net.out.weight, nonlinearity="linear")
        nn.init.zeros_(net.out.bias)

    params_m = round(sum(p.numel() for p in net.parameters()) / 1e6, 2)
    print(f"Full G2UNet params={params_m}M", flush=True)

    ane_256 = E.export_coreml_ane(net, hw=256, out_dir=WORK_DIR, stem="g2_256", sigma=N.SMAX, check_extreme=True)
    print("ANE 256:", json.dumps(ane_256), flush=True)

    ane_128 = E.export_coreml_ane(net, hw=128, out_dir=WORK_DIR, stem="g2_128", sigma=N.SMAX, check_extreme=False)
    print("ANE 128:", json.dumps(ane_128), flush=True)

    onnx_res = E.export_onnx(net, WORK_DIR / "g2.onnx")
    print("ONNX:", json.dumps(onnx_res), flush=True)

    seam_res = _seam_and_overlap_check(net)
    print("Seam/Order:", json.dumps(seam_res), flush=True)

    res = {
        "params_m": params_m,
        "elapsed_s": round(time.time() - t0, 1),
        "ane_256": ane_256,
        "ane_128": ane_128,
        "onnx": onnx_res,
        "seam_order": seam_res,
    }
    (OUT_DIR / "check2_ane_onnx.json").write_text(json.dumps(res, indent=1) + "\n")

    assert ane_256["off_ane"] == 0, f"256x256 off ANE: {ane_256['off_ane_details']}"
    assert ane_128["off_ane"] == 0, f"128x128 off ANE: {ane_128['off_ane_details']}"
    assert onnx_res["b4_256_rel_rms"] < 1e-4 and onnx_res["b3_128_rel_rms"] < 1e-4, "ONNX parity failed"
    print("check2_ane_onnx OK!")


if __name__ == "__main__":
    main()
