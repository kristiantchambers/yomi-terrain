#!/usr/bin/env python3
"""Stage G1 (7.68 km / buyer sketch -> 960 m) compact ~19M LevelG2UNet factory, samplers, and order-free tiling."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import geometry as G  # noqa: E402
import g1_geometry as G1  # noqa: E402
import g2_net as N  # noqa: E402

SMIN, SMAX = N.SMIN, N.SMAX
SIGMA_MID_2STEP = N.SIGMA_MID_2STEP


def default_g1_arch_meta(dry_run: bool = False, scale_meta: dict | None = None) -> dict:
    sc = {**G1.DEFAULT_SCALE_META, **(scale_meta or {})}
    base = {
        "stage": "g1",
        "arch": "level_v2",
        "recipe": "g1_lv30_mirror_1ch",
        "dx": G1.DX,
        "plan_dx": G1.PLAN_DX,
        "coarse_factor": G1.COARSE_FACTOR,
        "spatial_in": G1.SPATIAL_IN,
        "sp_slice": list(G1.SP_SLICE),
        "out_ch": G1.OUT_CH,
        "cond_dim": G1.COND_DIM,
        "hp_cells": G1.HP_CELLS,
        "band_cells": G1.BAND_CELLS,
        "s_floor": G1.S_FLOOR,
        "scale": sc,
    }
    if dry_run:
        return {**base, "ch": [16, 32, 64, 96, 128], "blocks": [2, 2, 2, 2, 2], "td": 64, "l3_attn": True}
    return {**base, "ch": list(G1.G1_CH), "blocks": list(G1.G1_BLOCKS), "td": G1.G1_TD, "l3_attn": True}


def build_g1_net(meta: dict | None = None) -> N.LevelG2UNet:
    m = {**default_g1_arch_meta(), **(meta or {})}
    return N.build_g2_net(m)


def extract_scale_meta(meta: dict | None) -> dict[str, float]:
    sc = (meta or {}).get("scale") if isinstance(meta, dict) else None
    if isinstance(sc, dict):
        return {**G1.DEFAULT_SCALE_META, **{k: float(v) for k, v in sc.items()}}
    return dict(G1.DEFAULT_SCALE_META)


def load_g1_from_ckpt(ckpt_path: Path | str, dev: torch.device) -> tuple[N.LevelG2UNet, dict]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = ck.get("meta") if isinstance(ck, dict) else None
    meta = {**default_g1_arch_meta(), **(meta or {})}
    net = build_g1_net(meta).to(dev)
    sd = None
    if isinstance(ck, dict):
        for key in ("student_ema", "ema", "ema05", "net", "student", "state_dict"):
            if key in ck and isinstance(ck[key], dict):
                sd = ck[key]
                break
        if sd is None and all(isinstance(v, torch.Tensor) for v in ck.values()):
            sd = ck
    if sd is None:
        raise KeyError(f"Could not find weights in {ckpt_path}")
    sd = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
    net.load_state_dict(sd, strict=True)
    net.eval()
    return net, {"meta": meta, "step": ck.get("step", ck.get("step_total", ck.get("g_step", -1)))}


def prepare_canvas_cond_g1(
    c7680_pad: np.ndarray,
    sea_pad: np.ndarray | None = None,
    scale_meta: dict | None = None,
    sketch_s: float = 0.0,
    amount_map_pad: np.ndarray | float = 0.0,
    keep_hp: float = 1.0,
    keep_dr: float = 1.0,
    keep_amap: float = 1.0,
    drain_coarse: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build mirror-safe (sk_pad, sc_eff_pad, cond_sp_pad [8, H, W]) on padded 960 m canvas."""
    c_in = np.asarray(c7680_pad, dtype=np.float32)
    sk_pad = G1.up_plan_np(c_in).astype(np.float32)
    sc_pad, hp_pad = G1.compute_scale_np(sk_pad, scale_meta=scale_meta, sketch_s=sketch_s)
    if drain_coarse is not None:
        dr_c = np.asarray(drain_coarse, dtype=np.float32)
    elif float(keep_dr) > 0.0:
        dr_c = G1.log_area7680(c_in)
    else:
        dr_c = np.zeros_like(c_in, dtype=np.float32)
    dr_pad = G1.upsample_bilinear_np(dr_c).astype(np.float32)
    if sea_pad is not None:
        oc_pad = G1.upsample_mask_np(sea_pad, smooth_sigma=2.0).astype(np.float32)
    else:
        oc_pad = np.zeros_like(sk_pad, dtype=np.float32)
    csp_pad = G1.build_cond_sp_np(
        sk_pad, hp_pad, sc_pad, dr_pad, oc_pad,
        sketch_s=sketch_s, amount_map=amount_map_pad,
        keep_hp=keep_hp, keep_dr=keep_dr, keep_amap=keep_amap,
    )
    return sk_pad.astype(np.float32), sc_pad.astype(np.float32), csp_pad


@torch.no_grad()
def synthesize_g1_tiled(
    net: nn.Module,
    c7680_pad: np.ndarray,
    dev: torch.device,
    *,
    sea_pad: np.ndarray | None = None,
    scale_meta: dict | None = None,
    family: str = "",
    family_keep: bool = True,
    amount: float = 0.0,
    amount_keep: bool = False,
    amount_map_pad: np.ndarray | float = 0.0,
    keep_amap: float = 0.0,
    sketch_s: float = 0.0,
    keep_hp: float = 1.0,
    keep_dr: float = 1.0,
    seed: int = 1001,
    steps: int = 1,
    guide: float = 1.0,
    guide_net: nn.Module | None = None,
    apg_eta: float = 1.0,
    amp: bool = True,
    pad_margin: int = G1.PAD_MARGIN,
    tile_order: list[tuple[int, int]] | None = None,
) -> np.ndarray:
    """Synthesize a 960 m DEM from padded 7.68 km plan via order-free overlap tiling."""
    sk_pad, sc_pad, csp_pad = prepare_canvas_cond_g1(
        c7680_pad, sea_pad=sea_pad, scale_meta=scale_meta, sketch_s=sketch_s,
        amount_map_pad=amount_map_pad, keep_hp=keep_hp, keep_dr=keep_dr, keep_amap=keep_amap,
    )
    H_pad, W_pad = sk_pad.shape
    H_out, W_out = H_pad - 2 * pad_margin, W_pad - 2 * pad_margin
    if H_out < G1.WIN or W_out < G1.WIN:
        raise ValueError(f"Output ({H_out},{W_out}) must be >= WIN={G1.WIN}")

    fam_idx = G1.FAMILIES.index(G.norm_family(family)) if G.norm_family(family) else -1
    cv_np = G.build_cond_vec_np(fam_idx=fam_idx, family_keep=family_keep, amount=amount, amount_keep=amount_keep)
    cv_t = torch.from_numpy(cv_np)[None].to(dev)

    if H_out == G1.WIN and W_out == G1.WIN:
        sl = slice(pad_margin, pad_margin + G1.WIN)
        csp_t = torch.from_numpy(csp_pad[:, sl, sl])[None].to(dev)
        z_t = torch.from_numpy(G.world_noise(seed, 0, 0, G1.WIN, G1.WIN, G1.OUT_CH))[None].to(dev)
        y = N.sample_g2(net, csp_t, cv_t, steps=steps, noise=z_t, guide=guide, guide_net=guide_net, apg_eta=apg_eta, amp=amp)
        return G1.decode_target_np(y[0].cpu().numpy(), sk_pad[sl, sl], sc_pad[sl, sl], scale_meta).astype(np.float32)

    ys = list(range(0, max(1, H_out - G1.WIN + 1), G1.STRIDE))
    if ys[-1] != H_out - G1.WIN:
        ys.append(H_out - G1.WIN)
    xs = list(range(0, max(1, W_out - G1.WIN + 1), G1.STRIDE))
    if xs[-1] != W_out - G1.WIN:
        xs.append(W_out - G1.WIN)
    coords = [(r, c) for r in ys for c in xs]
    if tile_order is not None:
        coords = list(tile_order)

    w_tile = N._raised_cosine_window(G1.WIN, G1.HALO, G1.FEATHER)
    num = np.zeros((H_out, W_out), dtype=np.float64)
    den = np.zeros((H_out, W_out), dtype=np.float64)

    for r0, c0 in coords:
        pr0, pc0 = r0 + pad_margin, c0 + pad_margin
        csp_t = torch.from_numpy(csp_pad[:, pr0:pr0 + G1.WIN, pc0:pc0 + G1.WIN])[None].to(dev)
        z_t = torch.from_numpy(G.world_noise(seed, r0, c0, G1.WIN, G1.WIN, G1.OUT_CH))[None].to(dev)
        y = N.sample_g2(net, csp_t, cv_t, steps=steps, noise=z_t, guide=guide, guide_net=guide_net, apg_eta=apg_eta, amp=amp)
        h_tile = G1.decode_target_np(
            y[0].cpu().numpy(),
            sk_pad[pr0:pr0 + G1.WIN, pc0:pc0 + G1.WIN],
            sc_pad[pr0:pr0 + G1.WIN, pc0:pc0 + G1.WIN],
            scale_meta,
        )
        num[r0:r0 + G1.WIN, c0:c0 + G1.WIN] += h_tile * w_tile
        den[r0:r0 + G1.WIN, c0:c0 + G1.WIN] += w_tile

    valid = den > 1e-8
    out = np.zeros((H_out, W_out), dtype=np.float64)
    out[valid] = num[valid] / den[valid]
    return out.astype(np.float32)


def selftest():
    dev = torch.device("cpu")
    net = build_g1_net(default_g1_arch_meta(dry_run=False)).to(dev).eval()
    n_p = sum(p.numel() for p in net.parameters()) / 1e6
    x = torch.randn(1, G1.SPATIAL_IN, G1.WIN, G1.WIN)
    t = torch.zeros(1)
    cv = torch.zeros(1, G1.COND_DIM)
    with torch.no_grad():
        y_sdpa = net(x, t, cv)
        net.set_ane_mode(True)
        y_ane = net(x, t, cv)
        net.set_onnx_mode(True)
        y_onnx = net(x, t, cv)
    d_ane = float((y_sdpa - y_ane).abs().max())
    d_onnx = float((y_sdpa - y_onnx).abs().max())
    assert y_sdpa.shape == (1, G1.OUT_CH, G1.WIN, G1.WIN) and d_ane < 1e-5 and d_onnx < 1e-5
    print(f"g1_net OK | params={n_p:.2f}M | ch={net.ch} td={net.td} sp_slice={net.sp_slice} | d_ane={d_ane:.1e} d_onnx={d_onnx:.1e}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    if ap.parse_args().selftest:
        selftest()
