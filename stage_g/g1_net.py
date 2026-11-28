#!/usr/bin/env python3
"""Stage G1 (7.68 km / buyer sketch -> 960 m) LevelG2UNet factory (v1 18M & v2 ~42M),
samplers, and fixed HALO=56 cropped order-free 1-step & 2-step overlap tiling."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import geometry as G  # noqa: E402
import g1_geometry as G1  # noqa: E402
import g2_net as N  # noqa: E402

SMIN, SMAX = N.SMIN, N.SMAX
SIGMA_MID_2STEP = N.SIGMA_MID_2STEP


def default_g1_arch_meta(dry_run: bool = False, scale_meta: dict | None = None, g1_arch: str = "v1") -> dict:
    sc = {**G1.DEFAULT_SCALE_META, **(scale_meta or {})}
    is_v2 = (str(g1_arch).lower() == "v2")
    base = {
        "stage": "g1",
        "g1_arch": "v2" if is_v2 else "v1",
        "arch": "level_v2",
        "recipe": "g1_v2_sharp_reg100km_breached" if is_v2 else "g1_lv30_mirror_1ch",
        "dx": G1.DX,
        "plan_dx": G1.PLAN_DX,
        "coarse_factor": G1.COARSE_FACTOR,
        "spatial_in": G1.V2_SPATIAL_IN if is_v2 else G1.SPATIAL_IN,
        "sp_slice": list(G1.V2_SP_SLICE if is_v2 else G1.SP_SLICE),
        "out_ch": G1.OUT_CH,
        "cond_dim": G1.COND_DIM,
        "hp_cells": G1.HP_CELLS,
        "band_cells": G1.BAND_CELLS,
        "s_floor": G1.S_FLOOR,
        "scale": sc,
    }
    if dry_run:
        return {**base, "ch": [16, 32, 64, 96, 128], "blocks": [2, 2, 2, 2, 2], "td": 64, "l3_attn": True}
    if is_v2:
        return {**base, "ch": list(G1.G1_V2_CH), "blocks": list(G1.G1_V2_BLOCKS), "td": G1.G1_V2_TD, "l3_attn": True}
    return {**base, "ch": list(G1.G1_CH), "blocks": list(G1.G1_BLOCKS), "td": G1.G1_TD, "l3_attn": True}


def build_g1_net(meta: dict | None = None) -> N.LevelG2UNet:
    g1_arch = (meta or {}).get("g1_arch", "v2" if int((meta or {}).get("spatial_in", G1.SPATIAL_IN)) == G1.V2_SPATIAL_IN else "v1")
    m = {**default_g1_arch_meta(g1_arch=g1_arch), **(meta or {})}
    return N.build_g2_net(m)


def extract_scale_meta(meta: dict | None) -> dict[str, float]:
    sc = (meta or {}).get("scale") if isinstance(meta, dict) else None
    if isinstance(sc, dict):
        return {**G1.DEFAULT_SCALE_META, **{k: float(v) for k, v in sc.items()}}
    return dict(G1.DEFAULT_SCALE_META)


def load_g1_from_ckpt(ckpt_path: Path | str, dev: torch.device) -> tuple[N.LevelG2UNet, dict]:
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = ck.get("meta") if isinstance(ck, dict) else None
    g1_arch = (meta or {}).get("g1_arch", "v2" if int((meta or {}).get("spatial_in", G1.SPATIAL_IN)) == G1.V2_SPATIAL_IN else "v1")
    meta = {**default_g1_arch_meta(g1_arch=g1_arch), **(meta or {})}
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
    lake_pad: np.ndarray | None = None,
    keep_lake: float = 1.0,
    c7680_ctx: np.ndarray | None = None,
    v2_channels: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build mirror-safe (sk_pad, sc_eff_pad, cond_sp_pad [8 or 12, H, W]) on padded 960 m canvas."""
    c_in = np.asarray(c7680_pad, dtype=np.float32)
    sk_pad = G1.up_plan_np(c_in).astype(np.float32)
    if sea_pad is not None:
        oc_pad = G1.upsample_mask_np(sea_pad, smooth_sigma=2.0).astype(np.float32)
        sea_c_arr = np.asarray(sea_pad, dtype=np.float32)
    else:
        oc_pad = np.zeros_like(sk_pad, dtype=np.float32)
        sea_c_arr = np.zeros_like(c_in, dtype=np.float32)
    sc_pad, hp_pad = G1.compute_scale_np(sk_pad, scale_meta=scale_meta, sketch_s=sketch_s, c7680=c_in, sea_c=sea_c_arr, ocean_mask=oc_pad)

    if c7680_ctx is not None:
        ctx_c = np.asarray(c7680_ctx, dtype=np.float32)
    elif v2_channels:
        # Reflect-pad c_in by CTX_PAD (28 cells) for seamless 96x96 breached D8 & 100 km context on arbitrary canvases!
        p = G1.CTX_PAD
        ctx_c = np.pad(c_in, ((p, p), (p, p)), mode="reflect")
    else:
        ctx_c = c_in

    if drain_coarse is not None:
        dr_c = np.asarray(drain_coarse, dtype=np.float32)
    elif float(keep_dr) > 0.0:
        if v2_channels:
            dr_c = G1.log_area7680_breached(ctx_c, crop_sz=c_in.shape[0])
        else:
            dr_c = G1.log_area7680(c_in)
    else:
        dr_c = np.zeros_like(c_in, dtype=np.float32)
    dr_pad = G1.upsample_bilinear_np(dr_c).astype(np.float32)

    lk_960, re_960, rr_960 = None, None, None
    if v2_channels:
        if lake_pad is not None:
            lk_arr = np.asarray(lake_pad, dtype=np.float32)
            lk_960 = lk_arr if lk_arr.shape == sk_pad.shape else G1.upsample_bilinear_np(lk_arr).astype(np.float32)
        re_c, rr_c = G1.compute_regional_context_100km_np(ctx_c, crop_sz=c_in.shape[0])
        re_960 = G1.upsample_bilinear_np(re_c).astype(np.float32)
        rr_960 = G1.upsample_bilinear_np(rr_c).astype(np.float32)

    # Match g1_pack.py bit-for-bit: always drop plan_hp when sketch_s >= 0.45 so rough buyer Voronoi/contour edges never copy through!
    keep_hp_eff = 0.0 if float(sketch_s) >= 0.45 else float(keep_hp)
    csp_pad = G1.build_cond_sp_np(
        sk_pad, hp_pad, sc_pad, dr_pad, oc_pad,
        sketch_s=sketch_s, amount_map=amount_map_pad,
        keep_hp=keep_hp_eff, keep_dr=keep_dr, keep_amap=keep_amap,
        lake_mask=lk_960, keep_lake=keep_lake if lk_960 is not None else 0.0,
        reg_elev=re_960, reg_relf=rr_960, v2_channels=v2_channels,
    )
    return sk_pad.astype(np.float32), sc_pad.astype(np.float32), csp_pad


def _cropped_tile_weights(r0: int, c0: int, H_out: int, W_out: int) -> tuple[slice, slice, np.ndarray]:
    """Fixed HALO=56 cropped weight mask: discards interior 56 px halos with FEATHER=16 linear ramp,
    while keeping outer canvas-border pixels flush with [0, H_out] x [0, W_out]. Order-free exact sum!"""
    W = G1.WIN
    H = G1.HALO
    F = G1.FEATHER
    r_lo = 0 if r0 == 0 else H
    r_hi = W if (r0 + W) >= H_out else (W - H)
    c_lo = 0 if c0 == 0 else H
    c_hi = W if (c0 + W) >= W_out else (W - H)

    wy = np.ones(r_hi - r_lo, dtype=np.float64)
    wx = np.ones(c_hi - c_lo, dtype=np.float64)
    ramp = (np.arange(F, dtype=np.float64) + 0.5) / F
    if r0 > 0:
        wy[:F] = ramp
    if (r0 + W) < H_out:
        wy[-F:] = ramp[::-1]
    if c0 > 0:
        wx[:F] = ramp
    if (c0 + W) < W_out:
        wx[-F:] = ramp[::-1]
    return slice(r_lo, r_hi), slice(c_lo, c_hi), wy[:, None] * wx[None, :]


@torch.no_grad()
def synthesize_g1_tiled(
    net: nn.Module,
    c7680_pad: np.ndarray,
    dev: torch.device,
    *,
    sea_pad: np.ndarray | None = None,
    lake_pad: np.ndarray | None = None,
    keep_lake: float = 1.0,
    c7680_ctx: np.ndarray | None = None,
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
    sigma_mid: float = SIGMA_MID_2STEP,
    guide: float = 1.0,
    guide_net: nn.Module | None = None,
    apg_eta: float = 1.0,
    amp: bool = True,
    pad_margin: int = G1.PAD_MARGIN,
    tile_order: list[tuple[int, int]] | None = None,
) -> np.ndarray:
    """Synthesize a 960 m DEM via fixed HALO=56 cropped order-free overlap tiling (1-step, 2-step, or ODE)."""
    v2_channels = int(getattr(net, "cin", G1.SPATIAL_IN)) == G1.V2_SPATIAL_IN
    sk_pad, sc_pad, csp_pad = prepare_canvas_cond_g1(
        c7680_pad, sea_pad=sea_pad, scale_meta=scale_meta, sketch_s=sketch_s,
        amount_map_pad=amount_map_pad, keep_hp=keep_hp, keep_dr=keep_dr, keep_amap=keep_amap,
        lake_pad=lake_pad, keep_lake=keep_lake, c7680_ctx=c7680_ctx, v2_channels=v2_channels,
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
        if steps == 2 and guide == 1.0 and guide_net is None:
            sig1 = torch.full((1,), SMAX, device=dev, dtype=torch.float32)
            sig2 = torch.full((1,), float(sigma_mid), device=dev, dtype=torch.float32)
            z2_t = torch.from_numpy(G.world_noise(seed + 1000003, 0, 0, G1.WIN, G1.WIN, G1.OUT_CH))[None].to(dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type in ("cuda", "cpu")):
                x0_1 = N.denoise_g2(net, z_t * SMAX, sig1, csp_t, cv_t).float()
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and float(sigma_mid) >= 0.25 and dev.type in ("cuda", "cpu")):
                y = N.denoise_g2(net, x0_1 + float(sigma_mid) * z2_t, sig2, csp_t, cv_t).float()
        else:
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

    # True 2-step order-free half-stride lattice fusion when steps==2 (no guide)
    if steps == 2 and guide == 1.0 and guide_net is None:
        sig1 = torch.full((1,), SMAX, device=dev, dtype=torch.float32)
        sig2 = torch.full((1,), float(sigma_mid), device=dev, dtype=torch.float32)
        w_full = N._feather_weights_2d(G1.WIN, G1.FEATHER * 2)
        acc1 = np.zeros((G1.OUT_CH, H_out, W_out), dtype=np.float64)
        den1 = np.zeros((H_out, W_out), dtype=np.float64)
        for r0, c0 in coords:
            pr0, pc0 = r0 + pad_margin, c0 + pad_margin
            csp_t = torch.from_numpy(csp_pad[:, pr0:pr0 + G1.WIN, pc0:pc0 + G1.WIN])[None].to(dev)
            z1 = torch.from_numpy(G.world_noise(seed, r0, c0, G1.WIN, G1.WIN, G1.OUT_CH))[None].to(dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and dev.type in ("cuda", "cpu")):
                x0_1 = N.denoise_g2(net, z1 * SMAX, sig1, csp_t, cv_t).float()[0].cpu().numpy()
            acc1[:, r0:r0 + G1.WIN, c0:c0 + G1.WIN] += x0_1.astype(np.float64) * w_full[None]
            den1[r0:r0 + G1.WIN, c0:c0 + G1.WIN] += w_full
        x0_canvas = (acc1 / np.maximum(den1[None], 1e-8)).astype(np.float32)

        num = np.zeros((H_out, W_out), dtype=np.float64)
        den = np.zeros((H_out, W_out), dtype=np.float64)
        for r0, c0 in coords:
            pr0, pc0 = r0 + pad_margin, c0 + pad_margin
            csp_t = torch.from_numpy(csp_pad[:, pr0:pr0 + G1.WIN, pc0:pc0 + G1.WIN])[None].to(dev)
            z2 = G.world_noise(seed + 1000003, r0, c0, G1.WIN, G1.WIN, G1.OUT_CH)
            x_mid = torch.from_numpy(x0_canvas[:, r0:r0 + G1.WIN, c0:c0 + G1.WIN] + float(sigma_mid) * z2)[None].to(dev)
            with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=amp and float(sigma_mid) >= 0.25 and dev.type in ("cuda", "cpu")):
                y = N.denoise_g2(net, x_mid, sig2, csp_t, cv_t).float()[0].cpu().numpy()
            h_tile = G1.decode_target_np(
                y, sk_pad[pr0:pr0 + G1.WIN, pc0:pc0 + G1.WIN], sc_pad[pr0:pr0 + G1.WIN, pc0:pc0 + G1.WIN], scale_meta
            )
            sr, sc, wt = _cropped_tile_weights(r0, c0, H_out, W_out)
            num[r0 + sr.start:r0 + sr.stop, c0 + sc.start:c0 + sc.stop] += h_tile[sr, sc] * wt
            den[r0 + sr.start:r0 + sr.stop, c0 + sc.start:c0 + sc.stop] += wt
        out = np.zeros((H_out, W_out), dtype=np.float64)
        valid = den > 1e-8
        out[valid] = num[valid] / den[valid]
        return out.astype(np.float32)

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
        sr, sc, wt = _cropped_tile_weights(r0, c0, H_out, W_out)
        num[r0 + sr.start:r0 + sr.stop, c0 + sc.start:c0 + sc.stop] += h_tile[sr, sc] * wt
        den[r0 + sr.start:r0 + sr.stop, c0 + sc.start:c0 + sc.stop] += wt

    valid = den > 1e-8
    out = np.zeros((H_out, W_out), dtype=np.float64)
    out[valid] = num[valid] / den[valid]
    return out.astype(np.float32)


def selftest():
    dev = torch.device("cpu")
    for arch in ("v1", "v2"):
        meta = default_g1_arch_meta(dry_run=False, g1_arch=arch)
        net = build_g1_net(meta).to(dev).eval()
        n_p = sum(p.numel() for p in net.parameters()) / 1e6
        cin = meta["spatial_in"]
        x = torch.randn(1, cin, G1.WIN, G1.WIN)
        t = torch.zeros(1)
        cv = torch.zeros(1, G1.COND_DIM)
        with torch.no_grad():
            y_sdpa = net(x, t, cv)
            net.set_ane_mode(True)
            y_ane = net(x, t, cv)
            net.set_onnx_mode(True)
            y_onnx = net(x, t, cv)
            net.set_ane_mode(False)
            net.set_onnx_mode(False)
        d_ane = float((y_sdpa - y_ane).abs().max())
        d_onnx = float((y_sdpa - y_onnx).abs().max())
        assert y_sdpa.shape == (1, G1.OUT_CH, G1.WIN, G1.WIN) and d_ane < 1e-5 and d_onnx < 1e-5
        print(f"g1_net [{arch}] OK | params={n_p:.2f}M | ch={net.ch} td={net.td} sp_slice={net.sp_slice} | d_ane={d_ane:.1e} d_onnx={d_onnx:.1e}")

    # Verify HALO=56 cropped order invariance for both 1-step and 2-step on 384x384 canvas
    net_d = build_g1_net(default_g1_arch_meta(dry_run=True, g1_arch="v2")).to(dev).eval()
    rng = np.random.default_rng(7)
    c_pad = rng.normal(900.0, 300.0, size=(56, 56)).astype(np.float32)
    coords_rev = [(128, 128), (128, 0), (0, 128), (0, 0)]
    for st in (1, 2):
        f1 = synthesize_g1_tiled(net_d, c_pad, dev, steps=st, seed=9, amp=False)
        f2 = synthesize_g1_tiled(net_d, c_pad, dev, steps=st, seed=9, amp=False, tile_order=coords_rev)
        err = float(np.abs(f1 - f2).max())
        assert f1.shape == (384, 384) and err < 1e-12, f"steps={st} order err={err}"
    print("g1_net HALO=56 cropped tiling (1-step & 2-step) order-invariance OK (<1e-12)!")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    if ap.parse_args().selftest:
        selftest()
