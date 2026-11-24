#!/usr/bin/env python3
"""External black-box evaluation reference for Pilgrim's `fork240-models` + `skeleton-head-d8`.

Reads ONLY Pilgrim's compiled MLX graphs and safetensors from `~/Code/Pilgrim/build/tdrt/`
(for `<= 60 deg` held-out exam comparison only; zero Terrain Diffusion code or weights in yomi-terrain).

Matches `runtime/tdrt/src/runtime.cpp` (`latent_cond`, `latent_batch`, `skeleton_many`):
  - Two consistency steps at stride 32 (7.68 km) over 64x64 latent tiles (15.36 km), blended
    with linear tent window (1 - 0.999 * |d|/mid).
  - Decodes the blended 240 m latent stage directly through `skeleton-head-d8` (margin=8) into metres.

    ~/Code/Pilgrim/build/td-venv/bin/python stage_g/fork240_ref.py --sanity
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import mlx.core as mx
import numpy as np
import rasterio
from rasterio.warp import transform as rio_transform

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import geometry as G  # noqa: E402

PILGRIM = G.PILGRIM_REPO
FORK_DIR = PILGRIM / "build/tdrt/fork240-models"
SKEL_DIR = PILGRIM / "build/tdrt/skeleton-head"
CLIM_DIR = PILGRIM / "build/climate"

SD = 0.5
T_INIT = math.atan(80.0 / SD)
T_INTER = math.atan(0.35 / SD)
LF_MEAN, LF_STD = -31.4, 38.6
COND_MEAN = np.array([14.99, 11.65, 15.87, 619.26, 833.12, 69.40, 0.66], dtype=np.float64)
COND_STD = np.array([21.72, 21.78, 10.40, 452.29, 738.09, 34.59, 0.47], dtype=np.float64)


def _ssqrt(h: np.ndarray) -> np.ndarray:
    return np.sign(h) * np.sqrt(np.abs(h))


def _tent_2d(s: int = 64) -> np.ndarray:
    mid = (s - 1) / 2.0
    k = 1.0 - 1e-3
    w1 = 1.0 - k * np.clip(np.abs(np.arange(s, dtype=np.float64) - mid) / mid, 0.0, 1.0)
    return (w1[:, None] * w1[None, :]).astype(np.float64)


def _gelu(v: mx.array) -> mx.array:
    return v * (mx.erf(v * 0.7071067811865475) + 1.0) * 0.5


class Fork240Reference:
    """External black-box runner for Pilgrim's compiled fork240 MLX graph + skeleton-head-d8."""

    def __init__(self, fork_dir: Path = FORK_DIR, skel_dir: Path = SKEL_DIR, clim_dir: Path = CLIM_DIR):
        man = json.loads((fork_dir / "manifest.json").read_text())["models"]["base_model"]
        self.base_fn = mx.import_function(str(fork_dir / man["mlxfn"]))
        w_base = mx.load(str(fork_dir / man["safetensors"]))
        self.base_w = [w_base[f"w{i}"] for i in range(man["weights"])]

        fj = json.loads((fork_dir / "fork.json").read_text())
        self.classes = list(fj["classes"])
        self.null_cls = int(fj.get("null", len(self.classes)))
        self.n_labels = len(self.classes) + 1
        self.batches = list(man["batches"])

        sk_arrs, sk_meta = mx.load(str(skel_dir / "skeleton_head.safetensors"), return_metadata=True)
        self.sk_margin = int(sk_meta.get("margin", 8))
        self.sk_mu = sk_arrs["mu"]
        self.sk_sd = sk_arrs["sd"]
        self.sk_w_in = sk_arrs["inp.weight"]
        self.sk_b_in = sk_arrs["inp.bias"]
        self.sk_w_out = sk_arrs["out.weight"]
        self.sk_b_out = sk_arrs["out.bias"]
        self.sk_mid = []
        k = 0
        while f"mid.{k}.weight" in sk_arrs:
            self.sk_mid.append((sk_arrs[f"mid.{k}.weight"], sk_arrs[f"mid.{k}.bias"]))
            k += 1

        # Preload WorldClim 10' grids into RAM (2160 x 1080 each, ~35 MB total)
        self.clim = []
        for b in (1, 4, 12, 15):
            with rasterio.open(clim_dir / f"wc2.1_10m_bio_{b}.tif") as src:
                arr = src.read(1).astype(np.float64)
                if src.nodata is not None:
                    arr = np.where(arr == src.nodata, np.nan, arr)
                arr = np.where(arr < -1e20, np.nan, arr)
                self.clim.append((arr, src.transform))

    def _worldclim_at(self, lats: np.ndarray, lons: np.ndarray) -> np.ndarray:
        """Read (N, 4) WorldClim bio [1, 4, 12, 15] at lat/lon arrays."""
        out = np.full((len(lats), 4), np.nan, dtype=np.float64)
        for idx, (arr, tr) in enumerate(self.clim):
            cols = np.clip(np.floor((lons - tr.c) / tr.a).astype(int), 0, arr.shape[1] - 1)
            rows = np.clip(np.floor((lats - tr.f) / tr.e).astype(int), 0, arr.shape[0] - 1)
            out[:, idx] = arr[rows, cols]
        return out

    def _latent_cond(self, cells_4x4: np.ndarray, seed: int, wi: int, wj: int, fam_idx: int) -> np.ndarray:
        """Build 75-dim fork240 cond_0 vector matching runtime.cpp lines 3649-3696 & 3751-3778."""
        c = np.zeros((7, 16), dtype=np.float64)
        c[:6] = cells_4x4.T
        c[6] = 1.0
        c = (c - COND_MEAN[:, None]) / COND_STD[:, None]
        clim = c[2:6][:, [5, 6, 9, 10]].mean(axis=1)
        if not np.isfinite(clim).all():
            rng = np.random.default_rng(seed + 9999 + wi * 65536 + wj)
            for k in range(4):
                if not np.isfinite(clim[k]):
                    clim[k] = float(rng.standard_normal())
        c = np.where(np.isfinite(c), c, COND_MEAN[0])

        wv = 1.0 / 6.0
        C = math.sqrt(58.0 / (6.0 * wv * wv))
        sc = lambda n: C / math.sqrt(n) * wv
        noise_lvl = (0.0 - 0.5) * math.sqrt(12.0)
        base58 = np.concatenate([
            c[0] * sc(16), c[1] * sc(16), clim * sc(4), c[6] * sc(16),
            np.zeros(5, dtype=np.float64), [noise_lvl * sc(1)],
        ])
        lab = np.zeros(self.n_labels, dtype=np.float64)
        lab[fam_idx if 0 <= fam_idx < len(self.classes) else self.null_cls] = 1.0
        return np.concatenate([base58, lab]).astype(np.float32)

    def _map_family(self, fam: str | None) -> int:
        if not fam:
            return self.null_cls
        s = fam.strip().lower().replace("_", " ")
        alias = {"start valley": "ordinary", "shale hills": "ordinary", "limestone downs": "ordinary", "plains": "ordinary"}
        s = alias.get(s, s)
        return self.classes.index(s) if s in self.classes else self.null_cls

    def _run_base_batch(self, x_nhwc: np.ndarray, t: float, cond_v: np.ndarray,
                        fam_idx: int, fork_cfg: float = 2.0) -> np.ndarray:
        n = len(x_nhwc)
        B = next((b for b in self.batches if b >= n), self.batches[-1])
        if n < B:
            pad_x = np.repeat(x_nhwc[:1], B - n, axis=0)
            pad_c = np.repeat(cond_v[:1], B - n, axis=0)
            x_in = np.concatenate([x_nhwc, pad_x], axis=0)
            c_in = np.concatenate([cond_v, pad_c], axis=0)
        else:
            x_in, c_in = x_nhwc, cond_v

        mx_x = mx.array(x_in.astype(np.float32))
        mx_t = mx.full((B,), float(t), mx.float32)
        mx_c = mx.array(c_in.astype(np.float32))
        out = self.base_fn(*self.base_w, mx_x, mx_t, mx_c)[0]

        if fam_idx != self.null_cls:
            c_unc = c_in.copy()
            c_unc[:, 58:] = 0.0
            c_unc[:, 58 + self.null_cls] = 1.0
            unc = self.base_fn(*self.base_w, mx_x, mx_t, mx.array(c_unc.astype(np.float32)))[0]
            if fork_cfg != 1.0:
                out = unc + fork_cfg * (out - unc)
            # fork_hold: keep channel 4 mean equal to unconditional draw (runtime.cpp lines 3844-3850)
            diff = mx.mean(unc[..., 4:5] - out[..., 4:5], axis=(1, 2), keepdims=True)
            out = mx.concatenate([out[..., :4], out[..., 4:5] + diff], axis=-1)

        mx.eval(out)
        return np.array(out[:n], dtype=np.float32)

    def draw_256(self, h448: np.ndarray, center_lat: float, center_lon: float,
                 family: str | None = None, seed: int = 11, fork_cfg: float = 2.0) -> np.ndarray:
        """Draw a 256x256 @ 240 m window aligned to the center [96:352, 96:352] of h448 (448x448 @ 240 m).

        `h448` supplies the 14x14 coarse 7.68 km (32x32 @ 240 m) cells' mean and p5(ssqrt).
        """
        assert h448.shape == (448, 448), f"Expected (448, 448), got {h448.shape}"
        M = 14   # 14 x 14 cells of 7.68 km (32 x 32 @ 240 m)
        H_lat = 448

        # Compute lat/lon of each 7.68 km coarse cell center on the local LAEA grid
        dst_crs = f"+proj=laea +lat_0={float(center_lat)} +lon_0={float(center_lon)} +datum=WGS84 +units=m +no_defs"
        offsets = (np.arange(M, dtype=np.float64) - (M - 1) / 2.0) * (32.0 * G.DX)
        gx, gy = np.meshgrid(offsets, -offsets)   # row 0 is north (+y), col 0 is west (-x)
        lons_c, lats_c = rio_transform(dst_crs, "EPSG:4326", gx.ravel().tolist(), gy.ravel().tolist())
        clim_c = self._worldclim_at(np.asarray(lats_c), np.asarray(lons_c)).reshape(M, M, 4)

        cells = np.zeros((M, M, 6), dtype=np.float64)
        for r in range(M):
            for c in range(M):
                blk = _ssqrt(h448[r * 32:(r + 1) * 32, c * 32:(c + 1) * 32].astype(np.float64))
                cells[r, c, 0] = float(blk.mean())
                cells[r, c, 1] = float(np.percentile(blk, 5))
                cells[r, c, 2:] = clim_c[r, c]

        fam_idx = self._map_family(family)
        ww = _tent_2d(64)

        # World-consistent noise fields for step 1 and step 2 over the 448x448x5 latent canvas
        rng1 = np.random.default_rng(seed + 5819)
        rng2 = np.random.default_rng(seed + 5820)
        z1_full = rng1.standard_normal((H_lat, H_lat, 5)).astype(np.float32)
        z2_full = rng2.standard_normal((H_lat, H_lat, 5)).astype(np.float32)

        def run_stage(step_idx: int, prev_lat: np.ndarray | None) -> np.ndarray:
            ti_range = range(1, 12) if step_idx == 1 else range(2, 11)
            t = T_INIT if step_idx == 1 else T_INTER
            cos_t, sin_t = math.cos(t), math.sin(t)
            z_src = z1_full if step_idx == 1 else z2_full

            xs, conds, pos = [], [], []
            for ti in ti_range:
                for tj in ti_range:
                    cw = cells[ti - 1:ti + 3, tj - 1:tj + 3].reshape(16, 6)
                    conds.append(self._latent_cond(cw, seed, ti, tj, fam_idx))
                    r0, c0 = ti * 32, tj * 32
                    z_tile = z_src[r0:r0 + 64, c0:c0 + 64]
                    if step_idx == 1:
                        xt = sin_t * z_tile
                    else:
                        xt = cos_t * prev_lat[r0:r0 + 64, c0:c0 + 64] + sin_t * z_tile
                    xs.append(xt)
                    pos.append((r0, c0))

            xs_arr = np.stack(xs, axis=0)
            conds_arr = np.stack(conds, axis=0)
            outs = []
            bs = 32 if 32 in self.batches else self.batches[-1]
            for k in range(0, len(xs_arr), bs):
                outs.append(self._run_base_batch(xs_arr[k:k + bs], t, conds_arr[k:k + bs], fam_idx, fork_cfg=fork_cfg))
            out_arr = np.concatenate(outs, axis=0)

            acc = np.zeros((H_lat, H_lat, 5), dtype=np.float64)
            wsum = np.zeros((H_lat, H_lat, 1), dtype=np.float64)
            for (r0, c0), xt, o in zip(pos, xs_arr, out_arr):
                stored = cos_t * xt + sin_t * o
                acc[r0:r0 + 64, c0:c0 + 64] += stored * ww[:, :, None]
                wsum[r0:r0 + 64, c0:c0 + 64] += ww[:, :, None]
            return (acc / np.maximum(wsum, 1e-8)).astype(np.float32)

        init_lat = run_stage(1, None)
        step_lat = run_stage(2, init_lat)

        # Crop [96-M : 352+M] = [88:360] (272x272) for skeleton-head-d8 (margin=8)
        m = self.sk_margin
        sub = step_lat[96 - m:352 + m, 96 - m:352 + m]
        v = sub[..., 4] * LF_STD + LF_MEAN
        low = np.sign(v) * v * v
        feat = np.concatenate([sub, (low / 1000.0)[..., None]], axis=-1).astype(np.float32)

        x = (mx.array(feat[None]) - self.sk_mu) / self.sk_sd
        h = _gelu(mx.conv2d(x, self.sk_w_in, stride=(1, 1), padding=(1, 1)) + self.sk_b_in)
        for w, b in self.sk_mid:
            h = h + _gelu(mx.conv2d(h, w, stride=(1, 1), padding=(1, 1)) + b)
        y = mx.conv2d(h, self.sk_w_out, stride=(1, 1), padding=(0, 0)) + self.sk_b_out
        mx.eval(y)
        yp = np.array(y[0, m:-m, m:-m, 0], dtype=np.float64)
        return (yp * 100.0 + low[m:-m, m:-m]).astype(np.float32)


def sanity_check():
    runner = Fork240Reference()
    with rasterio.open(G.COP240_DEFAULT) as cds, rasterio.open(G.ETOPO60_DEFAULT) as eds:
        res = G.sample_laea_240(cds, eds, 36.10, -112.10, n=448)
        assert res is not None
        h448 = res[0]
    truth = h448[96:352, 96:352]
    drawn_null = runner.draw_256(h448, 36.10, -112.10, family=None, seed=11)
    drawn_fam = runner.draw_256(h448, 36.10, -112.10, family="canyon", seed=11)
    for tag, d in [("null", drawn_null), ("canyon", drawn_fam)]:
        corr = float(np.corrcoef(d.ravel(), truth.ravel())[0, 1])
        bias = float((d - truth).mean())
        rms = float(np.sqrt(np.mean((d - truth) ** 2)))
        pm_t, ps_t = G.detrended_spread_240_to_1920(truth)
        pm_d, ps_d = G.detrended_spread_240_to_1920(d)
        print(f"Grand Canyon fork240 ({tag:6s}): range={d.min():.0f}..{d.max():.0f}m (truth {truth.min():.0f}..{truth.max():.0f}m) | "
              f"bias={bias:+.1f}m rms={rms:.1f}m corr={corr:.3f} | spread_ratio={ps_d.mean()/ps_t.mean():.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sanity", action="store_true")
    if ap.parse_args().sanity:
        sanity_check()
