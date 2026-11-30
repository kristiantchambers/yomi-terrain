# yomi-terrain

**Commercial-clean multi-stage neural terrain synthesis — from coarse 1.92 km artist/world plans down to 0.47 m walkable micro-relief in single-step inference on Apple Silicon (`100%` ANE) and dynamic ONNX.**

Spun out of `Pilgrim` on November 23, 2026 as a standalone terrain engine & plugin stack. Trained exclusively on open-license global DEMs and survey lidar (**Copernicus GLO-30 + Meta CHM CC BY 4.0 + NOAA ETOPO 2022 CC0 1.0**) — zero WorldClim, zero Japan GSI, zero MERIT DEM, and zero Terrain Diffusion code or weights. USGS 3DEP 1/3" (~10 m) bare-earth lidar is used strictly offline in held-out evaluation (`exam240`).

---

## Visual Evidence (Held-Out Earth & Full 4-Stage Chain)

**8 Held-Out Earth Sites (`≤60°` + `>60°` Norway/Alaska where Terrain Diffusion is unsupported):**  
*Truth 240 m vs. Terrain Diffusion (`fork240`) vs. Stage G (`G2`) 1-Step*

![Held-out Earth vs Terrain Diffusion](docs/evidence/2026-11-25-stage-g-final/final_earth_vs_td.jpg)

**Full 4-Stage Artist Chain (`1.92 km` blockout → `240 m` → `30 m` → `7.5 m` → `2 m` walkable):**

![Full 4-stage artist chain](docs/evidence/2026-11-25-stage-g-final/final_buyer_full_chain.jpg)

**Downstream `lv30` Comparison (`Truth → lv30` vs. `Terrain Diffusion → lv30` vs. `Stage G 1-step → lv30`):**

![Downstream lv30 comparison](docs/evidence/2026-11-25-stage-g-final/final_lv30_vs_td.jpg)

---

## Stack Architecture

| Stage | Resolution | Role & Status |
|---|---|---|
| **`G1` (Plan Refiner)** | `1.92 km` | Refines coarse inputs (sketch, blockout, Azgaar map, noise, or real Earth) into per-cell elevation mean and spread (`stage_g/g1_*.py`). |
| **`G2` (Stage G 1-Step)** | `240 m` | Commercial-clean 1-step generator replacing Terrain Diffusion (`fork240` + `skeleton_head`); trained + distilled + exported (`stage_g/g2_*.py`, [Stage G Evidence](docs/evidence/2026-11-25-stage-g-final/README.md)). |
| **`lv30`** | `240 m → 30 m` | One-step regional relief & landform synthesis (`stage_f/lv30_*.py`). |
| **`lv75`** | `30 m → 7.5 m` | One-step ridge, gully, and cliff detail (`stage_f/level_*.py`). |
| **`lv-walk`** | `7.5 m → 1.875 m → 0.47 m` | Walkable micro-terrain refinement for game/simulation engines (`stage_f/lv_walk_*.py`). |

---

## Verified Held-Out Benchmarks (`exam240`)

Evaluated on the fixed held-out fixture (`stage_g.geometry.HELD_BLOCKS`, `24` contiguous-block windows). Full JSON and contact sheets live in [`docs/evidence/2026-11-25-stage-g-final/`](docs/evidence/2026-11-25-stage-g-final/README.md).

| Metric | `baseline_cubic` | `baseline_fbm` | Terrain Diffusion (`fork240`, `<=60°` only) | **Stage G 1-Step (`best.pt`)** |
|---|---:|---:|---:|---:|
| **Below 60° (`n=18`)** | | | | |
| Hypsometry W1 median (m) | `12.18` | `6.09` | `20.82` | **`1.96`** |
| HP ratio median (`0.8..1.2` pass) | `0.4749` (`0/18`) | `1.0009` (`18/18`) | `1.1534` (`8/18`) | **`0.9848` (`18/18`)** |
| Slope p50 / p90 (° vs. truth `7.22 / 19.61`) | `4.43 / 9.16` | `8.43 / 19.43` | `8.93 / 20.17` | **`7.21 / 19.69`** |
| Strict 8-nbr sinks % (vs. truth `0.631`) | `0.086` | `2.573` | `2.859` | **`0.738`** |
| 32×32 `amp_kid` / `struct_kid` | `27.45 / 39.30` | `0.180 / 2.847` | `1.648 / 4.766` | **`-0.018 / 0.146`** |
| Downstream `lv30` patch KID (`n=6`) | `4411.87` | `12.868` | `19.435` | **`0.01591` (`1,222×` lower)** |
| **Above 60° (`n=6`, Norway & Alaska)** | | | | |
| HP ratio / `band0` ratio | `0.4723 / —` | `0.9918 / —` | Unsupported | **`0.9797 / 0.9681` (`6/6`)** |
| Structure coherence (vs. truth `0.5458`) | — | — | Unsupported | **`0.5447`** |

---

## Production Edge Runtime (Apple Neural Engine & Dynamic ONNX)

Exported directly from `best.pt` via `stage_g/g2_export.py` ([`g2_s1_export_report.json`](docs/evidence/2026-11-25-stage-g-final/g2_s1_export_report.json)):

| Runtime | Artifact | Placement / Shape | Parity vs. PyTorch FP32 | Latency (Apple Silicon) |
|---|---|---|---|---|
| **Core ML (ANE)** | `g2_s1_ane.mlmodelc` | **`2,648 / 2,648` ops on NeuralEngine (`100.0%`, `off_ane = 0`)**, `256×256` | FP16 rel RMS = `0.0282` | **`45.5 ms` median** (`p10=45.4`, `p90=45.7 ms`) |
| **ONNX Runtime** | `g2_s1.onnx` (`157.4 MB`) | Dynamic `(B, H, W)` | `B=4, 256×256`: **`2.16e-6`** rel RMS; `B=3, 128×128`: **`7.37e-7`** | `1,086 ms / tile` (ORT CPU) |

*(Note: The latest Nov 28 v3 dynamic-export iteration in local `build/exports_out/g2_teacher_dyn` runs `1,106 / 1,106` ops `100%` ANE at **`18.73 ms`** median per tile.)*

---

## Honest Limitations

1. **Bare-earth USGS lidar `band0` (`0.732`):** Copernicus GLO-30 at `240 m` is slightly smoother near the `0.48–1.0 km` Nyquist limit than downsampled `10 m` bare-earth USGS lidar on steep Colorado Plateau canyon walls (though Stage G still beats Terrain Diffusion on `lidar_240` `struct_kid` `1.50` vs. `2.78` and strict sinks `0.92%` vs. `3.48%`).
2. **Downstream `lv30` amplitude (`0.843×`):** Slightly gentler than feeding raw Copernicus truth (`1.00×`), vs. Terrain Diffusion's `1.92×` overshoot.
3. **Extreme `600 m` spread dial:** Monotonic across `5..600 m` (`log_slope = 0.968`), saturating at `439 m` median when asked for `600 m`.

---

## Repository Layout

* `stage_g/` — Data packing (`pack_sharp.py`), `G1`/`G2` training, 1-step ECT+DMD2 distillation, ANE/ONNX export, and held-out exams (`exam240.py`, `exam960.py`).
* `stage_f/` — `lv30`, `lv75`, `lv-walk` models, training, distillation, ANE/ONNX export, and held-out physical exams (`exam.py`, `exam30.py`, `exam_walk.py`).
* `docs/evidence/2026-11-25-stage-g-final/` — Complete Stage G evaluation tables, JSON reports, and visual sheets.
* `docs/credits.md` — Dataset licensing and attribution ledger.
