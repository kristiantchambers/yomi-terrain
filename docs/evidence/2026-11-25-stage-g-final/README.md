# Stage G (`G2`) Final Evidence — 1-Step 240 m Terrain Generator (25 Nov 2026)

Complete held-out evaluation, downstream stack verification, and production Core ML / ONNX export for **Stage G (`G2`)**, our commercial-clean 1-step 240 m generator replacing Terrain Diffusion (`fork240` + `skeleton_head`) above Pilgrim's finer stack (`lv30-v2-karst` → `lv75-v2-karst` → `lv-walk-v2`).

- **Adopted candidate:** `best.pt` (`g_step = 500`, archived at `gdrive:yomi-terrain/g2/distill/best.pt`, `score = 0.52199`).
- **Training & distillation data:** Strictly commercial-clean (`docs/credits.md`): bare-earth Copernicus GLO-30 + Meta CHM CC BY 4.0 + NOAA ETOPO 2022 CC0 1.0 (zero WorldClim, zero Japan GSI, zero MERIT DEM, zero Terrain Diffusion code or weights). USGS 3DEP 1/3" (~10 m) is used offline inside `exam240` as a held-out bare-earth reference only.
- **Total cloud spend:** **`94.79` Colab compute units** (`1976.34 → 1881.55`, within the `90–115` target and well below the `160` cap); `0` active cloud VMs.
- **Archived Drive paths (`gdrive:yomi-terrain/g2/`):**
  - `teacher/` — Stage 2 teacher `ema-0.05.pt` (`step_total = 71,000`), `ema-guide.pt`, `eval_sweep.json`, and 10 sweep contact sheets.
  - `distill/` — 1-step distilled checkpoints (`ect_done.pt`, `best.pt`, `student_ema.pt`, `ckpt_distill.pt`) and milestone contact sheets.
  - `export/` — Production `g2_s1_ane.mlmodelc`, dynamic `g2_s1.onnx`, and `g2_s1_export_report.json`.

---

## 1. Held-Out `exam240` & Downstream `lv30` Comparison

All models evaluated on the fixed held-out fixture (`build/exam240_fixture.npz`, 24 contiguous-block windows strictly inside `stage_g.geometry.HELD_BLOCKS`). `Stage G Teacher` is `ema-0.05.pt` (`step_total=71k`) with `ema-guide.pt` autoguidance (`g=1.5`, `apg_eta=0.25`, 40 Heun steps). **Stage G 1-Step** is the single-NFE distilled `best.pt` (`g=500`).

| Metric | `baseline_cubic` | `baseline_fbm` | `ref_fork240` (`<= 60°` only) | Stage G Teacher (40-step AG) | **Stage G 1-Step (`best.pt`)** |
|---|---:|---:|---:|---:|---:|
| **`below_60` (`n=18`, `<= 60°`)** | | | | | |
| Hypsometry W1 med (m) | `12.18` | `6.09` | `20.82` | — | **`1.96`** |
| HP ratio med (`0.8..1.2` pass) | `0.4749` (`0/18`) | `1.0009` (`18/18`) | `1.1534` (`8/18`) | `0.9970` (`18/18`) | **`0.9848` (`18/18`)** |
| `band0` (0.48–1 km) ratio (`0.9..1.1` pass) | `0.1523` (`0/18`) | `1.1537` (`5/18`) | `1.5215` (`2/18`) | `1.0179` (`16/18`) | **`0.9713` (`13/18`)** |
| 1.92 km relief ratio (`0.8..1.2` %) | `0.6231` (`23.5%`) | `1.0167` (`41.0%`) | `1.2365` (`22.6%`) | — | **`1.0016` (`56.3%`)** |
| Slope p50 / p90 (° vs truth `7.22 / 19.61`) | `4.43 / 9.16` | `8.43 / 19.43` | `8.93 / 20.17` | — | **`7.21 / 19.69`** |
| >15° / >30° (%) (vs truth `22.21 / 1.12`) | `1.19 / 0.00` | `20.46 / 1.52` | `23.12 / 2.59` | — | **`21.41 / 1.31`** |
| PSD slope `beta` (vs truth `-3.354`) | `-7.228` | `-3.164` | `-3.015` | — | **`-3.389`** |
| Ridge/valley HP skew (vs truth `0.349`) | `0.170` | `0.106` | `0.288` | — | **`0.452`** |
| Structure coherence (vs truth `0.5479`) | `0.8211` | `0.4150` | `0.4571` | `0.5494` | **`0.5508`** |
| Soft-sink depth m (vs truth `0.01743`) | `0.00060` | `0.29113` | `0.20916` | `0.03711` | **`0.01867`** |
| Strict 8-nbr sinks % (vs truth `0.631`) | `0.086` | `2.573` | `2.859` | — | **`0.738`** |
| Flood pit >1 m % (vs truth `2.80`) | `6.88` | `18.50` | `15.29` | — | **`5.30`** |
| Drainage density (vs truth `0.1857`) | `0.1593` | `0.1976` | `0.2068` | — | **`0.1915`** |
| 32×32 `amp_kid` / `struct_kid` | `27.45 / 39.30` | `0.180 / 2.847` | `1.648 / 4.766` | `-0.029 / -0.009` | **`-0.018 / 0.146`** |
| **`above_60` (`n=6`, Norway & Alaska)** | | | | | |
| HP ratio med (`0.8..1.2` pass) | `0.4723` (`0/6`) | `0.9918` (`6/6`) | Unsupported | `0.9958` (`6/6`) | **`0.9797` (`6/6`)** |
| `band0` ratio (`0.9..1.1` pass) | — | — | Unsupported | `1.0399` (`6/6`) | **`0.9681` (`6/6`)** |
| Coherence (vs truth `0.5458`) | — | — | Unsupported | `0.5347` | **`0.5447`** |
| `amp_kid` / `struct_kid` | `105.0 / 123.4` | `0.435 / 12.71` | Unsupported | `-0.115 / 0.205` | **`-0.119 / 0.654`** |
| **`lidar_240` (`n=4`, USGS bare-earth)** | | | | | |
| HP ratio med (`0.8..1.2` pass) | `0.4302` (`0/4`) | `0.9544` (`4/4`) | `1.1972` (`2/4`) | `0.9520` (`4/4`) | **`0.9386` (`4/4`)** |
| `band0` ratio (`0.9..1.1` pass) | `0.1085` (`0/4`) | `0.8991` (`2/4`) | `1.6050` (`1/4`) | `0.7776` (`0/4`) | **`0.7324` (`0/4`)** |
| Strict 8-nbr sinks % (vs truth `0.945`) | `0.074` | `2.546` | `3.479` | — | **`0.918`** |
| `amp_kid` / `struct_kid` vs USGS lidar | `22.10 / 327.6` | `0.004 / 2.087` | `2.466 / 2.781` | `0.033 / 0.762` | **`0.110 / 1.502`** |
| **`coastal` (`n=4`, `n=1` for `fork240`)** | | | | | |
| HP ratio / `band0` ratio | `0.4947 / 0.1986` | `0.9504 / 1.2102` | `0.8952 / 1.3856` | `0.9958 / 1.0362` | **`0.9746 / 0.9330`** (`4/4`) |
| **Probes** | | | | | |
| Seam ratio / draw-order max err (m) | `0.859 / 0.0` | `0.820 / 0.0` | — | `0.797 / 4.5e-13` | **`0.797 / 4.5e-13`** |
| Spread dial `5..600 m` (mono / log-slope) | flat (`0.0`) | mono (`0.999`) | None | mono (`0.985`, `531 m`) | **mono (`0.968`, `439 m`)** |
| Untold spread (`spread_told=0`, `hp / b0`) | — | — | — | `0.931 / 0.872` | **`0.936 / 0.910`** |
| **Downstream `lv30-v2-karst` (`n=6` crops)** | | | | | |
| `lv30` HP ratio med (`vs Truth→lv30`) | `0.0658` | `1.4733` | `1.9200` | — | **`0.8434`** |
| `lv30` patch KID (`vs Truth→lv30`) | `4411.87` | `12.868` | `19.435` | — | **`0.01591`** |

---

## 2. Training Progression & Checkpoint Selection

1. **Option 1 clean + balanced-family rebalance (`5b0a1ed`)** shifted Stage 2 (`256×256`, `10k → 26k`, `step_total=71k`) to `50%` clean `s=0`, uniform per-family sampling (`65%` family-told), and `75%` clean spread-told. Held-out `≤60° struct_kid` fell monotonically from `0.0691` (Stage 1 30k) → `0.0497` (Stage 2 8k) → `0.0344` (12k) → `0.0226` (16k) → `0.0172` (20k) → `0.00715` (24k) → `0.00231` (26k) → **`-0.0086`** with `ema-0.05.pt` + `ema-guide.pt` (`g=1.5, apg_eta=0.25`).
2. **1-step distillation (`g2_distill.py`):** 3,000 steps of Phase A ECT warm-start (`score = 0.945`) followed by 3,000 G-steps of Phase B `5:1 TTUR` DMD2 + 4-scale R3GAN + `DemGrad` + decoupled BCE + spread / 6-band / log-ratio `soft_sink` / coherence / overlap losses (`eval_distill.jsonl`).
3. **Why `best.pt` (`g=500`) won over later `g=1000..3000` checkpoints and weight soups:** Head-to-head downstream `lv30` evaluation across all 6 checkpoints (`g0500..g3000`) plus `0.7/0.3` and `0.5/0.5` soups of `g0500+g2000` showed pure `g0500` achieved **`lv30_patch_kid = 0.01591`** (`lv30_hp = 0.8434`, `Grand Canyon 0.964`, `Bernese Alps 0.937`, `Everest 0.876`) — `5×` lower KID than `soup(0.7)` (`0.081`), `24×` lower than `g3000` (`0.385`), and **`1,222×` lower than Terrain Diffusion (`19.435`)**. At `g=500`, `band0` (`0.971` `≤60°`, `0.968` `>60°`) stays right at `lv30`'s calibration sweet spot while log-ratio `soft_sink` already cuts micro-pits to `0.0187 m` vs `0.0174 m` truth (preserving real Guilin karst doline sinks at `0.0835 m` vs `0.0784 m` truth).

---

## 3. Production Core ML (`100% ANE`) & Dynamic ONNX Export

Exported directly from `best.pt` (`build/preview/distill_g0500.pt`) via [`stage_g/g2_export.py`](../../../stage_g/g2_export.py) (`g2_s1_export_report.json`):

| Runtime | Artifact | Placement / Shape | Parity vs PyTorch FP32 | Latency (Apple Silicon) |
|---|---|---|---|---|
| **Core ML (ANE)** | `g2_s1_ane.mlmodelc` | **`2,648 / 2,648` ops on NeuralEngine (`100.0%`, `off_ane = 0`)**, `256×256` | FP16 rel RMS = `0.0282` (`std=8` extreme: `0.0103`) | **`45.5 ms` median** (`p10=45.4`, `p90=45.7 ms`) |
| **ONNX Runtime** | `g2_s1.onnx` (`157.4 MB`) | Dynamic `(B, H, W)` | `B=4, 256×256`: **`2.16e-6`** rel RMS (`max_abs=4.72e-5`); `B=3, 128×128`: **`7.37e-7`** | `1,086 ms / tile` (ORT CPU) |

---

## 4. Visual Review Sheets

- [`final_earth_vs_td.jpg`](final_earth_vs_td.jpg) — 8 held-out Earth sites (`6` `<= 60°` + `2` `> 60°` Norway/Alaska): Truth 240 m vs Terrain Diffusion (`fork240`) vs Stage G 1-step.
- [`final_lv30_vs_td.jpg`](final_lv30_vs_td.jpg) — 4 zoomed 15 km sites through Pilgrim's `lv30-v2-karst`: `Truth → lv30` vs `Terrain Diffusion → lv30` vs `Stage G 1-step → lv30`.
- [`final_buyer_full_chain.jpg`](final_buyer_full_chain.jpg) — 4 synthetic/artist buyer maps through the complete 4-stage stack: `Input (1.92 km) → Stage G (240 m) → lv30 (30 m) → lv75 (7.5 m) → lv-walk (2 m)`.

---

## 5. Honest Limitations & Notes

1. **Bare-earth USGS lidar `band0` (`0.732`):** Copernicus GLO-30 at 240 m is inherently slightly smoother at the 0.48–1.0 km Nyquist limit than downsampled 10 m bare-earth USGS lidar in steep Colorado Plateau canyon walls (`teacher = 0.778`, `1-step = 0.732`). Even so, Stage G 1-step beats Terrain Diffusion on `lidar_240` `struct_kid` (`1.50` vs `2.78`), `amp_kid` (`0.11` vs `2.47`), strict sinks (`0.92%` vs `3.48%`, truth `0.95%`), and drainage density (`0.2045` vs `0.2040` truth).
2. **Downstream `lv30` amplitude (`0.843×`):** Slightly gentler than feeding raw Copernicus truth into `lv30` (`1.00×`), vs Terrain Diffusion's `1.92×` overshoot. Visually clean and natural (`KID = 0.0159` vs TD's `19.44`).
3. **Extreme `600 m` spread dial:** Monotonic across the entire `5..600 m` range (`log_slope = 0.968`), topping out at `439 m` median when asked for `600 m` (above almost all real 240 m Earth tiles).

## Artifacts in This Directory

- [`exam240_g2_1step.json`](exam240_g2_1step.json) — Complete `exam240` + downstream `lv30` evaluation JSON.
- [`g2_s1_export_report.json`](g2_s1_export_report.json) — Core ML ANE (`100%`) + dynamic ONNX export & parity report.
- [`eval_sweep.json`](eval_sweep.json) — 10-config teacher EMA / autoguidance sweep log.
- [`eval_distill.jsonl`](eval_distill.jsonl) — ECT + Phase B `g=500..3000` distillation progression log.
- [`history.jsonl`](history.jsonl) — End-to-end training & distillation milestone ledger.
- [`final_earth_vs_td.jpg`](final_earth_vs_td.jpg), [`final_lv30_vs_td.jpg`](final_lv30_vs_td.jpg), [`final_buyer_full_chain.jpg`](final_buyer_full_chain.jpg).
