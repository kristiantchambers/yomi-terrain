# Stage G — Pre-GPU Mac Verification Checks (23 Nov 2026)

All four CPU/MPS/ANE Mac checks under **Before any GPU** in `docs/stage-g.md` (Check #5 A100 step benchmark waits for
owner approval).

## Summary

| Check | Result | Key Measurement |
|---|---|---|
| 1. Downstream `lv30-v2` + `lv75-v2` (`check1_downstream.py`) | **Pass (critical bound)** | `lv30` exponent **1.487**, `lv75` exponent **1.746**; a `0.6`-cell Gaussian blur (`-14.5%` 240 m HP) collapses `lv30` >35° cliffs `11.44% -> 2.16%` (`KID 3.443`) and `lv75` detail to `0.309×` |
| 2. `G2UNet` ANE, ONNX & seam (`check2_ane_onnx.py`) | **Pass (upgraded)** | **41.00M** params (dual-level `L3 3×3` + `L4 5×5 d=1` local attn, `replicate` + `bilinear`, unit-`z` export); **100.0% NeuralEngine** (`2576/2576` ops, `off_ane=0`) at **`15.54 ms`** (`256×256`) & **`3.85 ms`** (`128×128`); `fp16_rel_rms = 0.00913`; ONNX dynamic `rel_rms = 5.49e-7`; overlap diff **`0.068%`** (`0.107 m`), `seam_ratio = 0.9997`, order err `2.27e-13 m` |
| 3. Coast join & `<60°` vs `>60°` (`check3_coast_lat60.py`) | **Pass** | Found & fixed `-42 m` Meta CHM coastal ocean artifact (`2.7–4.0%` of coastal windows) & 1° tile seam; `clean_shore_step p50=0.23 m, p90=0.63 m`; Dead Sea/Death Valley `sea_frac=0.0`; `y_res std` holds **1.30–1.43** (`<=60°`) & **1.36–1.55** (`>60°`) across all elevations |
| 4. D8 drainage shift (`check4_drainage.py`) | **Pass (confirms dropping drainage)** | `straight_run4` channels: real 1.92 km **10.6%** (max 31.1%) vs Azgaar **32.6%** vs blockouts **78.4%** (max 93.6%); real-plan `density` leaks spread (`Spearman = -0.839`) |

---

## Check 1: Downstream `lv30-v2-karst` → `lv75-v2-karst` spectral shock

6 bare-earth 240 m boxes (`grand_canyon`, `alps`, `guilin`, `cascades`, `sahara`, `plains`) perturbed in 240 m high-pass
(`-30%` to `+30%`, plus `sigma=0.6` blur) and drawn sequentially through Pilgrim's `lv30-v2-karst` and `lv75-v2-karst` on MPS.
Details: [`check1_downstream.json`](check1_downstream.json), [`check1_downstream.jpg`](check1_downstream.jpg).

| Perturbation | In 240 m HP | `lv30` HP | `lv30` 60–120 m band | `lv30` >35° (%) | `lv30` KID vs plain | `lv75` <30 m | `lv75` >35° (%) |
|---|---|---|---|---|---|---|---|
| `hp_m30` | 0.801× | 0.705× | 0.674× | 4.14 | 0.5492 | 0.659× | 5.57 |
| `hp_m15` | 0.899× | 0.851× | 0.833× | 7.45 | 0.0712 | 0.824× | 9.28 |
| `plain` | 1.000× | 1.000× | 1.000× | 11.44 | 0.0000 | 1.000× | 13.46 |
| `hp_p15` | 1.103× | 1.147× | 1.168× | 15.66 | 0.0806 | 1.179× | 17.62 |
| `hp_p30` | 1.207× | 1.293× | 1.327× | 19.59 | 0.5860 | 1.349× | 21.56 |
| `blur06` | 0.855× | 0.517× | 0.342× | 2.16 | 3.4433 | 0.309× | 2.46 |

- Fitted empirical amplification exponents: **`lv30 = 1.487`**, **`lv30+lv75 = 1.746`** (steeper than `beta=0.81` alone because `lv30` also reads `hp512` directly via spatial conditioning).
- Implication for G2: preserving crisp 0.5–2 km spectral power within ±10% (and avoiding Gaussian-blur softening via ECT → DMD2+PatchGAN) is critical so `lv30`/`lv75` cliffs do not collapse.

---

## Check 2: `G2UNet` Core ML Neural Engine, dynamic ONNX, and overlap/order invariance

Full-scale upgraded `G2UNet` (`ch=(48, 96, 192, 256, 384)`, `blocks=(2,2,2,3,3)`, `PixelRMSNorm`, `padding_mode="replicate"`, `bilinear` upsampling, dual-level `L3 3×3` + `L4 5×5 d=1` `LocalNeighborhoodAttn`, `LocalContextBlock` dilation `2`, unit-normal `z` `BakedG2Step`, `41.00M` params) with Kaiming + 0.1× residual init and Kaiming output conv. Details: [`check2_ane_onnx.json`](check2_ane_onnx.json).

- **Core ML (`256×256`, fp16):** `2576/2576` ops on `NeuralEngine` (`100.0%`, `off_ane=0`), **`ms_median = 15.54 ms`** (`p10=15.51`, `p90=15.56`), `fp16_rel_rms = 0.00913` (`0.00883` at 8× input scale).
- **Core ML (`128×128`, fp16):** `2576/2576` ops on `NeuralEngine` (`100.0%`, `off_ane=0`), **`ms_median = 3.85 ms`**, `fp16_rel_rms = 0.00919`.
- **Dynamic ONNX (`opset=18`, `157.3 MB`):** TorchScript export verified on ORT CPU at both `(4, 10, 256, 256)` (`rel_rms = 5.49e-7`) and `(3, 10, 128, 128)` (`rel_rms = 5.50e-7`), `ort_cpu_ms_per_tile = 321.8 ms`.
- **Overlap & Order (`STRIDE=128`, `HALO=56`, `FEATHER=16`):** `order_error_max_m = 2.27e-13 m`, raw overlap-strip agreement `0.107 m / 158.01 m` (**0.068%** relative RMS, 17.7× lower than v1), **`seam_ratio = 0.9997`**.

---

## Check 3: Mosaic/ETOPO coast join & `<60°` vs `>60°` relief-vs-spread

Details: [`check3_coast_lat60.json`](check3_coast_lat60.json), [`check3_coast_join.jpg`](check3_coast_join.jpg), [`check3_lat60_spread.jpg`](check3_lat60_spread.jpg).

- **Coast join (1,000 random coastal windows):**
  - Identified a `-42 m` open-ocean artifact in `2.7%` (up to `4.0%`) of coastal windows in `cop240_global.tif` (caused by Meta CHM bare-earth subtraction on ocean pixels) plus narrow 1°-tile boundary seams where `-42 m` met `0 m` ocean.
  - `stage_g.geometry.sample_laea_240` isolates flat `-42 m` (`grad < 0.8`) and `0 m` ocean shelves connected to open water, bridges 1–2 px tile seams, and ramps into ETOPO 2022 bathymetry starting at `0.0 m` on shoreline pixels (`dist = 1`).
  - Result: `clean_shore_step_p50 = 0.23 m` (`p90 = 0.63 m`), while inland depressions remain untouched (`Dead Sea sea_frac=0.0, min=-430.0 m`; `Death Valley sea_frac=0.0, min=-86.0 m`).
- **Relief vs spread (`1,500` windows `<=60°`, `500` windows `>60°`):**
  - Detrended spread `S_m` medians: `9.53 m` (`p90=44.37 m`) for `<=60°` vs `6.88 m` (`p90=41.77 m`) for `>60°` (`p50/p90` slopes `1.38°/4.79°` vs `1.14°/3.19°`).
  - Terrain Diffusion's raw `mean - P5` inflates median spread by **`2.55×`** (`<=60°`) and **`2.51×`** (`>60°`) due to 1.92 km ramp tilts.
  - Across elevation bins (`<200 m` to `>2500 m`), normalized `asinh` residual `std(y_res)` stays nearly constant (**`1.30–1.43`** for `<=60°`, **`1.36–1.55`** for `>60°`), confirming clean `S_u = S_m / sqrt(h_base^2 + H0^2)` Jacobian scaling (`RES_SCALE = 1.0`, `BASE_SCALE = 0.25` stay well-scaled; `y_base` expands toward `~0.5–1.0` when `plan_mean` is degraded by `sketch.py`).
  - `>60°` contains `0.0%` high-flat ice domes (`elev > 1000 m & S_m < 10 m`) because Greenland's interior lacks GLO-30 mosaic coverage (`132` mostly coastal 1° cells), whereas `<=60°` has `6.47%` high flat plateaus (Tibet/Altiplano).

---

## Check 4: D8 drainage on blockouts & Azgaar maps vs real 1.92 km plans

Clean-room Priority-Flood + D8 accumulation (`64×64` at `1.92 km`, stream threshold `>= 25 km²`). Details: [`check4_drainage.json`](check4_drainage.json), [`check4_drainage.jpg`](check4_drainage.jpg).

| Group (`n=10` each) | Straight-run `>=4` (%) med / max | Drainage density (`km/km²`) med | Pit-fill >0.5 m (%) med |
|---|---|---|---|
| `real_1920m` (Earth plans) | **10.6%** / 31.1% | 0.1235 | 9.07% |
| `azgaar_style` (Voronoi) | **32.6%** / 48.4% | 0.1460 | 6.53% |
| `blockouts` (smooth/terraced) | **78.4%** / 93.6% | 0.3101 | 0.00% |

- Smooth blockouts produce **7.4×** more straight/parallel grid-aligned D8 channels than real Earth plans (`78.4%` vs `10.6%`), and real-plan drainage density strongly leaks true 240 m roughness (`Spearman rho = -0.839` vs `S_m`), confirming the plan's decision to exclude drainage conditioning from G2.

---

## Sample Data Pack & Sketch Degradations (`sketch.py`, `pack_data.py`)

Verified locally on an 8-worker 256-window sample shard (`build/g2-sample-pack`, `PAD_WIN=320`, `cop240_global.tif` + ETOPO 2022 60s) and a 512-window Check #5 shard (`build/g2-check5-pack`). Details: [`pack_sample_summary.json`](pack_sample_summary.json), [`packer_sketch_samples.jpg`](packer_sketch_samples.jpg).

- **Sketch suite (`sketch.py --selftest --render-samples`):** All 9 degradation modes (`clean`, `clean_soft`, `blur`, `quantise` relief-relative, `elastic_warp`, `voronoi_morph`, coastal-anchored `contrast_flatten`, `procedural_noise`, and `heavy_sketch`) passed 400-trial selftest (`s` min/med/max `0.00 / 0.64 / 0.96`, `17.8%` in `[0.80, 1.0]`, 100% `force_drop_spread` on `elastic_warp`).
- **Upgraded `PAD_WIN=320` sample shard (`n = 256`, 8 Mac CPU workers, `cos(lat)` weighted + `sqrt(n_anchors)` family balance):**
  - Packed **256 / 256** windows in `11.4 s` (`512` windows in `13.15 s` = **`38.93 windows/s`** → `~0.36` Mac hours for 50k windows, **`~11.1 GB`** total).
  - **Bucket split (`n=256`):** `family=128` (all **19/19** families covered), `global_le60=59`, `gt60=38`, `ocean=31`; `land_coast_pct = 87.9%`, total `gt60_pct = 17.6%`, `ice_like_pct = 0.0%`.
  - **Pad-first target statistics (`320 → 256` crop, linear-LP + exact metric residual `RES_SCALE=1.42`):** `leaks = 0`, `uint16` quant max err **`0.0408 m`**, clean land **`std(y_res) = 0.9737`**, `max(|y_res|) = 6.96`, **`std(y_base) = 0.1491`**, finite `G2UNet` MPS training steps (`0.2090 -> 0.4387`).
