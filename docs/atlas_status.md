# Active Status — `yomi-terrain` (`atlas/takeover`)

Single source of truth for this branch as of 3 Dec 2026. Obsolete milestones (`yomi_prime` M1, M3 post-model cliff passes) in `docs/atlas_contract.md` are **cancelled**. See `docs/handoff_2026-12-03_to_gemini.md` for full history of earlier mistakes.

## Direction (from the owner, updated 3 Dec 2026)

- **Fix the cascade properly (Option 1):**
  - Keep `~/Code/Pilgrim` read-only and never retrain strong existing teachers from scratch.
  - Fix local runtime/distillation bugs first (`as_trained_inputs=True`, 32-cell `7.5 m` halo + wider D8, per-pixel ocean clamping, `bed_dz=15.0`, synthetic-row `beds` leak, slope-separated sharpness & dual-bucket flat quietness, `coarse_deg_prob=0.0` on real `cop30`).
  - Re-distill **1-step** `lv75` (`30 m -> 7.5 m`) and `lv_walk` (`7.5 m -> 1.875 m -> 0.47 m`) **on-policy** on Colab from our existing golden teachers (`lv75-v2-karst/teacher75-ema0.1.pt + ag20k`, `lv_walk_v5_clean/teacher/ema-step60000-0.1.pt`), verbatim to [`docs/training_recipe.md`](training_recipe.md) (strictly 1-step for fine streaming latency, Gemini Pro pre-flight & post-run critic gates).
- **Our world:** `build/world/world-r77-real` (APFS clone of Pilgrim's canonical world, upgraded here with exact-mean 240 m Earth store, Mars `soft_dem` sharpening, and patched geology labels for Dead Horse Point, Death Valley, and Yosemite).
- **Judgment:** 1:1 native-resolution plates (`1 px = 1 cell`, max 4 terrains per image, `.jpg < 2 MB` inline in chat) beside real 1 m USGS 3DEP lidar (`build/test_3dep_1m/`).

## Machine & Guardrails

- Interpreter: `/Users/krisalberic/Code/Pilgrim/build/td-venv/bin/python`
- Thread cap: `<= 6` threads per process (`OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 VECLIB_MAXIMUM_THREADS=6 NUMBA_NUM_THREADS=6`), one heavy job at a time.
- Disk: `378 GiB` free (under 1 TB floor) — no downloads or large copies without owner approval.
- Commits: by file on `atlas/takeover`, pushed after each batch.

## Completed (3 Dec 2026)

1. **Exact-mean Earth 240 m store rebake (`stage_f/world_store240.py`):**
   - Fixed inverted `earth30/drain` sign (`-` cut) and omitted 537,835 uncovered/no-data tiles (rebuilding `weight.u8` with 3×3 erosion, preserving Mars `soft_dem.u8`).
   - Verified exact `(0, 0)` alignment against 1 m 3DEP lidar across all 7 US sites (`0.1–0.8 m` RMS on Death Valley/Arches/Great Sand Dunes; `6.2 m` Copernicus-vs-3DEP on Dead Horse Point).
2. **Input parity & model audit (`build/atlas/g1800_band5/`, `build/exports/lv30_v5_g1800_ane/`):**
   - Verified ANE FP16 vs PyTorch FP32 (`1.2–2.2%` rel RMS) and `InfiniteTerrainStreamer` channel parity (`1e-6`).
   - Confirmed `lv_walk_v5` is ~100% lidar-identical on clean inputs (`1.875 m` `amt=0.991–1.013` across all 4 tested sites; `0.47 m` `flat=1.05` on real `1.875 m` with `amount=None`). Updated `stage_f/infinite_streamer.py` so refined/real `1.875 m` never gets Pass-1's `+0.5` boost while true 2-pass cascade honors `cascade_pass2_amount=+0.5` (validated on `exam_walk` 0.5 m French lidar).
   - Exported `build/lv30_v5_clean_b/student-g1800.pt` to 100% ANE (`0` off-ANE ops, `18.8 ms/tile`, `1.38%` FP16 rel RMS) at `build/exports/lv30_v5_g1800_ane`. Improves 30 m `lap` on 6 of 7 sites (Crater Lake `0.81 -> 0.93`, Arches `0.70 -> 0.81`, Crater Lake 7.5 m `amt 0.81 -> 0.96`).
   - Tested `build/cascade_ckpts/lv75/ema-0.1.pt` (`BAND=5` bare-earth teacher) chained behind `lv30 g1800` across all 7 sites: **rejected for distillation** — when fed `lv30`, `BAND=5` introduces blocky polygonal facets at `0.47 m` (Yosemite/Dead Horse Point) and flat contour blotches on Arches `1.875 m`. Keep distilled `lv75_v5_pure_s1_dyn` (`BAND=24`).
   - Found why Dead Horse Point `1.875 m` earlier scored `0.592`: `lv75_pure` has `3.6 m` RMS tile-overlap drift, and the arbitrary cropped origin placed a 64-px linear tent-blend seam straight across the canyon rim. At native world coordinates (rim inside tile core), `g1800 -> lv75_pure -> walk_v5` scores `amt=0.985`, and `amt=1.023, lap=0.857` with strata beds.
3. **Native `world-r77-real` streamer & better-data / non-Earth audit (`WorldStore240Source`, `build/atlas/better_data_and_bodies/`):**
   - Wired `WorldStore240Source` natively into `InfiniteTerrainStreamer` (LRU block cache over `real` + `model` + `weight.u8`, signed world coordinates, true `land7.npy` / `sea-level.npy` ocean mask, `geology` landform lookup + override, `rivers-trunk.bin` world-scale drainage, and `geology-strata.npy` `beds` evaluator).
   - **Death Valley fake-ocean fix (`land7.npy`):** dry below-sea-level land (`-73 m`) is no longer treated as ocean (`wat_w=1.0`); Death Valley 30 m relief rose `0.806 -> 0.901` (`lap 0.461 -> 0.537`). Also prevents below-0 m Mars basins from being clamped as ocean.
   - **Dead Horse Point upgrades:** fixing world's wrong `badlands/shale` label to `canyon` matches real `>45°` (`11.35%` vs `11.11%` lidar); wiring `geology-strata.npy` (`sandstone` + `canyon plateau`) adds `2.75 m` RMS at 7.5 m (`amt 0.765 -> 0.808, lap 0.586 -> 0.631`) and `1.70 m` RMS at 1.875 m (`amt 0.985 -> 1.023, lap 0.819 -> 0.857`), visibly restoring horizontal cliff benches. World-scale trunk drainage (`104 -> 12,379 km²` on Colorado River) had only `0.13–0.17 m` RMS effect on `lv30/lv75`.
   - **Non-Earth 240 m audit:** Earth exact `lap/hp2 = 1.876`; baked `model` layer (Venus/Moon/Pluto) `lap/hp2 = 2.070` (already sharper than Earth, renders crisply at 30 m and 7.5 m); Mars HRSC-MOLA (`soft_dem=1`) `lap/hp2 = 0.917` (half Earth's Nyquist sharpness; `lv30_amount=+0.6` gives only `1.03x` boost on `v5 g1800`).

4. **Forensic model/cascade audit & local streamer/distiller fixes (3 Dec 2026):**
   - Direct 4-way 1:1 audit on Dead Horse Point (`build/atlas/golden_teacher_audit/`) proved the root cause: chaining two non-on-policy 1-step students (`g1800 -> lv75_pure -> walk_s1`) collapsed `1.875 m` (`amt=0.374, >30°=10.4%`) and turned `0.47 m` into sandpaper static (`+0.5` pass-2 hack), whereas the golden multi-step teachers already on disk (`lv30_teacher16` 16-step -> Pilgrim `teacher75-ema0.1.pt` 36-step -> `walk_s2 g3500`) jumped `1.875 m` to `amt=0.650, >30°=22.4% (truth 20.0%), >45°=3.97% (truth 4.17%)`, matching Oracle Real Copernicus 30 m (`amt=0.599`).
   - Found `lv75_pure` had been distilled with `lv30_onpolicy=False`, `sharp_w=flat_w=demgrad_w=0`, and a silent `BED_DZ=5.0` vs `15.0` mismatch; `lvwalk_v5_s1_v2` never wired `--lv75-onpolicy-ckpt`.
   - Fixed local streamer & world store (`stage_f/infinite_streamer.py`, `stage_f/world_store240.py`): `as_trained_inputs=True` default, `beds_supply=None` default, 32-cell `128×128` halo (`> 4*BAND=96 px`) + wider D8 at `7.5 m`, per-pixel `is_sea_grid` ocean clamping, Mars `sharpen_soft_dem=True`, `lv30_v5_g1800_ane` default, and local `geology-cells.npy` patches (Dead Horse Point, Death Valley, Yosemite).
   - Fixed all 4 Gemini Pro Pre-Flight Red-Team blockers in `stage_f/level_inputs.py`, `stage_f/level_train.py`, `stage_f/level_distill.py`, `stage_f/lv_walk_distill.py`, `stage_f/level_export.py`, and `docs/training_recipe.md` (propagated `bed_dz=15.0`, gated `keep_bd` by `~sm_c` on synthetic rows, slope-separated `min_deg=10.0` sharpness + dual-bucket flat quietness on real & synthetic rows, `--coarse-deg-prob` defaulting to `0.0` on real `cop30`, `--teacher-meta` support, `_orig_mod.` unwrap fix, parallelized CPU D8). Independent Gemini Pro Pre-Flight Verdict: **PASS**.

5. **Run 1 (`lv75` 1-step on-policy distillation) — COMPLETE, AUDITED, EXPORTED & WIRED (3 Dec 2026):**
   - Distilled Pilgrim's golden `lv75-v2-karst/teacher75-ema0.1.pt + ag20k` (`guide=1.35`, `bed_dz=15.0`, `--no-bare-earth-c30`, `coarse_deg_prob=0.0`) on Colab A100 on-policy on `lv30_v5_clean_b/student-g1800.pt` (`--onpolicy-prob 0.35`, slope-separated sharpness + dual-bucket flat quietness). Drive folder ID: `1NvDxZOdP3wXiZ056A10zBRKamZ3oO1jT`.
   - Held-out exam progression: `7.14 (ECT) -> 2.25 (G=500) -> 1.89 (G=1000) -> 1.67 (G=1500, BEST) -> 2.71 (G=2000)`.
   - Independent Gemini Pro Visual Critic Verdict: **PASS** — selected **`student-g1500.pt`** (`21/24` passing windows, `lap_1px=0.931`, `crest_p98=0.918`, `flats=1.02`, `KID=0.0353`, Grand Canyon `56%` unbroken `>1 km` cliff runs vs `51%` survey; Dead Horse Point chained `amt 0.867 -> 0.954`, `>30°=37.1%` vs `37.9%` truth; tile-overlap drift slashed `3.2×–3.7×` from `10.02 m / 7.83 m mid / 92.4 m max` down to `3.02 m / 2.04 m mid / 33.7 m max`).
   - Exported to **`build/exports/lv75_v5_onpolicy_s1_ane`**: **`100.0%` Core ML ANE (`0` off-ANE ops, `22.0 ms/tile`)**, dynamic ONNX `6e-6–7e-6`, MLX `0.38%`, real-Earth ANE FP16 vs PyTorch FP32 parity verified (`2.2 mm` Death Valley, `6.8 cm` Arches, `19 cm` Crater Lake, `0.51 m` DHP). Wired as default in `stage_f/infinite_streamer.py`.
6. **Run 2 (`lv_walk` 1-step on-policy distillation) — COMPLETE, AUDITED, EXPORTED & WIRED (3 Dec 2026):**
   - Distilled locked Step `60k` `lv_walk_v5_clean/teacher/ema-step60000-0.1.pt` (`guide=1.0`, `syn_sharp_w=0.08`, `flat_w=0.06`, `pass1_prob=0.55` live student EMA, `lv75_onpolicy_prob=0.30` on verified Run 1 `student-g1500.pt`, zero `+0.5` pass-2 hack). Saved every 100 steps after 1,500 (`1500..2000`). Drive folder ID: `1-OCBl5_Xz5U7rlaB3A2YH1JpvlzZVJxF`.
   - Held-out `exam_walk` progression: `5.65 (G=500) -> 4.79 (G=1000) -> 4.99 (G=1500) -> 4.90 (G=1600) -> 4.82 (G=1700) -> 4.65 (G=1800) -> 4.425 (G=1900, BEST) -> 4.96 (G=2000)`.
   - Independent Gemini Pro Visual Critic Verdict: **PASS** — selected **`student-g1900.pt`** (`20/20` single-pass windows within ±20%, `2m=1.004`, `1m=1.014`, `0.5m=1.011`, `>45°=1.007`, `>60°=0.998`, `KID=-0.263` beating 36-step teacher `-0.243`; 2-pass cascade `0.852` with zero `+0.5` static hack, beating teacher on canyon `0.688 vs 0.613` and volcanic `0.907 vs 0.893`; all 3 causal probes PASS; avoids `g2000`'s late `0.5 m` Nyquist stippling on steep glacial/granite ridges).
   - Exported to **`build/exports/lv_walk_v5_onpolicy_s1_ane`**: **`100.0%` Core ML ANE (`0` off-ANE ops, `27.6 ms/tile`)**, dynamic ONNX `4e-6–5e-6`, MLX `0.29%`, real-Earth ANE FP16 vs PyTorch FP32 parity verified (`8.1 mm / 6.6 mm` DHP, `2.8 mm` Arches, `1.2 mm / 1.3 mm` Death Valley), zero `cascade_pass2_amount` hack. Wired as default in `stage_f/infinite_streamer.py`.
   - **Full 7-site US LiDAR + Mars Valles Marineris compiled 100% ANE verification (`build/atlas/after_final/summary.json`, `23.4 s` total):**
     - Dead Horse Point: `7.5 m` `0.867 -> 0.952` (overlap `3.02 m / 2.04 m mid`), `0.47 m` flats `1.955 -> 1.199` (1-to-1 paired real `7.5 m` input: `1.875 m = 101.8% / fl 1.004`, `0.47 m = 99.3% / fl 1.225`).
     - Arches: `7.5 m` `1.060 -> 0.986`, `1.875 m` `1.222 -> 1.050`, `0.47 m` `2.092 -> 1.301` (`fl 3.215 -> 2.100`).
     - Yosemite: `7.5 m` `1.419 -> 1.336`, `0.47 m` flats `4.147 -> 2.259` (paired `0.47 m` `1.894 -> 1.487 / fl 1.442`).
     - Crater Lake: `0.47 m` flats `3.029 -> 2.294` (paired `1.875 m = 103.5% / fl 0.991`, `0.47 m` `fl 1.148 -> 1.082`).
     - Devils Postpile: `7.5 m` `lap = 1.001`, `0.47 m` `1.577 -> 1.220` (`fl 2.252 -> 1.764`).
     - Great Sand Dunes: `7.5 m` `1.182 -> 1.091`, `1.875 m` `0.938 -> 0.977`, `0.47 m` `1.573 -> 1.194` (`fl 1.627 -> 1.228`).
     - Death Valley: `0.47 m` `0.790 -> 0.660` (glassy flat `>30°=0.0%`).
     - Mars Valles Marineris: clean stratified canyon walls all the way down to `0.47 m` with zero popcorn artifacts.
   - **Colab VM cleanly shut down:** `0` active GPUs, `34.35` compute units remaining (`0.00/hr`).
7. **Mesa/Bench Root-Cause Autopsy & `30 m` Sedimentary Strata Prototype (3 Dec 2026):**
   - Proved `lv75` (Run 1) and `lv_walk` (Run 2) ALREADY preserve razor-sharp flat mesa tops and horizontal benches when fed real `30 m` (`<5° = 10.5%` vs `11.2%` truth); benches were being lost upstream in the `8×` `240 m -> 30 m` jump (`lv30`, which has no strata channel).
   - Prototyped clean wide `30 m` sedimentary-only ENO2 strata retreat (`sub_amp=0.0` using real `geology-strata.npy`, `retreat_m=45 m`, subtle `joint_strength=0.05`) piped into our new `7.5 m` & `1.875 m` ANE models.
8. **Overnight Zero-Training Physics & Input Sprint — COMPLETE & AUDITED (`9be46a6`, `ce05dc8`, `7f0e9d9`, 3–4 Dec 2026):**
   - Locked `baseline_v2_onpolicy` (`f981212`) across all 7 US 1 m USGS LiDAR sites + TRUE Mars (`5424, -15248`, `z = [-1823, -947] m`, `sea_level = -3500 m`, `soft_dem = True`). Zero Colab GPU burn (`0` active GPUs, `0.00/hr`, `33.55` compute units preserved). Every stage gated by an independent Gemini Pro Critic (**PASS** at Stages 2, 3, 4, and 5).
   - **Stage 2 (`9be46a6` — P0 Seams, Mars Datum, Mirror Lakes, Trunk Drainage, Smooth Biome Blends):**
     - `stage_f/world_store240.py`, `stage_f/infinite_streamer.py`.
     - 4-cell padded `soft_dem` sharpening eliminates Mars `65.35 m -> 0.00000000 m` chunk seams; per-body `sea-level.npy` datum across all 4 tiers keeps below-zero Mars basins dry; cached world-aligned tile-invariant inland lake detector + `C^1` soft-floor water plane turns Crater Lake mirror-flat (`0.0035 m` water std, zero ghost islands, `0.00%` false positives across all 6 dry US sites & Mars); macro 240 m trunk drainage fused onto 30 m valley thalwegs; continuous bilinear biome family blending (`family_weights_at`) across all 3 neural tiers.
   - **Stage 3 (`ce05dc8` — Tile-Seamless 30 m Sedimentary Strata Physics):**
     - `stage_f/strata_physics.py`, `stage_f/infinite_streamer.py`.
     - Stateless world-coordinate multi-rock (`limestone`, `sandstone`, `shale`) ENO2 SSPRK2 cliff-and-bench solver strictly gated to Earth (`soft_dem == 0`), sedimentary canyon/mesa landforms, smoothstep `w_geo`, local 330 m relief ramp (`75–190 m`), symmetric `36°–50°` slope cap, shock-only curvature limiter, and `HALO_30M = 28` two-stage delta stitching (`0.00000000 m` overlap discrepancy, `~13 ms` steady-state Numba PDE).
     - Dead Horse Point: `7.5 m` `lap 1.050 -> 1.001`, `flat 1.200 -> 1.175`, `1.875 m` shared `amt 1.052 -> 1.021`, `lap 1.219 -> 1.187`, `flat 4.312 -> 4.096`, and raw `7.5 m` tile overlap cut **-19.0%** (`5.31 -> 4.30 m`). Exact `0.000 m` zero-touch on Arches, Yosemite, Crater Lake, Death Valley, Devils Postpile, Great Sand Dunes, and Mars.
   - **Stage 4 (`7f0e9d9` — Smooth Bilinear Biome `lv30` Roughness Calibration):**
     - `stage_f/infinite_streamer.py`.
     - Continuous bilinear Earth-only `BIOME_LV30_AMOUNT` (`granite_domes: -0.60`, `glacial: +0.20`) via empirically linear Mode A conditioning.
     - Yosemite improved across all 4 tiers (`30 m` `1.194/1.368 -> 1.105/1.214`, `7.5 m` `1.336/1.727 -> 1.172/1.546`, `1.875 m` `1.578 -> 1.412`, `0.47 m` `1.385/1.095 -> 1.205/0.991`); Devils Postpile improved at `30 m` (`0.863/0.768 -> 0.905/0.862`), `7.5 m` (`0.839 -> 0.908`), and `1.875 m` (`0.629 -> 0.649`); exact `0.000 m` zero-touch on all other 5 US sites + Mars.
   - **Stage 5 Final Full-Stack Benchmark & Independent Gemini Pro Audit (`build/atlas/stage5_final_audit.json`) — VERDICT: PASS:**
     - All 7 core self-tests PASS. Median 100% ANE timings: `30 m = 23.9 ms`, `7.5 m = 24.0 ms`, `1.875 m = 19.9 ms`, `0.47 m = 19.1 ms`. Tile overlaps across all 7 sites + Mars: `1.875 m` `0.020–0.237 m`, `0.47 m` `0.002–0.101 m`.
     - Bilinear biome blending also cut Death Valley playa noise across all 4 tiers (`30 m` `1.748 -> 1.611`, `7.5 m` `1.786 -> 1.637`, `1.875 m` `2.955 -> 2.755`, `0.47 m` `1.521 -> 1.388`, `0.0%` false steep slopes).

## Next

1. **Optional future Run 3 — strata/mesa-cap-conditioned `lv30` (`33.55` Colab credits preserved):** Close-up `1.875 m` 3D audit on Dead Horse Point confirmed that narrow ~200 m promontories still peak at `30 m` because `lv30` sees only box-averaged `240 m` heights with no strata/mesa-cap channel (cannot be hacked away post-model without flattening real spires and alpine ridges). Fixing narrow flat tabletop mesas cleanly requires training a strata-conditioned `lv30` upgrade.
2. **Optional future `lv_walk` polish:** Mildly rebalance `lv_walk` `syn_sharp_w` (`0.08 -> 0.04`) + `anchor_w` (`0.03`) to remove the residual `0.47 m` high-frequency overshoot on steep glacial/granite ridges (Devils Postpile `0.47 m` `lap=1.896`, Yosemite `0.47 m` `o45=9.38%` vs `2.32%`).
3. **Minor future runtime cleanup:** Make `_area240_macro` trunk-river seeding fully macro-box-invariant across `7.68 km` block transitions (currently `0.004–0.013 m` RMS terrain effect, non-blocking) and refresh legacy model name comments in `stage_f/infinite_streamer.py`.
