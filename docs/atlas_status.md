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

## Next

1. **Colab Balance Confirmation:** Current balance is `90.42` compute units (below the `100.0` / `300.0` reserve floor). Awaiting owner approval to either top up or spend ~32–40 u from the existing balance.
2. **Run 1 (`lv75` 1-step on-policy distillation on A100-80GB, ~16–20 u):** Distill Pilgrim `lv75-v2-karst/teacher75-ema0.1.pt + ag20k` (`g=1.35`, `bed_dz=15.0`, `--no-bare-earth-c30`, `coarse_deg_prob=0.0`) with `--lv30-onpolicy-ckpt lv30_v5_clean_b/student-g1800.pt --onpolicy-prob 0.35`, slope-separated sharpness & dual-bucket flat quietness. Audit with Gemini Pro Critic & 1:1 chained Dead Horse Point / Grand Canyon plates.
3. **Run 2 (`lv_walk` 1-step on-policy distillation on A100-80GB, ~16–20 u, after Run 1 PASSES):** Distill locked Step `60k` `lv_walk_v5_clean/teacher/ema-step60000-0.1.pt` with `--lv75-onpolicy-ckpt <new_lv75_s1> --lv75-onpolicy-prob 0.30 --pass1-ckpt live --pass1-prob 0.55 --syn-sharp-w 0.08 --guide 1.0`.
4. **Export both new 1-step students to 100% Core ML ANE**, run full 7-site 1:1 visual audit vs real Earth LiDAR, and judge whether any flat-lying canyon/mesa bench-cliff shaping is still needed afterward.
