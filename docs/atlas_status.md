# Active Status — `yomi-terrain` (`atlas/takeover`)

Single source of truth for this branch as of 3 Dec 2026. Obsolete milestones (`yomi_prime` M1, M3 post-model cliff passes) in `docs/atlas_contract.md` are **cancelled**. See `docs/handoff_2026-12-03_to_gemini.md` for full history of earlier mistakes.

## Direction (from the owner)

- **No retraining, no Colab, no edits to `~/Code/Pilgrim`, no Godot.**
- **Our world:** `build/world/world-r77-real` (APFS clone of Pilgrim's canonical world, upgraded here).
- **Goal:** Feed the existing trained cascade (`240 m -> 30 m -> 7.5 m -> 1.875 m -> 0.47 m`) the exact inputs it was trained on, compare `v2` vs `v5` fairly through one clean runtime, upgrade world inputs (exact-mean 240 m store, world-scale drainage, fixed landform/geology labels, non-Earth 240 m conditioning), and reserve real-time physics strictly for what heightfield models genuinely cannot do (true 3D overhangs/alcoves, karst sink <-> cave hydrology, and verified remaining gaps).
- **Judgment:** 1:1 native-resolution plates (`1 px = 1 cell`, max 4 terrains per image, `.jpg < 2 MB` inline in chat) beside real 1 m USGS 3DEP lidar (`build/test_3dep_1m/`).

## Machine & Guardrails

- Interpreter: `/Users/krisalberic/Code/Pilgrim/build/td-venv/bin/python`
- Thread cap: `<= 6` threads per process (`OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 VECLIB_MAXIMUM_THREADS=6 NUMBA_NUM_THREADS=6`), one heavy job at a time.
- Disk: `378 GiB` free (under 1 TB floor) — no downloads or large copies without owner approval.
- Commits: by file on `atlas/takeover`, pushed after each batch.

## Completed (3 Dec 2026)

1. **Housekeeping & store rebake (`stage_f/world_store240.py`):**
   - Killed 7 orphaned Python workers (`~4.5 GB` RAM reclaimed) and marked obsolete contract/stack docs superseded.
   - Fixed two bugs before swapping: inverted `earth30/drain` sign (`-` cut instead of `+`, matching `drain_tiles.py` / `yomi_real_ground.h`), and uncovered `earth30` tiles (537,835 tiles including Namibia/Southern Africa and open ocean `-32768` voids) omitted instead of written as `0 m` with `weight=255`.
   - Swapped into `build/world/world-r77-real/skeleton240/real` (old layer archived in `real_pilgrim/`): `1,463,759` exact-mean bare-earth Earth tiles active, `weight.u8` rebuilt with 3x3 inner erosion, Mars `soft_dem.u8` (`675,729` cells) preserved bit-for-bit, zero `-32768` voids, tile-edge step RMS matches inner step RMS within ~1%.
2. **Fair apples-to-apples full cascade (`stage_f/cascade_compare.py`, `build/atlas/cascade_v2_vs_v5/`):**
   - Ran `Old 240 m store -> v2`, `Rebaked 240 m -> v2`, and `Rebaked 240 m -> v5` through one clean `InfiniteTerrainStreamer` (`as_trained_inputs=True`, `seed=42`, NW-315 deg hillshade, exact area-averaged 1 m lidar) across all 7 US lidar places at 30 m, 7.5 m, 1.875 m (plus 0.47 m at Dead Horse Point and Yosemite).
   - **Store fix verdict:** Transformative across every site (Dead Horse Point `>45 deg` at 7.5 m: `3.04% -> 9.37%` v2 / `12.09%` v5 vs `11.27%` lidar; at 1.875 m: `0.99% -> 5.78%` v2 / `7.87%` v5 vs `7.82%` lidar).
   - **v2 vs v5 verdict:** `v5` wins cleanly at 30 m and 7.5 m (glassy flat Crater Lake water, clean Death Valley pan, sharper cliffs/spurs at Dead Horse Point, Arches, Great Sand Dunes). At 1.875 m `v5` is sharper on canyons/flats while slightly busier on Yosemite granite. At 0.47 m `v5` with `cascade_pass2_amount=0.5` is over-crunchy/faceted compared to `v2` (`amount=None`); needs a quick check of `v5` 0.47 m with `amount=None` / `0.0`.
   - **Verified model ceilings (where physics/inputs are genuinely needed):** (a) stacked thin sedimentary cliff-bench-talus strata bands at 1.875 m / 0.47 m, (b) catchment-fed braided washes on flat alluvial fans (Great Sand Dunes / Death Valley), (c) over-craggy volcanic caldera wall at 1.875 m (Crater Lake), and (d) true 3D overhangs/alcoves and karst sink <-> cave hydrology.

## Next

1. Wire `InfiniteTerrainStreamer` directly to `build/world/world-r77-real` (`skeleton240/real` + `model` + `weight.u8`, `rivers-240.bin`, `geology`, `coarse`).
2. Test input upgrades on real Earth: world-scale 240 m drainage (`rivers-240.bin`) into 30 m / 7.5 m, corrected real-Earth landform/geology labels, Death Valley below-sea-level water-mask/plan-blend fix, and `v5` 0.47 m `amount=None` vs `0.5`.
3. Non-Earth ground (Mars 200 m, Venus/Pluto/Moon 240 m model layer): measure 240 m sharpness spectrum vs exact-mean Earth 240 m; test `v2` `blur_s` vs offline 240 m pre-conditioning so `v5` also shines off-Earth.
4. Targeted real-time physics only for verified model ceilings (3D alcoves/overhangs, karst sinks <-> caves, strata benches if needed).
