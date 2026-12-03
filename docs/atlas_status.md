# Atlas takeover status

Read `docs/atlas_contract.md` first. This file says where the work stands. It is updated and committed at every step exit.

## Current step

**1.3** Cliff solver on canonical tests (milestone M1). M0 and steps 1.1 and 1.2 are closed.

## Closed steps

| Step | Closed | Evidence |
|---|---|---|
| P1 | 2 Dec 20:10 | No production file changed between 19:25:38 and the snapshot at about 20:10 (checked at 19:40, 19:49, 19:52, 19:54, 19:55). The owner chose the option stating the Antigravity agent is stopped. |
| P2 | 2 Dec 20:10 | Owner chose "Snapshot approved". Commit `12d7406`: 15 modified and 16 new files, labelled as the Antigravity agent's unreviewed work. |
| P3 | 2 Dec 20:10 | Branch `atlas/takeover`, pushed to `origin`. |
| P4 | 2 Dec 19:54 | 400 GiB free of 1858. Nothing downloaded. |
| 0.1 | 2 Dec 20:10 | `git status` clean after the snapshot. Baseline for all later diffs: `12d7406` (parent `5de4aed` on `main`). |
| 0.2 | 2 Dec 20:15 | Contract at `docs/atlas_contract.md`; review parts 1 and 2 with their two measurement scripts in `docs/reviews/2026-12-02-atlas/`; this file. |
| 0.3 | 2 Dec 20:16 | `stage_f/atlas_lint.py`, commit `dc460ae`. First ledger: 1,268 untagged shaping calls of 1,487; 176 on the 2A path. |
| 0.4 | 2 Dec 20:18 | `stage_f/atlas_alarms.py`, commit `60d5507`. Appendix B of the contract holds the frozen table. |
| 0.5 | 2 Dec 20:25 | `stage_f/atlas_frame.py`, commit `aa3a2b3`. One pins table; two views on the real tile, both looking east. |
| 0.6 | 2 Dec 20:40 | Deletions in commits `4c50a15` (karst), `0cddb9d` (caldera), `a63cf7f` (sea cave), `0920a40` (arch), `c39a080` (caverns file), `c6a740b` (atlas script); supporting changes `7f17bf8`, `fc4b76e`, `604cd1c`, `4078eff`. Lint debt: 1,268 untagged of 1,487 before, 999 of 1,223 after. |
| 0.7 | 2 Dec 20:50 | Baseline sheet and level ladder in `docs/evidence/2026-12-02-atlas-baseline/` (commit `9991e03`), made by `python stage_f/atlas_sheet.py baseline2a` at `5f32f5e`. At 240 m the world is a plateau at about 2,300 m cut by one canyon about 1,700 m deep with unstepped walls; benches, cliff lines and tributary canyons are missing there. (The first write-up misread the hillshade as a plain with a ridge; corrected at step 1.1.) |
| 1.1 | 2 Dec 21:06 | Column, datum and unit lookup in commits `cf6414f` (engine), `ac316cd` (world settings), `c1ddda6` and `35d5c51` (old columns and their users removed), `3da6698` (native function tagged). Evidence in `docs/evidence/2026-12-02-atlas-m1-1.1/` (commit `3e4287c`), made by `python stage_f/atlas_geology.py sections2a`. Lint: 0 untagged in `yomi_lithology.h`, `engine.py` and `atlas_geology.py`. The 960 m heights are unchanged. |
| 1.2 | 2 Dec 21:15 | Table and measurements in `docs/evidence/2026-12-02-atlas-m1-1.2/`. Fixes in `stage_f/infinite_streamer.py` behind `as_trained_inputs` (off by default); refined levels stored by world position with `set_refined`; `physics/nested_state.py` deleted. |

The status file was not updated at the exits of steps 0.3, 0.4 and 0.5 as the goal requires. Their rows were added at the exit of 0.6.

The closing times of steps 1.1 and 1.2 were first written without reading the clock (21:15 and 21:50). They now give the time of the step's last commit.

## Attempts used

None yet.

## Frozen values

- Alarm table for 2A: contract appendix B (four 3.84 km windows of the Dead Horse Point 1 m tile, at 1 m and 10 m cells).
- Framing rule constants: `stage_f/atlas_frame.py` (10 km square at 30 m cells, 1.5 km relief radius, 1.5 km stand-off, 28 mm lens, 960 x 680, nearest ground 350 m, sun 80 degrees left of the view at 26 degrees).
- Ring rule: `stage_f/atlas_sheet.py` (world cells of 0.94, 1.875, 3.75, 7.5, 15, 30 m and real cells of 1, 2, 4, 8, 16, 32 m; each ring ends where one cell spans one pixel; off-frame margin 3 %; shadows from outside the frame from one 60 m grid, 7.68 km either side of the camera). Set at step 0.7 before any picture existed, to fit the 1.8 M quad guard.
- 2A baseline views: `docs/evidence/2026-12-02-atlas-baseline/baseline_2a_log.json`.
- Pins: `stage_f/atlas_frame.py`, as found at the handover.
- Rock column and datum: `PLATEAU_COLUMN` in `physics/engine.py`; datum (108960, 127200, 2310) on the top of the Kayenta Formation, set in `stage_g/world_builder.py`. Choices that depart from the sources: `docs/atlas_deviations.md`.

## Readings of the contract made so far (the owner can overrule any of them)

1. Lint: the trained cascade files carry one file-level declaration instead of a tag on every call, because `docs/training_recipe.md` governs them and they are not edited here.
2. Lint: `stage_g/world_builder.py` (264 untagged calls) is not on the 2A path. It builds the 960 m world that step 1.4 treats as a fixed boundary. It stays in the ledger as debt under "world".
3. Lint: the Blender script is on the 2A path for shaping calls. Rule R1 for a 2A picture is checked on the render job itself (`atlas_sheet.audit_job`: clay ground, one sun, sky, nothing else), not by counting effect names in a script that also serves the cave renderer.
4. Alarms: the window is a fixed 3.84 km square (contract Changes, step 0.4).
5. Step 0.6: where a file had no separable solver, only its short rules were kept (contract Changes, step 0.6).
6. Quad limit: the Blender script refuses a job whose heightfields total more than 1.8 M quads. That is stricter than "1.8 M per heightfield" and is kept.
7. Step 1.1: erodibility and the cliff flag are carried by two rock classes (Ward, Berlin & Anderson 2011, Table III), not by a number per unit. Joint spacing and parting are unset because no source has been read. This is a gap against the step as written.
8. Step 1.1: the datum is the top of the Kayenta Formation at the highest 960 m cell within five cells of the 2A pin. It uses the pin to choose a world point, and nothing else of the panel.
9. Step 1.1: plate 2A of the atlas script is a placeholder until step 1.5, and the handover's proof driver is deleted. `refine_canyon_nested` is kept but nothing calls it.
10. Step 1.2: the lithology cannot give the share of steep ground by elevation, so the beds channel is dropped (zeros, told 0), as R7 prescribes.
11. Step 1.2: the fixes sit behind one switch that is off by default, so other panels keep the ground they had. The owner decides at G1 whether it becomes the only path.
12. Step 1.2: `physics/nested_state.py` is deleted although appendix A said keep (contract Changes, step 1.2).

## Known debt outside 2A (not touched until its milestone)

- Constructed ground still in the atlas script: 5B coast and mountains, 6B apron, 5A starting sand and feathered patch, plate 0 shelf taper. Hand-placed cameras on every plate other than 1A and 3A. A second material (`flat_water`) on 4A and 5B.
- `physics/glacial_fjord.py`, plate 5A constants, the `physics/fan_delta.py` feeder channel, the lava cooling law (contract appendix A).
- The atlas script compiles but no plate has been rendered from the current version.
- The heightfield mesh is smooth-shaded and the render is denoised. Both apply equally to real and synthetic. Neither has been tested against flat shading or no denoising yet.

## Machine events

- 2 Dec 20:42, step 0.7: the Blender script's guard refused the first job (1.94 M quads against 1.8 M). Nothing was rendered.
- 2 Dec 20:44, step 0.7: Blender aborted twice while starting the next render (signals 6 and 5), then ran. Crash report `~/Library/Logs/DiagnosticReports/Blender-2026-12-02-204417.ips`: memory corruption in Cycles' loading of its Metal shader archive, almost no memory in use. Two reports of the same kind are dated 1 Dec, before this takeover. Free memory 95 %, free disk 401 GiB afterwards. A macOS pop-up opened at that time and was left alone; it is most likely the crash dialog. Since then the quad total is counted before Blender starts, so the guard is never reached inside Blender.
- If Blender aborts on start again with a job under the limit, stop and report (contract section 9, machine at risk).

## Open questions for the owner

None.

## Notes for the next session

- Interpreter: `/Users/krisalberic/Code/Pilgrim/build/td-venv/bin/python`. Limit every process to 6 threads (`OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 VECLIB_MAXIMUM_THREADS=6 NUMBA_NUM_THREADS=6`).
- World: `UnifiedWorld.from_preset("yomi_prime", size=160, seed=42, mode_30m="unified_ane", g2_mode="ane")`. For anything on the 2A path from step 1.4 on, add `as_trained_inputs=True`. Loads in 2 s. Reading all six rings for one view takes about 25 s; one render about 15 s.
- The framing rule on the unmodified world at the 2A pin gives two views looking west; the 10 km square there has 1,290 m of relief (the real tile: 710 m). At 240 m cells over 30.7 km the world has 1,791 m of relief and the real ground 727 m. The pin sits at the head of a canyon cut into a plateau at about 2,300 m; the canyon floor falls to 559 m at the south-west corner of that square.
- Cached source papers: `build/review_2026-12-02/sources/` (ignored, 247 MB). Fuller scout reports: `build/review_2026-12-02/03_recovered_scouts.md` (ignored, written by the Antigravity agent from this session's transcript).
- Scratch and outputs: `build/atlas/`. Run log: `build/atlas/run_log.md`.
- Disk is under the owner's 1 TB line (400 GiB free). No downloads.

## Findings that later steps must face

- The plateau top is level at about 2,300 m while the beds dip at 1.75 degrees, so it cuts across about 415 m of section in 13 km east of the pin. 45 % of the ground above 2,200 m in the 30.7 km square lies on slope-class units. The 960 m state that holds it there is frozen. Step 1.4 has to say what a process model does with that.
- The canyon at the pin exposes about 1,000 m of section, down into the upper Hermosa. The real square has 710 m of relief.
- A fault with 190 m of throw passes about 250 m from the pin and is drawn by the lithology function as a bend about a kilometre wide.
- The 7.5 m net's drainage plane needs the upstream area of each 30 m cell with the area entering the window included. Step 1.4 must store it with the refined 30 m level (`set_refined(..., log10_area_m2=...)`).
- `yomi_cliff_bench.h` computes bed heights from its own dip and fold. Whatever solver stays after step 1.3 must take bed heights from the lithology function.

## Next action

Step 1.3: the canonical tests T0 to T5 of the contract, before the world. Read the test list in the contract and the cliff rule of Ward, Berlin & Anderson 2011 from the cached paper (`build/review_2026-12-02/sources/pdfs3/ward.txt`). Run the slope-threshold rule and the present undermining rule of `physics/native/yomi_cliff_bench.h` through T1 to T4. The one that passes stays and must take its bed heights from the lithology function; the other is deleted.
