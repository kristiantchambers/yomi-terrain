# Atlas takeover status

Read `docs/atlas_contract.md` first. This file says where the work stands. It is updated and committed at every step exit.

## Current step

**M3 as written will not start.** An outside review (Gemini, 3 Dec) and the run it asked for showed that most of the missing cliffs come from drawing the 30 m level from 240 m ground: given real 30 m ground, the existing finer models keep most of them (addendum in `docs/evidence/2026-12-03-atlas-m2/README.md`).

The owner's direction of 3 Dec (it outranks the contract's M3): no better 30 m model is trained, the models are given the right input; nothing is done inside Pilgrim's repository; its world is taken here and the upgraded version is built here; which trained exports are best is not settled.

Done under that direction so far: this repository's copy of the world at `build/world/world-r77-real` (taken from Pilgrim at `bbd7ff8ec`; the measuring tool reads it); a first comparison of two model sets on real 30 m ground (same evidence folder, last section). Next: both sets through one runtime on the same input, and this repository's streamer serving the copied world with real 30 m ground on its real cells.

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
| 1.3 | 3 Dec 09:31 | Offline cliff solvers deleted (`physics/cliff_retreat.py`, the cliff runs of `stage_f/atlas_canonical.py`, `physics/native/yomi_cliff_bench.h` with its bindings), one commit per file. `stage_f/atlas_timing.py`; timing table frozen in contract appendix B; order test exactly zero at the 2A pin. Evidence: `docs/evidence/2026-12-03-atlas-m1-1.3/`. |
| 1.4 | 3 Dec 10:14, by the change of milestone | Exam of the trained nets as far as it could be run: the 7.5 m rung on 17 held-out plateau windows (beds dropped, beds from the truth), a probe of the beds channel on the 7.5 m and walk models, one chained test from Copernicus at 240 m on the Grand Canyon tile. Not run: the column arm, the 30 m and walk rungs against a truth independent of their input, anything at 1 m. Found: the beds channel is not a lever (all-one beds lifts ground over 50 degrees at the 2A pin from 3.3 % to 4.4 % at 7.5 m; real ground has 10 to 13 %); cliffs at 7.5 m and finer follow the 30 m parent; given real coarse ground the nets draw about the right amount of steep ground. Evidence: `docs/evidence/2026-12-03-atlas-m1-1.4/`. |
| 2.A | 3 Dec 10:28 | What Pilgrim's stack runs, read from its code at commit `6a2994e5b`: `docs/pilgrim_stack_today.md`. Near the eye the default path is three trained models with almost no physics; the 7.5 m erosion windows are off; rock reaches fine ground only through the 7.5 m model's beds input; caves read the surface, the surface does not read the caves. |
| 2.B | 3 Dec 10:33 | The nine lidar folders of `build/test_3dep_1m/` located in the world (`stage_f/atlas_pilgrim.py places`). All lie on real Earth cells; Puerto Rico's karst and Wax Lake are under the world's sea, seven are land. Rule for places and windows written in the run log first. |
| 2.C | 3 Dec 10:50 | The game's ground beside lidar at 30 m (five places), and at 7.5 m, 1.875 m and 0.47 m (seven places). The benches of this build draw only the 30 m ground, so the finer levels were called in Pilgrim's runtime library with the game's arguments; the game's own steps after the models (fade, river carve, talus maps, overhangs) are not in the pictures. Found: cliffs, rims and benches are lost at 30 m and no finer level brings them back; flat ground gets invented channels; the walking levels add one texture everywhere. Evidence: `docs/evidence/2026-12-03-atlas-m2/`. |
| 2.D | 3 Dec 10:53, surface half only | Karst kind: the game's ground told "tower karst" at the caves page's checked site has 0.65 % of its ground in closed hollows at 7.5 m against 21.6 % in Puerto Rico's lidar (another place). Water lines by one routine on both grounds: followed where real valleys exist (about 78 %), not on flat ground. **Not done: the cave network, its openings, where water sinks and returns.** That needs the game. |
| 2.E | 3 Dec 10:55 | Gap list by landform kind, layers, limits and a proposal for the next milestone: the README of the evidence folder. Posted for the owner's judgment. |

The status file was not updated at the exits of steps 0.3, 0.4 and 0.5 as the goal requires. Their rows were added at the exit of 0.6.

The closing times of steps 1.1 and 1.2 were first written without reading the clock (21:15 and 21:50). They now give the time of the step's last commit.

## Attempts used

- None on steps 1.5 to 1.11.
- First version, step 1.3 (dropped by the rewrite), attempt 1 (2 Dec, 21:27 to 22:22). The paper's rule set written anew in `physics/cliff_retreat.py`, with the slope-threshold rule and the present undermining rule as two failure rules. T0 passes. T1 fails for both: no finished run has one cliff on more than 4 % of transects; in the 2,000 m wide slope-threshold runs the caprock is gone by 300 kyr; the turned undermining run shows a comb. T3 and T4 cannot be judged, T5 was not run. Four of eleven runs were stopped unfinished. Cause of the collapse not diagnosed. Evidence: `docs/evidence/2026-12-02-atlas-m1-1.3/`.

## Frozen values

- Alarm table for 2A: contract appendix B (four 3.84 km windows of the Dead Horse Point 1 m tile, at 1 m and 10 m cells).
- Framing rule constants: `stage_f/atlas_frame.py` (10 km square at 30 m cells, 1.5 km relief radius, 1.5 km stand-off, 28 mm lens, 960 x 680, nearest ground 350 m, sun 80 degrees left of the view at 26 degrees).
- Ring rule: `stage_f/atlas_sheet.py` (world cells of 0.94, 1.875, 3.75, 7.5, 15, 30 m and real cells of 1, 2, 4, 8, 16, 32 m; each ring ends where one cell spans one pixel; off-frame margin 3 %; shadows from outside the frame from one 60 m grid, 7.68 km either side of the camera). Set at step 0.7 before any picture existed, to fit the 1.8 M quad guard.
- 2A baseline views: `docs/evidence/2026-12-02-atlas-baseline/baseline_2a_log.json`.
- Pins: `stage_f/atlas_frame.py`, as found at the handover.
- Block times and world build time: contract appendix B (3 Dec), from `python stage_f/atlas_timing.py budgets`. Limit for a block with its local pass: twice the 2A-path medians (rule R13 as changed on 3 Dec).
- Rock column and datum: `PLATEAU_COLUMN` in `physics/engine.py`; datum (108960, 127200, 2310) on the top of the Kayenta Formation, set in `stage_g/world_builder.py`. Choices that depart from the sources: `docs/atlas_deviations.md`.

## Readings of the contract made so far (the owner can overrule any of them)

1. Lint: the trained cascade files carry one file-level declaration instead of a tag on every call, because `docs/training_recipe.md` governs them and they are not edited here.
2. Lint: `stage_g/world_builder.py` (264 untagged calls) is not on the 2A path. It stays in the ledger as debt under "world" until the whole-world tectonics milestone. What step 1.6 adds to it for the plateau is tagged like any file on the 2A path.
3. Lint: the Blender script is on the 2A path for shaping calls. Rule R1 for a 2A picture is checked on the render job itself (`atlas_sheet.audit_job`: clay ground, one sun, sky, nothing else), not by counting effect names in a script that also serves the cave renderer.
4. Alarms: the window is a fixed 3.84 km square (contract Changes, step 0.4).
5. Step 0.6: where a file had no separable solver, only its short rules were kept (contract Changes, step 0.6).
6. Quad limit: the Blender script refuses a job whose heightfields total more than 1.8 M quads. That is stricter than "1.8 M per heightfield" and is kept.
7. Step 1.1: erodibility and the cliff flag are carried by two rock classes (Ward, Berlin & Anderson 2011, Table III), not by a number per unit. Joint spacing and parting are unset because no source has been read. This is a gap against the step as written.
8. Step 1.1: the datum is the top of the Kayenta Formation at the highest 960 m cell within five cells of the 2A pin. It uses the pin to choose a world point, and nothing else of the panel.
9. Step 1.1: plate 2A of the atlas script is a placeholder until step 1.10 of the contract, and the handover's proof driver is deleted. `refine_canyon_nested` is kept but nothing calls it.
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

0. Settled on 3 Dec by the owner's "1": cliffs at Dead Horse Point first, code written here. Still open: (a) leave to run Pilgrim's headless cave check under Godot, or to add a small offline cave bench there, before the karst milestone; (b) the world's labels at real places (Dead Horse Point is told shale badlands, Death Valley 641 mm of rain): M3 gives the passes real rock but leaves what the models are told alone, and shows one run told "canyon" for the owner to rule on; (c) the block budget of M3 (twice Pilgrim's model call per cell) is my proposal. Questions 1 to 5 below were written for the suspended milestone.
1. The world's canyon at the 2A pin is deeper than the reference (1,290 m of relief in the 10 km square against about 710 m at Dead Horse Point). Accept a deeper canyon judged for its forms, approve another pin, or let step 1.6 rebuild the province far enough to change it?
2. The budgets of rule R13 are my proposal: 30 s for the world build; a block with its local pass at most twice the frozen block time; the volume budget measured when the first volume exists. The owner can set other numbers.
3. Training is not approved. The beds input is dead in the exported models, so rock reaches the nets only through their parent ground. Stage B of rule R7 (a rock input the nets respond to) remains the owner's call.
4. Sources. Uplift and base-level history for the Colorado Plateau, and a process for 3D alcoves, have to be found and read before steps 1.6 and 1.9. Reading on the web needs no approval; saving a paper into `build/` is a download and is asked for first.
5. The two cliff solvers deleted on 3 Dec are in git history (`physics/cliff_retreat.py`, deleted in `b91d922`, the version that ran is at `6eb08dd`; `physics/native/yomi_cliff_bench.h`, deleted in `92504a8`). Neither passed its test. Step 1.8 may start from the first.

## Notes for the next session

- Interpreter: `/Users/krisalberic/Code/Pilgrim/build/td-venv/bin/python`. Limit every process to 6 threads (`OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 VECLIB_MAXIMUM_THREADS=6 NUMBA_NUM_THREADS=6`).
- World: `UnifiedWorld.from_preset("yomi_prime", size=160, seed=42, mode_30m="unified_ane", g2_mode="ane")`. For anything on the 2A path from step 1.5 on, add `as_trained_inputs=True`. Loads in 2 s. Reading all six rings for one view takes about 25 s; one render about 15 s.
- The framing rule on the unmodified world at the 2A pin gives two views looking west; the 10 km square there has 1,290 m of relief (the real tile: 710 m). At 240 m cells over 30.7 km the world has 1,791 m of relief and the real ground 727 m. The pin sits at the head of a canyon cut into a plateau at about 2,300 m; the canyon floor falls to 559 m at the south-west corner of that square.
- Cached source papers: `build/review_2026-12-02/sources/` (ignored, 247 MB). Fuller scout reports: `build/review_2026-12-02/03_recovered_scouts.md` (ignored, written by the Antigravity agent from this session's transcript).
- Scratch and outputs: `build/atlas/`. Run log: `build/atlas/run_log.md`.
- Disk is under the owner's 1 TB line (400 GiB free). No downloads.
- Timings taken at 22:26 on 2 Dec for the real-time question (timing only, nothing kept; rule R13 quotes them): world build and load 2.7 s; whole world read at 240 m (640 x 640 cells) 5.8 s; the implicit river solver on that grid 51 ms per 2,500-year step (62 ms with its talus step), so 250 kyr in 5 to 6 s; one 256 x 256 cascade block 0.65 s at 7.5 m and 0.37 s at 1.875 m. The explicit cliff solver costs 3.7 ms per one-year step on 48,000 cells.
- Exam fixtures: `build/stage_f_fixtures/` (`exam_windows.npz` is the only one with an input independent of its truth). The streamer takes real ground through `earth_source` (any object with `family`, `h240`, `rivers_world_m`) and `set_refined(30, ...)`; `set_beds_supply` fills the beds channel under `as_trained_inputs`.
- Read the clock (`date`) before writing a time in this file or in the run log. Several earlier times were written from memory and were wrong.
- The paper's PDF with its figures is at `build/review_2026-12-02/sources/pdfs3/ward.pdf` (Figures 12 to 14 on pages 14 to 16).

## Findings that later steps must face

- The plateau top is level at about 2,300 m while the beds dip at 1.75 degrees, so it cuts across about 415 m of section in 13 km east of the pin. 45 % of the ground above 2,200 m in the 30.7 km square lies on slope-class units. Step 1.6 has to face that.
- The canyon at the pin exposes about 1,000 m of section, down into the upper Hermosa. The real square has 710 m of relief.
- A fault with 190 m of throw passes about 250 m from the pin and is drawn by the lithology function as a bend about a kilometre wide.
- The 7.5 m net's drainage plane needs the upstream area of each 30 m cell with the area entering the block included. No 30 m window is stored, so that area has to come from the whole-world 240 m grid made at world build. Step 1.5 settles how, and `set_refined` goes from the slice path.
- The river pass of step 1.6 must take rock from the lithology function at the current surface, not from a column of its own. Of the exam fixtures only `exam_windows.npz` has an input independent of its truth.
- Real plateau ground at 240 m already holds its scarps as steps between level benches, and the models turn those into cliffs. The world's 240 m ground at the pin has no such steps. That is what step 1.6 is for.
- The models follow their parent closely and round rims. Each local pass (steps 1.7 and 1.8) works on ground the next model will soften again.

## Next action

Step 3.1 when the goal run starts: lay the M2 harness on the game's cell lattice with its fade, add the place for a pass after each model call, run the order and shift tests with the passes off, freeze the cell times. The goal prompt is in `build/atlas/goal_prompt_v5.txt` (scratch) and was posted in the conversation on 3 Dec.

Facts for whoever continues:

- The world: 2,812 by 4,084 cells of 7.68 km; files `coarse.npy` (height, depth, climate), `real30.npy` (for each cell the latitude and longitude of its source place, their change along rows and columns, the piece's lift, the weight of real ground: a table of places, not ground), `real-cells.npz`, `geology.npz` with `geology-cells.npy` and `geology-strata.npy` (7 rock kinds, 21 landforms, strata), `sea-level.npy`, `rivers-240.bin`, `skeleton240/` (the real ground the game draws from, at 240 m).
- Tools: `stage_f/atlas_pilgrim.py` (`places`, `level30`, `near`, `water`, `karst`). It needs the copy of Pilgrim's build of 3 Dec 09:59 in `build/atlas/m2/bin` (scratch, not in git; hashes in the evidence folder) and the launch settings frozen in `build/atlas/m2/run/env_frozen.json` (a copy is in the evidence folder). Pilgrim's launch file dropped eight settings at 10:30 that this build still needs; they are in the frozen copy.
- Pilgrim moved on during the morning (`496b29758`, "real30 retirement"); a newer build may not accept this harness.
- Lidar at 1 m on disk: `build/test_3dep_1m/` (nine folders). No karst and no coast among them is land in the world.
- This repository's cave code (`volumetric/caves/native/`) is a copy of Pilgrim's that has drifted: of `yomi_caves.cpp`, `yomi_cave_grower.h`, `yomi_cave_halls.h`, `yomi_cave_kinds.h`, only the third is identical.
