# Atlas takeover status

Read `docs/atlas_contract.md` first. This file says where the work stands. It is updated and committed at every step exit.

## Current step

**0.7** Baseline for 2A: the real Dead Horse Point tile against the unmodified world at the Utah pin, two views from the framing function, and the level ladder at 240, 30 and 7.5 m cells.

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

The status file was not updated at the exits of steps 0.3, 0.4 and 0.5 as the goal requires. Their rows were added at the exit of 0.6.

## Attempts used

None yet.

## Frozen values

- Alarm table for 2A: contract appendix B (four 3.84 km windows of the Dead Horse Point 1 m tile, at 1 m and 10 m cells).
- Framing rule constants: `stage_f/atlas_frame.py` (10 km square at 30 m cells, 1.5 km relief radius, 1.5 km stand-off, 28 mm lens, 960 x 680, nearest ground 350 m, sun 80 degrees left of the view at 26 degrees).
- Ring rule: `stage_f/atlas_sheet.py` (cells of 0.94, 1.875, 3.75, 7.5, 15, 30 m; each ring ends where one cell spans one pixel; shadows from outside the frame from one 30 m grid).
- Pins: `stage_f/atlas_frame.py`, as found at the handover.

## Readings of the contract made so far (the owner can overrule any of them)

1. Lint: the trained cascade files carry one file-level declaration instead of a tag on every call, because `docs/training_recipe.md` governs them and they are not edited here.
2. Lint: `stage_g/world_builder.py` (264 untagged calls) is not on the 2A path. It builds the 960 m world that step 1.4 treats as a fixed boundary. It stays in the ledger as debt under "world".
3. Lint: the Blender script is on the 2A path for shaping calls. Rule R1 for a 2A picture is checked on the render job itself (`atlas_sheet.audit_job`: clay ground, one sun, sky, nothing else), not by counting effect names in a script that also serves the cave renderer.
4. Alarms: the window is a fixed 3.84 km square (contract Changes, step 0.4).
5. Step 0.6: where a file had no separable solver, only its short rules were kept (contract Changes, step 0.6).
6. Quad limit: the Blender script refuses a job whose heightfields total more than 1.8 M quads. That is stricter than "1.8 M per heightfield" and is kept.

## Known debt outside 2A (not touched until its milestone)

- Constructed ground still in the atlas script: 5B coast and mountains, 6B apron, 5A starting sand and feathered patch, plate 0 shelf taper. Hand-placed cameras on every plate other than 1A and 3A. A second material (`flat_water`) on 4A and 5B.
- `physics/glacial_fjord.py`, plate 5A constants, the `physics/fan_delta.py` feeder channel, the lava cooling law (contract appendix A).
- The atlas script compiles but no plate has been rendered from the current version.
- The heightfield mesh is smooth-shaded and the render is denoised. Both apply equally to real and synthetic. Neither has been tested against flat shading or no denoising yet.

## Open questions for the owner

None.

## Notes for the next session

- Interpreter: `/Users/krisalberic/Code/Pilgrim/build/td-venv/bin/python`. Limit every process to 6 threads (`OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 VECLIB_MAXIMUM_THREADS=6 NUMBA_NUM_THREADS=6`).
- World: `UnifiedWorld.from_preset("yomi_prime", size=160, seed=42, mode_30m="unified_ane", g2_mode="ane")`. Loads in 2 s. Reading all six rings for one view takes about 25 s; one render about 15 s.
- The framing rule on the unmodified world at the 2A pin gives two views looking west; the 10 km square there has 1,290 m of relief (the real tile: about 700 m).
- Cached source papers: `build/review_2026-12-02/sources/` (ignored, 247 MB). Fuller scout reports: `build/review_2026-12-02/03_recovered_scouts.md` (ignored, written by the Antigravity agent from this session's transcript).
- Scratch and outputs: `build/atlas/`. Run log: `build/atlas/run_log.md`.
- Disk is under the owner's 1 TB line (400 GiB free). No downloads.

## Next action

Step 0.7: add the real-tile side and the sheet composer to `stage_f/atlas_sheet.py`, delete `run_baseline_2a` and `run_baseline_pins` from `stage_f/pure_renderer.py`, render the baseline sheet and the level ladder.
