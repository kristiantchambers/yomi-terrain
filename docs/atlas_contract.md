> [!WARNING]
> **SUPERSEDED / ARCHIVED (3 Dec 2026).** Do NOT follow M1 or M3 in this file. M1 (`yomi_prime`) and M3 (post-model cliff passes) were cancelled after proving the 30 m loss came from Pilgrim's softened 240 m store, not the models. Read [docs/atlas_status.md](atlas_status.md) and [docs/handoff_2026-12-03_to_gemini.md](handoff_2026-12-03_to_gemini.md) for the active plan.

# Atlas takeover contract

Written 2 Dec 2026 by Claude for the owner. It governs the takeover of the pure-clay `yomi_prime` atlas from the Antigravity agent. It takes effect when the owner starts the goal run. The owner's newest message outranks it. Only the owner can relax a term; every change is recorded at the bottom. **Rewritten on 2 Dec 2026 around real-time generation, at the owner's choice** (Changes, last entry): rule R13 is new, rules R2, R3, R4 and R7 are changed, and milestone M1 is replaced from step 1.3 on. **Changed again on 3 Dec 2026, at the owner's direction, to the unified stack of `docs/terrain_stack.md`:** physics and models at every level, and milestone M1 is now one vertical slice through all of them.

Background, not repeated here: `docs/reviews/2026-12-02-atlas/01_diagnosis.md` (what is wrong), `docs/reviews/2026-12-02-atlas/02_replacements.md` (the plan and its sources, called "the plan" below) and the audit of 2 Dec (what the previous agent built). Cached source papers are in `build/review_2026-12-02/sources/`. This contract says what the work must be, in what order, and how each step is shown to be done.

> **Milestone M1 is suspended (3 Dec 2026, 10:19).** After the second rewrite the owner said that the stack must include "karst and our aaa quality cave and hydrology networks", and that "the world we are trying to prove this on is the one in pilgrim, our canonical world with a lot of real terrain that our models alone can't fully do". M1 below was written for `yomi_prime`, this repository's own 153.6 km test world, and for panel 2A in it. Steps 1.5 to 1.11 are not to be started. The rules of section 5 stay in force. The next milestone is to be written once the owner has agreed its first step: reading and measuring what Pilgrim's stack does on its canonical world (`docs/terrain_stack.md` sections 2 and 9). **That was milestone M2, done on 3 Dec. Milestone M3 (section 6), cliffs at Dead Horse Point on Pilgrim's world, is the milestone in force from 3 Dec, 11:06, on the owner's choice.**

## 1. Purpose

The owner's target: all 13 panels at 9.0/10 or better when judged 1:1 against real USGS 3DEP bare-earth LiDAR, as untextured clay geometry, in one 153.6 km world.

The audit found three failures. This contract is built against each of them:

1. Landforms were built from formulas and then named after a process.
2. Numbers were steered until they matched the real tile while the pictures did not.
3. The first gate was skipped, nine more panels were rendered, and results were claimed that nobody had judged.

**The product is a terrain stack, not a set of pictures.** `docs/terrain_stack.md` describes it: one world state; physics and trained models working together at every level of detail, from tectonics at world scale to true 3D rock near the camera; all of it in real time. A panel is a view of what that stack returns at a pin. Ground that needed its own long solver run does not count, because the game can never have it.

Two earlier versions of this contract were too narrow, and the owner corrected both. The first put solver runs of tens of minutes on one panel's path. The second answered that by banning all physics below the world scale and by freezing the world scale itself. The owner's words on 3 Dec: fine ground physics is needed "for the things the models can't do well like cliffs and a volumetric world", it is "supposed to be mixed at many different layers of detail", and "we need a full unified stack".

**What is binding now: milestones M0 and M1 only.** M1 is one vertical slice of the stack, the canyon province, ending in panel 2A. It goes through every layer once: uplift and layered rock at world scale, rivers through them, scarps at 30 m, cliffs and benches down to 0.5 m, one alcove in true 3D. Whole-world tectonics and the other provinces are locked until the owner has judged M1.

"Done" never means that I think it looks good. A milestone is done when its evidence has been delivered and the owner has ruled on it.

## 2. Terms

- **Panel**: one picture in the atlas. Plate 0 is the continent map. 1A karst, 1B cave; 2A canyon rim, 2B alcove; 3A caldera, 3B lava tube; 4A fjord, 4B sea cave; 5A erg, 5B fan and delta; 6A arch, 6B columnar basalt.
- **Level**: the world on one grid of the cascade's lattice: 960, 240, 30, 7.5, 1.875 or 0.47 m cells.
- **Pin**: the world coordinate a panel is cut at.
- **World build**: everything computed once for a world seed before any ground is requested. It works on whole-world grids only.
- **Request path**: everything computed when the streamer is asked for a block of ground.
- **Local pass**: physics on the request path. It reads one block and a fixed margin, runs a fixed number of iterations, and gives the same result for the same world coordinates whatever was drawn before.
- **Production path**: all code that runs between the world seed and a rendered panel.
- **Stamp**: geometry written by a formula of position instead of produced by a process.
- **Alarm**: a number measured on a height field. It can show that a panel is not ready. It cannot show that it is.
- **Gate**: the point where I hand over evidence and stop.

## 3. Who does what

| Who | Role |
|---|---|
| Owner | Judges every gate. Approves: unlocking a milestone, a change of pin or framing rule, a recipe change, any download, anything this contract calls a stop. |
| Claude | The only writer in the repository while this runs. Builds, measures and reports defects. Never scores, grades or passes its own work. |
| Independent critic | Google Gemini Pro, as `docs/training_recipe.md` section 1.3 requires ("NEVER Claude"). I found no script in the repository that calls it, so I prepare the blind sheet and its key and the owner routes them. |
| Antigravity agent | Stopped. If a file changes that I did not change, I stop and report. |

No subagents unless the owner says otherwise.

## 4. Preconditions

- **P1.** The Antigravity agent is stopped. I confirm it by watching for 10 minutes: no file on the production path changes. (Its last edit before this was written: 19:25 on 2 Dec.)
- **P2.** Its uncommitted work (15 changed tracked files and 16 new files at 19:40 on 2 Dec) is committed: by it, by the owner, or by me as one snapshot commit if the owner writes "snapshot approved". The snapshot's first line says the content is the Antigravity agent's and unreviewed. I never present it as my work.
- **P3.** I work on branch `atlas/takeover` in this checkout. No worktree: `build/` holds the tiles and checkpoints, and a second copy would cost disk.
- **P4.** Disk had 400 GiB free of 1858 at writing, under the owner's 1 TB line. I download nothing and keep my scratch under 20 GB.

If a precondition fails I post a stop report (section 9) and do nothing else.

## 5. Rules

Each rule ends with how it is checked.

**R1. Geometry only.** One diffuse clay material on every surface and flat water planes at the solved level. No bump, no displacement, no ambient-occlusion multiply, no mist, no decals, no second material. *Check: the lint scans the render job; the job file is in the evidence pack.*

**R2. Landforms are outputs, never inputs.** The position, outline and profile of every landform must come from one of three places: a process model run at world build, a local pass on the request path (both R13), or the trained cascade drawing from world state (R7). A process model may take exactly four kinds of input: the world state at the pin; the one lithology function (units, dips, folds and joints in world coordinates); forcings in physical units (uplift, sea level, climate, wind, eruption volume, ice mass balance); and numerical kernels inside a solver. Forbidden anywhere on the production path:

- a function of panel, pin or camera coordinates that writes or masks height or rock;
- features placed one by one: seeded hills, embayments, meanders, ledges, single joint planes, debris blocks;
- noise added to height;
- a level, water line or datum set from a percentile of the panel's own heights;
- high-pass detail lifted from one surface and added to another;
- reshaping a coarser level so that a finer one fits it;
- a private patch of refined ground around a pin.

*Checks: (a) `stage_f/atlas_lint.py` lists every shaping call on the production path (trigonometric, hyperbolic, exponential, Gaussian, noise, random, percentile, tile, zoom, blur). Each must carry a tag naming which allowed input it is (`kernel:`, `lithology:`, `boundary:`, `numeric:`, `render:`) with its equation or source. An untagged call fails the lint in files on the current panel's path and is counted as debt elsewhere. (b) The shift test at every gate: rebuild with the pin moved by (+1,680 m, +2,640 m), a multiple of 240 m but not of 960 m. Landforms in the overlap must stay at the same world coordinates. Anything that moves with the pin is a stamp.*

**R3. One world, one state.** For M1 the world seed and the province layout are frozen; step 1.6 may change the 960 m and 240 m ground of the plateau province, behind the slice switch. Stored world state exists only at whole-world levels (960 m and 240 m), in one object, and is written only at world build. A local pass reads it and never writes it. Everything finer is drawn on the request path and must not depend on what was asked for before: the same world coordinates give the same ground whichever block is asked for first. A coarser level is updated only by averaging the finer whole-world solution over the same ground. One lithology function serves the world: no per-panel unit columns. Pins and cameras live in one table and change only with the owner's approval. No shopping for seeds, pins or cameras: every run made for a gate is logged, and the sheet shown comes from the last logged run. *Check: the pins table, the run log, the shift test.*

**R4. Published physics, declared deviations.** Each solver term comes from a source named in `02_replacements.md`. Constants are taken from the paper's text when the code is written, not from memory. The constant, its published range and the model time are written in the run log before the run. A value inside the published range is allowed and logged. Everything else is a deviation and goes in the deviations table with its reason and a before-and-after image: a value outside the range, a multiplier, a clamp, a smoothing pass, an accelerated clock, a shortened run, a term with no source. A parameter is never changed in order to move an alarm. Each solver passes the canonical test of its own source paper before it touches the world. A solver runs at world build on a whole-world grid, or on the request path as a local pass (R13). A long run is allowed for a test on a known case and for nothing the game shows. *Check: run log, deviations table, test report.*

**R5. Alarms are not scores.** Alarm numbers are measured once on the real tile, frozen at M0, and reported at each gate as real against panel. They are never printed on an image, never cited as proof and never used as a tuning target. *Check: the alarm table; captions carry only "real" or "synthetic".*

**R6. Same job, framed by rule.** The real 1 m tile and the panel go through the same render job: same material, sun, lens, ring layout and finest cell size (about 1 m for both on a comparison sheet). The camera comes from one written function that takes a height field and returns a camera and sun. It is run on both; neither camera is placed by hand. Nothing is framed closer than the finest simulated cell allows (350 m at 28 mm for 1 m cells). Where the fine level does not cover the frame, the camera moves back; coarse ground is never upsampled to fill it. At most four terrains per image. Every sheet is sent inline as a JPEG under 2 MB. *Check: the function, the job files, the sheets.*

**R7. The cascade: used as trained now; retrained only on the owner's word.**

*Stage A (binding now).* No training, no weight change, no new input channel. Each net gets the inputs `docs/training_recipe.md` section 10 lists, and the exported models the streamer loads are the ones examined. The `beds` channel stays dropped the way training dropped it: the exam of 3 Dec showed that the exported models hardly respond to it (`docs/evidence/2026-12-03-atlas-m1-1.4/`).

*Stage B (locked).* If the slice shows that physics around the models is not enough, the remedy is a rock input the nets respond to, which the lithology function can compute on the request path, added by warm-start channel expansion from the current teachers (the route of recipe section 4.3b), never a restart from step 0. That is training, so it needs all of: a one-page addendum from me (the input, how it is made from real tiles for training and from the lithology at run time, the data, the exam, the cost in compute units, the distillation and export that must follow); the owner's written go-ahead naming the compute units; the recipe's Gemini Pro pre-flight audit; and the recipe's cloud rules. Until then I launch nothing on Colab and change no weight.

*Check: a table of required against passed inputs for every net call; for stage B, the addendum and the owner's message.*

**R8. One path per job.** A replacement deletes what it replaces. No dead code, no leftover switches, no second copy of a unit column or solver. Scratch and outputs go in `build/atlas/` (ignored).

**R9. Machine.** At most 6 threads in every process (native, NumPy, Numba, Torch, Blender). At most 1.8 M quads per heightfield object. One heavy process at a time and one render at a time. Free memory is checked before any allocation above 4 GB. No downloads. `df` before and after each run. If the machine swaps heavily or anything crashes, I stop. Interpreter: `/Users/krisalberic/Code/Pilgrim/build/td-venv/bin/python`.

**R10. Say only what is true.** Comments, docstrings, captions, commit messages and reports describe what the code does and what was observed. No "verbatim", "verified", "zero hacks" or "resolved", and no verdict that nobody gave. A report lists what still looks wrong before what improved. What was not run is named as not run.

**R11. Commits.** By file, my own work only, on `atlas/takeover`, ending with the session's attribution line, pushed after each batch. Never to main. No merge, force-push or history rewrite.

**R12. Order and the stop rule.** Steps run in the order of section 6. A step is closed only when its exit evidence has been posted in the conversation. If a step's exit check still fails after three attempts, each of which changed the mechanism or the scenario (a nudged constant is not a new attempt), I stop and write the stop report. I do not lower the check, hide the defect, or move to another step or panel to keep busy.

**R13. Real time.** Three classes, with budgets on this machine at 6 threads. The budgets are my proposal; the owner can change any of them.

- *Build:* whole-world physics at 960 m and 240 m and the 240 m model. At most 30 s from the seed to a world that can answer requests. Measured on 3 Dec: 8.1 s with no 240 m physics.
- *Block:* on the request path, one model call and one local pass per level. A local pass may cost no more than the model call it follows, so one 256 x 256 block may take at most twice the median frozen in appendix B.
- *Volume:* 3D rock within a set distance of the camera. Its budget is measured and frozen when the first volume is built.

A local pass reads its block and a fixed margin, runs a fixed number of iterations whose reach is smaller than the margin, and conserves rock: what leaves a face arrives as debris. A river solver needs its whole drainage basin, so it runs only at build; a local pass takes the water entering its block from the stored whole-world state. No panel, pin or window gets a pass of its own. *Check: `stage_f/atlas_timing.py` at every step that adds a pass; the order test (a block drawn from cold against the same block drawn after its neighbours); the shift test.*

## 6. Milestones

### M0. Handover and honest baseline

| Step | Work | Exit evidence |
|---|---|---|
| 0.1 | Preconditions P1 to P4. Create the branch. Record the baseline commit. | Clean `git status`, branch name, commit hash |
| 0.2 | Move this contract to `docs/atlas_contract.md`. Copy review parts 1 and 2 to `docs/reviews/2026-12-02-atlas/`. Create `docs/atlas_status.md` (section 10). | Commit hashes |
| 0.3 | Write `stage_f/atlas_lint.py` (R2) and run it over the whole production path. | Ledger: calls per tag, untagged calls per file |
| 0.4 | Write `stage_f/atlas_alarms.py` (appendix B) and freeze the real-tile values for 2A at 1 m and 10 m. | The table, committed into appendix B |
| 0.5 | Write the framing function (R6) and the pins table in one file. | The function and the table |
| 0.6 | Delete the constructed landforms of appendix A, one commit per file. Solvers in those files stay. Affected landscape panels then show the unmodified world at their pin; rock-volume panels with no builder say "not built". | Lint debt before and after |
| 0.7 | Baseline for 2A: real tile against the unmodified world at the Utah pin, two views from the framing function. Level ladder: top-down hillshades of world against real ground at 240, 30 and 7.5 m cells. | Both sheets inline; one paragraph naming the coarsest level at which mesas and cliff lines are already missing |

### M1. Canyon vertical slice, ending in panel 2A

Reference: Dead Horse Point. 1 m tile `build/test_3dep_1m/dead_horse_point/USGS_1M_12_x60y426_UT_WestEast_B22.tif`; 10 m tile `build/test_3dep/USGS_13_n39w110.tif`. Design: `docs/terrain_stack.md`. Sources: `docs/reviews/2026-12-02-atlas/02_replacements.md` sections 1, 2 and "2A canyon rim".

Every change to ground sits behind the one switch of step 1.2 (`as_trained_inputs`, to be renamed for what it now is), so that no other panel's ground changes before the owner has judged G1.

| Step | Work | Exit evidence |
|---|---|---|
| 1.1 | **One unit column in the world lithology.** Closed 2 Dec. | `docs/evidence/2026-12-02-atlas-m1-1.1/` |
| 1.2 | **Cascade call check.** Closed 2 Dec. | `docs/evidence/2026-12-02-atlas-m1-1.2/` |
| 1.3 | **Offline solvers deleted, budgets frozen.** Closed 3 Dec. | `docs/evidence/2026-12-03-atlas-m1-1.3/` |
| 1.4 | **Exam of the trained nets on real plateau ground.** Closed on 3 Dec by this change of milestone, as far as it could be run: the 7.5 m rung on 17 held-out windows, a probe of the beds channel, one chained test from 240 m. Not run: a rock-column arm, the 30 m and walk models against a truth independent of their input, anything at 1 m cells. Result: the beds channel is not a lever; cliffs at 7.5 m and finer follow the parent. | `docs/evidence/2026-12-03-atlas-m1-1.4/` |
| 1.5 | **The world state in one place.** One object holds the structure function, the uplift rate, the climate, the surface at 960 m and 240 m for the whole world, and the water (drainage area) on both grids. The 240 m level is drawn for the whole world at build and kept. Every solver and the streamer read this object; finer levels take the area entering their block from it. `set_refined` and the per-tile recomputing of area on the slice path go. | Table of fields with writer and readers; a map of each field; build time against R13; order test; lint on the files touched |
| 1.6 | **World-scale physics for the plateau.** Uplift rate and base-level history for the province in physical units from a published source, read and cited before coding. Rivers through the rock the structure function returns, as whole-world passes at 960 m and then at 240 m, inside the build budget. Tests T0 to T3 first. Model time and constants are written before each run. If three attempts show no help, the coarse state stays as it is and G1 says so. | Hillshade pairs at 240 m and 30 m against real ground at the same cell size and extent; unit outcrop lines over the hillshade; mass budget; build time; my defect list |
| 1.7 | **Local pass at 30 m: scarps at outcrops.** Where the structure function puts cliff-forming rock at the surface of the 30 m ground, the pass steepens the face and lays the removed rock below it. Tests L1 to L3 first. | Hillshade pairs at 30 m against real ground; the tests' report; block time; my defect list |
| 1.8 | **Local pass at 7.5 m, 1.875 m and 0.47 m: cliffs and benches.** Cliff-forming beds stand as faces, slope-forming beds lie back, talus rests at its angle, and all of it is placed by the rock column. Rules from Ward, Berlin & Anderson 2011, read again before coding; the solver deleted at step 1.3 may be a starting point, and its failed test is a warning. Tests L1 to L3 first, at 7.5 m and at 1 m. This is where the stop rule is most likely to apply. | Hillshade pairs at 7.5 m and 1 m against the real tile; the tests' report; level agreement table; block times; my defect list |
| 1.9 | **One alcove in true 3D.** A rock volume near the camera, cut from the same structure function and the 0.47 m ground, where a height field cannot hold the form. The process and its source are chosen and read before coding. The mesh must be closed and must equal the height field within 0.1 m away from the overhang. Airborne lidar cannot judge it; the owner judges it against photographs. | The process and its source; clay renders from the framing rule; the volume budget measured and frozen; my defect list |
| 1.10 | **Panel 2A through the whole stack.** Drawn by the ordinary request path at the pin, every layer on. | Labelled sheet, real beside panel; all timing classes against R13 |
| 1.11 | **Gate G1.** Rule checks, shift test, evidence pack (section 8). I post "G1 READY FOR JUDGMENT" and stop. | The owner's ruling |

Tests. The tolerances are this contract's choice, fixed now so they cannot drift.

*World-scale rivers (step 1.6)*

- **T0 rivers.** Under uniform uplift `U` the river solver reaches the steady slope `S = U / (K * A^m)` (for n = 1) within 5 %, and its mass budget closes within 0.1 %. Passed on 2 Dec (`docs/evidence/2026-12-02-atlas-m1-1.3/t0.json`); its hillshade is striped along the grid, which T2 has to face. Run again if the solver changes.
- **T1 layered channel.** One channel cutting through flat-lying layers of two erodibilities, set up as in Perne, Covington, Thaler & Myre 2017 (Earth Surf. Dynam. 5, 85-100), with the values of the paper's own run. For n = 1, which the present solver uses, the paper states that a reach retreats horizontally at a rate that does not depend on its slope: the measured retreat rate of the steep reach in each rock must equal `K * A^m` within 10 %. If the solver is given n other than 1, the slopes of the two rocks must instead meet the paper's continuity relation for flat-lying layers within 10 %.
- **T2 direction.** A layered block drained to one edge, run once square to the grid and once with the edge and the layers turned by atan(4/7), must give the same relief and the same drainage density within 15 %, and the turned run's valleys must not line up with the grid.
- **T3 time and mass on the world.** The whole-world passes fit the build budget of R13 and their mass budget closes within 0.1 %.

*Local passes (steps 1.7 and 1.8).* Run on the four windows of the Dead Horse Point tile frozen in appendix B, at the level's cell size, with the plateau column. The column is fixed to the real tile by one published contact elevation; if none can be cited, it is fitted to the tile's main cliff band and the report says so. The cliff measures are area over 60 degrees, cliff line per km2, and the largest steep share in a 15 m height bin.

- **L1 fixed point.** Real ground is already the product of these processes. The pass applied to the real tile must change each cliff measure by less than 15 % and the heights by less than half a cell RMS, on every window.
- **L2 repair.** The real tile is averaged to the parent's cell size and drawn back by the model; for this test only, the parent comes from the truth, because it tests the pass and not the model. After the pass, on at least three of four windows, every cliff measure must lie within 0.67 to 1.5 times the real value, and none that was inside may have left.
- **L3 local and in time.** The order test gives zero difference, the pass conserves volume within 0.1 %, and a block takes at most twice the median of appendix B.

Alarms and tests only say "not ready". They never say that ground looks right; that is the owner's ruling at G1. If the owner fails G1, the owner's defect list is the next attempt's target. Three failed judgments end in a stop report.

### M2. Measure what stands on Pilgrim's canonical world (binding from 3 Dec, 10:28)

The owner chose this on 3 Dec ("Measure Pilgrim's world") over building M1 on `yomi_prime`. M1 above stays suspended. The world is `~/Code/Pilgrim/build/terrain-diffusion/world-r77-real`, drawn by Pilgrim's own runtime and offline tools as the game draws it. Nothing in Pilgrim is edited, committed or built; Godot is not opened. Outputs go to `build/atlas/m2/` here. No ground is changed anywhere, and no solver is written.

| Step | Work | Exit evidence |
|---|---|---|
| 2.A | **What runs.** From Pilgrim's code: for each layer (world bake, 240 m, 30 m, 7.5 m, walking levels, run-time erosion, water and river beds, caves, 3D rock) which model and which physics run, in what order, with file references. | One page, `docs/pilgrim_stack_today.md`, naming what was read and what was not |
| 2.B | **Where to measure.** Which real places of the world have 1 m lidar already on this disk, with world coordinates and how real each cell is. The rule that fixes places and windows is written in the run log before any picture is made. | Table of places; the rule |
| 2.C | **Ground against lidar.** At each place the game's ground from Pilgrim's offline ground tool beside the lidar of the same place: hillshade pairs at the same cell size and extent, level by level, with erosion on and off where a switch exists. | The pairs, at most 4 terrains per image; a table of the measures used, which only say where to look |
| 2.D | **Hollow ground and water.** At one karst place and one coast or volcanic place: the cave network, its openings, where surface water sinks and returns, and whether surface karst forms and caves line up. | Pictures and counts |
| 2.E | **The gap list.** By landform kind: what still looks wrong, most serious first, with its picture and the layer it comes from; then a proposal for the next milestone and for where its code should live. I post "MEASUREMENT READY FOR JUDGMENT" and stop. | The owner's ruling |

I stop and report if a tool needs a build that does not exist, writes inside Pilgrim, or needs a download.

### M3. Cliffs at Dead Horse Point, on Pilgrim's world (binding from 3 Dec, 11:06)

The owner chose this on 3 Dec after the measurement of M2 (`docs/evidence/2026-12-03-atlas-m2/README.md`): at Dead Horse Point the game's ground has 4.0 % of its area over 45 degrees at 7.5 m where the lidar has 10.9 %, the form is already lost at 30 m, and no physics reads rock near the eye. M3 adds that physics as local passes beside the models, on Pilgrim's world, and stops for judgment. M1 stays suspended; M3 takes its steps 1.7 and 1.8 to the world the owner named.

**The world and the path.** `~/Code/Pilgrim/build/terrain-diffusion/world-r77-real`, drawn by Pilgrim's own runtime library as the game calls it: the copy of the build of 3 Dec 09:59 in `build/atlas/m2/bin` with the launch settings frozen beside it (hashes and settings in the M2 evidence folder). The models are Pilgrim's exported ones (`lv30-v2-karst`, `lv75-v2-karst`, `lv-walk-v2`), as they are (R7 stage A). The slice's chain is: the game's 30 m ground, a local pass, the 7.5 m model, a local pass, the 1.875 m model, a local pass, the 0.47 m model. One switch turns every pass off, and with it off the chain gives M2's ground.

**Where the code lives.** Here, in this repository, behind the call shape of Pilgrim's levels (a cell's ground in, the same cell's ground out), so that it can be moved into `runtime/tdrt` after the owner has judged it. Nothing in Pilgrim is edited, committed or built, Godot is not opened, and the move itself is not part of M3. Outputs and scratch go to `build/atlas/m3/`.

**Rules as they apply here.** R1, R2, R4, R5, R7 stage A, R8 to R12 as written. R3: the world is Pilgrim's and is not written; nothing finer than its stored levels is stored; the same world coordinates give the same ground whichever cell is drawn first. R6: real and game ground go through one job, and the place and window are those M2 fixed (window corner x 6,529,530 m, z 3,223,110 m; 3.84 km). R13: a block is the game's own cell at each level, and a cell with its pass may take at most twice the model call's time measured and frozen in step 3.1. Reading sources on the web is allowed; saving a file from the web needs the owner's approval.

| Step | Work | Exit evidence |
|---|---|---|
| 3.1 | **The chain on the game's own cells, and the budgets.** The M2 harness is laid on the game's cell lattice at each level, with the game's fade between cells (read from `yomi_td_erosion_exec.h`), and given one place for a local pass after each model call. Order test and shift test (the window moved by +1,680 m, +2,640 m) with the passes off. Model call times per cell frozen in appendix B as the block budgets. | Zero difference to M2's models at the cell centres, or the difference explained; the two tests; the frozen times |
| 3.2 | **Real rock under real ground.** For cells that show real Earth, the rock is the real rock of that place: the structure function is read in the real place's coordinates (latitude, longitude, height above sea level, through the world's table of places and the piece's lift). For M3 it holds one district, the canyon country around Moab: units, thicknesses, which stand as cliffs and which lie back (the two classes of Ward, Berlin & Anderson 2011), one contact elevation and any regional dip, each from a published source read before coding and cited. It covers every real cell inside the cited map area, never a window. | The column with its sources; on the lidar tile, the share of ground over 60 degrees that falls in cliff-forming units, and a hillshade with the contacts drawn; what could not be cited |
| 3.3 | **Local pass at 30 m: scarps at outcrops.** Where cliff-forming rock meets the surface of the 30 m ground, the face steepens and the rock taken lies below it at its angle of rest. Tests L1 to L3 first. | Hillshade pairs at 30 m, lidar beside game, pass off and on; the tests' report; cell time; my defect list |
| 3.4 | **Local pass at 7.5 m and 1.875 m: cliffs, benches, talus.** Cliff-forming beds stand as faces, slope-forming beds lie back, talus rests at its angle, all placed by the rock of step 3.2. Rules from Ward, Berlin & Anderson 2011, read again before coding. Tests L1 to L3 first, at 7.5 m and at 1.875 m. The same pass is run at 0.47 m and shown; lidar at 1 m cannot test it. The stop rule is most likely to apply here. | Pairs at one pixel a cell, lidar beside game, pass off and on; the tests' report; level agreement table; cell times; my defect list |
| 3.5 | **The whole chain, and a place the passes never saw.** Dead Horse Point through every level with the passes on, by the ordinary cell path. Arches, in the same district and used in no test, drawn the same way. The other five places of M2 drawn with the switch on: outside the district their ground must not change. One more run of Dead Horse Point with the models told "canyon" in place of the world's "badlands", shown beside the first for the owner to rule on; both runs logged. | The sheets; order and shift tests with the passes on; all cell times against the budgets |
| 3.6 | **Gate G3.** The evidence pack below. I post "G3 READY FOR JUDGMENT" and stop. | The owner's ruling |

**Tests.** L1 to L3 as written under M1, with three changes: the rock is that of step 3.2; the model that draws the parent back in L2 is Pilgrim's; the time limit of L3 is the budget frozen in step 3.1. The windows are the four of the Dead Horse Point tile frozen in appendix B. Alarms and tests only say "not ready".

**Evidence pack at G3** (section 8, with these readings): 1 and 3, pairs of lidar and game at 30 m, 7.5 m and 1.875 m, one pixel a cell from 7.5 m down, pass off and on, at most four terrains an image, and one clay render pair from the framing function; 2, the blind sheet of the same; 4, the alarm table of appendix B against the window; 5, the lint ledger for the files of the passes; 6, the shift test; 7, run log and deviations table; 8, L1 to L3 for each pass; 9, what each model call was told; 9a, cell times against the budgets, and the order test; 10, commits; 11, my defects, most serious first. Item 8a (the volume) does not apply.

**Not in M3.** Overhangs, alcoves and any 3D rock on the face. Karst, caves and water. The world's rock and landform labels, its climate, its 240 m ground. Any change to a model. The move into Pilgrim's runtime. The game's own steps after its models (river carve, talus and rock maps, overhangs) are not in the chain, and the gate's pictures say so.

**Stop and report** if: the copied build or the world's files change or are lost (rebuilding needs Pilgrim, which M3 may not build); a source for the rock cannot be read without saving a file; a pass cannot meet its budget; a step fails three attempts; anything needs the owner's approval.

### Later milestones (locked)

Next after M3, on the owner's word: karst with its caves on Pilgrim's world (surface sinks that are the cave grower's inlets), which first needs the cave network measured, by Pilgrim's headless cave check or an offline cave bench there; then true 3D rock on the canyon face. What follows was written for `yomi_prime` and stands until the owner rules on it.

First, whole-world tectonics: uplift, faults, folds and basins from one model, in place of the world builder's noise fields, with the rock structure that goes with them. It changes the ground under every panel. Then, by province, each through every layer of `docs/terrain_stack.md`: 4A fjord; 3A caldera; 1A karst, after the owner chooses cockpit or tower karst; 5A dunes; 5B fan and delta; then true 3D rock (distance field, sparse storage, dual contouring) for 2A's near wall, 2B, 4B, 6A, 6B, 1B and 3B; then Plate 0. R13 binds every one of them: each addendum must say what runs at world build, what runs on the request path, and what both cost. A milestone starts only after the owner has passed the previous gate and approved a one-page addendum: reference tile, framing, alarms, mechanism with sources, canonical tests, known gaps. Reference tiles not on disk (Lake Chelan, Glacier NP, White Sands, Devils Tower, Shiprock) need the owner's go-ahead to download.

## 7. Not in this contract

Training, distillation, export and Colab, until the owner unlocks stage B of R7. A river or other basin-wide solver on the request path. Any solver run for one panel or window. Downloads. Whole-world tectonics and the 960 m province layout, which is still built from noise and is recorded as lint debt until its own milestone. Every panel other than 2A. Scores.

## 8. Evidence pack at a gate

All of it is posted in the conversation and committed under `docs/evidence/<date>-atlas-<gate>/`.

1. **Labelled sheet.** Two views from the framing function, real beside panel, four terrains in one image.
2. **Blind sheet.** The same images with no labels, sides set by a logged random draw, key in a separate `*_key.txt`.
3. **Top-down hillshades.** Real and panel at 1 m and at 30 m, lit from NW 315 degrees, same extent, plus one 4x nearest-neighbour close-up pair.
4. **Alarm table.** Frozen real values against the panel, with every alarm outside its band named.
5. **Lint ledger.** Zero untagged calls on the panel's path; debt count elsewhere.
6. **Shift test.** The two hillshades of the overlap and the height difference by level.
7. **Run log and deviations table.** Levels, cells, model years, steps, constants with sources, wall time, peak memory, threads.
8. **Test and exam reports.** T0 to T3 and L1 to L3 for each pass, and the exam of step 1.4.
8a. **The volume.** Clay renders of the 3D alcove from the framing rule, its process and source, and its mesh checks.
9. **Cascade input table.** Required against passed, for every net call.
9a. **Timing table.** Build, block and volume times against the budgets of R13, and the order test.
10. **Commits.** Hashes on `atlas/takeover`, pushed.
11. **Defects.** What still looks wrong to me, most serious first. No score.

## 9. Stop report

I post one when a precondition fails, a step fails three attempts, something needs the owner's approval, the machine or disk is at risk, or a file changes under me. It states: the step; each attempt with its evidence; what the failure means for the plan; the options, with my recommendation; and the state of the branch. A stop report is a correct outcome of this contract. After posting it I wait.

## 10. State across sessions

`docs/atlas_status.md` holds: the current step; closed steps with links to their evidence; attempts used per step; frozen values; open questions for the owner; the next action. It is updated and committed at every step exit. The run log (`build/atlas/run_log.md`, copied into each gate's evidence) records every run made for a gate, including the failed ones. Every session starts by reading this contract and the status file and running `git status`.

## 11. Risks known at the second rewrite

- **A bounded local pass may not make a convincing cliff.** The long-run cliff solver failed its published test on 2 Dec and the cause was never found. Starting from the models' ground is an easier problem, and it is untried. This is the largest risk.
- **The models round what physics sharpens.** Each finer model takes the corrected parent; if it softens the faces again, every level has to repair them again, at a cost.
- **The 30 m model on physics-made ground.** It draws scarps from real 240 m ground at the one site tested. Whether it does from a river solver's output is not known.
- **The world's canyon is not the reference's.** At the pin the world's canyon exposes about 1,000 m of section and the 10 km square has 1,290 m of relief; Dead Horse Point has about 710 m. Either the owner accepts a deeper canyon judged for its forms, or approves another pin, or step 1.6 rebuilds the province far enough to change it.
- **The plateau top is level while the beds dip,** so it cuts across about 415 m of section in 13 km. Step 1.6 has to face that.
- **A whole-world river pass touches every province,** and outside the plateau the structure function still returns invented repeating beds. Everything stays behind its switch until the owner has judged G1.
- **D8 routing** stripes a plane (seen in T0); T2 is there to catch it on the world.
- **Mean height between levels.** A local pass moves rock inside a block, and the stored world layers are not updated on request.
- **3D rock has no published test I have read.** Step 1.9 starts by finding one.
- **Size.** The slice is seven steps of new physics. The stop rule applies to each.
- **Pace.** I am slower than the previous agent and have hit a usage limit once. The status file is what makes a pause resumable.

## Appendix A. Keep and delete at M0

Line numbers are as read on 2 Dec at about 19:30 and will have moved.

(Since changed: `physics/nested_state.py` was deleted at step 1.2 and `yomi_cliff_bench.h` at step 1.3 of the first rewrite. Both are in git history.)

**Keep:** `stage_f/pure_renderer.py`; `stage_f/download_3dep_1m.py` and the nine tiles; the native solvers and the 6-thread caps (`yomi_cliff_bench.h`, `yomi_glacial.h`, `yomi_aeolian.h`, `yomi_sgt.h`, `yomi_common.h`); `refine_canyon_nested` in `physics/nested_state.py`, without its unit column and with its constants treated as untested; `physics/ksh_dunes.py`; the solvers in `physics/fan_delta.py`; `run_bingham_lava_flows`; `physics/basalt_columns.py`; `volumetric/caves/dual_contour.py`.

**Delete (constructed geometry):**

- `physics/karst_surface.py`: the seeded hill centres (259-282), the constructed bedrock surface and its steering field (292), the blend to a flat level. The dissolution step stays.
- `physics/caldera_lava.py`: the cosine ring-fault outline (222-226), the embayments (209-219), the rim asymmetry (233-237), the trenches with sine meanders (256-270), the chute and fan masks (296-304), the island cone and bowl (340-348), the percentile lake level. The lava solver stays.
- `stage_f/yomi_prime_caverns.py`: the whole file (1B, 2B, 3B).
- `physics/seacave_robocop.py`: the analytic headland (168-170) and its joints. In `stage_f/yomi_prime_atlas.py`: the ramp it is welded to (about 249). The notch rule stays.
- `physics/arch_martel.py`: the analytic fin (168-170), the ledges (265-266), the joint planes (268-269), the placed debris. The stress solver stays.
- `stage_f/yomi_prime_atlas.py`: the flattening of the 240 m ring on plate 1 (97-100), the percentile water level on 4A, the metrics in captions.

**Listed, untouched until their own milestone, and not presented as results:** `physics/glacial_fjord.py` (run about a tenth of the planned model time with scaled constants, a high-pass graft, a percentile snowline); plate 5A (saturation length 30 m instead of about 0.9 m; a sand patch feathered onto the world); `physics/fan_delta.py` (a hand-cut feeder channel); the cooling law in `physics/caldera_lava.py`.

## Appendix B. Frozen values

Completed at M0 steps 0.4 and 0.5.

- **Utah pin candidates on disk:** (104600, 127000) in `stage_f/yomi_prime_atlas.py` and (100290, 123862) in `stage_f/pure_renderer.py`. M0 keeps the first as the centre of the plateau window. The viewpoint inside it is chosen by the framing function at step 1.6 and then frozen.
- **2A alarms measured on Dead Horse Point at 10 m on 2 Dec:** 34 to 38% of area under 10 degrees; 24 to 28% between 25 and 40; 4 to 5% over 60; median slope 18 to 20 degrees; 610 to 640 m of relief in 3.84 km. From the literature: debris slopes under cliffs at 34 to 38 degrees.
- **Frozen at step 1.3 of the rewrite (3 Dec, 09:31), measured by `python stage_f/atlas_timing.py budgets`** at 6 threads: the world answers requests 2.85 s after the first import, and reading the whole world at 240 m (640 x 640 cells) takes 5.22 s, so the world build stands at 8.07 s of the 30 s budget. Block times are for one 256 x 256 block at nine fixed places (eight above sea level). "Cold" starts with every tile cache empty, so it includes all coarser levels; "warm" is the next block to the east. A second run gave the same medians within 1 %. The limit of rule R13 is 1.10 times the median of the 2A path.

| Cell (m) | 2A path: cold median (s) | cold max (s) | warm median (s) | warm max (s) | Default path: cold median (s) | warm median (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 30 | 0.849 | 1.114 | 0.176 | 0.34 | 0.849 | 0.173 |
| 7.5 | 1.118 | 1.497 | 0.135 | 0.448 | 1.131 | 0.137 |
| 1.875 | 1.324 | 1.792 | 0.102 | 0.338 | 1.332 | 0.103 |
| 0.46875 | 1.523 | 2.04 | 0.102 | 0.306 | 1.542 | 0.104 |

- **Frozen at step 0.4 (2 Dec), measured by `stage_f/atlas_alarms.py real2a`:** the Dead Horse Point 1 m tile, four non-overlapping 3.84 km windows on a centred 2 x 2 grid, at 1 m cells and averaged to 10 m cells. Each cell of the table is the lowest to the highest of the four windows. A panel is measured on one 3.84 km window centred on its viewpoint. Steep means 50 degrees or more; a cliff piece is a connected area of 60 degrees or more.

| Alarm | 1 m cells | 10 m cells |
|---|---:|---:|
| Relief (m) | 527 to 667 | 526 to 667 |
| Median slope (deg) | 10.5 to 18.4 | 8.6 to 19.9 |
| Area under 10 deg (%) | 34.5 to 48.8 | 34.0 to 52.9 |
| Area 10 to 25 deg (%) | 21.0 to 29.6 | 16.3 to 27.6 |
| Area 25 to 40 deg (%) | 19.5 to 23.8 | 18.7 to 26.0 |
| Area 40 to 60 deg (%) | 6.5 to 8.7 | 6.7 to 11.5 |
| Area over 60 deg (%) | 4.0 to 6.1 | 2.3 to 4.3 |
| Cliff line (km per km2) | 13.1 to 27.1 | 1.8 to 3.1 |
| Cliff piece height, area median (m) | 52 to 179 | 167 to 197 |
| Cliff piece height, area 90th percentile (m) | 196 to 217 | 196 to 234 |
| Largest steep share in a 15 m height bin | 0.31 to 0.55 | 0.42 to 0.72 |
| Separate steep height bands | 1 to 5 | 1 to 3 |
| RMS height, wavelengths 2-4 m (m) | 0.32 to 0.42 | n/a |
| RMS height, wavelengths 4-8 m (m) | 0.63 to 0.80 | n/a |
| RMS height, wavelengths 8-16 m (m) | 1.13 to 1.38 | n/a |
| RMS height, wavelengths 16-32 m (m) | 1.99 to 2.27 | n/a |
| RMS height, wavelengths 32-64 m (m) | 3.41 to 3.93 | 3.17 to 3.64 |
| RMS height, wavelengths 64-128 m (m) | 5.83 to 6.98 | 5.72 to 6.85 |
| RMS height, wavelengths 128-256 m (m) | 9.39 to 11.92 | 9.33 to 11.86 |

## Changes

- 2 Dec 2026: first version.
- 2 Dec 2026, step 0.2: moved from `build/review_2026-12-02/04_takeover_contract.md` to `docs/atlas_contract.md`; background paths updated. P2 was met by the owner choosing "Snapshot approved" in a question dialog; the snapshot is commit `12d7406`. No term changed.
- 2 Dec 2026, step 0.4: appendix B alarm table frozen. The window is a fixed 3.84 km square, not the camera's footprint as first written, so that real and synthetic are measured over the same shape of ground. No term relaxed.
- 2 Dec 2026, step 0.6: the appendix A deletions are done, one commit per file. Three things were read more widely than the appendix lists, each in the direction of deleting more: (1) in `physics/seacave_robocop.py` and `physics/arch_martel.py` no separable solver existed, because the cave vault and the arch opening were themselves cut from formulas; what stays is two short rules in each file, with constants as found and not yet checked against their papers; (2) the hand-placed cameras and percentile heights of panels 1A and 3A went with their builders, and both panels now use the framing rule; (3) `stage_f/atlas_sheet.py` was started here instead of at step 0.7, because 1A and 3A need the same framed world view that the 2A sheets use. More constructed ground was found in the atlas script than appendix A lists. It is not deleted now and joins the "listed, untouched" set: the 5B coast and mountains (`_coast_mtn_field`: a sine shoreline, a Gaussian gorge, mountains taken from near the fjord pin and scaled by 0.72), the 6B apron under the basalt columns, the starting sand of 5A, and the shelf taper of plate 0 (`_taper_continent_organic_shelf` in `stage_f/yomi_prime_map.py`). Every plate other than 1A and 3A still has a hand-placed camera. The renderer's horizontal cone test was replaced by a projected frame test, and ground outside the frame now casts shadows from one explicit coarser grid. No term relaxed.
- 2 Dec 2026, step 1.1: the rock column is in the world's lithology settings with one datum, and both old columns are deleted. Three points fall short of, or go beyond, the step as written. (1) Erodibility, the cliff flag and the weathering rates are carried by two rock classes taken from Table III of Ward, Berlin & Anderson 2011, not by a number per unit; joint spacing and parting are fields of each unit and are unset, because no source for them has been read. (2) Plate 2A of the atlas script is now a placeholder, and the hand-camera proof driver in `physics/nested_state.py` is deleted, because both depended on the deleted column and its percentile anchor; step 1.5 rebuilds 2A from world state. (3) The repeating invented beds in `physics/native/yomi_lithology.h` stay, tagged as invented, because the frozen 960 m world was built with their hardness. A deviations table was started at `docs/atlas_deviations.md`. No term relaxed.
- 2 Dec 2026, step 1.2: the cascade call check found mismatches in the beds channel, the drainage plane, two clamps, the second-pass amount, the family told to the nets and the tiling of the parent-fed calls. They are fixed behind one streamer switch, `as_trained_inputs`, which the 2A path turns on and which is off by default so that no other panel's ground changes before the owner has judged G1. Reversal of appendix A: `physics/nested_state.py` (`refine_canyon_nested`) is deleted instead of kept, because its tiling, its beds callback, its forced family and its edge blending could not meet R3 and R7; refined levels are now stored by world position (`set_refined`) and finer levels come from the ordinary tile path. `upsample_parent_75` and `upsample_parent_walk` stay for panel 4A only. No term relaxed.
- 2 Dec 2026, rewrite around real-time generation. At 22:22, during attempt 1 of the first version's step 1.3, the owner asked "So what's the point of long bakes if we need to be able to generate in real time". I stopped and offered three options; the owner answered "1": rewrite the contract around real-time generation. What changed: section 1 now says the product is a generator; R13 (real time) is new, with a world-build budget and a request-path budget; R2 names the two places a landform may come from; R3 allows stored state only at whole-world levels; R4 confines solvers to world build; R7 has a stage A (as trained, with the beds channel filled from the lithology only if an exam on real ground allows it) and a locked stage B (retraining by warm-start expansion, which needs the owner's written go-ahead); M1 is replaced from step 1.3 on and now ends at step 1.7. Dropped: the explicit cliff solver and its tests T1 to T5 (attempt 1: T0 passed, T1 failed for both failure rules, four of eleven runs stopped unfinished, cause not diagnosed), the 30 m solver pass, the stored 30 m window, and the physics pass after each net. This relaxes one term of the first version (R7's "no new conditioning signal" becomes "none without the owner's go-ahead") and tightens the rest. The owner's "1" approved the rewrite. It did not approve any training.
- 3 Dec 2026, step 1.3 of the rewrite: the offline cliff solvers are deleted and the block times are frozen in appendix B. The timing script draws its cold blocks with every cache empty, so its 7.5 m and finer figures are higher than the single timings quoted in R13 (0.65 s and 0.37 s), which were taken with coarser levels already drawn. The frozen table is the reference from here on. No term changed.
- 3 Dec 2026, second rewrite: the unified stack. After the step 1.4 exam I proposed going on with coarse-ground physics only. The owner answered that fine ground physics is also needed "for the things the models can't do well like cliffs and a volumetric world", that it is "supposed to be mixed at many different layers of detail", that at world scale "tectonic and other stuff would be important", and "we need a full unified stack"; and then "Yes" to writing the design page and replacing the milestone with a canyon vertical slice. What changed: `docs/terrain_stack.md` is new and is the design this contract serves; section 1; R2 and R4 allow a local pass on the request path; R7 keeps the beds channel dropped on the exam's evidence; R13 has three classes (build, block, volume) and the block budget is now twice the frozen time instead of 1.10 times; M1 is the canyon vertical slice with steps 1.5 to 1.11 and tests L1 to L3 for local passes; step 1.4 is closed by this change with its unrun parts named; whole-world tectonics is the first later milestone. Relaxed: the block budget, and the ban on physics below the world scale. Not approved: training, downloads, any change to another panel's ground before G1.
- 3 Dec 2026, 10:19: milestone M1 suspended, see the notice at the top. The owner named two things the second rewrite left out: karst, caves and the water network as part of the stack, and Pilgrim's canonical world (`world-r77-real`) as the world to prove it on. Until then I had worked only on `yomi_prime` and had not read Pilgrim's runtime, which already erodes, routes water, cuts river beds and grows caves at run time. `docs/terrain_stack.md` now has both. Nothing relaxed; no step started; nothing in Pilgrim was changed.
- 3 Dec 2026, 10:28: milestone M2 added. The owner started a goal run with the M1 prompt I had already withdrawn; I asked which was meant, and the owner chose "Measure Pilgrim's world (Recommended)". M1 stays suspended. Nothing relaxed.
- 3 Dec 2026, 11:06: milestone M3 added. M2 ended at 10:55 with a gap list and one part not done (the cave network, which only the game can draw). The goal run still named M1; I posted a stop report with three options and the owner answered "1": replace the goal, and take cliffs at Dead Horse Point on Pilgrim's world as the next milestone, with the code written here first. M3 carries M1's steps 1.7 and 1.8 and tests L1 to L3 to that world. New in it: a block is the game's own cell and its budget is twice Pilgrim's model call; real cells take their rock from the real place; the 3D alcove of step 1.9 is left to a later milestone. Nothing relaxed.
