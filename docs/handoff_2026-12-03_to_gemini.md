# Handoff to Gemini: yomi-terrain, branch `atlas/takeover`, 3 Dec 2026

Written by Claude at the owner's request, on being taken off the work. Read section 3 before trusting anything else I wrote in this repository: several of my conclusions were wrong and the owner had to correct them.

## 1. What the owner wants

In the owner's words, across this session:

- "we're not training a better 30m model, our models have capped out in what they can do, and given the right input they can do excellent."
- "no dont work inside pilgrims repo, we need to take its world ourselves and work on the upgraded version of it."
- The unified world and physics "are meant to compliment the gaps that the models have by giving them better data to draw from, and supplement what they're simply incapable of."
- "We just showed that given the proper input 30m beats copernicus."
- Open questions the owner asked last: whether the v5 models are better than v2; whether results improve further with better data; how to approach non-Earth locations, where data of that quality does not exist.

So: no retraining. The job is the input the models are given, on Pilgrim's canonical world (`world-r77-real`), taken into this repository and upgraded here. Physics supplies better input and what the models cannot do. Judged by eye at native size against real lidar.

## 2. What is established, with where to check it

All evidence is in `docs/evidence/2026-12-03-atlas-m2/` (README, sheets, JSON, the scripts that made them). Read the README from the bottom up: the later sections correct the earlier ones.

1. **The 30 m models were trained and examined on 240 m ground that is the exact 8 by 8 mean of 30 m ground.** Pilgrim `runtime/tdrt/tools/train/lv30_data.py` lines 184-185 and 371; `exam30.py` uses the same packing. The exam scored statistics only (amount, bands, KID, slope shares), never height error.
2. **Pilgrim's world store holds softer 240 m ground for Earth.** `bake_skeleton240.py` (`cmd_earth`) reads `cop240_global.tif` (30 m tiles averaged onto 8 arc-second pixels, rounded to whole metres) bilinearly, one point a cell. Pilgrim's runtime tells the model blur 0 on Earth.
3. **Fed the store, the 30 m model loses 20 to 45 % of its relief under 240 m; fed exact means, it draws the right amount.** `in240.json`, `lv30cue.json`, `exam_dhp.json`. From the actual store files at four lidar places (`python stage_f/world_store240.py check`): relief against lidar 0.68 to 0.77 from the old layer, 0.95 to 1.02 from the rebaked blocks.
4. **At native size (1 pixel a cell, the model's 7.68 km tile) the 30 m model fed exact means reads as the real place.** Sheets `examway_*_1.jpg`, `exam_*.jpg`. The owner's judgment: this beats Copernicus.
5. **v2-karst, v2 plain and v5 are within a few percent of each other at 30 m** on every measure I took (`lv30race.json`, `exam_redo.json`, `exam_dhp.json`). Not compared fairly at 7.5 m or 1.875 m.
6. **This repository's streamer loads the v2-karst 30 m export by default** (`stage_f/infinite_streamer.py`, `lv30_ane_dir`), not v5. Pass `lv30_ane_dir=` to choose. The 7.5 m and walking defaults are v5.
7. **The old store holds open sea beyond the 30 m tiles near -32,768 m** (the mosaic's no-data value plus the piece's lift). About 150,000 tiles of the first 3,400 blocks baked.
8. **The 30 m tiles in Pilgrim's `build/sources-1920/earth30` are already canopy-corrected** (tag `BARE_EARTH`, `bare-earth.json`), int16 at 0.5 m, with 136 drain-correction tiles in `earth30/drain`.

## 3. What I got wrong, and what not to trust

- **My last claim, which the owner rejected:** that real Copernicus 30 m on real cells would give better 7.5 m and 1.875 m ground than the 30 m model. I never ran the proper cascade (exact-mean 240 m, then the 30 m model, then the 7.5 m and walking models) and compared it at native size. The numbers I leaned on (`bakeoff.json`, `parent30.json`, `chain240.json`) come from runs where the finer models were fed Copernicus 30 m directly, or the 30 m model was fed the soft store with a smoothing pass on. They do not support the claim. **Do not repeat it. Run the cascade (section 5, step 2).**
- **I blamed the 30 m model for lost cliffs** ("from 240 m the 30 m model does not recover what 240 m cannot hold"). Wrong: the input was soft.
- **I labelled the v2-karst 30 m export "v5"** in `chain240.json`, the `chain240_*` and `in240_*` sheets and two README sections.
- **I showed 30 m pictures enlarged to 4 pixels a cell on a 3.84 km crop** (`lv30race_*`, `lv30cue_*`), which made a good model look bad. Native size is 1 pixel a cell.
- **The streamer ran a smoothing and bench-adding pass after the 30 m model** on canyon-type ground in all my streamer runs before commit `b47d93b` (it moved Dead Horse Point by up to 27 m). It is deleted now.
- **Milestone M3 in `docs/atlas_contract.md` (a physics pass after each model to make cliffs) rests on the wrong diagnosis.** Do not start it. The contract and `docs/terrain_stack.md` predate everything in section 2.
- **`docs/pilgrim_stack_today.md` has known errors** (listed in the README's first addendum) that I did not fix.
- **Faults in `stage_f/atlas_pilgrim.py` that I did not fix:** the hillshade's light comes from the lattice's lower left (sign error; same in every panel); lidar "at 7.5 m" is averaged over 8 m blocks; the 0.47 m level was run on 1,024 cells, not the game's 448; the water measure does not mask lakes; its `copernicus()` reader ignores the drain corrections.
- **Things I stated from the scouts' reading of Pilgrim's code without re-reading them myself:** that Pilgrim's runtime matches training channel by channel; that it tells blur 0 on Earth; the stretch of Earth by the world's mapping (a cell covering 5.9 to 8.1 km).
- **Unexplained:** an 11 m difference at Death Valley between the streamer's 30 m tile and my direct call of the model.
- **My process cost the owner time:** a contract, milestones and status pages before any terrain improved. The owner does not want that ceremony.

## 4. State of the repository and the world

- Branch `atlas/takeover`, pushed. `main` untouched. Nothing in `~/Code/Pilgrim` was changed; it was only read.
- **Our copy of the world:** `build/world/world-r77-real` (ignored by git), an APFS clone of Pilgrim's world taken at Pilgrim commit `bbd7ff8ec`. It costs disk only where files are rewritten.
- **The rebake** (`python stage_f/world_store240.py bake`, approved by the owner): writes `skeleton240/real_exact/`, Earth's 240 m cells as exact 8 by 8 means of the 30 m tiles on the world's own lattice (`real30.npy`'s per-cell axes, as Pilgrim's Earth bake uses), sea 0, land lifted by the piece's lift; other bodies' tiles are carried over unchanged. **At the time of writing (12:56) it was running: 3,400 of 9,082 blocks.** It is resumable: run the same command again and it bakes only the blocks not yet written. Progress is in `build/atlas/store240/bake.log` and `real_exact/bake_log.jsonl`. See the last section of this file for its final state.
- **Not yet done:** `python stage_f/world_store240.py swap` (moves the old layer to `real_pilgrim/` and the new one to `real/`, cloning the blocks with no Earth tile) and the check after it.
- Disk: about 381 GiB free of 1,858. The owner's rule is to keep 1 TB free, so the disk is already under it; ask before any download or large copy. The new layer will be about 5 GB.

## 5. What is not done, in the order I would do it

1. Let the rebake finish, run `swap`, run `check` (four lidar places, old layer against new).
2. **The proper cascade, which I never ran:** from the rebaked store, 240 m to the 30 m model to the 7.5 m model to the walking model, at the lidar places, beside lidar at each level at native size. Run the finer levels with both sets (Pilgrim's `lv75-v2-karst-models` and `lv-walk-v2-models`; this repository's `lv75_v5_pure_s1_dyn` and `lv_walk_v5_s1_dyn`) through one runtime with the same seed and inputs, so the v2 against v5 question gets a fair answer. This is what the owner means by "the proper cascade".
3. Make this repository's streamer serve the copied world from the store. Today its ground source is a fixed array (`sample_240_patch` reads `earth.h240` with non-negative indices); `world_store240.read_cells` reads the store by world cell index.
4. The owner's question on better data. Candidates I named, none tested: the world's 240 m rivers as the model's drainage input (today drainage is computed inside each 15 km box); the landform labels at real places, which are often wrong (Dead Horse Point is told badlands on shale); Death Valley's pan, blended with planned ground and 39 m too high.
5. The owner's question on non-Earth ground. What the world holds: Mars from a 200 m map (soft; Pilgrim tells the model blur 0.75), Venus, Pluto and the Moon from the 240 m model over 7.68 km plan cells. A measure that needs no lidar: compare each source's 240 m ground with real exact-mean 240 m (sharpness, slope spread, valley spacing), then judge the 30 m level drawn from it. The v2 exports have a blur input (trained at 0.20 to 0.75 cells); on Earth's soft store 0.45 restored the amount of relief, 0.30 did almost nothing and 0.60 doubled it (`lv30cue.json`). v5 has that input zeroed.

## 6. The owner's rules that bit me

- `AGENTS.md` is binding; the owner's newest message outranks it.
- Pictures at native size, at most four terrains an image, inline in chat as JPEG under 2 MB, beside real lidar. A summary number decides nothing.
- Do not claim what a run did not show. Say which sheets you looked at.
- No training, no Colab, no work inside Pilgrim, no Godot.
- Commits by file on `atlas/takeover`, pushed after each batch.
- Machine: at most 6 threads a process, one heavy job at a time. Interpreter: `/Users/krisalberic/Code/Pilgrim/build/td-venv/bin/python`.

## 7. Files

| File | What it is |
|---|---|
| `stage_f/world_store240.py` | The 240 m store's reader, the Earth rebake, `swap`, `check`. |
| `stage_f/infinite_streamer.py` | The streamer; `_get_30_tile` is the 30 m level. |
| `stage_f/atlas_pilgrim.py` | My measuring tool against Pilgrim's world (faults listed in section 3). |
| `docs/evidence/2026-12-03-atlas-m2/` | All evidence. `exam_redo.py`, `exam_dhp.py`, `lv30cue.py`, `lv30race.py`, `in240.py` are the scripts; they were run from `build/atlas/m2/run/` and import each other from there. |
| `build/atlas/m2/` | Scratch: lidar squares (`level30/<place>/real30.npy`, `near/<place>/real_*.npy`), drawn grounds. |
| `build/stage_f_fixtures/exam30_windows.npz` | The 30 m exam's 31 held-out windows. |
| `docs/atlas_contract.md`, `docs/atlas_status.md`, `docs/terrain_stack.md`, `docs/pilgrim_stack_today.md` | My earlier documents. Superseded where they disagree with section 2. |

## 8. What I would ask you to check first

- Whether `world_store240.py`'s places for the 30 m points match where Pilgrim's runtime believes a store cell is (I used the cell's own axes from `real30.npy`, as `cmd_earth` does; Pilgrim's Mars bake interpolates between cell centres instead).
- Whether writing sea as 0 where the old store held the no-data value is right for this world, or whether those cells should hold the plan's sea floor.
- Whether "exact mean of bilinear 30 m points" is close enough to training's packing (GDAL average onto UTM, spike and pit cleaning in `clean_cop30`). At four places it was.

## 9. Final state of the rebake

(Filled in when the run ends.)
