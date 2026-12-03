> [!WARNING]
> **PARTIALLY SUPERSEDED (3 Dec 2026).** Sections claiming the 30 m model cannot recover cliffs from 240 m were based on Pilgrim's softened `cop240_global.tif` store and a now-deleted post-pass. See [docs/atlas_status.md](atlas_status.md) for the active plan.

# The unified terrain stack

Written 3 Dec 2026 by Claude at the owner's direction. It says what the terrain stack is meant to be: physics and trained models working together at every level of detail, on one world, in real time. `docs/atlas_contract.md` governs how the work is done and checked; this page says what is being built. The "today" columns are what I found, not a plan. Changed the same day at the owner's word: the world it is proved on is Pilgrim's canonical world (section 2), and water, karst and caves are part of the stack at every level (section 5). What is said here of Pilgrim comes from its documents and its world files, read on 3 Dec; I have not read its code.

## 1. Three principles

1. **One world state.** Rock, uplift, climate, water and sediment are held once, in world coordinates. Every solver and every model reads the same state. Nothing keeps a private copy or a private input.
2. **Physics and models at every level.** Physics decides what is where and why: which ground rose, where rivers cut, which bed holds a cliff, where rock overhangs. Models add the detail that physics is too slow or too simple to produce. Each level hands consistent ground to the next.
3. **Real time.** The whole world is built once in seconds. After that, ground is drawn block by block on request. Physics below the world scale must therefore be local to a block and cost milliseconds.

What the models can and cannot do was measured on 3 Dec (`docs/evidence/2026-12-03-atlas-m1-1.4/`): given real coarse ground they draw finer ground with about the right amount of steep terrain, and they follow their parent closely. They do not create a cliff where the parent is level, they round rims, and they ignore the rock input they were trained with (the `beds` channel). So landform placement and cliff geometry are physics work, and texture and small relief are model work.

## 2. The world it is proved on

Pilgrim's canonical world, `~/Code/Pilgrim/build/terrain-diffusion/world-r77-real` (11 GB, the game's default world). Not `yomi_prime`, the 153.6 km test world this repository builds for itself, which the contract's milestone was written for.

- **Size.** 2,812 by 4,084 cells of 7.68 km: about 21,600 km by 31,400 km. 2.78 million land cells.
- **Ground.** Earth's continents moved and rejoined, with pieces of Mars, Venus and the Moon among them. 78 % of the land cells take their ground wholly from a real map: Earth from a 15 arc-second map and Copernicus at 30 m, Mars at 200 m, the Moon at 118 m, Venus at 4.6 km. Copernicus at 30 m covers 56 % of the land cells in full.
- **What its bake holds.** Height and depth of relief per cell; temperature and rain with their spread; a district map with 7 rock kinds and 21 landform kinds; a strata table; sea level; rivers at 240 m; a stored 240 m skeleton.

What follows from that:

- **Most large form is given, not made.** On real cells the tectonics has already happened. World-scale physics is needed where the plan invented ground (the joins between pieces, raised shelves, drowned plains, ranges pushed together) and for what no height map carries: the rock structure under the ground, which cliffs, karst and caves all depend on.
- **The models alone fall short in known places.** Pilgrim's own measurements (`docs/systems/terrain-model.md`, 18 and 19 Nov, before the training rounds of 20 to 22 Nov; to be measured again): cliff country (0.75 to 0.84 of the real relief where over 30 % of the ground is cliff, the cliffs broken into twice the pieces), canyon rims, tower karst (rugged peaks drawn instead of towers), and everything coarser than the models reach, where the ground is only as good as Copernicus. The other worlds' ground starts from maps 4 to 150 times coarser than Copernicus. Nothing hollow can come from a height model at all.
- **The test is direct.** Where a cell is real, lidar of the same place is the truth for that exact ground. There is no need for a reference tile that merely resembles it.

## 3. The world state

| Field | Grid | Written by | Read by | Today, in Pilgrim's world |
|---|---|---|---|---|
| Real ground | 30 m (Earth), coarser elsewhere | the bake | every level, as the form to keep | The 240 m skeleton store (the game draws real ground from it; Copernicus at 30 m is on disk but not shown). `real30.npy` is the table of which real place each cell shows |
| Structure: rock units, dips, folds, faults, joints, as a function of (x, y, z) | none, a function | world layer (tectonics, geology) | every solver; caves; 3D rock | A rock kind per district and one strata table. In this repository a structure function exists (`eval_lithology_volume`), with a sourced column for one plateau only |
| Uplift rate | world cells | world layer | river, ice and coast solvers | Not a stored field in either repository |
| Climate: temperature, rain, their spread | 7.68 km | the bake | rivers (discharge), ice, dunes, weathering, caves | In the bake |
| Surface height | world cells and 240 m | the bake, then world physics | everything finer | In the bake |
| Surface water: drainage area, discharge, lakes, sea | 240 m and every level below | river solver | models, fine physics, caves | Rivers at 240 m in the bake; drainage per window at run time |
| Underground water: sinks, conduits, springs, water table | to be decided | a karst solver | surface karst forms, caves, rivers (springs) | The cave grower reads the surface and the rock map. No shared underground state that the surface also reads, as far as the documents say |
| Sediment, regolith, ice, sand | world cells and 240 m | their solvers | fine physics (talus, fans, dunes) | Fields exist on this repository's test world only |

Finer than 240 m nothing is stored. A block of 30 m ground or finer is a function of the world state and its world coordinates, so the same place always gives the same ground.

## 4. The layers

| Layer | When, and cost class | Physics | Models | Today |
|---|---|---|---|---|
| **World**, 960 m | Once at build. Whole world. | Tectonics: uplift pattern, faults, folds, basins, and the rock structure that goes with them. Climate. Sea level. Then one coupled loop: rivers through structured rock, sediment, ice, volcanoes, coast, wind | none | Noise fields for uplift; a real implicit river solver that reads rock by elevation, not by structure; solvers for ice, lava, coast and dunes that ran once in sequence |
| **World**, 240 m | Once at build. Whole world. | The same coupled loop, continued on the finer grid: canyon networks, benches where a hard bed holds, scarp positions, valley floors | The 240 m model draws form from the 960 m state; physics then works on its result | The model only. No physics at 240 m |
| **Block**, 30 m | On request. Local. | Scarps where cliff-forming rock crops out; fans at canyon mouths; channels kept continuous with the 240 m water | The 30 m model | The model only |
| **Block**, 7.5 m to 0.47 m | On request. Local. | Cliff and bench profiles from the rock column; talus at its angle of rest; ledges on bedding; joints setting buttress and alcove spacing | The 7.5 m and walk models | The models only. Two cliff solvers were deleted on 3 Dec; both are in git history, neither passed its test |
| **Volume**, under 1 m | Near the camera only. | True 3D rock: overhangs, alcoves, arches, columns, from the same structure function. Caves of every kind (section 5) | none: a height field cannot hold these | In Pilgrim: overhangs and joint slabs on steep faces, a small trained 3D rock model, and grown caves carved in the voxels. Here: a copy of the cave code |

The "Today" column above describes this repository's test world except where it names Pilgrim. Pilgrim's runtime already erodes each window once when it is made, routes water and cuts river beds at run time (`runtime/tdrt`: `lem.cpp`, `erosion.cpp`, `mse.cpp`, `water.cpp`, `river_carve.cpp`, `river_bed.h`). I have not yet measured what those do on the canonical world; that is the first job (section 9).

## 5. Water and hollow ground, through every layer

One water network, on the surface and under it, and the hollow ground it makes. The owner's target for caves (28 Oct, in Pilgrim's `docs/systems/caves.md`): caves at every scale, "huge sprawling caverns, many town- or metropolis-sized", generated in real time.

| Part | What it must do | Today (Pilgrim's documents) |
|---|---|---|
| Rivers | One course from the 240 m world down to the bed cut in the near ground, never dammed by detail added later; discharge from catchment and climate; lakes with a level over their outlet | Courses, catchments, lake sills and a bed solve exist. The bed solve knows one rock. Real Earth ground is drained on 32 of 9,690 tiles |
| Karst, on the surface | Sinks, blind and dry valleys, closed basins, towers and cones, placed by where water goes underground | Drawn by the 30 m and 7.5 m models, which had a tower-karst fine-tune on 21 Nov. Not driven by an underground network |
| Karst, underground | Water leaves the surface at sinks, follows beds and joints, and comes back at springs at base level. The same conduits are the caves | A grower makes passages and halls per 1.92 km tile from the surface and the rock map, continuous across tile seams |
| Other caves | Lava tubes in volcanic rock, sea caves and arches at cliffed coasts, ice caves in cold ground | Lava tubes and sea caves with arches are grown; ice caves are parked |
| Cave water | Streams that sink, flooded passages, springs | A cave water layer exchanges with the surface layer at openings |

What the unified stack adds here: the surface karst and the caves come from one underground drainage, so a sink on the surface has a passage under it and a spring has a cave behind it; the rock structure that sets cliffs also sets where passages run; and the rivers lose and gain the water the caves carry.

## 6. How physics and a model share one level

For each level below the world: the parent ground comes in, the model draws the level, a local physics pass corrects what the model cannot do, and the result is that level's ground and the next level's parent.

A local pass must be:

- **local**: it reads its block plus a fixed margin and nothing else;
- **bounded**: a fixed number of iterations, whose reach is smaller than the margin;
- **repeatable**: the same world coordinates give the same result whatever was drawn before;
- **a process, not a stamp**: its rule comes from a named source and acts on rock, slope and water, never on panel or camera coordinates;
- **conservative**: rock that leaves a face arrives as debris below it.

Two tests on real lidar apply to every local pass before it touches the world. **Fixed point:** real ground is already the product of these processes, so the pass applied to real ground must leave it almost unchanged. **Repair:** real ground softened to what the models produce must be moved back toward the real ground. A pass that sharpens everything, or invents cliffs on real slopes, fails the first; a pass that does nothing fails the second.

The models stay as trained. If a model is later given a rock input it responds to, that is training, and it is the owner's decision.

## 7. Real-time classes

| Class | What runs there | Budget (proposal; the owner sets it) | Measured on 3 Dec |
|---|---|---|---|
| Build | Whole-world physics at 960 m and 240 m, and the 240 m model | 30 s in all | 8.1 s without any 240 m physics; 250,000 years of rivers at 240 m cost 5 to 6 s more |
| Block | One model call and one local pass per level | The local pass may cost no more than the model call it follows, so a block takes at most twice the frozen time | 0.10 to 0.18 s for a warm 256 x 256 block; 0.85 to 1.5 s from cold |
| Volume | 3D rock within a set distance of the camera | Measured and frozen when the first volume is built | not built |

Long runs are for tests on known cases and for nothing else. No ground the game shows may depend on one.

## 8. Solvers, sources and tests

| Solver | Source | Test it must pass first | State |
|---|---|---|---|
| Rivers (implicit stream power) | Braun & Willett 2013 | Steady slope under uniform uplift within 5 % | Passed on 2 Dec; its hillshade is striped along the grid |
| Rivers through layered rock | Perne, Covington, Thaler & Myre 2017 | Retreat rate of a reach in each rock | Not run |
| Uplift and structure | To be chosen and read before coding. No source is cached yet | From its paper | Not started |
| Cliff and bench, local | Ward, Berlin & Anderson 2011 for the rules | Fixed point and repair on lidar | The long-run version failed on 2 Dec, cause not found. A local version has not been tried |
| Ice, dunes, lava, coast, karst | `docs/reviews/2026-12-02-atlas/02_replacements.md` | From each paper | Solvers exist; see contract appendix A for what is known to be wrong with each run |
| Karst and cave networks | To be chosen and read before coding. Pilgrim's lava tubes and sea caves cite their sources in `docs/systems/caves.md`; its karst grower's sources I have not read | Not chosen | Grown in Pilgrim; not judged by me |
| 3D rock | To be chosen and read before coding | Fixed point on a terrestrial scan or photograph, since airborne lidar cannot see under an overhang | Not started |

## 9. Order of work

1. **Read and measure what stands, on the canonical world.** No code change. For each layer: what physics and which models run in Pilgrim today, and how the ground they give compares 1:1 with lidar at real places of the world. Lidar at 1 m is on disk for nine places (Dead Horse Point, Arches, Yosemite, Death Valley, Crater Lake, Great Sand Dunes, Devils Postpile, Wax Lake delta, Puerto Rico karst); which of them lie in the world's real cells has to be checked. The result is a list of gaps by landform kind, with pictures.
2. **One vertical slice per landform kind, at a real place**, through every layer: first cliff and canyon country, then karst with its caves and underground water as one system.
3. **World-scale work**: rock structure under real ground, and the plan's invented ground (joins, shelves, pushed ranges).
4. **The other kinds**: ice, volcano, coast, dunes, fans and deltas, and the other worlds' ground.

## 10. Where the code is

Two repositories hold parts of this stack. Pilgrim's runtime is what the game runs on the canonical world. This repository was spun out of it on 23 Nov to ship the learnt stack on its own; its Python streamer and its `physics/` solvers are a second path, and its cave code is a copy that has already drifted (three of the four shared files I compared differ). Where new physics is written, and how it reaches the game, is the owner's decision; it is not settled here.

## 11. What is not known

- What Pilgrim's run-time erosion, river beds and caves do on the canonical world, measured against lidar. Until 3 Dec I had read none of it.
- Whether a bounded local pass can make a convincing cliff from the models' soft ground. This is the largest risk in the stack.
- How surface karst and caves can share one underground drainage in real time, tile by tile.
- What rock structure to put under real ground: no map of it is in the bake, and inventing it must not contradict the real surface.
- How the block mean stays consistent with its parent when a local pass moves rock.
