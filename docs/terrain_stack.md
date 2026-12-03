# The unified terrain stack

Written 3 Dec 2026 by Claude at the owner's direction. It says what the terrain stack is meant to be: physics and trained models working together at every level of detail, on one world, in real time. `docs/atlas_contract.md` governs how the work is done and checked; this page says what is being built. The "today" columns are what I found in the repository, not a plan.

## 1. Three principles

1. **One world state.** Rock, uplift, climate, water and sediment are held once, in world coordinates. Every solver and every model reads the same state. Nothing keeps a private copy or a private input.
2. **Physics and models at every level.** Physics decides what is where and why: which ground rose, where rivers cut, which bed holds a cliff, where rock overhangs. Models add the detail that physics is too slow or too simple to produce. Each level hands consistent ground to the next.
3. **Real time.** The whole world is built once in seconds. After that, ground is drawn block by block on request. Physics below the world scale must therefore be local to a block and cost milliseconds.

What the models can and cannot do was measured on 3 Dec (`docs/evidence/2026-12-03-atlas-m1-1.4/`): given real coarse ground they draw finer ground with about the right amount of steep terrain, and they follow their parent closely. They do not create a cliff where the parent is level, they round rims, and they ignore the rock input they were trained with (the `beds` channel). So landform placement and cliff geometry are physics work, and texture and small relief are model work.

## 2. The world state

| Field | Grid | Written by | Read by | Today |
|---|---|---|---|---|
| Structure: rock units, dips, folds, faults, joints, intrusions, as a function of (x, y, z) | none, a function | world layer (tectonics) | every solver; the 3D rock layer | `eval_lithology_surface` and `eval_lithology_volume` exist. The plateau has a sourced column (`PLATEAU_COLUMN`); everywhere else the beds are invented and repeat every 28 m |
| Uplift rate | 960 m | world layer (tectonics) | river, ice and coast solvers | Not a stored field. The world builder adds warped noise it calls tectonic uplift |
| Climate: rain, temperature, wind | 960 m | world layer | rivers (discharge), ice, dunes, weathering | `precip_960` exists; the models are fed zero climate |
| Surface height | 960 m and 240 m, whole world | world layer | everything finer | Stored at 960 m. The 240 m level is drawn on request and not kept |
| Water: drainage area, discharge, lakes, sea | 960 m and 240 m | river solver | models (drainage input), fine physics (channels, undercutting) | `drain_log` at 960 m. Finer levels recompute area inside each tile and lose what enters from outside |
| Sediment, regolith, ice, sand | 960 m and 240 m | their solvers | fine physics (talus, fans, dunes) | Fields exist on `World960`; how well each is filled has not been checked |

Finer than 240 m nothing is stored. A block of 30 m ground or finer is a function of the world state and its world coordinates, so the same place always gives the same ground.

## 3. The layers

| Layer | When, and cost class | Physics | Models | Today |
|---|---|---|---|---|
| **World**, 960 m | Once at build. Whole world. | Tectonics: uplift pattern, faults, folds, basins, and the rock structure that goes with them. Climate. Sea level. Then one coupled loop: rivers through structured rock, sediment, ice, volcanoes, coast, wind | none | Noise fields for uplift; a real implicit river solver that reads rock by elevation, not by structure; solvers for ice, lava, coast and dunes that ran once in sequence |
| **World**, 240 m | Once at build. Whole world. | The same coupled loop, continued on the finer grid: canyon networks, benches where a hard bed holds, scarp positions, valley floors | The 240 m model draws form from the 960 m state; physics then works on its result | The model only. No physics at 240 m |
| **Block**, 30 m | On request. Local. | Scarps where cliff-forming rock crops out; fans at canyon mouths; channels kept continuous with the 240 m water | The 30 m model | The model only |
| **Block**, 7.5 m to 0.47 m | On request. Local. | Cliff and bench profiles from the rock column; talus at its angle of rest; ledges on bedding; joints setting buttress and alcove spacing | The 7.5 m and walk models | The models only. Two cliff solvers were deleted on 3 Dec; both are in git history, neither passed its test |
| **Volume**, under 1 m | Near the camera only. | True 3D rock: overhangs, alcoves, arches, caves, columns, lava tubes, from the same structure function | none: a height field cannot hold these | A cave engine and dual contouring exist. The other rock volumes were built from formulas and deleted at M0 |

## 4. How physics and a model share one level

For each level below the world: the parent ground comes in, the model draws the level, a local physics pass corrects what the model cannot do, and the result is that level's ground and the next level's parent.

A local pass must be:

- **local**: it reads its block plus a fixed margin and nothing else;
- **bounded**: a fixed number of iterations, whose reach is smaller than the margin;
- **repeatable**: the same world coordinates give the same result whatever was drawn before;
- **a process, not a stamp**: its rule comes from a named source and acts on rock, slope and water, never on panel or camera coordinates;
- **conservative**: rock that leaves a face arrives as debris below it.

Two tests on real lidar apply to every local pass before it touches the world. **Fixed point:** real ground is already the product of these processes, so the pass applied to real ground must leave it almost unchanged. **Repair:** real ground softened to what the models produce must be moved back toward the real ground. A pass that sharpens everything, or invents cliffs on real slopes, fails the first; a pass that does nothing fails the second.

The models stay as trained. If a model is later given a rock input it responds to, that is training, and it is the owner's decision.

## 5. Real-time classes

| Class | What runs there | Budget (proposal; the owner sets it) | Measured on 3 Dec |
|---|---|---|---|
| Build | Whole-world physics at 960 m and 240 m, and the 240 m model | 30 s in all | 8.1 s without any 240 m physics; 250,000 years of rivers at 240 m cost 5 to 6 s more |
| Block | One model call and one local pass per level | The local pass may cost no more than the model call it follows, so a block takes at most twice the frozen time | 0.10 to 0.18 s for a warm 256 x 256 block; 0.85 to 1.5 s from cold |
| Volume | 3D rock within a set distance of the camera | Measured and frozen when the first volume is built | not built |

Long runs are for tests on known cases and for nothing else. No ground the game shows may depend on one.

## 6. Solvers, sources and tests

| Solver | Source | Test it must pass first | State |
|---|---|---|---|
| Rivers (implicit stream power) | Braun & Willett 2013 | Steady slope under uniform uplift within 5 % | Passed on 2 Dec; its hillshade is striped along the grid |
| Rivers through layered rock | Perne, Covington, Thaler & Myre 2017 | Retreat rate of a reach in each rock | Not run |
| Uplift and structure | To be chosen and read before coding. No source is cached yet | From its paper | Not started |
| Cliff and bench, local | Ward, Berlin & Anderson 2011 for the rules | Fixed point and repair on lidar | The long-run version failed on 2 Dec, cause not found. A local version has not been tried |
| Ice, dunes, lava, coast, karst | `docs/reviews/2026-12-02-atlas/02_replacements.md` | From each paper | Solvers exist; see contract appendix A for what is known to be wrong with each run |
| 3D rock | To be chosen and read before coding | Fixed point on a terrestrial scan or photograph, since airborne lidar cannot see under an overhang | Not started |

## 7. Order of work

1. **One vertical slice, the canyon province**, through every layer once: uplift and layered rock at world scale, rivers through them, scarps at 30 m, cliffs and benches down to 0.5 m, one alcove in 3D. This is milestone M1 of the contract.
2. **Whole-world tectonics**, so that uplift and structure everywhere come from one model instead of noise. It changes the ground under every panel, so it is its own milestone.
3. **The other processes, province by province**, each through the same layers: ice, volcano, coast, dunes, fans and deltas, karst.

## 8. What is not known

- Whether a bounded local pass can make a convincing cliff from the models' soft ground. This is the largest risk in the stack.
- Whether the 30 m model draws scarps from a 240 m state that physics made, as it does from real 240 m ground. It has been tested at one real site only.
- What a whole-world tectonic model costs at build. Nothing has been timed.
- How the block mean stays consistent with its parent when a local pass moves rock. The world layers are not updated on request.
