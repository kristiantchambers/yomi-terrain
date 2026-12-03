> [!WARNING]
> **HAS KNOWN ERRORS / SUPERSEDED (3 Dec 2026).** See the addenda in [docs/evidence/2026-12-03-atlas-m2/README.md](evidence/2026-12-03-atlas-m2/README.md) and [docs/atlas_status.md](atlas_status.md) before citing anything below.

# What Pilgrim's terrain stack runs today

Step 2.A of `docs/atlas_contract.md`. Read on 3 Dec 2026 from Pilgrim at commit `6a2994e5b` (`main`, 10:07 that day), without changing it. Another agent was splitting and retiring files in `runtime/tdrt` and `runtime/yomi/native` the same morning, so file names and line numbers will move.

**How far I read.** The opening comments of every file named here; the functions that set each level's order (`lem.cpp` lines 1008 to 1135, `erosion_region.cpp` lines 409 to 560, `yomi_td_erosion_exec.h` lines 616 to 784, `runtime_wall.cpp`, `runtime_walk.cpp`); the game's launch settings (`build/game/terrain-diffusion/runtime-env.json`); the world's files. I did not read the bodies of the solvers, the Metal kernels, the cave grower or the voxel generator, and I ran nothing. "Runs" below means the launch settings and the calling code say so. Step 2.C checks it on drawn ground.

## 1. The order, level by level

| Level | Model | Physics and shaping around it | Where |
|---|---|---|---|
| **World bake**, 7.68 km cells, offline | none | Height and depth of relief from real maps or the plan; climate; rock kind and landform kind per district; one strata table; sea level; rivers at 240 m | `world-r77-real/*.npy`, read by `tdrt/src/world.cpp`, `strata_data.cpp` |
| **240 m** | Where the world's 240 m store holds the place (Earth's ground, baked): none. Elsewhere: the 240 m model from a 960 m solve (8 steps with guidance) | The 960 m solve: a ridged seed function called tectonic, stream-power rivers (Braun & Willett 2013) with pit breaching and hardness by height, a glacial valley carve, talus relaxation | `tdrt/src/stage_g240.h`, `stage_g240_solver.h`; store `skeleton240/` |
| **30 m** | The 30 m model, one step, on every world. Copernicus at 30 m is on disk (`build/sources-1920/earth30`; the world's `real30.npy` is only the table of which real place each cell shows) but is not shown (`YOMI_TD_REAL30=0`), so real ground enters through the 240 m store | Lone cells and shallow pits removed | `tdrt/src/runtime_land.cpp`, `land_clean.h` |
| **Far level**, 30 m cells in 30.72 km windows, the eye's and those within 15 km | none | In this order: plateau ground stepped to its beds; plateau remnants (buttes); a tower-karst layout taken from a real karst sample; volcano cones; a micro-relief function added; pits breached and filled; 15 steps of a landscape evolution model (stream power with deposition, diffusion, landslides, an uplift field); a strata strip pass; glacial troughs and cirques; floodplains with meanders; coasts. Its drainage feeds the rivers. On Earth's real ground the window's method is "drain-real": drainage only (seen when run, section 4) | `tdrt/src/lem.cpp`, `lem_shapes.cpp` |
| **7.5 m**, cells of 576 by 7.5 m about the eye | The 7.5 m model, one step. Inputs: the 30 m ground, drainage computed inside the window, rock beds from the world's strata on stratified landforms, climate, landform kind, a roughness dial | Talus and bare-rock maps; a roof height behind each wall for overhangs; river channels carved by discharge with a bed solve. The 7.5 m erosion windows (multi-scale erosion with beds, joints, dunes, layered hillslopes; re-incision; coast cliffs; karst towers from a real sample) are **off** on the default path (`YOMI_TD_EROSION_NEAR=learnt`) | `tdrt/src/runtime_wall.cpp`; `yomi/native/td/yomi_td_erosion_exec.h` `erode_wall`; `tdrt/src/river_carve.cpp`, `include/tdrt/river_bed.h` |
| **1.875 m and 0.47 m**, within 800 m | The walking model, one step, run twice | None found on the default path. A lidar detail band (real relief between 4 and 32 m laid in patches by landform) is set in the launch (`TDRT_DETAIL_BAND`) but lives in the erosion path that is off; whether it reaches the picture I could not tell from reading | `tdrt/src/runtime_walk.cpp`; `detail_band.h`, `mse_fine.cpp` |
| **Water** | none | Per window: pit filling, flow routing, discharge from rain and evaporation, lakes held at the level their inflow pays for, rivers sized by discharge; a stationary shallow-water solve for depth; one bed solve per river with a single rock resistance for every rock | `tdrt/src/water.cpp`, `graphflood.cpp`, `river_carve.cpp`, `include/tdrt/river_bed.h` |
| **Caves**, 1.92 km tiles, grown as the eye travels | none | Karst passages and halls where half the tile's rock samples are limestone; lava tubes where half are volcanic; sea caves and arches at cliffed shores. Carved as air in the voxels. Inputs: the model's surface at 7.5 m, the rock map, sea level | `yomi/native/yomi_caves.cpp`, `yomi_cave_grower.h`, `yomi_cave_halls.h`, `yomi_cave_kinds.h` |
| **3D rock** | A small trained 3D rock model exists and is off unless `YOMI_ANE_ROCK3D=1`. Model-drawn voids are laid only from a file | Overhangs and joint slabs on steep faces from the roof height | `tdrt/src/ane_rock3d.mm`; `yomi/native/yomi_voids.h`, `yomi_geology_port.h` |

## 2. What this means for the unified stack

- **Near the eye, the default path is models with almost no physics.** From 7.5 m down, what shapes the ground is the 7.5 m model and the walking model. The erosion windows that hold Pilgrim's fine physics (beds, joints, talus, dunes, layered hillslopes) are switched off in favour of the learnt level. The owner's point that the stack should mix physics and models at every level of detail is not what runs today below 30 m.
- **The physics that does run is at 30 m, and part of it is construction, not process.** The far level runs a real landscape evolution model, but it starts from ground that has been stepped, given buttes, given a karst layout copied from a real sample, given cones and given added micro-relief. By rule R2 of the contract those are stamps. Whether they show in the picture is for step 2.C.
- **Rock reaches the fine ground in one way: the 7.5 m model's beds input**, fed from the world's strata table. In this repository's newer exports that input barely moves the ground (exam of 3 Dec). Pilgrim runs older exports (`lv75-v2-karst`), whose response I have not measured.
- **One rock for every river bed.** The bed solve prices cutting by a single resistance; the world's rock kinds do not reach it yet. Pilgrim's own document says the same.
- **Water is solved per window**, with inflow passed from the far level. There is no stored whole-world drainage finer than the bake's 240 m rivers.
- **Caves read the surface; the surface does not read the caves.** Karst on the surface comes from the models and from a real-sample layout at 30 m. The grower decides where passages go from the surface, the rock map and sea level. Nothing I read makes a sink on the surface and a passage under it the same object.
- **Real Earth ground is not shown at 30 m.** The game draws the learnt 30 m level over the real 240 m store. So at a real place the game's ground is the model's reading of 240 m real ground, and it can be compared with lidar of that place directly.

## 3. Not known after reading

- Whether the detail band, the overhang pass and the 3D rock model change the drawn ground on the default path.
- How the cave grower lays out a karst network (its rules and sources).
- What the 240 m store holds for the other worlds' ground (Mars, Venus, the Moon).

## 4. What running showed (step 2.C, 3 Dec)

Run on a copy of Pilgrim's build of 09:59 with the launch settings of that hour; evidence in `docs/evidence/2026-12-03-atlas-m2/`.

- **On real ground the far level is drainage only.** Its windows report the method "drain-real" at every place measured, and it changes the 30 m ground by 0.3 to 0.9 m RMS. The tower-karst site of the caves page is also "drain-real" (its cell is 28 % real ground), so the karst layout from a real sample does not run there.
- **The offline benches draw the 30 m ground only.** `source_bench ground` leaves the learnt 7.5 m cells out ("near adds 0.0"), `erode_near` is retired, and `tdrt_bench walk_detail` is retired. The three finer levels can be called in the runtime library (`tdrt_wall_detail`, `tdrt_walk_level`) with the game's arguments; a call takes 0.25 s for a 4.8 km cell at 7.5 m, 0.9 s for 2.16 km at 1.875 m, 0.65 s for 480 m at 0.47 m.
- **The models do not make cliffs at any level.** At Dead Horse Point ground over 45 degrees is 7.3 % real against 3.4 % at 30 m, 10.9 % against 4.0 % at 7.5 m, 11.4 % against 4.2 % at 1.875 m. Each finer level follows its parent: the 7.5 m level adds 1 to 3 m RMS, the walking level 0.1 to 0.4 m, the foot level under 0.15 m.
- **The world's labels at real places are by district and often wrong**: Dead Horse Point is told 55 % badlands on shale, Yosemite 42 % canyon plateau on sandstone, Death Valley sandstone hills with 641 mm of rain a year.
- **Launch settings moved under the build.** At 10:30 the launch file lost eight settings the 09:59 build still needs (without them: "legacy EDM2 elevation path retired"). A later commit (`496b29758`) retires `real30`. Anything measured here is of the 09:59 build.
- Still not known: what the game's own steps after the models (river carve, talus and rock maps, overhangs, the fade between cells) change in the picture; the cave network.
