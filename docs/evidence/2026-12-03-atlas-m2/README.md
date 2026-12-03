# Pilgrim's ground against lidar: what was measured, and the gap list

Milestone M2 of `docs/atlas_contract.md`, steps 2.B to 2.E. Made on 3 Dec 2026 between 10:30 and 10:55 with
`stage_f/atlas_pilgrim.py`. Nothing in Pilgrim was changed, built or run through Godot. Nothing here grades any ground:
the numbers say where to look, the pictures are for the owner's eye and the outside critic.

## What looks wrong, most serious first

1. **Cliffs, rims and benches are missing at every level** (Dead Horse Point, Arches: layered canyon rock).
   `near_dead_horse_point.jpg`, `near_arches.jpg`. The real ground is stacked cliff bands with benches between them,
   talus aprons cut by gullies, and a river with a wide flat floor. The game's ground is rounded ridges and valleys in
   the right places, with no bands, no benches, soft rims and a thin river line. Ground over 45 degrees at 7.5 m:
   10.9 % real, 4.0 % game; over 60 degrees: 3.9 % real, 0.8 % game. At 1.875 m: 11.4 % against 4.2 %, and 5.4 % against
   1.1 %. The form is already lost at 30 m (7.3 % against 3.4 % over 45 degrees) and no finer level brings it back: the
   7.5 m level adds 3.2 m RMS, the 1.875 m level 0.34 m, and neither sharpens an edge.
2. **Karst ground is not karst** (`karst_kind.jpg`). At the place Pilgrim's caves page checks its caves (told "tower
   karst"), the game's ground is ordinary ridges with stream valleys running through. Real karst (Puerto Rico's lidar,
   another place and a different karst kind, so a comparison of kind only) is closed hollows and cones with almost no
   valleys: 21.6 % of its ground lies in closed hollows over 2 m deep at 7.5 m; the game's has 0.65 %. So the caves
   there are grown under a surface that has no sinks for their water to enter by.
3. **Flat ground gets invented channels, low scarps and one texture** (`near_death_valley.jpg`,
   `near_great_sand_dunes.jpg`, `sheet30_death_valley_devils_postpile.jpg`, the lake in `near_crater_lake.jpg`).
   On Death Valley's pan and fans the real ground is smooth with fine braided washes; the game draws winding channels,
   terraces and closed dips at 30 m (2.8 % of the ground in closed hollows against none), then a uniform wormy
   texture at 1.875 m and 0.47 m. Fine relief at 7.5 m: 0.5 m real, 1.0 m game. Crater Lake's flat water surface is
   drawn as channelled land.
4. **Glaciated granite and range fronts lose their faces** (`near_yosemite.jpg`, `near_devils_postpile.jpg`,
   `near_great_sand_dunes.jpg`, whose window fell on the mountain front, not on the dunes). Big shapes sit in the right
   places. Clean cliff faces become mottled dark patches; faceted spurs of the range front become blobs; a meandering
   stream with sharp banks appears at Yosemite where the lidar has none; joints and slabs are absent. Over 30 degrees
   at Devils Postpile, 7.5 m: 15.8 % real, 6.4 % game.
5. **The caldera wall is noise where the real one is bands and chutes** (`near_crater_lake.jpg`). Place and steepness
   are close at 7.5 m (4.5 % against 4.0 % over 45 degrees). At 1.875 m the game is steeper than the lidar (10.3 %
   against 6.0 %): roughness added on steep ground, not rock structure.
6. **The walking levels add the same texture on every landform** (the lower rows of every `near_*.jpg`; `foot_*.jpg`).
   What they add is small (0.09 to 0.39 m RMS at 1.875 m, 0.03 to 0.15 m at 0.47 m) and makes no ledge, talus, wash or
   joint. At 0.47 m the lidar (1 m) cannot judge detail, only show that the real ground has structure the game's lacks.
7. **Water follows real valleys and nothing else** (`water_*.jpg`). Where the real ground has valleys the game's ground
   sends water down them (Dead Horse Point 78 % of real lines followed and 81 % of game lines on a real one; Yosemite
   77 and 80; Devils Postpile 70 and 77). On flat ground it does not (Death Valley 35 and 34). Small closed hollows that
   real ground has (0.3 % at Dead Horse Point and Devils Postpile) are gone from the game's ground: its drainage pass
   opens every pit, which is also what removes karst sinks.
8. **The world tells its models the wrong rock and climate at real places.** Dead Horse Point: 55 % badlands on shale.
   Yosemite: 42 % canyon plateau on sandstone. The dunes' window: basin and range on crystalline rock. Death Valley:
   sandstone hills with 641 mm of rain a year. The 7.5 m model, the walking model, the strata and the cave grower all
   read these.

## Which layer each comes from

| Gap | Layer |
|---|---|
| 1 cliffs | The 30 m model softens them; the 7.5 m and walking models follow their parent; no physics acts (the far level changes real ground by under 1 m RMS, its method there is drainage only; the 7.5 m erosion windows are off) |
| 2 karst | The 30 m and 7.5 m models under the karst label; the far level's karst layout does not run there (method "drain-real"); the drainage pass opens pits; the surface does not read the caves |
| 3 flat ground | The 30 m model (channels and terraces appear at 30 m); the walking model (texture) |
| 4, 5 faces | The 30 m and 7.5 m models; nothing knows joints or rock structure |
| 6 fine detail | The walking model, with no physics beside it |
| 7 water | The 30 m model's ground and the far level's pit opening; the game's own river solve was not measured |
| 8 labels | The world bake: rock and landform by district, climate from the plan |

## The measures

30 m, on a square about each lidar tile's centre cropped to the lidar (`level30.json`):

| place | the world calls it | over 30 deg real / game (%) | over 45 deg real / game (%) | relief under 240 m, RMS real / game (m) | its correlation | far level's change RMS (m) |
|---|---|---|---|---|---:|---:|
| crater_lake | volcanic, volcanic highlands | 8.44 / 6.71 | 2.16 / 1.07 | 21.2 / 18.09 | 0.907 | 0.57 |
| dead_horse_point | shale, badlands | 24.41 / 16.51 | 7.28 / 3.41 | 45.32 / 36.08 | 0.865 | 0.89 |
| death_valley | sandstone, sandstone hills | 0 / 0 | 0 / 0 | 1.25 / 2.83 | 0.287 | 0.27 |
| devils_postpile | crystalline, glacial ranges | 9.49 / 4.27 | 0.26 / 0.06 | 23.34 / 19.43 | 0.891 | 0.33 |
| yosemite | sandstone, canyon plateau | 11.04 / 8.27 | 3.32 / 2.17 | 31.79 / 25.95 | 0.893 | 0.3 |

Below 30 m, on the 3.84 km window of each place (`near.json`; "parent alone" is the level above, smoothly enlarged):

| place | level | over 30 deg real / game (%) | over 45 deg real / game (%) | over 60 deg real / game (%) | relief under 8 cells, RMS real / game / parent alone (m) | its correlation | the level adds, RMS (m) |
|---|---|---|---|---|---|---:|---:|
| arches | 7.5 m | 1.24 / 0.04 | 0.35 / 0.0 | 0.03 / 0.0 | 2.878 / 1.286 / 1.128 | 0.136 | 0.458 |
| arches | 1.875 m | 3.22 / 0.39 | 1.02 / 0.01 | 0.41 / 0.0 | 1.311 / 0.51 / 0.469 | 0.048 | 0.126 |
| arches | 0.47 m | 0.04 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.085 / 0.09 / 0.08 | 0.009 | 0.025 |
| crater_lake | 7.5 m | 16.79 / 13.86 | 4.45 / 4.03 | 1.63 / 0.6 | 8.267 / 5.767 / 5.19 | 0.284 | 2.027 |
| crater_lake | 1.875 m | 25.93 / 25.01 | 6.0 / 10.31 | 3.02 / 2.08 | 3.395 / 2.121 / 2.0 | -0.016 | 0.391 |
| crater_lake | 0.47 m | 76.09 / 77.57 | 17.1 / 37.06 | 8.2 / 7.42 | 1.82 / 0.865 / 0.82 | -0.007 | 0.146 |
| dead_horse_point | 7.5 m | 33.21 / 24.34 | 10.92 / 4.0 | 3.87 / 0.84 | 14.42 / 8.676 / 7.84 | 0.269 | 3.227 |
| dead_horse_point | 1.875 m | 32.02 / 25.11 | 11.35 / 4.17 | 5.36 / 1.1 | 5.186 / 2.012 / 1.918 | 0.004 | 0.339 |
| dead_horse_point | 0.47 m | 20.51 / 9.76 | 4.99 / 0.46 | 1.82 / 0.01 | 0.77 / 0.205 / 0.191 | 0.022 | 0.045 |
| death_valley | 7.5 m | 0.02 / 0.02 | 0.0 / 0.0 | 0.0 / 0.0 | 0.504 / 1.022 / 0.884 | 0.07 | 0.44 |
| death_valley | 1.875 m | 0.03 / 0.01 | 0.0 / 0.0 | 0.0 / 0.0 | 0.172 / 0.198 / 0.17 | 0.006 | 0.085 |
| death_valley | 0.47 m | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.039 / 0.094 / 0.081 | 0.015 | 0.032 |
| devils_postpile | 7.5 m | 15.76 / 6.43 | 1.36 / 0.27 | 0.09 / 0.0 | 6.318 / 4.285 / 4.015 | 0.312 | 0.997 |
| devils_postpile | 1.875 m | 10.36 / 5.27 | 0.86 / 0.45 | 0.22 / 0.02 | 1.173 / 0.802 / 0.751 | 0.027 | 0.181 |
| devils_postpile | 0.47 m | 0.63 / 0.56 | 0.03 / 0.02 | 0.0 / 0.0 | 0.152 / 0.16 / 0.147 | -0.006 | 0.038 |
| great_sand_dunes | 7.5 m | 16.43 / 5.75 | 1.14 / 0.26 | 0.31 / 0.01 | 5.812 / 3.264 / 3.004 | 0.275 | 0.954 |
| great_sand_dunes | 1.875 m | 5.04 / 2.53 | 0.44 / 0.12 | 0.2 / 0.02 | 0.971 / 0.492 / 0.461 | 0.041 | 0.115 |
| great_sand_dunes | 0.47 m | 0.17 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.137 / 0.099 / 0.087 | 0.002 | 0.029 |
| yosemite | 7.5 m | 21.94 / 16.41 | 7.1 / 5.0 | 3.29 / 1.59 | 11.619 / 7.463 / 6.783 | 0.334 | 2.295 |
| yosemite | 1.875 m | 17.3 / 15.58 | 2.97 / 1.49 | 0.82 / 0.19 | 1.226 / 0.895 / 0.84 | 0.012 | 0.199 |
| yosemite | 0.47 m | 17.91 / 14.29 | 1.75 / 1.05 | 0.21 / 0.07 | 0.247 / 0.241 / 0.224 | -0.03 | 0.052 |

The correlation near zero below 7.5 m is expected: fine detail is invented, not read from the place. It is listed so
nobody reads the fine levels as a likeness of the place.

Water lines, by one routine on both grounds (`water.json`):

| place | real lines a game line follows (%) | game lines a real line follows (%) | closed hollows over 2 m deep, share of ground real / game (%) |
|---|---:|---:|---|
| crater_lake | 53.2 | 17.3 | 0.1 / 0.27 |
| dead_horse_point | 78.2 | 81.4 | 0.31 / 0.01 |
| death_valley | 35.1 | 33.7 | 0.0 / 2.81 |
| devils_postpile | 69.7 | 76.6 | 0.29 / 0.0 |
| yosemite | 76.9 | 79.5 | 0.01 / 0.0 |

Karst kind (`karst.json`): closed hollows at 7.5 m (over 2 m deep), Puerto Rico's lidar 7.3 per km2 covering 21.6 % of
the ground, deepest 40.5 m; the game's karst ground 6.5 per km2 covering 0.65 %, deepest 9.7 m. Over 30 degrees: 26.8 %
against 6.1 %. At 30 m (over 4 m deep): 17.8 % of the ground against 0.07 %.

## How it was made

- **Places** (`places.json`). The nine folders of `build/test_3dep_1m/`. All nine lie on real Earth cells of the world;
  Puerto Rico's karst and Wax Lake are under the world's sea, so seven are land. No lidar karst and no lidar coast on
  this disk is land in the world.
- **30 m.** Pilgrim's `source_bench ground` (the build of 3 Dec 09:59, copied to `build/atlas/m2/bin`; hashes in
  `binaries.sha1`; launch settings in `env_frozen.json`) with the far level's drainage, beside the lidar averaged to
  30 m on the game's own lattice.
- **7.5 m, 1.875 m, 0.47 m.** This build's benches cannot draw these as the game does: `ground` leaves the 7.5 m cells
  out and `tdrt_bench walk_detail` is retired. So the three levels were called in Pilgrim's runtime library itself
  with the arguments the game gives them (read from `yomi_td_erosion_exec.h`): the game's 30 m ground as block means,
  the cell's world position, the game's seeds, landform weights and climate from the world's files, the world's strata
  loaded. Times per call: 0.25 s, 0.9 s, 0.65 s.
- **Water.** Pits filled to their spill, each cell draining to its lowest neighbour, cells counted downstream; lines
  are cells draining 0.25 km2 or more inside the square. On dead-flat ground (the lake) the routine draws straight
  lines: an artefact, not a river.
- **One light, one grey material** for every panel; one pixel a cell below 30 m.

## Limits, and departures from the rule written before the pictures

- The near levels are the models as the game calls them, on the game's ground. **Not included**, because they live
  in the game's own code: the fade between neighbouring cells, the river carve and the hold off the water's bed, talus
  and rock maps, overhangs, the 3D rock. The cells are laid about each window, not on the game's cell lattice. The
  climate told is the nearest world cell's (the game blends four).
- **The cave network was not drawn or counted.** The grower runs only inside the game; its checks are Godot scripts
  (`tools/tests/land6_caves_full_check.gd`), which this milestone may not run. Pilgrim's offline cave tools grow fixed
  research sites with their own rock, not world tiles. Step 2.D is therefore the surface half only.
- The game's own river and lake solve was not measured; the water lines are a routine of mine on both grounds.
- The rule said 3.84 km windows at every level. The 30 m pairs used a 9.6 km square about the tile's centre, cropped to
  the largest square with lidar in every cell (Arches and the dunes have none there and have no 30 m pair). The window
  rule gained "among windows with lidar in every cell". At 1.875 m the lattice is the window's middle 1.92 km and at
  0.47 m its middle 480 m, to stay under 1.8 M cells; the sheets show the middle 512 cells of each.
- The dunes' window (largest height range) fell on the mountain front. No dune ground was compared.
- The karst pair is two different places and two karst kinds (tower karst told, cockpit karst shown). The game's site
  is a cell that is 28 % real ground (the Nicobar Islands) joined to planned ground.
- Not measured: ground off Earth (Mars, Venus, the Moon, Pluto pieces); invented ground, where the far level's full
  erosion runs; anything at a coast.

## Proposal for the next milestone

One real place, one landform kind, physics and models together, judged against this evidence:

1. **Cliffs at Dead Horse Point** first. A local pass at 7.5 m and 1.875 m that reads rock beds and makes cliff
   bands, benches and talus on the models' ground, cheap enough for the block budget, with the fixed-point and repair
   tests on lidar from the design page. Before it: the true rock and landform of real cells, since the world tells this
   place it is shale badlands.
2. **Karst with its caves** second: sinks on the surface that are the grower's inlets, one object above and below
   ground, measured by closed hollows against real karst. It needs the cave network measured first, which needs leave
   to run Pilgrim's headless cave check or a small offline bench there.
3. **Where the code lives.** Written and tested here against lidar, behind the same call shape as Pilgrim's levels,
   then moved into `runtime/tdrt` once judged. Another agent is rewriting `runtime/tdrt` today; writing there now
   would collide with it.

## Addendum, 3 Dec 11:47: after an outside review (Gemini), and one more run

The owner had this work reviewed. I checked the review's main claims against the code and my saved arrays; these hold, and they change what the pages above say.

**The 30 m level is where most of the gap comes from, and real 30 m ground closes most of it.** Run: `stage_f/atlas_pilgrim.py parent30`, the same 7.5 m and 1.875 m calls on the same windows, with Copernicus GLO-30 (on disk in Pilgrim's `build/sources-1920/earth30`, not shown by the game) as the 30 m parent. Sheets `parent30_<place>_<level>.jpg`: lidar, the game as drawn today, the game's models on real 30 m ground.

| place | level | over 30 deg: lidar / game today / on real 30 m (%) | over 45 deg (%) | over 60 deg (%) | relief under 8 cells RMS (m) | height difference from lidar RMS: today / on real 30 m (m) |
|---|---|---|---|---|---|---|
| arches | 7.5 m | 1.24 / 0.04 / 1.06 | 0.35 / 0.0 / 0.15 | 0.03 / 0.0 / 0.01 | 2.878 / 1.286 / 2.684 | 4.8 / 1.3 |
| arches | 1.875 m | 3.22 / 0.39 / 3.25 | 1.02 / 0.01 / 0.83 | 0.41 / 0.0 / 0.16 | 1.311 / 0.51 / 1.027 | 6.5 / 1.9 |
| crater_lake | 7.5 m | 16.79 / 13.86 / 15.82 | 4.45 / 4.03 / 4.99 | 1.63 / 0.6 / 1.02 | 8.267 / 5.767 / 6.92 | 15.6 / 9.8 |
| crater_lake | 1.875 m | 25.93 / 25.01 / 23.95 | 6.0 / 10.31 / 9.33 | 3.02 / 2.08 / 2.29 | 3.395 / 2.121 / 2.118 | 19.8 / 14.3 |
| dead_horse_point | 7.5 m | 33.21 / 24.34 / 31.63 | 10.92 / 4.0 / 8.34 | 3.87 / 0.84 / 2.71 | 14.42 / 8.676 / 13.288 | 27.2 / 12.9 |
| dead_horse_point | 1.875 m | 32.02 / 25.11 / 31.1 | 11.35 / 4.17 / 8.38 | 5.36 / 1.1 / 2.66 | 5.186 / 2.012 / 3.195 | 27.4 / 13.1 |
| death_valley | 7.5 m | 0.02 / 0.02 / 0.03 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 | 0.504 / 1.022 / 0.478 | 11.4 / 0.3 |
| death_valley | 1.875 m | 0.03 / 0.01 / 0.02 | 0.0 / 0.0 / 0.0 | 0.0 / 0.0 / 0.0 | 0.172 / 0.198 / 0.142 | 7.4 / 0.3 |
| devils_postpile | 7.5 m | 15.76 / 6.43 / 12.9 | 1.36 / 0.27 / 0.83 | 0.09 / 0.0 / 0.05 | 6.318 / 4.285 / 5.83 | 14.4 / 4.2 |
| devils_postpile | 1.875 m | 10.36 / 5.27 / 7.08 | 0.86 / 0.45 / 0.56 | 0.22 / 0.02 / 0.12 | 1.173 / 0.802 / 0.95 | 12.8 / 4.2 |
| great_sand_dunes | 7.5 m | 16.43 / 5.75 / 15.52 | 1.14 / 0.26 / 1.07 | 0.31 / 0.01 / 0.17 | 5.812 / 3.264 / 5.477 | 13.9 / 2.3 |
| great_sand_dunes | 1.875 m | 5.04 / 2.53 / 4.62 | 0.44 / 0.12 / 0.54 | 0.2 / 0.02 / 0.2 | 0.971 / 0.492 / 0.88 | 7.2 / 1.8 |
| yosemite | 7.5 m | 21.94 / 16.4 / 21.0 | 7.1 / 5.0 / 6.37 | 3.29 / 1.59 / 2.68 | 11.619 / 7.463 / 11.178 | 26.2 / 13.9 |
| yosemite | 1.875 m | 17.3 / 15.58 / 18.12 | 2.97 / 1.49 / 2.42 | 0.82 / 0.19 / 0.51 | 1.226 / 0.895 / 1.063 | 12.7 / 4.7 |

At 30 m itself, on the squares of the 30 m table above: ground over 45 degrees at Dead Horse Point is 7.28 % in lidar, 6.59 % in Copernicus, 3.41 % in the game's 30 m level; the height difference from lidar is 11.5 m RMS for Copernicus and 24.4 m for the game. What is still wrong on real 30 m ground (I looked at the two Dead Horse Point sheets only): at 1.875 m the cliff line and ledges are soft and the butte's rough top is smooth, and ground over 60 degrees is 2.7 % against 5.4 %.

**Corrections to the pages above.**

- Gap 1's layer: the cliffs are lost because the game draws its 30 m level from 240 m ground; given real 30 m ground the same finer models keep most of them.
- Gap 3, Death Valley: the pan lies below sea level; the world gives its cell a real weight of 0.601 and blends in planned ground. The game's ground there is 39 m too high in the mean (-34.0 m against -73.0 m), which my mean-removed difference hid. The channels are not the 30 m model's alone.
- "On real ground the far level only does drainage": it does drainage only on every ground of this world, real or not, whenever the learnt 30 m level is loaded (`far_window_real` returns `landform_is_level_`). My explanation by the karst cell's real weight was wrong.
- "Rock reaches fine ground only through the 7.5 m model": wrong. The walking model also takes beds (my own run log shows it), river beds take a resistance per rock, and the voxel code breaks steep rock by its kind and undercuts strata.
- "The cave network can only be drawn inside the game": wrong. Pilgrim's cave grower is plain C++ with no Godot in it and could have been built here as a bench. I did not try.
- The light in every picture comes from the lattice's lower left, not its upper left (a sign error in `hillshade`; both panels of a pair share it).
- Lidar "at 7.5 m" was averaged over 8 m blocks (`round(7.5)` gives 8) and then read bilinearly, which smooths the real ground slightly.
- The 0.47 m level was run on a 1,024-cell lattice; the game's foot cell is 448 cells. Its 0.65 s is not the game's call time.
- The dunes' window was found on the folder's second lidar tile, while `places.json` names the first.
- A curved dark scar at the lower right of the game's 1.875 m panel in `near_devils_postpile.jpg` is not in my list.
- The voxel rock, overhangs and stream cuts the game adds within about 2 m are not in any picture here; the 0.47 m sheets cannot stand for what the game shows on steep rock.
- Puerto Rico's closed-hollow share is not a target for tower karst.

## Two model sets on the same real 30 m ground (3 Dec, 11:53)

Made by `python stage_f/atlas_pilgrim.py bakeoff`. Both sets were given Copernicus 30 m ground at the seven windows and one landform name per place. Sheets `bakeoff_<place>_<level>.jpg` show lidar, Pilgrim's v2 models (`lv75-v2-karst`, `lv-walk-v2`) and this repository's v5 exports (`lv75_v5_pure_s1_dyn`, `lv_walk_v5_s1_dyn`); numbers in `bakeoff.json`.

**Not a fair race yet.** v2 ran through Pilgrim's library (seed 1, climate told, beds from the world's strata); v5 ran through this repository's streamer (seed 42, no climate, beds dropped). A difference between the two can come from the runtime as much as from the weights.

What I see (all seven 1.875 m sheets not yet looked at; these are from Dead Horse Point at both levels, Arches, Devils Postpile and Yosemite at 1.875 m, Crater Lake at 7.5 m):

- At 7.5 m both sets follow the real ground closely. v5 draws gullies on the slopes more sharply at Dead Horse Point; v2 is softer. Neither draws the thin dark cliff bands as sharply as lidar.
- At 1.875 m neither set draws the caprock rim, the ledges below it, or the broken top of the butte at Dead Horse Point. Both give smooth rounded slopes.
- Both sets lay a grain over flat ground that lidar does not have (Arches' sand flat, Yosemite's slabs): worm-like in v2, pebbly in v5.
- v5 draws straight parallel streaks on the left slope at Dead Horse Point at 1.875 m that are not in lidar.
- At Devils Postpile both sets draw ridges across a valley floor that is flat in lidar. The place is forest, and Copernicus is a surface model, so the 30 m input likely carries the canopy. Real 30 m input must be bare ground, which Copernicus is not under trees.
- The two sets differ from each other less than either differs from lidar.

## The stack as designed, with the v5 exports: real 240 m ground in, the 30 m model draws 30 m (3 Dec, 12:12)

Made by `python stage_f/atlas_pilgrim.py chain240`. The owner's recollection, checked: the world's real data is 240 m only (`skeleton240/index.json`: Earth from `cop240_global.tif`, Mars from a 200 m map; Venus, Pluto and the Moon from the 240 m model), and the 30 m model draws 30 m from it. Here the 240 m ground is read from that same source file at the seven windows and run through this repository's v5 exports (30 m, 7.5 m, walking). Sheets `chain240_<place>_<level>.jpg`: lidar, v5 from 240 m, v5's finer models on Copernicus 30 m, the game today. Numbers in `chain240.json`.

At 30 m on the same 3.84 km, height difference from lidar (RMS, means removed) and ground over 30 degrees:

| place | over 30 deg: lidar / Copernicus 30 m / v5 30 m model from 240 m / game today (%) | height difference from lidar: Copernicus / v5 from 240 m / game (m) |
|---|---|---|
| arches | 0.32 / 0.19 / 0.0 / 0.0 | 0.8 / 4.5 / 4.6 |
| crater_lake | 15.85 / 14.26 / 11.82 / 12.93 | 9.4 / 15.0 / 15.2 |
| dead_horse_point | 31.77 / 28.93 / 15.24 / 17.97 | 11.0 / 24.5 / 26.4 |
| death_valley | 0.0 / 0.0 / 0.0 / 0.0 | 0.2 / 1.5 / 11.4 |
| devils_postpile | 11.49 / 9.85 / 5.07 / 4.29 | 3.8 / 14.0 / 14.2 |
| great_sand_dunes | 14.22 / 13.23 / 4.58 / 4.05 | 1.9 / 14.2 / 13.7 |
| yosemite | 20.97 / 20.06 / 17.41 / 15.34 | 13.2 / 26.3 / 25.8 |

What I see (the three 7.5 m sheets of Dead Horse Point, Great Sand Dunes and Yosemite; the other eleven not yet looked at):

- From 240 m the 30 m model does not recover what 240 m cannot hold. At Dead Horse Point the mesas, the narrow neck and the side canyons are replaced by broad rounded slopes; at the dunes the sharp fan of ridges becomes soft lobes; at Yosemite the cliff line is in a different place and shape.
- The v5 chain from 240 m is cleaner than the game today (less grain), and shows bands that follow the contours at the lower right of Dead Horse Point.
- With Copernicus 30 m as the parent the same finer models draw the real place closely.
- Limits: the 240 m ground is my bilinear reading of the source file, not the baked store's own tiles; one landform name per place; seed 42.

## Correction: the world's stored 240 m ground is softer than the 240 m the models were trained on (3 Dec, 12:17)

The owner said the section above had to be wrong, because the models drew real Earth ground well when they were trained. It was wrong in its reading. Made by `in240.py` in this folder (run from `build/atlas/m2/run/`); sheets `in240_<place>_7.5.jpg` and `in240_<place>_grids.jpg`, numbers in `in240.json`.

The same v5 chain was run twice at six places. Input A is the 240 m ground read from `cop240_global.tif`, the file the world's 240 m store was baked from. Input B is 240 m made as 8 by 8 means of Copernicus 30 m ground on the world's lattice, which is how the training pairs make it (Pilgrim's `lv30_data.py`: "Center 32x32 ... ALWAYS exact 8x8 mean of g30"; only the outer ring of a training box comes from the mosaic).

| place | at 30 m, over 30 deg: lidar / Copernicus 30 m / from A / from B (%) | height difference from lidar at 30 m: Copernicus / A / B (m) | at 7.5 m, over 45 deg: lidar / from A / from B (%) | A minus B (m RMS) | relief under about 1 km in A / B (m RMS) |
|---|---|---|---|---|---|
| dead_horse_point | 31.77 / 28.93 / 15.24 / 26.63 | 11.0 / 24.5 / 19.3 | 10.92 / 3.49 / 8.81 | 10.2 | 49.0 / 54.1 |
| great_sand_dunes | 14.22 / 13.23 / 4.58 / 14.92 | 1.9 / 14.2 / 10.2 | 1.14 / 0.45 / 2.03 | 7.5 | 31.2 / 34.4 |
| yosemite | 20.97 / 20.06 / 17.41 / 22.49 | 13.2 / 26.3 / 21.9 | 7.1 / 4.71 / 6.57 | 11.4 | 68.2 / 72.3 |
| arches | 0.32 / 0.19 / 0.0 / 0.1 | 0.8 / 4.5 / 4.0 | 0.35 / 0.0 / 0.1 | 4.8 | 22.1 / 24.2 |
| devils_postpile | 11.49 / 9.85 / 5.07 / 10.56 | 3.8 / 14.0 / 12.9 | 1.36 / 0.45 / 2.2 | 9.1 | 54.0 / 57.5 |
| crater_lake | 15.85 / 14.26 / 11.82 / 13.39 | 9.4 / 15.0 / 13.8 | 4.45 / 3.68 / 4.7 | 5.4 | 35.7 / 38.0 |

- From B the models draw sharp ground of the right kind: cliff bands, benches and rims at Dead Horse Point, a sharp fan of ridges at the dunes (looked at: those two 7.5 m sheets and the Dead Horse Point grids). From A, the same models draw the soft ground of the section above.
- A and B look nearly the same as pictures. A has about a tenth less relief under 1 km and differs from B by 5 to 11 m RMS. The mosaic is an average onto 8 arc-second pixels (about 247 m by 195 m at 38 degrees north), and the bake then reads it bilinearly at 16 points a cell: two resamplings where training had one exact mean.
- So the loss of cliffs and ridges in the game today is the softened 240 m store, not the 30 m model and not 240 m as such. The sentence above, "from 240 m the 30 m model does not recover what 240 m cannot hold", is withdrawn.
- What B does not do: draw the exact place. The mesas and neck at Dead Horse Point are of the right kind but not the real ones; the height difference from lidar at 30 m stays well above Copernicus 30 m's.
- Limits: v5 exports through this repository's streamer only; Pilgrim's v2 models were not run on B; A is my bilinear reading of the mosaic, not the baked store's own tiles (the game today, which reads the store, looks like A); four of the six 7.5 m sheets and five of the six grid sheets not yet looked at.

## Correction of labels, and the three 30 m exports run side by side (3 Dec, 12:31)

**Label error in the two sections above.** The streamer's default 30 m export is `build/exports/lv30_v2_karst_ane` (`stage_f/infinite_streamer.py` line 356; the same weights as Pilgrim's `lv30-v2-karst-models`, sha1 `6215aad3`), and neither `chain240` nor `in240.py` chose another. So every "v5 30 m model" above, in `chain240.json` (key `v5_30m_model_from_240m`) and on the `chain240_*` and `in240_*` sheets is the **v2-karst** 30 m model; only the 7.5 m and walking models in those runs are v5. For the families canyon, table_mountains, sandstone_hills and karst_plateau the streamer also runs a smoothing and bench-adding pass after the 30 m model (`_apply_sedimentary_strata_30`, on by default); it was on at Dead Horse Point and Arches in those runs and moves the ground there by up to 27 m and 9 m.

**`lv30race.py`** (sheets `lv30race_<place>_B.jpg` and `_more.jpg`, numbers `lv30race.json`): v2-karst, v2 plain (Pilgrim's `lv30-v2-models`, the student of the 21 Nov exam) and v5 (`lv30_v5_s1_ane`), each from input A (the world's 240 m) and input B (8 by 8 means of Copernicus 30 m), through the streamer, judged at 30 m on 3.84 km at seven places. **`lv30cue.py`** (sheets `lv30cue_<place>.jpg`, numbers `lv30cue.json`): the v2-karst and v5 30 m models called directly with the streamer's arithmetic, without the post-pass, with the blur cue v2 was trained with (blur plane and `scale_eff`) and with climate switchable. Without the post-pass the direct call matches the streamer within 0.33 m at the four places whose family the pass skips (Death Valley differs by 11 m, not explained).

Relief finer than 240 m (RMS m) and height error against lidar (RMS m, means removed), direct calls:

| place | relief: lidar / Copernicus 30 m / v2 from A / v2 from A told blur 0.45 / v2 from B / v5 from A / v5 from B | height error: Copernicus / v2 A / v2 A blur 0.45 / v2 B / v5 B |
|---|---|---|
| dead_horse_point | 25.75 / 23.24 / 17.36 / 25.73 / 23.91 / 17.61 / 24.5 | 11.0 / 24.4 / 24.8 / 19.6 / 21.2 |
| great_sand_dunes | 11.21 / 10.74 / 6.42 / 9.13 / 11.66 / 6.2 / 11.22 | 1.9 / 14.2 / 14.2 / 10.2 / 9.6 |
| yosemite | 24.0 / 21.68 / 16.85 / 22.79 / 23.44 / 16.7 / 23.47 | 13.2 / 26.3 / 25.9 / 21.9 / 21.9 |
| arches | 4.49 / 4.23 / 2.43 / 4.01 / 4.42 / 2.29 / 4.22 | 0.8 / 4.5 / 4.9 / 4.3 / 4.1 |
| devils_postpile | 13.45 / 12.71 / 9.97 / 14.04 / 13.08 / 9.67 / 12.73 | 3.8 / 14.0 / 15.3 / 12.9 / 12.0 |
| crater_lake | 16.68 / 15.25 / 12.42 / 16.86 / 15.61 / 11.98 / 15.03 | 9.4 / 15.0 / 16.5 / 13.8 / 13.5 |
| death_valley | 0.76 / 0.75 / 0.72 / 1.05 / 0.68 / 0.61 / 0.64 | 0.2 / 1.6 / 1.9 / 1.4 / 1.3 |

- v2-karst, v2 plain and v5 are within a few percent of each other at 30 m on every measure here. Neither generation is ahead.
- From B, v2-karst's fine relief is closer to lidar's than Copernicus 30 m's is at six of the seven places (Death Valley is the exception); the models are also free of the speckle Copernicus shows on Yosemite's slopes. Point for point, Copernicus 30 m is closer to lidar everywhere.
- From A, against B, v2-karst has 20 to 45 % less fine relief at six places (Crater Lake least, the dunes and Arches most); Death Valley's flat pan is unchanged. v5 loses the same.
- Telling v2 that input A is blurred by 0.45 cells brings the amount of relief back (0.30 does almost nothing, 0.60 doubles it), but the relief is not better placed: its correlation with lidar falls and the height error does not improve. Input B gives both the amount and the better placement. Climate told or not changes little.
- Two scouts read the training history (their reports are not kept here). In both repositories the exams of the 30 m model fed it 240 m made as exact 8 by 8 means of the truth and scored statistics only (amount, bands, KID, slope shares), never height error; "beating Copernicus" in Pilgrim's exam of 21 Nov is the model drawing more steep ground than Copernicus's own 30 m at 9 of 10 held-out sites. Pilgrim's runtime tells the model blur 0 on Earth. No exam in either repository fed the model the mosaic or the world's store.
- Limits: looked at three of the 21 new sheets; the scouts' claims about Pilgrim's code were not re-read by me except the training-box lines and the streamer's default export and post-pass.

## The 30 m model at native size, fed the exam's way (3 Dec, 12:37)

The owner said none of the 30 m pictures above look close to lidar. They do not, and the pictures were at fault: the `lv30race_*` and `lv30cue_*` sheets enlarge a 3.84 km crop to 4 pixels a cell, and the earlier ones add the soft store, the streamer's post-pass and the wrong label. Two reruns at 1 pixel a cell on the model's whole 7.68 km tile:

**`exam_redo.py`** runs the exam's own 31 held-out windows (`build/stage_f_fixtures/exam30_windows.npz`, 240 m = exact 8 by 8 mean of the truth) through my direct caller; sheets `exam_<idx>.jpg` (five kept), numbers `exam_redo.json`. Median over the 31 windows: relief under 240 m against the truth 1.025 for v2 and 1.014 for v5 (the exam's own figure for v2 was 0.996), correlation of that relief with the truth 0.67 and 0.68. So the caller feeds the model as the exam did. On the three sheets looked at (Grand Canyon, a table-mountain and a sandstone-hills lidar window) the drawn ground is close to the truth at this size: the rim lines, side canyons and gullies sit where the truth has them. Height error is not better than the smoothly enlarged 240 m input (median 10.0 m for v2 against 9.0 m): the model adds relief of the right kind in about the right places, it does not measure the place.

**`exam_dhp.py`** does the same at four of my lidar places, on a 7.68 km tile inside the 30 m lidar square of `level30`: the 240 m box as the exam makes it (exact means of the lidar, ring from Copernicus means), from Copernicus means only, and from the world's mosaic; sheets `examway_<place>_1.jpg` and `_2.jpg`, numbers `exam_dhp.json`.

| place | correlation with lidar of relief under 240 m: Copernicus 30 m / v2 from lidar means / v2 from Copernicus means / v2 from the world's 240 m | relief under 240 m against lidar: same four | ground over 30 deg (%): lidar / same four |
|---|---|---|---|
| dead_horse_point | 0.926 / 0.756 / 0.732 / 0.621 | 0.906 / 1.033 / 0.984 / 0.715 | 25.8 / 24.1 / 24.2 / 23.8 / 15.9 |
| yosemite | 0.914 / 0.713 / 0.681 / 0.642 | 0.925 / 1.138 / 1.032 / 0.749 | 10.4 / 10.2 / 11.3 / 11.0 / 8.2 |
| crater_lake | 0.916 / 0.801 / 0.778 / 0.707 | 0.960 / 1.046 / 1.024 / 0.765 | 7.4 / 7.0 / 6.9 / 6.9 / 5.3 |
| devils_postpile | 0.976 / 0.673 / 0.673 / 0.649 | 0.960 / 0.983 / 0.958 / 0.736 | 8.9 / 8.1 / 8.4 / 7.8 / 4.2 |

- Looked at: both Dead Horse Point sheets and Yosemite's first. At Dead Horse Point the model from lidar means and from Copernicus means both read as the real place at this size, with the mesa rims and alcoves in place; from the world's 240 m the same mesas are there with soft rims and smoothed alcoves. v5 from lidar means draws harder dark rim lines than lidar has.
- Copernicus means do nearly as well as lidar means, so the rebake can use the 30 m tiles.
- v2 plain, v2-karst and v5 stay within a few percent of each other here too.
