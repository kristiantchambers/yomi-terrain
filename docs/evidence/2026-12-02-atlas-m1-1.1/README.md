# Step 1.1: one rock column in the world lithology (2 December 2026)

Milestone M1 of `docs/atlas_contract.md`. Nothing here changes a height. It is not a result and carries no score.

Made by `python stage_f/atlas_geology.py sections2a` on branch `atlas/takeover`.

## What changed

- The world's lithology settings (`LithologyConfig`, set in `stage_g/world_builder.py`) now carry one rock column for the plateau province and one datum. `eval_lithology_surface` returns the unit at each point from the same stratigraphic height it already computed, so the units follow the world's dip, folds and faults.
- `colorado_plateau_column` (`physics/engine.py`) and `utah_pin_column` (`physics/nested_state.py`) are deleted. So is the rule that tied the column to the 72nd percentile of a panel's heights.
- `refine_canyon_nested` now has to be given its units. Nothing calls it. Plate 2A of the atlas script is a placeholder until step 1.5 rebuilds it from world state. The hand-camera proof driver in `physics/nested_state.py` is deleted.

## The column

Source: S. W. Lohman, 1974, *The Geologic Story of Canyonlands National Park*, U.S. Geological Survey Bulletin 1327, figure 9, "Rock column of Canyonlands National Park". Order and thickness ranges are as printed.

Datum: the top of the Kayenta Formation passes through the world point (108,960 m, 127,200 m, 2,310 m). That is the highest ground of the frozen 960 m world within five cells of the 2A pin (cell row 132, column 113). Lohman has the Kayenta capping most high mesas. Heights below are stratigraphic heights: the world's dip (0.028 east, 0.012 north, beds falling to the west-south-west at 1.75 degrees), folds and faults are added on top of them.

| Unit | Printed range (ft) | Used (m) | Base (m) | Top (m) | Class | Basis for the class |
|---|---:|---:|---:|---:|---|---|
| Rocks younger than the Entrada Sandstone | none | open | -1897 | | slope | assumed; not in the part of the column used |
| Entrada Sandstone | 400 to 500 | 137.2 | -2034 | -1897 | cliff | "forms steep-sided buttes" |
| Navajo Sandstone | 325 to 550 | 133.3 | -2167 | -2034 | cliff | assumed from "residual rounded patches on highest mesas" |
| Kayenta Formation | 160 to 300 | 70.1 | -2237 | -2167 | cliff | "caps most high mesas and forms tops of highest cliffs" |
| Wingate Sandstone | 210 to 340 | 83.8 | -2321 | -2237 | cliff | "forms highest cliffs" |
| Chinle Formation, upper member | 205 to 740 | 144.0 | -2465 | -2321 | slope | "forms steep slopes at base of highest cliffs" |
| Chinle Formation, Moss Back Member | 0 to 80 | 12.2 | -2477 | -2465 | cliff | assumed from the rock type (sandstone and conglomerate) |
| Moenkopi Formation, upper member | 250 to 940 | 181.4 | -2659 | -2477 | slope | "forms slopes broken by thin ledges" |
| Moenkopi Formation, Hoskinnini Tongue | 0 to 120 | 18.3 | -2677 | -2659 | cliff | "forms ledges" |
| Cutler Formation, White Rim Sandstone Member | 45 (see below) | 13.7 | -2691 | -2677 | cliff | caps the White Rim bench (Lohman, text) |
| Cutler Formation, Organ Rock Tongue | 305 (see below) | 93.0 | -2784 | -2691 | slope | assumed |
| Cutler Formation, Cedar Mesa Sandstone Member | 500 to 600 | 167.6 | -2951 | -2784 | cliff | text: hard and well cemented |
| Rico Formation | 250 to 585 | 127.3 | -3079 | -2951 | slope | "forms moderately steep slopes" |
| Hermosa Formation, upper member | 900 to 1,800 | 411.5 | -3490 | -3079 | cliff | "forms steep canyon walls" |
| Paradox Member and older rocks | none | open | | -3490 | slope | assumed; no thickness printed |

Choices that are mine and not Lohman's:

1. Each unit gets the midpoint of its printed range. The ranges cover the whole park and are wide (the upper Moenkopi is 250 to 940 ft). A measured section at Dead Horse Point would be tighter. None was read.
2. The figure prints the Cutler Formation undivided at 800 to 1,000 ft. The split into three members uses statements in the bulletin's text: Cedar Mesa "500 to 600 feet or more" (550 used), a 305 ft spire of Organ Rock in Monument Basin (a lower bound, used as the thickness), and the White Rim as the 45 ft left of the 900 ft midpoint. The White Rim number is arithmetic, not a measured thickness.
3. The class of each unit is read from how the figure says it weathers. Four classes are assumptions, marked in the table.

Properties by class, as printed in Table III of Ward, Berlin & Anderson 2011 (*Earth Surf. Process. Landforms* 36, 1023-1043), read from the cached paper:

| Class | Ward's rock type | Fluvial erodibility, 1/(m/yr), m = n = 1 | Bare-rock regolith production (m/yr) | Falloff depth (m) | Rockfall source above slope (m/m) |
|---|---|---:|---:|---:|---:|
| cliff | caprock (rocktype 1) | 1.0e-7 | 1.0e-6 | 0.003 | 3 |
| slope | default substrate (rocktype 0) | 5.0e-6 | 0.01 | 0.01 | never |

Ward's caprock is Book Cliffs sandstone and the substrate is Mancos Shale. Giving those two sets of numbers to the Canyonlands units by class is a deviation from the source and is logged as one. No solver uses these numbers yet. Step 1.3 tests the rule they belong to.

Joint spacing and parting are fields of each unit and are unset. No source for them has been read. The contract lists them as part of the column, so this is a gap, recorded in the status file.

## The sections

`sections_2a.jpg`: two vertical sections through the pin's 240 m cell, each 30.72 km long, west to east and south to north, heights drawn four times too tall. Colours are units; dark is the cliff class, pale the slope class. The black line is the world's surface at 240 m cells and the blue line the same at 30 m cells over the middle 10 km. `sections_2a.json` holds the numbers.

Share of the 10 km square's surface on each unit, at 30 m cells: Navajo 22.9 %, Kayenta 13.2 %, Wingate 7.8 %, upper Chinle 14.2 %, Moss Back 0.9 %, upper Moenkopi 14.1 %, Hoskinnini 1.5 %, White Rim 1.0 %, Organ Rock 4.9 %, Cedar Mesa 7.6 %, Rico 4.9 %, upper Hermosa 7.0 %.

## What is wrong or unresolved

1. **The plateau top does not follow a bed.** The world's plateau is level at about 2,300 m while the beds under it dip at 1.75 degrees. East of the pin the level top runs from the Navajo Sandstone to the upper Moenkopi in 13 km, across about 415 m of section. Over the 30.7 km square, 45 % of the ground above 2,200 m lies on slope-class units (30 % on the upper Moenkopi, 15 % on the upper Chinle). On real ground a mesa top is the stripped top of one resistant unit. A flat top on soft rock is a form this column says should not last, and the 960 m state that holds it there is frozen for M1. This is the first thing step 1.4 has to face.
2. **The canyon is deeper than the column's benches.** At the pin the canyon cuts from the Navajo down through the Rico into the upper Hermosa, about 1,000 m of section, where the real square has 710 m of relief in all.
3. **A fault is drawn as a bend.** The world's first fault (190 m of throw) passes about 250 m from the pin. The lithology function spreads its offset over about a kilometre, so the beds bend there instead of breaking (south-to-north section, km 14 to 16).
4. **Two bed descriptions now exist.** The native function still computes hardness from repeating invented beds every 110 m. The frozen 960 m world was built with that hardness. The named units are looked up from the same stratigraphic height and ignore those beds. From 240 m down only the named units will be used; the old hardness stays because removing it would change the 960 m world.
5. **The cliff solver has its own dip and fold.** `yomi_cliff_bench.h` computes bed heights from its own five parameters, which are not the world's. It is not called by anything now. Step 1.3 decides which rule stays, and the one that stays has to take bed heights from the lithology function.
6. **The unit index means nothing inside an intrusion**, where the native function returns the plain height. The nearest intrusion is 23 km from the pin (radius 4.5 km).
7. **Everything structural is invented.** Dip, fold wavelength, fault positions and joints in the native function come from no source. They are tagged as such in the file.

## Lint on the lithology files

`python stage_f/atlas_lint.py --untagged FILE`: `physics/native/yomi_lithology.h` 0 untagged (30 before), `physics/engine.py` 0 untagged (14 before, all in its selftest), `stage_f/atlas_geology.py` 0. Whole production path: 933 untagged of 1,202 calls (999 of 1,223 before this step).
