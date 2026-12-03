# 2A baseline, 2 December 2026 (contract step 0.7)

Real ground (USGS 3DEP, Dead Horse Point, Utah) against the yomi_prime world at the 2A pin (104.6 km, 127.0 km), read from the cascade with no panel physics and no change to any height. This is the starting point for milestone M1. It is not a result and carries no score.

Made by `python stage_f/atlas_sheet.py baseline2a` at commit `5f32f5e` of branch `atlas/takeover`.

## Files

- `baseline_2a_sheet.jpg`: four terrains. Left column real, right column synthetic, two views each.
- `ladder_240m.jpg`, `ladder_30m.jpg`, `ladder_7p5m.jpg`: top-down hillshades, light from the north-west, real beside world at each cell size.
- `baseline_2a_log.json`: the four views, render times, quad counts and the numbers in the table below.

## How the pictures were made

- One framing rule (`stage_f/atlas_frame.py`) run on a 10 km square of each terrain at 30 m cells. No camera or sun was placed by hand. The rule picks its own subject on each terrain, so the two columns do not show the same kind of place by construction: on the real tile it looks east off a canyon rim, on the world it looks west from above the upper wall of a canyon, down into it.
- One render job (`stage_f/pure_renderer.py`): one diffuse clay material, one sun, a sky. No water, no meshes, no haze, no displacement. `atlas_sheet.audit_job` checks this on every job.
- Real rings at 1, 2, 4, 8, 16 and 32 m cells; world rings at 0.94, 1.875, 3.75, 7.5, 15 and 30 m. Each ring ends where one cell spans one pixel. Fine data is only ever averaged. Real ground beyond the 1 m tile comes from the 3DEP 10 m product.
- In the 7.5 m ladder the real side has 8 m cells, because the 1 m tile averages exactly to 8 m and not to 7.5 m.

| View | Camera (m) | Looks | Height over ground (m) | Nearest ground (m) | Local relief (m) | Quads |
|---|---|---|---:|---:|---:|---:|
| real 1 | 5535, 5895, 1771 (tile metres) | east | 120 | 390 | 665 | 1,745,140 |
| real 2 | 6135, 3045, 1676 (tile metres) | east | 120 | 365 | 593 | 1,732,557 |
| world 1 | 103365, 125025, 2328 | west | 270 | 350 | 951 | 1,431,403 |
| world 2 | 104625, 126615, 2244 | west | 220 | 350 | 829 | 1,780,930 |

## Numbers by level

Alarm-style numbers only. They can show a gap. They do not grade anything.

| Cells | Ground | Relief (m) | Median slope (deg) | Under 5 deg (%) | Over 25 deg (%) | Over 40 deg (%) |
|---|---|---:|---:|---:|---:|---:|
| 240 m, 30.7 km square | real | 727 | 6.0 | 44.4 | 8.8 | 0.0 |
| 240 m, 30.7 km square | world | 1791 | 2.5 | 65.2 | 4.2 | 0.0 |
| 30 m, 10 km square | real | 710 | 12.2 | 29.1 | 30.9 | 10.3 |
| 30 m, 10 km square | world | 1290 | 8.2 | 37.2 | 15.5 | 2.9 |
| 7.5 m (real at 8 m), 10 km square | real | 711 | 12.7 | 27.8 | 32.4 | 11.3 |
| 7.5 m (real at 8 m), 10 km square | world | 1291 | 8.7 | 36.6 | 19.5 | 5.8 |

## Where the mesas and cliff lines go missing

Corrected on 2 December at step 1.1. The first version of this section read the 240 m hillshade with its relief upside down and said the world there was a plain crossed by a ridge, with no flat-topped block and no canyon. The heights say otherwise, and the paragraph below replaces it.

At 240 m cells the world around the pin is a plateau at about 2,200 to 2,350 m (53 % of the 30.7 km square lies above 2,200 m) cut by one canyon that runs in from the south-west corner, where its floor is at 559 m, and heads near the pin. So the coarse layout of a plateau and a canyon is present. What is missing at 240 m:

- The canyon is about 1,700 m deep at the edge of the square. The real square has 727 m of relief in all.
- Each wall is a single slope from rim to floor, cut by evenly spaced side gullies at right angles to the canyon. There is no bench part-way down, and no scarp that keeps its height along the wall. The real ground at 240 m is already a set of flat surfaces at a few fixed heights bounded by long continuous scarps.
- The plateau top has nothing on it: no shallow drainage, no second level, no outlier. The real upland is cut by narrow branching canyons.
- There is one trunk canyon with no tributary canyons. The real square has several orders of them.

The 30 m and 7.5 m levels add ridges and gullies to those walls but keep their shape: at 30 m the world has less than a third of the real share of ground steeper than 40 degrees (2.9 % against 10.3 %), and nowhere a level bench, a cliff band that holds its height along a wall, or a sharp rim. So the stepped walls are not lost at the fine levels. They are absent from the 240 m state those levels are conditioned on.

## What looks wrong in these pictures themselves

1. Real view 1 is mostly in shadow. The rule puts the sun 80 degrees left of the view at 26 degrees; looking east from under a north-facing wall that leaves the foreground dark. The rule was not changed to fix it.
2. The real cliffs show as smooth vertical sheets (left edge of real view 1, right edge of real view 2). A height grid has one height per cell, so a cliff face is a stretched quad with nothing on it. This is true of the data and equally of the world. The contract leaves the near-wall 3D mesh out of scope.
3. Shadows that enter the frame from ground outside it are cast by a 60 m grid and are placed only to within about 60 m, on both sides alike. The limit is the 1.8 M quad guard.
4. Ground further than 22.4 km from the camera is not drawn on either side, so both horizons are cut.
5. Beyond the 1 m tile the real ground is the 10 m product, stored in this file in steps of 0.25 m. It is used only where one of its cells spans two pixels or less.
6. The mesh is smooth-shaded and the render is denoised, on both sides alike. Neither has been compared with flat shading or with no denoising.
7. World view 2 needed 1,780,930 quads, 99 % of the limit.

## Machine

The first run of this step was refused by the Blender script's own guard (1.94 M quads against 1.8 M); nothing was rendered. The off-frame margin was then cut from 6 % to 3 % and the shadow-only grid from 30 m to 60 m cells, before any picture existed. On the second run Blender aborted twice while starting the first render (signals 6 and 5) and succeeded on the third start; the other three renders started cleanly. The macOS crash report puts the abort in Cycles' loading of its Metal shader archive, with almost no memory in use. Free memory was 95 % and free disk 401 GiB afterwards. `atlas_sheet.render_view` now counts quads before starting Blender, so a job over the limit is refused without a Blender start.
