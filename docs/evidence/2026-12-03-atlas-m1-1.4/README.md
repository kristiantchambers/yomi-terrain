# Step 1.4: ladder exam of the trained nets on real plateau ground

3 Dec 2026. Made by `stage_f/atlas_exam.py` (`run75`, `run30`, `chain`, `probe`, `report`). The criteria were written in the run log at 09:35, before the first run. Nothing here is a grade. The step is **not closed**: parts of it could not be run with what is on disk (below).

## What looks wrong, first

1. **The beds channel is not a lever.** Telling the 7.5 m model that every height is a cliff band changes its ground by 3 to 4 m RMS and its steep area by about one percentage point. On a level plateau it draws no cliff at all. The walk model moves by 4 to 7 cm. So no field made from the rock column can place cliffs through this channel.
2. **The 7.5 m ground is softer than lidar.** Rims are rounder, the small alcoves and notched edges of real rims are missing, and slopes carry a ribbed texture that the lidar does not have (see `sheet75_az-x42y401-mixed.jpg`).
3. **Glen Canyon window (`az-x45y409-mixed`):** the lidar has a level water surface in a meander; the synthetic fills it with invented relief, and its steep area is 55 % of the real one (alarm in both arms).
4. **Chained from 240 m (Grand Canyon tile):** large forms sit in about the right places, but the fine gully dissection of the real slopes is mostly absent, and ledges are drawn as parallel wavy lines. Area over 45 degrees at 7.5 m is 6.4 % against 3.3 % in the survey; the survey is itself soft (10 m) and striped.
5. **Three rungs have no honest fixture on disk.** The recipe's 30 m exam feeds the model the 8 x 8 average of its own truth (measured: 0.000 m RMS difference for every window), and its walk exam does the same at 4 x. No place on disk has 1 m lidar together with a coarse input that is independent of it. So the 30 m model and the walk models were not examined, and the 1 m half of the contract's arm rule could not be evaluated.
6. **The column arm was not run.** No exam window has a rock column and a contact elevation that I can cite. Point 1 says what it would have shown.

## The 7.5 m rung (honest: Copernicus 30 m in, lidar as truth)

16 canyon-labelled windows of `exam_windows.npz` (1.5 km each) and the held-out Grand Canyon tile (5.4 km, 10 m survey as truth), drawn through the streamer as the 2A path draws (as_trained_inputs, export `lv75_v5_pure_s1_dyn`, family canyon, seed 42). Arms: beds dropped; beds from the truth (ceiling probe). Each cell is real / dropped / truth. An alarm is a value outside 0.67 to 1.5 times the real one (floors for near-zero real values are in the run log).

| window | area_pct_over_45: real / dropped / truth | area_pct_over_60: real / dropped / truth | cliff_line_km_per_km2: real / dropped / truth | max_steep_share: real / dropped / truth | alarms dropped | alarms truth | told-drawn corr dropped / truth |
|---|---|---|---|---|---|---|---|
| az-x37y400-mixed | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | none | none | n/a / n/a |
| az-x37y400-typical | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | none | none | n/a / n/a |
| az-x37y402-mixed | 15.8 / 18.6 / 18.2 | 7.99 / 9.82 / 9.73 | 5.94 / 6.13 / 5.94 | 0.858 / 0.834 / 0.872 | none | none | 0.67 / 0.65 |
| az-x37y402-rim | 7.68 / 7.7 / 7.65 | 2.86 / 2.83 / 2.71 | 2.71 / 2.48 / 2.41 | 0.646 / 0.602 / 0.713 | none | none | 0.75 / 0.78 |
| az-x37y402-typical | 1.01 / 1.3 / 0.976 | 0.333 / 0.325 / 0.299 | 0.292 / 0.285 / 0.28 | 0.322 / 0.271 / 0.382 | none | none | 0.94 / 0.94 |
| az-x37y403-mixed | 6.24 / 8.18 / 7.87 | 1.89 / 2.34 / 2.47 | 1.87 / 2.01 / 2.06 | 0.536 / 0.67 / 0.728 | none | none | 0.99 / 0.99 |
| az-x38y398-mixed | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | none | none | n/a / n/a |
| az-x38y398-typical | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | none | none | n/a / n/a |
| az-x42y401-mixed | 33.8 / 36.5 / 37.4 | 17.8 / 17 / 17.4 | 11.4 / 10.2 / 10.3 | 0.81 / 0.785 / 0.772 | none | none | 0.53 / 0.58 |
| az-x42y401-typical | 12 / 16.2 / 15.6 | 4.91 / 5.2 / 4.97 | 3.47 / 3.4 / 3.17 | 0.897 / 0.596 / 0.606 | share | none | 0.93 / 0.95 |
| az-x45y409-mixed | 7.65 / 5.2 / 5.78 | 4.9 / 2.71 / 2.9 | 2.74 / 2.16 / 2.4 | 1 / 0.633 / 0.603 | 60, share | 60, share | 0.56 / 0.49 |
| az-x45y409-typical | 0.825 / 1.01 / 0.997 | 0.0234 / 0.128 / 0.112 | 0.0467 / 0.163 / 0.143 | 0.0242 / 0.0393 / 0.0393 | none | none | 0.89 / 0.88 |
| ut-x49y419-mixed | 1.72 / 1.89 / 1.86 | 0.276 / 0.224 / 0.221 | 0.405 / 0.355 / 0.348 | 0.11 / 0.153 / 0.153 | none | none | 0.91 / 0.90 |
| ut-x49y419-typical | 0.0104 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0.00023 / 0 / 0 | none | none | n/a / n/a |
| ut-x50y417-mixed | 14.5 / 16.9 / 16.8 | 4.72 / 6.44 / 6.46 | 4.51 / 5.18 / 5.16 | 0.266 / 0.508 / 0.517 | share | share | 0.89 / 0.88 |
| ut-x50y417-typical | 2.61 / 2.74 / 2.72 | 1.27 / 1.37 / 1.39 | 0.998 / 1.15 / 1.15 | 0.132 / 0.165 / 0.174 | none | none | 0.87 / 0.88 |
| grand-canyon-x41y402 | 6.28 / 6.8 / 6.76 | 2.72 / 2.76 / 2.77 | 1.82 / 1.94 / 1.93 | 0.537 / 0.548 / 0.489 | none | none | 0.91 / 0.93 |
windows with an alarm: dropped 3 of 17, truth 2 of 17

The one window that separates the arms (`az-x42y401-typical`) has ratios 0.664 and 0.676 against a limit of 0.67.

Inputs passed to the model for every tile: noise; the parent upsampled and centred; its high-pass; the log size plane; drainage area from D8 on the whole Copernicus grid; ones; beds and its told flag as the arm says; family canyon told; climate zero; amount not told. That is the list of recipe section 10 and step 1.2.

Sheets: `sheet75_<window>.jpg`, one per window: real, dropped, truth.

## The probe (not an exam: how far can the channel move the ground?)

Area steeper than 50 degrees (%) at 7.5 m, the same window drawn with four beds fields; then the walk model at 1.875 m on the middle 480 m.

| window | real | dropped | from truth | all zero, told 1 | all one, told 1 | RMS change from dropped: truth / all one (m) | walk: dropped / all one | walk RMS change (m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| az-x37y402-mixed | 12.6 | 15.3 | 15.1 | 15.3 | 15.6 | 2.72 / 3.07 | 10.01 / 10.01 | 0.069 |
| az-x42y401-mixed | 27.3 | 28.6 | 29.1 | 28.3 | 29.7 | 4.25 / 3.39 | 12.80 / 12.80 | 0.036 |
| az-x45y409-mixed | 6.6 | 4.3 | 4.7 | 4.1 | 4.8 | 3.09 / 3.77 | 10.91 / 10.97 | 0.065 |
| ut-x50y417-mixed | 10.1 | 12.5 | 12.5 | 12.0 | 13.2 | 1.05 / 4.21 | 16.17 / 16.29 | 0.049 |
| az-x37y400-mixed | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.01 / 0.11 | 0.00 / 0.00 | 0.009 |

In the world at the 2A pin (3.84 km at 7.5 m; 960 m at 1.875 m), beds dropped against all one at every level: 3.25 % against 4.38 % at 7.5 m, and 8.30 % against 10.99 % at 1.875 m. Real windows of the Dead Horse Point tile have 10 to 13 % at 7.5 m (step 1.2).

## Chained from 240 m (one site, honest)

The held-out Grand Canyon tile. The only input is Copernicus averaged to 240 m (58 x 58 cells; the model's 64-cell patch is filled out with three repeated rim cells on each side, a departure). The 30 m and 7.5 m models draw the rest. Truth is the 10 m survey.

| | real | drawn |
|---|---:|---:|
| 7.5 m, 3.36 km: area over 45 deg (%) | 3.26 | 6.40 |
| area over 60 deg (%) | 1.30 | 1.09 |
| cliff line (km per km2) | 0.93 | 1.16 |
| largest steep share in a 15 m bin | 0.49 | 0.40 |
| 30 m, 5.4 km: area over 25 / 35 / 45 deg (%) | 49.5 / 17.1 / 6.9 | 44.4 / 19.4 / 5.4 |

No alarm by the arm rule. Sheets: `sheet_chain_gc_30m.jpg`, `sheet_chain_gc_7.5m.jpg`.

## The recipe's 30 m windows (shown, not counted)

Their 240 m input is the average of the truth, which the contract's exam excludes. Each cell is real / drawn.

| window | truth | over 25 deg (%) | over 35 deg (%) | over 45 deg (%) | relief under 240 m, RMS (m) |
|---|---|---:|---:|---:|---:|
| h-badlands-12x72y398 | lidar at 30 m | 0.0 / 0.0 | 0.0 / 0.0 | 0.00 / 0.00 | 2.1 / 2.1 |
| h-badlands-13x66y482 | lidar at 30 m | 0.0 / 0.0 | 0.0 / 0.0 | 0.00 / 0.00 | 3.4 / 3.3 |
| h-sandstonehills-12x39y414 | lidar at 30 m | 8.8 / 6.2 | 4.7 / 3.7 | 2.40 / 2.22 | 14.0 / 13.7 |
| h-sandstonepillars-12x61y414 | lidar at 30 m | 4.0 / 4.1 | 1.6 / 1.0 | 0.14 / 0.11 | 8.2 / 8.2 |
| h-tablemountains-12x68y415 | lidar at 30 m | 8.8 / 7.1 | 1.3 / 2.0 | 0.07 / 0.09 | 10.4 / 10.1 |
| grandcanyon | Copernicus at 30 m | 67.8 / 66.4 | 45.1 / 47.0 | 24.09 / 25.15 | 35.6 / 37.8 |
| zion | Copernicus at 30 m | 45.1 / 43.3 | 25.5 / 26.2 | 13.98 / 13.87 | 29.7 / 30.4 |

Sheets: `sheet30_*.jpg`.

## The arm rule, as it stands

- Truth arm: alarms on 2 of 17 windows, under a third. The rule's stop for stage B is not triggered at 7.5 m.
- Dropped arm: 3 of 17, one more than the truth arm, on a window at the limit.
- Column arm: not run.
- 1 m cells: not evaluated.

The rule did not foresee a channel with no effect. What the measurements say is that cliffs at 7.5 m and below follow the parent: where the 30 m ground is steep the models draw cliffs, and where it is level they draw none, whatever the beds channel says.
