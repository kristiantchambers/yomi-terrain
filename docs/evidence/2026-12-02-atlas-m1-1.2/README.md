# Step 1.2: cascade call check (2 December 2026)

Milestone M1 of `docs/atlas_contract.md`, rule R7. Each input of the nets used below 30 m, as `docs/training_recipe.md` section 10 and the training code define it, against what `stage_f/infinite_streamer.py` passes. Nothing here is a result or carries a score.

The deployed nets are `build/exports/lv75_v5_pure_s1_dyn` (30 m to 7.5 m) and `build/exports/lv_walk_v5_s1_dyn` (7.5 m to 1.875 m, then 1.875 m to 0.47 m). Their `meta` gives: 7.5 m net high-pass 8 cells, band 24 cells, floor 0.05 m, beds bins 15 m; walk net high-pass 6, band 5, slope floor 0.005, second-pass amount 0.5. The constants in `stage_f/level_inputs.py` are newer (6, 5, 0.0375 m, 5 m bins); the streamer reads the meta, which is right for the deployed weights.

Two call paths existed at the handover: the ordinary tile path (`_get_75_tile`, `_run_walk_tile`), which every panel's ground below 30 m comes from, and the parent-fed pair (`upsample_parent_75`, `upsample_parent_walk`) that the canyon refinement used.

## The table

| Net | Input | Trained on (source) | Ordinary path, as found | Parent-fed call, as found | 2A path now |
|---|---|---|---|---|---|
| 7.5 m | Parent patch | 96 x 96 cells of 30 m with a real 16-cell halo (recipe 10.3) | match: tiles on the world lattice, real halo | **mismatch**: tiles counted from the array's corner, edge padded by repetition, so border tiles have no real halo and the result moves with the array | ordinary path, reading refined ground by world position |
| 7.5 m | High-pass, band, floor | read from the net's meta (recipe 10.3) | match (8, 24, 0.05) | match | match |
| 7.5 m | Coarse height, high-pass, log scale planes | (h - mean)/200, hp/20, log(s)/3 with clamps (`level_train.assemble_gpu_batch`) | match | match | match |
| 7.5 m | Drainage | log10 of upstream area in m2 over the whole data tile, depressions filled, D8 (`level_data.py`), upsampled on cell centres, divided by 10 | **mismatch**: area counted inside the 96-cell patch only, so no cell can exceed 8.3 km2; upsampled corner to corner | same mismatch | cell-centre upsampling now; whole-window area is read from the refined 30 m level once step 1.4 stores one. Until then still patch-only |
| 7.5 m | Beds | twice the share of ground steeper than 50 degrees in each 15 m elevation bin of the true ground, read at the coarse height; zero with "told" 0 in 30 % of training (`level_inputs.beds`, recipe 4.4) | **mismatch**: `sample_crust_beds`, a rock-resistance wave | **mismatch**: 0.78 x cliff band x a slope gate | dropped: zeros, told 0 |
| 7.5 m | Condition vector | amount untold in the exam draw; family one-hot and told; climate zero | match (family from the world's map) | **mismatch**: family forced to "canyon"; the world says `sandstone_pillars` here | match |
| walk, both passes | Parent patch and centring | 96 x 96 parent cells with a real halo, `up4 - mean` (recipe 10.4) | match | **mismatch**: as for the 7.5 m net | ordinary path |
| walk, both passes | High-pass, band, slope floor | read from meta | match (6, 5, 0.005) | match | match |
| walk, both passes | Coarse height and high-pass planes | clamped at 15 and 20 (`lv_walk_train.assemble_gpu_batch_walk`) | **mismatch**: clamped at 30 (no effect unless a value passes 15 or 20) | same | clamped at 15 and 20 |
| walk, both passes | Drainage | log10 of cells upstream inside the 96-cell patch, upsampled on cell centres, divided by 4, clamped to 1.5 | **mismatch**: corner-to-corner upsampling, clamp 2 | same | as trained |
| walk, both passes | Beds | the whole lidar square's share steeper than 48 degrees by 2 m elevation bin, smoothed over 3 to 12 m; dropped in 25 % of training (recipe 4.5) | **mismatch**: `sample_crust_beds` | **mismatch**: the slope-gated callback | dropped: zeros, told 0 |
| walk, pass 1 | Amount | untold | match | match | match |
| walk, pass 2 | Amount | `cascade_pass2_amount` = +0.50 (recipe 10.4) | **mismatch**: 0.5 times a gate on the tile's 90th-percentile slope (0 at 10 degrees, 1 at 32), untold below 0.02 | same | 0.5, told |

Not applicable at inference: the 7.5 m teacher's guidance 1.35 (the deployed net is the one-step student) and bare-earth truth (a property of the training data).

## The beds channel, measured

`beds_check.py`, `beds_check.json`, `beds_check.jpg`. The trained statistic was computed with the training function itself on four 1.92 km windows of the Dead Horse Point tile, with the 15 m bins of the deployed net.

| Field, one 1.92 km tile of 7.5 m cells | Mean | Max | Share over 0.12 | Variance explained by elevation |
|---|---:|---:|---:|---:|
| real, trained statistic, window (0,0) | 0.285 | 1.00 | 43 % | 0.99 |
| real, window (1,0) | 0.042 | 0.74 | 9 % | 0.95 |
| real, window (0,1) | 0.274 | 1.00 | 50 % | 0.99 |
| real, window (1,1) | 0.226 | 1.00 | 58 % | 0.98 |
| world, handover callback with the old pin column | 0.273 | 0.78 | 47 % | 0.55 |
| world, `sample_crust_beds` | 0.179 | 0.68 | 30 % | 0.98 |
| world, the trained statistic of the cascade's own 7.5 m ground | 0.073 | 0.21 | 23 % | 0.99 |

The trained statistic is a function of elevation alone and reaches 1 where a cliff band crosses the tile. The handover callback is not a function of elevation (its slope gate makes it follow the local slope) and is non-zero over flat ground that lies on a cliff unit. `sample_crust_beds` has the right form but is a cosine wave of invented rock resistance, not a share of steep ground. Ground steeper than 50 degrees is 10 to 13 % of three real windows and 3.6 % of the world tile.

The lithology says which unit is at a point. It does not say what share of the ground at an elevation is steeper than 50 degrees; a mesa top on a cliff unit is flat. So it cannot supply the channel in the trained form, and the channel is dropped the way training dropped it. That is the reading rule R7 prescribes. It gives up a signal the nets do respond to.

## What was changed

- `InfiniteTerrainStreamer(as_trained_inputs=True)` gives the "2A path now" column. The default is off, so no other panel's ground has changed. This is a switch awaiting the owner's judgment at G1.
- `set_refined(scale, H, ox, oy, log10_area_m2)` stores a refined level by world position. Every read of that level returns it where it covers the request, and finer levels are built from it by the ordinary tile path. Tested in `check_as_trained.py`: storing the cascade's own 30 m ground changes nothing at 7.5 m (0.0 m); a 50 m block added to the stored 30 m ground comes through at 7.5 m (68.5 m at most, 13 % of cells changed by more than 0.5 m); the stored grid reads back exactly.
- `physics/nested_state.py` is deleted. Its refinement tiled from the array corner, fed the mismatched beds callback, forced the family and feathered its edges with a blend mask. Contract appendix A had it as "keep"; the Changes log records the reversal.
- `upsample_parent_75` and `upsample_parent_walk` stay, marked as not meeting the input contract, because `physics/glacial_fjord.py` (panel 4A) calls them and other panels are not to be touched.

Effect of the switch on the world as it stands, 5.76 km, 1.44 km and 360 m squares at the pin (`check_as_trained.json`):

| Cells | Inputs | Median slope (deg) | Over 25 deg (%) | Over 40 deg (%) | Over 50 deg (%) | RMS change (m) | Largest change (m) |
|---|---|---:|---:|---:|---:|---:|---:|
| 7.5 m | as found | 12.67 | 26.90 | 7.79 | 1.94 | | |
| 7.5 m | as trained | 12.67 | 26.81 | 7.63 | 1.83 | 0.39 | 12.9 |
| 1.875 m | as found | 27.86 | 57.10 | 18.70 | 6.49 | | |
| 1.875 m | as trained | 27.86 | 57.10 | 18.40 | 6.17 | 0.86 | 13.9 |
| 0.47 m | as found | 33.18 | 71.96 | 30.59 | 12.40 | | |
| 0.47 m | as trained | 33.43 | 72.57 | 31.27 | 12.71 | 0.95 | 8.9 |

## What is wrong or not checked

1. The 7.5 m net's drainage plane is still counted inside the 96-cell patch until step 1.4 stores a 30 m level with its upstream area.
2. The ordinary path with the switch off still feeds every other panel the mismatched beds, drainage and second-pass amount. The baseline sheet of step 0.7 was made that way.
3. The world's finest level is very steep before any physics: at 0.47 m cells the median slope is 33 degrees and 31 % of the ground is over 40 degrees, over a 360 m square that includes a canyon wall. Not compared with real ground at the same place type yet.
4. Not checked: the Core ML exports against the PyTorch students, the noise scale given to the one-step nets, and the 30 m net and above (outside this step).
5. The sea rule applied after each net (ground under water pushed below sea level) is not in the recipe. There is no sea in the 2A windows.
