# Atlas review, part 1: diagnosis

Written 2 Dec 2026, 15:10. For the agent working on `stage_f/unified_world.py` and the `yomi_prime` atlas.

This is an independent, read-only review requested by the owner. It changed no tracked file. Part 2 (`02_replacements.md`, same folder) will give the replacement physics for every weak panel with equations, constants and solver settings taken from the primary literature, and the execution order. Part 2 is not written yet.

The owner's rule for this work, in their words: "we dont want to try to disguise bad geometry and landforms with effects". Pure clay means geometry only.

## Verdict

The six failing landscape panels (1A, 2A, 3A, 4A, 5A, 5B) fail for one structural reason. The world's ten physical systems each run once, on a 160 x 160 grid with 960 m cells, and nothing physical is computed again at any finer scale. The camera resolves 0.5 to 7 m. The gap is filled by a neural cascade that can only roughen what its parent already contains, and by per-panel scenes assembled by hand from sines, tanh steps, Gaussians and noise, then finished with bump-map noise, an ambient-occlusion tint and mist.

Re-tuning the panel blocks cannot fix this. Panel 2A was rebuilt at least four times during the review; three builds in eight minutes had median slopes of 36.8, 5.5 and 28.5 degrees (real Dead Horse Point: 18.0). There is no model underneath for the tuning to converge on.

## 1. Physics exists only at 960 m

Line numbers are in `stage_g/world_builder.py` (unchanged since 1 Dec) unless another file is named.

| System | What the code does | Why the landform cannot come from it |
|---|---|---|
| Macro relief | Blend of analytic province stamps (lines 2007-2064): fjords are four Gaussian troughs, the volcano is `2950*exp(-(r/0.40)**1.5)`, Utah is `1180 + 520*mesa_step + 290*pillar_step` | Landforms are drawn, then eroded for 34 steps |
| Lithology | Sampled once, one point per 960 m cell, from 110 m beds and 64 m joints (line 2135). `_erode_braun_willett` never reads it; its K uses a cosine of elevation (lines 816-819) | No bed or joint is resolved; the sample is noise |
| Ice | 72 steps x 10 yr = 720 years (line 2164). Sliding-speed proxy capped at 12 m/yr (`physics/native/yomi_glacial.h:163`) | At most about 43 m of carving in the whole run |
| Rivers, sediment | 220,000 independent parcels, once (line 2177). `physics/native/yomi_sgt.h` has no shared discharge or momentum field, only the diagnostic `flow_accum_out` | No avulsion, no fans. The world contains no delta: `delta_decel` (line 2182) is the only trace, and `PIN_DELTA` is a hard-coded point |
| Caldera | Smooth-step drop plus Gaussian rim uplift, stamped (line 2112) | No fault, no wall collapse |
| Dunes | 65 steps at 960 m cells (line 2207) | A repose-angle slip face is a 623 m step per cell; a 16 m sand sheet cannot form one |
| Finaliser | Breaches or fills every closed depression twice: line 2216 (the comment says "outside the erg" but no mask is applied), and again inside `_finalize_world960` (lines 1656-1659) because the family passed is `sandstone_pillars` | Closed depressions are the defining landform of karst, calderas, glacial basins and interdune hollows |
| Neural cascade | `stage_f/infinite_streamer.py` reads only the 960 m heights, sea and lake masks, family label and river polylines. Each level returns `cubic_upsample(parent) + y*k*s**beta` | It amplifies the parent's roughness. It cannot add a trough, bench, cliff band or dune the parent lacks. `hardness_960`, `sediment_960`, `ice_960`, `sand_960` and `lithology_cfg` are never read by it |

Also: the header of `yomi_sgt.h` cites "SIGGRAPH 2026, McDonald & Cordonnier" as its method. Corrected after a literature check (an earlier version of this file called the citation unverified): the paper exists under another title, "Stochastic geomorphological transport for terrain erosion simulation", ACM TOG 45(4), Art. 78. Its results depend on shared transported fields of water, sediment and momentum that each step's particles read, and its own ablation loses meanders and channel width without the momentum field. `yomi_sgt.h` has no such field, so it does not implement the method it cites. Part 2 has the details.

## 2. The six landscape panels as built now

From `stage_f/unified_world.py` as modified at 14:55.

- **1A karst.** A 195 m slab pre-cut along three families of `|sin|` joints (380, 420, 510 m), then `run_stream_power_uplift` for 72 x 9,500 yr with `talus_tan=0.88`, a sine river, tanh terraces, tanh sinkholes (`tk_drop`), and a sine bedding warp (`bed_step`). No dissolution and no water table touch the surface. The towers are river-erosion leftovers of a sine grid.
- **2A canyon.** Local grid, sine joints (440, 520 m), sine trunk `x_tr`, noise seed, stream power 90 x 11,500 yr with `talus_tan=0.68`, cubic 2x upsample, then `+2.6 * ane_u_fin`, a unit-variance high-pass of the neural surface used as texture.
- **3A caldera.** `1320*exp(-(r/3250)**1.32)` plus Gaussian bumps named `mt_scott` and `watchman`, tanh benches `b1`/`b2` with sine `scallop`, sine `flow_benches`, an analytic cone with a Gaussian `crater_bowl`, a `phantom_ship`, 36 x 7 = 252 years of ice, `+4.2 * ane_v_fin` texture. It is a hand-sculpted likeness of Crater Lake.
- **4A fjord.** Built at `fcx_a, fcy_a = 42000.0, 38000.0`, not at `PIN_FJORD = (11040, 37920)`, although the plate caption prints the pin. A 210 m Gaussian trough (`trough_seed`) is stamped in before 55 x 8 = 440 years of ice. The U-shape is the stamp. `+5.5 * ane_f_fin` texture.
- **5A erg.** Sine-seeded periodic 512 x 512 run, cubic 2x upsample, then the large dunes written directly as sinusoidal phase functions (`phi_main`, `amp_main = 52 + 18*sin(...)`, `phi_sec`), clipped to 32 degrees, tiled 2 x 2 with `np.tile`. Since the 14:55 build the job also sets `ripple_strength: 0.18`, a bump map.
- **5B fan and delta.** Three Gaussian canyon notches in a sine mountain front (`fault_y`), an analytic fan profile (`prof_z` with `sin(3*ang)`, `cos(5*ang)` lobes), a sine spit, a hand-written three-neighbour router with a capped flux, a Gaussian `delta_prograde`. Texture is queried at (42000, 38000) while lithology is sampled at `PIN_DELTA`.

## 3. Geometry versus pixel

Measured by ray-marching each job's camera over its heightfield (`pixel_footprint.py` in this folder).

| Panel | Mesh spacing | Pixel footprint, p10-p90 | Screen px per quad edge on slopes, p90 / max | Effects in the job file |
|---|---|---|---|---|
| 1A | 4.5 m | 0.95-3.5 m | 7.8 / 12 | geology_detail 0.92, fracture 0.26, micro_grain 0.36, ao_strength 0.60, mist 0.44 |
| 2A | 3.75 m | 1.1-3.0 m | 5.2 / 7.4 | 0.92, 0.26, 0.38, 0.60, 0.42 |
| 3A | 7.5 m | 2.9-7.1 m | 4.3 / 6.3 | 0.92, 0.24, 0.36, 0.60, 0.42 |
| 4A | 7.5 m | 1.5-6.8 m | 9.0 / 13 | 0.92, 0.24, 0.36, 0.60, 0.44 |
| 5A | 2.0 m | 0.48-1.5 m | 4.6 / 5.7 | micro_grain 0.18, ripple_strength 0.18, ao 0.48, mist 0.48 |
| 5B | 5.0 m | 2.0-5.3 m | 2.9 / 4.5 | 0.92, 0.22, 0.34, 0.58, 0.44 |

Every quad spans several pixels, so the geometry is smooth facets. All relief finer than a quad comes from `mat_clay` (`volumetric/caves/render_blender.py:947`): four stacked noise bump layers (`geology_detail`), a Voronoi `fracture` bump, AO multiplied into the base colour, and distance mist. Only the `rock` path is real displacement, and it mixes bed and joint relief with generic noise (`rough`, `crag`).

## 4. Solver rules that block the landforms at any resolution

- **Hardness is clamped to 1.0 in C++**: `clampd(hardness, 0.08, 1.0)` at `yomi_sgt.h:200, 341, 560, 581`. Python passes larger values (4A passes up to 1.28; an earlier 2A build passed 4.4 for Wingate). With `K = k_erode*(1.28 - 0.92*hard)` the largest erodibility contrast is 3.4x.
- **Bedrock has a hardness-scaled slope limit**: `lim_tan = talus_tan*(0.68 + 0.72*hard)` at `yomi_sgt.h:582`. No rock can stand as a cliff, and weak rock still stands at tens of degrees. Panel 4A's shape is this limiter.
- **Talus loses mass**: it redeposits `0.75 * mv` (`yomi_sgt.h:597`). A quarter of every failure vanishes and there is no debris layer.
- **Five unrelated stratigraphies** share one world: `LithologyConfig` (110 m beds, 64 m joints), the streamer's 30 m bench warp (56 m and 22 m steps), the crust-bed prior in `hybrid_hydro.py` (160-340 m periods), the per-panel sine joints and sine benches, and the cave engine's random 0.6-2.4 m beds with 4.5 m joints. A bench in the heightfield, a ledge in the 3D mesh and a parting in the displacement never line up.
- **The cascade is softened at inference time.** Its bed channel was trained on the share of cells steeper than 50 degrees per 5 m elevation bin but is fed a 0.06-0.98 "resistance" in bands at least 40 m thick. Independently generated tiles are tent-blended over 55.6% of pixels. Pass-2 fine detail is gated off on flat ground, so dunes, fans and deltas get none.
- **3D path.** `volumetric/caves/engine.py:1580` builds its distance field from the heightfield (height difference times cosine of slope). Corrected after a literature check: that has the right surface and is a sound start, but a single-valued height cannot hold an overhang, walls get few sample columns, and the offsets added later are gated by vertical column depth. Line 1627 rebuilds it in the `coastal_notch` branch and drops the outcrop and basalt offsets added at 1593 and 1609. `cliff_overhang_recess` is only called inside the `coastal_notch` branch (line 1632), so its `sedimentary` and `columnar_basalt` branches (569-615) are unreachable.

## 5. What real terrain measures

Output of `slope_bands.py` in this folder (run from the repo root). Each row is a 3.84 km window at 10 m. Columns after the median are percent of area by slope class in degrees.

```
terrain (10 m grid)                      relief  median    <10  10-25  25-40  40-60    >60
REAL Dead Horse Point (Wingate rim)         641    18.0   37.5   21.2   23.8   13.5    4.1
REAL Island in the Sky (Shafer)             608    19.5   33.9   24.6   27.5    9.5    4.6
REAL Castle Valley                          637    13.1   41.9   30.6   22.7    4.5    0.3
REAL Fisher Towers                          794    26.8   14.9   31.2   35.5   14.0    4.3
REAL Professor Valley mesas                 610    12.4   43.9   26.3   22.4    6.2    1.3
REAL La Sal Mts (glaciated peaks)           982    24.6   14.2   36.6   43.4    5.6    0.1
1A karst (built 14:48, 3.84 km)             406    39.8   19.7   16.9   13.6   29.6   20.2
2A canyon (built 14:29, 3.84 km)            333    28.5   28.6   17.1   17.6   27.0    9.7
3A caldera (built 14:40, 3.84 km)          1416    42.8   26.4    7.2   12.8   41.9   11.6
4A fjord (built 14:18, 3.84 km)            1516    52.2    0.4    2.8   10.6   74.3   12.0
5A erg (built 15:05, 2.56 km)                96    13.7   35.4   42.4   21.1    1.1    0.0
5B fan/delta (built 15:06, 3.84 km)         658     2.2   72.9    3.2    3.6   13.1    7.2
```

Real cliff country is mostly flat benches and repose-angle slopes with a thin band of true cliff: 4 to 5% of the area is steeper than 60 degrees, even at Fisher Towers. The synthetic panels put 27 to 74% of their area between 40 and 60 degrees, a class real terrain barely occupies, because nothing in the solver distinguishes a cliff from a debris slope. `real_vs_2A_10m.png` in this folder shows Dead Horse Point beside the 14:29 build of 2A at the same scale and lighting.

These numbers are an alarm, not a score. The repo rule still holds: judge on 1:1 close-ups against real LiDAR.

## 6. Stop doing

1. Stop re-tuning the per-panel blocks in `build_yomi_prime_atlas`. Each rebuild replaces one set of sines and stamps with another.
2. Stop adding shader effects in response to critic notes. The `ripple_strength 0.18` added to 5A at 14:55 paints ripples that are smaller than a pixel at that camera distance (footprint 0.48-1.5 m; wind ripples are about 0.1 m).
3. Stop sculpting likenesses of named real places from Gaussians.

## 7. Fixes that need no literature

These are defects in the code as it stands. They are proposals for the owner to approve, not instructions.

1. **Finaliser**: do not breach closed depressions where the family map is karst, volcanic, sand sea or glaciated (`world_builder.py:2216` and `1656-1659`). This changes the 960 m world the cascade is fed, so check it against the Stage 1 and Stage 2 input contracts in `docs/training_recipe.md` first.
2. **Hardness clamp**: remove the four clamps in `yomi_sgt.h` and carry erodibility in physical units. The exact scale comes in part 2; until then, at least stop passing values above 1.0 that are silently discarded.
3. **Talus**: deposit all of the moved mass (`yomi_sgt.h:597`) into the sediment layer.
4. **Panel locations**: build 4A at `PIN_FJORD`, and query 5B's source surface at `PIN_DELTA`, or change the captions to say where the panels really are.
5. **Tiling**: remove `np.tile(H_erg_cl, (2, 2))` in 5A.
6. **Cave engine**: stop line 1627 from discarding the offsets added at 1593 and 1609; make the `sedimentary` and `columnar_basalt` recess styles reachable or delete them (one path per job).
7. **Thread caps**: `volumetric/caves/native/stope_native.cpp:37` uses `hardware_concurrency()` uncapped, and `default_threads()` in `physics/native/yomi_common.h:126` accepts `YOMI_MAX_THREADS` up to 16. Both exceed the owner's limit of 6.

Anything that changes what the neural cascade is fed or how its tiles are stitched changes an input contract in `docs/training_recipe.md` and goes through that file's gate.

## 8. What part 2 will specify

A single refinement of the world's physical state on the cascade's own lattice (960, 240, 30, 7.5, 1.875, 0.47 m), one lithology used by every solver and by the renderer, a render mesh that spends the same quad budget where the camera looks with every shader effect off, and for each of 1A, 1B, 2A, 3A, 4A, 4B, 5A, 5B, 6A and 6B the published model to implement, with its equations, constants, numerics, real-LiDAR reference site and acceptance checks.

## Limits of this diagnosis

- The panel code and heightfields were being rebuilt throughout (latest 15:06). Each statistic applies to the build time shown.
- The only real tiles on disk are the 1/3 arc-second Moab quads in `build/test_3dep/`, so only canyon and alpine terrain was measured. No karst, caldera, fjord, dune or fan reference has been measured yet.
- Three code audits were done by sub-agents; the claims above were re-checked in the code, except the 55.6% blend share and the bed-channel mismatch, which rest on the cascade audit plus a spot check of the cited lines.
