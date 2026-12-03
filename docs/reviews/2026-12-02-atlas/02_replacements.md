# Atlas review, part 2: replacements and execution order

Written 2 Dec 2026 and revised the same day after all seven literature scouts reported. Read `01_diagnosis.md` first. Nothing here has been implemented or run. Where a scout's sources overturned an earlier draft, the section says what was withdrawn. `build/review_2026-12-02/03_recovered_scouts.md` (not committed) (recovered from this session's transcript by the implementing agent while this review was paused) holds the same scout reports in fuller form, including Hulme 1974 values for 3A re-read from the PDF; its errata list and this file agree.

Source tags used below:

- **[checked]** a literature scout opened the primary source and took the equation or number from it.
- **[secondary]** taken from an abstract or a secondary source.
- **[unchecked]** from the reviewer's own knowledge; no scout confirmed it. Verify before coding constants.
- **[design]** the reviewer's engineering choice, not a published result.

## 0. Rules for every panel

1. Geometry only. Delete `geology_detail`, `fracture`, `micro_grain`, `ripple_strength`, the AO colour multiply and mist from every job. If a panel looks bare afterwards, the geometry is what is missing.
2. One world. Every panel is cut from the world state at its pin. No local coordinate scenes, no analytic stamps, no per-panel lithology, no likenesses of named places.
3. One path per job. Each replacement deletes what it replaces.
4. Machine. At most 6 threads, at most 1.8 M quads per heightfield object, one render at a time, a memory check before any voxel allocation. Every solver below is CPU.
5. Judging. Render the real 1 m 3DEP tile through the same job (camera height above ground, lens, sun, clay) beside the synthetic one, at most four terrains per image. `slope_bands.py` is an alarm, not a score.
6. Anything that changes what the neural cascade is fed, or how its tiles are stitched, goes through the gate in `docs/training_recipe.md`.

## 1. The shared bottleneck: refine the physical state, not only the heights [design]

This is the one change that lifts the most panels (2A, 1A, 3A, 4A, 5B, Plate 0, and the setting of every 3D panel).

- **Levels.** Use the cascade's own lattice: 960, 240, 30, 7.5, 1.875, 0.47 m. The 240 m level covers the whole world (640 x 640). Finer levels are 1024 x 1024 nests around each pin (30.7 km, 7.68 km, 1.92 km, 480 m).
- **State at every level.** Bedrock elevation; sediment thickness by class (talus, alluvium, sand, till, lava, tephra); ice thickness; water surface; discharge and sediment flux; and the lithology sampled from the single `LithologyVolume.eval(x, y, z)` at the current bedrock surface, re-sampled as the surface lowers.
- **Nest boundaries.** Elevation is fixed from the parent on the nest edge. Discharge, sediment, ice and sand flux are injected where the parent's flow crosses the edge.
- **One loop.** Uplift, climate, ice, rivers, hillslopes and cliffs, wind and coast step together at each level, instead of each running once in sequence as at `world_builder.py:2112-2207`. The province stamps become boundary conditions (uplift field, vent position, sea level, climate), not landforms.
- **Replay length [design; no published rule].** No source gives a stopping rule, so the erosion-rate match proposed in an earlier draft is withdrawn. Budget model time from published runs instead: a cliff with its debris slope was reached in runs of 400 kyr at 10 m cells and 1 yr steps (Ward, Berlin & Anderson 2011); a glacial trough in one glacial cycle of about 120 kyr (Cordonnier et al. 2023); cockpit karst in 10 Myr at 20 m cells (Fleurant, Tucker & Viles 2008). A nest cannot replay scarp retreat across its own width: at the 0.5 to 6.7 km/Myr reported for the Colorado Plateau (Schmidt 1989 [secondary]) a 30 km nest would need 5 to 60 Myr. The 240 m and 30 m levels must therefore already place each cliff line where its unit crops out, and the finer nests only give it its form.
- **Neural cascade.** Weights unchanged. Below the level where physics hands over, each net takes the physically refined surface as its parent and its output is used at full signal. Delete every `ane_*_fin` high-pass texture. After each neural level a short physics pass restores what the nets cannot know: cliff bands on the lithology, debris at repose, channel continuity. Sand, water-laid deposits, ice-carved basins and all 3D rock stay physics-only.
- **Precedent [checked], and what it does not cover.** Schott et al. 2024, "Terrain Amplification using Multi-Scale Erosion" (ACM TOG 43(4); code under MIT), is the closest published method. At each level it upsamples the elevation bicubically, recomputes drainage, and runs erosion, thermal and deposition steps for a fixed number of iterations (2600 to 7400 at coarse levels, 300 to 800 at 4096 x 4096). Only elevation passes between levels. Agreement with the coarse terrain is restored afterwards: a diffusion step retargets ridge and peak heights, and a multi-scale breaching step restores drainage. Its erosion constant is in cell units, it has no strata, and its only check against real DEMs is breaching volume. Carrying lithology, sediment, ice and boundary fluxes down the levels is therefore this review's own extension, with no published precedent. Adopt Schott's two consistency steps at every hand-down, and prove the extension on 2A before building other panels on it.

## 2. One lithology, in physical units

- **Unit column per province** in `LithologyConfig`: thickness, erodibility, cliff-former flag, joint spacing, parting spacing, solubility. Every solver, the 3D meshes and the renderer's displacement read this one function. Delete the streamer's 30 m bench warp, the per-panel sine joints and sine benches, and the cave engine's random bed table.
- **Joint spacing scales with bed thickness**: spacing / thickness about 0.8 to 1.5 (Narr & Suppe 1991 via Ruf et al. 1998 [secondary]; Bai & Pollard 2000 give 0.8 to 1.2 [secondary]). Build the joint hierarchy from this: thick units get widely spaced master joints, thin beds get close joints.
- **Sheeting in Navajo-type sandstone**: sheets 2.5 to 45 cm thick, mean 21 cm, with polygonal joints meeting near 120 degrees (Loope & Burberry 2018 [checked]).
- **Erodibility [checked].** Carry log10 K and remove the four clamps in `yomi_sgt.h`. Published layered-rock runs use a contrast of 20 (BlockLab: bedrock 1e-6, blocks 5e-8) to 50 (Ward et al. 2011: shale 5e-6, caprock 1e-7, with weathering rates 10^4 apart). The solver allows 3.4 today. Typical values by rock type (Stock & Montgomery 1999 [secondary], m = 0.4, K in m^0.2/yr): granite and metamorphic rock 1e-7 to 1e-6, volcaniclastic 1e-5 to 1e-4, mudstone 1e-4 to 1e-2.
- **Contrast alone does not make a cliff [checked].** Ward's control run, with the caprock given the shale's properties, produced no cliff. With slope exponent n = 1, stream power on layered rock does give near-vertical channel steps even at K ratios of 1.2 to 2, but Perne et al. 2017 show those steps depend on the numerical scheme. Cliffs have to come from the failure rule below, not from the river law.
- **Cliff rule replacing `lim_tan`** [checked: Ward, Berlin & Anderson 2011; Glade et al. 2019. An earlier draft's separate undermining test is withdrawn]:
  1. River incision acts on rock only where no debris covers it.
  2. A cliff-forming cell fails when its slope exceeds about 72 degrees (a gradient of 3). The weak unit has no such rule and simply erodes, which is what steepens the caprock edge above it.
  3. The failed rock drops to a downslope neighbour, spreads within about 30 degrees either side of the fall line with a 100 m decay length, and then weathers in place.
  4. Debris must weather much faster than caprock but not vanish. Where it weathered 100 times or more slower than the weak unit, it buried the slope and retreat stopped.
  5. Loose material moves by `q = K * grad(z) / (1 - (|grad z| / S_c)^2)` (Roering, Kirchner & Dietrich 1999; K = 0.003 to 0.0045 m^2/yr and S_c = 1.2 to 1.35 in the Oregon Coast Range), limited to the material available. The explicit step limit `0.2 * dx^2 / D_eff` collapses as the slope nears `S_c`, so solve it implicitly or cap the slope.
  6. Our extension [design]: remove the whole joint-bounded block a failing cell belongs to, because per-cell failure makes event size depend on cell size (a flaw Ward names). BlockLab's block rule is the published analogue: a block is released when the relief at the caprock edge exceeds block thickness plus 1 m, and it moves when the drop below it exceeds twice its height (5 m grid, 2 yr steps, 500 kyr; code under MIT).
- **Expected result, and the main risk.** Ward's model gives one steady cliff above a debris slope near repose (Book Cliffs: cliff about 50 m, slope below it about 34 degrees and about 500 m long; talus near 32 degrees, debris slopes 34 to 38). No model the scout read produces a staircase of several cliffs and benches, and Ward lists it as future work. Stacking the rule for 2A's five units is untested. It is the largest technical risk in this plan.
- **Mass.** The debris layer is conservative. Delete the `0.75 * mv` loss.

### The particle transport solver (`yomi_sgt.h`) [checked]

- The paper its header cites exists under another title: McDonald & Cordonnier 2026, "Stochastic geomorphological transport for terrain erosion simulation", ACM TOG 45(4), Art. 78. Part 1 first called the citation unverified; that line has been corrected.
- The method rests on shared fields. Water, sediment, debris and momentum each obey a steady transport equation of the form `div(phi * v) = S - R * phi`. Particles seeded uniformly add their contribution to the flux of every cell they cross. Each step reads the velocity field built by the previous step, and fields are blended in time as 0.1 new + 0.9 old.
- River erosion is `k_f * tau^2` with `tau = (1/8) * f_D * rho * |v|^2`, driven by that transported velocity. With it go deposition `k_df * h_s / h_f`, a landslide term above 37 degrees, and debris-flow erosion and deposition with a yield stress. Constants are in the paper's Table 3 (`k_f = 4.5e-8`, `f_D = 0.06`, `k_df = 0.05`, step 250 yr).
- Their own ablation: without the momentum field, meanders disappear and streams have no width; with less deposition, braids disappear.
- As read on 2 Dec, `yomi_sgt.h` has no shared velocity or discharge field (only a diagnostic flow count). It lacks what the cited results depend on. Implement the transported fields and the paper's laws in place of the independent-particle loop.
- Limits: published timings are for CUDA only (51 ms per step at 1024 x 1024 with 2^17 particles on an RTX 5070 Ti), so the CPU cost at 6 threads is unknown. The elevation update is explicit and can go unstable. The authors say the steady-transport assumption fails for single events and for glaciers.
- Code: the transport core is public under MIT (github.com/erosiv/geotransport, CUDA). The full erosion model is in a separate LGPL-3.0 library (soillib).

## 3. Geometry and rendering

### Heightfield rings [design; corrected by the clipmap literature]

Pixel footprint at distance `d` for a 960 px frame is `d * 36 / (lens_mm * 960)`.

- Use nested levels that step by 2x, as geometry clipmaps do (Losasso & Hoppe 2004 [checked]), not the cascade's 4x. With 4x steps a quad varies fourfold in screen size inside one ring.
- Each ring with cell size `g` covers the distances where a quad spans 1 to 2 pixels. At 28 mm: 0.47 m covers 175-350 m, 0.94 m 350-700 m, 1.875 m 0.7-1.4 km, 3.75 m 1.4-2.8 km, 7.5 m 2.8-5.6 km, 15 m 5.6-11 km, 30 m 11-22 km, then 240 m to the horizon. The 0.94, 3.75 and 15 m meshes are 2x downsamples of the next finer state.
- Each ring is clipped to the camera frustum and is about 0.24 M quads at 28 mm, about 1.7 M in total. A longer lens costs more per ring (0.38 M at 42 mm), so relax to 1.25-2.5 px or cull hidden ground to stay under 1.8 M. Keep a coarse copy of culled ground as a shadow caster.
- Ring borders: over the outer tenth of each ring, blend heights to the coarser level (`z' = (1 - a) * z + a * z_coarse`) so the surfaces coincide at the border [checked].
- The finest state is 0.47 m, so frame the camera with the nearest visible ground at least 175 m away at 28 mm (265 m at 42 mm), or simulate a finer level there. Never frame finer than the finest simulated level.
- Explicit rings have predictable memory. Camera-adaptive dicing has documented blow-ups (Blender issues #73564 and #94142 [secondary]).
- Faces steeper than about 60 degrees stretch any heightfield quad. They are cut out of the rings and replaced by 3D meshes (below).

### 3D rock

- **Field.** `engine.py:1580` uses height difference times cosine of slope. A scout showed this has the correct zero set and is exact for a plane, so it is a valid starting surface [checked, derivation]. The real limits are that a single-valued height cannot hold an overhang, that walls are sampled by few columns, and that later offsets are gated by vertical column depth. Build the starting surface this way, redistance it once with the fast-sweeping code already in `yomi_stress_weathering.h`, and apply every later operation (joint-block removal, notch erosion, slab removal) to that true distance field.
- **Storage.** Sparse narrow band instead of dense float64 boxes. OpenVDB (Apache-2.0) uses 8 x 8 x 8 leaves and a band three voxels each side, about 4 bytes per voxel in a full leaf [checked].
- **Meshing.** Dual contouring with Hermite data and a per-cell QEF keeps sharp joint edges; marching cubes does not (Ju et al. 2002 [checked]). Drop Taubin smoothing.
- **Do not chase Arenite's look.** Arenite (Yang et al. 2025, ACM TOG 44(4) [checked]) uses GPU MLS-MPM with 1 to 27 M particles on a 48 GB card, meshes by screened Poisson reconstruction, released no code, and lists "no crack propagation or block jointing" as a limitation. The existing hex-FEM plus level set is a sound base; the jointed, slabbed look has to come from the rules in section 4.
- **Displacement.** Only relief computed from the lithology function. Delete the `rough` and `crag` noise terms. Blender 5.0 and later ship adaptive subdivision as a non-experimental option on the Subdivision modifier (dicing rate default 1 px, offscreen scale 4, max subdivisions 12); 5.2 LTS reduced geometry memory [checked]. Use it for 3D rock only.

### Clay, light, water

- One diffuse BSDF. Sun with its real 0.53 degree disc at 15 to 35 degrees elevation plus the sky as the only fill for landscapes. No area fills outdoors.
- Water follows the USGS Lidar Base Specification 2025 rev. A [checked]: lakes of 0.8 ha or more are one flat elevation; rivers 30 m or wider are flat bank to bank but slope downstream; tidal water is flat; smaller water is not flattened. So lakes and the sea are flat planes at the solved level, wide rivers are bank-to-bank ribbons following the solved water surface, and narrow streams are bare channel geometry. No wave bump.
- Far field is real geometry from the 30 m and 240 m levels. No mist.

### Real 1 m tiles for judging [checked against the live National Map API; nine tiles are on disk]

| Panel | Site | 3DEP project |
|---|---|---|
| 1A | Puerto Rico north-coast karst | PRVI 2018 |
| 2A | Dead Horse Point | UT_WestEast_B22 |
| 3A | Crater Lake; Shiprock | OR_SouthEast_D22; NM_NorthWest_2018 |
| 4A | Lake Chelan; Yosemite Valley; Glacier NP | EasternCascades_2019; YosemiteNP_2019; MT_Statewide 2020/21 |
| 5A | Great Sand Dunes; White Sands | SanLuisJuanMiguel_2020; WhiteSandsNM_2020 |
| 5B | Death Valley fans; Wax Lake Delta | FEMAR9Southeast_D24; Atchafalaya2 2012 |
| 6A | Arches | FEMA_FS_FlamingGorge_2020 |
| 6B | Devils Postpile; Devils Tower | SierraNevada_B22; WY_FEMA_East_2019 |

The first scout took these names from the live National Map API; `build/review_2026-12-02/03_recovered_scouts.md` (not committed) section 10 lists the exact tile for each site. Later scouts searched other catalogues and could not confirm Lake Chelan, Canyonlands, Death Valley or Wax Lake. The tiles now on disk settle three of those four; Lake Chelan rests on the API result. As of 19:05 on 2 Dec, nine 1 m sites (2.3 GB) are in `build/test_3dep_1m/`: Arches, Crater Lake, Dead Horse Point, Death Valley, Devils Postpile, Great Sand Dunes, Puerto Rico karst (`PR_PuertoRicoUSVI_D24`, a DEM, not the 2018 hillshade release), Wax Lake and Yosemite. Not on disk: Lake Chelan, Glacier NP, White Sands, Devils Tower, Shiprock. 3DEP DEMs flatten rivers 30 m or wider and all standing water, so the Wax Lake tile can judge only the delta's land surface.

Airborne LiDAR cannot see overhangs or cave interiors. Judge those against terrestrial scans and photographs and say so on the plate. Downloading the remaining tiles needs the owner's go-ahead: the disk has 402 GiB free, under the owner's 1 TB line.

## 4. Panels

### 5A erg [checked]

Use the continuum dune model. A real-space cellular automaton (ReSCAL, GPL) gives heights in 0.5 m steps, which would show as terraces in clay.

- **Shear stress over the surface**, in Fourier space (Kroy, Sauermann & Herrmann 2002): `tau_x_hat = tau_0 * h_hat * (A * kx^2 + i * B * kx * |kx|) / |k|`. Field-measured `A = 3.4 +/- 0.4`, `B = 1.55 +/- 0.05` (Claudin, Wiggs & Andreotti 2013); theory gives about 4 and 2. Kroy's 0.25 is the ratio B/A, not B. The full 3D kernel with the lateral component is written out in Parteli et al. 2014 (arXiv:1304.6573).
- **Flux relaxation**: `L_sat * dq/dx = q_sat - q`, with `L_sat = 2.2 * (rho_sand / rho_air) * d`, about 0.9 m for 185 micron quartz sand; measured 0.7 to 1 m and nearly independent of wind speed. `q_sat` is linear in excess shear stress.
- **What sets dune size**: growth rate `sigma = (Q / L_sat^2) * (k L_sat)^2 * (B - A k L_sat) / (1 + (k L_sat)^2)`. Cutoff wavelength `2 * pi * L_sat * A / B`, about 9 to 13 m; fastest-growing about twice that, 15 to 25 m. The solver must reproduce this before anything else is trusted.
- **Separation bubble**: on each wind-parallel slice, a cubic continuing the stoss profile from the brink with maximum slope 14 degrees, triggered when the lee slope exceeds 14 degrees. Shear is computed on the envelope and set to zero inside. Known to be unreliable for closely spaced dunes (Kok et al. 2012).
- **Avalanches**: above 34 degrees iterate `q = k * (tanh|grad h| - tanh(theta_dyn)) * grad h / |grad h|` with `k = 0.9`, `theta_dyn = 33` degrees until no slope exceeds 33 (Parteli et al. 2014).
- **Boundaries**: open, with sand influx as a fraction of `q_sat` (0.2 for barchan fields). No periodic tiling. Where sand thickness is zero the world's own surface shows through as the interdune floor.
- **Wind regime**: cycle the world's wind directions and durations; the model then selects the dune type. Check crest orientation against Courrech du Pont, Narteau & Gao 2014 (crests maximise gross normal transport on an erodible bed; they align with the mean flux on a bare floor).
- **Two passes** [design]: a 7.5 m pass, filtered below about 60 m wavelength, to grow the large dunes over thousands of model years; then a 0.94 to 1.875 m pass restarted from it for a few model years, which is long enough for the 15 to 25 m superimposed dunes to appear. Whether giant dunes have a size cap is disputed (Andreotti et al. 2009 versus Gunn et al. 2022), so size is set by run time and sand supply.
- **Not resolvable**: wind ripples are about 0.14 m long and 6 mm high. They cannot be geometry at this camera distance. Remove `ripple_strength`.
- **Acceptance**: stoss slopes near 10 degrees; slip faces 32 to 35 degrees for quartz sand; no cell above repose; superimposed dunes at 15 to 25 m.
- **Reference caution**: White Sands is coarse gypsum (670 micron at the upwind margin, `L_sat` 2.8 m, slip faces near 39 degrees). Use Great Sand Dunes for quartz sand, or set the model's grain to match White Sands.
- **Delete**: the sine seed, `phi_main` / `amp_main` / `phi_sec`, the 32 degree clip, `np.tile`, and the 960 m dune call in the world builder.

### 3A caldera and edifice [checked, except where marked]

- **Lava flows**: a Bingham cellular automaton (Miyamoto & Sasaki 1997; Vicari et al. 2007; equations as written in Cordier et al., arXiv:2609.40058, which the reviewer did not open). Critical thickness `h_c = tau_0 / (rho * g * (sin(alpha) - (dh/dx) * cos(alpha)))`, using the lava surface gradient, not bed slope alone. Volume passed between two cells per step: `dV = (tau_0 * h_c^2 * W / (3 * eta)) * (a^3 - 1.5 * a^2 + 0.5) * dt` with `a = h / h_c`, only when `h > h_c`. Limit thickness change to 1/16 per step. Break grid anisotropy with a randomly placed representative point per cell, averaged over about 10 repeats. Yield strengths from Hulme 1974 (table read by OCR, re-check): Kilauea about 1e2 Pa, Mauna Loa 8e3, Paricutin 1.3e4, Hekla 2e4, Teide 8e4.
- **MOLASSES** (GPL-3.0) keeps a residual thickness and passes the excess downhill. It gives flat-topped fills with no levees; do not use it for visible flows.
- **Tephra and cones**: fall deposits thin as `T = T0 * exp(-k * sqrt(A))` (Pyle 1989 [secondary]). Build cones by deposition at repose and check them against Wood 1980: fresh cone height is 0.179 of basal width and crater width is 0.4 of basal width.
- **Each cell records its stack of lava and tephra layers.** That stack is the edifice's lithology, and it controls the caldera wall later [design].
- **Collapse** (Lipman 1997; Acocella 2007):
  - Structure depends on diameter / subsidence: above 40 a fault-free downsag; 18 to 40 a reverse ring fault; 14 to 18 a peripheral downsag; below 14 an additional outer normal ring fault. The current stamp (about 9 km across, 520 m drop, ratio 17) is not in the cliff-walled regime. Crater Lake subsided more than 2.5 km.
  - No source shows physical rim uplift. Delete the Gaussian rim.
  - The topographic rim is the fault scarp plus retreat by rockfall and landslides. At Crater Lake the ring-fracture zone is about 5 km across and the lake is 8.0 x 9.7 km, so the rim stands roughly 1.5 to 2.5 km outside the fault.
  - Wall profile is concave: steepest at the top, typical collar slope 25 degrees, 45 at most, 10 to 15 at the foot, scalloped by landslide embayments.
  - Implement as a true displacement discontinuity on the ring fault applied in increments, with the cliff rule of section 2 run on the wall's layer stack after each increment.
- **Acceptance**: concave wall with a mean near 25 degrees. The current panel has 42% of its area between 40 and 60 degrees.
- **Neck and dikes**: only by differential erosion of a soft host in the nested run. No erosion-rate source was found. Shiprock stands about 482 m above the plain [secondary]. Lava-tube sources were blocked by publishers and are unverified.
- **Delete**: `H_cone0`, `mt_scott`, `watchman`, `b1`/`b2`, `scallop`, `flow_benches`, `crater_bowl`, `phantom_ship`, and `apply_ring_fault_caldera`'s rim term.

### 6B columnar basalt [checked]

- **Column size**: `Pe = v * R / kappa = 0.3 +/- 0.1`, where `R` is the radius of the circle with the column's area (about 0.91 of the side length) and `kappa = 6.5e-7 m^2/s` (Goehring & Morris 2008).
- **Striae**: height is 0.14 +/- 0.02 of the side length (range 0.05 to 0.2), growing over the first 3 to 4 m from the flow margin and constant after. Successive striae are independent.
- **Disorder is permanent.** The pattern never relaxes to hexagons: side-length variation `sigma_w / mean = 0.317 +/- 0.009` across 20 sites; 70% Y-junctions at the Giant's Causeway. Devils Postpile (Glazner 2025, 940 polygons): 53% hexagons, 27% pentagons, 18% heptagons.
- **Ordering distance**: the cooling surface is dominated by T-junctions; most ordering happens within 1 to 2 m of the margin.
- **Algorithm** (Jagla & Rojo 2002): seed the surface with random straight cracks that stop at older ones. Advance layer by layer, moving junction nodes and accepting a move or a neighbour swap only if it lowers `E = gamma * sum(A_i^2) + eta * L`. The system traps in local minima, which gives the measured disorder. Do not use jittered hexagons (the current 16% jitter gives nearly all hexagons) or a converged Lloyd relaxation.
- **Tiers**: thin flows (10 to 30 m) have columns over 1 m; thick flows (30 to 80 m) carry a faster-cooled entablature of thin irregular columns above the colonnade (Long & Wood 1986).
- **Geometry** [design]: explicit polygonal prisms lofted through the layers, because the cracks are thinner than any affordable voxel. Expose the face by toppling prisms at cross joints and settle the fallen drums as rigid bodies.
- **Not verified**: that column axes follow the isotherm normal, and ball-and-socket cross joints.
- **Acceptance**: side-count shares within five points of 53 / 27 / 18, side-length variation near 0.32, stria ratio near 0.14.

### 6A arch [checked]

- Keep the hex FEM and level set. Replace the smooth stress exponent with the two-rate switch the literature uses: fast erosion where compressive load is below a threshold, slow above it (Arenite: 1e-4 and 1e-6 per year). Published thresholds span kPa in laboratory work (Bruthans et al. 2014: 0.5 to 2.6 kPa, rising to about 8 kPa once the cross-section fell below 20%; Ostanin et al. 2017: 30 kPa) to MPa at landscape scale (Arenite: 1 to 6 MPa by layer). Pick one scale and state it.
- **Slabs as events.** A sheeting joint opens where `sigma_11 * k1 + sigma_22 * k2 - rho * g * cos(beta) > 0` (tension positive, curvature negative where convex; Martel 2006, 2011). Remove the slab bounded by the nearest parting over the connected patch that meets the criterion, then re-solve the stress. Delete `curv_smooth` and the wafer-prune term.
- **Check the shape**: Moore et al. 2020 found tensile stresses of 0.5 to 3 MPa where real arches are cracked, and use the mean ratio of largest to smallest principal stress as a measure (1 for a beam, large for a catenary). Report it.
- **Debris** is the removed volume, broken on partings and settled with collisions. Delete the cut-icosphere boulders.
- One fabric for erosion and displacement (today the mesh and the displacement file disagree).

### 2A canyon rim [checked, except the staircase]

- Run at `PIN_UTAH` from the nested state, with the named unit column (Navajo, Kayenta, Wingate, Chinle, Moenkopi) held in `LithologyConfig`.
- **Rivers at 240 and 30 m**: implicit stream power solved in receiver-first order (Braun & Willett 2013 [secondary]): `h_i = (h_i_old + U * dt + F * h_receiver) / (1 + F)` with `F = K * A^m * dt / dx`, for n = 1. It reaches the right steady state at any step size; transient accuracy still depends on the step.
- **Deposition** (Yuan et al. 2019 [checked]): `dh/dt = U - K * A^m * S^n + (G / A) * integral over the upstream area of (U - dh/dt)`, solved by Gauss-Seidel sweeps: about 1 sweep when G is near 0, about 20 when G is near 1, independent of resolution. Their values: K = 2e-5 m^0.2/yr, m = 0.4, n = 1, 1 kyr steps on 1 km cells. Natural G is 1 to 2 (Braun 2022 [secondary]).
- **Where sediment cover matters** (washes and canyon floors), SPACE (Shobe et al. 2017 [checked]): sediment entrainment `K_s * q * S^n * (1 - exp(-H / H*))`, bedrock erosion `K_r * q * S^n * exp(-H / H*)`, deposition `V * Q_s / Q`, with `H*` about 1 m.
- **Cliffs at 7.5 m and finer**: the cliff rule of section 2. The Wingate wall within 1.4 km of the camera is a 3D mesh of joint-bounded blocks.
- **Acceptance**, from our own measurement of Dead Horse Point and Island in the Sky at 10 m: 34 to 38% of area under 10 degrees, 24 to 28% between 25 and 40, 4 to 5% over 60, median slope 18 to 20 degrees, 610 to 640 m of relief in 3.84 km. From the literature: debris slopes under the cliffs at 34 to 38 degrees.
- **Risk**: no published model produces the stacked cliff-and-bench staircase (section 2).
- **Reference**: Dead Horse Point is on disk at 10 m (`build/test_3dep/`) and at 1 m (`build/test_3dep_1m/dead_horse_point/`). `AZ_GrandCanyonNP_1_2019` is a second verified 1 m site for layered canyon walls.
- **Delete**: sine joints, `x_tr`, the noise seed, `2.6 * ane_u_fin`, the tanh wash.

### 4A fjord [checked]

- Build at `PIN_FJORD`.
- **Do not use the shallow-ice approximation for the trough.** It has no lateral drag. Cordonnier et al. 2023 report that it loses 49% of the ice volume, concentrates flow at the valley centre and carves narrow V-shaped defiles that end in numerical instability. Seddik et al. 2009 got a U-shape only when lateral drag was modelled. Kessler et al. 2008 did carve fjords with shallow ice, but on 2 km cells, which cannot resolve a valley cross-section at this panel's scale. An earlier draft of this section specified shallow ice; that is withdrawn. The current panel's shape (no floor, walls at 40 to 60 degrees) is what these papers predict from it.
- **Ice flow**: the Blatter higher-order model, found by minimising `E(u) = integral of (B/p) * |D(u)|^p dV + integral over the bed of (C/s) * |u|^s dS + integral of rho * g * (grad(surface) . u) dV` (Cordonnier et al. 2023, eq. 7), with `p = 4/3` (Glen n = 3), `B = 2.9e5 Pa yr^(1/3)`, Weertman sliding exponent `s = 3/2`, `C` from 500 upward (infinite for a frozen bed), ice density 917. They evaluate it with a small CNN (6 layers, 64 features) trained during the run against this energy, one gradient step per time step; it reaches 93% of the reference flow. The CNN is only an accelerator [design note: if a learnt emulator is unwelcome outside the training recipe, minimise the energy directly at higher cost].
- **Mass balance**: `M = min(p_max, beta * (surface - ELA))`, `beta = 0.01 /yr`, `p_max = 2 m/yr`.
- **Erosion**: abrasion `k_e * |u_s|^l` with `l = 2.02` and `k_e = 1.3e-7 to 1.1e-6`; quarrying `k_q * |u_s| * Q` with `k_q = 3.2e-5 to 2.6e-4` and Q the lee-side factor of Egholm 2012. Herman et al. 2015 measured `K_g = 2.5e-7 to 2.7e-7` for `l = 2.02`. Their fit for `l = 1` is 4.8e-5, not the 1e-4 an earlier draft quoted (1e-4 is Humphrey & Raymond's metres eroded per metre of sliding). Cook et al. 2020 advise an exponent of 2 or more for valley long profiles.
- **Time stepping**: ice transport explicit and upwind with local sub-steps `min(dt, 0.1 * dx / |u|)`. Outer step 10 to 20 yr for under 1% ice-volume error; 100 yr gives about 10%. The earlier draft's 1 to 2 kyr erosion steps have no published support.
- **Scenario**: 3 Myr of river erosion first, then the equilibrium line falls from 3000 to 1200 m over 100 kyr and rises to 1700 m over 20 kyr, about 2000 steps in all. Other published durations: fjords 0.6 to 1.2 Myr (Kessler, Anderson & Briner 2008), cirques 400 to 750 kyr (Barr & Spagnolo 2015). The current panel gives the ice 440 years.
- **Coupled processes**: rivers, hillslopes and debris flows are switched off where ice is thicker than 3 m and run after the ice step. Debris flows: `k_df * (1 + k_da * A^q) * max(0, |grad z| - s_c)^q2` with `s_c` = 37 degrees, `q = 0.8`, `q2 = 2`. Glacial erosion alone, the authors report, leaves excessively steep cliffs and lakes with no outlet.
- **Resolution**: run it on the 240 m world level (the paper's fjord case used 256 m cells on a 130 km domain) and on the 30 m nest at the pin (the paper used 32 m cells on 16 km).
- **Cost**: published timings are for one 24 GB GPU plus a 16-core CPU (3.7 min at 512 x 512, 9.8 min at 1024 x 1024). Cost on this machine at 6 threads is unknown; measure at 256 x 256 before committing.
- **Fjord mouth**: calve the terminus where it floats, at a rate proportional to water depth (Kessler et al. 2008). Kessler's fjord depth was capped by an imposed factor, not emergent. Typical overdeepenings are 200 to 300 m (Patton et al. 2016 [secondary]).
- **Not in the published method**: sediment, moraines, talus cones, the fjord-head delta. No quantitative model for the last two was found.
- **Acceptance**: cross-profile fitted by `y - y0 = a * |x - x0|^b` with b between 1.5 and 2.0; valley cross-section about 80% larger than a river valley of the same drainage area (Amerson et al. 2008); cirques about 750 m long and wide, floors under 20 degrees, headwalls over 35 (Barr & Spagnolo 2015); a visible flat floor. The current tile has 0.4% of its area under 10 degrees and 74% between 40 and 60.
- **Code**: the authors' code is public (gitlab.inria.fr/landscapes/glacial-erosion; licence not seen). IGM implements the same energy minimisation under GPL-3.0. Write the method anew.
- **Delete**: `trough_seed`, the sine graben, `5.5 * ane_f_fin`, the percentile sea level, and the ice solver in `yomi_glacial.h` with its sliding speed capped at 12 m/yr.

### 1A karst and 1B cave [checked, with gaps]

- **Choose the landform first; this is the owner's call.** The scout found no numerical model from 2015 to 2026 that produces tower karst, and no measured rate for undercutting at tower feet. Cockpit and cone karst has a published model checked against the field. 3DEP's tropical karst is Puerto Rico: cones 200 to 300 m wide and 50 to 75 m high, mogotes mostly about 30 m high (Monroe 1976). The current panel has 406 m of relief and 20% of its area over 60 degrees. Either build Puerto Rico-style karst and judge it against 3DEP (recommended, because it can be judged), or keep towers and state on the plate that neither a bare-earth reference nor a validated model exists for them.
- **Surface model** (Fleurant, Tucker & Viles 2008; rate equation read through Cornet et al. 2015):
  - Maximum lowering rate, with the water leaving saturated: `DR = runoff * c_eq / rock density` (White). That is about 66 mm/kyr per m/yr of runoff at a soil CO2 pressure of 0.01 atm, and 156 at 0.11 atm. This replaces the `(C_eq - C)` surface term of an earlier draft.
  - Lowering must be concentrated. Scale each cell's rate between 48 and 240 mm/kyr in proportion to the subsurface flow through it. Uniform dissolution failed to make cockpits.
  - Split rain into runoff and infiltration by hydraulic conductivity (1e-7 m/s). Route by steepest descent. Keep closed depressions and seed new sinks (25 per km^2, 10 cm deep). Never breach them.
  - Their run: 4 x 4 km, about 20 m cells, 2 m/yr of rain, 10 Myr.
  - It reproduces Cockpit Country: slopes 24 to 31 degrees, relief 54 to 74 m, sink-to-summit distance 109 +/- 40 m (field 80 to 120 m).
- **If towers are kept** [design, from Waltham 2008 and Monroe 1976, both qualitative]: a fixed base level; faster dissolution under soil or alluvium than on bare rock; a slow-weathering case-hardened bare face; a plain kept alluviated; optional foot notches that fail as cantilevers (see 4B).
- **Cave** (Dreybrodt, Gabrovsek & Romanov 2005 [checked]): on a network of joint and bedding fractures between the sinks and the river, widen each fracture at `F = k1 * (1 - c/c_eq)` while `c` is below `0.9 * c_eq`, and `F = k_n * (1 - c/c_eq)^4` above it, with `k1 = 4e-11` and `k_n = 4e-8 mol cm^-2 s^-1` and `c_eq = 2e-6 mol/cm^3`. Wall retreat is at most about 0.07 cm/yr. Their standard fracture (0.02 cm wide, 1 km long, gradient 0.05) breaks through in about 19 kyr. Their network runs use 30 m spacing. Recharge through sinkholes gives a branching cave (Palmer 1991 [secondary]).
- **Ceiling collapse**: a bed spanning the passage fails as a simply supported beam under central load, `sigma = M * H / (2 * I)` with `M = W * L / 4` (Girihagama, Nof & Hancock 2015). Critical span is 63 m for a 20 m bed at 5 MPa, and 45 m when joints halve the effective thickness. Use rock-mass strength, not laboratory strength.
- **Delete**: the sine joints, `x_river_c`, `tk_drop`, `bed_step`, `terr_step`, and the world's `mogote_relief` stamps.

### 4B sea cave [checked ingredients; the 3D model is our design]

- The scout found no published 3D model of sea-cave or arch formation. What exists is cliff-profile models and failure formulas. The 3D level-set erosion below is our own assembly of them, and should be labelled so.
- **Erosion at the water line** (Hurst, Rood & Ellis 2017): `dx/dt = K * rho_w * g * H_c`. Waves break at `H_b = 0.78 * h_b` and decay across the surf zone as `H_c = H_b * exp(-0.02 * W_s)`, where `W_s` is the surf-zone width. Erosion falls off exponentially with water depth and is integrated over the tidal cycle, so it is spread across the tidal range, not confined to one level. Take the incoming wave height from the Snell tracer already in the repo.
- **Notch size**: notch height is 0.3 to 3.2 times the tidal range (Antonioli et al. 2015 [secondary]). With 0.4 m tides, notches are 0.34 to 0.60 m deep (Furlani et al. 2024).
- **Failure**: the overhang above a notch breaks at length `l_c = sqrt(h * S_t / (3 * gamma))`, with h the block height above the notch (Maekado 1991, applied by Kogure et al. 2003). Use rock-mass tensile strength, about 1/16 of the laboratory value: 0.24 MPa predicted the observed 7 to 11 m blocks where the laboratory 3.9 MPa predicted 30 m or more. For cave roofs use the beam rule in 1B.
- **Debris**: fallen blocks armour the cliff foot until waves remove them. Fowler, Kember & Ng 2025 make retreat depend on foot debris and get embayments without any joints.
- **Joints**: sea caves follow faults, joints, dikes and weak beds, but no rate law for that focusing was found. Raise `K` along the lithology's own joints and say on the plate that the factor is a choice.
- Cut the volume from the world's real coastal cliff. Flat sea. Delete the 0.98 water mist, the wave bump and the 3,200 W fill.
- **Judging**: airborne LiDAR does not record notches or cave interiors. Use terrestrial scans or photogrammetry.

### 5B fan and delta [checked]

- **What the literature says is needed**:
  - Braided channels and fans: a shared, conserved discharge field; sediment flux that rises faster than linearly with stream power; local redeposition; a lateral-slope term (Murray & Paola 1994 and 1997, read through Sapozhnikov et al. 1998). A free water surface is not required.
  - Low-gradient deltas: a water-surface field as well. DeltaRCM with its water-surface term switched off grows one channel that never avulses.
  - Levees and stable channels: a fine sediment fraction. With 100% sand DeltaRCM makes neither.
  - Independent particles that share no field provide none of these.
- **Fan**: the transported-field solver of section 2. McDonald & Cordonnier 2026 show alluvial and debris fans; without the momentum field their debris fans form only at one fixed slope. A grid alternative: stream power with deposition coefficient G of 1 or more builds fans with self-driven incision (Yuan et al. 2019). The Murray-Paola rule itself: water goes to the three downstream neighbours, more where steeper, and `Q_s = K * (Q * S + eps * sum over upstream neighbours of Q * S)^m` with m = 2.5 and eps = 0.3 to 0.4.
- **Withdrawn**: an earlier draft proposed a local-inertial shallow-water solver for the fan. It is valid only below Froude 0.5 to 1 and fails in the supercritical flow of steep fans.
- **Delta**: DeltaRCM (Liang, Voller & Paola 2015; pyDeltaRCM is MIT). Each step:
  1. Route 2000 water parcels by weighted random walk over the 8 neighbours, weight `depth * max(0, F . d) / distance`, skipping dry cells.
  2. Rebuild the water surface along each parcel path, rising at slope S0 upstream from sea level. Smooth it 10 times and under-relax (0.9 old + 0.1 new).
  3. Route 2000 sediment parcels (depth exponent 2 for sand, 1 for mud). Sand deposits where its flux exceeds the capacity `q_s0 * (U / U0)^3`; mud where `U < 0.3 * U0`. Erosion starts above `1.05 * U0` for sand and `1.5 * U0` for mud. One parcel may change the local depth by at most 25%.
  4. Set the routing direction for the next step: `F = 0.05 * (downhill direction of the water surface) + 0.95 * (previous discharge direction)`, normalised.
  Field-scale settings: 50 m cells, 5 m channel depth, 1250 m^3/s, sediment concentration 0.1%, half sand, S0 = 1.5e-4 to 3e-4.
- **Supply**: every model read takes water and sediment at the inlet as boundary conditions. Take them from the nested run's flux at the canyon mouth. Full coupling to the catchment is optional.
- **Reference limit**: 3DEP flattens channels 30 m or wider and standing water. Judge the fan against a dry fan, and the delta on its land surface only.
- **Camera**: a channel shows when its width covers about two pixels; relief does not decide it. At the current 2 to 5 m footprint, channels narrower than about 4 to 10 m and levees a few metres wide cannot show. Move the camera closer and lower.
- **Not found**: fan bar dimensions, fan slope against catchment area, Gilbert foreset angles.
- **Delete**: the Gaussian notches, `prof_z`, the sine spit, the Python router, `delta_prograde`, `4.0 * ane_5b_fin`.

## 5. Execution order

0. **Today.** Apply the stop list and the literature-free fixes in `01_diagnosis.md` sections 6 and 7.
1. **Renderer and references.** Rings, all effects off, the water rule, and the real 1 m tiles rendered through the same job. Scores will drop at first. That is the true baseline.
2. **Baseline.** Render the unmodified cascade surface at each real pin through the new renderer. This shows which landforms the learnt stack already delivers and which need physics.
3. **The bottleneck.** The multi-scale loop with one lithology, the transported-field solver in place of independent particles, and the cliff rule. Prove it on 2A against Dead Horse Point (its 10 m and 1 m 3DEP tiles are on disk). The cliff-and-bench staircase is the unproven part. If it fails here, stop and report before building other panels on it.
4. **4A ice** (the higher-order ice model; measure its cost at 256 x 256 first), **3A edifice and caldera**, **1A karst** (after the owner chooses cockpit or tower).
5. **5A dunes** (self-contained, can start alongside step 3) and **5B** (fan from step 3's solver, delta from DeltaRCM).
6. **3D rock**: true distance field, sparse band, dual contouring, event-based failure; then 4B, 6A, 6B, 1B. 2B, 3B and Plate 0 inherit from steps 1 to 6.
7. **Cascade contract fixes** through the recipe gate: the bed-channel statistic, tile stitching, and any physical-state conditioning by the zero-initialised warm start the recipe already describes.

## Sources named by the scouts

- Kroy, Sauermann & Herrmann 2002, arxiv.org/abs/cond-mat/0101380
- Parteli et al. 2014, arxiv.org/abs/1304.6573
- Claudin, Wiggs & Andreotti 2013, arxiv.org/abs/1205.4411
- Claudin, Courrech du Pont & Narteau 2024 review, arxiv.org/abs/2411.12066
- Courrech du Pont, Narteau & Gao 2014, Geology 42:743
- Kok et al. 2012, arxiv.org/abs/1201.4353
- Gunn et al. 2022, doi:10.1038/s41467-022-30031-1
- Hulme 1974, academic.oup.com/gji/article/39/2/361/619759
- Lipman 1997, Bull. Volcanol. 59:198
- Acocella 2007, Earth-Sci. Rev. 85:125
- Wood 1980, J. Volcanol. Geotherm. Res. 8:137
- Goehring & Morris 2008, physics.utoronto.ca/~nonlin/preprints/GM_JGR08.pdf
- Jagla & Rojo 2002, arXiv cond-mat/0003312
- Glazner 2025, escholarship.org/uc/item/06x2s49m
- Yang et al. 2025 (Arenite), cs.purdue.edu/homes/bbenes/papers/Yang25ToG.pdf
- Bruthans et al. 2014, doi:10.1038/ngeo2209
- Ostanin, Safonov & Oseledets 2017, Sci. Rep. 7:17301
- Martel 2006, Geophys. Res. Lett. 33:L01308
- Moore et al. 2020, doi:10.1016/j.geomorph.2020.107244
- Loope & Burberry 2018, doi:10.1130/GES01614.1
- Paris et al. 2019, doi:10.1145/3342765
- Ju et al. 2002 (dual contouring)
- Losasso & Hoppe 2004, hhoppe.com/geomclipmap.pdf
- USGS Lidar Base Specification 2025 rev. A
- McDonald & Cordonnier 2026, erosiv.studio/assets/geotransport/2026_siggraph_geomorphological_transport.pdf
- Schott et al. 2024, hal.science/hal-04565030
- Yuan, Braun, Guerit, Rouby & Cordier 2019, J. Geophys. Res. Earth Surface 124
- Shobe, Tucker & Barnhart 2017 (SPACE), Geosci. Model Dev. 10
- Ward, Berlin & Anderson 2011, Earth Surf. Process. Landforms 36:1023
- Glade, Shobe, Anderson & Tucker 2019 (BlockLab), Geology 47:650; github.com/cmshobe/BlockLab
- Perne et al. 2017, Earth Surf. Dynam. 5:85
- Roering, Kirchner & Dietrich 1999, Water Resour. Res. 35:853
- Cordonnier et al. 2023, cs.purdue.edu/homes/bbenes/papers/Cordonnier23ToG.pdf
- Seddik, Greve, Sugiyama & Naruse 2009, arxiv.org/abs/0901.1177
- Herman et al. 2015, Science 350:193
- Cook, Swift, Kirkbride, Knight & Waller 2020, Nat. Commun. 11:759
- Kessler, Anderson & Briner 2008, Nat. Geosci. 1:365
- Jarosch, Schoof & Anslow 2013, The Cryosphere 7:229
- Barr & Spagnolo 2015, Earth-Sci. Rev. 151
- Amerson, Montgomery & Meyer 2008, Geomorphology
- Fleurant, Tucker & Viles 2008, journals.openedition.org/geomorphologie/5653
- Cornet et al. 2015, arxiv.org/abs/1505.08109
- Monroe 1976, pubs.usgs.gov/pp/0899/report.pdf
- Waltham 2008, digitalcommons.usf.edu/kip_articles/4802
- Dreybrodt, Gabrovsek & Romanov 2005, doi:10.3986/9789610503125
- Girihagama, Nof & Hancock 2015, PLoS ONE 10:e0122349
- Hurst, Rood & Ellis 2017, esurf.copernicus.org/articles/5/67/2017
- Kogure et al. 2003, TERC Bull. 4:97
- Fowler, Kember & Ng 2025, Proc. R. Soc. A 481:20250332
- Liang, Voller & Paola 2015, esurf.copernicus.org/articles/3/67/2015; github.com/DeltaRCM/pyDeltaRCM
- Sapozhnikov, Murray, Paola & Foufoula-Georgiou 1998, efi.eng.uci.edu/papers/efg_018.pdf
