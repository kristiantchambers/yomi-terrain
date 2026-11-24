# Stage G: the 240 m level, ours

Planned 23 Nov 2026 in Pilgrim (its `docs/systems/terrain-model.md`, master plan stage G); the owner: "use our own
cutting edge november 2026 methods to train this on colab to surpass terrain diffusion and match the quality of our
other models". Revised the same day after a review by Gemini 4 Neon XHigh (`docs/reviews/2026-11-23-stage-g/`).
Spending is asked first (the estimate below).

## Why

Every learnt level below it (Pilgrim's `lv30-v2`, `lv75-v2` and `lv-walk-v2`) scales its detail by its input's own
roughness, so a smooth map stays smooth down the chain (Pilgrim's `docs/evidence/2026-11-23-plugin-heightmaps`: a
blockout's fine relief 0.25 m in and out). In Pilgrim, Terrain Diffusion's release (`fork240` and a skeleton head)
supplies that roughness at 240 m. Its network copies NVIDIA's non-commercial EDM2 (what that means for its weights is
not settled), so it cannot ship in anything sold. The original does the job in two models: a coarse model at 7.68 km
refines a rough map (hand-drawn or noise), and its 240 m core (64 latent cells, 15 km) is told each coarse cell's mean
and 5th percentile, the spread that sets how rugged a place is.

## G2 first, alone

One model, the 240 m level, takes most of the budget and must handle Earth's real plans, invented worlds' plans, and a
buyer's blockout, Azgaar map, noise or sketch by itself. Its 256-cell window (61 km) is already four times the original
core's.

- **Told:** the plan's mean at 1.92 km (brought to 240 m), its spread, a strength `s` from 0 (keep the plan) to 1
  (redraw it), and the landform family where one is laid. No drainage at first: D8 on a blockout draws straight parallel
  channels, and real drainage leaks roughness (an ablation decides). No climate.
- **The spread** is each cell's roughness with its tilt taken out (the standard deviation of its 240 m ground about a
  fitted plane), not the mean less the 5th percentile, which counts a smooth ramp as rugged. It is the relief dial: the
  target's residual is the spread times a normalised residual, and the log of the spread also modulates every block.
  Dropped at random in training; untold, the model gives its own log spread as an extra output, which the dial scales.
- **Not ignored:** in training the plan's mean is degraded at random, apart from the spread (blurred, flattened,
  stepped, warped), so roughness can only come from the spread; a patch-spread term in distillation holds the student
  to it.
- **Drawn:** two bands, a low-pass base and a high-pass residual, on heights through `asinh(h / h0)` (h0 50-100 m;
  smooth through sea level, unlike a signed square root). The original's two-band split took its score from FID 21.5
  to 8.1.
- **Seamless and order-free by construction:** the noise is hashed to world cells, so overlapping windows see the
  same noise; the network keeps no statistics over its whole window (a per-pixel RMS norm in place of GroupNorm, local
  or dilated context in place of global attention), so overlapping windows draw the same ground; each window's 48-64
  edge cells are dropped and a 16-cell feather joins them. Outpainting is out: it breaks "any place in any order, the
  same ground", and blending two independent one-step draws halves the variance along the seam. If the exam shows that
  global context is needed, the fallback is a two-step student on a fixed half-stride lattice, its windows fused
  between the two steps (the original's way).
- **Trained** the way of Pilgrim's stages A-E: the teacher (EDM, or flow matching with v-prediction if a short trial
  is cleaner), guidance and averaging swept on drawn samples, then ECT, DMD2 and the multi-scale GAN term to one step;
  exported for the Neural Engine and as ONNX. To fit the budget: 40-50 % of the steps at 128 cells, then 256; batches
  stratified by family with the eight flips and turns; a noise schedule shifted for the window's size; the averaging
  picked after the fact (our own `PowerEma`); shards on the VM's own disk, bfloat16, compiled. At 256 cells and a batch
  of 32-64, a step sees 10-21 times the cells of the original core's (64 cells, batch 48).

## G1 only if the sheet asks

If G2 alone cannot make continental structure out of noise or an Azgaar map, a small refiner at 3.84-7.68 km (64 cells,
246-492 km, a whole range or basin in view), not 1.92 km: about 10-15 units.

## Data

The 240 m ground the levels below were trained on: Pilgrim's bare-earth Copernicus mosaic (`build/td-train/
cop240_global.tif`, 1.3 GB, made by `runtime/tdrt/tools/train/lv30_mosaic.py` from GLO-30 with the canopy taken off by
Meta's canopy height map and the pits drained; 60 S to 85 N). `lv30-v2` read its 240 m skeletons from it (and from
lidar's 240 m means where a lidar tile lay), and Pilgrim's Earth skeleton is baked from it, so what G2 learns from is
what the 30 m level expects. At 240 m lidar adds little (its gain is under 30 m and under canopy, both averaged away)
and covers too little of the world's landforms; its 240 m means are kept for the exam. Read on local equal-area grids
(the mosaic is 8 arc-seconds). ETOPO 2022 under the sea, joined at sea level along the coast; land and coast 85-90 % of
the windows, the deep sea's fine detail masked (ETOPO's own resolution is kilometres). Past 60 N too (the original
stopped at 60), with Greenland's ice-sheet interior held under 2 %; Antarctica is outside the mosaic. The sketch inputs are
made from the target by what sketches do: blurs of random width, quantised steps, elastic warps of 2-6 km, Voronoi and
superpixel pooling with morphological opening and closing (Azgaar's blobs, a blockout's flat tops), contrast warps,
each paired with its strength `s`. No MERIT, no WorldClim.

## Exam

`exam240`, written first. Contiguous blocks of 500-1,000 km held out, split at 60 degrees (the release was trained only
below). Scored against the held-out mosaic and, where it exists, bare-earth lidar brought to 240 m. Measures: hypsometry, relief by window, slope spread, the spectrum's slope from 0.5 to 30 km, ridge and valley
skew, the share of pits, drainage density, patch KID; the seam jump and the error between draw orders; the dial's
response on a flat blockout; and `lv30-v2`'s relief and KID drawn on top. `fork240` is drawn from the same plans below
60 degrees beside it. Then a sheet for the owner: a blockout, plain noise, an Azgaar map and a painted sketch through
G2 (and G1 if made) and the 30 m, 7.5 m and walking levels.

## Before any GPU (each minutes on the Mac, the last half a unit)

1. The mosaic's 240 m ground, plain and 15 % blurred and sharpened, through `lv30-v2` and `lv75-v2`: how close to
   Earth's spectrum G2 must draw for the levels below.
2. The changed network with random weights, exported to Core ML: all of it on the Neural Engine, and its time.
3. The coast where the mosaic and ETOPO meet, and relief against spread above and below 60 degrees.
4. Drainage on ten blockouts and Azgaar maps beside real 1.92 km plans.
5. 500 teacher and 200 distillation steps on an A100 from local shards, to set the step counts.

## Cost

About 115-160 Colab units, capped at 200: packing ~5 (the mosaic is already made; CPU VMs), the step benchmark ~1, G2's teacher ~80-100 (12-15
A100 hours at 6.8 units an hour), its students ~30-40, G1 if made ~10-15. Pilgrim's rounds for scale: A ~160, B ~30,
D ~105 (+25 for karst), E 140.

## On adoption, in Pilgrim

Deletes `fork240-models`, `skeleton-head`, the release decoder `runtime.cpp` loads, the vendored upstream network and the
trainers that import it (`train_coarse.py`, `train_landform240.py` and the rest of AT29-AT50's): no Terrain Diffusion
code or weights left in the stack.

## Not sure of

- Whether local context alone keeps long ridges and drainage divides continuous (the fallback is the two-step lattice).
- Whether a per-pixel RMS norm stays wholly on the Neural Engine (the second check above).
- Whether G2 alone makes an Azgaar map real (the sheet decides G1).
- How far past Earth's range the dial holds (a range taller than the Himalaya).

## What the review said that did not hold

- That `fork240` learnt from bare-earth MERIT: it is the original's 30 m line, trained on Copernicus GLO-30. Its point
  about canopy holds for GLO-90, which is why G2 learns from the bare-earth mosaic instead.
- That the ice sheets are 15 % of the land: about 10 %.
- That `lv30-v2` amplifies a mismatch "exponentially": its scale grows as the input's roughness to the power 0.81. The
  downstream check (the first above) stays.
