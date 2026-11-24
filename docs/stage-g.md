# Stage G: the top of the stack

Planned 23 Nov 2026 in Pilgrim (its `docs/systems/terrain-model.md`, master plan stage G); the owner: "use our own
cutting edge november 2026 methods to train this on colab to surpass terrain diffusion and match the quality of our
other models". Spending is asked first (the estimate below).

## Why

Every learnt level below it (Pilgrim's `lv30-v2`, `lv75-v2` and `lv-walk-v2`) scales its detail by its input's own
roughness, so a smooth map stays smooth down the chain (Pilgrim's `docs/evidence/2026-11-23-plugin-heightmaps`: a
blockout's fine relief 0.25 m in and out). In Pilgrim, Terrain Diffusion's release (`fork240` and a skeleton head)
supplies that roughness at 240 m. Its network copies NVIDIA's non-commercial EDM2 (what that means for its weights is
not settled), so it cannot ship in anything sold. The original does the job in two models: a coarse model at 7.68 km
refines a rough map (hand-drawn or noise), and its 240 m core is told each coarse cell's mean and 5th percentile, the
spread that sets how rugged a place is.

## The two models

- **G1, the plan refiner**, at Pilgrim's plan cell of 1.92 km: reads a rough map (heights, a land mask, a landform
  family where one is laid, a strength like the original's SNR: 0 keeps the sketch, more redraws it) and draws each
  cell's mean and spread (the range of its 240 m ground). Trained on real Earth at 1.92 km, its inputs made from it by
  what a sketch does (blurs of random width, quantised steps, noise, flattened ranges). Small; 64-cell windows (123 km),
  seamless by outpainting the strips already drawn (Pilgrim's AT30 way).
- **G2, the 240 m level**: reads the plan's mean and spread brought to 240 m, its drainage, the family and a relief dial,
  and draws 256-cell windows (61 km). Its amplitude comes from the told spread (dropped at random in training, so it also
  draws without it), not from the input's fine roughness: the fix for smooth maps. Seams by outpainting or by windows
  fused between steps (the original's), whichever the exam prefers.
- Both the way of Pilgrim's stages A–E: LevelUNet-v2 from random weights, the teacher's guidance and averaging swept on
  drawn samples, a one-step student by ECT, DMD2 and a GAN term, exported for the Neural Engine and as ONNX.

## Data

Copernicus GLO-90 brought to 240 m and 1.92 km (Pilgrim's `coarse_data.py` reader), ETOPO 2022 under the sea, all land
past 60 degrees too (the original stopped there, on MERIT). No MERIT (non-commercial) and no WorldClim (non-commercial):
climate from an openly licensed set or none (in the levels below it moves the drawn ground 4-14 % of what a new seed
does). The families are our classifier's.

## Exam

`exam240`, written first: a fifth of the land held out by area; each window drawn from its own plan and scored on
hypsometry, relief by window, slope spread, ridge and valley spacing (2-20 km), drainage density and patch KID, beside
`fork240` drawn from the same plans. Then a sheet for the owner: a blockout, plain noise, an Azgaar map and a painted
sketch through G1, G2 and the 30 m, 7.5 m and walking levels.

## Cost

About 150-200 Colab units: packing ~10, G1 ~20-40, G2's teacher ~90-120 and its students ~30. From Pilgrim's rounds:
A ~160, B ~30, D ~105 (+25 for karst), E 140 units.

## On adoption, in Pilgrim

Deletes `fork240-models`, `skeleton-head`, the release decoder `runtime.cpp` loads, the vendored upstream network and the
trainers that import it (`train_coarse.py`, `train_landform240.py` and the rest of AT29-AT50's): no Terrain Diffusion
code or weights left in the stack.

## Not sure of

- Whether G2 told the spread makes an Azgaar map real without G1 (G1 may fold into G2).
- How far past Earth's range the relief dial holds (a range taller than the Himalaya).
- Whether outpainting's raster order shows in long ridges.
