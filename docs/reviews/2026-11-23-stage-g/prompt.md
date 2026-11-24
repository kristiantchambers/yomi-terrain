# The prompt sent for the Stage G review (23 Nov 2026)

Sent with `agy -p` to `gemini-4-neon-xhigh` (Gemini 4 Neon, XHigh), headless, no tools. Its answer: `review.md`.

You are reviewing a training plan for a learnt terrain-generation stack. Be a hard, specific critic. Judge it against the state of the art as of November 2026 in diffusion/flow generative modelling, one-step distillation and learnt terrain. Do not use any tools: everything you need is below; answer from it and from what you know. Where you cite a method, name the paper (authors/year or arXiv id) only if you are sure; mark anything you are unsure of.

## The stack today (ours, all trained from random weights on our own clean-room network)
- Levels, each a 1-step student running 100% on the Apple Neural Engine (~20 ms per 256x256 tile) and exported to ONNX with exact parity: lv30-v2 (240 m -> 30 m), lv75-v2 (30 m -> 7.5 m), lv-walk-v2 (7.5 m -> 1.875 m, run again for 0.47 m).
- Network (LevelUNet-v2, ~30-38M params): U-Net, channels (48,96,192,384[,256]), AdaGN/FiLM from a global vector (timestep, a relief "amount" dial with a told flag, climate, 19 landform families with a told flag), spatial FiLM from drainage and rock-bed planes at every resolution, bottleneck multi-head self-attention (some levels also at 2 more levels). EDM preconditioning, sigma in [0.002, 80]. Conditions dropped at random in training (15-50 %) so each also works untold.
- Teacher: EDM on real pairs (coarse Copernicus GLO-30 or the level above -> lidar), 100-200k steps on an A100/Blackwell, autoguidance from an earlier EMA snapshot swept on drawn samples (scale ~1.25-1.3).
- Student: ECT warm start, then DMD2 with a fixed normaliser and 5:1 two-timescale updates plus a detached multi-scale PatchGAN head on the fake-score network's features; 1 step.
- Exams on held-out lidar: relief ratio by window and patch (median, share within 20 %, log slope), flats roughness, share over 45 deg, curvature peakedness and edge lines, cliff pieces per km2, KID on patch features. The 1-step students score 20/20-21/21 on their exams, KID within noise of the teachers.
- How amplitude works: each level predicts a normalised residual multiplied by a scale map computed from its INPUT's own high-pass roughness: scale = a0 * sqrt(gauss(hp^2, band)) ^ beta, floored. A finding of 23 Nov: so a smooth input stays smooth down the whole chain (a designer's blockout: 0.25 m of fine relief in and out); the relief "amount" dial only moves relief from 0.79 to 0.89 of real. Maps that already have relief at 240 m (noise, terraces, eroded maps) come out realistic.
- In the game the 240 m level is still the Terrain Diffusion release ("fork240") plus a small skeleton head. That is the piece to replace: its network code copies NVIDIA's EDM2 (CC BY-NC-SA) and it cannot ship in a sold product.

## The original we must surpass (Terrain Diffusion, Goslin 2025, arXiv 2512.08309)
- Three models: a coarse model at 7.68 km per cell (128 ch, 2 blocks a level, crop 16, batch 256, 153,600 steps, no guidance, ~20 DPM steps) refines a rough map (hand-drawn or noise; an SNR-like strength mixes noise in before it redraws); a core model in a latent 8x coarser than 30 m (192 ch, 3 blocks, crop 64 latent, batch 48, 1,024,000 steps, autoguidance from a smaller copy at 2.15, two-step consistency student) told each coarse cell's mean and 5th percentile height and four climate numbers; a 30 m decoder (64 ch, crop 128, 716,800 steps, one step).
- Data: MERIT 90 m (non-commercial) for land, ETOPO under the sea, WorldClim (non-commercial) climate, equal-area tiles, none past 60 deg latitude, a fifth held out. Heights square-rooted (signed); a two-band split (coarse + residual) cut FID 21.5 -> 8.1. Tiled sampling fuses windows between steps (linear ramps, lazily, cached); butting tiles is far worse. ~1 week on one RTX 5090 for the whole pipeline.

## The plan under review (Stage G), verbatim
   **Stage G** (planned 23 Nov; the owner: "use our own cutting edge november 2026 methods to train this on colab to
   surpass terrain diffusion and match the quality of our other models"). Why: every learnt level scales its detail by
   its input's own roughness, so a smooth map stays smooth down the chain (`docs/evidence/2026-11-23-plugin-heightmaps`:
   a blockout's fine relief 0.25 m in and out). In the game the release's 240 m stage supplies that roughness, and its
   network copies NVIDIA's non-commercial EDM2 (what that means for its weights is not settled). The original does it in
   two models: a coarse model at 7.68 km refines a rough map (hand-drawn or noise), and the 240 m core is told each
   coarse cell's mean and 5th percentile, the spread that sets how rugged a place is.
   - G1, the plan refiner, at the plan's 1.92 km: reads a rough map (heights, a land mask, a family where one is laid, a
     strength like the original's SNR: 0 keeps the sketch, more redraws it) and draws each cell's mean and spread (the
     range of its 240 m ground). Trained on real Earth at 1.92 km, its inputs made from it by what a sketch does
     (blurs of random width, quantised steps, noise, flattened ranges). Small; 64-cell windows (123 km), seamless by
     outpainting the strips already drawn (AT30's way).
   - G2, the 240 m level: reads the plan's mean and spread brought to 240 m, its drainage, the family and a relief dial,
     and draws 256-cell windows (61 km). Its amplitude comes from the told spread (dropped at random in training, so it
     also draws without it), not from the input's fine roughness: the fix for smooth maps. Seams by outpainting or by
     windows fused between steps (the original's), whichever the exam prefers.
   - Both the A–E way: LevelUNet-v2 from random weights, the teacher's guidance and averaging swept on drawn samples,
     a one-step student by ECT, DMD2 and a GAN term, exported for the Neural Engine and as ONNX.
   - Data: Copernicus GLO-90 brought to 240 m and 1.92 km (`coarse_data.py`'s reader), ETOPO 2022 under the sea, all
     land past 60 degrees too (the original stopped there, on MERIT). No MERIT (non-commercial) and no WorldClim (credits
     F1): climate from an openly licensed set or none (it moves the finer levels 4-14 % of what a seed does). The
     families are our classifier's.
   - Exam (`exam240`, written first): a fifth of the land held out by area; each window drawn from its own plan and
     scored on hypsometry, relief by window, slope spread, ridge and valley spacing (2-20 km), drainage density and
     patch KID, beside `fork240` drawn from the same plans. Then a sheet: a blockout, plain noise, an Azgaar map and a
     painted sketch through G1, G2 and the 30 m, 7.5 m and walking levels.
   - Deletes on adoption: `fork240-models`, `skeleton-head`, the release decoder `runtime.cpp` loads, the vendored
     upstream network and the trainers that import it (`train_coarse.py`, `train_landform240.py` and the rest of
     AT29–AT50's): no Terrain Diffusion code or weights left in the stack.
   - Not sure of: whether G2 told the spread makes an Azgaar map real without G1 (G1 may fold into G2); how far past
     Earth's range the relief dial holds (a range taller than the Himalaya); whether outpainting's raster order shows in
     long ridges.

## Constraints
- Commercial-clean only: no MERIT, FABDEM, WorldClim, ALOS terms that bar resale, and no copied non-commercial code (EDM2's or DMD2's repositories); methods are fine. Copernicus GLO-30/90 (commercial use allowed with notice), ETOPO 2022 (CC0), NASADEM (public domain) and national lidar under CC BY/OGL are usable.
- Budget: about 150-200 Colab compute units (~6.8 units an hour on an 80 GB A100; one GPU session at a time; a job is capped at ~11 h; an H100 is not reliably reachable).
- Inference: 1 step (2 at most) on the Apple Neural Engine and as ONNX on Windows GPUs; seamless over an unbounded world, any place drawable in any order with the same result.
- Inputs it must serve: Earth's real plan (from Copernicus), invented worlds' 1.92 km plans, and a plugin buyer's map: an Azgaar map, a smooth blockout, plain noise, a hand-painted sketch, or a Gaea/World Machine export.

## What I want back (at most ~1,200 words)
1. The changes that matter most, ranked by expected effect on quality, each with: what to change, why (evidence or paper), cost in units or effort, and your confidence. Cover at least: (a) one model or two (G1 + G2), and whether 1.92 km or 7.68 km for G1; (b) pixel space vs latent, and EDM-then-distil vs training a one/few-step model directly (flow matching, rectified flow, mean flows, shortcut/consistency-from-scratch) at this budget; (c) the amplitude design (mean + spread, a relief dial) and how to stop the network ignoring it; (d) seams at 240 m (outpainting strips, windows fused between steps, MultiDiffusion-style, or something better for 1-step students); (e) data: GLO-90 vs NASADEM vs GLO-30 aggregated, land past 60 deg, the sea floor, and how to synthesise training inputs that look like sketches, blockouts and Azgaar maps; (f) the exam: missing measures, and how to compare fairly with the release; (g) getting TD-level quality from ~1/5 of its training steps.
2. What in the plan is already right and should stay.
3. Risks we have not named, and the first experiment that would expose each cheaply.
