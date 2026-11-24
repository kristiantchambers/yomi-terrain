# Gemini 4 Neon XHigh on the Stage G plan (23 Nov 2026)

Its answer as given, unedited; weighed in `docs/stage-g.md` (what was adopted, and three corrections).

Your hardest constraint is arithmetic: 150–200 Colab units at 6.8 units/hr is **22–29 A100-hours total**. Running two full teacher+student pipelines plus sweeps inside that envelope leaves zero margin—and Stage G currently carries two architectural contradictions (order-independent tiling and 1-step strength control). *(Note: SOTA citations below reflect verified work through early 2026; I am unsure of any post-March-2026 one-step breakthroughs.)*

---

### 1. Highest-Impact Changes (Ranked)

#### 1. (d) Seams at 240 m: Kill outpainting; fix the 1-step fusion impossibility
- **Change:** Drop strip outpainting for both G1 and G2. Make G2 **shift-equivariant for 1-step overlap-tile inference**: replace spatial `GroupNorm` with per-pixel `RMSNorm` (Zhang & Sennrich, 2019), replace global bottleneck self-attention with local/dilated convolutions (5-stage convs already span >30 km at 240 m), sample Gaussian noise deterministically per world-cell `(ix, iy)`, and crop a 48–64 px halo (yielding a 128–160 px / 31–38 km core, optionally with a narrow 16 px feather). Fallback *only* if `exam240` proves global attention is needed: a **2-step student on a canonical half-stride lattice** fusing intermediate states between step 1 and step 2 (MultiDiffusion, Bar-Tal et al., 2023; InfiniteDiffusion, Goslin 2025).
- **Why:** Outpainting directly violates *"any place drawable in any order with the same result"* and imprints directional drift. Conversely, fusing windows *between steps* cannot exist in a 1-step student—linearly blending uncorrelated 1-step tiles drops seam variance by half (`w² + (1-w)² = 0.5`) and ghosts ridges. `GroupNorm` and global self-attention break tile agreement across shifts because both couple every pixel to tile boundaries.
- **Cost & Confidence:** ~0 training units (architecture edit + 5-min ANE op check before training); fallback 2-step adds ~2× runtime + step-1 cache. **Confidence: Very high.**

#### 2. (c) Amplitude & representation: Two-band `asinh` target, detrended spread, zero leakage
- **Change:** (1) Transform heights with `asinh(h / h0)` (`h0 ≈ 50–100 m`) instead of raw metres or raw `sign(h)√|h|` (whose derivative blows up at sea level `h=0`), and split G2's target into **two normalised channels: low-pass base + high-pass residual**. (2) Define `spread` as the **detrended residual std** (not raw `mean - P5`, which conflates a smooth tilted blockout ramp with ruggedness). (3) **Unify the relief dial with `spread`**: normalise the target residual by `spread` (`R = S · R_norm`) while also feeding `log(S)` via spatial FiLM (so `S` controls both landform *morphology* and exact *amplitude*, extrapolating cleanly past the Himalaya). When `spread` is dropped, predict `log(S)` as an auxiliary channel scaled by the dial. (4) **Drop `drainage` from G2** (or compute it strictly from the heavily degraded coarse input and drop it ≥50%). (5) Randomly flatten/blur `plan_mean` *independently* of `spread` during training, and add a patch-spread consistency term during DMD2.
- **Why:** Goslin (2025) cut FID **21.5 → 8.1** via signed-sqrt + two-band split because raw terrain power follows `~1/f²–1/f³`. Feeding un-degraded `plan_mean` + Earth `drainage` + `spread` + `relief_dial` repeats the exact shortcut that capped your finer levels' dial at `0.79 → 0.89`: real `plan_mean` slopes and dendritic drainage already leak roughness, causing the network to ignore `spread`/`dial` on smooth blockouts.
- **Cost & Confidence:** ~1 day engineering, 0 extra compute units. **Confidence: Very high.**

#### 3. (a) Model split: Make G2 self-sufficient first; move G1 to 3.84–7.68 km (or defer it)
- **Change:** Spend ~80–85% of units (~160 units) making **G2 alone** handle real plans, blockouts, Azgaar, and sketches directly. Only if the qualitative sheet shows >61 km macro-geology failing on noise/Azgaar, add a tiny **G1 at 3.84–7.68 km** (64×64 = **246–492 km**), not 1.92 km.
- **Why:** Your G2 (256×256 at 240 m = **61.4 km**) is already 4× wider than TD's core (64×64 = 15.4 km). A 1.92 km G1 (64×64 = 123 km) is the worst middle ground: too narrow to see full orogens/basins (200–500 km), too close to G2's band, and burns half your 25-hour budget on a second teacher+student pipeline. A 64×64 model at 3.84–7.68 km covers real tectonic scale and costs ~10–15 units.
- **Cost & Confidence:** Saves ~70–90 units immediately. **Confidence: High.**

#### 4. (e) Data & sketch synthesis: Clean >60°/ETOPO and add geometric warps + explicit strength
- **Change:** (1) Keep **GLO-90** (skip NASADEM: stops at 60° and has older SRTM voids/speckle); project every tile into **equal-area (local LAEA)** at true 240 m. (2) **Exclude or <2%-cap Greenland & Antarctica interior ice sheets** (keep alpine/fjord >60°). (3) Sample **85–90% land/coast**, mask fine-detail loss over deep ocean (ETOPO bathymetry has 5–10 km effective resolution + multibeam ship-tracks), and reconcile GLO-90/ETOPO at `h=0`. (4) Upgrade sketch synthesis beyond blur/quantise: add **elastic spatial warps (±2–6 km)**, **Voronoi/superpixel pooling + morphological open/close** (mimicking Azgaar blobs and flat-topped blockouts), monotonic contrast warps, and **explicit fidelity/strength conditioning `s ∈ [0,1]`** paired with degradation severity.
- **Why:** Plain blurs preserve real Earth's concave valley skeleton, training a deblurrer that fails on Voronoi blobs and flat blockouts. Ice domes (~15% of land) teach "3,000 m elevation can be flat." Crucially, TD's SNR strength uses multi-step SDEdit—a **1-step student cannot do SDEdit** without an explicit `s` condition.
- **Cost & Confidence:** 1–2 days CPU data prep, 0 GPU units. **Confidence: High.**

#### 5. (g) Matching TD in ~1/5 the steps: Progressive resolution + sampling + post-hoc EMA
- **Change:** (1) **Progressive training:** 40–50% of steps at **128×128** (4× faster), then fine-tune at **256×256**—note that 256×256 @ batch 32–64 already processes **10–21× more cells/step** than TD's 64×64 @ batch 48! (2) **Stratify batches across your 19 landform families** + full D4 symmetry (8×). (3) Use **resolution-shifted noise schedules** (Hoogeboom et al., 2023; Esser et al., 2024) + **post-hoc power-function EMA** (Karras et al., 2024, arXiv:2312.02696—clean-room math, not code) to sweep EMA and autoguidance checkpoints at zero extra cost. (4) Pre-shard tiles to local Colab NVMe (`/content`), bf16 + `torch.compile`; optionally test warm-starting G2's teacher from `lv30-v2` if keeping compatible norms.
- **Cost & Confidence:** Net *savings* (~12–15h G2 teacher + ~4–6h ECT/DMD2 fits inside ~150 units). **Confidence: High.**

#### 6. (b) Pixel vs latent & training paradigm: Stay pixel-space + proven teacher→DMD2
- **Change:** Keep **pixel space** and **teacher → ECT → DMD2+PatchGAN**; consider switching only the teacher objective to **Flow Matching (v-pred, logit-normal `t`)** if clean, rather than switching to direct 1-step-from-scratch (**MeanFlow**, Geng et al. 2025, arXiv:2505.13447; **sCM**, Lu & Song 2024, arXiv:2410.11081; **Shortcut Models**, Frans et al. 2024, arXiv:2410.12557; **IMM**, Zhou et al. 2025, arXiv:2503.07565).
- **Why:** TD's 8× latent of 30 m *was* 240 m—adding a VAE below 240 m blurs coasts and burns budget. MeanFlow and sCM need `jvp` (incompatible with fused FlashAttention, ~1.5–2× slower/step, unproven on your U-Net/ANE), while pure regression 1-step methods (Shortcut/sCM/MeanFlow) soften fine ridge crests without an adversarial/distribution-matching term. Your ECT→DMD2+PatchGAN stack already hits 20/20–21/21 and is still SOTA for 1-step sharpness.
- **Cost & Confidence:** 0 extra risk/units. **Confidence: High** *(caveat: unsure if late-2026 JVP-free 1-step methods closed the GAN sharpness gap)*.

#### 7. (f) `exam240`: Fix MERIT-vs-DSM bias and add hydrology/seam/chain checks
- **Change:** (1) Hold out **contiguous 500–1,000 km macro-blocks** (preventing adjacent-ridge leakage), split into **≤60°** (for fair `fork240` comparison) and **>60°**. (2) Score both G2 and `fork240` against **GLO-90 AND downsampled bare-earth national lidar** (GLO-90 is a DSM with canopy steps; `fork240` trained on bare-earth MERIT, so GLO-90-only KID unfairly favours G2). (3) Add: **seam slope/variance jump**, **order-invariance error**, **endorheic pit/sink fraction**, **valley-ridge asymmetry (residual skewness)**, **0.5–30 km PSD slope**, **dial monotonicity on flat blockouts**, and **downstream `lv30-v2` relief/KID**.
- **Cost & Confidence:** 1 day coding, minimal compute. **Confidence: Very high.**

---

### 2. What Is Already Right (Keep)
- **Writing `exam240` + the full-chain user-map sheet first**—aligns optimisation with the actual failure mode.
- **Pixel space at 240 m + `LevelUNet-v2` + autoguidance + ECT→DMD2+PatchGAN**—proven 20 ms ANE parity without VAE artifacts.
- **Replacing input-roughness scaling with dropped spread conditioning**—targets the exact cause of smooth-blockout collapse.
- **Commercial-clean data (GLO-90 + ETOPO 2022, dropping MERIT & WorldClim/climate)**—removes licensing risk where climate barely moves outputs (4–14% vs seed).
- **Full deletion of Terrain Diffusion / EDM2 code and weights on adoption**—clean single path.

---

### 3. Unnamed Risks & Cheap First Experiments

1. **Downstream `lv30-v2` spectral shock:** `lv30-v2`'s `hp^2` scaler will exponentially amplify even a ±15% high-frequency mismatch (or canopy-DSM roughness) in G2's 240 m output.
   - *First test (10 min):* Feed GLO-90@240 m (plus ±15% blurred/sharpened copies) into existing `lv30-v2 → lv75-v2` to bound G2's required 240 m PSD band.
2. **Colab I/O starvation & 11h session caps:** Uncompiled eager PyTorch or Drive reads can quietly burn half your 25 A100-hours.
   - *First test (0.5 units):* Benchmark 500 teacher + 200 DMD2 steps from local `/content` mmap shards before committing to step counts.
3. **ANE fallback on architecture edits:** Swapping `GroupNorm → RMSNorm` or changing convs can silently drop ops off ANE.
   - *First test (5 min):* CoreML-export random-weight modified `LevelUNet-v2` and verify 100% ANE dispatch & ~20 ms latency *before* training.
4. **GLO-90 / ETOPO shoreline steps & >60° ice bias:** Datum/mask mismatches create fake coastal cliffs; ice domes dilute relief priors.
   - *First test (15 min CPU):* Audit `|GLO90 - ETOPO|` along 1,000 random coastlines and plot elevation vs local spread for `<60°` vs `>60°` tiles.
5. **Drainage conditioning domain shift on sketches:** D8 flow on flat blockouts/Azgaar produces straight parallel channels that poison G2.
   - *First test (10 min CPU + 20k-step ablation):* Visualise drainage on 10 blockouts/Azgaar maps vs real 1.92 km tiles, and ablate G2 without drainage.
