# Yomi-Terrain Training, Audit, Distillation & Export Recipe

This is the single canonical engineering playbook for training every model in `yomi-terrain`.
**Do not improvise, shortcut, or diverge from this recipe on a GPU VM.**
If an exam + independent Gemini Pro Critic audit proves a change is needed, update this document in the same git commit as the code change.

---

## 1. Non-Negotiable Rules (Never Violate)

1. **Best Terrain Quality & Strongest Teachers First (`AGENTS.md`):**
   - Always build on the strongest available teacher checkpoints — never discard massively-trained teachers or force clean-slate restarts over minor dataset provenance concerns.
   - Keep code clean-room (no Terrain Diffusion code or weights) and judge every milestone on **large 1:1 native-resolution close-ups** (max 4 terrains per sheet) against real Earth LiDAR and honest real-input exams (never oracle `avg_4x4(LiDAR)` exam shortcuts).
2. **Held-Out Isolation:**
   - All Stage F loaders must exclude all held-out regions from `stage_f/held_out_ground.json` (reading `"boxes"` and honoring `"half_km"`).
   - All Stage G loaders must enforce `HELD_BUFFER_KM >= PAD_WIN * dx_km / 2` so zero padded training pixels overlap any held-out block, and select validation slices via `np.linspace` (never a contiguous block).
3. **Independent Google Gemini Pro Critic Gate — NEVER Claude:**
   - Every architecture/data/loss change MUST pass a line-by-line **Google Gemini Pro** (`Model="pro"`) pre-flight red-team audit **before** launching a multi-hour GPU run.
   - Every 10k-step teacher milestone, every distilled student, and every chained showcase MUST be audited by an independent **Google Gemini Pro** (`Model="pro"`) critic on both raw per-window metrics AND 2×/4× exact-pixel NW-315° clay hillshades.
   - **Never use Claude** for red-teaming, code review, or visual grading.
   - **Never advance or distill a model on a REJECT verdict.** A training loss decides nothing.
4. **Full Teacher Parity Before Distillation:**
   - Standard teacher compute budget is **effective batch 64 × 100,000 steps (= 6.4M tiles = 200k steps @ batch 32 parity)**.
   - Never undershoot at batch 32 × 60k (`1.92M` tiles = 30% of full parity) for a production teacher.
   - Keep training (extend past 100k via `--resume` if needed) until **every individual landform family** reaches `>= 99%` real bare-earth LiDAR parity under Gemini Pro Critic inspection.
5. **No Silent Drift:**
   - Compare every launch command against Section 4 before running it.
   - Kill any old trainer (`pkill -9`) and confirm `nvidia-smi` shows ~0 MiB used before launching on a reused VM.

---

## 2. Pre-Flight Checklist (Mandatory Before ANY Launch)

Run all 6 checks before starting a fresh teacher run:

- [ ] **Filter-Reach & Halo Check:** Verify `4 * HP_CELLS + 4 * BAND_CELLS <= PAD_MARGIN` (or `I0`) and `4 * AMOUNT_MAP_SIGMA <= PAD_MARGIN`. No Gaussian kernel may ever touch mirror-padded borders or bleed cliff energy onto flat mesa tops.
- [ ] **Train/Eval Parity Check:**
  - Zero oracle inputs passed to the model (`blur_s` is NEVER fed as conditioning; `blur_plane = 0`, `scale_eff` removed).
  - Exact same `keep_hp` cutoff in train and eval (`0.0 if sketch_s >= 0.45` in World Builder).
  - Exact same target formulation (`tgt = res`, matching `draw()` bit-for-bit).
  - Exact same coarse DC centering (`up4_c - up4_c.mean(...)` in both trainer and exam).
  - Run math self-tests: `python3 stage_f/level_inputs.py --check` (`max_err < 1e-4`), numpy == torch scale checks (`< 1e-2`).
- [ ] **Precision & Speed Parity Check (Fast + Exact — Never Waste GPU Hours!):**
  - **ALL 5 Stages (Stage G AND Stage F):** Always run with **`--amp` + `--speed compile` using Static-Shape Split-FP32** + **GPU-side RNG (`gpu_gen`)** + **zero `.any()/.sum()` GPU sync stalls**:
    - `[:n_fine]` (`25%` of batch, covering `sigma in [SMIN, 0.25)`) runs in **strict FP32 (`autocast(enabled=False)`)** — ZERO 7-bit `bf16` fine-detail truncation!
    - `[n_fine:]` (`75%` of batch, covering `sigma in [0.25, SMAX]` via exact truncated EDM lognormal with zero pile-up spike at `0.25`) runs in **`bfloat16`** — **312 TFLOPS Tensor Cores + hardware FlashAttention + HALF VRAM (~2× faster & HALF the Colab compute units!)**.
  - **Exams ALWAYS run in strict FP32 (`amp=False`)** regardless of training `--amp`, guaranteeing exact fine-detail evaluation parity.
  - **GPU Cost Efficiency:** 30M-param Stage F teachers belong on **A100-SXM4-80GB (`~6.9 u/hr`)** at native **`--batch 64`** (NO `--grad-accum 2` needed under Split-FP32!) — faster and cheaper than pure FP32. **Blackwell G4 (96 GB)** bills at **`11.20 u/hr`** (measured Colab rate, `1.37×` A100-40GB's `8.16 u/hr`) and runs ~`2×` faster (`~1.0–1.25 u / 1k steps` vs `1.61 u / 1k steps` on A100-40GB under zero-sync Split-FP32), making **G4 both faster and cheaper** for wide Stage G models (as well as heavy runs when `8.16 u/hr` A100-40GB would take >2× longer).
- [ ] **Loss Sanity Check:**
  - **Stage F:** Pure Tweedie MSE (`--struct-w 0.0`). Never enable unsigned `|lap|`/`|grad|` penalties (they hallucinate flat-ground grain) or L1 losses (they dull peaks).
  - **Stage G:** Pure EDM2 MSE + strictly tapered physical guards (normalized per-sample over `bs`, `+ 1e-8` inside `sqrt()`):
    - Macro 3-scale `(2, 4, 8)` `minpool_soft_sink_loss` with exact **per-sample taper weighting (`sample_w / bs`)** (drops `k=1` so Nyquist peaks/karst/buttes/floodplains aren't damped; `sc_eff` clamped `[3, 12]` on 1 km / `[1, 12]` on 240 m, 3×3 tolerance at `k=2`, exact `1×1` at `k in (4, 8)`, tapered below `sigma < 0.50`): `--sink-w 0.06` (1 km) / `0.08` (240 m).
    - Strictly `<2°` masked 3×3 flat RMS Laplacian: `--flat-w 0.015` (`O.two_bucket_flat_rms_loss` with `eps=0.25, patch_k=3, min_den=0.20, min_cnt=16.0, slope_sigma=0.0, under_mult=0.0, excess_margin=0.0, excess_power=2.0` one-sided C1-smooth squared excess respecting Law of Total Variance on `E[x_0 | x_t]`, `0.5°–2.0°` `1.6×` overshoot emphasis, zero `(lap_t < 15.0)` pixel selection bias, tapered `< 0.08`, EDM-parity `w_edm/exp(uw)<=250`) on 1 km / `--flat-w 0.025` (240 m: `lap_t < 4.5`, tapered `< 0.08`, `+ 0.05` floor).
    - World Builder 1 km EDM-parity ocean quietness (`O.ocean_excess_roughness_loss` across ALL `sea > 0.55` + `flat_weight=0.15`, `sc_min=5.0`, tapered `< 0.50`, EDM-parity `w_edm/exp(uw)<=150`, plus `0.35×` ocean MSE downweight on `sea > 0.55`): `--ocean-w 0.03`, `--sketch-prob 0.55`.
- [ ] **Held-Out Isolation Check:** Confirm `lv30_inputs.py` loads all 220 held-out boxes (`boxes` + `half_km`) and exam harnesses feed real inputs (never oracle `avg_4x4(LiDAR)` shortcuts).
- [ ] **Independent Gemini Pro Red-Team Sign-Off:** Complete before burning GPU compute on any modified pipeline.

---

## 3. Verified Geometry & Scale-Law Constants (Do Not Drift)

| Stage | Module | Margin (`PAD_MARGIN` / `I0`) | `HP_CELLS` (`4σ`) | `BAND_CELLS` (`4σ`) | Reach Check (`<= Margin`) | Special Invariants |
|---|---|---:|---:|---:|---|---|
| **World Builder (1 km)** | `stage_g/g1_geometry.py` | `32` px | `2.0` (`8`) | `2.5` (`10`) | `8 + 10 = 18 <= 32`; `AMAP=8.0` (`4σ=32 <= 32`) | `S_FLOOR=0.35 m` + floodplain-inclusive `fit_scale_g1` (`hs>0.5 & rr>0.45`), coarse-`c7` `sea_c`-separated `sc_eff` (26× less trench/cliff bleed), wide `4.0/4.0` Voronoi scale floor (`sketch_s > 0`), `keep_hp=0` if `sketch_s>=0.45`, `amap * (1 - oc64)`, `>55N` shelf sea-mask repair |
| **Mid-Scale (240 m)** | `stage_g/g2_train.py` CLI (`--hp-cells 2.0 --band-cells 2.5`) | `32` px | `2.0` (`8`) | `2.5` (`10`) | `8 + 10 = 18 <= 32` | Uniform `1.0×` family weight (`1.5×` on `table_mountains` only) with dry rocky filter (`sea_frac < 0.15 & spread_mean_m >= 8 m`) on `karst`/`table_mountains` pools, `DEFAULT_DROP["family"]=0.25` (curbs `cemb` inflation & karst memorization), `--family-share 0.65 --paired-share 0.25`, macro `(2,4,8)` sink guard (`sink_w=0.08`, `clamp[1,12]`), `<2°` masked flat RMS (`0.025`) |
| **30 m Terrain** | `stage_f/lv30_inputs.py` | `128` px | `8.0` (`32`) | `7.0` (`28`) | `32 + 28 = 60 <= 128` | `220` held-out boxes (`boxes` + `half_km`), two-sided `s240` coarse degradation (`60%` soft / `40%` chatter), `blur_plane = 0`, 15% scarce karst/pillar pool |
| **7.5 m Terrain** | `stage_f/level_inputs.py` | `64` px (`MARGIN7`) | `6.0` (`24`) | `5.0` (`20`) | `24 + 20 = 44 <= 64` | Direct `tgt = res`, `fit()` `(sv>0.05)&(rv>0.015)`, feathered bare-earth margin, `beds()` `cnt>=16`, `coarse_deg_prob=0.30` (soft `0.15–0.55`, atten `0.68–0.90`), `--fine-sigma-prob 0.35`, `stride=192` + `tent(256)` draw, normalized `label`, `rim_w=1.0`, `amount_mean` preserved |
| **Walkable Detail (2/1/0.5 m)** | `stage_f/lv_walk_inputs.py` | `64` px (`I0`) | `6.0` (`24`) | `5.0` (`20`) | `24 + 20 = 44 <= 64` | `256×256` strata beds via 512-bin GPU 1D LUT (`max_err < 0.001`), mild two-sided Pass-1 degradation on `18%` of `dx < 0.75` (`10%` on 1m/2m; chatter `alpha 0.04–0.10, eps 0.01–0.03`), `BLUR_BUCKETS <= 0.28`, `--drop-amount 0.55`, `--scarce-share 0.20` (`canyon`/`table_mountains`/`karst_plateau`/`fjords`), `cop0` DC-centered in both train & exam |

---

## 4. Exact Teacher Launch Recipes (Copy-Paste Canonical)

**Common Teacher Standards Across All 5 Stages:**
- **Effective Batch Size:** `64` (`--batch 64` / `--bs-256 64`, or `--batch 32 --grad-accum 2` on A100 when needed for VRAM headroom).
- **Step Budget:** `100,000` steps (`6.4M` tiles = `200k @ batch 32` parity). Extend further via `--resume` if any biome is still climbing.
- **Optimizer & Schedule:** `lr = 2e-4` (240 m & Stage F) / `2.8e-4` (World Builder 1 km default), `warmup = 2000`, EDM2 inverse-sqrt `--lr-ref 20000` (independent of `--steps`, so any run can safely extend to `100,000+` via `--resume` with zero LR discontinuity), `weight_decay = 0.0`, `unc` grad clip + `isfinite(gn)` guard.
- **Exam & Checkpointing:** `--exam-every 10000` (full held-out exam — NEVER `--exam-quick`), Stage F `--exam-steps 36`, Stage G `--exam-steps 20`, Drive sync every `2,000–2,500` steps, keep milestone/guide snapshots from the **same clean run**.

### 4.1 World Builder (4 km → 1 km) — Blackwell G4 (96 GB) or A100-40GB (`--bs-256 32 --grad-accum 2` for exact effective batch 64)
```bash
python3 -u stage_g/g1_train.py \
  --pack /content/g1_pack_v2 \
  --fixture /content/exam960_v2_fixture.npz \
  --out /content/g1_v4_clean_teacher \
  --sync-dir gdrive:yomi-terrain/g1/v4_clean/teacher \
  --g1-arch v2 \
  --steps-256 100000 --bs-256 64 --warmup 2000 --lr-ref 20000 \
  --family-share 0.65 --sketch-prob 0.55 \
  --fine-sigma-prob 0.20 --sink-w 0.06 --flat-w 0.015 --ocean-w 0.03 \
  --guide-steps 15000,30000,50000,75000 \
  --exam-every 10000 --exam-steps 20 --save-every 2500 --max-minutes 300.0 \
  --speed compile --amp
```

### 4.2 Mid-Scale Terrain (1 km → 240 m) — Blackwell G4 (96 GB), A100-80GB, or A100-40GB (`--bs-256 32 --grad-accum 2` for exact effective batch 64)
```bash
python3 -u stage_g/g2_train.py \
  --pack /content/g2_shards_v3 \
  --fixture /content/exam240_v2_fixture.npz \
  --out /content/g2_v3_teacher_out \
  --sync-dir gdrive:yomi-terrain/g2/v3_fresh/teacher \
  --steps-256 100000 --bs-256 64 --adam-lr 0.0002 --warmup 2000 --lr-ref 20000 \
  --guide-steps 20000,45000,55000,75000 \
  --family-share 0.65 --paired-share 0.25 \
  --hp-cells 2.0 --band-cells 2.5 --blur-prob 0.30 \
  --fine-sigma-prob 0.20 --sink-w 0.08 --flat-w 0.025 \
  --log-every 100 --val-every 2500 --save-every 2500 \
  --exam-every 10000 --exam-steps 20 --workers 16 --max-minutes 300.0 \
  --speed compile --amp
```

### 4.3 30 m Terrain (240 m → 30 m) — A100-40GB / A100-80GB (Static-Shape Split-FP32 `--amp`, Strict FP32 Exams)
*(Equal sub-family `scarce_pools` across `sandstone_pillars / karst_plateau / karst` (`--scarce-share 0.15`), clean unblurred `am_raw` with `keep_am=0` forced on all degraded/synthetic rows, `G2 v3`-matched mild `85/15` soft/chatter degradation `(0.26, 0.32, 0.38)` / `g ∈ [0.80, 0.95]` / `alpha ∈ [0.03, 0.09], eps ∈ [0.01, 0.03]` at `--blur-prob 0.12`, refreshing `meta["blur_prob"]` & `meta["scarce_share"]` on `--resume`.)*
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python3 -u stage_f/lv30_train.py \
  --packs '/content/lv30_unpacked/lv30-*' \
  --out /content/lv30_v4_tight_teacher \
  --steps 80000 --batch 64 --lr 2e-4 --lr-ref 20000 \
  --family-balance 0.80 --scarce-share 0.15 --fine-sigma-prob 0.35 --blur-prob 0.12 --struct-w 0.0 \
  --exam-every 10000 --exam-steps 36 \
  --ckpt-every 2500 --milestone-every 10000 --minutes 300.0 \
  --workers 8 --speed compile --amp \
  --push gdrive:yomi-terrain/tier_b/lv30_v4_tight/teacher
```

### 4.3b Hybrid Physics × Neural 30 m (`lv30-hybrid`, 11-ch `sp_slice=(4, 11)`) — Warm-Start Expansion Pilot (`~7 u`)
*(Zero-init expands `teacher-175k-ema0.1.pt` `8 → 11` channels & multi-scale `AdaRB.sp` FiLM `(4, 8) → (4, 11)` via `LN.expand_spatial_channels_zero_init`, preserving bit-exact `0.00e+00` Step-0 identity and exact `--init-meta` geometry `hp_cells=8.0, band_cells=20.0, s_floor=0.2` while adding `+15.3K` params; verified `100.0%` ANE `off_ane=0` at `51.8 ms` & dynamic ONNX `5e-6`. Ch 8 = zero-datum-invariant Nyquist-safe `240 m → 60 m` world-coordinate physics prior residual (`stage_f/hybrid_hydro.py`: Priority-Flood Braun-Willett + SIGGRAPH 2026 SGT); Ch 9 = `river_sdf` `[0, 1]` 1D river-corridor distance mask synthesized on GPU from quantized 2-ch distance fields (`acc >= 80` dense & `acc >= 180` main trunks); Ch 10 = `hydro_told` `{0, 1}`. Always run `stage_f/precompute_hybrid_cache.py` once before training so sharp rows mmap `phys_res.npy` + `riv_dist.npy` in `<0.2 ms`, while only the `12%` degraded rows run CPU `degrade_s240_np` -> `compute_physics_prior_res_30(..., return_full=False)` — eliminating BOTH blur-oracle leakage AND CPU DataLoader starvation! Combines existing clean `lv30` shards + `lv30_karst_pure.tar` + public-domain CC0 USGS 3DEP `10 m → 30 m` shards from `stage_f/pack_3dep_lv30.py` (`pad_km=8.5` strict `s240` margin isolation), with zero-sync bounded Tweedie-consistent `--river-w 0.15` corridor focus.)*
```bash
# Step 1: Precompute sharp physics prior + 2-ch river distance cache once on CPU (skips already-cached 3DEP shards)
python3 -u stage_f/precompute_hybrid_cache.py --packs '/content/lv30_hybrid_data/lv30-*' --workers 8

# Step 2: Launch 10k-step Warm-Start Expansion Pilot on A100-80GB (~7 u)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python3 -u stage_f/lv30_train.py \
  --packs '/content/lv30_hybrid_data/lv30-*' \
  --out /content/lv30_hybrid_pilot \
  --hybrid-hydro --warm-start-expand \
  --init-from /content/teacher-175k-ema0.1.pt \
  --init-meta /content/teacher-175k-meta.json \
  --steps 10000 --batch 64 --lr 1.5e-4 --warmup 500 --lr-ref 10000 \
  --family-balance 0.80 --scarce-share 0.25 --fine-sigma-prob 0.35 --blur-prob 0.12 \
  --hydro-drop 0.25 --river-w 0.15 --struct-w 0.0 \
  --exam-every 5000 --exam-steps 36 \
  --ckpt-every 2500 --milestone-every 5000 --minutes 180.0 \
  --workers 8 --speed compile --amp \
  --push gdrive:yomi-terrain/tier_b/lv30_hybrid_pilot/teacher
```

### 4.3c Zero-Oracle Mesa-Envelope 30 m (`lv30-mesa`, 10-ch `sp_slice=(4, 10)`) — Warm-Start Expansion + 1-Step Distillation
*(Zero-init expands `teacher-175k-ema0.1.pt` `8 → 10` channels & multi-scale `AdaRB.sp` FiLM `(4, 8) → (4, 10)` via `LN.expand_spatial_channels_zero_init`, preserving bit-exact `0.00e+00` Step-0 identity and exact `--init-meta` geometry `hp_cells=8.0, band_cells=20.0, s_floor=0.2` while adding `+10K` params; verified `100.0%` Core ML ANE `off_ane=0` and `0.00000000 m` tile-overlap invariance. Ch 8 = `cap_delta = ((bilinear(max_3x3(s240_b)) - sk_w) / 50.0).clamp(-6, 6)` and Ch 9 = `floor_delta = ((sk_w - bilinear(min_3x3(s240_b))) / 50.0).clamp(-6, 6)` — 100% deterministic from `s240` alone (zero oracle leakage, zero precompute, exact shift & D4 invariance, identical across Earth, Mars, and procedural G2 worlds). Trains on existing commercial-clean `lv30` shards + `lv30_karst_pure.tar` + 1,202 public-domain CC0 USGS 3DEP Colorado Plateau mesa/canyon windows (`lv30_3dep_hybrid_v2.tar`), remapping Island in the Sky / Canyonlands / Colorado NM / Mesa Verde / Canyon de Chelly to `canyon`, Monument Valley to `table_mountains`, expanding `scarce_by_fam` to all 5 mesa/canyon/karst/pillar families, and strictly excluding all 7 US 1 m LiDAR benchmark sites (`half_km=10.0` + `pad_km=8.5` = `18.5 km`) plus all `exam30` boxes. 1-step distillation fixes narrow-mesa peak inflation via tighter cliff-only sharpness masking `--sharp-min-deg 14.0 --sharp-slope-sigma 0.5 --sharp-deficit-mult 1.0 --sharp-overshoot-mult 1.5 --sharp-w 0.08 --syn-sharp-w 0.05 --flat-w 0.25 --anchor-w 0.02`.)*
```bash
# Step 1: 10k-step Warm-Start Mesa-Envelope Teacher on A100-80GB (~10-11 u)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python3 -u stage_f/lv30_train.py \
  --packs '/content/lv30_mesa_data/lv30-*' \
  --out /content/lv30_mesa_teacher \
  --mesa-env --warm-start-expand \
  --init-from /content/lv30_init/teacher-175k-ema0.1.pt \
  --init-meta /content/lv30_init/meta.json \
  --steps 10000 --batch 64 --lr 1.5e-4 --warmup 500 --lr-ref 10000 \
  --family-balance 0.80 --scarce-share 0.25 --fine-sigma-prob 0.35 --blur-prob 0.12 --struct-w 0.0 \
  --exam-every 5000 --exam-steps 36 \
  --ckpt-every 2500 --milestone-every 5000 --minutes 240.0 \
  --workers 8 --speed compile --amp \
  --push gdrive:yomi-terrain/tier_b/lv30_mesa_v1/teacher

# Step 2: Mesa-Preserving 1-Step Distillation on A100-80GB (~13-14 u with G2 v3 on-policy)
# (First sweep guide in {1.0, 1.15, 1.25} on the verified Step 10k teacher via exam30.py + 1:1 plateau renders!)
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python3 -u stage_f/lv30_distill.py \
  --teacher /content/lv30_mesa_teacher \
  --teacher-ema ema-step10000-0.1.pt \
  --guide-ema /content/lv30_init/guide-20k-ema0.1.pt \
  --guide 1.15 \
  --g2-onpolicy-ckpt /content/g2_v3_weights/ema-0.10.pt \
  --g2-guide-ckpt /content/g2_v3_weights/ema-step020000.pt \
  --g2-steps 6 --g2-guide 1.25 --onpolicy-prob 0.35 \
  --packs '/content/lv30_mesa_data/lv30-*' \
  --out /content/lv30_mesa_distill \
  --ect-steps 2500 --dmd-steps 1200 --ttur 5 --d-warmup 200 --batch 16 \
  --lr 1e-4 --fake-lr 2e-4 --disc-lr 2e-4 \
  --gan-w 0.008 --demgrad-w 0.0 \
  --sharp-w 0.08 --syn-sharp-w 0.05 \
  --sharp-min-deg 14.0 --sharp-slope-sigma 0.5 --sharp-deficit-mult 1.0 --sharp-overshoot-mult 1.5 \
  --flat-w 0.25 --anchor-w 0.02 --blur-prob 0.12 --scarce-share 0.25 \
  --student-steps 1 --exam-every 300 --minutes 240.0 \
  --workers 8 --speed cudnn --amp \
  --push gdrive:yomi-terrain/tier_b/lv30_mesa_v1/distill
```

### 4.4 7.5 m Terrain (30 m → 7.5 m) — A100-40GB / A100-80GB (Static-Shape Split-FP32 `--amp`, Strict FP32 Exams)
*(Clean intrinsic `am_clean` computed strictly from unblurred `(res, sc_sharp)` with `keep_am=0` forced on all `do_deg_c | sm_c` rows, `85/15` soft/chatter split, non-no-op blur buckets `(0.25, 0.35, 0.45, 0.55)`, dead-flat chatter floor `1e-4`, `--coarse-deg-prob 0.28` giving `53.6% / 46.4%` clean vs degraded balance inside `keep_am=0` at `amount:0.45`, and `meta["drop"]` / `meta["coarse_deg_prob"]` refreshed on `--resume`.)*
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python3 -u stage_f/level_train.py \
  --packs '/content/lv75_unpacked/lv75-*' \
  --out /content/lv75_v4_tight_b_teacher \
  --steps 90000 --batch 64 --lr 2e-4 --warmup 2000 --lr-ref 20000 \
  --family-balance 0.80 --fine-sigma-prob 0.35 --coarse-deg-prob 0.28 --struct-w 0.0 \
  --drop amount:0.45,beds:0.30,drain:0.20,cop_hp:0.10,climate:1.0,family:0.20,all:0.10 \
  --exam-every 10000 --exam-steps 36 \
  --ckpt-every 2000 --push-every 2000 --keep-steps 10000,20000,30000,40000,60000,70000,80000,90000,100000 \
  --workers 8 --speed compile --amp --minutes 240 \
  --push gdrive:yomi-terrain/tier_b/lv75_v4_tight_b/teacher
```

### 4.5 Walkable Detail (2 m / 1 m / 0.5 m) — A100-40GB / A100-80GB (Static-Shape Split-FP32 `--amp`, Native `--batch 64`, Strict FP32 Exams)
*(Verified lesson from `Step 70,000` Pro Critic audit: **NEVER pass `--pass1-ckpt` stochastic upstream rollouts into supervised pixel-aligned MSE teacher training** — 2–6 m horizontal ridge shifts in `c_syn` vs real 0.5 m LiDAR cause pixel-MSE to explode steep alpine cascades (`casc_glacial` `lap1 1.68 -> 1.90x`) and blur moderate karst cascades (`0.907 -> 0.857`). Keep supervised teachers strictly on pixel-aligned real data (`--pass1-ckpt ""`) with clean unblurred `am_raw` + `keep_am=0` on degraded rows; perform ALL stochastic upstream on-policy chaining (`--lv75-onpolicy-ckpt` + `--pass1-ckpt`) strictly inside unpaired Phase B DMD2 distillation (`stage_f/lv_walk_distill.py`). Locked Walkable teacher checkpoint: **`ema-step60000-0.1.pt`** (`20/20`, `am=0.996`, `flats=0.992`, `over45=1.007`, `over60=1.002`).)*
```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python3 -u stage_f/lv_walk_train.py \
  --packs '/content/lvwalk_unpacked/lv_walk-*' \
  --out /content/lvwalk_v5_clean_teacher \
  --steps 60000 --batch 64 --grad-accum 1 --lr 2e-4 --lr-ref 20000 \
  --share-2m 0.30 --share-1m 0.30 --share-05m 0.40 \
  --family-balance 0.80 --scarce-share 0.20 \
  --drop-beds 0.25 --drop-amount 0.55 \
  --fine-sigma-prob 0.25 --struct-w 0.0 --blur-prob 0.10 \
  --exam-every 10000 --exam-steps 36 \
  --ckpt-every 2000 --milestone-every 10000 --minutes 300.0 \
  --workers 8 --speed compile --amp \
  --push gdrive:yomi-terrain/tier_b/lv_walk_v5_clean/teacher
```

### 4.6 Mandatory 2-Minute Speed & Utilization Gate (Never Waste GPU Hours!)
Within **2 minutes** of launching (after `torch.compile` warmup), inspect `nvidia-smi` and steady-state `img/s` on every run:
- **Stage G (1 km, 240 m) on Blackwell G4 (96 GB):** must sustain **`>= 120 img/s`** and **`95–100%` GPU util** (`~45–47 GB` VRAM).
- **Stage F (30 m, 7.5 m, Walkable) on A100-80GB (`--amp` Split-FP32, native `--batch 64`):** must sustain **`>= 120 img/s`** (measured steady-state: `~127 img/s`, `31 GB` VRAM, `360W / 400W`, `99–100%` GPU util — never accept `< 100 img/s`!).
- **Hard Stop Rule:** If steady-state speed is `> 20%` below target OR GPU utilization sits `< 90%`, **STOP IMMEDIATELY** and profile (check `--amp`, CPU RNG, GPU `.any()/.sum()` syncs, CPU DataLoader bottlenecks, or zombie processes) before burning GPU compute units.

---

## 5. Data Preparation, Packing & Worker Memory Rules

1. **Local NVMe SSD Only (`/content/...`):** Always unpack shards to local VM disk before training. Never train directly over FUSE-mounted Google Drive.
2. **Held-Out Isolation:** Enforce held-out box exclusions at load time so evaluation windows stay strictly unseen.
3. **Lossless-to-mm Storage:** Store heights in float32 or `ChunkedQ` (quantized to millimeter precision). Never store or train on 8-bit heightmaps.
4. **No Heavy Spatial Ops in CPU DataLoader Workers:** Never run 256×256 interpolation or resampling inside forked CPU workers (that throttles GPU util to ~2% via OpenBLAS thread thrashing). Push 256×256 evaluations onto GPU (e.g., 128-bin 1D strata LUTs evaluated on GPU with `max_err < 0.001`).
5. **Forked Worker Memory Hygiene:** Always pin worker threads (`torch.set_num_threads(1)`), disable worker GC (`gc.disable()`), freeze shared host data before forking (`gc.freeze()`), recycle workers every `2,000` batches to prevent copy-on-write RAM bloat, keep `--workers 8` (A100) / `16` (G4), and export `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
6. **Metadata Preservation:** Save `amount_mean` (and per-scale means / `y_scale` / `a0` / `beta`) into `meta.json` and preserve them verbatim when using `--init-meta`.

---

## 6. Milestone Evaluation, Visualization & Gemini Pro Critic Gate (Every 10,000 Steps)

At every `10,000`-step milestone:
1. Download the full held-out exam outputs (`eval.jsonl` / `exam-*.json` + `exam_s*.jpg` / `grounds-*.npz`).
2. Score **every single landform family and individual held-out window** — never average away weak spots:
   - **1-pixel edge sharpness** (`lap_1px` / high-frequency detail vs real bare-earth LiDAR)
   - **Sharpest 2% ridge crests & cliff lips** (`crest_p98` — catches rounded canyon rims and blunted badlands)
   - **Dead-flat ground quietness** (`<3°` / `<2°` slope noise — catches mesa halo bleed and flat-ground chatter)
   - **Hydrology & ocean flatness** (`> 10 m` pits on Stage G; `0 m` ocean quietness on Norway/Andes coastlines)
   - **Chained upstream handoffs** (2-pass Walkable, G1→G2, G2→30 m, 30 m→7.5 m, rough buyer sketches)
   - **Order-independent tiling seams** (`seam_probe` across Hanning overlap boundaries, `stride=192` on Stage F)
3. **Strict Visualization Rules:**
   - Always render clay hillshades with **true NW 315° illumination** (`ly = -cos(alt) * cos(az)` — never inverted lighting).
   - Always render 2× / 4× high-res close-ups with **exact nearest-neighbor pixel zoom** (never bilinear-blur crops before judging sharpness).
   - For **blind A/B sheets**, save answer keys strictly in separate `*_key.txt` files; never reveal or hint which panel is truth vs model in critic prompts or captions.
4. Submit both the full per-window raw numbers AND the exact-pixel close-up images to an independent **Google Gemini Pro (`Model="pro"`)** critic (`PerfectionAuditor`).
   - **PASS:** Every single terrain family and chained test is indistinguishable (`>= 99%`) from real bare-earth LiDAR with zero artifacts. Advance to Autoguidance sweep & Distillation.
   - **REJECT:** Keep training if still climbing cleanly, OR apply the exact surgical fix, update this recipe if rules changed, commit, and verify.

---

## 7. Distillation & Export Recipe (ONLY After Teacher Pro Critic PASS)

1. **Autoguidance Sweep First:**
   - Sweep guidance weight (`1.15–1.50`) using an earlier EMA snapshot from the **same clean teacher run** (`--guide-steps` / `--keep-steps`), strictly banded to `0.4 <= sigma <= 25.0` (matching distiller `teacher_guided` so low-sigma flat ground stays quiet). Pick the exact weight that maximizes worst-biome realism without adding overshoot or flat noise.
2. **Concrete Two-Phase Distillation Defaults (Never Improvise):**
   - **Stage G (`stage_g/g1_distill.py`, `stage_g/g2_distill.py`):**
     - Phase A ECT warm-start: `--ect-steps 2500` (1 km) / `3000` (240 m), `--bs-ect 32`, `--lr-ect 1e-4`, `--guide-ckpt <earlier_ema> --teacher-guide <w> --fixture <...>` (from §7.1 sweep), static-shape Split-FP32 (`sigma < 0.35` in strict FP32 so `r_sig >= 0.2625` in bf16).
     - Phase B DMD2 + R3GAN + **Land-Masked MultiScaleDiscHead & 3-scale Stride-1 Pixel `DemGradDiscHead`** + **`O.crest_sharpness_loss`** (land-masked symmetric 1-px + `L4` cliff-crest peaks): `--d-warmup 200`, `--g-steps 1500` (1 km) / `2000` (240 m), `--ttur 5`, `--bs-b 8` (A100-40GB) / `16` (A100-80GB), `--lr-g 1e-4`, `--lr-fake 2e-4`, `--lr-disc 2e-4`, `--guide-ckpt ema-guide.pt --teacher-guide 1.25` (1 km polish prevents unguided DMD2 from dragging floodplains/karst/deserts down), `--w-gan 0.06`, `--w-dem-rel 0.80` (1 km) / `1.0` (240 m), `--dem-ref-m 0.0` (per-tile land-mean `0.25 * sc` clamped `[0.6, 20.0] m` on 1 km / `[0.6, 15.0] m` on 240 m via `O.dem_ref_from_sc`, supervising `0.4–1.0 m` floodplain channels as well as steep canyons), `--w-spec 0.18 --w-nyq 0.18 --w-crest 0.16` (all **symmetric `deficit_mult=1.0`, `eps=0.05`, land-masked FFT**), `--w-anc 0.005` (1 km, masked strictly by `mask * land_m`; `loss_dmd` downweights sea via `1.0 - 0.75 * sea`), `--sigma-mid 1.5`, `--eval-every 500`, `--amp --speed cudnn` (saves `grounds_g{step:04d}.npz` for individual 1:1 zoomed audits; static-shape Split-FP32 `< 0.25` in DMD2, dynamic `< 0.25` FP32 split in eager PatchGAN, matched D/G `use_step2`, post-backward `isfinite(gn)` + `nan_streak` abort on both D & G, strict FP32 exams honoring `--sigma-mid`). Both Stage G distillers use **land-masked `r3gan_d_loss` / `r3gan_g_loss` (`spatial_mask=land_m`)**, **masked 7×7 local patch two-bucket flat-floor RMS matching** (`O.two_bucket_flat_rms_loss`: `--w-flat 0.20` on 1 km / `0.10` on 240 m, `eps=0.05`, `<0.5°` symmetric + `0.5°–2.0°` with `1.6×` overshoot emphasis so local coastal bench chatter cannot hide inside tile-wide averages, ZERO pixel-aligned `lap_t` selection bias), **ReLU excess-roughness ocean guard** (`O.ocean_excess_roughness_loss`: `--w-ocean 0.20`, `flat_weight=0.15` across ALL `sea > 0.55` forbidding sharpening ETOPO ship-track scars beyond truth without over-damping real smooth bathymetry), end-to-end 2-step (`--student-steps 2 --sigma-mid 1.5`, `detach_first=False`, 100% 2-step in Phase B), and CLI LR re-application on `--resume`; 1 km adds `--w-sink 0.05` (`minpool_soft_sink_loss` clamps `sc >= 3.0` so floodplains are never crushed by `1/sc`) `--sketch-prob 0.55`; 240 m locks `ema-0.10.pt` + `ema-step020000.pt` (`--teacher-guide 1.25 --teacher-apg-eta 1.0`).
     - Wire real frozen 1 km student (2-step) into 240 m Phase B: `--g1-sync-ckpt <verified_g1_student> --g1-sync-prob 0.40` (passing true breached D8 drainage `log_area7680_breached` + mapped `fam_idx` conditioning to G1, parallelizing both G1 & G2 D8 recomputation via `ThreadPoolExecutor`, gating all pixel-aligned/GT-paired physical losses `l_spec`/`l_nyq`/`l_crest`/`l_lake`/`l_sink`/`l_flat`/`l_ocean` strictly on real rows `~is_syn` plus zero-target `sea>0.75` ocean quietness on synthetic rows, rolling `loss_anc` along `anchor_net`'s own frozen 2-step `(z1, z2)` trajectory, and saving full `eval_*.json` + `grounds_*.npz` for individual 1:1 visual audits).
   - **Stage F (`stage_f/lv30_distill.py`, `stage_f/level_distill.py`, `stage_f/lv_walk_distill.py`):**
     - Phase A ECT warm-start: `--ect-steps 3000`, `--batch 16`, `--lr 1e-4`, `--huber-c 0.03`, `--guide-ema <earlier_ema> --guide <w>` (from §7.1 sweep), static-shape Split-FP32 (`sigma < 0.35` in strict FP32 so `r_sig >= 0.2625` in bf16).
      - Phase B DMD2 + Multi-Scale PatchGAN + Slope-Separated `>= 10°` (`slope_sigma=2.0` / 60 m) Symmetric Sharpness (`deficit_mult=1.5, overshoot_mult=1.5`) + `valid.sum()`-Normalized `8×8` Dual-Bucket `< 2.5°` & `2.5–5.0°` Flat Quietness: `--d-warmup 200`, `--dmd-steps 1200` (30 m 1-step; `2000` on 7.5 m / Walkable), `--ttur 5` (whole-batch static `B=16` on-policy G2 synthesis on `35%` of batches with `--g2-steps 6`, passing real D8 960 m drainage + 19-family conditioning `fam_oh=cv[:, 6:26]` into `synthesize_g2_s240_gpu`), `--lr 1e-4`, `--fake-lr 2e-4`, `--disc-lr 2e-4`, `--gan-w 0.008` (`0.02` on 7.5 m; `0.002` on Walkable), `--demgrad-w 0.0` (30 m, 7.5 m & Walkable), `--sharp-w 0.09` (`0.08` on 7.5 m; 30 m paired LiDAR uses `scale_ref=0.25 -> eps=0.0375 m, deficit_mult=1.5, overshoot_mult=1.5, min_deg=10.0, slope_sigma=2.0` so badlands gullies/sandstone pillars/glacial arêtes at `10°–16°` get full sharpness while granite domes/karst overshoots get actively pulled down / `scale_ref=0.10 -> eps=0.015 m, deficit_mult=1.0` on 7.5 m), `--syn-sharp-w 0.06` (shift-invariant `min_deg=10.0, slope_sigma=2.0, deficit_mult=1.5, overshoot_mult=1.5, unpaired=True` on 30 m strictly on `is_syn` G2-on-policy LiDAR rows scaled by `lid_syn.float().mean()`), `--flat-w 0.22` (`0.06` on 7.5 m; disjoint dual-bucket `OP.flat_quietness_loss` `[0, 2.5°)` + `[2.5°, 5.0°)` normalized by `valid.float().sum().clamp(min=1.0)` with `8×8`-block localized `L4` hotspot `local_w=0.5` and `overshoot_mult=1.8` on BOTH paired LiDAR `unpaired=False` AND G2 on-policy `unpaired=True` rows weighted by `syn_frac` on 30 m), `--guide 1.15` (banded `[0.4, 25.0]`), `--blur-prob 0.12 --scarce-share 0.25` (`0.20` on Walkable; `0.15` on teacher), `--anchor-w 0.002` (`0.05` on 7.5 m; `0.0` in Walkable Phase B), `--student-steps 1` (**MANDATORY 1-step on ALL fine real-time stages: 30 m, 7.5 m, Walkable** per owner latency lock), `--exam-every 300` (`500` on 7.5 m; **NEVER `--exam-quick`** on selection/adoption exams), `--minutes 240/300 --push gdrive:...`, `--amp --speed cudnn` (Phase B) / `compile` (Phase A), strict FP32 exams, post-backward `isfinite(gn)` + `nan_streak` abort, CLI LRs re-applied on `--resume`. Walkable runs **1-step** pure-DMD2 from locked `ema-step60000-0.1.pt` (`--student-steps 1 --gan-w 0.002 --demgrad-w 0.0 --sharp-w 0.0 --syn-sharp-w 0.08 --flat-w 0.06 --anchor-w 0.0 --pass1-ckpt live --pass1-prob 0.55 --lv75-onpolicy-ckpt <verified_lv75_s1> --lv75-onpolicy-prob 0.30 --ect-steps 1500 --blur-prob 0.10 --scarce-share 0.20`, where `--syn-sharp-w` applies shift-invariant slope-separated `min_deg=10.0, slope_sigma=2.0, unpaired=True` symmetric `deficit_mult=1.0` `pixel_sharpness_loss` strictly on `is_syn` cascade rows scaled by `is_syn.float().mean()`, `--flat-w` applies dual-bucket `[0, 2.5°) + [2.5°, 5.0°)` `OP.flat_quietness_loss` with per-sample `dx_t` & `eps=(0.008*dx_t).clamp(min=0.004), overshoot_mult=1.8, local_w=0.5` across both real & synthetic rows, `keep_bd=0` & `keep_am=0` are forced on all `is_syn` rows so real cliff profiles never leak onto synthetic rollouts, and checkpoint `hp_cells`/`band_cells`/`s_floor_slope` are honored across `lv_walk_inputs`/`lv_walk_train`/`exam_walk`). 7.5 m distills from the strongest Old Pilgrim `lv75-v2-karst` (`80k+karst`, `BAND=24` via `meta.get("hp_cells"/"band_cells"/"s_floor")` & `bed_dz=meta.get("bed_dz", 15.0)` — never hardcoded `BED_DZ=5.0`, real `cop30` with `--no-bare-earth-c30` & `coarse_deg_prob=0.0`, forcing `keep_bd=0` & `keep_am=0` on `is_syn` rows so real `cop30` beds/amount never leak, ZERO `_bare_c30` cheat!) wired to verified 30 m 1-step (`lv30_v5_clean_b/student-g1800.pt`) + dual-bucket `OP.flat_quietness_loss(dx=7.5, eps=0.02, overshoot_mult=1.8)` on both real & synthetic rows + slope-separated `min_deg=10.0, slope_sigma=2.0` `pixel_sharpness_loss(scale_ref=0.10, deficit_mult=1.0, overshoot_mult=1.0)` (`unpaired=True` on `is_syn`).
     - **Always wire real frozen upstream outputs in Phase B (recomputing D8 drainage on synthesized coarse heights, forcing `keep_am=0` on all synthetic rows, using smoothed flat-water coast masks for G2, and passing true `c_mean` elevation into `lv30` coast mask — never leak GT drainage or zero-mean sea floods!):** `--g2-onpolicy-ckpt` + `--g2-guide-ckpt` + `--g2-steps 8 --g2-guide 1.25` (baked multi-step G2 teacher with `channels_last` + `torch.compile(dynamic=True)`, or 1/2-step student, for 30 m), `--lv30-onpolicy-ckpt` + `--lv30-onpolicy-meta` (`--onpolicy-prob 0.35`, 7.5 m), and BOTH `--lv75-onpolicy-ckpt` + `--lv75-onpolicy-meta` (`--lv75-onpolicy-prob 0.30` on `2 m`) AND `--pass1-ckpt live` (`--pass1-prob 0.55` on `0.5 m`) for Walkable Detail.
   - **1-Step vs Multi-Step & Coarse Baking Rule (Owner Directive):**
     - **Fine real-time streaming stages (`30 m Terrain`, `7.5 m Terrain`, `Walkable Detail 2 m / 1 m / 0.5 m`):** **STRICTLY 1-STEP (`--student-steps 1`, `level_export.py --steps 1`)** for real-time in-game frame-time streaming. Never ship 2-step on fine real-time stages.
     - **Coarse macro stages (`World Builder 1 km`, `Mid-Scale 240 m`):** **Sharpen top-down via Phase B adversarial sharpening (`g1_distill.py`, `g2_distill.py` — 2-step R3GAN + 3-scale Stride-1 Pixel DemGrad + `L4` crest sharpness + `<2°` flat quietness, with `240 m` wired directly to verified sharp `1 km`)** so steep canyon rims and incised mesas break pure-MSE clay blur before feeding downstream `30 m -> 7.5 m -> Walkable`! Export via `stage_g/g1_export.py` & `stage_g/g2_export.py` (100% ANE Core ML + dynamic ONNX).
3. **Distilled Pro Critic Gate:**
   - Both standalone per-biome exams AND full end-to-end 5-stage chained cascades (`World Builder → Mid-Scale → 30 m → 7.5 m → 2 m → 0.5 m`) must earn a **Google Gemini Pro (`Model="pro"`) PASS** before export.
4. **Production Export & Final Untouched Test:**
   - Export all 5 verified models via `stage_g/g1_export.py`, `stage_g/g2_export.py`, and `stage_f/level_export.py` to:
     - **Compiled Core ML (`.mlmodelc`)** verified at **100% Apple Neural Engine (`0` off-ANE ops)** and finite FP16 real-Earth parity (`rel_rms < 0.05`) on both Step 1 and chained Step 2
     - **Dynamic-batch ONNX (`.onnx`)** verified numerically against PyTorch at **`B=1` & `B=4` (`256×256`)** (and `B=3` at `128×128` on Stage G; `rel_rms < 1e-3`)
     - Runtime `level.json` preserving all `amount_mean*` keys and enforcing `blur_c1 = blur_c2 = 0.0` (zero-oracle parity)
   - Run the **ONCE-ONLY untouched `test` splits** for World Builder (`exam960.py --split test --hydro-1000km`) and Mid-Scale (`exam240.py --split test`).
   - Render final 5-stage showcase + blind A/B sheets (keys strictly in separate `*_key.txt` files).

---

## 8. Versioning, Clean-Restart vs Resume & Cloud Operations Rules

- **Clean Restart vs Resume:**
  - **Only start from Step 0** when changing incompatible architecture/band/target definitions and a 1:1 visual audit proves existing teacher weights cannot be reused. Never discard strong trained teachers unnecessarily.
  - **`--resume` is allowed** for compatible continuations, precision/speed upgrades, and distillation from verified strong teachers.
- **Concurrency & Reserve:** Maximum **4 concurrent Colab GPUs** (`2× Blackwell G4 96 GB` + `2× A100-80GB`). Hard safety reserve: **never drop below `100.0` compute units** (owner-approved on 2026-11-29 from `300.0` so G1 `50k -> 100k` and full 5-stage distillation/audits complete).
- **Zero Orphans:** Always verify `colab sessions` shows only our named active sessions (zero unnamed `[?]` VMs) and `Active assignments: 0` when all work completes or stops.
- **No Heavy Local Compute:** Never run training, distillation, or large inference on the user's Mac.
- **12-Hour Colab VM Cap — Proactive 10-Hour Rotation:**
  - Always set `--minutes` below Colab's cap (`240–300` min) so trainers self-save and sync cleanly.
  - Around **~10 hours VM age**, confirm the latest `ckpt.pt` timestamp/size on `gdrive:`, cleanly stop the old session, spin up a fresh session, and `--resume` with zero lost steps.
- **Always Use `colab exec -s <session> --timeout 30 <<'EOF' ... EOF` (stdin)** — never `-c` or positional command arguments.

---

## 9. Known Traps ("Never Repeat These Again")

| Trap We Already Paid For | Symptom | Permanent Fix Locked Here |
|---|---|---|
| `bare_earth_c30=True` + `BAND=5` on 7.5 m & cheated `_bare_c30_win` in `sit_exam` | Shrank cliff scale 3.6× (`2.06 m` vs `7.43 m`), gutted Grand Canyon (`1.77 m` vs `3.25 m`, `lap=0.487`, `KID=0.164`) while faking `24/24` on oracle inputs | Never replace real 30 m Copernicus with oracle `avg_4x4(LiDAR)` in 7.5 m training or exams; always judge on real inputs at 1:1 native zoom |
| Oversized `BAND=24` (`180 m`) & unpadded `res - gauss(res, 24)` without flat control | Mild flat-ground noise on plains (`1.2–1.3×`) | Keep strong `BAND=20/24` teachers for full cliff amplitude; calm flats in Phase B distillation with PatchGAN/DemGrad & verify flats at 1:1 zoom |
| `blur_s` oracle conditioning in Stage F | 2-pass cascade collapsed (`69%` canyon / `147%` glacial) | Zero oracle inputs (`blur_plane = 0`, `scale_eff` removed) + two-sided coarse degradation |
| Unsigned `|lap|` / `|grad|` (`struct_w > 0`) on Stage F teachers | Hallucinated grain on dead-flat ground | Pure Tweedie MSE (`--struct-w 0.0`) on Stage F teachers; sharpness matching only in Phase B distillation |
| Pure FP32 (`NO --amp`) + CPU RNG + GPU `.any()/.sum()` syncs | A100 crawled at `88–90 img/s` (2× slower, 2× cost) | Static-shape Split-FP32 (`--amp`), GPU RNG, CPU `nonzero()` indices, strict FP32 exams (`amp=False`) |
| Heavy `up4_np + np.interp` inside CPU DataLoader workers | GPU dropped to `2%` util (`42.8 img/s`), 8 workers pegged CPU | 128-bin 1D strata LUT evaluated on GPU (`max_err < 0.001`) + `torch.set_num_threads(1)` |
| Untapered `ocean_w=0.40` across `sigma < 2.5` | Loss exploded 8× (`0.27 → 2.40`), drowned EDM denoiser | Taper below `sigma < 0.50`, normalize over `bs`, EDM-parity `w_edm/exp(uw)<=250`, `ocean_w = 0.025` |
| Weak `/sc_norm` ocean guard & overly tight `lap < 4.5` flat mask | `36.6 m` Norway ocean ripples; `2.48×` Andes coast benches excluded from flat guard | EDM-parity ocean guard (`w_edm/exp(uw)<=250`, `<0.50`, `sea>0.55`, `ocean_w=0.025`); mask 1 km flats to `< 2°` & `lap < 15.0` (`<0.08`) |
| Unmasked trench/cliff `sc_eff` bleed & `S_FLOOR=1.0 m` in G1 | `2.48×` Andes coast pimples, `36.6 m` Norway ocean ripples, `40–44%` soft Amazon/Mississippi floodplains | Coarse-`c7` `sea_c`-separated land/sea `sc_eff` in `g1_geometry.py` + `S_FLOOR=0.35 m` + floodplain-inclusive `fit_scale_g1` (`hs>0.5 & rr>0.45`) |
| Missing `boxes`/`half_km` in `lv30_inputs.py` & `("lon","lat")` in `lv_walk_train.py` | Held-out & Alaska/non-commercial windows leaked into shards | Fixed loaders + double hygiene check at pack & load + startup log verification |
| Stochastic `--pass1-ckpt` upstream rollouts inside supervised pixel-MSE `lv_walk_train.py` | 2–6 m ridge phase-shift exploded steep alpine cascade (`casc_glacial lap1 1.68 -> 1.90x`) & blurred karst (`0.907 -> 0.857`) | NEVER chain stochastic upstream models into pixel-aligned MSE teachers; run ALL upstream on-policy chaining strictly in unpaired Phase B DMD2 distillation (with shift-invariant symmetric `deficit_mult=1.0` sharpness loss on `is_syn` rows only) |
| Uncentered `cop0` in `exam_walk.py` | Train/eval DC-offset mismatch on Walkable exams | Exact `up4_c - up4_c.mean(...)` parity in both train and exam |
| `c960_blur` typo & GT drainage leak in `g2_distill.py` | Crash + train/eval drainage mismatch in G1→G2 sync | Fixed `"c960_b"` key + recompute D8 `dr_c` on G1-synthesized heights |
| Undershooting at batch 32 × 60k (`1.92M` tiles) | Only 30% of 200k@32 parity; undertrained teachers | Always effective batch 64 × 100,000 steps (`6.4M` tiles) + 2-minute speed gate |
| Blindfolding `G2 v3` (mirror-padding `16×16` crops, `keep_dr=0`, zeroing `cv[:, 2:]`, or feeding blurry `cop240_global.tif` / `< 2 km` sub-Nyquist mesas) | Destroyed flat table mountains, Dolomites ramps & glacial floors (`1.64×` glacial bloat, `0.50×` pillar collapse) before `30 m` even ran | Always feed `G2 v3` full `80×80` (`76.8 km`) sharp `960 m` worlds with macro features `>= 2–3 km`, real D8 `log_area960` (`keep_dr=1.0`), real 19-family one-hot (`family_keep=True`), `source_is_lidar=0.0, source_told=True`, `steps=16, guide=1.25` (with `ema-step020000.pt`) |
| Hardcoding `I30.BAND_CELLS=7.0` in `stage_f/onpolicy.py:synthesize_lv30_c30_gpu` | Silent conditioning mismatch against `BAND=20` `lv30` checkpoints during Stage 4 (`7.5 m`) | Always read `hp_cells`, `band_cells`, and `s_floor` from `lv30_meta` (never hardcode) |
| Stage 1 neural G1 (`42M`) Voronoi/Azgaar oatmeal artifacts | Corrupted macro drainage and coastlines upstream of `G2 v3` | Dropped neural G1; replaced by deterministic physics-sim `stage_g/world_builder.py` (Braun-Willett implicit stream-power erosion + stratified caprock + glacial U-valleys + real-Earth DEM import) emitting exact `G2 v3` conditioning |
| High-frequency strata `period=44 m` + `2.3×` harmonic on `60 m` physics grid (`stage_f/hybrid_hydro.py`) | Nyquist checkerboard cross-hatch on `>35°` canyon walls (`dz = 42 m/px ≈ 1 period`) | Clamp `eff_period >= dx_m * 1.8`, single fundamental cosine harmonic, + mild `sigma=0.55` pre-filter on `res_60_cal` before `2×` cubic B-spline upsampling; let neural `30 m` UNet synthesize crisp fine strata |
| `HYG.BANNED_RE` (`arc[a-z0-9]*` for ArcticDEM) matching `_arches_` in Moab shard names | Silently dropped all `n39w110` Moab windows (`held_skipped: 165`) | Avoid `arc*` tokens in clean CONUS tile names (`moab_ut_island_in_the_sky`) and always verify `HYG.is_clean_name` on all manifest region strings |

---

## 10. Mandatory End-to-End Stage Input Contracts (Never Violate)

Every stage in the 5-stage stack expects exact conditioning matching its training distribution. Violating any input below degrades downstream terrain even if the weights are strong:

1. **Stage 1 (`stage_g/world_builder.py`, `960 m`) → Stage 2 (`G2 v3`, `240 m`):**
   - Full `80×80` (`76.8 km`) `960 m` grid (`PAD_MARGIN=8` coarse cells around the `64×64` `61.4 km` tile — **never** mirror-pad tiny `16×16` crops).
   - Sharp `960 m` macro relief (`>= 2–3 km` wide mesas/valleys/fjords; never double-blurred `cop240_global.tif` proxies), real Priority-Flood D8 `log_area960` (`keep_dr=1.0`), real 19-family one-hot (`family_keep=True`), `sea_mask`, `lake_mask` (deep closed basins `> 15 m` only, never canyon floors), `source_is_lidar=0.0, source_told=True`, `steps=16, guide=1.25` (`ema-0.10.pt` + `ema-step020000.pt`).
2. **Stage 2 (`G2 v3`, `240 m`) → Stage 3 (`lv30`, `30 m`, 1-step):**
   - `64×64` (`15.36 km`) `240 m` patch centered on the `7.68 km` (`256×256 @ 30 m`) target tile, **freshly recomputed** D8 `log10(area240_m2)` on the synthesized `240 m` surface, real 19-family one-hot, `is_lidar=1.0`, `hp_cells=8.0`, `band_cells=20.0`, `s_floor=0.2` (always read from `meta.json`), zero climate (`with_climate=0`).
3. **Stage 3 (`lv30`, `30 m`, 1-step) → Stage 4 (`lv75`, `7.5 m`, 1-step):**
   - `96×96` (`2.88 km`) `30 m` patch (`16`-cell halo around `64×64` = `1.92 km` target tile), `hp_cells`/`band_cells`/`s_floor` read dynamically from `lv75` `meta.json` (`BAND=24` for `lv75-v2-karst`), bare-earth truth (`--no-bare-earth-c30`), `guide=1.35` (`ema-step20000-0.05.pt`).
4. **Stage 4 (`lv75`, `7.5 m`, 1-step) → Stage 5 (`lv_walk`, `2 m / 1 m / 0.5 m`, 1-step):**
   - Real `7.5 m` output (`c_in`) centered with exact `up4_c - up4_c.mean(...)` DC centering, `pass1-ckpt live` two-pass cascade alignment (`7.5 m -> 2 m -> 0.5 m`) with `cascade_pass2_amount=+0.50` in `level.json`, `hp_cells`/`band_cells`/`s_floor_slope` read dynamically from `meta.json`.
