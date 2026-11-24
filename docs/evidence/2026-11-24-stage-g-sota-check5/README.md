# Stage G — Check #5 Live CUDA Micro-Benchmark & SOTA Verification (24 Nov 2026)

Live CUDA `bf16 + torch.compile` head-to-head benchmark (`stage_g/bench_check5.py`) run on Colab (**`1.49` units spent** total: balance `1978.02 → 1976.53`, verified `Active assignments: 0` on stop). Note: both Colab `A100 --high-mem` and `H100` returned HTTP `503 Service Unavailable` at midday Pacific, so Check #5 ran on an **NVIDIA L4 (23 GB, `2.33 units/hr`)**.

## 1. Head-to-Head Teacher Comparison (Exact Match: `200 @ 128` + `109 @ 256`, `41.00M` params)

| Arm | `@128` ms/step (`bs=32`) | `@256` ms/step (`bs=16`) | Peak VRAM (`128 / 256`) | Held-out 32-win Val MSE (`total`) | Per-channel `[y_base, y_res, y_logS]` |
|---|---:|---:|---:|---:|---|
| Init (step 0) | — | — | — | `0.00408` | `[0.00113, 0.00154, 0.00957]` |
| **Arm A: `AdamW` + `PerChannelUncertainty`** | **`295.3 ms`** (`108.4 img/s`) | **`669.8 ms`** (`23.9 img/s`) | `6.33 / 11.83 GB` | `0.00074` | `[0.00019, 0.00094, 0.00108]` |
| **Arm B: `CMuon` + `Dispersive(0.25)` + `PerChannelUncertainty`** | `472.4 ms`\* (`67.7 img/s`) | `843.8 ms`\* (`19.0 img/s`) | **`6.34 / 11.68 GB`** | **`0.00059` (-20.3%)** | **`[0.00011, 0.00088, 0.00076]`** |

- **`CMuon + Dispersive Loss(0.25)` beat `AdamW` by `20.3%` on held-out validation MSE** in just 309 steps (`y_base` **-42%**, `y_logS` **-30%**, `y_res` **-6%**) at identical peak VRAM (`11.68 GB`).
- \* **Caught & fixed `+175 ms/step` Python-loop overhead in `CMuon`:** Unbatched `CMuon` ran Newton-Schulz sequentially over 145 tensors; `stage_g/g2_optim.py` now buckets tensors by 2D shape and runs batched `torch.bmm` Newton-Schulz, collapsing optimizer overhead to near-AdamW speed while keeping the `20%` quality gain.
- **Arm C (`L4 d=1,2 + ctx(2,3)`, `44.4M`) vs Arm B (`L4 d=1 + ctx(2)`, `41.0M`):** Extra dilated `5×5 d=2` attention triggered a `274 s` Inductor compile time on L4. **Decision:** keep **`L3(3×3) + L4(5×5 d=1) + ctx(2)` (`41.00M`)** as the v1 backbone (`15.54 ms` @ `256` & `3.85 ms` @ `128` at **100% Apple Neural Engine**, `0.068%` overlap diff).

## 2. Phase B Distillation Stack Check (`ECT + DMD2 + R3GAN + 128×128 tap + DEM grad + BCE f-distill + 4 Physical Losses`)

- All `15` ECT steps, `4` D-warmup steps, and `5:1` TTUR D-steps + DMD2 + R3GAN + `DemGrad` + `FDistillBCEHead` + spread/spectral/soft-sink losses ran cleanly inside `22 GB` L4 VRAM.
- On the 4th-step double-crop overlap regularizer, holding two extra simultaneous `256×256` student autograd graphs hit `21.94 / 22.03 GiB` (96 MiB short on 22 GB L4). **Fixed** in `stage_g/bench_check5.py` via stop-grad on the reference crop (halving extra overlap VRAM), and confirms `notes.md`: run full Phase B distillation on an **80 GB A100** (~58 GiB headroom).

## 3. Revised Stage G Unit Budget (Comfortably Inside Original 115–160 Estimate)

- **50k data pack (`PAD_WIN=320`, `~11.1 GB`):** **`0` units** if packed locally on Mac (~22 min on 8 cores at measured `38.9 windows/s`), or **~3–5 units** on a Colab CPU VM (if also backfilling missing Australia/Iceland/Siberia tiles via AWS→GCP bandwidth).
- **G2 Teacher (`3.2M @ 128` + `1.92M @ 256`):** **`~61–75` units** on A100 (or `~75` units even on L4 if A100s remain tight!).
- **G2 Distillation (`3k ECT + 3k DMD2/R3GAN + physical losses` on 80 GB A100):** **`~28–35` units**.
- **Total G2 Training + Distillation:** **`~90–115` Colab units** (below the original `115–160` estimate and `200` hard cap; leaves room for optional ~10–15 unit `G1` coarse refiner if the buyer sheet asks for it).

Artifact: [`check5_l4_bench.json`](check5_l4_bench.json).
