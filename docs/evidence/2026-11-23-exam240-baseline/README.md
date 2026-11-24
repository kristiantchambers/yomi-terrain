# Stage G — `exam240` Held-Out Suite: Baselines & `fork240` Reference (23–24 Nov 2026)

Held-out 240 m evaluation suite built before any `G2` model exists ([`stage_g/exam240.py`](../../../stage_g/exam240.py)).

## Held-Out Fixture (`build/exam240_fixture.npz`, `25.1 MB`)

- **24 contiguous-block windows** (`256×256` at `240 m` = `61.44 km`, with `448×448` padded context, strictly inside `stage_g.geometry.HELD_BLOCKS`):
  - **18 `<= 60°` windows** across 6 macro-blocks: Colorado Plateau (4), Alps/Dolomites (3), Himalaya/Tibet (3), Guilin Karst (3), Sahara Tassili (2), Andes Coast (3).
  - **6 `> 60°` windows** across 2 macro-blocks: Norway Fjords (3), Alaska Brooks/Yukon/Tanana (3).
  - **4 bare-earth USGS 3DEP 1/3" (~10 m) lidar windows** on the Colorado Plateau brought to the exact local LAEA 240 m grid (after applying each GeoTIFF's `0.25` int16 scale): `co_grand_canyon` (`diff_rms = 17.1 m` vs `cop240`), `co_zion` (`11.8 m`), `co_marble_canyon` (`8.4 m`), `co_san_francisco` (`2.9 m`).
- **Additional probes:**
  - Alps `384×384` overlap seam & draw-order invariance probe (`STRIDE=128`, `272×272` interior).
  - Spread dial monotonicity probe (`S_in` in `{5, 20, 60, 150, 300, 600} m` on a smooth synthetic blockout).
  - 4 buyer-style maps (`buyer_blockout`, `buyer_noise`, `buyer_azgaar`, `buyer_sketch`).
  - Downstream `lv30-v2-karst` chain probe across 6 non-coastal crops (`co_grand_canyon`, `alps_bernese`, `him_everest`, `karst_guilin`, `sahara_tassili`, `andes_cordillera`).

---

## Results Summary (`<= 60°`, `> 60°`, and Bare-Earth Lidar)

| Metric | `baseline_cubic` | `baseline_fbm` | `ref_fork240` (`<= 60°` only) |
|---|---|---|---|
| **`below_60` (`n=18`)** | | | |
| Hypsometry W1 med (m) | `12.18` | `6.09` | `20.82` |
| HP ratio med (`0.8..1.2` pass) | `0.4749` (`0/18`) | `1.0009` (`18/18`) | `1.1534` (`8/18`) |
| `band0` (0.48–1 km) ratio (`0.9..1.1` pass) | `0.1523` (`0/18`) | `1.1537` (`5/18`) | `1.5215` (`2/18`) |
| 1.92 km relief ratio (`0.8..1.2` %) | `0.6231` (`23.5%`) | `1.0167` (`41.0%`) | `1.2365` (`22.6%`) |
| Slope p50 / p90 (° vs truth `7.22 / 19.61`) | `4.43 / 9.16` | `8.43 / 19.43` | `8.93 / 20.17` |
| >15° / >30° (%) (vs truth `22.21 / 1.12`) | `1.19 / 0.00` | `20.46 / 1.52` | `23.12 / 2.59` |
| PSD slope `beta` (vs truth `-3.354`) | `-7.228` | `-3.164` | `-3.015` |
| Ridge/valley HP skew (vs truth `0.349`) | `0.170` | `0.106` | `0.288` |
| Structure coherence (vs truth `0.5479`) | `0.8211` | `0.4150` | `0.4571` |
| Soft-sink depth m (vs truth `0.01743`) | `0.00060` | `0.29113` | `0.20916` |
| Strict 8-nbr sinks (%) (vs truth `0.631`) | `0.086` | `2.573` | `2.859` |
| Flood pit >1 m (%) (vs truth `2.80`) | `6.88` | `18.50` | `15.29` |
| Drainage density (vs truth `0.1857`) | `0.1593` | `0.1976` | `0.2068` |
| 32×32 `amp_kid` / `struct_kid` | `27.451` / `39.295` | `0.1797` / `2.847` | `1.6484` / `4.766` |
| **`lidar_240` (`n=4`)** | | | |
| HP ratio med (`0.8..1.2` pass) | `0.4302` (`0/4`) | `0.9544` (`4/4`) | `1.1972` (`2/4`) |
| `band0` (0.48–1 km) ratio (`0.9..1.1` pass) | `0.1085` (`0/4`) | `0.8991` (`2/4`) | `1.6050` (`1/4`) |
| 1.92 km relief ratio (`0.8..1.2` %) | `0.6612` (`24.5%`) | `1.0093` (`37.8%`) | `1.4968` (`18.3%`) |
| Ridge/valley skew (vs truth `0.163`) | `0.056` | `-0.195` | `0.022` |
| Structure coherence (vs truth `0.4854`) | `0.8250` | `0.4180` | `0.4513` |
| Soft-sink depth m (vs truth `0.03983`) | `0.00046` | `0.18560` | `0.26155` |
| Strict sinks (%) (vs truth `0.945`) | `0.074` | `2.546` | `3.479` |
| `amp_kid` / `struct_kid` vs USGS lidar | `22.100` / `327.64` | `0.0036` / `2.087` | `2.4663` / `2.781` |
| **`coastal` (`n=4` / `n=1` for `fork240`)** | | | |
| HP ratio / `band0` ratio | `0.4947` / `0.1986` | `0.9504` / `1.2102` | `0.8952` / `1.3856` |
| **`above_60` (`n=6`)** | | | |
| HP ratio med (`0.8..1.2` pass) | `0.4723` (`0/6`) | `0.9918` (`6/6`) | — (trained `<= 60°` only) |
| `amp_kid` / `struct_kid` | `105.011` / `123.36` | `0.4347` / `12.714` | — |
| **Seam / Order (`384×384`)** | `ratio=0.8587`, `ord=0.0 m` | `ratio=0.8201`, `ord=0.0 m` | — (evaluated via `fork240_ref.py --sanity`) |
| **Spread Dial (`S_in` 5..600 m)** | flat (`0.37 m`, `slope=0.0`) | monotonic (`4.96..593.8 m`, `slope=0.999`) | — (`fork240` takes no `S_m` dial) |
| **Downstream `lv30-v2-karst` (`n=6`)** | `hp=0.0658×`, `KID=4411.87` | `hp=1.4733×`, `KID=12.868` | `hp=1.9200×`, `KID=19.435` |

### Key Takeaways for G2 Acceptance

1. **Why pure cubic fails:** `0.47×` 240 m HP causes downstream `lv30-v2-karst` to collapse to **`0.066×`** (`KID = 4411.9`).
2. **Why `fBm(spread)` is a clean amplitude baseline yet geomorphically hollow:** Because `fBm` uses `G2`'s exact detrended spread `S_m`, it hits `hp = 1.001` (`18/18`) and `lidar KID = 0.0036`, and tracks the spread dial with `log_slope = 0.999`. However, it lacks ridge/valley asymmetry (`skew = 0.106` vs `0.349`, `-0.195` on lidar) and creates noisy 8-neighbor sinks (`2.57%` vs `0.63%`).
3. **Why `fork240 + skeleton_head` leaves huge headroom:** `fork240` generates realistic dendritic ridges (`skew = 0.288` vs `0.349`), as visible in [`exam240_ref_sheet.jpg`](exam240_ref_sheet.jpg), **but** because TD conditions on coarse `mean - P5` / skeleton logits without our local detrended `S_m`, it over-etches flat plateaus (`co_grand_canyon` SW plateau, Sahara, Andes coast): `0.48–1 km` band = **`1.52×`** (`lidar 1.61×`), `1.92 km` relief = `1.24×`, `strict_sinks = 2.86%`, and downstream `lv30` overshoots to **`1.92×`**. `G2` aims to keep `fork240`'s ridge/valley asymmetry and drainage coherence while matching `fBm(spread)`'s local plateau stillness and clean scale calibration.

Artifacts: [`baseline_cubic.json`](baseline_cubic.json), [`baseline_fbm.json`](baseline_fbm.json), [`ref_fork240.json`](ref_fork240.json), [`exam240_ref_sheet.jpg`](exam240_ref_sheet.jpg).
