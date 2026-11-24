# yomi-terrain

The learnt terrain stack: one-step models trained on real survey lidar that draw land from a coarse plan down to 0.5 m,
with their training, exams and runtime. Spun out of Pilgrim on 23 Nov 2026 so it can ship on its own: in Pilgrim, and
as engine plugins.

| Level | Draws | Where it stands |
|---|---|---|
| G1, plan refiner | a rough map (a sketch, blockout, Azgaar map, noise, or Earth's own) into each 1.92 km cell's mean and spread | planned: `docs/stage-g.md` |
| G2, 240 m | the plan into 240 m relief, its amplitude from the plan's spread | planned: `docs/stage-g.md` |
| `lv30-v2` | 240 m into 30 m | trained; in Pilgrim (`runtime/tdrt`, `runtime/tdrt/tools/train`) |
| `lv75-v2` | 30 m into 7.5 m | trained; in Pilgrim |
| `lv-walk-v2` | 7.5 m into 1.875 m, and again into 0.47 m | trained; in Pilgrim |

The three trained levels run one step on the Apple Neural Engine (about 20 ms a 256-cell tile) and export to ONNX with
the same output (an NVIDIA L4 runs the 7.5 m level in 20 ms a tile).
