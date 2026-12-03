# Step 1.3 of the rewritten contract: offline branch closed, budgets frozen

3 Dec 2026. Nothing here is a judgment of ground; these are deletions and clock readings.

## Deleted

- `physics/cliff_retreat.py` (the explicit cliff solver of attempt 1; record in `docs/evidence/2026-12-02-atlas-m1-1.3/`).
- The cliff runs of `stage_f/atlas_canonical.py`. Its river test T0 stays and was run again after the deletion: median ratio 1.000, every interior cell within 5 %.
- `physics/native/yomi_cliff_bench.h` with its entry point in `yomi_physics.cpp`, its declaration, its Python binding and its self-test. Nothing on a production path called it.

## Lint ledger after the deletions

1,189 shaping calls, 915 untagged. On the 2A path: 15 files, 132 untagged calls or effect nodes (`stage_f/yomi_prime_atlas.py` 16, `stage_f/pure_renderer.py` 13, `volumetric/caves/render_blender.py` 48, `stage_f/infinite_streamer.py` 29, `physics/native/yomi_common.h` 24, `stage_f/unified_world.py` 2). They have to be zero at gate G1.

## Timing (`python stage_f/atlas_timing.py budgets`, 6 threads)

World build: 2.85 s from the first import to a world that answers; whole world at 240 m read in 5.22 s. Second run: 2.24 s and 4.26 s.

| Cell (m) | 2A path: cold median (s) | cold max (s) | warm median (s) | warm max (s) | Default path: cold median (s) | warm median (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 30 | 0.849 | 1.114 | 0.176 | 0.34 | 0.849 | 0.173 |
| 7.5 | 1.118 | 1.497 | 0.135 | 0.448 | 1.131 | 0.137 |
| 1.875 | 1.324 | 1.792 | 0.102 | 0.338 | 1.332 | 0.103 |
| 0.46875 | 1.523 | 2.04 | 0.102 | 0.306 | 1.542 | 0.104 |

Files: `timing_run1.json` (frozen), `timing_run2.json` (repeat).

## Order test (`python stage_f/atlas_timing.py order`)

One 256 x 256 block at the 2A pin per level, on the 2A path: drawn from empty caches; drawn after its eight neighbours; and cut from the middle of one 3 x 3 request.

| Cell (m) | First against after neighbours (m) | First against inside a 3 x 3 request (m) | Relief of the block (m) |
|---:|---:|---:|---:|
| 30 | 0 | 0 | 1154.5 |
| 7.5 | 0 | 0 | 630.5 |
| 1.875 | 0 | 0 | 303.4 |
| 0.46875 | 0 | 0 | 136.4 |

The differences are exactly zero at the pin. One place was tested.

## What this does not show

- Block times on other machines, or the frame rate of anything.
- That the first block after start is fast: it includes loading the models (the cold maxima).
