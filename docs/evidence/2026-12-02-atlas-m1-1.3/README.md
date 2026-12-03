# Step 1.3, attempt 1: canonical tests of the cliff solver (2 December 2026)

Status: **stopped, not closed.** T0 passes. T1 fails for both failure rules as implemented here. T3 and T4 cannot be judged. T5 was not run. The owner interrupted the work while the last four runs were still going; they were stopped unfinished.

Nothing in this folder is terrain for the atlas. These are test runs of a solver on a published case.

## What still looks wrong, first

1. **The slope-threshold rule, as I wrote it from the paper, does not reproduce the paper.** In both 2,000 m wide runs (unturned and turned) the caprock is gone from the whole domain between 200 and 300 kyr. The paper's run 1-d has its cliff top at about 1,180, 1,380 and 1,600 m at 100, 200 and 300 kyr (read off its Figure 13B by eye). Mine: 1,105, 1,485, then the north boundary. The 1,000 m wide run at 10 m cells did not collapse (1,070, 1,325, 1,675 m), so the result depends on the width of the domain or on the noise of the starting surface. The cause is not diagnosed. Two guesses, neither tested: a chain of failures inside one step once a failure is deeper than 30 m; or canyon heads capturing the drainage of the clifftop, as in the control run.
2. **No finished run has one cliff per transect.** The share of transects with exactly one cliff is 0 to 4 % in every run with caprock. The slopes below the rim are cut into fins with steps of 50 degrees or more in the shale. The measure counts each of those as a cliff. The paper's own Figure 15 shows cross-slope relief of tens of metres on its plinth, so part of this may be the measure and not the solver. I wrote the measure before I had looked at the paper's figures, and I have not changed it.
3. **The undermining rule shows a comb.** In the turned run the cliff line is built of straight pieces along the grid axes with square notches (third panel of `attempt1_400kyr.jpg`). Its cliff top moved 875 m in 400 kyr and its lower slope is 11.6 degrees.
4. **The T0 surface is striped along the grid.** The river solver passes T0 by its numbers, but its hillshade (`t0.jpg`, left) shows ridges and valleys locked to the eight grid directions. T0 as written does not test for that.
5. **The criterion "lower slope near 34 degrees" is the field value, not the model's.** The paper's Figure 14 shows its model profiles at about 37 degrees and steeper. A faithful copy of the paper could fail T1 (c) as I wrote it.
6. Between 4 % and 43 % of attempted failures were cancelled because no cell could take the debris (deviation D8): 40,874 against 133,406 that happened in `ward_10`, 70,378 against 91,648 in `ward_w1000_10`. A rule I added is acting that often.
7. Four runs never finished: `um_10`, `ward_w1000_5`, `um_w1000_5`, `um_w1000_10`. So there is no unturned 10 m run of the undermining rule and no 5 m run of either rule.

## Criteria

Written in `build/atlas/run_log.md` at 21:27, before any run, and coded in `stage_f/atlas_canonical.py` (`judge`). In short: a cliff is a run of steps of 50 degrees or more along a transect with a drop of 20 m or more; T1 needs exactly one cliff on 90 % of transects, a median height of 25 m or more, a lower slope of 28.9 to 39.1 degrees, and no cliff in the control; T2 needs both volume budgets within 0.001; T3 and T4 need cliff height and lower slope to agree within 15 %, and T4 no comb.

## T0, the river solver `run_stream_power_uplift`: passes

192 x 192 cells of 100 m, U 1e-3 m/yr, K 2.6e-5, m 0.5, steps of 2,500 yr, no talus step. Steady after 26 Myr. Ratio `S K A^m / U`: median 1.000, every interior cell within 5 %. Stored volume over a further 1 Myr at steady state: change 0 of 3.61e11 m3 uplifted. Numbers in `t0.json`.

## T1 to T4, runs that finished (400 kyr each, steps of one year)

| Run | Rule | Cells (m) | Width (m) | Turned (deg) | Cliff top at 100, 200, 300 kyr (m) | At 400 kyr (m) | One cliff (% of transects) | Two or more (%) | Largest cliff, median (m) | Lower slope (deg) | Failures | Cancelled | Rock budget | Volume budget |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| control_10 | caprock given the shale class | 10 | 2000 | 0 | 1445, 2355, 2355 | 2355 | 100 | 0 | 499 | 0.0 | 0 | 0 | 9.9e-09 | 1.0e-08 |
| ward_10 | slope threshold | 10 | 2000 | 0 | 1105, 1485, 2355 | 2355 | 4 | 96 | 488 | 0.0 | 133,406 | 40,874 | 5.8e-09 | 7.9e-09 |
| ward_turned_10 | slope threshold | 10 | 2000 | 29.7 | 1005, 1365, 2355 | 2365 | 2 | 98 | 495 | 0.0 | 135,255 | 5,605 | 6.6e-09 | 8.6e-09 |
| ward_w1000_10 | slope threshold | 10 | 1000 | 0 | 1070, 1325, 1675 | 2105 | 0 | 100 | 254 | 1.7 | 91,648 | 70,378 | 1.9e-09 | 3.6e-09 |
| ward_w1000_20 | slope threshold | 20 | 1000 | 0 | 1140, 1490, 1870 | 2220 | 0 | 100 | 228 | 17.1 | 17,513 | 1,651 | 1.2e-10 | 5.2e-10 |
| um_turned_10 | undermining | 10 | 2000 | 29.7 | 975, 1245, 1525 | 1875 | 0 | 100 | 147 | 11.6 | 24,008 | 0 | 4.6e-09 | 7.1e-09 |
| um_w1000_20 | undermining | 20 | 1000 | 0 | 1170, 1510, 1880 | 2310 | 2 | 98 | 275 | 28.4 | 3,450 | 0 | 2.9e-10 | 5.5e-10 |

2355 m is the fixed northern boundary: a cliff top there means the escarpment has left the domain. In the control run and in `ward_10` the "cliff" of about 490 m at 400 kyr is the step up to those held cells, not a landform. The control's 100 % is that same step, so T1 (e) fails as measured, although the control behaves as the paper's control does (the paper's Figure 12A shows its control cut through to the back of the domain at 100 kyr).

| Test | Slope-threshold rule | Undermining rule |
|---|---|---|
| T1 single cliff | fails: (a) 4 % against 90 %; escarpment gone by 300 kyr | not judged on the unturned run (unfinished); turned run 0 % |
| T2 mass | passes on every finished run (both budgets under 1e-7) | passes on every finished run |
| T3 resolution | not judged: no 5 m run; 10 and 20 m runs both fail T1 (a) | not judged |
| T4 direction | not judged: both runs have lost the escarpment | not judged; comb visible in the turned run |
| T5 staircase | not run (T0 to T4 must pass first) | not run |

## Files

- `attempt1_400kyr.jpg`: four terrains at 400 kyr, hillshade above the transect profiles.
- `code_check_100kyr_20m.jpg`: both rules at 20 m cells after 100 kyr, from the code check before the full runs. It shows the escarpment while it still exists.
- `t0.jpg`, `t0.json`: T0.
- `*.json`: measures and volume ledger of each finished run.
- Solver `physics/cliff_retreat.py` (commit `6eb08dd` is the code that ran), tests `stage_f/atlas_canonical.py` (`51facfc`), choices the paper does not fix: `docs/atlas_deviations.md`, D5 to D15.

## What the paper says of itself

"Our parameter values are chosen to produce the desired behavior and have no direct physical meaning." The appendix gives the rules in words, without formulas for the debris weights or the suspension law. The authors' code was not read (no downloads; no copied code). So even a run that matched the paper would validate a tuned rule set, not measured physics.
