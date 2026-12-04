# Working in yomi-terrain

The learnt terrain stack, spun out of Pilgrim (`~/Code/Pilgrim`) on 23 Nov 2026 to ship on its own: in Pilgrim, and as
engine plugins. The owner's newest message outranks every note here.

- **Write updates in plain English, easy to scan.** Keep chat updates short, clear, and free of internal jargon (skip raw CLI flags, script/file dumps, loss variable names, and cryptic metric abbreviations). Say plainly what's running, how far along it is, what the terrain actually looks like, and what happens next.
- **Follow the training recipe.** Every teacher run, pre-flight audit, distillation, and export must follow
  [`docs/training_recipe.md`](docs/training_recipe.md) verbatim — never improvise batch sizes, step budgets, geometry
  constants, precision flags, or launch commands. If an exam + independent Gemini Pro Critic audit proves a change is
  needed, update `docs/training_recipe.md` in the same commit as the code change.
- **Best terrain quality, period.** Never discard or retrain strong existing teachers from scratch unless a 1:1 native-resolution visual comparison against real Earth LiDAR proves the teacher weights themselves are broken. Always build on the strongest available teacher checkpoints. No copied non-commercial code repositories (a paper's method may be written anew; no Terrain Diffusion code or weights).
- **Judged by 1:1 eye and honest exams.** Every model is judged on large 1:1 native-resolution close-ups vs. real Earth LiDAR (at most 4 terrains per image — never downscaled 16-row postage stamps) and honest held-out exams fed real inputs (never oracle-downsampled shortcuts). A training loss or summary score decides nothing.
- **Always show progress photos inline in chat as `.jpg` under 2 MB.** Whenever visual renders, comparisons, or plates are produced, convert them to `.jpg` strictly `< 2 MB` in the conversation artifact directory and display them inline in chat so the owner immediately sees real visual progress (never leave renders hidden on disk or embed oversized `.png` files).
- **One path per job.** A replacement deletes what it replaces; a switch lives only until its change is judged; no dead
  code; scratch in `build/` (ignored).
- **Cloud.** Colab through the `colab` CLI (follow `docs/training_recipe.md` Section 8: max 4 concurrent GPUs unless
  the owner explicitly approves a 5th, strict `>= 300.0` compute-unit floor, proactive 10h VM rotation, zero orphans).
- **Commits** by file, your own work only, with the session's attribution lines; push after each batch.
