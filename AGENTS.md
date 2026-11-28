# Working in yomi-terrain

The learnt terrain stack, spun out of Pilgrim (`~/Code/Pilgrim`) on 23 Nov 2026 to ship on its own: in Pilgrim, and as
engine plugins. The owner's newest message outranks every note here.

- **Follow the training recipe.** Every teacher run, pre-flight audit, distillation, and export must follow
  [`docs/training_recipe.md`](docs/training_recipe.md) verbatim — never improvise batch sizes, step budgets, geometry
  constants, precision flags, or launch commands. If an exam + independent Gemini Pro Critic audit proves a change is
  needed, update `docs/training_recipe.md` in the same commit as the code change.
- **Clean to sell.** Train only on data whose licence allows commercial use, and record each source with its licence and
  credit in `docs/credits.md` (start it from Pilgrim's `docs/project/credits.md`). No copied non-commercial code: a
  paper's method may be written anew, its repository's code may not (EDM2, DMD2, IMM). No Terrain Diffusion code or
  weights.
- **Judged by exam and eye.** A model is adopted on its held-out exam and the owner's pick of its pictures; a training
  loss decides nothing.
- **One path per job.** A replacement deletes what it replaces; a switch lives only until its change is judged; no dead
  code; scratch in `build/` (ignored).
- **Cloud.** Colab through the `colab` CLI (follow `docs/training_recipe.md` Section 8: max 4 concurrent GPUs unless
  the owner explicitly approves a 5th, strict `>= 300.0` compute-unit floor, proactive 10h VM rotation, zero orphans).
- **Commits** by file, your own work only, with the session's attribution lines; push after each batch.
