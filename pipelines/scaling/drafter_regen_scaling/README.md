# drafter_regen_scaling

Scaling study of how much of a speculative-decoding drafter's training data the target should regenerate, as a function of compute.
**`WRITEUP.md` is the definition of the study** (design, cost model, scaling law, the 48-cell grid, analysis plan, open items); this file
only says what is in the folder.

- `WRITEUP.md`: the protocol, written as a paper. No results yet.
- `tools/paths.py`: every path, derived from `PROJECT_ROOT` (override by environment variable).
- `tools/build_mixes.py`: builds the mixes (shared prompts, nested regenerated share rho). Tested on 3,000 prompts. It does not yet build the
  prompt subsets (fractions 1, 1/4, 1/2) that the write-up's grid needs.
- Not written yet: the grid planner, the cell launcher, the fitting script.
- Data (not in git): `$PROJECT_ROOT/data/scaling/drafter_regen_scaling/`; runs: `$PROJECT_ROOT/runs/scaling/drafter_regen_scaling/`.
