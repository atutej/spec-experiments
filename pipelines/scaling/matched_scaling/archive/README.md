# archive

These files are earlier work, kept for the record. The current pipeline (`../README.md`) does not
use any of them, and they are not maintained. Their imports and paths may assume they still sit in
`tools/`.

## `first_design/`

The study first fixed the cost share α of each mix, instead of the rollout token share, and used
budgets 6–96 with a second wave at 34 and 68.

| file | what it was |
|---|---|
| `make_cell_alpha.py` | wrote a run for an α mix (replaced by `tools/make_cell.py`) |
| `make_grid.py`, `grid.py`, `grid.json`, `submit_grid.sh` | the waves of that grid and their submission |
| `measure_ct.py` | training price per α mix; wrote `results/ct_per_mix.json`, which PerfectBlend still uses |
| `build_mix.sbatch` | built one α mix (replaced by `tools/build_all.sbatch`) |
| `plot_al_alpha.py` | A against α scatter |
| `true_grid.json`, `pred_C96.csv` | that grid's sizing and its C = 96 predictions |

## `law_fits/`

Fits of a scaling law to the C ≤ 48 runs and its predictions for C = 96. We stopped using them.

| file | what it was |
|---|---|
| `fit_and_plot.py` | the law fit and its plots |
| `predict_C96.py` | predictions for the C = 96 runs before they finished |
| `bootstrap_and_loo.py` | bootstrap intervals and leave-one-budget-out checks |
| `compare_repeat_forms.py` | compared two forms of the repetition term |
| `*_alpha_star.csv`, `*pred_C96*.csv` | their outputs (the `superseded_*` files are not in git) |

## `runners/`

Unattended runners that drove the grids:
- They submitted runs in waves and resumed runs cut by their time limit.
- They also submitted SPEED-Bench jobs.
- Each is a copy of the previous one adapted to its source.

| file | what it was |
|---|---|
| `queue_runner_perfectblend.py`, `queue_runner_nemotron.py`, `queue_runner_datakit.py` | one per source |
| `eval_runner_dks.py` | evaluated the 9 new datakit_small runs one job at a time and resumed timed-out runs |
