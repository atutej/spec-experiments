# matched_scaling

How should a fixed GPU budget for training a drafter be split between generating rollouts with the
target model and training on data? This folder holds the code and the small results of that study.

- **Target:** Dr. Doom (Grug-67B-A2B).
- **Drafter:** the layers6-taps5 DSpark recipe with Qwen3 layers (`draft_config.json`).
- **Sources:** PerfectBlend, Nemotron v2, Datakit (on-policy for the target) and datakit_small.
  Each source is a set of prompts with two completions per prompt: the original and the target
  model's rollout.
- **Grid per source:** 7 mixes × 5 budgets = 35 runs.
  - mixes = rollout token shares 0, 0.05, 0.1, 0.2, 0.35, 0.5 and 1
  - budgets C = 6, 12, 24, 48 and 96 GPU-hours
  - one run each, no seed repeats; every run uses 2 nodes (8 GPUs)
- **Result per run:** A, the SPEED-Bench acceptance length.

## Terms

| term | meaning |
|---|---|
| share *s* | fraction of a mix's tokens that are rollouts |
| C | the run's budget in GPU-h, spent on training plus generating the rollouts it uses |
| ct | training price, GPU-h per token (measured per mix) |
| cg | generation price, GPU-h per rollout token |
| D | tokens trained. `C = ct·D + cg·T_gen·min(D/M, 1)`: rollouts are generated once, and repeat passes cost training only (`tools/exact_budget.py`) |
| α | share of C spent on rollouts = `(gen + s·train) / (gen + train)` |
| epochs *e* | D / M, passes over the mix (M = tokens in the mix) |
| run / cell | one (source, share, C) training run; its folder is a "cell" |

## The pipeline, in order

All commands run from this folder. Python steps 1–5 use the speculators env
(`$PROJECT_ROOT/envs/speculators/bin/python -I`); steps 8–9 need only plain Python (step 9 needs
matplotlib, e.g. the policy_eval env).

| step | tool | what it does | writes |
|---|---|---|---|
| 1 | `tools/plan.py --source S` | fixed random scan order of the prompts; generation price cg | `DATA/S/order.npy`, `results/plan_S.json` |
| 2 | `tools/plan_shares.py --source S --shares ...` | picks each mix's rows with Algorithm 1 (`tools/algorithm1.py`) | `DATA/S/selection/share_s.npy`, `results/shares_S.json` |
| 3 | `tools/build_all.sbatch` (runs `tools/build_mix.py`) | writes each mix to disk in the trainer's layout, with its own draft vocabulary | `DATA/S/mixes/share_s/` |
| 4 | `tools/measure_ct_shares.py S` | training price per token of each mix, from finished runs' step times | `results/ct_share_S.json` |
| 5 | `tools/make_cell.py --source S --share s --C C` | sizes one run (steps, epochs) and writes its folder | `CELLS/S_sg<s>_C<C>_s0/` |
| 6 | `tools/submit_cell.sh <run folder>` (runs `tools/run_cell.sbatch`) | trains the run on 2 nodes; submit again to continue a run cut by its time limit | checkpoints in the run's `work/` |
| 7 | `tools/eval_cells.sh <batch> <run> ...` | one SPEED-Bench job over finished runs | `EVAL/<batch>/<run>/speed_bench_report.csv` |
| 8 | `tools/collect_results.py S` | one row per run: budget, measured cost, epochs, A | `results/<pb,nem,dk,dks>_cells.csv` |
| 9 | `tools/explore_plots.py [--refresh]` | the paper's plots A, C and D | `results/figures/explore/` |

Paths (`DATA`, `CELLS`, `EVAL`, logs) are defined in one place: `tools/paths.py`.

The order of the first runs matters. The training price of step 4 is measured from finished
runs, so each grid started with its C = 6 runs, sized with a provisional price, and then the
rest were sized with the measured one.

## Reproducing

- **The plots:** `tools/explore_plots.py` reads only `results/explore_runs.csv`, which holds
  one row of raw inputs per run. Tokens, epochs and α are computed in the script. `--refresh`
  rebuilds that file from the results tables and the runs' `cell.json`.
- **The results tables:** `tools/collect_results.py` rebuilds them from the run folders, the
  training logs and the SPEED-Bench reports. The list of runs per source is in
  `CELLS/<prefix>_wave*.txt`.
- **The runs:** `tools/make_cell.py` regenerates every trained run exactly.
  `results/sizing_prices.json` records the training price each run was sized with, including
  the provisional price of the first C = 6 runs.
  - The 26 single-pass datakit_small runs are copies of the Datakit runs; their `cell.json`
    says `copied_from`. Below one epoch, a random subset of a mix trains on the same data as
    the full mix, so these runs were not retrained.

## Sources (`inputs/S.json`)

Each source file gives:
- `paired`: the paired dataset
- `n`: the number of prompts
- `r_train_tok_per_gpuh`: the training rate used by the first design
- `g_rows_per_gpuh`: the measured generation rate

Two optional keys change how the mixes are built:
- `keep_rows`: use only the first N prompts of the scan order. datakit_small is Datakit with
  `keep_rows = 187,341` (13.8%), so its original-only data runs out at about 2.5 epochs at
  C = 96, like Nemotron's. Because Algorithm 1 scans in order, each datakit_small mix is
  exactly the first 187,341 rows of the Datakit mix with the same share.
- `clip_to_orig`: cut each rollout to its original's length. Used only by
  `nemotron_v2_clip`, which is on hold.

## Results (`results/`)

| file | what |
|---|---|
| `explore_runs.csv` | input of the plots: one row of raw inputs per run |
| `pb_cells.csv`, `nem_cells.csv`, `dk_cells.csv`, `dks_cells.csv` | one row per run (step 8) |
| `shares_S.json` | rows and token counts of each mix (step 2) |
| `plan_S.json` | the generation price `cg` (step 1). Its `mixes`/`cells` belong to the first design |
| `ct_share_S.json` | measured training prices (step 4) |
| `ct_per_mix.json` | PerfectBlend's training prices, measured on the first design's mixes |
| `sizing_prices.json` | the training price every trained run was sized with |
| `figures/explore/` | the plots (not in git) |

## Regen experiment (reuse vs regen)

Compares two ways of training for more than one epoch over a mix:
- **reuse:** every epoch uses the same rollout of each rollout prompt (as in the main grid); generation is paid once:
  `C = c_train·D + c_gen·T_gen·min(D/M, 1)`
- **regen:** epoch j uses a new rollout (sample j) of each rollout prompt; generation is paid every epoch: `C = c_train·D + c_gen·s·D`

Each source gets a smaller pool (`inputs/<source>_r10.json`, built with `tools/make_subset_source.py`) so that the largest budget
(C = 48) makes about 10 epochs. All 7 shares at C = 6, 12, 24, 36, 48; a regen run exists only where its reuse run repeats rollouts
(share > 0 and more than one epoch). 105 reuse + 62 regen runs.

1. `tools/plan_regen.py`: epochs per mix, and which prompts need new rollouts (`results/regen_<source>.json`, row lists per sample).
2. `tools/launch_regen_samples.py`: generates samples 2–10 with `matched_regen` (`--rows-file`), staggered.
3. `tools/build_mix.py --rollouts-from`: the mix of each sample; `tools/build_unrolled.py` (`build_unrolled.sbatch`): K epochs in a row
   as one dataset (`unrolled/reuse_share_s`, `unrolled/regen_share_s`; the trainer shuffles them).
4. `tools/make_cell.py --scheme reuse|regen`: the runs (`<source>_r10_sg<s>_C<C>_reuse|regen_s0`).
5. `tools/queue_runner.py <name> <run lists> --max-active N --eval-jobs N`: submits training (longest first, staggered start-ups),
   resumes jobs cut by their time limit, cancels jobs stuck without a step, and queues SPEED-Bench evals. Failed jobs are only reported.
6. `tools/collect_results.py <source>_r10`: `results/pb10_cells.csv`, `nem10_cells.csv`, `dk10_cells.csv` (column `scheme`).

## `archive/`

This is earlier work, kept for the record and no longer used by the pipeline above. See
`archive/README.md`.

## Drafter

Qwen3 layers instead of the recipe's Grug layers: the runs train with `--draft-layer-type qwen3`
and without `--grug-qk-mult`. Everything else is the recipe's:
- 6 layers, hidden size 2,560, FFN 7,936, 20 heads / 5 KV heads
- taps 2/7/12/17/22, block size 8, Markov rank 1024
- a 32,000-token draft vocabulary built per mix
- learning rate 3e-4, loss {"ce": 0.1, "tv": 0.9}

`draft_config.json` is the recipe's config with `rope_parameters.partial_rotary_factor` removed.
Only Grug layers use that setting, so removing it changes nothing for Qwen3 layers.
