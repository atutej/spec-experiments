# matched_scaling

Compute-matched scaling of the rollout cost share alpha (formulation in `docs/matched_scaling_icml.tex`). Sources: the paired sets of `../matched_regen/` (Datakit, PerfectBlend; Nemotron v2 once its run is paired).
Grid: budgets C in {6, 12, 24, 34, 48, 68, 96} GPU-hours (0.75 to 12 two-node hours; every training job uses two nodes; wave 1 = the octaves 6, 12, 24, 48, 96, wave 2 adds 34 and 68) and alpha in {0, 0.25, 0.5, 0.75, 1}, one cell per source, alpha and C.

```
inputs/<source>.json   paired dataset, N, training rate, measured generation row rate
tools/paths.py        the only place paths are defined
tools/algorithm1.py   Algorithm 1 (cost-share-matched mix); `python algorithm1.py` runs its self-test
tools/grid.json       the two waves (below); tools/grid.py lists the cells of each wave with their training GPU-hours
tools/plan.py         mixes, D and epochs of every cell -> results/plan_<source>.json and DATA/<source>/{order.npy, selection/alpha_*.npy}
results/              plans (small, text) and, later, acceptance lengths
```
Lengths are total row tokens (prompt included). The scan order is one fixed seeded permutation, so the selections are nested across alpha and every mix keeps the same row order (the trainer's held-out validation rows, the last 0.5% by position, are the same prompts everywhere).
The trainer shuffles the training rows with a fixed seed, so a cell that stops early trains on a random subset of its mix (rollout share equal to the mix's in expectation); cells of one mix are nested: a smaller budget sees the beginning of what a larger one sees.
Each mix gets its own draft vocabulary (built from the mix, reused by the three budgets of that mix). Next: `build_mix.py` (apply a selection to the paired dataset, write the trainer-layout store and vocabulary), cell generation, submission, evaluation.
Run Python tools with the speculators env (`$PROJECT_ROOT/envs/speculators/bin/python -I`).

## Waves
Wave 1: alpha in {0, 0.25, 0.5, 0.75, 1} x C in {6, 12, 24, 48, 96}, plus two extra seeds of one cell (alpha 0.5, C = 24) to measure seed noise (27 runs per source).
Wave 2, only after wave 1 shows where the optimum lies: alpha 0.125 and 0.375 at all seven budgets, and C = 34 and 68 at the five wave-1 alphas (24 runs per source).
Plan every cell with `plan.py --alphas 0 0.125 0.25 0.375 0.5 0.75 1 --budgets 6 12 24 34 48 68 96`; mixes are nested, so adding an alpha later changes none of the others.

## Drafter
Qwen3 layers, not Grug layers: train with `--draft-layer-type qwen3` and without `--grug-qk-mult` (the layers6-taps5 template passes `--draft-layer-type grug --grug-qk-mult 1.75`).
Everything else stays as in that recipe: 6 layers, hidden 2,560, FFN 7,936, 20 heads / 5 KV heads, taps 2/7/12/17/22, block size 8, Markov rank 1024 (vanilla head), 32,000-token draft vocabulary (per mix), LR 3e-4, loss {"ce": 0.1, "tv": 0.9}.
`draft_config.json` (this folder) is the template's config with `rope_parameters.partial_rotary_factor` removed. Only the Grug layer path uses that setting; with Qwen3 layers the rotary table is full-width either way (checked: cos dimension 128 = head_dim with and without it), so dropping it changes no behaviour and removes a misleading no-op. The target stays Grug (Dr. Doom).
