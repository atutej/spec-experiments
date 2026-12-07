# Reproducing Marin's eval policy against a speculator

One command runs the policy's evaluations (marin-2026-11-30: `configs/mini_2026_11_30/chat.yaml` and `agent.yaml`) against Dr. Doom served with a drafter,
through Marin's own evaluation code, and records the drafter's acceptance length per evaluation.

```bash
# from a Horizon login node, in a fresh clone
export DAYTONA_API_KEY=...     # agent suite only
bash pipelines/speculator_training/tools/policy_eval_generate/run_policy_eval.sh \
    --arm mydrafter=<drafter dir or Hugging Face id> --suite chat --items mini            # 16 chat evaluations, mini items
bash .../run_policy_eval.sh --arm mydrafter=<...> --suite agent --image-build snapshot     # DS-1000, Terminal-Bench 2.1, TBLite, SWE-bench ...
bash .../run_policy_eval.sh --help
```

It fetches everything it needs: `pins.env` names the Marin commit (cloned into `EVAL_HOME`; its venv, with Marin's `daytona` extra, is built by `setup_eval_env.sh` into `envs/policy_eval`), the target model and the model config
(`configs/dr-doom.yaml`); corpora are built by upstream's own `curated.py` steps; models come from Hugging Face. Results: `runs/policy_eval_<date>_<suite>_<items>/<arm>/eval/<evaluation>/summary.json`.

## What is and is not the policy
- Same: evaluations, protocols, prompts, request shape, seeds, reply caps, trials, task machines and agents (upstream's `task_driver --local`).
- Different, by design: judges are a local stub (judged evaluations are generated but **not scored**; only the acceptance length is measured); `--items full` is the mini README's
  description of the full policy (every item, the benchmark's own trials and reply budget), because the full policy's selection document is not in the repository.
- Different, infrastructure only: `--image-build snapshot` (Daytona snapshots in place of the declarative builds the policy asks for, which need a permitted account).
- Skipped: PDBThink (its data is on a Marin storage mirror that is not reachable from outside).

## What you must supply
- A Horizon allocation, the `vllm_fork` env (`setup/machines/horizon/slurm/build_vllm_fork_env.sbatch`), `git`, `uv`, network on the login node.
- `HF_TOKEN` in the environment if a corpus source is gated (GPQA Diamond); `DAYTONA_API_KEY` for the agent suite. Neither is read from a file or written anywhere.
- The drafter: a directory or a Hugging Face id that holds a DSpark checkpoint. A directory is used as given, so it must exist on the machine; an id is downloaded.
  Orig-24h is published (the id above). PB-TG-24h and Datakit-TG-24h are deliberately not published; they are reproduced by training. PB-TG-24h: follow `experiments/dspark_grug-layers6-taps5-grug-67b-a2b-datakit-sft-dr-doom_perfectblend-think_targetgen/NOTES.md` ("Order of the steps": prompts, regeneration, merge, training; its `horizon/` scripts are portable). Datakit-TG-24h: a four-stage recipe, every input made by scripts in the repo (stages are listed at the end of `experiments/..._datakit-sft-mix_targetgen-ext24h/settings.sh`: Datakit dataset, 800-part regeneration, the 281k run, then the extension run). The last three stages' folders are path-portable; the first (the Datakit-Orig folder's `data/` scripts) still hard-codes paths.

## What has been tested (2026-12-05)
- `setup_eval_env.sh` from nothing, in an empty folder: builds and imports (this found two bugs, both fixed: Horizon's default `nvc` cannot build `pycosat`, so `gcc` is forced; the `daytona` package was missing).
- A chat smoke (SimpleQA mini, PB-TG) and an agent smoke (DS-1000, 2 tasks, `--image-build snapshot`) through `run_policy_eval.sh` on `gpu-dev`: acceptance lengths 2.045 and 3.161.
- A corpus built from nothing through `prepare` (the DS-1000 agent corpus, downloaded from GitHub).
- One run from an empty `EVAL_HOME` all the way through, with no credentials: Marin cloned and the venv built, the 125 GB target and the Orig-24h drafter (public HF id `atutej/dspark_grug-layers6-taps5-grug-67b-a2b-datakit-sft-dr-doom_datakit-sft-mix_itw-20261108`, revision `06501b01`) downloaded, the SimpleQA corpus built, then the GPU job: acceptance length 1.908 on 2 items (`--limit 2`). Preparation took 4 minutes (`--prepare-only`, inside a job).
- The agent suite from the same empty `EVAL_HOME` (DS-1000, `--limit 2`, `--image-build snapshot`, Orig-24h by HF id, `DAYTONA_API_KEY` from the environment): corpus built in a job (22 min, from GitHub), then the GPU run: acceptance length 3.183.
- Left as is, by decision (2026-12-05): the other experiment folders in this repo still hard-code `/scratch/<user>` paths. Made portable: this tool, the PB-TG experiment, the Datakit builders and env, and the Datakit-TG-24h scripts (whose data inputs are copies of an earlier Vista run).
