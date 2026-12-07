# PerfectBlend-only TG drafter (Dr. Doom, /think header)

Decisions (2026-12-02): header /think; draft vocabulary is NEW, built from the regenerated text by the merge step (as BigMix-TG), NOT the Datakit maps; same recipe as the BigMix-TG run; 24 h effective on 2 nodes, regeneration charged only for rows used.
Status: regeneration throughput test (horizon/regen_test.sbatch) first; the full regeneration waits for the user's go-ahead.

Execution vs reporting: regeneration may run on 4 nodes to finish sooner; report as if 2 nodes (8 GPUs): GPU-hours as is, 2-node-hours = GPU-h / 8 (not the 4-node wall time).

## Order of the steps (Horizon)

Submit every `horizon/*.sbatch` from this folder (`sbatch -p <partition> -N 1 -t <time> horizon/<file>.sbatch`); they find the experiment from where they were submitted (or `EXP_DIR`). Logs land in the submit folder (`slurm-<job name>-<id>.out`). Once, before step 0: `bash ../../tools/datakit_env/setup_datakit_env.sh` (builds `envs/datakit` from the pinned Marin commit).

0. `horizon/build_prompts.sbatch`: builds the source prompts (Open-PerfectBlend with the `/think` header) into `data/perfectblend_think_seq32768`. The 2026-12-02 run was done by hand with the same two commands (`logs/pb_think_build*.sbatch`).
1. `horizon/run_regen.sh` / `run_regen.sbatch`: target regeneration (`regen_test.sbatch` is the rows-per-hour test).
2. `horizon/build_data.sbatch`: merges the regenerated parts and builds the new 32k vocabulary.
3. `horizon/run_train.sbatch` (`submit.sh`, `submit_chain.sh`): training.
