#!/bin/bash
# Slurm wrapper for the merge + training stages (the merge of the regenerated parts runs first, on the batch node, ~0.5 h; the other node waits): the itw experiment's two-node DDP script, run with THIS experiment's settings (EXP_DIR_OVERRIDE).
#SBATCH -N 2
#SBATCH --exclusive
#SBATCH -A ASC26088
#SBATCH -o slurm-%x-%j.out   # lands in the folder you submit from
set -uo pipefail
EXP=${EXP_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}   # sbatch runs a copy of this file: submit from the experiment folder, or set EXP_DIR
[[ -f "$EXP/settings.sh" ]] || { echo "cannot find the experiment folder (no settings.sh in $EXP): submit from it, or set EXP_DIR" >&2; exit 1; }
export EXP_DIR_OVERRIDE="$EXP"
NODE_ROLE=1 bash $EXP_DIR_OVERRIDE/vista/run_regen.sh merge || exit 1   # NODE_ROLE=1: run on this node only, no srun fan-out
exec bash "$EXP/../dspark_grug-67b-a2b-datakit-sft_datakit-sft-mix_itw/vista/run_2node_ddp.sh" train
