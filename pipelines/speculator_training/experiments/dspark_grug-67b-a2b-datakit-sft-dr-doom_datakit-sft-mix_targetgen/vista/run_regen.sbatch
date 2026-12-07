#!/bin/bash
# Slurm wrapper for the regen stage (TWO gb nodes, one vLLM server and one shard each). Submit with submit_chain.sh from a login node.
#SBATCH -N 2
#SBATCH --exclusive
#SBATCH -A ASC26088
#SBATCH -o slurm-%x-%j.out   # lands in the folder you submit from
set -uo pipefail
EXP=${EXP_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}   # sbatch runs a copy of this file: submit from the experiment folder, or set EXP_DIR
[[ -f "$EXP/settings.sh" ]] || { echo "cannot find the experiment folder (no settings.sh in $EXP): submit from it, or set EXP_DIR" >&2; exit 1; }
exec bash "$EXP/vista/run_regen.sh" "$@"
