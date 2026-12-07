#!/bin/bash
# Full regeneration on FOUR Horizon nodes (one vLLM server + one shard each; reporting is as if 2 nodes: GPU-hours as is). Resumable: parts already in PARTS_DIR are skipped.
#   bash horizon/submit_chain.sh        (from a login node)
#SBATCH -N 4
#SBATCH --exclusive
#SBATCH -t 12:00:00
#SBATCH -o slurm-%x-%j.out   # lands in the folder you submit from
set -uo pipefail
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." 2>/dev/null && pwd)"   # sbatch runs a copy of this file: then the experiment folder is EXP_DIR, or the folder it was submitted from
[[ -f "$EXP/settings.sh" ]] || EXP=${EXP_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}
[[ -f "$EXP/settings.sh" ]] || { echo "cannot find the experiment folder (no settings.sh in $EXP): submit from it, or set EXP_DIR" >&2; exit 1; }
export REGEN_ROWS=${REGEN_ROWS:-375000}
exec bash "$EXP/horizon/run_regen.sh" regen
