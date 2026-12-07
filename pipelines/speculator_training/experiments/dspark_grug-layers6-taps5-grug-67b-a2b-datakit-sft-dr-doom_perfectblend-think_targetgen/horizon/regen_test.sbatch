#!/bin/bash
# Throughput test of the regeneration on ONE Horizon node: REGEN_ROWS rows (default 4000), parts of 500 rows; the part files' timestamps give rows per hour.
#   sbatch -p gpu-dev -t 01:30:00 horizon/regen_test.sbatch
#SBATCH -J pb-think-regen-test
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -A CCR24067
#SBATCH -o slurm-%x-%j.out   # lands in the folder you submit from
set -uo pipefail
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." 2>/dev/null && pwd)"   # sbatch runs a copy of this file: then the experiment folder is EXP_DIR, or the folder it was submitted from
[[ -f "$EXP/settings.sh" ]] || EXP=${EXP_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}
[[ -f "$EXP/settings.sh" ]] || { echo "cannot find the experiment folder (no settings.sh in $EXP): submit from it, or set EXP_DIR" >&2; exit 1; }
export REGEN_ROWS=${REGEN_ROWS:-4000} WORK_DIR=$(cd "$EXP/../../../../.." && pwd)/runs/pb_think_regen_test_$(date +%Y%m%d_%H%M)
exec bash "$EXP/horizon/run_regen.sh" regen
