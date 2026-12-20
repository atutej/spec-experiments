#!/bin/bash
# Do not sbatch this directly: use launch.sh, which sets -N / -t / -p and the variables (SOURCE, ROWS, SEED, RUN_TAG).
#SBATCH --exclusive
#SBATCH -A CCR24067
#SBATCH -o logs/slurm-%x-%j.out
set -uo pipefail
HERE="${MATCHED_REGEN_DIR:?launch.sh sets MATCHED_REGEN_DIR}"
REPO_DIR="$(cd "$HERE/../../.." && pwd)"
set +u; source "$REPO_DIR/env.sh"; set -u
source "$HERE/settings.sh"
mkdir -p "$LOG_DIR"
echo "run dir $RUN_DIR; source $SOURCE_DATA; $ROWS rows; seed $SEED; $SLURM_NNODES node(s)"
srun --nodes="$SLURM_NNODES" --ntasks="$SLURM_NNODES" --ntasks-per-node=1 --kill-on-bad-exit=0 --cpu-bind=none --mem=0 -c "${SLURM_CPUS_ON_NODE:-1}" --export=ALL \
    bash "$HERE/regen/run_regen.sh" || { echo "regeneration failed; parts so far are kept in $PARTS_DIR, rerun the same launch to resume" >&2; exit 1; }
[[ "${SKIP_PAIR:-0}" == 1 ]] && { echo "SKIP_PAIR=1: parts are in $PARTS_DIR; rerun the same launch to resume and pair"; exit 0; }
use_env speculators
dec=(); if [[ "$DECODE_TEXT" == 1 || ( "$DECODE_TEXT" == auto && "$ROWS" -le 20000 ) ]]; then dec=(--decode --model "$MODEL"); fi
python "$HERE/pair/pair_rows.py" --source-data "$SOURCE_DATA" --parts-dir "$PARTS_DIR" --out "$PAIRED_DIR" "${dec[@]}" 2>&1 | tee -a "$LOG_DIR/pair.log"
