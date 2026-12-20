#!/bin/bash
# Pair only (no regeneration): launch with  sbatch -p gpu -N1 -t 04:00:00 --export=ALL,MATCHED_REGEN_DIR=$PWD,SOURCE=perfectblend,ROWS=1358785,SEED=1,RUN_TAG=full pair/pair.sbatch
#SBATCH --exclusive
#SBATCH -A CCR24067
#SBATCH -J matched-pair
#SBATCH -o logs/slurm-%x-%j.out
set -uo pipefail
HERE="${MATCHED_REGEN_DIR:?}"
REPO_DIR="$(cd "$HERE/../../.." && pwd)"
set +u; source "$REPO_DIR/env.sh"; set -u
source "$HERE/settings.sh"
use_env speculators
dec=(); if [[ "$DECODE_TEXT" == 1 || ( "$DECODE_TEXT" == auto && "$ROWS" -le 20000 ) ]]; then dec=(--decode --model "$MODEL"); fi
python "$HERE/pair/pair_rows.py" --source-data "$SOURCE_DATA" --parts-dir "$PARTS_DIR" --out "$PAIRED_DIR" "${dec[@]}" 2>&1 | tee -a "$LOG_DIR/pair.log"
