#!/bin/bash
# Submit one cell: its training job, then one array job of the nine evaluation tasks (afterok the training job). Run from a LOGIN node.
#   bash tools/submit_cell.sh <cell folder> [--no-eval] [--eval-only] [--dry-run]   (--eval-only: no training job, no dependency)
# PARTITION=<name> overrides the partition of the jobs; TRAIN_JOB=<id> submits only the evaluation jobs, after that training job (EVAL_DEP_TYPE=afterany by default: a validation crash after the final save still evaluates; the evaluation job itself refuses to run without a complete final checkpoint). Prints the job ids. TRAIN_DEP=<jobid> makes the training job itself wait for that job (afterok).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
CELL=$(cd "${1:?cell folder}" && pwd); shift   # absolute: the job changes directory
EVAL=1; DRY=0; EVAL_ONLY=0
for x in "$@"; do case "$x" in --no-eval) EVAL=0;; --dry-run) DRY=1;; --eval-only) EVAL_ONLY=1;; esac; done
[[ -f "$CELL/cell.json" ]] || { echo "no cell.json in $CELL" >&2; exit 1; }
HOURS=$(python3 -c "import json; print(json.load(open('$CELL/cell.json'))['time_limit_hours'])")
TLIM=$(python3 -c "h=float('$HOURS'); print('%d:%02d:00' % (int(h), round((h-int(h))*60)))")
run() { if [[ $DRY -eq 1 ]]; then echo "DRY: $*" >&2; echo 0; else "$@"; fi; }
dep=(); [[ -z "${TRAIN_DEP:-}" ]] || dep=(--dependency="afterok:$TRAIN_DEP")
export CELL_DIR="$CELL"   # no --export: Slurm exports the submit environment (Horizon discourages --export)
if [[ $EVAL_ONLY -eq 1 ]]; then train=""; echo "evaluation jobs only, no dependency"
elif [[ -n "${TRAIN_JOB:-}" ]]; then train=$TRAIN_JOB; echo "train $train (already submitted)"   # evaluation jobs only, after it
else
    train=$(run sbatch --parsable ${PARTITION:+-p $PARTITION} -t "$TLIM" -J "train-$(basename "$CELL")" "${dep[@]}" "$HERE/run_cell.sbatch" | tail -1)
    echo "train $train ($TLIM)"
fi
[[ $EVAL -eq 1 ]] || exit 0
# One array job of two evaluation jobs (the nine tasks in two groups of about equal length): 3 queue slots per cell in all, which keeps 12 cells under the 40-job limit of the gpu QOS.
j=$(run sbatch --parsable -t 5:00:00 -J "eval-$(basename "$CELL")" --array=0-1 ${train:+--dependency=${EVAL_DEP_TYPE:-afterany}:$train} "$HERE/run_eval_cell.sbatch" | tail -1)
echo "eval array $j"
