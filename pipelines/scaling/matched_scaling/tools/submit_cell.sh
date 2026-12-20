#!/bin/bash
# Submit the training job of one cell. Run from a LOGIN node.   bash tools/submit_cell.sh <cell folder> [--dry-run]     PARTITION=<name> overrides the partition; BEGIN=<sbatch --begin time, e.g. now+20minutes> delays the start; TRAIN_DEP=<jobid> makes it wait (afterok).
# (The SPEED-Bench evaluation job is not wired in yet.)
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
CELL=$(cd "${1:?cell folder}" && pwd); shift
DRY=0; for x in "$@"; do case "$x" in --dry-run) DRY=1;; esac; done
[[ -f "$CELL/cell.json" ]] || { echo "no cell.json in $CELL" >&2; exit 1; }
HOURS=$(python3 -c "import json; print(json.load(open('$CELL/cell.json'))['time_limit_hours'])")
TLIM=$(python3 -c "h=float('$HOURS'); print('%d:%02d:00' % (int(h), round((h-int(h))*60)))")
dep=(); [[ -z "${TRAIN_DEP:-}" ]] || dep=(--dependency="afterok:$TRAIN_DEP")
export CELL_DIR="$CELL"
cmd=(sbatch --parsable ${PARTITION:+-p $PARTITION} ${BEGIN:+--begin="$BEGIN"} -t "$TLIM" -J "train-$(basename "$CELL")" "${dep[@]}" "$HERE/run_cell.sbatch")
if [[ $DRY -eq 1 ]]; then echo "DRY: ${cmd[*]}"; exit 0; fi
echo "train $("${cmd[@]}" | tail -1) ($TLIM)"
