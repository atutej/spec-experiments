#!/bin/bash
# Submit the training job of every cell listed in a batch file (make_grid.py writes it). Run from a LOGIN node.   bash tools/submit_grid.sh <batch.txt> [--dry-run]
# GROUP=5 STAGGER_MIN=20 starts the jobs 5 at a time, 20 minutes apart. Appends "<cell> <jobid>" to <batch>.jobs. PARTITION=<name> overrides the partition (default: the job script's, gpu).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
LIST=$(cd "$(dirname "${1:?batch file}")" && pwd)/$(basename "$1"); shift
i=0
while read -r cell; do
    [[ -n "$cell" ]] || continue
    if [[ "${1:-}" == "--dry-run" ]]; then bash "$HERE/submit_cell.sh" "$cell" --dry-run; continue; fi
    begin=""; [[ -n "${GROUP:-}" ]] && begin="now+$(( i / GROUP * ${STAGGER_MIN:-20} ))minutes"   # GROUP jobs at a time, STAGGER_MIN minutes apart: the 67B target loads slowly when many nodes read it at once
    echo "$(basename "$cell") $(BEGIN=$begin bash "$HERE/submit_cell.sh" "$cell" | tail -1) begin=${begin:-now}" | tee -a "${LIST%.txt}.jobs"
    i=$((i+1))
done < "$LIST"
