#!/bin/bash
# Submit from a LOGIN node (sbatch is refused on compute nodes).
#   AFTER=<data job id> bash horizon/submit.sh train [--dry-run]         JOBS (default 1) training jobs, each afterany the previous; TIME per job (default 48:00:00; the debug partition has no limit)
#   smoke test:  SMOKE=1 MAX_STEPS=10 WORK_DIR=$PROJECT_ROOT/runs/thinkorig_smoke TIME=01:00:00 bash horizon/submit.sh train
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export EXP_DIR="$(cd "$HERE/.." && pwd)"
DRY=0; [[ "${2:-}" == "--dry-run" ]] && DRY=1
what=${1:-train}
run() { if [[ $DRY -eq 1 ]]; then echo "DRY: $*" >&2; echo "<job>"; else "$@"; fi; }
case "$what" in
  train)
    prev="${AFTER:-}"   # AFTER=<job id>: the first job waits for it (afterok: a failed data build must not start training)
    for _ in $(seq "${JOBS:-1}"); do
        cmd=(sbatch --parsable --export=ALL -t "${TIME:-48:00:00}" -J "thinkorig-train" ${PARTITION:+-p $PARTITION})
        if [[ -n "$prev" ]]; then cmd+=(--dependency="$([[ "$prev" == "${AFTER:-}" ]] && echo "${DEP_TYPE:-afterok}" || echo afterany):$prev"); fi
        cmd+=("$HERE/run_train.sbatch")
        prev=$(run "${cmd[@]}" | tail -1); echo "job $prev"
    done ;;
  *) echo "usage: submit.sh train [--dry-run]" >&2; exit 2 ;;
esac
