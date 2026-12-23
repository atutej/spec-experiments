#!/bin/bash
# Step 3 (many mixes at once): build mixes on ONE node with tools/build_mix.py (CPU work; the GPUs idle).
# Each mix is split into PARTS row ranges built by separate processes, then merged. Finished mixes and parts are skipped, so a rerun resumes.
#   sbatch -p gpu -t 01:00:00 -D <matched_scaling dir> --export=ALL,MATCHED_SCALING_DIR=$PWD,SOURCES="nemotron_v2",VALUES="0 0.05 0.1 0.2 0.35 0.5 1",PARTS=14,PARALLEL=140 tools/build_all.sbatch
#   VALUES are rollout token shares (KIND=share, the default); KIND=alpha builds first-design mixes instead.
#   test: add LIMIT=20000,OUT_ROOT=<dir> (mix folders <dir>/<source>_<kind>_<value>)
#SBATCH -J build-mixes
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -A CCR24067
#SBATCH -o logs/slurm-%x-%j.out
set -uo pipefail
HERE="${MATCHED_SCALING_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
REPO_DIR="$(cd "$HERE/../../.." && pwd)"
set +u; source "$REPO_DIR/env.sh"; set -u
export KIND="${KIND:-share}"   # share (current grid) or alpha (first design)
export HERE PY="$PROJECT_ROOT/envs/speculators/bin/python" PARTS="${PARTS:-1}" LIMIT="${LIMIT:-}" OUT_ROOT="${OUT_ROOT:-}"
mkdir -p "$HERE/logs"
run_one() {   # source value part|merge
    local extra=(); [[ -n "$LIMIT" ]] && extra+=(--limit "$LIMIT"); [[ -n "$OUT_ROOT" ]] && extra+=(--out "$OUT_ROOT/${1}_${KIND}_${2}")
    local p=(); if [[ "$PARTS" -gt 1 ]]; then if [[ "$3" == merge ]]; then p=(--parts "$PARTS" --merge); else p=(--parts "$PARTS" --part "$3"); fi; fi
    "$PY" -I "$HERE/tools/build_mix.py" --source "$1" --"$KIND" "$2" "${p[@]}" "${extra[@]}" >> "$HERE/logs/build_mix_${1}_${KIND}_${2}.log" 2>&1
}
export -f run_one
tasks=(); for a in ${VALUES:-${ALPHAS:-1 0.5 0.35 0.2 0.1 0.05 0}}; do for s in ${SOURCES:?set SOURCES}; do for ((i = 0; i < PARTS; i++)); do tasks+=("$s $a $i"); done; done; done
echo "node $(hostname): ${#tasks[@]} tasks (PARTS=$PARTS), ${PARALLEL:-10} at a time"
printf '%s\n' "${tasks[@]}" | xargs -P "${PARALLEL:-10}" -L1 bash -c 'run_one "$0" "$1" "$2" || { echo "FAILED $0 $KIND=$1 part=$2"; exit 1; }'
rc=$?
if [[ $rc -eq 0 && "$PARTS" -gt 1 ]]; then
    merges=(); for a in ${VALUES:-${ALPHAS:-1 0.5 0.35 0.2 0.1 0.05 0}}; do for s in ${SOURCES:?set SOURCES}; do merges+=("$s $a merge"); done; done
    printf '%s\n' "${merges[@]}" | xargs -P 10 -L1 bash -c 'run_one "$0" "$1" "$2" || { echo "FAILED merge $0 $KIND=$1"; exit 1; }'; rc=$?
fi
echo "exit $rc after ${SECONDS}s (non-zero: see logs/build_mix_*.log)"; exit $rc
