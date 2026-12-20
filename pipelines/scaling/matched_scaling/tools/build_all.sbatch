#!/bin/bash
# Build many mixes on ONE node (CPU work; the node's GPUs idle). Each mix is split into PARTS row ranges built by separate processes, then merged: the node's cores stay busy, so the job is short.
# Finished mixes and parts are skipped, so a rerun resumes.
#   sbatch -p gpu -t 01:00:00 -D <matched_scaling dir> --export=ALL,MATCHED_SCALING_DIR=$PWD,SOURCES="datakit perfectblend",ALPHAS="0 0.25 0.5 0.75 1",PARTS=14,PARALLEL=140 tools/build_all.sbatch
#   test: add LIMIT=20000,OUT_ROOT=<dir> (mix folders <dir>/<source>_alpha_<a>)
#SBATCH -J build-mixes
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -A CCR24067
#SBATCH -o logs/slurm-%x-%j.out
set -uo pipefail
HERE="${MATCHED_SCALING_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
REPO_DIR="$(cd "$HERE/../../.." && pwd)"
set +u; source "$REPO_DIR/env.sh"; set -u
export KIND="${KIND:-alpha}"   # alpha (old) or share: VALUES="0 0.05 ..." are then token shares
export HERE PY="$PROJECT_ROOT/envs/speculators/bin/python" PARTS="${PARTS:-1}" LIMIT="${LIMIT:-}" OUT_ROOT="${OUT_ROOT:-}"
mkdir -p "$HERE/logs"
run_one() {   # source alpha part|merge
    local extra=(); [[ -n "$LIMIT" ]] && extra+=(--limit "$LIMIT"); [[ -n "$OUT_ROOT" ]] && extra+=(--out "$OUT_ROOT/${1}_${KIND}_${2}")
    local p=(); if [[ "$PARTS" -gt 1 ]]; then if [[ "$3" == merge ]]; then p=(--parts "$PARTS" --merge); else p=(--parts "$PARTS" --part "$3"); fi; fi
    "$PY" -I "$HERE/tools/build_mix.py" --source "$1" --"$KIND" "$2" "${p[@]}" "${extra[@]}" >> "$HERE/logs/build_mix_${1}_${KIND}_${2}.log" 2>&1
}
export -f run_one
tasks=(); for a in ${VALUES:-${ALPHAS:-1 0.75 0.5 0.25 0}}; do for s in ${SOURCES:-datakit perfectblend}; do for ((i = 0; i < PARTS; i++)); do tasks+=("$s $a $i"); done; done; done
echo "node $(hostname): ${#tasks[@]} tasks (PARTS=$PARTS), ${PARALLEL:-10} at a time"
printf '%s\n' "${tasks[@]}" | xargs -P "${PARALLEL:-10}" -L1 bash -c 'run_one "$0" "$1" "$2" || { echo "FAILED $0 alpha=$1 part=$2"; exit 1; }'
rc=$?
if [[ $rc -eq 0 && "$PARTS" -gt 1 ]]; then
    merges=(); for a in ${VALUES:-${ALPHAS:-1 0.75 0.5 0.25 0}}; do for s in ${SOURCES:-datakit perfectblend}; do merges+=("$s $a merge"); done; done
    printf '%s\n' "${merges[@]}" | xargs -P 10 -L1 bash -c 'run_one "$0" "$1" "$2" || { echo "FAILED merge $0 alpha=$1"; exit 1; }'; rc=$?
fi
echo "exit $rc after ${SECONDS}s (non-zero: see logs/build_mix_*.log)"; exit $rc
