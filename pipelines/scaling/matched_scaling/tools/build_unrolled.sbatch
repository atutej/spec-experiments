#!/bin/bash
# Regen experiment: build many unrolled datasets on ONE node with tools/build_unrolled.py (CPU work; the GPUs idle).
#   sbatch -p gpu -t 02:00:00 -D <matched_scaling dir> --export=ALL,MATCHED_SCALING_DIR=$PWD,JOBS_FILE=<file> tools/build_unrolled.sbatch
# JOBS_FILE has one "source share scheme" per line. Each regen dataset builds its passes 2..K with
# PASS_JOBS processes; PARALLEL datasets are built at once. Finished datasets and passes are skipped.
#SBATCH -J build-unrolled
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -A CCR24067
#SBATCH -o logs/slurm-%x-%j.out
set -uo pipefail
HERE="${MATCHED_SCALING_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
REPO_DIR="$(cd "$HERE/../../.." && pwd)"
set +u; source "$REPO_DIR/env.sh"; set -u
export HERE PY="$PROJECT_ROOT/envs/speculators/bin/python" PASS_JOBS="${PASS_JOBS:-10}"
mkdir -p "$HERE/logs"
build_one() {   # source share scheme
    "$PY" -I "$HERE/tools/build_unrolled.py" --source "$1" --share "$2" --scheme "$3" --jobs "$PASS_JOBS" >> "$HERE/logs/build_unrolled_${1}_${3}_${2}.log" 2>&1
}
export -f build_one
echo "node $(hostname): $(wc -l < "$JOBS_FILE") datasets, ${PARALLEL:-8} at a time"
xargs -P "${PARALLEL:-8}" -L1 bash -c 'build_one "$0" "$1" "$2" || { echo "FAILED $0 share=$1 $2"; exit 1; }' < "$JOBS_FILE"
rc=$?
echo "exit $rc after ${SECONDS}s (non-zero: see logs/build_unrolled_*.log)"; exit $rc
