#!/bin/bash
# Build one mix (CPU work).  sbatch -p gpu-dev -t 02:00:00 -D <matched_scaling dir> --export=ALL,SOURCE=perfectblend,ALPHA=0.5[,LIMIT=20000,OUT=<dir>] tools/build_mix.sbatch
#SBATCH -J build-mix
#SBATCH -N 1
#SBATCH -A CCR24067
#SBATCH -o logs/slurm-%x-%j.out
set -uo pipefail
HERE="${MATCHED_SCALING_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}"
REPO_DIR="$(cd "$HERE/../../.." && pwd)"
set +u; source "$REPO_DIR/env.sh"; set -u
extra=(); [[ -n "${LIMIT:-}" ]] && extra+=(--limit "$LIMIT"); [[ -n "${OUT:-}" ]] && extra+=(--out "$OUT")
"$PROJECT_ROOT/envs/speculators/bin/python" -I "$HERE/tools/build_mix.py" --source "${SOURCE:?}" --alpha "${ALPHA:?}" "${extra[@]}"
