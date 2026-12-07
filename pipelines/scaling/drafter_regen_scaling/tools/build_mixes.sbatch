#!/bin/bash
# Build the mixes of one share rho for every pool fraction (CPU/IO only; about 25 min for f = 1, 1/4 and 1/2 together). One node.
#   RHO=0.25 sbatch tools/build_mixes.sbatch          (FRACTIONS="1 0.25 0.5" by default; OUT defaults to the study's data folder)
#SBATCH -J build-mixes
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -t 02:00:00
#SBATCH -o /scratch/09749/atutej/marin_speculator/logs/slurm/%x-%j.out
set -uo pipefail
HERE=/scratch/09749/atutej/marin_speculator/spec-experiments/pipelines/scaling/drafter_regen_scaling/tools
RHO=${RHO:?set RHO}; FRACTIONS=${FRACTIONS:-"1 0.25 0.5"}
REPO_DIR=/scratch/09749/atutej/marin_speculator/spec-experiments
set +u; source "$REPO_DIR/env.sh"; set -u
echo "node=$(hostname) rho=$RHO fractions=$FRACTIONS"
"$PROJECT_ROOT/envs/speculators/bin/python" "$HERE/build_mixes.py" --rhos "$RHO" --fractions $FRACTIONS ${OUT:+--out "$OUT"}
