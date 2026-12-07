#!/bin/bash
# Think-only mixes (f=1) of one rho: RHO=0 sbatch tools/build_think.sbatch. One node, CPU/IO only.
#SBATCH -J build-think
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -t 01:30:00
#SBATCH -o /scratch/09749/atutej/marin_speculator/logs/slurm/%x-%j.out
set -uo pipefail
HERE=/scratch/09749/atutej/marin_speculator/spec-experiments/pipelines/scaling/drafter_regen_scaling/tools
RHO=${RHO:?set RHO}
set +u; source /scratch/09749/atutej/marin_speculator/spec-experiments/env.sh; set -u
source "$HERE/env_think.sh"
echo "node=$(hostname) rho=$RHO"
cd "$HERE" && "$PROJECT_ROOT/envs/speculators/bin/python" build_mixes.py --think-only --rhos "$RHO" --fractions 1 --out /scratch/09749/atutej/marin_speculator/data/scaling/drafter_regen_scaling_think
