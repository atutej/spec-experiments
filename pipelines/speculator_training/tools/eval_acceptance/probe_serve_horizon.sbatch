#!/bin/bash
# Horizon wrapper for probe_serve.sh (one 4-GPU node, arms one after the other).
#   OUT=<NEW dir> ARMS="orig=<drafter dir> pbtg=<drafter dir>" PROMPT_SETS="dk=<dir> pb=<dir>" PER_PROMPT=1 ROWS=128 PER_ROW=24 sbatch -p gpu-dev -t 02:00:00 probe_serve_horizon.sbatch
#SBATCH -J probe-serve
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -o /scratch/09749/atutej/marin_speculator/logs/slurm/%x-%j.out
set -uo pipefail
export MACHINE=horizon VLLM_ENV=vllm_fork CLIENT_ENV=speculators HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MODEL=${MODEL:-open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.21-dr-doom}
exec bash /scratch/09749/atutej/marin_speculator/spec-experiments/pipelines/speculator_training/tools/eval_acceptance/probe_serve.sh
