#!/bin/bash
# Horizon wrapper for serve_speedbench.sh (one 4-GPU node, arms one after the other). The settings travel in the environment; the partition is chosen at submit time:
#   OUT=<NEW dir> ARMS="a=<drafter dir>@dspark@8 b=..." sbatch -p gpu -t 01:30:00 -J speedbench speedbench_arms_horizon.sbatch
# Needs /scratch/09749/atutej/marin_speed_bench (aiperf_venv = AIPerf 0.13.0, aiperf_data/qualitative.jsonl from tools/speedbench/to_aiperf_jsonl.py).
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -o /scratch/09749/atutej/marin_speculator/logs/slurm/%x-%j.out
set -uo pipefail
export MACHINE=horizon VLLM_ENV=vllm_fork HF_HUB_OFFLINE=1
export SPEC_EXTRA=${SPEC_EXTRA:-', "draft_sample_method": "probabilistic", "rejection_sample_method": "standard"'}
exec bash /scratch/09749/atutej/marin_speculator/spec-experiments/pipelines/speculator_training/tools/eval_acceptance/serve_speedbench.sh
