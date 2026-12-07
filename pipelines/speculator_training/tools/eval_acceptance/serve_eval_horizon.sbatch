#!/bin/bash
# Horizon wrapper for serve_eval.sh (one 4-GPU node, arms one after the other, END-TO-END serving: the target generates its own replies to the prompt sets).
#   OUT=<NEW dir> ARMS="a=<drafter dir> b=<drafter dir>" PROMPT_SETS="pb=<dir>:4096:first_turn:256 dk=<dir>:4096:first_turn:256" CONCURRENCIES=64 sbatch -p gpu -t 02:00:00 serve_eval_horizon.sbatch
#SBATCH -J serve-eval
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -o /scratch/09749/atutej/marin_speculator/logs/slurm/%x-%j.out
set -uo pipefail
export MACHINE=horizon VLLM_ENV=vllm_fork CLIENT_ENV=speculators HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export MODEL=${MODEL:-open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.21-dr-doom}
export SPEC_EXTRA=${SPEC_EXTRA:-', "draft_sample_method": "probabilistic", "rejection_sample_method": "standard"'}
exec bash /scratch/09749/atutej/marin_speculator/spec-experiments/pipelines/speculator_training/tools/eval_acceptance/serve_eval.sh
