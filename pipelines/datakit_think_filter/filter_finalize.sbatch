#!/bin/bash
#SBATCH -p gpu-dev
#SBATCH -N 1
#SBATCH -t 00:30:00
#SBATCH -J datakit-think-final
#SBATCH -o /scratch/09749/atutej/marin_speculator/logs/slurm/datakit-think-final-%j.out
/scratch/09749/atutej/marin_speculator/envs/speculators/bin/python -u /scratch/09749/atutej/marin_speculator/spec-experiments/pipelines/datakit_think_filter/filter_think.py finalize
