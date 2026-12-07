#!/bin/bash
#SBATCH -p gpu-dev
#SBATCH -N 1
#SBATCH -t 02:00:00
#SBATCH -J datakit-pb-mix
#SBATCH -o /scratch/09749/atutej/marin_speculator/logs/slurm/datakit-pb-mix-%j.out
/scratch/09749/atutej/marin_speculator/envs/speculators/bin/python -u /scratch/09749/atutej/marin_speculator/spec-experiments/pipelines/datakit_pb_mix/build_mix.py --n-each 265000 --out /scratch/09749/atutej/spec_data/datakit_pb_mix265k
