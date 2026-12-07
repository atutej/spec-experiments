#!/bin/bash
#SBATCH -p gpu-dev
#SBATCH -N 8
#SBATCH --ntasks-per-node=1
#SBATCH -t 02:00:00
#SBATCH -J datakit-think-filter
#SBATCH -o /scratch/09749/atutej/marin_speculator/logs/slurm/datakit-think-filter-%j.out
# One filter task per node (8 nodes, 215 shards: ~27 each). Resumable: shards that already have their parts/part-*.json are skipped, so if the 2 h limit hits, resubmit.
srun --ntasks=8 --ntasks-per-node=1 bash -c '/scratch/09749/atutej/marin_speculator/envs/speculators/bin/python -u /scratch/09749/atutej/marin_speculator/spec-experiments/pipelines/datakit_think_filter/filter_think.py shard --task $SLURM_PROCID --ntasks 8'
