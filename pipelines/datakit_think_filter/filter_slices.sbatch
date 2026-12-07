#!/bin/bash
# Usage: sbatch -p <partition> -N <nodes> -t <time> --export=ALL,OFFSET=<first slice>,NTASKS=10 filter_slices.sbatch
# Node k filters slice OFFSET+k of NTASKS (shards s with s % NTASKS == slice). Resumable: shards that already have parts/part-*.json are skipped.
#SBATCH -J datakit-think-filter
#SBATCH --ntasks-per-node=1
#SBATCH -o /scratch/09749/atutej/marin_speculator/logs/slurm/datakit-think-filter-%j.out
srun --ntasks=$SLURM_JOB_NUM_NODES --ntasks-per-node=1 bash -c '/scratch/09749/atutej/marin_speculator/envs/speculators/bin/python -u /scratch/09749/atutej/marin_speculator/spec-experiments/pipelines/datakit_think_filter/filter_think.py shard --task $((SLURM_PROCID + OFFSET)) --ntasks $NTASKS'
