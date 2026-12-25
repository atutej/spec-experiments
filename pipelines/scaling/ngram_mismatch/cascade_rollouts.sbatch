#!/bin/bash
# Nemotron-Cascade-2 rollouts for the n-gram mismatch (tools/gen_rollouts.py): 10M tokens per half of ONE source, one node (DP4).
# One job per source runs in parallel:  for s in cascade_sft nemotron_v2 perfectblend; do SOURCE=$s sbatch -J cascade-ngram-$s pipelines/scaling/ngram_mismatch/cascade_rollouts.sbatch; done
#SBATCH -J cascade-ngram-rollouts
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -p gpu
#SBATCH -A CCR24067
#SBATCH -t 03:00:00
#SBATCH -o /scratch/09749/atutej/marin_speculator/logs/slurm/%x-%j.out
set -uo pipefail
ROOT=/scratch/09749/atutej/marin_speculator; D=$ROOT/spec-experiments/pipelines/scaling/ngram_mismatch
set +u; source $ROOT/spec-experiments/env.sh; set -u
export PATH=$ROOT/envs/vllm_fork/bin:$PATH CONDA_PREFIX=$ROOT/envs/vllm_fork HF_HUB_OFFLINE=1 VLLM_ENGINE_READY_TIMEOUT_S=3600
for f in $CONDA_PREFIX/etc/conda/activate.d/*.sh; do [[ -f $f ]] && { set +u; source $f; set -u; }; done
C=/tmp/${USER}_ng_$SLURM_JOB_ID; mkdir -p $C; cp -a $ROOT/cache/flashinfer $C/flashinfer 2>/dev/null || mkdir -p $C/flashinfer
# Node-local FlashInfer cache too: three nodes JIT-compiling into the shared one at once broke it ("flashinferMetaInfo.h not found", jobs 155583/155584).
export TRITON_CACHE_DIR=$C/triton VLLM_CACHE_ROOT=$C/vllm TORCHINDUCTOR_CACHE_DIR=$C/inductor FLASHINFER_WORKSPACE_BASE=$C/flashinfer
SOURCE=${SOURCE:?set SOURCE to cascade_sft, nemotron_v2 or perfectblend}
OUT=$ROOT/runs/scaling/ngram_mismatch/cascade_rollouts; mkdir -p $OUT
setsid vllm serve nvidia/Nemotron-Cascade-2-30B-A3B --mamba-ssm-cache-dtype float32 --port 8100 --tensor-parallel-size 1 --data-parallel-size 4 \
    --max-model-len 32768 --gpu-memory-utilization 0.85 > $OUT/server_$SOURCE.log 2>&1 &
SERVER=$!
until curl -sf localhost:8100/health >/dev/null; do sleep 10; kill -0 $SERVER 2>/dev/null || { echo "server exited"; tail -n 20 $OUT/server_$SOURCE.log; exit 1; }; (( SECONDS < 2400 )) || { echo "server not ready"; tail -n 30 $OUT/server_$SOURCE.log; exit 1; }; done
echo "server ready after ${SECONDS}s"
READY=$ROOT/data/scaling/ngram_mismatch/cascade_corpora/.ready_$SOURCE   # touched once this source's pool is built (the job may start first)
until [[ -f $READY ]]; do sleep 30; (( SECONDS < 7200 )) || { echo "prompt pools never became ready"; exit 1; }; done
cd $D/tools && python3 gen_rollouts.py 8100 --model nvidia/Nemotron-Cascade-2-30B-A3B --corpora $ROOT/data/scaling/ngram_mismatch/cascade_corpora --out $OUT --concurrency 512 --sources $SOURCE
pkill -P $$ -f "vllm serve"; sleep 5
