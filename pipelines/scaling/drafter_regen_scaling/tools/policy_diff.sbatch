#!/bin/bash
# Pre-FTPO SFT vs Dr. Doom on Datakit held-out rows: serve each model with vLLM in turn (one 4-GPU node) and score the same rows (tools/policy_diff.py).
#   sbatch tools/policy_diff.sbatch        (gpu-dev: 2 h limit)
#SBATCH -J policy-diff
#SBATCH -p gpu-dev
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 02:00:00
#SBATCH -A CCR24067
#SBATCH -o /scratch/09749/atutej/marin_speculator/logs/slurm/%x-%j.out
set -uo pipefail
HERE=/scratch/09749/atutej/marin_speculator/spec-experiments/pipelines/scaling/drafter_regen_scaling/tools
ROOT=/scratch/09749/atutej/marin_speculator; PY_SPEC=$ROOT/envs/speculators/bin/python; ENV_VLLM=$ROOT/envs/vllm_fork
set +u; source $ROOT/spec-experiments/env.sh; set -u
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
OUT=$ROOT/spec-experiments/pipelines/scaling/drafter_regen_scaling/results/policy_diff; mkdir -p $OUT
LOGS=$ROOT/logs/policy_diff; mkdir -p $LOGS
cd $HERE
[[ -f $OUT/rows.json ]] || $PY_SPEC policy_diff.py prep --rows ${ROWS:-300} || exit 1
SERVER_PGID=""
stop_server() { [[ -n "$SERVER_PGID" ]] || return 0; kill -TERM -- "-$SERVER_PGID" 2>/dev/null; for _ in $(seq 60); do kill -0 -- "-$SERVER_PGID" 2>/dev/null || break; sleep 2; done; kill -KILL -- "-$SERVER_PGID" 2>/dev/null; SERVER_PGID=""; }
trap stop_server EXIT
for pair in "base:$ROOT/models/Grug-67B-A2B-SFT" "doom:$ROOT/models/Grug-67B-A2B-DrDoom"; do
    name=${pair%%:*}; model=${pair#*:}
    [[ -f $OUT/score_${name}_orig.npz ]] && { echo "$name: already scored"; continue; }
    PATH=$ENV_VLLM/bin:$PATH setsid vllm serve "$model" --served-model-name "$model" --port 8000 --tensor-parallel-size 1 --data-parallel-size 4 --enable-expert-parallel \
        --max-model-len 17408 --max-num-seqs 16 --gpu-memory-utilization 0.9 > $LOGS/vllm_$name.log 2>&1 &
    SERVER_PGID=$!
    until curl -sf http://localhost:8000/health >/dev/null 2>&1; do
        kill -0 "$SERVER_PGID" 2>/dev/null || { echo "vLLM ($name) exited"; tail -n 30 $LOGS/vllm_$name.log; exit 1; }
        sleep 5
    done
    echo "$name: vLLM ready after ${SECONDS}s"
    $PY_SPEC policy_diff.py score --model "$model" --name $name || exit 1
    stop_server
done
$PY_SPEC policy_diff.py compare
