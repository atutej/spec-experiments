#!/bin/bash
# One copy per node (regen.sbatch starts them with srun): a vLLM server on the node's 4 GPUs (DP4 x EP4), then this node's share of the sampled rows.
# Stage "regen" only; the pairing runs once afterwards (regen.sbatch). Resumable.
set -euo pipefail
set -E; trap 'echo "run_regen.sh: command failed (exit $?) at line $LINENO: $BASH_COMMAND" >&2' ERR
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"                       # matched_regen/
REPO_DIR="$(cd "$ROOT/../../.." && pwd)"
set +u; source "$REPO_DIR/env.sh"; set -u
source "$ROOT/settings.sh"
TOOL="$REPO_DIR/pipelines/speculator_training/tools/regenerate_token_rows.py"
NODE_RANK=${SLURM_NODEID:-0}
# SHARDS="2:7" runs only those shards (one per node, in order) out of NUM_SHARDS; default: every node runs the shard equal to its rank
NNODES=${NUM_SHARDS:-${SLURM_NNODES:-1}}
if [[ -n "${SHARDS:-}" ]]; then NODE_RANK=$(echo "$SHARDS" | cut -d: -f$((${SLURM_NODEID:-0}+1))); echo "node ${SLURM_NODEID:-0}: SHARDS=$SHARDS -> shard $NODE_RANK"; [[ -n "$NODE_RANK" ]] || { echo "no shard for node ${SLURM_NODEID:-0}" >&2; exit 1; }; fi
mkdir -p "$LOG_DIR" "$PARTS_DIR"; cd "$RUN_DIR"
[[ -f "$SOURCE_DATA/manifest.json" && -f "$SOURCE_DATA/state.json" ]] || { echo "source dataset $SOURCE_DATA is missing or unfinished" >&2; exit 1; }
SERVER_PGID=""
stop_server() { [[ -n "$SERVER_PGID" ]] || return 0; kill -TERM -- "-$SERVER_PGID" 2>/dev/null || true; for _ in $(seq 60); do kill -0 -- "-$SERVER_PGID" 2>/dev/null || break; sleep 2; done; kill -KILL -- "-$SERVER_PGID" 2>/dev/null || true; SERVER_PGID=""; }
trap stop_server EXIT
use_env vllm_fork
export VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_S:-3600}   # the default 600 s is too short when many nodes load the 67B weights from the shared file system at once (386-850 s measured with 8 nodes)
for attempt in 1 2 3; do                                                  # a node whose server fails to start tries again (twice) before giving up
    setsid vllm serve "$MODEL" --port "$VLLM_PORT" --tensor-parallel-size 1 --data-parallel-size 4 --enable-expert-parallel \
        --max-model-len "$REGEN_MODEL_LEN" --max-num-seqs "$REGEN_CONCURRENCY" --gpu-memory-utilization "$GPU_MEM_UTIL" >> "$LOG_DIR/vllm_n$NODE_RANK.log" 2>&1 &
    SERVER_PGID=$!
    echo "node $NODE_RANK: waiting for vLLM, attempt $attempt (log $LOG_DIR/vllm_n$NODE_RANK.log)"
    ok=0
    until curl -sf "http://localhost:${VLLM_PORT}/health" > /dev/null 2>&1; do
        kill -0 "$SERVER_PGID" 2>/dev/null || { echo "vLLM exited on attempt $attempt" >&2; break; }
        sleep 5
    done
    curl -sf "http://localhost:${VLLM_PORT}/health" > /dev/null 2>&1 && ok=1
    [[ $ok == 1 ]] && break
    stop_server; sleep 20
done
[[ $ok == 1 ]] || { echo "vLLM did not start on node $NODE_RANK after 3 attempts; see $LOG_DIR/vllm_n$NODE_RANK.log" >&2; exit 1; }
echo "node $NODE_RANK: vLLM ready after ${SECONDS}s; regenerating shard $NODE_RANK of $NNODES ($SOURCE, $ROWS rows, seed $SEED)"
use_env speculators
python "$TOOL" regen --dataset "$SOURCE_DATA" --train-ratio "$TRAIN_RATIO" --num "$ROWS" --seed "$SEED" --shard "$NODE_RANK" --num-shards "$NNODES" \
    --endpoint "http://127.0.0.1:${VLLM_PORT}" --model "$MODEL" --out-dir "$PARTS_DIR" --concurrency "$REGEN_CONCURRENCY" \
    --max-new-tokens "$REGEN_MAX_NEW_TOKENS" --max-total-len "$SEQ_LENGTH" ${ROWS_FILE:+--rows-file "$ROWS_FILE"} 2>&1 | tee -a "$LOG_DIR/regen_n$NODE_RANK.log"
stop_server
