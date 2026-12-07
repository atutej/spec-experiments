#!/bin/bash
# TWO-NODE DDP training on TACC Horizon (port of the Vista run_2node_ddp.sh of the Datakit itw experiment; the pipeline is the same).
# Every node runs its own mooncake_master and hidden-state vLLM (GPUs 0,1: TP=1 x DP=2 x expert parallel) and two trainer ranks (GPUs 2,3); hidden states never cross the network.
# The two nodes train as ONE DDP job of 4 ranks (multi-node torchrun, NCCL over InfiniBand). The batch script starts this file once per node with srun.
#   bash horizon/run_2node_ddp.sh [train|upload]      (normally started by horizon/run_train.sbatch)
# Differences from Vista: the serving env is `vllm_fork`; the InfiniBand interface is `ibs2` (probe job 96294); W&B/HF keys come from keys.env (settings.sh); no gb reservation.
set -euo pipefail
# Never die silently under `set -e` (a batch job's log would stay empty): say which command failed.
set -E; trap 'echo "run.sh: command failed (exit $?) at line $LINENO: $BASH_COMMAND" >&2' ERR

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd)"   # repo root (this file: pipelines/<pipeline>/experiments/<name>/vista/)
EXP_DIR="${EXP_DIR_OVERRIDE:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"   # EXP_DIR_OVERRIDE: another experiment (its settings.sh) trains with this script, e.g. the targetgen sibling
set +u; source "$REPO_DIR/env.sh"; set -u     # env.sh: CC=gcc (Vista's nvidia module sets nvc, which breaks inductor), the caches, PROJECT_ROOT, NUM_GPUS
use_env() { set +u; conda activate "$1"; set -u; }   # conda's activate scripts are not nounset-safe
source "$EXP_DIR/settings.sh"
source "$REPO_DIR/pipelines/speculator_training/tools/upload_drafter.sh"   # stage_upload, upload_after_training

VLLM_GPUS="0,1" NUM_VLLM_GPUS=2           # hidden-state server (DP x EP over these GPUs) ...
TRAIN_GPUS="2,3" NUM_TRAIN_GPUS=2         # ... and training side by side
# ---- one copy of this script per node ----
IB_IF=${IB_IF:-ibs2}   # Horizon compute nodes (probe 96294): ibs2, ibP2p1s0, ibP16s4, ibP18p1s0, all 192.168.0.0/16; the c10d store uses the hostname, NCCL uses the IB verbs
if [[ -z "${NODE_ROLE:-}" ]]; then   # the batch host: start one copy per node
    # torchrun decides which node hosts the c10d store by matching the endpoint host against its own hostname's address (the ethernet one), so the endpoint
    # must be the HOSTNAME, not the InfiniBand IP (that made both nodes act as clients and time out, smoke job 1073200). NCCL still uses $IB_IF below.
    export RDZV_HOST=$(hostname)
    echo "two-node DDP: rendezvous at $RDZV_HOST:29500, nodes: $(scontrol show hostnames "$SLURM_JOB_NODELIST" | tr '\n' ' ')"
    exec srun --nodes=2 --ntasks=2 --ntasks-per-node=1 --kill-on-bad-exit=1 --cpu-bind=none --mem=0 -c "${SLURM_CPUS_ON_NODE:-1}" --export=ALL \
        env NODE_ROLE=1 bash "${BASH_SOURCE[0]}" "$@"
fi
NODE_RANK=${SLURM_NODEID:?}
export NCCL_SOCKET_IFNAME=$IB_IF GLOO_SOCKET_IFNAME=$IB_IF
# NCCL_IB_HCA is left to NCCL (mlx5_0/1/4/5 are the 800 Gb ports, mlx5_2 is 25 Gb, mlx5_3 is down): if the smoke log (NCCL_DEBUG=INFO) shows the slow one in use, set NCCL_IB_HCA=mlx5_0,mlx5_1,mlx5_4,mlx5_5.
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}
echo "node rank $NODE_RANK on $(hostname)"
STAGES=("$@"); [[ ${#STAGES[@]} -gt 0 ]] || STAGES=(train)
for s in "${STAGES[@]}"; do case "$s" in
    upload) ;;
    train) [[ "$NUM_GPUS" -ge 4 ]] || { echo "stage '$s' needs a 4-GPU node (NODE_KIND=$NODE_KIND, NUM_GPUS=$NUM_GPUS)" >&2; exit 1; } ;;
    *) echo "unknown stage '$s' (train upload)" >&2; exit 2 ;;
esac; done
mkdir -p "$LOG_DIR" "$WORK_DIR"
# Work from the run directory, not from wherever the job was submitted (torch's DataLoader workers re-enter the parent's working directory).
cd "$WORK_DIR"
echo "node=$(hostname) cwd=$PWD kind=$NODE_KIND gpus=$NUM_GPUS stages=${STAGES[*]} DATA_DIR=$DATA_DIR SPEC_DIR=$SPEC_DIR MAX_STEPS=${MAX_STEPS:-none}"

# ---- server helpers: start in its own process group, stop the whole group ----
SERVER_PGID=""
start_server() {  # start_server <gpus> <logfile> <command...>
    local gpus="$1" logfile="$2"; shift 2
    CUDA_VISIBLE_DEVICES="$gpus" setsid "$@" > "$logfile" 2>&1 &
    SERVER_PGID=$!
    echo "Waiting for vLLM (log: $logfile)..."
    until curl -sf "http://localhost:${VLLM_PORT}/health" > /dev/null 2>&1; do
        kill -0 "$SERVER_PGID" 2>/dev/null || { echo "vLLM exited; see $logfile" >&2; tail -n 30 "$logfile" >&2; exit 1; }
        sleep 5
    done
    echo "vLLM ready after ${SECONDS}s."
}
stop_server() {
    [[ -n "$SERVER_PGID" ]] || return 0
    echo "Stopping vLLM server..."
    kill -TERM -- "-$SERVER_PGID" 2>/dev/null || true
    for _ in $(seq 60); do kill -0 -- "-$SERVER_PGID" 2>/dev/null || break; sleep 2; done
    kill -KILL -- "-$SERVER_PGID" 2>/dev/null || true
    SERVER_PGID=""
    sleep 10   # let GPU memory drain
}
MASTER_PGID=""
start_master() {
    setsid mooncake_master --rpc_port "$MOONCAKE_PORT" > "$LOG_DIR/mooncake_master_n$NODE_RANK.log" 2>&1 &
    MASTER_PGID=$!
    until (exec 3<>"/dev/tcp/127.0.0.1/$MOONCAKE_PORT") 2>/dev/null; do
        kill -0 "$MASTER_PGID" 2>/dev/null || { echo "mooncake_master exited; see $LOG_DIR/mooncake_master_n$NODE_RANK.log" >&2; exit 1; }
        sleep 1
    done
    echo "mooncake_master ready."
}
stop_master() {
    [[ -n "$MASTER_PGID" ]] || return 0
    kill -TERM -- "-$MASTER_PGID" 2>/dev/null || true
    sleep 2
    kill -KILL -- "-$MASTER_PGID" 2>/dev/null || true
    MASTER_PGID=""
}
GPUMEM_PID=""
cleanup() { [[ -z "$GPUMEM_PID" ]] || kill "$GPUMEM_PID" 2>/dev/null; stop_server; stop_master; }
trap cleanup EXIT

start_hidden_state_server() {  # mooncake_master + the hidden-state vLLM on VLLM_GPUS (train only; stopped at exit)
    use_env vllm_fork
    # NODE-LOCAL kernel caches for the server (2026-11-17, job 96611: `OSError: [Errno 116] Stale file handle` reading a Triton kernel from the shared $SCRATCH cache while the other node
    # and the other DP worker compiled into it; the same failure Vista had). /tmp is local to each node; the shared cache (about 2 GB) seeds it so the warm kernels are not recompiled.
    local hs_cache="/tmp/${USER}_hs_cache_${SLURM_JOB_ID:-nojob}" d
    mkdir -p "$hs_cache"
    # 2026-12-05: the shared `vllm` cache (10 GB: compile artifacts) is NOT copied any more. Copying it from /scratch took >30 min on one node (smoke job 123125: node 0 still in `cp -a` after 10 min, GPUs idle, job doomed).
    # vLLM recompiles in about 30 s (init engine reported `compilation: 28.76 s`); triton and flashinfer (about 150 MB) are still seeded.
    for d in triton flashinfer; do
        [[ -e "$hs_cache/$d" ]] || { [[ -d "$PROJECT_ROOT/cache/$d" ]] && cp -a "$PROJECT_ROOT/cache/$d" "$hs_cache/$d" 2>/dev/null; } || mkdir -p "$hs_cache/$d"
    done
    mkdir -p "$hs_cache/vllm" "$hs_cache/inductor"
    export TRITON_CACHE_DIR="$hs_cache/triton" VLLM_CACHE_ROOT="$hs_cache/vllm" FLASHINFER_WORKSPACE_BASE="$hs_cache/flashinfer" TORCHINDUCTOR_CACHE_DIR="$hs_cache/inductor"
    echo "server caches (node-local, seeded from the shared ones): $hs_cache"
    start_master
    # TP=1 + DP + expert parallelism: the fork's Grug GPU path raises "GrugMoE expert-parallel GPU serving requires tensor_parallel_size=1" otherwise.
    # launch_vllm.py comes from $SPEC_DIR (the grug-dspark-gate branch): it falls back to config.json for the layer count (AutoConfig does not know grug_moe).
    # shellcheck disable=SC2086  # TARGET_LAYER_IDS is intentionally word-split
    start_server "$VLLM_GPUS" "$LOG_DIR/hs_vllm_n$NODE_RANK.log" \
        python "$SPEC_DIR/scripts/launch_vllm.py" train "$MODEL" \
        --hidden-states-backend mooncake \
        --mooncake-master "127.0.0.1:$MOONCAKE_PORT" --mooncake-protocol tcp \
        --mooncake-global-segment-gib "$MOONCAKE_GLOBAL_GIB" --mooncake-local-buffer-gib "$MOONCAKE_LOCAL_GIB" \
        --target-layer-ids $TARGET_LAYER_IDS \
        -- --tensor-parallel-size 1 --data-parallel-size "$NUM_VLLM_GPUS" --enable-expert-parallel --port "$VLLM_PORT" \
        --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization "$GPU_MEM_UTIL"
}

# W&B pre-flight: the trainer only imports and logs in at its first log call, so a bad login or entity would crash a
# train job that waited hours for a gb node. Check once, on the CPU, and fall back to offline logging instead of failing.
wandb_preflight() {
    [[ "$LOGGER" == *wandb* ]] || return 0
    use_env speculators
    if timeout 90 python - <<'PY'
import os, sys
try:
    import wandb
    viewer = wandb.Api(timeout=30).viewer
    allowed = {viewer.username, *(getattr(viewer, "teams", None) or [])}
    if os.environ["WANDB_ENTITY"] not in allowed:
        sys.exit(f"entity {os.environ['WANDB_ENTITY']!r} is not one of this login's entities {sorted(allowed)}")
except SystemExit:
    raise
except Exception as e:  # no key, no network, bad credentials ...
    sys.exit(f"W&B check failed: {type(e).__name__}: {str(e)[:150]}")
PY
    then echo "W&B ok: entity $WANDB_ENTITY, project $WANDB_PROJECT, run $RUN_NAME"
    else
        export WANDB_MODE=offline
        echo "WARNING: W&B is not usable from this node; logging OFFLINE under $LOG_DIR/tracker (upload later: wandb sync <run dir>)" >&2
    fi
}

stage_train() {
    [[ -d "$DATA_DIR" && -f "$DATA_DIR/state.json" && -f "$DATA_DIR/token_freq.pt" ]] || {
        echo "missing or unfinished dataset $DATA_DIR (needs state.json and token_freq.pt): build it with the Datakit command, see NOTES.md" >&2; exit 1; }
    use_env speculators
    # The checkout the env imports (its editable install points at $PROJECT_ROOT/speculators) must carry the Grug patch (branch grug-dspark-gate):
    # speculators.utils.hf_configs exists only there. Fail here, in seconds, rather than after the server has loaded 134 GB.
    python -c "import speculators, sys; p = speculators.__file__; print('speculators from', p); import speculators.utils.hf_configs" 2>/dev/null \
        && python -c "import speculators, sys; sys.exit(0 if speculators.__file__.startswith('$SPEC_DIR') else 1)" \
        || { echo "the env's speculators is not the Grug-patched checkout at $SPEC_DIR (branch grug-dspark-gate): git -C $SPEC_DIR switch grug-dspark-gate" >&2; exit 1; }
    echo "=== Step 1: Launching hidden-state vLLM server (Grug, TP=1 x DP=$NUM_VLLM_GPUS x EP) ==="
    start_hidden_state_server
    echo "=== Step 2: Training ==="
    # 2026-12-06: GPU memory per GPU and per process every 30 s (job 123306 hit a CUDA OOM on a trainer GPU where ~51 GiB was held by something other than the trainer process).
    ( while true; do echo "--- $(date +%T)"; nvidia-smi --query-gpu=index,memory.used,memory.total --format=csv,noheader; nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_memory,process_name --format=csv,noheader; sleep 30; done ) > "$LOG_DIR/gpumem_n$NODE_RANK.log" 2>&1 &
    GPUMEM_PID=$!
    use_env speculators
    # No --save-best: with it the trainer writes NO mid-epoch checkpoints (only at the end of an epoch). --checkpoint-freq 0.1 saves every 10% of
    # the epoch and a rerun of this stage resumes from the last one. --checkpoint-layout step keeps them as checkpoint-<step>/ (written
    # atomically, newest $SAVE_TOTAL_LIMIT kept) so a kill during a save cannot destroy the only copy.
    wandb_preflight
    echo "Metric logging: ${LOGGER:-none}${LOGGER:+ (entity $WANDB_ENTITY, project $WANDB_PROJECT, run $RUN_NAME)}"
    # shellcheck disable=SC2086
        # 2026-12-05: join_timeout (default 600 s) is how long a node waits for the other to start torchrun. The nodes finish vLLM start-up up to ~10 min apart on a busy /scratch (smoke job 123231: RendezvousTimeoutError); `timeout=` is only the store timeout.
    CUDA_VISIBLE_DEVICES="$TRAIN_GPUS" torchrun \
        --nnodes 2 --nproc_per_node "$NUM_TRAIN_GPUS" --node_rank "$NODE_RANK" \
        --rdzv_backend c10d --rdzv_endpoint "$RDZV_HOST:29500" --rdzv_id grugfull --rdzv_conf timeout=1800,read_timeout=900,join_timeout=3600 \
        -m speculators.train \
        --verifier-name-or-path "$MODEL" \
        --speculator-type "$SPECULATOR_TYPE" \
        --data-path "$DATA_DIR" \
        --vllm-endpoint "http://localhost:${VLLM_PORT}/v1" \
        --hidden-states-backend mooncake \
        --mooncake-master "127.0.0.1:$MOONCAKE_PORT" --mooncake-protocol tcp \
        --mooncake-global-segment-gib "$MOONCAKE_GLOBAL_GIB" --mooncake-local-buffer-gib "$MOONCAKE_LOCAL_GIB" \
        --save-path "$CKPT_DIR" \
        ${DRAFT_CONFIG:+--draft-config "$DRAFT_CONFIG"} \
        --draft-vocab-size "$DRAFT_VOCAB_SIZE" \
        --mask-token-id "$MASK_TOKEN_ID" \
        --epochs "$EPOCHS" \
        --lr "$LR" \
        --total-seq-len "$SEQ_LENGTH" \
        --block-size "$BLOCK_SIZE" \
        --max-anchors "$MAX_ANCHORS" \
        --target-layer-ids $TARGET_LAYER_IDS \
        --markov-rank "$MARKOV_RANK" \
        --markov-head-type "$MARKOV_HEAD_TYPE" \
        --enable-confidence-head \
        --confidence-head-with-markov \
        --loss-fn "$LOSS_FN" \
        --confidence-head-alpha "$CONFIDENCE_HEAD_ALPHA" \
        --checkpoint-freq "$CKPT_FREQ" \
        --checkpoint-layout step --save-total-limit "$SAVE_TOTAL_LIMIT" \
        --on-missing generate \
        "${LOGGER_ARGS[@]}" \
        "${TRAIN_EXTRA[@]}"
    echo "Done. Checkpoints saved to $CKPT_DIR/"
}

for s in "${STAGES[@]}"; do "stage_$s"; done
upload_after_training "${STAGES[@]}"   # uploads the drafter when this job trained and HF_REPO is set (settings.sh)
echo "Stages finished: ${STAGES[*]}"
