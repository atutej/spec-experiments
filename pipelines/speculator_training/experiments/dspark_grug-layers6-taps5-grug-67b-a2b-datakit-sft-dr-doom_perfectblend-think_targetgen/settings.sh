# Dr. Doom TARGETGEN data from Open-PerfectBlend only, rendered with the `Reasoning: /think` header (data/perfectblend_think_seq32768, 1,358,785 rows): this file holds the REGENERATION settings; the training
# settings are added when the row count is fixed (see NOTES.md). Horizon. Sourced after env.sh (needs PROJECT_ROOT and EXP_DIR). Overridable from the environment: REGEN_ROWS, WORK_DIR, PARTS_DIR, REGEN_SEED.
MODEL="open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.21-dr-doom"
SEQ_LENGTH=${SEQ_LENGTH:-32768}
SOURCE_DATA="$PROJECT_ROOT/data/perfectblend_think_seq${SEQ_LENGTH}"   # READ ONLY here
WORK_DIR=${WORK_DIR:-$PROJECT_ROOT/runs/grug_dspark_drdoom_grug6t5_perfectblend_think_targetgen}
PARTS_DIR=${PARTS_DIR:-$WORK_DIR/regen_parts}
DATA_DIR="$WORK_DIR/data"
LOG_DIR="$WORK_DIR/logs"
VLLM_PORT=8000
REGEN_ROWS=${REGEN_ROWS:-0}
REGEN_SEED=${REGEN_SEED:-0}
REGEN_CONCURRENCY=${REGEN_CONCURRENCY:-512}          # requests in flight per node (= the server's --max-num-seqs)
REGEN_MODEL_LEN=$SEQ_LENGTH
REGEN_MAX_NEW_TOKENS=${REGEN_MAX_NEW_TOKENS:-32768}  # per assistant turn; the row's 32,768-token window is the real limit
GPU_MEM_UTIL=0.9
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
_BASE_PATH="$PATH"
use_env() {
    unset CUDA_HOME _VLLM_OLD_PATH
    export CONDA_PREFIX="$PROJECT_ROOT/envs/$1" PATH="$PROJECT_ROOT/envs/$1/bin:$_BASE_PATH"
    set +u; for _f in "$CONDA_PREFIX"/etc/conda/activate.d/*.sh; do [[ -f "$_f" ]] && source "$_f"; done; set -u
}

# ---- training (the layers6-taps5 recipe, as the BigMix-TG run), from random initialisation, ONE epoch over the merged rows ----
SPEC_DIR=${SPEC_DIR:-$PROJECT_ROOT/speculators}   # branch grug-dspark-gate (the launcher checks it)
CKPT_DIR="$WORK_DIR/checkpoints"
MAX_MODEL_LEN=$((SEQ_LENGTH + 1024))
MOONCAKE_PORT=50051
MOONCAKE_GLOBAL_GIB=${MOONCAKE_GLOBAL_GIB:-32}
MOONCAKE_LOCAL_GIB=${MOONCAKE_LOCAL_GIB:-16}
SPECULATOR_TYPE="dspark"
EPOCHS=1
LR=3e-4
BLOCK_SIZE=8
MAX_ANCHORS=${MAX_ANCHORS:-12288}
DRAFT_CONFIG="$EXP_DIR/draft_config.json"        # 6 layers, FFN 7,936, partial_rotary_factor 0.5
TARGET_LAYER_IDS="2 7 12 17 22"
DRAFT_VOCAB_SIZE=32000                           # NEW vocabulary: built by the merge from the regenerated text (d2t/t2d are written into DATA_DIR and read from there by the trainer)
MASK_TOKEN_ID=128004
MARKOV_RANK=1024
MARKOV_HEAD_TYPE="vanilla"
LOSS_FN='{"ce": 0.1, "tv": 0.9}'
CONFIDENCE_HEAD_ALPHA=1.0
TRAIN_DATA_RATIO=0.995                           # 0.5% held out for validation (the targetgen convention)
MAX_STEPS=${MAX_STEPS:-}
SAVE_TOTAL_LIMIT=${SAVE_TOTAL_LIMIT:-3}          # the epoch-end checkpoint (epoch0_end) is never pruned
CKPT_FREQ=${CKPT_FREQ:-0.02}
SMOKE=${SMOKE:-0}
if [[ "$SMOKE" == 1 ]]; then LOGGER=${LOGGER-}; else LOGGER=${LOGGER-wandb}; fi
RUN_NAME=${RUN_NAME:-$(basename "$EXP_DIR")}
export WANDB_ENTITY=atutej WANDB_PROJECT=marin_speculator
[[ -f "$PROJECT_ROOT/../keys.env" ]] && { set -a; source "$PROJECT_ROOT/../keys.env"; set +a; }
LOGGER_ARGS=()
if [[ -n "$LOGGER" ]]; then LOGGER_ARGS=(--logger "$LOGGER" --run-name "$RUN_NAME" --log-dir "$LOG_DIR/tracker"); fi
TRAIN_EXTRA=(--train-data-ratio "$TRAIN_DATA_RATIO" --draft-layer-type grug --grug-qk-mult 1.75 --scheduler-total-steps 382747 --num-workers 48 --prefetch-factor 2)   # LR horizon 382,747 steps as every 6-layer run
[[ -z "$MAX_STEPS" ]] || TRAIN_EXTRA+=(--max-steps "$MAX_STEPS")
HF_REPO=${HF_REPO-}
HF_NAMESPACE=${HF_NAMESPACE:-}
HF_PRIVATE=${HF_PRIVATE:-false}
HF_DESCRIPTION="DSpark drafter (6 Grug-style layers) for open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.21-dr-doom trained on Open-PerfectBlend prompts with the target's own /think replies."
# Node-local Triton/Inductor caches for the trainer (two nodes compiling into one shared cache hit `Stale file handle` on Vista, job 1120063), expandable segments (OOM fix of the 10-layer run).
torchrun() {
    local d="/tmp/${USER}_mix_cache_${SLURM_JOB_ID:-nojob}"; mkdir -p "$d/triton" "$d/inductor"
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TRITON_CACHE_DIR="$d/triton" TORCHINDUCTOR_CACHE_DIR="$d/inductor" command torchrun "$@"
}
