# DSpark drafter for Dr. Doom (open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.21-dr-doom), trained FROM SCRATCH on the 10/05 Datakit SFT mix (datakit_sft_1005: 216 sources, 21.24M rows, 188.7B tokens clipped to 32,768) in ITW / Original mode (the dataset's own replies, no regeneration), on TACC Horizon.
# Architecture = the layers6-taps5 drafters (6 Grug layers, FFN 7,936, taps 2/7/12/17/22, block 8, Markov rank 1024, 32k draft vocabulary built from this dataset's token_freq.pt), so it compares with the Datakit-orig 24h drafter.
# Data: built on Vista by pipelines/data_curation (experiments/datakit_1005), rsynced to DATA_DIR. 24 h = plain job wall-hours (no regeneration credit): the schedule length is MAX_STEPS (default below) with the LR schedule of the 09.21 run (382,747 steps, one epoch of ~46B tokens), NOT of the 188.7B-token epoch; the run is stopped by hand at 24 h.
# Self-contained. Sourced after env.sh (needs PROJECT_ROOT and EXP_DIR). Overridable from the environment: WORK_DIR, DATA_DIR, MAX_STEPS, SMOKE, RUN_NAME, LOGGER.
SPEC_DIR=${SPEC_DIR:-$PROJECT_ROOT/speculators}   # branch grug-dspark-gate (the launcher checks it)
MODEL="open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.21-dr-doom"
SEQ_LENGTH=${SEQ_LENGTH:-32768}                  # the dataset's clip length AND the trainer's --total-seq-len
WORK_DIR=${WORK_DIR:-$PROJECT_ROOT/runs/grug_dspark_drdoom_layers6-taps5_datakit-sft-1005-orig}
DATA_DIR=${DATA_DIR:-/scratch/09749/atutej/marin_datakit_1005/dataset}   # 10/05 dataset (rsynced from Vista); the trainer writes its d2t/t2d vocabulary cache here, so check that write location when the data arrives
CKPT_DIR="$WORK_DIR/checkpoints"
LOG_DIR="$WORK_DIR/logs"
VLLM_PORT=8000
MAX_MODEL_LEN=$((SEQ_LENGTH + 1024))             # the server must accept a full row
MOONCAKE_PORT=50051                              # hidden states move through Mooncake's in-RAM store (per node), not files
MOONCAKE_GLOBAL_GIB=${MOONCAKE_GLOBAL_GIB:-32}  # a 32,768-token row is 5 taps + final = 6 x 2,560 x bf16 x 32,768 = 1.0 GB: 32 / 16 GiB hold tens of rows (Vista's values; Horizon nodes have 1.7 TB RAM)
MOONCAKE_LOCAL_GIB=${MOONCAKE_LOCAL_GIB:-16}
GPU_MEM_UTIL=0.9

# ---- training (the layers6-taps5 recipe) ----
SPECULATOR_TYPE="dspark"
EPOCHS=1
LR=3e-4
BLOCK_SIZE=8
MAX_ANCHORS=${MAX_ANCHORS:-12288}
DRAFT_CONFIG="$EXP_DIR/draft_config.json"        # 6 layers, FFN 7,936, partial_rotary_factor 0.5
TARGET_LAYER_IDS="2 7 12 17 22"                  # of the target's 26 layers; launch_vllm.py appends the final output (26)
DRAFT_VOCAB_SIZE=32000                           # built by the trainer from DATA_DIR/token_freq.pt (summed counts of both sources)
MASK_TOKEN_ID=128004
MARKOV_RANK=1024
MARKOV_HEAD_TYPE="vanilla"
LOSS_FN='{"ce": 0.1, "tv": 0.9}'
CONFIDENCE_HEAD_ALPHA=1.0
# Held-out fraction: exactly the validation shard of the mix (manifest.json).
TRAIN_DATA_RATIO=${TRAIN_DATA_RATIO:-$(python3 -c "import json,sys; print(json.load(open('$DATA_DIR/manifest.json'))['train_data_ratio'])" 2>/dev/null || echo 0.999)}   # TODO: the 10/05 manifest may not carry train_data_ratio (falls back to 0.999); validation = LAST rows, positional: check the shard order once the dataset has arrived
MAX_STEPS=${MAX_STEPS:-382747}                  # = the steps of the 09.21 Datakit-orig run (one epoch of its ~46B tokens, 382,747 steps): the LR schedule matches that recipe. The run is STOPPED BY HAND at 24 h (~75k steps at ~1.15 s/step, startup ~0.3 h per job counts toward the 24 h); it never reaches this step. A smoke test sets MAX_STEPS=10.
SAVE_TOTAL_LIMIT=${SAVE_TOTAL_LIMIT:-0}          # 0 = KEEP EVERY step checkpoint (from the resume at step 7,752 on; the first segment ran with 3, so steps 408-6,528 are gone). 3 GB each, one per 408 steps (about 8 min): about 22 GB per hour of training.
CKPT_FREQ=${CKPT_FREQ:-0.001}                    # a checkpoint every 0.1% of the epoch (about 409 steps, about 8 min)
SMOKE=${SMOKE:-0}                                # SMOKE=1: no W&B, no upload

# ---- metric logging ----
if [[ "$SMOKE" == 1 ]]; then LOGGER=${LOGGER-}; else LOGGER=${LOGGER-wandb}; fi
RUN_NAME=${RUN_NAME:-$(basename "$EXP_DIR")}
export WANDB_ENTITY=atutej WANDB_PROJECT=marin_speculator
[[ -f "$PROJECT_ROOT/../keys.env" ]] && { set -a; source "$PROJECT_ROOT/../keys.env"; set +a; }   # WANDB_API_KEY, HF_TOKEN (never printed)
LOGGER_ARGS=()
if [[ -n "$LOGGER" ]]; then LOGGER_ARGS=(--logger "$LOGGER" --run-name "$RUN_NAME" --log-dir "$LOG_DIR/tracker"); fi
# Loader workers PER TRAINER RANK. The 10/05 dataset (938 shards, 3 TB) starts workers at ~75 s per pair (smoke job 123161: ~14 of 96 after 10 min), so 48 would take about an hour before the first step; the mix run (smaller dataset) used 48.
NUM_WORKERS=${NUM_WORKERS:-48}
TRAIN_EXTRA=(--train-data-ratio "$TRAIN_DATA_RATIO" --draft-layer-type grug --grug-qk-mult 1.75 --num-workers "$NUM_WORKERS" --prefetch-factor 2)
[[ -z "$MAX_STEPS" ]] || TRAIN_EXTRA+=(--max-steps "$MAX_STEPS")

# ---- upload (by hand once the run is stopped: HF_REPO=auto bash horizon/run_2node_ddp.sh upload) ----
HF_REPO=${HF_REPO-}
HF_NAMESPACE=${HF_NAMESPACE:-}
HF_PRIVATE=${HF_PRIVATE:-false}
if [[ "$HF_REPO" == auto ]]; then HF_REPO="${HF_NAMESPACE:+$HF_NAMESPACE/}$RUN_NAME-${HF_DATE:-$(date +%Y%m%d)}"; fi
HF_DESCRIPTION="DSpark drafter (6 Grug-style layers, FFN 7,936, 32,000-token draft vocabulary from the 10/05 Datakit SFT mix's token frequencies, taps on target layers 2, 7, 12, 17 and 22, block size 8, Markov rank 1024) for open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.21-dr-doom, trained from scratch on the 10/05 Datakit SFT mix's own replies (no regeneration) for 24 h."

# ---- envs: activate by hand (PATH + the env's activate.d hooks); on Horizon the serving env is `vllm_fork` ----
_BASE_PATH="$PATH"
use_env() {
    unset CUDA_HOME _VLLM_OLD_PATH
    export CONDA_PREFIX="$PROJECT_ROOT/envs/$1" PATH="$PROJECT_ROOT/envs/$1/bin:$_BASE_PATH"
    set +u; for _f in "$CONDA_PREFIX"/etc/conda/activate.d/*.sh; do [[ -f "$_f" ]] && source "$_f"; done; set -u
}
# Node-local Triton/Inductor caches for the trainer (two nodes compiling into one shared cache hit `Stale file handle` on Vista, job 1120063), expandable segments (OOM fix of the 10-layer run).
torchrun() {
    local d="/tmp/${USER}_mix_cache_${SLURM_JOB_ID:-nojob}"; mkdir -p "$d/triton" "$d/inductor"
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TRITON_CACHE_DIR="$d/triton" TORCHINDUCTOR_CACHE_DIR="$d/inductor" command torchrun "$@"
}
