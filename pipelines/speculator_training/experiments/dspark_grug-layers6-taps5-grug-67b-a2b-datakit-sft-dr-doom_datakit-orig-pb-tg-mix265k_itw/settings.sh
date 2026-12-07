# DSpark drafter for Dr. Doom (open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.21-dr-doom), trained FROM SCRATCH on a 530,000-row mix: 265,000 uniform random rows of 09.21 Datakit-orig (Original mode, training shards only) + 265,000 uniform random rows of PB-TG (Dr. Doom's own /think replies), shuffled (datakit_pb_mix265k, built by pipelines/datakit_pb_mix/build_mix.py), on TACC Horizon.
# Architecture = the layers6-taps5 drafters (6 Grug layers, FFN 7,936, taps 2/7/12/17/22, block 8, Markov rank 1024, 32k draft vocabulary built from the mix's token_freq.pt), same recipe as the Datakit-orig and PB-TG drafters.
# One epoch of the mix (about 3.9B tokens, about 32.6k steps, about 11 h at 1.15-1.3 s/step; with the PB-TG regeneration charged on paper (265,000 rows, about 12.8 h) and about 0.4 h of startup this is the 24 h effective budget), the learning-rate schedule is that of the 46B-token Datakit-orig run (SCHEDULER_TOTAL_STEPS = 382,747: 1% warmup, linear decay over 382,747 steps, the horizon of every 6-layer run), NOT shortened to the mix's epoch; MAX_STEPS stays empty (the run ends with its epochs). A checkpoint every CKPT_STEPS steps, all kept.
# Self-contained. Sourced after env.sh (needs PROJECT_ROOT and EXP_DIR). Overridable from the environment: WORK_DIR, DATA_DIR, MAX_STEPS, SMOKE, RUN_NAME, LOGGER.
SPEC_DIR=${SPEC_DIR:-$PROJECT_ROOT/speculators}   # branch grug-dspark-gate (the launcher checks it)
MODEL="open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.21-dr-doom"
SEQ_LENGTH=${SEQ_LENGTH:-32768}                  # the dataset's clip length AND the trainer's --total-seq-len
WORK_DIR=${WORK_DIR:-$PROJECT_ROOT/runs/grug_dspark_drdoom_layers6-taps5_datakit-orig-pb-tg-mix265k}
DATA_DIR=${DATA_DIR:-/scratch/09749/atutej/spec_data/datakit_pb_mix265k}   # the mix; the trainer writes its d2t/t2d vocabulary cache here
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
TRAIN_DATA_RATIO=${TRAIN_DATA_RATIO:-$(python3 -c "import json; print(json.load(open('$DATA_DIR/manifest.json'))['train_data_ratio'])" 2>/dev/null || echo 0.999)}   # the last 0.1% of the shuffled rows (530 rows) is the validation split
MAX_STEPS=${MAX_STEPS:-}                         # empty: the run ends after EPOCHS epochs of the mix; a smoke test sets MAX_STEPS=10.
SCHEDULER_TOTAL_STEPS=${SCHEDULER_TOTAL_STEPS:-382747}   # LR horizon = the steps of the 46B-token Datakit-orig epoch (382,747), so the LR anneals as in that run, whatever the mix size
SAVE_TOTAL_LIMIT=${SAVE_TOTAL_LIMIT:-0}          # 0 = KEEP EVERY checkpoint (3.2 GB each)
CKPT_STEPS=${CKPT_STEPS:-1000}                 # one checkpoint every CKPT_STEPS steps (about 20 min), at local steps CKPT_STEPS, 2 x CKPT_STEPS, ...: equally spaced from step 0 and unchanged by a resume (the trainer saves at local_step % interval == 0)
# The trainer takes a FRACTION of the epoch (interval = round(len(train_loader) * CKPT_FREQ)); the epoch length is estimated from the manifest (tokens kept / 120,200 tokens per step, the Datakit-orig packing rate: 45.99B tokens = 382,747 steps).
EPOCH_STEPS_EST=${EPOCH_STEPS_EST:-$(python3 -c "import json; print(round(json.load(open('$DATA_DIR/manifest.json'))['totals']['tokens_kept'] / 120200))")}   # about 23k
CKPT_FREQ=${CKPT_FREQ:-$(python3 -c "print(f'{$CKPT_STEPS / $EPOCH_STEPS_EST:.9f}')")}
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
TRAIN_EXTRA=(--train-data-ratio "$TRAIN_DATA_RATIO" --draft-layer-type grug --grug-qk-mult 1.75 --scheduler-total-steps "$SCHEDULER_TOTAL_STEPS" --num-workers "$NUM_WORKERS" --prefetch-factor 2)
[[ -z "$MAX_STEPS" ]] || TRAIN_EXTRA+=(--max-steps "$MAX_STEPS")

# ---- upload (by hand once the run is stopped: HF_REPO=auto bash horizon/run_2node_ddp.sh upload) ----
HF_REPO=${HF_REPO-}
HF_NAMESPACE=${HF_NAMESPACE:-}
HF_PRIVATE=${HF_PRIVATE:-false}
if [[ "$HF_REPO" == auto ]]; then HF_REPO="${HF_NAMESPACE:+$HF_NAMESPACE/}$RUN_NAME-${HF_DATE:-$(date +%Y%m%d)}"; fi
HF_DESCRIPTION="DSpark drafter (6 Grug-style layers, FFN 7,936, 32,000-token draft vocabulary from the Datakit-orig + PB-TG mix's token frequencies, taps on target layers 2, 7, 12, 17 and 22, block size 8, Markov rank 1024) for open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.21-dr-doom, trained from scratch for one epoch on a 530,000-row mix of 265,000 Datakit-orig rows (own replies) and 265,000 PB-TG rows (Dr. Doom regenerated)."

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
