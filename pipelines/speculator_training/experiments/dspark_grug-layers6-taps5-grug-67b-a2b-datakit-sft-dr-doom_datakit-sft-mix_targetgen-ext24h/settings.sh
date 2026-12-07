# CONTINUATION of the Datakit-TG drafter for Dr. Doom (6 Grug layers, taps 2/7/12/17/22, block 8, Markov rank 1024): resumes the epoch-end checkpoint of the 281k run (step 22,472, ~18.9 h effective)
# on ~75k MORE regenerated rows (random unused parts of the same 400k regeneration) for one more epoch of them (~6,000 steps), to reach ~24 h effective: regeneration of the rows used + training time.
# The 32k draft vocabulary is the checkpoint's own (d2t/t2d taken from its model.safetensors, passed to the trainer with --d2t-path/--t2d-path and written into the data folder by the merge).
# Optimizer, scheduler (horizon 382,747 steps) and weights come from checkpoints/0 (epoch 0, end of epoch); EPOCHS=2 makes the trainer run epoch 1 on the new data. See NOTES.md.
# Sourced after env.sh (needs PROJECT_ROOT and EXP_DIR). Overridable from the environment: WORK_DIR, DATA_DIR, MAX_STEPS, SMOKE, RUN_NAME, LOGGER.
SPEC_DIR=${SPEC_DIR:-$PROJECT_ROOT/speculators}   # branch grug-dspark-gate (the launcher checks it)
MODEL="open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.21-dr-doom"
SEQ_LENGTH=${SEQ_LENGTH:-32768}                  # the dataset's clip length AND the trainer's --total-seq-len
WORK_DIR=${WORK_DIR:-$PROJECT_ROOT/runs/grug_dspark_drdoom_grug6t5_datakit_targetgen_ext}
DATA_DIR=${DATA_DIR:-$WORK_DIR/data_ext}             # the ~75k new rows, merged by horizon/build_data.sbatch with the checkpoint's vocabulary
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
EPOCHS=2                                         # resume from epoch 0 (checkpoints/0): epoch 1 = the new rows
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
# Held-out fraction: exactly the validation shard of the mix (manifest.json written by build_mix.py).
TRAIN_DATA_RATIO=0.995                           # 0.5% of the new rows held out for validation (the targetgen convention)
MAX_STEPS=${MAX_STEPS:-}                         # empty: one full epoch, learning rate decayed over it (the real run). A smoke test sets MAX_STEPS=10.
SAVE_TOTAL_LIMIT=${SAVE_TOTAL_LIMIT:-0}          # 0 = keep every step checkpoint (3 GB each; the epoch of the new rows is about 6,000 steps)
CKPT_FREQ=${CKPT_FREQ:-0.1}                      # a checkpoint every 10% of the epoch (about 600 steps)
SMOKE=${SMOKE:-0}                                # SMOKE=1: no W&B, no upload

# ---- metric logging ----
if [[ "$SMOKE" == 1 ]]; then LOGGER=${LOGGER-}; else LOGGER=${LOGGER-wandb}; fi
RUN_NAME=${RUN_NAME:-$(basename "$EXP_DIR")}
export WANDB_ENTITY=atutej WANDB_PROJECT=marin_speculator
[[ -f "$PROJECT_ROOT/../keys.env" ]] && { set -a; source "$PROJECT_ROOT/../keys.env"; set +a; }   # WANDB_API_KEY, HF_TOKEN (never printed)
LOGGER_ARGS=()
if [[ -n "$LOGGER" ]]; then LOGGER_ARGS=(--logger "$LOGGER" --run-name "$RUN_NAME" --log-dir "$LOG_DIR/tracker"); fi
MAPS_DIR="$WORK_DIR/inputs/maps"                  # d2t/t2d extracted from the checkpoint (build_data.sbatch checks them against the merge output)
TRAIN_EXTRA=(--train-data-ratio "$TRAIN_DATA_RATIO" --draft-layer-type grug --grug-qk-mult 1.75 --scheduler-total-steps 382747 --d2t-path "$MAPS_DIR/d2t-32000.npy" --t2d-path "$MAPS_DIR/t2d-32000.npy" --num-workers 48 --prefetch-factor 2)
[[ -z "$MAX_STEPS" ]] || TRAIN_EXTRA+=(--max-steps "$MAX_STEPS")

# ---- upload (by hand once the run is stopped: HF_REPO=auto bash horizon/run_2node_ddp.sh upload) ----
HF_REPO=${HF_REPO-}
HF_NAMESPACE=${HF_NAMESPACE:-}
HF_PRIVATE=${HF_PRIVATE:-false}
if [[ "$HF_REPO" == auto ]]; then HF_REPO="${HF_NAMESPACE:+$HF_NAMESPACE/}$RUN_NAME-${HF_DATE:-$(date +%Y%m%d)}"; fi
HF_DESCRIPTION="DSpark drafter (6 Grug-style layers, FFN 7,936, 32,000-token draft vocabulary built from the combined data, taps on target layers 2, 7, 12, 17 and 22, block size 8, Markov rank 1024) for open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.21-dr-doom, trained from scratch on the Datakit SFT mixture's own replies plus Dr. Doom's own replies to BigMix prompts (natural proportions, about 46.0B + 3.2B tokens), stopped at 24 h of effective time."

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

# Reproducing this run from a clone (every input is made by a script in this repo; submit each horizon/ or vista/ *.sbatch from its experiment folder, or set EXP_DIR):
#  1. The Datakit dataset (token ids + loss masks of the SFT mixture): ../dspark_grug-67b-a2b-datakit-sft_datakit-sft-mix_itw/data (fetch, stats, select, write; needs the datakit env,
#     tools/datakit_env/setup_datakit_env.sh). Its scripts still hard-code /scratch/09749 paths (left as is by decision), so on another machine they need the same edit as the folders below.
#  2. Target regeneration of 800 parts (2 shards x 400 x 500 rows): ../dspark_grug-67b-a2b-datakit-sft-dr-doom_datakit-sft-mix_targetgen/vista/run_regen.sbatch -> runs/grug_dspark_drdoom_targetgen/regen_parts.
#  3. The 281k run: ../dspark_grug-layers6-taps5-..._datakit-sft-mix_targetgen: data/select_parts.py (281 parts per shard -> inputs/subset_parts.json), merge, vista/run_train.sbatch -> its checkpoint (CKPT0 here).
#  4. This run: data/select_ext_parts.py (75 of the 238 parts step 3 did not use), horizon/build_data.sbatch (merge, vocabulary from CKPT0), horizon/run_train.sbatch.
# SPEC_DATA_281K (the step-3 dataset, default <workspace>/../spec_data/datakit_tg) is the merged dataset of step 3, used only to check that the vocabulary maps are identical.
