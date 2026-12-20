# Matched regeneration of Datakit and Open-PerfectBlend: every sampled row gets its ORIGINAL conversation (rho = 0) and a TARGET-REGENERATED one (rho = 1, all assistant turns).
# Sourced (after spec-experiments/env.sh) by run_regen.sh and regen.sbatch. Everything is overridable from the environment; launch.sh sets the ones you pass as flags.
_MR="${MATCHED_REGEN_DIR:?set MATCHED_REGEN_DIR (launch.sh does)}"
SOURCE=${SOURCE:?set SOURCE to a name in sources/}
ROWS=${ROWS:?set ROWS (number of rows to regenerate)}
SEED=${SEED:-1}                                        # which rows are sampled + the per-request sampling seed (new, so it does not replay the earlier seed-0 generations)
RUN_TAG=${RUN_TAG:-run}
MODEL="open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.21-dr-doom"
SEQ_LENGTH=${SEQ_LENGTH:-32768}
[[ -f "$_MR/sources/$SOURCE.sh" ]] || { echo "unknown SOURCE=$SOURCE (see sources/)" >&2; exit 2; }
source "$_MR/sources/$SOURCE.sh"                       # defines SOURCE_DATA (and records how the source was built and which header its rows carry)
TRAIN_RATIO=${TRAIN_RATIO:-1.0}                        # sample from ALL rows (no validation hold-out: this is a data-building run, not a training run)
RUN_DIR=${RUN_DIR:-$PROJECT_ROOT/runs/matched_regen/${SOURCE}_${RUN_TAG}}
PARTS_DIR="$RUN_DIR/regen_parts"                       # resumable: parts already here are skipped
PAIRED_DIR="$RUN_DIR/paired"                           # the HuggingFace dataset (save_to_disk) with orig and regenerated rows side by side
LOG_DIR="$RUN_DIR/logs"
VLLM_PORT=8000
REGEN_CONCURRENCY=${REGEN_CONCURRENCY:-512}            # requests in flight per node (= the server's --max-num-seqs)
REGEN_MODEL_LEN=$SEQ_LENGTH
REGEN_MAX_NEW_TOKENS=${REGEN_MAX_NEW_TOKENS:-32768}
GPU_MEM_UTIL=0.9
DECODE_TEXT=${DECODE_TEXT:-auto}                       # add decoded text columns to the paired dataset: auto = only when ROWS <= 20000
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
_BASE_PATH="$PATH"
use_env() {
    unset CUDA_HOME _VLLM_OLD_PATH
    export CONDA_PREFIX="$PROJECT_ROOT/envs/$1" PATH="$PROJECT_ROOT/envs/$1/bin:$_BASE_PATH"
    set +u; for _f in "$CONDA_PREFIX"/etc/conda/activate.d/*.sh; do [[ -f "$_f" ]] && source "$_f"; done; set -u
}
