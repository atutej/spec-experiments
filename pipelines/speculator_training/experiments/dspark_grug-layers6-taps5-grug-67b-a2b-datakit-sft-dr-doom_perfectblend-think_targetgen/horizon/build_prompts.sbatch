#!/bin/bash
# Step 0 of this experiment: build the source prompts (Open-PerfectBlend rendered with the `Reasoning: /think` header, tokenized and masked) that regeneration reads.
# Output: $SOURCE_DATA (settings.sh: data/perfectblend_think_seq32768, 1,358,785 rows). Run once, before horizon/run_regen.sh:
#   sbatch -p gpu-dev -t 02:00:00 horizon/build_prompts.sbatch        (CPU work; EXP_DIR is derived from this file's place; refuses if SOURCE_DATA exists)
# Same two commands that were run by hand on 2026-12-02 (logs/pb_think_build*.sbatch), now with the repo's env.sh/settings.sh instead of hard-coded paths.
#SBATCH -J pb-think-prompts
#SBATCH -N 1
#SBATCH -o slurm-%x-%j.out   # lands in the folder you submit from
set -uo pipefail
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." 2>/dev/null && pwd)"   # sbatch runs a copy of this file: then the experiment folder is EXP_DIR, or the folder it was submitted from
[[ -f "$EXP/settings.sh" ]] || EXP=${EXP_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}
[[ -f "$EXP/settings.sh" ]] || { echo "cannot find the experiment folder (no settings.sh in $EXP): submit from it, or set EXP_DIR" >&2; exit 1; }
REPO_DIR=$(cd "$EXP/../../../.." && pwd)
set +u; source "$REPO_DIR/env.sh"; set -u
EXP_DIR=$EXP; source "$EXP/settings.sh"
# The builder lives in the earlier Open-PerfectBlend experiment (same data code, `--thinking think`); BUILD_PY / DATAKIT_PY / FINALIZE_PY override the defaults.
BUILD_EXP=$REPO_DIR/pipelines/speculator_training/experiments/dspark_grug-67b-a2b-datakit-sft-dr-doom_open-perfectblend-nemotron-terminal-nemotron-v2_itw
BUILD_PY=${BUILD_PY:-$BUILD_EXP/data/build_perfectblend.py}
FINALIZE_PY=${FINALIZE_PY:-$REPO_DIR/pipelines/speculator_training/experiments/dspark_grug-67b-a2b-datakit-sft_datakit-sft-mix_itw/data/finalize_dataset.py}
DATAKIT_PY=${DATAKIT_PY:-$PROJECT_ROOT/envs/datakit/bin/python}   # built by tools/datakit_env/setup_datakit_env.sh (Marin @ the Datakit commit; run it once from a login node)
[[ -x "$DATAKIT_PY" ]] || { echo "no datakit env at $DATAKIT_PY: run bash $REPO_DIR/pipelines/speculator_training/tools/datakit_env/setup_datakit_env.sh first" >&2; exit 1; }
export HF_HOME=${HF_HOME:-$PROJECT_ROOT/cache/hf} CC=gcc CXX=g++   # online: the builder downloads mlabonne/open-perfectblend (public) into HF_HOME when it is not cached
[[ -e "$SOURCE_DATA" ]] && { echo "refusing: $SOURCE_DATA already exists" >&2; exit 1; }
echo "node=$(hostname) SOURCE_DATA=$SOURCE_DATA SEQ_LENGTH=$SEQ_LENGTH"
"$DATAKIT_PY" -I "$BUILD_PY" --out "$SOURCE_DATA" --seq-length "$SEQ_LENGTH" --workers 32 --thinking think || exit 1
use_env speculators
python "$FINALIZE_PY" "$SOURCE_DATA" || exit 1
echo "done: $(ls "$SOURCE_DATA" | head -20 | tr '\n' ' ')"
