#!/bin/bash
# Reproduce Marin's eval policy (marin-2026-11-30) against Dr. Doom served with a speculative-decoding drafter, and measure the drafter's acceptance length.
# Everything runs through Marin's own evaluation code at the commit in pins.env: the policy's chat and agent evaluations (configs/mini_2026_11_30/{chat,agent}.yaml),
# its protocols, request shape, seeds and limits. The only differences from an upstream run: (1) judges are a local stub, so judged evaluations are generated but not
# scored; (2) with --image-build snapshot, Daytona builds task images as snapshots (the policy's declarative builds need an account permitted to use them).
#
#   bash run_policy_eval.sh --arm NAME=<drafter dir or Hugging Face id> [--arm ...] [options]       (run from a Horizon login node)
#
#   --suite chat|agent      which policy document (default chat; agent needs  export DAYTONA_API_KEY=...  in the environment)
#   --evals all|a,b,...     evaluations of the suite (default all; chat `all` leaves out pdbthink, whose data is not reachable)
#   --items mini|full       the mini's published item subsets, or every item of each corpus (default mini)
#   --partition P --time T  Slurm (default gpu, 04:00:00); --out DIR (default runs/policy_eval_<date>_<suite>_<items>, must not exist unless --resume)
#   --image-build policy|snapshot   (agent suite; default policy)    --limit N (upstream's smoke knob: first N items)    --skip-prepare   --prepare-only (steps 1-3 only: for a machine where big downloads are not allowed on the login node, run it in a job)   --dry-run   --resume
#
# Environment: EVAL_HOME (default <workspace>/policy_eval): the Marin checkout, built corpora and the Hugging Face cache; EVAL_VENV (default <workspace>/envs/policy_eval): the venv. Needs git, uv, network on the login
# node. HF_TOKEN is read only if a corpus's source dataset is gated (GPQA Diamond). The vLLM env `vllm_fork` is built by setup/machines/horizon/slurm/build_vllm_fork_env.sbatch.
set -euo pipefail
HERE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
REPO_DIR=$(cd "$HERE/../../../.." && pwd); ROOT=$(cd "$REPO_DIR/.." && pwd)
source "$HERE/pins.env"
die() { echo "ERROR: $*" >&2; exit 1; }
ARMS=""; SUITE=chat; EVALS=all; ITEMS=mini; PARTITION=gpu; TIME=04:00:00; OUT=""; IMAGE_BUILD=policy; LIMIT=""; SKIP_PREPARE=0; PREPARE_ONLY=0; DRY=0; RESUME=""
while [[ $# -gt 0 ]]; do case $1 in
    --arm) ARMS="$ARMS $2"; shift 2;; --suite) SUITE=$2; shift 2;; --evals) EVALS=$2; shift 2;; --items) ITEMS=$2; shift 2;;
    --partition) PARTITION=$2; shift 2;; --time) TIME=$2; shift 2;; --out) OUT=$2; shift 2;; --image-build) IMAGE_BUILD=$2; shift 2;;
    --skip-prepare) SKIP_PREPARE=1; shift;; --prepare-only) PREPARE_ONLY=1; shift;; --limit) LIMIT=$2; shift 2;; --dry-run) DRY=1; shift;; --resume) RESUME=1; shift;;
    -h|--help) sed -n 2,17p "$0"; exit 0;; *) die "unknown option $1 (see --help)";; esac; done
[[ -n "$ARMS" ]] || die "give at least one --arm NAME=<drafter dir or Hugging Face id>"
[[ "$SUITE" == chat || "$SUITE" == agent ]] || die "--suite must be chat or agent"
[[ "$ITEMS" == mini || "$ITEMS" == full ]] || die "--items must be mini or full"
[[ "$SUITE" != agent || -n "${DAYTONA_API_KEY:-}" ]] || die "the agent suite runs task machines on Daytona: export DAYTONA_API_KEY=<key> first"
export EVAL_HOME=${EVAL_HOME:-$ROOT/policy_eval} EVAL_VENV=${EVAL_VENV:-$ROOT/envs/policy_eval} REPO_DIR ROOT
export HF_HOME=${HF_HOME:-$EVAL_HOME/hf} MARIN_REPO=$EVAL_HOME/marin MARIN_PREFIX=$EVAL_HOME/prefix
OUT=${OUT:-$ROOT/runs/policy_eval_$(date +%Y%m%d)_${SUITE}_${ITEMS}}
[[ -n "$RESUME" || ! -e "$OUT" ]] || die "$OUT exists: results are never overwritten (--resume continues a cut-off run, or pass --out)"
EVAL_PY=$EVAL_VENV/bin/python; EVAL_CFG=$MARIN_REPO/experiments/evaluation/configs/mini_2026_11_30/$SUITE.yaml
echo "== 1/4 environment (marin @ ${MARIN_SHA:0:9}, in $EVAL_HOME)"
bash "$HERE/setup_eval_env.sh" | tail -1
echo "== 2/4 models: the target and every drafter given as a Hugging Face id (cached in $HF_HOME)"
fetch=("$TARGET_MODEL"); for a in $ARMS; do d=${a#*=}; [[ -d "$d" ]] || fetch+=("$d"); done
"$EVAL_PY" -I - "${fetch[@]}" <<'PY'
import sys
from huggingface_hub import snapshot_download
for repo in sys.argv[1:]:
    print("  ", repo, "->", snapshot_download(repo))
PY
if [[ $SKIP_PREPARE == 0 ]]; then
    echo "== 3/4 corpora (built once into $MARIN_PREFIX; network; no GPU)"
    (cd "$MARIN_REPO" && "$EVAL_PY" "$HERE/run_policy_generate.py" prepare --eval-config "$EVAL_CFG" --evals "$EVALS" --items "$ITEMS" --image-build "$IMAGE_BUILD" 2>&1 | grep -E "^prepared|Error|FAILED" | tail -5)
else echo "== 3/4 corpora: skipped"; fi
[[ $PREPARE_ONLY == 0 ]] || { echo "prepared (--prepare-only): environment, models and corpora are in place"; exit 0; }
echo "== 4/4 submit: suite=$SUITE evals=$EVALS items=$ITEMS partition=$PARTITION time=$TIME out=$OUT"
mkdir -p "$ROOT/logs/slurm"
cmd=(sbatch --parsable -p "$PARTITION" -t "$TIME" -J "policy-$SUITE-$ITEMS" -o "$ROOT/logs/slurm/%x-%j.out" "$HERE/policy_generate.sbatch")
[[ $DRY == 0 ]] || { echo "${cmd[*]}   [OUT=$OUT ARMS='${ARMS# }' SUITE=$SUITE EVALS=$EVALS ITEMS=$ITEMS IMAGE_BUILD=$IMAGE_BUILD LIMIT=$LIMIT]"; exit 0; }
id=$(export OUT ARMS="${ARMS# }" SUITE EVALS ITEMS IMAGE_BUILD RESUME LIMIT; "${cmd[@]}") || die "sbatch failed"
echo "job $id  (results: $OUT/<arm>/eval/<evaluation>/summary.json)"
