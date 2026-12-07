#!/bin/bash
# Merge the regenerated parts into the trainer's dataset: Arrow rows + token_freq.pt + the NEW 32k draft-vocabulary maps (d2t/t2d built from the regenerated text).
#   sbatch -p gpu-dev -t 02:00:00 horizon/build_data.sbatch        (EXP_DIR is derived from this file's place; refuses if DATA_DIR already holds a dataset)
#SBATCH -J pb-think-merge
#SBATCH -N 1
#SBATCH -o slurm-%x-%j.out   # lands in the folder you submit from
set -uo pipefail
EXP="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." 2>/dev/null && pwd)"   # sbatch runs a copy of this file: then the experiment folder is EXP_DIR, or the folder it was submitted from
[[ -f "$EXP/settings.sh" ]] || EXP=${EXP_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}
[[ -f "$EXP/settings.sh" ]] || { echo "cannot find the experiment folder (no settings.sh in $EXP): submit from it, or set EXP_DIR" >&2; exit 1; }
REPO_DIR=$(cd "$EXP/../../../.." && pwd)
set +u; source "$REPO_DIR/env.sh"; set -u
EXP_DIR=$EXP; source "$EXP/settings.sh"
use_env speculators
echo "node=$(hostname) PARTS_DIR=$PARTS_DIR DATA_DIR=$DATA_DIR parts=$(ls "$PARTS_DIR"/part-*.parquet | wc -l)"
[[ -e "$DATA_DIR/state.json" ]] && { echo "refusing: $DATA_DIR already holds a dataset" >&2; exit 1; }
python "$REPO_DIR/pipelines/speculator_training/tools/regenerate_token_rows.py" merge --parts-dir "$PARTS_DIR" --out "$DATA_DIR" || exit 1
ls "$DATA_DIR" | head -20
python - "$DATA_DIR" <<'PY'
import json, sys
m = json.load(open(sys.argv[1] + "/regen_merge.json")); print({k: m[k] for k in m if k in ("parts", "rows", "tokens", "supervised_tokens", "errors", "draft_vocab_size")} or m)
PY
