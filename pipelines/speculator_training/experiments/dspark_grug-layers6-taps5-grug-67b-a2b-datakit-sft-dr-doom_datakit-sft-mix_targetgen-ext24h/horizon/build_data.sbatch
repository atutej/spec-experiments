#!/bin/bash
# Build the extension dataset on one compute node (CPU/IO only, minutes): pick ~75k unused regenerated rows, take the checkpoint's draft-vocabulary maps, merge with them, and VERIFY the maps.
#   EXP_DIR=<this experiment dir> sbatch horizon/build_data.sbatch
#SBATCH -J tg-ext-build-data
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH -t 01:00:00
#SBATCH -o slurm-%x-%j.out   # lands in the folder you submit from
set -uo pipefail
EXP=${EXP_DIR:-${SLURM_SUBMIT_DIR:-$PWD}}   # submit from the experiment folder, or set EXP_DIR
[[ -f "$EXP/settings.sh" ]] || { echo "cannot find the experiment folder (no settings.sh in $EXP): submit from it, or set EXP_DIR" >&2; exit 1; }
REPO_DIR=$(cd "$EXP/../../../.." && pwd)
set +u; source "$REPO_DIR/env.sh"; set -u
EXP_DIR=$EXP; source "$EXP/settings.sh"
# The 281k Datakit-TG dataset (its d2t/t2d maps and vocabulary), made by ../dspark_grug-67b-a2b-datakit-sft-dr-doom_datakit-sft-mix_targetgen on Vista and copied here; see NOTES in settings.sh.
export SPEC_DATA_281K=${SPEC_DATA_281K:-$PROJECT_ROOT/../spec_data/datakit_tg} WORK_DIR
[[ -d "$SPEC_DATA_281K" ]] || { echo "missing $SPEC_DATA_281K: the 281k Datakit-TG dataset (set SPEC_DATA_281K); it comes from the earlier Datakit-TG experiment" >&2; exit 1; }
export PATH="$PROJECT_ROOT/envs/speculators/bin:$PATH"
CKPT0="$CKPT_DIR/0/model.safetensors"; PARTS_EXT="$WORK_DIR/inputs/parts_ext"
echo "node=$(hostname) WORK_DIR=$WORK_DIR DATA_DIR=$DATA_DIR"
[[ -f "$CKPT0" ]] || { echo "no checkpoint at $CKPT0" >&2; exit 1; }
[[ -e "$DATA_DIR/state.json" ]] && { echo "refusing: $DATA_DIR already holds a dataset" >&2; exit 1; }
[[ -d "$PARTS_EXT" ]] || python "$EXP/data/select_ext_parts.py" || exit 1
mkdir -p "$MAPS_DIR"
python - "$CKPT0" "$MAPS_DIR" <<'PY' || exit 1
import sys, numpy as np
from safetensors import safe_open
f = safe_open(sys.argv[1], "np"); np.save(sys.argv[2] + "/d2t-32000.npy", f.get_tensor("d2t")); np.save(sys.argv[2] + "/t2d-32000.npy", f.get_tensor("t2d"))
print("extracted d2t/t2d from the checkpoint")
PY
python "$REPO_DIR/pipelines/speculator_training/tools/regenerate_token_rows.py" merge --parts-dir "$PARTS_EXT" --out "$DATA_DIR" --vocab-from-checkpoint "$CKPT0" --compare-vocab-from "$SPEC_DATA_281K" || exit 1
python - "$DATA_DIR" "$MAPS_DIR" <<'PY' || exit 1
import os, sys, numpy as np
d, m = sys.argv[1], sys.argv[2]; L = os.environ["SPEC_DATA_281K"].rstrip("/") + "/"
for n in ("d2t-32000.npy", "t2d-32000.npy"):
    a, b, c = np.load(f"{d}/{n}"), np.load(f"{m}/{n}"), np.load(L + n)
    assert np.array_equal(a, b) and np.array_equal(a, c), f"{n}: maps differ (data_ext vs checkpoint vs 281k dataset)"
    print(n, "identical in data_ext, the checkpoint and the 281k dataset")
PY
echo BUILD_OK
