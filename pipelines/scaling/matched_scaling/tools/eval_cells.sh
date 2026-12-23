#!/bin/bash
# Step 7: submit ONE SPEED-Bench job (one node, the arms one after the other) over several finished cells. Run from a LOGIN node.
#   bash tools/eval_cells.sh <batch name> <cell name> [<cell name> ...] [--dry-run]       PARTITION=<name> overrides the partition (default gpu); BEGIN=<sbatch --begin time> delays the start
# For each cell it makes RUNS/eval/ckpt/<cell>/ with links to config.json, config.py and model.safetensors of the cell's final checkpoint (no optimizer state is copied), then submits the existing
# speculator_training/tools/eval_acceptance/speedbench_arms_horizon.sbatch with one arm per cell (<cell>=<that folder>@dspark@8). Results: RUNS/eval/speedbench/<batch>/<cell>/ (the folder must not exist).
set -uo pipefail
ROOT=/scratch/09749/atutej/marin_speculator; RUNS=$ROOT/runs/scaling/matched_scaling
BATCH=${1:?batch name}; shift
DRY=0; CELLS=(); for x in "$@"; do if [[ "$x" == --dry-run ]]; then DRY=1; else CELLS+=("$x"); fi; done
[[ ${#CELLS[@]} -gt 0 ]] || { echo "no cells given" >&2; exit 1; }
ARMS=""
for c in "${CELLS[@]}"; do
    cell=$RUNS/cells/$c; [[ -f $cell/cell.json ]] || { echo "no such cell: $c" >&2; exit 1; }
    fin=$(python3 -c "import json; print(json.load(open('$cell/cell.json'))['final_checkpoint'])")
    ck=$cell/work/checkpoints/$fin
    [[ -f $ck/model.safetensors && -f $ck/config.json ]] || { echo "$c: no complete final checkpoint $fin" >&2; exit 1; }
    d=$RUNS/eval/ckpt/$c; mkdir -p "$d"
    for f in config.json config.py model.safetensors; do ln -sfn "$(readlink -f "$ck")/$f" "$d/$f"; done
    ARMS+="$c=$d@dspark@8 "
done
OUT=$RUNS/eval/speedbench/$BATCH; [[ -e $OUT ]] && { echo "refusing: $OUT exists" >&2; exit 1; }
MIN=$(( ${#CELLS[@]} * 40 + 20 )); TLIM=$(printf '%d:%02d:00' $((MIN/60)) $((MIN%60)))
cmd=(sbatch --parsable -p "${PARTITION:-gpu}" ${BEGIN:+--begin="$BEGIN"} -A CCR24067 -t "$TLIM" -J "speedbench-$BATCH" "$ROOT/spec-experiments/pipelines/speculator_training/tools/eval_acceptance/speedbench_arms_horizon.sbatch")
echo "OUT=$OUT  ARMS=\"$ARMS\""; echo "${cmd[*]}  (${#CELLS[@]} arms, limit $TLIM)"
[[ $DRY -eq 1 ]] && exit 0
export OUT ARMS VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_S:-3600}   # many nodes loading the 67B target at once can exceed the 600 s default
echo "submitted job $("${cmd[@]}" | tail -1)"
