#!/bin/bash
# Evaluation job of one cell and one task: Marin's eval policy through the existing Evalchemy acceptance-length harness
# (speculator_training/tools/evalchemy_al/run_evalchemy_al.sbatch, unchanged), two seeds, one node. The drafter is the cell's final checkpoint.
#   CELL_DIR=<cell folder> TASK=<policy task> sbatch -t HH:MM:SS tools/run_eval_cell.sbatch      (submit_cell.sh does this after the training job)
#SBATCH -J cell-eval
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -p gpu
#SBATCH -o /scratch/09749/atutej/marin_speculator/logs/slurm/%x-%j.out
set -uo pipefail
CELL_DIR=$(cd "${CELL_DIR:?}" && pwd)
ROOT=/scratch/09749/atutej/marin_speculator
# Array jobs (submit_cell.sh): two groups of tasks of about equal length (per-seed times of the earlier runs: 6.3 h and 5.8 h of the 12.1 h in all), run one after the other on one server per job;
# a single job sets TASKS (or TASK) instead.
GROUPS_=("aime24 gpqa-diamond triviaqa gsm8k-0shot" "math500 cruxeval ifbench humanevalplus mbppplus")
if [[ -n "${TASK:-}" ]]; then TASKS_=$TASK; GROUP=${GROUP_NAME:-$TASK}   # TASK may list several tasks (with GROUP_NAME, e.g. g0b: a top-up of missing results)
else GROUP=g${SLURM_ARRAY_TASK_ID:?set TASK or submit as an array}; TASKS_=${GROUPS_[$SLURM_ARRAY_TASK_ID]}; fi
FINAL=$(python3 -c "import json; print(json.load(open('$CELL_DIR/cell.json'))['final_checkpoint'])")
DRAFTER="$CELL_DIR/work/checkpoints/$FINAL"
[[ -f "$DRAFTER/model.safetensors" && -f "$DRAFTER/config.json" ]] || { echo "no final checkpoint at $DRAFTER"; exit 1; }
NAME=$(basename "$CELL_DIR")
export ROOT ARM="${NAME}__${GROUP}" OUT="$ROOT/runs/scaling/${STUDY_NAME:-drafter_regen_scaling}/evalchemy_al/${NAME}__${GROUP}" DRAFTER TASKS="$TASKS_" SEEDS="${SEEDS:-policy 43}"
echo "cell $NAME tasks $TASKS_ drafter $DRAFTER"
# Retry-safe: the harness never overwrites a result folder. If this group already has all its results (tasks x seeds), there is nothing to do; if an earlier attempt left an
# incomplete folder (a server that failed to start, a timeout), move it aside (never delete) so this attempt can run.
SEEDS_N=$(wc -w <<< "$SEEDS"); TASKS_N=$(wc -w <<< "$TASKS_")
HAVE=$(ls "$OUT"/seed*/*/spec_metrics.json 2>/dev/null | wc -l)
if (( HAVE >= TASKS_N * SEEDS_N )); then echo "$OUT already has all $HAVE results: nothing to do"; exit 0; fi
if [[ -e "$OUT" ]]; then mv "$OUT" "$OUT.incomplete.${SLURM_JOB_ID:-x}" && echo "moved the incomplete result folder aside: $OUT.incomplete.${SLURM_JOB_ID:-x} ($HAVE of $((TASKS_N*SEEDS_N)) results)"; fi
exec bash "$ROOT/spec-experiments/pipelines/speculator_training/tools/evalchemy_al/run_evalchemy_al.sbatch"
