#!/bin/bash
# Keep a set of cells moving without anyone watching (run it on a LOGIN node, e.g. with nohup). Every INTERVAL seconds, for each cell that is not finished:
#   - no final checkpoint, no training job of the cell queued or running, fewer than MAX_ATTEMPTS resubmissions so far -> submit the training job again (it resumes);
#   - final checkpoint complete, evaluation incomplete, no evaluation job of the cell queued or running, fewer than MAX_EVALS submissions by this script so far
#     (an evaluation queued behind the training job may have run before the checkpoint existed and failed) -> submit the evaluation jobs without dependency.
# A cell is finished when its 9 tasks x 2 seeds have a spec_metrics.json (18 files), or it is out of attempts. It keeps at most MAX_TRAIN (default 12) training jobs queued or running at once (2 nodes each), so new cells are submitted as earlier ones finish. It never submits past QUEUE_MAX entries of the user's queue
# (the gpu QOS allows 40 including array tasks). It stops when every cell is finished, when the file babysit.STOP exists next to the cells, or after MAX_HOURS.
# State: <cell>/work/babysit/{attempts,eval_attempts,gave_up}.   nohup bash tools/babysit.sh CELL_DIR... > babysit.log 2>&1 &
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
INTERVAL=${INTERVAL:-300}; MAX_TRAIN=${MAX_TRAIN:-12}; MAX_ATTEMPTS=${MAX_ATTEMPTS:-4}; MAX_EVALS=${MAX_EVALS:-3}; QUEUE_MAX=${QUEUE_MAX:-37}; DEADLINE=$(( $(date +%s) + ${MAX_HOURS:-96} * 3600 ))
EVAL_ROOT=${EVAL_ROOT:-/scratch/09749/atutej/marin_speculator/runs/scaling/${STUDY_NAME:-drafter_regen_scaling}/evalchemy_al}
CELLS=(); for c in "$@"; do CELLS+=("$(cd "$c" && pwd)"); done
STOPFILE=${STOPFILE:-$(dirname "${CELLS[0]}")/babysit.STOP}
log() { echo "$(date '+%F %T') $*"; }
queue_len() { squeue -u "$USER" -r -h 2>/dev/null | wc -l; }
train_queued() { squeue -u "$USER" -h -o %j 2>/dev/null | grep -c "^train-C"; }
queued() { squeue -u "$USER" -h -n "$1" -o %i 2>/dev/null | head -1; }
final_ok() { local c=$1 f; f=$(python3 -c "import json; print(json.load(open('$c/cell.json'))['final_checkpoint'])"); [[ -f "$c/work/checkpoints/$f/training_state.json" && -f "$c/work/checkpoints/$f/model.safetensors" ]]; }
eval_done() { [[ $(ls "$EVAL_ROOT/$1"__g*/seed*/*/spec_metrics.json 2>/dev/null | wc -l) -ge 18 ]]; }
log "watching ${#CELLS[@]} cells (stop: touch $STOPFILE)"
while :; do
    pending=0
    for c in "${CELLS[@]}"; do
        n=$(basename "$c"); st="$c/work/babysit"; mkdir -p "$st"
        eval_done "$n" && continue
        [[ -f "$st/gave_up" ]] && continue
        pending=$((pending+1))
        if final_ok "$c"; then
            [[ -z "$(queued "train-$n")" && -z "$(queued "eval-$n")" ]] || continue
            a=$(cat "$st/eval_attempts" 2>/dev/null || echo 0)
            if (( a >= MAX_EVALS )); then log "$n: evaluation incomplete after $a submissions, giving up"; touch "$st/gave_up"; continue; fi
            if (( $(queue_len) <= QUEUE_MAX-2 )); then
                out=$(bash "$HERE/submit_cell.sh" "$c" --eval-only 2>&1 | tail -1); echo $((a+1)) > "$st/eval_attempts"; log "$n: final checkpoint complete, evaluation incomplete and not queued: submitted (attempt $((a+1))): $out"
            fi
        elif [[ -z "$(queued "train-$n")" ]]; then
            a=$(cat "$st/attempts" 2>/dev/null || echo 0)
            if (( a >= MAX_ATTEMPTS )); then log "$n: no final checkpoint after $a resubmissions, giving up"; touch "$st/gave_up"; continue; fi
            if (( $(queue_len) <= QUEUE_MAX-1 && $(train_queued) < MAX_TRAIN )); then
                out=$(bash "$HERE/submit_cell.sh" "$c" --no-eval 2>&1 | tail -1); echo $((a+1)) > "$st/attempts"; log "$n: no job queued and no final checkpoint, resubmitted (attempt $((a+1))): $out"
            fi
        fi
    done
    [[ $pending -eq 0 ]] && { log "every cell is finished or out of attempts: done"; break; }
    [[ -f "$STOPFILE" ]] && { log "stop file found: exiting"; break; }
    (( $(date +%s) > DEADLINE )) && { log "deadline: exiting"; break; }
    sleep "$INTERVAL"
done
