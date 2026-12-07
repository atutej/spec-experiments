#!/bin/bash
# Wait until every f=1 cell has its 18 evaluation results (9 tasks x 2 seeds), then write the acceptance-length grid (make_grid.py). Nothing is fitted.
#   nohup bash tools/wait_grid.sh > runs/.../wait_grid.log 2>&1 &
# Exits early, with a message, when no training or evaluation job is queued, the babysitter is not running, and a cell is still incomplete.
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=/scratch/09749/atutej/marin_speculator
R=$ROOT/runs/scaling/drafter_regen_scaling
complete() { local n=0 c k; for c in $R/cells/C??_rho???_f100; do k=$(ls $R/evalchemy_al/$(basename $c)__g*/seed*/*/spec_metrics.json 2>/dev/null | wc -l); [ "$k" -ge 18 ] && n=$((n+1)); done; echo $n; }
while :; do
    n=$(complete)
    if [ "$n" -ge 12 ]; then echo "ALL 12 CELLS COMPLETE at $(date)"; break; fi
    q=$(squeue -u "$USER" -h -o "%j" | grep -c "^eval-C\|^train-C")
    b=$(ps -u "$USER" -o args | grep -c '[b]abysit.sh')
    if [ "$q" -eq 0 ] && [ "$b" -eq 0 ]; then echo "STUCK at $(date): $n/12 cells complete, no eval/train job queued, babysitter not running"; break; fi
    sleep 120
done
cd "$ROOT" && source spec-experiments/env.sh >/dev/null 2>&1
envs/speculators/bin/python "$HERE/make_grid.py" 2>&1
