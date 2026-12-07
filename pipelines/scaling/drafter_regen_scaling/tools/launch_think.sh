#!/bin/bash
# Think-only arm, first signal: wait for the rho 0 and 1 mixes, generate the 4 cells (C 3,6 x rho 0,1; f=1), start the babysitter on them only.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); source "$HERE/env_think.sh"
ROOT=/scratch/09749/atutej/marin_speculator; PY=$ROOT/envs/speculators/bin/python
D=$ROOT/data/scaling/$STUDY_NAME; R=$ROOT/runs/scaling/$STUDY_NAME
for r in 000 100; do until [[ -f $D/mix_rho${r}_f100/mix_manifest.json ]]; do sleep 60; done; done
echo "$(date) mixes ready"
LIST=()
for C in 6 3; do for rho in 0 1; do
  $PY "$HERE/make_cell.py" --C $C --rho $rho --f 1 || exit 1
  LIST+=("$R/cells/C$(printf %02d $C)_rho$(printf %03d $(python3 -c "print(round($rho*100))"))_f100")
done; done
printf '%s\n' "${LIST[@]}" > "$R/cells.list"
exec bash "$HERE/babysit.sh" "${LIST[@]}"
