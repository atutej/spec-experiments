#!/bin/bash
# PerfectBlend arm: wait for the four mixes, generate the 12 cells (C 3,6,12 x rho 0,.25,.5,1; f=1), start the babysitter (C=12 first).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); source "$HERE/env_pb.sh"
ROOT=/scratch/09749/atutej/marin_speculator; PY=$ROOT/envs/speculators/bin/python
D=$ROOT/data/scaling/$STUDY_NAME; R=$ROOT/runs/scaling/$STUDY_NAME
for r in 000 025 050 100; do until [[ -f $D/mix_rho${r}_f100/mix_manifest.json ]]; do sleep 120; done; done
echo "$(date) mixes ready"
LIST=()
for C in 12 6 3; do for rho in 0 0.25 0.5 1; do
  $PY "$HERE/make_cell.py" --C $C --rho $rho --f 1 || exit 1
  LIST+=("$R/cells/C$(printf %02d $C)_rho$(printf %03d $(python3 -c "print(round($rho*100))"))_f100")
done; done
printf '%s\n' "${LIST[@]}" > "$R/cells.list"
exec bash "$HERE/babysit.sh" "${LIST[@]}"
