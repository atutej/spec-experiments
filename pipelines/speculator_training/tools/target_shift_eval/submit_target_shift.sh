#!/bin/bash
# Submit Evalchemy-AL and SPEED-Bench for each (target, drafter). DRY=1 (default) only prints; RUN=1 submits. Run from a login node.
#   PARTITION, ACCOUNT, TIME_EC (default 08:00:00), TIME_SB (default 01:30:00), DATE (result-dir stamp), ROOT as in the underlying launchers.
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); TOOLS=$(dirname "$HERE")
ROOT=${ROOT:-$(cd "$HERE/../../../../.." && pwd)}
DATE=${DATE:-$(date +%Y%m%d)}; R=$ROOT/runs/target_shift_$DATE
declare -A TARGET=( [doom]=open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.21-dr-doom
                    [init]=open-athena/Grug-67B-A2B-Merge-Campaign2-DARE-TIES-02-2026.10.10
                    [snow]=open-athena/Marin-Snowball-67B-A2B-v0.1 )
declare -A DRAFTER=( [orig24]=$ROOT/runs/eval_ckpts/orig_24h [pbtg24]=$ROOT/runs/eval_ckpts/pb_think_tg_24h )
TARGETS=${TARGETS:-"snow init"}        # doom numbers already exist; add doom to re-measure on the same node type
DRAFTERS=${DRAFTERS:-"orig24"}
for t in $TARGETS; do for d in $DRAFTERS; do
  lab=${t}_$d
  echo "== $lab: ${TARGET[$t]} + ${DRAFTER[$d]}"
  ec=(env DRY=${DRY:-1} ARM=$lab MODEL=${TARGET[$t]} DRAFTER=${DRAFTER[$d]} RESULTS=$R/evalchemy TIME=${TIME_EC:-08:00:00} bash "$TOOLS/evalchemy_al/submit_evalchemy_al.sh")
  [[ "${RUN:-0}" == 1 ]] && ec[1]=DRY=0
  "${ec[@]}"
  sb="MODEL=${TARGET[$t]} OUT=$R/speedbench/$lab ARMS=\"$d=${DRAFTER[$d]}@dspark@8\" sbatch ${PARTITION:+-p $PARTITION} ${ACCOUNT:+-A $ACCOUNT} -t ${TIME_SB:-01:30:00} -J speedbench-$lab $TOOLS/eval_acceptance/speedbench_arms_horizon.sbatch"
  if [[ "${RUN:-0}" == 1 ]]; then mkdir -p "$R/speedbench"; eval "$sb"; else echo "$sb"; fi
done; done
