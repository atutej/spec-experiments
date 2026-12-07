#!/bin/bash
# Horizon launcher for the Marin eval policy's Terminus-2 agent evals on the PB-TG and Orig-24h drafters (jobs 122679-122682, 2026-12-05).
# Wraps ../submit_agentic_eval.sh with every Horizon setting it does not default correctly. Run from a LOGIN node:
#   bash horizon/submit_policy_agentic.sh ds1000|swebench-ml|ot-tblite [ARM_SUFFIX]      # one job per arm below
#   DRY=1 bash horizon/submit_policy_agentic.sh ds1000                                  # print the sbatch commands only
#   SMOKE=1 PARTITION=gpu-dev TIME=00:50:00 bash horizon/submit_policy_agentic.sh ds1000   # one arm (PB-TG), 2 tasks (swebench-ml: 1 task, 1 attempt): a check that the whole path works
# Result dirs are never overwritten, so a rerun needs a new ARM_SUFFIX (default: n40 for ds1000, m8 for swebench-ml, n12 for ot-tblite).
set -uo pipefail
HERE=$(cd "$(dirname "$0")" && pwd); TOOL=$(dirname "$HERE")
ROOT=${ROOT:-$(cd "$TOOL/../../../../.." && pwd)}
BENCH=${1:?usage: submit_policy_agentic.sh ds1000|swebench-ml|ot-tblite [ARM_SUFFIX]}
# Horizon settings (setup/machines/horizon/NOTES.md): gpu partition, no reservation, 4 GPUs per node, the vllm_fork env, Daytona key file, snapshot builds
# (Daytona rejects declarative builds), 3 h limit.
export PARTITION=${PARTITION:-gpu} RESERVATION= GPUS=4 VLLM_ENV=vllm_fork KEYS_ENV=${KEYS_ENV:-$ROOT/../keys.env} TIME=${TIME:-03:00:00} BENCH
SNAP="--ek auto_snapshot=true --no-force-build"
# DS-1000 is not in Harbor's default registry: the policy config names Marin's (the pinned marin-community/harbor commit), and `--dataset` on the command line needs it spelled out.
MARIN_REG=https://raw.githubusercontent.com/marin-community/harbor/016dd78b301b621ee4089f2da5776ebe80236820/registry.json
case $BENCH in
  # policy mini items: DS-1000 mini-200 first 40 tasks (not the policy's exact 40), 1 attempt
  ds1000)      SUFFIX=${2:-n40}; EXTRA="--dataset ds-1000@mini-200 --registry-url $MARIN_REG --n-tasks 40 $SNAP" ;;
  # policy mini items: the 8 SWE-bench Multilingual tasks of mini_2026_11_30/agent.yaml, 3 attempts each
  swebench-ml) SUFFIX=${2:-m8}; EXTRA="--dataset swebench_multilingual@1.0 --registry-url $MARIN_REG $SNAP -k 3"
               for t in apache__druid-16875 apache__lucene-12212 briannesbitt__carbon-3073 fluent__fluentd-3608 fmtlib__fmt-1683 laravel__framework-53914 micropython__micropython-13039 nushell__nushell-13246; do EXTRA="$EXTRA -i $t"; done ;;
  ot-tblite)   SUFFIX=${2:-n12}; EXTRA="--dataset openthoughts-tblite@2.0 --n-tasks 12 --n-attempts 2 $SNAP" ;;
  *) echo "BENCH must be ds1000, swebench-ml or ot-tblite" >&2; exit 1 ;;
esac
if [[ "${SMOKE:-0}" == 1 ]]; then   # same path, tiny: the first 2 tasks (swebench-ml: the first task, 1 attempt), PB-TG only
  SUFFIX=smoke$(date +%m%d%H%M)
  case $BENCH in
    ds1000)      EXTRA="--dataset ds-1000@mini-200 --registry-url $MARIN_REG --n-tasks 2 $SNAP" ;;
    swebench-ml) EXTRA="--dataset swebench_multilingual@1.0 --registry-url $MARIN_REG $SNAP -k 1 -i fmtlib__fmt-1683" ;;
    ot-tblite)   EXTRA="--dataset openthoughts-tblite@2.0 --n-tasks 2 --n-attempts 1 $SNAP" ;;
  esac
  ARMS=(pbtg24h)
else ARMS=(pbtg24h orig24h); fi
export HARBOR_EXTRA="$EXTRA"
CK=$ROOT/runs/eval_ckpts
for arm in pbtg24h:$CK/pb_think_tg_24h orig24h:$CK/orig_24h; do
  [[ " ${ARMS[*]} " == *" ${arm%%:*} "* ]] || continue
  ARM=${arm%%:*}_$SUFFIX DRAFTER=${arm#*:} bash "$TOOL/submit_agentic_eval.sh" | tail -1
done
