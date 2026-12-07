#!/bin/bash
# regen (12 h) -> regen again (afternotok: only if job 1 failed or timed out; resumes). REGEN_ROWS (default 375000) must be the same for both.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
export REGEN_ROWS=${REGEN_ROWS:-375000}
sub() { sbatch --parsable -p gpu -J "$1" ${2:+--dependency=afternotok:$2} "$HERE/run_regen.sbatch" | tail -1 | grep -o '[0-9]*$'; }
j1=$(sub pb-think-regen); echo "regen job 1: $j1"
j2=$(sub pb-think-regen "$j1"); echo "regen job 2 (afternotok $j1): $j2"
