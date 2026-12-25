#!/bin/bash
# Launch a matched regeneration run from a login node.
#   bash launch.sh --source datakit|perfectblend --rows N|full --nodes K [--seed S] [--tag T] [--time HH:MM:SS] [--partition P]
# Sources: one file per source in sources/ (datakit, perfectblend, ...).
# --rows full = 1358785 (the whole Open-PerfectBlend pool, which sets the matched size). Smoke test:  bash launch.sh --source perfectblend --rows 2000 --nodes 1 --tag smoke
# --rows-file F.npy: regenerate exactly these source rows (with --rows = their count); a new --seed gives a new sample of the same prompts.
# --skip-pair: regenerate only (no paired dataset at the end): for a first part of a run that will be resumed. --begin TIME / --after JOBID: sbatch --begin / --dependency=afterany.
# --shards 2:7 --num-shards 8 --nodes 2: run only those shards of an 8-shard run (a rescue for nodes that failed).
# Results: runs/matched_regen/<source>_<tag>/{regen_parts,paired,logs}. Re-running the same command resumes (finished parts are skipped).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOURCE=""; ROWS=""; NODES=""; SEED=1; TAG=""; TIME=""; PART=""; SKIP_PAIR=0; SHARDS=""; NUM_SHARDS=""; BEGIN=""; AFTER=""; ROWS_FILE=""
while [[ $# -gt 0 ]]; do case "$1" in
    --source) SOURCE=$2; shift 2;; --rows) ROWS=$2; shift 2;; --nodes) NODES=$2; shift 2;; --seed) SEED=$2; shift 2;;
    --tag) TAG=$2; shift 2;; --time) TIME=$2; shift 2;; --partition) PART=$2; shift 2;; --skip-pair) SKIP_PAIR=1; shift;; --begin) BEGIN=$2; shift 2;; --shards) SHARDS=$2; shift 2;; --num-shards) NUM_SHARDS=$2; shift 2;; --after) AFTER=$2; shift 2;; --rows-file) ROWS_FILE=$2; shift 2;; *) echo "unknown flag $1" >&2; exit 2;; esac; done
[[ -f "$HERE/sources/$SOURCE.sh" ]] || { echo "unknown --source '$SOURCE'; available: $(ls "$HERE/sources" | sed "s/\.sh$//" | tr "\n" " ")" >&2; exit 2; }
[[ -n "$SOURCE" && -n "$ROWS" && -n "$NODES" ]] || { sed -n 2,5p "${BASH_SOURCE[0]}" >&2; exit 2; }
[[ "$ROWS" == full ]] && ROWS=1358785
[[ -n "$TAG" ]] || TAG="n${ROWS}_s${SEED}"
if [[ -z "$PART" ]]; then [[ "$ROWS" -le 20000 ]] && PART=gpu-dev || PART=gpu; fi
if [[ -z "$TIME" ]]; then [[ "$ROWS" -le 20000 ]] && TIME=02:00:00 || TIME=48:00:00; fi
EXTRA=(); [[ -n "$BEGIN" ]] && EXTRA+=(--begin "$BEGIN"); [[ -n "$AFTER" ]] && EXTRA+=(--dependency "afterany:$AFTER")
sbatch "${EXTRA[@]}" -p "$PART" -N "$NODES" -t "$TIME" -J "matched-regen-$SOURCE-$TAG" -D "$HERE" \
    --export=ALL,MATCHED_REGEN_DIR="$HERE",SOURCE="$SOURCE",ROWS="$ROWS",SEED="$SEED",RUN_TAG="$TAG",SKIP_PAIR="$SKIP_PAIR",SHARDS="$SHARDS",NUM_SHARDS="$NUM_SHARDS",ROWS_FILE="$ROWS_FILE" "$HERE/regen/regen.sbatch"
