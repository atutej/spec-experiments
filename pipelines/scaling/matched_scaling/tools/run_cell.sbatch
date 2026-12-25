#!/bin/bash
# Step 6: the training job of one run on Horizon: two GB nodes, the template's run_2node_ddp.sh with this cell's settings. Submit with submit_cell.sh from a login node.
#   CELL_DIR=<cell folder> sbatch -t HH:MM:SS tools/run_cell.sbatch
# A job cut by its time limit is continued by running it again (training resumes from the cell's checkpoints). It does nothing once the final checkpoint exists.
#SBATCH -J cell-train
#SBATCH -N 2
#SBATCH --exclusive
#SBATCH -p gpu
#SBATCH -A CCR24067
#SBATCH --exclude=c127-023
#SBATCH -o /scratch/09749/atutej/marin_speculator/logs/slurm/%x-%j.out
set -uo pipefail
CELL_DIR=$(cd "${CELL_DIR:?set CELL_DIR to the cell folder}" && pwd)
REPO_DIR=/scratch/09749/atutej/marin_speculator/spec-experiments
set +u; source "$REPO_DIR/env.sh"; set -u
EXP_DIR=$CELL_DIR; source "$CELL_DIR/settings.sh"
export VLLM_ENGINE_READY_TIMEOUT_S=${VLLM_ENGINE_READY_TIMEOUT_S:-3600}   # the default 600 s is too short when many nodes load the 67B target from the shared file system at once (503-523 s with two nodes alone)
FINAL=$(python3 -c "import json; print(json.load(open('$CELL_DIR/cell.json'))['final_checkpoint'])")
if [[ -e "$CKPT_DIR/$FINAL" ]]; then echo "$FINAL exists: training is complete, nothing to do"; exit 0; fi
for t in "$CKPT_DIR"/checkpoint-*.tmp; do [[ -d "$t" ]] || continue; mkdir -p "$WORK_DIR/incomplete" && mv "$t" "$WORK_DIR/incomplete/$(basename "$t").job${SLURM_JOB_ID:-x}" && echo "moved the interrupted save aside: $(basename "$t")"; done
# GPU memory in use at job start; the nodes are exclusive, so anything on a GPU now is left over from an earlier job: kill it.
srun --nodes="${SLURM_NNODES:-2}" --ntasks-per-node=1 bash -c 'echo "$(hostname) GPU memory used at job start (MiB): $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | tr "\n" " ")"; pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sort -u); [[ -z "$pids" ]] || { echo "killing stray GPU processes: $pids"; kill -9 $pids; }'
[[ -f "$DATA_DIR/state.json" && -f "$DATA_DIR/token_freq.pt" ]] || { echo "no mix at $DATA_DIR (tools/build_all.sbatch)" >&2; exit 1; }
mkdir -p "$WORK_DIR" "$LOG_DIR"
export EXP_DIR_OVERRIDE="$CELL_DIR"
RUNNER=/scratch/09749/atutej/marin_speculator/spec-experiments/pipelines/speculator_training/experiments/dspark_grug-layers6-taps5-grug-67b-a2b-datakit-sft-dr-doom_datakit-orig-bigmix-tg_itw-targetgen-mix/horizon/run_2node_ddp.sh
final_ok() { [[ -f "$CKPT_DIR/$FINAL/training_state.json" && -f "$CKPT_DIR/$FINAL/model.safetensors" ]]; }
seconds_left() { local t; t=$(squeue -h -j "$SLURM_JOB_ID" -o %L 2>/dev/null); [[ -n "$t" ]] || { echo 999999; return; }
    python3 -c "
t='$t'; d=0
if '-' in t: d,t=t.split('-')
p=[int(x) for x in t.split(':')]; p=[0]*(3-len(p))+p; print(int(d)*86400+p[0]*3600+p[1]*60+p[2])"; }
# The trainer can die after it has saved the final checkpoint (a CUDA driver OOM in the validation pass) or at an epoch boundary (the same pass, between epochs). Either way a rerun
# resumes from the newest checkpoint, so run it again inside this allocation until the final checkpoint is complete (up to 4 runs, while 45 min remain); exit 0 once it is.
for attempt in 1 2 3 4; do
    bash "$RUNNER" train; rc=$?
    if final_ok; then echo "final checkpoint $FINAL complete (run $attempt, exit code $rc)"; exit 0; fi
    left=$(seconds_left); echo "run $attempt exited with code $rc and no complete $FINAL; ${left}s left in the allocation"
    (( left > 2700 )) || break
    srun --nodes="${SLURM_NNODES:-2}" --ntasks-per-node=1 bash -c 'pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | sort -u); [[ -z "$pids" ]] || { echo "killing stray GPU processes: $pids"; kill -9 $pids; }'
    sleep 20
done
exit 1
