#!/bin/bash
# Horizon wrapper (one 4-GPU node): for each drafter arm, serve Dr. Doom with it (as upstream serves: expert parallel, grug reasoning parser, the served model name and
# window of the policy's runs), then run_policy_generate.py (upstream's task_driver --local, stub judge, no scoring) and record the acceptance length.
#   OUT=<NEW dir> ARMS="a=<drafter dir> b=<drafter dir>" EVALS=simpleqa-verified,... ITEMS=mini|full sbatch -p gpu-dev -t 02:00:00 policy_generate.sbatch
#   RESUME=1 continues cut-off evaluations in an existing OUT (upstream resumes finished attempts)
#   env: MAX_MODEL_LEN (131072, the window of the policy's mini reference runs), SPEC_EXTRA (probabilistic draft, standard rejection), NUM_SPEC_TOKENS (8)
#SBATCH -J policy-gen
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -o logs/slurm/%x-%j.out
set -uo pipefail
# Started by run_policy_eval.sh, which exports REPO_DIR (spec-experiments/), EVAL_HOME (the pinned Marin checkout, its venv, corpora and caches), and the settings below.
: "${REPO_DIR:?start this through run_policy_eval.sh}" "${EVAL_HOME:?}"
ROOT=${ROOT:-$(cd "$REPO_DIR/.." && pwd)}
set +u; source $REPO_DIR/env.sh; set -u
_BASE_PATH="$PATH"
use_env() { unset CUDA_HOME _VLLM_OLD_PATH; export CONDA_PREFIX="$ROOT/envs/$1" PATH="$ROOT/envs/$1/bin:$_BASE_PATH"
    set +u; for _f in "$CONDA_PREFIX"/etc/conda/activate.d/*.sh; do [[ -f "$_f" ]] && source "$_f"; done; set -u; }
HERE=$REPO_DIR/pipelines/speculator_training/tools/policy_eval_generate
source "$HERE/pins.env"
MODEL=${MODEL:-$TARGET_MODEL}
SERVED=${SERVED:-$TARGET_SERVED_NAME}   # canonical_served_name of the model config's name, as upstream serves it
PORT=8000; OUT=${OUT:?set OUT}; EVALS=${EVALS:?set EVALS}; ITEMS=${ITEMS:-mini}; ARMS=${ARMS:?set ARMS}; SUITE=${SUITE:-chat}   # SUITE: chat | agent (the mini document the evaluations come from)
EVAL_PY=${EVAL_PY:-${EVAL_VENV:-$ROOT/envs/policy_eval}/bin/python}
export MARIN_REPO=${MARIN_REPO:-$EVAL_HOME/marin} MARIN_PREFIX=${MARIN_PREFIX:-$EVAL_HOME/prefix} HF_HOME=${HF_HOME:-$EVAL_HOME/hf}
SPEC_EXTRA=${SPEC_EXTRA:-', "draft_sample_method": "probabilistic", "rejection_sample_method": "standard"'}
mkdir -p "$OUT"
for arm in $ARMS; do
    name=${arm%%=*}; draft=${arm#*=}; d="$OUT/$name"; mkdir -p "$d"
    use_env vllm_fork
    SPEC=$(printf '{"model": "%s", "num_speculative_tokens": %s, "method": "dspark"%s}' "$draft" "${NUM_SPEC_TOKENS:-8}" "$SPEC_EXTRA")
    # vLLM's data-parallel coordinator gives up after a fixed 120 s ("DP Coordinator process failed to report ZMQ addresses"): an intermittent start-up failure seen on many nodes
    # since 2026-11-20. A failed start is retried (up to SERVER_TRIES, default 3); the evaluation only runs once the server is healthy.
    up=0
    for attempt in $(seq 1 "${SERVER_TRIES:-3}"); do
        HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 setsid vllm serve "$MODEL" --served-model-name "$SERVED" --port "$PORT" --tensor-parallel-size 1 --data-parallel-size 4 --enable-expert-parallel \
            --reasoning-parser grug --max-model-len "${MAX_MODEL_LEN:-131072}" --gpu-memory-utilization 0.9 --speculative-config "$SPEC" > "$d/server.log" 2>&1 &
        PGID=$!
        t0=$SECONDS   # a server that neither dies nor becomes healthy (seen 2026-12-05: alive for 20 min at <1% CPU, no engine process) is given SERVER_WAIT seconds, then retried
        until curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; do
            kill -0 "$PGID" 2>/dev/null || break; (( SECONDS - t0 < ${SERVER_WAIT:-1500} )) || { echo "[$name] server not healthy after ${SERVER_WAIT:-1500}s" >&2; for p in $(pgrep -u "$USER" -f "vllm|EngineCore|DPCoordinator"); do { echo "--- py-spy dump of $p"; "${EVAL_VENV:-$ROOT/envs/policy_eval}/bin/py-spy" dump --pid "$p" 2>&1 | head -40; } >> "$d/hang_stacks.attempt$attempt.txt"; done 2>/dev/null; break; }; sleep 10; done
        if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then up=1; break; fi
        echo "[$name] server start failed (attempt $attempt); tail of $d/server.log:" >&2; tail -8 "$d/server.log" >&2
        cp "$d/server.log" "$d/server.attempt$attempt.log"; kill -TERM -- "-$PGID" 2>/dev/null; sleep 20; kill -KILL -- "-$PGID" 2>/dev/null; sleep 10
    done
    [[ $up == 1 ]] || { echo "[$name] SERVER FAILED TO START after ${SERVER_TRIES:-3} attempts: no evaluation run for this arm" >&2; continue; }
    echo "[$name] ready after ${SECONDS}s"
    "$EVAL_PY" "$HERE/run_policy_generate.py" run --endpoint "http://127.0.0.1:$PORT/v1" --out "$d/eval" --evals "$EVALS" --items "$ITEMS" --eval-config "$MARIN_REPO/experiments/evaluation/configs/mini_2026_11_30/$SUITE.yaml" --model-config "$HERE/configs/dr-doom.yaml" --image-build "${IMAGE_BUILD:-policy}" ${LIMIT:+--limit $LIMIT} ${RESUME:+--resume} 2>&1 | grep -v "^INFO:finestore\|^I2026\|^\[transformers\]" | tail -40
    kill -TERM -- "-$PGID" 2>/dev/null; sleep 20; kill -KILL -- "-$PGID" 2>/dev/null; sleep 10
done
echo ALLDONE
