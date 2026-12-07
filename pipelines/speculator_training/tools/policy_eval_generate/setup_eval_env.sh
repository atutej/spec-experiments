#!/bin/bash
# Build the evaluation environment from nothing: the pinned Marin checkout and the venv that runs its evaluation code. Idempotent; needs git, uv, network.
#   EVAL_HOME=<dir> bash setup_eval_env.sh        (run_policy_eval.sh calls it)
#   Layout: the Marin checkout lives in $EVAL_HOME/marin; the venv in $EVAL_VENV (default <workspace>/envs/policy_eval, with the other envs).
set -euo pipefail
HERE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd); source "$HERE/pins.env"
ROOT=${ROOT:-$(cd "$HERE/../../../../.." && pwd)}; EVAL_VENV=${EVAL_VENV:-$ROOT/envs/policy_eval}
: "${EVAL_HOME:?set EVAL_HOME}"; mkdir -p "$EVAL_HOME"; cd "$EVAL_HOME"
command -v uv >/dev/null || { echo "uv not found: pip install uv (or https://docs.astral.sh/uv/)" >&2; exit 1; }
if [[ ! -d marin/.git ]]; then git clone --filter=blob:none "$MARIN_URL" marin; fi
cd marin
if [[ "$(git rev-parse HEAD)" != "$MARIN_SHA" ]]; then
    [[ -z "$(git status --porcelain)" ]] || { echo "marin checkout has local changes and is not at $MARIN_SHA: refusing to move it" >&2; exit 1; }
    git fetch --quiet origin "$MARIN_SHA" 2>/dev/null || git fetch --quiet origin
    git checkout --quiet "$MARIN_SHA"
fi
cd ..
mkdir -p "$(dirname "$EVAL_VENV")"
if [[ ! -x "$EVAL_VENV/bin/python" ]]; then
    export UV_CONCURRENT_BUILDS=2 UV_CONCURRENT_INSTALLS=4 CARGO_BUILD_JOBS=2 UV_CACHE_DIR=$PWD/uv_cache UV_PROJECT_ENVIRONMENT=$EVAL_VENV CC=gcc CXX=g++   # forced: Horizon login shells default CC to nvc, which cannot build pycosat
    (cd marin && uv sync --package marin-core --extra daytona --python 3.12 --no-dev && uv pip install --python "$EVAL_VENV/bin/python" -e lib/dupekit -e "lib/shellbox[daytona]" -e lib/verifyit py-spy)   # py-spy: stack dumps of a hung vLLM start (policy_generate.sbatch)
fi
"$EVAL_VENV/bin/python" -I -c "
import importlib
for m in ['daytona','marin.rollouts.evaluation','evalrecords','rolloutengine','taskcompendium','shellbox','finestore','marin.evaluation.task_worker','verifyit']:
    importlib.import_module(m)
print('evaluation environment ok: marin @ $MARIN_SHA')"
