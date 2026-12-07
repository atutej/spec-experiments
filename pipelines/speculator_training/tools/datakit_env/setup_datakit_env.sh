#!/bin/bash
# Build the "datakit" env from nothing: Marin at the commit whose `marin.datakit` code (chat template, renderer, SFT sources) produced the Datakit SFT mix and every
# dataset rendered "exactly like" it (the PerfectBlend builders import MARIN_CHAT_TEMPLATE from it). Idempotent; needs git, uv, network. Run from a login node.
#   bash datakit_env/setup_datakit_env.sh        -> $ROOT/envs/datakit (the python used by DATAKIT_PY in the experiments' build scripts), checkout in $DATAKIT_HOME/marin
set -euo pipefail
HERE=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
ROOT=${ROOT:-$(cd "$HERE/../../../../.." && pwd)}
DATAKIT_MARIN_URL=https://github.com/marin-community/marin.git
DATAKIT_MARIN_SHA=82620ad62bbe23b9b12a89d656c24e6f80aff91a   # committed 2026-09-21
DATAKIT_HOME=${DATAKIT_HOME:-$ROOT/datakit_env}; VENV=${DATAKIT_VENV:-$ROOT/envs/datakit}
command -v uv >/dev/null || { echo "uv not found: pip install uv" >&2; exit 1; }
mkdir -p "$DATAKIT_HOME" "$(dirname "$VENV")"; cd "$DATAKIT_HOME"
[[ -d marin/.git ]] || git clone --filter=blob:none "$DATAKIT_MARIN_URL" marin
cd marin
if [[ "$(git rev-parse HEAD)" != "$DATAKIT_MARIN_SHA" ]]; then
    [[ -z "$(git status --porcelain)" ]] || { echo "checkout has local changes and is not at $DATAKIT_MARIN_SHA: refusing to move it" >&2; exit 1; }
    git fetch --quiet origin "$DATAKIT_MARIN_SHA" 2>/dev/null || git fetch --quiet origin
    git checkout --quiet "$DATAKIT_MARIN_SHA"
fi
if [[ ! -x "$VENV/bin/python" ]]; then
    export UV_CONCURRENT_BUILDS=2 UV_CONCURRENT_INSTALLS=4 CARGO_BUILD_JOBS=2 UV_CACHE_DIR=$DATAKIT_HOME/uv_cache UV_PROJECT_ENVIRONMENT=$VENV CC=gcc CXX=g++   # gcc forced: Horizon's default nvc cannot build pycosat
    uv sync --package marin-core --python 3.12 --no-dev && uv pip install --python "$VENV/bin/python" -e lib/dupekit
fi
"$VENV/bin/python" -I -c "
import levanter, marin
from marin.datakit.chat_template import MARIN_CHAT_TEMPLATE
from marin.datakit.chat_render import _inference_messages
from marin.datakit.sft_sources import all_sft_sources
print('datakit env ok: marin @ $DATAKIT_MARIN_SHA ->', '$VENV')"
