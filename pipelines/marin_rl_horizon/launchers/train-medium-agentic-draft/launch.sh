#!/usr/bin/env bash
# Snowball train-medium-agentic preset with a frozen speculative-decoding drafter on TACC Horizon (Slurm).
#
#   ./launch.sh [--tasks DIR] [--policy ORG/REPO@COMMIT] [--name RUN] [--time-limit HH:MM:SS] [--validate]
#                  [--drafter ORG/REPO@COMMIT | /path/to/drafter] [--proposals N]
#
# 10 RL updates of 64 prompts x 8 replies, no evaluations, no checkpoints, on 22 four-GPU nodes (20 policy, 2 engine). Half of each batch is agentic tasks run in Daytona
# sandboxes, so DAYTONA_RL_API_KEY must be exported in your login profile (forwarded by name, never written to disk). recipe.yaml is tools/dump_recipe.py --preset train-medium-agentic.
# --tasks: the folder with the train.parquet to train on (default: data/marin_rl_horizon/agentic-selection-v1 in the workspace, from the Hugging Face dataset
#   atutej/agentic-rl-selection-v1-swesmith-calibforge-openscience, or built by tools/build_agentic_selection.py).
# --policy: the model RL starts from, a Hugging Face model pinned to a full 40-hex commit or an absolute folder (default: the Dr. Doom policy).
# --drafter: the speculative drafter, in the same forms (default: the 6-layer Grug drafter trained on Dr. Doom); --proposals defaults to the recipe's 4.
# Hub models resolve through the Hub cache ($HF_HOME, default $PROJECT_ROOT/cache/hf) and are downloaded once if missing, so the first run needs a login node with network.
# Needs PROJECT_ROOT exported (the workspace root); also RUNTIME_NAME and MARIN_REPO if the runtime and the marin checkout are not named as in the pipeline README.
# Logs to Weights & Biases only when WANDB_ENTITY and WANDB_PROJECT are exported (WANDB_API_KEY comes from your login profile). --validate writes the config and checks it; nothing is submitted.
set -euo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
tools=$here/../../tools
tasks="${PROJECT_ROOT:?export PROJECT_ROOT}/data/marin_rl_horizon/agentic-selection-v1"; policy=""; name=""; time_limit=04:00:00; validate=""; out=""; drafter=""; proposals=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --tasks) tasks=$2; shift ;;
        --policy) policy=$2; shift ;;
        --name) name=$2; shift ;;
        --time-limit) time_limit=$2; shift ;;
        --validate) validate=--validate ;;
        --out) out=$2; shift ;;
        --drafter) drafter=$2; shift ;;
        --proposals) proposals=$2; shift ;;
        -h|--help) sed -n '2,/^set -euo/p' "$0" | sed '$d'; exit 0 ;;
        *) echo "unknown option: $1 (see --help)" >&2; exit 2 ;;
    esac
    shift
done
py=$(cd "$tools" && python3 -c "import paths; print(paths.RUNTIME_ENV)")/bin/python
args=(--recipe "$here/recipe.yaml" --tasks "$tasks" --time-limit "$time_limit")
[[ -n "$drafter" ]] && args+=(--drafter "$drafter")
[[ -n "$proposals" ]] && args+=(--proposals "$proposals")
[[ -n "$policy" ]] && args+=(--policy "$policy")
if [[ -n "$name" ]]; then args+=(--name "$name"); else args+=(--name-prefix horizon-train-medium-agentic-draft); fi
[[ -n "${WANDB_ENTITY:-}" && -n "${WANDB_PROJECT:-}" ]] && args+=(--wandb-entity "$WANDB_ENTITY" --wandb-project "$WANDB_PROJECT")
[[ -n "$out" ]] && args+=(--out "$out")
run_dir=$(cd "$tools" && PYTHONPATH=. "$py" make_config.py "${args[@]}" | tail -1)
"$tools/launch.sh" "$run_dir" $validate
