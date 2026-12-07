"""Workspace paths of the drafter regeneration scaling study.

Every default hangs off PROJECT_ROOT, the workspace root that holds spec-experiments/, envs/, runs/ and data/ (env.sh exports the same
variable). Each path can be overridden by an environment variable of the same name.
"""

import os
from pathlib import Path


def _path(name: str, default: Path) -> Path:
    return Path(os.environ.get(name) or default)


STUDY_NAME = os.environ.get("STUDY_NAME", "drafter_regen_scaling")  # the PerfectBlend arm sets STUDY_NAME=drafter_regen_scaling_pb (env_pb.sh): its own data/ and runs/ folders
STUDY = Path("scaling") / STUDY_NAME
PIPELINE = Path(__file__).resolve().parents[1]  # <spec-experiments>/pipelines/scaling/drafter_regen_scaling
PROJECT_ROOT = _path("PROJECT_ROOT", PIPELINE.parents[3])
SPEC_REPO = PROJECT_ROOT / "spec-experiments"
if not SPEC_REPO.is_dir():
    raise SystemExit(f"paths.py: PROJECT_ROOT={PROJECT_ROOT} has no spec-experiments/; source spec-experiments/env.sh or set PROJECT_ROOT")

DATA = _path("SCALING_DATA", PROJECT_ROOT / "data" / STUDY)  # the mixes (mix_rho*/) and grid.json
RUNS = _path("SCALING_RUNS", PROJECT_ROOT / "runs" / STUDY)  # one folder per grid cell
SPEC_DATA = _path("SPEC_DATA", PROJECT_ROOT.parent / "spec_data")  # the Datakit datasets of the drafter work
ORIG = _path("ORIG", SPEC_DATA / "datakit_orig")  # original completions, 6,471,159 rows
TG = _path("TG", SPEC_DATA / "datakit_tg")  # Dr. Doom's regenerated completions of 281,000 of those prompts (column source_row = row in ORIG)

MODELS = PROJECT_ROOT / "models"
BASE_MODEL = _path("BASE_MODEL", MODELS / "Grug-67B-A2B-SFT")      # the SFT checkpoint Dr. Doom was fine-tuned from (export_complete.json and config.json identical to open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.21, step 158000)
DOOM_MODEL = _path("DOOM_MODEL", MODELS / "Grug-67B-A2B-DrDoom")   # open-athena/...-dr-doom (the target of every cell)
TARGET_MODEL = "open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.21-dr-doom"  # the target of every cell
TRAIN_PIPELINE = SPEC_REPO / "pipelines" / "speculator_training"
DRAFT_VOCAB, TARGET_VOCAB = 32_000, 128_256

# Cells and evaluation. A cell is one folder under CELLS (settings.sh, draft_config.json, cell.json; its work/ holds checkpoints and logs).
CELLS = RUNS / "cells"
EVAL_RESULTS = RUNS / "evalchemy_al"  # one folder per cell and task
TEMPLATE_EXP = TRAIN_PIPELINE / "experiments" / "dspark_grug-layers6-taps5-grug-67b-a2b-datakit-sft-dr-doom_datakit-orig-bigmix-tg_itw-targetgen-mix"  # its settings.sh and horizon/run_2node_ddp.sh train every cell
EVALCHEMY_AL = TRAIN_PIPELINE / "tools" / "evalchemy_al"
