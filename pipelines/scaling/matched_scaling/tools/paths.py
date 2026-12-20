"""Workspace paths of the matched scaling study (the only place paths are defined). Each can be overridden by an environment variable of the same name."""

import os
from pathlib import Path


def _path(name: str, default: Path) -> Path:
    return Path(os.environ.get(name) or default)


STUDY = Path("scaling") / "matched_scaling"
PIPELINE = Path(__file__).resolve().parents[1]                       # <spec-experiments>/pipelines/scaling/matched_scaling
PROJECT_ROOT = _path("PROJECT_ROOT", PIPELINE.parents[3])            # the workspace root that holds spec-experiments/, envs/, runs/, data/
INPUTS = PIPELINE / "inputs"                                          # one json per source: paired dataset, N, training rate, generation row rate
RESULTS = PIPELINE / "results"                                        # plan_<source>.json (small, text)
DATA = _path("SCALING_DATA", PROJECT_ROOT / "data" / STUDY)           # <source>/{order.npy, selection/alpha_*.npy, mixes/}
RUNS = _path("SCALING_RUNS", PROJECT_ROOT / "runs" / STUDY)           # one folder per cell

DRAFT_VOCAB, TARGET_VOCAB = 32_000, 128_256                          # the draft vocabulary is built per mix from its supervised tokens

CELLS = RUNS / "cells"                                                # one folder per cell: settings.sh, draft_config.json, cell.json; work/ holds checkpoints and logs
SPEC_REPO = PROJECT_ROOT / "spec-experiments"
TEMPLATE_EXP = SPEC_REPO / "pipelines" / "speculator_training" / "experiments" / "dspark_grug-layers6-taps5-grug-67b-a2b-datakit-sft-dr-doom_datakit-orig-bigmix-tg_itw-targetgen-mix"   # its settings.sh and horizon/run_2node_ddp.sh train every cell
DRAFT_CONFIG = PIPELINE / "draft_config.json"                         # Qwen3 layers


def mix_dir(source: str, alpha: float) -> Path:
    return DATA / source / "mixes" / f"alpha_{alpha:g}"


def share_mix_dir(source: str, share: float) -> Path:
    return DATA / source / "mixes" / f"share_{share:g}"
