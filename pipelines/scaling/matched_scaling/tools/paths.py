"""Every path of the matched scaling study, in one place.

The code and the small results live in this folder (git). The large things live outside it:
the mixes under DATA, the runs (checkpoints, settings) under RUNS, the slurm logs under SLURM_LOGS.
PROJECT_ROOT, SCALING_DATA and SCALING_RUNS can be overridden by environment variables of the same name.
"""

import os
from pathlib import Path


def _path(name: str, default: Path) -> Path:
    return Path(os.environ.get(name) or default)


# This folder (pipelines/scaling/matched_scaling) and what it holds
PIPELINE = Path(__file__).resolve().parents[1]
INPUTS = PIPELINE / "inputs"                  # one json per data source
RESULTS = PIPELINE / "results"                # plans, prices, results tables (small, text)
DRAFT_CONFIG = PIPELINE / "draft_config.json"  # the drafter (Qwen3 layers), copied into every run

# The workspace outside git
STUDY = Path("scaling") / "matched_scaling"
PROJECT_ROOT = _path("PROJECT_ROOT", PIPELINE.parents[3])   # holds spec-experiments/, envs/, runs/, data/, logs/
DATA = _path("SCALING_DATA", PROJECT_ROOT / "data" / STUDY)  # <source>/order.npy, <source>/selection/, <source>/mixes/
RUNS = _path("SCALING_RUNS", PROJECT_ROOT / "runs" / STUDY)
CELLS = RUNS / "cells"                        # one folder per run: settings.sh, cell.json, work/ (checkpoints, logs)
EVAL = RUNS / "eval" / "speedbench"           # <eval batch>/<run>/speed_bench_report.csv
SLURM_LOGS = PROJECT_ROOT / "logs" / "slurm"  # train-<run>-<job id>.out

# The training recipe every run uses: its settings.sh and horizon/run_2node_ddp.sh
SPEC_REPO = PROJECT_ROOT / "spec-experiments"
TEMPLATE_EXP = (SPEC_REPO / "pipelines" / "speculator_training" / "experiments"
                / "dspark_grug-layers6-taps5-grug-67b-a2b-datakit-sft-dr-doom_datakit-orig-bigmix-tg_itw-targetgen-mix")

DRAFT_VOCAB, TARGET_VOCAB = 32_000, 128_256   # each mix gets its own 32K draft vocabulary


def share_mix_dir(source: str, share: float) -> Path:
    """The mix with rollout token share `share` (what every run trains on)."""
    return DATA / source / "mixes" / f"share_{share:g}"


def mix_dir(source: str, alpha: float) -> Path:
    """A mix of the first design, named by cost share (only build_mix.py --alpha uses it)."""
    return DATA / source / "mixes" / f"alpha_{alpha:g}"
