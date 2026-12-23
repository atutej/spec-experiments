"""Write one cell of the grid: its folder with settings.sh, draft_config.json and cell.json.

    make_cell.py --source datakit|perfectblend --alpha 0.5 --C 24 [--seed 0] [--smoke] [--force]      run with the speculators env's Python

The cell trains on the mix of (source, alpha) (build_mix.py). The number of training tokens D comes from the plan (results/plan_<source>.json, plan.py); the number of steps is D divided by the
tokens per step the trainer will really see on this mix (its own packing sampler, run here on the mix's lengths), the epochs are the smallest number that reaches those steps, and the
learning rate decays to zero at the last step (--scheduler-total-steps). settings.sh sets the cell's values, sources the settings of the Horizon training template (paths.TEMPLATE_EXP), and
swaps the template's Grug layers for Qwen3 layers (--draft-layer-type qwen3, no --grug-qk-mult); everything else (taps, Markov head, loss, Mooncake, W&B) is the template's.
--smoke makes a 10-step cell without W&B.
"""

import argparse
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402

RATIO = 0.995          # train share of the rows; the rest (the LAST rows, the same prompts in every mix) is the trainer's validation split
SEQ, REPLICAS = 32768, 4   # the trainer's --total-seq-len and its 4 ranks (2 nodes x 2 training GPUs)
STEP_CHECKPOINT = 1000     # steps between checkpoints
SLOWDOWN = 1.25            # the first 20 cells ran about 17-20% slower than the 47.5M tokens/GPU-h the plan assumes (about 44 steps/min at 120k tokens/step): the time limit allows for it


def epoch_steps(lengths: np.ndarray) -> int:
    from speculators.train.distributed_batch_sampler import MultipackDistributedBatchSamplerV2

    return len(MultipackDistributedBatchSamplerV2(batch_max_length=SEQ, lengths=lengths, num_replicas=REPLICAS, rank=0))


def mix_step_stats(mix: Path):
    """Steps per epoch and tokens per step of a mix under the trainer's packing sampler: the same for every cell of the mix, so computed once and cached in the mix folder."""
    import os

    cache = mix / "step_stats.json"
    if cache.exists():
        st = json.loads(cache.read_text())
        if st["ratio"] == RATIO and st["seq"] == SEQ and st["replicas"] == REPLICAS:
            return st["steps_per_epoch"], st["tokens_per_step"]
    from datasets import load_from_disk

    lengths = np.asarray(load_from_disk(str(mix))["seq_len"], dtype=np.int64)
    train_lengths = lengths[: int(len(lengths) * RATIO)]
    per_epoch = epoch_steps(train_lengths)
    tps = float(np.minimum(train_lengths, SEQ).sum()) / per_epoch
    tmp = cache.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps({"steps_per_epoch": per_epoch, "tokens_per_step": tps, "ratio": RATIO, "seq": SEQ, "replicas": REPLICAS}))
    tmp.rename(cache)
    return per_epoch, tps


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", required=True)
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--C", type=float, required=True, help="budget in GPU-hours (a key of the plan)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--stats-only", action="store_true", help="only compute and cache the mix's step statistics")
    ap.add_argument("--out-root", type=Path, default=paths.CELLS)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()

    plan = json.loads((paths.RESULTS / f"plan_{a.source}.json").read_text())
    row = next((c for c in plan["cells"] if c["alpha"] == a.alpha and c["C"] == a.C), None)
    if row is None:
        raise SystemExit(f"no cell alpha={a.alpha} C={a.C} in plan_{a.source}.json (run plan.py with it)")
    inp = json.loads((paths.INPUTS / f"{a.source}.json").read_text())
    r_train = float(inp["r_train_tok_per_gpuh"])                       # tokens per GPU-hour
    mix = paths.mix_dir(a.source, a.alpha)
    manifest = json.loads((mix / "mix_manifest.json").read_text())
    per_epoch, tokens_per_step = mix_step_stats(mix)
    if a.stats_only:
        print(json.dumps({"mix": str(mix), "steps_per_epoch": per_epoch, "tokens_per_step": tokens_per_step}))
        return
    M = float(manifest["tokens"])
    D_plan = float(row["D"])
    steps = 10 if a.smoke else max(1, round(D_plan / tokens_per_step))
    epochs = max(1, math.ceil(steps / per_epoch))
    D = steps * tokens_per_step
    train_gpu_h = D / r_train
    name = ("smoke_" if a.smoke else "") + f"{a.source}_a{a.alpha:g}_C{a.C:g}_s{a.seed}"
    cell = a.out_root / name
    if cell.exists() and not a.force:
        raise SystemExit(f"{cell} exists (--force rewrites settings.sh only; the work/ folder is never touched)")
    cell.mkdir(parents=True, exist_ok=True)
    shutil.copy(paths.DRAFT_CONFIG, cell / "draft_config.json")
    ckpt_freq = round(min(0.5, STEP_CHECKPOINT / per_epoch), 5)
    lines = [
        f"# Generated by tools/make_cell.py for cell {name}; edit nothing here, regenerate. Sourced after env.sh with EXP_DIR = this folder.",
        f'export WORK_DIR="{cell}/work" DATA_DIR="{mix}"',
        f"export MAX_STEPS={steps} TRAIN_DATA_RATIO={RATIO} SAVE_TOTAL_LIMIT=2 CKPT_FREQ={ckpt_freq} RUN_NAME={name}",
    ]
    if a.smoke:
        lines.append("export SMOKE=1")
    lines += [
        f'source "{paths.TEMPLATE_EXP}/settings.sh"',
        f"EPOCHS={epochs}",
        "# Qwen3 layers instead of the template's Grug layers: drop its layer flags, add the Qwen3 one",
        "_keep=(); _skip=0",
        'for _x in "${TRAIN_EXTRA[@]}"; do',
        '    if [[ $_skip -eq 1 ]]; then _skip=0; continue; fi',
        '    case "$_x" in --draft-layer-type|--grug-qk-mult) _skip=1;; *) _keep+=("$_x");; esac',
        "done",
        f'TRAIN_EXTRA=("${{_keep[@]}}" --draft-layer-type qwen3 --scheduler-total-steps "{steps}"' + (f" --seed {a.seed}" if a.seed else "") + ')   # the learning rate reaches zero at the last step; seed 0 = the trainer\'s default seed 42',
        "export WANDB_PROJECT=matched-scaling",
    ]
    (cell / "settings.sh").write_text("\n".join(lines) + "\n")
    info = {
        "name": name, "source": a.source, "alpha": a.alpha, "C": a.C, "seed": a.seed, "smoke": a.smoke, "mix": str(mix), "mix_tokens": M, "token_share": manifest["token_share"],
        "D_plan_tokens": D_plan, "tokens_per_step": tokens_per_step, "steps_per_epoch": per_epoch, "steps": steps, "epochs": epochs, "D_tokens": D, "e": D / M,
        "train_gpu_hours_planned": train_gpu_h, "time_limit_hours": 1.0 if a.smoke else math.ceil((train_gpu_h / 8 * SLOWDOWN + 1.0) * 4) / 4, "final_checkpoint": f"epoch{epochs - 1}_end",
    }
    (cell / "cell.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: info[k] for k in ("name", "mix_tokens", "token_share", "steps_per_epoch", "tokens_per_step", "D_plan_tokens", "steps", "epochs", "e", "train_gpu_hours_planned", "time_limit_hours")}))


if __name__ == "__main__":
    sys.exit(main())
