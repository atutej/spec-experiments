"""Step 5: size one run and write its folder ("cell").

    python tools/make_cell.py --source nemotron_v2 --share 0.2 --C 24 [--seed 0] [--smoke] [--force]

A run trains on the mix (source, share) for a budget of C GPU-hours. This script decides how
many steps it gets and writes CELLS/<source>_sg<share>_C<C>_s<seed>/ with
  settings.sh         the run's values on top of the training recipe (paths.TEMPLATE_EXP)
  draft_config.json   the drafter (Qwen3 layers)
  cell.json           everything decided here (steps, epochs, prices, final checkpoint name)

How the steps are decided:
  1. training price per token ct:
       a run listed in results/sizing_prices.json (every trained run) -> the price it was sized with,
       so regenerating a trained run gives back the same run;
       otherwise the measured price of the mix (results/ct_share_<source>.json, interpolated
       over the share; for PerfectBlend results/ct_per_mix.json); --ct-gpuh-per-btok overrides.
  2. training tokens D from the budget (exact_budget.py), with cg from results/plan_<source>.json
     and the mix's token counts from results/shares_<source>.json.
  3. steps = D / tokens per step, where tokens per step comes from running the trainer's own
     packing sampler on the mix's row lengths (cached in the mix folder as step_stats.json).
  4. epochs = the fewest passes that reach those steps; the learning rate reaches zero at the
     last step.
The recipe's Grug draft layers are swapped for Qwen3 layers; everything else is the recipe's.
--smoke makes a 10-step run without W&B. Run with the speculators env's Python.

Regen experiment (--scheme reuse|regen): the run trains on the unrolled dataset
DATA/<source>/unrolled/<scheme>_share_<s> (build_unrolled.py) for at most one epoch. Its budget is
counted against the base mix: reuse pays generation once, as above; regen generates a new rollout
for every rollout token it trains on, C = ct*D + cg*s*D. Its name gets _<scheme> before the seed.
"""

import argparse
import json
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
from exact_budget import d_exact  # noqa: E402

RATIO = 0.995              # share of rows trained on; the last 0.5% (the same prompts in every mix) is the trainer's validation split
SEQ, REPLICAS = 32768, 4   # the trainer's --total-seq-len and its 4 ranks (2 nodes x 2 training GPUs)
STEP_CHECKPOINT = 1000     # steps between checkpoints
SLOWDOWN = 1.6             # wall time / planned training time, for the job's time limit (start-up and stalls come on top)


# ---------------------------------------------------------------- steps of a mix

def epoch_steps(lengths: np.ndarray) -> int:
    """Steps in one pass over rows of these lengths, under the trainer's packing sampler."""
    from speculators.train.distributed_batch_sampler import MultipackDistributedBatchSamplerV2

    return len(MultipackDistributedBatchSamplerV2(batch_max_length=SEQ, lengths=lengths, num_replicas=REPLICAS, rank=0))


def mix_step_stats(mix: Path):
    """Steps per epoch and tokens per step of a mix (the same for every run on it; cached in the mix folder)."""
    cache = mix / "step_stats.json"
    if cache.exists():
        stats = json.loads(cache.read_text())
        if stats["ratio"] == RATIO and stats["seq"] == SEQ and stats["replicas"] == REPLICAS:
            return stats["steps_per_epoch"], stats["tokens_per_step"]

    from datasets import load_from_disk

    lengths = np.asarray(load_from_disk(str(mix))["seq_len"], dtype=np.int64)
    train_lengths = lengths[: int(len(lengths) * RATIO)]
    per_epoch = epoch_steps(train_lengths)
    tokens_per_step = float(np.minimum(train_lengths, SEQ).sum()) / per_epoch
    tmp = cache.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps({"steps_per_epoch": per_epoch, "tokens_per_step": tokens_per_step,
                               "ratio": RATIO, "seq": SEQ, "replicas": REPLICAS}))
    tmp.rename(cache)
    return per_epoch, tokens_per_step


# ---------------------------------------------------------------- training price

def measured_price_points(source: str, plan: dict):
    """(token share, ct in GPU-h per token) of the measured mixes of a source."""
    share_file = paths.RESULTS / f"ct_share_{source}.json"   # tools/measure_ct_shares.py
    if share_file.exists():
        table = json.loads(share_file.read_text())
        return sorted((float(k), v.get("ct_size_gpuh_per_btok", v["ct_gpuh_per_btok"]) * 1e-9) for k, v in table.items())
    # PerfectBlend: prices measured on the mixes of the first design (named by cost share alpha)
    old_table = json.loads((paths.RESULTS / "ct_per_mix.json").read_text()).get(source, {})
    return sorted((m["token_share"], old_table[f"{m['alpha']:g}"]["ct"]) for m in plan["mixes"] if f"{m['alpha']:g}" in old_table)


def training_price(source: str, share: float, run_name: str, plan: dict, override_per_btok, smoke: bool) -> float:
    """ct of this run, GPU-h per token (see the module docstring for the order of the sources)."""
    if override_per_btok:
        return override_per_btok * 1e-9
    sizing_file = paths.RESULTS / "sizing_prices.json"
    recorded = json.loads(sizing_file.read_text()) if sizing_file.exists() else {}
    points = measured_price_points(source, plan)
    if not points and run_name not in recorded:
        raise SystemExit(f"no measured ct for source {source}: pass --ct-gpuh-per-btok")
    if not smoke and run_name in recorded:
        return recorded[run_name]
    return float(np.interp(share, [p[0] for p in points], [p[1] for p in points]))


# ---------------------------------------------------------------- the run folder

def settings_sh(name: str, cell: Path, mix: Path, steps: int, epochs: int, ckpt_freq: float, seed: int, smoke: bool) -> str:
    lines = [
        f"# Generated by tools/make_cell.py for cell {name}; edit nothing here, regenerate. Sourced after env.sh with EXP_DIR = this folder.",
        f'export WORK_DIR="{cell}/work" DATA_DIR="{mix}"',
        f"export MAX_STEPS={steps} TRAIN_DATA_RATIO={RATIO} SAVE_TOTAL_LIMIT=2 CKPT_FREQ={ckpt_freq} RUN_NAME={name}",
    ]
    if smoke:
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
        f'TRAIN_EXTRA=("${{_keep[@]}}" --draft-layer-type qwen3 --scheduler-total-steps "{steps}"'
        + (f" --seed {seed}" if seed else "")
        + ')   # the learning rate reaches zero at the last step; seed 0 = the trainer\'s default seed 42',
        "export WANDB_PROJECT=matched-scaling",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", required=True)
    ap.add_argument("--share", type=float, required=True, help="rollout token share of the mix (DATA/<source>/mixes/share_<s>)")
    ap.add_argument("--C", type=float, required=True, help="budget in GPU-hours (training + generation)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--stats-only", action="store_true", help="only compute and cache the mix's step statistics")
    ap.add_argument("--out-root", type=Path, default=paths.CELLS)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--ct-gpuh-per-btok", type=float, default=None, help="training price to use, GPU-h per billion tokens")
    ap.add_argument("--scheme", choices=["grid", "reuse", "regen"], default="grid", help="grid: the main grid; reuse/regen: the regen experiment")
    a = ap.parse_args()

    plan = json.loads((paths.RESULTS / f"plan_{a.source}.json").read_text())   # cg (generation price)
    shares = json.loads((paths.RESULTS / f"shares_{a.source}.json").read_text())["shares"]
    mix_row = next((m for m in shares if m["share"] == a.share), None)
    if mix_row is None:
        raise SystemExit(f"no mix share={a.share:g} in shares_{a.source}.json (run plan_shares.py with it)")
    if a.scheme == "grid":
        mix = paths.share_mix_dir(a.source, a.share)
    else:
        mix = paths.DATA / a.source / "unrolled" / f"{a.scheme}_share_{a.share:g}"
    manifest = json.loads((mix / "mix_manifest.json").read_text())
    per_epoch, tokens_per_step = mix_step_stats(mix)
    if a.stats_only:
        print(json.dumps({"mix": str(mix), "steps_per_epoch": per_epoch, "tokens_per_step": tokens_per_step}))
        return

    run_name = f"{a.source}_sg{a.share:g}_C{a.C:g}" + ("" if a.scheme == "grid" else f"_{a.scheme}") + f"_s{a.seed}"
    ct = training_price(a.source, a.share, run_name, plan, a.ct_gpuh_per_btok, a.smoke)
    cg = plan["cg"]
    if a.scheme == "regen":
        D_plan = a.C / (ct + cg * a.share)                        # every rollout token is freshly generated
    else:
        D_plan = float(d_exact(a.C, ct, cg, mix_row["T_gen"], mix_row["M"])[0])
    steps = 10 if a.smoke else max(1, round(D_plan / tokens_per_step))
    epochs = max(1, math.ceil(steps / per_epoch))
    D = steps * tokens_per_step
    train_gpu_h = D * ct
    if a.scheme == "regen":
        gen_gpu_h = cg * a.share * D                              # generated on every pass
    else:
        gen_gpu_h = cg * mix_row["T_gen"] * min(D / mix_row["M"], 1)   # rollouts are generated once
    M = float(manifest["tokens"]) if a.scheme == "grid" else float(mix_row["M"])   # passes are counted against the base mix

    name = ("smoke_" if a.smoke else "") + run_name
    cell = a.out_root / name
    if cell.exists() and not a.force:
        raise SystemExit(f"{cell} exists (--force rewrites settings.sh only; the work/ folder is never touched)")
    cell.mkdir(parents=True, exist_ok=True)
    shutil.copy(paths.DRAFT_CONFIG, cell / "draft_config.json")
    ckpt_freq = round(min(0.5, STEP_CHECKPOINT / per_epoch), 5)
    (cell / "settings.sh").write_text(settings_sh(name, cell, mix, steps, epochs, ckpt_freq, a.seed, a.smoke))

    info = {
        "name": name, "source": a.source, "share": a.share, "scheme": a.scheme,
        "alpha_planned": (gen_gpu_h + a.share * train_gpu_h) / (gen_gpu_h + train_gpu_h),
        "C": a.C, "seed": a.seed, "smoke": a.smoke,
        "mix": str(mix), "mix_tokens": M, "token_share": manifest["token_share"],
        "D_plan_tokens": D_plan, "tokens_per_step": tokens_per_step, "steps_per_epoch": per_epoch,
        "steps": steps, "epochs": epochs, "D_tokens": D, "e": D / M,
        "train_gpu_hours_planned": train_gpu_h, "ct_gpuh_per_token_used": ct,
        "time_limit_hours": 1.0 if a.smoke else math.ceil((train_gpu_h / 8 * SLOWDOWN + 1.0) * 4) / 4,
        "final_checkpoint": f"epoch{epochs - 1}_end",
    }
    (cell / "cell.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: info[k] for k in ("name", "mix_tokens", "token_share", "steps_per_epoch", "tokens_per_step",
                                           "D_plan_tokens", "steps", "epochs", "e", "train_gpu_hours_planned", "time_limit_hours")}))


if __name__ == "__main__":
    sys.exit(main())
