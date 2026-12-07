"""Build the launch config for a Qwen3-0.6B smoke test of the agentic path: the train-medium-agentic recipe at toy size.

    python make_agentic_smoke_config.py [--out DIR] [--tasks DIR] [--partition NAME]

Tests what the launcher test cannot: an agentic task through the trainer, a Harbor trial in a Daytona sandbox, its verifier,
and a reward back. The tiny model will mostly fail its tasks; the test is about the plumbing, so it only needs one step to run
without errors. It uses two nodes of the same layout as the real run (one policy node, one engine node), the agentic recipe
as it is, and changes only what the model and the size require:

- the model is Qwen3-0.6B, dense: every parallelism setting is 1, no expert-block weight sync, no MoE engine options, no drafter;
- one step of 8 prompts with 2 replies each, a 16k window with 8 turns, and small concurrency and timeouts;
- the Qwen3 tokenizer has its own end tokens and no Grug reasoning markers, so the Llama stop ids and the marker penalty go;
- zero-reward groups stay in the batch, because a 0.6B model may solve nothing and an empty batch would only test that.

TASKS (default data/marin_rl_horizon/agentic-smoke-selection) holds the 8-task train.parquet of build_agentic_selection.py.
Needs models/Qwen3-0.6B and Qwen3-0.6B.revision under the workspace. Writes <out>/launch.yaml and <out>/launch.prepare.yaml.
"""

import argparse
import copy
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import yaml

import horizon_config as hc
import make_config
import paths

AGENTIC_RECIPE = paths.PIPELINE / "launchers" / "train-medium-agentic-draft" / "recipe.yaml"
SMOKE_RECIPE = paths.MARIN_REPO / "vendor/skyrl/cloud/iris/configs/qwen_megatron_smoke.yaml"
PROMPTS, REPLIES, TURNS, WINDOW, TURN_TOKENS = 8, 2, 8, 16384, 2048
ATTEMPT_SECONDS = 1200


def shrink(agentic: dict, smoke: dict) -> dict:
    recipe = copy.deepcopy(agentic)
    trainer, generator = recipe["trainer"], recipe["generator"]
    geometry = smoke["trainer"]["policy"]["megatron_config"]
    trainer["policy"]["megatron_config"] = dict(geometry)
    trainer["ref"]["megatron_config"] = {k: v for k, v in geometry.items() if k != "optimizer_checkpoint_sharding_type"}
    trainer["placement"].update(policy_num_nodes=1, ref_num_nodes=1, policy_num_gpus_per_node=hc.GPUS_PER_NODE)
    trainer.update(epochs=1, max_steps=1, train_batch_size=PROMPTS, policy_mini_batch_size=PROMPTS)
    trainer["rollout_buffer"]["max_in_flight"] = PROMPTS
    trainer["algorithm"]["rloo_n_filter_zero_reward_groups"] = False
    trainer["algorithm"]["group_admission"]["stall_timeout"] = ATTEMPT_SECONDS
    for key in ("weight_sync_transport", "expert_block_sync", "speculative_decoding"):
        generator.pop(key, None)
    generator["engine_init_kwargs"].pop("moe_backend", None)
    generator["sampling_params"].pop("stop_token_ids", None)
    generator["trajectory_reward_shaping"]["enabled"] = False
    generator.update(
        num_inference_engines=hc.GPUS_PER_NODE, inference_engine_data_parallel_size=1,
        inference_engine_expert_parallel_size=1, n_samples_per_prompt=REPLIES, max_num_seqs=16,
    )
    recipe["context_budget"] = {"request_window_tokens": WINDOW, "max_new_tokens_per_turn": TURN_TOKENS, "max_turns": TURNS}
    recipe["trajectory_runner"]["max_concurrent_tasks"] = PROMPTS
    session = recipe["environment"]["task_sessions"]["task_spec"]["session"]
    session.update(attempt_timeout=ATTEMPT_SECONDS, total_turn_timeout=ATTEMPT_SECONDS // 2, model_turn_timeout=ATTEMPT_SECONDS // 2)
    harbor = recipe["terminal_bench"]["harbor"]
    harbor.update(n_concurrent_trials=PROMPTS, trial_attempt_timeout_sec=ATTEMPT_SECONDS, override_timeout_sec=ATTEMPT_SECONDS // 2)
    return recipe


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=paths.RUNS / "horizon-agentic-smoke")
    parser.add_argument("--tasks", type=Path, default=paths.DATA / "agentic-smoke-selection")
    parser.add_argument("--partition", default="gpu-dev", help="gpu-dev for the short two-node queue, gpu for the normal one")
    options = parser.parse_args()
    options.out.mkdir(parents=True, exist_ok=True)
    recipe_file = options.out / "recipe.yaml"
    recipe_file.write_text(yaml.safe_dump(shrink(yaml.safe_load(AGENTIC_RECIPE.read_text()), yaml.safe_load(SMOKE_RECIPE.read_text())), sort_keys=False))
    model = paths.MODELS / "Qwen3-0.6B"
    attempt_id = f"horizon-agentic-smoke-{time.strftime('%Y%m%d-%H%M%S')}"
    args = SimpleNamespace(
        recipe=recipe_file, tasks=options.tasks, policy_path=str(model), policy_identity=(paths.MODELS / "Qwen3-0.6B.revision").read_text().strip(),
        name="horizon-agentic-smoke", out=options.out, time_limit="01:00:00", partition=options.partition, exclude_node=[],
        draft="none", drafter=None, proposals=None, wandb_entity=None, wandb_project=None,
    )
    for submission, name in (("prepare", "launch.prepare.yaml"), ("wait", "launch.yaml")):
        config = make_config.build(args, attempt_id)
        config["run"]["submission"] = submission
        (options.out / name).write_text(yaml.safe_dump(config, sort_keys=False))
    print(f"{attempt_id}: wrote {options.out}/launch.yaml and launch.prepare.yaml", file=sys.stderr)
    print(options.out)


if __name__ == "__main__":
    sys.exit(main())
