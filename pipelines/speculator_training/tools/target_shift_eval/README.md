# Does a frozen drafter lose acceptance length after the target is RL-trained?

Same drafter, three targets, same two evals (SPEED-Bench and the nine Evalchemy tasks, two seeds). Only `MODEL` changes; both launchers already read it.

| label | target | role |
| --- | --- | --- |
| `doom` | `open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.21-dr-doom` | the target the drafters were trained on (existing numbers) |
| `init` | `open-athena/Grug-67B-A2B-Merge-Campaign2-DARE-TIES-02-2026.10.10` | initializer of Snowball's RL run (control) |
| `snow` | `open-athena/Marin-Snowball-67B-A2B-v0.1` | the RL'd target (step 14 of run 2026.10.15.32) |

**Why the control matters.** Snowball's model card says RL started from `Merge-Campaign2-DARE-TIES-02`, a weight merge of other checkpoints, and not from Dr. Doom. Comparing `snow` with `doom` mixes the effect of RL with the effect of a different lineage. `init` -> `snow` isolates RL; `doom` -> `init` measures the lineage shift. The three configs and chat templates are identical (only `pad_token_id` is set in Snowball's config), so one server recipe serves all three.

Drafters (checkpoints already evaluated on `doom`): Datakit-Orig-24h `runs/eval_ckpts/orig_24h`; add PerfectBlend-TG-24h `runs/eval_ckpts/pb_think_tg_24h` if budget allows.

## Run (login node; Vista or Horizon; one node per job)
```bash
# 0. once: fetch the targets into the cache that compute nodes read (SPEED-Bench runs with HF_HUB_OFFLINE=1). ~130 GB each.
for m in Marin-Snowball-67B-A2B-v0.1 Grug-67B-A2B-Merge-Campaign2-DARE-TIES-02-2026.10.10; do huggingface-cli download open-athena/$m; done
bash submit_target_shift.sh        # prints the sbatch commands (DRY=1 default); RUN=1 submits them
```
Results: `runs/target_shift_<date>/{evalchemy,speedbench}/<label>_<drafter>/`; collect with `evalchemy_al/collect_results.py` and the SPEED-Bench summary used for the blog. Compare per task: AL(snow) - AL(init), with the two seeds as the noise estimate.

## Caveats to state in the post
- Snowball is the step-14 export of a short RL run (14 updates); the card says it has not been evaluated and that structural reward regressed. We measure speculation only.
- Evalchemy scores stay unread (Marin policy #10197); only `/metrics` counters are kept.
- Context length is 73,728 for Evalchemy and 32,768 for SPEED-Bench, as for Dr. Doom.
