# Datakit-orig /think-only, 12 h + 12 h (2026-12-06)

Question: does removing the `Reasoning: /nothink` rows from Datakit-orig help the drafter (PB-TG is all /think; /nothink = 36.5% of rows, 63% of turns, median 131 supervised tokens, supervised fraction 28% vs 62% for /think)?

Data: `/scratch/09749/atutej/spec_data/datakit_orig_think`, built from `spec_data/datakit_orig` (215 shards, 6,471,159 rows) by `pipelines/datakit_think_filter/filter_think.py` (header `Reasoning: /think` = token ids [26197,287,25,611,27963] within the first 40 tokens; /nothink and header-less rows dropped). Shard layout and row order kept; extra column `source_row` = the row's global index in datakit_orig. token_freq.pt rebuilt on the kept rows (supervised-token counts), so the 32k draft vocabulary differs from the Datakit-orig 24h drafter's.

Run: same recipe as the Datakit-orig 24h drafter (6 Grug layers, taps 2/7/12/17/22, block 8, Markov rank 1024, LR 3e-4, MAX_STEPS 382,747 = the 09.21 schedule, 12,288 anchors, 48 loader workers, 2 nodes, `gpu`). Two 12 h jobs chained afterany (the second resumes from the newest checkpoint). Checkpoints: every CKPT_STEPS = 1,000 steps from step 1,000, all kept (SAVE_TOTAL_LIMIT=0), about 3.2 GB each.

24 h accounting: wall hours of the two jobs including their startups (about 0.3-0.45 h each); stop by hand if the second job outlives the budget.
