# 10/05 Datakit SFT mix, Dr. Doom drafter, Original (itw) mode, 24 h

Plan (user, 2026-12-05): train the layers6-taps5 DSpark drafter from scratch on `datakit_sft_1005` (the SFT mix Snowball/Mochi trained on), the dataset's own replies, no regeneration, 24 h, Dr. Doom target.

Data: built on Vista (pipelines/data_curation, experiments/datakit_1005), 938 shards, 21,242,696 rows, 188.71B tokens after clipping to 32,768 (144.48B supervised), token_freq.pt with 126,826 supervised tokens. About 3 TB (two int64 columns). rsynced to /scratch/09749/atutej/marin_datakit_1005/dataset (started 2026-12-05).

Open items before the real run:
1. Transfer complete: 938 shards, 21,242,696 rows, state.json + token_freq.pt + manifest.json present.
2. Validation split is the LAST rows (positional, TRAIN_DATA_RATIO): check the shard order so held-out rows are not one source.
3. The trainer writes the d2t/t2d vocabulary cache into DATA_DIR: confirm it can write there (or copy state.json/token_freq.pt/manifest.json to a small view dir).
4. Smoke: SMOKE=1 MAX_STEPS=10 WORK_DIR=$PROJECT_ROOT/runs/sft1005_smoke TIME=01:00:00 bash horizon/submit.sh train (reports loader speed on the 3 TB set).
5. MAX_STEPS=382747 = the steps of the 09.21 Datakit-orig run (one epoch of ~46B tokens): LR schedule matches that recipe; the run is STOPPED BY HAND at 24 h (~75k steps at ~1.15 s/step; measure it). 24 h counts JOB WALL hours (incl. ~0.3 h startup per job): use tools/effective_time.py. NOTE: tokens/step differ (this data's rows are longer: ~8.9k vs ~7.1k tokens mean), so 382,747 steps is NOT 46B tokens here.
6. SU budget: the mix run needed ~42 SU in 3 h segments.
Vocabulary differs from the 09.21 drafters (built from this dataset's token_freq.pt).
