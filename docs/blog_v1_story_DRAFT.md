# Blog 1 (V1 draft): a speculative drafter for an RL'd reasoning model

Status: skeleton with the measured parts filled in. Every `[PENDING]` marks a number we have not measured; none is estimated here.

## Questions
1. Does a DSpark drafter speed up RL?
2. Does a frozen drafter lose acceptance length once the target has been RL-trained?
3. How does it compare with an EAGLE-3 drafter trained for a particular domain?

## 1. Does DSpark speed up RL? (measured)
Reuse section 3 of `blog_snowball_speculator_DRAFT.md` unchanged: total time for updates 2-25 falls from 31.2 to 18.4 minutes (1.70x) with a frozen DSpark drafter, rewards track plain decoding, and the median update falls from 74 s to 39 s (Figure 8, Table 1). The drafter was trained on Dr. Doom, which is the starting policy of that RL run, so the drafter is frozen and never sees RL rollouts.

## 2. Does a frozen drafter lose acceptance length after RL? ([PENDING])
Setup, fixed in `tools/target_shift_eval/README.md`. One drafter (Datakit-Orig at 24 hours), three targets, the same SPEED-Bench and nine Evalchemy tasks with two seeds:

| target | what it is | source of numbers |
| --- | --- | --- |
| Dr. Doom | the target the drafter was trained on | measured: SPEED-Bench 2.80, Evalchemy mean 3.55 |
| Merge Campaign2 DARE-TIES-02 | initializer of the Snowball RL run | [PENDING] |
| Marin-Snowball-67B-A2B-v0.1 | step 14 of that RL run | [PENDING] |

One fact shapes the whole section. The Snowball model card says its RL run started from the Merge Campaign2 checkpoint, a weight merge of other models, not from Dr. Doom. The comparison with Dr. Doom therefore mixes two changes, the different lineage and the RL steps. We separate them by also measuring the initializer: initializer to Snowball isolates RL, and Dr. Doom to initializer measures the lineage. The two configs and the chat template are identical except for `pad_token_id`, so one serving recipe covers all three.

Text to write once the numbers exist: the per-task change in acceptance length from initializer to Snowball, with the two seeds as noise, and a sentence on whether the drop (if any) is larger on the tasks RL targeted (calendar, competitive coding, Reasoning Gym, STEM multiple-choice, structural closure). Do not claim a cause beyond what the control shows. Caveat to state: Snowball is a 14-update export that the card describes as not independently evaluated.

## 3. Comparison with a domain-trained EAGLE-3 ([PENDING: decision needed])
Today the blog has one EAGLE-3 arm in the RL experiment (1.04x, mean acceptance length 1.59 against 2.95 for DSpark). That drafter was not trained for a domain, so it cannot answer question 3 as asked. Options: (a) keep it and word the claim as "an EAGLE-3 drafter trained on the same data", (b) train a domain EAGLE-3 first, which needs the domain and about 100-200 GPU-hours.

## Reused material
- Drafter architecture, data sources (Datakit-Orig vs TargetGen vs PerfectBlend-TG vs mix), equal-cost comparison, TF-IDF check and per-prompt probe: sections 1, 2 and Figures 4-7 of `blog_snowball_speculator_DRAFT.md`.
- For V1, section 2 of that draft may move to a follow-up post; the three questions above need only the architecture paragraph and the Datakit-Orig-24h drafter.
