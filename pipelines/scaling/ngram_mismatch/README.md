# ngram_mismatch

Token n-gram mismatch between a data source's original completions and the target model's own outputs, a cheap measure of how far
the source is from what the target writes. The matched-scaling paper contrasts endogenous data (the target's own SFT data, Datakit for Dr. Doom) with exogenous data
(Nemotron v2, PerfectBlend); this study puts a number on that distance.

## Method

For each source:

1. **Data.** The matched-regen paired stores (`tools/paths.py`) hold, for every row, the original conversation and the target's own
   regeneration of it (Dr. Doom, temperature 1.0, with the reasoning header used in the study), both tokenized for Dr. Doom.
   Only assistant tokens are used (the loss-masked tokens of `orig_input_ids` and `tg_input_ids`).
2. **Two disjoint halves.** The rows are shuffled (seed 0) and split into halves A and B, so that no prompt is shared between the two
   corpora being compared.
3. **Corpora.** Originals from half A, and rollouts from half B, each cut to the same budget of assistant tokens (10M by default).
4. **Divergence.** Jensen-Shannon divergence (base 2, between 0 and 1) between the token n-gram frequency distributions of the two
   corpora, for unigrams and bigrams. N-grams never cross from one reply to the next.
5. **Noise floor.** The same divergence between rollouts from half A and rollouts from half B: two samples of the same distribution,
   on different prompts. The reported mismatch is the **excess over this floor**.

**Why the token budget is large.** Divergences between sparse n-gram counts grow as the sample shrinks. With about 127K tokens per corpus
(the size of the 1,000-pair samples used earlier), the noise floor was almost as large as the divergence itself (unigram floor 0.21–0.26,
bigram floor about 0.6), so the measure was uninformative. With 10M tokens the floor drops to about 0.03 (unigram) and the differences
between sources stand well clear of it.

**Reasoning counts as part of the distance.** PerfectBlend has no reasoning annotation, so in the study every PerfectBlend row carries
the thinking-on header: the target's rollouts reason, while the original replies have no reasoning at all. That mismatch is part of how
far PerfectBlend is from the target's own outputs, and it is kept in the measure, not corrected for.

## Results (Dr. Doom, 10M assistant tokens per corpus)

`results/ngram_js_drdoom.txt`:

| Source | Unigram JS (floor) | Bigram JS (floor) | Excess over floor, unigram / bigram |
|---|---|---|---|
| Datakit (endogenous) | 0.051 (0.032) | 0.268 (0.234) | **0.019 / 0.034** |
| Nemotron v2 | 0.108 (0.026) | 0.420 (0.234) | 0.082 / 0.186 |
| PerfectBlend | 0.137 (0.029) | 0.455 (0.233) | 0.108 / 0.222 |

Dr. Doom's own SFT data is barely distinguishable from its rollouts on token statistics; both exogenous sources are 5–6 times further away.

## Usage

```
cd pipelines/scaling/ngram_mismatch
python tools/ngram_js.py                                   # all three sources, unigrams and bigrams, 10M tokens per corpus
python tools/ngram_js.py --sources datakit --budget 2000000 --n 1
```

CPU only (a few minutes per source); needs `datasets` and `numpy` (the `speculators` env has both).
