# Datakit SFT original conversations: 6,471,159 rows, 46.0B tokens, 215 shards, tokenized with the Grug tokenizer at 32,768 tokens.
# Built by build/datakit/ (see build/README.md). Each row keeps its own `Reasoning:` header (/think on about 61% of rows and 72% of tokens, /nothink on the rest; measured 2026-12-24 on 3,000 random rows), so the regenerated rows are conditioned on the same header as the original.
SOURCE_DATA=${SOURCE_DATA:-$PROJECT_ROOT/../spec_data/datakit_orig}
