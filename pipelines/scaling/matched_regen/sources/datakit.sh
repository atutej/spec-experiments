# Datakit SFT original conversations: 6,471,159 rows, 46.0B tokens, 215 shards, tokenized with the Grug tokenizer at 32,768 tokens.
# Built by build/datakit/ (see build/README.md). Each row keeps its own `Reasoning:` header (/think on about 16%, /nothink on about 83%), so the regenerated rows are conditioned on the same header as the original.
SOURCE_DATA=${SOURCE_DATA:-$PROJECT_ROOT/../spec_data/datakit_orig}
