# Open-PerfectBlend: 1,358,785 rows (conversations that start with a user turn, alternate, and end with an assistant turn), tokenized at 32,768 tokens.
# The raw data has no reasoning annotation, so every row carries `Reasoning: /think`. Built by build/perfectblend/build.sbatch (build_perfectblend.py --thinking think).
SOURCE_DATA=${SOURCE_DATA:-$PROJECT_ROOT/data/perfectblend_think_seq$SEQ_LENGTH}
