# Nemotron-Post-Training-Dataset-v2, English splits (chat 627,720 + code 175,000 + math 239,467 + stem 355,000 = 1,397,187 single-exchange rows), tokenized at 32,768 tokens.
# Each row keeps the header of its own `reasoning` flag: "on" (545,844 chat rows) -> `Reasoning: /think` with a reasoning block, "off" (851,343 rows) -> `/nothink`.
# Built by build/nemotron_v2/build.sbatch (build_nemotron_v2.py). 1,358,785 of these rows are sampled for the matched run.
SOURCE_DATA=${SOURCE_DATA:-$PROJECT_ROOT/data/nemotron_v2_en_seq$SEQ_LENGTH}
