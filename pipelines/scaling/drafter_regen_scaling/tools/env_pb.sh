# Source before any tool to run the study on Open-PerfectBlend (Dr. Doom regeneration of 375,000 prompts) instead of Datakit.
export STUDY_NAME=drafter_regen_scaling_pb
export ORIG=/scratch/09749/atutej/marin_speculator/data/perfectblend_think_seq32768                                              # original completions (/think header), 1,358,785 rows
export TG=/scratch/09749/atutej/marin_speculator/runs/grug_dspark_drdoom_grug6t5_perfectblend_think_targetgen/data               # Dr. Doom completions of 375,000 of them (source_row)
export R_GEN=178.5e6   # measured: 24.2k gen tok/s/node x 2 nodes = 174M generated tokens per two-node hour, x (7,643 total / 7,457 generated) per row
