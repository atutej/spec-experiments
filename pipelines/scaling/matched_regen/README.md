# matched_regen

Matched regeneration: for each source, 1,358,785 uniformly sampled rows get their original conversation (rho = 0) and a version in which the target (Dr. Doom) rewrites every assistant turn (rho = 1, temperature 1, 32,768-token window). The two versions are paired row by row.

```
launch.sh        login-node entry point:  bash launch.sh --source <name> --rows N|full --nodes K [--seed S] [--tag T] [--shards 2:7 --num-shards 8]
settings.sh      settings shared by every source (model, window, paths, vLLM)
sources/<name>.sh   one file per source: where its tokenized store is, and which `Reasoning:` header its rows carry
build/           the scripts that built each source store (see build/README.md)
regen/           regen.sbatch (one job) and run_regen.sh (one vLLM server per node, then that node's shard)
pair/            pair_rows.py and pair.sbatch: merge original and regenerated rows into one Hugging Face dataset
logs/            Slurm outputs of finished jobs
```

Outputs go to `$PROJECT_ROOT/runs/matched_regen/<source>_<tag>/{regen_parts,paired,logs}`; rerunning a launch resumes (finished parts are skipped).
The regeneration engine is shared with older experiments: `pipelines/speculator_training/tools/regenerate_token_rows.py`.

To add a source: build its tokenized store (a Datakit-style Arrow directory with `manifest.json` and `state.json`), add `sources/<name>.sh` that sets `SOURCE_DATA`, and launch with `--source <name>`.
