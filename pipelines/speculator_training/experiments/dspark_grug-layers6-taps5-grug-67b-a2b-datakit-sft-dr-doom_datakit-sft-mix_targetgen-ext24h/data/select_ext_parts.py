"""Pick a random 75-part-per-shard subset (75,000 rows) of the regenerated parts that the 281k Datakit-TG run did NOT use, and link them into PARTS_EXT.

    python3 data/select_ext_parts.py [--parts-per-shard 75] [--seed 0]

SRC (inputs/regen_parts, a copy of runs/grug_dspark_drdoom_targetgen/regen_parts on Vista: 2 shards x 400 parts x 500 rows) and inputs/subset_parts.json (the 562 parts the 281k run
trained on) are READ ONLY. Unused = SRC minus those 562 = 238 parts (119 per shard). Random parts, not a prefix (the rows that finished first are shorter), the same number per shard.
"""
import argparse, json, os, random
from pathlib import Path

# The work folder of this experiment (settings.sh WORK_DIR; build_data.sbatch exports it); default: <workspace>/runs/<name>.
WORK = Path(os.environ.get("WORK_DIR") or Path(__file__).resolve().parents[6] / "runs" / "grug_dspark_drdoom_grug6t5_datakit_targetgen_ext")
SRC, USED, DST = WORK / "inputs" / "regen_parts", WORK / "inputs" / "subset_parts.json", WORK / "inputs" / "parts_ext"
ap = argparse.ArgumentParser(); ap.add_argument("--parts-per-shard", type=int, default=75); ap.add_argument("--seed", type=int, default=0); a = ap.parse_args()
if DST.exists(): raise SystemExit(f"refusing: {DST} exists")
used = set(json.loads(USED.read_text())["parts"])
chosen = []
for shard in (0, 1):
    free = sorted(p for p in SRC.glob(f"part-s{shard}-*.parquet") if p.name not in used)
    assert len(free) == 119, (shard, len(free))
    chosen += sorted(random.Random(a.seed * 10 + shard).sample(free, a.parts_per_shard))
assert not (used & {p.name for p in chosen})
DST.mkdir(parents=True)
for p in chosen: os.symlink(p, DST / p.name)
for e in SRC.glob("errors-s*.jsonl"): os.symlink(e, DST / e.name)
(WORK / "inputs" / "ext_parts.json").write_text(json.dumps({"source": str(SRC), "seed": a.seed, "parts_per_shard": a.parts_per_shard, "parts": [p.name for p in chosen], "rows": 500 * len(chosen)}, indent=1))
print(f"linked {len(chosen)} unused parts ({500 * len(chosen):,} rows) into {DST}")
