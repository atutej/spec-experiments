"""Convert the prepared SPEED-Bench qualitative parquet (prepare_data.py output) to the JSONL layout AIPerf's `speed_bench_<category>` custom dataset reads.

    <aiperf venv>/bin/python to_aiperf_jsonl.py <test.parquet> <out.jsonl>

One row per sample: {"question_id": <32 chars>, "category": ..., "messages": [{"role": "user", "content": <turn>}, ...]} (one message per user turn; later turns are sent
with the live reply in between, see serve_speedbench.sh DISPATCH=sessions). Every row is checked with AIPerf's own SpeedBenchRow model, and rows that still hold NVIDIA's
placeholder text (an unresolved source) are refused. Needs pyarrow (the prep venv has it; the AIPerf venv does too) and aiperf.
"""
import json
import sys

import pyarrow.parquet as pq
from aiperf.dataset.loader.speed_bench import SpeedBenchRow

src, dst = sys.argv[1], sys.argv[2]
rows = pq.read_table(src).to_pylist()
n_turns = 0
with open(dst, "w") as f:
    for r in rows:
        row = {"question_id": r["question_id"], "category": r["category"], "messages": [{"role": "user", "content": t} for t in r["turns"]]}
        parsed = SpeedBenchRow.model_validate(row)
        if parsed.has_placeholder_turn():
            raise SystemExit(f"unresolved placeholder in sample {r['question_id']} ({r['category']}, {r['src_id']}): the prepared data is incomplete")
        n_turns += len(row["messages"])
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
print(f"wrote {len(rows)} samples, {n_turns} turns to {dst}")
