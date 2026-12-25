"""Regen experiment, planning: how many passes each mix needs, and which prompts need new rollouts.

    python tools/plan_regen.py --source nemotron_v2_r10 [--C 48]

The regen experiment compares two ways of training for more than one pass over a mix:
  reuse   every pass uses the same rollout of each rollout prompt (as in the main grid);
          generation is paid once:      C = ct*D + cg*T_gen*min(D/M, 1)
  regen   pass j uses a new rollout (sample j) of each rollout prompt;
          generation is paid every pass: C = ct*D + cg*s*D
Both are trained from "unrolled" datasets (build_unrolled.py) that hold K passes in a row; the
trainer shuffles them, and smaller budgets train on a part of them. K is the number of passes the
largest budget --C needs. A share gets a regen version only if its reuse run repeats its rollouts
(reuse passes > 1 at --C); otherwise regen and reuse are the same run.

Writes
  results/regen_<source>.json             per share: passes of reuse and regen at --C, K of each
  DATA/<source>/regen_rows/sample_<j>.npy  source rows that need rollout sample j (j = 2, 3, ...);
                                           sample 1 is the rollout the paired dataset already holds
Run with the speculators env's Python.
"""

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exact_budget import d_exact  # noqa: E402
from paths import DATA, INPUTS, PROJECT_ROOT, RESULTS  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True)
    ap.add_argument("--C", type=float, default=48)
    args = ap.parse_args()

    from datasets import load_from_disk

    source_info = json.loads((INPUTS / f"{args.source}.json").read_text())
    cg = json.loads((RESULTS / f"plan_{args.source}.json").read_text())["cg"]
    prices = json.loads((RESULTS / f"ct_share_{args.source}.json").read_text())
    points = sorted((float(k), v.get("ct_size_gpuh_per_btok", v["ct_gpuh_per_btok"]) * 1e-9) for k, v in prices.items())
    mixes = json.loads((RESULTS / f"shares_{args.source}.json").read_text())["shares"]
    paired = load_from_disk(str(PROJECT_ROOT / source_info["paired"])).select_columns(["source_row", "tg_len"]).with_format("numpy")[:]
    source_row = np.asarray(paired["source_row"], dtype=np.int64)
    rollout_len = np.asarray(paired["tg_len"], dtype=np.int64)

    samples_needed = np.zeros(len(source_row), dtype=np.int64)   # per paired row; 0 or 1 = no new rollout
    plan = []
    for m in mixes:
        s = m["share"]
        ct = float(np.interp(s, [p[0] for p in points], [p[1] for p in points]))
        D_reuse, _ = d_exact(args.C, ct, cg, m["T_gen"], m["M"])
        passes_reuse = D_reuse / m["M"]
        has_regen = s > 0 and passes_reuse > 1
        row = dict(share=s, ct_gpuh_per_btok=ct * 1e9, M=m["M"], T_gen=m["T_gen"],
                   reuse_passes=passes_reuse, reuse_K=math.ceil(passes_reuse), regen=has_regen)
        if has_regen:
            passes_regen = (args.C / (ct + cg * s)) / m["M"]
            row.update(regen_passes=passes_regen, regen_K=math.ceil(passes_regen))
            is_rollout = np.load(DATA / args.source / "selection" / f"share_{s:g}.npy")
            samples_needed[is_rollout] = np.maximum(samples_needed[is_rollout], row["regen_K"])
        plan.append(row)

    rows_dir = DATA / args.source / "regen_rows"
    rows_dir.mkdir(parents=True, exist_ok=True)
    samples = []
    for j in range(2, int(samples_needed.max()) + 1):
        rows = np.sort(source_row[samples_needed >= j])
        np.save(rows_dir / f"sample_{j}.npy", rows)
        samples.append(dict(sample=j, rows=int(len(rows)), est_tokens=int(rollout_len[samples_needed >= j].sum())))
    est_tokens = sum(x["est_tokens"] for x in samples)
    out = dict(source=args.source, C=args.C, cg=cg, mixes=plan, new_samples=samples,
               est_new_tokens=est_tokens, est_generation_gpuh=cg * est_tokens)
    (RESULTS / f"regen_{args.source}.json").write_text(json.dumps(out, indent=1))

    for r in plan:
        regen = f"regen {r['regen_passes']:5.2f} passes (K={r['regen_K']})" if r["regen"] else "no regen run"
        print(f"share {r['share']:<5g}: reuse {r['reuse_passes']:5.2f} passes (K={r['reuse_K']}), {regen}")
    print(f"new samples: " + ", ".join(f"#{x['sample']}: {x['rows']:,} rows" for x in samples)
          + f"; about {est_tokens / 1e9:.2f}B tokens, {cg * est_tokens:.0f} GPU-h")


if __name__ == "__main__":
    main()
