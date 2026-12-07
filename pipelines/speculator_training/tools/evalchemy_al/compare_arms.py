#!/usr/bin/env python
"""Compare acceptance lengths of several drafters (arm label prefixes) from run_evalchemy_al.sbatch result dirs. Reads only spec_metrics.json and status files, like collect_results.py,
but for any number of arms.

  python compare_arms.py <results_dir> --arm A=Datakit-Orig-24h --arm T19=Datakit-TG-19h --arm T24=Datakit-TG-24h [--seeds policy 43] [--out-md X.md] [--out-csv X.csv]

A run counts only when its status is exit=0 (killed or failed runs are skipped); two successful runs for one (arm, task, seed) cell stop the script. Only --seeds are compared
(default: the policy seed and seed 43, the protocol of RESULTS.md); an arm/task with a missing seed is reported with the seeds it has.
"""
import argparse, csv, json, statistics
from collections import defaultdict
from pathlib import Path

NOTHINK = ["gsm8k-0shot", "humanevalplus", "mbppplus", "ifbench", "cruxeval", "triviaqa"]
THINK = ["math500", "aime24", "gpqa-diamond"]

p = argparse.ArgumentParser()
p.add_argument("results_dir"); p.add_argument("--arm", action="append", required=True, help="PREFIX=label")
p.add_argument("--seeds", nargs="+", default=["policy", "43"]); p.add_argument("--out-md"); p.add_argument("--out-csv")
a = p.parse_args()
arms = [x.split("=", 1) for x in a.arm]
cells = {}
for status in sorted(Path(a.results_dir).glob("*/seed*/*/status")):
    if status.read_text().strip() != "exit=0":
        continue
    run = status.parent; seed, task = run.parent.name[len("seed"):], run.name
    prefix = run.parent.parent.name.split("_", 1)[0]
    if seed not in a.seeds:
        continue
    m = json.loads((run / "spec_metrics.json").read_text()); key = (prefix, task, seed)
    if key in cells:
        raise SystemExit(f"two successful runs for {key}")
    cells[key] = m["acceptance_length"]
def vals(prefix, task): return [cells[(prefix, task, s)] for s in a.seeds if (prefix, task, s) in cells]
def cellstr(prefix, task):
    v = vals(prefix, task)
    return "-" if not v else f"{statistics.mean(v):.3f}" + ("" if len(v) == len(a.seeds) else f" ({len(v)}/{len(a.seeds)} seeds)")
lines = ["| Task | thinking | " + " | ".join(l for _, l in arms) + " |", "|---|---|" + "---|" * len(arms)]
for t in NOTHINK + THINK:
    lines.append(f"| {t} | {'on' if t in THINK else 'off'} | " + " | ".join(cellstr(pf, t) for pf, _ in arms) + " |")
def avg(pf, tasks):
    per = [statistics.mean(vals(pf, t)) for t in tasks if len(vals(pf, t)) == len(a.seeds)]
    return f"{statistics.mean(per):.3f} ({len(per)} tasks)" if per else "-"
for name, tasks in (("Average, all 9 tasks", NOTHINK + THINK), ("Average, thinking off (6)", NOTHINK), ("Average, thinking on (3)", THINK)):
    lines.append(f"| **{name}** | | " + " | ".join(avg(pf, tasks) for pf, _ in arms) + " |")
md = "\n".join(lines); print(md)
if a.out_md: Path(a.out_md).write_text(md + "\n")
if a.out_csv:
    with open(a.out_csv, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["arm", "task", "seed", "acceptance_length"])
        for (pf, t, s), al in sorted(cells.items()):
            if pf in dict(arms): w.writerow([pf, t, s, f"{al:.4f}"])
