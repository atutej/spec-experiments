"""Collect the evaluation results into the acceptance-length grid (no fitting).

    make_grid.py [--out DIR]       writes <out>/al_grid.md, al_by_task.csv and al_cells.csv (default: the study's results/ folder)

A cell's acceptance length is the mean over the nine policy tasks of the mean over the two seeds (WRITEUP.md, Section 4.3); a cell with a missing
task or seed shows no value. The cell table also lists its D, epochs and the two seeds' mean absolute difference per task (a noise yardstick).
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import paths

TASKS = ["gsm8k-0shot", "humanevalplus", "mbppplus", "ifbench", "cruxeval", "triviaqa", "math500", "aime24", "gpqa-diamond"]
RHOS = [0.0, 0.25, 0.5, 1.0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=paths.PIPELINE / "results" / ("" if paths.STUDY_NAME == "drafter_regen_scaling" else paths.STUDY_NAME))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    cells = {}
    for cj in sorted(paths.CELLS.glob("C??_rho???_f???/cell.json")):
        info = json.loads(cj.read_text())
        if info["smoke"]:
            continue
        per = {}
        for f in paths.EVAL_RESULTS.glob(f"{info['name']}__g*/seed*/*/spec_metrics.json"):
            task, seed = f.parent.name, f.parent.parent.name
            per.setdefault(task, {})[seed] = json.loads(f.read_text())["acceptance_length"]
        full = all(t in per and len(per[t]) == 2 for t in TASKS)
        al = sum(sum(per[t].values()) / 2 for t in TASKS) / 9 if full else None
        spread = sum(abs(a - b) for a, b in (list(per[t].values()) for t in TASKS)) / 9 if full else None
        cells[info["name"]] = {"info": info, "per": per, "al": al, "spread": spread, "n_results": sum(len(v) for v in per.values())}
    with open(out / "al_cells.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cell", "C", "rho", "f", "prompts", "D_tokens", "epochs", "steps", "AL_mean_9_tasks", "seed_spread_mean_abs", "results_present_of_18"])
        for n, c in cells.items():
            i = c["info"]
            w.writerow([n, i["C"], i["rho"], i["f"], i["mix_prompts"], round(i["D_tokens"]), round(i["e"], 3), i["steps"], "" if c["al"] is None else round(c["al"], 4), "" if c["spread"] is None else round(c["spread"], 4), c["n_results"]])
    with open(out / "al_by_task.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["cell", "task", "seed", "acceptance_length"])
        for n, c in cells.items():
            for t, d in sorted(c["per"].items()):
                for s, v in sorted(d.items()):
                    w.writerow([n, t, s, round(v, 4)])
    by = {(c["info"]["C"], c["info"]["rho"], c["info"]["f"]): c for c in cells.values()}
    lines = ["# Acceptance length of the grid cells (f = 1: the full 281,000-prompt pool)", "",
             "Mean over the nine Marin-policy tasks of the mean over two seeds. A dash: the cell's evaluation is incomplete. Written by `tools/make_grid.py`; nothing is fitted.", "",
             "| C (two-node hours) | rho = 0 | rho = 0.25 | rho = 0.5 | rho = 1 |", "|---:|---:|---:|---:|---:|"]
    for C in sorted({k[0] for k in by}):
        row = [f"{by[(C, r, 1.0)]['al']:.3f}" if (C, r, 1.0) in by and by[(C, r, 1.0)]["al"] is not None else "-" for r in RHOS]
        lines.append(f"| {int(C)} | " + " | ".join(row) + " |")
    lines += ["", "## Cells", "", "| cell | D (B tokens) | epochs | AL | seed spread | results |", "|---|---:|---:|---:|---:|---:|"]
    for n, c in cells.items():
        i = c["info"]
        lines.append(f"| {n} | {i['D_tokens'] / 1e9:.2f} | {i['e']:.2f} | {'-' if c['al'] is None else format(c['al'], '.3f')} | {'-' if c['spread'] is None else format(c['spread'], '.3f')} | {c['n_results']}/18 |")
    (out / "al_grid.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main())
