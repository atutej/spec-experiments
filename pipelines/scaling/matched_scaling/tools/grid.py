"""Cells of the matched scaling grid by wave, with their training GPU-hours (from results/plan_<source>.json; run plan.py with every alpha and budget of grid.json first).

    python grid.py [--source datakit]     prints the waves; `from grid import cells` gives [(wave, alpha, C, seed)]
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import RESULTS  # noqa: E402

GRID = json.loads((Path(__file__).resolve().parent / "grid.json").read_text())


def cells():
    w1 = GRID["wave1"]
    out = [(1, a, C, s) for a in w1["alphas"] for C in w1["budgets"] for s in w1["seeds"]]
    nc = w1["noise_check"]
    out += [(1, nc["alpha"], nc["budget"], s) for s in nc["extra_seeds"]]
    done = {(a, C) for _, a, C, _ in out}
    out += [(2, a, C, 0) for a in GRID["alphas_all"] for C in GRID["budgets_all"] if (a, C) not in done]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", nargs="*", default=["datakit", "perfectblend"])
    args = ap.parse_args()
    for src in args.source:
        plan = json.loads((RESULTS / f"plan_{src}.json").read_text())
        by = {(c["alpha"], c["C"]): c for c in plan["cells"]}
        print(src)
        for wave in (1, 2):
            sel = [c for c in cells() if c[0] == wave]
            hours = sum(by[(a, C)]["train_gpu_h"] for _, a, C, _ in sel)
            print(f"  wave {wave}: {len(sel)} runs, training {hours:,.0f} GPU-hours ({hours / 8:,.0f} two-node hours)")
        total = sum(by[(a, C)]["train_gpu_h"] for _, a, C, _ in cells())
        print(f"  all: {len(cells())} runs, training {total:,.0f} GPU-hours")
