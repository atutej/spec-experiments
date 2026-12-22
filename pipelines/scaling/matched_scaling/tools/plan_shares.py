"""Mixes of the fresh start: Algorithm 1 with a target rollout TOKEN share s_gen (no cost model needed to build them).

    python plan_shares.py --source perfectblend --shares 0 0.05 0.1 0.2 0.35 0.5 1

Scans the prompts in the existing fixed random order (DATA/<source>/order.npy), writes DATA/<source>/selection/share_<s>.npy (bool per paired row: True = rollout) and results/shares_<source>.json
with each mix's realized token share, token counts, size M and rollout rows. The cost share alpha of a mix is NOT written here: it follows from the measured ct(s) (see exact_budget.py / README).
Run with the speculators env's Python.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from algorithm1 import select  # noqa: E402
from paths import DATA, INPUTS, PROJECT_ROOT, RESULTS  # noqa: E402
from plan import lengths  # noqa: E402

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--source", required=True)
ap.add_argument("--shares", type=float, nargs="+", required=True)
a = ap.parse_args()
inp = json.loads((INPUTS / f"{a.source}.json").read_text())
orig, tg = lengths(PROJECT_ROOT / inp["paired"]); n = len(orig); assert n == inp["n"]
if inp.get("clip_to_orig"):          # rollout rows cut to the original row's length (build_mix.py does the same cut)
    tg = np.minimum(tg, orig)
order = np.load(DATA / a.source / "order.npy"); assert len(order) == n
if inp.get("keep_rows"):             # a smaller source: only the first keep_rows prompts of the scan order (build_mix.py keeps the same rows)
    order = order[: int(inp["keep_rows"])]
(DATA / a.source / "selection").mkdir(parents=True, exist_ok=True)
mixes = []
for s in a.shares:
    is_roll, t_gen, t_orig = select(orig, tg, order, s); m = t_gen + t_orig
    np.save(DATA / a.source / "selection" / f"share_{s:g}.npy", is_roll)
    mixes.append(dict(share=s, token_share=t_gen / m, rollout_rows=int(is_roll.sum()), row_share=float(is_roll.sum() / len(order)), T_gen=int(t_gen), T_orig=int(t_orig), M=int(m)))
    print(f"share {s:<5g}: realized {t_gen / m:.4f}  rollout rows {int(is_roll.sum()):>9,} ({is_roll.sum() / len(order):.1%})  M = {m / 1e9:6.3f}B tokens", flush=True)
(RESULTS / f"shares_{a.source}.json").write_text(json.dumps(dict(source=a.source, N=n, rows_used=len(order), shares=mixes), indent=1))
print("wrote", RESULTS / f"shares_{a.source}.json")
