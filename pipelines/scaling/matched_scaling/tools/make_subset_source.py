"""Make a smaller source from an existing one: the first K prompts of its scan order.

    python tools/make_subset_source.py --parent nemotron_v2 --name nemotron_v2_r10 --epochs 10 --C 48

K is chosen so that the original-only run of the new source makes `--epochs` passes at budget
`--C`: the original tokens of the first K prompts add up to D0 / epochs, where D0 = C / ct(0) is
what that run trains on (ct(0) = the parent's training price of its original-only mix).
--keep-rows K sets K directly instead.

Writes (the new source reuses the parent's paired dataset, scan order and prices):
  inputs/<name>.json          the parent's input plus keep_rows and a note
  results/plan_<name>.json    the parent's generation price cg
  results/ct_share_<name>.json  the parent's training prices (token share -> ct)
  DATA/<name>/order.npy       a copy of the parent's scan order
Then run plan_shares.py --source <name> as for any source. Run with the speculators env's Python.
"""

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import DATA, INPUTS, PROJECT_ROOT, RESULTS  # noqa: E402
from plan import lengths  # noqa: E402


def parent_prices(parent: str):
    """The parent's training prices as {token share: {"ct_gpuh_per_btok": ...}} (ct_share format)."""
    share_file = RESULTS / f"ct_share_{parent}.json"
    if share_file.exists():
        return json.loads(share_file.read_text())
    # PerfectBlend: prices measured on the first design's mixes, keyed by their token share
    plan = json.loads((RESULTS / f"plan_{parent}.json").read_text())
    old = json.loads((RESULTS / "ct_per_mix.json").read_text())[parent]
    return {f"{m['token_share']:.6g}": {"ct_gpuh_per_btok": old[f"{m['alpha']:g}"]["ct"] * 1e9}
            for m in plan["mixes"] if f"{m['alpha']:g}" in old}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parent", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--epochs", type=float)
    ap.add_argument("--C", type=float)
    ap.add_argument("--keep-rows", type=int)
    args = ap.parse_args()

    parent = json.loads((INPUTS / f"{args.parent}.json").read_text())
    prices = parent_prices(args.parent)
    points = sorted((float(k), v.get("ct_size_gpuh_per_btok", v["ct_gpuh_per_btok"]) * 1e-9) for k, v in prices.items())
    ct0 = points[0][1]
    order = np.load(DATA / args.parent / "order.npy")
    if parent.get("keep_rows"):
        order = order[: int(parent["keep_rows"])]

    if args.keep_rows:
        keep = args.keep_rows
        target = None
    else:
        orig_len, _ = lengths(PROJECT_ROOT / parent["paired"])
        target = args.C / ct0 / args.epochs                      # original tokens the pool must hold
        cumulative = np.cumsum(orig_len[order])
        keep = int(np.searchsorted(cumulative, target)) + 1
    note = (f"the first {keep:,} prompts of {args.parent}'s scan order"
            + (f", so that its original-only run makes {args.epochs:g} epochs at C = {args.C:g} GPU-h"
               f" (original tokens {target / 1e9:.3f}B, ct(0) = {ct0 * 1e9:.2f} GPU-h per B tokens)" if target else ""))

    new_input = dict(parent, source=args.name, keep_rows=keep, subset_of=args.parent, subset_note=note)
    (INPUTS / f"{args.name}.json").write_text(json.dumps(new_input, indent=1))
    plan = json.loads((RESULTS / f"plan_{args.parent}.json").read_text())
    (RESULTS / f"plan_{args.name}.json").write_text(json.dumps(
        dict(source=args.name, N=plan["N"], cg=plan["cg"], note=f"cg copied from plan_{args.parent}.json; {note}", mixes=[], cells=[]), indent=1))
    (RESULTS / f"ct_share_{args.name}.json").write_text(json.dumps(prices, indent=1))
    (DATA / args.name).mkdir(parents=True, exist_ok=True)
    shutil.copy(DATA / args.parent / "order.npy", DATA / args.name / "order.npy")
    print(f"{args.name}: {note}")


if __name__ == "__main__":
    main()
