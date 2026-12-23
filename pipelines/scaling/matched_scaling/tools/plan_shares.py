"""Step 2: choose the rows of each mix (one mix per rollout token share).

    python tools/plan_shares.py --source perfectblend --shares 0 0.05 0.1 0.2 0.35 0.5 1

Every prompt of a source has two completions: the original and the target model's rollout.
For each share s, Algorithm 1 (algorithm1.py) scans the prompts in the source's fixed random
order (DATA/<source>/order.npy, written by plan.py) and takes the rollout whenever the rollout
token share so far is below s, the original otherwise.

Options in inputs/<source>.json:
  keep_rows      use only the first keep_rows prompts of the scan order (datakit_small = the
                 first 13.8% of Datakit). The scan is in order, so each mix is exactly the
                 first keep_rows rows of the full source's mix of that share.
  clip_to_orig   cut each rollout to its original's length (build_mix.py makes the same cut).

Writes
  DATA/<source>/selection/share_<s>.npy   per prompt: True = rollout   (build_mix.py reads it)
  results/shares_<source>.json            per mix: realized token share, T_gen, T_orig, M = size
Run with the speculators env's Python.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from algorithm1 import select  # noqa: E402
from paths import DATA, INPUTS, PROJECT_ROOT, RESULTS  # noqa: E402
from plan import lengths  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True)
    ap.add_argument("--shares", type=float, nargs="+", required=True)
    args = ap.parse_args()

    source_info = json.loads((INPUTS / f"{args.source}.json").read_text())
    orig_len, rollout_len = lengths(PROJECT_ROOT / source_info["paired"])   # total tokens of each row
    n = len(orig_len)
    assert n == source_info["n"], (n, source_info["n"])
    if source_info.get("clip_to_orig"):
        rollout_len = np.minimum(rollout_len, orig_len)

    order = np.load(DATA / args.source / "order.npy")
    assert len(order) == n
    if source_info.get("keep_rows"):
        order = order[: int(source_info["keep_rows"])]

    selection_dir = DATA / args.source / "selection"
    selection_dir.mkdir(parents=True, exist_ok=True)
    mixes = []
    for share in args.shares:
        is_rollout, t_gen, t_orig = select(orig_len, rollout_len, order, share)
        m = t_gen + t_orig
        np.save(selection_dir / f"share_{share:g}.npy", is_rollout)
        mixes.append(dict(
            share=share,
            token_share=t_gen / m,
            rollout_rows=int(is_rollout.sum()),
            row_share=float(is_rollout.sum() / len(order)),
            T_gen=int(t_gen),
            T_orig=int(t_orig),
            M=int(m),
        ))
        print(f"share {share:<5g}: realized {t_gen / m:.4f}  rollout rows {int(is_rollout.sum()):>9,} "
              f"({is_rollout.sum() / len(order):.1%})  M = {m / 1e9:6.3f}B tokens", flush=True)

    out = RESULTS / f"shares_{args.source}.json"
    out.write_text(json.dumps(dict(source=args.source, N=n, rows_used=len(order), shares=mixes), indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
