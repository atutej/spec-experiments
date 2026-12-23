"""Step 1: the scan order and the generation price of a source.

    python tools/plan.py --source perfectblend [--seed 0]

What later steps use from it:
  DATA/<source>/order.npy        the fixed random order (seeded permutation) in which Algorithm 1
                                 scans the prompts (plan_shares.py)
  results/plan_<source>.json     "cg": the generation price, GPU-h per rollout token,
                                 cg = 1 / (g x L1), with g the measured generation rate (rows per
                                 GPU-h, inputs/<source>.json) and L1 the mean rollout row length

It also writes the mixes and budgets of the first design (named by cost share alpha:
selection/alpha_<a>.npy and the "mixes"/"cells" of plan_<source>.json). The current grid does not
use them, except that PerfectBlend's training prices were measured on those mixes (make_cell.py).
Reads the per-row lengths (orig_len, tg_len: total tokens of a row) of the paired dataset named in
inputs/<source>.json. Run with the speculators env's Python.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from algorithm1 import cost_share, select, target_token_share  # noqa: E402
from paths import DATA, INPUTS, PROJECT_ROOT, RESULTS  # noqa: E402


def lengths(paired: Path):
    from datasets import load_from_disk

    d = load_from_disk(str(paired)).select_columns(["orig_len", "tg_len"]).with_format("numpy")
    return np.asarray(d["orig_len"], dtype=np.int64), np.asarray(d["tg_len"], dtype=np.int64)


def training_tokens(C: float, ct: float, cg: float, t_gen: int, m: int):
    """D(C): single pass if D <= M (generation grows with D), else one full generation pass plus the remaining budget for training."""
    d1 = C / (ct + cg * t_gen / m)
    return (d1, "single-pass") if d1 <= m else ((C - cg * t_gen) / ct, "multi-pass")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True)
    ap.add_argument("--alphas", type=float, nargs="+", default=[0, 0.25, 0.5, 0.75, 1])
    ap.add_argument("--budgets", type=float, nargs="+", default=[24, 48, 96])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    inp = json.loads((INPUTS / f"{args.source}.json").read_text())
    orig, tg = lengths(PROJECT_ROOT / inp["paired"])
    n = len(orig)
    assert n == inp["n"], (n, inp["n"])
    L0, L1 = orig.mean(), tg.mean()
    ct = 1.0 / inp["r_train_tok_per_gpuh"]
    cg = 1.0 / (inp["g_rows_per_gpuh"] * L1)
    order = np.random.default_rng(args.seed).permutation(n)
    out_dir = DATA / args.source
    (out_dir / "selection").mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "order.npy", order)

    print(f"{args.source}: N={n:,} L0={L0:,.0f} L1={L1:,.0f}  ct={ct * 1e9:.1f} cg={cg * 1e9:.1f} GPU-h per B tokens")
    mixes, cells = [], []
    for a in args.alphas:
        s_star = target_token_share(a, ct, cg)
        is_roll, t_gen, t_orig = select(orig, tg, order, s_star)
        m = t_gen + t_orig
        np.save(out_dir / "selection" / f"alpha_{a:g}.npy", is_roll)
        mixes.append(dict(alpha=a, s_star=s_star, token_share=t_gen / m, cost_share=cost_share(t_gen, t_orig, ct, cg), rollout_rows=int(is_roll.sum()),
                          row_share=float(is_roll.mean()), T_gen=int(t_gen), T_orig=int(t_orig), M=int(m)))
        for C in args.budgets:
            D, regime = training_tokens(C, ct, cg, t_gen, m)
            gen_h = cg * t_gen * min(D / m, 1.0)
            cells.append(dict(alpha=a, C=C, D=int(D), epochs=D / m, regime=regime, train_gpu_h=ct * D, gen_gpu_h_charged=gen_h, train_two_node_h=ct * D / 8))
    plan = dict(source=args.source, N=n, L0=L0, L1=L1, ct=ct, cg=cg, seed=args.seed, mixes=mixes, cells=cells)
    (RESULTS / f"plan_{args.source}.json").write_text(json.dumps(plan, indent=1))

    print("alpha  s*     realized-token-share  cost-share  rollout-rows(share)    M (B tokens)")
    for x in mixes:
        print(f"{x['alpha']:<5g}  {x['s_star']:.3f}  {x['token_share']:.3f}                 {x['cost_share']:.3f}       {x['rollout_rows']:>9,} ({x['row_share']:.1%})   {x['M'] / 1e9:6.2f}")
    print("epochs e = D/M   " + "  ".join(f"C={C:g}" for C in args.budgets))
    for a in args.alphas:
        print(f"  alpha={a:<5g} " + "  ".join(f"{c['epochs']:6.2f}" for c in cells if c["alpha"] == a))
    print(f"training GPU-hours over the grid: {sum(c['train_gpu_h'] for c in cells):,.0f}  (budget charged: {sum(c['C'] for c in cells):,.0f})")


if __name__ == "__main__":
    main()
