"""Token n-gram mismatch between a source's original completions and the target's own outputs.

For each source, Jensen-Shannon divergence (base 2) between the token n-gram frequencies of the original completions and of the target's
own rollouts on the same source's prompts, minus a noise floor (the same divergence between two disjoint sets of rollouts).
Assistant tokens only (the loss-masked tokens of orig_input_ids / tg_input_ids); see README.md for the method.

  python tools/ngram_js.py [--budget 10000000] [--sources datakit nemotron_v2 perfectblend] [--n 1 2]          (Dr. Doom, matched-regen stores)
  python tools/ngram_js.py --target cascade                                                                     (Nemotron-Cascade-2, generated rollouts)
  python tools/ngram_js.py --target generated --corpora DIR --rollouts DIR --sources S [S ...]                   (any other target)
"""
import argparse, json
import numpy as np
from datasets import load_from_disk
from pathlib import Path
from paths import STORES, CASCADE_CORPORA, CASCADE_ROLLOUTS

V = 1 << 18   # larger than any token id: a bigram (a, b) is the integer a * V + b


def collect(ds, rows, prefix, budget):
    """Assistant tokens of `prefix` ("orig" or "tg") from `rows`, in order, until `budget` tokens."""
    seqs, n = [], 0
    for i in rows:
        r = ds[int(i)]
        ids, mask = np.asarray(r[f"{prefix}_input_ids"]), np.asarray(r[f"{prefix}_loss_mask"], bool)
        if ids.size == 0 or not mask.any():
            continue
        t = ids[mask][: budget - n]
        seqs.append(t)
        n += t.size
        if n >= budget:
            break
    return seqs


def generated_corpora(source, budget, corpora_dir, rollouts_dir):
    """Originals from half A (tools/build_*_corpora.py) and the target's rollouts from halves A and B (tools/gen_rollouts.py)."""
    def cut(seqs):
        out, n = [], 0
        for s in seqs:
            if n >= budget: break
            s = np.asarray(s[: budget - n]); out.append(s); n += s.size
        return out, n
    orig, no = cut(json.loads(l)["orig_ids"] for l in open(corpora_dir / f"{source}.jsonl") if '"half": "A"' in l)
    ra, na = cut(json.loads(l)["rollout_ids"] for l in open(rollouts_dir / f"{source}_A.jsonl"))
    rb, nb = cut(json.loads(l)["rollout_ids"] for l in open(rollouts_dir / f"{source}_B.jsonl"))
    if min(no, na, nb) < budget: print(f"  note: {source} has fewer tokens than the budget (originals {no:,}, rollouts A {na:,}, B {nb:,})")
    return orig, ra, rb


def ngram_keys(seqs, n):
    """One integer per n-gram occurrence (n = 1 or 2); n-grams never cross the boundary between two replies."""
    if n == 1:
        return np.concatenate(seqs).astype(np.int64)
    return np.concatenate([s[:-1].astype(np.int64) * V + s[1:] for s in seqs if s.size > 1])


def js_divergence(a, b):
    """Jensen-Shannon divergence (base 2, in [0, 1]) between the empirical distributions of two arrays of n-gram keys."""
    ka, ca = np.unique(a, return_counts=True)
    kb, cb = np.unique(b, return_counts=True)
    k = np.union1d(ka, kb)
    p, q = np.zeros(k.size), np.zeros(k.size)
    p[np.searchsorted(k, ka)] = ca / ca.sum()
    q[np.searchsorted(k, kb)] = cb / cb.sum()
    m = (p + q) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(0.5 * np.sum(np.where(p > 0, p * np.log2(p / m), 0)) + 0.5 * np.sum(np.where(q > 0, q * np.log2(q / m), 0)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--budget", type=int, default=10_000_000, help="assistant tokens per corpus")
    ap.add_argument("--target", choices=["drdoom", "cascade", "generated"], help="drdoom: matched-regen stores; cascade: Nemotron-Cascade-2 folders; generated: --corpora/--rollouts", default="drdoom")
    ap.add_argument("--sources", nargs="+")
    ap.add_argument("--corpora", type=Path, help="with --target generated: folder with <source>.jsonl (originals)")
    ap.add_argument("--rollouts", type=Path, help="with --target generated: folder with <source>_A/B.jsonl (rollouts)")
    ap.add_argument("--n", type=int, nargs="+", default=[1, 2], choices=[1, 2])
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    args.sources = args.sources or {"drdoom": list(STORES), "cascade": ["cascade_sft", "nemotron_v2", "perfectblend"], "generated": None}[args.target]
    print(f"target {args.target}, budget {args.budget:,} assistant tokens per corpus, seed {args.seed}")
    print("source         n  JS(original, rollout)  floor   excess")
    for source in args.sources:
        if args.target != "drdoom":
            dirs = (CASCADE_CORPORA, CASCADE_ROLLOUTS) if args.target == "cascade" else (args.corpora, args.rollouts)
            orig_a, roll_a, roll_b = generated_corpora(source, args.budget, *dirs)
        else:
            ds = load_from_disk(str(STORES[source]))
            rows = np.random.default_rng(args.seed).permutation(len(ds))
            a, b = rows[: len(rows) // 2], rows[len(rows) // 2:]       # two disjoint halves of the prompts
            orig_a = collect(ds, a, "orig", args.budget)               # originals from half A
            roll_b = collect(ds, b, "tg", args.budget)                 # rollouts from half B
            roll_a = collect(ds, a, "tg", args.budget)                 # rollouts from half A (noise floor)
        for n in args.n:
            d = js_divergence(ngram_keys(orig_a, n), ngram_keys(roll_b, n))
            floor = js_divergence(ngram_keys(roll_a, n), ngram_keys(roll_b, n))
            print(f"{source:14s} {n}  {d:21.4f}  {floor:.4f}  {d - floor:.4f}", flush=True)


if __name__ == "__main__":
    main()
