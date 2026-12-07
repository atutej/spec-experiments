"""How different are the pre-FTPO SFT policy and Dr. Doom on Datakit held-out prompts?

    policy_diff.py prep    [--rows 300] [--max-len 16384] [--out DIR]     sample held-out rows -> DIR/rows.json (CPU; speculators env)
    policy_diff.py score   --model PATH --name NAME [--endpoint URL]      teacher-forced per-token log-probs from a running vLLM server -> DIR/score_NAME_{doom,orig}.npz
    policy_diff.py compare [--out DIR]                                    DIR/policy_diff.md and policy_diff.json

Rows: the held-out end of datakit_tg (the trainer holds out the last 0.5% of rows; 1,405 of 281,000), the same prompts in datakit_orig (source_row).
Each row is scored under both models in two versions of its completions: `doom` (Dr. Doom's own regenerated completions, i.e. samples of the Dr. Doom
policy) and `orig` (the original SFT-data completions). Only supervised (loss_mask = 1) positions count. The server is asked for prompt_logprobs=1:
the log-prob of every actual token and the model's top-1 token (no full distributions, so no exact KL).

compare reports, per version and over all supervised tokens (and per row, as mean and quartiles):
  mean log p_doom(y) and log p_base(y); the difference d = log p_doom(y) - log p_base(y)
  on the `doom` version (y ~ p_doom) the mean of d is an unbiased estimate of KL(p_doom || p_base) per token, on the `orig` version it is the shift of
  the log-likelihood of the original data; top-1 agreement of the two models (teacher-forced, same prefix); the share of tokens with |d| > 1 nat
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path

import numpy as np

import paths

OUT = paths.PIPELINE / "results" / "policy_diff"
HOLDOUT_FRACTION = 0.005  # the trainer's own split rule: the last 0.5% of the rows


def prep(a) -> None:
    from datasets import load_from_disk

    tg, orig = load_from_disk(str(paths.TG)), load_from_disk(str(paths.ORIG))
    n = len(tg)
    held = np.arange(int(n * (1 - HOLDOUT_FRACTION)), n)
    rng = np.random.default_rng(a.seed)
    rows = []
    for i in rng.permutation(held).tolist():
        t = tg[i]
        o = orig[int(t["source_row"])]
        if max(len(t["input_ids"]), len(o["input_ids"])) > a.max_len:
            continue
        p, q = int(np.argmax(np.asarray(t["loss_mask"]) == 1)), int(np.argmax(np.asarray(o["loss_mask"]) == 1))
        if p != q or list(t["input_ids"][:p]) != list(o["input_ids"][:q]):
            raise SystemExit(f"row {i}: the prompts of the two sources differ")
        rows.append({"tg_row": i, "source_row": int(t["source_row"]),
                     "doom": {"ids": [int(x) for x in t["input_ids"]], "mask": [int(x) for x in t["loss_mask"]]},
                     "orig": {"ids": [int(x) for x in o["input_ids"]], "mask": [int(x) for x in o["loss_mask"]]}})
        if len(rows) == a.rows:
            break
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "rows.json").write_text(json.dumps({"held_out_rows": len(held), "first_held_out": int(held[0]), "max_len": a.max_len, "seed": a.seed, "rows": rows}))
    sup = {v: sum(sum(r[v]["mask"]) for r in rows) for v in ("doom", "orig")}
    tot = {v: sum(len(r[v]["ids"]) for r in rows) for v in ("doom", "orig")}
    print(f"{len(rows)} rows of {len(held)} held out (cap {a.max_len} tokens); supervised tokens doom {sup['doom']:,} orig {sup['orig']:,}; total tokens {tot}")


async def _score(a) -> None:
    import aiohttp

    data = json.loads((a.out / "rows.json").read_text())["rows"]
    sem = asyncio.Semaphore(a.concurrency)
    conn = aiohttp.TCPConnector(limit=0)
    async with aiohttp.ClientSession(connector=conn, timeout=aiohttp.ClientTimeout(total=3600)) as session:
        async def one(row, version):
            ids = row[version]["ids"]
            body = {"model": a.model, "prompt": ids, "max_tokens": 1, "temperature": 0.0, "prompt_logprobs": 1}
            async with sem:
                async with session.post(f"{a.endpoint}/v1/completions", json=body) as resp:
                    out = await resp.json()
            if "choices" not in out:
                raise SystemExit(f"server error: {str(out)[:500]}")
            pl = out["choices"][0]["prompt_logprobs"]
            lp = np.full(len(ids), np.nan, dtype=np.float32)
            top1 = np.full(len(ids), -1, dtype=np.int32)
            for j, d in enumerate(pl):
                if d is None:
                    continue
                at = d.get(str(ids[j]))
                lp[j] = at["logprob"] if at is not None else np.nan
                for k, v in d.items():
                    if v.get("rank") == 1:
                        top1[j] = int(k)
            return lp, top1

        for version in ("doom", "orig"):
            results = await asyncio.gather(*[one(r, version) for r in data])
            np.savez_compressed(a.out / f"score_{a.name}_{version}.npz", **{f"lp{i}": r[0] for i, r in enumerate(results)}, **{f"top{i}": r[1] for i, r in enumerate(results)})
            print(f"{a.name} {version}: scored {len(results)} rows", flush=True)


def score(a) -> None:
    asyncio.run(_score(a))


def compare(a) -> None:
    data = json.loads((a.out / "rows.json").read_text())["rows"]
    res, lines = {}, []
    for version in ("doom", "orig"):
        base = np.load(a.out / f"score_base_{version}.npz")
        doom = np.load(a.out / f"score_doom_{version}.npz")
        per_row, d_all, agree_all, lb_all, ld_all = [], [], [], [], []
        for i, r in enumerate(data):
            m = np.asarray(r[version]["mask"]) == 1
            lb, ld = base[f"lp{i}"][m], doom[f"lp{i}"][m]
            ok = np.isfinite(lb) & np.isfinite(ld)
            d = (ld - lb)[ok]
            ag = (base[f"top{i}"][m] == doom[f"top{i}"][m])[ok]
            per_row.append((float(d.mean()), float(ag.mean())))
            d_all.append(d); agree_all.append(ag); lb_all.append(lb[ok]); ld_all.append(ld[ok])
        d, ag, lb, ld = map(np.concatenate, (d_all, agree_all, lb_all, ld_all))
        pr = np.asarray(per_row)
        res[version] = {
            "supervised_tokens": int(len(d)), "mean_logp_base": float(lb.mean()), "mean_logp_doom": float(ld.mean()),
            "mean_d_doom_minus_base": float(d.mean()), "per_row_mean_d_quartiles": np.percentile(pr[:, 0], [25, 50, 75]).tolist(),
            "top1_agreement": float(ag.mean()), "per_row_agreement_quartiles": np.percentile(pr[:, 1], [25, 50, 75]).tolist(),
            "share_abs_d_gt_1": float((np.abs(d) > 1).mean()), "share_d_lt_minus_1": float((d < -1).mean()), "share_d_gt_1": float((d > 1).mean()),
        }
    (a.out / "policy_diff.json").write_text(json.dumps(res, indent=1))
    lines += ["| version | supervised tokens | mean log p base | mean log p Dr. Doom | mean d = log p_doom - log p_base | top-1 agreement | share abs(d) > 1 |", "|---|---|---|---|---|---|---|"]
    for v, name in (("doom", "Dr. Doom completions (samples of Dr. Doom)"), ("orig", "original SFT-data completions")):
        x = res[v]
        lines.append(f"| {name} | {x['supervised_tokens']:,} | {x['mean_logp_base']:.4f} | {x['mean_logp_doom']:.4f} | {x['mean_d_doom_minus_base']:+.4f} | {x['top1_agreement']:.4f} | {x['share_abs_d_gt_1']:.4f} |")
    (a.out / "policy_diff.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines)); print(json.dumps(res, indent=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cmd", choices=["prep", "score", "compare"])
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--rows", type=int, default=300)
    parser.add_argument("--max-len", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model")
    parser.add_argument("--name")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000")
    parser.add_argument("--concurrency", type=int, default=32)
    a = parser.parse_args()
    if not a.out.is_absolute():
        raise SystemExit("--out must be an absolute path")
    {"prep": prep, "score": score, "compare": compare}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
