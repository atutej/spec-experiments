"""Build the mixed datasets of the scaling study: the same prompts at every rho, a share rho of the tokens from Dr. Doom's replies.

    build_mixes.py [--rhos 0 0.25 0.5 1] [--fractions 1 0.25 0.5] [--out DIR] [--limit N] [--seed 0] [--force] [--think-only] [--plan-only]

Each of the 281,000 prompts of datakit_tg appears once in every mix, with its Dr. Doom completion (datakit_tg) or its original completion
(datakit_orig, row `source_row`). Which prompts take the Dr. Doom completion is one fixed random order, so the choice is nested: the TG prompts
of a smaller rho are also TG in every larger one. A prefix of that order is cut where the TG share of the mix's tokens (rows' total
tokens, prompt included) is closest to rho. Rows keep datakit_tg's own order in every mix, so the end-of-run held-out rows (the trainer
holds out the last ones) are the same prompts everywhere.

--think-only keeps only the pool prompts whose system header is "Reasoning: /think" (header read from the pool rows' own input_ids and matched in
full: begin_of_text, system header, then the header text at its fixed place; /nothink shares its first four ids with /think and differs at the fifth) BEFORE the pool order is
drawn, so f is then a fraction of the /think prompts. datakit_orig is used as is (source_row is untouched). --plan-only prints the pool
and the token budget M(rho) of every mix and builds nothing. Give --out a new folder name that shows think-only.

A pool fraction f < 1 uses the first f of the prompts of one fixed seeded order (nested pools); the regenerated choice is made
within the pool, in the same seeded order restricted to it. Each OUT/mix_rhoNNN_fNNN (f in percent of the 281,000 prompts) holds the dataset in the layout the trainer reads (input_ids int32, loss_mask, seq_len, source_row), the draft
vocabulary the merge step would build from the mix (token_freq.pt/.json, d2t/t2d-32000.npy, from the supervised tokens), is_tg.npy
(which row is TG) and mix_manifest.json. A folder without that manifest is never overwritten. Run with the speculators env's Python.
"""

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

import paths

SAMPLE_CHECK = 500  # rows whose prompt is compared between the two sources
TOLERANCE = 0.002  # allowed distance of the achieved token share from rho
BLOCK = 1024
MARKER = "mix_manifest.json"
THINK_ONLY = False  # set by main(): recorded in every manifest


HEAD = [128000, 128006, 9125, 128007]  # <|begin_of_text|><|start_header_id|>system<|end_header_id|>
THINK = [26197, 287, 25, 611, 27963]            # "Reasoning: /think" (tool-calling rows continue with "\n### Tools", the others with <|eot_id|>)
NOTHINK = [26197, 287, 25, 611, 2201, 27963]    # "Reasoning: /nothink"


def header_modes(tg) -> np.ndarray:
    """Per row of the pool: 1 = /think, 0 = /nothink, -1 = neither (full match of the header at its fixed place)."""
    import pyarrow.compute as pc

    out = []
    for chunk in tg.data.table.column("input_ids").chunks:
        head = pc.list_slice(chunk, 0, 12)
        ids = np.asarray(head.flatten().to_numpy(zero_copy_only=False)).reshape(len(chunk), 12)
        ok = (ids[:, :4] == HEAD).all(1)
        think = ok & (ids[:, 4:9] == THINK).all(1)
        nothink = ok & (ids[:, 4:10] == NOTHINK).all(1)
        assert not (think & nothink).any()
        out.append(np.where(think, 1, np.where(nothink, 0, -1)).astype(np.int8))
    return np.concatenate(out)


def first_supervised(mask) -> int:
    return int(np.argmax(np.asarray(mask) == 1))


def check_same_prompts(tg, orig, source, rng) -> None:
    """The prompt (everything before the first supervised token) must be identical in the two sources."""
    for i in rng.choice(len(source), size=min(SAMPLE_CHECK, len(source)), replace=False).tolist():
        a, b = tg[i], orig[int(source[i])]
        p, q = first_supervised(a["loss_mask"]), first_supervised(b["loss_mask"])
        if p != q or list(a["input_ids"][:p]) != list(b["input_ids"][:q]):
            raise SystemExit(f"row {i} (source_row {int(source[i])}): the prompts of the two sources differ")


def nested_choice(order, tg_len, orig_len, rhos):
    """For every rho, how many prompts of `order` take the TG completion, and the token share that gives."""
    t, o = tg_len[order].astype(np.float64), orig_len[order].astype(np.float64)
    tg_tokens = np.concatenate([[0.0], np.cumsum(t)])
    orig_left = orig_len.sum() - np.concatenate([[0.0], np.cumsum(o)])
    share = tg_tokens / (tg_tokens + orig_left)
    out = {}
    for rho in rhos:
        count = int(np.argmin(np.abs(share - rho)))
        if abs(share[count] - rho) > TOLERANCE:
            raise SystemExit(f"rho {rho}: the closest token share is {share[count]:.4f}")
        out[rho] = (count, float(share[count]))
    return out


def build_one(rho, f, count, achieved, order, positions, tg, orig, source, tg_len, orig_len, out_root: Path, seed, force) -> None:
    from datasets import Dataset, Features, Sequence, Value

    name = f"mix_rho{round(rho * 100):03d}_f{round(f * 100):03d}"
    out = out_root / name
    if out.exists():
        if not (out / MARKER).exists():
            raise SystemExit(f"{out} exists and was not made by this tool (no {MARKER}); refusing to touch it")
        if not force:
            print(f"{name}: exists, skipped (--force rebuilds)", flush=True)
            return
        shutil.rmtree(out)
    is_tg = np.zeros(len(positions), dtype=bool)   # aligned with `positions` (the pool's rows, in datakit_tg's order)
    is_tg[order[:count]] = True
    counts = np.zeros(paths.TARGET_VOCAB, dtype=np.int64)
    totals = {"tokens": 0, "tg_tokens": 0, "supervised": 0}

    def rows():
        for start in range(0, len(positions), BLOCK):
            stop = min(start + BLOCK, len(positions))
            tg_block = tg[positions[start:stop].tolist()]
            wanted = [i for i in range(start, stop) if not is_tg[i]]
            orig_block = orig[[int(source[positions[i]]) for i in wanted]] if wanted else None
            at = {i: k for k, i in enumerate(wanted)}
            for i in range(start, stop):
                if is_tg[i]:
                    ids, mask = tg_block["input_ids"][i - start], tg_block["loss_mask"][i - start]
                else:
                    ids, mask = orig_block["input_ids"][at[i]], orig_block["loss_mask"][at[i]]
                ids, mask = np.asarray(ids, dtype=np.int32), np.asarray(mask, dtype=np.int64)
                assert len(ids) == len(mask) == (tg_len[positions[i]] if is_tg[i] else orig_len[positions[i]])
                counts[:] += np.bincount(ids[mask == 1], minlength=paths.TARGET_VOCAB)[: paths.TARGET_VOCAB]
                totals["tokens"] += len(ids)
                totals["tg_tokens"] += len(ids) if is_tg[i] else 0
                totals["supervised"] += int(mask.sum())
                yield {"input_ids": ids, "loss_mask": mask, "seq_len": len(ids), "source_row": int(source[positions[i]])}

    features = Features(
        {"input_ids": Sequence(Value("int32")), "loss_mask": Sequence(Value("int64")), "seq_len": Value("int64"), "source_row": Value("int64")}
    )
    cache = out_root / f".gen_cache_{name}"
    shutil.rmtree(cache, ignore_errors=True)
    started = time.time()
    ds = Dataset.from_generator(rows, features=features, cache_dir=str(cache))
    assert len(ds) == len(positions)
    ds.set_format("torch")   # recorded in state.json: the trainer expects torch tensors (.tolist()), as the merge step of the regeneration pipeline writes them
    ds.save_to_disk(str(out), num_shards=max(1, len(ds) // 30000))
    shutil.rmtree(cache, ignore_errors=True)
    write_vocab(out, counts)
    np.save(out / "is_tg.npy", is_tg)
    manifest = {
        "rho_target": rho, "pool_fraction": f, "prompts": len(positions), "rho_tokens": totals["tg_tokens"] / totals["tokens"], "rho_planned": achieved,
        "rows": len(ds), "tg_rows": int(is_tg.sum()), "tokens": totals["tokens"], "tg_tokens": totals["tg_tokens"],
        "supervised_tokens": totals["supervised"], "seed": seed, "think_only": bool(THINK_ONLY),
        "is_tg_sha256": hashlib.sha256(is_tg.tobytes()).hexdigest(), "positions_sha256": hashlib.sha256(positions.tobytes()).hexdigest(),
        "inputs": {"orig": str(paths.ORIG), "tg": str(paths.TG)}, "seconds": round(time.time() - started),
    }
    (out / MARKER).write_text(json.dumps(manifest, indent=1))
    print(f"{name}: {json.dumps(manifest)}", flush=True)


def write_vocab(out: Path, counts: np.ndarray) -> None:
    """The draft vocabulary the merge step builds: token_freq.pt (dict id -> count of supervised tokens) and the d2t/t2d maps."""
    import torch
    from speculators.train.vocab_mapping import build_vocab_mappings_from_distribution

    freq = {int(i): int(c) for i, c in enumerate(counts) if c > 0}
    torch.save(freq, out / "token_freq.pt")
    (out / "token_freq.json").write_text(json.dumps({str(k): v for k, v in freq.items()}))
    d2t, t2d = build_vocab_mappings_from_distribution(token_freq_dict=freq, draft_vocab_size=paths.DRAFT_VOCAB, target_vocab_size=paths.TARGET_VOCAB)
    np.save(out / f"d2t-{paths.DRAFT_VOCAB}.npy", d2t.cpu().numpy())
    np.save(out / f"t2d-{paths.DRAFT_VOCAB}.npy", t2d.cpu().numpy())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rhos", type=float, nargs="+", default=[0.0, 0.25, 0.5, 1.0])
    parser.add_argument("--fractions", type=float, nargs="+", default=[1.0, 0.25, 0.5], help="pool sizes as fractions of the prompts")
    parser.add_argument("--out", type=Path, default=paths.DATA)
    parser.add_argument("--limit", type=int, help="use only the first N prompts (a test)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--think-only", action="store_true", help="pool = the /think prompts of datakit_tg")
    parser.add_argument("--plan-only", action="store_true", help="print the pool and M(rho) of every mix, build nothing")
    args = parser.parse_args()
    global THINK_ONLY
    THINK_ONLY = args.think_only
    if not args.out.is_absolute():
        raise SystemExit("--out must be an absolute path")
    from datasets import load_from_disk

    tg, orig = load_from_disk(str(paths.TG)), load_from_disk(str(paths.ORIG))
    if args.limit:
        tg = tg.select(range(args.limit))
    source = np.asarray(tg["source_row"], dtype=np.int64)
    assert len(set(source.tolist())) == len(source) and source.max() < len(orig), "source_row is not a set of distinct rows of datakit_orig"
    tg_len = np.asarray(tg["seq_len"], dtype=np.int64)
    orig_len = np.asarray(orig.select(source.tolist())["seq_len"], dtype=np.int64)
    rng = np.random.default_rng(args.seed)
    check_same_prompts(tg, orig, source, rng)
    eligible = np.arange(len(source))
    if args.think_only:
        modes = header_modes(tg)
        print(f"headers: {int((modes == 1).sum())} /think, {int((modes == 0).sum())} /nothink, {int((modes < 0).sum())} neither, of {len(modes)} prompts "
              f"(/think share {np.mean(modes == 1):.4f} of rows, {tg_len[modes == 1].sum() / tg_len.sum():.4f} of TG tokens, "
              f"{orig_len[modes == 1].sum() / orig_len.sum():.4f} of original tokens)", flush=True)
        eligible = np.flatnonzero(modes == 1)
    pool_order = eligible[rng.permutation(len(eligible))]   # nested pools: the first f of this order
    regen_order = rng.permutation(len(source))  # which prompts take the regenerated completion: this order restricted to the pool
    args.out.mkdir(parents=True, exist_ok=True)
    for f in args.fractions:
        positions = np.sort(pool_order[: int(round(f * len(eligible)))])
        in_pool = np.zeros(len(source), dtype=bool)
        in_pool[positions] = True
        local = np.full(len(source), -1, dtype=np.int64)
        local[positions] = np.arange(len(positions))
        order = local[regen_order[in_pool[regen_order]]]   # indices into `positions`, in the regeneration order
        plan = nested_choice(order, tg_len[positions], orig_len[positions], args.rhos)
        print(f"f={f}: {len(positions)} prompts; tokens {orig_len[positions].sum():,} original, {tg_len[positions].sum():,} TG; plan {plan}", flush=True)
        if args.plan_only:
            t, o = tg_len[positions][order].astype(np.int64), orig_len[positions][order].astype(np.int64)
            for rho in args.rhos:
                count, achieved = plan[rho]
                mix = int(t[:count].sum() + o[count:].sum())
                print(f"  rho={rho}: {count} TG prompts, achieved share {achieved:.4f}, M = {mix / 1e9:.3f}B tokens", flush=True)
            continue
        for rho in args.rhos:
            count, achieved = plan[rho]
            build_one(rho, f, count, achieved, order, positions, tg, orig, source, tg_len, orig_len, args.out, args.seed, args.force)


if __name__ == "__main__":
    sys.exit(main())
