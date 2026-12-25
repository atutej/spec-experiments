"""Step 3: build one mix on disk, in the layout the trainer reads.

    python tools/build_mix.py --source nemotron_v2 --share 0.2 [--limit N] [--out DIR] [--force]
    (many mixes on one node: tools/build_all.sbatch)

Reads the selection written by plan_shares.py (DATA/<source>/selection/share_<s>.npy: True = the
prompt takes its rollout) and the scan order (DATA/<source>/order.npy; only its first keep_rows
prompts if inputs/<source>.json sets keep_rows), and writes DATA/<source>/mixes/share_<s>/ with
(--alpha <a> builds a first-design mix instead: selection/alpha_<a>.npy -> mixes/alpha_<a>/)
--rollouts-from DIR takes each rollout row from another paired dataset (matched by source_row), for
example a new rollout sample of the same prompts (regen experiment; give --out). The original rows
and everything else stay the same.
  Arrow shards   input_ids int32, loss_mask int64, seq_len, source_row (the source's row index of the prompt)   (torch format, as the trainer expects)
  token_freq.pt/.json, d2t-32000.npy, t2d-32000.npy   the draft vocabulary of THIS mix (from the supervised tokens of all its rows)
  is_rollout.npy  per mix row, mix_manifest.json
Rows are in the scan order of Algorithm 1 in every mix, so the rows the trainer holds out at the end (its validation split, taken by position before any shuffling) are the same prompts in every mix.
The trainer then visits the training rows in a seeded random order (the same for every cell on a mix), so a cell that stops early (every single-pass cell) trains on a random subset of the mix: its rollout
token share equals the mix's only in expectation, and the data of a smaller budget is the beginning of the data of a larger one on the same mix.
--parts K --part i builds only rows [i*n/K, (i+1)*n/K) of the mix into OUT.parts/part_iii (many processes at once); `--parts K --merge` then joins them (renames the shards, sums the
token counts, builds the vocabulary) into OUT, identical to a single-process build. --limit N builds only the first N rows of the order (a test; give --out a scratch folder). A folder without mix_manifest.json is never overwritten. Run with the speculators env's Python.
"""

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402

BLOCK = 1024
MARKER = "mix_manifest.json"
PART_MARKER = "part_manifest.json"
PROMPT_CHECK = 500  # rows whose prompt (everything before the first supervised token) is compared between the two versions


def first_supervised(mask) -> int:
    return int(np.argmax(np.asarray(mask) == 1))


def write_vocab(out: Path, counts: np.ndarray) -> None:
    """token_freq.pt (id -> count of supervised tokens) and the d2t/t2d maps of the draft vocabulary."""
    import torch
    from speculators.train.vocab_mapping import build_vocab_mappings_from_distribution

    freq = {int(i): int(c) for i, c in enumerate(counts) if c > 0}
    torch.save(freq, out / "token_freq.pt")
    (out / "token_freq.json").write_text(json.dumps({str(k): v for k, v in freq.items()}))
    d2t, t2d = build_vocab_mappings_from_distribution(token_freq_dict=freq, draft_vocab_size=paths.DRAFT_VOCAB, target_vocab_size=paths.TARGET_VOCAB)
    np.save(out / f"d2t-{paths.DRAFT_VOCAB}.npy", d2t.cpu().numpy())
    np.save(out / f"t2d-{paths.DRAFT_VOCAB}.npy", t2d.cpu().numpy())


def merge(out: Path, args, inp, order, is_roll) -> None:
    """Join the parts of one mix: shards renamed into OUT (global numbering), state.json / dataset_info.json rewritten, token counts summed, vocabulary built."""
    parts_dir = out.with_name(out.name + ".parts")
    dirs = [parts_dir / f"part_{i:03d}" for i in range(args.parts)]
    missing = [str(d) for d in dirs if not (d / PART_MARKER).exists()]
    if missing:
        raise SystemExit(f"cannot merge: unfinished parts {missing}")
    infos = [json.loads((d / PART_MARKER).read_text()) for d in dirs]
    assert [i["lo"] for i in infos][1:] == [i["hi"] for i in infos][:-1] and infos[0]["lo"] == 0 and infos[-1]["hi"] == len(order), "parts do not tile the mix"
    files = [f for d in dirs for f in sorted(d.glob("data-*.arrow"))]
    out.mkdir(parents=True)
    names = []
    for k, f in enumerate(files):
        names.append(f"data-{k:05d}-of-{len(files):05d}.arrow")
        f.rename(out / names[-1])
    state = json.loads((dirs[0] / "state.json").read_text())
    state["_data_files"] = [{"filename": n} for n in names]
    (out / "state.json").write_text(json.dumps(state, indent=2))
    size = sum((out / n).stat().st_size for n in names)
    rows = sum(i["rows"] for i in infos)
    info = json.loads((dirs[0] / "dataset_info.json").read_text())
    info["dataset_size"] = info["download_size"] = info["size_in_bytes"] = size
    for sp in info["splits"].values():
        sp["num_bytes"], sp["num_examples"] = size, rows
    (out / "dataset_info.json").write_text(json.dumps(info, indent=2))
    counts = sum(np.load(d / "counts.npy") for d in dirs)
    write_vocab(out, counts)
    np.save(out / "is_rollout.npy", is_roll)
    tot = {k: sum(i.get(k, 0) for i in infos) for k in ("tokens", "rollout_tokens", "supervised", "clipped_rows", "short_rows", "orig_tokens_same_rows")}
    manifest = dict(source=args.source, alpha=args.alpha, share=args.share, rows=rows, rollout_rows=int(is_roll.sum()), tokens=tot["tokens"], rollout_tokens=tot["rollout_tokens"],
                    token_share=tot["rollout_tokens"] / tot["tokens"], supervised_tokens=tot["supervised"], limit=args.limit,
                    is_rollout_sha256=hashlib.sha256(is_roll.tobytes()).hexdigest(), order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),
                    paired=str(paths.PROJECT_ROOT / inp["paired"]), parts=args.parts, seconds=sum(i["seconds"] for i in infos),
                    rollouts_from=str(args.rollouts_from) if args.rollouts_from else None, clip_to_orig=args.clip_to_orig, clipped_rows=tot["clipped_rows"], short_rows=tot["short_rows"], orig_tokens_same_rows=tot["orig_tokens_same_rows"])
    (out / MARKER).write_text(json.dumps(manifest, indent=1))
    shutil.rmtree(parts_dir)
    print(json.dumps(manifest))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--alpha", type=float, help="old naming: the mix of cost share alpha (DATA/<source>/selection/alpha_<a>.npy -> mixes/alpha_<a>)")
    g.add_argument("--share", type=float, help="the mix of rollout TOKEN share s_gen (selection/share_<s>.npy -> mixes/share_<s>)")
    ap.add_argument("--limit", type=int, help="build only the first N rows of the scan order (a test)")
    ap.add_argument("--out", type=Path, help="default: DATA/<source>/mixes/alpha_<a> or share_<s>")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--part", type=int)
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--rollouts-from", type=Path, help="a paired dataset with new rollouts of (some of) the same prompts")
    args = ap.parse_args()
    assert args.parts >= 1 and (args.parts == 1 or args.merge or args.part is not None), "--parts K needs --part i or --merge"

    from datasets import Dataset, Features, Sequence, Value, load_from_disk

    inp = json.loads((paths.INPUTS / f"{args.source}.json").read_text())
    src_dir = paths.DATA / args.source
    key = f"share_{args.share:g}" if args.share is not None else f"alpha_{args.alpha:g}"
    is_roll_all = np.load(src_dir / "selection" / f"{key}.npy")
    args.clip_to_orig = bool(inp.get("clip_to_orig", False))   # length control: every rollout row is cut to the length of the ORIGINAL row of the same prompt (kept whole if shorter; no end-of-turn token is added)
    order = np.load(src_dir / "order.npy")
    paired = load_from_disk(str(paths.PROJECT_ROOT / inp["paired"]))
    assert len(is_roll_all) == len(order) == len(paired) == inp["n"], (len(is_roll_all), len(order), len(paired), inp["n"])
    if inp.get("keep_rows"):                                              # a smaller source: the first keep_rows prompts of the scan order (as plan_shares.py)
        order = order[: int(inp["keep_rows"])]
    if args.limit:
        order = order[: args.limit]
    is_roll = is_roll_all[order]                                          # per mix row
    meta = paired.select_columns(["source_row", "orig_len", "tg_len"]).with_format("numpy")[:]
    source_row, orig_len, tg_len = (np.asarray(meta[k], dtype=np.int64) for k in ("source_row", "orig_len", "tg_len"))
    ds_tg = paired.select_columns(["tg_input_ids", "tg_loss_mask"])
    ds_orig = paired.select_columns(["orig_input_ids", "orig_loss_mask"])
    tg_row = np.arange(len(paired))                                       # where each paired row's rollout is read
    if args.rollouts_from:                                                # rollouts from another sample of the same prompts
        other = load_from_disk(str(args.rollouts_from))
        other_meta = other.select_columns(["source_row", "tg_len", "status"]).with_format("numpy")[:]
        position = {int(r): k for k, r in enumerate(other_meta["source_row"])}
        needed = [int(i) for i in order[is_roll]]
        missing = [i for i in needed if int(source_row[i]) not in position]
        if missing:
            raise SystemExit(f"{args.rollouts_from} lacks the rollouts of {len(missing)} rollout prompts of this mix (first paired row {missing[0]})")
        tg_row = np.full(len(paired), -1, dtype=np.int64)
        tg_len = tg_len.copy()
        for i in needed:
            tg_row[i] = position[int(source_row[i])]
            tg_len[i] = int(other_meta["tg_len"][tg_row[i]])
        ds_tg = other.select_columns(["tg_input_ids", "tg_loss_mask"])

    out = args.out or (src_dir / "mixes" / key)
    if out.exists():
        if not (out / MARKER).exists():
            raise SystemExit(f"{out} exists and was not made by this tool (no {MARKER}); refusing to touch it")
        if not args.force:
            print(f"{out}: exists, skipped (--force rebuilds)")
            return
        shutil.rmtree(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.merge:
        merge(out, args, inp, order, is_roll)
        return
    n_rows = len(order)
    lo, hi = (0, n_rows) if args.parts == 1 else (args.part * n_rows // args.parts, (args.part + 1) * n_rows // args.parts)
    target = out if args.parts == 1 else out.with_name(out.name + ".parts") / f"part_{args.part:03d}"
    if args.parts > 1:
        if (target / PART_MARKER).exists() and not args.force:
            print(f"{target}: exists, skipped")
            return
        shutil.rmtree(target, ignore_errors=True)
        target.parent.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(args.part or 0)
    for k in (lo + rng.choice(hi - lo, size=min(PROMPT_CHECK, hi - lo), replace=False)).tolist():   # both versions of a prompt must share the prompt
        i = int(order[k])
        if tg_row[i] < 0:                                                 # no rollout of this prompt in --rollouts-from (an original row)
            continue
        a, b = ds_orig[i], ds_tg[int(tg_row[i])]
        p, q = first_supervised(a["orig_loss_mask"]), first_supervised(b["tg_loss_mask"])
        if p != q or list(a["orig_input_ids"][:p]) != list(b["tg_input_ids"][:q]):
            raise SystemExit(f"mix row {k} (paired row {i}): the prompts of the two versions differ")

    counts = np.zeros(paths.TARGET_VOCAB, dtype=np.int64)
    totals = dict(tokens=0, rollout_tokens=0, supervised=0, clipped_rows=0, short_rows=0, orig_tokens_same_rows=0)

    def rows():
        for start in range(lo, hi, BLOCK):
            stop = min(start + BLOCK, hi)
            idx = order[start:stop].tolist()
            roll = is_roll[start:stop]
            got_tg = ds_tg[[int(tg_row[i]) for i, r in zip(idx, roll) if r]] if roll.any() else None
            got_orig = ds_orig[[i for i, r in zip(idx, roll) if not r]] if (~roll).any() else None
            at_tg = at_orig = 0
            for i, r in zip(idx, roll):
                if r:
                    ids, mask = got_tg["tg_input_ids"][at_tg], got_tg["tg_loss_mask"][at_tg]; at_tg += 1
                else:
                    ids, mask = got_orig["orig_input_ids"][at_orig], got_orig["orig_loss_mask"][at_orig]; at_orig += 1
                ids, mask = np.asarray(ids, dtype=np.int32), np.asarray(mask, dtype=np.int64)
                assert len(ids) == len(mask) == (tg_len[i] if r else orig_len[i]), (i, r)
                if r and args.clip_to_orig:
                    totals["clipped_rows"] += int(len(ids) > orig_len[i]); totals["short_rows"] += int(len(ids) < orig_len[i])
                    ids, mask = ids[: orig_len[i]], mask[: orig_len[i]]
                    totals["orig_tokens_same_rows"] += int(orig_len[i])
                counts[:] += np.bincount(ids[mask == 1], minlength=paths.TARGET_VOCAB)[: paths.TARGET_VOCAB]
                totals["tokens"] += len(ids)
                totals["rollout_tokens"] += len(ids) if r else 0
                totals["supervised"] += int(mask.sum())
                yield {"input_ids": ids, "loss_mask": mask, "seq_len": len(ids), "source_row": int(source_row[i])}

    features = Features({"input_ids": Sequence(Value("int32")), "loss_mask": Sequence(Value("int64")), "seq_len": Value("int64"), "source_row": Value("int64")})
    cache = out.parent / (f".gen_cache_{out.name}" + (f"_p{args.part}" if args.parts > 1 else ""))   # one per output: passes of one share are built at once
    shutil.rmtree(cache, ignore_errors=True)
    started = time.time()
    ds = Dataset.from_generator(rows, features=features, cache_dir=str(cache))
    assert len(ds) == hi - lo
    ds.set_format("torch")                                                # recorded in state.json: the trainer expects torch tensors
    ds.save_to_disk(str(target), num_shards=max(1, len(ds) // 30000))
    shutil.rmtree(cache, ignore_errors=True)
    if args.parts > 1:
        np.save(target / "counts.npy", counts)
        (target / PART_MARKER).write_text(json.dumps(dict(rows=len(ds), lo=lo, hi=hi, **totals, seconds=round(time.time() - started))))
        print(f"{target}: {len(ds)} rows, {totals['tokens']} tokens")
        return
    write_vocab(out, counts)
    np.save(out / "is_rollout.npy", is_roll)
    manifest = dict(source=args.source, alpha=args.alpha, share=args.share, rows=len(ds), rollout_rows=int(is_roll.sum()), tokens=totals["tokens"], rollout_tokens=totals["rollout_tokens"],
                    token_share=totals["rollout_tokens"] / totals["tokens"], supervised_tokens=totals["supervised"], limit=args.limit,
                    is_rollout_sha256=hashlib.sha256(is_roll.tobytes()).hexdigest(), order_sha256=hashlib.sha256(order.tobytes()).hexdigest(),
                    paired=str(paths.PROJECT_ROOT / inp["paired"]), seconds=round(time.time() - started),
                    rollouts_from=str(args.rollouts_from) if args.rollouts_from else None, clip_to_orig=args.clip_to_orig, clipped_rows=totals["clipped_rows"], short_rows=totals["short_rows"], orig_tokens_same_rows=totals["orig_tokens_same_rows"])
    (out / MARKER).write_text(json.dumps(manifest, indent=1))
    print(json.dumps(manifest))


if __name__ == "__main__":
    sys.exit(main())
