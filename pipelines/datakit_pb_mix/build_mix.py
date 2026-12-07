"""A 530,000-row mix: 265,000 uniform random rows of 09.21 Datakit-orig + 265,000 uniform random rows of PB-TG (Dr. Doom's own /think replies), shuffled.

    python build_mix.py --out <new dir> [--n-each 265000] [--seed 0] [--shards 12]       (speculators env: pyarrow, torch, datasets)

Datakit rows come from the TRAINING shards of spec_data/datakit_orig (the LAST shard stays held out: the eval prompts come from it), uniform over all their rows.
PB-TG rows come from the merged PB-TG dataset (375,000 rows; 265,000 of them are used). Both are rewritten into the Datakit layout (input_ids / loss_mask int64, seq_len int64; other columns dropped).
The rows are shuffled once with the seed, so the trainer's positional validation split (the last 1 - train_data_ratio of the rows, ratio 0.999 = the last 530 rows) is a uniform sample of the mix.
token_freq.pt / .json = supervised-token counts of the mix, so the trainer's 32k draft vocabulary follows it. is_pb.npy = per row, 1 for PB-TG rows (in the on-disk order).
Memory: the selected rows are held as one small table per source shard (about 45 GB for 2.8B tokens, 16 bytes per token), then re-emitted in shuffled output shards; an Arrow list array
has int32 offsets, so every table that is ever concatenated stays well under 2^31 tokens (an output shard is about 230M tokens).
"""
import argparse, glob, json, os, sys, time
from pathlib import Path
import numpy as np
import pyarrow as pa

DK = "/scratch/09749/atutej/spec_data/datakit_orig"
PB = "/scratch/09749/atutej/marin_speculator/runs/grug_dspark_drdoom_grug6t5_perfectblend_think_targetgen/data"
TARGET_VOCAB = 128_256
SCHEMA = pa.schema([("input_ids", pa.list_(pa.int64())), ("loss_mask", pa.list_(pa.int64())), ("seq_len", pa.int64())])

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--n-each", type=int, default=265_000)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--shards", type=int, default=12)
ap.add_argument("--max-dk-shards", type=int, default=0, help="smoke: only the first N training shards of Datakit")
a = ap.parse_args()
out = Path(a.out)
if out.exists():
    sys.exit(f"refusing: {out} exists")
rng = np.random.default_rng(a.seed)
t0 = time.time()
def log(*x): print(f"[{time.time()-t0:6.0f}s]", *x, flush=True)

def reader(path):
    src = pa.memory_map(str(path))
    try: return pa.ipc.open_stream(src)
    except pa.ArrowInvalid: return pa.ipc.open_file(src)

def shard_files(d):
    names = [f["filename"] for f in json.loads((Path(d) / "state.json").read_text())["_data_files"]]
    assert names == sorted(p.name for p in Path(d).glob("data-*.arrow")), f"{d}: state.json order differs from the sorted shard names"
    return [Path(d) / n for n in names]

def counts(files):
    return [sum(len(b) for b in reader(f)) for f in files]

def pick(files, sizes, n):
    """n rows uniformly without replacement over all rows of `files`; returns per-shard sorted local indices."""
    starts = np.concatenate(([0], np.cumsum(sizes)))
    g = np.sort(rng.choice(starts[-1], size=n, replace=False))
    shard_of = np.searchsorted(starts, g, side="right") - 1
    return [g[shard_of == s] - starts[s] for s in range(len(files))]

def take_rows(path, local):
    """The rows `local` (sorted) of one shard, as a table in SCHEMA."""
    pieces, lo = [], 0
    for b in reader(path):
        hi = lo + len(b)
        sel = local[(local >= lo) & (local < hi)] - lo
        if len(sel):
            t = pa.Table.from_batches([b.take(pa.array(sel))]).select(["input_ids", "loss_mask", "seq_len"])
            pieces.append(t.cast(SCHEMA))
        lo = hi
    return pa.concat_tables(pieces) if pieces else SCHEMA.empty_table()

dk_files = shard_files(DK)[:-1]                        # never the last (held-out) shard
if a.max_dk_shards: dk_files = dk_files[: a.max_dk_shards]
pb_files = shard_files(PB)
dk_sizes, pb_sizes = counts(dk_files), counts(pb_files)
log(f"datakit training shards {len(dk_files)}: {sum(dk_sizes)} rows; PB-TG shards {len(pb_files)}: {sum(pb_sizes)} rows")
n_each = min(a.n_each, sum(dk_sizes), sum(pb_sizes))
dk_pick, pb_pick = pick(dk_files, dk_sizes, n_each), pick(pb_files, pb_sizes, n_each)

pool, src = [], []
for f, loc in zip(dk_files, dk_pick):
    if len(loc): pool.append(take_rows(f, loc)); src.append(0)
log(f"datakit rows read: {sum(len(t) for t, s in zip(pool, src) if s == 0)}")
for f, loc in zip(pb_files, pb_pick):
    if len(loc): pool.append(take_rows(f, loc)); src.append(1)
log(f"pool: {len(pool)} chunks, {sum(len(t) for t in pool)} rows")

chunk_of = np.concatenate([np.full(len(t), c, dtype=np.int32) for c, t in enumerate(pool)])
row_in = np.concatenate([np.arange(len(t), dtype=np.int64) for t in pool])
is_pb_pool = np.concatenate([np.full(len(t), s, dtype=np.int8) for t, s in zip(pool, src)])
N = len(chunk_of)
perm = rng.permutation(N)

out.mkdir(parents=True)
bounds = np.linspace(0, N, a.shards + 1).astype(np.int64)
freq = np.zeros(TARGET_VOCAB, dtype=np.int64)
tot = dict(rows=0, tokens=0, supervised=0, pb_rows=0, pb_tokens=0, pb_supervised=0, dk_rows=0, dk_tokens=0, dk_supervised=0)
is_pb_out, names, started = [], [], time.time()
for j in range(a.shards):
    sel = perm[bounds[j]: bounds[j + 1]]; m = len(sel)
    c_sel, r_sel = chunk_of[sel], row_in[sel]
    pieces, positions = [], []
    for c in np.unique(c_sel):
        pos = np.nonzero(c_sel == c)[0]
        pieces.append(pool[c].take(pa.array(r_sel[pos]))); positions.append(pos)
    T = pa.concat_tables(pieces)
    inv = np.empty(m, dtype=np.int64); inv[np.concatenate(positions)] = np.arange(m)
    final = T.take(pa.array(inv)).combine_chunks()
    pbf = is_pb_pool[sel]; is_pb_out.append(pbf)
    ids = final.column("input_ids").chunk(0); mk = final.column("loss_mask").chunk(0)
    off = ids.offsets.to_numpy(); lens = np.diff(off)
    v = ids.flatten().to_numpy(); mv = mk.flatten().to_numpy() != 0
    assert (final.column("seq_len").to_numpy() == lens).all() and len(v) == len(mv)
    freq += np.bincount(v[mv], minlength=TARGET_VOCAB)[:TARGET_VOCAB]
    sup_row = np.add.reduceat(mv.astype(np.int64), off[:-1]) if m else np.zeros(0, dtype=np.int64)
    sup_row = np.where(lens > 0, sup_row, 0)
    for k, flag in (("pb", 1), ("dk", 0)):
        w = pbf == flag
        tot[f"{k}_rows"] += int(w.sum()); tot[f"{k}_tokens"] += int(lens[w].sum()); tot[f"{k}_supervised"] += int(sup_row[w].sum())
    tot["rows"] += m; tot["tokens"] += int(lens.sum()); tot["supervised"] += int(sup_row.sum())
    name = f"data-{j:05d}-of-{a.shards:05d}.arrow"; names.append(name)
    with pa.OSFile(str(out / name), "wb") as sink, pa.ipc.new_stream(sink, SCHEMA) as w_:
        w_.write_table(final, max_chunksize=1000)
    log(f"shard {j + 1}/{a.shards}: {m} rows, {int(lens.sum())} tokens ({time.time() - started:.0f}s)")
    del T, final, pieces

import torch
fd = {int(i): int(c) for i, c in enumerate(freq) if c}
torch.save(fd, out / "token_freq.pt")
(out / "token_freq.json").write_text(json.dumps({str(k): v for k, v in fd.items()}))
np.save(out / "is_pb.npy", np.concatenate(is_pb_out))

# metadata in the layout datasets.load_from_disk reads (same as the Datakit-orig / PB-TG datasets; format torch, as the trainer expects)
st = json.loads((Path(PB) / "state.json").read_text())
st["_data_files"] = [{"filename": n} for n in names]; st["_fingerprint"] = "datakit_pb_mix"
(out / "state.json").write_text(json.dumps(st, indent=1))
di = json.loads((Path(DK) / "dataset_info.json").read_text())
size = sum((out / n).stat().st_size for n in names)
di["splits"]["train"].update(num_examples=tot["rows"], num_bytes=size); di["dataset_size"] = di["download_size"] = di["size_in_bytes"] = size
(out / "dataset_info.json").write_text(json.dumps(di, indent=1))
tot["tokens_kept"] = tot["tokens"]
(out / "manifest.json").write_text(json.dumps({
    "recipe": "n_each uniform random rows of datakit_orig training shards (last shard held out) + n_each uniform random rows of PB-TG, shuffled once",
    "inputs": {"datakit_orig": DK, "pb_tg": PB}, "n_each": n_each, "seed": a.seed, "shards": a.shards, "train_data_ratio": 0.999, "totals": tot,
    "supervised_fraction": tot["supervised"] / tot["tokens"], "vocab_tokens": len(fd)}, indent=1))
log("totals", json.dumps(tot))

# check: reload the way the trainer does
from datasets import load_from_disk
ds = load_from_disk(str(out)); assert len(ds) == tot["rows"], (len(ds), tot["rows"])
for i in (0, len(ds) // 2, len(ds) - 1):
    r = ds[i]; assert len(r["input_ids"]) == len(r["loss_mask"]) == int(r["seq_len"]), i
log(f"reloaded OK: {len(ds)} rows, format {ds.format['type']}, supervised fraction {tot['supervised'] / tot['tokens']:.3f}, PB rows {tot['pb_rows']}, Datakit rows {tot['dk_rows']}")
