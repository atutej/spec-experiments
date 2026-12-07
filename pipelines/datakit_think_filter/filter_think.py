"""Keep only the `Reasoning: /think` rows of datakit_orig (215 shards) and write them as a new dataset.

Row order and the shard layout are preserved (shard i of the output holds the /think rows of shard i of the input), so the hash-bucketed
shuffle stays uniform and the positional validation split (the last rows) is still a uniform sample. A new int64 column `source_row`
holds each row's global row index in datakit_orig, so joins on source_row (the scaling study's datakit_tg.source_row) still work.

  filter_think.py shard --task K --ntasks N     # filters shards K, K+N, ...; writes shard files + parts/part-XXXXX.json (stats, token counts)
  filter_think.py finalize                      # sums the parts: token_freq.pt/.json, manifest.json, state.json, dataset_info.json
"""
import argparse, glob, json, os, sys, time
import numpy as np, pyarrow as pa

SRC = "/scratch/09749/atutej/spec_data/datakit_orig"
OUT = "/scratch/09749/atutej/spec_data/datakit_orig_think"
THINK = np.array([26197, 287, 25, 611, 27963]); NOTHINK = np.array([26197, 287, 25, 611, 2201, 27963])
HEAD = 40

def open_reader(path):
    src = pa.memory_map(path)
    try: return pa.ipc.open_stream(src)
    except pa.ArrowInvalid: return pa.ipc.open_file(src)

def modes(offsets, values, n):
    """Return (is_think, is_nothink) bool arrays for a batch, searching the first HEAD tokens of each row."""
    lens = offsets[1:n + 1] - offsets[:n]
    idx = offsets[:n, None] + np.arange(HEAD)[None, :]
    ok = np.arange(HEAD)[None, :] < lens[:, None]
    head = np.where(ok, values[np.minimum(idx, len(values) - 1)], -1)
    def has(p):
        k = len(p); hit = np.zeros(n, dtype=bool)
        for j in range(HEAD - k + 1):
            hit |= (head[:, j:j + k] == p[None, :]).all(axis=1)
        return hit
    return has(THINK), has(NOTHINK)

def shard_files():
    return sorted(glob.glob(f"{SRC}/data-*-of-*.arrow"))

def row_counts(files):
    counts = []
    for f in files:
        counts.append(sum(len(b) for b in open_reader(f)))
    return counts

def do_shards(task, ntasks):
    files = shard_files(); os.makedirs(f"{OUT}/parts", exist_ok=True)
    t0 = time.time(); counts = row_counts(files)
    starts = np.concatenate(([0], np.cumsum(counts)[:-1]))
    print(f"counted {sum(counts)} rows in {len(files)} shards, {time.time()-t0:.0f}s", flush=True)
    out_schema = pa.schema([("input_ids", pa.list_(pa.int64())), ("loss_mask", pa.list_(pa.int64())), ("seq_len", pa.int64()), ("source_row", pa.int64())])
    for s in range(task, len(files), ntasks):
        name = os.path.basename(files[s]); part = f"{OUT}/parts/part-{s:05d}.json"
        if os.path.exists(part): continue
        t1 = time.time(); freq = np.zeros(131072, dtype=np.int64); st = dict(shard=s, rows_in=0, rows_kept=0, rows_nothink=0, rows_other=0, tokens_in=0, tokens_kept=0, sup_in=0, sup_kept=0)
        tmp = f"{OUT}/{name}.tmp"; base = int(starts[s]); seen = 0
        with pa.OSFile(tmp, "wb") as sink, pa.ipc.new_stream(sink, out_schema) as w:
            for b in open_reader(files[s]):
                n = len(b); ids = b.column("input_ids"); lm = b.column("loss_mask")
                off = ids.offsets.to_numpy(); vals = ids.values.to_numpy(); lmv = lm.values.to_numpy()
                th, nt = modes(off, vals, n)
                lens = off[1:] - off[:-1]
                cs = np.concatenate(([0], np.cumsum(lmv[off[0]:off[n]] != 0, dtype=np.int64))); sup_row = cs[off[1:n + 1] - off[0]] - cs[off[:n] - off[0]]
                st["rows_in"] += n; st["tokens_in"] += int(lens.sum()); st["sup_in"] += int(sup_row.sum())
                st["rows_nothink"] += int((nt & ~th).sum()); st["rows_other"] += int((~th & ~nt).sum())
                keep = th
                if keep.any():
                    kb = b.filter(pa.array(keep))
                    src_rows = (base + seen + np.nonzero(keep)[0]).astype(np.int64)
                    tbl = pa.record_batch([kb.column("input_ids"), kb.column("loss_mask"), kb.column("seq_len"), pa.array(src_rows)], schema=out_schema)
                    w.write_batch(tbl)
                    tokmask = (lmv[off[0]:off[n]] != 0) & np.repeat(keep, lens)
                    bc = np.bincount(vals[off[0]:off[n]][tokmask], minlength=1)
                    if len(bc) > len(freq): freq = np.concatenate((freq, np.zeros(len(bc) - len(freq), dtype=np.int64)))
                    freq[:len(bc)] += bc
                    st["rows_kept"] += int(keep.sum()); st["tokens_kept"] += int(lens[keep].sum()); st["sup_kept"] += int(sup_row[keep].sum())
                seen += n
        os.replace(tmp, f"{OUT}/{name}")
        nz = np.nonzero(freq)[0]; st["freq"] = {str(int(k)): int(freq[k]) for k in nz}; st["seconds"] = round(time.time() - t1)
        json.dump(st, open(part + ".tmp", "w")); os.replace(part + ".tmp", part)
        print(f"shard {s}: {st['rows_kept']}/{st['rows_in']} rows kept, {st['seconds']}s", flush=True)

def finalize():
    import torch
    files = shard_files(); parts = [json.load(open(f"{OUT}/parts/part-{s:05d}.json")) for s in range(len(files))]
    tot = {k: sum(p[k] for p in parts) for k in ("rows_in", "rows_kept", "rows_nothink", "rows_other", "tokens_in", "tokens_kept", "sup_in", "sup_kept")}
    freq = {}
    for p in parts:
        for k, v in p["freq"].items(): freq[int(k)] = freq.get(int(k), 0) + v
    freq = dict(sorted(freq.items()))
    torch.save(freq, f"{OUT}/token_freq.pt"); json.dump({str(k): v for k, v in freq.items()}, open(f"{OUT}/token_freq.json", "w"))
    src = json.load(open(f"{SRC}/manifest.json"))
    manifest = dict(source=SRC, filter="Reasoning: /think header (token ids [26197,287,25,611,27963]) within the first 40 tokens; /nothink and header-less rows dropped",
                    seq_length=src.get("seq_length"), shards=len(files), totals=tot, source_manifest_totals=src.get("totals"), extra_column="source_row = global row index in datakit_orig")
    json.dump(manifest, open(f"{OUT}/manifest.json", "w"), indent=1)
    json.dump({"_data_files": [{"filename": os.path.basename(f)} for f in files], "_fingerprint": "datakit_orig_think", "_format_columns": None, "_format_kwargs": {}, "_format_type": None, "_output_all_columns": False, "_split": None}, open(f"{OUT}/state.json", "w"), indent=1)
    di = json.load(open(f"{SRC}/dataset_info.json")); di["features"]["source_row"] = {"dtype": "int64", "_type": "Value"}
    di["splits"]["train"]["num_examples"] = tot["rows_kept"]
    size = sum(os.path.getsize(f"{OUT}/{os.path.basename(f)}") for f in files); di["dataset_size"] = di["download_size"] = di["size_in_bytes"] = di["splits"]["train"]["num_bytes"] = size
    json.dump(di, open(f"{OUT}/dataset_info.json", "w"), indent=1)
    print(json.dumps(tot, indent=1)); print("kept row share", tot["rows_kept"] / tot["rows_in"], "token share", tot["tokens_kept"] / tot["tokens_in"], "supervised token share", tot["sup_kept"] / tot["sup_in"], "sup frac", tot["sup_kept"] / tot["tokens_kept"], "vocab tokens", len(freq))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["shard", "finalize"]); ap.add_argument("--task", type=int, default=0); ap.add_argument("--ntasks", type=int, default=1)
    a = ap.parse_args(); do_shards(a.task, a.ntasks) if a.cmd == "shard" else finalize()
