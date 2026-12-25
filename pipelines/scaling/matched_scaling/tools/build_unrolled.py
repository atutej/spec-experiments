"""Regen experiment, data: build the "unrolled" dataset of one (source, share, scheme).

    python tools/build_unrolled.py --source nemotron_v2_r10 --share 0.1 --scheme reuse|regen [--jobs 8]

An unrolled dataset holds K passes over a mix, one after another, so that a run trains on it for
at most one epoch (the trainer shuffles the rows; a smaller budget trains on a part of them).
K comes from results/regen_<source>.json (plan_regen.py): the passes that the largest budget needs.
  reuse   every pass is the base mix DATA/<source>/mixes/share_<s> (build_mix.py)
  regen   pass 1 is the base mix; pass j >= 2 is the same mix with rollout sample j
          (built here with build_mix.py --rollouts-from runs/matched_regen/<parent>_r10_s<j>/paired
           into DATA/<source>/regen_passes/share_<s>/sample_<j>)
The passes' Arrow files are hard-linked into DATA/<source>/unrolled/<scheme>_share_<s>/ (no copy),
with a draft vocabulary built from all K passes (for reuse, the base mix's vocabulary).
Run with the speculators env's Python.
"""

import argparse
import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
from build_mix import write_vocab  # noqa: E402

MARKER = "unrolled_manifest.json"
VOCAB_FILES = ["token_freq.pt", "token_freq.json", f"d2t-{paths.DRAFT_VOCAB}.npy", f"t2d-{paths.DRAFT_VOCAB}.npy"]


def sample_paired(source: str, sample: int) -> Path:
    parent = json.loads((paths.INPUTS / f"{source}.json").read_text())["subset_of"]
    return paths.PROJECT_ROOT / "runs" / "matched_regen" / f"{parent}_r10_s{sample}" / "paired"


def build_pass(source: str, share: float, sample: int) -> Path:
    """The mix with rollout sample `sample` (built once; skipped if it exists)."""
    out = paths.DATA / source / "regen_passes" / f"share_{share:g}" / f"sample_{sample}"
    if not (out / "mix_manifest.json").exists():
        cmd = [sys.executable, "-I", str(Path(__file__).with_name("build_mix.py")), "--source", source, "--share", f"{share:g}",
               "--rollouts-from", str(sample_paired(source, sample)), "--out", str(out), "--force"]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True)
    ap.add_argument("--share", type=float, required=True)
    ap.add_argument("--scheme", choices=["reuse", "regen"], required=True)
    ap.add_argument("--jobs", type=int, default=8, help="regen passes built at once")
    args = ap.parse_args()

    plan = json.loads((paths.RESULTS / f"regen_{args.source}.json").read_text())
    mix_plan = next(m for m in plan["mixes"] if m["share"] == args.share)
    if args.scheme == "regen" and not mix_plan["regen"]:
        raise SystemExit(f"share {args.share:g} of {args.source} has no regen run (its reuse run does not repeat rollouts)")
    K = mix_plan["regen_K"] if args.scheme == "regen" else mix_plan["reuse_K"]
    base = paths.share_mix_dir(args.source, args.share)
    if args.scheme == "reuse":
        passes = [base] * K
    else:
        with ThreadPoolExecutor(args.jobs) as pool:
            later = list(pool.map(lambda j: build_pass(args.source, args.share, j), range(2, K + 1)))
        passes = [base] + later

    out = paths.DATA / args.source / "unrolled" / f"{args.scheme}_share_{args.share:g}"
    if (out / MARKER).exists():
        print(f"{out}: exists, skipped")
        return
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)

    shard_files = [f for p in passes for f in sorted(p.glob("data-*.arrow"))]
    names = [f"data-{k:05d}-of-{len(shard_files):05d}.arrow" for k in range(len(shard_files))]
    for f, name in zip(shard_files, names):
        (out / name).hardlink_to(f)
    state = json.loads((base / "state.json").read_text())
    state["_data_files"] = [{"filename": n} for n in names]
    (out / "state.json").write_text(json.dumps(state, indent=2))
    manifests = [json.loads((p / "mix_manifest.json").read_text()) for p in passes]
    info = json.loads((base / "dataset_info.json").read_text())
    size = sum((out / n).stat().st_size for n in names)
    rows = sum(m["rows"] for m in manifests)
    info["dataset_size"] = info["download_size"] = info["size_in_bytes"] = size
    for split in info["splits"].values():
        split["num_bytes"], split["num_examples"] = size, rows
    (out / "dataset_info.json").write_text(json.dumps(info, indent=2))

    if args.scheme == "reuse":
        for f in VOCAB_FILES:
            shutil.copy(base / f, out / f)
    else:
        counts = np.zeros(paths.TARGET_VOCAB, dtype=np.int64)
        for p in passes:
            for token, c in json.loads((p / "token_freq.json").read_text()).items():
                counts[int(token)] += c
        write_vocab(out, counts)
    np.save(out / "is_rollout.npy", np.concatenate([np.load(p / "is_rollout.npy") for p in passes]))

    tokens = sum(m["tokens"] for m in manifests)
    rollout_tokens = sum(m["rollout_tokens"] for m in manifests)
    manifest = dict(source=args.source, share=args.share, scheme=args.scheme, passes=K, rows=rows, tokens=tokens,
                    rollout_tokens=rollout_tokens, token_share=rollout_tokens / tokens,
                    base_mix=str(base), base_tokens=manifests[0]["tokens"], base_rollout_tokens=manifests[0]["rollout_tokens"],
                    pass_dirs=[str(p) for p in passes])
    (out / MARKER).write_text(json.dumps(manifest, indent=1))
    # make_cell.py reads the mix size from mix_manifest.json: here the size of the whole unrolled dataset
    (out / "mix_manifest.json").write_text(json.dumps(dict(manifest, token_share=rollout_tokens / tokens), indent=1))
    print(json.dumps({k: manifest[k] for k in ("source", "share", "scheme", "passes", "rows", "tokens", "token_share")}))


if __name__ == "__main__":
    main()
