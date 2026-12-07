"""CPU-only: properties of the target's replies in each policy evaluation (from the saved FineStore results), against the PerfectBlend-TG minus Orig-24h acceptance-length difference.
Run with the policy-eval venv (envs/policy_eval) from MARIN_REPO, RUNS=<the runs/ folder holding the batches below>. Group-level (per evaluation) only: no per-sample acceptance was recorded."""
import glob, json, os, re, zlib, statistics as st, math
from finestore.reader import ReadView
B = os.environ["RUNS"].rstrip("/") + "/"
BATCHES = ["policy_gen_simpleqa_mini_20261204", "policy_gen_batch1_mini_v2_20261204", "policy_gen_batch2_mini_20261204", "policy_gen_batch3_mini_20261204", "policy_gen_batch4_mini_20261204"]
def feats(text, prompt):
    n = max(len(text), 1); words = text.split(); nw = max(len(words), 1); lines = text.split("\n")
    nonsp = max(sum(1 for c in text if not c.isspace()), 1)
    low = text.lower()
    return {
        "reply_chars": len(text),
        "prompt_chars": len(prompt),
        "digits_%": 100 * sum(c.isdigit() for c in text) / nonsp,
        "latex_per_1k": 1000 * (len(re.findall(r"\\[a-zA-Z]+|\$", text))) / n,
        "code_fence_per_1k": 1000 * text.count("```") / n,
        "markdown_lines_%": 100 * sum(1 for l in lines if re.match(r"\s*(#{1,6} |[-*] |\d+\. )", l)) / max(len(lines), 1),
        "non_ascii_%": 100 * sum(ord(c) > 127 for c in text) / n,
        "compress_ratio": len(zlib.compress(text.encode(), 6)) / max(len(text.encode()), 1),
        "deliberation_per_1k_words": 1000 * (len(re.findall(r"\bwait\b|\bhmm\b|\balternatively\b|let me (re|double|check)|\bactually\b", low))) / nw,
        "avg_line_words": nw / max(len(lines), 1),
    }
def eval_features(arm_dirs):
    out = {}
    for d in arm_dirs:
        for sdir in glob.glob(d + "/eval/*/"):
            ev = sdir.rstrip("/").rsplit("/", 1)[1]
            rows = list(ReadView(sdir + "results").iter_rows("samples"))
            fs = []
            for r in rows:
                t = r.get("output") or ""
                pm = r.get("prompt_messages") or ""
                fs.append(feats(t, str(pm)))
            if fs: out.setdefault(ev, []).extend(fs)
    return {ev: {k: st.mean(f[k] for f in fl) for k in fl[0]} | {"n": len(fl)} for ev, fl in out.items()}
if __name__ == "__main__":
    arm_dirs = [p for b in BATCHES for a in ("pbtg24h", "orig24h") for p in glob.glob(f"{B}{b}/{a}")]
    F = eval_features(arm_dirs)
    S = {}
    for b in BATCHES:
        for f in glob.glob(f"{B}{b}/*/eval/*/summary.json"):
            d = json.load(open(f)); arm = f.split(f"{b}/")[1].split("/")[0]; S[(arm, f.split("/eval/")[1].split("/")[0])] = d["acceptance_length"]
    rows = []
    for ev, ft in F.items():
        if ("pbtg24h", ev) in S and ("orig24h", ev) in S and S[("pbtg24h", ev)] and S[("orig24h", ev)]:
            rel = 100 * (S[("pbtg24h", ev)] - S[("orig24h", ev)]) / S[("orig24h", ev)]; rows.append((ev, rel, ft))
    rows.sort(key=lambda r: -r[1]); keys = [k for k in rows[0][2] if k != "n"]
    print(f"{'evaluation':26s}{'PB-Orig%':>9s} " + " ".join(f"{k[:11]:>11s}" for k in keys))
    for ev, rel, ft in rows: print(f"{ev:26s}{rel:+9.1f} " + " ".join(f"{ft[k]:11.2f}" for k in keys))
    def rank(v): o = sorted(range(len(v)), key=lambda i: v[i]); r = [0] * len(v); [r.__setitem__(i, j + 1) for j, i in enumerate(o)]; return r
    def spearman(a, b): ra, rb = rank(a), rank(b); ma, mb = st.mean(ra), st.mean(rb); return sum((x - ma) * (y - mb) for x, y in zip(ra, rb)) / math.sqrt(sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb))
    rel = [r[1] for r in rows]; print("\nSpearman correlation of each property with (PB-TG - Orig-24h) relative difference, n=%d evaluations:" % len(rows))
    for k in sorted(keys, key=lambda k: -abs(spearman([r[2][k] for r in rows], rel))): print(f"  {k:28s}{spearman([r[2][k] for r in rows], rel):+.2f}")
    pbw = [r for r in rows if r[1] > 3]; ow = [r for r in rows if r[1] < -3]
    print(f"\nPB-TG-favoring evaluations (> +3%): {[r[0] for r in pbw]}\nOrig-favoring evaluations (< -3%): {[r[0] for r in ow]}")
    print(f"{'property':28s}{'PB-favoring mean':>18s}{'Orig-favoring mean':>20s}")
    for k in keys: print(f"  {k:26s}{st.mean(r[2][k] for r in pbw):18.2f}{st.mean(r[2][k] for r in ow):20.2f}")
