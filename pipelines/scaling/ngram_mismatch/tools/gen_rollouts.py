"""Target rollouts for the n-gram mismatch: for each source and half (A, B), one rollout per prompt (temperature 1.0, top_p 1.0, up to
16,384 new tokens) until the half's rollouts reach BUDGET tokens. Writes <ROLLOUTS>/<source>_<half>.jsonl with the token ids.
  python gen_rollouts.py PORT --model M --corpora DIR --out DIR --sources S [S ...] [--budget 10000000] [--sources ...] [--concurrency 256]"""
import argparse, json, threading, urllib.request
from concurrent.futures import ThreadPoolExecutor, FIRST_COMPLETED, wait
from pathlib import Path
from transformers import AutoTokenizer
MODEL = TOK = None

def generate(port, prompt_ids):
    body = {"model": MODEL, "prompt": prompt_ids, "max_tokens": 16384, "temperature": 1.0, "top_p": 1.0,
            "logprobs": 0, "return_tokens_as_token_ids": True, "skip_special_tokens": False}
    req = urllib.request.Request(f"http://localhost:{port}/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    c = json.load(urllib.request.urlopen(req, timeout=7200))["choices"][0]
    toks = c["logprobs"]["tokens"]
    if toks and all(t.startswith("token_id:") for t in toks):
        return [int(t.split(":", 1)[1]) for t in toks], c.get("finish_reason")
    return TOK(c["text"], add_special_tokens=False)["input_ids"], c.get("finish_reason")    # server without return_tokens_as_token_ids

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("port"); ap.add_argument("--budget", type=int, default=10_000_000)
    ap.add_argument("--model", required=True, help="the served model, e.g. nvidia/Nemotron-Cascade-2-30B-A3B")
    ap.add_argument("--corpora", type=Path, required=True, help="folder with <source>.jsonl prompt pools (tools/build_*_corpora.py)")
    ap.add_argument("--out", type=Path, required=True, help="folder for <source>_<half>.jsonl rollouts")
    ap.add_argument("--sources", nargs="+", required=True); ap.add_argument("--concurrency", type=int, default=256)
    a = ap.parse_args()
    MODEL, CORPORA, ROLLOUTS = a.model, a.corpora, a.out; TOK = AutoTokenizer.from_pretrained(MODEL); ROLLOUTS.mkdir(parents=True, exist_ok=True)
    for source in a.sources:
        rows = [json.loads(l) for l in open(CORPORA / f"{source}.jsonl")]
        for half in "AB":
            todo = iter([r for r in rows if r["half"] == half]); total = 0; n = 0
            with ThreadPoolExecutor(a.concurrency) as ex, open(ROLLOUTS / f"{source}_{half}.jsonl", "w") as fo:
                running = {}
                def submit():
                    r = next(todo, None)
                    if r is not None: running[ex.submit(generate, a.port, r["prompt_ids"])] = r
                for _ in range(a.concurrency): submit()
                while running:
                    done, _ = wait(running, return_when=FIRST_COMPLETED)
                    for f in done:
                        running.pop(f); ids, finish = f.result()
                        fo.write(json.dumps({"source": source, "half": half, "finish": finish, "rollout_ids": ids}) + "\n"); total += len(ids); n += 1
                        # stop submitting once finished tokens plus the expected length of the requests still running reach the budget
                        if total + len(running) * total / n < a.budget: submit()
            print(f"{source} half {half}: {n} rollouts, {total:,} tokens", flush=True)
