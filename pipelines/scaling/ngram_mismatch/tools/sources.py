"""Source loaders shared by the corpus builders: the first exchange of a chat row, and the Nemotron v2 and PerfectBlend pools.
Each loader yields (subset, (prompt messages, reasoning, answer), thinking)."""
import glob, json, re
import pyarrow.parquet as pq
from datasets import load_from_disk
from transformers import AutoTokenizer
from paths import PROJECT_ROOT, STORES, DRDOOM_MODEL

TURN = re.compile(r"<\|start_header_id\|>(system|user|assistant)<\|end_header_id\|>\n?(.*?)<\|eot_id\|>", re.S)


def first_exchange(messages):
    """(prompt messages, reasoning, answer) for the first user turn and the assistant reply right after it, or None."""
    for i, m in enumerate(messages):
        if m.get("role") != "user": continue
        if i + 1 >= len(messages) or messages[i + 1].get("role") != "assistant": return None
        a = messages[i + 1]; content = a.get("content")
        if not isinstance(content, str): return None
        reasoning = a.get("reasoning_content") or ""
        if "</think>" in content:
            r, content = content.split("</think>", 1); reasoning = r.replace("<think>", "", 1)
        prompt = [{"role": x["role"], "content": x["content"]} for x in messages[:i + 1]
                  if x.get("role") in ("system", "user") and isinstance(x.get("content"), str) and x["content"]]
        content, reasoning = content.strip(), (reasoning or "").strip()
        return (prompt, reasoning, content) if content and prompt and prompt[-1]["role"] == "user" else None
    return None


def jsonl(path):
    for l in open(path):
        try: yield json.loads(l)
        except json.JSONDecodeError: pass


def v2_rows(n, rng):
    V2 = sorted(glob.glob(str(PROJECT_ROOT / "cache/hf/hub/datasets--nvidia--Nemotron-Post-Training-Dataset-v2/snapshots/*/data")))[0]
    rows = [r for split in ("chat", "code", "math", "stem") for f in sorted(glob.glob(f"{V2}/{split}-*.parquet"))
            for r in pq.read_table(f, columns=["messages"]).to_pylist()]
    for r in rng.sample(rows, min(len(rows), 3 * n)):
        ex = first_exchange([x for x in r["messages"] if not (x["role"] == "system" and not x["content"])])
        if ex is not None: yield "v2", ex, bool(ex[1])


def pb_rows(n, rng):
    dtok = AutoTokenizer.from_pretrained(DRDOOM_MODEL)
    ds = load_from_disk(str(STORES["perfectblend"]))
    for i in rng.sample(range(len(ds)), min(len(ds), 2 * n)):
        msgs = []
        for role, content in TURN.findall(dtok.decode(ds[i]["orig_input_ids"])):
            if role == "system":
                content = re.sub(r"^Reasoning: /(no)?think\s*", "", content).strip()
                if content: msgs.append({"role": "system", "content": content})
            elif role == "user": msgs.append({"role": "user", "content": content.strip()})
            else: msgs.append({"role": "assistant", "content": content}); break
        ex = first_exchange(msgs)
        if ex is not None: yield "perfectblend", (ex[0], "", ex[2]), True      # thinking on, as in the study
