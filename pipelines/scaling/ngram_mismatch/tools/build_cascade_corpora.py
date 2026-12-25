"""Prompt pools for the Nemotron-Cascade-2 n-gram mismatch .
  cascade_sft:  nvidia/Nemotron-Cascade-2-SFT-Data, the exact SFT data of the model, in its natural domain mix (by sample counts on the card):
                chat 13.97M, math 5.23M (notool/tool/proof by file size), science 2.72M, instruction following, conversational agent,
                terminal agent 0.82M each, SWE 0.44M (agentic/agentless by file size); safety (3,570 rows) left out.
  nemotron_v2:  Nemotron-Post-Training-Dataset-v2, English splits, uniform over rows (its natural mix)
  perfectblend: the matched-regen PerfectBlend store (decoded from Dr. Doom tokens), thinking on as in the study
Template: the model writes "<think>\\n" + reasoning + "\\n</think>" + answer, and "<think>\\n</think>" + answer with thinking off. So every prompt ends
"<think>\\n"; a row without reasoning gets "</think>" appended to its prompt (thinking off). PerfectBlend uses thinking on (completion "</think>" + answer).
  python build_cascade_corpora.py [--rows cascade_sft=16000 nemotron_v2=30000 perfectblend=75000]"""
import argparse, json, random
from transformers import AutoTokenizer
from paths import CASCADE_MODEL, CASCADE_RAW, CASCADE_CORPORA
import sources as L

tok = AutoTokenizer.from_pretrained(CASCADE_MODEL)
SHARE = {"chat": 13.97, "math_notool": 5.23 * 119.4 / 245.6, "math_tool": 5.23 * 70.3 / 245.6, "math_proof": 5.23 * 55.9 / 245.6,
         "science": 2.72, "instruction_following": 0.82, "conversational_agent": 0.82, "terminal_agent": 0.82,
         "swe_agentic": 0.44 * 12.5 / 36.4, "swe_agentless": 0.44 * 23.9 / 36.4}
FILES = {"chat": [f"chat_part_{i}.jsonl" for i in (1, 2, 3, 4)]} | {k: [f"{k}.jsonl"] for k in SHARE if k != "chat"}

def render(prompt, reasoning, answer, thinking):
    p = tok.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    assert p.endswith("<think>\n"), p[-30:]
    if thinking and reasoning: c = reasoning + "\n</think>" + answer
    elif thinking: c = "</think>" + answer                                  # PerfectBlend: thinking on, no reasoning in the original
    else: p, c = p + "</think>", answer
    c += "<|im_end|>"
    pi, ci = tok(p, add_special_tokens=False)["input_ids"], tok(c, add_special_tokens=False)["input_ids"]
    return (pi, ci) if len(pi) <= 16000 and len(ci) <= 32000 else None

def cascade_rows(n, rng):
    z = sum(SHARE.values())
    for name, files in FILES.items():
        want = round(n * SHARE[name] / z); rows = [r for f in files for r in L.jsonl(CASCADE_RAW / f)]; got = 0
        for r in rng.sample(rows, len(rows)):
            if got >= want: break
            ex = L.first_exchange(r["messages"])
            if ex is None: continue
            yield name, ex, bool(ex[1]); got += 1
        print(f"  cascade_sft {name}: {got}/{want}", flush=True)

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--rows", nargs="+", default=["cascade_sft=16000", "nemotron_v2=30000", "perfectblend=75000"])
    want = {k: int(v) for k, v in (x.split("=") for x in ap.parse_args().rows)}
    CASCADE_CORPORA.mkdir(parents=True, exist_ok=True)
    gens = {"cascade_sft": cascade_rows, "nemotron_v2": L.v2_rows, "perfectblend": L.pb_rows}
    for source, n in want.items():
        rng = random.Random(0); k = 0
        with open(CASCADE_CORPORA / f"{source}.jsonl", "w") as fo:
            for subset, (prompt, reasoning, answer), thinking in gens[source](n, rng):
                if k >= n: break
                x = render(prompt, reasoning, answer, thinking)
                if x is None: continue
                fo.write(json.dumps({"source": source, "subset": subset, "half": "AB"[k % 2], "thinking": thinking, "prompt_ids": x[0], "orig_ids": x[1]}) + "\n"); k += 1
        print(f"{source}: {k} rows", flush=True)
