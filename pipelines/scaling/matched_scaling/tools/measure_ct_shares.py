"""Training cost per token of every token-share mix of one source, from the step times of its finished cells (any budget); writes results/ct_share_<source>.json.
ct(s) = (mean step time x 8 GPUs / 3600) / tokens per step [GPU-h per token], the first 5% of steps dropped (the same 'normal' cost as the grid's cost accounting: stalls included);
'steady' (median step time) is reported next to it. The value of a mix is the median over its cells.   Run: python3 tools/measure_ct_shares.py nemotron_v2"""
import json, re, statistics as st, sys
from pathlib import Path
src = sys.argv[1]; ROOT = Path("/scratch/09749/atutej/marin_speculator"); RUNS = ROOT / "runs/scaling/matched_scaling/cells"; OUT = ROOT / f"spec-experiments/pipelines/scaling/matched_scaling/results/ct_share_{src}.json"
by = {}
for cell in sorted(RUNS.glob(f"{src}_sg*_s0")):
    c = json.loads((cell / "cell.json").read_text()); fin = c.get("final_checkpoint")
    if c.get("smoke") or not fin or not (cell / "work/checkpoints" / fin / "model.safetensors").exists(): continue
    best = None
    for f in (ROOT / "logs/slurm").glob(f"train-{c['name']}-*.out"):
        v = [float(x) for x in re.findall(r"profile/step_ms=([0-9.e+]+)", f.read_text(errors="ignore"))]
        if len(v) >= 0.95 * c["steps"] and (best is None or len(v) > len(best)): best = v
    if best is None: continue
    v = best[int(.05 * len(best)):]; k = 8 / 3600 / c["tokens_per_step"] * 1e9 / 1000
    by.setdefault(c["share"], []).append(dict(cell=c["name"], C=c["C"], ct_mean=st.mean(v) * k, ct_steady=st.median(v) * k, stall_share=sum(x > 3000 for x in v) / len(v)))
out = {}
for s, cells in sorted(by.items()):
    out[f"{s:g}"] = dict(ct_gpuh_per_btok=st.median(x["ct_mean"] for x in cells), ct_steady_gpuh_per_btok=st.median(x["ct_steady"] for x in cells), cells=cells)
    print(f"share {s:<5g}: normal ct {out[f'{s:g}']['ct_gpuh_per_btok']:5.1f}  steady {out[f'{s:g}']['ct_steady_gpuh_per_btok']:5.1f} GPU-h/B tokens   ({len(cells)} cells; stall share " + ", ".join(f"{x['stall_share']:.0%}" for x in cells) + ")")
# sizing value: smooth steady ct x the pooled median normal/steady ratio of all cells (typical stall inflation; no single noisy cell drives it)
fac = st.median(x["ct_mean"] / x["ct_steady"] for v in out.values() for x in v["cells"])
for k, v in out.items(): v["ct_size_gpuh_per_btok"] = v["ct_steady_gpuh_per_btok"] * fac
print(f"pooled normal/steady factor {fac:.2f}; sizing ct (GPU-h/B tokens): " + ", ".join(f"{k}: {v['ct_size_gpuh_per_btok']:.1f}" for k, v in out.items()))
OUT.write_text(json.dumps(out, indent=1)); print("wrote", OUT)
