"""Measure the training cost per token of every mix from the trainer logs of finished cells; write results/ct_per_mix.json.
ct(mix) = (mean steady-state step time x 8 GPUs / 3600) / tokens per step   [GPU-hours per token]; the first 5% of steps of each cell are dropped; the value of a mix is the median over its cells.
Run: python3 tools/measure_ct.py"""
import glob, json, re, statistics as st
from pathlib import Path
ROOT=Path("/scratch/09749/atutej/marin_speculator"); RUNS=ROOT/"runs/scaling/matched_scaling/cells"; OUT=ROOT/"spec-experiments/pipelines/scaling/matched_scaling/results/ct_per_mix.json"
res={}
for cell in sorted(RUNS.glob("*_s0")):
    if not (cell/"cell.json").exists(): continue
    c=json.loads((cell/"cell.json").read_text()); fin=c.get("final_checkpoint")
    if c.get('smoke') or c['C']<24: continue      # smoke tests and the C=6/12 cells (start-up inflates their step times) are not used
    if not fin or not (cell/"work/checkpoints"/fin/"model.safetensors").exists(): continue       # finished cells only; cells with C >= 24
    best=None
    for f in glob.glob(str(ROOT/f"logs/slurm/train-{c['name']}-*.out")):
        v=[float(x) for x in re.findall(r"profile/step_ms=([0-9.e+]+)",open(f,errors="ignore").read())]
        if len(v)>=0.95*c["steps"] and (best is None or len(v)>len(best)): best=v
    if best is None: continue
    v=best[int(.05*len(best)):]; ms=sum(v)/len(v); ct=ms/1000*8/3600/c["tokens_per_step"]
    res.setdefault(c["source"],{}).setdefault(f"{c['alpha']:g}",[]).append(dict(cell=c["name"],C=c["C"],step_ms=ms,tokens_per_step=c["tokens_per_step"],ct=ct))
out={}
for s,m in res.items():
    out[s]={}
    for a,cells in m.items():
        ct=st.median(x["ct"] for x in cells); dev=max(abs(x["ct"]-ct)/ct for x in cells)
        out[s][a]=dict(ct=ct,ct_gpuh_per_btok=ct*1e9,n_cells=len(cells),max_relative_deviation_of_a_cell=dev,per_cell=[dict(cell=x["cell"],ct_gpuh_per_btok=x["ct"]*1e9) for x in cells])
        print(f"{s:13s} alpha {a:>6s}: ct = {ct*1e9:5.1f} GPU-h per B tokens   ({len(cells)} cells, worst cell differs by {100*dev:.0f}%)")
OUT.write_text(json.dumps(out,indent=1)); print("wrote",OUT)
