"""One row per cell of a source (default perfectblend; nemotron_v2 as first argument): target C*, measured cost (all steps + generation), steady-state cost, step 0, stall share (steps over 3 s), epochs, and SPEED-Bench acceptance length A.
Writes results/pb_cells.csv (perfectblend) or nem_cells.csv (nemotron_v2) and prints it.    python3 tools/collect_results.py [source]"""
import csv, glob, json, re, statistics as st, sys
from pathlib import Path
ROOT = Path("/scratch/09749/atutej/marin_speculator"); P = ROOT / "spec-experiments/pipelines/scaling/matched_scaling"; CELLS = ROOT / "runs/scaling/matched_scaling/cells"; EV = ROOT / "runs/scaling/matched_scaling/eval/speedbench"
SRC = sys.argv[1] if len(sys.argv) > 1 else "perfectblend"; PFX = {"perfectblend": "pb", "nemotron_v2": "nem", "datakit": "dk", "datakit_small": "dks"}[SRC]
cg = json.loads((P / f"results/plan_{SRC}.json").read_text())["cg"]; M = {m["share"]: m for m in json.loads((P / f"results/shares_{SRC}.json").read_text())["shares"]}
names = [Path(l.strip()).name for f in [f"{PFX}_wave{i}.txt" for i in range(4)] if (CELLS / f).exists() for l in open(CELLS / f) if l.strip()]
A = {}
for f in glob.glob(str(EV / f"*/{SRC}_sg*/speed_bench_report.csv")):
    r = list(csv.reader(open(f)))
    if len(r) >= 2: A[f.split("/")[-2]] = float(r[1][-1])
rows = []
for n in names:
    c = json.loads((CELLS / n / "cell.json").read_text()); fin = CELLS / n / "work/checkpoints" / c["final_checkpoint"] / "model.safetensors"
    row = dict(cell=n, share=c["share"], alpha_planned=round(c["alpha_planned"], 3), C_target=c["C"], steps=c["steps"], epochs=round(c["e"], 2), trained=fin.exists())
    logs = sorted(glob.glob(str(ROOT / f"logs/slurm/train-{n}-*.out")), key=lambda f: int(re.search(r"-(\d+)\.out$", f).group(1)))
    v = []
    for f in logs:                                                       # a resumed cell has several logs: keep every logged step
        v += [float(x) for x in re.findall(r"profile/step_ms=([0-9.e+]+)", open(f, errors="ignore").read())]
    if fin.exists() and len(v) >= 0.9 * c["steps"]:
        g = lambda ms: ms / 1000 / 3600 * 8; m = M[c["share"]]; gen = cg * m["T_gen"] * min(c["D_tokens"] / m["M"], 1)
        tr = g(sum(v)) * c["steps"] / len(v) if len(v) > c["steps"] else g(sum(v)) * c["steps"] / len(v)
        row.update(train_gpuh=round(tr, 2), gen_gpuh=round(gen, 2), cost_gpuh=round(tr + gen, 2), dev_pct=round(100 * ((tr + gen) / c["C"] - 1)), steady_cost=round(g(st.median(v[1:]) * c["steps"]) + gen, 2),
                   step0_s=round(v[0] / 1000), stall_pct=round(100 * sum(x for x in v[1:] if x > 3000) / sum(v[1:])), A=A.get(n))
    rows.append(row)
cols = ["cell", "share", "alpha_planned", "C_target", "steps", "epochs", "trained", "train_gpuh", "gen_gpuh", "cost_gpuh", "dev_pct", "steady_cost", "step0_s", "stall_pct", "A"]
with open(P / f"results/{PFX}_cells.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); [w.writerow({k: r.get(k, "") for k in cols}) for r in rows]
print(f"{'cell':27s} {'C*':>3s} {'epochs':>6s} | {'cost':>6s} {'dev':>5s} {'steady':>6s} {'step0':>5s} {'stall':>5s} | {'A':>5s}")
for r in rows:
    if r["trained"] and "cost_gpuh" in r: print(f"{r['cell'].replace(f'{SRC}_',''):27s} {r['C_target']:3.0f} {r['epochs']:6.2f} | {r['cost_gpuh']:6.1f} {r['dev_pct']:+4d}% {r['steady_cost']:6.1f} {r['step0_s']:5d} {r['stall_pct']:4d}% | {r['A'] if r['A'] else '':>5}")
print(f"\ntrained {sum(1 for r in rows if r['trained'])}/{len(rows)}; evaluated {sum(1 for r in rows if r.get('A'))}")
