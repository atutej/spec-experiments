"""Training tokens D that make the TRUE cost of a cell equal a target C* (GPU-hours): the tex budget equation with the measured per-mix training cost ct(mix) in place of the constant.
D = C / (ct + cg*T_gen/M)  if that is <= M (single pass);  else D = (C - cg*T_gen) / ct.     python3 tools/exact_budget.py   prints a table for review."""
import json, sys
from pathlib import Path
RES=Path("/scratch/09749/atutej/marin_speculator/spec-experiments/pipelines/scaling/matched_scaling/results")
def d_exact(C, ct, cg, t_gen, m):
    d1=C/(ct+cg*t_gen/m)
    return (d1,"single-pass") if d1<=m else ((C-cg*t_gen)/ct,"multi-pass")
def load(source):
    plan=json.loads((RES/f"plan_{source}.json").read_text()); ct=json.loads((RES/"ct_per_mix.json").read_text())[source]; return plan,ct
if __name__=="__main__":
    targets=[float(x) for x in sys.argv[1:]] or [12,24,48,96]
    for s in ("datakit","perfectblend"):
        plan,ct=load(s); print(f"\n{s}: tokens D (billions) and epochs that make the true cost equal C*   [old plan used constant ct = {plan['ct']*1e9:.1f} GPU-h per B tokens]")
        print(f"  {'alpha':>6s} {'ct meas.':>8s} | "+" | ".join(f"C*={c:g}: D  epochs (old D)" for c in targets))
        for mx in plan["mixes"]:
            a=f"{mx['alpha']:g}"
            if a not in ct: print(f"  {a:>6s}  (no measured ct yet)"); continue
            row=[]
            for C in targets:
                D,_=d_exact(C,ct[a]["ct"],plan["cg"],mx["T_gen"],mx["M"]); old=next((c["D"] for c in plan["cells"] if c["alpha"]==mx["alpha"] and c["C"]==C),None)
                row.append(f"{D/1e9:5.2f} {D/mx['M']:5.2f}   ({old/1e9:5.2f})" if old else f"{D/1e9:5.2f} {D/mx['M']:5.2f}   (  -  )")
            print(f"  {a:>6s} {ct[a]['ct_gpuh_per_btok']:8.1f} | "+" | ".join(row))
