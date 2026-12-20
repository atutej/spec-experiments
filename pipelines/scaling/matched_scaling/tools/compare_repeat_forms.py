"""Compares the repetition forms (Muennighoff vs Goyal-style smooth) on the 35 PB cells. Run: envs/policy_eval/bin/python -I tools/compare_repeat_forms.py"""
"""(1) Bootstrap over cells: confidence intervals of the law's constants and of the best alpha at each budget. (2) Leave-one-budget-out: fit on four budgets, predict the fifth.
Law as in fit_and_plot.py, fitted to all 35 cells with measured alpha, D, M, e. Run: envs/policy_eval/bin/python -I tools/bootstrap_and_loo.py [n_boot]"""
import csv, json, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import least_squares
P = "/scratch/09749/atutej/marin_speculator/spec-experiments/pipelines/scaling/matched_scaling"; CELLS = "/scratch/09749/atutej/marin_speculator/runs/scaling/matched_scaling/cells"; NB = int(sys.argv[1]) if len(sys.argv) > 1 else 200
rows = []
for r in csv.DictReader(open(f"{P}/results/pb_cells.csv")):
    c = json.load(open(f"{CELLS}/{r['cell']}/cell.json")); s = float(r["share"]); tr = float(r["train_gpuh"]); gen = float(r["gen_gpuh"])
    rows.append((float(r["C_target"]), (gen + tr * s) / (tr + gen), c["D_tokens"] / 1e9, c["mix_tokens"] / 1e9, c["e"], float(r["A"])))
R = np.array(rows); Cc, al, D, M, e, A = R.T
def Deff(p, al, D, M, e):
    v = 1 + p["a1"] * al + p["a2"] * al ** 2; Rr = p["Ro"] + (p["Rr"] - p["Ro"]) * al; rep = np.maximum(e - 1, 0)
FORM = "mu"
def Deff(p, al, D, M, e):
    v = 1 + p["a1"] * al + p["a2"] * al ** 2; Rr = p["Ro"] + (p["Rr"] - p["Ro"]) * al
    if FORM == "mu": return np.where(e <= 1, v * D, v * M * (1 + Rr * (1 - np.exp(-np.maximum(e - 1, 0) / Rr))))
    d = np.exp(-1 / Rr); return np.where(e <= 1, v * D, v * M * (1 - d ** e) / (1 - d))
N = ["Ainf", "B", "beta", "a1", "a2", "Ro", "Rr"]; LB = dict(Ainf=0, B=0, beta=.03, a1=-3, a2=-20, Ro=.2, Rr=.2); UB = dict(Ainf=10, B=80, beta=3, a1=30, a2=30, Ro=200, Rr=200)
pred = lambda p, al, D, M, e: p["Ainf"] - p["B"] * np.maximum(Deff(p, al, D, M, e), 1e-9) ** (-p["beta"])
def fit(idx):
    best = None
    for a10 in (0, 2):
        for Ro0, Rr0 in ((1, 5), (5, 50), (20, 20)):
            for b0 in (.2, .5):
                st = dict(Ainf=A[idx].max() + .5, B=1, beta=b0, a1=a10, a2=0, Ro=Ro0, Rr=Rr0)
                try: r = least_squares(lambda x: pred(dict(zip(N, x)), al[idx], D[idx], M[idx], e[idx]) - A[idx], [st[n] for n in N], bounds=([LB[n] for n in N], [UB[n] for n in N]))
                except Exception: continue
                if best is None or r.cost < best.cost: best = r
    return dict(zip(N, best.x))
Cs = sorted(set(Cc)); allidx = np.arange(len(A))
def astar(p):
    out = {}
    for C in Cs:
        m = Cc == C; o = np.argsort(al[m]); a_ = al[m][o]; g = np.linspace(a_.min(), a_.max(), 120)
        Dg = np.exp(np.interp(g, a_, np.log(D[m][o]))); Mg = np.exp(np.interp(g, a_, np.log(M[m][o]))); out[C] = g[np.argmax(pred(p, g, Dg, Mg, Dg / Mg))]
    return out
for FORM in ("mu", "goyal"):
    p = fit(allidx); r = pred(p, al, D, M, e) - A
    print(f"\n== {FORM}: rms {np.sqrt(np.mean(r**2)):.4f}  " + "  ".join(f"{n}={p[n]:.3f}" for n in N))
    print("  alpha* by C:", {int(C): round(float(v), 2) for C, v in astar(p).items()})
    out = []
    for C in Cs:
        tr = Cc != C; te = ~tr; q = fit(np.where(tr)[0]); er = pred(q, al[te], D[te], M[te], e[te]) - A[te]; out.append(f"C{C:g}: {np.sqrt(np.mean(er**2)):.3f}({er.mean():+.3f})")
    print("  leave-one-budget-out rms(mean):", "  ".join(out))
    # train on C<=48, predict C=96
    tr = Cc <= 48; te = ~tr; q = fit(np.where(tr)[0]); er = pred(q, al[te], D[te], M[te], e[te]) - A[te]; print(f"  fit C<=48 -> C=96 rms {np.sqrt(np.mean(er**2)):.3f}, errs {np.round(er,2).tolist()}")
