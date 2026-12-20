"""Prediction for the C*=96 cells BEFORE comparing: the law fitted to the cells with C* <= 48 (tools/fit_and_plot.py form), evaluated with each C=96 cell's planned D, M, e (from cell.json) and a predicted alpha:
alpha_pred = (mean of measured/planned alpha of the same token share over the C* <= 48 cells) x planned alpha. No C=96 measurement is used. Writes results/pred_C96.csv and the figure.
Run: envs/policy_eval/bin/python -I tools/predict_C96.py"""
import csv, json
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import least_squares
P = "/scratch/09749/atutej/marin_speculator/spec-experiments/pipelines/scaling/matched_scaling"; CELLS = "/scratch/09749/atutej/marin_speculator/runs/scaling/matched_scaling/cells"
allrows = list(csv.DictReader(open(f"{P}/results/pb_cells.csv")))
def am(r): s = float(r["share"]); tr = float(r["train_gpuh"]); gen = float(r["gen_gpuh"]); return (gen + tr * s) / (tr + gen)
fit_rows = [r for r in allrows if r["cost_gpuh"] and r["A"] and float(r["C_target"]) <= 48]
cj = lambda r: json.load(open(f"{CELLS}/{r['cell']}/cell.json"))
d = np.array([(am(r), cj(r)["D_tokens"] / 1e9, cj(r)["mix_tokens"] / 1e9, cj(r)["e"], float(r["A"])) for r in fit_rows]); al, D, M, e, A = d.T
def Deff(p, al, D, M, e):
    v = 1 + p["a1"] * al + p["a2"] * al ** 2; Rr = p["Ro"] + (p["Rr"] - p["Ro"]) * al; rep = np.maximum(e - 1, 0)
    dl = np.exp(-1 / Rr); return np.where(e <= 1, v * D, v * M * (1 - dl ** e) / (1 - dl))  # Goyal-style per-pass decay
N = ["Ainf", "B", "beta", "a1", "a2", "Ro", "Rr"]; LB = dict(Ainf=0, B=0, beta=.03, a1=-3, a2=-20, Ro=.2, Rr=.2); UB = dict(Ainf=10, B=80, beta=3, a1=30, a2=30, Ro=200, Rr=200)
pred = lambda p, al, D, M, e: p["Ainf"] - p["B"] * np.maximum(Deff(p, al, D, M, e), 1e-9) ** (-p["beta"])
best = None
for a10 in (0, 2):
    for Ro0, Rr0 in ((1, 5), (5, 50), (20, 20)):
        for b0 in (.2, .5):
            st = dict(Ainf=A.max() + .5, B=1, beta=b0, a1=a10, a2=0, Ro=Ro0, Rr=Rr0)
            try: r = least_squares(lambda x: pred(dict(zip(N, x)), al, D, M, e) - A, [st[n] for n in N], bounds=([LB[n] for n in N], [UB[n] for n in N]))
            except Exception: continue
            if best is None or r.cost < best.cost: best = r
p = dict(zip(N, best.x)); print("fit to", len(A), "cells (C* <= 48):", {k: round(v, 3) for k, v in p.items()})
ratio = {}
for r in fit_rows:
    s = float(r["share"]); pl = float(r["alpha_planned"]); ratio.setdefault(s, []).append(am(r) / pl if pl > 0 else 1.0)
ratio = {s: float(np.mean(v)) for s, v in ratio.items()}
out = []; pts = []
for r in sorted([r for r in allrows if float(r["C_target"]) == 96], key=lambda r: float(r["share"])):
    c = cj(r); s = float(r["share"]); a = float(r["alpha_planned"]) * ratio.get(s, 1.0); Dc, Mc, ec = c["D_tokens"] / 1e9, c["mix_tokens"] / 1e9, c["e"]
    pa = float(pred(p, np.array([a]), np.array([Dc]), np.array([Mc]), np.array([ec]))[0]); pts.append((a, pa, Dc, Mc)); out.append(dict(cell=r["cell"], share=s, alpha_planned=round(float(r["alpha_planned"]), 3), alpha_pred=round(a, 3), epochs=round(ec, 2), A_pred=round(pa, 3)))
with open(f"{P}/results/pred_C96.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); [w.writerow(x) for x in out]
print(f"{'cell':26s} {'alpha pred':>10s} {'epochs':>6s} {'A pred':>6s}"); [print(f"{x['cell'].replace('perfectblend_',''):26s} {x['alpha_pred']:10.2f} {x['epochs']:6.2f} {x['A_pred']:6.2f}") for x in out]
pts.sort(); a_ = np.array([x[0] for x in pts]); g = np.linspace(a_.min(), a_.max(), 120); Di = np.exp(np.interp(g, a_, np.log([x[2] for x in pts]))); Mi = np.exp(np.interp(g, a_, np.log([x[3] for x in pts])))
fig, ax = plt.subplots(figsize=(9.2, 5.8))
cols = {6: "#c6dbef", 12: "#6baed6", 24: "#2171b5", 48: "#08306b"}; stars = {}
for C, col in cols.items():
    q = [r for r in fit_rows if float(r["C_target"]) == C]; o = np.argsort([am(r) for r in q]); qa = np.array([am(r) for r in q])[o]
    Dq = np.log(np.array([cj(r)["D_tokens"] / 1e9 for r in q])[o]); Mq = np.log(np.array([cj(r)["mix_tokens"] / 1e9 for r in q])[o]); gg = np.linspace(qa.min(), qa.max(), 100)
    Dg = np.exp(np.interp(gg, qa, Dq)); Mg = np.exp(np.interp(gg, qa, Mq)); cur = pred(p, gg, Dg, Mg, Dg / Mg); ax.plot(gg, cur, color=col, lw=1.6, zorder=2)
    k = int(np.argmax(cur)); ax.scatter([gg[k]], [cur[k]], marker="*", s=230, color=col, edgecolor="black", linewidth=.9, zorder=6); stars[C] = (float(gg[k]), float(cur[k]))
    ax.scatter([am(r) for r in q], [float(r["A"]) for r in q], s=40, color=col, edgecolor="black", linewidth=.6, zorder=3, label=f"measured, C = {C} (line: fitted law)")
ax.plot(g, pred(p, g, Di, Mi, Di / Mi), color="#d95f0e", lw=2.2, zorder=3, label="predicted, C = 96 (law fitted to C ≤ 48, labels = predicted A)")
ax.scatter([x[0] for x in pts], [x[1] for x in pts], s=70, color="#d95f0e", edgecolor="black", linewidth=.8, zorder=4)
cur96 = pred(p, g, Di, Mi, Di / Mi); k = int(np.argmax(cur96)); ax.scatter([g[k]], [cur96[k]], marker="*", s=260, color="#d95f0e", edgecolor="black", linewidth=.9, zorder=7); stars[96] = (float(g[k]), float(cur96[k]))
ax.text(1.02, 0.5, "star = best alpha on each fitted curve\n" + "\n".join(f"C = {C}: alpha* = {a:.2f}, A = {v:.2f}" for C, (a, v) in sorted(stars.items())), transform=ax.transAxes, ha="left", va="center", fontsize=8, bbox=dict(boxstyle="round", fc="white", ec="#bbb"))
print("optimal alpha per budget:", {C: (round(a, 3), round(v, 3)) for C, (a, v) in sorted(stars.items())})
for x in pts: ax.annotate(f"{x[1]:.2f}", (x[0], x[1]), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8.5, color="#7f2704", zorder=5)
ax.set_xlabel(r"$\alpha$: cost share of rollouts (C = 96: predicted)"); ax.set_ylabel("A: SPEED-Bench acceptance length"); ax.set_xlim(-0.04, 1.04); ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=.25)
ax.legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1); fig.tight_layout(); fig.savefig(f"{P}/results/figures/pred_C96.png", dpi=170, bbox_inches="tight"); print("saved")
