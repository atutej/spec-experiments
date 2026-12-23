"""Prediction for the C*=96 cells BEFORE comparing: the law fitted to the cells with C* <= 48 (tools/fit_and_plot.py form), evaluated with each C=96 cell's planned D, M, e (from cell.json) and a predicted alpha:
alpha_pred = (mean of measured/planned alpha of the same token share over the C* <= 48 cells) x planned alpha. No C=96 measurement is used. Writes results/pred_C96.csv and the figure.
Run: envs/policy_eval/bin/python -I tools/predict_C96.py [source: perfectblend (default) | nemotron_v2]   (nemotron_v2 writes nem_pred_C96.csv / nem_pred_C96.png)"""
import csv, json, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.interpolate import PchipInterpolator
def _smooth(x, xp, fp): return PchipInterpolator(xp, fp)(x)     # smooth (monotone cubic) interpolation of log D and log M along alpha, for drawing the curves
P = "/scratch/09749/atutej/marin_speculator/spec-experiments/pipelines/scaling/matched_scaling"; CELLS = "/scratch/09749/atutej/marin_speculator/runs/scaling/matched_scaling/cells"
SRC = sys.argv[1] if len(sys.argv) > 1 else "perfectblend"; PFX = {"perfectblend": "pb", "nemotron_v2": "nem", "datakit": "dk"}[SRC]; TAG = {"perfectblend": "", "nemotron_v2": "nem_", "datakit": "dk_"}[SRC]
allrows = list(csv.DictReader(open(f"{P}/results/{PFX}_cells.csv")))
def am(r): s = float(r["share"]); tr = float(r["train_gpuh"]); gen = float(r["gen_gpuh"]); return (gen + tr * s) / (tr + gen)
fit_rows = [r for r in allrows if r["cost_gpuh"] and r["A"] and float(r["C_target"]) <= 48]
cj = lambda r: json.load(open(f"{CELLS}/{r['cell']}/cell.json"))
d = np.array([(am(r), cj(r)["D_tokens"] / 1e9, cj(r)["mix_tokens"] / 1e9, cj(r)["e"], float(r["A"])) for r in fit_rows]); al, D, M, e, A = d.T
K = 8   # drafted tokens per block: A = (1 - p^(K+1)) / (1 - p) <= K + 1, p = per-token acceptance (Leviathan et al. 2023)
def A_of_p(pp): pp = np.clip(pp, 1e-6, 1 - 1e-9); return (1 - pp ** (K + 1)) / (1 - pp)
def Deff(p, al, D, M, e):
    v = 1 + p["a1"] * al + p["a2"] * al ** 2; Rr = p["Ro"] + (p["Rr"] - p["Ro"]) * al; rep = np.maximum(e - 1, 0)
    return np.where(e <= 1, v * D, v * M * (1 + Rr * (1 - np.exp(-rep / Rr))))   # Muennighoff et al. 2023: slope 1 on both sides of e = 1
N = ["E", "B", "beta", "a1", "a2", "Ro", "Rr"]; LB = dict(E=0, B=0, beta=.03, a1=-3, a2=-20, Ro=.2, Rr=.2); UB = dict(E=.99, B=80, beta=3, a1=30, a2=30, Ro=200, Rr=200)
pred = lambda p, al, D, M, e: A_of_p(1 - np.clip(p["E"] + p["B"] * np.maximum(Deff(p, al, D, M, e), 1e-9) ** (-p["beta"]), 1e-9, 1))   # rejection rate 1-p = E + B*Deff^-beta
best = None
for a10 in (0, 2):
    for Ro0, Rr0 in ((1, 5), (5, 50), (20, 20)):
        for b0, B0 in ((.05, .3), (.2, .3), (.5, .3), (.05, 1), (.2, 1), (.5, 1)):
            st = dict(E=.05, B=B0, beta=b0, a1=a10, a2=0, Ro=Ro0, Rr=Rr0)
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
with open(f"{P}/results/{TAG}pred_C96.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(out[0])); w.writeheader(); [w.writerow(x) for x in out]
print(f"{'cell':26s} {'alpha pred':>10s} {'epochs':>6s} {'A pred':>6s}"); [print(f"{x['cell'].replace(f'{SRC}_',''):26s} {x['alpha_pred']:10.2f} {x['epochs']:6.2f} {x['A_pred']:6.2f}") for x in out]
pts.sort(); a_ = np.array([x[0] for x in pts]); g = np.linspace(a_.min(), a_.max(), 120); Di = np.exp(_smooth(g, a_, np.log([x[2] for x in pts]))); Mi = np.exp(_smooth(g, a_, np.log([x[3] for x in pts])))
NAME = {"perfectblend": "PerfectBlend", "nemotron_v2": "Nemotron v2", "datakit": "Datakit"}[SRC]; INK = "#333333"; ORANGE = "#d95f0e"
cols = {6: "#c6dbef", 12: "#6baed6", 24: "#2171b5", 48: "#08306b"}; astar = {}
meas96 = [r for r in allrows if float(r["C_target"]) == 96 and r["cost_gpuh"] and r["A"]]
# ---- figure 1: the law fitted to C <= 48, and its prediction for C = 96 (with the measured C = 96 cells when they exist)
fig, ax = plt.subplots(figsize=(8.4, 5.8))
for C, col in cols.items():
    q = [r for r in fit_rows if float(r["C_target"]) == C]; o = np.argsort([am(r) for r in q]); qa = np.array([am(r) for r in q])[o]
    Dq = np.log(np.array([cj(r)["D_tokens"] / 1e9 for r in q])[o]); Mq = np.log(np.array([cj(r)["mix_tokens"] / 1e9 for r in q])[o]); gg = np.linspace(qa.min(), qa.max(), 200)
    Dg = np.exp(_smooth(gg, qa, Dq)); Mg = np.exp(_smooth(gg, qa, Mq)); cur = pred(p, gg, Dg, Mg, Dg / Mg); ax.plot(gg, cur, color=col, lw=1.8, zorder=2)
    astar[C] = float(gg[int(np.argmax(cur))])
    ax.scatter([am(r) for r in q], [float(r["A"]) for r in q], s=42, color=col, edgecolor="black", linewidth=.6, zorder=3, label=f"C = {C}: measured (dots), fitted law (line)")
cur96 = pred(p, g, Di, Mi, Di / Mi); astar[96] = float(g[int(np.argmax(cur96))])
ax.plot(g, cur96, color=ORANGE, lw=2.4, zorder=3, label="C = 96: predicted by the law fitted to C ≤ 48 (open circles)")
ax.scatter([x[0] for x in pts], [x[1] for x in pts], s=62, facecolor="white", edgecolor=ORANGE, linewidth=1.8, zorder=4)
m96 = {float(r["share"]): (am(r), float(r["A"])) for r in meas96}; sh96 = [float(r["share"]) for r in sorted([r for r in allrows if float(r["C_target"]) == 96], key=lambda r: float(r["share"]))]
apred = {s_: (o_["alpha_pred"], o_["A_pred"]) for s_, o_ in zip(sh96, sorted(out, key=lambda o_: o_["share"]))}
for s_, (a_p, A_p) in apred.items():   # each label goes on the side away from its measured partner, so the two never overlap
    up = not (s_ in m96 and m96[s_][1] > A_p)
    ax.annotate(f"{A_p:.2f}", (a_p, A_p), xytext=(0, 9 if up else -15), textcoords="offset points", ha="center", fontsize=8.5, color=INK, zorder=5)
if meas96:
    ax.scatter([am(r) for r in meas96], [float(r["A"]) for r in meas96], marker="D", s=52, color=ORANGE, edgecolor="black", linewidth=.7, zorder=6, label="C = 96: measured, held out (diamonds, bold labels)")
    for s_, (a_m, A_m) in m96.items():
        up = A_m > apred[s_][1]
        ax.annotate(f"{A_m:.2f}", (a_m, A_m), xytext=(0, 9 if up else -15), textcoords="offset points", ha="center", fontsize=8.5, color=INK, fontweight="bold", zorder=6)
ax.set_title(f"{NAME}: law fitted to C ≤ 48 GPU-h, extrapolated to C = 96" + ("" if meas96 else "  (labels: predicted A at the cells being evaluated)"), fontsize=10)
ax.set_xlabel(r"$\alpha$: cost share of rollouts"); ax.set_ylabel("A: SPEED-Bench acceptance length"); ax.set_xlim(-0.04, 1.04); ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=.25)
ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1); fig.tight_layout()
fig.savefig(f"{P}/results/figures/{PFX}_fit48_pred96.png", dpi=170, bbox_inches="tight"); plt.close(fig)
# ---- figure 2: best alpha against budget: on the fitted curves (C = 96 extrapolated) and the best measured cell per budget
best = {}
for C in (6, 12, 24, 48, 96):
    q = [r for r in allrows if float(r["C_target"]) == C and r["cost_gpuh"] and r["A"]]
    if len(q) == 7: r = max(q, key=lambda r: float(r["A"])); best[C] = (am(r), float(r["A"]))
fig, ax = plt.subplots(figsize=(6.6, 4.6)); Cs = [6, 12, 24, 48, 96]
ax.plot(Cs[:4], [astar[C] for C in Cs[:4]], color="#2171b5", lw=2, marker="o", ms=8, mec="black", zorder=3, label="fitted law (C ≤ 48)")
ax.plot([48, 96], [astar[48], astar[96]], color=ORANGE, lw=2, ls="--", zorder=2)
ax.scatter([96], [astar[96]], s=80, facecolor="white", edgecolor=ORANGE, linewidth=2, zorder=4, label="fitted law, extrapolated to C = 96")
for C in Cs: ax.annotate(f"{astar[C]:.2f}", (C, astar[C]), xytext=(0, 10), textcoords="offset points", ha="center", fontsize=8.5, color=INK)
if best:
    ax.scatter(list(best), [v[0] for v in best.values()], marker="D", s=46, color="#9e9e9e", edgecolor="black", linewidth=.6, zorder=5, label="best measured cell at each budget")
    for C, (a, A_) in best.items(): ax.annotate(f"{a:.2f}", (C, a), xytext=(0, -15), textcoords="offset points", ha="center", fontsize=8, color=INK)
ax.set_xscale("log", base=2); ax.set_xticks(Cs); ax.set_xticklabels([str(C) for C in Cs]); ax.set_ylim(0, 1)
ax.set_xlabel("C: compute budget (GPU-h)"); ax.set_ylabel(r"$\alpha^*$: best cost share of rollouts"); ax.set_title(f"{NAME}: best rollout cost share against budget", fontsize=10)
ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=.25); ax.legend(frameon=False, fontsize=8.5, loc="upper left")
fig.tight_layout(); fig.savefig(f"{P}/results/figures/{PFX}_alpha_star_vs_C.png", dpi=170, bbox_inches="tight")
with open(f"{P}/results/{PFX}_alpha_star.csv", "w") as f:
    f.write("C,alpha_star_fit,alpha_best_measured,A_best_measured\n"); [f.write(f"{C},{astar[C]:.3f},{best[C][0]:.3f},{best[C][1]:.2f}\n" if C in best else f"{C},{astar[C]:.3f},,\n") for C in Cs]
print("alpha* (fit):", {C: round(astar[C], 3) for C in Cs}, "| best measured:", {C: round(v[0], 3) for C, v in best.items()}); print("saved")
