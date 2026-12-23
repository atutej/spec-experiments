"""Fit A = A_inf - B*Deff^-beta (Deff = v(a)*D for e<=1, v(a)*M*g(e;a) for e>1; v(a)=1+a1*a+a2*a^2, R(a)=Ro+(Rr-Ro)*a, g=1+R(1-exp(-(e-1)/R))) to the cells up to C*=maxC that have an acceptance length,
using each cell's MEASURED alpha, tokens D, mix size M, epochs e. Plot A vs alpha coloured by C*, with the law's curve per C* group (the law evaluated along the group's cells, interpolated in alpha).
Run: envs/policy_eval/bin/python -I tools/fit_and_plot.py [maxC] [source: perfectblend (default) | nemotron_v2]"""
import csv, json, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.interpolate import PchipInterpolator
def _smooth(x, xp, fp): return PchipInterpolator(xp, fp)(x)     # smooth (monotone cubic) interpolation of log D and log M along alpha, for drawing the curves
P = "/scratch/09749/atutej/marin_speculator/spec-experiments/pipelines/scaling/matched_scaling"; CELLS = "/scratch/09749/atutej/marin_speculator/runs/scaling/matched_scaling/cells"; maxC = float(sys.argv[1]) if len(sys.argv) > 1 else 48; SRC = sys.argv[2] if len(sys.argv) > 2 else "perfectblend"; PFX = {"perfectblend": "pb", "nemotron_v2": "nem", "datakit": "dk"}[SRC]; CSV = f"{P}/results/{PFX}_cells.csv"
rows = []
for r in csv.DictReader(open(CSV)):
    if not r["cost_gpuh"] or not r["A"] or float(r["C_target"]) > maxC: continue
    c = json.load(open(f"{CELLS}/{r['cell']}/cell.json")); s = float(r["share"]); tr = float(r["train_gpuh"]); gen = float(r["gen_gpuh"])
    rows.append((float(r["C_target"]), (gen + tr * s) / (tr + gen), c["D_tokens"] / 1e9, c["mix_tokens"] / 1e9, c["e"], float(r["A"])))
R = np.array(rows); Cc, al, D, M, e, A = R.T
K = 8   # drafted tokens per block: A = (1 - p^(K+1)) / (1 - p) <= K + 1, p = per-token acceptance (Leviathan et al. 2023)
def A_of_p(pp): pp = np.clip(pp, 1e-6, 1 - 1e-9); return (1 - pp ** (K + 1)) / (1 - pp)
def Deff(p, al, D, M, e):
    v = 1 + p["a1"] * al + p["a2"] * al ** 2; Rr = p["Ro"] + (p["Rr"] - p["Ro"]) * al; rep = np.maximum(e - 1, 0)
    return np.where(e <= 1, v * D, v * M * (1 + Rr * (1 - np.exp(-rep / Rr))))   # Muennighoff et al. 2023: slope 1 on both sides of e = 1
NAMES = ["E", "B", "beta", "a1", "a2", "Ro", "Rr"]; LB = dict(E=0, B=0, beta=.03, a1=-3, a2=-20, Ro=.2, Rr=.2); UB = dict(E=.99, B=80, beta=3, a1=30, a2=30, Ro=200, Rr=200)
def pred(p, al, D, M, e): return A_of_p(1 - np.clip(p["E"] + p["B"] * np.maximum(Deff(p, al, D, M, e), 1e-9) ** (-p["beta"]), 1e-9, 1))   # rejection rate 1-p = E + B*Deff^-beta
best = None
for a10 in (0, 2):
    for Ro0, Rr0 in ((1, 5), (5, 50), (20, 20)):
        for b0, B0 in ((.05, .3), (.2, .3), (.5, .3), (.05, 1), (.2, 1), (.5, 1)):
            st = dict(E=.05, B=B0, beta=b0, a1=a10, a2=0, Ro=Ro0, Rr=Rr0)
            try: r = least_squares(lambda x: pred(dict(zip(NAMES, x)), al, D, M, e) - A, [st[n] for n in NAMES], bounds=([LB[n] for n in NAMES], [UB[n] for n in NAMES]))
            except Exception: continue
            if best is None or r.cost < best.cost: best = r
p = dict(zip(NAMES, best.x)); res = pred(p, al, D, M, e) - A
print(f"{len(A)} cells, rms residual {np.sqrt(np.mean(res**2)):.3f}, worst {np.abs(res).max():.3f}")
print("  " + ", ".join(f"{n}={p[n]:.3f}" for n in NAMES) + f"  (ceiling A = {float(A_of_p(1 - p['E'])):.2f})"); print("  v(alpha) at 0, .25, .5, .75, 1:", [round(float(1 + p['a1'] * a + p['a2'] * a * a), 2) for a in (0, .25, .5, .75, 1)])
Cs = sorted(set(Cc)); cols = ["#deebf7", "#9ecae1", "#4292c6", "#08519c", "#08306b"][-len(Cs):]; g = np.linspace(0, 1, 101)
fig, ax = plt.subplots(figsize=(7.2, 5.9))
for C, col in zip(Cs, cols):
    m = Cc == C; o = np.argsort(al[m]); a_, D_, M_ = al[m][o], np.log(D[m][o]), np.log(M[m][o])
    Di = np.exp(_smooth(g, a_, D_)); Mi = np.exp(_smooth(g, a_, M_)); lo, hi = g[(g >= a_.min()) & (g <= a_.max())][[0, -1]]
    sel = (g >= lo) & (g <= hi); ax.plot(g[sel], pred(p, g[sel], Di[sel], Mi[sel], Di[sel] / Mi[sel]), color=col, lw=1.8, zorder=2)
    cs = [r for r in rows if r[0] == C]; costs = [float(x["cost_gpuh"]) for x in csv.DictReader(open(CSV)) if x["cost_gpuh"] and x["A"] and float(x["C_target"]) == C]
    ax.scatter(al[m], A[m], s=62, color=col, edgecolor="black", linewidth=.7, zorder=3, label=f"C = {C:g}  (measured {min(costs):.0f}–{max(costs):.0f} GPU-h, {m.sum()} cells)")
ax.set_xlabel(r"$\alpha$: measured cost share of rollouts"); ax.set_ylabel("A: SPEED-Bench acceptance length"); ax.set_xlim(-0.04, 1.04); ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=.25)
ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.14), title="target budget C (GPU-h); lines: the fitted law", title_fontsize=9)
fig.suptitle(r"$A = \frac{1-p^{9}}{1-p}$, $1-p = E + B\,D_{eff}^{-\beta}$ with $v(\alpha)=1+a_1\alpha+a_2\alpha^2$, $R(\alpha)=R_o+(R_r-R_o)\alpha$" + f";  rms {np.sqrt(np.mean(res**2)):.3f}", fontsize=9, y=.995)
fig.tight_layout(); out = f"{P}/results/figures/" + ("" if SRC == "perfectblend" else f"{PFX}_") + f"AL_vs_alpha_upto{maxC:g}_fit.png"; fig.savefig(out, dpi=170, bbox_inches="tight"); print(out)
