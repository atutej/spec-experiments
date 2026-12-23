"""(1) Bootstrap over cells: confidence intervals of the law's constants and of the best alpha at each budget. (2) Leave-one-budget-out: fit on four budgets, predict the fifth.
Law as in fit_and_plot.py, fitted to all 35 cells with measured alpha, D, M, e. Run: envs/policy_eval/bin/python -I tools/bootstrap_and_loo.py [n_boot]"""
import csv, json, sys
import numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.interpolate import PchipInterpolator
def _smooth(x, xp, fp): return PchipInterpolator(xp, fp)(x)     # smooth (monotone cubic) interpolation of log D and log M along alpha, for drawing the curves
P = "/scratch/09749/atutej/marin_speculator/spec-experiments/pipelines/scaling/matched_scaling"; CELLS = "/scratch/09749/atutej/marin_speculator/runs/scaling/matched_scaling/cells"; NB = int(sys.argv[1]) if len(sys.argv) > 1 else 200
rows = []
for r in csv.DictReader(open(f"{P}/results/pb_cells.csv")):
    c = json.load(open(f"{CELLS}/{r['cell']}/cell.json")); s = float(r["share"]); tr = float(r["train_gpuh"]); gen = float(r["gen_gpuh"])
    rows.append((float(r["C_target"]), (gen + tr * s) / (tr + gen), c["D_tokens"] / 1e9, c["mix_tokens"] / 1e9, c["e"], float(r["A"])))
R = np.array(rows); Cc, al, D, M, e, A = R.T
K = 8   # drafted tokens per block: A = (1 - p^(K+1)) / (1 - p) <= K + 1, p = per-token acceptance (Leviathan et al. 2023)
def A_of_p(pp): pp = np.clip(pp, 1e-6, 1 - 1e-9); return (1 - pp ** (K + 1)) / (1 - pp)
def Deff(p, al, D, M, e):
    v = 1 + p["a1"] * al + p["a2"] * al ** 2; Rr = p["Ro"] + (p["Rr"] - p["Ro"]) * al; rep = np.maximum(e - 1, 0)
    return np.where(e <= 1, v * D, v * M * (1 + Rr * (1 - np.exp(-rep / Rr))))   # Muennighoff et al. 2023: slope 1 on both sides of e = 1
N = ["E", "B", "beta", "a1", "a2", "Ro", "Rr"]; LB = dict(E=0, B=0, beta=.03, a1=-3, a2=-20, Ro=.2, Rr=.2); UB = dict(E=.99, B=80, beta=3, a1=30, a2=30, Ro=200, Rr=200)
pred = lambda p, al, D, M, e: A_of_p(1 - np.clip(p["E"] + p["B"] * np.maximum(Deff(p, al, D, M, e), 1e-9) ** (-p["beta"]), 1e-9, 1))   # rejection rate 1-p = E + B*Deff^-beta
def fit(idx):
    best = None
    for a10 in (0, 2):
        for Ro0, Rr0 in ((1, 5), (5, 50), (20, 20)):
            for b0, B0 in ((.05, .3), (.2, .3), (.5, .3), (.05, 1), (.2, 1), (.5, 1)):
                st = dict(E=.05, B=B0, beta=b0, a1=a10, a2=0, Ro=Ro0, Rr=Rr0)
                try: r = least_squares(lambda x: pred(dict(zip(N, x)), al[idx], D[idx], M[idx], e[idx]) - A[idx], [st[n] for n in N], bounds=([LB[n] for n in N], [UB[n] for n in N]))
                except Exception: continue
                if best is None or r.cost < best.cost: best = r
    return dict(zip(N, best.x))
Cs = sorted(set(Cc)); groups = {}
for C in Cs:
    m = Cc == C; o = np.argsort(al[m]); a_ = al[m][o]; g = np.linspace(a_.min(), a_.max(), 120)
    Dg = np.exp(_smooth(g, a_, np.log(D[m][o]))); Mg = np.exp(_smooth(g, a_, np.log(M[m][o]))); groups[C] = (g, Dg, Mg)
def alpha_star(p): return {C: float(groups[C][0][np.argmax(pred(p, groups[C][0], groups[C][1], groups[C][2], groups[C][1] / groups[C][2]))]) for C in Cs}
allidx = np.arange(len(A)); p0 = fit(allidx); a0 = alpha_star(p0)
rng = np.random.default_rng(0); B = []; S = []
for b in range(NB):
    idx = rng.integers(0, len(A), len(A))
    try: pb = fit(idx)
    except Exception: continue
    B.append([pb[n] for n in N]); S.append([alpha_star(pb)[C] for C in Cs])
B = np.array(B); S = np.array(S); print(f"fit to all {len(A)} cells; bootstrap {len(B)} resamples of the cells")
print(f"{'constant':8s} {'fit':>8s} {'68% interval':>18s} {'95% interval':>18s}")
for k, n in enumerate(N): print(f"{n:8s} {p0[n]:8.3f} {np.percentile(B[:, k], 16):8.3f} - {np.percentile(B[:, k], 84):<8.3f} {np.percentile(B[:, k], 2.5):8.3f} - {np.percentile(B[:, k], 97.5):<8.3f}")
print("\nbest alpha at each budget (fit, 68% interval):")
for k, C in enumerate(Cs): print(f"  C = {C:3.0f}: alpha* = {a0[C]:.2f}  ({np.percentile(S[:, k], 16):.2f} - {np.percentile(S[:, k], 84):.2f})")
print("\nleave-one-budget-out (fit on the other four budgets, predict this one; measured alpha as input):")
for C in Cs:
    tr = Cc != C; te = ~tr; p = fit(np.where(tr)[0]); err = pred(p, al[te], D[te], M[te], e[te]) - A[te]
    print(f"  C = {C:3.0f}: rms error {np.sqrt(np.mean(err**2)):.3f}, mean {err.mean():+.3f}, worst {np.abs(err).max():.3f}   (in-sample rms of the all-cells fit: {np.sqrt(np.mean((pred(p0, al[te], D[te], M[te], e[te]) - A[te])**2)):.3f})")
fig, ax = plt.subplots(figsize=(6.4, 4.4)); k = np.arange(len(Cs)); lo = np.array([np.percentile(S[:, i], 16) for i in k]); hi = np.array([np.percentile(S[:, i], 84) for i in k]); mid = np.array([a0[C] for C in Cs])
ax.errorbar(Cs, mid, yerr=[mid - lo, hi - mid], fmt="*", ms=15, color="#d95f0e", mec="black", capsize=4, lw=1.4); ax.set_xscale("log"); ax.set_xticks(Cs); ax.set_xticklabels([f"{c:g}" for c in Cs])
ax.set_xlabel("target budget C (GPU-h)"); ax.set_ylabel(r"best $\alpha$ on the fitted curve"); ax.set_ylim(0, 1); ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=.25)
ax.set_title("optimal alpha against budget (bars: 68% bootstrap over cells)", fontsize=9); fig.tight_layout(); fig.savefig(f"{P}/results/figures/alpha_star_vs_C.png", dpi=170); print("saved alpha_star_vs_C.png")
