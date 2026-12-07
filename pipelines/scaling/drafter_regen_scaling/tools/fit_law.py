"""Fit the data-constrained law of WRITEUP.md (Section 6) to the measured cells and ask where regeneration starts to pay.

    PYTHONPATH=<envs/aux_scipy> python fit_law.py [--sigma 0.03] [--boot 300] [--out DIR]       (the speculators env's Python; scipy comes from envs/aux_scipy)

Law:   AL = A - B * ( g(e) * U * ((1 - rho) + w * rho) )^(-beta),   U = min(D, M),  e = D / M,
       g(e) = 1 + R (1 - exp(-(e - 1) / R)) for e >= 1, 1 below.
Fitted to the f = 1 cells (results/al_cells.csv + cell.json: D, M, achieved rho). Constraints: A <= 9 (8 speculative tokens + 1 is the largest possible acceptance length),
beta in [0.02, 3], w in [0.05, 20], R in [0.5, 500]. Equal weights; sigma is the assumed noise of a cell's AL (the two seeds of a task differ by 0.03 to 0.15, the cell is
a mean over nine tasks of two seeds). Uncertainty: a profile of the residual sum of squares over w, and a parametric bootstrap (refit to the fitted values plus noise).

The question asked of the fitted law (iso-C): at budget C the training tokens D(C, rho) come from Section 5, equation (2) (training at r_train, regeneration of the mix paid once
at r_gen); is there a C at which some rho > 0 has a higher AL than rho = 0, and which?
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

import paths

R_TRAIN, R_GEN = 380e6, 222e6  # tokens per two-node hour
AL_MAX = 9.0
RHO_GRID = np.linspace(0, 1, 21)


def load_cells() -> dict:
    rows = []
    with open(paths.PIPELINE / "results" / "al_cells.csv") as fh:
        for r in csv.DictReader(fh):
            if float(r["f"]) != 1.0 or r["AL_mean_9_tasks"] == "":
                continue
            info = json.loads((paths.CELLS / r["cell"] / "cell.json").read_text())
            rows.append((info["C"], info["rho_tokens"], info["D_tokens"], info["mix_tokens"], float(r["AL_mean_9_tasks"])))
    a = np.array(rows)
    return {"C": a[:, 0], "rho": a[:, 1], "D": a[:, 2] / 1e9, "M": a[:, 3] / 1e9, "AL": a[:, 4]}


def g_fn(e, R):
    return np.where(e >= 1, 1 + R * (1 - np.exp(-(np.maximum(e, 1) - 1) / R)), 1.0)


def x_fn(D, M, rho, w, R):
    e = D / M
    return g_fn(e, R) * np.minimum(D, M) * ((1 - rho) + w * rho)


def al_fn(p, D, M, rho):
    A, B, beta, R, w = p
    return A - B * x_fn(D, M, rho, w, R) ** (-beta)


def unpack(q, fixed_w=None, fixed_R=None):
    A, logB, beta, logR, logw = q
    return np.array([A, np.exp(logB), beta, np.exp(logR) if fixed_R is None else fixed_R, np.exp(logw) if fixed_w is None else fixed_w])


def fit(d, y, starts=60, seed=0, fixed_w=None, fixed_R=None, init=None):
    rng = np.random.default_rng(seed)
    lo = np.array([y.max() + 0.01, np.log(1e-3), 0.02, np.log(0.5), np.log(0.05)])
    hi = np.array([AL_MAX, np.log(50.0), 3.0, np.log(500.0), np.log(20.0)])
    best = None
    inits = [] if init is None else [init]
    for _ in range(starts):
        inits.append(rng.uniform(lo, hi))
    for q0 in inits:
        def resid(q):
            return al_fn(unpack(q, fixed_w, fixed_R), d["D"], d["M"], d["rho"]) - y
        try:
            s = least_squares(resid, np.clip(q0, lo, hi), bounds=(lo, hi), method="trf", max_nfev=400)
        except Exception:
            continue
        if best is None or s.cost < best.cost:
            best = s
    return best


def budget_tokens(C, rho, M):
    """Equation (2), in billions of tokens, for budget C two-node hours and a mix of M billion tokens."""
    k = 1 / R_TRAIN + rho / R_GEN
    return np.where(C <= M * 1e9 * k, C / k / 1e9, R_TRAIN * (C - rho * M * 1e9 / R_GEN) / 1e9)


def mix_size(rho, d):
    order = np.argsort(d["rho"])
    return np.interp(rho, d["rho"][order], d["M"][order])


def iso_c(p, d, Cs):
    """For each budget: AL at rho = 0, the best AL over rho > 0, and that rho."""
    out = []
    for C in Cs:
        M = mix_size(RHO_GRID, d)
        D = budget_tokens(C, RHO_GRID, M)
        al = al_fn(p, D, M, RHO_GRID)
        j = 1 + int(np.argmax(al[1:]))
        out.append((C, al[0], al[j], RHO_GRID[j]))
    return np.array(out)


def crossover(p, d, Cs):
    t = iso_c(p, d, Cs)
    ok = np.nonzero(t[:, 2] > t[:, 1] + 1e-9)[0]
    return (t[ok[0], 0], t[ok[0], 3]) if len(ok) else (np.inf, np.nan)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sigma", type=float, default=0.03)
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--out", type=Path, default=paths.PIPELINE / "results")
    a = ap.parse_args()
    d = load_cells()
    y = d["AL"]
    n = len(y)
    Cs = np.logspace(0, 4, 241)
    L = []
    pr = L.append
    s = fit(d, y)
    p = unpack(s.x)
    rss = 2 * s.cost
    resid = al_fn(p, d["D"], d["M"], d["rho"]) - y
    pr(f"# Fit of the law to the {n} f = 1 cells\n")
    pr(f"AL = A - B (g(e) U ((1-rho) + w rho))^(-beta); D, U in billions of tokens. Equal weights, A <= 9.\n")
    pr(f"Best fit: A = {p[0]:.3f}, B = {p[1]:.3f}, beta = {p[2]:.3f}, R = {p[3]:.2f}, w = {p[4]:.3f};  RSS = {rss:.5f}, rms residual = {np.sqrt(rss / n):.4f}, residual sigma (dof {n - 5}) = {np.sqrt(rss / max(n - 5, 1)):.4f}\n")
    pr("| cell (C, rho) | D (B) | e | measured AL | fitted AL | residual |\n|---|---:|---:|---:|---:|---:|")
    for i in np.lexsort((d["rho"], d["C"])):
        pr(f"| ({d['C'][i]:.0f}, {d['rho'][i]:.2f}) | {d['D'][i]:.2f} | {d['D'][i] / d['M'][i]:.2f} | {y[i]:.3f} | {y[i] + resid[i]:.3f} | {resid[i]:+.3f} |")
    # profile over w
    pr("\n## Profile of the residual sum of squares over w (other parameters refitted)\n")
    pr(f"A change of RSS of about {3.84 * a.sigma ** 2:.4f} (chi-square 3.84 at sigma {a.sigma}) is a 95% line for one parameter.\n")
    pr("| w | RSS | crossover budget C* (two-node h) | rho at C* |\n|---:|---:|---:|---:|")
    prof = []
    for w in np.exp(np.linspace(np.log(0.5), np.log(3.0), 31)):
        sw = fit(d, y, starts=25, fixed_w=w, seed=1)
        pw = unpack(sw.x, fixed_w=w)
        cs, rs = crossover(pw, d, Cs)
        prof.append((w, 2 * sw.cost, cs))
        pr(f"| {w:.2f} | {2 * sw.cost:.5f} | {'none below 10,000' if not np.isfinite(cs) else format(cs, ',.0f')} | {'' if not np.isfinite(cs) else format(rs, '.2f')} |")
    prof = np.array(prof)
    within = prof[prof[:, 1] <= rss + 3.84 * a.sigma ** 2]
    pr(f"\nw within the 95% line: {within[:, 0].min():.2f} to {within[:, 0].max():.2f}.\n")
    # iso-C table of the best fit
    pr("## Iso-C curves of the best fit (full pool)\n")
    pr("| C | AL(rho = 0) | best AL for rho > 0 | at rho | gain |\n|---:|---:|---:|---:|---:|")
    for C in (3, 6, 12, 24, 48, 100, 300, 1000, 3000, 10000):
        t = iso_c(p, d, np.array([C]))[0]
        pr(f"| {C:,} | {t[1]:.3f} | {t[2]:.3f} | {t[3]:.2f} | {t[2] - t[1]:+.3f} |")
    cs, rs = crossover(p, d, Cs)
    pr(f"\nBest fit: regeneration first wins at C* = {'none below 10,000' if not np.isfinite(cs) else format(cs, ',.0f')} two-node hours" + ("" if not np.isfinite(cs) else f" (rho = {rs:.2f})") + ".\n")
    # bootstrap
    rng = np.random.default_rng(7)
    sig = max(a.sigma, np.sqrt(rss / max(n - 5, 1)))
    yhat = y + resid
    ws, Rs, cst, rst, As, gmax, g100, g1000 = [], [], [], [], [], [], [], []
    for b in range(a.boot):
        yb = yhat + rng.normal(0, sig, n)
        sb = fit(d, yb, starts=8, seed=100 + b, init=s.x)
        pb = unpack(sb.x)
        c, r = crossover(pb, d, Cs)
        ws.append(pb[4]); Rs.append(pb[3]); cst.append(c); rst.append(r); As.append(pb[0])
        tt = iso_c(pb, d, Cs); gg = tt[:, 2] - tt[:, 1]
        gmax.append(gg.max()); g100.append(gg[np.argmin(abs(Cs - 100))]); g1000.append(gg[np.argmin(abs(Cs - 1000))])
    ws, Rs, cst = np.array(ws), np.array(Rs), np.array(cst)
    fin = np.isfinite(cst)
    pr(f"## Parametric bootstrap ({a.boot} refits, noise sigma = {sig:.3f} per cell)\n")
    q = lambda x, f: np.percentile(x, f)
    pr(f"- w: median {np.median(ws):.2f}, 5-95%: {q(ws, 5):.2f} to {q(ws, 95):.2f}; share with w > 1: {np.mean(ws > 1):.2f}")
    pr(f"- R: median {np.median(Rs):.1f}, 5-95%: {q(Rs, 5):.1f} to {q(Rs, 95):.1f}")
    As, gmax, g100, g1000 = map(np.array, (As, gmax, g100, g1000))
    pr(f"- ceiling A: median {np.median(As):.2f}, 5-95%: {q(As, 5):.2f} to {q(As, 95):.2f}")
    pr(f"- largest AL gain of any rho > 0 over rho = 0 for C up to 10,000: median {np.median(gmax):+.3f}, 5-95%: {q(gmax, 5):+.3f} to {q(gmax, 95):+.3f}; share above +0.02: {np.mean(gmax > 0.02):.2f}, above +0.05: {np.mean(gmax > 0.05):.2f}")
    pr(f"- gain at C = 100: median {np.median(g100):+.3f} (5-95%: {q(g100, 5):+.3f} to {q(g100, 95):+.3f}); at C = 1,000: median {np.median(g1000):+.3f} (5-95%: {q(g1000, 5):+.3f} to {q(g1000, 95):+.3f})")
    pr(f"- refits in which regeneration wins at some C below 10,000: {fin.mean():.2f}")
    if fin.any():
        pr(f"- among those, C*: median {np.median(cst[fin]):,.0f}, 5-95%: {q(cst[fin], 5):,.0f} to {q(cst[fin], 95):,.0f} two-node hours")
        for lim in (24, 48, 100, 1000):
            pr(f"- share of refits with C* <= {lim}: {np.mean(cst <= lim):.2f}")
    # sensitivity
    pr("\n## Sensitivity: R fixed\n")
    pr("| R | w | A | beta | RSS | C* |\n|---:|---:|---:|---:|---:|---:|")
    for R in (2, 5, 15, 50, 200):
        sr = fit(d, y, starts=40, fixed_R=R, seed=3)
        pr_ = unpack(sr.x, fixed_R=R)
        cs_, _ = crossover(pr_, d, Cs)
        pr(f"| {R} | {pr_[4]:.2f} | {pr_[0]:.2f} | {pr_[2]:.2f} | {2 * sr.cost:.5f} | {'none below 10,000' if not np.isfinite(cs_) else format(cs_, ',.0f')} |")
    text = "\n".join(L) + "\n"
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "fit_law.md").write_text(text)
    print(text)


if __name__ == "__main__":
    sys.exit(main())
