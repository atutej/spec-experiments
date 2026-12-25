"""Step 9: the paper's plots, across PerfectBlend, Nemotron v2 and Datakit (no fitting).

    python -I tools/explore_plots.py [--refresh]        (policy_eval env)

Datakit here is datakit_small, the first 13.8% of Datakit's prompts, so its runs repeat data at large
budgets as the other two do. Writes three figures to results/figures/explore/ (PDF and PNG):

A  A vs tokens trained, runs with at most 1 pass over the mix (colour = alpha)
C  A vs alpha, one line per budget, all runs, star = best alpha
D  A vs epochs over the training mix, one line per budget, all runs, star = best alpha

C is the run's budget in GPU-h (6, 12, 24, 48 or 96). Its cost is priced per token, the same prices the run was
sized with:  C = train price x tokens trained + generation price x rollout tokens generated, where rollouts are
generated once (repeat passes over the mix add training cost only).  alpha = share of C spent on rollouts
= (generation cost + share x training cost) / (generation cost + training cost).

Input: results/explore_runs.csv, one row per run holding only raw inputs; tokens trained, epochs and alpha are
computed here, in derive(). By default the plots are drawn from that file alone. With --refresh it is first
rebuilt from results/{pb,nem,dks}_cells.csv and each run's cell.json, which needs the cell directories.
"""
import csv, json, math, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize

MS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MS / "tools"))
from paths import CELLS  # noqa: E402   (run folders; only --refresh reads them)
OUT = MS / "results/figures/explore"; OUT.mkdir(parents=True, exist_ok=True)
SRC = [("perfectblend", "pb", "PerfectBlend"), ("nemotron_v2", "nem", "Nemotron v2"), ("datakit_small", "dks", "Datakit")]   # Datakit = the repeated version: first 13.8% of prompts (datakit_small)

# Paper style (ICML): full text width 6.75 in, Times-like serif (STIX, embedded as TrueType, no Type 3 fonts).
# Colour: one palette, plasma (dark blue-purple -> pink -> orange), for alpha in plots A and D and for budget C in plot C.
# It rises steadily in lightness, so it stays ordered under every colour-vision deficiency and in greyscale.
# Its palest end (yellow) is cut off so small marks stay visible on white.
INK, INK2, GRID, AXIS = "#1a1a1a", "#555555", "#e6e6e6", "#9a9a9a"
CMAP = LinearSegmentedColormap.from_list("alpha", plt.cm.plasma(np.linspace(0.0, 0.78, 256))); NORM = Normalize(0, 1)
CCOL = {C: CMAP(v) for C, v in zip((96, 48, 24, 12, 6), np.linspace(0.0, 1.0, 5))}   # same palette as alpha; 96 darkest, 6 lightest
CMARK = {6: "o", 12: "s", 24: "^", 48: "D", 96: "v"}
FIG_W, FIG_H = 6.75, 2.05        # full ICML text width; height chosen so each of the three panels is close to square
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix",
                     "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                     "axes.edgecolor": AXIS, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
                     "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 0, "ytick.minor.size": 0,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 300, "savefig.dpi": 600})


# Raw inputs per run, as stored in results/explore_runs.csv (nothing derived):
#   share              fraction of the training mix's tokens that are rollouts
#   C_gpuh             the run's budget
#   steps              training steps run
#   tokens_per_step    average tokens per step of that mix (from scanning the mix once when the run was set up)
#   mix_tokens         total tokens in that mix
#   train_price        training price, GPU-h per token, for that mix
#   gen_gpuh           generation cost of the rollouts in the mix (generation price x rollout tokens, paid once)
#   A                  SPEED-Bench acceptance length
RAW = ["source", "cell", "share", "C_gpuh", "steps", "tokens_per_step", "mix_tokens", "train_price", "gen_gpuh", "A"]
RUNS_CSV = MS / "results/explore_runs.csv"


def refresh():
    """Rebuild explore_runs.csv from the results tables and each run's cell.json (needs the cell directories)."""
    with open(RUNS_CSV, "w", newline="") as f:
        w = csv.writer(f); w.writerow(RAW)
        for src, pfx, _ in SRC:
            for r in csv.DictReader(open(MS / f"results/{pfx}_cells.csv")):
                if not r["A"] or not r["cost_gpuh"]: continue
                c = json.load(open(CELLS / r["cell"] / "cell.json"))
                w.writerow([src, r["cell"], r["share"], r["C_target"], c["steps"], repr(c["tokens_per_step"]), repr(c["mix_tokens"]),
                            repr(c["ct_gpuh_per_token_used"]), r["gen_gpuh"], r["A"]])
    print("rebuilt", RUNS_CSV)


def derive(r):
    """Everything the plots use, computed from the raw inputs."""
    s, gen = float(r["share"]), float(r["gen_gpuh"])
    D = int(r["steps"]) * float(r["tokens_per_step"])               # tokens trained
    tr = float(r["train_price"]) * D                                 # training cost
    return dict(source=r["source"], cell=r["cell"], share=s, C=float(r["C_gpuh"]), A=float(r["A"]),
                alpha=(gen + s * tr) / (gen + tr),                   # share of the budget spent on rollouts
                D=D / 1e9, Do=(1 - s) * D / 1e9, Dr=s * D / 1e9,      # tokens trained (B): total, original, rollout
                e=D / float(r["mix_tokens"]))                        # passes over the whole mix


if "--refresh" in sys.argv: refresh()
KEY = {src: k for src, k, _ in SRC}
DATA = {k: [] for _, k, _ in SRC}
for r in csv.DictReader(open(RUNS_CSV)): DATA[KEY[r["source"]]].append(derive(r))
SHARES = sorted({r["share"] for v in DATA.values() for r in v})


def by_mix(rows):
    for s in SHARES:
        q = sorted([r for r in rows if r["share"] == s], key=lambda r: r["C"])
        if q: yield s, q


def panels(xlabel, ylabel="Acceptance length $A$"):
    fig, axs = plt.subplots(1, 3, figsize=(FIG_W, FIG_H), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, (_, _, name) in zip(axs, SRC): ax.set_title(name, color=INK, pad=3); ax.set_xlabel(xlabel, labelpad=1.5)
    axs[0].set_ylabel(ylabel)
    return fig, axs


def colorbar(fig, axs):
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=NORM, cmap=CMAP), ax=axs, pad=0.012, fraction=0.02, aspect=25)
    cb.set_label(r"$\alpha$", color=INK, labelpad=2); cb.outline.set_visible(False); cb.ax.tick_params(labelsize=7, width=0.6, length=2)


def save(fig, stem):
    for ext in ("pdf", "png"): fig.savefig(OUT / f"{stem}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def best(q): return max(q, key=lambda r: r["A"])


def budgets(rows): return sorted({r["C"] for r in rows})


# A  A vs tokens trained, only runs that never repeat data (at most 1 pass over the mix); one line per mix, colour = alpha
fig, axs = panels("Tokens trained (B, log scale)")
for ax, (_, k, _) in zip(axs, SRC):
    rows = [r for r in DATA[k] if r["e"] <= 1]
    for s_, q in by_mix(rows):
        x, y = [r["D"] for r in q], [r["A"] for r in q]
        ax.plot(x, y, "-", color=CMAP(NORM(np.mean([r["alpha"] for r in q]))), lw=1.1, zorder=2)
        ax.scatter(x, y, s=11, color=[CMAP(NORM(r["alpha"])) for r in q], edgecolor="white", linewidth=0.5, zorder=3)
    ax.set_xscale("log", base=2)
colorbar(fig, axs); save(fig, "claimA_A_vs_tokens")


def budget_lines(ax, rows, xkey, label_left=False, star_text=False):
    """One line per budget (grey -> black, labelled), every run a small dot, star = the run with the highest A."""
    for C in budgets(rows):
        q = sorted([r for r in rows if r["C"] == C], key=lambda r: r[xkey]); col = CCOL[int(C)]
        x, y = [r[xkey] for r in q], [r["A"] for r in q]
        ax.plot(x, y, "-", color=col, lw=1.0, zorder=2)
        ax.scatter(x, y, s=7, color=col, linewidth=0, zorder=3)
        b = best(q)
        ax.scatter(b[xkey], b["A"], s=40, marker="*", color=col, edgecolor="white", linewidth=0.4, zorder=4)
        if star_text:
            ax.annotate(f"{b['alpha']:.2f}", (b[xkey], b["A"]), xytext=(0, 4), textcoords="offset points", fontsize=6, color=col, ha="center", va="bottom")
        i, dx, ha = (0, -3, "right") if label_left else (-1, 3, "left")
        ax.annotate(f"$C$={C:g}", (x[i], y[i]), xytext=(dx, 0), textcoords="offset points", fontsize=6.5, color=INK, va="center", ha=ha)


# C  A vs alpha, one line per budget, all runs, star = best alpha at that budget
fig, axs = panels(r"Rollout share of budget $\alpha$")
for ax, (_, k, _) in zip(axs, SRC):
    budget_lines(ax, DATA[k], "alpha"); ax.set_xlim(-0.04, 1.2); ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
save(fig, "claimC_A_vs_alpha_by_budget")
for _, k, _ in SRC:
    print(k, "best alpha by C:", [(int(C), round(best([r for r in DATA[k] if r["C"] == C])["alpha"], 2)) for C in budgets(DATA[k])])

# D  A vs passes over the mix, one grey line per budget, dots coloured by alpha, star = best run at that budget
fig, axs = panels("Epochs (log scale)")
for ax, (_, k, _) in zip(axs, SRC):
    for C in budgets(DATA[k]):
        q = sorted([r for r in DATA[k] if r["C"] == C], key=lambda r: r["e"]); x, y = [r["e"] for r in q], [r["A"] for r in q]
        ax.plot(x, y, "-", color="#b5b5b5", lw=0.9, zorder=2)
        ax.scatter(x, y, s=12, c=[CMAP(NORM(r["alpha"])) for r in q], edgecolor="white", linewidth=0.4, zorder=3)
        b = best(q); ax.scatter(b["e"], b["A"], s=48, marker="*", c=[CMAP(NORM(b["alpha"]))], edgecolor=INK, linewidth=0.4, zorder=4)
        ax.annotate(f"$C$={C:g}", (x[0], y[0]), xytext=(-3, 0), textcoords="offset points", fontsize=6.5, color=INK2, va="center", ha="right")
    ax.set_xscale("log", base=2); ax.axvline(1, color=INK2, lw=0.7, ls=(0, (3, 2)), zorder=1.8)   # above the grid (1.5), below the budget lines (2)
    ax.text(0.93, 0.02, "1 epoch", transform=ax.get_xaxis_transform(), fontsize=6.5, color=INK2, ha="right")
    lo, hi = ax.get_xlim(); ax.set_xlim(lo / 3.5, max(hi, 1.6))
colorbar(fig, axs); save(fig, "claimD_A_vs_epochs_by_budget")
for _, k, _ in SRC:
    for C in budgets(DATA[k]):
        q = [r for r in DATA[k] if r["C"] == C]; b = best(q)
        print(k, int(C), "max epochs in budget", round(max(r["e"] for r in q), 2), "| best alpha", round(b["alpha"], 2), "at", round(b["e"], 2), "epochs")
