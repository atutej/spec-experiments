"""Plot acceptance length against budget, one curve per regenerated share rho (iso-rho curves), and the gap to rho = 0.

    PYTHONPATH=<envs/aux_scipy> python plot_iso.py [--out DIR]       (the speculators env's Python: matplotlib, plus scipy for the fitted dashes)

Left panel: AL against the budget C (two-node hours, log axis). Dots are measured (results/al_cells.csv, f = 1: mean over nine tasks of two seeds), joined by solid lines; dashed
lines are the best-fit law of fit_law.py continued past the last measured budget. Right panel: the same as a difference to rho = 0, with a band of +-0.03 for the noise of one cell.
Writes al_vs_C_iso_rho.png (light) and al_vs_C_iso_rho_dark.png in OUT (default: the study's results/ folder). Colors: the validated categorical slots 1-4 (blue, orange, aqua, yellow).
"""

import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import fit_law as fl
import paths

RHOS = [0.0, 0.25, 0.5, 1.0]
THEMES = {
    "light": dict(surface="#ffffff", text="#191919", text2="#666666", grid="#ececec", axis="#c9c9c9", band="#f2f2f2", series=["#257de0", "#f47230", "#00b894", "#f2a600"]),
    "dark": dict(surface="#191919", text="#efefef", text2="#9c9c9c", grid="#2a2a2a", axis="#4a4a4a", band="#242424", series=["#338ced", "#e76624", "#00a888", "#d28e05"]),
}
NOISE = 0.03


def measured():
    out = {}
    with open(paths.PIPELINE / "results" / "al_cells.csv") as fh:
        for r in csv.DictReader(fh):
            if float(r["f"]) == 1.0 and r["AL_mean_9_tasks"] != "":
                out[(float(r["C"]), float(r["rho"]))] = float(r["AL_mean_9_tasks"])
    return out


def fitted_curve(p, d, rho, Cs):
    M = fl.mix_size(rho, d)
    D = fl.budget_tokens(Cs, rho, M)
    return fl.al_fn(p, D, M, rho)


def draw(theme: str, out: Path, meas, p, d) -> None:
    t = THEMES[theme]
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": t["text"], "axes.labelcolor": t["text2"], "xtick.color": t["text2"], "ytick.color": t["text2"]})
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.0), dpi=200)
    fig.patch.set_facecolor(t["surface"])
    Cm = np.array([3.0, 6.0, 12.0])
    Cx = np.geomspace(12.0, 96.0, 60)
    for ax, panel in zip(axes, ("al", "gap")):
        ax.set_facecolor(t["surface"])
        ax.set_xscale("log")
        ax.set_xlim(1.35, 115)
        ax.set_xticks([3, 6, 12, 24, 48, 96])
        ax.set_xticklabels(["3", "6", "12", "24", "48", "96"])
        ax.minorticks_off()
        ax.grid(True, axis="y", color=t["grid"], lw=1, ls="-")
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(t["axis"])
        ax.axvspan(12, 115, color=t["band"], lw=0, zorder=0)
        ax.set_xlabel("Budget C (two-node hours; 1 hour = 2 SU)")
    base_fit = fitted_curve(p, d, 0.0, Cx)
    a0, a1 = axes
    for color, rho in zip(t["series"], RHOS):
        y = np.array([meas[(c, rho)] for c in Cm])
        y0 = np.array([meas[(c, 0.0)] for c in Cm])
        fit_y = fitted_curve(p, d, rho, Cx)
        label = f"ρ = {rho:g}"
        # left panel
        a0.plot(Cx, fit_y, color=color, lw=2, ls=(0, (4, 3)), solid_capstyle="round", zorder=2)
        a0.plot(Cm, y, color=color, lw=2, solid_capstyle="round", solid_joinstyle="round", zorder=3)
        a0.plot(Cm, y, "o", ms=8, mfc=color, mec=t["surface"], mew=2, zorder=4)
        a0.text(2.75, y[0], label, ha="right", va="center", fontsize=10, color=t["text"])
        # right panel
        if rho > 0:
            gap = y - y0
            a1.plot(Cx, fit_y - base_fit, color=color, lw=2, ls=(0, (4, 3)), solid_capstyle="round", zorder=2)
            a1.plot(Cm, gap, color=color, lw=2, solid_capstyle="round", solid_joinstyle="round", zorder=3)
            a1.plot(Cm, gap, "o", ms=8, mfc=color, mec=t["surface"], mew=2, zorder=4)
            a1.text(2.75, gap[0], label, ha="right", va="center", fontsize=10, color=t["text"])
    a1.axhspan(-NOISE, NOISE, color=t["axis"], alpha=0.35, lw=0, zorder=1)
    a1.axhline(0, color=t["text2"], lw=1, zorder=1)
    a1.text(114, NOISE + 0.012, "noise of one cell (±0.03)", ha="right", va="bottom", fontsize=8.5, color=t["text2"])
    a1.text(114, 0.0, "", ha="right")
    a0.set_ylabel("Acceptance length (mean of 9 tasks, 2 seeds)")
    a1.set_ylabel("AL minus AL at ρ = 0")
    a0.set_title("Acceptance length against budget, one curve per regenerated share", loc="left", fontsize=11, color=t["text"], pad=10)
    a1.set_title("Gap to ρ = 0", loc="left", fontsize=11, color=t["text"], pad=10)
    for ax in axes:
        ax.text(12.6, ax.get_ylim()[0], "fitted law, extrapolated", ha="left", va="bottom", fontsize=8.5, color=t["text2"])
    handles = [plt.Line2D([0], [0], color=c, lw=2, marker="o", ms=8, mfc=c, mec=t["surface"], mew=2, label=f"ρ = {r:g}") for c, r in zip(t["series"], RHOS)]
    handles += [plt.Line2D([0], [0], color=t["text2"], lw=2, ls="-", label="measured"), plt.Line2D([0], [0], color=t["text2"], lw=2, ls=(0, (4, 3)), label="best-fit law")]
    leg = fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, -0.005))
    for txt in leg.get_texts():
        txt.set_color(t["text"])
    fig.text(0.012, 0.02, "", fontsize=8)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.9, bottom=0.2, wspace=0.18)
    name = "al_vs_C_iso_rho.png" if theme == "light" else "al_vs_C_iso_rho_dark.png"
    fig.savefig(out / name, facecolor=t["surface"])
    plt.close(fig)
    print("wrote", out / name)


SEQ = {  # one hue, light to dark for a growing budget (dark mode: dim to bright, since more magnitude is lighter on a dark surface)
    "light": ["#a9c8f0", "#7fadea", "#5591e0", "#3a72c8", "#27529f", "#163871"],
    "dark": ["#2f4f7d", "#3f679f", "#5483c4", "#6f9fdc", "#8db8ec", "#b0d0f7"],
}
BUDGETS = [3, 6, 12, 24, 48, 96]


def draw_iso_c(theme: str, out: Path, meas, p, d) -> None:
    """Paper-style iso-C curves: AL against the regenerated share, one curve per budget, the best share of each curve marked."""
    t = THEMES[theme]
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": t["text"], "axes.labelcolor": t["text2"], "xtick.color": t["text2"], "ytick.color": t["text2"]})
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.0), dpi=200)
    fig.patch.set_facecolor(t["surface"])
    rho = np.linspace(0, 1, 201)
    M = fl.mix_size(rho, d)
    best = []
    for ax in axes:
        ax.set_facecolor(t["surface"])
        ax.grid(True, axis="y", color=t["grid"], lw=1, ls="-")
        ax.set_axisbelow(True)
        for sname in ("top", "right"):
            ax.spines[sname].set_visible(False)
        for sname in ("left", "bottom"):
            ax.spines[sname].set_color(t["axis"])
        ax.set_xlim(-0.2, 1.04)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xlabel("Regenerated share of the training tokens, \u03c1")
    a0, a1 = axes
    base = {C: fl.al_fn(p, fl.budget_tokens(C, rho, M), M, rho) for C in BUDGETS}
    for color, C in zip(SEQ[theme], BUDGETS):
        y = base[C]
        gap = y - y[0]
        isdata = C in (3, 6, 12)
        ls = "-" if isdata else (0, (4, 3))
        a0.plot(rho, y, color=color, lw=2, ls=ls, solid_capstyle="round", zorder=2 + isdata)
        a1.plot(rho, gap, color=color, lw=2, ls=ls, solid_capstyle="round", zorder=2 + isdata)
        j = int(np.argmax(y))
        best.append((rho[j], y[j], gap[j]))
        for ax, yy in ((a0, y[j]), (a1, gap[j])):
            ax.plot([rho[j]], [yy], "o", ms=9, mfc=t["surface"], mec=color, mew=2.2, zorder=5)
        if isdata:
            xs = np.array([r for (c, r) in sorted(meas) if c == C])
            ys = np.array([meas[(C, r)] for r in xs])
            a0.plot(xs, ys, "o", ms=8, mfc=color, mec=t["surface"], mew=2, zorder=6)
            a1.plot(xs, ys - meas[(C, 0.0)], "o", ms=8, mfc=color, mec=t["surface"], mew=2, zorder=6)
        a0.text(-0.03, y[0], f"C = {C}", ha="right", va="center", fontsize=10, color=t["text"])
            # right panel labels: place them at the right end, where the curves are spread
    ends = sorted(((base[C] - base[C][0])[-1], C) for C in BUDGETS)   # spread the right-hand labels so they never overlap
    ys = [e[0] for e in ends]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + 0.032)
    for (y_end, C), y_lab in zip(ends, ys):
        a1.text(1.025, y_lab, f"C = {C}", ha="left", va="center", fontsize=9, color=t["text"])
    bx = [b[0] for b in best]
    a0.plot(bx, [b[1] for b in best], color=t["text2"], lw=1, ls=(0, (1, 2)), zorder=1)
    a1.axhspan(-NOISE, NOISE, color=t["axis"], alpha=0.35, lw=0, zorder=1)
    a1.axhline(0, color=t["text2"], lw=1, zorder=1)
    a1.text(0.0, NOISE + 0.01, "noise of one cell (\u00b10.03)", ha="left", va="bottom", fontsize=8.5, color=t["text2"])
    a1.set_xlim(-0.04, 1.14)
    a0.set_ylabel("Acceptance length (mean of 9 tasks, 2 seeds)")
    a1.set_ylabel("AL minus AL at \u03c1 = 0")
    a0.set_title("Iso-budget curves: AL against regenerated share", loc="left", fontsize=11, color=t["text"], pad=10)
    a1.set_title("Gap to \u03c1 = 0, same curves", loc="left", fontsize=11, color=t["text"], pad=10)
    handles = [plt.Line2D([0], [0], color=t["text2"], lw=2, marker="o", ms=8, mfc=t["text2"], mec=t["surface"], mew=2, label="measured (C = 3, 6, 12)"),
               plt.Line2D([0], [0], color=t["text2"], lw=2, ls="-", label="best-fit law, inside the data"),
               plt.Line2D([0], [0], color=t["text2"], lw=2, ls=(0, (4, 3)), label="best-fit law, extrapolated (C = 24, 48, 96)"),
               plt.Line2D([0], [0], color=t["text2"], lw=0, marker="o", ms=9, mfc=t["surface"], mec=t["text2"], mew=2.2, label="best share on the curve")]
    leg = fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9.2, bbox_to_anchor=(0.5, -0.005))
    for txt in leg.get_texts():
        txt.set_color(t["text"])
    fig.subplots_adjust(left=0.085, right=0.985, top=0.9, bottom=0.2, wspace=0.2)
    name = "al_iso_C.png" if theme == "light" else "al_iso_C_dark.png"
    fig.savefig(out / name, facecolor=t["surface"])
    plt.close(fig)
    print("wrote", out / name, "| best share per budget:", ", ".join(f"C={C}: {b[0]:.2f}" for C, b in zip(BUDGETS, best)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=paths.PIPELINE / "results")
    out = ap.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    meas = measured()
    d = fl.load_cells()
    s = fl.fit(d, d["AL"])
    p = fl.unpack(s.x)
    print("fit: A %.3f B %.3f beta %.3f R %.1f w %.3f" % tuple(p))
    for theme in ("light", "dark"):
        draw(theme, out, meas, p, d)
        draw_iso_c(theme, out, meas, p, d)


if __name__ == "__main__":
    sys.exit(main())
