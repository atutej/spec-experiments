"""Acceptance length against budget for the two sources side by side (Datakit left, PerfectBlend right), one colour per regenerated share rho.

    python plot_two_sources.py [--out DIR]       (any Python with matplotlib and numpy)

Dots are measured cells (f = 1; mean over nine tasks and two seeds; results/al_cells.csv and results/drafter_regen_scaling_pb/al_cells.csv). Dashed lines are a least-squares line
AL = a + b log2 C through each rho's measured points (nothing is drawn beyond a rho's own smallest and largest measured C: no extrapolation; a rho with one point has no line).
The two panels share the y axis. Writes two_sources_al_vs_C.png and two_sources_al_vs_C_dark.png in OUT (default: results/).
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"
SOURCES = [("Datakit", RESULTS / "al_cells.csv"), ("PerfectBlend", RESULTS / "drafter_regen_scaling_pb" / "al_cells.csv")]
RHOS = [0.0, 0.25, 0.5, 1.0]
THEMES = {
    "light": dict(surface="#ffffff", text="#191919", text2="#666666", grid="#ececec", axis="#c9c9c9", series=["#257de0", "#f47230", "#00b894", "#f2a600"]),
    "dark": dict(surface="#191919", text="#efefef", text2="#9c9c9c", grid="#2a2a2a", axis="#4a4a4a", series=["#338ced", "#e76624", "#00a888", "#d28e05"]),
}


def load(path: Path) -> dict:
    out: dict = {}
    with open(path) as fh:
        for r in csv.DictReader(fh):
            if float(r["f"]) == 1.0 and r["AL_mean_9_tasks"] != "":
                out.setdefault(float(r["rho"]), {})[float(r["C"])] = float(r["AL_mean_9_tasks"])
    return out


def draw(theme: str, out: Path) -> None:
    t = THEMES[theme]
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": t["text"], "axes.labelcolor": t["text2"], "xtick.color": t["text2"], "ytick.color": t["text2"]})
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.0), dpi=200, sharey=True)
    fig.patch.set_facecolor(t["surface"])
    for ax, (name, path) in zip(axes, SOURCES):
        data = load(path)
        ax.set_facecolor(t["surface"])
        ax.set_xscale("log")
        ax.set_xlim(2.4, 15)
        ax.set_xticks([3, 6, 12])
        ax.set_xticklabels(["3", "6", "12"])
        ax.minorticks_off()
        ax.grid(True, color=t["grid"], lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(t["axis"])
        for rho, color in zip(RHOS, t["series"]):
            pts = sorted(data.get(rho, {}).items())
            if not pts:
                continue
            C, y = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
            if len(pts) >= 2:
                b, a = np.polyfit(np.log2(C), y, 1)
                Cx = np.geomspace(C.min(), C.max(), 40)
                ax.plot(Cx, a + b * np.log2(Cx), color=color, lw=1.8, ls=(0, (5, 3)), zorder=2)
            ax.plot(C, y, "o", color=color, ms=8, mec=t["surface"], mew=1.5, zorder=3, label=f"rho = {rho:g}")
        ax.set_title(name, loc="left", fontsize=13, color=t["text"], pad=10)
        ax.set_xlabel("Compute C (two-node hours, nominal)")
    axes[0].set_ylabel("Acceptance length (mean of 9 tasks, 2 seeds)")
    for ax in axes:
        ax.tick_params(axis="y", labelleft=True)
    axes[1].legend(frameon=False, loc="lower right", fontsize=10, labelcolor=t["text"])
    fig.text(0.01, 0.01, "Dots: measured cells. Dashed: line in log2 C through each rho's own points, drawn only between its smallest and largest C (no extrapolation).", fontsize=8.5, color=t["text2"])
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    name = "two_sources_al_vs_C" + ("" if theme == "light" else "_dark") + ".png"
    fig.savefig(out / name, facecolor=t["surface"])
    plt.close(fig)
    print(out / name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=RESULTS)
    a = ap.parse_args()
    for th in ("light", "dark"):
        draw(th, a.out)
