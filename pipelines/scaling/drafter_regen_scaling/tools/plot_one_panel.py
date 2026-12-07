"""Single-panel real-cost plot: both sources in one axes. Colour = rho, marker and line = source (Datakit: hollow squares, dashed; PerfectBlend: filled circles, solid).

    python plot_one_panel.py [--out DIR]

Uses plot_two_sources_real.load (real cost = measured training wall time + regeneration at the measured loop-only rate). Lines are least-squares in log2(cost) per source and rho, drawn only
between the smallest and largest measured cost (no extrapolation). Writes one_panel_al_vs_realC.png and _dark.png.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from plot_two_sources_real import RESULTS, RHOS, THEMES, load


def draw(theme: str, out: Path) -> None:
    t = THEMES[theme]
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": t["text"], "axes.labelcolor": t["text2"], "xtick.color": t["text2"], "ytick.color": t["text2"]})
    fig, ax = plt.subplots(figsize=(8.6, 5.6), dpi=200)
    fig.patch.set_facecolor(t["surface"]); ax.set_facecolor(t["surface"])
    ax.set_xscale("log"); ax.set_xlim(2.3, 15); ax.set_xticks([3, 6, 12]); ax.set_xticklabels(["3", "6", "12"]); ax.minorticks_off()
    ax.grid(True, color=t["grid"], lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(t["axis"])
    for name, hollow in (("Datakit", True), ("PerfectBlend", False)):
        data = load(name)
        for rho, color in zip(RHOS, t["series"]):
            pts = sorted(data.get(rho, {}).values())
            if not pts:
                continue
            C, y = np.array([p[0] for p in pts]), np.array([p[3] for p in pts])
            if len(pts) >= 2:
                b, a = np.polyfit(np.log2(C), y, 1)
                Cx = np.geomspace(C.min(), C.max(), 40)
                ax.plot(Cx, a + b * np.log2(Cx), color=color, lw=1.6, ls=(0, (4, 3)) if hollow else "-", alpha=0.9, zorder=2)
            ax.plot(C, y, "s" if hollow else "o", ms=8, mfc=t["surface"] if hollow else color, mec=color, mew=1.8 if hollow else 1.2, zorder=3)
    ax.set_xlabel("Real cost (two-node hours)"); ax.set_ylabel("Acceptance length (mean of 9 tasks, 2 seeds)")
    rho_h = [Line2D([], [], color=c, lw=3, label=f"rho = {r:g}") for r, c in zip(RHOS, t["series"])]
    src_h = [Line2D([], [], color=t["text2"], marker="s", mfc=t["surface"], mew=1.8, ls=(0, (4, 3)), lw=1.6, ms=8, label="Datakit"), Line2D([], [], color=t["text2"], marker="o", ls="-", lw=1.6, ms=8, label="PerfectBlend")]
    l1 = ax.legend(handles=rho_h, frameon=False, loc="lower right", fontsize=10, labelcolor=t["text"], title="share regenerated", title_fontsize=9)
    l1.get_title().set_color(t["text2"]); ax.add_artist(l1)
    ax.legend(handles=src_h, frameon=False, loc="lower center", bbox_to_anchor=(0.62, 0.0), fontsize=10, labelcolor=t["text"], title="source", title_fontsize=9).get_title().set_color(t["text2"])
    fig.text(0.01, 0.01, "Real cost = measured training time + regeneration at the measured loop-only rate. Lines only between each series' own points (no extrapolation).", fontsize=8, color=t["text2"])
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    name = "one_panel_al_vs_realC" + ("" if theme == "light" else "_dark") + ".png"
    fig.savefig(out / name, facecolor=t["surface"]); plt.close(fig); print(out / name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0]); ap.add_argument("--out", type=Path, default=RESULTS); a = ap.parse_args()
    for th in ("light", "dark"):
        draw(th, a.out)
