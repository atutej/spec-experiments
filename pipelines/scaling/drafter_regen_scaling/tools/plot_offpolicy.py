"""AL against supervised tokens seen, coloured by off-policy-ness (a continuous colour scale).

    python plot_offpolicy.py [--out DIR] [--unique] [--separate]

Colour (cividis, colour-vision-deficiency safe): every Datakit cell has colour X (Datakit's original and regenerated completions both count as on-policy); PerfectBlend interpolates linearly in rho from X (rho = 1, all
completions regenerated) to Y (rho = 0, original completions only, off-policy). One marker and one line style for every cell (the sources are not told apart); thin lines join the cells of one series in order of C (no fit). x = supervised tokens seen (repeats counted; --unique: divided by max(epochs, 1)). Writes one_panel_al_vs_supervised_offpolicy[_unique][_dark].png.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

from plot_supervised import load_sup
from plot_two_sources_real import RESULTS, THEMES


def draw(theme: str, out: Path, unique: bool, separate: bool = False) -> None:
    t = THEMES[theme]
    cmap = plt.get_cmap("cividis")   # colour-vision-deficiency-safe, perceptually uniform: 0 = on-policy (dark blue, X), 1 = off-policy (yellow, Y)
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": t["text"], "axes.labelcolor": t["text2"], "xtick.color": t["text2"], "ytick.color": t["text2"]})
    fig, ax = plt.subplots(figsize=(8.8, 5.6), dpi=200)
    fig.patch.set_facecolor(t["surface"]); ax.set_facecolor(t["surface"])
    ticks = [0.125, 0.25, 0.5, 1, 2, 4] if not unique else [0.125, 0.25, 0.5, 1, 2]
    ax.set_xscale("log"); ax.set_xlim(0.1 if unique else 0.2, 5.0 if not unique else 3.0); ax.set_xticks(ticks); ax.set_xticklabels([f"{x:g}" for x in ticks]); ax.minorticks_off()
    ax.grid(True, color=t["grid"], lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(t["axis"])
    for name in ("Datakit", "PerfectBlend"):
        data = load_sup(name)
        for rho, cells in sorted(data.items()):
            color = cmap(0.0) if name == "Datakit" else cmap(1.0 - rho)
            pts = []
            for cell, (s_, al, e) in cells.items():
                C = int(cell[1:3])
                pts.append((C, s_ / max(e, 1.0) if unique else s_, al))
            pts.sort()
            x, y = [p[1] for p in pts], [p[2] for p in pts]
            hollow = separate and name == "Datakit"
            ax.plot(x, y, color=color, lw=1.0, alpha=0.45, zorder=2, ls=(0, (4, 3)) if hollow else "-")
            if separate:
                ax.plot(x, y, "s" if hollow else "o", ms=8, mfc=t["surface"] if hollow else color, mec=color, mew=1.8 if hollow else 0.8, zorder=3)
                if not hollow:
                    for C, xi, yi in pts:
                        ax.annotate(f"C={C}", (xi, yi), textcoords="offset points", xytext=(6, -11), fontsize=6.5, color=t["text2"])
            else:
                ax.plot(x, y, "o", ms=8, mfc=color, mec=t["surface"], mew=0.8, zorder=3)
    ax.set_xlabel("Unique supervised tokens (billions; one pass at most)" if unique else "Supervised tokens seen (billions, repeats counted)"); ax.set_ylabel("Acceptance length (mean of 9 tasks, 2 seeds)")
    cb = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=cmap), ax=ax, pad=0.02, fraction=0.04, ticks=[0, 0.25, 0.5, 0.75, 1.0])
    cb.ax.set_yticklabels(["0 (on-policy)", "0.25", "0.5", "0.75", "1 (off-policy)"], fontsize=8, color=t["text2"]); cb.outline.set_edgecolor(t["axis"])
    cb.set_label("off-policy-ness (PerfectBlend: 1 - rho; Datakit: 0)", color=t["text2"], fontsize=9)
    if separate:
        ax.legend(handles=[Line2D([], [], color=cmap(0.0), marker="s", mfc=t["surface"], mew=1.8, ls=(0, (4, 3)), lw=1.0, ms=8, label="Datakit (all on-policy)"),
                           Line2D([], [], color=cmap(0.5), marker="o", ls="-", lw=1.0, ms=8, label="PerfectBlend (colour = 1 - rho)")], frameon=False, loc="upper left", fontsize=9, labelcolor=t["text"])
    fig.text(0.01, 0.01, "Colour scale: 0 = Datakit and PerfectBlend rho = 1; 1 = PerfectBlend rho = 0. Thin lines join the cells of one series in order of C (no fit).", fontsize=7.5, color=t["text2"])
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    name = "one_panel_al_vs_supervised_offpolicy" + ("_unique" if unique else "") + ("_separated" if separate else "") + ("" if theme == "light" else "_dark") + ".png"
    fig.savefig(out / name, facecolor=t["surface"]); plt.close(fig); print(out / name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0]); ap.add_argument("--out", type=Path, default=RESULTS); ap.add_argument("--unique", action="store_true"); ap.add_argument("--separate", action="store_true"); a = ap.parse_args()
    for th in ("light", "dark"):
        draw(th, a.out, a.unique, a.separate)
