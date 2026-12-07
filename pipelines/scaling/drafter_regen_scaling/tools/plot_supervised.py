"""Acceptance length against supervised tokens seen (repeats counted), both sources in one panel. Colour = rho, marker and line = source (Datakit: hollow squares, dashed; PerfectBlend: filled circles, solid).

    python plot_supervised.py [--out DIR] [--unique]

Supervised tokens seen = D (training tokens of the cell, cell.json) x (supervised tokens / tokens of its mix, mix_manifest.json): every pass over the data counts again. Lines are least-squares in
log2(supervised tokens) per source and rho, drawn only between the smallest and largest measured value (no extrapolation). Writes one_panel_al_vs_supervised.png / _dark.png and supervised_cells.csv.
--unique divides by max(epochs, 1): the supervised tokens of one pass over the data at most (repeats not counted); writes one_panel_al_vs_unique_supervised*.png and unique_supervised_cells.csv.
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from plot_two_sources_real import RESULTS, RHOS, ROOT, STUDIES, THEMES


def load_sup(name: str) -> dict:
    study = STUDIES[name][0]
    out: dict = {}
    with open(RESULTS / ("" if name == "Datakit" else study) / "al_cells.csv") as fh:
        for r in csv.DictReader(fh):
            if float(r["f"]) != 1.0 or r["AL_mean_9_tasks"] == "":
                continue
            cell = json.loads((ROOT / "runs" / "scaling" / study / "cells" / r["cell"] / "cell.json").read_text())
            man = json.loads((Path(cell["mix"]) / "mix_manifest.json").read_text())
            sup = cell["D_tokens"] * man["supervised_tokens"] / man["tokens"] / 1e9
            out.setdefault(float(r["rho"]), {})[r["cell"]] = (sup, float(r["AL_mean_9_tasks"]), cell["e"])
    return out


def draw(theme: str, out: Path, unique: bool = False) -> None:
    t = THEMES[theme]
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": t["text"], "axes.labelcolor": t["text2"], "xtick.color": t["text2"], "ytick.color": t["text2"]})
    fig, ax = plt.subplots(figsize=(8.6, 5.6), dpi=200)
    fig.patch.set_facecolor(t["surface"]); ax.set_facecolor(t["surface"])
    lo, ticks = ((0.1, [0.125, 0.25, 0.5, 1, 2]) if unique else (0.22, [0.25, 0.5, 1, 2]))
    ax.set_xscale("log"); ax.set_xlim(lo, 3.2); ax.set_xticks(ticks); ax.set_xticklabels([f"{x:g}" for x in ticks]); ax.minorticks_off()
    ax.grid(True, color=t["grid"], lw=0.8); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(t["axis"])
    rows = []
    for name, hollow in (("Datakit", True), ("PerfectBlend", False)):
        data = load_sup(name)
        for rho, color in zip(RHOS, t["series"]):
            pts = sorted(data.get(rho, {}).values())
            if unique:
                data[rho] = {c: (s_ / max(e, 1.0), al, e) for c, (s_, al, e) in data[rho].items()} if rho in data else {}
                pts = sorted(data.get(rho, {}).values())
            for cell, (s_, al, e) in data.get(rho, {}).items():
                rows.append([name, cell, rho, round(s_, 4), round(e, 3), al])
            if not pts:
                continue
            x, y = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
            if len(pts) >= 2 and np.ptp(x) == 0:   # one pool at every C (unique view): the points stack; join them in order of AL
                ax.plot(x, np.sort(y), color=color, lw=1.2, alpha=0.6, zorder=2)
            elif len(pts) >= 2:
                b, a = np.polyfit(np.log2(x), y, 1)
                xs = np.geomspace(x.min(), x.max(), 40)
                ax.plot(xs, a + b * np.log2(xs), color=color, lw=1.6, ls=(0, (4, 3)) if hollow else "-", alpha=0.9, zorder=2)
            ax.plot(x, y, "s" if hollow else "o", ms=8, mfc=t["surface"] if hollow else color, mec=color, mew=1.8 if hollow else 1.2, zorder=3)
    ax.set_xlabel("Unique supervised tokens (billions; one pass over the data at most)" if unique else "Supervised tokens seen (billions, repeats counted)"); ax.set_ylabel("Acceptance length (mean of 9 tasks, 2 seeds)")
    rho_h = [Line2D([], [], color=c, lw=3, label=f"rho = {r:g}") for r, c in zip(RHOS, t["series"])]
    src_h = [Line2D([], [], color=t["text2"], marker="s", mfc=t["surface"], mew=1.8, ls=(0, (4, 3)), lw=1.6, ms=8, label="Datakit"), Line2D([], [], color=t["text2"], marker="o", ls="-", lw=1.6, ms=8, label="PerfectBlend")]
    l1 = ax.legend(handles=rho_h, frameon=False, loc="lower right", fontsize=10, labelcolor=t["text"], title="share regenerated", title_fontsize=9)
    l1.get_title().set_color(t["text2"]); ax.add_artist(l1)
    ax.legend(handles=src_h, frameon=False, loc="upper left", fontsize=10, labelcolor=t["text"], title="source", title_fontsize=9).get_title().set_color(t["text2"])
    fig.text(0.01, 0.01, ("Unique supervised tokens = supervised tokens seen / max(epochs, 1): repeats not counted." if unique else "Supervised tokens = training tokens x supervised share of the mix; every pass counts again.") + "\nLines only between each series' own points (no extrapolation).", fontsize=8, color=t["text2"])
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    name = "one_panel_al_vs_" + ("unique_" if unique else "") + "supervised" + ("" if theme == "light" else "_dark") + ".png"
    fig.savefig(out / name, facecolor=t["surface"]); plt.close(fig); print(out / name)
    if theme == "light":
        with open(out / ("unique_supervised_cells.csv" if unique else "supervised_cells.csv"), "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["source", "cell", "rho", "unique_supervised_tokens_B" if unique else "supervised_tokens_seen_B", "epochs", "AL"]); w.writerows(sorted(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0]); ap.add_argument("--out", type=Path, default=RESULTS); ap.add_argument("--unique", action="store_true"); a = ap.parse_args()
    for th in ("light", "dark"):
        draw(th, a.out, a.unique)
