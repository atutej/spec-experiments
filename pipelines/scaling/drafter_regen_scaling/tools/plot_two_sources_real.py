"""REAL-cost version. Acceptance length against real cost for the two sources side by side (Datakit left, PerfectBlend right), one colour per regenerated share rho.

    python plot_two_sources.py [--out DIR]       (any Python with matplotlib and numpy)

Real cost of a cell (two-node hours) = measured wall time of its training job(s) (sacct, the longest job of the cell; includes start-up, checkpoints, validation) + regeneration charge
rho_tokens * min(D, M) / r_gen at the measured loop-only rate (PerfectBlend 178.5M total tokens per two-node hour; Datakit 320M converted from it, band 270-360M shown as a horizontal bar).
Dots are measured cells (f = 1; mean over nine tasks and two seeds; results/al_cells.csv and results/drafter_regen_scaling_pb/al_cells.csv). Dashed lines are a least-squares line
AL = a + b log2 C through each rho's measured points (nothing is drawn beyond a rho's own smallest and largest measured C: no extrapolation; a rho with one point has no line).
The two panels share the y axis. Writes two_sources_al_vs_realC.png and two_sources_al_vs_realC_dark.png in OUT (default: results/).
"""

import argparse
import csv
import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"
SOURCES = ["Datakit", "PerfectBlend"]
RHOS = [0.0, 0.25, 0.5, 1.0]
ROOT = Path("/scratch/09749/atutej/marin_speculator")
# (study folder, first training job id that belongs to this study, last one, r_gen central, band)
STUDIES = {"Datakit": ("drafter_regen_scaling", 0, 120999, 320e6, (270e6, 360e6)), "PerfectBlend": ("drafter_regen_scaling_pb", 121000, 10**9, 178.5e6, None)}


def hours(t: str) -> float:
    days, _, rest = t.rpartition("-")
    h, m, sec = (int(x) for x in rest.split(":"))
    return (int(days) * 24 if days else 0) + h + m / 60 + sec / 3600


def train_hours(first: int, last: int) -> dict:
    out = subprocess.run(["sacct", "-u", "atutej", "-S", "2026-11-30", "-X", "-n", "-P", "--format=JobID,JobName,Elapsed"], capture_output=True, text=True, check=True).stdout
    best: dict = {}
    for line in out.splitlines():
        jid, name, el = line.split("|")
        if name.startswith("train-C") and name.endswith("_f100") and jid.isdigit() and first <= int(jid) <= last:
            best[name[len("train-"):]] = max(best.get(name[len("train-"):], 0.0), hours(el))
    return best

THEMES = {
    "light": dict(surface="#ffffff", text="#191919", text2="#666666", grid="#ececec", axis="#c9c9c9", series=["#257de0", "#f47230", "#00b894", "#f2a600"]),
    "dark": dict(surface="#191919", text="#efefef", text2="#9c9c9c", grid="#2a2a2a", axis="#4a4a4a", series=["#338ced", "#e76624", "#00a888", "#d28e05"]),
}


def load(name: str) -> dict:
    """{rho: {cell: (real C, low, high, AL)}}"""
    study, first, last, rgen, band = STUDIES[name]
    th = train_hours(first, last)
    out: dict = {}
    with open(RESULTS / ("" if name == "Datakit" else study) / "al_cells.csv") as fh:
        for r in csv.DictReader(fh):
            if float(r["f"]) != 1.0 or r["AL_mean_9_tasks"] == "" or r["cell"] not in th:
                continue
            cell = json.loads((ROOT / "runs" / "scaling" / study / "cells" / r["cell"] / "cell.json").read_text())
            man = json.loads((Path(cell["mix"]) / "mix_manifest.json").read_text())
            tg_tokens = man["rho_tokens"] * min(cell["D_tokens"], man["tokens"])
            c = th[r["cell"]] + tg_tokens / rgen / 1  # two-node hours
            lo, hi = (th[r["cell"]] + tg_tokens / b for b in ((band[1], band[0]) if band else (rgen, rgen)))
            out.setdefault(float(r["rho"]), {})[r["cell"]] = (c, lo, hi, float(r["AL_mean_9_tasks"]), th[r["cell"]], tg_tokens / rgen)
    return out


def draw(theme: str, out: Path) -> None:
    t = THEMES[theme]
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": t["text"], "axes.labelcolor": t["text2"], "xtick.color": t["text2"], "ytick.color": t["text2"]})
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 5.0), dpi=200, sharey=True)
    fig.patch.set_facecolor(t["surface"])
    for ax, name in zip(axes, SOURCES):
        data = load(name)
        ax.set_facecolor(t["surface"])
        ax.set_xscale("log")
        ax.set_xlim(2.2, 16)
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
            pts = sorted(data.get(rho, {}).values())
            if not pts:
                continue
            C, y = np.array([p[0] for p in pts]), np.array([p[3] for p in pts])
            if name == "Datakit" and rho > 0:
                ax.errorbar(C, y, xerr=[C - [p[1] for p in pts], [p[2] for p in pts] - C], fmt="none", ecolor=color, elinewidth=1.2, capsize=3, alpha=0.7, zorder=2)
            if len(pts) >= 2:
                b, a = np.polyfit(np.log2(C), y, 1)
                Cx = np.geomspace(C.min(), C.max(), 40)
                ax.plot(Cx, a + b * np.log2(Cx), color=color, lw=1.8, ls=(0, (5, 3)), zorder=2)
            ax.plot(C, y, "o", color=color, ms=8, mec=t["surface"], mew=1.5, zorder=3, label=f"rho = {rho:g}")
        ax.set_title(name, loc="left", fontsize=13, color=t["text"], pad=10)
        ax.set_xlabel("Real cost (two-node hours)")
    axes[0].set_ylabel("Acceptance length (mean of 9 tasks, 2 seeds)")
    for ax in axes:
        ax.tick_params(axis="y", labelleft=True)
    axes[1].legend(frameon=False, loc="lower right", fontsize=10, labelcolor=t["text"])
    fig.text(0.01, 0.01, "Real cost = measured training wall time + regeneration at the measured loop-only rate. Dots: measured cells. Dashed: line in log2(cost) per rho, drawn only\nbetween its own smallest and largest cost (no extrapolation). Bars (Datakit, rho > 0): regeneration rate band 270-360M tokens per two-node hour.", fontsize=8.5, color=t["text2"])
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    name = "two_sources_al_vs_realC" + ("" if theme == "light" else "_dark") + ".png"
    fig.savefig(out / name, facecolor=t["surface"])
    plt.close(fig)
    print(out / name)
    if theme == "light":
        with open(out / "real_cost_cells.csv", "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(["source", "cell", "rho", "train_hours_measured", "regen_hours_charged", "real_C", "real_C_low", "real_C_high", "AL"])
            for n in SOURCES:
                for rho, cells in load(n).items():
                    for cell, (c, lo, hi, al, th, rg) in sorted(cells.items()):
                        w.writerow([n, cell, rho, round(th, 3), round(rg, 3), round(c, 3), round(lo, 3), round(hi, 3), al])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=RESULTS)
    a = ap.parse_args()
    for th in ("light", "dark"):
        draw(th, a.out)
