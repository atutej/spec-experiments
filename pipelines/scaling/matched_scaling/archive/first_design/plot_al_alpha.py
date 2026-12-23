"""Scatter of A (SPEED-Bench acceptance length) against measured alpha, coloured by the budget C* of the cell. Run: envs/policy_eval/bin/python -I tools/plot_al_alpha.py [max C*]"""
import csv, sys
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
P = "/scratch/09749/atutej/marin_speculator/spec-experiments/pipelines/scaling/matched_scaling"; maxC = float(sys.argv[1]) if len(sys.argv) > 1 else 48
rows = []
for r in csv.DictReader(open(f"{P}/results/pb_cells.csv")):
    if not r["cost_gpuh"] or not r["A"] or float(r["C_target"]) > maxC: continue
    s = float(r["share"]); tr = float(r["train_gpuh"]); gen = float(r["gen_gpuh"])
    rows.append(dict(C=float(r["C_target"]), alpha=(gen + tr * s) / (tr + gen), A=float(r["A"]), cost=float(r["cost_gpuh"])))
Cs = sorted({r["C"] for r in rows}); cols = ["#c6dbef", "#6baed6", "#2171b5", "#08306b"][-len(Cs):]
fig, ax = plt.subplots(figsize=(7.2, 5.6))
for C, col in zip(Cs, cols):
    pts = sorted([r for r in rows if r["C"] == C], key=lambda r: r["alpha"]); lo = min(r["cost"] for r in pts); hi = max(r["cost"] for r in pts)
    ax.scatter([r["alpha"] for r in pts], [r["A"] for r in pts], s=62, color=col, edgecolor="black", linewidth=.7, zorder=3, label=f"C = {C:g}  (measured {lo:.0f}–{hi:.0f} GPU-h, {len(pts)} cells)")
ax.set_xlabel(r"$\alpha$: measured cost share of rollouts"); ax.set_ylabel("A: SPEED-Bench acceptance length"); ax.set_xlim(-0.04, 1.04)
ax.spines[["top", "right"]].set_visible(False); ax.grid(alpha=.25); ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.14), title="target budget C (GPU-h)", title_fontsize=9)
fig.tight_layout(); out = f"{P}/results/figures/AL_vs_alpha_upto{maxC:g}.png"; fig.savefig(out, dpi=170, bbox_inches="tight"); print(out, len(rows), "cells")
