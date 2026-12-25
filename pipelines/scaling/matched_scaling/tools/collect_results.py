"""Step 8: one results table per source, one row per run.

    python3 tools/collect_results.py perfectblend|nemotron_v2|datakit|datakit_small

Runs: the names listed in CELLS/<prefix>_wave0.txt, _wave1.txt, ... (prefix pb, nem, dk, dks).
For each run:
  from cell.json         share, alpha_planned, C_target (the budget), steps, epochs
  from the training log  measured cost: train_gpuh (all logged step times, 8 GPUs), gen_gpuh
                         (generation price x rollout tokens, paid once), cost_gpuh = their sum,
                         dev_pct = cost vs budget, steady_cost (median step time x steps + gen),
                         step0_s (first step), stall_pct (time in steps over 3 s)
  scheme                grid (main grid) or reuse/regen (regen experiment, *_r10 sources)
  from SPEED-Bench       A = the Overall acceptance length (EVAL/<batch>/<run>/speed_bench_report.csv)
Writes results/<prefix>_cells.csv and prints a summary.
"""

import csv
import glob
import json
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import CELLS, EVAL, RESULTS, SLURM_LOGS  # noqa: E402

PREFIX = {"perfectblend": "pb", "nemotron_v2": "nem", "datakit": "dk", "datakit_small": "dks",
          "perfectblend_r10": "pb10", "nemotron_v2_r10": "nem10", "datakit_r10": "dk10"}   # *_r10: the regen experiment
COLUMNS = ["cell", "share", "alpha_planned", "C_target", "steps", "epochs", "trained", "train_gpuh", "gen_gpuh",
           "cost_gpuh", "dev_pct", "steady_cost", "step0_s", "stall_pct", "A"]
GPUS = 8
STALL_MS = 3000


def gpu_hours(ms: float) -> float:
    return ms / 1000 / 3600 * GPUS


def run_names(prefix: str):
    """Run names from CELLS/<prefix>_wave0.txt, _wave1.txt, ... in wave order."""
    waves = sorted(CELLS.glob(f"{prefix}_wave*.txt"), key=lambda f: int(re.search(r"_wave(\d+)\.txt$", f.name).group(1)))
    names = []
    for wave in waves:
        names += [Path(line.strip()).name for line in open(wave) if line.strip()]
    return names


def acceptance_lengths(source: str):
    """Run name -> Overall acceptance length, from every SPEED-Bench report of the source."""
    A = {}
    for report in glob.glob(str(EVAL / f"*/{source}_sg*/speed_bench_report.csv")):
        rows = list(csv.reader(open(report)))
        if len(rows) >= 2:
            A[report.split("/")[-2]] = float(rows[1][-1])
    return A


def step_times_ms(name: str):
    """All logged step times of a run; a resumed run has several logs, in job order."""
    logs = sorted(glob.glob(str(SLURM_LOGS / f"train-{name}-*.out")), key=lambda f: int(re.search(r"-(\d+)\.out$", f).group(1)))
    times = []
    for log in logs:
        times += [float(x) for x in re.findall(r"profile/step_ms=([0-9.e+]+)", open(log, errors="ignore").read())]
    return times


def main():
    source = sys.argv[1] if len(sys.argv) > 1 else "perfectblend"
    prefix = PREFIX[source]
    cg = json.loads((RESULTS / f"plan_{source}.json").read_text())["cg"]
    mixes = {m["share"]: m for m in json.loads((RESULTS / f"shares_{source}.json").read_text())["shares"]}
    A = acceptance_lengths(source)

    rows = []
    for name in run_names(prefix):
        run = json.loads((CELLS / name / "cell.json").read_text())
        trained = (CELLS / name / "work/checkpoints" / run["final_checkpoint"] / "model.safetensors").exists()
        row = dict(cell=name, scheme=run.get("scheme", "grid"), share=run["share"], alpha_planned=round(run["alpha_planned"], 3), C_target=run["C"],
                   steps=run["steps"], epochs=round(run["e"], 2), trained=trained)
        times = step_times_ms(name)
        if trained and len(times) >= 0.9 * run["steps"]:
            mix = mixes[run["share"]]
            if run.get("scheme") == "regen":                        # regen experiment: a new rollout for every rollout token trained on
                gen = cg * run["share"] * run["D_tokens"]
            else:                                                   # rollouts generated once
                gen = cg * mix["T_gen"] * min(run["D_tokens"] / mix["M"], 1)
            train = gpu_hours(sum(times)) * run["steps"] / len(times)   # scaled to the planned steps
            row.update(
                train_gpuh=round(train, 2),
                gen_gpuh=round(gen, 2),
                cost_gpuh=round(train + gen, 2),
                dev_pct=round(100 * ((train + gen) / run["C"] - 1)),
                steady_cost=round(gpu_hours(st.median(times[1:]) * run["steps"]) + gen, 2),
                step0_s=round(times[0] / 1000),
                stall_pct=round(100 * sum(t for t in times[1:] if t > STALL_MS) / sum(times[1:])),
                A=A.get(name),
            )
        rows.append(row)

    columns = COLUMNS if all(r["scheme"] == "grid" for r in rows) else COLUMNS[:1] + ["scheme"] + COLUMNS[1:]
    with open(RESULTS / f"{prefix}_cells.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in columns})

    print(f"{'cell':27s} {'C*':>3s} {'epochs':>6s} | {'cost':>6s} {'dev':>5s} {'steady':>6s} {'step0':>5s} {'stall':>5s} | {'A':>5s}")
    for r in rows:
        if r["trained"] and "cost_gpuh" in r:
            print(f"{r['cell'].replace(f'{source}_', ''):27s} {r['C_target']:3.0f} {r['epochs']:6.2f} | {r['cost_gpuh']:6.1f} "
                  f"{r['dev_pct']:+4d}% {r['steady_cost']:6.1f} {r['step0_s']:5d} {r['stall_pct']:4d}% | {r['A'] if r['A'] else '':>5}")
    print(f"\ntrained {sum(1 for r in rows if r['trained'])}/{len(rows)}; evaluated {sum(1 for r in rows if r.get('A'))}")


if __name__ == "__main__":
    main()
