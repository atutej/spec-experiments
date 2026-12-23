"""Step 4: measure the training price per token of each mix, from finished runs.

    python3 tools/measure_ct_shares.py nemotron_v2

For every finished run of the source, from the step times in its training log (first 5% of steps
dropped):
    price = step time x 8 GPUs / 3600 / tokens per step        [GPU-h per token]
  normal  uses the mean step time (stalls included)
  steady  uses the median step time
A mix's value is the median over its runs. The price used to size new runs ("sizing") is the
steady price times one factor for stalls: the median normal/steady ratio over all runs.

Writes results/ct_share_<source>.json (values in GPU-h per billion tokens). make_cell.py reads it.
"""

import json
import re
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import CELLS, RESULTS, SLURM_LOGS  # noqa: E402

SKIP_FRACTION = 0.05     # start-up steps dropped
STALL_MS = 3000          # a step longer than this counts as a stall
GPUS = 8                 # two nodes


def step_times_ms(run: dict):
    """Step times of the run's longest training log that covers at least 95% of its steps, or None."""
    best = None
    for log in SLURM_LOGS.glob(f"train-{run['name']}-*.out"):
        times = [float(x) for x in re.findall(r"profile/step_ms=([0-9.e+]+)", log.read_text(errors="ignore"))]
        if len(times) >= 0.95 * run["steps"] and (best is None or len(times) > len(best)):
            best = times
    return best


def main():
    source = sys.argv[1]
    by_share = {}
    for run_dir in sorted(CELLS.glob(f"{source}_sg*_s0")):
        run = json.loads((run_dir / "cell.json").read_text())
        final = run.get("final_checkpoint")
        if run.get("smoke") or not final or not (run_dir / "work/checkpoints" / final / "model.safetensors").exists():
            continue
        times = step_times_ms(run)
        if times is None:
            continue
        times = times[int(SKIP_FRACTION * len(times)):]
        to_price = GPUS / 3600 / run["tokens_per_step"] * 1e9 / 1000   # step ms -> GPU-h per billion tokens
        by_share.setdefault(run["share"], []).append(dict(
            cell=run["name"],
            C=run["C"],
            ct_mean=st.mean(times) * to_price,
            ct_steady=st.median(times) * to_price,
            stall_share=sum(t > STALL_MS for t in times) / len(times),
        ))

    out = {}
    for share, runs in sorted(by_share.items()):
        out[f"{share:g}"] = dict(
            ct_gpuh_per_btok=st.median(r["ct_mean"] for r in runs),
            ct_steady_gpuh_per_btok=st.median(r["ct_steady"] for r in runs),
            cells=runs,
        )
        v = out[f"{share:g}"]
        print(f"share {share:<5g}: normal ct {v['ct_gpuh_per_btok']:5.1f}  steady {v['ct_steady_gpuh_per_btok']:5.1f} GPU-h/B tokens   "
              f"({len(runs)} cells; stall share " + ", ".join(f"{r['stall_share']:.0%}" for r in runs) + ")")

    stall_factor = st.median(r["ct_mean"] / r["ct_steady"] for v in out.values() for r in v["cells"])
    for v in out.values():
        v["ct_size_gpuh_per_btok"] = v["ct_steady_gpuh_per_btok"] * stall_factor
    print(f"pooled normal/steady factor {stall_factor:.2f}; sizing ct (GPU-h/B tokens): "
          + ", ".join(f"{k}: {v['ct_size_gpuh_per_btok']:.1f}" for k, v in out.items()))

    path = RESULTS / f"ct_share_{source}.json"
    path.write_text(json.dumps(out, indent=1))
    print("wrote", path)


if __name__ == "__main__":
    main()
