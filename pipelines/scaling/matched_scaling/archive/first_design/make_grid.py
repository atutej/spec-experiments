"""Generate the cells of a batch of the grid (make_cell.py for each) and write the list of their folders.

    make_grid.py --budgets 12 24 [--sources datakit perfectblend] [--wave 1] [--seed 0] [--tag batch1] [--force]      run with the speculators env's Python

Cells come from grid.json (grid.py); --budgets / --seed / --wave pick a subset. Writes RUNS/cells/<tag>.txt, one cell folder per line (for submit_grid.sh).
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paths  # noqa: E402
from grid import cells  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--sources", nargs="+", default=["datakit", "perfectblend"])
    ap.add_argument("--budgets", nargs="+", type=float, required=True)
    ap.add_argument("--wave", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="batch")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--parallel", type=int, default=4)
    a = ap.parse_args()
    wanted = [(al, C, s) for w, al, C, s in cells() if w == a.wave and C in a.budgets and s == a.seed]
    from concurrent.futures import ThreadPoolExecutor

    def stats(job):                                       # the step statistics of each mix, once (a few minutes each), several mixes at a time
        src, al = job
        r = subprocess.run([sys.executable, "-I", str(Path(__file__).with_name("make_cell.py")), "--source", src, "--alpha", str(al), "--C", str(a.budgets[0]), "--stats-only"], capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f"stats failed for {src} alpha={al}:\n{r.stdout}\n{r.stderr}")
        print(f"stats {src} alpha={al}: {r.stdout.strip()[-120:]}", flush=True)

    with ThreadPoolExecutor(a.parallel) as pool:
        list(pool.map(stats, sorted({(src, al) for src in a.sources for al, _, _ in wanted})))
    folders = []
    for src in a.sources:
        for al, C, s in wanted:
            cmd = [sys.executable, "-I", str(Path(__file__).with_name("make_cell.py")), "--source", src, "--alpha", str(al), "--C", str(C), "--seed", str(s)] + (["--force"] if a.force else [])
            out = subprocess.run(cmd, capture_output=True, text=True)
            if out.returncode:
                raise SystemExit(f"make_cell failed for {src} alpha={al} C={C}:\n{out.stdout}\n{out.stderr}")
            info = json.loads(out.stdout.strip().splitlines()[-1])
            folders.append(str(paths.CELLS / info["name"]))
            print(f"{info['name']:34s} steps {info['steps']:>6,} (epochs {info['epochs']}, e={info['e']:.2f}) train {info['train_gpu_hours_planned']:6.1f} GPU-h, limit {info['time_limit_hours']} h")
    paths.CELLS.mkdir(parents=True, exist_ok=True)
    (paths.CELLS / f"{a.tag}.txt").write_text("\n".join(folders) + "\n")
    print(f"{len(folders)} cells -> {paths.CELLS / (a.tag + '.txt')}")


if __name__ == "__main__":
    main()
