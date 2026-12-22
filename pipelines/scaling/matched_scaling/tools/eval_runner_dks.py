"""Staggered SPEED-Bench evaluation of the 9 new datakit_small cells: one evaluation job at a time, up to 5 finished cells per job.
Also resumes a cell whose training job hit its time limit (resubmits it with tools/submit_cell.sh, which continues from the last checkpoint; at most 3 resumes per cell); other failures are logged as ALERT.
Records each cell's Overall acceptance length A in logs/dks_eval_als.txt as reports appear. Exits when all 9 are evaluated.
    python3 tools/eval_runner_dks.py      (run from the matched_scaling folder on a login node; already-submitted batches listed in SUBMITTED)
"""
import csv, datetime as dt, json, re, subprocess, time
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]; RUNS = Path("/scratch/09749/atutej/marin_speculator/runs/scaling/matched_scaling"); CELLS = RUNS / "cells"; EV = RUNS / "eval/speedbench"
LOG = HERE / "logs/dks_eval_runner.log"; ALS = HERE / "logs/dks_eval_als.txt"
ALL = [l.strip() for l in open(CELLS / "dks_wave1.txt") if l.strip()]
ALL = [Path(c).name for c in ALL]
SUBMITTED = {149374: ["datakit_small_sg0_C48_s0", "datakit_small_sg0.05_C48_s0", "datakit_small_sg0.1_C48_s0"]}   # ev_dks_01
def log(m): LOG.parent.mkdir(exist_ok=True); open(LOG, "a").write(f"{dt.datetime.now():%m-%d %H:%M:%S} {m}\n")
def sh(c): return subprocess.run(c, shell=True, capture_output=True, text=True).stdout
def done(c):
    cj = json.loads((CELLS / c / "cell.json").read_text())
    return (CELLS / c / "work/checkpoints" / cj["final_checkpoint"] / "model.safetensors").exists()
def report(c):
    r = sorted(EV.glob(f"ev_dks_*/{c}/speed_bench_report.csv"))
    if not r: return None
    row = list(csv.DictReader(open(r[0])))[0]
    return float(row["Overall"])
MAX_RESUMES = 3; resumes = {}; alerted = set()
def last_train(c):
    best = None
    for l in sh("sacct -u $USER -S 2026-12-21 -X -n -P -o JobID,JobName,State").strip().splitlines():
        i, n, st = l.split("|")
        if n == f"train-{c}" and (best is None or int(i) > int(best[0])): best = (i, st.split()[0])
    return best
def check_training():
    queued = set(sh("squeue -u $USER -h -o %j").split())
    for c in ALL:
        if done(c) or f"train-{c}" in queued: continue
        lt = last_train(c)
        if not lt: continue
        if lt[1] == "TIMEOUT" and resumes.get(c, 0) < MAX_RESUMES:
            out = sh(f"bash {HERE}/tools/submit_cell.sh {CELLS / c} 2>&1 | tail -1"); m = re.search(r"train (\d+)", out)
            if m: resumes[c] = resumes.get(c, 0) + 1; log(f"RESUME {c}: job {lt[0]} TIMEOUT -> job {m.group(1)} (resume {resumes[c]})")
            else: log(f"ALERT resume submit failed for {c}: {out.strip()}")
        elif lt[1] not in ("RUNNING", "PENDING", "COMPLETED", "TIMEOUT") and c not in alerted:
            alerted.add(c); log(f"ALERT {c}: training job {lt[0]} {lt[1]}")
jobs = dict(SUBMITTED); evaluated = [c for b in SUBMITTED.values() for c in b]; noted = set(); nb = len(SUBMITTED)
log(f"eval runner started; {len(ALL)} cells, already submitted {evaluated}")
while True:
    check_training()
    for c in ALL:
        if c in noted: continue
        a = report(c)
        if a is not None:
            noted.add(c); open(ALS, "a").write(f"{dt.datetime.now():%m-%d %H:%M} {c} A={a:.3f}\n"); log(f"A {c} = {a:.3f}")
    active = [j for j in jobs if sh(f"squeue -j {j} -h -o %T").strip()]
    for j in list(jobs):
        if j not in active:
            missing = [c for c in jobs[j] if c not in noted]
            if missing: log(f"ALERT job {j} ended with no report for {missing}")
            jobs.pop(j)
    ready = [c for c in ALL if c not in evaluated and done(c)]
    all_trained = all(done(c) for c in ALL)
    if not active and ready and (len(ready) >= 2 or all_trained):
        batch = ready[:5]; nb += 1; name = f"ev_dks_{nb:02d}"
        out = sh(f"cd {HERE} && bash tools/eval_cells.sh {name} {' '.join(batch)} 2>&1 | grep 'submitted job'")
        m = re.search(r"submitted job (\d+)", out)
        if m: jobs[int(m.group(1))] = batch; evaluated += batch; log(f"eval {name} job {m.group(1)}: {batch}")
        else: log(f"SUBMIT FAILED {name}: {out.strip()}"); break
    if len(noted) == len(ALL): log("all 9 cells evaluated; exiting"); break
    if not active and not jobs and all_trained and all(c in evaluated for c in ALL) and len(noted) < len(ALL):
        log(f"stopping: evaluations ended but missing A for {[c for c in ALL if c not in noted]}"); break
    time.sleep(300)
