"""Runs the Datakit waves unattended (copy of queue_runner_nemotron.py for the datakit source; state in dk_queue_state.json). The job cap counts ALL of our training jobs (any source): submits the cells of waves 2 and 3 in groups of three when few of our jobs are active, resumes cells whose job hit the time limit,
and submits SPEED-Bench evaluations (up to 5 cells per job, one evaluation job at a time) for finished cells. Alerts (failed jobs) go to logs/queue_alerts.txt; everything is logged to logs/queue_runner.log.
    python3 tools/queue_runner.py            (leave running; run from the matched_scaling folder on a login node)
"""
import datetime as dt, json, os, re, subprocess, sys, time
from pathlib import Path
HERE = Path(__file__).resolve().parents[1]; ROOT = Path("/scratch/09749/atutej/marin_speculator"); RUNS = ROOT / "runs/scaling/matched_scaling"; CELLS = RUNS / "cells"
LOG = HERE / "logs/dk_queue_runner.log"; ALERTS = HERE / "logs/dk_queue_alerts.txt"; STATE = CELLS / "dk_queue_state.json"; SRC = "datakit"
MAX_ACTIVE, GROUP, GROUP_GAP_MIN, MAX_RESUMES, EVAL_BATCH, EVAL_MIN = 10, 2, 30, 3, 5, 3      # at most 7 of our training jobs at once (the level that stayed healthy)
def log(m): LOG.parent.mkdir(exist_ok=True); open(LOG, "a").write(f"{dt.datetime.now():%m-%d %H:%M:%S} {m}\n")
def sh(c): return subprocess.run(c, shell=True, capture_output=True, text=True).stdout
def cell_names(f): return [Path(l.strip()).name for l in open(CELLS / f) if l.strip()]
W0, W1, W2, W3 = [cell_names(f"dk_wave{i}.txt") if (CELLS / f"dk_wave{i}.txt").exists() else [] for i in range(4)]; ALL = W0 + W1 + W2 + W3        # W0 = the C=6 cells
state = json.loads(STATE.read_text()) if STATE.exists() else {"submitted": {}, "resumes": {}, "last_submit": 0, "eval_jobs": [], "evaluated": [], "alerted": []}
def save(): STATE.write_text(json.dumps(state, indent=1))
def done(c):
    cj = CELLS / c / "cell.json"
    return cj.exists() and (CELLS / c / "work/checkpoints" / json.loads(cj.read_text())["final_checkpoint"] / "model.safetensors").exists()
def active_jobs():
    a = {}
    for l in sh("squeue -u $USER -h -o '%i|%j|%T'").strip().splitlines():
        i, n, s = l.split("|")
        a[n] = (i, s)
    return a
def starting_up():
    """Cells of ours started in the last 100 minutes that have not logged a training step yet: while there are any, nothing new is submitted (start-ups were failing)."""
    out = []
    for l in sh("squeue -u $USER -h -o '%i|%j|%T|%M'").strip().splitlines():
        i, n, st_, el = l.split("|")
        if not n.startswith(f"train-{SRC}_sg") or st_ != "RUNNING": continue
        parts = [int(x) for x in re.split("[:-]", el)]; mins = (parts[-3] * 60 + parts[-2]) if len(parts) >= 3 else parts[-2]
        if len(parts) == 4: mins += parts[0] * 1440
        if mins > 100: continue
        logs = sorted(Path("/scratch/09749/atutej/marin_speculator/logs/slurm").glob(f"{n}-{i}.out"))
        if not logs or "global_step=" not in logs[0].read_text(errors="ignore"): out.append(n)
    return out
def requeue_stuck(limit_min=75):
    """Cancel and requeue our own jobs that have run limit_min minutes without a single training step (hung start-ups); the cell goes back to pending."""
    for l in sh("squeue -u $USER -h -o '%i|%j|%T|%M'").strip().splitlines():
        i, n, st_, el = l.split("|")
        if not n.startswith(f"train-{SRC}_sg") or st_ != "RUNNING": continue
        parts = [int(x) for x in re.split("[:-]", el)]; mins = (parts[-3] * 60 + parts[-2]) if len(parts) >= 3 else parts[-2]
        if len(parts) == 4: mins += parts[0] * 1440
        if mins < limit_min: continue
        logs = sorted(Path("/scratch/09749/atutej/marin_speculator/logs/slurm").glob(f"{n}-{i}.out"))
        if logs and "global_step=" in logs[0].read_text(errors="ignore"): continue
        c = n[len("train-"):]; sh(f"scancel {i}"); state["submitted"][c] = []; state["last_submit"] = 0
        open(ALERTS, "a").write(f"{dt.datetime.now():%m-%d %H:%M} {c}: job {i} ran {mins} min without a step; cancelled and requeued\n"); log(f"REQUEUE {c}: job {i} no step after {mins} min, cancelled")
def last_state(c):
    best = None
    for l in sh("sacct -u $USER -S 2026-12-18 -X -n -P -o JobID,JobName,State").strip().splitlines():
        i, n, s = l.split("|")
        if n == f"train-{c}" and (best is None or int(i) > int(best[0])): best = (i, s.split()[0])
    return best
def submit(c):
    out = sh(f"bash {HERE}/tools/submit_cell.sh {CELLS / c} 2>&1 | tail -1")
    m = re.search(r"train (\d+)", out)
    if m: state["submitted"].setdefault(c, []).append(int(m.group(1))); log(f"submitted {c} -> job {m.group(1)}")
    else: log(f"SUBMIT FAILED for {c}: {out.strip()}")
    return bool(m)
log(f"queue runner started; cells {len(ALL)} (waves 1-3)")
while True:
    act = active_jobs(); trains = {n for n in act if n.startswith("train-")}; own = {n for n in act if n.startswith(f"train-{SRC}_sg")}
    # 1. resume cells cut by the time limit; alert on other failures
    for c in ALL:
        if done(c) or f"train-{c}" in act or c not in state["submitted"] or not state["submitted"][c]: continue
        ls = last_state(c)
        if not ls: continue
        if ls[1] == "TIMEOUT" and state["resumes"].get(c, 0) < MAX_RESUMES:
            state["resumes"][c] = state["resumes"].get(c, 0) + 1; log(f"{c}: job {ls[0]} TIMEOUT, resuming (resume {state['resumes'][c]})"); submit(c)
        elif ls[1] in ("FAILED", "NODE_FAIL", "OUT_OF_MEMORY") and c not in state["alerted"]:
            state["alerted"].append(c); open(ALERTS, "a").write(f"{dt.datetime.now():%m-%d %H:%M} {c}: job {ls[0]} {ls[1]}\n"); log(f"ALERT {c}: {ls[1]}")
    requeue_stuck()
    # 2. next group of cells when few jobs are active and the last group is 30+ minutes old
    pending = [c for c in ALL if not state["submitted"].get(c)]
    slots = MAX_ACTIVE - len(trains)
    blocked = starting_up()
    if blocked and pending: log(f"holding {len(pending)} cells: still waiting for a first training step from {[b.replace(f'train-{SRC}_','') for b in blocked]}")
    if pending and slots > 0 and not blocked and time.time() - state["last_submit"] >= GROUP_GAP_MIN * 60:
        for c in pending[:min(GROUP, slots)]: submit(c)
        state["last_submit"] = time.time()
    # 3. evaluations: one job at a time, up to EVAL_BATCH finished unevaluated cells; the remainder once everything has trained
    ev_active = [j for j in state["eval_jobs"] if sh(f"squeue -j {j} -h -o %T").strip()]
    unevaluated = [c for c in ALL if done(c) and c not in state["evaluated"]]
    all_trained = all(done(c) for c in ALL)
    if not ev_active and unevaluated and (len(unevaluated) >= EVAL_MIN or all_trained):
        batch = unevaluated[:EVAL_BATCH]; name = f"ev_dk_{len(state['eval_jobs']) + 1:02d}"
        out = sh(f"cd {HERE} && bash tools/eval_cells.sh {name} {' '.join(batch)} 2>&1 | grep 'submitted job'")
        m = re.search(r"job (\d+)", out)
        if m: state["eval_jobs"].append(int(m.group(1))); state["evaluated"] += batch; log(f"eval {name} job {m.group(1)}: {batch}")
        else: log(f"EVAL SUBMIT FAILED {name}: {out.strip()}")
    save()
    n_done = sum(done(c) for c in ALL)
    if all_trained and not ev_active and all(c in state["evaluated"] for c in ALL) and not [j for j in state["eval_jobs"] if sh(f"squeue -j {j} -h -o %T").strip()]:
        log("all Datakit cells trained and submitted for evaluation; waiting for the last evaluation job is done; exiting"); break
    if not own and not ev_active and not pending and not unevaluated and not all_trained: log("nothing active and cells unfinished: stopping for a look"); break
    log(f"status: trained {n_done}/{len(ALL)}, active train jobs {len(trains)}, pending-to-submit {len(pending)}, eval jobs active {len(ev_active)}")
    time.sleep(300)
