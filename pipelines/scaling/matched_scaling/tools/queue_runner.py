"""Steps 6-7, unattended: train and evaluate a list of runs, a few at a time.

    python3 tools/queue_runner.py <name> <run list> [<run list> ...]      (on a LOGIN node; leave it running)
    python3 tools/queue_runner.py c192 CELLS/pb_wave4.txt CELLS/nem_wave4.txt CELLS/dks_wave2.txt
    add --dry-run to print what it would submit now and exit
    --max-active N   our training jobs at once (default 10);  --eval-jobs N   SPEED-Bench jobs at once (default 1)

Every 5 minutes it
  1. resumes a run whose training job hit its time limit (at most 3 times per run), and logs any
     other failure as an ALERT;
  2. cancels and resubmits a job that has run STUCK_MIN (120) minutes without logging a training step;
  3. submits up to GROUP more runs (longest first) when fewer than MAX_ACTIVE of our training
     jobs are queued or running, the last group is GROUP_GAP_MIN old, and fewer than MAX_STARTING training jobs of ours (any runner) are
     still starting up (no training step yet);
  4. keeps up to --eval-jobs SPEED-Bench jobs running, each over up to EVAL_BATCH finished runs.
It stops when every run is trained and evaluated. State: CELLS/<name>_queue_state.json;
log: logs/<name>_queue_runner.log (ALERT lines need a look).
"""

import datetime as dt
import json
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import CELLS, EVAL, PIPELINE, SLURM_LOGS  # noqa: E402

MAX_ACTIVE = 10        # our training jobs queued or running at once (all sources)
GROUP = 3              # runs submitted together
GROUP_GAP_MIN = 30     # minutes between groups
MAX_RESUMES = 3        # time-limit resumes per run
STUCK_MIN = 120        # a job with no training step after this long is resubmitted (start-up took up to ~70 min on a busy cluster)
STARTUP_MIN = 100      # a job younger than this without a training step counts as starting up
MAX_STARTING = 6       # training jobs of ours (any runner) starting up at once; more made start-ups fail
EVAL_BATCH, EVAL_MIN = 5, 3   # runs per SPEED-Bench job; wait for this many unless training is over
POLL_S = 300


def sh(cmd: str) -> str:
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout


def minutes(elapsed: str) -> int:
    """squeue elapsed time ([d-]hh:mm:ss or mm:ss) in minutes."""
    days = int(elapsed.split("-")[0]) if "-" in elapsed else 0
    parts = [int(x) for x in elapsed.split("-")[-1].split(":")]
    parts = [0] * (3 - len(parts)) + parts
    return days * 1440 + parts[0] * 60 + parts[1]


class Runner:
    def __init__(self, name: str, runs: list, dry_run: bool, max_active: int = MAX_ACTIVE, eval_jobs: int = 1):
        self.name, self.runs, self.dry = name, runs, dry_run
        self.max_active, self.eval_jobs = max_active, eval_jobs
        self.log_file = PIPELINE / "logs" / f"{name}_queue_runner.log"
        self.state_file = CELLS / f"{name}_queue_state.json"
        default = {"submitted": {}, "resumes": {}, "last_group": 0, "eval_jobs": [], "evaluated": [], "alerted": []}
        self.state = json.loads(self.state_file.read_text()) if self.state_file.exists() else default
        # longest first: the time limit of each run
        self.runs.sort(key=lambda r: -json.loads((CELLS / r / "cell.json").read_text())["time_limit_hours"])

    # ------------------------------------------------------------ helpers
    def log(self, msg: str):
        line = f"{dt.datetime.now():%m-%d %H:%M:%S} {msg}"
        if self.dry:
            print(line)
            return
        self.log_file.parent.mkdir(exist_ok=True)
        with open(self.log_file, "a") as f:
            f.write(line + "\n")

    def save(self):
        if not self.dry:
            self.state_file.write_text(json.dumps(self.state, indent=1))

    def trained(self, run: str) -> bool:
        info = json.loads((CELLS / run / "cell.json").read_text())
        return (CELLS / run / "work/checkpoints" / info["final_checkpoint"] / "model.safetensors").exists()

    def our_jobs(self):
        """name -> (job id, state, elapsed) of our queued or running jobs."""
        jobs = {}
        for line in sh("squeue -u $USER -h -o '%i|%j|%T|%M'").strip().splitlines():
            job_id, job_name, job_state, elapsed = line.split("|")
            jobs[job_name] = (job_id, job_state, elapsed)
        return jobs

    def has_step(self, job_name: str, job_id: str) -> bool:
        log = SLURM_LOGS / f"{job_name}-{job_id}.out"
        return log.exists() and "global_step=" in log.read_text(errors="ignore")

    def last_train_state(self, run: str):
        best = None
        for line in sh("sacct -u $USER -S 2026-12-01 -X -n -P -o JobID,JobName,State").strip().splitlines():
            job_id, job_name, job_state = line.split("|")
            if job_name == f"train-{run}" and (best is None or int(job_id) > int(best[0])):
                best = (job_id, job_state.split()[0])
        return best

    def submit(self, run: str) -> bool:
        if self.dry:
            self.log(f"would submit {run}")
            return True
        out = sh(f"bash {PIPELINE}/tools/submit_cell.sh {CELLS / run} 2>&1 | tail -1")
        m = re.search(r"train (\d+)", out)
        if m:
            self.state["submitted"].setdefault(run, []).append(int(m.group(1)))
            self.log(f"submitted {run} -> job {m.group(1)}")
        else:
            self.log(f"ALERT submit failed for {run}: {out.strip()}")
        return bool(m)

    # ------------------------------------------------------------ the four duties
    def resume_or_alert(self, jobs):
        for run in self.runs:
            if self.trained(run) or f"train-{run}" in jobs or not self.state["submitted"].get(run):
                continue
            last = self.last_train_state(run)
            if last is None:
                continue
            if last[1] == "TIMEOUT" and self.state["resumes"].get(run, 0) < MAX_RESUMES:
                self.state["resumes"][run] = self.state["resumes"].get(run, 0) + 1
                self.log(f"{run}: job {last[0]} hit its time limit; resume {self.state['resumes'][run]}")
                self.submit(run)
            elif last[1] not in ("RUNNING", "PENDING", "COMPLETED", "TIMEOUT") and run not in self.state["alerted"]:
                self.state["alerted"].append(run)
                self.log(f"ALERT {run}: job {last[0]} {last[1]}")

    def resubmit_stuck(self, jobs):
        for job_name, (job_id, job_state, elapsed) in jobs.items():
            run = job_name[len("train-"):]
            if run not in self.runs or job_state != "RUNNING" or minutes(elapsed) < STUCK_MIN:
                continue
            if self.has_step(job_name, job_id):
                continue
            self.log(f"ALERT {run}: job {job_id} ran {minutes(elapsed)} min without a step; cancelled and resubmitted")
            if not self.dry:
                sh(f"scancel {job_id}")
            self.submit(run)

    def submit_group(self, jobs):
        pending = [r for r in self.runs if not self.state["submitted"].get(r) and not self.trained(r)]
        if not pending:
            return
        training_jobs = [n for n in jobs if n.startswith("train-")]
        # any training job of ours (from any runner) still starting up holds the next group: many jobs loading the
        # 67B target at once made start-ups fail (cross-node timeouts) far more often
        starting = [n for n, (i, st, el) in jobs.items()
                    if n.startswith("train-") and st == "RUNNING" and minutes(el) <= STARTUP_MIN and not self.has_step(n, i)]
        waiting_on_gap = time.time() - self.state["last_group"] < GROUP_GAP_MIN * 60
        slots = self.max_active - len(training_jobs)
        room = MAX_STARTING - len(starting)
        if slots <= 0 or waiting_on_gap or room <= 0:
            if room <= 0:
                self.log(f"holding {len(pending)} runs: {len(starting)} jobs still starting up")
            return
        for run in pending[: min(GROUP, slots, room)]:
            self.submit(run)
        self.state["last_group"] = time.time()

    def evaluate(self, jobs):
        active = [j for j in self.state["eval_jobs"] if sh(f"squeue -j {j} -h -o %T").strip()]
        ready = [r for r in self.runs if self.trained(r) and r not in self.state["evaluated"]]
        all_trained = all(self.trained(r) for r in self.runs)
        if len(active) >= self.eval_jobs or not ready or (len(ready) < EVAL_MIN and not all_trained):
            return
        batch = ready[:EVAL_BATCH]
        batch_name = f"ev_{self.name}_{len(self.state['eval_jobs']) + 1:02d}"
        if self.dry:
            self.log(f"would evaluate {batch} as {batch_name}")
            return
        out = sh(f"cd {PIPELINE} && bash tools/eval_cells.sh {batch_name} {' '.join(batch)} 2>&1 | grep 'submitted job'")
        m = re.search(r"submitted job (\d+)", out)
        if m:
            self.state["eval_jobs"].append(int(m.group(1)))
            self.state["evaluated"] += batch
            self.log(f"eval {batch_name} job {m.group(1)}: {batch}")
        else:
            self.log(f"ALERT eval submit failed for {batch_name}: {out.strip()}")

    def done(self) -> bool:
        evaluated_all = all(r in self.state["evaluated"] for r in self.runs)
        evals_running = any(sh(f"squeue -j {j} -h -o %T").strip() for j in self.state["eval_jobs"])
        reports = all(list(EVAL.glob(f"ev_{self.name}_*/{r}/speed_bench_report.csv")) for r in self.runs)
        return evaluated_all and not evals_running and reports

    def loop(self):
        self.log(f"queue runner {self.name} started: {len(self.runs)} runs")
        while True:
            jobs = self.our_jobs()
            self.resume_or_alert(jobs)
            self.resubmit_stuck(jobs)
            self.submit_group(jobs)
            self.evaluate(jobs)
            self.save()
            if self.dry:
                return
            if self.done():
                self.log("every run is trained and evaluated; exiting")
                return
            trained = sum(self.trained(r) for r in self.runs)
            ours = sum(1 for n in jobs if n[len("train-"):] in self.runs)
            self.log(f"status: trained {trained}/{len(self.runs)}, our training jobs {ours}, evaluated {len(self.state['evaluated'])}")
            time.sleep(POLL_S)


def main():
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("name")
    ap.add_argument("run_lists", nargs="+")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--max-active", type=int, default=MAX_ACTIVE)
    ap.add_argument("--eval-jobs", type=int, default=1)
    args = ap.parse_args()
    runs = []
    for run_list in args.run_lists:
        runs += [Path(line.strip()).name for line in open(run_list) if line.strip()]
    Runner(args.name, runs, args.dry_run, args.max_active, args.eval_jobs).loop()


if __name__ == "__main__":
    main()
