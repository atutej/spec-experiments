"""Regen experiment, generation: submit the jobs that write new rollout samples, a few at a time.

    python3 tools/launch_regen_samples.py perfectblend_r10 nemotron_v2_r10 datakit_r10 [--dry-run]
    (on a LOGIN node; leave it running)

For each source and each new sample j listed in results/regen_<source>.json, one job of
matched_regen/launch.sh regenerates exactly the prompts in DATA/<source>/regen_rows/sample_<j>.npy
with seed j (the paired dataset's rollouts are sample 1, seed 1) and pairs them at the end:
runs/matched_regen/<parent>_r10_s<j>/paired. Nodes per job: enough to finish in about 2 hours.

Staggered: GROUP jobs at a time, largest first; the next group goes in once every node of the
previous group has its vLLM server up (or that job has ended), or after WAIT_MAX_MIN minutes.
Log: logs/regen_samples_launch.log.
"""

import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import DATA, INPUTS, PIPELINE, RESULTS  # noqa: E402

LAUNCH = PIPELINE.parent / "matched_regen" / "launch.sh"
REGEN_LOGS = PIPELINE.parent / "matched_regen" / "logs"
GROUP = 4
WAIT_MAX_MIN = 45
TARGET_HOURS = 2.0
TIME_LIMIT = "04:00:00"


def sh(cmd: str) -> str:
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout


def log(msg: str, dry: bool):
    line = time.strftime("%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    if not dry:
        with open(PIPELINE / "logs" / "regen_samples_launch.log", "a") as f:
            f.write(line + "\n")


def jobs_to_submit(sources):
    jobs = []
    for source in sources:
        info = json.loads((INPUTS / f"{source}.json").read_text())
        parent = info["subset_of"]
        rows_per_node_hour = 4 * info["g_rows_per_gpuh"]
        for sample in json.loads((RESULTS / f"regen_{source}.json").read_text())["new_samples"]:
            j, rows = sample["sample"], sample["rows"]
            nodes = max(1, math.ceil(rows / (TARGET_HOURS * rows_per_node_hour)))
            jobs.append(dict(source=source, parent=parent, sample=j, rows=rows, nodes=nodes, tag=f"r10_s{j}",
                             rows_file=str(DATA / source / "regen_rows" / f"sample_{j}.npy")))
    return sorted(jobs, key=lambda x: -x["rows"] / x["nodes"])


def ready(job_id: str, nodes: int) -> bool:
    """True once every node of the job has its vLLM server up, or the job is no longer queued or running."""
    if not sh(f"squeue -j {job_id} -h -o %T").strip():
        return True
    logs = list(REGEN_LOGS.glob(f"slurm-*-{job_id}.out"))
    return bool(logs) and logs[0].read_text(errors="ignore").count("vLLM ready after") >= nodes


def main():
    dry = "--dry-run" in sys.argv
    sources = [a for a in sys.argv[1:] if a != "--dry-run"]
    jobs = jobs_to_submit(sources)
    log(f"{len(jobs)} generation jobs, {sum(j['nodes'] for j in jobs)} nodes, groups of {GROUP}", dry)
    for start in range(0, len(jobs), GROUP):
        group = []
        for job in jobs[start:start + GROUP]:
            cmd = (f"bash {LAUNCH} --source {job['parent']} --rows {job['rows']} --rows-file {job['rows_file']} "
                   f"--seed {job['sample']} --tag {job['tag']} --nodes {job['nodes']} --partition gpu --time {TIME_LIMIT}")
            if dry:
                log(f"would run: {cmd}", dry)
                continue
            out = sh(cmd + " 2>&1")
            m = re.search(r"Submitted batch job (\d+)", out)
            if not m:
                log(f"ALERT submit failed for {job['parent']} {job['tag']}: {out.strip()}", dry)
                continue
            group.append((m.group(1), job["nodes"]))
            log(f"submitted {job['parent']} {job['tag']}: {job['rows']:,} rows on {job['nodes']} node(s) -> job {m.group(1)}", dry)
        if dry or start + GROUP >= len(jobs):
            continue
        waited = 0
        while not all(ready(i, n) for i, n in group) and waited < WAIT_MAX_MIN:
            time.sleep(60)
            waited += 1
        log(f"group ready after {waited} min" + ("" if waited < WAIT_MAX_MIN else " (time out: moving on)"), dry)
    log("all generation jobs submitted", dry)


if __name__ == "__main__":
    main()
