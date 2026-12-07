#!/usr/bin/env python
"""Generate-only run of Marin eval-policy chat evaluations, through upstream's own code, measuring speculative-decoding acceptance length.

Nothing about a request is reimplemented here. Upstream's planning functions (experiments/evaluation/curated.py, marin/evaluation/dataset_evaluator.py)
turn an evaluation selection of the policy's mini (experiments/evaluation/configs/mini_2026_11_30/chat.yaml) into the corpus roots and the
EvaluationRunConfig, and upstream's `python -m experiments.evaluation.task_driver --local` runs it against an OpenAI-compatible endpoint (our vLLM
server). The ONLY difference from an upstream run: the judge endpoint is a local stub, so judged benchmarks produce meaningless scores, which are ignored.
The acceptance length comes from the server's /metrics counters before and after each evaluation (1 + accepted / drafts, as run_eval.py defines it).

Run it through run_policy_eval.sh, which builds the evaluation venv and the pinned Marin checkout (MARIN_REPO) and sets MARIN_PREFIX; by hand:

  prepare   build each evaluation's corpus locally (network; once; no GPU)
    python run_policy_generate.py prepare --evals simpleqa-verified,...  [--eval-config chat.yaml]
  run       against a running server (the sbatch wrapper starts one per drafter)
    python run_policy_generate.py run --endpoint http://127.0.0.1:8000/v1 --out DIR --evals ... --items mini|full

--evals all    every evaluation of the config except pdbthink (data not reachable): the mini's other 16 chat evaluations; or a comma-separated list of names. Independent of --items.
--items mini   the mini's selection as published: its fixed source rows, trials and reply caps.
--items full   the same evaluations without the mini's item subset (source_rows), trial override and reply cap: every item of the corpus, the benchmark's own
               trial count and reply budget. The full policy's own selection document is not in the repository, so this is the mini README's description of
               the full policy ("the full policy's protocols and judges", every item, replies to the window), not a file of the policy.
"""
import argparse
import contextlib
import http.server
import json
import os
import re
import subprocess
import sys
import threading
import time
import types
import urllib.request
from pathlib import Path

MARIN_REPO = Path(os.environ["MARIN_REPO"])   # the pinned Marin checkout (run_policy_eval.sh clones it)
os.chdir(MARIN_REPO)
sys.path.insert(0, str(MARIN_REPO))
DEFAULT_EVAL_CONFIG = MARIN_REPO / "experiments/evaluation/configs/mini_2026_11_30/chat.yaml"
DEFAULT_MODEL_CONFIG = Path(__file__).parent / "configs" / "dr-doom.yaml"


# Evaluations `--evals all` leaves out, with the reason; naming one explicitly still asks for it.
SKIP_IN_ALL = {"pdbthink": "its data is on Marin's storage mirror (mirror://evaluation/datasets/Open-Athena/pdbthink/...), which is not reachable from here"}


def load_selections(eval_config: Path, names: list[str], items: str, image_build: str = "policy"):
    from experiments.evaluation.curated import load_evaluations

    by_name = {s.name: s for s in load_evaluations(eval_config)}
    if names == ["all"]:
        for skipped, why in SKIP_IN_ALL.items():
            if skipped in by_name:
                print(f"--evals all skips {skipped}: {why}", flush=True)
        names = [n for n in by_name if n not in SKIP_IN_ALL]
    missing = [n for n in names if n not in by_name]
    if missing:
        raise SystemExit(f"not in {eval_config.name}: {missing}; available: {sorted(by_name)}")
    out = {}
    for name in names:
        sel = by_name[name]
        if items == "full":
            run = sel.run.model_copy(update={"source_rows": (), "max_tokens": None})
            sel = sel.model_copy(update={"run": run, "trials": None})
        if image_build == "snapshot" and sel.run.task_machine is not None:
            # The policy asks Daytona for declarative image builds, which an account must be permitted to use (TaskImageBuild's own docstring); snapshot is
            # upstream's other value for the same setting. Nothing about the tasks, agent or limits changes.
            from evalrecords.records import TaskImageBuild

            tm = sel.run.task_machine.model_copy(update={"image_build": TaskImageBuild.SNAPSHOT})
            sel = sel.model_copy(update={"run": sel.run.model_copy(update={"task_machine": tm})})
        out[name] = sel
    return out


def corpus_specs(selection, runtime, model_format):
    from experiments.evaluation.curated import corpus_steps, resolve_selection

    protocol = resolve_selection(selection, model_format)
    return protocol, [step.lower() for step in corpus_steps(protocol, runtime)]


def cmd_prepare(args) -> None:
    from fray.current_client import set_current_client
    from fray.local_backend import LocalClient
    from marin.execution.step_runner import StepRunner
    from evalrecords.records import PromptFormat
    from experiments.post_training.task_curation.campaign import CampaignRuntime
    from zephyr.context import ZephyrContext

    runtime = CampaignRuntime()
    specs = []
    for sel in load_selections(Path(args.eval_config), args.evals.split(","), args.items, args.image_build).values():  # `all` expands inside
        _, s = corpus_specs(sel, runtime, PromptFormat.CHAT)
        specs += s
    client = LocalClient()
    try:
        with contextlib.ExitStack() as stack:
            stack.enter_context(set_current_client(client))
            ctx = stack.enter_context(ZephyrContext(client=client, max_workers=2, chunk_storage_prefix=str(Path(os.environ["MARIN_PREFIX"]).parent / "chunks")))
            stack.enter_context(runtime.activate(ctx))
            StepRunner().run(specs, max_concurrent=1)
    finally:
        client.shutdown()
    print("prepared:", sorted({s.output_path for s in specs}))


# ---------------------------------------------------------------- stub judge
class _StubJudge(http.server.BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        body = json.dumps({"id": "stub", "object": "chat.completion", "created": 0, "model": "stub",
                           "choices": [{"index": 0, "message": {"role": "assistant", "content": "A"}, "finish_reason": "stop"}],
                           "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}}).encode()
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body))); self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):  # silence
        pass


def start_stub_judge() -> tuple[http.server.ThreadingHTTPServer, str]:
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _StubJudge)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}/v1"


# ---------------------------------------------------------------- spec-decode counters
def scrape(endpoint: str) -> dict:
    root = endpoint.rsplit("/v1", 1)[0]
    text = urllib.request.urlopen(f"{root}/metrics", timeout=60).read().decode()
    sums = {"drafts": 0.0, "accepted": 0.0, "pos": {}}
    for line in text.splitlines():
        if line.startswith("#"):
            continue
        m = re.match(r"vllm:spec_decode_num_drafts_total(\{[^}]*\})?\s+([0-9.eE+-]+)", line)
        if m: sums["drafts"] += float(m.group(2)); continue
        m = re.match(r"vllm:spec_decode_num_accepted_tokens_total(\{[^}]*\})?\s+([0-9.eE+-]+)", line)
        if m: sums["accepted"] += float(m.group(2)); continue
        m = re.match(r'vllm:spec_decode_num_accepted_tokens_per_pos_total\{[^}]*position="(\d+)"[^}]*\}\s+([0-9.eE+-]+)', line)
        if m: sums["pos"][m.group(1)] = sums["pos"].get(m.group(1), 0.0) + float(m.group(2))
    return sums


def al_between(before: dict, after: dict) -> dict:
    d = after["drafts"] - before["drafts"]; a = after["accepted"] - before["accepted"]
    pos = {k: (after["pos"].get(k, 0) - before["pos"].get(k, 0)) / d if d else None for k in sorted(after["pos"], key=int)}
    return {"drafts": d, "accepted_tokens": a, "acceptance_length": (1 + a / d) if d else None, "acceptance_per_position": pos}


# ---------------------------------------------------------------- run
def cmd_run(args) -> None:
    from evalrecords.records import PromptFormat
    from experiments.evaluation.curated import pinned_model, settings_for
    from experiments.evaluation.launch import DEFAULT_RUN_SEED
    from experiments.post_training.task_curation.campaign import CampaignRuntime
    from marin.evaluation.dataset_evaluator import runtime_config
    from marin.evaluation.harbor.runner import canonical_served_name
    from marin.evaluation.model_config import load_model_config
    from marin.evaluation.task_worker import execution_config, machine_backends
    from shellbox.machine import Backend

    model = pinned_model(load_model_config(Path(args.model_config)))
    served = canonical_served_name(model.name)
    model_format = PromptFormat.CHAT if model.apply_chat_template else PromptFormat.COMPLETION
    selections = load_selections(Path(args.eval_config), args.evals.split(","), args.items, args.image_build)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    stub, stub_url = start_stub_judge()
    shim = types.SimpleNamespace(model=types.SimpleNamespace(endpoint=types.SimpleNamespace(base_url=args.endpoint, api_key="local-endpoint", model=served)))
    summary = []
    for name, sel in selections.items():
        edir = out / name; edir.mkdir(exist_ok=True)
        protocol, specs = corpus_specs(sel, CampaignRuntime(), model_format)
        roots = [s.output_path for s in specs]
        missing = [r for r in roots if not (Path(r) / ".executor_status").exists() and not Path(r).exists()]
        if missing:
            raise SystemExit(f"{name}: corpus not prepared ({missing}); run `prepare` first")
        # Seed default 0, concurrency, judge identity, source rows: upstream's settings_for, with the launch's defaults (no explicit seed, GPU default seed).
        settings = settings_for(sel, protocol, model, args.limit, None, DEFAULT_RUN_SEED, None, None)
        config = runtime_config(model, settings, shim)
        (edir / "config.json").write_text(config.model_dump_json(indent=1))
        results = edir / "results"
        if results.exists() and not args.resume:
            raise SystemExit(f"{results} exists: results are never overwritten (--resume continues a cut-off run: upstream skips the attempts that already finished)")
        cmd = [sys.executable, "-m", "experiments.evaluation.task_driver", "--local", "--output", str(results), "--config", str(edir / "config.json"),
               "--endpoint", args.endpoint, "--api-key-env", "OPENAI_API_KEY"]
        # Upstream gives a run a judge connection exactly when the evaluation declares a judge (run_evaluation rejects any other combination). The connection is
        # the local stub, so nothing is scored. A stub verdict does not parse, so the grading of every item fails the same way on every pass: one pass is enough
        # (more would only wait and re-grade the saved replies, which changes nothing about generation).
        if config.judge is not None:
            cmd += ["--judge-endpoint", stub_url, "--judge-api-key-env", "VERIFYIT_JUDGE_API_KEY", "--max-attempts", "1"]
        for r in roots:
            cmd += ["--dataset", r]
        env = {**os.environ, "OPENAI_API_KEY": "local-endpoint", "VERIFYIT_JUDGE_API_KEY": "stub-judge-ignored"}
        if Backend.DAYTONA in machine_backends(execution_config(config)):  # agent task machines: the driver reads the key from the named variable, as upstream does
            if not os.environ.get("DAYTONA_API_KEY"):
                raise SystemExit(f"{name}: agent task machines run on Daytona; export DAYTONA_API_KEY")
            env["DAYTONA_EVAL_API_KEY"] = os.environ["DAYTONA_API_KEY"]
        print(f"[{name}] items={args.items} source_rows={len(settings.source_rows)} max_tokens={config.max_tokens} context={config.model.context_window} "
              f"seed={settings.seed} concurrency={settings.concurrency} trials_override={sel.trials}", flush=True)
        before = scrape(args.endpoint); t0 = time.time()
        with open(edir / "driver.log", "w") as log:
            rc = subprocess.run(cmd, env=env, cwd=MARIN_REPO, stdout=log, stderr=subprocess.STDOUT).returncode
        if rc != 0:  # for a judged evaluation rc 1 is expected (the stub's verdicts do not parse); anything else is shown
            tail = (edir / "driver.log").read_text().splitlines()[-6:]
            print(f"[{name}] driver exited {rc}; last lines of {edir / 'driver.log'}:\n  " + "\n  ".join(l[:220] for l in tail), flush=True)
        after = scrape(args.endpoint)
        rec = {"eval": name, "items": args.items, "returncode": rc, "judged_with_stub": config.judge is not None, "resumed": bool(args.resume), "seconds": round(time.time() - t0, 1), "source_rows": len(settings.source_rows),
               "max_tokens": config.max_tokens, "context_window": config.model.context_window, "seed": settings.seed, **al_between(before, after)}
        (edir / "summary.json").write_text(json.dumps(rec, indent=1)); summary.append(rec)
        print(f"[{name}] rc={rc} acceptance_length={rec['acceptance_length']} drafts={rec['drafts']:.0f} in {rec['seconds']}s", flush=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=1)); stub.shutdown()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for n in ("prepare", "run"):
        p = sub.add_parser(n)
        p.add_argument("--evals", required=True, help="comma-separated names from the evaluation config (chat.yaml), or `all` for every evaluation in it except those in SKIP_IN_ALL (pdbthink); --items (mini|full) is separate")
        p.add_argument("--eval-config", default=str(DEFAULT_EVAL_CONFIG))
        p.add_argument("--items", choices=("mini", "full"), default="mini")
        p.add_argument("--image-build", choices=("policy", "snapshot"), default="policy", help="Daytona image build of agent task machines: the policy's own (declarative; the account must permit it) or snapshot")
        if n == "run":
            p.add_argument("--endpoint", required=True); p.add_argument("--out", required=True)
            p.add_argument("--limit", type=int, default=None, help="upstream's own smoke knob: run only the first N items of each evaluation")
            p.add_argument("--model-config", default=str(DEFAULT_MODEL_CONFIG))
            p.add_argument("--resume", action="store_true", help="continue an existing results folder (same config); the acceptance length then covers only the new generation")
    args = ap.parse_args()
    {"prepare": cmd_prepare, "run": cmd_run}[args.cmd](args)
