"""Run allowlisted BF16 experiments from the user's Metal-enabled Terminal.

Start once in a normal Mac Terminal. The agent can then enqueue JSON jobs in
results/gpu-worker/jobs without repeatedly asking the user to run commands.
Only this project's pinned benchmark and report scripts can be executed.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
QUEUE = ROOT / "results/gpu-worker"
OUTPUT = ROOT / "results/bf16-diagnostics"
MODES = frozenset((
    "stock", "plain", "fixed2", "fixed4", "fixed8", "adaptive", "conservative", "heuristic",
    "fixed8_shadow", "fixed8_stable", "fixed8_stable_shadow",
    "fixed8_projected", "fixed8_projected_shadow",
    "fixed8_wavefront", "fixed8_wavefront_shadow",
    "fixed8_tiled", "fixed8_tiled_shadow", "reuse_tiled", "reuse_tiled_shadow",
))
REQUIRED = frozenset(("stock", "plain", "fixed8", "fixed8_shadow"))


def validate(job):
    if not isinstance(job, dict) or set(job) != {"name", "modes", "repeats", "max_tokens", "split"}:
        raise ValueError("Job must specify exactly name, modes, repeats, max_tokens, split")
    name, modes = job["name"], job["modes"]
    if not isinstance(name, str) or re.fullmatch(r"[a-z0-9][a-z0-9-]{0,62}", name) is None:
        raise ValueError("Invalid run name")
    if not isinstance(modes, list) or not modes or len(set(modes)) != len(modes) or not REQUIRED <= set(modes) <= MODES:
        raise ValueError("Modes must be unique, allowlisted, and include stock/plain/fixed8/fixed8_shadow")
    if type(job["repeats"]) is not int or not 1 <= job["repeats"] <= 10:
        raise ValueError("Repeats must be between 1 and 10")
    if type(job["max_tokens"]) is not int or not 1 <= job["max_tokens"] <= 512:
        raise ValueError("Max tokens must be between 1 and 512")
    if job["split"] not in ("calibration", "evaluation"):
        raise ValueError("Split must be calibration or evaluation")
    return job


def write_json(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def source_hashes():
    files = sorted((ROOT / "specdecode").glob("*.py")) + [ROOT / "scripts/benchmark.py", ROOT / "scripts/report_shadow.py"]
    return {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in files}


def run_job(job_path):
    name = job_path.stem
    status_path = QUEUE / "status" / f"{name}.json"
    log_path = QUEUE / "logs" / f"{name}.log"
    started = time.time()
    status = {"name": name, "state": "running", "started_unix": started}
    write_json(status_path, status)
    try:
        job = validate(json.loads(job_path.read_text()))
        if job["name"] != name:
            raise ValueError("Job filename must equal its run name")
        output = OUTPUT / name
        if output.exists():
            raise ValueError(f"Output already exists: {output}")
        before = source_hashes()
        env = os.environ.copy()
        env.update(HF_HUB_OFFLINE="1", HF_HOME=str(ROOT / ".cache/huggingface"))
        commands = [
            [sys.executable, "scripts/benchmark.py", "--split", job["split"],
             "--dtype", "native", "--max-tokens", str(job["max_tokens"]),
             "--repeats", str(job["repeats"]), "--modes", *job["modes"],
             "--output", str(output)],
            [sys.executable, "scripts/verify_artifacts.py", str(output)],
            [sys.executable, "scripts/report_shadow.py", str(output)],
        ]
        with log_path.open("w", buffering=1) as log:
            for index, command in enumerate(commands):
                log.write(f"Running {Path(command[1]).name}\n")
                code = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
                if code not in ((0, 2) if index == 0 else (0,)):
                    raise RuntimeError(f"{Path(command[1]).name} exited with {code}; see {log_path}")
        after = source_hashes()
        if before != after:
            raise RuntimeError("Sources changed during GPU run; timings and provenance are invalid")
        audit = json.loads((output / "audit.json").read_text())
        status.update(state="completed", output=str(output), parity_failures=audit["parity_failures"],
                      source_hashes=before)
    except Exception as exc:
        status.update(state="failed", error=str(exc))
    status["finished_unix"] = time.time()
    write_json(status_path, status)
    return status


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true", help="Process existing jobs and exit")
    args = parser.parse_args()
    for folder in (QUEUE / "jobs", QUEUE / "status", QUEUE / "logs"):
        folder.mkdir(parents=True, exist_ok=True)
    check = subprocess.run([sys.executable, "-c", "import mlx.core as mx; print(mx.device_info()['device_name'])"],
                           cwd=ROOT, capture_output=True, text=True)
    if check.returncode:
        parser.error("Metal unavailable in this Terminal: " + check.stderr.strip())
    print(f"GPU ready: {check.stdout.strip()}; watching {QUEUE / 'jobs'}", flush=True)
    while True:
        for job_path in sorted((QUEUE / "jobs").glob("*.json")):
            if (QUEUE / "status" / job_path.name).exists():
                continue
            print(f"Starting {job_path.stem}", flush=True)
            status = run_job(job_path)
            print(f"{job_path.stem}: {status['state']} ({status.get('error', str(status.get('parity_failures')) + ' parity failures')})", flush=True)
        if args.once:
            return
        time.sleep(1)


if __name__ == "__main__":
    main()
