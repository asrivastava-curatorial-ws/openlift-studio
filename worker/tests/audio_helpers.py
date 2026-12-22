"""Running audio adapters against the stand-ins in tests/fake_audio."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from conftest import ADAPTERS

FAKE = Path(__file__).resolve().parent / "fake_audio"


def run(tmp: Path, adapter: str, params: dict, inputs: dict | None = None, models: dict | None = None,
        outputs: dict | None = None, env: dict | None = None, ok=True, name="job", extra: dict | None = None,
        python: str | None = None, pythonpath: str | None = None):
    job = tmp / name
    step = job / "steps" / adapter
    step.mkdir(parents=True, exist_ok=True)
    log = tmp / f"{name}.{adapter}.calls.jsonl"
    spec = {"job_id": name, "step_id": adapter, "job_dir": str(job), "step_dir": str(step), "inputs": inputs or {},
            "params": params, "outputs": outputs or {}, "models": models or {}, "paths": {"models": str(tmp / "models")},
            **(extra or {})}
    (step / "spec.json").write_text(json.dumps(spec))
    pp = pythonpath if pythonpath is not None else str(FAKE)
    r = subprocess.run([python or sys.executable, "-u", str(ADAPTERS / f"{adapter}.py"), str(step / "spec.json")],
                       capture_output=True, text=True, timeout=600, cwd=str(step),
                       env={**os.environ, "PYTHONPATH": pp, "FAKE_AUDIO_LOG": str(log), **(env or {})})
    events = [json.loads(line[5:]) for line in r.stdout.splitlines() if line.startswith("@@OL ")]
    if ok:
        assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    else:
        assert r.returncode != 0, r.stdout[-2000:]
    calls = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    return events, calls


def outputs(events):
    return {e["key"]: e["value"] for e in events if e["type"] == "output"}


def errors(events):
    return " ".join(e.get("message", "") for e in events if e["type"] == "error")


def warnings(events):
    return " ".join(e.get("message", "") for e in events if e["type"] == "warning")


def calls_of(calls, name):
    return [c for c in calls if c["call"] == name]


def progress_monotonic(events) -> bool:
    fr = [e["fraction"] for e in events if e["type"] == "progress"]
    return all(b >= a - 1e-9 for a, b in zip(fr, fr[1:]))
