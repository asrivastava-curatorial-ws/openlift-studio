"""Run an adapter of the llm environment with the scripted stand-in for llama.cpp (fake_llm)."""
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
ADAPTERS = HERE.parents[1] / "adapters"


def gguf(path: Path, arch: str = "gemma4", layers: int = 48) -> Path:
    """A file with a real GGUF header (architecture and layer count) and nothing else."""
    import struct

    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    data = b"GGUF" + struct.pack("<IQQ", 3, 0, 2)
    data += s("general.architecture") + struct.pack("<I", 8) + s(arch)
    data += s(f"{arch}.block_count") + struct.pack("<II", 4, layers)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def run_llm_adapter(tmp_path, adapter, params, replies, *, model="gemma4-12b", vision=False, thinks=False, outputs=None,
                    pythons=None, inputs=None, env=None, timeout=600):
    folder = tmp_path / "models" / model
    gguf(folder / f"{model}-Q4_K_M.gguf")
    if vision:
        (folder / "mmproj-F16.gguf").write_bytes(b"GGUF")
    job = tmp_path / "job"
    step = job / "steps" / adapter
    step.mkdir(parents=True, exist_ok=True)
    spec = {"job_id": "j", "step_id": adapter, "job_dir": str(job), "step_dir": str(step), "inputs": inputs or {},
            "params": params, "outputs": outputs or {}, "models": {model: str(folder)}, "pythons": pythons or {}}
    (step / "spec.json").write_text(json.dumps(spec), encoding="utf-8")
    script = tmp_path / "replies.json"
    script.write_text(json.dumps(replies, ensure_ascii=False), encoding="utf-8")
    e = {**os.environ, "FAKE_LLM": str(script), "PYTHONPATH": str(HERE / "fake_llm"), "PATH": os.environ.get("PATH", ""),
         **({"FAKE_LLM_THINKS": "1"} if thinks else {}), **(env or {})}
    r = subprocess.run([sys.executable, "-u", str(ADAPTERS / f"{adapter}.py"), str(step / "spec.json")],
                       capture_output=True, text=True, env=e, timeout=timeout, cwd=str(step))
    events = [json.loads(line[5:]) for line in r.stdout.splitlines() if line.startswith("@@OL ")]
    log = Path(str(script) + ".log")
    calls = [json.loads(x) for x in log.read_text("utf-8").splitlines()] if log.exists() else []
    return r, events, job, calls


def outputs_of(events):
    return {e["key"]: e["value"] for e in events if e["type"] == "output"}


def metrics_of(events):
    return {e["key"]: e["value"] for e in events if e["type"] == "metric"}


def messages_of(events, kind):
    return [e["message"] for e in events if e["type"] == kind]
