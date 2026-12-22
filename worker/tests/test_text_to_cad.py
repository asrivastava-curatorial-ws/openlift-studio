"""Text → CAD (2.0): pipeline, the safe CAD checker and the write → build → fix loop.

The loop runs the real adapter with a stand-in ``llama_cpp`` that replays scripted replies, and builds
with a real CAD environment when OPENLIFT_PREVIEW_ENVS points at installed environments (cad).
With OPENLIFT_LLM_PYTHON set to an environment that has llama-cpp-python, a tiny random GGUF model
(tests/llm/make_tiny_gguf.py) is also loaded through the real llama.cpp.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from openlift_worker.jobs import StepError
from openlift_worker.pipelines import CATALOG

from conftest import ADAPTERS

ENVS = os.environ.get("OPENLIFT_PREVIEW_ENVS", "")
CAD_PY = Path(ENVS) / "cad" / "bin" / "python" if ENVS else None
LLM_PY = os.environ.get("OPENLIFT_LLM_PYTHON", "")
needs_cad = pytest.mark.skipif(not (CAD_PY and CAD_PY.exists()), reason="set OPENLIFT_PREVIEW_ENVS (needs the cad env)")

GOOD = """import cadquery as cq

length = 120.0
width = 80.0
thickness = 6.0
hole_d = 6.5
inset = 10.0

result = (
    cq.Workplane("XY").box(length, width, thickness)
    .faces(">Z").workplane()
    .rect(length - 2 * inset, width - 2 * inset, forConstruction=True).vertices()
    .hole(hole_d)
    .faces(">Z").workplane().hole(40.0)
    .translate((0, 0, thickness / 2))
)"""
BROKEN = GOOD.replace('.faces(">Z").workplane().hole(40.0)', '.edges("|Z").fillet(50.0)')
# what Qwen2.5-Coder 7B wrote in the 2.2.2 smoke test: an argument .workplane() does not have
WRONG_ARG = GOOD.replace('.faces(">Z").workplane()\n', '.faces(">Z").workplane(centered=True)\n', 1)
# what Qwen2.5-Coder 7B wrote four times in the 2.2.1 smoke test: a chamfer with no edges selected
NO_EDGES = GOOD.replace("    .translate((0, 0, thickness / 2))",
                        '    .faces(">Z").workplane().chamfer(2.0)\n    .translate((0, 0, thickness / 2))')


def test_pipeline_shape():
    p = CATALOG["text_to_cad"]
    assert p.workspace == "cad" and p.inputs == [] and p.task
    params = p.resolve_params({"prompt": "A plate 100 x 50 x 5 mm", "model": "qwen25-coder-14b"})
    steps = p.build({}, params)
    assert [(s.backend, s.adapter, s.models) for s in steps] == [("llm", "text_to_cad", ["qwen25-coder-14b"])]
    assert steps[0].params["model_layers"] == 48
    assert p.requirements({}, params) == [("llm", ["qwen25-coder-14b"]), ("cad", [])]
    with pytest.raises(StepError):
        p.validate({}, p.resolve_params({"prompt": "  "}))
    assert p.job_title({}, params).startswith("Text → CAD part · A plate")


FAKE_LLAMA = '''
import json, os
_replies = json.load(open(os.environ["FAKE_LLM_REPLIES"]))
_seen = []
def llama_supports_gpu_offload():
    return False
__version__ = "fake"
class Llama:
    def __init__(self, model_path, n_ctx, n_gpu_layers, seed, verbose):
        assert model_path.endswith(".gguf") and n_gpu_layers == 0
    def create_chat_completion(self, messages, **kw):
        assert kw.get("stream") is True
        _seen.append(messages)
        json.dump([[m["role"] for m in x] for x in _seen], open(os.environ["FAKE_LLM_SEEN"], "w"))
        json.dump([x[-1]["content"] for x in _seen], open(os.environ["FAKE_LLM_SEEN"] + ".last", "w"))
        text = _replies[min(len(_seen) - 1, len(_replies) - 1)]
        for i in range(0, len(text), 7):
            yield {"choices": [{"delta": {"content": text[i:i + 7]}}]}
'''


def run_adapter(tmp_path, replies, attempts=3, python=sys.executable, extra_env=None, model_file=None):
    fake = tmp_path / "fake"
    fake.mkdir(exist_ok=True)
    (fake / "llama_cpp.py").write_text(textwrap.dedent(FAKE_LLAMA))
    model_dir = tmp_path / "model"
    model_dir.mkdir(exist_ok=True)
    gguf = model_file or (model_dir / "qwen2.5-coder-7b-instruct-q4_k_m.gguf")
    if model_file is None:
        gguf.write_bytes(b"GGUF")
    job = tmp_path / "job"
    step = job / "steps" / "write"
    step.mkdir(parents=True, exist_ok=True)
    spec = {"job_id": "j", "step_id": "write", "job_dir": str(job), "step_dir": str(step), "inputs": {},
            "params": {"prompt": "A mounting plate 120 x 80 x 6 mm with four 6.5 mm holes 10 mm in from the corners "
                                 "and a 40 mm centre hole.", "model": "qwen25-coder-7b", "attempts": attempts,
                       "temperature": 0.2, "seed": 1, "build_timeout": 60, "model_layers": 28, "max_tokens": 64},
            "outputs": {}, "models": {"qwen25-coder-7b": str(gguf.parent)}, "pythons": {"cad": str(CAD_PY)}}
    sp = step / "spec.json"
    sp.write_text(json.dumps(spec))
    (tmp_path / "replies.json").write_text(json.dumps(replies))
    env = {**os.environ, "FAKE_LLM_REPLIES": str(tmp_path / "replies.json"), "FAKE_LLM_SEEN": str(tmp_path / "seen.json"),
           "PYTHONPATH": str(fake) if model_file is None else "", **(extra_env or {})}
    r = subprocess.run([python, "-u", str(ADAPTERS / "text_to_cad.py"), str(sp)], capture_output=True, text=True,
                       env=env, timeout=900, cwd=str(step))
    events = [json.loads(line[5:]) for line in r.stdout.splitlines() if line.startswith("@@OL ")]
    return r, events, job


@needs_cad
def test_fixes_a_failing_program_then_exports(tmp_path):
    reply1 = f"Here you go:\n```python\n{BROKEN}\n```"
    reply2 = f"```python\n{GOOD}\n```"
    r, events, job = run_adapter(tmp_path, [reply1, reply2])
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    arts = {e["kind"]: e["path"] for e in events if e["type"] == "artifact"}
    assert set(arts) >= {"cad", "code", "mesh", "file"}
    step = Path(arts["cad"])
    assert step.name == "part.step" and step.read_text().startswith("ISO-10303-21")
    code = Path(arts["code"]).read_text()
    assert "# Request: A mounting plate" in code and "show_object(result)" in code and "hole(40.0)" in code
    metrics = {e["key"]: e["value"] for e in events if e["type"] == "metric"}
    assert metrics["attempts"] == 2 and metrics["size_mm"] == "120 × 80 × 6"
    history = json.loads((job / "steps" / "write" / "attempts.json").read_text())
    assert history[0]["ok"] is False and history[0]["stage"] in ("run", "shape") and history[1]["ok"] is True
    seen = json.loads((tmp_path / "seen.json").read_text())
    # the fix request carries: system, 4 worked examples, the request, the failed program and the error
    assert seen[1] == ["system"] + ["user", "assistant"] * 4 + ["user", "assistant", "user"]
    last = json.loads((tmp_path / "seen.json.last").read_text())
    assert "Hint: OpenCascade could not build a fillet" in last[1]       # fillet larger than the plate allows


@needs_cad
def test_chamfer_without_edges_gets_a_hint_then_the_part_is_built_without_it(tmp_path):
    reply = f"```python\n{NO_EDGES}\n```"
    r, events, job = run_adapter(tmp_path, [reply], attempts=2)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    last = json.loads((tmp_path / "seen.json.last").read_text())
    assert "Chamfer requires that edges be selected" in last[1]
    assert 'Hint: `.chamfer()` changes only the edges selected just before it' in last[1]
    assert '.edges("|Z").chamfer' in last[1]
    warn = " ".join(e["message"] for e in events if e["type"] == "warning")
    assert "built without 1 chamfer, which the model could not get right" in warn and "14B" in warn
    metrics = {e["key"]: e["value"] for e in events if e["type"] == "metric"}
    assert metrics["left_out"] == "1 chamfer" and metrics["size_mm"] == "120 × 80 × 6"
    arts = {e["kind"]: e["path"] for e in events if e["type"] == "artifact"}
    code = Path(arts["code"]).read_text().splitlines()
    note = next(ln for ln in code if ln.startswith("#   line "))
    n = int(note.split()[2].rstrip(":"))
    assert ".chamfer(2.0)" in code[n - 1] and "ValueError: Chamfer requires that edges be selected" in note
    assert Path(arts["cad"]).read_text().startswith("ISO-10303-21")
    history = json.loads((job / "steps" / "write" / "attempts.json").read_text())
    assert [h["ok"] for h in history] == [False, False, True] and history[-1]["skipped"][0]["op"] == "chamfer"


@needs_cad
def test_gives_up_with_a_useful_message(tmp_path):
    r, events, _ = run_adapter(tmp_path, ["I cannot help with that."], attempts=2)
    assert r.returncode != 0
    err = [e["message"] for e in events if e["type"] == "error"][-1]
    assert "2 attempt(s)" in err and "no Python code block" in err and "14B" in err
    assert any(e["type"] == "artifact" and e["path"].endswith("attempts.json") for e in events)


@pytest.mark.skipif(not (LLM_PY and CAD_PY and CAD_PY.exists()), reason="set OPENLIFT_LLM_PYTHON and OPENLIFT_PREVIEW_ENVS")
def test_real_llama_cpp_loads_and_generates(tmp_path):
    """A tiny random-weight Qwen2 model: replies are gibberish, but loading, the chat template,
    streaming and the failure path run through the real llama.cpp."""
    model = tmp_path / "tiny" / "tiny-qwen2.gguf"
    model.parent.mkdir()
    subprocess.run([LLM_PY, str(Path(__file__).parent / "llm" / "make_tiny_gguf.py"), str(model)], check=True, timeout=600)
    r, events, _ = run_adapter(tmp_path, [], attempts=1, python=LLM_PY, model_file=model)
    msgs = [e.get("message") or "" for e in events]
    assert any("Loading tiny-qwen2.gguf on the CPU" in m for m in msgs), r.stdout[-3000:] + r.stderr[-3000:]
    assert any("Writing the program (attempt 1/1" in m for m in msgs)
    assert r.returncode != 0 and "1 attempt(s)" in [e["message"] for e in events if e["type"] == "error"][-1]


@needs_cad
def test_checker_lenient_mode_leaves_out_only_the_edges_it_cannot_build(tmp_path):
    prog = tmp_path / "part.py"
    prog.write_text(textwrap.dedent("""\
        import cadquery as cq

        result = (
            cq.Workplane("XY").box(40, 30, 4, centered=(True, True, False))
            .edges("|Z").fillet(3)
            .edges(">Z").fillet(6)
            .faces(">Z").workplane().hole(10)
        )
        """))
    checker = ADAPTERS / "cad_check.py"
    strict = json.loads(subprocess.run([str(CAD_PY), "-I", str(checker), str(prog), str(tmp_path / "a"), "60"],
                                       capture_output=True, text=True).stdout.strip().splitlines()[-1])
    assert not strict["ok"] and strict["line"] == 6 and "command not done" in strict["error"]
    lenient = json.loads(subprocess.run([str(CAD_PY), "-I", str(checker), str(prog), str(tmp_path / "b"), "60",
                                         "--lenient"], capture_output=True, text=True).stdout.strip().splitlines()[-1])
    assert lenient["ok"] and lenient["size_mm"] == [40.0, 30.0, 4.0]
    assert [(s["op"], s["line"]) for s in lenient["skipped"]] == [("fillet", 6)]   # the 3 mm corner fillets stay
    assert lenient["faces"] > 6 + 4                                                  # rounded corners and the hole


@needs_cad
def test_unknown_argument_gets_the_real_signature_then_is_dropped(tmp_path):
    assert "workplane(centered=True)" in WRONG_ARG
    r, events, job = run_adapter(tmp_path, [f"```python\n{WRONG_ARG}\n```"], attempts=2)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    last = json.loads((tmp_path / "seen.json.last").read_text())
    assert "unexpected keyword argument 'centered'" in last[1]
    assert "workplane() takes (offset=0.0, invert=False, centerOption='ProjectedOrigin', origin=None)" in last[1]
    assert "Hint: `centered=` is not an argument of that method" in last[1]
    assert ".workplane(centered=True)" in last[1].split("Building that program failed at line")[1].splitlines()[1]
    warn = " ".join(e["message"] for e in events if e["type"] == "warning")
    assert "built without the centered= argument of workplane()" in warn
    metrics = {e["key"]: e["value"] for e in events if e["type"] == "metric"}
    assert metrics["left_out"] == "the centered= argument of workplane()" and metrics["size_mm"] == "120 × 80 × 6"
    arts = {e["kind"]: e["path"] for e in events if e["type"] == "artifact"}
    code = Path(arts["code"]).read_text().splitlines()
    note = next(ln for ln in code if ln.startswith("#   line "))
    n = int(note.split()[2].rstrip(":"))
    assert "workplane(centered=True)" in code[n - 1] and "argument dropped" in note
