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
import textwrap
from pathlib import Path

import pytest

from openlift_worker.jobs import StepError
from openlift_worker.pipelines import CATALOG

from conftest import ADAPTERS
from llm_helpers import messages_of, metrics_of, outputs_of, run_llm_adapter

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
    assert p.workspace == "cad" and [(i.id, i.required, i.multiple) for i in p.inputs] == [("references", False, True)] and p.task
    params = p.resolve_params({"prompt": "A plate 100 x 50 x 5 mm", "model": "qwen25-coder-14b"})
    steps = p.build({}, params)
    assert [(s.backend, s.adapter, s.models) for s in steps] == [("llm", "text_to_cad", ["qwen25-coder-14b"])]
    assert p.requirements({}, params) == [("llm", ["qwen25-coder-14b"]), ("cad", [])]
    # automatic: any language model will do, the best for code first; the enhancer is one more step
    auto = p.resolve_params({"prompt": "A plate 100 x 50 x 5 mm", "enhance": True})
    steps = p.build({}, auto)
    assert [s.adapter for s in steps] == ["enhance_prompt", "text_to_cad"]
    assert steps[1].models[0].split("|")[:2] == ["qwen36-35b", "gemma4-12b"]
    assert steps[0].params == {"enhance_kind": "cad", "llm_model": "auto"}
    with pytest.raises(StepError):
        p.validate({}, p.resolve_params({"prompt": "  "}))
    assert p.job_title({}, params).startswith("Text → CAD part · A plate")


PLATE = "A mounting plate 120 x 80 x 6 mm with four 6.5 mm holes 10 mm in from the corners and a 40 mm centre hole."
SPEC = {"overall_mm": [120, 80, 6], "holes": [{"diameter_mm": 6.5, "count": 4, "through": True},
        {"diameter_mm": 40, "count": 1, "through": True}], "round_outsides_mm": [], "hollow": False}


def run_adapter(tmp_path, replies, attempts=3, spec=SPEC, look=None, prompt=PLATE, outputs=None, **params):
    return run_llm_adapter(tmp_path, "text_to_cad",
                           {"prompt": prompt, "model": "auto", "attempts": attempts, "seed": 1, "build_timeout": 60, **params},
                           {"text": replies, "json": [spec], "look": look or [""]}, vision=look is not None,
                           pythons={"cad": str(CAD_PY)}, outputs=outputs)


def asked(calls):
    """What the program-writing requests said last."""
    return [c["messages"][-1]["content"] for c in calls if c["kind"] == "text"]


@needs_cad
def test_fixes_a_failing_program_then_exports(tmp_path):
    reply1 = f"Here you go:\n```python\n{BROKEN}\n```"
    reply2 = f"```python\n{GOOD}\n```"
    r, events, job, calls = run_adapter(tmp_path, [reply1, reply2])
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    arts = {e["kind"]: e["path"] for e in events if e["type"] == "artifact"}
    assert set(arts) >= {"cad", "code", "mesh", "file"}
    step = Path(arts["cad"])
    assert step.name == "part.step" and step.read_text().startswith("ISO-10303-21")
    code = Path(arts["code"]).read_text()
    assert "# Request: A mounting plate" in code and "show_object(result)" in code and "hole(40.0)" in code
    metrics = {e["key"]: e["value"] for e in events if e["type"] == "metric"}
    assert metrics["attempts"] == 2 and metrics["size_mm"] == "120 × 80 × 6"
    history = json.loads((job / "steps" / "text_to_cad" / "attempts.json").read_text())
    assert history[0]["ok"] is False and history[0]["stage"] in ("run", "shape") and history[1]["ok"] is True
    assert metrics["match"] == "100%" and metrics["holes"] == "4 × Ø6.5, 1 × Ø40"
    # the fix request carries: system, 8 worked examples, the request, the failed program and the error
    second = [c for c in calls if c["kind"] == "text"][1]
    assert [m["role"] for m in second["messages"]] == ["system"] + ["user", "assistant"] * 8 + ["user", "assistant", "user"]
    last = asked(calls)
    assert "Hint: OpenCascade could not build a fillet" in last[1]       # fillet larger than the plate allows


@needs_cad
def test_chamfer_without_edges_gets_a_hint_then_the_part_is_built_without_it(tmp_path):
    reply = f"```python\n{NO_EDGES}\n```"
    r, events, job, calls = run_adapter(tmp_path, [reply], attempts=2)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    last = asked(calls)
    assert "Chamfer requires that edges be selected" in last[1]
    assert 'Hint: `.chamfer()` changes only the edges selected just before it' in last[1]
    assert '.edges("|Z").chamfer' in last[1]
    warn = " ".join(e["message"] for e in events if e["type"] == "warning")
    assert "built without 1 chamfer, which the model could not get right" in warn and "Qwen3.6 35B" in warn
    metrics = {e["key"]: e["value"] for e in events if e["type"] == "metric"}
    assert metrics["left_out"] == "1 chamfer" and metrics["size_mm"] == "120 × 80 × 6"
    arts = {e["kind"]: e["path"] for e in events if e["type"] == "artifact"}
    code = Path(arts["code"]).read_text().splitlines()
    note = next(ln for ln in code if ln.startswith("#   line "))
    n = int(note.split()[2].rstrip(":"))
    assert ".chamfer(2.0)" in code[n - 1] and "ValueError: Chamfer requires that edges be selected" in note
    assert Path(arts["cad"]).read_text().startswith("ISO-10303-21")
    history = json.loads((job / "steps" / "text_to_cad" / "attempts.json").read_text())
    assert [h["ok"] for h in history] == [False, False, True] and history[-1]["skipped"][0]["op"] == "chamfer"


@needs_cad
def test_gives_up_with_a_useful_message(tmp_path):
    r, events, _, _ = run_adapter(tmp_path, ["I cannot help with that."], attempts=2)
    assert r.returncode != 0
    err = [e["message"] for e in events if e["type"] == "error"][-1]
    assert "2 attempt(s)" in err and "no Python code block" in err and "Qwen3.6 35B" in err
    assert any(e["type"] == "artifact" and e["path"].endswith("attempts.json") for e in events)


@needs_cad
def test_a_part_that_builds_but_differs_goes_back_and_the_best_is_kept(tmp_path):
    radius_mixup = GOOD.replace("hole_d = 6.5", "hole_d = 13.0")          # hole() was given twice the diameter
    worse = GOOD.replace("length = 120.0", "length = 100.0").replace(".hole(40.0)", ".hole(20.0)")
    r, events, job, calls = run_adapter(tmp_path, [f"```python\n{radius_mixup}\n```", f"```python\n{worse}\n```"], attempts=2)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    fix = asked(calls)[1]
    assert "does not match the description" in fix and "4 hole(s) of 6.5 mm diameter are described; the part has none" in fix
    assert "There are 13 mm holes instead: `.hole()` takes the diameter" in fix
    history = json.loads((job / "steps" / "text_to_cad" / "attempts.json").read_text())
    assert history[0]["match"] > history[1]["match"] and all(h["ok"] for h in history)
    code = Path(next(e["path"] for e in events if e["type"] == "artifact" and e["kind"] == "code")).read_text()
    assert "hole_d = 13.0" in code and metrics_of(events)["size_mm"] == "120 × 80 × 6"      # attempt 1, not the last
    assert "Check the part, it may differ from the description" in " ".join(messages_of(events, "warning"))


@needs_cad
def test_models_that_see_look_at_the_part(tmp_path):
    wrong = {"what_it_shows": "a plate with five holes", "matches": False, "wrong_or_missing": ["The corners should be rounded."]}
    fine = {"what_it_shows": "a rounded plate", "matches": True, "wrong_or_missing": []}
    rounded = GOOD.replace('.faces(">Z").workplane()\n    .rect', '.edges("|Z").fillet(5.0)\n    .faces(">Z").workplane()\n    .rect')
    r, events, job, calls = run_adapter(tmp_path, [f"```python\n{GOOD}\n```", f"```python\n{rounded}\n```"], look=[wrong, fine])
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert "The corners should be rounded." in asked(calls)[1]
    looks = [c for c in calls if c["kind"] == "look"]
    assert len(looks) == 2 and "120 × 80 × 6 mm" in looks[0]["messages"][-1]["content"][0]["text"]
    code = Path(next(e["path"] for e in events if e["type"] == "artifact" and e["kind"] == "code")).read_text()
    assert "fillet(5.0)" in code and not messages_of(events, "warning")
    assert any(e["type"] == "artifact" and e["path"].endswith("views.png") for e in events)


@needs_cad
def test_the_users_own_numbers_count_even_after_the_enhancer(tmp_path):
    lost = GOOD.replace("inset = 10.0", "inset = 14.0")
    r, events, _, calls = run_adapter(tmp_path, [f"```python\n{lost}\n```", f"```python\n{GOOD}\n```"], spec=SPEC,
                                      prompt="Mounting plate.\nOverall size: 120 x 80 x 6", outputs={"enhanced": {"request": PLATE}})
    assert r.returncode == 0
    assert "These dimensions from the description are not used: 10 mm" in asked(calls)[1]


@needs_cad
def test_thinking_is_used_and_left_out_of_the_program(tmp_path):
    """On the GPU. On the CPU a few thousand tokens of thinking would take an hour."""
    for name, env, thinks in (("gpu", {"FAKE_LLM_GPU": "1", "PATH": "/nonexistent"}, True), ("cpu", {}, False)):
        (tmp_path / name).mkdir()
        r, events, _, calls = run_llm_adapter(
            tmp_path / name, "text_to_cad", {"prompt": PLATE, "attempts": 1, "seed": 1, "build_timeout": 60},
            {"text": [f"<think>Let me use ```python\nx\n``` first</think>\n```python\n{GOOD}\n```"], "json": [SPEC]},
            thinks=True, vision=True, pythons={"cad": str(CAD_PY)}, env=env)
        assert r.returncode == 0, r.stdout[-1500:]
        assert [c["think"] for c in calls if c["kind"] == "text"] == [thinks]
        assert [c["think"] for c in calls if c["kind"] == "json"] == [False]


@needs_cad
def test_stops_when_time_is_up_and_keeps_the_best_part(tmp_path):
    wrong = GOOD.replace("hole_d = 6.5", "hole_d = 13.0")
    r, events, job, _ = run_adapter(tmp_path, [f"```python\n{wrong}\n```"], attempts=6, max_minutes=0)
    history = json.loads((job / "steps" / "text_to_cad" / "attempts.json").read_text())
    assert r.returncode == 0 and len(history) == 1 and history[0]["ok"]          # of six allowed attempts


@pytest.mark.skipif(not LLM_PY, reason="set OPENLIFT_LLM_PYTHON")
def test_real_llama_cpp(tmp_path):
    """A tiny random-weight model through the real llama.cpp: loading, the GGUF header reader, the chat template, a
    schema-constrained reply that is complete and valid whatever the weights say, and no crash on any of our schemas."""
    model = tmp_path / "tiny" / "tiny-qwen2.gguf"
    model.parent.mkdir()
    subprocess.run([LLM_PY, str(Path(__file__).parent / "llm" / "make_tiny_gguf.py"), str(model)], check=True, timeout=600)
    code = f"""
import sys, json; sys.path.insert(0, {str(ADAPTERS)!r})
import _llm, _cadspec, _songwriting, enhance_prompt, text_to_cad
llm = _llm.LocalLLM({{"models": {{"m": {str(model.parent)!r}}}}}, context=1024)
assert _llm.gguf_info(llm.file) == {{"arch": "qwen2", "layers": 2}}
d = llm.chat_json([{{"role": "user", "content": "a plate"}}], _cadspec.SPEC_SCHEMA, max_tokens=500, temperature=0.0)
assert set(d) == set(_cadspec.SPEC_SCHEMA["required"]) and len(d["overall_mm"]) == 3
for schema in (_cadspec.BRIEF_SCHEMA, _songwriting.SCHEMA, _songwriting.STYLE_SCHEMA, enhance_prompt.PROMPT_SCHEMA, text_to_cad.LOOK_SCHEMA):
    llm.chat([{{"role": "user", "content": "x"}}], schema=schema, max_tokens=8)
print("ALL-SCHEMAS-OK")
"""
    r = subprocess.run([LLM_PY, "-c", code], capture_output=True, text=True, timeout=600)
    assert "ALL-SCHEMAS-OK" in r.stdout, r.stdout[-800:] + r.stderr[-800:]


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
    r, events, job, calls = run_adapter(tmp_path, [f"```python\n{WRONG_ARG}\n```"], attempts=2)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    last = asked(calls)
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


def pictures(tmp_path, n=2):
    import struct
    import zlib
    raw = b"".join(b"\x00" + bytes([200, 120, 40]) * 8 for _ in range(8))
    png = (b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + struct.pack(">IIBBBBB", 8, 8, 8, 2, 0, 0, 0)
           + struct.pack(">I", zlib.crc32(b"IHDR" + struct.pack(">IIBBBBB", 8, 8, 8, 2, 0, 0, 0)))
           + struct.pack(">I", len(zlib.compress(raw))) + b"IDAT" + zlib.compress(raw)
           + struct.pack(">I", zlib.crc32(b"IDAT" + zlib.compress(raw))) + struct.pack(">I", 0) + b"IEND"
           + struct.pack(">I", zlib.crc32(b"IEND")))
    out = []
    for k in range(n):
        f = tmp_path / f"ref{k}.png"
        f.write_bytes(png)
        out.append(str(f))
    return out


SEEN = {"part": "a flat plate with rounded corners", "features": ["four corner holes", "one large hole in the middle"],
        "dimensions": ["120 wide"]}


@needs_cad
def test_reference_pictures_are_read_and_the_part_compared_with_them(tmp_path):
    refs = pictures(tmp_path)
    fine = {"what_it_shows": "a plate", "matches": True, "wrong_or_missing": []}
    r, events, _, calls = run_llm_adapter(
        tmp_path, "text_to_cad", {"prompt": PLATE, "attempts": 2, "seed": 1, "build_timeout": 60},
        {"text": [f"```python\n{GOOD}\n```"], "json": [SPEC], "look": [SEEN, fine]}, vision=True,
        pythons={"cad": str(CAD_PY)}, inputs={"references": refs})
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-1500:]
    looks = [c for c in calls if c["kind"] == "look"]
    assert len(looks) == 2
    assert "2 picture(s)" in looks[0]["messages"][-1]["content"][0]["text"]
    assert "What the reference pictures show: a flat plate with rounded corners." in asked(calls)[0]
    assert "Dimensions written in the pictures: 120 wide." in asked(calls)[0]
    spec_request = [c for c in calls if c["kind"] == "json"][0]["messages"][-1]["content"]
    assert "four corner holes" in spec_request
    assert "The other 2 picture(s) are the photos or drawings" in looks[1]["messages"][-1]["content"][0]["text"]


@needs_cad
def test_models_that_cannot_see_say_the_pictures_were_not_used(tmp_path):
    r, events, _, calls = run_llm_adapter(
        tmp_path, "text_to_cad", {"prompt": PLATE, "attempts": 1, "seed": 1, "build_timeout": 60, "verify": False},
        {"text": [f"```python\n{GOOD}\n```"], "json": [SPEC]}, vision=False, pythons={"cad": str(CAD_PY)},
        inputs={"references": pictures(tmp_path, 1)})
    assert r.returncode == 0
    assert any("cannot see pictures" in m and "1 reference picture" in m for m in messages_of(events, "warning"))
    assert not [c for c in calls if c["kind"] == "look"]


def test_the_improver_reads_the_pictures_once(tmp_path):
    brief = {"name": "Plate", "overall": "120 x 80 x 6 mm", "body": "A flat plate.", "features": ["four holes"], "edges": "",
             "assumptions": []}
    r, events, _, calls = run_llm_adapter(
        tmp_path, "enhance_prompt", {"enhance_kind": "cad", "prompt": "a plate like in the photos", "llm_model": "auto"},
        {"json": [brief], "look": [SEEN]}, vision=True, inputs={"references": pictures(tmp_path)})
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-800:]
    assert "What the reference pictures show" in [c for c in calls if c["kind"] == "json"][0]["messages"][-1]["content"]
    assert outputs_of(events)["enhanced"]["pictures_read"] is True


def test_the_tool_takes_up_to_four_pictures(tmp_path):
    t = CATALOG["text_to_cad"]
    refs = pictures(tmp_path, 5)
    t.validate({"references": refs[:4]}, t.resolve_params({"prompt": PLATE}))
    t.validate({}, t.resolve_params({"prompt": PLATE}))
    with pytest.raises(StepError, match="four"):
        t.validate({"references": refs}, t.resolve_params({"prompt": PLATE}))
