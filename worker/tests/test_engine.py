from __future__ import annotations

import json
import time
from pathlib import Path

import psutil
import pytest

from openlift_worker.jobs import Engine, StepError, StepSpec
from openlift_worker.pipelines import Param, Pipeline


def pipeline(build, params=None, requirements=None):
    return Pipeline(id="t", title="Test pipeline", group="t", description="", inputs=[], params=params or [],
                    outputs="", _build=build, _requirements=requirements)


def run(engine: Engine, p: Pipeline, params=None, timeout=60):
    engine.pipelines[p.id] = p
    job = engine.submit_pipeline(p.id, {}, params or {})
    return engine.wait(job.id, timeout=timeout)


def test_outputs_flow_between_steps_and_artifacts_are_collected(engine_ctx):
    engine, _ = engine_ctx
    p = pipeline(lambda i, prm: [StepSpec("one", "One", "fake", "emit_output"), StepSpec("two", "Two", "fake", "use_output")])
    job = run(engine, p)
    assert job.status == "succeeded", job.error
    assert job.progress == pytest.approx(1.0)
    assert job.outputs["value"] == 42 and job.outputs["double"] == 84
    labels = [a["label"] for a in job.artifacts]
    assert labels == ["A file", "B file"]
    assert Path(job.artifacts[1]["path"]).read_text() == "84"
    assert job.steps[0].metrics["answer"] == 42
    log = engine.read_log(job.id)
    assert "step one" in log and "step two" in log
    saved = json.loads((Path(job.job_dir) / "job.json").read_text())
    assert saved["status"] == "succeeded"


def test_adapter_error_message_is_reported(engine_ctx):
    engine, _ = engine_ctx
    job = run(engine, pipeline(lambda i, prm: [StepSpec("x", "Explode", "fake", "boom"), StepSpec("y", "Never", "fake", "emit_output")]))
    assert job.status == "failed"
    assert "boom: something went wrong" in job.error
    assert job.steps[0].status == "failed" and job.steps[1].status == "skipped"


def test_unexpected_crash_includes_traceback_tail(engine_ctx):
    engine, _ = engine_ctx
    job = run(engine, pipeline(lambda i, prm: [StepSpec("x", "Crash", "fake", "crash")]))
    assert job.status == "failed"
    assert "unexpected crash" in job.error


def test_cancel_terminates_the_running_process_tree(engine_ctx):
    engine, _ = engine_ctx
    p = pipeline(lambda i, prm: [StepSpec("s", "Sleep", "fake", "sleepy")])
    engine.pipelines[p.id] = p
    job = engine.submit_pipeline(p.id, {}, {})
    deadline = time.time() + 20
    while time.time() < deadline and engine.get(job.id).steps[0].progress <= 0:
        time.sleep(0.1)
    before = {c.pid for c in psutil.Process().children(recursive=True)}
    assert before, "adapter process should be running"
    t0 = time.time()
    engine.cancel(job.id)
    done = engine.wait(job.id, timeout=20)
    assert done.status == "cancelled"
    assert time.time() - t0 < 12
    time.sleep(0.5)
    alive = [pid for pid in before if psutil.pid_exists(pid) and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE]
    assert not alive


def test_queued_job_can_be_cancelled_before_start(engine_ctx):
    engine, _ = engine_ctx
    p = pipeline(lambda i, prm: [StepSpec("s", "Sleep", "fake", "sleepy")])
    engine.pipelines[p.id] = p
    first = engine.submit_pipeline(p.id, {}, {})
    second = engine.submit_pipeline(p.id, {}, {})
    engine.cancel(second.id)
    assert engine.get(second.id).status == "cancelled"
    engine.cancel(first.id)
    engine.wait(first.id, timeout=20)


def test_missing_requirements_block_submission(engine_ctx):
    engine, m = engine_ctx
    p = pipeline(lambda i, prm: [StepSpec("s", "x", "fake", "emit_output")],
                 requirements=lambda i, prm: [("fake", ["weights"])])
    engine.pipelines[p.id] = p
    with pytest.raises(StepError, match="Fake weights"):
        engine.submit_pipeline(p.id, {}, {})


def test_param_validation(engine_ctx):
    engine, _ = engine_ctx
    p = pipeline(lambda i, prm: [StepSpec("s", "x", "fake", "emit_output")],
                 params=[Param("n", "Count", "int", 3, min=1, max=5),
                         Param("mode", "Mode", "choice", "a", choices=[{"value": "a", "label": "A"}, {"value": 2048, "label": "2k"}])])
    assert p.resolve_params({"n": "4", "mode": "2048"}) == {"n": 4, "mode": 2048}
    with pytest.raises(StepError, match="Count must be ≤ 5"):
        p.resolve_params({"n": 9})
    with pytest.raises(StepError, match="not one of"):
        p.resolve_params({"mode": "zzz"})


def test_running_jobs_become_interrupted_after_restart(engine_ctx, paths):
    engine, _ = engine_ctx
    job = run(engine, pipeline(lambda i, prm: [StepSpec("x", "One", "fake", "emit_output")]))
    data = json.loads((Path(job.job_dir) / "job.json").read_text())
    data["status"] = "running"
    (Path(job.job_dir) / "job.json").write_text(json.dumps(data))
    fresh = Engine(paths, engine.store, engine.envs, engine.models, engine.manifests, engine.adapters_dir, engine.bus)
    assert fresh.get(job.id).status == "interrupted"


def test_delete_and_rerun(engine_ctx):
    engine, _ = engine_ctx
    p = pipeline(lambda i, prm: [StepSpec("x", "One", "fake", "emit_output")])
    job = run(engine, p)
    again = engine.rerun(job.id)
    assert engine.wait(again.id, timeout=60).status == "succeeded"
    engine.delete(job.id)
    assert job.id not in engine.jobs and not Path(job.job_dir).exists()


def test_outdated_tool_asks_for_an_update(engine_ctx, paths):
    """A tool whose install recipe changed (e.g. gsplat in 1.1.2) must say "update", not "not installed"."""
    engine, m = engine_ctx
    stamp = paths.env_dir(m.id) / ".openlift-stamp.json"
    stamp.write_text(json.dumps({"fingerprint": "from-an-older-version", "installed_at": 0}))
    assert engine.envs.status(m)["state"] == "outdated"
    needs = pipeline(lambda i, prm: [StepSpec("s", "x", "fake", "emit_output")], requirements=lambda i, prm: [("fake", [])])
    engine.pipelines[needs.id] = needs
    with pytest.raises(StepError, match="needs an update"):
        engine.submit_pipeline(needs.id, {}, {})
    job = run(engine, pipeline(lambda i, prm: [StepSpec("s", "x", "fake", "emit_output")]))
    assert job.status == "failed" and "needs an update" in job.error and "Update" in job.error


def test_job_tops_up_its_tool_before_running(engine_ctx, monkeypatch):
    """A recipe's top_up packages are added to an installed environment by the next job (1.1.4: einops
    for TRELLIS.2's background remover), and a failure says what was missing."""
    engine, m = engine_ctx
    monkeypatch.setattr(m, "top_up", ["einops==0.8.2"])
    calls: list[str] = []

    def fake_top_up(mm, rep):
        calls.append(mm.id)
        rep.log("Installed 1 package")
        return ["einops==0.8.2"]

    monkeypatch.setattr(engine.envs, "top_up", fake_top_up)
    job = run(engine, pipeline(lambda i, prm: [StepSpec("s", "x", "fake", "emit_output")]))
    assert job.status == "succeeded" and calls == ["fake"]
    log = (Path(job.job_dir) / "log.txt").read_text()
    assert "Adding einops==0.8.2 to" in log and "no rebuild" in log

    def offline(mm, rep):
        raise RuntimeError("Failed to fetch: https://pypi.org/simple/einops/\nmore")

    monkeypatch.setattr(engine.envs, "top_up", offline)
    job = run(engine, pipeline(lambda i, prm: [StepSpec("s", "x", "fake", "emit_output")]))
    assert job.status == "failed" and "needs einops==0.8.2" in job.error and "Failed to fetch" in job.error


def test_provenance_is_recorded(engine_ctx):
    engine, m = engine_ctx
    job = run(engine, pipeline(lambda i, prm: [StepSpec("one", "One", "fake", "emit_output")]))
    assert job.status == "succeeded"
    pv = job.provenance
    assert pv["app"] and pv["status"] == "succeeded" and pv["seconds"] >= 0
    assert pv["engines"]["fake"]["title"] == "Fake backend" and "recipe" in pv["engines"]["fake"]
    assert "samples" in pv["peak"] and "ram_peak_gb" in pv["peak"]
    saved = json.loads((Path(job.job_dir) / "job.json").read_text())
    assert saved["provenance"]["engines"]["fake"]["title"] == "Fake backend"
    failed = run(engine, pipeline(lambda i, prm: [StepSpec("x", "Explode", "fake", "boom")]))
    assert failed.provenance["status"] == "failed"
