"""Jobs → Clean up: bulk deletion of finished jobs, with a preview, never touching running jobs or
House style folders (Text → Song reads a learned style from its job folder)."""

from __future__ import annotations

import os
import time

from openlift_worker.jobs import Job

DAY = 86400


def add(engine, paths, jid, status, days_old=0.0, pipeline="text_to_cad", kind="pipeline", size=1000):
    d = paths.jobs / jid
    (d / "out").mkdir(parents=True, exist_ok=True)
    (d / "out" / "result.bin").write_bytes(b"x" * size)
    job = Job(id=jid, kind=kind, pipeline=pipeline, title=jid, inputs={}, params={}, steps=[], job_dir=str(d),
              status=status, created=time.time() - days_old * DAY)
    engine.jobs[jid] = job
    return d


def test_failed_cancelled_and_interrupted_by_default_with_a_preview(engine_ctx, paths):
    engine, _ = engine_ctx
    dirs = {j: add(engine, paths, j, st) for j, st in
            [("a-failed", "failed"), ("b-cancelled", "cancelled"), ("c-interrupted", "interrupted"),
             ("d-ok", "succeeded"), ("e-running", "running"), ("f-queued", "queued")]}
    preview = engine.cleanup(dry_run=True)
    assert preview["dry_run"] and preview["count"] == 3 and preview["bytes"] >= 3000
    assert sorted(preview["ids"]) == ["a-failed", "b-cancelled", "c-interrupted"]
    assert all(d.exists() for d in dirs.values())                      # a preview deletes nothing
    done = engine.cleanup()
    assert done["count"] == 3 and not done["dry_run"]
    assert not dirs["a-failed"].exists() and not dirs["c-interrupted"].exists()
    assert set(engine.jobs) == {"d-ok", "e-running", "f-queued"}
    assert dirs["d-ok"].exists() and dirs["e-running"].exists()


def test_older_finished_jobs_keep_house_styles_and_recent_ones(engine_ctx, paths):
    engine, _ = engine_ctx
    add(engine, paths, "old-ok", "succeeded", days_old=40)
    add(engine, paths, "old-failed", "failed", days_old=40)
    add(engine, paths, "new-ok", "succeeded", days_old=2)
    add(engine, paths, "old-style", "succeeded", days_old=90, pipeline="learn_style")
    add(engine, paths, "old-style-failed", "failed", days_old=90, pipeline="learn_style")
    add(engine, paths, "old-running", "running", days_old=40)
    res = engine.cleanup(statuses=list(engine.FINISHED), older_than_days=30)
    assert sorted(res["ids"]) == ["old-failed", "old-ok", "old-style-failed"] and res["kept_styles"] == 1
    assert set(engine.jobs) == {"new-ok", "old-style", "old-running"}
    assert (paths.jobs / "old-style" / "out" / "result.bin").exists()


def test_linked_inputs_are_not_followed_or_deleted(engine_ctx, paths, tmp_path):
    engine, _ = engine_ctx
    song = tmp_path / "my-song.wav"
    song.write_bytes(b"s" * 5000)
    d = add(engine, paths, "style-failed", "failed", pipeline="learn_style", size=10)
    os.symlink(song, d / "out" / "song.wav")                 # House style links the songs it learns from
    res = engine.cleanup(dry_run=True)
    assert res["bytes"] < 5000                                # the link counts as a link, not the song
    engine.cleanup()
    assert not d.exists() and song.read_bytes() == b"s" * 5000


def test_cleanup_endpoint_previews_then_deletes(tmp_path):
    import shutil

    from fastapi.testclient import TestClient

    from openlift_worker.server import build_context, create_app

    from conftest import ADAPTERS
    ctx = build_context(tmp_path / "data", ADAPTERS, "tok", uv=shutil.which("uv"), start_engine=False)
    with TestClient(create_app(ctx)) as c:
        h = {"X-OpenLift-Token": "tok"}
        add(ctx.engine, ctx.paths, "x-failed", "failed")
        add(ctx.engine, ctx.paths, "y-ok", "succeeded", days_old=45)
        assert c.post("/api/jobs/cleanup", json={"dry_run": True}).status_code == 401
        r = c.post("/api/jobs/cleanup", json={"dry_run": True}, headers=h).json()
        assert r["ids"] == ["x-failed"] and r["count"] == 1 and r["bytes"] >= 1000
        r = c.post("/api/jobs/cleanup", json={"statuses": ["succeeded", "failed"], "older_than_days": 30},
                   headers=h).json()
        assert r["ids"] == ["y-ok"] and not r["dry_run"]
        assert sorted(j["id"] for j in c.get("/api/jobs", headers=h).json()) == ["x-failed"]
