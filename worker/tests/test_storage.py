"""Storage folder: planning rules, a real move of a real uv environment (and back), rollback,
cancel, a missing drive, and the API/engine guard rails."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from openlift_worker import storage
from openlift_worker.envs import EnvManager, Reporter
from openlift_worker.events import EventBus
from openlift_worker.jobs import Engine, StepError
from openlift_worker.manifest import BackendManifest
from openlift_worker.models import ModelManager
from openlift_worker.paths import AppPaths
from openlift_worker.procs import Cancelled
from openlift_worker.server import build_context, create_app
from openlift_worker.settings import SettingsStore

from conftest import ADAPTERS

needs_uv = pytest.mark.skipif(shutil.which("uv") is None, reason="uv not installed")
TOKEN = "t0ken"


def h():
    return {"X-OpenLift-Token": TOKEN}


# ---------------------------------------------------------------------------- planning rules
def test_target_rules(tmp_path):
    paths = AppPaths(tmp_path / "data").ensure()
    empty = tmp_path / "empty"
    empty.mkdir()
    busy = tmp_path / "busy"
    busy.mkdir()
    (busy / "holiday.jpg").write_text("x")
    assert storage.resolve_target(paths, empty) == empty                       # empty: used as is
    assert storage.resolve_target(paths, tmp_path / "new") == tmp_path / "new"  # new: created
    assert storage.resolve_target(paths, busy) == busy / "openlift-studio"     # never mixes with your files
    assert storage.resolve_target(paths, paths.root) == paths.root             # back to the default
    with pytest.raises(storage.StorageError):
        storage.resolve_target(paths, "relative/path")
    assert storage.plan(paths, paths.root)["problems"]                         # already there
    assert storage.plan(paths, paths.root / "inside")["problems"]              # inside the data folder
    ok = storage.plan(paths, empty)
    assert ok["ok"] and ok["target"] == str(empty) and not ok["adopt"]
    (empty / storage.MARKER).write_text(json.dumps({"root": str(empty)}))
    assert storage.plan(paths, empty)["adopt"]


def test_not_enough_space_is_a_problem(tmp_path, monkeypatch):
    paths = AppPaths(tmp_path / "data").ensure()
    (paths.models / "big.bin").write_bytes(b"x" * 4096)
    monkeypatch.setattr(storage, "same_fs", lambda a, b: False)
    monkeypatch.setattr(storage, "free_bytes", lambda p: 1024)
    p = storage.plan(paths, tmp_path / "small-drive")
    assert not p["ok"] and "Not enough free space" in p["problems"][0]


# ---------------------------------------------------------------------------- a realistic storage
TINY = {"id": "tiny", "title": "Tiny tool", "summary": "", "python": "3.12",
        "platforms": ["linux", "windows", "macos"],
        "steps": [{"type": "pip", "title": "wheel + six", "packages": ["wheel==0.45.1", "six==1.17.0"]}],
        "verify": "import os, sys, six, tinylib; assert sys.prefix.startswith(os.environ['VIRTUAL_ENV']); print('ok', tinylib.WHERE)",
        "models": [{"id": "w", "title": "Weights", "repo": "org/w", "size_gb": 0.0}]}


@pytest.fixture()
def world(tmp_path):
    """A data folder with one real uv environment and the things that make moving hard."""
    if shutil.which("uv") is None:
        pytest.skip("uv not installed")
    paths = AppPaths(tmp_path / "data").ensure()
    store = SettingsStore(paths)
    store.update({"torch_variant": "pypi"})
    envs = EnvManager(paths, store, uv=shutil.which("uv"))
    m = BackendManifest.model_validate(TINY)
    # source tree with a module the environment imports through a .pth file (like an editable install)
    lib = paths.backend_src("tiny") / "lib"
    lib.mkdir(parents=True)
    (lib / "tinylib.py").write_text("import os\nWHERE = os.path.dirname(__file__)\n")
    m_noverify = m.model_copy(update={"verify": None})
    envs.install(m_noverify, Reporter())
    env = paths.env_dir("tiny")
    sp = next(env.glob("lib/python*/site-packages")) if os.name != "nt" else env / "Lib" / "site-packages"
    (sp / "tinysrc.pth").write_text(str(lib) + "\n")
    # an absolute symlink inside the environment (like the private CUDA toolkit)
    (env / "cuda-toolkit" / "bin").mkdir(parents=True)
    os.symlink(paths.env_python("tiny"), env / "cuda-toolkit" / "bin" / "nvcc")
    stamp = json.loads((env / ".openlift-stamp.json").read_text())
    stamp["cuda_home"] = str(env / "cuda-toolkit")
    (env / ".openlift-stamp.json").write_text(json.dumps(stamp))
    # a file hard-linked between the uv cache and the environment
    (paths.cache / "uv").mkdir(parents=True, exist_ok=True)
    (paths.cache / "uv" / "shared.bin").write_bytes(os.urandom(1 << 20))
    os.link(paths.cache / "uv" / "shared.bin", sp / "shared.bin")
    # Hugging Face style weights: relative symlink snapshot -> blob, and a record with an absolute path
    repo = paths.hf_hub_cache / "models--org--w"
    (repo / "blobs").mkdir(parents=True)
    (repo / "blobs" / "abc123").write_bytes(b"weights" * 1000)
    snap = repo / "snapshots" / "rev1"
    snap.mkdir(parents=True)
    os.symlink("../../blobs/abc123", snap / "model.bin")
    (paths.models / "state.json").write_text(json.dumps({"tiny/w": {"status": "ready", "kind": "hf", "path": str(snap),
                                                                     "repo": "org/w"}}))
    models = ModelManager(paths, store, envs, ADAPTERS)
    # a finished job with results
    jd = paths.jobs / "20260101-000000-demo-aaaaaa"
    (jd / "outputs").mkdir(parents=True)
    (jd / "outputs" / "scene.ply").write_text("ply")
    (jd / "job.json").write_text(json.dumps({"id": jd.name, "job_dir": str(jd), "status": "succeeded",
                                             "artifacts": [{"kind": "splat", "path": str(jd / "outputs" / "scene.ply")}]}))
    return paths, store, envs, models, {"tiny": m}, jd.name


def _env_works(paths: AppPaths) -> str:
    py = paths.env_python("tiny")
    out = subprocess.run([str(py), "-c", "import sys, six, tinylib; print(sys.prefix); print(tinylib.WHERE)"],
                         capture_output=True, text=True, check=True).stdout.split()
    assert Path(out[0]) == paths.env_dir("tiny"), out
    return out[1]


@needs_uv
@pytest.mark.parametrize("force_copy", [True, False], ids=["other-drive", "same-drive"])
def test_move_and_back(world, tmp_path, force_copy):
    paths, store, envs, models, manifests, jid = world
    old_root = paths.root
    old_env = paths.env_dir("tiny")
    target = tmp_path / "bigdisk" / "openlift"
    lines: list[str] = []
    rep = storage.change(paths, store, envs, models, manifests, target, log=lines.append, force_copy=force_copy)
    assert rep.needs_reinstall == [], lines
    # switched
    assert paths.storage == target and store.settings.storage_dir == str(target)
    assert json.loads((target / storage.MARKER).read_text())["root"] == str(target)
    # the environment works from its new place: interpreter, packages, .pth source path
    assert _env_works(paths) == str(target / "src" / "tiny" / "lib")
    assert not old_env.exists() and not (old_root / "src").exists() and not (old_root / "models").exists()
    # console-script shebang rewritten
    wheel = paths.env_dir("tiny") / ("Scripts/wheel.exe" if os.name == "nt" else "bin/wheel")
    assert subprocess.run([str(wheel), "version"], capture_output=True, text=True).returncode == 0
    # absolute symlink retargeted, stamp path rewritten, status unchanged
    link = paths.env_dir("tiny") / "cuda-toolkit" / "bin" / "nvcc"
    assert os.readlink(link) == str(paths.env_python("tiny"))
    assert json.loads((paths.env_dir("tiny") / ".openlift-stamp.json").read_text())["cuda_home"].startswith(str(target))
    assert envs.status(manifests["tiny"])["state"] == "installed"
    # hard link between cache and environment kept (no doubled space)
    sp = next(paths.env_dir("tiny").glob("lib/python*/site-packages"))
    assert os.stat(sp / "shared.bin").st_ino == os.stat(target / "cache" / "uv" / "shared.bin").st_ino
    # weights: relative snapshot link intact, record points to the new place
    st = models.status(manifests["tiny"], manifests["tiny"].model("w"))
    assert st["state"] == "ready"
    snap = Path(models.snapshot_path("tiny", "w"))
    assert snap.is_relative_to(target) and (snap / "model.bin").read_bytes().startswith(b"weights")
    # job results moved, indexed from the data folder, paths inside rewritten
    assert (old_root / "jobs" / jid / "job.ref").read_text() == str(target / "jobs" / jid)
    job = json.loads((target / "jobs" / jid / "job.json").read_text())
    assert job["artifacts"][0]["path"] == str(target / "jobs" / jid / "outputs" / "scene.ply")
    # new results go to the storage folder by default
    assert paths.results == target / "jobs"

    # ... and back to the default location
    rep2 = storage.change(paths, store, envs, models, manifests, old_root, log=lines.append, force_copy=force_copy)
    assert rep2.needs_reinstall == []
    assert paths.storage == old_root and store.settings.storage_dir == "" and not paths.custom_storage
    assert _env_works(paths) == str(old_root / "src" / "tiny" / "lib")
    assert not (old_root / "jobs" / jid / "job.ref").exists() and (old_root / "jobs" / jid / "outputs" / "scene.ply").exists()
    assert not target.exists(), list(target.rglob("*"))[:5]


@needs_uv
def test_failure_rolls_back(world, tmp_path, monkeypatch):
    paths, store, envs, models, manifests, _ = world
    calls = {"n": 0}
    real = storage._Mover._copy_file

    def flaky(self, src, dst, st):
        calls["n"] += 1
        if calls["n"] == 40:
            raise OSError(28, "No space left on device")
        return real(self, src, dst, st)

    monkeypatch.setattr(storage._Mover, "_copy_file", flaky)
    target = tmp_path / "bigdisk" / "openlift"
    with pytest.raises(OSError):
        storage.change(paths, store, envs, models, manifests, target, force_copy=True)
    assert paths.storage == paths.root and store.settings.storage_dir == ""
    assert not target.exists() or not any(target.iterdir())
    assert _env_works(paths) == str(paths.root / "src" / "tiny" / "lib")


@needs_uv
def test_cancel_rolls_back_same_drive(world, tmp_path):
    paths, store, envs, models, manifests, _ = world
    cancel = threading.Event()
    seen = {"n": 0}

    def progress(frac, msg):
        seen["n"] += 1

    real_transfer = storage._Mover.transfer

    def transfer(self, *a, **kw):  # cancel after the first folder was renamed into place
        real_transfer(self, *a, **kw)
        cancel.set()

    target = tmp_path / "elsewhere"
    try:
        storage._Mover.transfer = transfer
        with pytest.raises(Cancelled):
            storage.change(paths, store, envs, models, manifests, target, cancel=cancel, progress=progress)
    finally:
        storage._Mover.transfer = real_transfer
    assert paths.storage == paths.root
    assert _env_works(paths) == str(paths.root / "src" / "tiny" / "lib")


@needs_uv
def test_broken_env_is_marked_for_reinstall(world, tmp_path):
    paths, store, envs, models, manifests, _ = world
    # simulate a compiled extension that hard-codes its old location: the tool's own check fails there
    sp = next(paths.env_dir("tiny").glob("lib/python*/site-packages"))
    (sp / "pinned.py").write_text(f"import os\nassert os.path.dirname(__file__) == {str(sp)!r}, 'moved'\n")
    manifests = {"tiny": manifests["tiny"].model_copy(update={"verify": "import pinned"})}
    rep = storage.change(paths, store, envs, models, manifests, tmp_path / "x")
    assert rep.needs_reinstall == ["Tiny tool"]
    assert envs.status(manifests["tiny"])["state"] == "partial"   # → "incomplete", one click to reinstall


def test_missing_drive_is_reported_not_recreated(tmp_path):
    data = tmp_path / "data"
    gone = tmp_path / "unplugged" / "openlift"
    SettingsStore(AppPaths(data).ensure()).update({"storage_dir": str(gone)})
    ctx = build_context(data, ADAPTERS, TOKEN, uv=shutil.which("uv"), start_engine=False)
    assert not ctx.paths.storage_available() and not gone.exists()
    with pytest.raises(StepError, match="not available"):
        ctx.engine.submit_install("cad")
    with TestClient(create_app(ctx)) as c:
        assert c.get("/api/storage", headers=h()).json()["available"] is False
        b = c.get("/api/backends", headers=h()).json()
        assert {x["status"]["state"] for x in b if not x.get("external")} == {"storage_unavailable"}
        assert c.get("/api/system", headers=h()).json()["storage"]["available"] is False
    assert not gone.exists()


# ---------------------------------------------------------------------------- API + engine
def test_api_change_runs_as_exclusive_job(tmp_path):
    ctx = build_context(tmp_path / "data", ADAPTERS, TOKEN, uv=shutil.which("uv"), start_engine=True)
    (ctx.paths.models / "weights.bin").write_bytes(b"w" * 10_000)
    target = tmp_path / "drive"
    with TestClient(create_app(ctx)) as c:
        st = c.get("/api/storage", headers=h()).json()
        assert st["path"] == str(ctx.paths.root) and st["usage"]["models"] >= 10_000
        chk = c.post("/api/storage/check", json={"path": str(target)}, headers=h()).json()
        assert chk["ok"] and chk["move_bytes"] >= 10_000
        assert c.put("/api/settings", json={"storage_dir": "/somewhere"}, headers=h()).json()["storage_dir"] == ""
        job = c.post("/api/storage/change", json={"path": str(target), "mode": "move"}, headers=h())
        assert job.status_code == 200, job.text
        jid = job.json()["id"]
        done = ctx.engine.wait(jid, timeout=60)
        assert done.status == "succeeded", done.error
        assert (target / "models" / "weights.bin").exists() and not (tmp_path / "data" / "models").exists()
        assert c.get("/api/storage", headers=h()).json()["path"] == str(target)
        assert c.post(f"/api/jobs/{jid}/rerun", headers=h()).status_code == 409
        # the move job's own record stays in the data folder
        assert (tmp_path / "data" / "jobs" / jid / "job.json").exists()
    ctx.engine.shutdown()


def test_engine_blocks_other_work_while_moving(engine_ctx, tmp_path):
    engine, m = engine_ctx
    engine.maintenance = "OpenLift is changing its storage folder"
    with pytest.raises(StepError, match="storage folder"):
        engine.submit_install("fake")
    engine.maintenance = None
    slow = engine._new_job("pipeline", "p", "busy", {}, {}, [])
    slow.status = "running"
    with pytest.raises(StepError, match="Finish or cancel"):
        engine.submit_storage_change(tmp_path / "x")
    slow.status = "succeeded"


@needs_uv
def test_fresh_start_with_delete_old(world, tmp_path):
    paths, store, envs, models, manifests, jid = world
    old_root = paths.root
    rep = storage.change(paths, store, envs, models, manifests, tmp_path / "clean", mode="fresh", delete_old=True)
    assert rep.mode == "fresh" and paths.storage == tmp_path / "clean"
    assert envs.status(manifests["tiny"])["state"] == "not_installed"          # reinstall when needed
    assert models.status(manifests["tiny"], manifests["tiny"].model("w"))["state"] == "missing"
    assert not (old_root / "envs" / "tiny").exists() and not (old_root / "models").exists()
    assert (tmp_path / "clean" / "jobs" / jid / "outputs" / "scene.ply").exists()   # results still moved


@needs_uv
def test_adopt_existing_storage_even_at_a_new_mount_point(world, tmp_path):
    """After reinstalling the system (fresh data folder) or with the drive mounted elsewhere,
    pointing OpenLift at its old storage folder brings everything back without downloads."""
    paths, store, envs, models, manifests, jid = world
    first = tmp_path / "usb" / "openlift"
    storage.change(paths, store, envs, models, manifests, first)
    moved = tmp_path / "usb-renamed" / "openlift"           # same drive, new mount point
    moved.parent.mkdir()
    os.rename(first, moved)
    # a brand-new data folder, as after reinstalling the system
    data2 = tmp_path / "data2"
    paths2 = AppPaths(data2).ensure()
    store2 = SettingsStore(paths2)
    store2.update({"torch_variant": "pypi"})
    envs2 = EnvManager(paths2, store2, uv=shutil.which("uv"))
    models2 = ModelManager(paths2, store2, envs2, ADAPTERS)
    plan = storage.plan(paths2, moved.parent)               # the parent: has an OpenLift folder inside?
    assert plan["target"] == str(moved.parent / "openlift-studio")  # not this one: pick the folder itself
    plan = storage.plan(paths2, moved)
    assert plan["adopt"] and plan["ok"]
    rep = storage.change(paths2, store2, envs2, models2, manifests, moved)
    assert rep.mode == "adopt" and rep.needs_reinstall == []
    assert _env_works(paths2) == str(moved / "src" / "tiny" / "lib")
    assert Path(models2.snapshot_path("tiny", "w")).is_relative_to(moved)
    assert (data2 / "jobs" / jid / "job.ref").read_text() == str(moved / "jobs" / jid)
    assert json.loads((moved / storage.MARKER).read_text())["root"] == str(moved)
