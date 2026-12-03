"""Model downloads against a local mock of the Hugging Face Hub API (exercises the real huggingface_hub)."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from openlift_worker.envs import EnvManager, Reporter
from openlift_worker.manifest import BackendManifest
from openlift_worker.models import ModelError, ModelManager
from openlift_worker.settings import SettingsStore

COMMIT = "a" * 40
FILES = {"config.json": b'{"hello": 1}', "weights/model.safetensors": b"x" * 300_000, "README.md": b"# readme"}


class Hub(BaseHTTPRequestHandler):
    gated = False

    def log_message(self, *a):
        pass

    def _send(self, code, body=b"", headers=None, head=False):
        self.send_response(code)
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if not head:
            self.wfile.write(body)

    def _route(self, head=False):
        path = self.path.split("?")[0]
        if Hub.gated and "gated" in path:
            return self._send(401, b'{"error":"gated"}', {"X-Error-Code": "GatedRepo",
                                                           "X-Error-Message": "Access to model org/gated is restricted"}, head)
        if path.startswith("/api/models/") and "/tree/" in path:
            entries = [{"type": "file", "path": n, "size": len(b), "oid": hashlib.sha1(b).hexdigest()} for n, b in FILES.items()]
            dirs = sorted({n.rsplit("/", 1)[0] for n in FILES if "/" in n})
            entries += [{"type": "directory", "path": d, "oid": "0" * 40} for d in dirs]
            return self._send(200, json.dumps(entries).encode(), {"Content-Type": "application/json"}, head)
        if path.startswith("/api/models/"):
            repo = "/".join(path.split("/")[3:5])
            info = {"id": repo, "modelId": repo, "sha": COMMIT, "private": False,
                    "siblings": [{"rfilename": n, "size": len(b)} for n, b in FILES.items()]}
            return self._send(200, json.dumps(info).encode(), {"Content-Type": "application/json"}, head)
        if "/resolve/" in path:
            name = path.split("/resolve/")[1].split("/", 1)[1]
            body = FILES.get(name)
            if body is None:
                return self._send(404, b"", {"X-Error-Code": "EntryNotFound"}, head)
            etag = '"' + hashlib.sha256(body).hexdigest() + '"'
            return self._send(200, body, {"ETag": etag, "X-Repo-Commit": COMMIT, "Content-Type": "application/octet-stream"}, head)
        return self._send(404, b"")

    def do_GET(self):
        self._route()

    def do_HEAD(self):
        self._route(head=True)


@pytest.fixture()
def hub():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Hub)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def manager(paths, endpoint, adapters):
    store = SettingsStore(paths)
    store.update({"hf_endpoint": endpoint})
    envs = EnvManager(paths, store, uv=shutil.which("uv"))
    return ModelManager(paths, store, envs, adapters), store


def backend(allow=None, repo="org/model"):
    return BackendManifest.model_validate({"id": "b", "title": "B", "summary": "", "models": [
        {"id": "m", "title": "Model", "repo": repo, "allow_patterns": allow, "size_gb": 0.0003}]})


def test_download_populates_hf_cache_with_progress(paths, hub, fake_adapters):
    mm, _ = manager(paths, hub, fake_adapters)
    m = backend(allow=["*.json", "weights/*"])
    progress: list[float] = []
    rec = mm.download(m, m.model("m"), Reporter(progress=lambda f, msg: progress.append(f)))
    assert rec["status"] == "ready" and rec["commit"] == COMMIT
    snap = paths.hf_hub_cache / "models--org--model" / "snapshots" / COMMIT
    assert (snap / "weights" / "model.safetensors").read_bytes() == FILES["weights/model.safetensors"]
    assert not (snap / "README.md").exists(), "allow_patterns must be honoured"
    assert progress and progress[-1] == 1.0
    assert mm.status(m, m.model("m"))["state"] == "ready"
    # offline reuse: the snapshot path recorded is what adapters receive
    assert mm.snapshot_path("b", "m") == str(snap)
    mm.remove(m, m.model("m"))
    assert mm.status(m, m.model("m"))["state"] == "missing"
    assert not (paths.hf_hub_cache / "models--org--model").exists()


def test_gated_repo_gives_actionable_message(paths, hub, fake_adapters):
    Hub.gated = True
    try:
        mm, _ = manager(paths, hub, fake_adapters)
        m = backend(repo="org/gated")
        with pytest.raises(ModelError) as e:
            mm.download(m, m.model("m"), Reporter())
        assert e.value.code == "gated"
        assert "token" in str(e.value).lower()
    finally:
        Hub.gated = False


def test_unreachable_hub_is_reported(paths, fake_adapters):
    mm, _ = manager(paths, "http://127.0.0.1:9", fake_adapters)
    m = backend()
    with pytest.raises(ModelError) as e:
        mm.download(m, m.model("m"), Reporter())
    assert e.value.code in ("network", "http")


def test_offline_load_by_repo_id_after_download(paths, hub, fake_adapters):
    """1.1.2 bug: downloads pinned the exact commit, which writes no refs/main, so upstream code that
    loads by repo id with HF_HUB_OFFLINE=1 (UniRig's checkpoints, TRELLIS.2's DINOv3) found nothing."""
    from huggingface_hub import try_to_load_from_cache
    mm, _ = manager(paths, hub, fake_adapters)
    m = backend(allow=["*.json", "weights/*"])
    mm.download(m, m.model("m"), Reporter())
    name = "weights/model.safetensors"
    cache = str(paths.hf_hub_cache)
    found = try_to_load_from_cache("org/model", name, cache_dir=cache)
    assert isinstance(found, str) and found.endswith(name)
    # weights downloaded by 1.1.2 (no ref) are repaired in place, without downloading again
    ref = paths.hf_hub_cache / "models--org--model" / "refs" / "main"
    ref.unlink()
    assert not isinstance(try_to_load_from_cache("org/model", name, cache_dir=cache), str)
    assert mm.repair_refs({"b": m}) == 1 and ref.read_text() == COMMIT
    assert try_to_load_from_cache("org/model", name, cache_dir=cache) == found
    assert mm.repair_refs({"b": m}) == 0


@pytest.mark.skipif(shutil.which("uv") is None, reason="uv not installed")
def test_download_works_when_the_worker_is_not_an_installed_package(paths, hub, fake_adapters, tmp_path, monkeypatch):
    """1.1.4 bug: the desktop app runs the worker from its resources folder (python -I + sys.path), so
    the download child `python -m openlift_worker.hfget` failed with ModuleNotFoundError. Run the
    download with a Python that has huggingface_hub but not openlift_worker, as the app's runtime does."""
    venv = tmp_path / "core"
    subprocess.run(["uv", "venv", "--quiet", "--python", f"{sys.version_info[0]}.{sys.version_info[1]}", str(venv)],
                   check=True)
    py = venv / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    subprocess.run(["uv", "pip", "install", "--quiet", "--python", str(py), "huggingface_hub>=0.34,<1.0"], check=True)
    monkeypatch.chdir(tmp_path)           # the worker's own folder must not be the current directory
    probe = subprocess.run([str(py), "-c", "import openlift_worker"], capture_output=True, text=True,
                           env={k: v for k, v in os.environ.items() if k != "PYTHONPATH"})
    assert probe.returncode != 0          # really not importable, like the app's runtime
    monkeypatch.setattr(sys, "executable", str(py))
    monkeypatch.delenv("PYTHONPATH", raising=False)
    mm, _ = manager(paths, hub, fake_adapters)
    m = backend(allow=["*.json", "weights/*"])
    rec = mm.download(m, m.model("m"), Reporter())
    assert rec["status"] == "ready" and mm.status(m, m.model("m"))["state"] == "ready"


# ---------------------------------------------------------------- other sources (1.2.0)
from pathlib import Path  # noqa: E402

from openlift_worker.settings import ModelSource  # noqa: E402

NAME = "weights/model.safetensors"


def test_source_validation():
    assert ModelSource(repo="https://huggingface.co/owner/name/tree/main").repo == "owner/name"
    assert ModelSource(endpoint="https://hf-mirror.com/").endpoint == "https://hf-mirror.com"
    for bad in ({"repo": "no-slash"}, {"repo": "a/b/c"}, {"endpoint": "ftp://x"}, {"revision": "../x"}):
        with pytest.raises(ValueError):
            ModelSource(**bad)
    assert not ModelSource().is_set()


def test_download_from_another_repo_is_found_under_the_original_id(paths, hub, fake_adapters, tmp_path):
    """The repo moved (or a mirror is used): the files come from mirror/model, and code that loads
    org/model by repo id offline still finds them - also after the storage folder was moved."""
    from huggingface_hub import try_to_load_from_cache
    mm, store = manager(paths, hub, fake_adapters)
    m = backend(allow=["*.json", "weights/*"])
    store.set_model_source("b/m", ModelSource(repo="mirror/model"))
    assert mm.source(m, m.model("m"))["custom"]
    rec = mm.download(m, m.model("m"), Reporter())
    assert rec["repo"] == "mirror/model" and "models--mirror--model" in rec["path"]
    cache = paths.hf_hub_cache
    found = try_to_load_from_cache("org/model", NAME, cache_dir=str(cache))
    assert isinstance(found, str) and Path(found).read_bytes() == FILES[NAME]
    moved = tmp_path / "elsewhere" / "hub"
    shutil.copytree(cache, moved, symlinks=True)           # links must be relative to survive a move
    found = try_to_load_from_cache("org/model", NAME, cache_dir=str(moved))
    assert isinstance(found, str) and Path(found).read_bytes() == FILES[NAME]
    # back to the original source: the mirror copy and its alias go
    store.set_model_source("b/m", None)
    rec = mm.download(m, m.model("m"), Reporter())
    assert rec["repo"] == "org/model" and not (cache / "models--mirror--model").exists()
    assert try_to_load_from_cache("org/model", NAME, cache_dir=str(cache)) == str(Path(rec["path"]) / NAME)
    mm.remove(m, m.model("m"))
    assert not (cache / "models--org--model").exists()


def test_failed_download_suggests_other_sources(paths, fake_adapters):
    mm, _ = manager(paths, "http://127.0.0.1:9", fake_adapters)
    m = backend()
    with pytest.raises(ModelError) as e:
        mm.download(m, m.model("m"), Reporter())
    assert "Source" in str(e.value)


def test_import_from_a_folder(paths, fake_adapters, tmp_path):
    from huggingface_hub import try_to_load_from_cache
    mm, _ = manager(paths, "http://127.0.0.1:9", fake_adapters)     # no network needed
    m = backend(allow=["*.json", "weights/*", "*.model"])
    src = tmp_path / "my-download"
    for name, body in FILES.items():
        (src / name).parent.mkdir(parents=True, exist_ok=True)
        (src / name).write_bytes(body)
    (src / ".git").mkdir()
    (src / ".git" / "config.json").write_text("{}")
    r = mm.import_folder(m, m.model("m"), src)
    assert r["files"] == 2 and r["unmatched"] == ["*.model"]
    assert mm.status(m, m.model("m"))["state"] == "ready"
    found = try_to_load_from_cache("org/model", NAME, cache_dir=str(paths.hf_hub_cache))
    assert isinstance(found, str) and Path(found).read_bytes() == FILES[NAME]
    assert not (Path(r["path"]) / "README.md").exists() and not (Path(r["path"]) / ".git").exists()
    shutil.rmtree(src)                                              # the copy is independent
    assert Path(found).read_bytes() == FILES[NAME]
    first = Path(r["path"])

    # a Hugging Face cache folder copied from another computer works too, and replaces the first import
    other = tmp_path / "usb" / "models--org--model"
    snap = other / "snapshots" / ("b" * 40)
    for name, body in FILES.items():
        (snap / name).parent.mkdir(parents=True, exist_ok=True)
        (snap / name).write_bytes(body[::-1])
    (other / "refs").mkdir()
    (other / "refs" / "main").write_text("b" * 40)
    r = mm.import_folder(m, m.model("m"), other)
    assert r["files"] == 2 and not first.exists()
    assert Path(try_to_load_from_cache("org/model", NAME, cache_dir=str(paths.hf_hub_cache))).read_bytes() == FILES[NAME][::-1]
    mm.remove(m, m.model("m"))
    assert not (paths.hf_hub_cache / "models--org--model").exists()


def test_import_refuses_what_would_not_work(paths, fake_adapters, tmp_path):
    mm, _ = manager(paths, "http://127.0.0.1:9", fake_adapters)
    m = backend(allow=["weights/*"])
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ModelError, match="No files"):
        mm.import_folder(m, m.model("m"), empty)
    lfs = tmp_path / "clone" / "weights"
    lfs.mkdir(parents=True)
    (lfs / "model.safetensors").write_text("version https://git-lfs.github.com/spec/v1\noid sha256:ab\nsize 9\n")
    with pytest.raises(ModelError, match="LFS"):
        mm.import_folder(m, m.model("m"), lfs.parent)
    with pytest.raises(ModelError, match="not a folder"):
        mm.import_folder(m, m.model("m"), tmp_path / "nope")
    prefetch = BackendManifest.model_validate({"id": "p", "title": "P", "summary": "", "models": [
        {"id": "x", "title": "X", "kind": "adapter", "adapter": "x"}]})
    with pytest.raises(ModelError, match="cannot be imported"):
        mm.import_folder(prefetch, prefetch.model("x"), empty)
    assert mm.status(m, m.model("m"))["state"] == "missing"


@pytest.mark.skipif(sys.platform == "win32", reason="checks symlink targets; Windows may use copies")
def test_pinned_commit_alias_is_replaced_by_a_real_download(paths, hub, fake_adapters):
    """With a pinned commit the alias sits where the original's download goes: going back to the
    original must download real files, not keep links into the mirror that is then deleted."""
    from huggingface_hub import try_to_load_from_cache
    mm, store = manager(paths, hub, fake_adapters)
    m = BackendManifest.model_validate({"id": "b", "title": "B", "summary": "", "models": [
        {"id": "m", "title": "Model", "repo": "org/model", "revision": COMMIT, "allow_patterns": ["weights/*"]}]})
    store.set_model_source("b/m", ModelSource(repo="mirror/model"))
    mm.download(m, m.model("m"), Reporter())
    alias = paths.hf_hub_cache / "models--org--model" / "snapshots" / COMMIT / NAME
    assert "models--mirror--model" in os.path.realpath(alias)          # links into the mirror's blobs
    store.set_model_source("b/m", None)
    mm.download(m, m.model("m"), Reporter())
    assert "models--org--model/blobs" in Path(os.path.realpath(alias)).as_posix()
    assert not (paths.hf_hub_cache / "models--mirror--model").exists()
    found = try_to_load_from_cache("org/model", NAME, cache_dir=str(paths.hf_hub_cache), revision=COMMIT)
    assert isinstance(found, str) and Path(found).read_bytes() == FILES[NAME]
