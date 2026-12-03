"""Model downloads against a local mock of the Hugging Face Hub API (exercises the real huggingface_hub)."""

from __future__ import annotations

import hashlib
import json
import shutil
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
