"""Worker plumbing added for 2.4–2.7: engines that build on another engine's environment, "any one of these
models", optional models, checksummed file downloads, and the enhancer's fields reaching the next step."""
from __future__ import annotations

import functools
import hashlib
import http.server
import json
import subprocess
import threading

import pytest

from openlift_worker.envs import EnvManager, InstallError, Reporter
from openlift_worker.jobs import Engine, StepSpec
from openlift_worker.manifest import BackendManifest
from openlift_worker.models import ModelError, ModelManager
from openlift_worker.settings import SettingsStore


def manifest(mid, **kw):
    return BackendManifest.model_validate({"id": mid, "title": mid.title(), "summary": "", "python": "3.12", "platforms":
                                           ["linux", "windows", "macos"], **kw})


@pytest.fixture
def app(paths):
    store = SettingsStore(paths)
    return paths, store, EnvManager(paths, store)


BASE = manifest("basetool", steps=[{"type": "pip", "packages": ["six==1.16.0", "idna==3.6"]}], verify="import six, idna")
TOP = manifest("toptool", base="basetool", steps=[{"type": "pip", "packages": ["idna==3.10"], "no_deps": True}],
               verify="import six, idna; assert (six.__version__, idna.__version__) == ('1.16.0', '3.10')")


def test_engine_layered_on_another(app):
    paths, store, envs = app
    with pytest.raises(InstallError, match="Install that first"):
        envs.install(TOP, Reporter())
    envs.install(BASE, Reporter())
    lines: list[str] = []
    envs.install(TOP, Reporter(log=lines.append))                     # its own idna wins, six comes from the base
    assert any("nothing is installed twice" in x for x in lines)
    assert envs.status(TOP)["state"] == "installed"
    site = envs._site_packages("toptool")
    assert not (site / "six.py").exists() and str(paths.envs) not in (site / "zz_openlift_base.pth").read_text()
    env = envs.runtime_env(TOP)
    assert env["OPENLIFT_BASE_SRC"] == str(paths.backend_src("basetool"))
    out = subprocess.run([str(paths.env_python("toptool")), "-c", "import six, idna; print(six.__version__, idna.__version__)"],
                         capture_output=True, text=True, env=env).stdout.split()
    assert out == ["1.16.0", "3.10"]
    # the base was installed again: what was built on it needs an update
    stamp = paths.env_dir("basetool") / ".openlift-stamp.json"
    d = json.loads(stamp.read_text())
    stamp.write_text(json.dumps({**d, "installed_at": d["installed_at"] + 5}))
    assert envs.status(TOP)["state"] == "outdated" and envs.status(BASE)["state"] == "installed"


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *a):
        pass


@pytest.fixture
def web(tmp_path):
    root = tmp_path / "www"
    root.mkdir()
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(root)))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield root, f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def test_single_file_downloads_are_checked(app, web, tmp_path, monkeypatch):
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    paths, store, envs = app
    root, url = web
    (root / "weights.pth").write_bytes(b"w" * 3000)
    good = hashlib.sha256(b"w" * 3000).hexdigest()

    def m(sha):
        return manifest("filetool", models=[{"id": "w", "title": "Weights", "kind": "url", "url": f"{url}/weights.pth",
                                             "filename": "net.pth", "sha256": sha, "size_gb": 0.001}])
    mm = ModelManager(paths, store, envs, tmp_path)
    with pytest.raises(ModelError, match="checksum differs"):
        mm.download(m("0" * 64), m("0" * 64).models[0], Reporter())
    man = m(good)
    assert mm.status(man, man.models[0])["state"] == "missing"
    seen = []
    mm.download(man, man.models[0], Reporter(progress=lambda f, t: seen.append(t)))
    folder = mm.snapshot_path("filetool", "w")
    assert (paths.models / "files" / "filetool" / "w" / "net.pth").read_bytes() == b"w" * 3000
    assert folder.endswith("filetool/w") and mm.status(man, man.models[0])["state"] == "ready" and "MB" in seen[-1]
    mm.remove(man, man.models[0])
    assert not (paths.models / "files" / "filetool" / "w").exists()


class OnePipeline:
    """Two steps: an ‘enhance_prompt’ that improves two fields, then one that writes down what it was given."""
    id = "p"

    def resolve_params(self, p):
        return {"prompt": "short", "bpm": 0, "seed": 1, **(p or {})}

    def validate(self, i, p):
        pass

    def job_title(self, i, p):
        return "P"

    def requirements(self, i, p):
        return [("t", ["big|small"]), ("t", ["big|small"])]

    def build(self, i, p):
        return [StepSpec("e", "E", "t", "enhance_prompt", {}, models=["big|small"]),
                StepSpec("m", "M", "t", "show", {"seed": 9}, models=["small"], optional=["extra", "absent"])]


def test_any_one_model_optional_models_and_improved_fields(app, tmp_path, monkeypatch):
    from openlift_worker.events import EventBus
    paths, store, envs = app
    man = manifest("t", models=[{"id": x, "title": x.title(), "repo": f"o/{x}"} for x in ("big", "small", "extra", "absent")])
    ad = tmp_path / "adapters"
    ad.mkdir()
    head = "import json,sys\ns=json.load(open(sys.argv[1]))\ndef out(k,v): print('@@OL '+json.dumps({'type':'output','key':k,'value':v}))\n"
    (ad / "enhance_prompt.py").write_text(head + "out('first', [s['params']['prompt'], list(s['models'])])\n"
                                          "out('enhanced', {'fields': {'prompt': 'long and detailed', 'bpm': 90, 'seed': 5}})\n")
    (ad / "show.py").write_text(head + "out('second', [s['params'][k] for k in ('prompt', 'bpm', 'seed')] + [sorted(s['models'])])\n")
    mm = ModelManager(paths, store, envs, ad)
    eng = Engine(paths, store, envs, mm, {"t": man}, ad, EventBus(), pipelines={"p": OnePipeline()})
    monkeypatch.setattr(envs, "is_ready", lambda m: True)
    monkeypatch.setattr(envs, "status", lambda m: {"state": "installed"})
    import sys
    monkeypatch.setattr(type(paths), "env_python", lambda self, b: __import__("pathlib").Path(sys.executable))
    missing = eng.missing_requirements("p", {}, {})
    assert [x["label"] for x in missing] == ["T: download a model, e.g. Big"]                # named once, not twice
    for x in ("small", "extra"):
        (tmp_path / x).mkdir()
        mm._state[mm.key("t", x)] = {"status": "ready", "path": str(tmp_path / x)}
    assert eng.missing_requirements("p", {}, {}) == []
    eng.start()
    job = eng.wait(eng.submit_pipeline("p", {}, {}).id, timeout=60)
    assert job.status == "succeeded", job.error
    assert job.outputs["first"] == ["short", ["small"]]
    # improved prompt and tempo reach the next step; what the step itself fixes (seed 9) stays
    assert job.outputs["second"] == ["long and detailed", 90, 9, ["extra", "small"]]
    assert job.steps[1].models == ["small", "extra"]
