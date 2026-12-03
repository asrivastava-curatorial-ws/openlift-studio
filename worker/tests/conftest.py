from __future__ import annotations

import json
import os
import shutil
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "worker"))
# child processes (e.g. the Hugging Face downloader) import the worker package too
os.environ["PYTHONPATH"] = str(ROOT / "worker") + os.pathsep + os.environ.get("PYTHONPATH", "")

from openlift_worker.envs import EnvManager, STAMP  # noqa: E402
from openlift_worker.events import EventBus  # noqa: E402
from openlift_worker.jobs import Engine  # noqa: E402
from openlift_worker.manifest import BackendManifest  # noqa: E402
from openlift_worker.models import ModelManager  # noqa: E402
from openlift_worker.paths import AppPaths  # noqa: E402
from openlift_worker.settings import SettingsStore  # noqa: E402

ADAPTERS = ROOT / "adapters"


def make_ready_env(paths: AppPaths, envs: EnvManager, m: BackendManifest, python: str | None = None) -> None:
    """Pretend backend ``m`` is installed by mirroring an existing virtualenv (default: this interpreter's).

    The mirror gets its own pyvenv.cfg + bin/python + lib/ symlink, so Python resolves the source
    venv's site-packages while each backend keeps its own stamp file.
    """
    python = python or sys.executable
    src_root = Path(python).parent.parent
    env_dir = paths.env_dir(m.id)
    py = paths.env_python(m.id)
    py.parent.mkdir(parents=True, exist_ok=True)
    if py.exists() or py.is_symlink():
        py.unlink()
    os.symlink(python, py)
    if (src_root / "pyvenv.cfg").exists():
        shutil.copyfile(src_root / "pyvenv.cfg", env_dir / "pyvenv.cfg")
        lib = env_dir / "lib"
        if not lib.exists():
            os.symlink(src_root / "lib", lib)
    (env_dir / STAMP).write_text(json.dumps({"fingerprint": envs.fingerprint(m), "installed_at": 0}))


@pytest.fixture()
def paths(tmp_path) -> AppPaths:
    return AppPaths(tmp_path / "data").ensure()


@pytest.fixture()
def fake_adapters(tmp_path) -> Path:
    d = tmp_path / "adapters"
    d.mkdir()
    for f in ("_ol.py",):
        shutil.copy(ADAPTERS / f, d / f)
    scripts = {
        "emit_output": """
            import _ol
            spec = _ol.load_spec()
            for i in range(5):
                _ol.progress((i + 1) / 5, f"working {i}")
            out = spec.step_dir / "a.txt"
            out.write_text("hello")
            _ol.artifact("file", out, "A file")
            _ol.output("value", 41 + 1)
            _ol.metric("answer", 42)
        """,
        "use_output": """
            import _ol
            spec = _ol.load_spec()
            v = spec.outputs["value"]
            out = spec.out_dir() / "b.txt"
            out.write_text(str(v * 2))
            _ol.artifact("file", out, "B file")
            _ol.output("double", v * 2)
        """,
        "boom": """
            import _ol
            _ol.load_spec()
            print("about to fail")
            _ol.fail("boom: something went wrong")
        """,
        "crash": """
            import _ol
            _ol.load_spec()
            raise RuntimeError("unexpected crash")
        """,
        "sleepy": """
            import time, _ol
            _ol.load_spec()
            for i in range(600):
                _ol.progress(i / 600, "sleeping")
                time.sleep(0.1)
        """,
    }
    for name, body in scripts.items():
        (d / f"{name}.py").write_text(textwrap.dedent(body))
    return d


FAKE_MANIFEST = {"id": "fake", "title": "Fake backend", "summary": "test", "platforms": ["linux", "windows", "macos"],
                 "python": "3.12", "steps": [{"type": "pip", "packages": ["six"]}],
                 "models": [{"id": "weights", "title": "Fake weights", "repo": "org/fake", "size_gb": 0.001}]}


@pytest.fixture()
def engine_ctx(paths, fake_adapters):
    store = SettingsStore(paths)
    envs = EnvManager(paths, store, uv=shutil.which("uv"))
    m = BackendManifest.model_validate(FAKE_MANIFEST)
    manifests = {"fake": m}
    models = ModelManager(paths, store, envs, fake_adapters)
    bus = EventBus()
    engine = Engine(paths, store, envs, models, manifests, fake_adapters, bus, pipelines={})
    make_ready_env(paths, envs, m)
    engine.start()
    return engine, m
